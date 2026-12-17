"""LiveServer: the HTTP server plus the live-loop state (config, settings, the request
register, locks, the op log and housekeeping).  Ops serialize per lane, not server-wide
(docs/CONCURRENCY.md); the mixins hold the lanes, workers, jobs, cancels and status."""
from __future__ import annotations

import collections
import contextlib
import itertools
import json
import os
import re
import socket
import socketserver
import subprocess
import sys
import threading
from rsi_core import forksafe
import weakref
import time
from collections import deque
from http.server import ThreadingHTTPServer
from typing import Callable, List, NamedTuple, Optional, Tuple

from rsi_core import serve_mode as _serve_mode
from rsi_core.arches import canonical_arch
from rsi_core.io import atomic_write_json
from rsi_core.mcp import redact_urls

from .. import box_level, nvtools
# the serve's modules read the switch from here; it lives with the public GPU limits, which code outside the serve
# reads too without importing the serve
from ..public_gpu import public_switch
from ..stamps import utc_stamp
from . import activity as _activity
from . import failed_runs as _failed_runs
from . import fastload_status as _fastload_status
from . import import_ops as _import_ops
from . import providers
from . import run_jobs as _run_jobs
from . import run_pending as _run_pending
from . import watch as _watch
from .cancel import CancelMixin
from .dispatch import DispatchMixin
from .lanes import LaneRunsMixin, _lane_artifact, _progress_view
from .op_runner import OpRunnerMixin
from .op_schema_keys import VERIFY_MODES
from .op_table import _OPS
from .status import _ASM_PROBE_TTL_S, StatusMixin, _asm_probe_fn, _CapProbe
from .subjects import Subjects
from .validate import (_OPS_KEPT, _OpConfig, canonical_compile_arch, compile_arches,
                       compile_arches_text, compile_only_words, ktime_check_asked,
                       placement_wait_of as _placement_wait_of)
from .worker_pool import WorkerPoolMixin, _gate_sizes, _max_parallel_ops
from rsi_core import mcp as _mcp


def _nvcc_version() -> Optional[str]:
    try:
        out = subprocess.run([nvtools.tool_path("nvcc"), "--version"],
                             capture_output=True, text=True, timeout=20).stdout
        m = re.search(r"release ([\d.]+)", out)
        return m.group(1) if m else out.strip().splitlines()[-1]
    except Exception:
        return None


_SETTINGS_SCHEMA = "lineinfo-split/settings@1"
# the serves of this process that hold compile only (weak references, oldest first), the words they last set, and the
# lock under which _settle_compile_only, the one place that changes either, runs
_COMPILE_ONLY_SERVES: list = []
_COMPILE_ONLY_WORDS: list = [None]
_COMPILE_ONLY_LOCK = forksafe.fresh(threading.Lock())
# each op-log record's ``seq`` (LiveServer.log_op)
_OP_SEQ = itertools.count(1)


def _settle_compile_only(srv, holds: bool) -> None:
    """The one rule for compile only's process-wide offline words, run for every apply, close and failed start.
    ``srv`` holds compile only or not, a holder that was collected or whose socket closed holds it no more, and the
    boundary takes the newest remaining holder's words or, with none left, loses the words the holders set. Both
    happen only while the boundary is online or holds words compile only set: offline words that someone else set,
    such as an operator's, stay in every case."""
    def still_open(other):
        sock = getattr(other, "socket", None)
        return sock is None or sock.fileno() != -1
    with _COMPILE_ONLY_LOCK:
        live = [o for o in (ref() for ref in _COMPILE_ONLY_SERVES) if o is not None and o is not srv and still_open(o)]
        if holds:
            live.append(srv)
        _COMPILE_ONLY_SERVES[:] = [weakref.ref(o) for o in live]
        words = compile_only_words(live[-1].compile_only_arch) if live else None
        if _mcp.offline_setting() in (None, _COMPILE_ONLY_WORDS[0]):
            _mcp.set_offline(*(words or (None,)))
            _COMPILE_ONLY_WORDS[0] = words


# the GPU keep-warm window in seconds: null (the boundary's own) or KernelBox's range, 0..600
# (kernelbox.modal_sandbox.GPU_WARM_MAX_S; 0 and 1 apply as Modal's 2 s floor), which KernelBox
# refuses outside of rather than clamping
KEEP_WARM_MIN_S, KEEP_WARM_MAX_S = 0, 600


def _stored_keep_warm(v):
    """A stored keep-warm value as a number of seconds, or None (unset or junk). A number written
    as text ("1200", from a hand edit or an older writer) reads as the number it spells, so the
    move to the maximum and its notice treat it as they treat 1200."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v.strip())
        except ValueError:
            return None
    if not isinstance(v, (int, float)) or v != v:          # NaN is junk
        return None
    return v


def _coerce_keep_warm(v):
    """A stored keep-warm value -> None (unset or junk) | 0..600. A stored window past the
    maximum (an older serve took up to 1200 s) loads as the maximum, so the boot and the 60 s
    re-applies send a window KernelBox takes; LiveServer persists that once and says so on the
    page (gpu_keep_warm_notice). A stored 0 stays 0: it always meant the 2 s window."""
    n = _stored_keep_warm(v)
    if n is None or n < KEEP_WARM_MIN_S:
        return None
    return KEEP_WARM_MAX_S if n > KEEP_WARM_MAX_S else int(n)


def keep_warm_words(n: int) -> str:
    """A window in the page's words: whole minutes as minutes, else seconds."""
    return f"{n // 60} min" if n and n % 60 == 0 else f"{n} s"


def _keep_warm_notice(raw):
    """The one line the page shows when a stored window past the maximum was moved to it, or None."""
    n = _stored_keep_warm(raw)
    if n is None or not n > KEEP_WARM_MAX_S:
        return None
    was = keep_warm_words(int(n)) if n != float("inf") else "window"
    return (f"Your saved keep-warm window of {was} is now the "
            f"{keep_warm_words(KEEP_WARM_MAX_S)} maximum.")


def _coerce_verify_mode(v) -> str:
    return v if v in VERIFY_MODES else "full"


def _history_merge_min(data_dir: str) -> int:
    from .history_merge import window_min
    return window_min(data_dir)


def _h5_settings(data_dir: str, public: bool) -> dict:
    """The run .h5 settings as /api/settings answers them, each a count or true for every one: "Keep
    previous H5" as it applies here, the ceiling a person's count may reach (this serve's own stored
    ceiling, else the default for a public serve or not; a person's serve answers the ceiling it took
    from the server), and "Saved outputs" as it applies here."""
    from . import run_h5
    settings = _load_settings(data_dir)
    took = settings.get("server_values")
    ceiling = (run_h5.keep_ceiling(took.get(run_h5.KEEP_PREVIOUS_SETTING), False) if isinstance(took, dict)
               else run_h5.keep_ceiling(settings.get(run_h5.KEEP_PREVIOUS_MAX_SETTING), public))
    keep, saved = run_h5.keep_count(data_dir), run_h5.saved_outputs(data_dir)
    return {run_h5.KEEP_PREVIOUS_SETTING: True if keep is None else keep,
            run_h5.KEEP_PREVIOUS_MAX_SETTING: ceiling,
            run_h5.SAVED_OUTPUTS_SETTING: True if saved is None else saved}


def _put(settings: dict, key: str, value) -> None:
    """Set ``key``, or drop it for None (the default applies)."""
    if value is None:
        settings.pop(key, None)
    else:
        settings[key] = value


def _load_settings(data_dir: str) -> dict:
    """<data_dir>/settings.json; absent or corrupt reads as {}, so the defaults apply."""
    try:
        with open(os.path.join(data_dir, "settings.json")) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


class SettingsUnreadable(ValueError):
    """settings.json is there but does not read as a JSON object, so a save would write over what it holds."""


def _settings_to_change(data_dir: str) -> dict:
    """<data_dir>/settings.json for a save to change: {} when there is none, and :class:`SettingsUnreadable` when
    it is there but does not read as a JSON object. :func:`_load_settings` reads such a file as no settings, so a
    save of anything, such as the GPU type, would write it again without its retention, and a stored preview would
    run on, which nobody chose. The CLI refuses it the same way
    (cli.py:cmd_store_retention). Any other OSError, such as EIO or EMFILE, goes to the caller as it is: the file
    may well be sound, so no caller writes over it."""
    words = ("so nothing was saved; fix it first, since without it the serve runs the default retention, "
             "which deletes")
    try:
        with open(os.path.join(data_dir, "settings.json")) as f:
            d = json.load(f)
    except FileNotFoundError:
        return {}
    except ValueError as e:                         # it does not parse, or is not text
        raise SettingsUnreadable(f"settings.json does not read as JSON ({e}), {words}") from e
    if not isinstance(d, dict):
        raise SettingsUnreadable(f"settings.json is not a JSON object, {words}")
    return d


def _open_work(workdir: str) -> None:
    """Stamp a fresh work root, or refuse one of another layout (items.ensure_work_layout)."""
    from .. import items as _items
    _items.ensure_work_layout(workdir)
    os.makedirs(workdir, exist_ok=True)


def _open_data(data_dir: str, workdir: str):
    """Open the ordinary authoritative store and settle offline erasures, then record once the
    check verdicts a store made before verification records holds (verifications.backfill)."""
    from .. import items, verifications
    items.prepare(data_dir)
    try:
        verifications.backfill(data_dir, workdir)
    except Exception as e:                     # noqa: BLE001 — the gate refuses what it lacks
        print(f"[serve] verifications: the backfill of old check verdicts failed "
              f"({type(e).__name__}: {e}). SASS-edited states older than verification records "
              "refuse to run until their edits are applied again, and the next start tries again",
              flush=True)
    return None, None


def _sweep_run_jobs(data_dir: str, workdir: str) -> list:
    """Record failed the runs a previous serve left queued or running in this store;
    run_status settles any this misses. -> the records of the runs it handed over at a release's
    restart, which this serve resumes (run_pending.resume)."""
    _run_pending.reopen_jobs(data_dir)
    adopted: list = []
    try:
        n = _run_jobs.sweep(data_dir, workdir, adopted)
        if adopted:
            print(f"[serve] {len(adopted)} run(s) the last serve handed over are resumed: "
                  + ", ".join(r["run_id"] for r in adopted))
        if n:
            print(f"[serve] {n} run(s) in flight when the last serve stopped "
                  "are recorded failed (killed_by_restart)")
    except Exception as e:                     # noqa: BLE001
        print(f"[serve] run records: the restart sweep failed "
              f"({type(e).__name__}: {e}); run_status settles them one by one")
    # the snapshots of waiting runs no handed-over run resumes from (serve/run_snapshots.py)
    from . import run_snapshots
    keep = [((r.get("resume") or {}).get("follow") or {}).get("run_id") for r in adopted]
    try:
        gone = run_snapshots.sweep(workdir, keep=[k for k in keep if k])
        if gone:
            print(f"[serve] {len(gone)} run snapshot(s) no run owns were removed")
    except OSError as e:
        print(f"[serve] run snapshots: the start sweep failed ({type(e).__name__}: {e})")
    return adopted


def _hours(h) -> str:
    """A lifetime in the page's words: ``24 h``, ``1.5 h``, or days past two of them."""
    h = float(h)
    if h >= 48 and h % 24 == 0:
        return f"{int(h // 24)} days"
    return f"{h:g} h"


def _mib(m) -> str:
    """A size in MiB in the page's words: ``312 MiB``, ``2 GiB`` from 1024 MiB on."""
    m = float(m)
    if m >= 1024:
        g = m / 1024
        return f"{g:.0f} GiB" if g == int(g) or g >= 10 else f"{g:.1f} GiB"
    return f"{m:.0f} MiB"


def _upkeep_words(policy) -> str:
    """A person's workspace upkeep (serve/personal_upkeep.py) in the page's words (webui/wsdata.js:upkeepText), as
    a sentence that follows another, or "" when it is off. It runs at the front's idle stop (people.py:IDLE_STOP_S),
    which a request puts off, and a visible tab's own polls for at most POLL_KEEPS_S after the last request."""
    hours = policy.get("results_hours") or 0
    if not hours:
        return ""
    return (f" Runs, captures and caches go once they are {_hours(hours)} old and no request has come for 15 minutes "
            "(4 hours and 15 minutes while a studio tab stays in view), or sooner when the whole workspace expires.")


def size_magnitude(used: int) -> str:
    """The magnitude of a size as the top bar words it (webui/wsdata.js:sizeText and magnitude):
    "m" under 1000 MiB, "g", "gg" or "ggg" for 1 to 3 whole GiB digits, "t" from 1000 GiB. The
    page keeps the widest face of that magnitude, so its item never moves as the size does."""
    if round(used / (1 << 20)) < 1000:
        return "m"
    g = round(used / (1 << 30), 1)
    return "g" * len(str(int(g))) if g < 1000 else "t"


class KeepWarmPool(NamedTuple):
    """The pool a chosen keep-warm window lives on, as one hold of settings_lock left it
    (LiveServer.keep_warm_pool)."""
    default_boundary: Optional[str]   # the saved default boundary, as saved (None: none saved)
    boundary: Optional[str]           # the boundary it names (None: the single-boundary path)
    gpu_type: Optional[str]           # the default GPU there
    keep_warm_s: Optional[int]        # the chosen window (None: none chosen)

    @property
    def key(self) -> Tuple[Optional[str], Optional[str]]:
        """The Modal pool itself, which a push sets or resets: a GPU type on a boundary."""
        return self.boundary, self.gpu_type


class KeepWarmSave(NamedTuple):
    """One save's keep-warm pool before and after it, both read in its one hold of settings_lock,
    and its number in the order saves hold that lock (LiveServer.push_saved_keep_warm)."""
    number: int
    before: KeepWarmPool
    after: KeepWarmPool


class _RWGate:
    """The ``op_lock``: ops hold it shared for their whole run; ``acquire``/``release``/
    ``locked`` are the exclusive side, so the idle loop sees a quiescent server and a test holding
    ``op_lock`` still blocks every op.  A waiting writer stops new readers, so a writer cannot be
    starved."""

    def __init__(self):
        self._cv = threading.Condition()
        self._readers = 0
        self._writer = False
        self._writers_waiting = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        """Exclusive acquire (threading.Lock-compatible signature)."""
        deadline = (None if not blocking or timeout is None or timeout < 0
                    else time.monotonic() + timeout)
        with self._cv:
            self._writers_waiting += 1
            try:
                while self._writer or self._readers:
                    if not blocking:
                        return False
                    left = (None if deadline is None else deadline - time.monotonic())
                    if left is not None and left <= 0:
                        return False
                    self._cv.wait(left)
                self._writer = True
                return True
            finally:
                self._writers_waiting -= 1
                # a timed-out writer was holding readers off: wake them
                self._cv.notify_all()

    def release(self) -> None:
        with self._cv:
            self._writer = False
            self._cv.notify_all()

    def locked(self) -> bool:
        with self._cv:
            return self._writer

    def acquire_read(self, timeout: Optional[float] = None) -> bool:
        deadline = (None if timeout is None else time.monotonic() + max(timeout, 0.0))
        with self._cv:
            while self._writer or self._writers_waiting:
                left = (None if deadline is None else deadline - time.monotonic())
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left)
            self._readers += 1
            return True

    def release_read(self) -> None:
        with self._cv:
            self._readers = max(0, self._readers - 1)
            if self._readers == 0:
                self._cv.notify_all()

    @property
    def readers(self) -> int:
        with self._cv:
            return self._readers


# A cancel by id leaves a tombstone that refuses later requests carrying the id for this
# long (a press never outlives its op's timeout), at most this many per actor; none is
# evicted early, so with the cap full a cancel says ``blocks_future: false``.
_TOMBSTONE_TTL_S = 900.0
_TOMBSTONE_PER_ACTOR = 256


def shell_pack() -> bool:
    """Whether a page shell names its own scripts and stylesheets in packs (serve/shellpack.py), as it does unless
    KSCOPE_SHELL_PACK=0 says to name each file, as a test that answers one file itself needs."""
    return os.environ.get("KSCOPE_SHELL_PACK", "").strip() != "0"


#: the removed no-retention serve's policy variable, spelled here because rsi_core.serve_mode drops
#: its own name for it along with that serve
_RETENTION_ENV = "KG_RETENTION"


def removed_mode_refusal(environ=None) -> Optional[str]:
    """Why a serve refuses to start, or None: its environment asks for KernelScope's no-retention
    serve (``KG_EPHEMERAL=1``, or ``KG_RETENTION`` set), which was removed. ``--retention personal``
    is the private mode now. A ``KSCOPE_MODE`` other than ``full`` refuses too. ``environ`` defaults
    to ``os.environ``."""
    env = os.environ if environ is None else environ
    # the remote build, edit and plan modes (mac, light) are gone, and every verb runs on the host
    mode = (env.get("KSCOPE_MODE") or "full").strip().lower()
    if mode != "full":
        return f"KSCOPE_MODE={mode!r} is invalid; expected full"
    names = [f"{_serve_mode.EPHEMERAL_ENV}=1"] if (env.get(_serve_mode.EPHEMERAL_ENV) or "").strip() == "1" else []
    if (env.get(_RETENTION_ENV) or "").strip():
        names.append(f"{_RETENTION_ENV} set")
    if not names:
        return None
    return (f"{' and '.join(names)}: CUDA Explorer's no-retention serve was removed, so unset "
            f"{'it' if len(names) == 1 else 'them'}; --retention personal gives each person a "
            "private workspace")


def mcp_switch() -> bool:
    """Whether this serve answers ``/mcp`` (``KSCOPE_MCP``): unset, empty or "1" is on and "0" is
    off. Any other value raises ValueError naming the variable, so a typo refuses the serve at start
    rather than leaving the endpoint on. The serve reads it once at start and keeps the answer on
    the server (``LiveServer.mcp_on``); a public serve turns the endpoint off whatever it says."""
    raw = os.environ.get("KSCOPE_MCP")
    value = (raw or "").strip()
    if value in ("", "1"):
        return True
    if value == "0":
        return False
    raise ValueError(f"KSCOPE_MCP={raw!r} is invalid: use 1 or unset for an MCP endpoint, or 0 "
                     f"for none")


def boundary_by_arch(names) -> dict:
    """The serve's default boundary by arch (``KSCOPE_BOUNDARY_BY_ARCH``): ``arch=boundary`` pairs
    joined by commas, ``sm_120a=workstation,*=modal``, where ``*`` takes every arch the list does not
    name. A request whose arch is unknown, and a request's own ``boundary``, are left to
    ``LiveServer.boundary_for``.
    Unset or empty is ``{}``: every run goes to the serve's ``default_boundary``, as before. A pair
    without ``=``, an arch named twice or a boundary not in ``names`` (boundaries.json) raises
    ValueError naming the variable, so a typo refuses the serve at start rather than sending runs,
    and their bill, somewhere unasked."""
    raw = os.environ.get("KSCOPE_BOUNDARY_BY_ARCH")
    out: dict = {}
    for pair in (raw or "").split(","):
        if not pair.strip():
            continue
        arch, eq, b = (s.strip() for s in pair.partition("="))
        arch = arch if arch == "*" else canonical_arch(arch, alias=True)
        if not eq or not arch or arch in out or b not in names:
            raise ValueError(f"KSCOPE_BOUNDARY_BY_ARCH={raw!r} is invalid at {pair.strip()!r}: use "
                             f"arch=boundary pairs joined by commas, each arch an sm arch or * "
                             f"and named once, each boundary one boundaries.json defines "
                             f"({', '.join(names) or 'none'})")
        out[arch] = b
    return out


def import_run_switch() -> bool:
    """Whether a public serve runs imported kernels (``KSCOPE_IMPORT_RUN``): "1" is on, and unset, empty or "0" is off,
    the default. Any other value raises ValueError naming the variable, as :func:`public_switch` does. When on, a
    public serve keeps an import's launch and makes the import our own ptxas build of its PTX, which is all it ever
    runs (import_ops.builds_ours); switching it on is the operator's choice."""
    raw = os.environ.get("KSCOPE_IMPORT_RUN")
    value = (raw or "").strip()
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise ValueError(f"KSCOPE_IMPORT_RUN={raw!r} is invalid: use 1 to run imports on a public serve, or 0 or "
                     f"unset for none")


def _journal_held(data_dir: str, row: dict, answered: dict) -> bool:
    """Write the failed-run journal ``row`` holding its kernel's family -> whether it was written.
    Inside an op (the dispatcher's tail, the serve's own paths) the op's hold stands; a refusal
    journaled before any op ran holds the family itself and writes nothing for a kernel that holds
    no live kernel claim (deleted meanwhile), so no delete leaves a failure of the kernel behind.
    A module function, so every caller of ``note_failed_run`` reaches it."""
    from .. import items
    from .validate import _sanitize_name
    kernel = _sanitize_name(row.get("artifact") if isinstance(row.get("artifact"), str) else "")
    if not (kernel and os.path.isdir(data_dir)):
        _failed_runs.record(data_dir, row, _failed_runs.full_of(answered))
        return True
    try:
        with items.family.hold(data_dir,[kernel],what='the failed-run journal'):
            if not items.heads.alive(data_dir,kernel):
                return False
            _failed_runs.record(data_dir, row, _failed_runs.full_of(answered))
            return True
    except items.ItemError as e:
        if e.code != "kernel_gone":
            raise
        return False


class LiveServer(LaneRunsMixin, CancelMixin, WorkerPoolMixin, OpRunnerMixin,
                 StatusMixin, DispatchMixin, ThreadingHTTPServer):
    """ThreadingHTTPServer plus the live-loop state.  Each lane owns one warm worker
    subprocess; ``op_lock`` is shared by ops and exclusive only for the idle loop; /api/cancel
    interrupts a lane."""
    # Request threads stay daemons, and server_close ends them itself (_shut_connections) against
    # a deadline: a stock join has no bound, so one request stuck in a long op would hold the
    # close, and a non-daemon thread would also hold the process's exit after it.
    daemon_threads = True
    # a person's backend's own state (personal_backend.py:Person), None on every other serve
    person = None
    # a people front's (lock descriptor, from_main) from its start until PersonalFront takes it (_hold_people_dir)
    _people_hold = None

    def _listen(self, addr, handler, listen_sock) -> None:
        """Bind ``addr``, or adopt ``listen_sock``, the socket a personal front bound for a person's
        serve (people.py:PersonalFront._spawn_held), which relays only to that socket. An adopted one
        is set up as TCPServer would set up its own, but without the socket TCPServer makes first,
        which the guest serve's filter would refuse (serve/guests.py)."""
        if listen_sock is None:
            super().__init__(addr, handler)
            return
        socketserver.BaseServer.__init__(self, addr, handler)
        self.socket = listen_sock
        self.server_address = listen_sock.getsockname()

    def __init__(self, *args, **kwargs):
        try:
            self._construct(*args, **kwargs)
        except BaseException:
            # a serve that refused to start, after it applied compile only, must not hold it for good,
            # nor leave its fork gate rewriting a record for ops that never come: nothing else closes a
            # serve that never started
            _settle_compile_only(self, False)
            if getattr(self, "_fork_gate", None) is not None:
                self._fork_gate.close()
            if self._people_hold is not None and self._people_hold[0] is not None:
                os.close(self._people_hold[0])      # nor its people directory, so the next front may start
            raise

    def _construct(self, addr, handler, *, webui_dir: str, data_dir: str,
                 workdir: str, allow_run: bool, arch: Optional[str],
                 lock_wait: float, op_timeout: Optional[float], gpu_type: Optional[str] = None,
                 nvcc_flags_policy: Optional[str] = None,
                 watch_roots: Optional[List[str]] = None, keep_warm_s: Optional[int] = None,
                 retention: str = "shared", people_dir: Optional[str] = None, personal_backend=None,
                 warm_parent=None, listen_sock=None, preview_builds: bool = False, share_links: bool = False):
        # the public modes (rsi_core.serve_mode): a bad value, or a mode this build does not
        # implement, refuses to start before the port is bound, rather than serving without the
        # mode's promise
        if personal_backend is not None:
            from .personal_backend import Person
            self.person = Person(personal_backend)
        self.people = self.usage = None
        why = removed_mode_refusal()
        if why:
            raise ValueError(why)
        _serve_mode.check()
        self.cpu_only = _serve_mode.cpu_only()
        # the serve's retention policy from its --retention flag, not version retention
        # (KSCOPE_RETENTION, serve/retention.py): shared is one shared workspace, and personal a
        # namespace per person (PERSONAL_RETENTION.md 1)
        # make_server takes the policy as a plain string, so a value the CLI's choices would refuse
        # (a removed "low", a typo) refuses here too, rather than serve as though it were shared. The
        # CLI's deprecated "none" is read as shared at the parser (cli_args.py:_retention_policy), so it
        # never reaches here either.
        if retention not in ("shared", "personal"):
            raise ValueError(f"--retention {retention!r} is not a policy of this serve: use shared (one "
                             "shared workspace) or personal (a private workspace per person)")
        from .people import policy_refusal
        why = policy_refusal(retention)
        if why:
            raise ValueError(why)
        self.retention = retention
        # a normal serve that faces the public (public_switch)
        self.public = public_switch()
        import_run_switch()             # a bad KSCOPE_IMPORT_RUN refuses the serve here, not each status call later
        if self.public:
            conflicts = _serve_mode.public_env_conflicts()
            if conflicts:
                raise ValueError("KSCOPE_PUBLIC=1 refuses these settings: " + "; ".join(conflicts))
        # whether /mcp answers (handler.py:_mcp_or_refused): never on a public serve
        self.mcp_on = mcp_switch() and not self.public
        self.shell_pack = shell_pack()
        self._listen(addr, handler, listen_sock)
        self.webui_dir = os.path.abspath(webui_dir)
        # webui files redeployed alone (docs/WELCOME.md "Deploying")
        self.webui_overlay = os.environ.get("KSCOPE_WEBUI_OVERLAY", "").strip() or None
        # Native leases and writers use one physical store for a configured root.
        selected_data = os.path.abspath(data_dir)
        self.data_dir = os.path.realpath(selected_data)
        self.workdir = os.path.realpath(workdir)
        root_data, root_work = self.data_dir, self.workdir
        self._zygote = warm_parent
        # visitors of the door's preview may build one file each (serve/guests.py), on a personal front only
        if preview_builds and retention != "personal":
            raise ValueError("--preview-builds needs --retention personal: only a people front starts the guest serve "
                             "a visitor's build runs in")
        self.preview_builds = preview_builds
        # and its people may share one kernel each by a link that the front keeps (serve/person_links.py), which a
        # visitor opens as a guest who builds in that guest serve
        if share_links and not preview_builds:
            raise ValueError("--share-links needs --preview-builds: a link's visitor builds in the guest serve")
        self.share_links = share_links
        self.people_dir = (os.path.abspath(people_dir) if people_dir else
                           os.path.join(os.path.dirname(selected_data), "people"))
        # The stores no static path may enter (handler.py:LiveHandler._serve_files), resolved once,
        # since a lookup is on every request's path.
        self.private_roots = (self.data_dir, self.workdir, os.path.realpath(self.people_dir))
        from .people import _hold_people_dir, check_people_policy
        if personal_backend is None:
            check_people_policy(retention, self.people_dir)
            if retention == "personal":
                # a people front holds its people directory from here, before it opens or clears anything of the
                # root's work and data below, so a second front on the same people refuses before it touches the
                # first one's runs or a release's drain (PersonalFront takes the lock over)
                self._people_hold = _hold_people_dir(self.people_dir)
        self.allow_run = allow_run
        self.arch = arch
        self.lock_wait = lock_wait
        self.op_timeout = op_timeout
        from .nvcc_policy import resolve_policy
        self.nvcc_flags_policy = resolve_policy(nvcc_flags_policy)
        if self.public and self.nvcc_flags_policy == "arbitrary":
            raise ValueError("KSCOPE_PUBLIC=1 refuses --nvcc-flags-policy arbitrary: a posted nvcc "
                             "flag could run a host program; a public serve needs the safe policy")
        # the front and each person's serve: under arbitrary, a posted flag can run a host program
        # of the person's own in the tool jail, which no check of the flag's text keeps up with
        personal = retention == "personal" or personal_backend is not None
        if personal and self.nvcc_flags_policy == "arbitrary":
            raise ValueError("personal_nvcc_flags_arbitrary: --retention personal refuses "
                             "--nvcc-flags-policy arbitrary: a posted nvcc flag could run a host "
                             "program of the person's own; personal mode needs the safe policy")
        # So no operator can allow any flag on a public or personal serve, and its safe-policy
        # refusals must not offer it (nvcc_policy.validate_flags). The environment carries that to
        # the op workers and, for a personal front, to each person's serve, which forks from it.
        self._refuses_arbitrary = self.public or personal
        if self._refuses_arbitrary:
            os.environ["KSCOPE_NVCC_ARBITRARY_REFUSED"] = "1"
        else:
            os.environ.pop("KSCOPE_NVCC_ARBITRARY_REFUSED", None)
        self._accept_at: dict = {}                # fd -> accept time (get_request)
        self._accept_lock = threading.Lock()
        # the connections a request thread is serving, so server_close can end them
        self._live_conns: set = set()
        self._conns_cv = threading.Condition()
        self._conns_closed = False
        self.op_lock = _RWGate()
        # a person's workspace upkeep, one at a time: (its thread, the answer it fills in) (upkeep_for_front)
        self._upkeep_mu = threading.Lock()
        self._upkeep_job = None
        self.settings_lock = threading.Lock()
        # on a person's serve, held around a save's last check of its capped keys and the write, and around a
        # push of the root's settings (handler_api._capped_save, personal_backend.apply_settings), so no lower
        # ceiling lands between them; taken before settings_lock, never inside it
        self.capped_settings_lock = threading.Lock()
        # under settings_lock: how many saves have held it, which numbers each save, and for each
        # Modal pool (KeepWarmPool.key) the number of the last save that pushes to it
        self._saves = 0
        self._pool_pushed_by: dict = {}
        self._lanes: dict = {}                    # lane key -> lane record
        self._gpu_queue_lock = threading.Lock()
        self._gpu_queue_cache: dict = {}          # boundary name ("" unnamed) -> entry
        self._fastload = _fastload_status.FastloadCache(self._fastload_workers)
        self._asm_probe = _CapProbe(_asm_probe_fn, "kscope-crossval-asm-probe", _ASM_PROBE_TTL_S)
        self._lanes_lock = threading.Lock()
        self._hooks: dict = {}                    # test points (docs/CONCURRENCY.md)
        # every live run, queued ones included (scope "blocking" finds them here); under
        # _lanes_lock
        self._runs: dict = {}
        # people take fair turns at the parallel-op limit (rsi_core.fairq: admins 3 to 1, aging past
        # 10 s); a caller with no key takes a free slot as a semaphore's would
        from rsi_core.fairq import FairGate
        # and the ops' speculative forks take only cores nobody else's op needs (fair_forks.py)
        from . import fair_forks as _fair_forks
        self._fork_gate = _fair_forks.ForkGate() if _fair_forks.enabled() else None
        # In a person's own serve the person goes ahead of their own agents, on one slot of the
        # serve's own KSCOPE_MAX_PARALLEL_OPS: the serve lives in the person's memory-capped cgroup,
        # where an out-of-memory kill takes the whole serve, so it never runs more ops at once.
        shared, self.person_ops = _gate_sizes(personal_backend is not None)
        self.shared_ops = shared        # what the limit words and a person's warm read count (dispatch)
        self._active_ops = FairGate(shared, reserved=self.person_ops, on_change=(
            self._fork_gate.publish if self._fork_gate is not None else None))
        if self._fork_gate is not None:
            self._fork_gate.slots = self._active_ops
        self._last_reap = 0.0
        # Requests the server has but has not started, registered before any lock (admit).
        self._pending: dict = {}
        self._pending_lock = threading.Lock()
        self._pending_seq = 0
        # cancel by id: (actor, cancel_id) -> cancel time, and the records carrying each.
        # Under _pending_lock, which is taken before _lanes_lock when both are.
        self._tombstones: dict = {}
        self._by_cancel_id: dict = {}
        self._workers_live: dict = {}             # proc -> worker until its retire ends
        self.ops: deque = deque(maxlen=_OPS_KEPT)  # last-N operation log
        self.sources, self.cubins = {}, {}
        _open_work(root_work)
        from . import drain as _drain
        _drain.clear(self.workdir)        # a restarted serve never begins drained
        from . import release_notice as _release_notice
        _release_notice.clear(self.workdir)     # nor with a release's notice, which its restart has answered
        self._dispatching = _drain.InFlight()
        # an op that starts kills a successor warm parent still warming, so the op has the CPUs (zygote.back_off)
        from . import zygote as _zygote_mod
        self._dispatching.on_enter = lambda: _zygote_mod.back_off(self)
        # signed persons' queue waits of the last 5 minutes, for /api/status (dispatch.note_person_wait)
        self._person_waits = collections.deque()
        if self._fork_gate is not None:
            self._fork_gate.start()
        self._item_recovery, _ = _open_data(root_data, root_work)
        handed_runs = _sweep_run_jobs(root_data, root_work)
        self._nvcc_version = _nvcc_version()
        settings = _load_settings(root_data)
        # A persisted default boundary the registry no longer defines is kept: every run
        # refuses naming it, rather than quietly sending runs and their bill to the env
        # server.  Selected process-wide so this process's own calls go there too.
        want_b = settings.get("default_boundary")
        self.default_boundary = (want_b if isinstance(want_b, str) and want_b else None)
        if self.default_boundary and self.default_boundary not in _mcp.boundary_names():
            print(f"[serve] persisted default_boundary {self.default_boundary!r} is not in "
                  f"boundaries.json ({_mcp.boundary_names()}): every run will refuse until "
                  "POST /api/settings {default_boundary} picks a defined name or null")
        _mcp.set_default_boundary(self.default_boundary)
        self.boundary_by_arch = boundary_by_arch(_mcp.boundary_names())
        # The default GPU per boundary (a GPU label belongs to the server that lists it);
        # "" is the single-boundary path and `default_gpu_type` mirrors the default
        # boundary's entry.  A CLI --gpu-type wins, then settings.json.
        by_b = settings.get("gpu_type_by_boundary")
        self.gpu_type_by_boundary = {
            str(k): str(v) for k, v in by_b.items()
            if isinstance(v, str) and v} if isinstance(by_b, dict) else {}
        # a settings.json from before named boundaries has only the mirror; once the map
        # exists the mirror is never read back
        legacy_gt = settings.get("default_gpu_type") or None
        if legacy_gt and not isinstance(by_b, dict):
            self.gpu_type_by_boundary[self._bkey()] = legacy_gt
        dkey = self._bkey(self.default_boundary)
        if gpu_type:
            self.gpu_type_by_boundary[dkey] = gpu_type
        self.gpu_type = self.gpu_type_by_boundary.get(dkey)
        # No --arch: the GPU this serve's boundary runs, from the cached catalog only
        # (a cold catalog is sm_89, said on stderr, until the catalog answers: arch_from_catalog).
        self._arch_given = self.arch is not None
        self._arch_fallback = False
        if not self._arch_given:
            self._take_serve_arch()
        # None: never chosen, the boundary's deploy default rules.  A chosen window is
        # re-applied at boot, since a redeploy forgets it.
        self.gpu_keep_warm_s = _coerce_keep_warm(settings.get("gpu_keep_warm_s"))
        # A window an older serve saved past today's maximum: moved to it once below, and said
        # on the page until keep-warm is saved again, since KernelBox now refuses it.
        self.gpu_keep_warm_notice = _keep_warm_notice(settings.get("gpu_keep_warm_s"))
        # Compile only: builds target this arch and nothing runs on a GPU.  An arch outside
        # the fleet is kept, never read as off.
        co = settings.get("compile_only_arch")
        self.compile_only_arch = (canonical_compile_arch(co) or co) \
            if isinstance(co, str) and co else None
        if self.compile_only_arch and self.compile_only_arch not in compile_arches():
            print(f"[serve] persisted compile_only_arch {self.compile_only_arch!r} is not an arch "
                  f"this serve compiles for ({compile_arches_text()}): no GPU run, and every build "
                  "refuses until another is picked", file=sys.stderr, flush=True)
        self.apply_compile_only()
        self.verify_mode = _coerce_verify_mode(settings.get("verify_mode"))
        # KSCOPE_TRUST_LOCAL_PYTHON beats the persisted setting, and a public serve runs no Python plan
        self.trust_local_python = ("never" if self.public
                                   else providers.resolve_trust(settings.get("trust_local_python")))
        if self.gpu_keep_warm_notice:
            try:
                self.save_keep_warm(KEEP_WARM_MAX_S)
                where = "settings.json updated"
            except Exception as e:               # noqa: BLE001 - the serve still sends the maximum
                where = f"settings.json not updated: {type(e).__name__}: {e}"
            print(f"[serve] {self.gpu_keep_warm_notice} ({where})", file=sys.stderr, flush=True)
        if keep_warm_s is not None:
            # --keep-warm-s: this serve's window until a save changes it, as --gpu-type is its GPU
            self.gpu_keep_warm_s = int(keep_warm_s)
        self.gpu_warm_last = None          # the last apply result (status)
        self.gpu_warm_lock = threading.Lock()
        self._gpu_warm_stop = threading.Event()
        self._gpu_warm_boundary_start = None
        self._gpu_warm_thread = None
        # A cpu-only serve keeps no GPU warm, and nor does a person's backend: the window is the
        # owner's, and the root serve that started it keeps it in force on the owner's pool.
        if not self.cpu_only and personal_backend is None:
            self._gpu_warm_thread = threading.Thread(
                target=self._gpu_warm_loop, daemon=True, name="gpu-keep-warm")
            self._gpu_warm_thread.start()
        self._idle_hint = 0.0         # monotonic time of the last mutation
        self._idle_stop = threading.Event()
        self._maintenance_wake = threading.Event()
        # the size status reports for a workspace no limit governs, measured by the thread below;
        # a person's backend measures its own (self.usage)
        if personal_backend is None:
            from .usage import SharedUsage
            self.shared_usage = SharedUsage(self.data_dir, self.workdir)
        self._idle_thread = threading.Thread(
            target=self._idle_capture_loop, daemon=True, name="store-idle")
        self._idle_thread.start()
        # each run's full buffers come home in the background, and a restart resumes what it cut
        # short (serve/h5_fetch.py)
        from . import h5_fetch
        h5_fetch.install(self)
        # version retention (lineinfo_split/retention.py): mode preview plans and deletes nothing
        self._retention_stop = threading.Event()
        self._retention_thread = None
        if os.environ.get("KSCOPE_RETENTION", "1") != "0":
            self._retention_thread = threading.Thread(target=self._retention_loop, daemon=True,
                                                      name="retention")
            self._retention_thread.start()
        self.subjects = Subjects(self._op_config)
        # the file watch is off until the operator names roots, and gated by allow_run:
        # it exists to feed compiles
        if watch_roots is None:
            watch_roots = _watch.roots_from_env(os.environ.get("KSCOPE_WATCH_ROOTS"))
        if self.public and watch_roots:
            raise ValueError("KSCOPE_PUBLIC=1 refuses --watch-root: a public serve reads no host file "
                             "that a person did not send")
        self.watch = _watch.WatchRegistry(roots=watch_roots, allow=allow_run)
        self.watch.start()
        # what agents do, for their person's open page (GET /api/activity, serve/activity.py)
        self.activity = _activity.Feed()
        # the import inbox: off unless KSCOPE_IMPORT_INBOX names a directory
        self.import_inbox = None
        _inbox = _import_ops.inbox_dir()
        if _inbox and allow_run and os.path.isdir(_inbox):
            self.import_inbox = _import_ops.Inbox(
                _inbox, root_work, self.internal_dispatch("import_binary",
                                                             "import-inbox"),
                dispatch_launch=self.internal_dispatch("import_launch",
                                                       "import-inbox"))
            self.import_inbox.start()
        self.people = self.usage = None
        from .. import items
        import weakref
        reference = weakref.ref(self)
        def forget(root):
            server = reference()
            if server is not None:
                server._forget_source_cache(root)
        items.on_forget_scope(forget)
        self._personal = None
        if personal_backend is not None:
            from .usage import WorkspaceUsage
            self.usage = WorkspaceUsage(self)
        elif retention == "personal":
            from .people import PersonalFront
            self.people = PersonalFront(self, self.people_dir)
            self.people.start()
        if handed_runs:
            # last: a resumed run dispatches like any request, so all of the above must exist
            threading.Thread(target=_run_pending.resume, daemon=True,
                             args=(self, handed_runs, _run_pending.WRITER.opening(self.data_dir)),
                             name="run-resume").start()
        # last, since nothing after it may refuse: this serve's pipeline primes may be queued for its
        # workspace until it closes (server_close). A serve counted open that then refused to start
        # would keep every later close of the workspace from closing it.
        from . import pipe_ops
        pipe_ops.serve_opened(self.workdir, self.data_dir)
        self._primes_open = True

    def _forget_source_cache(self, root):
        if root is not None and os.path.realpath(root) != os.path.realpath(self.data_dir):
            return
        self.subjects.forget()
        from . import mcp_pages
        # MCP pages go only with a deleted kernel or the whole workspace, because an erasure inside
        # living kernels (a run replacing its payload) removes nothing a reply shows
        if root is None:
            mcp_pages.forget_workspace(self, self.data_dir)
        else:
            mcp_pages.settle(self)
        for cache in (self.sources, self.cubins):
            for name, value in list(cache.items()):
                path = value if os.path.isabs(value) else os.path.join(self.workdir, value)
                if root is None or not os.path.isfile(path):
                    cache.pop(name, None)
        self.ops.clear()

    @property
    def data_dir(self) -> str:
        return self._root_data_dir

    @data_dir.setter
    def data_dir(self, value: str) -> None:
        self._root_data_dir = value

    @property
    def workdir(self) -> str:
        return self._root_workdir

    @workdir.setter
    def workdir(self, value: str) -> None:
        self._root_workdir = value

    @property
    def root_data_dir(self) -> str:
        return self.data_dir

    @property
    def root_workdir(self) -> str:
        return self.workdir

    def personal_settings(self) -> dict:
        """``retention.personal`` from the root's settings (ttl_hours, max_mib), read once and
        again after every settings save, so no request reads the file."""
        if self.person is not None and self.person.policy is not None:
            return dict(self.person.policy)
        from rsi_core import identity
        from . import retention as _ret
        path = os.path.join(self.root_data_dir, "settings.json")
        for _ in range(3):
            stamp = identity.file_sig(path)
            got = self.__dict__.get("_personal")
            if got is not None and self.__dict__.get("_personal_stamp") == stamp:
                return got
            policy, why = _ret.load(self.root_data_dir)
            if why:
                raise ValueError(f"the personal retention policy is unreadable: {why}")
            if identity.file_sig(path) == stamp:
                self._personal = dict(policy["personal"])
                self._personal_stamp = stamp
                return self._personal
        raise identity.Changing("the personal retention policy changed while it was read")

    def personal_client(self) -> bool:
        """A startup fact: this entire ordinary serve belongs to one expiring person."""
        return self.person is not None

    def workspace_report(self) -> Optional[dict]:
        """GET /api/status's ``workspace`` block: ``{policy, usage_bytes, max_mib, ttl_hours, full,
        age_s, shared, line}``. A person's backend says "personal", with its limit, its lifetime, its
        upkeep's ``results_hours`` (personal_upkeep.py) and its usage from the
        size rule (usage.py), and adds ``person``, ``last_activity`` and
        ``expires_at``, ``box_level``, how busy the box is as the front last told it (box_level.py), and
        ``person_cgroup``, whether it runs in a cgroup of its own (person_cgroups.joined).
        Every other serve says "shared": no limit and no lifetime (both null), never
        full, and the size usage.py:SharedUsage keeps, so no status call walks the workspace. The root
        of personal workspaces adds ``people``, the rule each person's own gets (``ttl_hours``,
        ``max_mib`` and ``results_hours``).
        ``age_s`` is how many seconds old the measured files are, and ``line`` says it all in the
        page's words. An ephemeral serve has none."""
        if self.person is not None:
            policy = self.personal_settings()
            ttl, limit = policy["ttl_hours"], policy["max_mib"]
            out = {"policy": "personal", **policy, **self.usage.report()}
            last = self.person.activity.get("last_activity")
            used = out["usage_bytes"]
            using = "" if used is None else f"; you are using {_mib(used / (1024 * 1024))}"
            full = (" It is full, so new builds, runs, captures and imports are refused until you "
                    "delete kernels you no longer need." if out["full"] else "")
            from . import likely, person_cgroups, person_view
            out.update(person=self.person.guest, last_activity=last, shared=False,
                       namespace_view={"on": person_view.inside()},
                       # the front's own setting, which a person's serve starts with: whether the front links
                       # people who are likely the same person (likely.py), for the release check to read
                       likely_pooling=likely.pooling(),
                       person_cgroup=person_cgroups.joined(),
                       box_level=box_level.current(),
                       expires_at=None if last is None else last + ttl * 3600,
                       line=f"Your work is kept {_hours(ttl)} after your last action, up to "
                            f"{_mib(limit)} of data{using}.{_upkeep_words(policy)}{full}")
            return out
        shared = self.__dict__.get("shared_usage")
        if shared is None:
            return None
        out = {"policy": "shared", "max_mib": None, "ttl_hours": None, **shared.report(), "shared": True}
        used = out["usage_bytes"]
        size = ("its size is being measured" if used is None
                else f"it holds {_mib(used / (1024 * 1024))}")
        line = f"You work in the shared workspace, which has no time or size limit; {size}."
        if getattr(self, "people", None) is not None:
            policy = self.personal_settings()
            line += (f" Each person's own workspace is kept {_hours(policy['ttl_hours'])} after their "
                     f"last action, up to {_mib(policy['max_mib'])} of data.{_upkeep_words(policy)}")
            out.update(personal_workspaces=True, person_cgroups=self.people.cgroups.status(),
                       box_level=self.people.level.level,
                       namespace_view=({"on": True} if (why := self.people.view_now()) is None
                                       else {"on": False, "why": why}),
                       people={key: policy.get(key) for key in
                               ("ttl_hours", "max_mib", "results_hours")})
        out["line"] = line
        return out

    def workspace_stamp(self, persons_page: bool) -> str:
        """The workspace's policy for index.html's ``data-kg-workspace``, so the page sizes its
        top-bar item from the first paint: ``personal:<max_mib>`` on a person's page, which their
        backend or the front that admitted them sends, and on any other ``shared:<magnitude>`` of
        its measured size (:func:`size_magnitude`), or ``shared`` before the first walk ends."""
        if persons_page or self.person is not None:
            return "personal:%d" % self.personal_settings()["max_mib"]
        shared = self.__dict__.get("shared_usage")
        used = shared.report(ask=False)["usage_bytes"] if shared is not None else None
        return "shared" if used is None else "shared:" + size_magnitude(used)

    def subjects_payload(self) -> dict:
        """The catalog listing, for mcp_binding.py's list_kernels and list_projects, which call it
        here until that file asks ``self.subjects`` itself."""
        return self.subjects.subjects_payload()

    _UNSET = object()

    @staticmethod
    def _bkey(boundary: Optional[str] = None) -> str:
        """The gpu_type_by_boundary key: the name, or "" for the single-boundary path."""
        return boundary or ""

    def boundary_for(self, body) -> Optional[str]:
        """The request's own `boundary`, else the boundary KSCOPE_BOUNDARY_BY_ARCH gives the
        request's own `arch`, else the serve's default. Only the body decides, never the kernel's
        recorded arch, which a recompile can change while the request waits, so every call for
        one request names one boundary. A request with no `arch` (a run
        of a built kernel, inline source, a queue cancel) keeps the default, the box whose queue
        /api/status shows."""
        b = body.get("boundary") if isinstance(body, dict) else None
        if isinstance(b, str) and b:
            return b
        by_arch = getattr(self, "boundary_by_arch", None)    # a test stub may lack it
        arch = canonical_arch(body.get("arch"), alias=True) if isinstance(body, dict) else None
        if not by_arch or arch is None:
            return self.default_boundary
        return by_arch.get(arch) or by_arch.get("*") or self.default_boundary

    def gpu_type_for(self, boundary: Optional[str]) -> Optional[str]:
        return self.gpu_type_by_boundary.get(self._bkey(boundary))

    def boundary_status(self) -> dict:
        """The registry and the current choice, for status, /api/boundary and settings."""
        reg = _mcp.boundaries()
        # a boundary URL may be signed or carry a token
        from rsi_core.distribution import CUDA_ONLY_REASON, cuda_only
        targets = compile_arches()
        return redact_urls({
            "default_boundary": self.default_boundary, "boundaries": reg.get("boundaries") or [],
            **({"boundaries_error": reg["error"]}
               if reg.get("error") else {}),
            "boundaries_path": reg.get("path"),
            "gpu_type_by_boundary": dict(self.gpu_type_by_boundary),
            "compile_only_arch": self.compile_only_arch,
            "compile_arches": targets, "cuda_only_arches": [a for a in targets if cuda_only(a)],
            "cuda_only_reason": CUDA_ONLY_REASON})

    def _take_serve_arch(self) -> None:
        """The arch of the GPU this serve's boundary runs, from the cached catalog, else sm_89 (said on
        stderr), which ``_arch_fallback`` marks until the catalog answers (arch_from_catalog)."""
        from ..arch_resolve import serve_arch
        arch = serve_arch(self.default_boundary, self.gpu_type, fallback=False)
        self._arch_fallback = arch is None
        self.arch = arch or serve_arch(self.default_boundary, self.gpu_type)

    def arch_from_catalog(self, live: bool = False) -> None:
        """A serve that fell back to sm_89 for want of a catalog takes its GPU's arch once the catalog
        answers, so its zygote warms that arch in place of sm_89 (1,416,586 kB and 6.9 s of warm-up for
        an arch the box may lack, measured for sm_89). The cached catalog is read first,
        and with ``live`` and no answer there KernelBox is asked and the cache read again (the start's
        dump-lane warm-up does so, on its own thread, before the zygote starts). The arch is taken under
        settings_lock, and only while the boundary and GPU it was read for are still the serve's. It changes
        nothing once the arch is the GPU's or was given, and raises nothing."""
        if not getattr(self, "_arch_fallback", False):
            return
        try:
            from ..arch_resolve import serve_arch
            asked = (self.default_boundary, self.gpu_type)
            arch = serve_arch(*asked, fallback=False, announce=False)
            if arch is None and live:
                from .. import kbox_client
                kbox_client.probe()
                arch = serve_arch(*asked, fallback=False, announce=False)
            if arch is None:
                return
            with self.settings_lock:
                if self._arch_fallback and (self.default_boundary, self.gpu_type) == asked:
                    self.arch, self._arch_fallback = arch, False
        except Exception:                       # noqa: BLE001 - the catalog stays unread: the fallback stays
            return

    def apply_compile_only(self) -> None:
        """Compile only makes the boundary absent for this process, in its own words: every
        GPU path already fails closed on that.  Each worker applies its op's copy.  While
        several serves in one process hold it, the last one to apply it gives the words."""
        _settle_compile_only(self, bool(self.compile_only_arch))

    def _keep_warm_pool_now(self) -> KeepWarmPool:
        """keep_warm_pool, for a caller that holds settings_lock."""
        return KeepWarmPool(self.default_boundary, self._selected_boundary(self.default_boundary),
                            self.gpu_type, self.gpu_keep_warm_s)

    def keep_warm_pool(self) -> KeepWarmPool:
        """The pool a chosen window lives on: the default GPU on the saved default boundary, by
        name (with none saved, the one this process selects; None: the single-boundary path).
        Every keep-warm call is pinned to it with ``using``, so none follows a selection made
        elsewhere in the process.  Read in one hold of settings_lock, as update_settings writes
        it, so it is what one save left, never half of a move (no caller holds that lock)."""
        with self.settings_lock:
            return self._keep_warm_pool_now()

    def _gpu_warm(self, action: str, pool: KeepWarmPool) -> dict:
        """One push to ``pool``, pinned to its boundary: "set" its window, or "reset" it to the
        boundary's own window, which a chosen one otherwise outlives until a KernelBox deploy.
        Advisory: a failure is the reply, never raised.  The caller holds gpu_warm_lock."""
        from .. import kbox_client
        try:
            with _mcp.using(pool.boundary or _mcp.UNNAMED):
                if action == "set":
                    return kbox_client.gpu_warm("set", keep_warm_s=pool.keep_warm_s,
                                                gpu_type=pool.gpu_type, posture=_mcp.posture(),
                                                timeout_s=8.0)
                return kbox_client.gpu_warm("reset", gpu_type=pool.gpu_type,
                                            posture=_mcp.posture(), timeout_s=8.0)
        except kbox_client.KboxMcpError as e:
            return {"ok": False, "stage": e.stage, "error": str(e), "hint": getattr(e, "hint", None)}
        except Exception as e:                           # never on the request path
            return {"ok": False, "stage": "apply", "error": f"{type(e).__name__}: {e}"}

    def _push_to_the_window_pool(self, action: str, pool: KeepWarmPool) -> dict:
        """_gpu_warm to the pool the window lives on, kept as the last push for status."""
        res = self._gpu_warm(action, pool)
        res["keep_warm_s"] = pool.keep_warm_s
        res["at"] = time.time()
        self.gpu_warm_last = res
        return res

    def apply_gpu_keep_warm(self) -> dict:
        """Push the chosen keep-warm window to the pool it lives on now (keep_warm_pool): the
        keep-warm thread's push, at boot and after the boundary restarts.  Serialized with every
        save's push, and the pool is read inside the lock, so it is always the newest one."""
        with self.gpu_warm_lock:
            pool = self.keep_warm_pool()
            if pool.keep_warm_s is None:
                return {"ok": True, "skipped": "no keep-warm setting chosen"}
            return self._push_to_the_window_pool("set", pool)

    def push_saved_keep_warm(self, saved: KeepWarmSave, *, moved: bool,
                             window_saved: bool) -> Optional[dict]:
        """Carry one save to the pools, from the pair it read and wrote (``saved``).  A move of
        the default GPU or boundary (``moved``) sets a chosen window on the new pool, and a save
        of the window (``window_saved``) sets it there, or resets that pool for a window saved
        back to the default.  The pool the window was on before is reset first when the save
        left it: for a move to another GPU on the same KernelBox (resolved boundaries compared,
        so saving the boundary the process already selected counts as the same one), or for any
        move that also clears the window.  A move to another boundary that keeps the window
        leaves the old boundary's pool as it is.
        Each pool takes the pushes of the last save that pushes to it: a push held up behind a
        later save's push to the same pool does nothing, since that save pushes what the pool
        should be now (a held reset would erase the window a later save put back).  So the
        pool holding the window is always reset by the last save that left it or cleared it.
        Returns the push to the window's pool, or None when this save makes none."""
        before, after = saved.before, saved.after
        held = before.keep_warm_s is not None and before.key != after.key
        left = before if held and (before.boundary == after.boundary
                                   or after.keep_warm_s is None) else None
        action = ("set" if after.keep_warm_s is not None and (moved or window_saved)
                  else "reset" if window_saved else None)
        if left is None and action is None:
            return None
        with self.settings_lock:
            for pool in (left, after if action else None):
                if pool is not None:
                    self._pool_pushed_by[pool.key] = max(self._pool_pushed_by.get(pool.key, 0),
                                                         saved.number)
        res = None
        with self.gpu_warm_lock:
            if left is not None and not self._pushed_since(left, saved.number):
                self._gpu_warm("reset", left)            # advisory: the move stands
            if action is not None:
                res = ({"ok": True, "skipped": "a later save has pushed to this pool"}
                       if self._pushed_since(after, saved.number)
                       else self._push_to_the_window_pool(action, after))
        return res

    def _pushed_since(self, pool: KeepWarmPool, number: int) -> bool:
        """Whether a save numbered after ``number`` pushes to ``pool`` too."""
        with self.settings_lock:
            return self._pool_pushed_by.get(pool.key, 0) > number

    GPU_WARM_POLL_S = 60.0

    def _gpu_warm_loop(self) -> None:
        """Keep the chosen window in force on its pool (keep_warm_pool): update_autoscaler lasts
        only until the next KernelBox deploy, so re-apply whenever that boundary's
        ``started_at`` changes.  The first pass is the boot's push."""
        first = True
        while not self._gpu_warm_stop.wait(0.0 if first else self.GPU_WARM_POLL_S):
            if self.gpu_keep_warm_s is None:
                first = False
                continue                       # nothing chosen: push nothing
            started = None
            try:
                with _mcp.using(self.keep_warm_pool().boundary or _mcp.UNNAMED):
                    st = _mcp.call("server_status", {}, timeout_s=8.0)
                if isinstance(st, dict):
                    started = st.get("started_at")
            except Exception:
                started = None
            if not first:
                if started is None:
                    continue                   # cannot tell: try again later
                if started == self._gpu_warm_boundary_start:
                    continue                   # same boundary, window stands
            res = self.apply_gpu_keep_warm()
            first = False
            if res.get("ok"):
                self._gpu_warm_boundary_start = started

    def _write_settings_file(self, settings: dict) -> None:
        """Write settings.json atomically; the file is the record.
        The caller holds settings_lock."""
        # flushed: a person's choices, which nothing makes again, written only when they change
        atomic_write_json(os.path.join(self.root_data_dir, "settings.json"), settings, indent=1,
                          sort_keys=True)

    def _numbered_save(self, before: KeepWarmPool) -> KeepWarmSave:
        """This save's number and its pool before and now.  The caller holds settings_lock."""
        self._saves += 1
        return KeepWarmSave(self._saves, before, self._keep_warm_pool_now())

    def save_keep_warm(self, gpu_keep_warm_s: Optional[int]) -> KeepWarmSave:
        """Persist the keep-warm window and only that key, then publish it, both under one hold of
        settings_lock so overlapping saves leave the file and the live value the same: a save of
        the window alone, and the boot's move of a stored window past the maximum.
        update_settings would also write this serve's GPU types from memory, which hold a one-off
        --gpu-type, so one ``serve --gpu-type H100`` would make H100 the saved default.  Returns
        the save, as update_settings does."""
        from ..items.workspace_records import settings_guard
        with self.settings_lock, settings_guard(self.root_data_dir):
            before = self._keep_warm_pool_now()
            settings = _settings_to_change(self.root_data_dir)
            settings["schema"] = _SETTINGS_SCHEMA
            _put(settings, "gpu_keep_warm_s", gpu_keep_warm_s)
            self._write_settings_file(settings)
            self.gpu_keep_warm_s = gpu_keep_warm_s
            self._idle_hint = time.monotonic()
            saved = self._numbered_save(before)
        if getattr(self, "people", None) is not None:
            self.people.policy_changed()          # people's serves take the new window too
        return saved

    def update_settings(self, *, gpu_type=_UNSET,
                        gpu_keep_warm_s=_UNSET, verify_mode=_UNSET, trust_local_python=_UNSET,
                        default_boundary=_UNSET, compile_only_arch=_UNSET,
                        history_merge_builds_min=_UNSET, keep_previous_h5=_UNSET,
                        keep_previous_h5_max=_UNSET, saved_outputs=_UNSET,
                        sched_default=_UNSET, library_depth=_UNSET, library_text_owner_only=_UNSET,
                        retention=_UNSET, retention_by_person: bool = False,
                        server_values=_UNSET, boundary=None, replace_unreadable: bool = False) -> KeepWarmSave:
        """Persist settings.json: only the keywords passed are touched, None clears one.
        ``retention`` is a change merged into the stored policy (lineinfo_split/retention.py:merged). It is
        written only when the caller says it is a person's (``retention_by_person``): the settings route and
        workspaces say so for a request that did not come over /mcp, and the root's push to a person's serve
        always does. Every other write, whatever it changes, refuses before anything is written, so no MCP
        route reaches the policy (serve/retention.py:MCP_REFUSAL).
        ``gpu_type`` is saved for ``boundary`` (None: the default boundary after this call).
        ``server_values`` is a person's serve's record of the server's own capped values
        (personal_backend.py:keep_cheaper), which nothing here reads.
        Under settings_lock; disk first, live state only on success.  Returns the save: the
        keep-warm pool before and after it, both read in the same hold of the lock, so the caller
        pushes the move this save made and never another save's (push_saved_keep_warm).
        A settings.json that does not read as a JSON object refuses the save and stays as it is
        (:func:`_settings_to_change`), but for the root's push to a person's serve
        (``replace_unreadable``), which writes that serve's settings from the root's as its next start
        would (personal_backend.py:apply_settings, _bootstrap)."""
        from ..items.workspace_records import settings_guard
        if retention is not self._UNSET and not retention_by_person:
            from . import retention as _ret
            raise _ret.PolicyRefused(_ret.MCP_REFUSAL)
        with self.settings_lock, settings_guard(self.root_data_dir):
            before = self._keep_warm_pool_now()
            try:
                settings = _settings_to_change(self.root_data_dir)
            except SettingsUnreadable as e:
                if replace_unreadable:
                    settings = {}
                elif self.person is not None:
                    # a person cannot fix this workspace's file, but the server's settings write it again
                    raise SettingsUnreadable(
                        "this workspace's settings.json does not read as a JSON object, so nothing was saved. It is "
                        "written again from the server's settings at the owner's next change to them, or at this "
                        "workspace's next start, once it has been idle for 15 minutes") from e
                else:
                    raise
            settings["schema"] = _SETTINGS_SCHEMA
            new_default_b = self.default_boundary
            if default_boundary is not self._UNSET:
                new_default_b = default_boundary or None
                _put(settings, "default_boundary", new_default_b)
            by_b = dict(self.gpu_type_by_boundary)
            if gpu_type is not self._UNSET:
                # "" is the single-boundary entry, explicitly
                key = self._bkey(boundary) if boundary is not None else self._bkey(new_default_b)
                _put(by_b, key, gpu_type or None)
            _put(settings, "gpu_type_by_boundary", by_b or None)
            new_gt = by_b.get(self._bkey(new_default_b))
            _put(settings, "default_gpu_type", new_gt or None)
            if gpu_keep_warm_s is not self._UNSET:
                _put(settings, "gpu_keep_warm_s",
                     None if gpu_keep_warm_s is None else int(gpu_keep_warm_s))
            new_verify_mode = self.verify_mode
            if verify_mode is not self._UNSET:
                _put(settings, "verify_mode",
                     None if verify_mode is None else _coerce_verify_mode(verify_mode))
                new_verify_mode = settings.get("verify_mode", "full")
            if trust_local_python is not self._UNSET:
                _put(settings, "trust_local_python",
                     None if trust_local_python is None else str(trust_local_python))
            if compile_only_arch is not self._UNSET:
                compile_only_arch = canonical_compile_arch(compile_only_arch)
                _put(settings, "compile_only_arch", compile_only_arch)
            if history_merge_builds_min is not self._UNSET:
                # read per op from the file: no live copy to flip
                from . import history_merge as _hmerge
                _put(settings, _hmerge.SETTING, None if history_merge_builds_min is None
                     else _hmerge.coerce(history_merge_builds_min))
            if keep_previous_h5 is not self._UNSET:
                # read per run from the file, as the merge window
                from . import run_h5 as _run_h5
                _put(settings, _run_h5.KEEP_PREVIOUS_SETTING, None if keep_previous_h5 is None
                     else _run_h5.coerce_keep_previous(keep_previous_h5))
            if keep_previous_h5_max is not self._UNSET:
                from . import run_h5 as _run_h5
                _put(settings, _run_h5.KEEP_PREVIOUS_MAX_SETTING, None if keep_previous_h5_max is None
                     else _run_h5.coerce_keep_previous_max(keep_previous_h5_max))
            if saved_outputs is not self._UNSET:
                from . import run_h5 as _run_h5
                _put(settings, _run_h5.SAVED_OUTPUTS_SETTING, None if saved_outputs is None
                     else _run_h5.coerce_saved_outputs(saved_outputs))
            # both read per op from the file (library_sources.depth, .owner_only)
            from .. import library_sources as _libsrc
            if library_depth is not self._UNSET:
                _put(settings, _libsrc.DEPTH_SETTING, None if library_depth is None
                     else _libsrc.coerce_depth(library_depth))
            if library_text_owner_only is not self._UNSET:
                # an empty list is a choice (every root shown); only null goes back to the default
                _put(settings, _libsrc.OWNER_ONLY_SETTING, None if library_text_owner_only is None
                     else _libsrc.coerce_owner_only(library_text_owner_only))
            if sched_default is not self._UNSET:
                # read per op from the file, as the merge window; coerced again, so no caller can
                # persist a value the op path would refuse
                from . import sched_setting as _sched
                _put(settings, _sched.SETTING, _sched.coerce(sched_default))
            if retention is not self._UNSET:
                # a change, merged here under the lock so two writers never drop each other's
                # keys; read per run from the file
                from . import retention as _ret
                if retention is not None:
                    old = settings.get(_ret.SETTING)
                    retention = _ret.merged(old if isinstance(old, dict) else {}, retention)
                    _ret.coerce(retention)
                _put(settings, _ret.SETTING, retention or None)
            if server_values is not self._UNSET:
                _put(settings, "server_values", server_values)
            self._write_settings_file(settings)
            if retention is not self._UNSET:
                self._personal = None             # read again at its next use
            self.verify_mode = new_verify_mode
            self.gpu_type_by_boundary = by_b
            if default_boundary is not self._UNSET:
                self.default_boundary = new_default_b
                _mcp.set_default_boundary(new_default_b)
            old_gt = self.gpu_type
            self.gpu_type = new_gt or None
            if not getattr(self, "_arch_given", True) and (
                    default_boundary is not self._UNSET
                    or self.gpu_type != old_gt):
                self._take_serve_arch()
            if gpu_keep_warm_s is not self._UNSET:
                self.gpu_keep_warm_s = None if gpu_keep_warm_s is None else int(gpu_keep_warm_s)
            if compile_only_arch is not self._UNSET:
                self.compile_only_arch = compile_only_arch
                self.apply_compile_only()
            if trust_local_python is not self._UNSET:
                # re-applies the operator env override: a POST never relaxes it
                self.trust_local_python = ("never" if self.public
                                           else providers.resolve_trust(trust_local_python))
            self._idle_hint = time.monotonic()
            saved = self._numbered_save(before)
        if getattr(self, "people", None) is not None:
            self.people.policy_changed()
        if retention is not self._UNSET:
            usage = self.__dict__.get("usage")
            if usage is not None:
                usage.policy_changed()
        return saved

    # socketserver's default backlog of 5 dropped SYNs in a page load's burst of connects
    # (40 concurrent: 45 ListenOverflows, 1.03 s connects); clients then wait out their
    # own backoff for a request the server never saw.
    request_queue_size = 128

    def get_request(self):
        """Bound header and body reads, so an idle client cannot hold a handler thread."""
        sock, addr = super().get_request()
        sock.settimeout(30.0)
        # Keyed by fd: socket.socket has __slots__, so an attribute would silently record
        # nothing.  Popped by the connection's first request, dropped on close.
        try:
            with self._accept_lock:
                self._accept_at[sock.fileno()] = time.monotonic()
        except Exception:
            pass
        return sock, addr

    def process_request(self, request, client_address):
        """Record the connection before its thread starts, so server_close cannot miss it, and
        refuse one that arrives after server_close began."""
        cv = self.__dict__.get("_conns_cv")
        if cv is not None:
            with cv:
                closed = self._conns_closed
                if not closed:
                    self._live_conns.add(request)
            if closed:
                self.shutdown_request(request)
                return
        super().process_request(request, client_address)

    def shutdown_request(self, request):
        try:
            fd = request.fileno()
        except Exception:
            fd = None
        if fd is not None and fd >= 0:
            with self._accept_lock:
                self._accept_at.pop(fd, None)
        cv = self.__dict__.get("_conns_cv")
        if cv is not None:
            # out of the set before the socket closes, so _shut_connections, which shuts
            # sockets while it holds this lock, never shuts a closed socket's reused fd
            with cv:
                self._live_conns.discard(request)
                cv.notify_all()
        super().shutdown_request(request)

    def _shut_connections(self) -> None:
        """Refuse new connections and end the open ones.  A keep-alive thread waits in its read
        for the next request up to the 30 s socket timeout (get_request), and shutdown ends
        that read at once, so a closed serve no longer answers a page's polls."""
        cv = self.__dict__.get("_conns_cv")
        if cv is None:
            return
        with cv:
            self._conns_closed = True
            for sock in list(self._live_conns):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def _join_connections(self, timeout: float) -> int:
        """Wait up to ``timeout`` s for every request thread to finish; the number still open.
        A thread inside an op finishes that op first, and only its reply is lost."""
        cv = self.__dict__.get("_conns_cv")
        if cv is None:
            return 0
        with cv:
            cv.wait_for(lambda: not self._live_conns, timeout=max(0.0, timeout))
            return len(self._live_conns)

    def accept_stamp(self, sock):
        """This connection's accept time, once; None afterwards."""
        try:
            fd = sock.fileno()
        except Exception:
            return None
        if fd < 0:
            return None
        with self._accept_lock:
            return self._accept_at.pop(fd, None)

    _OP_LOG_ERROR_CHARS = 400

    def log_op(self, rec: dict, payload=None, http: int = 200) -> None:
        """Append to the recent-operation log; a failure's record carries its code and
        (cut) error, so an agent sees why without re-running it."""
        rec["time"] = utc_stamp()
        rec["seq"] = next(_OP_SEQ)            # unique in this process: a status sampler's key
        self.log_op_failure(rec, payload, http)
        self.ops.append(rec)

    def ops_here(self) -> list:
        return list(self.ops)

    def log_op_failure(self, rec: dict, payload, http: int = 200) -> None:
        if not isinstance(payload, dict) or payload.get("ok") is not False:
            return
        p = _failed_runs.answered(http, payload, str(rec.get("op") or "the operation"))
        if p.get("code"):
            rec.setdefault("code", p["code"])
        if rec.get("op") == "guest_build":
            rec.pop("trace", None)             # by its code alone: a visitor's failure may quote their source
            return
        err = _failed_runs.error_text(p.get("error"))
        if err:
            err = " ".join(err.split())
            n = self._OP_LOG_ERROR_CHARS
            rec.setdefault("error", err if len(err) <= n else err[:n - 1] + "…")

    def note_failed_run(self, op_name: str, body, payload, actor: str,
                        http: int = 200, log_rec: Optional[dict] = None) -> Optional[str]:
        """Journal a run that failed before anything was stored (serve/failed_runs.py), so
        ``runs`` lists it -> its id, also set on ``log_rec`` as ``failure_id``.  Advisory. A preview and a
        ktime check launch nothing, so neither is a run, whatever stage refused it."""
        if not _failed_runs.is_failed_run(op_name, payload) \
                or (isinstance(body, dict) and (body.get("dry_run")
                                                or (op_name == "ktime" and ktime_check_asked(body)))):
            return None
        if payload.get("retry_after_patch") is True:
            return None  # provisional: patch_wait.await_patch journals the end
        try:
            answered = _failed_runs.answered(http, payload, op_name)
            row = _failed_runs.row_for(op_name, body, answered, actor=actor)
            if not _journal_held(self.data_dir, row, answered):
                return None
        except Exception as e:                      # advisory
            print(f"[serve] failed-run journal not written: "
                  f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return None
        if isinstance(log_rec, dict):
            log_rec["failure_id"] = row["id"]
        return row["id"]

    # The request register.  A lane shows busy only at the end of a long admission path
    # (gates, lane locks, capacity, a lazy verify, the history read), so every request is
    # registered the moment it is read, before any lock, and names its own wait as it
    # moves; otherwise the UI would read its absence as "not sent yet".  A plain dict under
    # its own short lock: status never waits on op work.
    ADMIT_READ = "the server has the request"

    def admit(self, op_name: str, body, actor: str = "unknown",
              accept_ms: int = 0, req_id: Optional[str] = None,
              cancel_id: Optional[str] = None) -> dict:
        """Register a request just read off the socket -> its record.  ``req_id`` is echoed
        so a client can find its own row; a ``cancel_id`` already cancelled for this actor
        marks it ``cancel_refused``."""
        name = None
        if isinstance(body, dict) and isinstance(body.get("name"), str):
            name = body["name"]
        now = time.monotonic()
        with self._pending_lock:
            self._pending_seq += 1
            rec = {"id": self._pending_seq, "op": op_name, "name": name,
                   "actor": actor, "t0": now, "t_stage": now,
                   "stage": self.ADMIT_READ, "lane": None, "blocked_by": None,
                   "accept_ms": int(max(0, accept_ms)), "req_id": req_id, "cancel_id": cancel_id}
            self._pending[rec["id"]] = rec
            if cancel_id is not None:
                key = (actor, cancel_id)
                self._tombstones_expire_locked(now)
                if key in self._tombstones:
                    rec["cancel_refused"] = True
                self._by_cancel_id.setdefault(key, {})[rec["id"]] = rec
        return rec

    def _tombstones_expire_locked(self, now: float) -> None:
        for key in [k for k, t in self._tombstones.items() if now - t > _TOMBSTONE_TTL_S]:
            self._tombstones.pop(key, None)

    def _tombstone_locked(self, key: tuple, now: float) -> bool:
        """Record ``key`` as cancelled; False when the actor's cap is full (nothing is
        evicted early, so this cancel promises nothing).  Caller holds _pending_lock."""
        self._tombstones_expire_locked(now)
        if key in self._tombstones:
            return True
        mine = sum(1 for k in self._tombstones if k[0] == key[0])
        if mine >= _TOMBSTONE_PER_ACTOR:
            return False
        self._tombstones[key] = now
        return True

    def admit_stage(self, rec: Optional[dict], stage: str,
                    lane: Optional[str] = None, blocked_by: Optional[dict] = None) -> None:
        """Name what this request waits for.  ``blocked_by`` is only ever something
        observed holding what we want, never inferred."""
        if not rec:
            return
        with self._pending_lock:
            rec["stage"] = stage
            rec["t_stage"] = time.monotonic()
            if lane is not None:
                rec["lane"] = lane
                # a project build posts no `name`; the lane key is the first thing naming it
                if rec.get("name") is None:
                    rec["name"] = _lane_artifact(lane) or lane
            rec["blocked_by"] = blocked_by

    def admit_start(self, rec: Optional[dict]) -> bool:
        """A serve-process op is about to run: False when its cancel_id was
        cancelled.  One hold of _pending_lock, so a cancel by id either refuses it here or
        sees it running."""
        if not rec:
            return True
        with self._pending_lock:
            if rec.get("cancelled_by_id"):
                return False
            rec["stage"] = "running"
            rec["started"] = True
            rec["t_stage"] = time.monotonic()
            rec["blocked_by"] = None
            return True

    def admit_started(self, rec: Optional[dict]) -> None:
        """This request has its lane and its capacity slot: it waits behind nothing more of its serve's."""
        if not rec:
            return
        with self._pending_lock:
            rec["started"] = True

    def admit_done(self, rec: Optional[dict]) -> None:
        if not rec:
            return
        with self._pending_lock:
            self._pending.pop(rec["id"], None)
            cid = rec.get("cancel_id")
            if cid is not None:
                key = (rec.get("actor"), cid)
                recs = self._by_cancel_id.get(key)
                if recs is not None:
                    recs.pop(rec["id"], None)
                    if not recs:
                        self._by_cancel_id.pop(key, None)

    def activity_phases(self) -> list:
        """What each op the personal front follows does or waits on now: its activity id and one word
        (activity_log.phase_of), the newest activity_log.FACTS_MAX of them, for the owner's live view."""
        from .activity_log import FACTS_MAX, phase_of
        with self._pending_lock:
            rows = [dict(r) for r in self._pending.values() if r.get("activity_id")]
        return [{"id": r["activity_id"], "phase": phase_of(r)} for r in rows[-FACTS_MAX:]]

    def pending_status(self) -> list:
        """One row per request the server holds, oldest first."""
        from .run_pending import gpu_wait_of, line_wait_of
        now = time.monotonic()
        with self._pending_lock:
            snap = [dict(r) for r in self._pending.values()]
        rows = []
        for r in sorted(snap, key=lambda x: x["t0"]):
            row = {"op": r["op"], "name": r["name"], "actor": r["actor"],
                   "lane": r["lane"], "stage": r["stage"],
                   "elapsed_ms": int(max(0.0, now - r["t0"]) * 1000),
                   "stage_ms": int(max(0.0, now - r["t_stage"]) * 1000)}
            if r.get("req_id"):
                row["req_id"] = r["req_id"]
            if r.get("blocked_by"):
                row["blocked_by"] = r["blocked_by"]
            if r.get("progress"):
                row["progress"] = _progress_view({"progress": r["progress"]})
            if r.get("accept_ms"):
                # non-zero: the server was slow to pick the request up, not the op slow
                row["accept_ms"] = r["accept_ms"]
            gpu_wait = gpu_wait_of(r.get("batch"), now)
            if gpu_wait is not None:
                row["gpu_wait"] = gpu_wait      # Modal has given its run no GPU yet
            line = line_wait_of(r, now)
            if line is not None:
                # its GPU call waits for a place in the GPU line for all people: the stage says so, which the
                # page's busy line shows (webui/outputpane.js busyStageOf, livestatus.js probeWait)
                row["stage"] = line["words"]
                row["line_wait"] = {"runs": line["runs"], "waited_s": line["waited_s"]}
            batch_status = (r.get("batch") or {}).get("status")
            if isinstance(batch_status, str):
                # KernelBox's word for its run: "queued" waits in KernelBox's own GPU line, so the
                # page's probe asks the queue what is ahead of it (livestatus.js probeWait)
                row["batch_status"] = batch_status
            rows.append(row)
        return rows

    def line_waits(self, actor) -> list:
        """``actor``'s own requests whose GPU call waits for a place in the GPU line for all people
        (kbox_client.waiting_for_a_place), oldest first: each its op, kernel, the runs in the line, the seconds it
        waited and the cancel id that stops it (``cancel_by_id`` takes only the actor's own). KernelBox has no
        row for such a call, so the GPU chip's queue shows these beside KernelBox's (gpu_queue_ops). Nobody
        and the shared public principal own none, as no queue row is theirs either (gpu_queue_ops.queue_client)."""
        from .principal import person_of
        from .run_pending import line_wait_of
        if person_of(actor) is None or actor == "human:public":
            return []
        now = time.monotonic()
        with self._pending_lock:
            snap = [dict(r) for r in self._pending.values() if r.get("actor") == actor and r.get("line_wait")]
        rows = []
        for r in sorted(snap, key=lambda x: x["t0"]):
            line = line_wait_of(r, now)
            if line is not None:
                rows.append({"op": r["op"], "name": r["name"], "runs": line["runs"],
                             "waited_s": line["waited_s"], "cancel_id": r.get("cancel_id")})
        return rows

    _IDLE_FLUSH_S = 60.0

    # the first background retention run waits this long after start (a deploy's boot work first)
    _RETENTION_FIRST_S = 600.0
    # the serve answers the front's upkeep ask within this, saying "running" for an upkeep still under way
    # (upkeep_for_front), well inside the front's own wait for the answer (people.py:UPKEEP_WAIT_S)
    _UPKEEP_ANSWER_S = 90.0
    # the upkeep waits this long for the exclusive side of the op gate, which an op under way or a store import
    # holds off, and then answers skipped (_gated_upkeep)
    _UPKEEP_GATE_S = 30.0
    # the serve's own exit, on its front's closed channel or a stop, waits this long for an upkeep under way to
    # end, well inside the wait of an owner's hold (people.py:UPKEEP_WAIT_S) (personal_backend.py:stopper)
    _UPKEEP_STOP_S = 90.0

    # the share-link store's sweep (lineinfo_split/share_store.py): at start, then once a day
    _SHARE_SWEEP_EVERY_S = 86400.0

    # how long server_close waits for the background threads it stopped to end, and then as long
    # again for its request threads, so a close takes up to twice this
    _CLOSE_JOIN_S = 3.0
    # how long it then waits, in all, for the run record writer: its pass under way, and every record
    # write to this serve's store still under way (run_pending.close_jobs)
    _CLOSE_RECORDS_S = 2.0

    def start_share_sweep(self) -> None:
        """Sweep the share store at start and then daily on a thread of this serve, so a quiet
        store still drops the links past their 7 days and their creator records."""
        self._share_sweep_stop = threading.Event()
        self._share_swept = threading.Event()
        self._share_sweep_thread = threading.Thread(target=self._share_sweep_loop, daemon=True,
                                                    name="share-sweep")
        self._share_sweep_thread.start()

    def _share_sweep_loop(self) -> None:
        from .share_ops import sweep_store
        wait = 0.0
        while not self._share_sweep_stop.wait(wait):
            wait = self._SHARE_SWEEP_EVERY_S
            try:
                sweep_store()
            except Exception as e:                   # noqa: BLE001 — said on stderr, retried
                print(f"[share sweep] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            finally:
                self._share_swept.set()

    def workspace_class(self) -> str:
        """The class of this serve's workspace for the workspace rules (retention.rules): a person's
        backend's is ``personal``, every other serve's ``shared``."""
        return "personal" if self.person is not None else "shared"

    def _rules_pass(self, pol: dict) -> None:
        """One pass of the workspace rules (serve/space_rules.py) over this serve's workspace, with
        its class's settings: a plan in mode preview, a plan and its removals in mode on, and in mode
        off only a note that they are off. Switching the class's mode from on, or a release's drain,
        stops a pass between two kernels, its plan included."""
        from . import drain as _drain, retention as _ret, space_rules
        cls = self.workspace_class()
        rules = space_rules.settings(pol, cls)
        if rules["mode"] == "off":
            space_rules.note_off(self.root_data_dir, rules)
            return

        def still_on() -> bool:
            # the pass goes on only while its class removes the parts it removed when it began: switching mode on to
            # preview, or plan_inputs to preview, stops it (a changed idle time or setting within a part does not)
            now = space_rules.settings(_ret.load(self.root_data_dir)[0], cls)
            return (space_rules.acts(now) and space_rules.scope(now) == space_rules.scope(rules)
                    and not _drain.draining(self.workdir))
        space_rules.run(self.root_data_dir, self.root_workdir, rules, apply_it=True, still_on=still_on,
                        stopping=lambda: _drain.draining(self.workdir),
                        next_ns=time.time_ns() + int(float(pol["interval_minutes"]) * 60e9))

    def _upkeep_on(self, policy: dict) -> bool:
        """Whether this is a person's serve and ``policy`` turns their workspace upkeep
        (serve/personal_upkeep.py) on."""
        from . import personal_upkeep
        return self.person is not None and personal_upkeep.on(policy)

    def _personal_upkeep(self, policy: dict) -> dict:
        """One upkeep of a person's workspace (serve/personal_upkeep.py:run) by ``policy``, the front's
        ``retention.personal``, after which the size rule measures it again. The caller holds its gates
        (_gated_upkeep)."""
        from . import personal_upkeep
        got = personal_upkeep.run(self.data_dir, self.workdir, policy)
        if got.get("kept_unsure"):
            print(f"[upkeep] kept {got['kept_unsure']} item(s) it could not judge (no time, an unreadable "
                  f"document or owner, or a plan it could not read whole)", file=sys.stderr, flush=True)
        self.usage.note(())
        return got

    def upkeep_for_front(self, policy: dict) -> dict:
        """The upkeep the front asks of a person's serve over its control channel, the only way it runs: just
        before an idle stop and after a quiet start, so never while the serve serves its person
        (serve/people_backends.py:_ask_upkeep), by ``policy``, the upkeep's part of the front's
        ``retention.personal`` now (personal_upkeep.py:policy_of), so a change the owner made since the person's
        last request already counts. One upkeep runs at a time, on a thread of its own, and an ask while one is
        under way waits for that one. The answer comes within _UPKEEP_ANSWER_S, so the front need not give up on
        the channel while the upkeep deletes: ``running`` while it is still under way, which the front's idle
        stops and its memory relief wait for (personal_backend.py:stop_would_lose), or else what it did with the
        ``policy`` it ran by. An owner's hold, and the serve's own exit when its front closes the channel (an
        ask that timed out), wait for the pass too, for _UPKEEP_STOP_S at most (personal_backend.py:stopper).
        Always a dict, as the front reads a missing answer as none: ``next_due`` None when the upkeep is off,
        ``skipped`` with no ``next_due`` when a gate held it back, and ``error`` when it failed, so the front asks
        again within the hour."""
        with self._upkeep_mu:
            job = self._upkeep_job
            if job is None or not job[0].is_alive():
                answer = {}
                thread = threading.Thread(target=self._upkeep_into, args=(policy, answer), daemon=True,
                                          name="upkeep")
                job = self._upkeep_job = (thread, answer)
                thread.start()
        thread, answer = job
        thread.join(self._UPKEEP_ANSWER_S)
        return {"running": True} if thread.is_alive() else dict(answer)

    def upkeep_running(self) -> bool:
        """Whether a workspace upkeep is under way (upkeep_for_front), which a stop would cut partway."""
        job = self.__dict__.get("_upkeep_job")
        return job is not None and job[0].is_alive()

    def upkeep_wait(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for a workspace upkeep under way to end, which the serve's own exit
        does first (personal_backend.py:stopper)."""
        job = self.__dict__.get("_upkeep_job")
        if job is not None:
            job[0].join(timeout)

    def _upkeep_into(self, policy: dict, answer: dict) -> None:
        try:
            answer.update(self._gated_upkeep(policy))
        except Exception as e:                       # noqa: BLE001 — the front asks again within the hour
            print(f"[upkeep] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            answer["error"] = type(e).__name__
        answer["policy"] = policy

    def _gated_upkeep(self, policy: dict) -> dict:
        """The whole upkeep under the exclusive side of the op_lock: one upkeep at a time, and no request of the
        person's runs beside it, so none saves a plan or a bookmark between its reading of them and its removals.
        A request that comes meanwhile waits at the gate for the pass to end. Never during a release's drain, and
        counted as a person's work, so a release's restart never cuts its deletions partway."""
        from . import drain as _drain
        if not self._upkeep_on(policy):
            return {"next_due": None}
        if _drain.draining(self.workdir) or not self.op_lock.acquire(timeout=self._UPKEEP_GATE_S):
            return {"skipped": "busy"}
        try:
            counter = self.__dict__.get("_dispatching")
            with counter.held(person=True) if counter is not None else contextlib.nullcontext():
                if _drain.draining(self.workdir):
                    return {"skipped": "busy"}
                return self._personal_upkeep(policy)
        finally:
            self.op_lock.release()

    # how long each retention pass reads versions' file sets ahead into the free's memo, at most
    _FILE_SETS_SLICE_S = 60.0

    def _file_sets_pass(self) -> None:
        """Read the file sets of old versions ahead into the workspace's memo (serve/space.py:fill_file_sets), for
        one slice of at most :attr:`_FILE_SETS_SLICE_S`, so the owner's dry run of the free finds them read. A
        release's drain stops it between two versions."""
        from . import drain as _drain, space
        try:
            left = space.fill_file_sets(self.root_data_dir, self.root_workdir, self._FILE_SETS_SLICE_S,
                                        stopping=lambda: _drain.draining(self.workdir))
        except Exception as e:                       # noqa: BLE001 — said on stderr, retried at the next pass
            print(f"[file sets] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return
        if left:
            print(f"[file sets] {left} versions' file sets still to read", file=sys.stderr, flush=True)

    def _retention_loop(self) -> None:
        """Retention every ``interval_minutes``: version retention and the workspace rules, each a
        plan in mode preview, a plan and its deletions in mode on, nothing in mode off (the rules
        only note it, for the storage popover). Shared gate: never beside a store import. A person's
        workspace upkeep is not run here, but when the front asks (upkeep_for_front), so it always runs
        by the front's policy now, never by one the person's last request carried."""
        from . import retention as _ret, space_rules
        wait = self._RETENTION_FIRST_S
        while not self._retention_stop.wait(wait):
            pol, why = _ret.load(self.root_data_dir)
            wait = float(pol["interval_minutes"]) * 60.0
            if pol["mode"] == "off" and pol["rules"][self.workspace_class()]["mode"] == "off":
                space_rules.note_off(self.root_data_dir, space_rules.settings(pol, self.workspace_class()))
                continue
            from . import drain as _drain
            if _drain.draining(self.workdir):
                wait = 60.0                         # a release's drain: the next serve runs it
                continue
            if not self.op_lock.acquire_read(timeout=60.0):
                wait = 300.0
                continue
            counter = self.__dict__.get("_dispatching")
            try:
                # a pass that began counts in in_flight_by.requests, as a person's work does, so a
                # release's restart never cuts its deletions partway (it no longer waits for busy)
                with counter.held(person=True) if counter is not None else contextlib.nullcontext():
                    # counted, then checked again: a drain that began while this pass waited for the
                    # gate sees the pass in requests, or the pass sees the drain and stops
                    if _drain.draining(self.workdir):
                        wait = 60.0
                        continue
                    if pol["mode"] != "off":
                        try:
                            _ret.run(self.root_data_dir, self.root_workdir, apply_it=True,
                                     actor="retention", pol=pol)
                        except Exception as e:       # noqa: BLE001 — said in status, retried
                            print(f"[retention] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                            _ret.note_failure(self.root_data_dir, f"{type(e).__name__}: {e}")
                    if not _drain.draining(self.workdir):
                        try:
                            self._rules_pass(pol)
                        except Exception as e:       # noqa: BLE001 — said in status, retried
                            print(f"[rules] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                            space_rules.note_failure(self.root_data_dir, f"{type(e).__name__}: {e}")
                    if not _drain.draining(self.workdir):
                        self._file_sets_pass()
            except Exception as e:                   # noqa: BLE001 — the gate itself failed: retried
                print(f"[retention] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            finally:
                self.op_lock.release_read()

    def _maintain_store(self) -> None:
        """Retry this serve's durable erasure queue and observe external committed deletes."""
        from .. import items
        try:
            with items.family.hold(self.data_dir, [], what='store maintenance', blocking=False):
                items.forget_retirements(self.data_dir)
                identity, _generation, erased = items.database.state(self.data_dir)
                receipt = identity, erased
                certify = getattr(self, '_certified_erasure', (identity, 0)) != receipt
                if items.drain_erasure(self.data_dir, strict=False, certify=certify):
                    self._certified_erasure = receipt
        except items.family.FamilyBusy:
            pass

    def _idle_capture_loop(self) -> None:
        """Housekeeping on a quiet server, which user requests used to pay for: the idle-worker
        sweep (7.16 s for the first caller after a quiet minute when it ran on the request path),
        the picker's aggregation kept warm a quiet minute after a mutation, the gzip re-encode
        of version artifacts stored plain (versions.ArtifactGzip), and the start of the worker
        zygote an op's spawn left for later (worker_pool._start_zygote_when_quiet)."""
        try:
            # saved .h5 copies became ordinary run data when "keep a server copy" went
            from lineinfo_split.items import run_payloads
            run_payloads.fold_saved_copies(self.data_dir)
        except Exception as exc:
            print(f"[store maintenance] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        shared = self.__dict__.get('shared_usage')
        from lineinfo_split.versions import ArtifactGzip
        artifacts = ArtifactGzip(self.data_dir)
        while True:
            # a shared workspace's size walk, at start and then when status asked for a fresh one
            if shared is not None:
                try:
                    shared.refresh()
                except Exception as exc:
                    print(f"[store maintenance] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self._maintenance_wake.wait(10.0)
            self._maintenance_wake.clear()
            if self._idle_stop.is_set():
                return
            try:
                self._maintain_store()
                usage = self.__dict__.get('usage')
                if usage is not None:
                    usage.refresh(pending=True)
            except Exception as exc:
                print(f"[store maintenance] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            try:
                artifacts.step(self._idle_stop.is_set)
            except Exception as exc:
                print(f"[store maintenance] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            self._sweep_workers_if_due()
            self.tend_guest_lanes()
            if not self._idle_stop.is_set():
                self._start_zygote_when_quiet()
                self._replace_partial_zygote()
            hint = self._idle_hint
            if not hint or time.monotonic() - hint <= self._IDLE_FLUSH_S:
                continue
            if self.op_lock.readers or not self.op_lock.acquire(timeout=1.0):
                continue                 # busy: retry next tick
            try:
                if self._idle_hint == hint:
                    self._idle_hint = 0.0
                # the picker's aggregation of the root workspace, kept warm here rather than by
                # the next build
                try:
                    self.subjects.subjects_payload()
                except Exception:
                    pass
            finally:
                self.op_lock.release()

    _WORKER_SWEEP_S = 60.0
    # while the people's memory is pressed, when an idle worker is kept 10 s (worker_pool._idle_keep_s): under the
    # maintenance loop's 10 s wait, so each of its turns sweeps
    _PRESSED_SWEEP_S = 5.0
    # the personal front's word that the people's memory is pressed (personal_backend.take_pressure); never on a
    # serve that is not a person's
    memory_pressed = False
    # whether both guest lanes keep a worker forked ahead of the next visitor's build, as the guest serve's do
    # (worker_pool.tend_guest_lanes); elsewhere a guest lane forks at its first build and its idle worker retires
    guest_lanes_warm = False
    # how many other arches' inline SASS visitors may build, each on an arch lane of its own (guest_build.arch_lanes):
    # the guest serve's N, which its front sets (person_cgroups.PersonCgroups.guest_arches); 0 on every other serve
    guest_extra_arches = 0

    def _sweep_workers_if_due(self) -> None:
        """The periodic idle-worker sweep; it never touches a busy or locked lane."""
        now = time.monotonic()
        every = self._PRESSED_SWEEP_S if self.memory_pressed else self._WORKER_SWEEP_S
        if now - self._last_reap <= every:
            return
        self._last_reap = now
        try:
            self._reap_idle_lanes(keep=None, incoming=0)
        except Exception:
            pass

    def op_fn(self, op_name: str) -> Optional[Callable]:
        """An op's module-level worker function (a test may override it with a stub; it
        must pickle for spawn)."""
        entry = _OPS.get(op_name)
        return entry[0] if entry else None

    def _op_config(self, actor: str = "unknown",
                   from_loopback: bool = False, body: Optional[dict] = None,
                   gpu_priority: Optional[str] = None, via_mcp: bool = False) -> _OpConfig:
        """The op's config snapshot; ``body`` picks the boundary and with it its default GPU."""
        boundary = self.boundary_for(body)
        # cpu-only supersedes compile only: there is no GPU to keep from, and a build may target
        # any arch (its request's arch or gpu_type, or the serve's)
        co = None if self.cpu_only else self.compile_only_arch
        return _OpConfig(workdir=self.workdir, data_dir=self.data_dir,
                         arch=co or self.arch, gpu_type=None if co else self.gpu_type_for(boundary),
                         sources=dict(self.sources), cubins=dict(self.cubins),
                         nvcc_flags_policy=self.nvcc_flags_policy, verify_mode=self.verify_mode,
                         actor=actor, trust_local_python=self.trust_local_python,
                         from_loopback=bool(from_loopback), boundary=boundary,
                         gpu_priority=gpu_priority, placement_wait_s=_placement_wait_of(body),
                         compile_only=co, via_mcp=bool(via_mcp), private_workspace=self.personal_client(),
                         box_level=box_level.current())

    def boundary_refusal(self, body) -> Optional[Tuple[int, dict]]:
        """400 for a request `boundary` that is not a defined name, before any lane: a
        selected name never falls back to another server."""
        if not isinstance(body, dict) or "boundary" not in body:
            return None
        b = body.get("boundary")
        if b is None or b == "":
            return None
        names = _mcp.boundary_names()
        if isinstance(b, str) and b in names:
            return None
        return 400, {
            "ok": False, "stage": "request", "error": f"unknown 'boundary' {b!r}: "
                     + (f"defined boundaries are {names}"
                        if names else "this serve defines no named "
                        "boundaries (no boundaries.json)"),
            "hint": "omit 'boundary' to use the serve's default, or pick one "
                    "of the names status {full: true} lists under "
                    "execution.boundaries (HTTP: GET /api/status)"}

    def server_close(self):
        try:
            self._close_serve()
        finally:
            # even a close that failed part way (items.flush refusing store_busy, say) no longer holds compile only
            _settle_compile_only(self, False)

    def _close_serve(self):
        people = self.__dict__.get("people")
        from . import drain as _drain
        if people is not None and _drain.draining(self.workdir):
            people.answer_cut()             # a release's restart: what its persons' serves still run is cut
        self._shut_connections()            # then, so no poll is answered from here on
        if people is not None:
            people.close()
            self.people = None
        if self.__dict__.get("_refuses_arbitrary"):
            os.environ.pop("KSCOPE_NVCC_ARBITRARY_REFUSED", None)
        # the pending run records freeze now, before the shutdown cancels their runs: the
        # next serve reports them killed by this restart, not in the shutdown's words
        for dd in self._store_roots():
            try:
                _run_pending.freeze_jobs(dd, timeout=2.0)
            except Exception:
                pass
        if getattr(self, "_lanes_lock", None) is None:
            self._closing = True
        for attr in ("_idle_stop", "_gpu_warm_stop", "_retention_stop", "_share_sweep_stop"):
            stop = getattr(self, attr, None)
            if stop is not None:
                stop.set()
        wake = getattr(self, '_maintenance_wake', None)
        if wake is not None:
            wake.set()
        w = getattr(self, "watch", None)
        if w is not None:
            w.stop()
        # one deadline for every background thread this serve started, the idle writer first
        deadline = time.monotonic() + getattr(self, "_CLOSE_JOIN_S", 3.0)
        for attr in ("_idle_thread", "_retention_thread", "_share_sweep_thread", "_gpu_warm_thread"):
            t = getattr(self, attr, None)
            if t is not None and t.is_alive() and t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        # its ops' forks say no from here on, and the gate record does not outlive the serve
        fg = getattr(self, "_fork_gate", None)
        if fg is not None:
            fg.close()
        self._discard_worker(kill=False)
        # the request threads and then the pipeline prime of this serve get one deadline of their own,
        # since the joins above may spend theirs
        deadline = time.monotonic() + getattr(self, "_CLOSE_JOIN_S", 3.0)
        left = self._join_connections(max(0.0, deadline - time.monotonic()))
        if left:
            print(f"[serve] close: {left} request thread(s) still answering after "
                  f"{getattr(self, '_CLOSE_JOIN_S', 3.0):g} s; their replies are lost",
                  file=sys.stderr, flush=True)
        # the pipeline prime runs on a thread of the process, not of this serve: once the last serve on
        # this workspace closes, nothing more is queued for it, what is queued goes and the one running
        # is waited out
        from . import pipe_ops
        if self.__dict__.pop("_primes_open", False) \
                and not pipe_ops.serve_closed(self.workdir, self.data_dir, deadline):
            print(f"[serve] close: a pipeline prime of this serve still runs after "
                  f"{getattr(self, '_CLOSE_JOIN_S', 3.0):g} s", file=sys.stderr, flush=True)
        try:
            super().server_close()
        finally:
            # a closed store takes no run record write, and the close waits for one under way, so none
            # lands after the serve has stopped, when a later serve may be on the same store
            close_s = getattr(self, "_CLOSE_RECORDS_S", 2.0)
            for dd in self._store_roots():
                try:
                    if not _run_pending.close_jobs(dd, timeout=close_s):
                        print("[serve] close: " + (
                            f"a run record write to this serve's store still runs after {close_s:g} s, "
                            "so it may land after the serve has stopped"
                            if _run_pending.writes_under_way(dd) else
                            "this serve's last run records were not all written (a write failed, a busy "
                            f"kernel held one back, or the writer's pass outlived {close_s:g} s); the next "
                            "start's sweep settles them"), file=sys.stderr, flush=True)
                except Exception:
                    pass
            people = self.__dict__.get("people")
            if people is not None:
                people.close()
            from .. import items
            for root in self._store_roots():
                # a serve that never wrote (a public serve keeps its stores per session) made no
                # store at its root, so there is nothing to certify there
                if os.path.isfile(items.database.filename(root)):
                    items.flush(root)

    def _store_roots(self) -> list:
        return [self.data_dir] if hasattr(self, "_root_data_dir") else []

    def _note_recompiled(self, payload: dict) -> None:
        """Refresh the source/cubin caches after a recompile.  One that persisted no split
        cubin drops the mapping, so the editors report the artifact unpatchable."""
        nm = payload["name"]
        self.sources[nm] = (payload.get("source_path")
                            or os.path.join(self.workdir, nm, nm + ".cu"))
        if payload.get("cubin"):
            self.cubins[nm] = payload["cubin"]
        else:
            self.cubins.pop(nm, None)
