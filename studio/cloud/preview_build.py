"""Build and check the preview snapshot: what a visitor with no account reads at the door (door_preview.py).

    preview_build.py build --out DIR [--repo ROOT] [--arch sm_120a] [--timeout 60]
    preview_build.py check --out DIR [--repo ROOT] [--arch sm_120a] --mode off|public|link

``build`` makes the snapshot folder DIR for the tree ROOT (default: the tree this file is in), in these steps:

1. It hashes the page's inputs with the arch (door_preview.inputs_hash; --arch is the GPU's of the box that shows
   the snapshot, and sm_90a when none is given). When DIR already holds a snapshot of that hash that a door
   would load and serve (door_preview.load, Snapshot.for_box), it writes nothing and prints "reused".
2. It starts a throwaway serve: a real ``lineinfo-split serve`` on a free loopback port, over a new scratch folder,
   CPU only, with KernelBox offline and an environment built from an allowlist (serve_env), which answers only the
   requests the builder signs with a key made for the build (Serve.signed), as a studio's serve answers only its
   door. It installs the guest starting kernel through the serve's own
   ``tutorial_offer {starting: true, only: [NAME]}`` and checks that the serve's catalog holds that kernel and
   nothing else.
3. It opens the page in headless Chromium at ORIGIN + "/lineinfo/", the address it has behind a door, and answers
   every request itself: the page's status and settings from allowlists (status_reply, settings_reply), with
   ``preview: true``, and the rest from the serve, forwarded as the door forwards. The page is in preview from its
   first byte (stamp_shell), so it asks what a visitor's page asks. It walks every pane and tab a visitor can open
   (walk), then opens the guide, the two pages it links to and the Plan tab's reference (DOC_PAGES), waiting for quiet after each step, and
   keeps every request and reply.
4. Each reply becomes an entry only by the allowlists below (judge): a GET of a page file, a GET of a named route,
   or a POST of a named read op, answered 2xx. Any other request fails the build, naming it.
5. It scans every reply and the manifest for anything of the build box or of a person (scan) and fails on a hit,
   naming the entry and the kind, never the value. A reply that is not byte for byte its page file at the build's
   commit, as git holds it on a checkout or a release's list names it (page_files), nor a pack of such files in the
   serve's own form (pack_of_page_files, a script there with its comment lines emptied: emptied_pages), must be plain
   text (plain_faults), or the build fails naming the entry and the rule.
6. It checks that a door loads the snapshot, from a trial folder beside DIR that it then removes, and writes it into
   DIR itself under a lock: each blob first, then preview.json, which names them (write_atomically), so a door that
   loads meanwhile finds the old snapshot whole or the new one.

Everything it starts (the serve and whatever the serve detaches, which a keeper adopts: start_kept; the browser) is
stopped and the scratch folder removed on every exit, and the whole build is bounded by --timeout seconds and stopped
by SIGTERM, SIGINT or SIGHUP, in a way that cannot leave it waiting on Playwright (Bound). Exit 0 when
built or reused, 1 with one plain line when refused, timed out or stopped. Playwright is imported only to record.

``check`` exits 0 when the mode is off, or when DIR holds a snapshot of this tree's inputs hash that a door would load
and serve; else 1 with one line a release check can show.
"""
from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import fcntl
import functools
import hashlib
import hmac
import html
import importlib.util
import io
import json
import os
import pwd
import re
import secrets
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from urllib.parse import urlsplit

import door_preview

ROOT = Path(__file__).resolve().parents[2]
#: where the page is while it is recorded: a name that never resolves (RFC 2606), so nothing of it can reach a
#: network, at the path the door mounts the page on. https, because the door is
ORIGIN = "https://preview.invalid"
MOUNT = "/lineinfo"
VIEWPORT = {"width": 1500, "height": 950}
#: the packages the serve imports from ROOT (selfhost/installer.py SOURCE_DIRS, less the door's own folder)
SOURCE_DIRS = ("studio/kernelscope/src", "studio/kernelbox/python", "studio/kerneltools/python", "core", "sassforge",
               "torchgraph")

# --- what the page is told about the serve --------------------------------------------------------------------------
# The page's status and settings are made here from an empty object, never from the serve's reply with fields taken
# out, so a field the serve adds later never reaches a visitor. A field the page reads is left out unless the page
# draws something wrong without it; then UICaps' own lists stand, which are a GPU workspace's (every verb, every tab),
# so a visitor sees the page a person gets and is asked to sign in when they press something.
STATUS_FIELDS = (
    "schema",        # the page reads a status only with its schema (panes_base.js readStatus)
    "ok",            # the reply's own verdict, true
    "arch",          # the arch the kernel was built for, which the source and launch panes name
    "inline_sass",   # whether the kernel's __sass__ blocks draw as inline SASS (the guest kernel has them)
    "sass_pipe",     # the SASS rows' pipe column and its laws, by arch: no path, no person
    "sass_banks",    # the SASS rows' register-bank column, by arch
    "sass_textedit", # the SASS pane's edit toggle shows, so pressing it asks the visitor to sign in
    "cuda_releases", # the CUDA releases a guest build may pick for its first compile, as this box has them
)
#: set over whatever the fields say: the page is in preview, builds nothing, and keeps no settings a visitor can change
STATUS_SET = {"preview": True, "allow_run": False, "settings": False}
SETTINGS_FIELDS = (
    "schema",        # the reply's own schema
    "ok",            # settings.js reads a settings reply only when it says ok
)

# --- what may become an entry ---------------------------------------------------------------------------------------
#: GETs of the serve's routes a look around reads, beside the page's own files (any file of webui/ but data/). Each is
#: a regex on the path after /lineinfo/ with its query, {kernel} the guest kernel's name. A route here must only read
GET_ROUTES = (
    r"api/status",                          # made by status_reply
    r"api/settings",                        # made by settings_reply
    r"api/boundary",                        # the GPU chip's boundary words
    r"api/lanes",                           # the busy chip's lanes, read once
    r"api/ops",                             # the busy chip's recent ops, read once
    r"api/subjects\?loading_ok=1",          # the kernel picker
    r"api/subjects\?(?:loading_ok=1&)?file={kernel}\.json",  # the selected demo's picker rows
    r"api/drafts\?name={kernel}",           # the source pane's saved draft (none)
    r"api/patches\?name={kernel}",          # the SASS pane's patch stack (none)
    r"api/ktime_marks\?name={kernel}&function=\w+(&\w+=\w*)*",   # the inline SASS blocks' timing marks
    r"api/version/v_[0-9a-f]+/artifact\?sections=[\w,]*",           # the version the page shows
    r"api/inline_sass_reference\.js\?v=[0-9a-f]+",   # the inline SASS reference (sassref.html), the install's alone
    r"data/(index|rindex|tindex|vindex)\.json",                      # the catalog and its indexes
    r"data/{kernel}(__ref)?\.json",                                   # the kernel's artifact and its twin's
    # the guest kernel's recorded results (the starter's seeded runs): a capture's CUDA trace and the trace compare
    # with its reference twin, each a file the serve names <kernel>__<function>.<sha> in an item folder of its id
    # <kernel>__<function>: the function part holds no "__", or a file of a kernel named <kernel>__x would be taken too
    r"data/items/capture/tr_[0-9a-f]+/{kernel}(__ref)?__((?!__)\w)+\.[0-9a-f]+\.trace\.json",
    r"data/items/compare/td_[0-9a-f]+/{kernel}(__ref)?__((?!__)\w)+\.[0-9a-f]+\.btdiff\.json",
)
#: the POST ops a look around sends, each a read (the page's own list, readshare.js READS and preview.js READ_FORMS,
#: cut to what a walk of the guest kernel asks): None for any body, else the only keys its body may have, for an op
#: that writes with some other key (exp_tree's select, plan's source, launch_spec's settings)
POST_READS = {
    "bench_ledger": None, "h5_list": None, "ktime_get": None, "latency_recompute": None, "profile_source": None,
    "projects": None, "readback_preview": None, "sass_pane": None, "sass_pipe": None, "sass_pipes": None,
    "sass_trace_get": None, "sweep_list": None, "undo_list": None,
    "exp_tree": {"name", "limit"},
    "launch_spec": {"name", "function"},
    "plan": {"name", "function", "comments"},
    # the Power card of the starter's recorded run: its stored interval table and raw series, read by run id from the
    # run's own payloads, never from KernelBox (serve/power_ops.py). Cleared by the maintainer 2026-12-06 as a risky row
    "power_get": {"name", "run_id", "columns", "part", "round", "rows", "side"},
    # the Profile tab's recorded NCU profile of the starter: the stored record and its summary, read from the run's
    # catalog row (serve/profile_read_ops.py), with no GPU and no ncu. The report itself is not shipped
    # (tutorial_bundle.scrub_row), and its per-line page is profile_source's, above. Cleared by the maintainer 2026-12-06
    "profile_get": {"name", "function", "run_id"},
    "runs": {"name", "function", "format", "kind", "kinds", "history", "limit", "rows_limit", "version_id"},
}
#: what the local paths in a reply become. The serve runs over a scratch folder and from a checkout, and it names files
#: by where they are (a kernel's source and plans in its work folder, the SASS solver's tree), so the snapshot names
#: those two folders neutrally and holds nothing of where they were on the build box (neutral)
NEUTRAL_SCRATCH, NEUTRAL_ROOT = b"/preview", b"/kernelgod"
#: fields of a reply the page never reads, dropped by the reply's op: "*.KEY" is KEY in each top-level block (or in each
#: item of a top-level list), a bare name a top-level field. sass_pipe's law blocks cite the maintainers' measurement
#: files by their paths (sass-isa/timing/law.json): each block's `source`, and the uniform-predicate block, whose note
#: names one too and which no page file reads
UNREAD = {"sass_pipe": ("*.source", "upredicate")}
#: fields the page never reads that are dropped at any depth from every reply, a GET's or a POST's: a serve's patch
#: record's (lineinfo_split/serve/patches.py), which GET api/patches answers with whole (serve/status.py
#: patches_status) and a version's artifact carries too (patch_stack.py version_slice). op_writer is the box's boot id,
#: its pid namespace, the op worker's pid and that worker's start in clock ticks since boot, which with the record's
#: time gives the box's boot time; op_nonce is the op's own random id
UNREAD_ANYWHERE = ("op_writer", "op_nonce")
# HTML of the page itself: the shell, which the builder stamps (stamp_shell)
_HTML = "text/html"


class Refused(Exception):
    """The build stops here, and this one line says why."""


class TimeUp(BaseException):
    """The build ran past its --timeout. A BaseException, as Stopped is, so that no ``except Exception`` on its way
    out (the builder's own, or Playwright's around a route handler) can swallow it and let the build carry on."""


class Stopped(BaseException):
    """SIGTERM, SIGINT or SIGHUP came, and the build stops, naming the signal."""


def say(line: str) -> None:
    """Print ``line`` as one line (_one_line), whatever it names: every line the builder prints goes through here."""
    print(_one_line(line), flush=True)


def _one_line(text: str) -> str:
    """``text`` as one line: each character that is not printable (a line end in a path, say) as its escape."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii") for c in text)


# --- the throwaway serve --------------------------------------------------------------------------------------------

#: the builder's own variables the serve gets as they are: where programs are, the language, and how to find the
#: compiler, the disassembler, the cubin editor and the scheduler's bundle. No KSCOPE_ or KG_ name that names a
#: store, people, a token, KernelBox or a GPU: those the serve never sees
PASS_ENV = ("PATH", "LANG", "LC_ALL", "CUDA_HOME", "CUDA_PATH", "CUDA_BIN", "NVDISASM", "CUOBJDUMP", "CUDA_EDIT",
            "NVCC_CCBIN", "LD_LIBRARY_PATH", "SASS_SCHED_DATA", "SASS_RW_LEARNED", "KG_ORACLE_BUILD",
            "KG_TOOLKIT_EPOCH", "SASS_SERVE_BIN", "SYNTH_SASS_BIN", "SASS_BIN")   # the sass engine and its two old names


#: the name the builder signs its requests to its serve with: the owner, as the studio's door signs its owner
#: (frontdoor.py OWNER_SUBJECT), whom the serve counts as an admin, as the studio's serves do (KSCOPE_ADMINS)
ACTOR = "owner"


def serve_env(root: Path, scratch: Path, key: str) -> dict:
    """The serve's whole environment: PASS_ENV as the builder has it, and a home, caches and a temporary folder of
    its own in ``scratch``. The scheduler's bundle, which the guest kernel's inline SASS needs, is where the builder
    finds it (rsi_core.paths.sched_data_dir's rule), because the serve's home is empty.

    The serve answers only requests signed with ``key``, a key made for this build alone (Serve.signed), as a studio's
    serve answers only what its door signs (selfhost/kernelgod.py Supervisor._configure). Without it the serve would
    take any loopback caller for its owner, so for the minutes of a build any other user of this box that found the
    port could have it compile, read the builder's files through the compiler, or plant a draft that the walk would
    record. The key keeps out other users, not the builder's own: a process of the same user can read it in the
    keeper's or the serve's environment, and can write into the scratch folder, which is 0700 to other users only.
    So a build is as safe as what else runs as its user."""
    env = {k: os.environ[k] for k in PASS_ENV if os.environ.get(k)}
    env.setdefault("SASS_SCHED_DATA", os.path.expanduser("~/stall_data"))
    env.update({
        "HOME": str(scratch / "home"), "TMPDIR": str(scratch / "tmp"),
        "XDG_CACHE_HOME": str(scratch / "home/.cache"), "XDG_CONFIG_HOME": str(scratch / "home/.config"),
        "XDG_STATE_HOME": str(scratch / "home/.state"), "XDG_DATA_HOME": str(scratch / "home/.share"),
        "PYTHONPATH": os.pathsep.join(str(root / d) for d in SOURCE_DIRS),
        "PYTHONDONTWRITEBYTECODE": "1",
        "KG_CPU_ONLY": "1", "KBOX_MCP_OFFLINE": "1", "KBOX_MCP_DISCOVER": "0",
        "KSCOPE_ACTOR_KEY": key, "KSCOPE_REQUIRE_PRINCIPAL": "1", "KSCOPE_ADMINS": ACTOR,
        # a serve with a key keeps two more op slots for signed people (serve/worker_pool.py _person_ops), each a
        # warm worker of 2 to 3 GB: none here, so the build holds what it held before the key
        "KSCOPE_PERSON_OPS": "0",
    })
    return env


class Serve:
    """The throwaway serve as the builder reaches it: its base URL, the one kernel it holds, and the key every request
    to it is signed with."""

    def __init__(self, base: str, kernel: str, key: str, arch: str = door_preview.DEFAULT_ARCH):
        self.base, self.kernel, self.key, self.arch = base, kernel, key, arch

    def signed(self) -> dict:
        """The headers that make a request the owner's at the serve, made as the studio's door makes them
        (frontdoor.py Door._proxy; lineinfo_split/serve/principal.py resolve_actor checks them): the HMAC-SHA256 of
        "<ts>\\n<user>" with the serve's key, fresh for 300 s."""
        ts = str(int(time.time()))
        sig = hmac.new(self.key.encode(), f"{ts}\n{ACTOR}".encode(), "sha256").hexdigest()
        return {"X-KScope-Actor": ACTOR, "X-KScope-Actor-Ts": ts, "X-KScope-Actor-Sig": sig}


def _http(method: str, url: str, body=None, timeout: float = 30.0, headers=None) -> "tuple[int, bytes]":
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=max(timeout, 0.1)) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# --- the build's bound ------------------------------------------------------------------------------------------------
# The whole build is bounded by --timeout, and SIGTERM, SIGINT or SIGHUP stop it. Either way every finally below must
# still run, so the serve is stopped and the scratch folder removed, and the build must end soon after. Raising from
# the signal handler does that everywhere but in two stretches:
# - While Playwright runs. Its sync API runs its event loop in a greenlet of the main thread, so an exception raised
#   there kills the loop, after which every Playwright call (the browser.close() of a finally too) spins forever; and
#   one raised in a route handler is swallowed by Playwright, so the page's request, and the walk that waits on the
#   page, are never answered. So there the handler kills Chromium instead: the call the walk waits on fails at once,
#   Playwright's driver stays up to answer every later call at once, and the stop is raised once Playwright is shut.
#   Until the driver has answered Playwright's start, though, nothing waits on it to answer anything else, and a
#   driver that never answers would hold the start forever: then the handler kills the driver too and raises. And a
#   driver stuck after its start answers nothing either, Chromium or none: so a stop that killed Chromium gives the
#   driver DRIVER_GRACE_S to fail the call the walk waits on, and then kills it too, and the call fails as its pipe
#   closes.
# - While the serve starts or stops, which must not stop half way. There the handler only notes the stop, which is
#   raised as the stretch ends.

class Bound:
    """One build's bound: the seconds it has left, and once its time is up or a stop signal came, the TimeUp or
    Stopped that ends it (``why``), raised once. bounded() makes it and routes the signals to ``signalled``."""

    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds
        self.why: "BaseException | None" = None
        self.raised = False
        self.holds = 0                              # held() stretches running
        self.spared: "set[int] | None" = None       # in recording(): this process's children from before it
        self.started = False                        # in recording(): Playwright's driver has answered its start
        self.graced = False                         # in recording(): a stop killed Chromium, and the driver is next
        self.landed = False                         # the new snapshot is in place: a stop from now on ends nothing

    def left(self) -> float:
        return max(self.end - time.monotonic(), 0.0)

    def signalled(self, why: BaseException) -> None:
        """What a signal does: note the first ``why``, then end the build as the stretch it lands in allows."""
        if self.why is None:
            self.why = why
        if self.spared is not None:
            if self.started and not self.graced:
                self.graced = True
                self.kill_browser()
                signal.setitimer(signal.ITIMER_REAL, DRIVER_GRACE_S)    # the next signal, unless one comes before
                return
            self.kill_browser(driver=True)
            if self.started:
                return                      # the call fails as the driver's pipe closes
        if not self.holds:
            self.stop()

    def stop(self) -> None:
        """Raise ``why`` when a signal came and it was not raised yet, unless the build has ``landed``: its snapshot
        is in place, so it is built, and what is left (the scratch folder's removal, in a held stretch) ends soon by
        itself."""
        if self.why is not None and not self.raised and not self.landed:
            self.raised = True
            raise self.why

    @contextlib.contextmanager
    def held(self):
        """A stretch no signal cuts short: one that comes in it is raised as it ends, unless something is raised
        already."""
        self.holds += 1
        try:
            yield
        finally:
            self.holds -= 1
        self.stop()

    @contextlib.contextmanager
    def recording(self):
        """The stretch in which Playwright runs: a signal kills Chromium (kill_browser), and the next, DRIVER_GRACE_S
        later, the driver too; whatever Playwright then raises, or nothing, ends as ``why``. Until ``started`` is set,
        once Playwright's driver has answered, a signal kills the driver too and raises at once."""
        self.spared, self.started, self.graced = set(_children()), False, False
        try:
            yield
        except BaseException:
            if self.why is None or self.raised:
                raise
        finally:
            if self.graced:
                signal.setitimer(signal.ITIMER_REAL, 0)
            self.spared, self.started, self.graced = None, False, False
        self.stop()

    def kill_browser(self, driver: bool = False) -> None:
        """SIGKILL every process under those this process started in recording() (Playwright's driver), which is
        Chromium and its helpers. The driver itself is left once it has started, unless ``driver`` says, so it answers
        the call waiting on the browser, and every later call, with an error at once; before that it goes too."""
        if self.spared is None:
            return
        drivers = set(_children()) - self.spared
        for pid in set(_tree(drivers)) - (drivers if self.started and not driver else set()):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)


#: how long a driver has, once a stop killed Chromium, to fail the call the walk waits on, before it is killed too
DRIVER_GRACE_S = 1.0


@contextlib.contextmanager
def bounded(seconds: float):
    """A Bound of ``seconds`` that SIGALRM, SIGTERM, SIGINT and SIGHUP reach while the block runs; whatever the block
    ends with, it ends with the TimeUp or Stopped when one came."""
    bound = Bound(seconds)
    old = {s: signal.signal(s, lambda sig, _frame: bound.signalled(Stopped(signal.Signals(sig).name)))
           for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    old[signal.SIGALRM] = signal.signal(signal.SIGALRM, lambda _sig, _frame: bound.signalled(TimeUp()))
    signal.setitimer(signal.ITIMER_REAL, max(seconds, 0.001))
    try:
        yield bound
    except BaseException:
        if bound.why is None or bound.raised:
            raise
    finally:
        bound.holds += 1                            # the handlers are put back whole, whatever comes now
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, h in old.items():
            signal.signal(s, h)
    bound.stop()


_SERVE_LINE = re.compile(rb"\[serve\] http://127\.0\.0\.1:(\d+)/")


@contextlib.contextmanager
def throwaway_serve(root: Path, scratch: Path, bound: Bound, arch: str = door_preview.DEFAULT_ARCH):
    """A serve over ``scratch`` holding the guest starting kernel (door_preview.preview_starting) and nothing else;
    yields its Serve."""
    kernel, _source = door_preview.preview_starting(root)
    for sub in ("data", "work", "home", "tmp"):
        (scratch / sub).mkdir(parents=True)
    key = secrets.token_hex(32)
    log_path = scratch / "serve.log"
    proc = None
    try:
        with open(log_path, "wb") as log, bound.held():
            proc = start_kept(
                [sys.executable, "-m", "lineinfo_split.cli", "serve", "--host", "127.0.0.1", "--port", "0",
                 "--webui", str(root / door_preview.WEBUI), "--data", str(scratch / "data"),
                 "--workdir", str(scratch / "work"), "--cpu-only", "--arch", arch, "--retention", "shared"],
                env=serve_env(root, scratch, key), cwd=scratch, log=log)
        port = None
        while port is None:
            m = _SERVE_LINE.search(log_path.read_bytes())
            if m:
                port = int(m.group(1))
            elif proc.poll() is not None:
                raise Refused(f"the throwaway serve stopped as it started (exit {proc.returncode}); "
                              f"its log's last line: {_last_line(log_path)}")
            else:
                time.sleep(0.1)
        srv = Serve(f"http://127.0.0.1:{port}", kernel, key, arch)
        while True:
            try:
                if _http("GET", srv.base + "/api/status", timeout=bound.left(), headers=srv.signed())[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(0.1)
        install(srv, bound)
        yield srv
    finally:
        if proc is not None:
            with bound.held():
                stop_kept(proc)


def _last_line(path: Path) -> str:
    lines = [ln for ln in path.read_text(errors="replace").splitlines() if ln.strip()]
    return lines[-1][:300] if lines else "(empty)"


# --- the keeper: nothing the serve starts outlives the build ----------------------------------------------------------
# The serve's process group is not all it starts: the warm nvdisasm fork server detaches into a session of its own
# with 8 pre-forked workers, and idles out only 600 s after its last call (testing/reap_leftovers.py), so two builds
# that stopped the group left 63 of them under pid 1. The serve therefore runs under a keeper (`preview_build.py keep`),
# a child subreaper: whatever the serve detaches is adopted by the keeper instead of pid 1, so every child the keeper
# has is part of the build, and it stops them all when the serve exits or it is told to stop.
PR_SET_CHILD_SUBREAPER = 36
KEEP_TERM_S, KEEP_KILL_S = 1.0, 5.0      # the throwaway store needs no orderly close: a second, then SIGKILL


def start_kept(argv: "list[str]", *, env: dict, cwd: Path, log) -> subprocess.Popen:
    """``argv`` under a keeper in a session of its own, its output to ``log``; the Popen is the keeper's, which exits
    with the command's code once all it started is stopped."""
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "keep", "--parent", str(os.getpid()), "--",
                             *argv], env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop_kept(proc: subprocess.Popen) -> None:
    """Tell the keeper and its command to stop (their process group), wait while the keeper stops what the command
    left, and kill the group if it has not ended by then."""
    for sig, wait in ((signal.SIGTERM, KEEP_TERM_S + KEEP_KILL_S + 2.0), (signal.SIGKILL, 5.0)):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, sig)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(wait)
            return


def _parents() -> "dict[int, int]":
    """Every process's parent, by pid, from /proc."""
    out = {}
    for entry in os.scandir("/proc"):
        if entry.name.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                with open(f"/proc/{entry.name}/stat", "rb") as f:
                    out[int(entry.name)] = int(f.read().rsplit(b")", 1)[1].split()[1])     # the field after the state
    return out


def _children() -> "list[int]":
    """The pids whose parent is this process."""
    me = os.getpid()
    return [pid for pid, parent in _parents().items() if parent == me]


def _tree(roots) -> "list[int]":
    """The pids ``roots`` and every process under them."""
    kids: "dict[int, list[int]]" = {}
    for pid, parent in _parents().items():
        kids.setdefault(parent, []).append(pid)
    out, seen = list(roots), set(roots)
    for pid in out:                                 # grows as it goes: a breadth-first walk
        for kid in kids.get(pid, ()):
            if kid not in seen:
                seen.add(kid)
                out.append(kid)
    return out


def keep(argv: "list[str]", parent: int) -> int:
    """Run ``argv`` as a child subreaper, until it exits or this process gets SIGTERM, SIGINT or SIGHUP (or its parent,
    pid ``parent``, dies: PR_SET_PDEATHSIG); then stop every child this process has, the command's detached daemons
    among them, SIGTERM first and SIGKILL after KEEP_TERM_S, reaping each. Returns the command's exit code."""
    import ctypes
    from rsi_core import proc as _proc
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
    # The order is the one this function always had: the tie, the handlers, then the look at the parent. A builder
    # that dies after the look sends the SIGTERM that a handler takes, and one that died before it is seen there. A
    # kernel that refuses the tie leaves a keeper that still runs, and the look at the parent is made all the same.
    with contextlib.suppress(OSError):
        _proc.set_pdeathsig(signal.SIGTERM)
    told = []
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, lambda sig, _frame: told.append(sig))
    if os.getppid() != parent:           # the builder died before the death signal was set
        return 1
    child = subprocess.Popen(argv)

    def reap():
        # every child that ended, the serve's own detached helpers included; the serve's status goes to
        # child.returncode, which stays None while it runs, as Popen keeps it
        with contextlib.suppress(ChildProcessError):
            while True:
                pid, status = os.waitpid(-1, os.WNOHANG)
                if pid == 0:
                    return
                if pid == child.pid:
                    child.returncode = os.waitstatus_to_exitcode(status)
    while child.returncode is None and not told:
        reap()
        time.sleep(0.05)
    sig, end = signal.SIGTERM, time.monotonic() + KEEP_TERM_S
    while True:
        reap()
        kids = _children()
        if not kids:
            break
        for pid in kids:
            with contextlib.suppress(OSError):
                os.kill(pid, sig)
                if os.getpgid(pid) == pid:   # a detached daemon leads a group of its own, its workers in it
                    os.killpg(pid, sig)
        if time.monotonic() > end:
            if sig == signal.SIGKILL:
                break
            sig, end = signal.SIGKILL, time.monotonic() + KEEP_KILL_S
        time.sleep(0.05)
    return child.returncode if child.returncode is not None else 128 + told[0]


def install(srv: Serve, bound: Bound) -> None:
    """Install the serve's kernel through the supported path, and check that the catalog holds it alone, with the
    reference twin every build makes of it (the Diff pane's other side), named as lineinfo_split/names.py twin_name
    names it."""
    kernel = srv.kernel
    code, raw = _http("POST", srv.base + "/api/tutorial_offer", {"starting": True, "only": [kernel], "arch": srv.arch},
                      timeout=bound.left(), headers=srv.signed())
    rep = _json(raw)
    installed = [r.get("kernel") for r in rep.get("installed", []) if isinstance(r, dict)]
    if code != 200 or installed != [kernel] or rep.get("failed"):
        why = rep.get("failed") or rep.get("error") or f"HTTP {code}"
        raise Refused(f"the serve did not build {kernel}: {json.dumps(why)[:400]}")
    code, raw = _http("GET", srv.base + "/data/index.json", timeout=bound.left(), headers=srv.signed())
    names = sorted(str(k.get("kernel")) for k in _json(raw).get("kernels", []) if isinstance(k, dict))
    if code != 200 or names != sorted([kernel, kernel + "__ref"]):
        raise Refused(f"the throwaway serve's catalog names {names or 'nothing'}, not {kernel} and its reference "
                      "twin alone")


def _json(raw: bytes) -> dict:
    try:
        obj = json.loads(raw)
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


# --- the page as a visitor gets it ----------------------------------------------------------------------------------

def status_reply(served: dict) -> bytes:
    out = {k: served[k] for k in STATUS_FIELDS if k in served}
    out.update(STATUS_SET)
    return json.dumps(out, sort_keys=True).encode()


def settings_reply(served: dict) -> bytes:
    return json.dumps({k: served[k] for k in SETTINGS_FIELDS if k in served}, sort_keys=True).encode()


# what the serve stamps because the builder's serve is cpu-only, which a visitor's page is not (panes_base.js cpuOnly)
_CPU_ONLY_ATTR = re.compile(rb'\sdata-kg-cpu-only="1"')


def stamp_shell(body: bytes, ctype: str) -> bytes:
    """The page's HTML as a visitor gets it: its <html> element carries data-kg-preview="1", so the page is in
    preview before its status arrives (panes_base.js preview), and not the serve's cpu-only mark, which is the
    builder's serve's and not a visitor's: the door marks what its own box gives a person (door_preview.py
    Snapshot.for_box). The element to stamp is found with door_preview.html_start_tags, so an <html> in a comment or
    a script is not taken for it and a quoted ">" does not end the tag. Raises Refused for HTML with no such element
    or with two, with another data-kg-preview value, or whose element names a person (data-kg-person); and, with the
    door's own reason, for a stamped page that a door would not serve as recorded with ``ctype``. A door reads the
    stamp from the page's plain head alone, with no parse of HTML (door_preview._page_head): the page recorded as
    text/html; charset=utf-8, as the serve sends it, beginning with <!doctype html>, white space and an <html> tag
    of plain attributes, and holding "<html" once in all its bytes. So a page with an <html> in a comment fails the
    build here, not at every door."""
    tags = door_preview.html_start_tags(body)
    if len(tags) != 1:
        raise Refused(f"the page's HTML has {len(tags)} opening <html> tags, not one, so it cannot be stamped")
    start, tag, attrs = tags[0]
    values = [value for name, value in attrs if name == "data-kg-preview"]
    if values and values != ["1"]:
        raise Refused("the page's HTML already says data-kg-preview, with another value than 1")
    if any(name == "data-kg-person" for name, _value in attrs):
        raise Refused("the page's <html> tag names a person (data-kg-person), so a door would refuse it")
    new = _CPU_ONLY_ATTR.sub(b"", tag)
    if not values:
        new = b'<html data-kg-preview="1"' + new[len(b"<html"):]
    stamped = body[:start] + new + body[start + len(tag):]
    page = door_preview.Reply(200, ctype, stamped, None, hashlib.sha256(stamped).hexdigest(), (), versioned=False)
    try:
        door_preview.Snapshot("", "", {("GET", MOUNT + "/", ""): page}).for_box(None)      # as a door serves it
    except ValueError as exc:
        raise Refused(str(exc)) from None
    return stamped


#: The boot's reads the page answers from its own HTML (kernelscope webui/bootreplies.js): each recorded JSON reply of
#: the API or of data/ of at most BOOT_REPLY_MAX bytes, in the order the walk asked for them, while the block they go
#: in stays within BOOT_BLOCK_MAX bytes. A visitor far from the box asked for them one round trip after another, and
#: the SASS rows painted about 1.2 s later than with the replies at hand (lane PAGE-LOAD-GB, the reported case, kit/pl_inline.py).
#: The page with its block must stay plain text for scan (PLAIN_MOST bytes at most), and the shell is about 60 KB.
BOOT_REPLY_MAX, BOOT_BLOCK_MAX = 128 << 10, 640 << 10
BOOT_REPLIES_ID = "ks-boot-replies"


def _block_json(value) -> bytes:
    """``value`` as the block writes it (with_boot_replies): compact JSON in which every "<" is written \\u003c, so
    nothing in it ends the element, opens a comment or reads as a tag, and every "/" is written \\/, so a path's
    segments ("/lineinfo/data/items/capture/tr_.../guest_kernel__saxpy...") never read as one run of base64's
    alphabet, which the scan refuses in the page. Both are JSON string escapes, so JSON.parse reads the same value.
    Raises UnicodeEncodeError for a lone surrogate, which a POST body read as JSON may hold."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace("/", "\\/").encode("utf-8")


def _boot_block(replies: list) -> bytes:
    """The element that holds ``replies`` (with_boot_replies), its JSON written by _block_json."""
    doc = {"volatile": sorted(door_preview.VOLATILE),
           "reads": {op: None if keys is None else sorted(keys) for op, keys in sorted(POST_READS.items())},
           "replies": replies}
    return (f'<script type="application/json" id="{BOOT_REPLIES_ID}">'.encode("utf-8") + _block_json(doc)
            + b"</script>\n")


def with_boot_replies(entries: "list[Exchange]") -> None:
    """Write the boot's replies into the page shell's entry, in place: one <script type="application/json"
    id="ks-boot-replies"> as the last element of its body, which the page never runs. It holds the door's volatile
    keys (door_preview.VOLATILE), the builder's POST reads (POST_READS) and the replies, each its method, path,
    body less the volatile keys, status, type and text, as _block_json writes them. Called after neutral, so the
    replies are the ones the snapshot keeps, and before scan, which reads the page with them in. Each reply also
    stands as its own entry and is scanned there, so the block can add nothing the scan would refuse but what makes
    the page no plain text (its size, or a run of base64's alphabet that an escape made longer): a reply whose
    written piece is no plain text is left out, and the ones after it still go in. Refused for a shell with no
    </body>."""
    shell = next(ex for ex in entries if ex.ctype.startswith(_HTML) and ex.path == MOUNT + "/")
    end = shell.data.rfind(b"</body>")
    if end < 0:
        raise Refused("the page shell has no </body>, before which its boot's replies go")
    replies, size = [], len(_boot_block([]))
    for ex in entries:
        route = urlsplit(ex.path[len(MOUNT) + 1:]).path if ex.path.startswith(MOUNT + "/") else ""
        if (not route.startswith(("api/", "data/")) or not ex.ctype.startswith("application/json")
                or ex.status != 200 or len(ex.data) > BOOT_REPLY_MAX):
            continue
        try:
            text = ex.data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        body = None if ex.body is None else {k: v for k, v in ex.body.items() if k not in door_preview.VOLATILE}
        reply = {"method": ex.method, "path": ex.path, "body": body, "status": ex.status,
                 "headers": [["content-type", ex.ctype]], "text": text}
        try:
            piece = _block_json(reply)
        except UnicodeEncodeError:
            continue
        # A piece is delimited by "{", "}" and "," in the block, none of them in base64's alphabet, so a piece that
        # is plain text alone keeps the page plain text
        if plain_faults(piece):
            continue
        size += len(piece) + 1                                              # and a comma
        if size > BOOT_BLOCK_MAX:
            break
        replies.append(reply)
    page = shell.data[:end] + _boot_block(replies) + shell.data[end:]
    while replies and plain_faults(page):                                   # never seen: a backstop
        replies.pop()
        page = shell.data[:end] + _boot_block(replies) + shell.data[end:]
    shell.data = page


class Exchange:
    """One request the page made and the reply it got."""

    def __init__(self, method: str, path: str, body, status: int, ctype: str, data: bytes, headers: dict):
        self.method, self.path, self.body, self.status = method, path, body, status
        self.ctype, self.data, self.headers = ctype, data, headers

    def __repr__(self):
        return f"{self.method} {self.path}"


class Recording:
    def __init__(self):
        self.exchanges: "list[Exchange]" = []
        self.strays: "list[str]" = []        # requests to anything but the page's own mount
        self.unanswered: "list[str]" = []    # requests the serve gave no reply to, which end the walk at once
        self.inflight = 0


#: request headers the builder never forwards: the browser's own encodings and validators (so every reply is whole
#: plain bytes), hop-by-hop ones, and any that say who the caller is, which only the builder's signature does
_DROP_REQUEST = {"accept-encoding", "if-none-match", "if-modified-since", "connection", "host", "content-length",
                 "cookie", "authorization", "x-kscope-actor", "x-kscope-actor-ts", "x-kscope-actor-sig"}
_DROP_REPLY = {"content-encoding", "content-length", "transfer-encoding", "connection", "set-cookie"}


def launch_chromium(pw, full: bool = False, **options):
    """Headless Chromium: Playwright's own build, else any build in its cache (newest first), launched with
    Playwright's launch ``options``. Its headless shell by default, and with ``full`` the whole browser in its new
    headless mode, which keeps a back-forward cache as browsers do (the shell's pages say
    BackForwardCacheDisabledForDelegate)."""
    try:
        return pw.chromium.launch(args=["--no-sandbox"], **({"channel": "chromium"} if full else {}), **options)
    except Exception as first:                       # noqa: BLE001 - its build is missing; try the cache
        cache = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or Path.home() / ".cache/ms-playwright")
        found = sorted(cache.glob("chromium-*/chrome-linux*/chrome" if full else
                                  "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
                       key=lambda p: int(p.parts[-3].rsplit("-", 1)[1]), reverse=True)
        for exe in found:
            with contextlib.suppress(Exception):
                return pw.chromium.launch(executable_path=str(exe), args=["--no-sandbox"], **options)
        raise Refused(f"no headless Chromium launches here: {str(first).splitlines()[0]}") from None


def record_page(srv: Serve, bound: Bound) -> Recording:
    """Open the page as a visitor's browser does, walk it, and return every request it made with its reply. A stop
    while it runs kills Chromium (Bound.recording), and after any failure it makes no Playwright call: one made after
    Playwright's loop has ended never returns."""
    from playwright.sync_api import sync_playwright
    rec = Recording()
    port = urlsplit(srv.base).port

    def unanswered(route, method: str, target: str, exc: Exception) -> None:
        """A request of the page that got no reply: abort it, note it by its method, path and the error's type alone
        (Playwright's message for a failed fetch lists the request's headers, the builder's signature among them, so
        it never leaves the handler), and kill Chromium, so the walk, which may be waiting on the page for that reply,
        ends at once, and record_page refuses the build naming the request."""
        rec.unanswered.append(f"{method} {target} ({type(exc).__name__})")
        with contextlib.suppress(Exception):
            route.abort()
        bound.kill_browser()

    def handle(route):
        req = route.request
        u = urlsplit(req.url)
        target = u.path + (f"?{u.query}" if u.query else "")
        if f"{u.scheme}://{u.netloc}" != ORIGIN or not target.startswith(MOUNT + "/"):
            rec.strays.append(f"{req.method} {req.url if u.netloc != urlsplit(ORIGIN).netloc else target}")
            # a stray is recorded as one and never shown, so its words are plain (the door says the owner's)
            route.fulfill(status=401, json={"error": "sign in to do this", "code": door_preview.SIGN_IN_CODE})
            return
        rec.inflight += 1
        try:
            rest = target[len(MOUNT):]
            headers = {k: v for k, v in req.headers.items() if k.lower() not in _DROP_REQUEST}
            # as the door forwards the owner's request (frontdoor.py Door._proxy)
            headers.update({"Host": f"127.0.0.1:{port}", "X-Forwarded-Proto": "https",
                            "X-Forwarded-Prefix": MOUNT, "Accept-Encoding": "identity", **srv.signed()})
            try:
                resp = route.fetch(url=srv.base + rest, headers=headers, max_redirects=0,
                                   timeout=max(bound.left(), 0.1) * 1000)
                data, status = resp.body(), resp.status
            except Exception as exc:        # noqa: BLE001 - the serve dropped the request, or never answered it
                unanswered(route, req.method, target, exc)
                return
            reply_headers = {k.lower(): v for k, v in resp.headers.items() if k.lower() not in _DROP_REPLY}
            ctype = reply_headers.get("content-type", "application/octet-stream")
            route_path = urlsplit(rest).path
            if req.method == "GET" and route_path in ("/api/status", "/api/settings") and status == 200:
                data = (status_reply if route_path == "/api/status" else settings_reply)(_json(data))
                ctype = reply_headers["content-type"] = "application/json"
            elif req.method == "GET" and ctype.startswith(_HTML) and 200 <= status < 300:
                data = stamp_shell(data, ctype)
            if req.method == "GET" and urlsplit(target).path == MOUNT + "/":
                target = MOUNT + "/"          # the shell, which the door answers whatever the page's query
            body = None
            if req.method == "POST":
                body = _json(req.post_data_buffer or b"") if req.post_data_buffer else {}
            rec.exchanges.append(Exchange(req.method, target, body, status, ctype, data, reply_headers))
            route.fulfill(status=status, headers=reply_headers, body=data)
        except Refused as exc:
            rec.strays.append(f"{req.method} {target}: {exc}")
            with contextlib.suppress(Exception):
                route.abort()
        except Exception as exc:            # noqa: BLE001 - the page or Chromium went before the reply reached it
            if not rec.unanswered:          # else the walk is ending for that one already
                unanswered(route, req.method, target, exc)
        finally:
            rec.inflight -= 1

    with bound.recording(), sync_playwright() as pw:
        bound.started = True                # the driver answered: from now a stop kills Chromium alone
        try:
            browser = launch_chromium(pw)
            bound.stop()                    # a stop that came before Chromium was there to kill
            ctx = browser.new_context(viewport=VIEWPORT, color_scheme="dark", service_workers="block")
            ctx.route("**/*", handle)
            page = ctx.new_page()
            page.set_default_timeout(max(bound.left(), 1) * 1000)
            walk(page, rec)
            browser.close()
        except BaseException:
            bound.kill_browser()            # not browser.close(); sync_playwright's exit stops the driver
            if rec.unanswered:              # the walk ended for a request the serve never answered
                raise Refused("the page got no reply to " + "; ".join(rec.unanswered)) from None
            raise
    return rec


def quiet(page, rec: Recording, settle_ms: int = 400) -> None:
    """Wait until the page has nothing in flight (kssession.js settled) and no request has reached the builder for
    ``settle_ms``."""
    page.evaluate("async () => { if (window.KSession && KSession.settled) await KSession.settled(); }")
    seen, still = len(rec.exchanges), 0
    while still < settle_ms:
        page.wait_for_timeout(100)
        if len(rec.exchanges) != seen or rec.inflight:
            seen, still = len(rec.exchanges), 0
        else:
            still += 100
    page.evaluate("async () => { if (window.KSession && KSession.settled) await KSession.settled(); }")


#: the guide and the pages it links to, which a visitor reads as a person does (the guide's images load lazily, so
#: walk asks for every one)
DOC_PAGES = ("guide.html", "sassref.html", "pair.html", "dsl.html", "planref.html")
#: the Execution pane's tabs a visitor can look at (uicaps.js tabs; h5 opens the H5 Explorer)
TABS = ("overview", "launch", "compiler", "sweep", "timing", "ktime", "waveform", "sasstrace", "profile", "stdout",
        "details", "h5")


def walk(page, rec: Recording, url: str = ORIGIN + MOUNT + "/?welcome=auto") -> None:
    """Every pane and tab a visitor can look at on the page at ``url``, with real clicks, waiting for quiet after
    each, and then each of DOC_PAGES. ``rec`` needs only ``exchanges`` (a list that grows by one for each request)
    and ``inflight``. The page opens as on a visitor's first visit: ``?welcome=auto`` lets the Welcome open in a
    browser a script drives, as it opens in theirs (welcome.js), and the walk closes it."""
    page.goto(url)
    page.wait_for_function("() => document.querySelectorAll('#sass .row[data-i]').length > 0")
    quiet(page, rec)
    if page.evaluate("() => !!(window.KWelcome && KWelcome.isOpen())"):
        page.keyboard.press("Escape")             # a first visit's Welcome, which a visitor reads first
        quiet(page, rec)
    # each pane in the tab row, then the Advanced menu's
    for pid in page.eval_on_selector_all(".pane-pill[data-pane]", "els => els.map(e => e.dataset.pane)"):
        pill = page.locator(f'.pane-pill[data-pane="{pid}"]').first
        if pill.is_visible() and pill.get_attribute("aria-pressed") != "true":
            pill.click()
            quiet(page, rec)
    adv = page.locator(".pb-adv-menu > summary")
    if adv.count() and adv.is_visible():
        adv.click()
        quiet(page, rec)
        for pid in page.eval_on_selector_all(".pb-adv-pop button[data-pane]", "els => els.map(e => e.dataset.pane)"):
            if not page.locator(".pb-adv-menu").first.evaluate("e => e.open"):
                adv.click()
            page.locator(f'.pb-adv-pop button[data-pane="{pid}"]').first.click()
            quiet(page, rec)
    menu = page.locator(".pb-layout-menu > summary")
    if menu.count() and menu.is_visible():
        menu.click()
        quiet(page, rec)
        page.keyboard.press("Escape")
    for tab in TABS:
        btn = page.locator(f"#opTab-{tab}")
        if btn.count() and btn.is_visible():
            btn.click()
        else:
            page.evaluate("t => window.OutputPane && OutputPane.selectTab(t)", tab)
        quiet(page, rec)
        # the Power & clocks card of the starter's recorded run asks power_get only once it is open, and again for
        # each round a visitor picks (powercard.js). An opened card leaves the :not([open]) match, so take the first
        # closed one each time, at most as many times as there were closed cards
        closed = page.locator("details.tm-power:not([open]) > summary:visible")
        for _ in range(closed.count()):
            if not closed.count():
                break
            closed.first.click()
            quiet(page, rec)
        rounds = page.locator("details.tm-power[open] [data-pw-round]:visible")
        for i in range(rounds.count()):
            rounds.nth(i).click()
            quiet(page, rec)
    row = page.locator("#sass .row[data-i]").first
    row.hover()
    quiet(page, rec)
    row.click()
    quiet(page, rec, 1000)
    # the pages beside it, at the origin the walk was given (a test's own door), then back to the kernel's page,
    # which the caller goes on looking at
    u = urlsplit(url)
    for name in DOC_PAGES:
        page.goto(f"{u.scheme}://{u.netloc}{MOUNT}/{name}")
        page.evaluate("() => document.querySelectorAll('img[loading=lazy]').forEach(i => { i.loading = 'eager'; })")
        quiet(page, rec)
    page.goto(url)
    page.wait_for_function("() => document.querySelectorAll('#sass .row[data-i]').length > 0")
    quiet(page, rec)


# --- what becomes an entry ------------------------------------------------------------------------------------------

def _page_name(path: str) -> "str | None":
    """The name in webui/ of the page file that ``path`` (under the mount, query included) names, spelled exactly as
    the path spells it before its query ("index.html" for the mount itself), or None for a name of data/ or one with
    an empty segment (// or a last /), a . or .. segment, a backslash, a % or a character that is not printable. So
    a file has one spelling, and no parse of a URL, which reads //x as a host, can bind a path to another file."""
    if not path.startswith(MOUNT + "/"):
        return None
    name = path[len(MOUNT) + 1:].split("?", 1)[0] or "index.html"
    parts = name.split("/")
    if (not name.isprintable() or "%" in name or "\\" in name or parts[0] == "data"
            or any(part in ("", ".", "..") for part in parts)):
        return None
    return name


def _page_file(root: Path, path: str) -> "Path | None":
    """The file of webui/ in the tree ``root`` that ``path`` names (_page_name), or None. It may be a symbolic link to
    a file elsewhere in the tree, as webui/tooltips.js is the ISA viewer's."""
    name = _page_name(path)
    if name is None:
        return None
    f = root / door_preview.WEBUI / name
    try:
        return f if f.is_file() and root.resolve() in f.resolve().parents else None
    except (OSError, ValueError):                   # ValueError: a NUL in the name
        return None


# The serve names the page's own scripts and stylesheets in packs (KernelScope's serve/shellpack.py): a script that
# runs each file in turn as an entry of its own, a style, an inline script or the code of a function of its own, each
# after a line that names its form, its file and how many bytes the entry holds after that line. The builder takes a
# pack only in exactly that form, in the words the door reads a pack's files with (door_preview.PACK_HEAD and on),
# which are shellpack.py's and change with them (test_preview_build.py checks they agree).
PACK_HEAD, _PACK_WORDS, _PACK_TAIL, _PACK_ENTRY = (door_preview.PACK_HEAD, door_preview.PACK_WORDS,
                                                    door_preview.PACK_TAIL, door_preview.PACK_ENTRY)
_PACK_PATH = re.compile(re.escape(MOUNT) + r"/pack\.js\?v=[0-9a-f]+&p=[0-9a-f]{8}&f=([A-Za-z0-9_][A-Za-z0-9_.-]*"
                        r"\.(?:js|css)(?:,[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:js|css))*)")
_pack_suffix = door_preview.pack_suffix


def _pack_entry(form: str, name: str, data: bytes) -> bytes:
    """The serve's entry for the file ``name`` of bytes ``data`` in ``form`` (shellpack.py entry)."""
    words = _PACK_WORDS[form]
    if form == "code":
        body = words[0] + data + words[1]
    else:
        body = words[0] + json.dumps(data.decode("utf-8") + _pack_suffix(name), ensure_ascii=False).encode() + words[1]
    return b"// ks-pack %s %s %d\n" % (form.encode(), name.encode(), len(body)) + body


def pack_names(path: str) -> "list[str] | None":
    """The files of webui/ a pack's path names (MOUNT/pack.js?v=<token>&p=<form>&f=<name>,<name>...), each once, or
    None. Its bytes are checked whole (pack_of_page_files), so its form (p) needs no check of its own."""
    m = _PACK_PATH.fullmatch(path)
    names = m.group(1).split(",") if m else None
    return names if names and len(set(names)) == len(names) else None


def pack_of_page_files(path: str, data: bytes, pages: "dict[str, str]",
                       emptied: "dict[str, str] | None" = None) -> bool:
    """Whether ``data`` is the serve's pack of the files its ``path`` names, each its bytes at the build's commit as
    ``pages`` (page_files) names them, or a script's bytes with its comment lines emptied as ``emptied``
    (emptied_pages) names them, in that order, and not one byte else: the pack's first words, then for each
    file its entry's line and the file in its form's words (a stylesheet a style, a script an inline script or a
    function's code), then the pack's last words, and nothing between. The pack is rebuilt from the files it holds
    and must be the same bytes.
    Anything else is no pack, and the scan then reads it as plain text."""
    emptied = emptied or {}
    names = pack_names(path)
    if names is None or not (data.startswith(PACK_HEAD) and data.endswith(_PACK_TAIL)):
        return False
    rebuilt, at = [PACK_HEAD], len(PACK_HEAD)
    try:
        for name in names:
            m = _PACK_ENTRY.match(data, at)
            if m is None or m.group(2).decode() != name or (m.group(1) == b"style") != name.endswith(".css"):
                return False
            form, size = m.group(1).decode(), int(m.group(3))
            words = _PACK_WORDS[form]
            piece, at = data[m.end():m.end() + size], m.end() + size
            if len(piece) < len(words[0]) + len(words[1]) or not (
                    piece.startswith(words[0]) and piece.endswith(words[1])):
                return False
            inner = piece[len(words[0]):len(piece) - len(words[1])]
            if form != "code":
                text = json.loads(inner.decode("utf-8"))
                if type(text) is not str or not text.endswith(_pack_suffix(name)):
                    return False
                inner = text[:len(text) - len(_pack_suffix(name))].encode("utf-8")
            if blob_id(inner) not in (pages.get(name), emptied.get(name)):
                return False
            rebuilt.append(_pack_entry(form, name, inner))
    except (ValueError, RecursionError):    # not UTF-8, not JSON (or JSON nested past the stack), a lone surrogate
        return False
    return at == len(data) - len(_PACK_TAIL) and data == b"".join(rebuilt) + _PACK_TAIL


def judge(rec: Recording, root: Path, kernel: str) -> "list[Exchange]":
    """The entries of a recording, one per request, or Refused naming every request no allowlist takes."""
    routes = [re.compile(r.format(kernel=re.escape(kernel))) for r in GET_ROUTES]
    bad, kept, seen = rec.strays + [f"{r}, which got no reply" for r in rec.unanswered], [], set()
    for ex in rec.exchanges:
        rest = ex.path[len(MOUNT) + 1:]
        route = urlsplit(rest).path
        if not 200 <= ex.status < 300:
            bad.append(f"{ex.method} {ex.path} answered {ex.status}")
            continue
        if ex.method == "GET":
            packed = pack_names(ex.path)
            ok = any(r.fullmatch(rest) for r in routes) or (
                not route.startswith(("api/", "data/", "mcp")) and _page_file(root, ex.path) is not None) or (
                packed is not None and all(_page_file(root, f"{MOUNT}/{name}") is not None for name in packed))
        else:
            op, body = route[4:], {k: v for k, v in (ex.body or {}).items() if k not in door_preview.VOLATILE}
            ok = (ex.method == "POST" and route.startswith("api/") and op in POST_READS
                  and (POST_READS[op] is None or set(body) <= POST_READS[op]))
        if not ok:
            keys = sorted(set(ex.body or {}) - set(door_preview.VOLATILE))
            bad.append(f"{ex.method} {ex.path}" + (f" with {', '.join(keys)}" if keys else ""))
            continue
        key = (ex.method, ex.path, door_preview.body_key(json.dumps(ex.body or {}).encode()) if ex.body is not None
               else "")
        if key not in seen:
            seen.add(key)
            kept.append(ex)
    if bad:
        raise Refused("the page asked for what no allowlist of the builder takes: " + "; ".join(sorted(set(bad))))
    return kept


def neutral(entries: "list[Exchange]", scratch: Path, root: Path) -> None:
    """Rename the scratch folder and the checkout in every reply (NEUTRAL_SCRATCH, NEUTRAL_ROOT), as each is written
    (_written), and drop the UNREAD fields and, at any depth, the UNREAD_ANYWHERE ones, in place. Every reply is read
    as JSON, not only one whose bytes hold a name, as JSON may write a key with escapes, which it reads as the name. A
    reply that is no JSON keeps its bytes, and the scan looks for the boot id in it; one that is JSON keeps its bytes
    when it held no such field, but for an op with UNREAD fields, whose JSON is always written anew. Raises Refused for
    JSON nested too deep to read, which could hide a field."""
    for ex in entries:
        for real, name in ((scratch, NEUTRAL_SCRATCH), (root, NEUTRAL_ROOT)):
            for p in sorted({w for p in (str(real), os.path.realpath(real)) for w in _written(p)}, key=len,
                            reverse=True):
                ex.data = ex.data.replace(p, name)
        try:
            doc = json.loads(ex.data)
        except ValueError:
            continue
        except RecursionError:
            raise Refused(f"the reply to {ex.method} {ex.path} is JSON nested too deep to read") from None
        drop = UNREAD.get(urlsplit(ex.path).path.rsplit("/api/", 1)[-1], ()) if ex.method == "POST" else ()
        changed = bool(drop) and isinstance(doc, dict)
        if changed:
            for name in drop:
                if not name.startswith("*."):
                    doc.pop(name, None)
                    continue
                for v in doc.values():
                    for block in (v if isinstance(v, list) else [v]):
                        if isinstance(block, dict):
                            block.pop(name[2:], None)
        changed |= _drop_anywhere(doc, UNREAD_ANYWHERE)
        if changed:
            # a lone surrogate, which JSON reads from an escape, is written back as that escape, as UTF-8 has no bytes
            # for it
            ex.data = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "backslashreplace")


def _drop_anywhere(doc, names) -> bool:
    """Drop the keys ``names`` from every object in the JSON value ``doc``, however deep, in place; whether it held
    one."""
    dropped = False
    values = [doc]
    while values:
        value = values.pop()
        if isinstance(value, dict):
            for name in names:
                if name in value:
                    del value[name]
                    dropped = True
            values.extend(value.values())
        elif isinstance(value, list):
            values.extend(value)
    return dropped


# --- nothing of anyone's ----------------------------------------------------------------------------------------------

def _addresses() -> "set[str]":
    """The box's own IPv4 and IPv6 addresses, but loopback's: each interface's first IPv4 address (SIOCGIFADDR),
    every local IPv4 address the kernel routes to the box (the "/32 host LOCAL" lines of /proc/net/fib_trie, a second
    address of an interface among them), and every IPv6 address."""
    out = set()
    with contextlib.suppress(OSError):
        for _i, name in socket.if_nameindex():
            with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))  # SIOCGIFADDR
                out.add(socket.inet_ntoa(packed[20:24]))
    with contextlib.suppress(OSError), open("/proc/net/fib_trie") as f:
        lines = f.read().splitlines()
        out.update(line.split()[-1] for line, after in zip(lines, lines[1:]) if after.strip() == "/32 host LOCAL")
    with contextlib.suppress(OSError), open("/proc/net/if_inet6") as f:
        for line in f:
            raw = bytes.fromhex(line.split()[0])
            out.add(socket.inet_ntop(socket.AF_INET6, raw))
    return {a for a in out if not a.startswith("127.") and a not in ("::1", "0.0.0.0", "::")}


_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASS|KEY|AUTH|COOKIE|CREDENTIAL|SESSION|PRIVATE", re.I)
# a system folder in a removed variable's list says nothing of the box's people
_SYSTEM_PATH = re.compile(r"^/(usr|bin|sbin|lib|lib64|etc|opt|snap|var/lib)(/|$)")


#: the fewest characters a login or a host name of the build box may have: the scan could not look for a shorter one,
#: which every page holds (two letters of a word, a name in a script), so the build refuses such a box (check_names)
NAME_SHORTEST = 3


#: the variables that name the builder's login, whose values _names looks for as the build box's user name (a whole
#: word, its case kept) and _environment_values as any variable's, but the product's own name (PRODUCT_NAME)
LOGIN_VARIABLES = ("USER", "LOGNAME")
#: the product's own name, which the page's files hold ("in a kernelgod checkout", webui/atlaspane.js): a login of
#: that name, as the host's, tells nothing of the box, so _names does not look for it
PRODUCT_NAME = "kernelgod"


def _names() -> "list[tuple[str, str]]":
    """(kind, name) for each login name and host name of the build box that the scan looks for: the account's and
    each LOGIN_VARIABLES value, but the product's own name (PRODUCT_NAME)."""
    me = pwd.getpwuid(os.getuid())
    logins = {me.pw_name, *(os.environ.get(v, "").strip() for v in LOGIN_VARIABLES)} - {"", PRODUCT_NAME}
    names = [("the build box's user name", u) for u in sorted(logins)]
    host = socket.gethostname()
    return names + [("the build box's host name", h)
                    for h in sorted({host, socket.getfqdn(), host.split(".")[0]} - {"", "localhost"})]


def _written(path: str) -> "set[bytes]":
    """``path`` as UTF-8 and, when it is not ASCII, as C writes its bytes past ASCII (nvcc's \\303\\251 in the .file
    lines of PTX), and each as a JSON string writes it (json.dumps' \\u00e9 and \\\\303), so a checkout or scratch
    folder of such a name is renamed however a reply writes it. The scan reads none of C's escapes."""
    raw = path.encode()
    if raw.isascii():
        return {raw}
    octal = "".join(f"\\{b:03o}" if b > 127 else chr(b) for b in raw)
    return {raw, octal.encode(), *(json.dumps(spelled)[1:-1].encode() for spelled in (path, octal))}


#: where Linux keeps the id of the box's current boot, which a serve's patch records carry in their writer token
#: (UNREAD_ANYWHERE): the scan refuses any reply that still holds it
BOOT_ID = Path("/proc/sys/kernel/random/boot_id")


def _boot_id() -> str:
    """The box's boot id (BOOT_ID), or "" where it cannot be read."""
    try:
        return BOOT_ID.read_text().strip()
    except OSError:
        return ""


def check_names() -> None:
    """Refused, before the build starts anything, when a login or host name of the box is shorter than NAME_SHORTEST,
    naming the kind but not the name, and what to do."""
    for kind, name, other in (("the build box's user name", "the build box's user name",
                               "build as another user, one whose login name has"),
                              ("the build box's host name", "the build box's host name, or its first label,",
                               "build on another box, one whose host name and its first label have")):
        if any(k == kind and len(value) < NAME_SHORTEST for k, value in _names()):
            raise Refused(f"{name} has fewer than {NAME_SHORTEST} characters, too few for the scan to look for: every "
                          f"page would hold it. To build a preview, {other} {NAME_SHORTEST} or more")


def secrets_of_box(root: Path, scratch_dirs, keys=()) -> "list[tuple[str, re.Pattern, tuple]]":
    """(kind, pattern, needles) for every value of the build box a snapshot must not hold, ``keys`` among them (the
    throwaway serve's: Serve.key, which no variable of the builder holds): the pattern finds it, and a text that holds
    none of the needles, case aside, cannot match, which keeps a scan of 13 MB to seconds. The one needle is the
    value as the box has it, longest first. The values stay in the patterns and are never printed."""
    me = pwd.getpwuid(os.getuid())
    home = os.path.expanduser("~")
    words = []                                        # (kind, literal, whole word)
    for h in {home, me.pw_dir, os.path.realpath(home)}:
        words.append(("the build box's home directory", h, False))
    words += [(kind, name, True) for kind, name in _names()]
    for a in _addresses():
        words.append(("an address of the build box", a, True))
    words.append(("the build box's boot id", _boot_id(), False))
    for d in scratch_dirs:
        for p in {str(d), os.path.realpath(d)}:
            words.append(("the builder's scratch folder", p, False))
    for p in {str(root), os.path.realpath(root)}:
        words.append(("the repo root's path", p, False))
    for key in keys:
        words.append(("the throwaway serve's key", key, False))
    words += [(kind, value, False) for kind, _name, value in _environment_values()]
    out = []
    words.sort(key=lambda word: -len(word[1]))        # longest first, as _kinds names the first value of a kind found
    for kind, lit, whole in words:
        if lit and len(lit) >= NAME_SHORTEST and lit != "/":
            pat = re.escape(lit)
            # A login name is matched as written: Linux keeps its case, and the page's own comments name its owner
            # with a capital (webui/index.html), which is no account of the build box. Host names have no case.
            flags = re.I if whole and kind != "the build box's user name" else 0
            if kind == "the build box's host name":
                pat += r"(?:-\d+)?"                   # and with a dash and a process id, as rsi_core/mcp.py writes it
            if lit.isdigit():
                pat = rf"(?<!\d){pat}(?!\d)"          # a secret's number, not found inside a longer one (a size)
            out.append((kind, re.compile(rf"(?<![\w.-]){pat}(?![\w-])" if whole else pat, flags), (lit,)))
    return out


#: the kinds of the values of the builder's environment that scan looks for (_environment_values)
_ENV_SECRET = "a token or secret of the builder's environment"
_ENV_PIECE = "a piece of a token or secret of the builder's environment"
_ENV_VALUE = "a value of an environment variable the serve did not get"

#: the fewest characters a part of a variable's value, or a piece of a secret's, has to be looked for: a shorter one
#: is a word of many a reply. A piece read from UTF-8 text counts its UTF-8 bytes (_is_piece)
PIECE_SHORTEST = 8
#: a run of the characters a token holds (letters, digits and "_.~+/%-"), with base64's "=" padding when a character
#: no token holds, or the end, comes after it
_TOKEN_RUN = re.compile(r"[\w.~+/%-]+(?:=+(?![\w.~+/%-]))?")
#: a character that separates the fields of a credential: white space, or one of _DELIMITER_CHARS, a quote, a bracket,
#: or a separator of a list, an assignment or a user's address ("someone@host"); a piece of a secret starts and ends
#: next to one (_spans)
_DELIMITER_CHARS = "=:;,&@\"'()[]{}<>|"
_DELIMITER = re.compile(r"[\s" + re.escape(_DELIMITER_CHARS) + "]")
_NOT_DELIMITER = re.compile(r"[^\s" + re.escape(_DELIMITER_CHARS) + "]")
#: what ends an item of a list or an assignment's value (white space, a quote, ";", "&", "," or "@", as after a URL's
#: password), and what starts one (white space, a quote, ";", "&", ",", "=" or ":"): a piece may start just after an
#: item's start, and end just before its end, whatever other delimiter stands there (_spans)
_ITEM_END = re.compile(r"""[\s"';&,@]""")
_ITEM_START = re.compile(r"""[\s"';&,=:]""")
#: a quoted string, in double quotes (with JSON's escapes, and to the end when it is never closed, a lone backslash at
#: the end too, so a text of escaped quotes is read once) or single ones; how many strings deep a secret's value is
#: read (_secret_pieces); and a URL, its scheme bounded as SHAPES bounds one, its host in brackets when it is an IPv6
#: address, up to what cannot be in one (white space, a quote, an angle bracket or a brace; a password or a path may
#: hold a parenthesis)
_QUOTED = re.compile(r""""((?:[^"\\]|\\.|\\\Z)*+)(")?|'([^']*)'""", re.S)
QUOTED_DEEPEST = 4
_URL = re.compile(r"""[A-Za-z][A-Za-z0-9+.-]{0,31}://[^\s"'<>{}]+""")


def _json_string(text: str) -> str:
    """``text``, the inside of a double-quoted string, with JSON's escapes undone, or as it is when it is no JSON."""
    try:
        return json.loads(f'"{text}"')
    except ValueError:
        return text


def _quoted(text: str):
    """Each quoted string of ``text``, keys too, a double-quoted one also with its JSON escapes undone. The strings
    are read from the left, so each closing quote pairs with its own opening one: a key's closing quote never opens
    the string after it, as in '{"password":"<to\\u0022ken>"}'."""
    for match in _QUOTED.finditer(text):
        double, _closing, single = match.groups()
        yield from (double, _json_string(double)) if double is not None else (single,)


def _item_strings(text: str) -> "set[str]":
    """The text between each two quotes of a kind in a row in ``text`` (two '"', or two "'", with no quote of that kind
    between them) that stand as an item's: white space or a delimiter, a quote too, before the first, white space, a
    delimiter or the text's end after the second, and a character between them that is no delimiter. Each pair is
    read alone, from neither side, so glue whose bytes decode to a quote (_encoded_texts), which pairs the text's
    quotes the other way from the left, keeps no string from being one (' aB3$cD ' of ')"p=" aB3$cD "', after "wiki",
    which decodes to C2 29 22), nor does a quote beside the string's own (')"" aB3$cD "' of '" aB3$cD "' after
    "wiki"), a backslash in it, or a quote of the other kind (a '"' between two "'"). A quote after an odd run of
    backslashes is escaped, so it is no quote here (' secret\\" end' of '{"p":" secret\\" end"}' is one string, not
    ' secret\\'), and a password in single quotes that ends in a backslash (" aB3$cD\\" of "p=' aB3$cD\\'" after
    "sign", which decodes to B2 28 27) has no closing quote here, a crafted residual.

    The gap between two strings is none, as its first quote closes a string after a character of it and its second
    opens one before such a character (': false, ' of '"b": false, "c"'). The text's start is no delimiter here, as a
    stretch that starts with a string is read from the left as a form, and one cut just after a string's last
    character starts with its closing quote. A run's Latin-1 reading after its last byte that is no text is a form
    only from a group, though, so a quoted password that starts it off a group is no piece (the base64 of 25 NUL
    bytes and '"aB3\xe9cD4!"'), a crafted residual. The text's end is a delimiter here, as glue's quote may
    pair the last string's opening quote with the one before ('p=" aB3$cD "' after "wiki"). So a gap is a piece
    only after a string that ends with white space or a delimiter, or an empty one, before one that starts so, or an
    empty one ('"a)": false, "(b"', ', null, ' of '["", null, ""]'), or at a text cut just after the next string's
    opening quote, an accepted refusal."""
    at, backslashes = {'"': [], "'": []}, 0
    for i, character in enumerate(text):
        if character in at and not backslashes % 2:
            at[character].append(i)
        backslashes = backslashes + 1 if character == "\\" else 0
    out = set()
    for places in at.values():
        for first, second in zip(places, places[1:]):
            if (first and _DELIMITER.match(text, first - 1)
                    and (second == len(text) - 1 or _DELIMITER.match(text, second + 1))
                    and _NOT_DELIMITER.search(text, first + 1, second)):
                out.add(text[first + 1:second])
    return out


def _fields(text: str):
    """Each value of a "key=value" item of ``text``, between "&", ";" or line ends, as a form body, a cookie or a
    KEY=value line writes it, as it is and with its percent escapes undone (_unescaped), so a password a form wrote
    with spaces at its ends ("password=%20aB3%24cD%20", "password=+aB3%24cD+", "sid=%20aB3'cD%20") is a form, and a
    piece whole, though no piece starts or ends at white space (_spans). A value that holds, as written, a '"' or two
    "'" or more is none: a JSON cut at a "=" inside one of its strings would pair its quotes the other way, so its
    punctuation would be a piece ('name":"bob' of '{"a":"x=1","name":"bob"}'). A lone "'" pairs with no other quote,
    and JavaScript's encodeURIComponent leaves it as it is. The test reads the value as written, so a JSON cut whose
    quotes are percent escapes is read, and a value that is white space, or ends in it ("PGUSER=db      "), is a
    piece whole, accepted refusals. A text with a URL in it is read so too, though _url_fields reads the
    URL's query, as a cookie may hold one beside a password ("sid=%20aB3%24cD%20; next=https://x.invalid/")."""
    for item in re.split(r"[&;\r\n]", text):
        _key, equals, value = item.partition("=")
        if equals and '"' not in value and value.count("'") < 2:
            yield value
            yield from _unescaped(value)


def _url_fields(text: str):
    """The user, the password, each segment of the path, each value of the query and the fragment of each URL in
    ``text``, each whole however many symbols it holds, as urllib reads them, each also with its percent escapes
    undone (a segment "Ab%2FCd%3D" is the token "Ab/Cd=")."""
    for match in _URL.finditer(text):
        try:
            url = urllib.parse.urlsplit(match.group())
        except ValueError:                            # a host in brackets that is no IPv6 address
            continue
        query = [v for _k, v in urllib.parse.parse_qsl(url.query, keep_blank_values=True)]
        for field in (url.username or "", url.password or "", url.fragment, *url.path.split("/"), *query):
            yield from (field, urllib.parse.unquote(field))


def _spans(text: str, places=None, utf8: bool = False) -> "set[str]":
    """The shortest stretch of ``text`` of PIECE_SHORTEST characters or more from each place a piece may start; with
    ``places``, from those places alone, the text's quotes and delimiters read whole, so a cut inside a decoded
    stretch (_encoded_texts) starts a piece without starting a text there, whose quotes would pair the other way.
    With ``utf8``, for a reading of UTF-8 text or of bytes typed in Latin-1, of PIECE_SHORTEST bytes or more in
    UTF-8, however few its characters ("Stra\xdfe1", _is_piece); a stretch so may end before the one in characters
    from the same place, so the two are passes apart (_secret_pieces).

    A piece starts at a run's start (_TOKEN_RUN), just after a _DELIMITER, or just after a slash in a run that is no
    file's path (one that starts with no "/", "~" or "."), as in an access key's "<key>/<date>/<region>", at a
    character that is no _DELIMITER; and at the text's start or just after an _ITEM_START, at a delimiter too, unless
    white space, or a quote of a string that stands as an item, stands among the delimiters there. It ends likewise:
    at a run's end (after base64's padding too), or just before a _DELIMITER or such a slash, after a character that
    is no _DELIMITER; and at the text's end or just before an _ITEM_END, after a delimiter too, with the same
    exception. So a piece holds whatever symbols a password holds inside, and a value or an item that starts or ends
    with one is a piece whole ("password=(p@ss)", "Cookie: sid=@p|ss@", "a,(p@ss),b", "sid=p@ss'", "sid=p@ss''"),
    but a JSON's '"}' ends no piece.

    Every longer stretch from the same place holds the shortest, so a reply that holds any stretch of the text from
    such a place to such an end, however long, holds a piece: one piece a place is enough. A system folder itself
    ("/var/lib", the one of 8 characters), a word of many a reply, is no piece, but a path in one is. A number is
    found only between non-digits, so a number is kept with the next stretch from its place, and a number with only
    delimiters around it ("1763500000}") is left to the number."""
    starts, ends = {0}, {len(text)}
    for run in _TOKEN_RUN.finditer(text):
        starts.add(run.start())
        ends.add(run.end())
        if not run.group().startswith(("/", "~", ".")):
            for slash in re.finditer("/", run.group()):
                ends.add(run.start() + slash.start())
                starts.add(run.start() + slash.end())
    for delimiter in _DELIMITER.finditer(text):
        if not _DELIMITER.match(text, delimiter.end()):
            starts.add(delimiter.end())
        if delimiter.start() and not _DELIMITER.match(text, delimiter.start() - 1):
            ends.add(delimiter.start())
    starts |= {item.end() for item in _ITEM_START.finditer(text)}
    ends |= {item.start() for item in _ITEM_END.finditer(text)}
    # whether white space, or a quote of a string that stands as an item (closed, with a delimiter or the text's
    # start before it and a delimiter or the text's end after it, and with a character in it that is no delimiter),
    # stands among the delimiters from each place to the next character that is no delimiter (ahead), or back from
    # each end to the one before (back): a piece neither starts nor ends there, so a JSON's '"}' or '",' is no piece's
    # end, as a short value's piece would be in every reply that holds that value. A quote that closes nothing
    # ("sid=p@ss'"), or a pair inside a value or around nothing but delimiters ("sid=p@ss''", "sid=p@ss@''"), is a
    # delimiter as any other.
    n = len(text)
    delimiter, soft = bytearray(n), bytearray(n)
    for match in _DELIMITER.finditer(text):
        delimiter[match.start()] = 1
    for match in re.finditer(r"\s", text):
        soft[match.start()] = 1
    for match in _QUOTED.finditer(text):
        double, closing, _single = match.groups()
        first, last = match.start(), match.end() - 1
        item = ((first == 0 or delimiter[first - 1]) and (last == n - 1 or delimiter[last + 1])
                and _NOT_DELIMITER.search(text, first + 1, last))
        if (double is None or closing) and item:
            soft[first] = soft[last] = 1
    ahead, back = bytearray(n + 1), bytearray(n + 1)
    for i in range(n - 1, -1, -1):
        ahead[i] = delimiter[i] and (soft[i] or ahead[i + 1])
    for i in range(1, n + 1):
        back[i] = delimiter[i - 1] and (soft[i - 1] or back[i - 1])
    # how many quotes of strings that stand as items stand before each character: a piece from a place given crosses
    # none, as one from a string's last characters or a number's would run on into the next key ('0","name',
    # '00,"role'); a credential with such quotes in it is the rest from its place (_encoded_texts)
    items = [0] * (n + 1)
    for i, character in enumerate(text):
        items[i + 1] = items[i] + (soft[i] and character in "\"'")
    starts = sorted(start for start in (starts if places is None else places) if start < n and not ahead[start])
    ends = sorted(end for end in ends if end > 0 and not back[end])
    # how many characters before each place are no delimiter (plain), how many are digits, and how many numbers (runs
    # of digits) start before it; and for each end, the first end past the next character from it that is no
    # delimiter (past): so a stretch is told to be a number with only delimiters around it (_number_in_delimiters)
    # without a copy of it. A stretch holds one number when one starts in it, or when its place is inside a number,
    # which only a place given is.
    plain, digits, numbers = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
    for i, character in enumerate(text):
        digit = character.isdigit()
        plain[i + 1] = plain[i] + (not delimiter[i])
        digits[i + 1] = digits[i] + digit
        numbers[i + 1] = numbers[i] + (digit and not (i and text[i - 1].isdigit()))
    next_plain = list(range(n + 1))
    for i in range(n - 1, -1, -1):
        if delimiter[i]:
            next_plain[i] = next_plain[i + 1]
    past, j = [0] * len(ends), 0
    for k, end in enumerate(ends):
        j = max(j, k + 1)
        while j < len(ends) and ends[j] <= next_plain[end]:
            j += 1
        past[k] = j
    # how long the text is before each place: in characters, or with ``utf8`` in UTF-8 bytes (U+0080 to U+07FF take
    # 2, the rest of the first plane 3, and the planes above 4; a surrogate counts 3, and its piece is no text)
    size = list(range(n + 1))
    if utf8:
        for i, character in enumerate(text):
            point = ord(character)
            size[i + 1] = size[i] + (1 if point < 0x80 else 2 if point < 0x800 else 3 if point < 0x10000 else 4)

    def number_in_delimiters(start, end, inside):
        count = digits[end] - digits[start]
        return (count >= PIECE_SHORTEST and plain[end] - plain[start] == count and count < end - start
                and numbers[end] - numbers[start] + inside == 1)

    # from the last place back: a place whose piece would end where a later place's piece ends holds that piece, so
    # it needs none of its own; so the pieces kept end at distinct ends, but for a number, which is kept as its own
    # digits, once, while the walk goes on from its place; and their length together is in proportion to the text
    # however many places a run of delimiters gives ("=" * n). A number with only delimiters around it
    # stays one to each end before the next character that is no delimiter, so the walk goes on past those at once.
    # The first end far enough from a place (first) moves back with the place, so the walk takes time in proportion
    # to the text too. A place given inside a number gives no piece of digits alone, as those would be a piece of the
    # number ("63500000" of 1763500000), nor of its digits with only delimiters around them ("63500000,"), but the
    # walk goes on to the next stretch from it.
    out, taken, first = set(), set(), len(ends)
    for start in reversed(starts):
        inside = start > 0 and text[start - 1].isdigit() and text[start].isdigit()
        while first and size[ends[first - 1]] >= size[start] + PIECE_SHORTEST:
            first -= 1
        k = first
        while k < len(ends) and ends[k] not in taken:
            end = ends[k]
            if places is not None and items[end] - items[start]:
                break
            if number_in_delimiters(start, end, inside):
                k = past[k]
                continue
            k += 1
            if end - start <= len("/var/lib/") and _SYSTEM_PATH.fullmatch(text[start:end]):
                continue
            if not (inside and digits[end] - digits[start] == end - start):
                out.add(text[start:end])
            if digits[end] - digits[start] < end - start:          # no number, which is kept with the next stretch
                taken.add(end)
                break
    return out


def _number_in_delimiters(piece: str) -> bool:
    """Whether ``piece`` is a number with only delimiters around it ("1763500000}", "12345678 "), which is left to
    the number's own needle, found only between non-digits, when the number is long enough to be looked for by
    itself. _spans tells a stretch of a text so by its counts."""
    first, last = _NOT_DELIMITER.search(piece), _NOT_DELIMITER.search(piece[::-1])
    number = piece[first.start():len(piece) - last.start()] if first else ""
    return number != piece and len(number) >= PIECE_SHORTEST and number.isdigit()


def _secret_pieces(value: str) -> "set[str]":
    """The pieces of a secret's value: the stretches (_spans) of each of its forms, and each form but the value as
    written whole, as it is (a password in quotes may start or end with a space, or be spaces), if it is a piece by
    _is_piece; and each of those with a space inside it with each such space written as a form writes it, "+".

    Its forms are the value as written and with its percent escapes undone, a form's "+" read as a space or not
    (_unescaped); each quoted string in those, keys too, with its JSON escapes undone too, each field of a URL in those
    (_url_fields, whose path's segments are pieces though a file's path is not cut at its slashes, as its folder
    names, "kernelgod", are words of many a reply), each value of a "key=value" item of a form body, a cookie or a
    KEY=value line in those (_fields, so a password with spaces at its ends is a piece whole), and each stretch of
    text that a base64 or a hex run in those decodes to (_encoded_texts, whose pieces of a credential glued to a word
    are pieces as they are, not forms); and the quoted strings, fields and decoded texts of those in turn, each also
    unescaped, to QUOTED_DEEPEST deep (a JSON held in a string or in a URL's query, or percent-encoded, or base64 of
    one). A name in the value is a piece as any word of it is, as a token may key a map ('{"<token>": "admin"}') and a
    word may be the password ("alice:password@host"); the page's shell holds no usual name of a credential's field
    (test_the_stamped_shell_passes_a_box_whose_secret_holds_a_login).

    A piece is measured as a reply in UTF-8 holds it: a form, glued piece or stretch read from UTF-8 text, or from
    bytes typed in Latin-1 (a Basic header's "ab:Stra\xdfe1", "p=Stra%DFe1"), in its UTF-8 bytes, so "Stra\xdfe1"
    and "aB3\xe9cD!", 7 characters in 8 bytes, are pieces; and a Latin-1 reading of UTF-8 bytes in characters, a byte
    each, as its UTF-8 reading is measured in bytes already (_typed_in_latin_1). Each form's stretches are counted in
    characters too, apart, as a stretch counted in bytes may be too short to be looked for (two emoji, 8 bytes, are
    under the 3 characters secrets_of_box looks for). So a reply that holds a stretch of a secret under 8 characters
    that takes 8 bytes or more ("M\xfcnchen", a word of 4 Cyrillic letters, '\xf1\xe9","y' of '{"x":"\xf1\xe9","y":2}')
    is refused, naming the variable, an accepted refusal. Each piece that is no ASCII is a piece read as
    Latin-1 too, its UTF-8 bytes a character each, as a reply that read the secret so holds it ("aB3\xc3\xa9cD4!" of
    "aB3\xe9cD4!"), and as a text that holds a character whose bytes are no text so (U+00C9 is C3 89) is no Latin-1
    form (_encoded_texts).

    So the token of "token=<token>", "password=<!p@ss&w0rd!>", "password=(<p@ss>)", "Cookie: sid=(<p@ss>)",
    '{"key": "<to\\"ken>"}', '{"<token>": "admin"}', "a=1;b=<token>", "Credential=<key>/<date>/<region>",
    "https://[::1]:8443/auth/<token>", "postgres://user:<p%40ssw0rd>@host", "password=<p@ss+w0rd>",
    "password=<p@ss w0rd>" (found as "p@ss+w0rd" too) or "Basic <base64 of user:p@ss>" is a piece, and so is a word of
    the value (the "credentials" of a URL's path), which scan does not look for in a page file."""
    texts = {value, *_unescaped(value)}
    # which forms and glued pieces are measured in UTF-8 bytes beyond ASCII (utf8): the value, what is read from it as
    # it is or with its percent escapes undone (_unescaped), what a run decodes to read as UTF-8, and a Latin-1 reading
    # of bytes typed in Latin-1 (_encoded_texts, _typed_in_latin_1); the rest are Latin-1 readings of UTF-8 bytes, one
    # character a byte, counted in characters
    forms, glued, utf8 = set(texts), set(), set(texts)
    for _depth in range(QUOTED_DEEPEST):
        strings = set()
        for text in texts:
            decoded, decoded_pieces, decoded_utf8 = _encoded_texts(text)
            fields = {*_quoted(text), *_url_fields(text), *_fields(text)}
            strings |= fields | decoded
            utf8 |= decoded_utf8 | (fields if text in utf8 else set())
            for piece in decoded_pieces:
                undone = {piece} | {undone for undone in _unescaped(piece) if not undone.isdigit()}
                glued |= undone
                if piece in decoded_utf8:
                    utf8 |= undone
        utf8 |= {undone for string in strings & utf8 for undone in _unescaped(string)}
        texts = (strings | {undone for string in strings for undone in _unescaped(string)}) - forms
        forms |= texts
    # each form's stretches in characters, and, for one measured in UTF-8 bytes that is no ASCII, in its bytes too, as
    # a pass apart: a stretch counted in bytes may be shorter, and its end would keep the longer stretch from the same
    # place from being a piece of its own (two emoji, 8 bytes, of "sid=<two emoji>@Ab3!x", too short to be looked for
    # by secrets_of_box, or 4 Cyrillic letters, 8 bytes, before "@Xy!", by BINARY_SHORTEST in a decoded run's view)
    pieces = ({form for form in forms - {value} if _is_piece(form, form in utf8)}
              | {piece for piece in glued if _is_piece(piece, piece in utf8)}
              | {piece for form in forms for piece in _spans(form)}
              | {piece for form in forms & utf8 if not form.isascii() for piece in _spans(form, utf8=True)})
    # spelled from each piece, not from its text, as a text's own structure spelled so loses the quotes that keep a
    # short value from being a piece ('{"user":+"someone"}' gives 'someone"'); its spaces at its ends too (" p@ss " goes
    # out as "+p@ss+"), but a number with white space around it is left to the number before its spaces are "+"
    plus = {piece.replace(" ", "+") for piece in pieces | {value} if " " in piece and not _number_in_delimiters(piece)}
    pieces |= {piece for piece in plus if _is_piece(piece, True)}
    # and each that is no ASCII with its UTF-8 read as Latin-1: "aB3\xe9cD4!" of "pass=aB3\xe9cD4!&user=\xc9mile" as
    # "aB3\xc3\xa9cD4!", which no Latin-1 form of the text holds (_encoded_texts), and "Stra\xdfe1" as
    # "Stra\xc3\x9fe1". That is a needle alone, never a form whose token runs or quotes are read, so it may hold a
    # byte that is no text in Latin-1 (9F of U+00DF, C3 9F); a piece that is no text itself, as one with a surrogate
    # of a value that is no UTF-8, gives none, as a surrogate has no UTF-8
    latin = {piece.encode("utf-8").decode("latin-1") for piece in pieces
             if not piece.isascii() and not _NOT_TEXT.search(piece)}
    return pieces | {piece for piece in latin if _is_piece(piece)}


def _is_piece(form: str, utf8: bool = False) -> bool:
    """Whether a form of a secret's value is a piece: of PIECE_SHORTEST characters or more, or, with ``utf8``, for a
    reading of UTF-8 text or of bytes typed in Latin-1, of PIECE_SHORTEST bytes or more in UTF-8, as a reply in UTF-8
    holds it ("Stra\xdfe1", 7 characters in 8 bytes); no system folder itself ("/var/lib", a word of many a reply),
    and no number with only delimiters around it, which is left to the number."""
    size = len(form.encode("utf-8", "surrogatepass")) if utf8 and not form.isascii() else len(form)
    return size >= PIECE_SHORTEST and not _SYSTEM_PATH.fullmatch(form) and not _number_in_delimiters(form)


def _unescaped(text: str) -> "set[str]":
    """``text`` with its percent escapes undone, with a form's "+" read as a space and not: as UTF-8, as urllib reads
    them, and with escapes whose bytes are no UTF-8 read as Latin-1 (_unquote_utf8_or_latin_1), so "p=aB3%E9cD4!" is
    "p=aB3\xe9cD4!" too, where urllib reads U+FFFD for "%E9"."""
    plus = text.replace("+", " ")
    return {urllib.parse.unquote(text), urllib.parse.unquote(plus),
            _unquote_utf8_or_latin_1(text), _unquote_utf8_or_latin_1(plus)}


#: a run of percent escapes, and each byte that is no UTF-8 as surrogateescape writes it (U+DC80 to U+DCFF), to the
#: Latin-1 character it is
_PERCENT_RUN = re.compile(r"(?:%[0-9A-Fa-f]{2})+")
_ESCAPED_TO_LATIN_1 = {0xDC00 + byte: byte for byte in range(0x80, 0x100)}


def _unquote_utf8_or_latin_1(text: str) -> str:
    """``text`` with each run of percent escapes undone as UTF-8 where its bytes are UTF-8, and as Latin-1, a byte a
    character, where they are not: "aB3%E9cD4!" is "aB3\xe9cD4!", as a form a person typed in Latin-1 sends it. A
    Latin-1 reading of the whole run would read UTF-8 escapes ("%C3%A9") as two characters ("\xc3\xa9"), which,
    measured in UTF-8 bytes as a reading of the secret is (_is_piece), would count each byte of the UTF-8 twice, so
    a word of 3 Cyrillic letters would be a piece; here they are the one character they are ("\xe9")."""
    return _PERCENT_RUN.sub(lambda run: bytes.fromhex(run.group().replace("%", "")).decode(
        "utf-8", errors="surrogateescape").translate(_ESCAPED_TO_LATIN_1), text)


#: a character beyond ASCII that bytes read as UTF-8 make, but for one that stands for a byte that is no UTF-8
_UTF8_CHARACTER = re.compile("[^\x00-\x7f\udc80-\udcff]")


def _typed_in_latin_1(raw: bytes) -> bool:
    """Whether ``raw`` holds bytes beyond ASCII and none of them is in a UTF-8 character (b"ab:Stra\xdfe1"): a text
    typed in Latin-1, whose reading so is measured in the UTF-8 bytes its characters take, as a reply in UTF-8 holds
    them, so a 7-character password in 8 bytes of UTF-8 is a piece (_is_piece). A Latin-1 reading of UTF-8 text
    ("aB3\xc3\xa9cD" of "aB3\xe9cD") is counted in characters, as its UTF-8 reading is measured in bytes already, and
    measured so it would count each byte of the UTF-8 twice."""
    return not raw.isascii() and not _UTF8_CHARACTER.search(raw.decode("utf-8", errors="surrogateescape"))


#: how many bytes of text a word's last groups may decode to before a credential's base64 that runs on from the word
#: starts (_encoded_texts): it starts at a group of 3 bytes, and few words decode to text for long. Counted over every
#: group of four characters as printable ASCII, a word of small letters decodes to more than 24 bytes of text in a row
#: (eight groups and a byte) once in 6.9 trillion, and one of letters and digits once in 26 billion (more than 12
#: bytes: once in 4.1 million and once in 262,000). Bytes that make a character beyond ASCII make it more often, by
#: about two orders of magnitude over eight groups, so still rarer than once in 100 million. A word chosen to ("endi"
#: * 9, as "endi" decodes to "zwb") is a crafted form
GLUED_TEXT = 24
#: the longest rest of a decoded stretch, from where a credential glued to a word may start, kept as a piece whole
#: (_encoded_texts): for one that starts or ends with a space or a quote, where no piece starts or ends (" aB3$cD "
#: after "/auth"); a longer rest is no credential's
GLUED_TAIL = 64


def _encoded_texts(text: str) -> "tuple[set[str], set[str], set[str]]":
    """(forms, pieces, utf8) of what each base64 or hex run of ``text`` decodes to (_runs, _encoded_once), where utf8
    holds the forms and pieces read as UTF-8, or read as Latin-1 from bytes typed in Latin-1 (_typed_in_latin_1),
    whose length beyond ASCII is counted in UTF-8 bytes (_is_piece).

    The forms, which are read in turn as a value is (_secret_pieces), are each stretch of text of PIECE_SHORTEST bytes
    or more in what a run decodes to, read as UTF-8 between the bytes that are no text there (_TEXT_RUN), and as
    Latin-1 byte for byte too when it is no ASCII and all of it is text so; and what a run, or a part of one, decodes
    to read from each of its first characters (base64 from its first four, hex from its first two digits), read as
    Latin-1 when it holds a byte that is no ASCII and is all text so. So the "user:password" of a "Basic" header is
    one, with a user or a password in Latin-1 too, whose bytes may be UTF-8 as well, and so is a password written in
    hex. No form holds a byte that is no text in Latin-1, whose token runs would end inside a word and its pieces
    cross a string's quotes ('e","city' of '{"street":"Hauptstra\xdfe","city":"Berlin"}', as U+00DF is C3 9F): a
    UTF-8 password in a text that holds one is read in Latin-1 from its UTF-8 pieces (_secret_pieces).

    The pieces are those of a credential whose base64 or hex runs on from a word ("/auth<base64>", "/feed<hex>"): it
    starts at a group (of 3 bytes in base64, of a byte in hex) in a stretch's first GLUED_TEXT bytes, so each such
    group is a place of the stretch (_spans), and the stretch's rest from it is a piece whole when it is GLUED_TAIL
    characters or fewer, whatever the word decodes to before it (a quote: "sign" decodes to B2 28 27; a digit: "flow"
    to 7E 5A 30), for a credential that starts or ends with a space or a quote, where no piece starts or ends. A
    stretch's pieces from those places are counted in characters, and in UTF-8 bytes too when it is no ASCII, in a
    pass apart (_secret_pieces). And each string of such a
    stretch, or of a run's Latin-1 reading after its last byte that is no text, between two quotes of a kind in a row
    that stand as an item's, is a piece (_item_strings): glue may decode to a quote that pairs the text's quotes the
    other way from the left, so " aB3$cD " of 'p=" aB3$cD "' after "wiki" (C2 29 22) is one. No rest
    starts inside a JSON object or array that runs to the stretch's end from one of those groups, or from its start
    at a group, with its "{" or "[" at a group too, nor inside a number alone that starts its reading (_json_from).
    A "{" or "[" off a group may be glue's last bytes ("b2xb" decodes to "ol[", "bulb" to 6E E9 5B, "ICBb" to two
    spaces and "["), so a rest of a JSON after other text, or after white space that is no whole group, may start
    inside it, and a reply that holds its last characters is refused (':"admin"}' of '1:{"role":"admin"}', '"admin"}'
    of ' {"role":"admin"}'); such a JSON from a group, with the white space before it that JSON allows, is still a
    form of its own (' {"p":" aB3$cD "}' after "publicwiki").
    And so is the Latin-1 reading of the rest of each such reading of a run, from each such group, when that is no
    ASCII and all text, under the same rule. They are kept as they are, and with their percent escapes undone but
    for digits alone, which may be a number's last ones ("17%363500000"), not read in turn as forms: the rest of
    a stretch read from inside a string pairs its quotes the other way, so a JSON's punctuation would be a piece
    (',"role":', '"project'), as it would in a stretch's Latin-1 reading cut where a character's bytes are no text
    so (U+00C9 is C3 89). A rest of a text that is no JSON may still start inside one of its quoted values, and a
    reply that holds the text's last characters with it is refused ('="admin"' of 'user="bob" role="admin"'), as
    the glue's own bytes may decode to a quote.

    Two texts are forms too. That JSON, when other text stands before it, which the word's bytes may decode to
    ("wiki" decodes to C2 29 22, whose quote would pair the stretch's quotes the other way from the JSON's). And the
    Latin-1 reading of each such reading of a run, from the first such group after its last byte that is no text, or
    from a JSON that starts after it: the text after the word, whose "user:password" or JSON is read so as a
    stretch's is ("acme" decodes to 69 C9 9E, U+025E in UTF-8, and a Latin-1 password after it is no UTF-8). So is a
    UTF-8 text from that group on, as its UTF-8 reading may hold the glue, whose quote or character may pair or join
    with the text's own; that reading may start inside one of its strings (after 89 of U+00C9, C3 89, which is no
    text in Latin-1), and a reply that holds its punctuation and a word is then refused.

    A run read from another character than its first is what a credential glued to a word of a length that is no
    multiple of 4 needs ("/token<base64>"). In what a run read from the wrong character decodes to, most bytes are
    text in Latin-1, so a reading of that may be a piece, which a reply holding the same characters of the value's
    run (a word of it, or a part of a digest) gives again: such a reply is refused, naming the variable, as no limit
    on the characters beyond ASCII keeps out the misread and lets in every Latin-1 password."""
    forms, pieces, utf8 = set(), set(), set()
    # each run or part read as Latin-1 from each character a credential's bytes may start at, with its group
    whole = {raw: 3 for raw in (*_runs([text]), *_base64_once([text]))}
    whole.update({raw: 1 for raw in _hex_once([text])})
    for raw, group in whole.items():
        latin = raw.decode("latin-1")
        latin_forms, latin_pieces = set(), set()
        text_from = max((match.end() for match in _NOT_TEXT.finditer(latin)), default=0)
        if not raw.isascii() and len(latin) >= PIECE_SHORTEST and not text_from:
            latin_forms.add(latin)
        last_beyond = max((match.start() for match in _BEYOND_ASCII.finditer(latin)), default=-1)
        read = not text_from
        json_at, inner = _json_from(latin, range(0, min(GLUED_TEXT, len(latin)) + 1, group), group, True)
        if json_at and json_at >= text_from:
            latin_forms.add(latin[json_at:])
        # and the strings that stand as items in its text after its last byte that is no text (_item_strings):
        # " aB3\xe9cD " of 'p=" aB3\xe9cD "' after "wiki"
        tail = latin[text_from:]
        if not raw.isascii() and len(tail) >= PIECE_SHORTEST:
            latin_pieces |= _item_strings(tail)
        for g in range(group, min(GLUED_TEXT, len(raw) - PIECE_SHORTEST) + 1, group):
            if inner is not None and g > inner:
                break
            if g < text_from or g > last_beyond:                    # no text from g on, or ASCII alone
                continue
            if len(latin) - g <= GLUED_TAIL:
                latin_pieces.add(latin[g:])
            if not read:
                # a UTF-8 text from g on too, as its UTF-8 reading may hold the glue, whose quote or character may pair
                # or join with the text's own; this one may start inside one of its strings, as after "\x89" of U+00C9
                # (C3 89): an accepted refusal
                latin_forms.add(latin[g:])
                read = True
        forms |= latin_forms
        pieces |= latin_pieces
        # one typed in Latin-1 is measured in the UTF-8 bytes its characters take ("ab:Stra\xdfe1" of a Basic header);
        # each is a part of the run's Latin-1 reading, so it has its bytes again
        utf8 |= {found for found in latin_forms | latin_pieces if _typed_in_latin_1(found.encode("latin-1"))}
    readings = [(raw, 3) for raw in {*_runs([text]), *_base64_once([text])}] + [(raw, 1) for raw in _hex_once([text])]
    for raw, group in readings:
        decoded = raw.decode("utf-8", errors="surrogateescape")     # one character a byte that is no UTF-8
        stretches = [run for run in _TEXT_RUN.finditer(decoded)
                     if len(run.group().encode("utf-8")) >= PIECE_SHORTEST]
        if not stretches:
            continue
        at = [0]                                                    # the byte each character starts at
        for character in decoded:
            at.append(at[-1] + len(character.encode("utf-8", errors="surrogateescape")))
        for run in stretches:
            start, end = run.span()
            stretch, places, read, glued = run.group(), [], {run.group()}, set()
            groups = []                                             # the stretch's characters at a group, in its start
            for c in range(start, end):
                if at[c] - at[start] > GLUED_TEXT:
                    break
                if not at[c] % group:
                    groups.append(c - start)
            json_at, inner = _json_from(stretch, groups, group, at[start] == 0)
            if json_at:
                read.add(stretch[json_at:])
            for c in range(start + 1, end):
                if at[c] - at[start] > GLUED_TEXT or at[end] - at[c] < PIECE_SHORTEST:
                    break
                if at[c] % group:
                    continue
                places.append(c - start)
                if inner is not None and c - start > inner:
                    continue
                if end - c <= GLUED_TAIL:
                    glued.add(decoded[c:end])
            if places:
                # and the strings that stand as items, each pair of quotes read alone, as glue may decode to a quote
                # that pairs the stretch's quotes the other way from the left: " aB3$cD " of 'p=" aB3$cD "' after
                # "wiki", which decodes to C2 29 22 (_item_strings)
                glued |= _spans(stretch, places) | _item_strings(stretch)
                if not stretch.isascii():                           # and in its UTF-8 bytes, as a pass apart
                    glued |= _spans(stretch, places, utf8=True)
            for found, kept in (*((form, forms) for form in read), *((piece, pieces) for piece in glued)):
                kept.add(found)
                utf8.add(found)
                latin = found.encode("utf-8").decode("latin-1")
                if not found.isascii() and not _NOT_TEXT.search(latin):
                    kept.add(latin)
    return forms, pieces, utf8


def _json_from(text: str, groups, group: int, starts_reading: bool) -> "tuple[int | None, int | None]":
    """Where in ``text``, a stretch of what a run decodes to (_encoded_texts), a JSON object or array runs to its end
    from one of ``groups`` (its characters at a group in its first GLUED_TEXT bytes, where a credential's bytes
    start), with the white space before it that JSON allows: that place, from which the JSON is a form of its own,
    or None; and the place after which no rest is a piece: the same when the JSON's "{" or "[" is at a group too, or
    0 when ``text`` is a number alone that starts the run's reading, or None. A rest from inside a JSON would start
    inside a string or a number and pair its quotes the other way, and a reply that holds the same punctuation and a
    short value holds it too ('00,"ok"]' of '[1763500000,"ok"]', "63500000" of "1763500000"). A "{" or "[" off a
    group may be glue's last bytes and a credential the rest of a JSON ("b2xb" decodes to "ol[", "bulb" to 6E E9 5B,
    "ICBb" to two spaces and "["), and a number after bytes that are no text may be glue's last digit and a
    credential ("show" decodes to B2 1A 30), so neither keeps a rest out."""
    if starts_reading and text.isdigit():
        return None, 0
    for i in groups:
        start = _JSON_START.match(text, i)
        if start and _is_json(text[i:]):
            return i, (i if (start.end() - 1 - i) % group == 0 else None)
    return None, None


def _is_json(text: str) -> bool:
    """Whether ``text`` is one whole JSON value, with nothing after it but white space: so a stretch's rest from a
    string whose text is a JSON of its own ('[]' of '{"tags":"[]","role":"admin"}') is none."""
    try:
        json.loads(text)
    except (ValueError, RecursionError):                            # RecursionError: "[" * 100_000
        return False
    return True


def _environment_values():
    """(kind, variable, value) for each value of the builder's environment that scan looks for (secrets_of_box): of a
    variable named as a secret's (_SECRET_NAME), and of every other variable the serve is not given (PASS_ENV), its
    value, each of its paths and each of its words, of 8 characters or more, but a system folder's and a number, and
    but PRODUCT_NAME in a login variable (LOGIN_VARIABLES); and
    a secret's whole value of 8 characters or more, whatever it is, and each part of it, numbers kept. Each piece of a
    secret's value of 8 characters or more (_secret_pieces) that is no part is looked for too, as _ENV_PIECE, in
    every reply but a page file of the build's commit (scan), which is the repo's own bytes, the same in every build,
    and holds words ("abstract") that a piece may be. So the token in a secret's "user:<token>", "token=<token>",
    '{"key": "<token>"}' or "https://host:8443/auth/<token>" is found alone too, while the "abstract" of a D-Bus
    address does not refuse every build. An exported shell function is left out: bash names it BASH_FUNC_name%% and
    its value starts "() {". The serve is not given it either, and its body is shell code, whose words ("disabled",
    "function") are words of every page. Any other variable is looked for, whatever its name begins with."""
    passed = set(PASS_ENV)
    for name, written in os.environ.items():
        value = written.strip()
        if name.startswith("BASH_FUNC_") and name.endswith("%%") and value.startswith("() {"):
            continue
        secret = bool(_SECRET_NAME.search(name))
        if not secret and name in passed:
            continue
        parts = {part.strip() for part in (value, *value.split(os.pathsep), *value.split())}
        looked = {part for part in parts
                  if len(part) >= PIECE_SHORTEST and not _SYSTEM_PATH.match(part) and (secret or not part.isdigit())}
        if name in LOGIN_VARIABLES:
            looked.discard(PRODUCT_NAME)              # a login of the product's name tells nothing of the box
        if not secret:
            yield from ((_ENV_VALUE, name, part) for part in looked)
            continue
        # a secret's value as written too, with the white space at its ends, which a password may start or end with,
        # or be; but a number with white space around it is left to the number, found only between non-digits
        looked |= {whole for whole in (value, written)
                   if len(whole) >= PIECE_SHORTEST and not _number_in_delimiters(whole)}
        yield from ((_ENV_SECRET, name, part) for part in looked)
        yield from ((_ENV_PIECE, name, piece) for piece in _secret_pieces(written) - looked)


#: shapes that are nobody's page code: checked in every blob but the page's own files, which carry their own (the
#: local viewer's address in isa_links.js, a library's author). Each finds a match in a text just when the shape of
#: f6ee38c075 did, and each match is bounded by what the shape allows, so a search takes time in proportion to the
#: text (with no bound, a megabyte of letters before an @ took minutes): a URL's scheme to 32 characters, an email
#: address's part before the @ to 64, its domain read to the first label that starts with two letters, each label
#: taken whole (++) and one more at a time (*?), and a guest- id to 64 characters past its dash
SHAPES = (
    ("a loopback URL with a port", re.compile(r"(?:\b[a-z][a-z0-9+.-]{0,31}://)?(?:127(?:\.\d{1,3}){3}|localhost|"
                                              r"\[::1\]|0\.0\.0\.0):\d{1,5}\b", re.I),
     ("127.", "localhost", "[::1]", "0.0.0.0")),
    ("an email address", re.compile(r"[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]++(?:\.[A-Za-z0-9-]++)*?\.[A-Za-z]{2}"),
     ("@",)),
    ("a guest- person id", re.compile(r"\bguest-[A-Za-z0-9_]{4,64}"), ("guest-",)),
)
_SHAPE_KINDS = {kind for kind, _pat, _needles in SHAPES}


# --- a page file of the build's commit, or plain text ---------------------------------------------------------------
# A reply is a page file when its bytes are the file of webui/ its path names, as the build's commit holds it. Its
# commit's page files come from git on a checkout, and on a release, whose tree has no .git, from the list that
# build_bundle.py made from git when it bundled that commit (PAGE_LIST). One function reads them from git for both
# (committed_pages), so the two cannot differ on what counts.

#: where a release's tree holds the list of its commit's page files: beside the builder, out of webui/, whose files
#: are the page's inputs (door_preview.inputs_hash). build_bundle.py writes it into the tree layer, whose digest in
#: the bundle's manifest covers it as it covers every file of the tree
PAGE_LIST = "studio/cloud/preview_pages.json"
PAGE_LIST_SCHEMA = "kernelgod-preview-pages@1"
_BLOB_ID = re.compile(r"[0-9a-f]{40}")


def page_files(root: Path) -> "dict[str, str]":
    """{name: git blob id} for each page file of the build's commit, by its name in webui/ (_page_name): read from
    git at HEAD when ``root`` is a git checkout (build_commit, committed_pages), else from the list a release's tree
    holds (PAGE_LIST). Refused, before the build starts anything, when ``root`` has neither, or its list is not one
    write_page_list writes."""
    if (root / ".git").exists():
        return committed_pages(root, build_commit(root))
    try:
        doc = json.loads((root / PAGE_LIST).read_bytes())
    except FileNotFoundError:
        raise Refused(f"{root} has no .git and no list of its page files ({PAGE_LIST}), which a release's tree holds "
                      f"once build_bundle.py writes one, and a reply counts as a page file only when it is the bytes "
                      f"of that file at the build's commit. Build the snapshot from a git checkout of the release's "
                      f"commit (the code_commit `kernelgod status` prints): git -C CHECKOUT checkout --detach COMMIT, "
                      f"then CHECKOUT/studio/.venv/bin/python CHECKOUT/studio/cloud/preview_build.py build --repo "
                      f"CHECKOUT --out KG_HOME/preview --timeout 300") from None
    except (OSError, ValueError):
        doc = None
    files = doc.get("files") if isinstance(doc, dict) and doc.get("schema") == PAGE_LIST_SCHEMA else None
    if not isinstance(files, dict) or not all(isinstance(v, str) and _BLOB_ID.fullmatch(v) for v in files.values()):
        raise Refused(f"{root / PAGE_LIST} is no list of page files that build_bundle.py writes ({PAGE_LIST_SCHEMA})")
    return files


#: KernelScope's comment scan, with which the serve empties the comment lines of the scripts it packs
JSCOMMENTS = "studio/kernelscope/src/lineinfo_split/jscomments.py"
_LINE_BLANK = " \t\r\f\v\u00a0\ufeff"


def emptied_pages(root: Path, pages: "dict[str, str]") -> "dict[str, str]":
    """{name: git blob id of the script as the serve packs it} for each script of ``pages`` whose file in ``root`` is
    its committed blob and has a comment line to empty: its lines that hold only a // comment emptied by the build
    tree's own JSCOMMENTS, the very function the serve under test runs. Each emptied form is held to only emptying
    lines that start with // (_only_emptied), so whatever the scan does, a pack can hold no byte that is not its
    file's. Empty when the tree has no JSCOMMENTS: a serve from before it packs each file as it is."""
    if not (root / JSCOMMENTS).is_file():
        return {}
    spec = importlib.util.spec_from_file_location("_build_tree_jscomments", root / JSCOMMENTS)
    jscomments = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(jscomments)
    out = {}
    for name, blob in pages.items():
        f = _page_file(root, f"{MOUNT}/{name}") if name.endswith(".js") else None
        try:
            text = f.read_bytes().decode("utf-8") if f is not None else None
        except (OSError, UnicodeDecodeError):
            text = None
        if text is None or blob_id(text.encode("utf-8")) != blob:
            continue
        emptied = jscomments.empty_line_comments(text)
        if emptied != text and _only_emptied(text, emptied):
            out[name] = blob_id(emptied.encode("utf-8"))
    return out


def _only_emptied(text: str, emptied: str) -> bool:
    """Whether ``emptied`` is ``text`` with some of its lines that start with // (after blanks) emptied, and no other
    change."""
    before, after = text.split("\n"), emptied.split("\n")
    return len(before) == len(after) and all(
        a == b or (b == "" and a.lstrip(_LINE_BLANK).startswith("//")) for a, b in zip(before, after))


def build_commit(root: Path) -> str:
    """The commit at HEAD of the git checkout ``root``, whose files a reply must equal to count as the repo's own
    (scan); Refused when ``root`` is not the top folder of a git checkout, or git cannot say."""
    try:
        top, head = _git(root, "rev-parse", "--show-toplevel", "HEAD").decode().split("\n")[:2]
        if Path(top).resolve() == root.resolve() and re.fullmatch(r"[0-9a-f]{40,64}", head):
            return head
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    raise Refused(f"{root} is not the top folder of a git checkout, and a reply counts as a page file only when it "
                  f"is the bytes of that file at the build's commit, as git holds them")


GIT_TIMEOUT_S = 60.0


def _git(root: Path, *args: str, stdin: bytes = b"", timeout: float = GIT_TIMEOUT_S) -> bytes:
    """What ``git -C root ARGS`` prints, run with no GIT_ variable of the builder's, so it reads the repo at ``root``
    and no other (build_bundle.py _GIT_ENV_DROP)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(root), *args], input=stdin, capture_output=True, env=env,
                          check=True, timeout=timeout).stdout


def committed_pages(root: Path, commit: str) -> "dict[str, str]":
    """{name: git blob id} for each page file of ``commit`` in the git checkout ``root``: each file git holds in
    webui/ there whose name the page-file rule gives (_page_name, so none in data/), with the id of the blob it is, a
    symbolic link followed while it stays in the tree (git cat-file --follow-symlinks), as the serve hands out a
    link's target (webui/tooltips.js is the ISA viewer's). A link out of the tree, to a folder or to nothing is no
    page file. Each name is one line to git, as _page_name gives no name with a character that is not printable."""
    prefix = door_preview.WEBUI + "/"
    listed = _git(root, "ls-tree", "-r", "-z", "--name-only", "--full-tree", commit, "--", prefix)
    names = [name for name in (path.decode("utf-8", "surrogateescape")[len(prefix):] for path in listed.split(b"\0")
                               if path) if _page_name(f"{MOUNT}/{name}") == name]
    asked = "".join(f"{commit}:{prefix}{name}\n" for name in names).encode()
    out = io.BytesIO(_git(root, "cat-file", "--batch-check", "--follow-symlinks", stdin=asked))
    pages = {}
    for name in names:
        word, _, rest = out.readline().rstrip(b"\n").partition(b" ")
        if word in (b"symlink", b"dangling", b"loop", b"notdir"):    # a link out of the tree, or to nothing: the
            out.read(int(rest) + 1)                                  # size of what git prints after, and a LF
        elif rest.startswith(b"blob "):                              # <object id> blob <size>
            pages[name] = word.decode()
    return pages


def write_page_list(root: Path, commit: str, tree: Path) -> int:
    """Write the list of ``commit``'s page files (committed_pages, from the git checkout ``root``) at PAGE_LIST in
    the release tree ``tree``, as build_bundle.py does for each bundle, so that release's builder can tell them
    with no .git (page_files). Returns how many it names. The path is the bundle's: Refused when ``commit`` tracks
    it, as a file (the commit would choose the list) or as a link (stage_tree copies a link as a link, so the list
    would be written where it names). The list is a new file, never written through a link."""
    if _git(root, "ls-tree", "--name-only", "--full-tree", commit, "--", PAGE_LIST):
        raise Refused(f"{commit[:10]} tracks {PAGE_LIST}, where build_bundle.py writes the list of the commit's page "
                      f"files that a release's preview builder reads, so the commit would choose the list or where "
                      f"it is written: remove it from the commit")
    path = tree / PAGE_LIST
    if any(above.is_symlink() for above in path.parents if above != tree and above.is_relative_to(tree)):
        raise Refused(f"{tree} reaches {PAGE_LIST} through a symbolic link, so the list of page files would be "
                      f"written out of it")
    pages = committed_pages(root, commit)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": PAGE_LIST_SCHEMA, "commit": commit, "files": pages}
    with open(path, "x") as f:                  # O_CREAT | O_EXCL: a link there is never followed
        f.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return len(pages)


def blob_id(data: bytes) -> str:
    """git's id of a blob of ``data``: the SHA-1 of "blob <size>\\0" and the bytes (hotupdate.py blob_id)."""
    h = hashlib.sha1(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


#: the most bytes a reply that is no page file may have (plain_faults)
PLAIN_MOST = 1 << 20
_CONTROL = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
#: gzip's header and zlib's as zlib writes it, at each of its levels: in UTF-8 text with no control byte, "x^", or an
#: "x" before a letter from U+0680 to U+06BF
_COMPRESSED = re.compile(rb"\x1f\x8b\x08|\x78[\x01\x5e\x9c\xda]")
#: how many bytes from a gzip or zlib header plain_faults inflates, to tell a stream from text that holds the header's
#: two bytes ("mean(x^2)" in a kernel's comment): every one of 8,000 real streams inflated with no error, and none of
#: 40,000 texts after an "x^" did, nor any "x^" in the repo's kernels as data/<kernel>.json carries their source
HEADER_PROBE = 128
#: 65 characters of base64 in a row, standard or URL-safe (whose - and _ broke a run, so a random token passed or
#: not by chance), read from the first of them
_LONG_BASE64 = re.compile(rb"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{65}")
#: C's octal escape of a byte past ASCII, as nvcc writes each such byte of a file's name in PTX's .file lines
#: ("j\303\266rg"), so a home that is not ASCII would reach data/<kernel>.json's ptx_source in it: \2nn is a byte
#: from 0x80 to 0xBF, \3nn one from 0xC0 to 0xFF
_OCTAL_PAST_ASCII = re.compile(r"\\[23][0-7]{2}")
#: PTX's whitespace, as it is or as a JSON string escapes it (\t, \n, \r, \f, and \u0009 to \u000d or \u0020)
_PTX_SPACE = r"(?:\s|\\[tnrf]|\\u00(?:0[9a-dA-D]|20))"
#: an initialised PTX byte array, as nvcc writes a string of device code in decimals (".b8 $str$1[44] = {47, ..."):
#: printf's format, and an assert's __FILE__, which spells a header's absolute path. PTX's whitespace may stand
#: between any two of its tokens and inside its brackets
_PTX_BYTES = re.compile(rf"\.b8{_PTX_SPACE}+[\w$%]+{_PTX_SPACE}*"                          # .b8 and its name
                        rf"(?:\[{_PTX_SPACE}*(?:\d+{_PTX_SPACE}*)?\]{_PTX_SPACE}*)+"    # [44], [ 44 ] or []
                        rf"={_PTX_SPACE}*\{{")                                            # = {


def plain_faults(data: bytes) -> "list[str]":
    """What makes ``data`` no plain text, none when it is: plain text is UTF-8, with no control byte but tab, LF and
    CR, no gzip or zlib header that starts a stream (_compressed), no run of more than 64 characters of base64's
    alphabets (A-Z, a-z, 0-9, +, /, - and _), no C octal escape of a byte past ASCII and no initialised PTX byte array,
    and at most PLAIN_MOST bytes. The octal escape and the PTX array are looked for as the scan of f6ee38c075 reads a
    reply: as it is, and with each layer of its escapes undone (_undone), so a JSON string that writes the backslash
    as \\u005c or a space as \\u0020 hides neither. Each takes time in proportion to the length of ``data``."""
    faults = []
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        faults.append("not UTF-8")
    if _CONTROL.search(data):
        faults.append("a control byte other than tab, LF and CR")
    if _compressed(data):
        faults.append("a gzip or zlib header")
    if _LONG_BASE64.search(data):
        faults.append("a run of more than 64 characters of base64")
    # a reply that has a fault already, or is over PLAIN_MOST, is refused whatever it holds, so it is read only as it
    # is: undoing its escapes could raise instead (html.unescape on a decimal reference of more than 4,300 digits,
    # which is a base64 run too), and the scan undoes them only in a plain reply
    text = data.decode("utf-8", errors="replace")
    texts = list(_undone(text)) if not faults and len(data) <= PLAIN_MOST else [text]
    if any(_OCTAL_PAST_ASCII.search(view) for view in texts):
        faults.append("a C octal escape of a byte past ASCII, as nvcc writes a file's name in PTX")
    if any(_PTX_BYTES.search(view) for view in texts):
        faults.append("an initialised PTX byte array, as nvcc writes a string of device code")
    if len(data) > PLAIN_MOST:
        faults.append(f"more than 1 MiB ({len(data)} bytes)")
    return faults


def _compressed(data: bytes) -> bool:
    """Whether ``data`` holds a gzip or zlib header (_COMPRESSED) that starts a stream: one whose HEADER_PROBE bytes
    inflate with no error from zlib, or, nearer the end of ``data`` than that, a whole stream. Text that holds a
    header's two bytes ("mean(x^2)") does neither. Each header costs one inflate of at most HEADER_PROBE bytes, so this
    takes time in proportion to ``data``."""
    for m in _COMPRESSED.finditer(data):
        probe = data[m.start():m.start() + HEADER_PROBE]
        inflater = zlib.decompressobj(31 if probe[0] == 0x1F else 15)
        with contextlib.suppress(zlib.error):
            inflater.decompress(probe)
            if len(probe) == HEADER_PROBE or inflater.eof:
                return True
    return False


# --- the scan of f6ee38c075 -------------------------------------------------------------------------------------------

def _views(data: bytes, depth: int = 0, binary: bool = False):
    """(text, binary) for each text a blob holds: its bytes as UTF-8, as Latin-1, and as UTF-16 when it has a NUL byte;
    the UTF-8 text with its URL, HTML and JSON escapes undone, layer by layer, a URL's as UTF-8 and, where their bytes
    are no UTF-8, as Latin-1 too (_undone); and what each gzip or zlib
    stream in it holds, wherever it starts (_streams), and what each base64 run of those texts holds (_runs), read the
    same way however few of its bytes are text, to DECODE_DEPTH. ``binary`` says the text is what such a run or
    stream decodes to, and that most of it is not text (_binary), where scan looks for no short value of the box
    (BINARY_SHORTEST)."""
    texts = list(_undone(data.decode("utf-8", errors="replace")))
    for text in texts:
        yield text, binary
    if not data.isascii():
        yield data.decode("latin-1"), binary
    if b"\0" in data:
        # UTF-16 from either byte, read as little-endian: that reads a character below 256 in either byte order
        for start in (0, 1):
            text = (data[start:] + b"\0" * ((len(data) - start) % 2)).decode("utf-16-le", errors="replace")
            yield text, _binary(text)
    if depth >= DECODE_DEPTH:
        return
    for raw in [*_streams(data), *_runs(texts)]:
        yield from _views(raw, depth + 1, _binary(raw))     # whatever they hold: a cubin, a gzip, a secret


#: the fewest characters of text in a row, in what a run read from the wrong character decodes to, where the shapes
#: are looked for (_encoded_once_found): SHAPE_STRETCH anywhere in it, as such bytes hold 12 of text in a row about
#: once in 150,000 (0.37 ** 12), and an address's shape in one of those yet more seldom; and SHAPE_END_STRETCH at its
#: start or its end, where a value encoded once after or before a word that decodes to no text stands
#: ("/authentication<base64>", "/feed<hex>"). For what a hex run decodes to, only when the rest of it is SHAPE_GLUE
#: bytes or fewer ("feed" decodes to 2, "deadbeef" to 4), as a hex run is most often a digest, whose random bytes
#: end in 8 of text about 4 times in 10,000 (0.38 ** 8), with an address's shape in them about once in 10,000 more,
#: and a reply may hold hundreds; a digest in small letters read as base64 holds no "@", as none of its characters
#: makes the byte 0x40; one in capitals often does ("E" or "0" before one of "A" to "D", or one of "B", "F", "1", "5"
#: or "9" before "A": in about half of those of 64 digits), but never with an address's shape, as the first of each
#: three bytes its characters decode to is a control byte or one of D0 to F7, which no address holds, and one stands
#: just before each "@" that is a second byte and just after each that is a third
SHAPE_STRETCH = 12
SHAPE_END_STRETCH = 8
SHAPE_GLUE = 4
#: what stands between two runs' bytes there: no environment variable holds a NUL, a piece that does (of a value with
#: "%00" in it) is not looked for there, and three of them make a NUL character in UTF-16 too, read from either byte
#: (_views)
_APART = b"\0" * 3


def _encoded_once_found(data: bytes, box) -> dict:
    """{kind: the value found} for what a value base64 or hex encoded once may be written as in ``data`` beyond what
    _views reads (_encoded_once), as _kinds gives it. What the runs decode to is read for escapes but for no stream or
    run, so the scan's time stays in proportion to the blob's length, and as binary, as most of it is what a run read
    from the wrong character decodes to, where a short value turns up by chance (BINARY_SHORTEST); every piece of a
    secret is longer. What each run decodes to stands apart from the rest (_APART), and a value that holds a NUL is not
    looked for there, so no value is read across two runs, or across two readings of one run. The box's values are
    looked for in all of it, and the shapes in what decodes to text, in each stretch of SHAPE_STRETCH characters of
    text or more, and in one of SHAPE_END_STRETCH or more at its start or end, beside SHAPE_GLUE bytes or fewer in
    what a hex run decodes to (the base64 of "ada@ex.co" after a path's "authentication", its hex after "feed"), as
    fewer bytes of text hold one by chance (the hex "00006d40682e756b" decodes to "m@h.uk" after NUL bytes). Scan reads
    no page file of the build's commit so, which it reads as the scan of f6ee38c075 read it."""
    undone = list(_undone(data.decode("utf-8", errors="replace")))
    decodes = [(raw, False) for raw in _base64_once(undone)] + [(raw, True) for raw in _hex_once(undone)]
    raws = [raw for raw, _from_hex in decodes]
    texts = []
    for raw, from_hex in decodes:
        decoded = raw.decode("utf-8", errors="replace")
        if not _binary(raw):
            texts.append(decoded)
            continue
        stretches = _NOT_TEXT.split(decoded)
        texts += [stretch for stretch in stretches if len(stretch) >= SHAPE_STRETCH]
        texts += [end for end in (stretches[0], stretches[-1]) if SHAPE_END_STRETCH <= len(end) < SHAPE_STRETCH
                  and not (from_hex and len(raw) - len(end.encode("utf-8")) > SHAPE_GLUE)]
    apart = tuple(pat for pat in box if "\0" not in pat[2][0])
    found = _kinds(_views(_APART.join(raws), DECODE_DEPTH, True), apart)
    return {**found, **_kinds(_views(_APART.join(t.encode("utf-8") for t in texts), DECODE_DEPTH, True), SHAPES)}


#: how many layers of escapes scan undoes, a URL's, HTML's or JSON's in any order (a JSON string in a JSON string, a
#: percent-encoded value written with JSON's \u0025)
ESCAPE_LAYERS = 4
#: how many times scan reads what it decoded for more: a base64 run, a gzip or a zlib stream inside what one holds
DECODE_DEPTH = 2


def _undone(text: str):
    """``text``, then each new text that undoing one layer of URL, HTML or JSON escapes in a text found makes, layer
    after layer until none is new or ESCAPE_LAYERS are undone."""
    seen, layer = {text}, [text]
    yield text
    for _ in range(ESCAPE_LAYERS):
        found = []
        for view in layer:
            for mark, undo in _UNDO:
                undone = undo(view) if mark in view else view
                if undone not in seen:
                    seen.add(undone)
                    found.append(undone)
                    yield undone
        layer = found


#: JSON's string escapes, which json.dumps writes for a quote, a backslash, a newline and the other control characters
#: (and, with ensure_ascii, every character past ASCII: one past U+FFFF as a pair of surrogates, \ud83d\udd11 for
#: U+1F511), and which a page's script may write for a slash
_JSON_ESCAPE = re.compile(r'\\(["\\/bfnrt]|u[dD][89abAB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|u[0-9a-fA-F]{4})')
_JSON_CHAR = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}


def _unescape_json(text: str) -> str:
    """``text`` with JSON's string escapes undone wherever they are: in a JSON reply, or a JSON or JS string in a page.
    Not a parse, so a reply that is not whole JSON gets them undone too."""
    return _JSON_ESCAPE.sub(_json_char, text)


def _json_char(m: re.Match) -> str:
    """The character one JSON escape stands for: a pair of surrogates makes one character, as json.loads reads it."""
    escape = m.group(1)
    if len(escape) == 1:
        return _JSON_CHAR[escape]
    if len(escape) == 5:
        return chr(int(escape[1:], 16))
    high, low = int(escape[1:5], 16), int(escape[7:], 16)
    return chr(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))


#: each layer of escapes _undone undoes, with the character a text has when it may hold one: percent escapes as UTF-8,
#: and where their bytes are no UTF-8 as Latin-1 too ("aB3%E9cD4%21", as JavaScript's escape() writes "aB3\xe9cD4!")
_UNDO = (("%", urllib.parse.unquote), ("%", _unquote_utf8_or_latin_1), ("&", html.unescape), ("\\", _unescape_json))


def _stream_starts() -> re.Pattern:
    """Where a gzip or a zlib stream may start: gzip's magic and deflate, or a zlib header of deflate with a window
    of 256 bytes to 32 KiB, whose check bits hold, and no preset dictionary (RFC 1950)."""
    heads = [re.escape(b"\x1f\x8b\x08")]
    for cmf in range(0x08, 0x80, 0x10):
        flgs = bytes(flg for flg in range(256) if (cmf << 8 | flg) % 31 == 0 and not flg & 0x20)
        heads.append(re.escape(bytes([cmf])) + b"[" + b"".join(re.escape(bytes([f])) for f in flgs) + b"]")
    return re.compile(b"(?=(" + b"|".join(heads) + b"))", re.S)


_STREAM_START = _stream_starts()


def _streams(data: bytes):
    """What each gzip or zlib stream in ``data`` holds, wherever it starts, up to door_preview.MAX_BYTES of it: a
    stream that turns out not to be one is passed over, and one cut short gives what it holds so far."""
    whole = memoryview(data)
    for m in _STREAM_START.finditer(data):
        raw = _inflated(whole, m.start(), 31 if m.group(1)[0] == 0x1F else 15)
        if raw:
            yield raw


#: how many bytes of a stream _inflated gives zlib at a time
STREAM_PIECE = 1 << 12


def _inflated(whole: memoryview, start: int, wbits: int) -> bytes:
    """What the stream at ``start`` of ``whole`` holds, up to door_preview.MAX_BYTES of it, or b"" when zlib finds it
    is none: what the scan of f6ee38c075 got from one call of zlib with the whole rest of ``whole``. Here zlib gets
    STREAM_PIECE bytes at a time until the stream ends, fails or gives that much, because at each call's end it copies
    what it was given and did not read, so a reply of many small streams took time in the square of its length."""
    inflater, out, at, left = zlib.decompressobj(wbits), [], start, door_preview.MAX_BYTES
    try:
        while at < len(whole) and left > 0 and not inflater.eof:
            out.append(inflater.decompress(whole[at:at + STREAM_PIECE], left))
            left -= len(out[-1])
            if inflater.unconsumed_tail:
                break                                   # it gave door_preview.MAX_BYTES
            at += STREAM_PIECE
    except zlib.error:
        return b""
    return b"".join(out)


#: the fewest characters of a base64 run scan decodes: 11, the fewest that hold 8 bytes, the shortest value of the
#: environment secrets_of_box looks for
BASE64_SHORTEST = 11
#: a base64 run: BASE64_SHORTEST characters or more, with the lines after it that hold nothing but base64, as MIME
#: (76 characters a line) and PEM (64) wrap a run
_BASE64 = re.compile(rf"[A-Za-z0-9+/_-]{{{BASE64_SHORTEST},}}(?:\r?\n[A-Za-z0-9+/_-]+)*={{0,2}}")


def _runs(texts):
    """What each base64 run of ``texts`` decodes to, each run once: decoded strictly in the one alphabet it is written
    in (a run in two at once is a path or a name), less a last character that makes no byte. A run over lines is
    decoded with its lines joined, and each line on its own too, in case they are runs of their own."""
    found = {}
    for text in texts:
        found.update(dict.fromkeys(_BASE64.findall(text)))    # a big page file has some 70000, most of them alike
    runs = {}
    for match in found:
        lines = match.replace("\r", "").split("\n")
        runs.update(dict.fromkeys(["".join(lines), *lines] if len(lines) > 1 else lines))
    for run in runs:
        urlsafe = "-" in run or "_" in run
        if len(run) < BASE64_SHORTEST or urlsafe and ("+" in run or "/" in run):
            continue
        raw = _base64_decoded(run, urlsafe)
        if raw:
            yield raw


def _base64_decoded(run: str, urlsafe: bool) -> bytes:
    """``run`` decoded as base64 in one alphabet, less a last character that makes no byte, or b"" when it is none."""
    run = run.rstrip("=")
    run = run[:len(run) - (len(run) % 4 == 1)]
    with contextlib.suppress(binascii.Error, ValueError):
        return base64.b64decode(run + "=" * (-len(run) % 4), altchars=b"-_" if urlsafe else None, validate=True)
    return b""


#: the fewest hex digits _encoded_once decodes: 16, the fewest that hold 8 bytes
HEX_SHORTEST = 16
_HEX = re.compile(rf"[0-9A-Fa-f]{{{HEX_SHORTEST},}}")


def _encoded_once(texts):
    """What a value encoded once in ``texts`` may be written as, beyond each base64 run read from its start (_runs):
    each base64 run read from its second, third and fourth character too, as when a path or a name runs into it
    ("/api/x/<base64>"), and each part of it between the characters of the other alphabet, read the same four ways,
    as when a URL-safe run stands in a path (_base64_once); and each run of HEX_SHORTEST hex digits or more, read from
    its first digit and from its second (_hex_once). Each run is read once."""
    yield from _base64_once(texts)
    yield from _hex_once(texts)


def _base64_once(texts, starts=range(4)):
    """What each base64 run of ``texts``, and each part of it between the characters of the other alphabet, decodes
    to, read from each of ``starts``: its first four characters (_encoded_once), or its first alone."""
    found = {}
    for text in texts:
        found.update(dict.fromkeys(_BASE64.findall(text)))
    for match in found:
        run = "".join(match.split())
        for part in {run, *re.split(r"[+/]", run), *re.split(r"[-_]", run)}:
            urlsafe = "-" in part or "_" in part
            if len(part) < BASE64_SHORTEST or urlsafe and ("+" in part or "/" in part):
                continue
            for start in starts:
                raw = _base64_decoded(part[start:], urlsafe)
                if raw:
                    yield raw


def _hex_once(texts, starts=(0, 1)):
    """What each run of HEX_SHORTEST hex digits or more in ``texts`` decodes to, read from each of ``starts``: its
    first digit, which reads the whole run, and its second (_encoded_once). Each run is read once."""
    hexes = {}
    for text in texts:
        hexes.update(dict.fromkeys(_HEX.findall(text)))
    for run in hexes:
        for start in starts:
            digits = run[start:]
            yield bytes.fromhex(digits[:len(digits) - len(digits) % 2])


#: the shortest value of the box scan looks for in what a base64 run, a gzip or a zlib stream decodes to when it is
#: not text (_binary: a cubin, a compressed binary, what a long name read as base64 decodes to), because in such bytes
#: a short value turns up by chance. In the real snapshot built on the host on 2026-11-16 those views hold 2229734
#: characters. Counting every word of three letters, 293 of 17576 (1.7%) turn up there as a host name is looked for
#: (either case, a byte that is no word character on each side) and in no text view; of four letters 72 of 456976,
#: of five 20 of 11881376, of six 2 of 308915776. So a box whose host name has three letters, as the host's does, would
#: have about one build in 60 refused for nothing. A value of six bytes or more is still looked for there, at about
#: one false refusal in 1.5e8 builds for a six-letter name and fewer for a longer one. A shorter one (a login or a
#: host name: every path, token and address is longer) is looked for only in the text views.
BINARY_SHORTEST = 6


def _binary(raw: "bytes | str") -> bool:
    """Whether ``raw``, bytes or characters, is not text: text is UTF-8, with no character it could not decode and no
    control character but a tab or a line end. Not "mostly printable", which 15% of random 8-byte strings are, as
    the 8 bytes a name of 11 letters decodes to when it is read as base64, and in them a short value turns up by
    chance as in any binary."""
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return True
    return bool(_NOT_TEXT.search(raw))


_NOT_TEXT = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufffd\ud800-\udfff]")
#: a stretch of characters that are text, between those that are not (_NOT_TEXT)
_TEXT_RUN = re.compile("[^" + _NOT_TEXT.pattern[1:-1] + "]+")
_BEYOND_ASCII = re.compile("[^\x00-\x7f]")
#: where a JSON object or array starts, after the white space JSON allows before it (_json_from)
_JSON_START = re.compile("[ \t\n\r]*[\\[{]")


def _too_short_for_binary(value: str) -> bool:
    """Whether a value of the box is shorter than BINARY_SHORTEST, so not looked for in a binary view: measured as the
    scan of f6ee38c075 measured it, in lower case, or as written when that is longer. Lower case can be longer, as
    a dotted capital I (U+0130) lowers to two characters."""
    return max(len(value), len(value.lower())) < BINARY_SHORTEST


def _kinds(views, pats) -> dict:
    """{kind: the value found, the first needle of its pattern} for the kinds of ``pats`` that some (text, binary) view
    matches; in a binary view, a value of the box (a pattern whose one needle is the value) shorter than
    BINARY_SHORTEST is not looked for (_too_short_for_binary). The shapes are."""
    pats = tuple((kind, pat, needles, tuple(needle.casefold() for needle in needles)) for kind, pat, needles in pats)
    in_binary = tuple(p for p in pats if p[0] in _SHAPE_KINDS or not _too_short_for_binary(p[2][0]))
    found = {}
    for view, binary in views:
        # the quick test before a pattern's search: a needle's case fold is in the view's whenever the view holds the
        # needle, as a case fold folds each character alone; lower case does not (a capital sigma lowers to a final
        # sigma at a word's end, but not inside a word), so a value that ended in one went past
        folded = view.casefold()
        for kind, pat, needles, needles_folded in in_binary if binary else pats:
            if kind not in found and any(needle in folded for needle in needles_folded) and pat.search(view):
                found[kind] = needles[0]
    return found


# --- the scan -------------------------------------------------------------------------------------------------------

def scan(entries: "list[Exchange]", manifest: dict, pages: "dict[str, str]", box,
         emptied: "dict[str, str] | None" = None) -> None:
    """Refused, naming each entry and what it holds or how it is no plain text, when the snapshot would hold something
    of the box or of a person. A GET reply that is byte for byte its page file of the build's commit, the repo's own
    bytes, is read by the scan of f6ee38c075 as it is, whatever its size: one whose path names a file of ``pages``
    (page_files) by the page-file rule (_page_name), and whose git blob id is that file's, and so is a pack of such
    files in the serve's form, a script there as it is or with its comment lines emptied as ``emptied`` names it
    (pack_of_page_files, emptied_pages). Any other reply must be plain text (plain_faults), and is read by
    that scan too, and for the box's values, and the shapes where it decodes
    to text or to a long stretch of it, in what a value base64 or hex encoded once may be written as besides
    (_encoded_once_found), as the manifest is. The shapes are looked for in
    every reply but a page file that is not HTML, and in the manifest's names and values as they are (a kept header's
    value, a POST body's), not as JSON spells them. A piece of a secret's value (_ENV_PIECE) is looked for in every
    reply but a page file, which is the repo's own bytes, the same in every build, and holds words ("abstract") that a
    piece may be, and in the manifest."""
    box = tuple(box)
    in_pages = tuple(b for b in box if b[0] != _ENV_PIECE)
    variables = _variables_by_value()
    hits = []
    for n, ex in enumerate(entries):
        where = f"entry {n} ({ex.method} {ex.path})"
        name = _page_name(ex.path) if ex.method == "GET" else None
        page = (name in pages and blob_id(ex.data) == pages[name]) or (
            ex.method == "GET" and pack_of_page_files(ex.path, ex.data, pages, emptied))
        faults = [] if page else plain_faults(ex.data)
        if faults:
            hits.append(f"{where} is no plain text, as every reply but a page file of the build's commit must be: "
                        + ", ".join(faults))
            continue
        own = page and not ex.ctype.startswith(_HTML)
        pats = in_pages if page else box
        found = _kinds(_views(ex.data), pats if own else pats + SHAPES)
        if not page:
            found = {**_encoded_once_found(ex.data, box), **found}
        binary = own and _binary(ex.data)
        hits += [_hit(where, kind, value, variables, own, binary) for kind, value in sorted(found.items())]
    names = "\n".join(_strings(manifest)).encode("utf-8", "surrogatepass")
    found = {**_encoded_once_found(names, box), **_kinds(_views(names), box + SHAPES)}
    hits += [_hit("the manifest", kind, value, variables) for kind, value in sorted(found.items())]
    if hits:
        raise Refused("the snapshot would hold something of the build box or of a person: " + "; ".join(hits))


#: what to do about a host or login name of the box found in a page's own file (_hit)
_SHORT_NAMES = {"the build box's host name": "build on another box, one whose host name",
                "the build box's user name": "build as another user, one whose login name"}


def _variables_by_value() -> "dict[tuple[str, str], list[str]]":
    """The variables of the builder's environment that hold each (kind, value) that scan looks for, by name."""
    held = {}
    for kind, name, value in _environment_values():
        held.setdefault((kind, value), set()).add(name)
    return {key: sorted(names) for key, names in held.items()}


def _hit(where: str, kind: str, value: str, variables: dict, own: bool = False, binary: bool = False) -> str:
    """The line for one kind found, which names no value but in a page's own file (``own``), the repo's bytes and the
    same in every build. A value of the builder's environment is named by the variables that hold it
    (``variables``, _variables_by_value), never by the value, in any reply and in the manifest, so the person
    building knows which to leave out when it holds no secret. In a page's own file a host or login name is named,
    which the person building knows, with what to do: a name that is a word of the page ("root", "build", "server")
    makes every build refused, and one shorter than BINARY_SHORTEST turns up by chance in the bytes of an image or a
    video (``binary``)."""
    if kind in (_ENV_SECRET, _ENV_PIECE, _ENV_VALUE):
        names = variables.get((kind, value), [])
        them = "that variable" if len(names) == 1 else "those variables"
        if own:
            return (f"{where} holds {kind} ({', '.join(names)}), and it is the page's own file, the same in every "
                    f"build: to build a preview, build in an environment without {them}, or with a value the page "
                    f"does not hold")
        # a piece of a secret may be a word of the value that a reply holds too ("credentials" of a URL's path)
        return f"{where} holds {kind} ({', '.join(names)}): if it holds no secret, build without {them}"
    if own and kind in _SHORT_NAMES:
        if binary and _too_short_for_binary(value):
            return (f"{where} holds {kind}, {value!r}, by chance in the bytes of the page's own file, an image or a "
                    f"video the same in every build: to build a preview, {_SHORT_NAMES[kind]} has {BINARY_SHORTEST} "
                    f"characters or more")
        return (f"{where} holds {kind}, {value!r}, and it is the page's own file, the same in every build: to build a "
                f"preview, {_SHORT_NAMES[kind]} is no word of the page")
    return f"{where} holds {kind}"


def _strings(doc):
    """Every key and value of a JSON document, each as a string."""
    if isinstance(doc, dict):
        for key, value in doc.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(doc, list):
        for value in doc:
            yield from _strings(value)
    else:
        yield str(doc)


# --- writing it -----------------------------------------------------------------------------------------------------

def snapshot_manifest(entries: "list[Exchange]", kernel: str, inputs: str) -> dict:
    rows = []
    for ex in entries:
        row = {"method": ex.method, "path": ex.path, "status": ex.status, "type": ex.ctype,
               "sha256": hashlib.sha256(ex.data).hexdigest()}
        if ex.method == "POST":
            row["body"] = ex.body or {}
        kept = {k: v for k, v in ex.headers.items() if k in door_preview.KEPT_HEADERS}
        if kept:
            row["headers"] = kept
        rows.append(row)
    return {"schema": door_preview.SCHEMA, "kernel": kernel, "inputs": inputs, "entries": rows}


def write_atomically(out: Path, manifest: dict, blobs: "dict[str, bytes]", inputs: str,
                     bound: "Bound | None" = None) -> None:
    """Check that a door loads the snapshot, from a folder beside ``out`` that goes again, then write it into ``out``
    through rsi_core.io: each blob under its sha256 first, flushed, then preview.json, which names them, last. A
    blob is only ever added under its own hash, and the only blobs removed are those neither the current preview.json
    nor the new one names, before anything is written, so a door that loads meanwhile, and a crash at any point,
    find the old preview.json with all its blobs or the new one with all of its own. The folders are made to last
    before any blob is written.

    One writer at a time, under a lock in ``out``. Neither ``out`` nor its blob folder may be a symbolic link: each is
    opened as a folder without following one (_FOLDER), the blob folder under the lock, and every name in them is
    reached through those descriptors, so a folder swapped for a link while a build waits for the lock, or writes,
    leads nowhere else. What remains: the folders above ``out`` are followed as they are, and a process that can
    write in ``out`` can still remove or change what is there (a door checks every blob against its name) or move
    ``out`` away, after which the build finishes writing into the folder it opened, wherever that now is.

    The trial folder is made and removed in held stretches of ``bound`` (the build's), so no stop leaves it behind,
    and preview.json is written in one too, after which the build has landed (Bound.landed): a stop that comes as it
    is renamed into place no longer reports a failed build with the new snapshot in place."""
    from rsi_core.io import atomic_write_bytes, sync_dir
    held = bound.held if bound else contextlib.nullcontext
    text = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode()
    trial = None
    try:
        with held():
            trial = Path(tempfile.mkdtemp(prefix=f".{out.name}.check-", dir=out.parent))
        (trial / door_preview.BLOBS).mkdir()
        for sha, data in blobs.items():
            (trial / door_preview.BLOBS / sha).write_bytes(data)
        (trial / door_preview.MANIFEST).write_bytes(text)
        try:
            door_preview.load(trial, inputs).for_box(None)       # a door loads it and can mark it for its box
        except ValueError as exc:
            raise Refused(f"the door would not load the snapshot: {exc}") from None
    finally:
        if trial is not None:
            with held():
                shutil.rmtree(trial, ignore_errors=True)
    with contextlib.suppress(FileExistsError):
        os.mkdir(out)
    sync_dir(out.parent)                                        # the folders last before anything in them
    with _folder(out) as here, open(WRITE_LOCK, "a", opener=_opener(here)) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with contextlib.suppress(FileExistsError):
            os.mkdir(door_preview.BLOBS, dir_fd=here)
        os.fsync(here)
        with _folder(out / door_preview.BLOBS, door_preview.BLOBS, here) as folder:
            current = _named(here)
            for name in os.listdir(folder):
                if name not in current and name not in blobs:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(name, dir_fd=folder)
            for sha, data in blobs.items():
                if not _holds(folder, sha):
                    atomic_write_bytes(sha, data, dir_fd=folder)
            os.fsync(folder)                                    # every blob lasts before the manifest names it
        # held, so a stop lets the rename and its fsync finish; then the build has landed, and a stop that came in it,
        # or comes later, is not raised (one raised here reported a failed build with the new snapshot in place)
        with held():
            atomic_write_bytes(door_preview.MANIFEST, text, dir_fd=here, fsync_dir=True)
            if bound:
                bound.landed = True


#: how write_atomically opens a folder: never through a symbolic link, and as a folder or not at all
_FOLDER = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


@contextlib.contextmanager
def _folder(path: Path, name: "str | None" = None, parent: "int | None" = None):
    """A descriptor of the folder ``path``, or of ``name`` in the open folder ``parent``; Refused when it is a symbolic
    link or no folder."""
    try:
        fd = os.open(path if name is None else name, _FOLDER, **({} if parent is None else {"dir_fd": parent}))
    except OSError:
        raise Refused(_no_folder(path)) from None
    try:
        yield fd
    finally:
        os.close(fd)


def _no_folder(path: Path) -> str:
    return f"{path} is a symbolic link or not a folder; the snapshot is written only into a folder of its own"


def _opener(folder: int):
    """An open() opener for a name in the open ``folder`` that never follows a symbolic link."""
    return lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=folder)


def _named(folder: int) -> "set[str]":
    """The blobs the snapshot's preview.json in the open ``folder`` names: none when it has none, or one no door
    loads, because then there is nothing to keep for it."""
    try:
        with open(door_preview.MANIFEST, "rb", opener=_opener(folder)) as f:
            return {e["sha256"] for e in json.loads(f.read())["entries"]}
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def _holds(folder: int, sha: str) -> bool:
    """Whether the open blob ``folder`` holds ``sha`` as a plain file of the bytes it names (O_NONBLOCK: a pipe by
    that name is opened, found no plain file, and replaced, never waited on)."""
    try:
        f = open(sha, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK
                                                                | os.O_CLOEXEC, dir_fd=folder))
    except OSError:
        return False
    with f:
        return stat.S_ISREG(os.fstat(f.fileno()).st_mode) and hashlib.sha256(f.read()).hexdigest() == sha


#: the lock in the snapshot's folder that one write_atomically holds at a time (two builds at once)
WRITE_LOCK = ".write.lock"


def reusable(out: Path, inputs: str) -> bool:
    """Whether ``out`` holds a snapshot of these inputs that a door serves: one it loads and can mark for its box."""
    try:
        door_preview.load(out, inputs).for_box(None)
        return True
    except ValueError:
        return False


def build(out: Path, root: Path, timeout: float, *, arch: str = door_preview.DEFAULT_ARCH, serve=None,
          recorder=None) -> str:
    """Build the snapshot at ``out`` -> "reused" or "built ..."; Refused, TimeUp or Stopped otherwise. ``serve`` and
    ``recorder`` are the two steps that start something, which a test replaces."""
    serve, recorder = serve or functools.partial(throwaway_serve, arch=arch), recorder or record_page
    t0 = time.monotonic()
    with bounded(timeout) as bound:
        # every step under the bound, these first ones too: a FIFO named preview.json in ``out`` holds the read that
        # looks for a snapshot to reuse until something writes to it
        inputs = door_preview.inputs_hash(root, arch)
        if reusable(out, inputs):
            return "reused"
        check_names()
        pages = page_files(root)
        emptied = emptied_pages(root, pages)
        if out.is_symlink() or out.exists() and not out.is_dir():
            raise Refused(_no_folder(out))     # now, not after the build (write_atomically checks it again)
        out.parent.mkdir(parents=True, exist_ok=True)
        scratch = None
        try:
            with bound.held():
                scratch = Path(tempfile.mkdtemp(prefix=f".{out.name}.scratch-", dir=out.parent))
            with serve(root, scratch, bound) as srv:
                t1 = time.monotonic()
                rec = recorder(srv, bound)
                t2 = time.monotonic()
            kernel = srv.kernel
            entries = judge(rec, root, kernel)
            neutral(entries, scratch, root)
            if not any(ex.ctype.startswith(_HTML) and ex.path == MOUNT + "/" for ex in entries):
                raise Refused("the recording holds no page shell at /lineinfo/")
            with_boot_replies(entries)
            manifest = snapshot_manifest(entries, kernel, inputs)
            scan(entries, manifest, pages, secrets_of_box(root, (scratch, out.parent), (srv.key,)), emptied)
            blobs = {hashlib.sha256(ex.data).hexdigest(): ex.data for ex in entries}
            write_atomically(out, manifest, blobs, inputs, bound)
        finally:
            if scratch is not None:
                with bound.held():
                    shutil.rmtree(scratch, ignore_errors=True)
    size = sum(len(b) for b in blobs.values())
    return (f"built {out.name}: {kernel}, {len(entries)} entries, {size} bytes in {len(blobs)} blobs, in "
            f"{time.monotonic() - t0:.1f} s (the serve and its kernel {t1 - t0:.1f} s, the walk {t2 - t1:.1f} s)")


def check(out: Path, root: Path, mode: str, arch: str = door_preview.DEFAULT_ARCH) -> "str | None":
    """None when the release may go out with this mode, else the one line that says why not."""
    if mode == "off":
        return None
    try:
        door_preview.load(out, door_preview.inputs_hash(root, arch)).for_box(None)   # as a door loads and serves it
    except ValueError as exc:
        return f"the preview is on ({mode}) but this release has no snapshot: {exc}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="preview_build.py", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the preview snapshot, or reuse the one there")
    c = sub.add_parser("check", help="exit 1 with one line when the preview is on and its snapshot is missing or stale")
    for p in (b, c):
        p.add_argument("--out", required=True, type=Path, help="the snapshot folder")
        p.add_argument("--repo", type=Path, default=ROOT, help="the tree the page comes from (default: this one)")
        p.add_argument("--arch", help="the arch the snapshot's kernel is built for: the GPU's of the box that shows it "
                                      f"(default {door_preview.DEFAULT_ARCH}, as for anything that is no arch)")
    b.add_argument("--timeout", type=float, default=60.0, help="seconds the whole build may take (default 60)")
    c.add_argument("--mode", required=True, choices=("off", "public", "link"), help="the install's preview setting")
    k = sub.add_parser("keep", help="run a command and stop all it starts when it ends or this is told to stop "
                                    "(the build's serve runs under it: start_kept)")
    k.add_argument("--parent", required=True, type=int, help="the builder's pid, whose death stops the command too")
    k.add_argument("command", nargs=argparse.REMAINDER, help="-- and the command")
    a = ap.parse_args(argv)
    if a.cmd == "keep":
        return keep(a.command[1:] if a.command[:1] == ["--"] else a.command, a.parent)
    out, root = a.out.absolute(), a.repo.resolve()
    arch, why = door_preview.checked_arch(a.arch)
    if why:
        say(f"--arch {why}")
    if a.cmd == "check":
        why = check(out, root, a.mode, arch)
        if why:
            say(why)
        return 1 if why else 0
    try:
        say(build(out, root, a.timeout, arch=arch))
        return 0
    except Refused as exc:
        say(f"preview build refused: {exc}")
    except TimeUp:
        say(f"preview build stopped: it took longer than {a.timeout:g} s, and everything it started was stopped")
    except Stopped as exc:
        say(f"preview build stopped by {exc}, and everything it started was stopped")
    except Exception as exc:                # noqa: BLE001 - one line whatever failed: a serve that died, a bad tree
        why = (str(exc).strip().splitlines() or ["(no message)"])[0][:300]
        say(f"preview build failed: {type(exc).__name__}: {why}, and everything it started was stopped")
    return 1


if __name__ == "__main__":
    sys.exit(main())
