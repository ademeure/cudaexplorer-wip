"""The early run: launch a build's original cubin the moment it compiles (~0.2 s
in), rather than after the phase-A reply and a second round trip
(docs/COMPILE_LATENCY.md).

Those bytes are unproven, so the run must be voidable. It executes a private
snapshot marked against the build's proof token (``phased.mark_action``),
minted before phase B, and the upgrade voids only a result whose ``code_sha``
the panes no longer show. The snapshot reaches the run op as an
:class:`EarlyCubin`, which no HTTP body can spell; the result is filed as
``.early_run.<token>.json``. Its run id is minted when it runs, and its record
is stored when the build's verify passes (serve/phase_a_runs.py). Sources with
``__sass__`` or ``__clk__`` blocks, manual verify and projects never run early.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
from rsi_core import forksafe
import time
from typing import List, Optional, Tuple

from rsi_core.io import atomic_open, atomic_write_json, is_temp_name

from .. import stages, toolbox
from . import background_work, phased
from .validate import _artifact_dir, _sanitize_name
from rsi_core import mcp as _mcp

# the run owner; None resolves to run.run_launch at call time (tests set a fake)
RUN_OP = None

RESULT_PREFIX = ".early_run."       # <artifact dir>/.early_run.<token>.json
SNAPSHOT_PREFIX = ".early."         # <artifact dir>/.early.<token>.cubin
STALE_S = 600.0
COLLECT_POLL_S = 0.02
# the collect's ceiling; past it the collector runs the build itself
COLLECT_TIMEOUT_S = 90.0
_LAUNCH_DENY = ("patch_id", "compare", "ref", "_pending_cubin",
                "early_run_token", "_early_cubin", "_phase_a_token",
                "dry_run")


# name -> the early runs this process runs for it, so a cancel can reach them (abort_named)
_JOBS: dict = {}
_JOBS_LOCK = forksafe.fresh(threading.Lock())


def abort_named(name: Optional[str] = None, before: Optional[float] = None,
                actor: Optional[str] = None, *, workdir: Optional[str] = None) -> List[str]:
    """Abort the early runs in this process of ``name`` (None: every one) that started before
    ``before`` (time.time()) for ``actor`` (None: anyone's): none files its result, and none
    submits a batch from now on -> their batch labels, for the caller to cancel."""
    with _JOBS_LOCK:
        jobs = [j for nm, js in _JOBS.items() if name is None or nm == name for j in js]
    out = []
    for job in jobs:
        if workdir is not None and os.path.realpath(getattr(job.cfg, "workdir", "")) != os.path.realpath(workdir):
            continue
        if before is not None and job.t_started >= before:
            continue
        if actor is not None and getattr(job.cfg, "actor", None) != actor:
            continue
        job.abort()
        out.append(job.label)
    return out


class EarlyCubin:
    """The run op's private snapshot: an object, never JSON, so no request can name a file to run."""
    __slots__ = ("path",)

    def __init__(self, path: str):
        self.path = path


def mint_token() -> str:
    return secrets.token_urlsafe(12)


def result_path(workdir: str, name: str, token: str) -> Optional[str]:
    d, err = _artifact_dir(workdir, _sanitize_name(name))
    if err is not None or not isinstance(token, str) or not token \
            or "/" in token or "\\" in token:
        return None
    return os.path.join(d, RESULT_PREFIX + token + ".json")


def _sweep(d: str) -> None:
    """Drop results, snapshots and the temp files of their killed writers, once STALE_S old."""
    now = time.time()
    try:
        for fn in os.listdir(d):
            if not ((fn.startswith(RESULT_PREFIX) and fn.endswith(".json"))
                    or (fn.startswith(SNAPSHOT_PREFIX)
                        and fn.endswith(".cubin"))
                    or (fn.startswith(("." + RESULT_PREFIX, "." + SNAPSHOT_PREFIX))
                        and is_temp_name(fn))):
                continue
            p = os.path.join(d, fn)
            try:
                if now - os.path.getmtime(p) > STALE_S:
                    os.unlink(p)
            except OSError:
                pass
    except OSError:
        pass


def _exec_configured() -> Tuple[bool, Optional[str]]:
    """Whether a KernelBox boundary is configured (no network); without one the client runs the build itself."""
    try:
        ok, why = _mcp.configured()
        return bool(ok), why
    except Exception as e:                           # pragma: no cover
        return False, f"{type(e).__name__}: {e}"


def eligible(prep: dict) -> Tuple[Optional[dict], str]:
    """``(bag, "")`` for an eligible request, else ``(None, why)``."""
    bag = prep.get("early_run")
    if not isinstance(bag, dict):
        return None, "not requested"
    ok, why = _exec_configured()
    if not ok:
        return None, "no execution boundary is configured" + \
            (f" ({why})" if why else "")
    if prep.get("verify_mode") == "manual":
        return None, "verify.mode manual: no proof will run, so nothing could void it"
    if prep.get("project"):
        return None, "project builds are not run early"
    bad = [k for k in _LAUNCH_DENY if k in bag]
    if bad:
        return None, "the launch bag names " + ", ".join(bad)
    twin = marker_twin(prep)
    if twin is None:
        return None, "the source could not be read"
    if twin:
        return None, ("the source carries __sass__ or __clk__ blocks: its original "
                      "cubin is the marker twin, not a runnable program")
    return dict(bag), ""


def marker_twin(prep: dict) -> Optional[bool]:
    """Whether the build's original cubin is the marker twin of ``__sass__`` or ``__clk__`` blocks, whose Run waits
    for the inline patch after the proof; None when the source could not be read."""
    # the prepass has already written the marked twin to src_path, so a __clk__ build's file names no block by
    # then: ask the prepass, and read the file for a marker loop as well. A file of
    # __mark__, __trace__ or __trace_diff__ alone has no marker block and runs as written
    if (prep.get("inline_sass") or {}).get("blocks"):
        return True
    try:
        with open(prep["src_path"], "rb") as f:
            data = f.read()
    except (OSError, KeyError):
        return None
    from ..inline_sass.markerscan import has_marker_loop
    return b"__sass__" in data or has_marker_loop(data)


class EarlyRunJob:
    """One build's early run: snapshot, mark, run on a daemon thread, file the result."""

    def __init__(self, cfg, name: str, token: str, launch: dict,
                 t_dispatch: float, build: Optional[dict] = None, boot=None):
        self.cfg, self.name, self.token = cfg, name, token
        # the GPU boot its build sent (serve/run_preboot.py), stopped as this run dispatches
        self.boot = boot
        self.label = f"early:{name}:{token}"     # its batches' (rsi_core.mcp.journal_label)
        self.t_started = float("inf")            # time.time() its run thread began
        self.build = dict(build or {})       # its build's settings, which its run reads with
        self.launch = dict(launch)
        self.t_dispatch = t_dispatch
        self.t_cubin: Optional[float] = None
        self.started = threading.Event()
        self.done = threading.Event()
        self.aborted = False
        self.why = ""                  # why it never started
        self.result: Optional[Tuple[int, dict]] = None
        self.snapshot: Optional[str] = None
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        # its run goes to KernelBox as the op's user, from its submit to its last poll, even
        # after the op has answered (op_worker._op_client)
        self._user_client = _mcp.current_user_client()
        # and its tools get the op's roots (toolbox.carry), though the compile that starts it may
        # be a phase B that runs after the op, beside another op
        self._run_carried = toolbox.carry(self._run_as_user)

    # called once, from the compile thread
    def on_cubin(self, path: str) -> None:
        with self._lock:
            if self.started.is_set() or self.aborted:
                return
            d, err = _artifact_dir(self.cfg.workdir, _sanitize_name(self.name))
            if err is not None:
                self.why = err
                return
            _sweep(d)
            snap = os.path.join(d, SNAPSHOT_PREFIX + self.token + ".cubin")
            try:
                # no fsync: a private copy this process runs and deletes, which no crash needs
                with atomic_open(snap, create_mode=0o600, fsync=False) as out, \
                        open(path, "rb") as src:
                    out.write(src.read())
            except OSError as e:
                self.why = f"could not snapshot the original cubin: {e}"
                return
            self.snapshot = snap
            from .run.gates import hold_snapshot_build
            hold_snapshot_build(snap, self.build, self.token)
            self.t_cubin = time.monotonic()
            self.started.set()
            if self.boot is not None:
                # the run's own batch keeps the container from here: a renewal beside it would
                # only wait for a second one
                self.boot.stop()
            from .. import items
            # carried from the op that started it: the family stays held while the run goes on, and
            # its tools keep the op's roots (toolbox.carry, bound when the job was made)
            run = items.heads.carried(self._run_carried)
            # the idle reap keeps the worker until the run ends, also once its build's proof was
            # collected; a run that starts after the phase-A reply starts while the parked build
            # still keeps the worker (background_work)
            hold = background_work.Hold()
            t = threading.Thread(target=hold.around(run), daemon=True,
                                 name="kscope-early-run-" + self.name)
            self._thread = t
            try:
                t.start()
            except Exception as e:                       # pragma: no cover
                hold.give_back()
                self.started.clear()
                self.why = f"could not start the run thread: {e}"

    def _run_as_user(self) -> None:
        from .. import kbox_client as _kc
        # this thread outlives its op, and the next op on this worker resets the process default
        _kc.pin_priority(getattr(self.cfg, "gpu_priority", None))
        _kc.pin_placement_wait(getattr(self.cfg, "placement_wait_s", None),
                               source=getattr(self.cfg, "placement_wait_from", None),
                               keyed=bool(getattr(self.cfg, "placement_wait_key", False)))
        # a run, Perf or Power press by its items (public_gpu.call_limit), whatever op the worker runs next
        from .. import public_gpu
        public_gpu.pin_kind("run")
        if getattr(self.cfg, "private_workspace", False):
            # heads.carried entered this background operation's own form and client id. Replaying
            # the build's captured client would skip that choice, which a mode change can move.
            if not _mcp.current_user_client()[0]:
                from ..items import ItemError
                raise ItemError("private_remote_scope_missing", "the private early run has no operation identity")
            self._run()
            return
        with _mcp.user_client(*self._user_client):
            self._run()

    def _run(self) -> None:
        with _JOBS_LOCK:
            self.t_started = time.time()
            _JOBS.setdefault(self.name, set()).add(self)
        try:
            self._run_labelled()
        finally:
            with _JOBS_LOCK:
                mine = _JOBS.get(self.name)
                if mine is not None:
                    mine.discard(self)
                    if not mine:
                        del _JOBS[self.name]

    def _run_labelled(self) -> None:
        code, payload = 500, {"ok": False, "stage": "early_run",
                              "name": self.name, "error": "did not run"}
        t0 = time.monotonic()
        # only a final artifact with different code makes this result stale
        code_sha = None
        try:
            from .. import sassflow
            code_sha = sassflow._nondebug_sha(self.snapshot)
        except Exception:
            code_sha = None
        try:
            if not phased.mark_action(self.cfg.workdir, self.name, self.token,
                                      "sassrun", {"original": True,
                                                  "code_sha": code_sha}):
                code, payload = 200, {
                    "ok": False, "stage": "early_run", "name": self.name,
                    "code": "unmarked",
                    "error": "the early run could not be marked against the "
                             "build's proof (the pending window is full or "
                             "unwritable), so it did not run — run after "
                             "the build"}
            else:
                body = dict(self.launch)
                for k in _LAUNCH_DENY:
                    body.pop(k, None)
                body.update({"name": self.name, "phase_a": True})
                from .run import LaunchContext, run_launch
                context = LaunchContext(phase_token=self.token,
                                        early=EarlyCubin(self.snapshot))
                op = RUN_OP
                if op is None:
                    op = run_launch
                # the run's own spans; its batches carry its label, so a cancel of its collect
                # reaches them
                with stages.detached(), \
                        _mcp.journal_label(self.label, stopped=lambda: self.aborted):
                    code, payload = op(self.cfg, body, context=context)
        except Exception as e:
            code, payload = 500, {"ok": False, "stage": "early_run",
                                  "name": self.name,
                                  "error": f"{type(e).__name__}: {e}"}
        finally:
            if self.snapshot:
                from .run.gates import drop_snapshot_build
                drop_snapshot_build(self.snapshot)
                try:
                    os.unlink(self.snapshot)
                except OSError:
                    pass
        if isinstance(payload, dict):
            payload = dict(payload)
            payload["early_run"] = {
                "token": self.token, "code_sha": code_sha,
                "cubin_at_ms": int(max(0.0, (self.t_cubin or t0)
                                       - self.t_dispatch) * 1000),
                "elapsed_ms": int((time.monotonic() - t0) * 1000)}
        self.result = (int(code), payload)
        if not self.aborted:
            self._file(self.result)
        self.done.set()

    def _file(self, result: Tuple[int, dict]) -> None:
        p = result_path(self.cfg.workdir, self.name, self.token)
        if p is None:
            return
        try:
            # no fsync: a lost result only makes the collect run the build itself
            atomic_write_json(p, {"code": result[0], "payload": result[1], "t": time.time()},
                              create_mode=0o600, fsync=False)
        except (OSError, TypeError, ValueError):
            pass                    # the collect then runs the build itself

    def abort(self) -> None:
        """The build was abandoned: an unfiled result never will be; a filed one
        is left to the collect and the sweep."""
        with self._lock:
            self.aborted = True

    def reply_block(self) -> Optional[dict]:
        """What the phase-A reply says about this run."""
        if self.aborted:
            return None
        if self.done.is_set() and self.result is not None:
            code, payload = self.result
            # A run done before its build wrote the pending marker (a small kernel, or a split
            # compile longer than the run) read its record as superseded. The reply leaves after
            # the marker, so it says the record's state as of now.
            from . import phase_a_runs
            return {"state": "done", "code": code, "result": phase_a_runs.refresh(self.cfg, payload)}
        if self.started.is_set():
            return {"state": "pending"}
        # never started: the client must not wait, it runs the build itself
        return {"state": "none", "why": self.why or "the original cubin "
                "had not compiled when the reply left"}


def attach(cfg, prep: dict, entry: dict, t_dispatch: float
           ) -> Optional[EarlyRunJob]:
    """Wire an early run onto a phased build before phase B; None (with
    ``entry["early_run_why"]``) when ineligible."""
    bag, why = eligible(prep)
    if bag is None:
        entry["early_run_why"] = why
        return None
    pb = entry.get("pb")
    if pb is None or not hasattr(pb, "on_orig_cubin"):
        entry["early_run_why"] = "this build cannot report its original cubin"
        return None
    tok = entry.get("token") or mint_token()
    entry["token"] = tok
    from .buildmemo import prep_build
    job = EarlyRunJob(cfg, prep["name"], tok, bag, t_dispatch, build=prep_build(prep),
                      boot=prep.get("run_boot"))
    entry["early_run"] = job
    pb.on_orig_cubin = job.on_cubin
    return job


def collect(cfg, name: str, token: str,
            timeout_s: float = COLLECT_TIMEOUT_S
            ) -> Optional[Tuple[int, dict]]:
    """The filed result under ``token`` as ``(code, payload)``, consumed, or None after ``timeout_s``."""
    p = result_path(cfg.workdir, name, token)
    if p is None:
        return None
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            with open(p) as f:
                rec = json.load(f)
            try:
                os.unlink(p)
            except OSError:
                pass
            if isinstance(rec, dict) and isinstance(rec.get("payload"), dict):
                return int(rec.get("code", 200)), rec["payload"]
            return None
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(COLLECT_POLL_S)
