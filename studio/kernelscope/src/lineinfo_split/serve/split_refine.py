"""The background refine of a published split (``verify.refine_split``), its status file and the
``split_refine`` op that reads it.

A build whose split search ran out of rounds publishes a verified split with some statements kept
whole (``split_search.state`` "refining"), or the source unsplit ("searching"). persist_artifact then
starts this job, which narrows that whole set with trial compiles under ``<workdir>/<name>/refine/``
only, and saves what it reached into the kernel's salvage memory, the memory the next build's proof
reads. The job publishes nothing. When it ends with fewer statements whole it forgets the build's memo
entry, so the next build of the same source compiles and proves the finer split instead of replaying
this one. ``<workdir>/<name>/split_refine.json`` says how it went, and the page reads it through the
op to rebuild once a finer split is ready (webui/splitrefine.js).

One refine runs per kernel: start_refine stops an earlier one, and phased.stop_name, which every new
build of the kernel calls before it rewrites the tree, stops and joins it. The job is registered in
``phased._REFINING`` rather than ``phased._RUNNING``, because it is not a phase B and nothing that
collects, cancels or waits on a phase B should take it for one.
"""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from typing import Optional, Tuple

from rsi_core import pidreclaim
from rsi_core.io import atomic_write_json

from . import background_work, buildmemo, phased
from .op_schema_keys import NO_PROOF_MODES
from .validate import _MAX_NAME, _OpConfig, _artifact_dir, _sanitize_name, refuse, unknown_keys

SCHEMA = "kernelscope/split-refine@1"
STATUS_FILE = "split_refine.json"
#: the split search's states that leave a finer split to look for
REFINE_STATES = ("refining", "searching")
SPLIT_REFINE_KEYS = frozenset({"name"})
#: how long start_refine waits for an earlier refine of the kernel to stop before it gives up
_STOP_EARLIER_S = 30.0
#: a refine in another process is asked to stop through this marker beside its status file: a
#: rebuild of several kernels runs them all in one lane's worker, so the next build of one of
#: them, in its own worker, cannot see the job
STOP_FILE = "split_refine.stop"
#: refines one worker process runs at once; a rebuild of many kernels starts no more than this
_MAX_RUNNING = 2


def deadline_s() -> float:
    """How long one refine may run (``KSCOPE_SPLIT_REFINE_S``, default 600 s); 0 starts none."""
    try:
        return max(0.0, float(os.environ.get("KSCOPE_SPLIT_REFINE_S", "600")))
    except ValueError:
        return 600.0


def status_path(workdir: str, name: str) -> str:
    return os.path.join(buildmemo.kernel_dir(workdir, name), STATUS_FILE)


def stop_path(workdir: str, name: str) -> str:
    return os.path.join(buildmemo.kernel_dir(workdir, name), STOP_FILE)


def read_status(workdir: str, name: str) -> Optional[dict]:
    rec = None
    with contextlib.suppress(OSError, ValueError):
        with open(status_path(workdir, name)) as f:
            rec = json.load(f)
    return rec if isinstance(rec, dict) and rec.get("schema") == SCHEMA else None


def running_anywhere(workdir: str, name: str) -> bool:
    """Whether a refine of ``name`` runs in this process or, by its status file and the worker
    pid it names, in another."""
    if any(j.running for j in phased.refining_jobs(name)):
        return True
    rec = read_status(workdir, name)
    return bool(rec and rec.get("state") == "running" and _alive(rec))


def stop_everywhere(workdir: str, name: str, timeout: float = _STOP_EARLIER_S) -> bool:
    """Ask every refine of ``name`` to stop, in this process and in any other worker, and wait
    for it -> whether none is left running. The marker stays until a new refine starts, so a
    job that reads it late still stops."""
    left = [j for j in phased.refining_jobs(name) if not j.cancel_and_join(timeout)]
    if left:
        return False
    rec = read_status(workdir, name)
    if not (rec and rec.get("state") == "running" and _alive(rec)):
        return True
    kdir = buildmemo.kernel_dir(workdir, name)
    if not os.path.isdir(kdir):
        return True
    with contextlib.suppress(OSError):
        with open(stop_path(workdir, name), "w") as f:
            f.write(str(os.getpid()))
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        rec = read_status(workdir, name)
        if not (rec and rec.get("state") == "running" and _alive(rec)):
            return True
        time.sleep(0.1)
    return False


def _count(per_file) -> int:
    """The statements a ``{file: [positions]}`` set names."""
    if not isinstance(per_file, dict):
        return 0
    return sum(len(v) for v in per_file.values() if isinstance(v, list))


class SplitRefineJob:
    """One daemon thread running ``verify.refine_split`` for a kernel, with the attributes the
    phased helpers read on a background job."""

    #: a refine is parked under no build token
    token = None

    def __init__(self, workdir: str, name: str, recipe: dict, *, version_id: Optional[str] = None,
                 memo_key: Optional[str] = None, deadline: Optional[float] = None):
        self.name = name
        self.workdir = workdir
        self.entry = {"name": name, "workdir": workdir}
        self.recipe = dict(recipe)
        self.version_id = version_id
        self.memo_key = memo_key
        self.deadline = deadline_s() if deadline is None else float(deadline)
        # the whole set the build published: what the refine may narrow plus what stays whole
        self.before = _count(self.recipe.get("whole")) + _count(self.recipe.get("keep_whole"))
        self.finished = threading.Event()
        self.result: Optional[dict] = None
        self.exc: Optional[BaseException] = None
        self._left: Optional[int] = None
        self._cancel = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = time.time()

    @property
    def running(self) -> bool:
        return self._thread is not None and not self.finished.is_set()

    @property
    def stopped_by_cancel(self) -> bool:
        if not self.finished.is_set():
            return False
        from ..verify import BuildCancelled
        return isinstance(self.exc, BuildCancelled)

    def start(self) -> "SplitRefineJob":
        # "running" lands before the op that started it replies, so the page's first read sees it
        self._write("running")
        with phased._RUNNING_LOCK:
            phased._REFINING[id(self)] = self
        from .. import toolbox
        # carried: the job outlives the build's op, so its compiles keep that op's tool roots in a public
        # serve, rather than whatever op the worker runs next. Unlike phase B it holds no family lease
        # (items.heads.carried): a delete would wait up to ten minutes behind it and then refuse, while
        # without one the delete goes ahead and its retirement of the kernel's idle worker ends the job.
        # The idle reap keeps the worker until the job ends (background_work).
        run = toolbox.carry(self._run)
        hold = background_work.Hold()
        t = threading.Thread(target=hold.around(run), daemon=True,
                             name="kscope-split-refine-%s" % self.name)
        self._thread = t
        try:
            t.start()
        except BaseException:
            hold.give_back()
            with phased._RUNNING_LOCK:
                phased._REFINING.pop(id(self), None)
            self._write("failed", reason="the refine's thread could not start")
            raise
        return self

    def _on_wave(self, whole_left) -> None:
        self._left = _count(whole_left)

    def _stop_asked(self) -> bool:
        # a worker that cannot see this job writes the stop marker beside the status file
        return self._cancel.is_set() or os.path.exists(stop_path(self.workdir, self.name))

    def _run(self) -> None:
        from .. import verify
        try:
            self.result = verify.refine_split(**self.recipe, deadline_s=self.deadline,
                                              cancel=self._stop_asked, on_wave=self._on_wave)
        except BaseException as e:
            self.exc = e
        finally:
            try:
                self._settle()
            finally:
                with phased._RUNNING_LOCK:
                    phased._REFINING.pop(id(self), None)
                    self.finished.set()

    def _settle(self) -> None:
        """The status file, and the memo entry forgotten when the salvage memory now holds a finer
        split than the published one."""
        from ..verify import BuildCancelled
        res = self.result if isinstance(self.result, dict) else None
        before = res.get("before", self.before) if res else self.before
        left = res.get("whole_count") if res else self._left
        if res is not None and res.get("stale"):
            state, reason, left = "stopped", "%s, so it searched nothing" % res["stale"], None
        elif res is not None and res.get("saved") is False:
            # a build landed meanwhile and owns the memory: what this refine found is dropped
            state, reason, left = "stopped", "the source changed while it ran, so nothing was saved", None
        elif res is not None and res.get("exact"):
            state, reason = ("ready" if left is not None and left < before else "exact"), None
        elif res is not None:
            # not every statement was decided (the time limit, or a trial that could not compile),
            # but what it found is finer: a rebuild publishes that, and its own refine goes on
            state = "ready" if left is not None and left < before else "stopped"
            reason = ("it stopped before every statement was decided (the time limit of %g s, or "
                      "a trial compile that could not run); the next build starts from what it "
                      "found" % self.deadline)
        elif isinstance(self.exc, BuildCancelled):
            state = "stopped"
            reason = "a newer build of the kernel or a stop ended it; the next build starts from what it found"
        else:
            state = "failed"
            reason = "%s: %s" % (type(self.exc).__name__, self.exc)
        if left is not None and left < before and self.memo_key:
            with contextlib.suppress(Exception):
                buildmemo.forget(buildmemo.kernel_dir(self.workdir, self.name), self.memo_key)
        self._write(state, reason=reason, before=before, whole=left,
                    trials=(res or {}).get("trials"), waves=(res or {}).get("waves"),
                    secs=(res or {}).get("secs"), finished=round(time.time(), 1))

    def _write(self, state: str, **fields) -> None:
        """Best effort: a status that cannot be written costs the page its rebuild offer, never the
        build. A kernel whose directory went (a delete) gets none back."""
        kdir = buildmemo.kernel_dir(self.workdir, self.name)
        if not os.path.isdir(kdir) or os.path.islink(kdir):
            return
        rec = {"schema": SCHEMA, "state": state, "name": self.name, "version_id": self.version_id,
               "before": self.before, "whole": None, "trials": None, "waves": None, "secs": None,
               "started": round(self._started, 1), "finished": None, "reason": None,
               # the worker that runs it, when it started and in which pid namespace, so a reader in
               # another process can tell a refine that died with its worker from one still going, and
               # from a later process that reuses its pid (a redeploy restarts a container's numbering)
               "pid": os.getpid(), "pid_start": pidreclaim.start_time(os.getpid()),
               "pid_ns": pidreclaim.pid_namespace()}
        rec.update(fields)
        with contextlib.suppress(OSError, TypeError, ValueError):
            atomic_write_json(status_path(self.workdir, self.name), rec, fsync=False)

    def request_cancel(self) -> None:
        self._cancel.set()

    def cancel_and_join(self, timeout: Optional[float] = None) -> bool:
        """Cancel and wait; False means it is still inside a compile."""
        self.request_cancel()
        if self._thread is None:
            return True
        return self.finished.wait(phased._cancel_wait_s() if timeout is None else timeout)

    def unlink_when_done(self, entry: dict) -> None:
        """Nothing to cut: the job holds no build's entry, only its own small one."""


def clear_status(workdir: str, name: str) -> None:
    """Forget the last refine's status: the build just saved asked for none (its split is exact, or
    it replayed a memo), so a "ready" left behind must not make the page build again."""
    with contextlib.suppress(OSError):
        os.unlink(status_path(workdir, name))


def start_refine(cfg: _OpConfig, prep: dict, art: dict, recipe: Optional[dict],
                 version_id: Optional[str]) -> Optional[SplitRefineJob]:
    """Start the background refine a just-saved build asked for -> the job, or None when the build
    asked for none (no recipe, verify mode off, a split search that is exact, a limit of 0) or an
    earlier refine of the kernel would not stop."""
    if not recipe or prep.get("verify_mode") in NO_PROOF_MODES:
        return None
    if ((art or {}).get("split_search") or {}).get("state") not in REFINE_STATES:
        return None
    limit = deadline_s()
    if limit <= 0:
        return None
    name = prep["name"]
    # two refines would race on the kernel's salvage memory, in this worker or another
    if not stop_everywhere(cfg.workdir, name, _STOP_EARLIER_S):
        return None
    if sum(1 for j in phased.refining_jobs() if j.running) >= _MAX_RUNNING:
        return None
    kdir = buildmemo.kernel_dir(cfg.workdir, name)
    with contextlib.suppress(OSError):
        os.unlink(stop_path(cfg.workdir, name))
    # the trial trees a killed refine left behind, each a copy of the project
    import shutil
    shutil.rmtree(os.path.join(kdir, "refine"), ignore_errors=True)
    job = SplitRefineJob(cfg.workdir, name, recipe, version_id=version_id,
                         memo_key=prep.get("memo_key"), deadline=limit)
    return job.start()


def replay_blocked(cfg: _OpConfig, name: str, art: Optional[dict]) -> bool:
    """Whether a memo replay of ``art`` would strand the kernel on a coarse split: the artifact
    says a finer split was being searched, and no refine runs now, so only a real build (one
    proof of what the memory holds) moves it on."""
    state = ((art or {}).get("split_search") or {}).get("state")
    if state not in REFINE_STATES:
        return False
    return not running_anywhere(cfg.workdir, name)


def _alive(rec: dict) -> bool:
    """Whether the worker a "running" status names still runs that refine: its pid, with the start time and
    pid namespace it recorded, since a process that started at another time only reuses the pid (a redeploy
    restarts a container's pid numbering, so a new worker, this one included, may carry a dead one's pid)."""
    pid = rec.get("pid")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    # A worker of another pid namespace may still own the refine tree; a status written before the start
    # time and namespace were recorded names neither ("x", "")
    return pidreclaim.alive_in(pid, str(rec.get("pid_start") or "x"), str(rec.get("pid_ns") or ""))


def _op_split_refine(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """What the background refine of a kernel's split is doing: running, ready (a rebuild publishes a finer split), exact, stopped or failed. Hermetic."""
    err = unknown_keys(body, SPLIT_REFINE_KEYS, "split_refine")
    if err is not None:
        return err
    name = body.get("name")
    if isinstance(name, str) and name.endswith(".json"):
        name = name[:-len(".json")]
    if not isinstance(name, str) or not name or len(name) > _MAX_NAME or _sanitize_name(name) != name:
        return refuse(400, "request", "bad_request",
                      "'name' is required: the kernel whose split refine to read")
    from .. import versions
    if not versions.artifact_claimed(cfg.data_dir, name):
        return refuse(404, "request", "unknown_artifact",
                      f"no kernel {name!r} on this server: build it first")
    kdir, why = _artifact_dir(cfg.workdir, name, create=False)
    if why is not None:
        return refuse(400, "request", "bad_request", why)
    rec = read_status(cfg.workdir, name)
    if rec is None:
        return 200, {"ok": True, "name": name, "state": "none", "running": False}
    out = {k: v for k, v in rec.items() if k not in ("schema", "pid", "pid_start", "pid_ns")}
    running = any(j.running for j in phased.refining_jobs(name))
    if not running and out.get("state") == "running":
        # the refine runs in the build's lane worker, so this process's registry rarely holds it
        running = _alive(rec)
        if not running:
            out["state"] = "stopped"
            out["reason"] = "the worker that ran it ended before it finished"
    out.update(ok=True, name=name, running=running)
    return 200, out
