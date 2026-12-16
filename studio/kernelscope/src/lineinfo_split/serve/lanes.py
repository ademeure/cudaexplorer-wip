"""Lanes: ops serialize per artifact (or project target), not server-wide, and each lane's
holder is one lane run with a state machine (docs/CONCURRENCY.md "Lane runs")."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, List, Optional, Tuple

from ..names import twin_name
from . import phased
from .op_table import _is_ktime_check
from .validate import _ms, _sanitize_name

_LANE_MISC = "@misc"               # ops with no addressable subject
# The shared dump lane: every kernel's plain SASS dump (the editor's open) when it is free
# before the artifact's own lane, so an open neither queues behind page-load ops nor pays a
# cold worker.  Outside the worker count cap; the byte budget and the idle reap still bound
# it (~0.2 GB warm per arch, no scheduler, no assembler server).
_LANE_SASSDUMP = "@sassdump"
# A visitor's compile-only build (serve/guest_build.py) takes whichever of these two slots is free first, the first one
# first, so at most two run at once and none waits behind a kernel's lane. Their workers serve visitors' builds for up
# to an hour, each forked from the warm parent ahead of its first build (worker_pool.tend_guest_lanes). Like the dump
# lane they hold no kernel's worker, so the worker count cap leaves them out and a guest's build never retires a
# person's warm worker to make room. @guest1 alone takes the inline-SASS builds for the serve's own arch.
GUEST_SLOTS = ("@guest0", "@guest1")
# Inline SASS for another arch takes one of these, whose worker holds that arch's scheduler, at most one arch each and
# only the first N of them (guest_build.arch_lanes, N from person_cgroups.extra_arches): five, one for each guest arch
# but the serve's own (guest_build.GUEST_ARCHES). Their workers fork at a build, never ahead of one.
GUEST_ARCH_LANES = ("@guest2", "@guest3", "@guest4", "@guest5", "@guest6")
GUEST_LANES = GUEST_SLOTS + GUEST_ARCH_LANES
_SHARED_LANES = frozenset((_LANE_SASSDUMP, *GUEST_LANES))
# A sanctioned pending run or profile (``phase_a: true``) serializes on ``#run``, not behind
# the collect that holds ``artifact:<name>`` through phase B: it snapshots the phase-A
# cubin under a marker-token bracket and touches nothing the collect mutates.  A ktime
# check reads the cubin once and writes nothing but a stale TOML plan's evaluation, which it
# makes under the plan's own evaluation lock (serve/plan_files.py:eval_lock) that orders every
# evaluation across lanes and processes, so it serializes on ``#check``.
# Every other sassrun holds ``#run`` beside the kernel's write lane, as the kernel's one slot
# for a run: a run that waits for its GPU result lets the write lane go and keeps
# ``#run`` until its follow job ends (serve/run_follow.py), so a second run of the kernel, by
# anyone, waits for that slot and not for the write lane.
_RUN_LANE_SUFFIX = "#run"
# the cancel reason of a kernel's GPU run that a newer build of it replaced (dispatch's preempt)
NEWER_BUILD = "newer_build"
# the cancel reason of a request a kernel delete cancelled before it started (kernel_delete._take_families)
KERNEL_DELETE = "kernel_delete"
_CHECK_LANE_SUFFIX = "#check"
# A GPU op on the person's own GPU (serve/own_gpu.py) runs in the ``#page`` lane's worker, which
# makes every KernelBox call through the page relay, and holds the lane an unstamped op of its kind
# holds too, so its writes stay ordered with the kernel's edits and runs. As a side lane it maps
# back to its kernel (_lane_artifact), so the family stamp, a kernel delete, a cancel, the idle reap
# and the worker cap cover its worker as any other.
_PAGE_LANE_SUFFIX = "#page"
_SIDE_LANE_SUFFIXES = (_RUN_LANE_SUFFIX, _CHECK_LANE_SUFFIX, _PAGE_LANE_SUFFIX)


def lane_order(key: str) -> tuple:
    """The one order every request takes its lanes in (dispatch.py), so two requests never wait for each other:
    every ``#run`` slot before any other lane, then by the kernel a lane is about, its write lane before its other
    side lanes. A second run of a kernel then waits for the slot holding no lane, while the write lane stays free for
    the kernel's other ops, and so does a run of a twin, which also holds its family root's write lane: by
    kernel alone, ``artifact:art`` sorted before ``artifact:art__ref#run``."""
    if key.endswith(_RUN_LANE_SUFFIX):
        return 0, key[:-len(_RUN_LANE_SUFFIX)], 0, key
    for suffix in _SIDE_LANE_SUFFIXES:
        if key.endswith(suffix):
            return 1, key[:-len(suffix)], 2, key
    return 1, key, 1, key


def _with_page_lane(primary: str, keys: List[str]) -> Tuple[str, List[str]]:
    """A stamped op's lanes: its kind's lanes, plus the ``#page`` lane of its kernel as the primary
    (the worker's lane). All of them are taken in dispatch's one global order."""
    nm = _lane_artifact(primary)
    page = ("artifact:" + nm if nm else primary.split("#", 1)[0]) + _PAGE_LANE_SUFFIX
    return page, [page] + [k for k in keys if k != page]


def _lane_artifact(key: str) -> Optional[str]:
    """The artifact a lane key is about: a side lane is about its artifact, a project target
    lane carries it after "::", a project-wide lane names none."""
    if key.startswith("artifact:"):
        nm = key.split(":", 1)[1]
        for suffix in _SIDE_LANE_SUFFIXES:
            if nm.endswith(suffix):
                nm = nm[:-len(suffix)]
        return nm
    if key.startswith("project:") and "::" in key:
        return key.split("::", 1)[1]
    return None


_PROJECT_TARGET_OPS = frozenset({
    "project_build", "project_build_upgrade", "project_run", "project_trace"})
# project ops that run their targets' kernels on a GPU: each takes its kernels' #run slots, as a sassrun of one does
_PROJECT_RUN_OPS = frozenset({"project_run", "project_trace"})


def _project_doc_for_lane(data_dir: Optional[str], pid: str) -> Optional[dict]:
    """The project document, for lane selection only; any failure is None, which falls
    back to the widest (project-wide) domain."""
    if not data_dir:
        return None
    try:
        from .project_ops import _ID_RE, _confined
        if not _ID_RE.match(pid):
            return None
        path = _confined(os.path.join(data_dir, "projects"), pid)
        if path is None or not os.path.isfile(path):
            return None
        with open(path) as f:
            doc = json.load(f)
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _project_lane_keys(op_name: str, body: dict, pid: str,
                       data_dir: Optional[str]) -> Tuple[str, List[str]]:
    """Lane keys for one project op: per target, not per project (one lane per project put
    1.4 s of queue in front of a 7-target edit loop).

    ``project_build_upgrade`` must reach the worker holding its ``project_build``'s parked
    build, so both spell the target the same way: explicit ``target``, else the document's
    sole target.  A project-wide op holds ``project:<id>`` and every target lane.  Target
    lanes are keyed by the artifact name (project2.artifact_name), which never collapses two
    targets and lets the reaper protect a parked build.  Any doubt answers project-wide;
    KSCOPE_PROJECT_TARGET_LANES=0 restores one lane per project.  Safe only because the
    document save and project2._save_pindex no longer republish snapshots
    (tests/test_project_lane_writes.py)."""
    from .project2_store import artifact_name
    base = "project:" + _sanitize_name(pid)
    if os.environ.get("KSCOPE_PROJECT_TARGET_LANES", "1") in ("0", "off"):
        return base, [base]
    doc = _project_doc_for_lane(data_dir, pid)
    targets = (doc or {}).get("targets")
    tids = [t.get("id") for t in targets
            if isinstance(t, dict) and isinstance(t.get("id"), str)] \
        if isinstance(targets, list) else []
    if op_name in _PROJECT_TARGET_OPS:
        want = body.get("target")
        if want is None and len(tids) == 1:
            want = tids[0]
        if isinstance(want, str) and want in tids:
            key = base + "::" + artifact_name(pid, want)
            return key, [key]
    if not tids:
        return base, [base]                # unknown target set: widest domain
    return base, [base] + [base + "::" + artifact_name(pid, t) for t in tids]


def _project_run_keys(body: dict, pid: str, data_dir: Optional[str]) -> List[str]:
    """The #run slots of the kernels a project_run or project_trace runs: its target's, or every target's when it
    names no one target, whatever KSCOPE_PROJECT_TARGET_LANES says about its other lanes. A kernel's pending run
    holds that slot through its GPU wait (serve/run_follow.py), so a project's run of the kernel waits for it, and
    the kernel's own run waits for the project's. A project whose document cannot be read names no kernel."""
    from .project2_store import artifact_name
    targets = (_project_doc_for_lane(data_dir, pid) or {}).get("targets")
    tids = [t.get("id") for t in targets
            if isinstance(t, dict) and isinstance(t.get("id"), str)] \
        if isinstance(targets, list) else []
    want = body.get("target")
    if want is None and len(tids) == 1:
        want = tids[0]
    runs = [want] if isinstance(want, str) and want in tids else tids
    return ["artifact:" + artifact_name(pid, t) + _RUN_LANE_SUFFIX for t in runs]


_STORED_KTIME_READS = frozenset({"ktime_get", "ktime_report", "ktime_query", "ktime_diff"})


def _lane_keys_for(op_name: str, body: dict,
                   data_dir: Optional[str] = None) -> Tuple[str, List[str]]:
    """``(primary, all_keys)``: every artifact this request is about.

    The primary lane is also worker affinity (``recompile_upgrade`` must land in the process
    that runs its build).  A multi-subject op holds every listed lane, or a rebuild of side
    ``b`` could tear a compare's snapshot; all keys are taken in one global sort order, so
    two such ops cannot deadlock."""
    if not isinstance(body, dict):
        return _LANE_MISC, [_LANE_MISC]
    if op_name == "guest_build":
        from .guest_build import lane_of
        lane = lane_of(body)                        # @guest0, or the other slot, whichever is free (dispatch.py)
        return lane, [lane]
    if op_name == "rebuild":
        from .rebuild_ops import lane_keys
        keys = lane_keys(body, data_dir)
        return keys[0], keys
    if op_name.startswith("project_"):
        pid = body.get("project")
        if isinstance(pid, dict):
            pid = pid.get("id") or pid.get("name")
        if not (isinstance(pid, str) and pid.strip()):
            pid = body.get("id")
        if isinstance(pid, str) and pid.strip():
            primary, keys = _project_lane_keys(op_name, body, pid, data_dir)
            if op_name in _PROJECT_RUN_OPS:
                keys = keys + _project_run_keys(body, pid, data_dir)
            return primary, keys
        return _LANE_MISC, [_LANE_MISC]
    if op_name in ("import_launch", "import_binary"):
        # an import and a SASS edit of one kernel queue instead of racing; an import with
        # no ``subject`` runs on the misc lane, because its kernel's name is known only later
        subj = body.get("subject")
        if isinstance(subj, str) and subj.strip():
            from ..import_artifact import artifact_name
            k = "artifact:" + artifact_name(subj)
            return k, [k]
        return _LANE_MISC, [_LANE_MISC]
    stated = _stated_pin_lane(op_name, body)
    if stated is not None:
        # this source's reference builds on the twin's own lane, beside the kernel's patch; it records the twin only
        # while the kernel is still the build it was made of, and the twin's lock orders two such builds
        # (serve/ref_blocks_build.py:_twin)
        return stated, [stated]
    if op_name == "tutorial_offer":
        from .tutorial_ops import lane_names
        keys = ["artifact:" + n for n in lane_names(starting=body.get("starting") is True)]
        only = body.get("only")
        if body.get("starting") is True and isinstance(only, list) and only:
            # an install of some starting kernels (the owner taking one new starting kernel) holds their lanes alone,
            # so the page opens the workspace's other kernels while it builds
            want = {f"artifact:{a}" for n in only if isinstance(n, str) for a in (n, twin_name(n))}
            keys = [k for k in keys if k in want] or keys
        return keys[0], keys
    # Reads of stored runs, history, and the run listing (``name`` there is a filter): each
    # file is replaced atomically, so they never queue behind a minutes-long capture.
    if (op_name in _STORED_KTIME_READS or op_name in ("state", "runs")
            or (op_name == "diff" and body.get("kind") != "sass")):
        return _LANE_MISC, [_LANE_MISC]
    keys: List[str] = []

    def note(raw):
        nm = phased.artifact_of_token(raw)
        if nm is None and isinstance(raw, str) and raw.strip():
            nm = _sanitize_name(raw)
        if nm:
            kk = "artifact:" + nm
            if kk not in keys:
                keys.append(kk)

    for key in ("name", "a", "b", "artifact", "candidate", "reference"):
        note(body.get(key))
    if not keys and op_name == "recompile":
        note("live")
    if not keys:
        return _LANE_MISC, [_LANE_MISC]
    if op_name in phased.PENDING_RUN_OPS and body.get("phase_a") is True and len(keys) == 1:
        rk = keys[0] + _RUN_LANE_SUFFIX
        return rk, [rk]
    if op_name == "sassrun":
        # the kernel's one run slot beside its write lane, which stays the worker's lane
        keys.append(keys[0] + _RUN_LANE_SUFFIX)
    if _is_ktime_check(op_name, body) and len(keys) == 1:
        ck = keys[0] + _CHECK_LANE_SUFFIX
        return ck, [ck]
    if op_name == "artifact_delete" and len(keys) == 1:
        # it deletes the kernel's twin too, so a twin built on its own lane (above) lands before the delete, never
        # after it as an orphan
        keys.append("artifact:" + twin_name(keys[0][len("artifact:"):]))
    return keys[0], keys


def _stated_pin_lane(op_name: str, body) -> Optional[str]:
    """The twin's lane of a build of this source's reference (ref_set {_stated: true} with a name), or None."""
    if op_name == "ref_set" and isinstance(body, dict) and body.get("_stated") is True \
            and isinstance(body.get("name"), str) and body["name"].strip():
        return "artifact:" + twin_name(_sanitize_name(body["name"]))
    return None


def _lane_keys_for_request(op_name: str, body, data_dir: Optional[str],
                           workdir: Optional[str], actor) -> Tuple[str, List[str]]:
    """The affinity lane and every lock the request needs, including its family's shared lane.

    A compare against this source's reference can build the kernel's twin, and project builds can make an
    artifact used by a loose-kernel request. Those makers must serialize on the same lane before tokens are read.
    Read-only dump, run and check lanes keep their separate concurrency and cannot mint a token.
    A build of this source's reference (ref_set {_stated: true}) keeps the twin's lane alone, so it builds
    beside the kernel's patch and the run riding it, which hold the kernel's lane.
    """
    primary, keys = _request_lane_keys(op_name, body, data_dir, workdir, actor)
    if primary == _LANE_MISC and keys == [_LANE_MISC]:
        return primary, keys             # no subject namespace or family can be added
    if _stated_pin_lane(op_name, body) is not None:
        return primary, keys
    from ..items import family
    if op_name == "sass_textedit":
        from .textedit import shared_dump_body
        if shared_dump_body(body):
            return primary, keys
    names = []
    for key in keys:
        if any(key.endswith(suffix) for suffix in _SIDE_LANE_SUFFIXES):
            continue
        name = _lane_artifact(key)
        if name:
            names.append(name)
        elif key.startswith("project:") and "::" not in key:
            pid = key.split(":", 1)[1]
            doc = _project_doc_for_lane(data_dir, pid) or {}
            from .project2_store import artifact_name
            targets = doc.get("targets")
            if isinstance(targets, list):
                names.extend(artifact_name(pid, target["id"]) for target in targets
                             if isinstance(target, dict) and isinstance(target.get("id"), str))
    keys = list(keys)
    for name in names:
        key = "artifact:" + family.root(name)
        if key not in keys:
            keys.append(key)
    return primary, keys


def _request_lane_keys(op_name: str, body, data_dir: Optional[str],
                       workdir: Optional[str], actor) -> Tuple[str, List[str]]:
    """:func:`_lane_keys_for`, except an agent's ``checkout``, which changes its own copy
    (serve/agent_copy.py) and so queues on the copy's lane."""
    if op_name in ("checkout", "reset") and workdir and isinstance(body, dict) \
            and isinstance(body.get("name"), str) and body["name"]:
        from .agent_copy import agent_id, landing
        if agent_id(actor) is not None:
            land = landing(workdir, _sanitize_name(body["name"]), actor, data_dir,
                           version_id=body.get("version_id"))[0]
            k = "artifact:" + land
            return k, [k]
    if op_name in ("checkout", "reset") and data_dir and isinstance(body, dict) \
            and isinstance(body.get("name"), str) and body["name"]:
        # a project target's reset or checkout is a project_build of it (reset_ops._reset_project),
        # so it queues on that build's lane, never beside a pane build of the same target; and on
        # the target's own lane too, so a patch activated between its patch check and its build
        # waits rather than being dropped by that build
        from . import project_owners
        name = _sanitize_name(body["name"])
        owner = project_owners.owner(data_dir, name, derived=True)
        pid = owner[0] if owner else None
        if pid:
            base = "project:" + _sanitize_name(pid)
            k = base if os.environ.get("KSCOPE_PROJECT_TARGET_LANES", "1") in ("0", "off") \
                else base + "::" + name
            return k, [k] + [x for x in _lane_keys_for(op_name, body, data_dir)[1] if x != k]
    return _lane_keys_for(op_name, body, data_dir)


def _lane_key_for(op_name: str, body: dict, data_dir: Optional[str] = None) -> str:
    return _lane_keys_for(op_name, body, data_dir)[0]


_DUMP_LANE_POLL_S = 0.05


def _acquire_first_lane(srv, lanes: List[dict], wait: float, t_queue: float,
                        areq, stop: Optional[Callable[[], bool]] = None) -> Optional[dict]:
    """Take the first of ``lanes`` whose lock this request gets within ``wait`` of
    ``t_queue``, or None.  The decision is the acquisition itself: a look at ``locked()``
    can go stale, and a wait on one lock cannot see the other free."""
    while True:
        for ln in lanes:
            if ln["lock"].acquire(blocking=False):
                return ln
        left = wait - (time.monotonic() - t_queue)
        if left <= 0 or (stop is not None and stop()):
            return None
        views = [srv._lane_view(ln) for ln in lanes]
        busy = next((v for v in reversed(views) if v["busy"]), views[0])
        srv.admit_stage(areq, _lane_wait_stage(busy), blocked_by=_lane_holder(busy))
        if lanes[0]["lock"].acquire(timeout=min(_DUMP_LANE_POLL_S, left)):
            return lanes[0]


# A blocked request re-describes its wait this often: the holder's state changes, and a
# stale description is what the client turns into a cancel link.
_LANE_WAIT_SLICE_S = 0.5
_LANE_QUEUE_POLL_S = 0.05


# A lane's waiters take it in arrival order.  A plain Lock wakes waiters in no order (four
# queued runs on one kernel ran 1, 3, 2, 4), so a waiter joins ``lane["queue"]`` and only
# the first entry tries the lock.  A take is checked again after it, under _lanes_lock: an
# earlier arrival may have joined meanwhile, and then the lock is given back.
def _lane_queue_join(srv, ln: dict, entry: list) -> None:
    with srv._lanes_lock:
        q = ln.setdefault("queue", [])
        q.append(entry)
        q.sort(key=lambda e: e[0])


def _lane_queue_first(srv, ln: dict, entry: list) -> bool:
    with srv._lanes_lock:
        q = ln.get("queue") or []
        return not q or q[0] is entry


def _lane_queue_leave(srv, ln: dict, entry: list) -> None:
    with srv._lanes_lock:
        q = ln.get("queue") or []
        if any(e is entry for e in q):
            q[:] = [e for e in q if e is not entry]
            cv = ln.get("queue_cv")
            if cv is not None:
                cv.notify_all()          # the next waiter may be first now


def _lane_queue_wait(srv, ln: dict, entry: list, timeout: float) -> None:
    """Wait until ``entry`` may be first, or ``timeout``. A leave wakes the lane's waiters, so a
    queue of short reads hands the lane on at once rather than one poll at a time (a page open's
    burst of five reads queued 50, 100 and 150 ms behind ops that took a few)."""
    with srv._lanes_lock:
        q = ln.get("queue") or []
        if q and q[0] is not entry:
            cv = ln.get("queue_cv")
            if cv is None:
                cv = ln["queue_cv"] = threading.Condition(srv._lanes_lock)
            cv.wait(timeout)


def _take_lane(srv, ln: dict, seq: int, deadline: float,
               stop: Callable[[], bool], on_wait: Callable[[], None]) -> bool:
    """Take ``ln``'s lock in arrival order (``seq``) by ``deadline``; False when the
    deadline passed or ``stop()`` said so.  ``on_wait`` names the wait once per slice."""
    if _lane_queue_first(srv, ln, None) and ln["lock"].acquire(blocking=False):
        if _lane_queue_first(srv, ln, None):
            return True
        ln["lock"].release()             # a waiter joined meanwhile: its turn
    with srv._lanes_lock:
        # A pending run reserves its place before its background thread starts. Reuse
        # that ticket so a dispatcher that arrives late cannot be passed on a free lane.
        q = ln.setdefault("queue", [])
        entry = next((e for e in q if e[0] == seq), None)
        if entry is None:
            entry = [seq]
            q.append(entry)
            q.sort(key=lambda e: e[0])
    try:
        # The head reservation gets the same immediate attempt as an empty queue,
        # including lock_wait=0. Recheck after taking the lock because an earlier
        # arrival may have joined between the queue read and the acquisition.
        if not stop() and _lane_queue_first(srv, ln, entry) \
                and ln["lock"].acquire(blocking=False):
            if _lane_queue_first(srv, ln, entry):
                return True
            ln["lock"].release()
        while True:
            left = deadline - time.monotonic()
            if left <= 0 or stop():
                return False
            on_wait()
            if not _lane_queue_first(srv, ln, entry):
                _lane_queue_wait(srv, ln, entry, min(_LANE_QUEUE_POLL_S, left))
                continue
            if not ln["lock"].acquire(timeout=min(_LANE_WAIT_SLICE_S, left)):
                continue
            if _lane_queue_first(srv, ln, entry):
                return True
            ln["lock"].release()         # an earlier arrival joined meanwhile
    finally:
        _lane_queue_leave(srv, ln, entry)


# The lane-run state machine: (state, event) -> next state; an unlisted pair changes
# nothing and the caller acts on the state it gets back.  _run_move adds the rules that
# read the run: ``finishing`` leaves on job_end/cancel only while its job is a prelude, a
# ``decide`` out of ``stopping`` goes where the job's answer says, and ``end`` waits out
# ``cancelling``.
_RUN_MOVES = {
    ("running", "stop"): "stopping",
    ("stopping", "decide"): "finishing",
    ("stopping", "escalate"): "cancelling",
    ("queued", "hold"): "admitted",
    ("admitted", "hold"): "admitted",
    ("queued", "cancel"): "cancelled",
    ("queued", "decide"): "finishing",
    ("admitted", "decide"): "finishing",
    ("admitted", "job"): "starting",
    ("starting", "send"): "running",
    ("starting", "decide"): "finishing",
    ("running", "decide"): "finishing",
    ("finishing", "job_end"): "admitted",
    ("admitted", "cancel"): "cancelled",
    ("starting", "cancel"): "cancelled",
    ("running", "cancel"): "cancelling",
    ("finishing", "cancel"): "cancelled",
    ("cancelling", "cleaned"): "cancelled",
}

_CLEANUP_STAGE = ("cleaning up after a cancel: stopping the worker and its compiles")


class _LaneRun(dict):
    """One op's hold on its lanes: the ``busy`` record of each, so status, the busy 409 and
    /api/cancel read one object.  The dict is what readers show; the attributes are the
    state machine.  Both are read and written under _lanes_lock, and the state changes
    only in _run_move."""

    def __init__(self, op: str, name, actor, lanes: List[dict],
                 job_lane: Optional[dict], state: str = "admitted"):
        super().__init__(op=op, name=name, actor=actor, t0=time.monotonic(),
                         lane=job_lane["key"] if job_lane else None)
        self.lanes = list(lanes)
        self.job_lane = job_lane
        self.state = state
        self.job: Optional[str] = None      # the op at the worker right now
        self.job_seq = 0
        self.job_token: Optional[str] = None  # the build a collect job collects
        self.job_nonce: Optional[str] = None  # the job's op nonce, which its own stop names
        self.job_stops = False              # the job looks at its stop (serve/op_stop.py)
        # the job's hard deadline (time.monotonic()), kept current by the op while it waits: the
        # backstop of a cooperative cancel that waits for a committed build's own answer
        self.job_deadline: Optional[float] = None
        self.final = True                   # False while the job is a prelude
        # what its jobs used, for its op-log record (op_runner._run_op, dispatch.py)
        self.usage: dict = {}
        self.worker: Optional[dict] = None
        # set once the job's pipe send returned: a canceller kills the worker only after,
        # so no worker is killed for a job that has not reached it
        self.send_done: Optional[threading.Event] = None
        self.job_exited: Optional[threading.Event] = None
        self.outcome: Optional[str] = None
        self.cancel: Optional[dict] = None  # the cancel that won, once one did
        self.cleaned = threading.Event()
        self.ended = threading.Event()
        self.stop_settled: Optional[threading.Event] = None
        self.sweep: Tuple[list, list] = ([], [])
        self.batches_cancelled: list = []    # its KernelBox jobs its cancel's kill cancelled
        self.batches_freed: list = []        # those KernelBox said had stopped on the GPU
        # what a job's own reply said it retired for good (keep_retired), which the run's
        # cancelled reply still says, since that reply replaces the job's
        self.retired: dict = {}
        self.working_copy = False           # a sassrun of the working copy (a build replaces it)
        self.following = False              # its follow job waits for its GPU result (run_follow.py)
        # what a cancel of it starts at once, off the lock, given the cancel's ``by``: a follow job's kill of its
        # helper and cancel of its batch (run_follow.begin)
        self.on_cancel: Optional[Callable[[Optional[str]], None]] = None
        self.helper = None                  # its follow job's helper process (run_follow._page_aside)
        # (lane, worker) KERNELSCOPE_OP_FRESH retires once its submit's batch is taken over (dispatch.py)
        self.retire_worker: Optional[tuple] = None
        # its job answered a submit that its follow job goes on with (run_follow.py), and a cancel that came while
        # that answer stood, which the dispatch applies as the follow job begins
        self.submitted = False
        self.late_cancel: Optional[dict] = None
        self.mark_as: Optional[str] = None  # the mark its op gives what it writes (kernel_marks.py)
        # a person ran it themselves (DispatchRequest.person_op), not an agent, a warm-up or a prewarm: its end
        # moves its lanes' person clock (_free_lane), by which the reap orders what it retires
        self.person = False
        self.stage: Optional[str] = None
        self.admit: Optional[dict] = None
        self.keys: List[str] = []           # every lane key the request wants
        # whose families its op holds from its admission (op_worker.enter_op); None before it
        self.family_kernels: Optional[Tuple[str, ...]] = None
        # a record whose thread is gone is a ghost nothing would ever clear
        self.owner = threading.current_thread()


def _start_or_run(t: threading.Thread) -> None:
    """Start ``t``, or run its target here when no thread can start: a claim's cleanup must
    run either way, since its ``cleaned`` is what the op and the lane wait on."""
    try:
        t.start()
    except RuntimeError:
        t.run()


def _join(t: threading.Thread, timeout: Optional[float] = None) -> None:
    if t.ident is not None:              # one run inline was never started
        t.join(timeout)


class _SpawnRefused(RuntimeError):
    """``_ensure_worker`` started no worker: the serve is closing, a cancel decided, or a person's warm parent was
    not to be had (WARM_UNAVAILABLE)."""


# What _SpawnRefused says when a person's warm parent may still fork the op's worker but did not (not ready in the
# spawn's wait, or one fork refused): a busy box, answered 429 busy; a failed or off one: worker_pool._warm_refusal.
WARM_UNAVAILABLE = "personal_warm_worker_unavailable"


def _is_live_run(rec) -> bool:
    """A ``busy`` record some live thread will end.  Call under _lanes_lock."""
    return (isinstance(rec, _LaneRun) and rec.state != "done" and rec.owner.is_alive())


# The ops that collect a phased build, a kernel's or a project target's (serve/build_watch.py ends a
# build's watch when one answers). Each names its build by its upgrade token, which a cancel hands
# the worker so it stops that build's phase B or, once phase B has ended, waits for the collect's
# save (op_runner, cancel._stops_cooperatively, phased.jobs_of).
UPGRADE_OPS = frozenset({"recompile_upgrade", "project_build_upgrade"})


def _coop_what(job: Optional[str]) -> str:
    """What a cooperative stop of ``job`` stops, in a reply's words: the build a phased recompile
    runs, or the build a collect (UPGRADE_OPS) collects. That one's phase B is a split+verify, or
    for a verbatim build, which proves nothing, already over, so the words name neither."""
    return "build" if job == "recompile" else "collected build"


def gpu_job_words(ids: list, freed: list) -> str:
    """What a cancel's reply adds about the KernelBox GPU jobs ``ids`` it cancelled. It says their
    GPU work stopped only when KernelBox answered freed for every one of them (``freed``), because
    a Modal call whose cancel was not accepted yet runs on."""
    if set(ids) <= set(freed):
        return "; its KernelBox GPU job was cancelled too, and its GPU work has stopped"
    return ("; its KernelBox GPU job was cancelled too, but KernelBox has not yet said that its "
            "GPU work stopped")


def keep_retired(run: Optional["_LaneRun"], reply) -> None:
    """Keep on ``run`` the retire fields of a job's ``(code, payload)`` reply that retired a parked
    build's upgrade, so a cancel that answers for the run says the person's parked build is gone."""
    payload = reply[1] if isinstance(reply, tuple) and len(reply) == 2 else None
    if run is not None and isinstance(payload, dict) and payload.get("upgrade_dropped"):
        run.retired = {k: payload[k] for k in phased.RETIRE_FIELDS if k in payload}


def _cancelled_payload(op_name: str, run: "_LaneRun") -> dict:
    """An op's 409 once a cancel decided about its run."""
    dec = run.cancel or {}
    killed = dec.get("mode") == "killed"
    if dec.get("by") == "shutdown":
        err = (f"{op_name} was stopped because the serve is shutting down; "
               "the operation process was terminated")
    elif dec.get("reason") == NEWER_BUILD:
        err = f"{op_name} was cancelled because a newer build replaced the code it ran"
    elif dec.get("reason") == KERNEL_DELETE:
        err = (f"{op_name} was cancelled because a delete of its kernel came before it started; "
               "nothing ran")
    elif killed and dec.get("past_commit"):
        err = (f"{op_name} had passed its commit point when the user's cancel came, so the cancel "
               "waited for its own result, but none came by the op's own deadline; the operation "
               "process was terminated and the lane is ready for the next request")
    elif killed:
        err = (f"{op_name} was cancelled by the user; the operation process "
               "was terminated and the lane is ready for the next request")
    elif getattr(run, "following", False):
        err = (f"{op_name} was cancelled by the user while it waited for its GPU result; its KernelBox "
               "GPU job was cancelled and nothing of the run was written")
    elif dec.get("mode") == "cooperative":
        err = (f"{op_name} was cancelled by the user; its {_coop_what(run.job)} "
               "stopped at a checkpoint and the warm worker was kept")
    elif dec.get("from") == "finishing" or (run.job and run.job != run.get("op") and not run.final):
        err = (f"{op_name} was cancelled by the user while it ran "
               f"{run.job or 'its verification'} first; its own job never ran")
    else:
        err = (f"{op_name} was cancelled by the user before its job reached "
               "a worker; nothing ran, and the lane is ready for the next request")
    out = {"ok": False, "stage": "cancelled", "killed": killed}
    if dec.get("by") == "shutdown":
        out["cancelled_by"] = "shutdown"        # no failure of the run's own: run_pending reads it pending
    ids = getattr(run, "batches_cancelled", None)
    if ids:
        # the run's GPU job at KernelBox, cancelled from its killed worker's journal
        freed = list(getattr(run, "batches_freed", None) or [])
        err += gpu_job_words(ids, freed)
        out["batches_cancelled"] = list(ids)
        out["batches_freed"] = freed
    retired = getattr(run, "retired", None)
    if retired:
        # last, so the words about the op itself stay together
        err += phased.RETIRED_ON_CANCEL
        out.update(retired)
    out["error"] = err
    k, problems = run.sweep
    if k:
        out["killed_ptx_groups"] = list(k)
    if problems:
        out["kill_incomplete"] = list(problems)
    return out


def _fan_out(fn, rows: list, name: str) -> None:
    """``fn(i, *row)`` for every row, each on its own thread, joined."""
    workers = [threading.Thread(target=fn, args=(i,) + tuple(row), daemon=True, name=name)
               for i, row in enumerate(rows)]
    for t in workers:
        _start_or_run(t)
    for t in workers:
        _join(t)


def _note_sweep(res: dict, sweep) -> None:
    """The PTX groups a kill swept, and those it could not (a compiler may still run)."""
    if sweep[0]:
        res["killed_ptx_groups"] = sweep[0]
    if sweep[1]:
        res["kill_incomplete"] = sweep[1]


def _free_lane(lane: dict, run: "_LaneRun", now: float) -> None:
    """``run`` lets ``lane`` go at ``now`` (monotonic); the caller holds _lanes_lock. The lane's ``last`` op
    ended then, which the idle rule counts from, and when a person ran it (``run.person``) its ``person_last``
    moves too, by which the reap orders what it retires (worker_pool._person_used), so an agent's op, a warm-up
    and a background prewarm never make a worker look recently used by a person. The one other move of either
    clock is a person's editor open (worker_pool.kick_edit_warm), which moves both."""
    lane["busy"] = None
    lane["last"] = now
    if run.person:
        lane["person_last"] = now


def _lane_holder(lane: dict) -> Optional[dict]:
    """Who holds this lane, as far as we can see.  ``busy`` is cleared before the dispatch
    tail while the lock is still held, so None does not mean free."""
    busy = lane.get("busy")
    if not busy:
        return None
    return {"lane": lane["key"], "op": busy.get("op"),
            "name": busy.get("name") or lane["key"], "actor": busy.get("actor"),
            "elapsed_ms": _ms(busy["t0"]) if busy.get("t0") else None}


def _lane_wait_stage(lane: dict) -> str:
    """The sentence for a lane-lock wait.  A locked lane with no ``busy`` record is either a
    finishing op's tail or the housekeeping sweep retiring its worker."""
    busy = lane.get("busy")
    if busy:
        if lane.get("state") in ("cancelling", "stopping"):
            return ("waiting for %s — a cancelled %s is cleaning up (its "
                    "worker and compiles are being stopped)"
                    % (lane["key"], busy.get("op") or "op"))
        return "queued behind %s on %s" % (busy.get("op") or "an op",
                                           busy.get("name") or lane["key"])
    if lane.get("retiring"):
        return "waiting for %s — its idle worker is being retired" % lane["key"]
    return ("waiting for %s — the previous op is still recording its result" % lane["key"])


def _progress_view(lane: dict) -> Optional[dict]:
    """The lane's latest progress event as the API shows it."""
    rec = lane.get("progress") if isinstance(lane, dict) else None
    if not isinstance(rec, dict):
        return None
    since = int(max(0.0, time.monotonic() - float(rec.get("at") or 0)) * 1000)
    out = {"stage": rec.get("stage"), "sub": rec.get("sub"),
           "stage_ms": since, "elapsed_ms": int(rec.get("elapsed_ms") or 0) + since,
           "phases": list(rec.get("phases") or [])}
    if rec.get("info"):
        out["info"] = rec["info"]
    return out


class LaneRunsMixin:
    """LiveServer's lanes and lane runs."""

    def lane_by_key(self, key: str) -> dict:
        with self._lanes_lock:
            if key not in self._lanes:
                self._lanes[key] = {"key": key, "lock": threading.Lock(), "busy": None,
                                    "last": time.monotonic(), "worker": None}
            return self._lanes[key]

    def lane_get(self, key: str) -> Optional[dict]:
        return self._lanes.get(key)

    def lanes_here(self) -> List[dict]:
        return list(self._lanes.values())

    def lane_workdir(self, lane: dict) -> Optional[str]:
        return self.workdir

    def lane_for(self, op_name: str, body: dict) -> dict:
        return self.lane_by_key(_lane_key_for(op_name, body, self.data_dir))

    def peek_lane(self, name: str) -> Optional[dict]:
        with self._lanes_lock:
            return self.lane_get("artifact:" + name)

    def _hook(self, point: str, **ctx) -> None:
        """Run a test's code at a named point (docs/CONCURRENCY.md "Test hooks").  Never
        called with _lanes_lock held."""
        hooks = getattr(self, "_hooks", None)
        fn = hooks.get(point) if hooks else None
        if fn is not None:
            fn(**ctx)

    def _run_register(self, lanes: List[dict], op: str, name, actor,
                      job_lane: dict, admit: Optional[dict] = None, state: str = "admitted",
                      stage: Optional[str] = None, cancel: Optional[dict] = None,
                      keys: Optional[List[str]] = None) -> "_LaneRun":
        """Make ``lanes`` (whose locks the caller holds) busy with a new run of ``op``."""
        run = _LaneRun(op, name, actor, lanes, job_lane, state=state)
        run.admit, run.stage, run.cancel = admit, stage, cancel
        run.keys = list(keys or [ln["key"] for ln in lanes])
        with self._lanes_lock:
            if getattr(self, "_closing", False) and state in ("queued", "admitted"):
                # read under the lock the shutdown sets it under: stops before it runs
                run.state = "cancelled"
                run.cancel = {"mode": "cancelled", "from": "closing",
                              "by": "shutdown", "at": time.time()}
                run.cleaned.set()
            elif isinstance(admit, dict) and (admit.get("cancelled_by_id")
                                              or admit.get("cancelled_by")) \
                    and state in ("queued", "admitted"):
                # A cancel marks the record, then scans the runs under this lock: either it
                # finds this run or this read sees the mark.
                run.state = "cancelled"
                run.cancel = {"mode": "cancelled",
                              "from": "cancel_id" if admit.get("cancelled_by_id") else "blocking",
                              "by": admit.get("cancelled_by") or admit.get("actor"),
                              "at": time.time()}
                run.cleaned.set()
                admit["refused_by_mark"] = True
            if isinstance(admit, dict):
                admit["registered"] = True
            for ln in lanes:
                ln["busy"] = run
            reg = getattr(self, "_runs", None)
            if reg is not None:
                reg[id(run)] = run
        return run

    def _run_attach(self, run: "_LaneRun", lane: dict) -> None:
        """Hold one more lane (its lock is the caller's) for a deferred-proof collect."""
        with self._lanes_lock:
            if not any(ln is lane for ln in run.lanes):
                run.lanes.append(lane)
            lane["busy"] = run

    def _run_detach(self, run: "_LaneRun", lane: dict) -> None:
        with self._lanes_lock:
            if lane.get("busy") is run:
                _free_lane(lane, run, time.monotonic())
            run.lanes = [ln for ln in run.lanes if ln is not lane]

    def _run_state(self, run: "_LaneRun") -> str:
        with self._lanes_lock:
            return run.state

    def _run_cancelled_payload(self, op_name: str, run: "_LaneRun") -> dict:
        with self._lanes_lock:
            return _cancelled_payload(op_name, run)

    def _run_set_stage(self, run: Optional["_LaneRun"], stage: Optional[str]) -> None:
        if run is not None:
            with self._lanes_lock:
                run.stage = stage

    def _claim_run_worker_locked(self, run: "_LaneRun") -> Optional[dict]:
        """Take the current job's worker off its lane for the caller to discard; None when
        another claimant (the shutdown) already took it.  Caller holds _lanes_lock."""
        w, run.worker = run.worker, None
        ln = run.job_lane
        if w is None or ln is None or ln.get("worker") is not w:
            return None
        ln["worker"] = None
        return w

    def _run_move(self, run: "_LaneRun", event: str, **kw) -> Tuple[str, Optional[dict]]:
        """The lane-run transition.  Caller holds _lanes_lock; nothing here blocks.
        -> ``(state after, worker claimed for the caller to discard)``.  A cancel and the
        op's own completion race to one decision through this function."""
        st = run.state
        if event == "end":
            if st == "cancelling":
                return st, None                 # the caller waits for `cleaned`
            if st in ("running", "stopping"):
                # a job nobody decided: its worker may still run it, so it goes first
                run.state = "finishing"
                if run.stop_settled is not None:
                    run.stop_settled.set()
                return "finishing", self._claim_run_worker_locked(run)
            run.state = "done"
            now = time.monotonic()
            for ln in run.lanes:
                if ln.get("busy") is run:
                    _free_lane(ln, run, now)
            run.cleaned.set()
            run.ended.set()
            reg = getattr(self, "_runs", None)
            if reg is not None:
                reg.pop(id(run), None)
            return "done", None
        nxt = _RUN_MOVES.get((st, event))
        if st == "finishing" and event in ("job_end", "cancel") and run.final:
            nxt = None                          # the op's own answer stands
            if event == "cancel" and run.submitted and kw.get("by") != "shutdown" and run.late_cancel is None:
                # ...but a submit's answer is not the run's: its follow job begins stopped (dispatch.py)
                run.late_cancel = {k: kw[k] for k in ("by", "reason") if k in kw}
        if nxt is None:
            return st, None
        claimed = None
        if event == "hold":
            ln = kw["lane"]
            if not any(x is ln for x in run.lanes):
                run.lanes.append(ln)
            ln["busy"] = run
        elif event == "job":
            run.job, run.final = kw["job"], bool(kw.get("final", True))
            run.job_seq += 1
            run.job_token = kw.get("token")
            run.job_nonce, run.job_stops = kw.get("nonce"), bool(kw.get("stops"))
            run.job_deadline = None
            run.job_lane, run.worker, run.outcome = kw["lane"], None, None
            run.send_done = None
            run.job_exited = threading.Event()
            run["lane"] = kw["lane"]["key"]
        elif event == "send":
            run.worker = kw["worker"]
            run.send_done = threading.Event()
        elif event == "decide" and st == "stopping":
            run.outcome = kw.get("outcome")
            if kw.get("outcome") == "result" and kw.get("stopped"):
                nxt, mode = "cancelled", "cooperative"
            elif kw.get("outcome") == "result" and not run.final:
                nxt, mode = "cancelled", "cancelled"
            else:
                nxt, mode = "finishing", "idle"
                if kw.get("claim"):
                    claimed = self._claim_run_worker_locked(run)
            run.cancel = dict(run.cancel or {}, mode=mode, pending=False)
            if nxt == "cancelled":
                run.stage = "cancelled"
                run.cleaned.set()
            else:
                run.stage = None
            if run.stop_settled is not None:
                run.stop_settled.set()
        elif event == "decide":
            run.outcome = kw.get("outcome")
            if kw.get("claim"):
                claimed = self._claim_run_worker_locked(run)
        elif event == "stop":
            run.cancel = {"mode": None, "pending": True, "coop": True,
                          "from": st, "by": kw.get("by"), "at": time.time()}
            run.stage = ("cleaning up after a cancel: asking the %s to stop" % _coop_what(run.job))
            run.stop_settled = threading.Event()
        elif event == "escalate":
            run.cancel = dict(run.cancel or {}, mode="killed", pending=False)
            if kw.get("past_commit"):
                run.cancel["past_commit"] = True
            claimed = self._claim_run_worker_locked(run)
            run.stage = _CLEANUP_STAGE
            if run.stop_settled is not None:
                run.stop_settled.set()
        elif event == "cancel":
            run.cancel = {"mode": "killed" if nxt == "cancelling"
                          else "cancelled", "from": st, "by": kw.get("by"), "at": time.time()}
            if kw.get("reason"):
                run.cancel["reason"] = kw["reason"]
            if nxt == "cancelling":
                claimed = self._claim_run_worker_locked(run)
                run.stage = _CLEANUP_STAGE
            else:
                run.stage = "cancelled"
                run.cleaned.set()
            if kw.get("by") != "shutdown" and isinstance(run.admit, dict) \
                    and isinstance(run.admit.get("follow"), dict):
                # a cancel not the shutdown's decides a run in its follow job, at any stage of it: no release's
                # restart hands it over (run_pending._resume_of), though its follow job has not ended when the
                # shutdown's pass reads its row (fourth review, ruling L). One key's store, made here so no pass
                # comes between: _pending_lock, which guards the row's other writes, is taken before
                # _lanes_lock and so not under it
                from .run_follow import NO_HAND_OVER
                run.admit[NO_HAND_OVER] = True
            if run.on_cancel is not None:
                # a follow job: its helper is killed now, and its batch, which waits in KernelBox's long poll, is
                # cancelled now rather than at the poll's end, unless the shutdown cancels it (its one pass hands
                # the batch over or cancels it)
                threading.Thread(target=run.on_cancel, args=(kw.get("by"),), daemon=True,
                                 name="follow-cancel").start()
        elif event == "cleaned":
            run.sweep = kw.get("sweep") or ([], [])
            run.stage = "cancelled"
            run.cleaned.set()
        elif event == "job_end":
            run.job, run.worker = None, None
        run.state = nxt
        return nxt, claimed

    def _run_step(self, run: "_LaneRun", event: str, **kw) -> Tuple[str, Optional[dict]]:
        with self._lanes_lock:
            return self._run_move(run, event, **kw)

    def _await_cleanup(self, run: "_LaneRun", admit: Optional[dict] = None) -> None:
        """Wait, naming the wait, until the winning cancel's kill and sweep are over.
        Unbounded here: the kill and sweep carry their own bounds."""
        if not run.cleaned.is_set():
            self.admit_stage(admit or run.admit, _CLEANUP_STAGE)
            run.cleaned.wait()

    def _run_end(self, run: Optional["_LaneRun"]) -> None:
        """The one place a lane's ``busy`` is cleared, and only after the run's cleanup, so
        the next op never starts beside the old worker or its compiles.  Idempotent."""
        if run is None or self._run_state(run) == "done":
            return
        self._hook("run.end", run=run)
        while True:
            st, claimed = self._run_step(run, "end")
            if st == "done":
                return
            if claimed is not None:
                self._discard_lane_worker(
                    run.job_lane, reason=f"{run.job or run.get('op')}: the "
                    "run ended with its job undecided", worker=claimed)
            elif st == "cancelling":
                self._await_cleanup(run)

    def _run_wait_capacity(self, run: "_LaneRun", wait: float, *, key: str = "s:",
                           weight: int = 1, background: bool = False,
                           demand: int = 1, person: bool = False) -> Optional[bool]:
        """Wait up to ``wait`` s for a capacity slot, as the person ``key`` with ``weight`` in fair
        turns (rsi_core.fairq), seeing a cancel within 0.25 s; the slot counts for ``demand`` CPUs at
        the fork gate (fair_forks.op_demand). True: got one; False: none freed; None: cancelled
        meanwhile (no slot held)."""
        if self._run_state(run) == "cancelled":
            return None
        return self._active_ops.acquire(
            timeout=max(0.0, wait), key=key, weight=weight, background=background,
            cancelled=lambda: self._run_state(run) == "cancelled", demand=demand, person=person)

    def _lane_view(self, lane: dict) -> dict:
        """What a waiter may say about a lane, snapshotted under _lanes_lock."""
        with self._lanes_lock:
            busy = lane.get("busy")
            view = {"key": lane["key"], "busy": dict(busy) if busy else None,
                    "retiring": lane.get("retiring")}
            if isinstance(busy, _LaneRun):
                view["state"] = busy.state
        return view

    def _live_runs_locked(self, here: bool = False) -> List["_LaneRun"]:
        """Every live run, from the register and every lane's ``busy``, once each; with ``here``
        only the bound workspace's (lanes_here).  Caller holds _lanes_lock."""
        seen: dict = {}
        for r in list(getattr(self, "_runs", {}).values()):
            seen[id(r)] = r
        for ln in self._lanes.values():
            b = ln.get("busy")
            if b is not None:
                seen[id(b)] = b
        runs = [r for r in seen.values() if _is_live_run(r)]
        return runs
