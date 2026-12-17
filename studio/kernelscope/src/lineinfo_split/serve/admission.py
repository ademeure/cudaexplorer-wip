"""Admission by memory: the personal front's ledger of the actions it lets through to people's serves
(the host_SHARED_MEMORY.md at tag archive-tier1-20261129, section 5).

An action is a request that sets a person's serve to work: an op that runs in a worker and is not a read for its
body (op_table.py: process "worker", not hermetic, not a serve read), or a build (BUILD_OPS, which also names the
MCP tools that build). Everything else, a page load, a status poll, a read, the page's own reads of a source
(READ_OPS) and the collection of a phase B (COLLECT_OPS), goes through at once and reserves nothing. A collect whose
build has no phase B running (a manual build's) compiles its proof inside the collect, and so may an op that collects
such a proof before it runs. On a person's serve such a request compiles that proof only once the front has let it
through as a build of that kernel. Otherwise its serve answers 409 build_unadmitted, having compiled none of that proof
and run nothing that needs it, and the front lets it through once more, as a new build of that kernel would be let
through now, in place of the request whose room still holds for that kernel's parked build (people.py:_admit_as_build,
Admission.enter's ``again``, Action.parks). That 409 goes on to the client instead where the front cannot send the
request again: its body was larger than the front keeps (people.PARSE_MAX_BYTES), it answered the request already
sent once more, or it came after the serve's first answer, as a pending run's result. The serve answers it first
instead when every build the op waits for is a manual build, its own record holds the first of them parked, the front
has not already let the op through as that build, and the op is no run a restart handed over
(dispatch.proof_unadmitted).

The front lets an action through when it fits: the people's memory in use, less what idle people hold, plus what
the actions already let through may still add, plus this action's own reservation, stays at or under SHARED_MARK
of the people's cap. What idle people hold counts as free because the front takes it back as soon as the box
needs it (people.py: _shed_warm and _relieve_shared_cap, which run while short() says the actions are short of
real memory), so warm memory never keeps anyone out (design section 3). The front counts there only a serve it has
lately asked and found running nothing (people.py:_idle_held), the question the relief asks before it stops
one. An action that does not fit waits at the front for up to ADMIT_WAIT_S, and is then refused with box_full
and a Retry-After. The actions that may start go one turn per person per round (rsi_core.fairq), so ten of one
person's do not go before another person's one, and one that may not start keeps its place while others that may
go past it. An agent's action (Action.agent) goes after people's own, and waits while a person's own waits for room
that the running actions' end or the idle check's answer may give, so a person who presses a button is never behind
an agent's loop. A slow build (SLOW_ABOVE, section 8's heavy action) also waits for one of
SLOW_AT_ONCE's turns.

A light action reserves LIGHT. A build reserves what its kernel's last build added to its person's cgroup, or
UNSEEN_BUILD for a kernel the front has not seen build; a run or trace that builds only a stale target reserves
LIGHT, which _sample raises as soon as such a build is seen growing (the front cannot tell a stale target from a
built one). What an action may still add is what it needs, its reservation or the most its person has grown since
it began if that is more, less the growth since it began that no later action of the same person took first
(_in_flight). So the room a person showed they need stays taken until their actions end, no growth counts for two
actions, and none from before an action began counts for it. A person's actions together count for no more than
their own memory cap less what they use now, as their cgroup cannot grow past it, so one person's many actions
never hold room that others need. A build of a person whose actions already hold all of that waits for one of them
to end, as their own wait, which keeps no room from anyone else and makes the box no busier; their light actions,
reads and page loads go on, reserving nothing past their cap, as their own cgroup bounds them. Any action of a
person who already has as many actions in flight as their serve has op slots waits the same way (Admission.slots,
_acting). A person's page loads share one reservation: one that comes while their last one still holds its room
takes that one's place (_page_again). A build keeps its reservation past its reply while
its person's serve has a phased build it has not collected (its phase B, which compiles after the reply), which
the front asks once a second (end()), and HOLD_MAX_S after admission at most. A heavy build is one whose kernel
added more than the very busy compile limit (learned before, or seen while it runs); each person may have one let
through and one waiting, and a third is refused at once.

The front learns each kernel's size by watching its builds: the person's cgroup's memory when the build was let
through, and the highest reading while it ran (sample()), from a build that answered 200, beside no other action
of the same person, on a serve that was already up, and that really compiled (the serve rewrote the kernel's
compile record, serve/compile_cost.py, which neither a memo replay nor a refusal does). Memory is counted as
person_cgroups.py counts it for the mark, with the page cache the kernel can drop left out. Nothing is kept on
disk, so after a restart every kernel is unseen until a build shows its size.
"""
from __future__ import annotations

import collections
import os
import threading
import time
from dataclasses import dataclass, field

from rsi_core import fairq

from .. import box_level
from .person_cgroups import SHARED_HIGH, SHARED_MARK

GIB = 1 << 30
# The ops and MCP tools whose request may build a kernel. Found from every caller of recompile.build,
# recompile._op_recompile and _op_recompile_locked, followed up to the op in op_table.py that runs it:
# recompile (and propose_version, its MCP tool, gpu_ops.MCP_NAMED_OPS), kernel_new, rebuild, climb,
# project_build, project_run and project_trace (an unbuilt or stale target), inline_sass_ref, ref_set (its
# "_stated" call and version "stated" build this source's reference) and tutorial_offer (tutorial.py installs each
# tutorial through recompile); and trace and crossval, which run nvcc themselves. Left out: checkout and reset, which
# rebuild only a base that cannot be put back from its frozen build; recompile_upgrade and project_build_upgrade, which
# collect a phase B whose reservation is still held (end()); and inline_sass and sass_textedit, which patch the built
# cubin (NESTED_RUN_OPS below). The two that collect are no action at all (COLLECT_OPS); the others are light actions.
BUILD_OPS = frozenset({"recompile", "propose_version", "kernel_new", "rebuild", "climb", "project_build",
                       "project_run", "project_trace", "trace", "crossval", "inline_sass_ref", "ref_set",
                       "tutorial_offer", "sweep_plan_edit"})
# A run (sassrun, and run, its MCP tool), a ref_compare and a sweep whose ref is "stated" (and a ref_compare that names
# no ref, which compares against this source's reference when nothing is pinned), and an inline_sass or
# sass_textedit whose run's ref is "stated": each builds this source's reference with nvcc when it is not built yet
# (ref_blocks_build.ensure_stated_twin), so it is a build (builds()), counted even when the twin is built, as
# ref_set's "stated" is. It reserves LIGHT, as a run of a stale target does. They stay out of BUILD_OPS, which also
# judges a body the front does not read (people_http._costliest): that is the plain run such a large body almost
# always is, so a large run never reserves a build's room. A large body that asks for "stated" goes uncounted, at
# most one twin compile per build of its kernel.
STATED_REF_OPS = frozenset({"sassrun", "run", "ref_compare", "sweep"})
NESTED_RUN_OPS = frozenset({"inline_sass", "sass_textedit"})
# The ops that compile their kernel unless the build is a memo's replay, the only ones whose growth teaches its
# size, and the only ones that can be heavy builds.
TEACHING_OPS = frozenset({"recompile", "propose_version", "kernel_new", "rebuild", "project_build",
                          # a save of an in-file block compiles; a plan-file save rewrites no compile record, so
                          # it teaches nothing, and it reserves and waits as the kernel's builds do
                          "sweep_plan_edit"})
# The builds that compile only a target that is stale, and otherwise run or trace one already built: they reserve
# LIGHT, and their reservation rises with what their person's cgroup is seen to grow by, so a run of a heavy kernel
# already built does not hold a heavy build's room while it waits for the GPU.
STALE_ONLY_OPS = frozenset({"project_run", "project_trace", "trace", "crossval"})
# The ops that collect work already let through rather than start new work: a phased build's phase B, whose
# reservation is still held while it runs (end()) and whose worker holds its memory until it is collected, so
# holding its collection back would keep that memory taken. Never actions as they come. A collect that would compile
# its build's proof itself, as a manual build's does, is let through again as a build of its kernel once its serve
# asks (people.py:_admit_as_build).
COLLECT_OPS = frozenset({"recompile_upgrade", "project_build_upgrade"})
# The reads the page sends by itself as a source opens (webui/ifdim.js, webui/readshare.js, webui/app_source.js):
# a preprocessor pass or an advisor's read, nothing a person waits on as work. Never actions.
READ_OPS = frozenset({"source_preprocessed", "defines_list", "compile_advisor"})
# What an action that is not a build reserves: the design's 0.3 to 0.5 GiB a compile, an edit or a run adds for
# its 1 to 3 s (section 6, "per action in flight").
LIGHT = 2 * GIB // 5
# What a build of a kernel the front has not seen build reserves (section 5).
UNSEEN_BUILD = 3 * GIB // 2
# What a serve's start reserves, its first page load included, and what a page load on a running serve reserves for
# the workers its reads fork again. Measured on the host as each person's cgroup's memory.peak, four
# people with a small kernel on sm_120a: a start, its first page load and a kernel_new peaked at 0.54 to 0.57 GiB,
# and a page load after the serve's idle workers retired grew it by 0.13 to 0.16 GiB.
START = 3 * GIB // 5
PAGE = GIB // 5
# The labels of a serve's start and a page load (PersonalFront._await_load), which hold their room for LOAD_HOLD_S
LOADS = frozenset({"start", "page"})
# What a new person's starting install added to their serve at most when each person built their own: 3.25
# GiB. The front's one bake of the starting kernels reserves it now (people.py:_bake_room); no action takes the
# "install" label any more, though the code below still knows its kind.
INSTALL = 13 << 28
# What a read that runs in a worker reserves while the people's memory is pressed or near their mark, when its serve's
# idle workers retire within seconds and the read may fork one again: no more than a whole page load's reads grew a
# serve by.
READ = PAGE
# How near the mark, as a part of the people's cap, the people's memory in use and what the actions let through may
# still add must come before such a read waits for room (Admission.close_to_mark): a burst of reads let through
# below it must grow 3/16 of the cap at once to reach the cap.
READ_NEAR = 1 / 16
# How long a start's or a page load's reservation counts after the serve is up or the page load was let through,
# with what its person grows by meanwhile: the page's own loads took 4 to 7 s in that measurement.
LOAD_HOLD_S = 20.0
# A build whose kernel last added more than this is heavy: the most data one compile may take while the box is
# very busy, which such a build would not fit.
HEAVY_ABOVE = box_level.COMPILE_LIMITS[box_level.VERY_BUSY][1]
# What a person reads when their action or start
# found no room in time.
BOX_FULL = "The machine is full of other people's work right now, so yours could not start. Try again shortly."
# What a person reads when their action waited in vain for their own other actions, which held all that their
# workspace may use at once (Admission._reserved).
OWN_FULL = ("Your own earlier work, such as a build still running, holds all that your workspace may use at once, so "
            "this could not start. Try again once some of it is done.")
# How long an action that does not fit waits at the front. The heavy build this exists for (the CuTe sample)
# takes about 50 s to its reply, so two minutes outlasts two of them ahead of it.
ADMIT_WAIT_S = 120.0
# How long a probe let through keeps its build's room at most (Admission.enter's ``probe``), unless its build enters
# with its body sooner and takes the room over: the builds that come after it, or waited beside it, wait meanwhile
# rather than all upload their bodies and then wait again, and a client sending its body slowly holds the
# room no longer than this, each time for a build its hour was charged. A fair page's 8 MiB upload takes a few
# seconds, and people.py gives a body as long a grace (RECEIVE_GRACE_S).
PROBE_HOLD_S = 10.0
# what a refusal tells the person's client to wait before it asks again
RETRY_AFTER_S = 30
# how often a waiting action looks at the memory again, which falls without any action ending (an idle serve
# stopped, a warm worker given up)
RECHECK_S = 1.0
# the refusal of a queued action whose request's client left while it waited (Admission.wait's gone), never sent
CLIENT_GONE = "client_gone"
# the longest a heavy build's reservation lasts, whatever its serve says: the heavy build's three compiles take
# about 150 s on a loaded box, and a serve that never says it is done must not hold the room for good
HOLD_MAX_S = 300.0
# How long an action may wait at the front before a press that can take a pending answer (one that sends wait_s,
# serve/run_pending.py WAIT_OPS) gets one, with its place and an estimated wait (design section 8).
ACK_S = 0.3
# A slow build, section 8's heavy action: a build whose kernel last added more than SLOW_ABOVE, or whose last
# compile took over box_level.HEAVY_COMPILE_S (compile_cost.py). At most SLOW_AT_ONCE of them run at once, by the
# box's level, and one starts only while FREE_THREADS of the box's threads stay free for light actions.
SLOW_ABOVE = GIB
SLOW_AT_ONCE = {box_level.QUIET: 2, box_level.BUSY: 1, box_level.VERY_BUSY: 0}
FREE_THREADS = 4
# the threads a build takes at once, pipeline.COMPILE_WAVE_JOBS (its compiles run side by side), and a light action
BUILD_THREADS = 3
# An action that has waited this long for room has room kept for it: another starts only if this one would still fit
# after it, so a large build is not passed for ever by a stream of small actions (fairq's aging, AGE_S, covers only
# actions that may start). Only while it would fit once the running actions give back what they hold: room that
# cannot come that way is never kept, so an action that never fits blocks nobody.
ROOM_AFTER_S = 20.0
# The longest an agent's action waits behind a person's own one for the room the idle check may give (_idle_may_give):
# the check's answers last 30 s (people.py IDLE_CHECK_S), so with many idle serves it may never have nothing left to
# ask, and a person's action it cannot help would otherwise hold every agent until its own wait ends.
IDLE_HOLD_S = 30.0
# The estimated wait counts the lengths of the actions that ended in the last LENGTHS_S; with none, an action is
# taken to last LENGTH_S, the design's light action of 1 to 3 s.
LENGTHS_S = 60.0
LENGTH_S = 2.0



def _arguments(arguments):
    return arguments if isinstance(arguments, dict) else {}


def builds(name, arguments) -> bool:
    """Whether a request for the op or MCP tool ``name`` with these JSON ``arguments`` may build a kernel."""
    arguments = _arguments(arguments)
    if not isinstance(name, str) or arguments.get("dry_run") is True:
        return False
    if name == "ref_compare" and arguments.get("ref") is None:
        # with no ref it compares against the pin, or this source's reference when nothing is pinned
        return True
    if name in STATED_REF_OPS:
        # a dry run "submit" builds nothing; a query with "stated" counts, which errs on the safe side
        return arguments.get("ref") == "stated" and arguments.get("dry_run") != "submit"
    if name in NESTED_RUN_OPS:
        # a SASS patch or edit builds nothing itself, but its run against this source's reference builds that
        # reference when it is not built, as a run naming it does
        run = arguments.get("run")
        return isinstance(run, dict) and run.get("ref") == "stated"
    if name not in BUILD_OPS:
        return False
    if name == "climb":
        return arguments.get("action") in ("init", "try", "load")    # the others read its journal
    if name == "ref_set":
        # the page's "_stated" call and version "stated" both build this source's reference when it is not built
        return arguments.get("_stated") is True or arguments.get("version") == "stated"
    if name == "sweep_plan_edit":
        # a save may rebuild the kernel (its #plan block) and the front cannot tell which: every save counts
        return arguments.get("save") is True
    return True


def acts(name, arguments) -> bool:
    """Whether a request for the op or MCP tool ``name`` with these ``arguments`` is an action: a build, or an op
    that runs in a worker, does more than read for this body (op_table.py) and is no read the page sends by itself
    (READ_OPS) nor a collection (COLLECT_OPS)."""
    if builds(name, arguments):
        return True
    if not isinstance(name, str) or name in COLLECT_OPS or name in READ_OPS:
        return False
    from .gpu_ops import MCP_NAMED_OPS
    from .op_table import _OPERATIONS
    op = _OPERATIONS.get(MCP_NAMED_OPS.get(name, name))
    if op is None or op.process != "worker":
        return False
    arguments = _arguments(arguments)
    if op.serve_read is not None and op.serve_read(arguments):
        return False
    return not (op.hermetic(arguments) if callable(op.hermetic) else op.hermetic)


def forks_worker(name, arguments) -> bool:
    """Whether a request for the op or MCP tool ``name`` with these ``arguments`` runs in one of its serve's workers,
    which it may fork again once the serve retired its idle ones: a read or a hermetic op too, and a named op given a
    name (op_table._in_serve_process), not a phase B's collection."""
    if not isinstance(name, str) or name in COLLECT_OPS:
        return False
    from .gpu_ops import MCP_NAMED_OPS
    from .op_table import _OPERATIONS, _in_serve_process
    name = MCP_NAMED_OPS.get(name, name)
    return name in _OPERATIONS and not _in_serve_process(name, arguments if isinstance(arguments, dict) else {})


def may_act(name) -> bool:
    """Whether some request for the op or MCP tool ``name`` is an action (acts), whatever its arguments: how the
    front judges one whose body it did not read (people.py: PARSE_MAX_BYTES). A serve read's predicate and a
    hermetic one may say no for some body, so only an op that is hermetic for every body never acts."""
    if name in BUILD_OPS:
        return True
    if not isinstance(name, str) or name in COLLECT_OPS or name in READ_OPS:
        return False
    from .gpu_ops import MCP_NAMED_OPS
    from .op_table import _OPERATIONS
    op = _OPERATIONS.get(MCP_NAMED_OPS.get(name, name))
    return op is not None and op.process == "worker" and (callable(op.hermetic) or not op.hermetic)


def may_fork_worker(name) -> bool:
    """Whether some request for the op or MCP tool ``name`` runs in one of its serve's workers (forks_worker),
    whatever its arguments: how the front judges one whose body it did not read. A worker op's serve read may say
    no for some body, and a named op runs in a worker when given a name (op_table._in_serve_process)."""
    if not isinstance(name, str) or name in COLLECT_OPS:
        return False
    from .gpu_ops import MCP_NAMED_OPS
    from .op_table import _NAMED_IN_LANE_OPS, _OPERATIONS, _SERVE_PROCESS_OPS
    name = MCP_NAMED_OPS.get(name, name)
    return name in _OPERATIONS and (name not in _SERVE_PROCESS_OPS or name in _NAMED_IN_LANE_OPS)


def subject(kernel, arguments):
    """The kernel a build's size is learned under: the one the request names, else a project target's
    (names.artifact_name, the name project_build builds it under), else the one kernel a rebuild's items name,
    else None (a project build that leaves its serve to pick the target, a rebuild of several kernels)."""
    arguments = _arguments(arguments)
    if kernel is None and isinstance(arguments.get("id"), str) and isinstance(arguments.get("target"), str):
        from ..names import artifact_name
        return artifact_name(arguments["id"], arguments["target"])
    items = arguments.get("items")
    if kernel is None and isinstance(items, list) and len(items) == 1 and isinstance(items[0], dict):
        name = items[0].get("name")
        if isinstance(name, str) and name:
            return name.removesuffix(".json")
    return kernel


# An action let through after waiting longer than this waited for room or its turn, as the tally counts it.
WAITED_S = 0.5


# The kinds of action the tally files waits and refusals under (Action.tally_kind): a person's own by what it is, and
# every agent's action as "agent", since an agent's waits behind people's own by design.
KINDS = ("start", "page", "install", "read", "build", "action", "agent")


def _quantile(counts, q):
    """The ``q`` quantile of a Counter of values and how often each came: the smallest value with at least that part
    of them at or under it, or None when it holds none."""
    total, seen = sum(counts.values()), 0
    for value in sorted(counts):
        seen += counts[value]
        if seen >= q * total:
            return value
    return None


class Tally:
    """The front's counts and times since it started, for its owner (the file people.py _write_tally keeps): by kind
    of action (KINDS), how many were let through, how many of them waited longer than WAITED_S for room or their turn
    and how long each waited (to two significant figures), and how many were refused box_full; how many requests the
    people's request rate and hourly budget refused, by code (people.REQUEST_REFUSAL_CODES); how many waiting pages a
    browser was shown; and the people's memory in use as a part of their mark, sampled once a minute (to 0.01), with
    the highest any round of admission read. All of a period counts, in Counters bounded by the rounding. Counts and
    times only: it never holds a person's name, id or data. Its own lock, as the front's request threads, its loop and
    the turn all add to it."""

    def __init__(self):
        self.mu = threading.Lock()
        self.since = time.time()
        self.lets, self.waited, self.refused = collections.Counter(), collections.Counter(), collections.Counter()
        self.requests_refused = collections.Counter()
        self.shown = 0
        self.waits = collections.defaultdict(collections.Counter)
        self.marks = collections.Counter()
        self.peak = None

    def wait(self, kind, seconds):
        """One action let through after waiting ``seconds`` for room or a turn, with any time it waited for its
        person's own other actions ("own") left out, as that says nothing of how full the box is; None for a wait that
        was for those alone, counted as let through with no time."""
        with self.mu:
            self.lets[kind] += 1
            if seconds is None:
                return
            self.waits[kind][float(f"{seconds:.2g}")] += 1
            if seconds > WAITED_S:
                self.waited[kind] += 1

    def refuse(self, kind):
        with self.mu:
            self.refused[kind] += 1

    def refuse_request(self, code):
        """One request refused by its person's request rate or hourly budget, counted apart from box_full's."""
        with self.mu:
            self.requests_refused[code] += 1

    def show(self):
        with self.mu:
            self.shown += 1

    def mark(self, part, sample):
        """One reading of the people's memory as a part of their mark: a minute's ``sample``, or any round's."""
        part = round(part, 2)
        with self.mu:
            if sample:
                self.marks[part] += 1
            self.peak = part if self.peak is None else max(self.peak, part)

    def report(self):
        """The tally as JSON-ready counts by kind, the waits' p50 and p95 in seconds by kind, and the people's memory
        as a part of their mark: the p50 of the minute samples and the highest reading."""
        with self.mu:
            return {"since": round(self.since), "until": round(time.time()), "lets": dict(self.lets),
                    "waited": dict(self.waited), "refused": dict(self.refused), "shown": self.shown,
                    "requests_refused": dict(self.requests_refused),
                    "wait_p50_s": {kind: _quantile(waits, 0.5) for kind, waits in self.waits.items()},
                    "wait_p95_s": {kind: _quantile(waits, 0.95) for kind, waits in self.waits.items()},
                    "mark_p50": _quantile(self.marks, 0.5), "mark_max": self.peak}


class Refused(Exception):
    """An action that the front does not let through, with its code and the sentence the person reads."""

    def __init__(self, code, sentence):
        super().__init__(sentence)
        self.code = code


@dataclass(eq=False)
class Action:
    person: str
    kernel: str | None
    cgroup: str | None          # the person's cgroup's name (person_cgroups.py)
    reserve: int                # what it may add to the person's cgroup
    heavy: bool = False         # a build whose kernel adds more than HEAVY_ABOVE, as learned or seen
    teaches: bool = False       # its op compiles every time it is no replay (TEACHING_OPS): it may teach and be heavy
    slow: bool = False          # a slow build (SLOW_ABOVE), which takes one of SLOW_AT_ONCE's turns
    builds: bool = False        # it builds its kernel (BUILD_OPS but STALE_ONLY_OPS): it waits as its own (_blocker)
    # how long it waited for its person's own actions ("own"), which says nothing of how full the box is, and how
    # long for anything else, all the tally counts (Tally.wait), each as its turns found (found_at, monotonic)
    own_s: float = 0.0
    else_s: float = 0.0
    found_at: float = 0.0
    slot: bool = False          # it takes one of its serve's op slots until its reply begins (_acting)
    answered: bool = False      # its serve's reply has begun (answered()), so it holds no op slot any more
    cold: bool = False          # the person's serve started for this request, so its growth is no build's
    enqueued: float = 0.0       # when it came to the front (monotonic)
    granted: bool = False       # it has been let through
    threads: int = 1            # the box's threads it takes while it runs (BUILD_THREADS for a build)
    pending: bool = False       # its serve answered it pending: its run goes on after its reply
    blocker: str | None = None  # why it waits, as the last turn found (Admission._blocker)
    admitted: float = field(default_factory=time.monotonic)
    # when its start was read (monotonic): when it was let through, or, for one that took its build's place, when that
    # build was (_start). A person's growth goes to their actions latest first in this order (_in_flight).
    began: float = field(default_factory=time.monotonic)
    start: int | None = None    # the person's memory when it was let through
    peak: int | None = None     # the highest reading of it since
    overlap: bool = False       # another action of the same person was in flight at some point beside it
    replied: bool = False       # its request has ended; a build is held until end()
    holds_until: float = 0.0    # a start's or page load's reservation counts until then (loaded(), monotonic)
    label: str | None = None    # the op or MCP tool, or "start" or "page", for its page
    brief: bool = False         # a read or a page load: small and soon over, so it passes room kept for an older one
    hold_max_s: float | None = None     # how long its room counts at most, when not HOLD_MAX_S (an install's)
    kind: str = "action"        # what it is, for the tally (tally_kind): start, page, install, read, build or action
    # An agent's (an MCP call, a token agent's request, or one the person's page sent for their pairing agent,
    # principal.AGENT_HEADER): it waits while a person's own action waits for room (or for a slow turn, when it is a slow
    # build too), and a person's own that may start goes first, so a person who presses a button is never behind an
    # agent's loop; room kept for it (ROOM_AFTER_S) holds back only other agents' actions, and it still counts in how
    # busy the box is and how short of memory, as its work holds real memory. Its serve gives it only the
    # shared op slots (_at_slots).
    agent: bool = False
    refusal: "Refused | None" = None    # set when the front ends its wait (Admission.end_waits), never raised itself
    probe: bool = False         # it only waits for its turn and room, and reserves nothing when let through (enter)
    asked: float | None = None  # when its request first waited, its probe's enqueued, for the tally (enter's probe_of)
    # it goes first in the round of its entry, and only then, as it takes over room that is its own: its probe's
    # (enter's probe_of) or its own build's (enter's again)
    kept: bool = False
    # the person's action that holds the room of the build whose proof this entered to compile (enter's again,
    # _build_of): it keeps its room until this is let through and takes its place (_start), and meanwhile this needs
    # only what it adds beyond that room (_wanted)
    takes_over: "Action | None" = None
    # the kernel whose parked build's room it holds, by which the collect of that build's proof finds it (_build_of):
    # the kernel its serve's reply said it left parked (release()'s parks), or, for one entered again for a kernel's
    # proof, that kernel from its entry and the one whose place it took, which no later reply clears. So such an
    # action keeps it after its own collect landed the proof or found the build gone, while its room lingers, and in
    # one race the collect of the kernel's newer build takes over this action's room rather than that build's
    # (_build_of)
    parks: str | None = None

    @property
    def rank(self):
        """The class of action a round of admission judges first: 0 for a person's own, 1 for an agent's, 2 for a
        starting install."""
        return 2 if self.background else 1 if self.agent else 0

    @property
    def tally_kind(self):
        """What the tally files its wait or refusal under: its kind, or "agent" for an agent's action, read when
        counted, as a promoted start counts as a person's (promote); None when no person waits for it."""
        return self.kind and ("agent" if self.agent else self.kind)

    @property
    def turn(self):
        """Whose fair turn it takes (rsi_core.fairq): its person's, or for an agent's action its own beside its
        person's, so an agent's busy loop never uses up its person's turns."""
        return self.person + "/agent" if self.agent else self.person

    @property
    def background(self):
        """A starting install: it waits behind every other action, keeps no room from them, and is no part of how
        busy the box is, as nobody waits on it."""
        return self.label == "install"


@dataclass
class _InFlight:
    """One person's actions in flight that take op slots (Admission._acting)."""
    slots: int = 0              # the op slots they hold: one per kernel they are on, and one per action on none
    agents: int = 0             # of those slots, the ones their agents' actions hold
    actions: int = 0            # all those actions, each one waiting at its serve for its kernel's lane too
    agent_actions: int = 0      # of those actions, their agents'
    kernels: set = field(default_factory=set)  # the kernels they are on


class Admission:
    """The actions let through and not yet ended (``running``), and those that wait (``waiting``, in the order they
    came). ``idle_held()`` is what each idle person holds now, by person, which the front takes back when the box
    needs it, and ``level()`` the box's busy level (box_level.py)."""

    def __init__(self, cgroups, wait_s=ADMIT_WAIT_S, stop=None, idle_held=dict, level=lambda: None,
                 threads=None, idle_check=False, slots=None):
        self.cgroups, self.wait_s, self.stop, self.idle_held, self.level = cgroups, wait_s, stop, idle_held, level
        # when the front's idle check (``idle_check``: people.py _check_idle) last had nothing left to ask
        # (idle_answered); with none, idle memory is only ever what idle_held() already counts
        self._idle_answered_at = float("-inf") if idle_check else float("inf")
        self._idle_asking = False   # the check has a serve's answer to get (idle_asking), until it answers
        self.threads = threads or len(os.sched_getaffinity(0))
        # how many of one person's actions may be in flight at once (_acting): their serve's op slots as (shared,
        # reserved), as its capacity gate has them (worker_pool._gate_sizes, rsi_core.fairq.FairGate), or None for no
        # such cap
        self.slots = slots
        self.running, self.waiting = [], []
        self.grew = {}              # (person, kernel) -> bytes that kernel's builds added, as learned
        self._turn = threading.Condition()
        self._turns = fairq.FairState()                     # whose turn it is among people (section 8)
        self._lengths = collections.deque(maxlen=256)       # (when it ended, how long it ran), monotonic s
        self._counted = 0                       # what the actions may still add, as _grant last counted it
        self._left = None                       # each person's room left under their cap, as _grant last counted it
        self._probing = 0                       # what the probes let through keep, as _grant last counted it
        self._probed = {}                       # {a probe let through: when}, until its build enters (_probes_keep)
        self.tally = Tally()
        self._granted_at = float("-inf")
        self.draining = False       # a release drains the front: no queued action waits on (set_draining)

    def admit(self, person, kernel, cgroup, warm=True, op=None, compile_s=None):
        """Let an action through -> its Action, to hand to release(), or None when the cgroups are off: enter() it,
        wait() up to ``wait_s`` for its turn, and give_up() after that."""
        action = self.enter(person, kernel, cgroup, warm=warm, op=op, compile_s=compile_s)
        if action is not None and not self.wait(action, action.enqueued + self.wait_s):
            self.give_up(action)
        return action

    def enter(self, person, kernel, cgroup, warm=True, op=None, compile_s=None, reserve=None, label=None,
              brief=False, hold_max_s=None, tally=True, slot=False, agent=False, unread=False, probe=False,
              probe_of=None, again=False):
        """Bring an action to the front -> its Action, let through at once when its turn comes now (``granted``),
        else waiting for wait(); None when the cgroups are off. Refused at once when it is a heavy build that must
        wait while its person has another waiting. ``warm``: the person's serve was up before this request came;
        ``op``: the op or MCP tool, which says whether the action builds ``kernel`` (BUILD_OPS), None for a light
        action; ``compile_s``: the longest compile of the kernel's last build (compile_cost.py), None for none;
        ``reserve``: what a start or a page load reserves (START, PAGE), in place of what the op would; ``label``:
        what it is, for its page; ``slot``: it takes one of its serve's op slots while its request is open (_acting);
        ``agent``: an agent asked for it (Action.agent), so its serve gives it only the shared op slots (_at_slots);
        ``unread``: a build whose body the front did not read (people.py: PARSE_MAX_BYTES), so of a kernel it cannot
        name, which is taken to be as large as its person's largest learned build, or unseen when that is less
       ; ``probe``: it waits for its turn
        and room as such an action would, but when they come it is let through without reserving or running anything,
        and is done: the front's check of a request whose body is still to come, which enters again once the body has
        come (people.py: PersonalFront._proxy). Its build's room is kept from other actions until then, as ``probe_of``,
        the probe of the action that enters, says, or for PROBE_HOLD_S at most, so a client sending the body slowly
        holds no room for long. An action that enters within its probe's hold takes the room over
        and goes before the others waiting in the round of its entry, as that room is its own; one that cannot start
        then, such as a slow build with no slow turn free, waits in its fair place as any other does, or a person whose
        probes were let through at once could take every later turn. The tally counts such a build once,
        with its wait from its probe's. A page load ("page") while its person's last one still holds its
        room is that one, let through again (_page_again). ``again``: a build of ``kernel`` that the person's serve
        asked for to compile a proof it collects (people.py:_admit_as_build). It reserves, waits and takes a slow turn
        as a new build of the kernel would now. Their action that holds the room of the kernel's parked build, which
        is the build whose proof it is (_build_of), keeps that room until this one is let through, and this one then
        takes its place in one step (_start). This one counts as holding the room of that kernel's proof from its
        entry, whatever its own reply says (Action.parks), so the next collect of the same proof finds it in turn, and
        after its reply so may the collect of a newer build of the kernel that was let through before this one
        (_build_of's race). Until it is let through, this one needs only what its reservation adds beyond what
        that build's room counts for (_wanted). It waits for its person's cap as a new build would only when it adds
        anything, and never behind that build's heaviness, and it takes that build's slow turn and threads when the
        build held them (_blocker). It goes first in the round of its entry, as that room is its own, and if it cannot
        start then, it waits in its fair place as any other does. A wait that ends with no grant leaves that build's
        room as it was, to end as it would have (end(), HOLD_MAX_S)."""
        if self.cgroups is None or self.cgroups.root is None:
            return None
        if label == "page":
            with self._turn:
                again_page = self._page_again(person, cgroup, tally)
            if again_page is not None:
                return again_page
        if unread:
            with self._turn:
                known = max((size for (who, _kernel), size in self.grew.items() if who == person), default=None)
            # It is held through its phase B and made heavy by what it grows, as a build that teaches is, but it names
            # no kernel, so release() learns no size from it.
            kernel, teaches, builds_kernel = None, True, True
        else:
            teaches = op in TEACHING_OPS
            known = self.grew.get((person, kernel)) if teaches else None
            builds_kernel = op in BUILD_OPS and op not in STALE_ONLY_OPS
        if reserve is None:
            reserve = LIGHT if not builds_kernel else UNSEEN_BUILD if known is None \
                else max(known, UNSEEN_BUILD if unread else LIGHT)
        slow = builds_kernel and ((known or 0) > SLOW_ABOVE or (compile_s or 0) > box_level.HEAVY_COMPILE_S)
        action = Action(person, kernel, cgroup, reserve, heavy=(known or 0) > HEAVY_ABOVE, teaches=teaches,
                        slow=slow, builds=builds_kernel, cold=not warm,
                        threads=BUILD_THREADS if builds_kernel else 1, label=label,
                        brief=brief, hold_max_s=hold_max_s, slot=slot, agent=agent, probe=probe)
        # what the tally files it under, or None when no person waits for it (a prepare's or the likely pool's
        # start): a build is any op that may build, a stale target's included (BUILD_OPS)
        action.kind = None if not tally else label if label in ("start", "page", "install") else "read" if brief \
            else "build" if op in BUILD_OPS or op in STATED_REF_OPS or op in NESTED_RUN_OPS or unread else "action"
        with self._turn:
            action.enqueued = time.monotonic()
            if probe_of is not None:
                # it takes over its probe's room, unless the hold ran out before a round of admission forgot it
                granted_at = self._probed.pop(probe_of, None)
                action.kept = granted_at is not None and action.enqueued - granted_at < PROBE_HOLD_S
                action.asked = probe_of.enqueued
            if again and kernel is not None:
                action.takes_over = self._build_of(person, kernel)
                action.kept = action.takes_over is not None
                action.parks = kernel               # it holds the room of that kernel's proof from now (Action.parks)
            self.waiting.append(action)
            self._grant()
            action.kept = False                     # past its entry, it waits as any other
            if not action.granted and action.heavy and any(
                    other is not action and other.person == person and other.agent == agent and other.heavy
                    for other in self.waiting):
                self.waiting.remove(action)
                raise Refused("heavy_build_waiting", "You already have a heavy build waiting to start, so this one "
                                                     "cannot wait too. Try again once that one has started.")
        return action

    def _page_again(self, person, cgroup, tally):
        """Under _turn: ``person``'s page load whose room still counts, let through again now in place of a new
        one, or None when they hold none. Each page load took PAGE for LOAD_HOLD_S after it, so one person reloading
        seven times a second held about 28 GiB, the people's whole mark, and everyone else waited and was refused
        box_full; now their page loads, however many, hold one page load's room. Its room counts from now, on their
        serve's ``cgroup``, as a new page load's would, and for LOAD_HOLD_S at least, so it cannot run out before
        this page load is done beginning (loaded()); the tally counts it as a page load let through at once."""
        again = next((action for action in self.running if action.person == person and action.label == "page"
                      and self._holding(action)), None)
        if again is None:
            return None
        now = time.monotonic()
        again.admitted = again.began = now
        again.holds_until = max(again.holds_until, now + LOAD_HOLD_S)
        again.cgroup = cgroup
        again.start = again.peak = self._person_used(again)
        if tally and again.kind:
            self.tally.wait(again.tally_kind, 0.0)
        return again

    def _build_of(self, person, kernel):
        """Under _turn: ``person``'s action taken to hold the room of ``kernel``'s parked build (Action.parks) and
        whose room still holds after its reply, the newest if several do, else None. A build's room holds past its
        reply while its person's serve has any phased build to collect, as the front keeps each of a person's
        lingering builds while any of their builds is parked, and a run's answered pending while its serve still works
        on it (people.py:_end_lingering), each until end() or HOLD_MAX_S. So the collect, which compiles a manual
        build's proof as a build of the kernel (enter's ``again``, people.py:_admit_as_build), would otherwise wait
        behind its own build's room and slow turn. A build holds that room when its serve's reply said it left the
        build parked (release()'s ``parks``, people.PARKED_BUILD_HEADER): only the reply says so, as a build whose body
        was too large to read and a project build that named no target entered as a build of no kernel,
        and a build of the kernel whose reply parked nothing, a rebuild's or one the phase gate refused,
        holds room for no proof. A collect, or an op that collects first, let through again as
        the kernel's build is taken to hold that room from its entry, whatever its own reply then says, so the next
        collect of the same proof finds it after a refusal that left the build parked, as a busy side build's, a very
        busy box's or a cancel's, and after no reply at all. No request leaves more
        than one build parked, as a rebuild builds with no phase B to collect and a project build of several targets
        refuses ``phased``, so the room found is that of the build whose proof the collect compiles, and none of it is
        any other proof's, but in one race. Such a collect is still taken to hold that room once it has itself ended
        the proof it came for, while its room lingers. When it was let through after a newer build of the kernel was,
        it comes after that build in ``running`` (_start), so the collect of the newer build's proof takes its place,
        not the newer build's. Nothing counts twice, but that collect then waits behind the newer build's slow turn,
        and for a heavy kernel is refused heavy_build_waiting on every try, while that build's room holds, which its
        parked proof keeps up to HOLD_MAX_S after that build was let
        through."""
        return next((action for action in reversed(self.running) if action.person == person and action.builds
                     and action.replied and action.parks == kernel and self._holding(action)), None)

    def _replaced(self, action):
        """Under _turn: the build whose room ``action`` takes over once it is let through (Action.takes_over), while
        that room still holds, else None."""
        build = action.takes_over
        return build if build is not None and build in self.running and self._holding(build) else None

    def set_draining(self, on):
        """A release drains the front, or no longer (people.py's loop, each second): while it does, a queued
        action's wait ends at once with serve_draining, which its page sends again after the restart, because the
        restart would drop it, and it would hold the release until then."""
        with self._turn:
            if self.draining != on:
                self.draining = on
                self._turn.notify_all()

    def wait(self, action, until, drain_refuses=True, gone=None):
        """Wait for a queued action's turn until ``until`` (monotonic) -> whether it was let through. Refused when
        the front stops, and while a release drains it unless ``drain_refuses`` is False (a browser's page load,
        which shows its own waiting page). ``gone``: asked about once each RECHECK_S whether the request's client has
        left, and if it has, the action leaves the queue, refused with CLIENT_GONE, which nobody is left to read."""
        looked = time.monotonic()
        with self._turn:
            while not action.granted:
                if action.refusal is not None:
                    # its wait was ended (end_waits), and it is out of the queue. A copy is raised, so the refusal the
                    # action keeps, as a press keeps its action for minutes, never takes on the traceback of this wait
                    # and the frames and request body it holds, and the waits one refusal ends share no traceback
                    # either
                    raise Refused(action.refusal.code, str(action.refusal))
                if self.stop is not None and self.stop.is_set():
                    self._leave(action)
                    raise Refused("personal_front_stopping", "The studio is restarting, so your work could not "
                                                             "start. Try again shortly.")
                if self.draining and drain_refuses:
                    from . import drain
                    self._leave(action)
                    raise Refused("serve_draining", drain.refusal()["error"])
                now = time.monotonic()
                left = until - now
                if left <= 0:
                    return False
                if gone is not None and now - looked >= RECHECK_S:
                    looked = now
                    if gone():
                        self._leave(action)
                        self._grant()               # its place may have kept room for it (ROOM_AFTER_S)
                        raise Refused(CLIENT_GONE, "The request's client left while it waited for its turn.")
                self._turn.wait(min(left, RECHECK_S))
                if time.monotonic() - self._granted_at >= RECHECK_S:
                    self._grant()           # the memory falls without any action ending (an idle serve stopped)
            return True

    def give_up(self, action):
        """End a queued action's wait: refused, unless it was let through meanwhile."""
        with self._turn:
            if action.granted:
                return
            # counted as a round counts it, while it still waits, so its person is read between the two totals (_room)
            reads = {}
            used, expected, _taken, left = self._room(reads)
            probing = self._probes_keep(time.monotonic(), left, self._acting(), reads)
            reserve = self._reserved(action, left, reads)
            build = self._replaced(action)          # the build whose room it takes over held it back as no heavy build
            self._leave(action)
            if action.heavy and self._holds_heavy(action.person, but=build) and \
                    self._fits(reserve, used, expected + probing, self._free(action.person)):
                if not self._holds_heavy(action.person, action.agent, but=build):
                    raise Refused("heavy_build_waiting", "Your pairing agent's heavy build is still running, so this "
                                  "one could not start. Try again once it is done." if not action.agent else
                                  "Your own heavy build is still running, so your agent's could not start. Try "
                                  "again once it is done.")
                raise Refused("heavy_build_waiting", "Your other heavy build is still running, so this one could "
                                                     "not start. Try again once it is done.")
            if action.blocker == "own":
                raise Refused("own_work_full", OWN_FULL)    # the box was not full: their own work was
            if action.kind:
                self.tally.refuse(action.tally_kind)
            raise Refused("box_full", BOX_FULL)

    def end_waits(self, person, refusal):
        """End every waiting action of ``person``'s, their agent's too, with ``refusal`` (raised by wait), and let
        the round go on without them: the owner suspended them (people.py hold), and a suspended person's action
        waiting for room would otherwise hold every agent's back until its turn
        came."""
        with self._turn:
            ended = [action for action in self.waiting if action.person == person]
            for action in ended:
                action.refusal = refusal
                self._leave(action)
            if ended:                               # none waits on a front without the cgroups (enter: None)
                self._grant()

    def _leave(self, action):
        if action in self.waiting:
            self.waiting.remove(action)
            self._turn.notify_all()

    def _grant(self, reads=None):
        """Let through each waiting action that may start now, one turn per person per round among them
        (rsi_core.fairq: ten waiting actions of one person do not go before another person's one), each counted
        before the next is chosen. Those that may not start keep their place. ``reads``: the people's memory read
        so far under this hold of _turn, by cgroup (_person_used). The caller holds _turn."""
        self._granted_at = now = time.monotonic()
        reads = {} if reads is None else reads
        # read once; each action let through adds its reservation below, and takes it from its person's room left
        used, expected, taken, left = self._room(reads)
        if used is not None and self.cgroups.shared:
            self.tally.mark(used / (self.cgroups.shared * SHARED_MARK), sample=False)
        # what idle people hold, read once a round: each read is a file of each idle person's, and read for each
        # waiting person it cost 110 ms a round with 60 of each, under the turn every request waits for
        idle, free = None, {}
        acting = self._acting()
        # what the probes let through keep for their builds to come, counted against every round until each build
        # enters, so room for one build lets one probe through, not every probe that waits for it or comes after
        # it
        probing = self._probes_keep(now, left, acting, reads)
        self._counted, self._left, self._probing = expected, left, probing
        while self.waiting:
            ready, kept = [], 0
            # People's own actions are judged first, in the order they came, then agents' (Action.agent), then starting
            # installs. An agent's waits while a person's own waits for room that the running actions' end would give
            # back, or that idle people's memory would give while the idle check has yet to answer for it
            # (_idle_may_give), or for a slow turn when it is a build itself, as this pass found: a build's
            # threads are the slow turn's too. Not behind one that waits for its own person's other
            # heavy build, which it never passes, nor behind room that cannot come.
            # An install waits while anything else waits.
            installs_wait = any(not other.background for other in self.waiting)
            people_room = people_slow = False
            for action in sorted(self.waiting, key=lambda a: a.rank):
                if action.person not in free:
                    idle = self.idle_held() if idle is None else idle
                    free[action.person] = self._free(action.person, idle)
                reserve = self._reserved(action, left, reads)
                # the oldest action short of room for ROOM_AFTER_S has its room kept from those that came after it,
                # but a brief one (a read or a page load) passes it, as it needs little for a few seconds
                behind = installs_wait if action.background else \
                    action.agent and (people_room or (action.threads > 1 and people_slow))
                blocker = "behind" if behind else \
                    self._blocker(action, reserve, used, expected + probing + (0 if action.brief else kept),
                                  free[action.person], acting, reads)
                # since its last turn it waited for what that turn found: one that waits a while for its own work and
                # then long for room has that long wait counted
                if action.blocker == "own":
                    action.own_s += now - action.found_at
                elif action.blocker is not None:
                    action.else_s += now - action.found_at
                action.blocker, action.found_at = blocker, now
                if not (action.agent or action.background):
                    people_room = people_room or (action.blocker == "room" and (self._fits(
                        reserve, None if used is None else used - taken, 0, free[action.person])
                        or self._idle_may_give(action, reserve, used, expected + probing, now)))
                    people_slow = people_slow or action.blocker == "slow"
                if action.blocker is None:
                    ready.append(action)
                elif action.blocker == "room" and not kept and not action.background \
                        and now - action.enqueued >= ROOM_AFTER_S \
                        and self._fits(reserve, None if used is None else used - taken, 0, free[action.person]):
                    kept = reserve
            if not ready:
                return
            # an action entering with the room its probe kept, or its own build held (enter), goes first, as that room
            # is its own, then a person's own: so within a person too, their own requests go before their agents', as
            # their serve's gate gives a freed op slot to a waiting person op first
            # (rsi_core.fairq.FairGate)
            ready = [action for action in ready if action.kept] or [action for action in ready if not action.agent] \
                or ready
            held = {action.turn for action in self.waiting} - {action.turn for action in ready}
            turns = [fairq.Waiter(action.turn, 1, action.enqueued) for action in ready]
            chosen = ready[fairq.pick(turns, self._turns, now, also_waiting=held)]
            self.waiting.remove(chosen)
            reserve = self._count_let_through(chosen, left, acting, reads)
            if chosen.probe:
                # it would start now, and runs nothing: its build's room is kept until the build enters (enter), and
                # the tally counts the build's wait, not its own
                chosen.granted, chosen.admitted = True, now
                self._probed[chosen] = now
                probing += reserve
                self._probing = probing
            else:
                self._start(chosen, reads)
                expected += reserve                 # it has grown by nothing yet
                self._counted = expected
            self._turn.notify_all()

    def _count_let_through(self, action, left, acting, reads):
        """Under _turn, in a round: count ``action``, let through, against its person's room left under their cap
        (``left``) and their op slots (``acting``) for the rest of the round -> what its reservation counts for
        (_reserved)."""
        reserve = self._reserved(action, left, reads)
        if left is not None:
            left[action.person] -= reserve
        if action.slot:
            self._takes_slot(acting, action)
        return reserve

    def _probes_keep(self, now, left, acting, reads):
        """What the probes let through keep for their builds, which have not entered yet, of those let through in the
        last PROBE_HOLD_S; the others are forgotten. Each keeps what its action would count for, and holds its
        person's room and op slot as its action would, so a person's probes go no further past their cap or their free
        slots than their actions. The caller holds _turn."""
        for probe, granted in list(self._probed.items()):
            if now - granted >= PROBE_HOLD_S:
                del self._probed[probe]
        return sum(self._count_let_through(probe, left, acting, reads) for probe in self._probed)

    def _start(self, action, reads):
        action.granted, action.admitted = True, time.monotonic()
        if action.kind:
            # what it waited for room or a turn, from its probe's entry for a build whose body came after
            # it, with what it waited for its person's own other actions left out (Tally.wait)
            waited = action.else_s + (0.0 if action.asked is None else action.enqueued - action.asked)
            self.tally.wait(action.tally_kind, None if action.own_s and not waited else waited)
        action.start = action.peak = self._person_used(action, reads)
        action.began = action.admitted
        build = self._replaced(action)
        if build is not None:
            # It takes its own build's place in one step (enter's ``again``): the larger reservation of the two, the
            # build's slow turn, threads and heaviness when it had them, the kernel whose proof's room it holds (parks,
            # the same as its own entry's), and its start, peak and began, so what the person grew since the build
            # began counts against this one, as a phased build's phase B counts against its build, and it keeps the
            # build's place in the order their growth goes to their actions (_in_flight). It takes no pending answer
            # from the build, which would outlast the run it stood for and hold a release's drain as a
            # run, so the room of a run answered pending that this takes ends as this one's does,
            # even while that run goes on.
            # Its need then grows by _wanted at most. The actions before it in that order take what they took, and the
            # ones after it lose at most what it takes more, so what the actions may still add grows by no more than
            # _wanted counted (finding 1).
            self.running.remove(build)
            action.reserve, action.threads = max(action.reserve, build.reserve), max(action.threads, build.threads)
            action.slow, action.heavy = action.slow or build.slow, action.heavy or build.heavy
            action.start, action.peak, action.began = build.start, build.peak, build.began
            action.overlap, action.cold, action.parks = build.overlap, action.cold or build.cold, build.parks
        action.takes_over = None
        for other in self.running:
            # a start or page load beside a build leaves the build's lesson as it was before either was an action
            #: what it grows by meanwhile is small, and only makes the size learned larger
            if other.person == action.person and LOADS.isdisjoint((other.label, action.label)):
                other.overlap = action.overlap = True
        self.running.append(action)

    def _blocker(self, action, reserve, used, expected, free, acting, reads=None):
        """Why the action, which counts for ``reserve`` (_reserved), may not be let through now, or None when it may:
        "heavy" while its person holds another heavy build, "own" for a build while its person's own actions already
        hold all their memory cap allows, and for any action while they hold all their serve's op slots (``acting``,
        _acting), "room" while its memory does not fit, and "slow" for a slow build that fits but has no slow turn
        (SLOW_AT_ONCE) or would take one of the FREE_THREADS threads kept for light actions. A light action, a read or
        a page load of a person whose cap is held goes on, counting for nothing past their cap: one big build kept
        their page and their edits out for minutes, where their own cgroup bounds them anyway.
        An action that takes over its own build's room (enter's ``again``) is judged as if it stood in that build's
        place: that build's heaviness, slow turn and threads hold it back no more than the build would hold back
        itself, and it waits for its person's cap as a new build would only when it adds anything to that build's room
        (_wanted, with ``reads`` as _person_used keeps them), since only then does it need room their actions do not
        already hold."""
        build = self._replaced(action)
        if action.heavy and self._holds_heavy(action.person, but=build):
            return "heavy"
        adds = build is None or self._wanted(action, reads) > 0
        if (not reserve and (action.builds or action.heavy) and adds) or self._at_slots(action, acting):
            return "own"
        if not self._fits(reserve, used, expected, free):
            return "room"
        if action.slow:
            running = [other for other in self.running if other is not build and self._holding(other)]
            at_once = SLOW_AT_ONCE.get(self.level(), SLOW_AT_ONCE[box_level.QUIET])
            taken = sum(other.threads for other in running) + action.threads
            if sum(other.slow for other in running) >= at_once or taken > self.threads - FREE_THREADS:
                return "slow"
        return None

    def promote(self, action):
        """An agent's action that a person's own request now waits on too (their serve's start, which their requests
        share: people.py Backend.load): a person's own from now, so it waits behind no other person's."""
        with self._turn:
            if action.agent:
                action.agent = False
                self._grant()
                self._turn.notify_all()

    def _acting(self):
        """-> {person: _InFlight}, of their actions let through, taking a slot (``slot``: every request the front
        relays, a run its serve may answer pending too, but no start, page load or starting install), whose reply has
        not begun (answered()), and holding room (_holding), so one that missed its release frees its slot by
        HOLD_MAX_S (_takes_slot). An empty count when there is no cap (slots)."""
        acting = collections.defaultdict(_InFlight)
        if self.slots is not None:
            for action in self.running:             # in the order they were let through
                if action.slot and not (action.replied or action.answered) and self._holding(action):
                    self._takes_slot(acting, action)
        return acting

    @staticmethod
    def _takes_slot(acting, action):
        """Count ``action``, let through, among its person's op slots in ``acting`` (_acting). Their actions on one
        kernel hold one slot between them, the first one's: the serve takes a kernel's lane before a capacity slot
        (dispatch.py _dispatch_on_lanes), so the next waits for that lane holding no slot."""
        held = acting[action.person]
        held.actions += 1
        held.agent_actions += action.agent
        if action.kernel is not None:
            if action.kernel in held.kernels:
                return
            held.kernels.add(action.kernel)
        held.slots += 1
        held.agents += action.agent

    def _at_slots(self, action, acting):
        """Whether ``action`` must wait for one of its person's own actions in flight to answer, as their serve's
        capacity gate (rsi_core.fairq.FairGate) would hold it while it held room: they hold all its op slots, or it is
        an agent's and their agents hold all its shared ones, which leaves the one it keeps for the person at their
        page free for them. One on a kernel already in flight takes no slot (_takes_slot),
        but each still holds a front thread and a reservation while it waits for that kernel's lane, so their actions
        in flight are capped at twice their slots too, and their agents' at twice the shared ones: a build then a run
        on one kernel never waits for it, and a script sending many on one kernel does."""
        if self.slots is None or not action.slot:
            return False
        shared, reserved = self.slots
        held = acting.get(action.person) or _InFlight()
        if held.actions >= 2 * (shared + reserved) or (action.agent and held.agent_actions >= 2 * shared):
            return True
        if action.kernel in held.kernels:
            return False                            # it will wait at its serve for its kernel's lane, holding no slot
        return held.slots >= shared + reserved or (action.agent and held.agents >= shared)

    def answered(self, action):
        """The action's serve has begun its reply, so it holds none of the serve's op slots any more, though its
        request stays open while the reply is relayed: one of its person's actions that waits for a slot may go."""
        if action is None:
            return
        with self._turn:
            action.answered = True
            # only its own person's waiters can take the slot it frees: a round for everyone at every reply while
            # anyone waited on their own work cost 1.3 ms a reply with 30 people
            if self.slots is not None and any(other.person == action.person and other.blocker == "own"
                                              for other in self.waiting):
                self._grant()
                self._turn.notify_all()

    def drop(self, action):
        """Forget an action whose request failed before it reached its serve: out of the queue or the running
        actions, with nothing learned, and a probe's room kept no longer."""
        with self._turn:
            self._probed.pop(action, None)
            if action in self.waiting:
                self.waiting.remove(action)
            elif action in self.running:
                self.running.remove(action)
            self._grant()
            self._turn.notify_all()

    def queue(self):
        """-> (how many actions wait at the front, how long the oldest of them has waited in s), for the busy level.
        A slow build that waits only for a slow turn is left out, since the level sets how many slow turns there
        are: counted, a few of them would make the box very busy and so stop every slow build. So is
        an agent's action that waits only behind people's own, which count already, and an action that waits
        only for its own person's others ("own"), so that one person's pile of work does not make the box busy for
        everyone."""
        with self._turn:
            now = time.monotonic()
            counted = [action for action in self.waiting
                       if action.blocker not in ("slow", "behind", "own") and not action.background]
            return len(counted), max((now - action.enqueued for action in counted), default=0.0)

    def place(self, action):
        """-> (the waiting action's place in the queue, its estimated wait in s), or None once it is not waiting.
        Turns go one per person per round, so ahead of a person's k-th waiting action (from 0) are their own k
        before it and each other person's first k, and the k-th of those who came before it; the wait is its place
        times the median length of the last minute's actions, over the actions running now (design section 8). An
        agent's action counts every person's own waiting action ahead of it, a person's counts no agent's, and a
        starting install counts both (Action.rank), so no waiting install is ever counted ahead of a person's
        or an agent's action: a sign-up burst's installs once told a person whose action was next that eight were
        ahead of it (one-install's whole branch)."""
        with self._turn:
            if action not in self.waiting:
                return None
            # an action that waits for its own person's work takes no turn ahead of this one, as a turn goes only to an
            # action that may start, but for its person's own earlier one when this one waits so too: their builds held
            # by their cap were counted ahead of their read
            own = action.blocker == "own"
            others = [other for other in self.waiting       # in the order they came
                      if other.blocker != "own" or (own and other.person == action.person)]
            # people's own actions go first, then agents' (Action.agent), then starting installs, as _grant judges
            # them: each counts every waiting action of an earlier class ahead of it, and none of a later one
            ahead = sum(1 for other in others if other.rank < action.rank)
            by_person = collections.defaultdict(list)
            for other in others:
                if other.rank == action.rank:
                    by_person[other.person].append(other)
            k = by_person[action.person].index(action)
            place = ahead + 1 + k + sum(min(len(theirs), k) + (len(theirs) > k and theirs[k].enqueued < action.enqueued)
                                        for person, theirs in by_person.items() if person != action.person)
            now = time.monotonic()
            recent = sorted(length for at, length in self._lengths if now - at <= LENGTHS_S)
            length = recent[len(recent) // 2] if recent else LENGTH_S
            return place, round(place * length / max(1, len(self.running)), 1)

    def place_of(self, person):
        """-> the place of ``person``'s first waiting action of their own, which their page waits on, else of their
        agent's, else of their starting install, or None when none waits. A new person's install comes before their
        first request, and its place counts every action and install waiting ahead of it, so their page shows it only
        when nothing else of theirs waits."""
        with self._turn:                            # one hold, so the action cannot start between the two reads
            mine = [action for action in self.waiting if action.person == person]      # in the order they came
            first = next((action for action in mine if not action.agent and not action.background), None) \
                or next((action for action in mine if not action.background), None) or next(iter(mine), None)
            placed = None if first is None else self.place(first)
        return None if placed is None else placed[0]

    def release(self, action, status=None, compiled=False, pending=False, parks=None):
        """After the action's request ends, however it ended (``status`` is its reply's, None for none;
        ``compiled``: its serve rewrote its kernel's compile record meanwhile; ``pending``: its serve answered it
        pending, so its run goes on; ``parks``: the kernel whose build its serve's reply said it left parked, by which
        the collect of that build's proof finds it, _build_of, or None for a reply that named none, which leaves the
        kernel the action already holds a proof's room for as it was, Action.parks): learn its kernel's size, and end
        it, but a build, or an action answered pending, stays held until end() or HOLD_MAX_S."""
        if action is None:
            return
        with self._turn:
            reads = self._round_reads()
            self._sample(action, reads)
            if status == 200 and compiled and action.teaches and action.kernel is not None \
                    and not (action.overlap or action.cold) and action.start is not None:
                # one short build at most halves a size the front knows
                key = (action.person, action.kernel)
                self.grew[key] = max(action.peak - action.start, self.grew.get(key, 0) // 2)
            action.replied, action.pending = True, pending
            if parks is not None:
                action.parks = parks
            self._lengths.append((time.monotonic(), time.monotonic() - action.admitted))
            if action in self.running and not self._holding(action):    # sample() may have ended it
                self.running.remove(action)
            self._grant(reads)
            self._turn.notify_all()

    def loaded(self, action, cgroup=None, started=False):
        """A start's serve is up (``started``), or a page load was let through: its reservation counts LOAD_HOLD_S
        more, with what its person grows by meanwhile. A started serve's new ``cgroup`` becomes the action's, all of
        whose memory counts as its growth."""
        with self._turn:
            if action not in self.running:
                return
            if started and cgroup is not None:
                action.cgroup, action.start, action.peak = cgroup, 0, 0
            action.replied, action.holds_until = True, time.monotonic() + LOAD_HOLD_S
            self._grant()
            self._turn.notify_all()

    def lingering(self):
        """The actions whose request has ended but whose reservation is still held: a build until its person's
        serve has no phased build left to collect, an action its serve answered pending until it runs nothing."""
        with self._turn:
            # a start's or page load's hold ends by its time alone (holds_until, sample())
            return [action for action in self.running if action.replied and not action.holds_until]

    def end(self, action):
        """End a lingering action's reservation (lingering())."""
        with self._turn:
            if action in self.running:
                self.running.remove(action)
                self._grant()
                self._turn.notify_all()

    def forget(self, person):
        """Forget what a removed person's kernels added."""
        with self._turn:
            for key in [key for key in self.grew if key[0] == person]:
                del self.grew[key]

    def sample(self):
        """Note each running action's person's memory, for its peak, and end each reservation that no longer counts
        (_holding): a lingering one, and one whose request never released it, which stayed in running for good,
        sampled each second and walked by every count. The front's loop calls it once a second. Each
        person's memory is read once for the sample and the round after it, however many actions they run."""
        with self._turn:
            reads = self._round_reads()
            for action in list(self.running):
                if not self._holding(action):
                    self.running.remove(action)
                else:
                    self._sample(action, reads)
            self._grant(reads)

    def on(self):
        """Whether admission runs: the people's cgroups are on (enter() returns None otherwise)."""
        return self.cgroups is not None and self.cgroups.root is not None

    def note_mark(self):
        """Sample the people's memory in use as a part of their mark, for the tally. The front's loop calls it once a
        minute."""
        used = self.cgroups.used() if self.on() and self.cgroups.shared else None
        if used is not None:
            self.tally.mark(used / (self.cgroups.shared * SHARED_MARK), sample=True)

    def counts(self, action):
        """Whether ``action`` was let through and its room still counts (HOLD_MAX_S)."""
        with self._turn:
            return action in self.running and self._holding(action)

    def idle_would_help(self):
        """Whether an action (not a starting install) waits for room, as the last round judged it, that idle people's
        memory would give: it fits, counting for what its person's cap leaves and beside the room the probes keep, as
        the last round counted them (_reserved, _probing), once idle memory counts as free up to the most _fits counts
        (SHARED_HIGH less the mark). The idle check (people.py) then asks idle serves whether they run anything; when
        even all of that would not let it through, asking only takes the relief's turns. While a
        person's own action waits for room, only people's own count, so an agent's never takes those turns from them."""
        with self._turn:
            room = [action for action in self.waiting if action.blocker == "room" and not action.background]
            room = [action for action in room if not action.agent] or room
            used = self.cgroups.used() if room and self.on() else None
            expected = self._counted + self._probing
            return used is not None and any(
                self._fits(self._reserved(action, self._left), used, expected, float("inf")) for action in room)

    def idle_answered(self, at):
        """The front's idle check, as it stood at ``at`` (time.monotonic(), read before it looked), has nothing left
        to ask: every serve idle by its clocks answered within IDLE_CHECK_S, or none may be asked now (people.py
        _check_idle). Agents then no longer wait behind a person's action that came before ``at`` for room that idle
        memory might give (_idle_may_give), from the next round on (the loop's sample, or a waiting action's own
        within RECHECK_S); one that came while the check looked, which it never saw, still holds them.
        The loop says so at most once a second, so this only notes the time."""
        with self._turn:
            self._idle_answered_at = max(self._idle_answered_at, at)
            self._idle_asking = False

    def idle_asking(self):
        """The front's idle check has a serve's answer to get: one is due, as it lapses within IDLE_CHECK_LEAD_S or was
        never given, or is being asked (people.py _check_idle). Until it answers again (idle_answered), agents wait
        behind a person's action for room that idle memory might give, whenever that action came, as the credit it
        was judged with may lapse before the new answer counts."""
        with self._turn:
            self._idle_asking = True

    def _idle_may_give(self, action, reserve, used, expected, now):
        """Whether idle people's memory may yet give a person's own ``action``, which counts for ``reserve``
        (_reserved), its room: it would fit with idle memory counted as free up to the most _fits counts
        (idle_would_help's test), the idle check has not answered since the action came (idle_answered) or has an
        answer to get (idle_asking), so what it finds idle is not all counted yet, and the action came less than
        IDLE_HOLD_S before ``now``. Agents wait behind it meanwhile, or one would take the room the answer brings
       ; once the check has answered, the room is what idle_held() counts. The caller holds _turn."""
        return now - action.enqueued < IDLE_HOLD_S \
            and (self._idle_asking or self._idle_answered_at < action.enqueued) \
            and self._fits(reserve, used, expected, float("inf"))

    def close_to_mark(self):
        """Whether the people's memory in use now, with what the actions let through may still add as last counted
        (_grant, at every entry, end and sample), is within READ_NEAR of the cap below the mark: a fresh look for a
        worker read that costs two small reads, where a whole count reads every acting person's memory. False when
        the people's memory cannot be read, as admission then lets an action through (_fits)."""
        if self.cgroups is None or self.cgroups.root is None or not self.cgroups.shared:
            return False
        used = self.cgroups.used()
        return used is not None and used + self._counted > self.cgroups.shared * (SHARED_MARK - READ_NEAR)

    def short(self):
        """Whether real memory is short for the actions: the people's memory in use and what the actions let
        through may still add, with the room the probes let through keep, are over the mark (they were let through on
        what idle people hold, which must now be taken back), or that and a waiting action's reservation are, as much
        of it as its person's cap leaves (_reserved). A heavy build that waits only for its own person's other one does
        not count, nor an action that waits only for its person's own others to end ("own", as the last round judged
        it: _reserved, _at_slots). The front sheds warm idle memory while this holds.

        What the actions may still add, what the probes keep and each person's room left are as the last round counted
        them (_counted, _probing, _left), as in close_to_mark: the loop asks this up to four times a second, right after
        sample()'s round, and a fresh count reads every acting person's memory again each time. A kept probe
        takes its room from its person's (_probes_keep), so it counts here too, as the round
        counts it."""
        with self._turn:
            used = self.cgroups.used() if self.cgroups is not None and self.cgroups.root is not None else None
            if used is None or not self.cgroups.shared:
                return False
            mark, expected = self.cgroups.shared * SHARED_MARK, self._counted + self._probing
            return used + expected > mark or any(
                not (action.heavy and self._holds_heavy(action.person, but=self._replaced(action)))
                and action.blocker != "own"
                and used + expected + self._reserved(action, self._left) > mark
                for action in self.waiting if not action.background)

    def _round_reads(self):
        """A round's reads (_person_used), begun with the people's total, read before any person's (_room)."""
        return {None: self.cgroups.used()} if self.on() else {}

    def _room(self, reads=None):
        """-> (the people's memory in use or None, what the actions let through may still add, what they have grown
        by, the room each person has left under their own memory cap, _in_flight). The people's total is read before
        every person's reading the round uses and again after them, and the larger counts: a person who grows between
        the two then counts in the later total, where their own reading takes that growth off what their actions may
        still add, and one who dips counts in the earlier, where their reading counts what they may grow back. Either
        total alone could let an action past the mark. So with ``reads`` a round's
        waiting and probing people are read between the two totals as well, for their room left (_reserved): read after
        both, one who grew meanwhile counted for less while neither total held it."""
        first = reads[None] if reads is not None and None in reads else self.cgroups.used()
        expected, grown, left = self._in_flight(reads)
        if reads is not None and left is not None:
            for action in [*self.waiting, *self._probed]:
                self._person_used(action, reads)    # each person once a round, kept in reads
        last = self.cgroups.used()
        used = last if first is None else first if last is None else max(first, last)
        return used, expected, grown, left

    def _reserved(self, action, left, reads=None):
        """What ``action``'s reservation counts for: all of what it adds (_wanted), or the room its person has left
        under their own memory cap (``left``, _in_flight) when that is less, since their cgroup cannot grow past the
        cap. 0 when their actions already hold all of that room, and all of it when the people have no cap each. A
        person none of whose actions holds room has their cap less what they use now, read here once (``reads``,
        _person_used) and kept in ``left`` for the rest of the round (a build at 7.5 of 8 GiB counted
        for 1.5 GiB, not 0.5)."""
        wanted = self._wanted(action, reads)
        if left is None:
            return wanted
        if action.person not in left:
            left[action.person] = max(0, self.cgroups.person_max - (self._person_used(action, reads) or 0))
        return max(0, min(wanted, left[action.person]))

    def _wanted(self, action, reads=None):
        """What ``action``'s reservation adds to what the actions let through may still add: all of it, but for one
        that takes over its own build's room (enter's ``again``) while that room still holds, only what it needs
        beyond what that build needs (_need), since it takes that build's place once let through (_start). So while it
        waits, the build's room still counts, and it waits for no room twice."""
        build = self._replaced(action)
        if build is None:
            return action.reserve
        return max(0, action.reserve - self._need(build, self._person_used(build, reads)))

    def _free(self, person, held=None):
        """What idle people other than ``person`` hold (``held``, by person, else read now), which the front takes back
        as soon as the box needs it."""
        held = self.idle_held() if held is None else held
        return max(0, sum(size for other, size in held.items() if other != person))

    def _person_used(self, action, reads=None):
        """The action's person's memory now, or None when it cannot be read. ``reads``: what this hold of _turn has
        read so far, by cgroup, so a round reads each person's memory once (a round read it again for each of
        their actions, and the loop's sample read it again before its round)."""
        if action.cgroup is None:
            return None
        if reads is None:
            return self.cgroups.used(action.cgroup)
        if action.cgroup not in reads:
            reads[action.cgroup] = self.cgroups.used(action.cgroup)
        return reads[action.cgroup]

    def _holding(self, action):
        """Whether the action's reservation still counts: until its reply, and a build's until end(), each for
        HOLD_MAX_S at most."""
        now = time.monotonic()
        return (not action.replied or action.teaches or action.pending or now < action.holds_until) \
            and now - action.admitted < (action.hold_max_s or HOLD_MAX_S)

    def _holds_heavy(self, person, agent=None, but=None):
        """Whether ``person`` holds a heavy build let through: any (``agent`` None), as a person's and their agent's
        builds share the person's one memory cgroup, and two heavy builds there could outgrow its cap and stop the
        person's serve (a public front caps each person at 8 GiB); or only their own
        (False) or only their agent's (True), which the refusal's words tell apart. An agent's heavy build waiting
        still never refuses or holds back its person's own, which goes first. ``but``: a
        build left out, the one whose room the asking action takes over (_replaced)."""
        return any(action.person == person and (agent is None or action.agent == agent) and action.heavy
                   and action is not but and self._holding(action) for action in self.running)

    def _sample(self, action, reads):
        """Keep this reading of the action's person's memory as its peak when it is the highest yet, and make a
        build heavy once its person has grown past HEAVY_ABOVE since it began, so its room outlasts its reply."""
        now = self._person_used(action, reads)
        if now is None or action.start is None:
            return
        action.peak = max(action.peak, now)
        if action.teaches and action.peak - action.start > HEAVY_ABOVE:
            action.heavy = True

    def _expected(self):
        """What the actions let through may still add, counted now (_in_flight)."""
        return self._in_flight()[0]

    def _in_flight(self, reads=None):
        """-> (what the actions let through may still add, what they have grown by, the room each person has left
        under their own memory cap or None when the people have no cap each). Each action needs its reservation, or
        the most its person has grown since it began when that is more. A person's growth is shared out among their
        actions, the latest first: each takes, of the growth since it began, at most what it needs and what no later
        action took. What each still lacks may still come. So no growth counts for two actions, growth from before an
        action began never counts for it, and the dip between a phased build's compiles keeps room for the next one.

        A person's actions together may still add no more than their own memory cap less what they use now, as the
        kernel keeps their cgroup under that cap: what they reserve past it adds nothing, so one person's sixteen
        builds hold no more room than their cap. A person with no action counted here is not in ``left`` until
        _reserved reads what they use. Latest means latest begun (Action.began): a collect that took its build's place
        keeps that build's place in the order (_start)."""
        cap = self.cgroups.person_max
        left = None if cap is None else {}
        by_person = {}
        for action in self.running:
            if self._holding(action):
                by_person.setdefault(action.person, []).append(action)
        expected = taken_all = 0
        for person, actions in by_person.items():
            now = self._person_used(actions[0], reads)
            taken = owed = 0
            for action in sorted(actions, key=lambda action: action.began, reverse=True):
                need = self._need(action, now)
                got = 0 if now is None or action.start is None else min(need, max(0, now - action.start - taken))
                taken += got
                owed += need - got
            if left is not None:
                room = max(0, cap - (now or 0))     # all of the cap while their memory cannot be read
                owed = min(owed, room)
                left[person] = room - owed
            expected += owed
            taken_all += taken
        return expected, taken_all, left

    @staticmethod
    def _need(action, now):
        """What ``action`` needs in all, its person's memory being ``now`` (_in_flight): its reservation, or the most
        they have grown since it began when that is more, and its reservation alone while either reading is
        unknown."""
        if now is None or action.start is None:
            return action.reserve
        return max(action.reserve, action.peak - action.start)

    def _fits(self, reserve, used, expected, free):
        """Whether the people's memory in use (``used``) less what idle people other than the acting person hold
        (``free``), what the actions let through may still add (``expected``) and the action's reservation as it
        counts (``reserve``, _reserved) together stay at or under SHARED_MARK of the people's cap. True when there is
        no cap or the memory cannot be read.

        Idle memory counts as free only up to the people's memory.high above the mark (SHARED_HIGH): the relief takes
        it back one serve a second, so actions let through on more than that could outgrow it, and the kernel would
        kill a person's process at the cap. So all that is let through stays under memory.high even before
        anything is taken back, and an action that grows past its reservation is slowed there, not killed."""
        if not self.cgroups.shared or used is None:
            return True
        mark = self.cgroups.shared * SHARED_MARK
        free = min(free, self.cgroups.shared * SHARED_HIGH - mark)
        return max(0, used - free) + expected + reserve <= mark
