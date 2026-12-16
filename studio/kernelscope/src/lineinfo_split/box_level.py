"""How busy a box that serves many people is, and what one compile may take at each level.

The front of a personal-retention box (people.py:PersonalFront) decides the level once a second from the
people's memory against their shared cap, their CPU pressure and its own queue, and tells each person's serve
when it changes. A serve puts the level in each op's config, and the worker that runs the op keeps it here
(:func:`set_current`), where a compile takes its limits (:class:`CompileLimits`). A serve nobody told a level,
which is every serve that is not a person's, has none, and its compiles are limited by nothing new.

The thresholds and limits are the tables of the host_SHARED_MEMORY.md at tag archive-tier1-20261129, section 8. What a limit stops
is the compiler, never the serve.

A serve also writes each level the front tells it to a file in its work dir (:func:`write_level`), which a heavy
build waiting in a worker for a very busy box to calm down reads once a second (:func:`wait_while_very_busy`). When
memory is really short the front kills the youngest heavy compiler of the people's (people.py:_stop_heavy, design
section 5, step 3). A compile that dies of SIGKILL in a worker that lives on, unless its caller cancelled it or
its time limit stopped it, was killed by the front, so it was stopped for room (:func:`stopped_for_room`), and the
build waits and is tried once more (serve/recompile.py:build). Nothing else sends a compiler SIGKILL: each person's
cgroup has memory.oom.group set, so the kernel's out-of-memory kill takes the whole cgroup, worker and all.
"""
from __future__ import annotations

import contextvars
import functools
import os
import re
import subprocess
import threading
import time
from typing import Optional

QUIET, BUSY, VERY_BUSY = "quiet", "busy", "very busy"
LEVELS = (QUIET, BUSY, VERY_BUSY)

GIB = 1 << 30
#: Per level, the longest one compile may run, in seconds, and the most data memory it may take, in bytes. The
#: design's table says 6 GiB of memory in use for the first two levels. The limit is on data size (RLIMIT_DATA),
#: which also counts memory a compiler reserved and never touched: the heavy CuTe build the table was set against
#: peaks at 5.14 GiB in use and 5.82 GiB of data size (cicc, sm_120a, measured 2026-11-12), so 6 GiB of data size
#: would leave it 3 %. 7 GiB keeps the table's margin over that build.
COMPILE_LIMITS = {QUIET: (120.0, 7 * GIB), BUSY: (90.0, 7 * GIB), VERY_BUSY: (60.0, 2 * GIB)}
#: a compile longer than this makes its kernel a heavy one, whose optional compiles a busy box drops, and which
#: does not start on a very busy box
HEAVY_COMPILE_S = 20.0
#: How long a heavy build waits for a very busy box to calm down before it is refused. A box is very busy while a
#: heavy compile holds its memory and for FALL_AFTER_S after, and the heavy build the limits were set against
#: compiles in 32 to 47 s (CuTe 79a), so a minute lets one other heavy build finish and the level fall. It also
#: leaves the op's 300 s limit (serve/op_table.py:_TIMEOUT_EXEC) room for a quiet compile's 120 s after it.
HEAVY_QUEUE_S = 60.0
#: how a compile killed by SIGKILL reads, besides its own status: nvcc's own words for a cicc or ptxas of its
#: that was, or the bare line nvcc --threads leaves. Both begin a line, which no compiler's echo of a person's
#: source does (an #error's text is printed after "file(line): error: #error").
_KILLED = re.compile(r"^nvcc error\s*: '(?:cicc|ptxas)' died due to signal 9\b|^Killed\s*$", re.M)
#: the file in a serve's work dir that holds the level the front last told it (:func:`write_level`)
LEVEL_FILE = ".box_level"
#: a level falls only after the box has read below it for this long, so it does not flap between seconds;
#: it rises at once
FALL_AFTER_S = 10.0
#: how a compiler under its data limit says it ran out, each measured under `ulimit -d`: cudafe++, cicc, ptxas,
#: a C++ tool whose allocation threw, and gcc. A source's own text does not spell these (an `#error` line is
#: printed after "error: #error"), and a person who writes one into a message fools only their own page.
OUT_OF_MEMORY_WORDS = ("catastrophic error: out of memory", "LLVM ERROR: out of memory",
                       "ptxas fatal   : Memory allocation failure", "ptxas fatal : Memory allocation failure",
                       "instance of 'std::bad_alloc'", "virtual memory exhausted")


def decide(memory_share: Optional[float], cpu_pressure: Optional[float],
           queued: int = 0, longest_wait_s: float = 0.0) -> Optional[str]:
    """The level for one reading. ``memory_share`` is the people's memory over their shared cap,
    ``cpu_pressure`` the percent of the last 10 s in which people's work waited for a thread, as far as more
    than one person causes it (person_cgroups.PersonCgroups.cpu_pressure), ``queued`` how many requests wait at the front and
    ``longest_wait_s`` how long the oldest has waited. A reading that could not be taken is None, and with
    neither reading there is no level: a front without the people's cgroups limits nothing by it."""
    if memory_share is None and cpu_pressure is None:
        return None
    memory, cpu = memory_share or 0.0, cpu_pressure or 0.0
    if memory > 7 / 8 or cpu > 40 or queued >= 8:
        return VERY_BUSY
    if memory > 3 / 4 or cpu > 10 or longest_wait_s > 1:
        return BUSY
    return QUIET


class Gauge:
    """The level over time: none until a reading decides one, then it follows :func:`decide` up at once and
    down only after FALL_AFTER_S below."""

    def __init__(self, clock=time.monotonic):
        self.level = None
        self._clock = clock
        self._below_since = None

    def read(self, now_level: Optional[str]) -> Optional[str]:
        """Take this second's reading and return the level that stands."""
        if now_level is None or self.level is None or LEVELS.index(now_level) >= LEVELS.index(self.level):
            self.level, self._below_since = now_level, None
        elif self._below_since is None:
            self._below_since = self._clock()
        elif self._clock() - self._below_since >= FALL_AFTER_S:
            self.level, self._below_since = now_level, None
        return self.level


# This process's level: None on a serve nobody told one. It is the newest word this process has, so a build's
# background compiles that run on after their op start under the level a later op brought, which is the box's
# state when they start.
_current: Optional[str] = None
# Notified at each change of the level, and by wake(): what a waiting build looks at.
_changed = threading.Condition()


class _Op:
    """What one op's compiles share: the first of them a limit stopped, as (status, words), the longest, and
    whether one ran out of memory under its level's limit."""
    __slots__ = ("stopped", "longest_s", "ran_out")

    def __init__(self):
        self.stopped, self.longest_s, self.ran_out = None, 0.0, False


class _Build:
    """One build's record (:func:`begin_build`): its compile the front killed to make room, as (status, words),
    or None, and its own longest compile and whether one ran out of memory. Kept apart from the op's, so a project
    op's next target is neither refused nor tried again for it, nor put on record as heavy for another target's
    compile, while a limit's stop still holds for the whole op."""
    __slots__ = ("room_stopped", "longest_s", "ran_out")

    def __init__(self):
        self.room_stopped, self.longest_s, self.ran_out = None, 0.0, False


# The op a thread works for. The thread that runs an op is given it by begin_op(), and a thread that does an
# op's work past its reply (a build's phase B) or in a pool by carry(), so a background build that runs on
# beside the next op keeps its own record and never touches that op's. Every pool call is carried by
# the per-op sandbox's submit hook (toolbox.enable_local), which every serve a front tells a level has, but a
# thread started outside a pool is not, so a thread that runs compilers is carried where it starts (buildmemo's
# dependency scans, the inline-SASS build prewarm). A thread nobody gave one works for the process's newest op,
# which in a process with no level is harmless: with no level a compile records no stop and nothing reads the
# longest compile.
_newest_op = _Op()
_op_of_thread: contextvars.ContextVar = contextvars.ContextVar("box_level_op", default=None)
# The build a thread works for, given as the op is (begin_build, carry); None outside any build.
_build_of_thread: contextvars.ContextVar = contextvars.ContextVar("box_level_build", default=None)


def _this_op() -> _Op:
    return _op_of_thread.get() or _newest_op


def begin_op(level) -> None:
    """A worker's start of one op: the level its config carries, and a fresh record for its compiles."""
    global _newest_op
    set_current(level)
    _newest_op = _Op()
    _op_of_thread.set(_newest_op)


def carry(fn):
    """``fn`` for another thread, working for the op of the thread that calls this (toolbox.carry)."""
    op, build = _this_op(), _build_of_thread.get()

    @functools.wraps(fn)
    def run(*args, **kwargs):
        token, build_token = _op_of_thread.set(op), _build_of_thread.set(build)
        try:
            return fn(*args, **kwargs)
        finally:
            _build_of_thread.reset(build_token)
            _op_of_thread.reset(token)
    return run


def longest_compile_s() -> float:
    """The longest compile of the calling thread's build so far, or of its op outside a build, in seconds: 0 when
    none ran (a replay, or NVRTC)."""
    return (_build_of_thread.get() or _this_op()).longest_s


def shed(last_compile_s: Optional[float]) -> Optional[dict]:
    """Why a build started now drops its optional compiles (the split tree for per-line mapping and the
    identity proof's witness), as ``{"level", "skipped", "line"}`` (what was dropped, for an agent, and a
    sentence for the person), or None when it keeps
    them. A very busy box drops them always, a busy one for a kernel whose last compile was a heavy one
    (``last_compile_s``, None when unknown). A check is never dropped: this is only what a build may do
    without."""
    if _current == VERY_BUSY:
        why = "the machine is very busy"
    elif _current == BUSY and last_compile_s is not None and last_compile_s > HEAVY_COMPILE_S:
        why = f"the machine is busy and this kernel's last compile took {last_compile_s:.0f} s"
    else:
        return None
    return {"level": _current, "skipped": ["per-line mapping", "identity proof"],
            "line": f"Per-line mapping and the identity proof were skipped because {why}. The build is whole "
                    "and runs. Build it again when the machine is quieter to get them."}


def holds_optional(level: Optional[str]) -> bool:
    """Whether work started ahead of anyone's need waits at ``level``: the rows of the design's table of optional
    work other than a build's own compiles, which :func:`shed` decides. On a busy or very busy box the SASS
    editor's prefetch is refused, warm-ups wait, and the front builds no new person's starting kernels before
    they come and starts no stopped serve for a pool pass. A check is never optional work."""
    return level in (BUSY, VERY_BUSY)


def optional_refusal(what: str) -> dict:
    """The answer to a request for optional work that a busy box holds (:func:`holds_optional`)."""
    return {"ok": False, "code": "shed_busy", "level": _current,
            "error": f"{what} was skipped because the machine is {_current}. It is asked for again when needed."}


def set_current(level) -> None:
    """Keep the level the front last gave (a serve) or this op's config carries (a worker). Anything that is
    not a level reads as none, so a serve or worker never fails on a front's word."""
    global _current
    with _changed:
        _current = level if level in LEVELS else None
        _changed.notify_all()


def current() -> Optional[str]:
    return _current


def write_level(directory: str, level: Optional[str]) -> None:
    """Write ``level`` to the level file in ``directory``, a serve's work dir, whole (a temp file, then a rename).
    A serve does it at each change, and a heavy build waiting in one of its workers reads it, where nothing is
    sent: a worker's control channel is the one a cancel uses, and nothing may block it. A file that cannot be
    written leaves the waiting build its op's level, which it is refused under at the end of its wait."""
    from rsi_core import io as _rio
    try:
        _rio.atomic_write_bytes(os.path.join(directory, LEVEL_FILE), (level or "").encode(), fsync=False)
    except (OSError, ValueError):
        pass


def read_level(directory: str) -> Optional[str]:
    """The level in ``directory``'s level file: one of LEVELS, "" when the serve was told it has none (the front
    could not read the box), or None when there is no file that reads."""
    try:
        with open(os.path.join(directory, LEVEL_FILE), "rb") as stream:
            level = stream.read(64).decode("ascii", "replace")
    except OSError:
        return None
    return level if level in LEVELS or level == "" else None


def told(directory: Optional[str]) -> Optional[str]:
    """The level a serve last wrote in ``directory`` (:func:`write_level`) when that file reads, else this process's
    own. A worker learns this way of a change that came between its ops, before its first op included, since
    nothing is sent to a worker. It only reads: the level an op's compiles take stays the one its config carried."""
    level = read_level(directory) if directory else None
    return _current if level is None else level or None


def wake() -> None:
    """Wake every build waiting in :func:`wait_while_very_busy`, so it looks at its stop again."""
    with _changed:
        _changed.notify_all()


def wait_while_very_busy(seconds: float, stopped=lambda: False, directory: Optional[str] = None) -> bool:
    """Wait while the box is very busy, for up to ``seconds`` or until ``stopped()`` is true, which a cancel makes
    so and then calls :func:`wake` -> whether the box is no longer very busy. Once a second it reads the level its
    serve wrote in ``directory`` (:func:`write_level`), and keeps the level it has when there is none."""
    global _current
    end = time.monotonic() + seconds
    with _changed:
        while _current == VERY_BUSY and not stopped() and time.monotonic() < end:
            _changed.wait(min(1.0, max(0.0, end - time.monotonic())))
            told = read_level(directory) if directory else None
            if told is not None:
                _current = told or None             # no level is no longer very busy
        return _current != VERY_BUSY


def needed_more_memory() -> bool:
    """Whether the calling thread's build failed for want of memory: the front stopped its compiler to make room,
    or a compile of the build (of its op, outside a build) ran out under its level's limit. Either proves the kernel heavy, whatever its compiles
    took (serve/compile_cost.py)."""
    return stopped_for_room() or (_build_of_thread.get() or _this_op()).ran_out


def stopped_for_room() -> bool:
    """Whether the front stopped a compile of the calling thread's build to make room (:meth:`CompileLimits.said`)."""
    build = _build_of_thread.get()
    return build is not None and build.room_stopped is not None


def begin_build():
    """A fresh build record for the calling thread and the compiles it carries -> the token that puts the one
    before it back (``_build_of_thread.reset``), which serve/recompile.py:build does when it ends."""
    return _build_of_thread.set(_Build())


def end_build(token) -> None:
    _build_of_thread.reset(token)


class CompileLimits:
    """The limits one compile runs under, taken from this process's level when the compile starts, so what the
    person reads afterwards names the limits that applied, whatever the level is by then. ``cancel`` is the
    caller's own stop; :attr:`cancel` adds the time limit to it, so a compile past its time is stopped the way a
    cancelled one is, with its whole process group.

    A build compiles its source more than once and in places tries a failed compile again another way. So once
    a limit has stopped one compile of an op, by time or by memory, no later compile of that op starts
    (:meth:`stopped_before`): what one compile was refused is not spent again by the next, on a box that is
    busy, and the build answers with the first one's reason. The record is the op's own (:func:`carry`)."""

    def __init__(self, cancel, clock=time.monotonic):
        self.level = _current
        self.seconds, self.data_bytes = COMPILE_LIMITS.get(self.level, (None, None))
        self._asked, self._clock, self._op, self._build = cancel, clock, _this_op(), _build_of_thread.get()
        self._began = clock()
        self._end = None if self.seconds is None else self._began + self.seconds
        self.timed_out = False
        self.cancel = cancel if self._end is None else self._stop

    def stopped_before(self, cmd):
        """The answer for ``cmd`` when a limit already stopped a compile of this op, or the front one of this
        build, else None: start it."""
        stopped = self._op.stopped or (self._build.room_stopped if self._build is not None else None)
        if stopped is None or self.level is None:
            return None
        return subprocess.CompletedProcess(cmd, stopped[0], "", stopped[1])

    def _stop(self) -> bool:
        return (self._asked is not None and self._asked()) or self.time_up()

    def time_up(self) -> bool:
        """Whether the time limit has passed, which it then keeps saying. False with no limit."""
        self.timed_out = self.timed_out or (self._end is not None and self._clock() >= self._end)
        return self.timed_out

    def said(self, cmd, done):
        """``done`` as the compile's caller reads it: the command it asked for, status 124 with the reason in
        place of a cancel's when the time limit stopped it, a sentence in place of the compiler's words when the
        front killed it to make room (:func:`stopped_for_room`), and a line under the compiler's own message when
        it ran out of memory under the limit."""
        took = self._clock() - self._began
        for rec in (self._op, self._build):         # the build's own too, so the op's next build keeps its own
            if rec is not None:
                rec.longest_s = max(rec.longest_s, took)
        done.args = cmd
        if self.level is None:
            return done
        where = f"while the machine is {self.level}"
        if self.timed_out:
            done.returncode = 124
            done.stderr = (f"This compile was stopped after {self.seconds:.0f} s, the limit for one compile "
                           f"{where}. Nothing else of yours was stopped.")
        elif self._stopped_for_room(done):
            done.stderr = ("This compile was stopped because the machine ran short of memory, before it could run "
                           "everyone out. Nothing else of yours was stopped.")
            if self._build is not None:         # the build's own, so the op's next build is not refused for it
                if self._build.room_stopped is None:
                    self._build.room_stopped = (done.returncode, done.stderr)
                return done
        elif done.returncode and any(w in (done.stderr or "") for w in OUT_OF_MEMORY_WORDS):
            self._op.ran_out = True
            if self._build is not None:
                self._build.ran_out = True
            most = (f"{self.data_bytes / GIB:g} GiB" if self.data_bytes >= GIB
                    else f"{self.data_bytes // (1 << 20)} MiB")
            done.stderr += (f"\nOne compile may take {most} of memory {where}, and this one needed more. "
                            "Nothing else of yours was stopped.")
        else:
            return done
        if self._op.stopped is None:
            self._op.stopped = (done.returncode, done.stderr)
        return done

    def _stopped_for_room(self, done) -> bool:
        """Whether ``done`` died of SIGKILL that its caller's cancel did not send: the front's, which is the only
        other sender while this process lives (see the module's words). The time limit's stop is read before."""
        if not done.returncode or (self._asked is not None and self._asked()):
            return False
        return done.returncode in (-9, 137) or bool(_KILLED.search(done.stderr or ""))
