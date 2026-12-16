"""The owner's activity log: one line for each operation on a studio of personal workspaces, naming nobody.

(Not a person's own activity record, people.py ACTIVITY_FILE, which times their workspace's use.)

The people front (people.py) writes it, as the one process that sees every person's requests and that no person's serve
can write to or read from (the people directory is outside every serve's view, personal_backend.public_reads). A
line holds the kind of operation (a GPU operation's, a compile, a visitor's compile or other work), the minute it was
submitted, more times as seconds after that submission, the CPU and GPU seconds it used and the seconds it waited for
the GPU, how many other operations (anyone's, waiting at the front's admission included; the GPU ones for a GPU
operation, the rest for the rest) were unfinished when it was submitted and how many were submitted while it was
unfinished, and how it ended. It holds no person key, name, label, id, kernel, source or path, so the file itself
reveals nobody, and two lines of one person cannot be linked through it.

The times, each in seconds after ``at``:

- submit: the request reached the front (0, kept to the minute in ``at`` so a line cannot be matched to another
  log's line by its exact time); the front follows it from then;
- ``start_s``: the person's serve began the operation, once the front's admission, the kernel's lane and the serve's
  capacity slot let it (dispatch.py ``t_slot``), else when the front let it through. The line does not split it, since
  how long it waited for its person's earlier work would say which line is that work;
- ``gpu_start_s`` and ``gpu_end_s``: the first KernelBox call of the operation took the GPU slot and the last one
  gave it back, from KernelBox's own ``duration_s`` less ``queue_wait_s`` of each call, ending when its result reached
  the serve (kbox_client.tally_gpu), so both are a little late, by the result's way back;
- ``end_s``: the operation ended in its serve, the result filed, which for a run answered pending is after its reply.

``gpu_s`` is the GPU slot's time summed over the operation's KernelBox calls, ``queue_s`` what those calls waited in
the GPU's queue and for a place in it, summed too, and ``cpu_s`` the CPU seconds of the
worker that ran it, its compiles included (op_worker._cpu_s); KernelBox's own process is not counted. An absent field
is unknown, never 0. The shape is the one MODAL-COST-LOG-GB writes for Modal, whose lines add their own fields.

The person's serve keeps its facts of each operation under an id the front sends with the request (ID_HEADER) and
keeps in memory only (FACTS, merged when one request dispatches several ops), and hands them over the control pipe at
the front's "activity" ask, as JSON the front checks number by number, so nothing a person's process says reaches the
file but a bounded number or a known word. A serve files an operation's facts before its reply leaves, so the
first ask that starts after the front sent the reply has all of them, and the line is written then; a pending run's
line is written once its facts come after its reply. A request whose serve says nothing within FACT_WAIT_S of its
reply, or PENDING_WAIT_S of a pending reply or of its submission when no reply came, is written with what the front
saw, and so is every request still followed when the front closes.

The file is one per UTC day (``.activity-YYYY-MM-DD.jsonl`` in the people directory, mode 600). A day's file stops
growing at DAY_MAX_BYTES, and the days before the last KEEP_DAYS are removed. A line lost to a full day or a failed
write is counted in ``dropped``. The owner reads the files on the box with ``kernelgod activity``
(studio/cloud/selfhost/_kg_activity.py): no op, tool or door route answers what they hold.

What runs now is in a second file, LIVE_FILE, which the front replaces every few seconds while something runs, each
minute otherwise, and removes when it closes. It holds each operation under way with its kind, its minute, how long it
has run and what it waits on or does (STATES: the front knows its own queue, and a person's serve says the rest, one
word for each id, at the same "activity" ask); how many people and networks made a request in the last 5 and 60
minutes; and the newest finished lines again, with ``room_s``, when the front let each through to its person's serve.
An operation there carries its person's number, drawn at random when the
file first shows one of theirs and kept in memory only, so the owner can see that four waits are one person's. Every
number is drawn again each UTC day and when the front starts, and an operation under way at that midnight keeps none,
so nothing follows a person from one day to the next. A network is the door's keyed tag (likely.network_of), kept for
an hour with no person beside it, and only the count of them is written.
"""
from __future__ import annotations

import calendar
import collections
import errno
import json
import math
import os
import re
import secrets
import threading
import time

WHERE = "selfhost"
ID_HEADER = "X-KScope-Activity-Id"
FILE_RE = re.compile(r"\.activity-(\d{4}-\d{2}-\d{2})\.jsonl")
LIVE_FILE = ".activity-now.json"
# every file of the log's: a day, the live file, and a write of that one cut short (rsi_core.io's temp name)
OWN_FILE_RE = re.compile(r"\.activity-\d{4}-\d{2}-\d{2}\.jsonl|\.activity-now\.json"
                         r"|\.\.activity-now\.json\.[0-9a-f]{12}\.tmp")
KEEP_DAYS = 30
DAY_MAX_BYTES = 4 << 20         # about 20,000 lines a day
OPEN_MAX = 1024                 # requests the front follows at once; past it the oldest is written as it stands
FACT_WAIT_S = 60.0
RUNNING_ASK_S = 5.0             # how often a serve is asked about an operation under way, once it has run that long
PENDING_WAIT_S = 2 * 3600.0
SPAN_MAX_S = 86400.0            # a time or a count of seconds past a day is no fact
FACTS_MAX = 256                 # the facts a person's serve keeps for its front to take, and the phases it says
LIVE_WRITE_S = 5.0              # the live file's age before it is written again while something moves
LIVE_QUIET_S = 60.0             # and while nothing does
RECENT_MAX = 1000               # the finished lines the live file repeats
ACTIVE_MINUTES = (5, 60)        # the two spans the live file counts people and networks over
_ID_RE = re.compile(r"[0-9a-f]{16}")

# The kind of each GPU op (gpu_ops.GPU_OPS and BODY_OPS), named as MODAL-COST-LOG-GB names its kinds.
_KINDS = {"sassrun": "run", "project_run": "run", "profile": "ncu", "ktime": "ktime", "trace": "trace",
          "project_trace": "trace", "sass_trace": "sass_trace", "sass_capture": "sass_trace", "bench_pair": "compare",
          "ref_compare": "compare", "crossval": "compare", "sweep": "sweep", "recompile": "build_run",
          "recompile_upgrade": "build_run", "propose_version": "build_run", "inline_sass": "patch_run",
          "sass_textedit": "patch_run", "climb": "climb"}
# The kinds that use no GPU: a person's compile, a visitor's (guests.py), and any other action (admission.acts)
CPU_KINDS = frozenset({"compile", "visitor_compile", "work"})
KINDS = frozenset(_KINDS.values()) | {"time", "compileiq", "other"} | CPU_KINDS
OUTCOMES = frozenset({"ok", "failed", "refused", "cancelled", "unknown"})
# What an operation under way does or waits on, as its serve says it (phase_of): its turn in its own workspace, work on
# the box (a compile, a plan), the GPU's queue, a GPU call that says no more than that it is out, or the GPU
PHASES = frozenset({"workspace", "working", "gpu_queue", "gpu_call", "gpu"})
STATES = PHASES | {"room"}      # and the front's own admission queue
FIELDS = ("v", "where", "kind", "at", "start_s", "gpu_start_s", "gpu_end_s", "end_s", "cpu_s", "gpu_s",
          "queue_s", "others_ahead", "others_behind", "outcome")
# the live file's fields of an operation under way (_Open.live)
LIVE_FIELDS = ("kind", "at", "for_s", "state", "state_s", "others_ahead", "others_behind", "person")
# the facts of one operation, and how two dispatches' facts of it combine
_FACT_KEYS = {"start": min, "end": max, "cpu_s": sum, "gpu_s": sum, "gpu_queue_s": sum, "gpu_t0": min, "gpu_t1": max}


def kind_of(op, arguments=None) -> str:
    """The line's kind of op ``op`` (an /api op, or the op an MCP tool names); a timed run is ``time``."""
    if not isinstance(op, str):
        return "other"
    if op.startswith("compileiq"):
        return "compileiq"
    kind = _KINDS.get(op, "other")
    if kind == "run" and isinstance(arguments, dict) and arguments.get("bench"):
        return "time"
    return kind


def _number(value):
    """``value`` as a finite float, or None for anything else (a bool, a string, an int too large for a float)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _seconds(value):
    """``value`` as a count of seconds, or None when it is not a number from 0 to SPAN_MAX_S."""
    value = _number(value)
    return round(value, 3) if value is not None and 0 <= value <= SPAN_MAX_S else None


def _outcome(value):
    return value if isinstance(value, str) and value in OUTCOMES else None


def _merge(kept: dict, new) -> dict:
    """``kept`` facts with ``new`` ones of the same operation (another dispatch of one request): the earliest start
    and GPU start, the latest end and GPU end, the seconds summed, and the last outcome. Only numbers and known
    outcomes pass."""
    if not isinstance(new, dict):
        return kept
    out = dict(kept)
    for key, combine in _FACT_KEYS.items():
        value = _number(new.get(key))
        if value is not None:
            out[key] = value if key not in out else combine((out[key], value))
    outcome = _outcome(new.get("outcome"))
    if outcome is not None:
        out["outcome"] = outcome
    return out


# ---- the person's serve -------------------------------------------------------------------------------------------

class Facts:
    """A person's serve's facts of its GPU operations, by the front's id, kept for the front to take."""

    def __init__(self):
        self._mu = threading.Lock()
        self._kept = {}

    def put(self, op_id, *, start, end, usage, outcome):
        """Keep the facts of an op of the request the front named ``op_id``: its start and end (monotonic), and its
        usage (``cpu_s``, ``gpu_s``, ``gpu_queue_s``, ``gpu_t0`` and ``gpu_t1``, op_runner._add_usage), merged with
        those of the request's earlier ops not yet taken. The oldest go past FACTS_MAX."""
        if not (isinstance(op_id, str) and _ID_RE.fullmatch(op_id)):
            return
        usage = usage if isinstance(usage, dict) else {}
        new = {"start": start, "end": end, "outcome": outcome,
               **{k: usage[k] for k in ("cpu_s", "gpu_s", "gpu_queue_s", "gpu_t0", "gpu_t1") if k in usage}}
        with self._mu:
            facts = _merge(self._kept.pop(op_id, {}), new)
            self._kept[op_id] = facts
            while len(self._kept) > FACTS_MAX:
                self._kept.pop(next(iter(self._kept)))

    def take(self) -> list:
        """Every fact kept, each with its id, and none kept after."""
        with self._mu:
            kept, self._kept = self._kept, {}
        return [dict(facts, id=op_id) for op_id, facts in kept.items()]


FACTS = Facts()


def phase_of(rec) -> str:
    """What the op of a serve's pending row ``rec`` (server.admit) does or waits on now, one of PHASES."""
    from ..kbox_batch import _PLACED, _UNPLACED
    from .run_pending import _UNKNOWN_PLACEMENT, line_wait_of
    if not rec.get("started"):
        return "workspace"
    if line_wait_of(rec) is not None:
        return "gpu_queue"
    batch = rec.get("batch")
    status = batch.get("status") if isinstance(batch, dict) else None
    if isinstance(status, str) and status in _UNPLACED:
        return "gpu_queue"
    if isinstance(status, str) and status in _PLACED:
        return "gpu"
    if isinstance(status, str) and status in _UNKNOWN_PLACEMENT:
        return "gpu_call"
    return "gpu_call" if rec.get("dispatch") else "working"


def outcome_of(code, payload) -> str:
    """How an operation ended, from its serve's answer."""
    if isinstance(payload, dict) and payload.get("stage") == "cancelled":
        return "cancelled"
    if isinstance(payload, dict) and payload.get("ok") is True and isinstance(code, int) and code < 400:
        return "ok"
    return "refused" if isinstance(code, int) and 400 <= code < 500 and code != 408 else "failed"


# ---- the front ----------------------------------------------------------------------------------------------------

class _Open:
    """An operation the front follows and has not written yet. ``person`` stays in memory only, and is None for a
    visitor's. ``at`` is the UTC minute it was submitted in, and ``numbering`` the round of people's numbers then.
    ``room_at`` is when it last began to wait for room, ``phase`` its serve's last word of it (PHASES), first heard at
    ``phase_at``, and ``queued_s`` how long the front has heard that it waited for the GPU."""
    __slots__ = ("person", "kind", "gpu", "submit", "room_at", "through", "replied", "status", "pending", "outcome",
                 "ahead", "behind", "facts", "phase", "phase_at", "queued_s", "at", "numbering")

    def __init__(self, person, kind, submit, through, at, numbering, room_at):
        self.person, self.kind, self.gpu = person, kind, kind not in CPU_KINDS
        self.submit, self.through, self.at, self.numbering = submit, through, at, numbering
        self.room_at = room_at
        self.replied = self.status = self.outcome = None
        self.pending = False
        self.ahead = self.behind = 0
        self.facts = {}
        self.phase = self.phase_at = None
        self.queued_s = 0.0

    def unfinished(self) -> bool:
        return self.replied is None or self.pending

    def heard(self, phase, at):
        """Its serve said ``phase`` of it at ``at``, or nothing more when None, as it ended."""
        if phase != self.phase:
            if self.phase == "gpu_queue":
                self.queued_s += max(0.0, at - self.phase_at)
            self.phase, self.phase_at = phase, at

    def state(self, now) -> tuple:
        """What it does or waits on, one of STATES, and for how many seconds as far as the front has heard. One its
        serve has said nothing of yet is at work."""
        if self.through is None:
            return "room", now - self.room_at
        return self.phase or "working", now - (self.through if self.phase_at is None else self.phase_at)


class ActivityLog:
    """The front's log of every person's operations (module docstring). ``clock`` is the monotonic clock every
    process on the box shares, and ``wall`` the wall clock, which names the minute and the day.

    A line's two counts are of operations, anyone's, the person's own included: a count of other people would let a
    reader link two lines of one person, by the gap between the operations that overlapped a line and the people it
    counts. Finished operations wait for the loop's next ``tick``, which writes them together in the
    order they were submitted, so that the lines of one person's batch do not stand together in the file."""

    def __init__(self, directory, clock=time.monotonic, wall=time.time):
        self.dir, self.clock, self.wall = directory, clock, wall
        self._mu = threading.Lock()             # the operations followed; never held across a file's write
        self._file_mu = threading.Lock()        # the day files
        self._open = {}
        self._done = []                         # finished operations, for the next tick to write
        self._writing = []                      # and the ones it is writing
        self._answered = {}                     # person -> when their serve's last answered ask started
        self._day = None
        self.dropped = 0            # lines lost today to a full day or a failed write
        # what the live file shows, in memory only and under _mu
        self._since = wall()                    # when this front began to count
        self._people, self._networks = {}, {}   # person, and network tag -> their last request (monotonic)
        self._numbers = {}                      # person -> their number in the live file
        self._numbering, self._numbers_day = 0, None    # which round of numbers these are, and its UTC day
        self._recent = collections.deque(maxlen=RECENT_MAX)     # (person, line) of the day's written lines
        self._live_at, self._moved = None, False        # when the live file was last written, and if more is to say
        self._live_mu, self._closed = threading.Lock(), False   # the live file: no write of it follows the close

    def begin(self, person, kind, submit, through=None) -> str:
        """Follow an operation of ``person``'s, or of a visitor's when None, that reached the front at ``submit``
        (monotonic), and that it let through to their serve at ``through``, or not yet -> the id its request carries
        to the serve (ID_HEADER)."""
        op_id = secrets.token_hex(8)
        with self._mu:
            self._redraw()
            now = self.clock()
            at = time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime(self.wall() - (now - submit)))
            new = _Open(person, kind if kind in KINDS else "other", submit, through, at, self._numbering, now)
            for o in self._open.values():
                if o.unfinished() and o.gpu == new.gpu:
                    new.ahead += 1
                    o.behind += 1
            self._open[op_id] = new
            self._moved = True
            while len(self._open) > OPEN_MAX:
                self._done.append(self._open.pop(next(iter(self._open))))
        return op_id

    def through(self, op_id, at):
        """The front let the operation through to its serve at ``at``, or has it wait for room again when None."""
        with self._mu:
            o = self._open.get(op_id)
            if o is not None:
                o.through = at
                if at is None:
                    o.room_at = self.clock()

    def seen(self, person, network=None):
        """``person`` made a request that is more than their page's own poll, from ``network`` (likely.network_of)."""
        now = self.clock()
        with self._mu:
            if now - self._people.get(person, -math.inf) > ACTIVE_MINUTES[0] * 60:
                self._moved = True              # they join the count
            self._people[person] = now
            if network is not None:
                self._networks[network] = now

    def replied(self, op_id, status, pending, outcome=None, last=False):
        """The front sent the operation's reply: an HTTP ``status``, ``pending`` when it runs on after it, and
        ``outcome`` when the front itself ended it (a refusal at its admission). ``last``: no serve has more to say
        of it, so its line goes at the next tick."""
        with self._mu:
            o = self._open.get(op_id)
            if o is not None:
                o.replied, o.status, o.pending, o.outcome = self.clock(), status, bool(pending), _outcome(outcome)
                self._moved = True
                if last:
                    self._done.append(self._open.pop(op_id))

    def asking(self) -> set:
        """The people whose serve the front asks now: those with a reply sent since their serve last answered, and,
        every RUNNING_ASK_S, those with a pending run or an operation let through that long ago."""
        now = self.clock()
        with self._mu:
            out = set()
            for o in self._open.values():
                if o.person is None or (o.replied is None and (o.through is None or now - o.through < RUNNING_ASK_S)):
                    continue
                last = self._answered.get(o.person)
                if last is None or (now - last >= RUNNING_ASK_S if o.unfinished() else last < o.replied):
                    out.add(o.person)
            return out

    def facts(self, person, answer, asked):
        """Take ``person``'s serve's answer to the "activity" ask that started at ``asked`` (Facts.take, and a
        ``phase`` for each operation it has under way), or [] when no serve of theirs runs: merge the facts of each
        operation it names that is that person's own, dropping anything else, and finish that person's operations
        whose reply went before the ask, so that their serve had filed all their facts. A pending one goes on while its
        serve says a phase of it, even with facts, as a run that waits for its patch files some and runs again
        (patch_wait.py). Without a phase it is finished once its facts have come, in this answer or an earlier one, or
        when the ask came RUNNING_ASK_S after its reply, as that serve ended it unrun or has started again since."""
        if not isinstance(answer, list):
            return
        under_way = set()
        with self._mu:
            for facts in answer[:2 * FACTS_MAX]:
                op_id = facts.get("id") if isinstance(facts, dict) else None
                o = self._open.get(op_id) if isinstance(op_id, str) else None
                if o is not None and o.person == person:
                    o.facts = _merge(o.facts, facts)
                    phase = facts.get("phase")
                    if isinstance(phase, str) and phase in PHASES:
                        under_way.add(op_id)
                        o.heard(phase, asked)
            for op_id, o in list(self._open.items()):
                if o.person == person and o.replied is not None and o.replied <= asked and \
                        (not o.pending or
                         op_id not in under_way and (o.facts or asked - o.replied >= RUNNING_ASK_S)):
                    o.heard(None, asked if o.pending else o.replied)
                    self._done.append(self._open.pop(op_id))
            if any(o.person == person for o in self._open.values()):
                self._answered[person] = asked
            else:
                self._answered.pop(person, None)

    def tick(self):
        """Write the finished operations, and those whose serve said nothing in time with what the front saw, together
        in the order they were submitted."""
        now = self.clock()
        with self._mu:
            due, self._done = self._done, []
            for op_id, o in list(self._open.items()):
                waited = now - o.replied if o.replied is not None else now - o.submit
                if waited > (PENDING_WAIT_S if o.pending or o.replied is None else FACT_WAIT_S):
                    due.append(self._open.pop(op_id))
            for person in [p for p in self._answered if not any(o.person == p for o in self._open.values())]:
                self._answered.pop(person)
            self._writing = due
        for o in sorted(due, key=lambda o: o.submit):
            self._write(o)
        with self._mu:
            self._writing = []
        self._write_live()

    def forget(self, person):
        """Drop what the front follows of ``person`` (their account was deleted), writing nothing more of it."""
        with self._mu:
            for op_id in [i for i, o in self._open.items() if o.person == person]:
                self._open.pop(op_id)
            self._done = [o for o in self._done if o.person != person]
            for o in self._writing:             # its line names nobody, and gets no number now
                if o.person == person:
                    o.person = None
            for kept in (self._answered, self._people, self._numbers):
                kept.pop(person, None)
            self._recent = collections.deque((r for r in self._recent if r[0] != person), maxlen=RECENT_MAX)
            self._moved = True

    def close(self):
        """The front is closing: write every operation still followed, with what the front saw and its facts so far."""
        with self._mu:
            left = self._done + list(self._open.values())
            self._done, self._open, self._answered = [], {}, {}
        for o in sorted(left, key=lambda o: o.submit):
            self._write(o)
        with self._live_mu:
            self._closed = True
            try:
                os.unlink(os.path.join(self.dir, LIVE_FILE))    # nothing runs now, and its numbers end here
            except OSError:
                pass

    # -- the line --

    def _after(self, o, t):
        """A time on the shared monotonic clock as seconds after ``o``'s submission, never later than now, or None."""
        t = _number(t)
        if t is None or t - o.submit < -1:
            return None
        return _seconds(round(max(0.0, min(t, self.clock()) - o.submit), 2))

    def record(self, o) -> dict:
        """The line written for ``o``, from what the front saw and its serve's facts (o.facts, checked by _merge)."""
        facts = o.facts

        def after(t):
            return self._after(o, t)

        start = after(facts.get("start"))
        end = after(facts.get("end"))
        queue = _seconds(facts.get("gpu_queue_s"))
        if o.queued_s and (queue is None or facts.get("outcome") != "ok"):
            # a call that gave up in the GPU's queue has no count of KernelBox's, so what the front heard stands for it
            queue = max(queue or 0.0, _seconds(o.queued_s) or 0.0)
        rec = {"v": 1, "where": WHERE, "kind": o.kind, "at": o.at,
               "start_s": start if start is not None else after(o.through),
               "gpu_start_s": after(facts.get("gpu_t0")), "gpu_end_s": after(facts.get("gpu_t1")),
               "end_s": end if end is not None else after(o.replied) if not o.pending else None,
               "cpu_s": _seconds(facts.get("cpu_s")), "gpu_s": _seconds(facts.get("gpu_s")),
               "queue_s": queue,
               "others_ahead": o.ahead, "others_behind": o.behind}
        outcome = _outcome(facts.get("outcome")) or o.outcome
        if outcome is None:
            status = o.status if isinstance(o.status, int) else 0
            outcome = "refused" if 400 <= status < 500 else "failed" if status >= 500 else "unknown"
        rec["outcome"] = outcome
        return {k: v for k, v in rec.items() if v is not None}

    def _write(self, o):
        """Append ``o``'s line to today's file, unless the day's file is full; remove the days past KEEP_DAYS at the
        first write of each day. It never raises: a line it cannot write is counted in ``dropped``, alone."""
        try:
            rec = self.record(o)
            line = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
        except Exception:                       # noqa: BLE001 - a line it cannot make is lost alone
            self.dropped += 1
            return
        day = time.strftime("%Y-%m-%d", time.gmtime(self.wall()))
        path = os.path.join(self.dir, f".activity-{day}.jsonl")
        with self._file_mu:
            if day != self._day:
                self._day, self.dropped = day, 0
                self._remove_old(day)
            try:
                if os.path.getsize(path) + len(line) > DAY_MAX_BYTES:
                    self.dropped += 1
                    return
            except OSError:
                pass
            try:
                fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                try:
                    if os.write(fd, line) < len(line):
                        os.write(fd, b"\n")     # end the cut line, so the next one starts a line of its own
                        raise OSError(errno.ENOSPC, "short write")
                finally:
                    os.close(fd)
            except OSError:
                self.dropped += 1
                return
        with self._mu:
            self._redraw()
            self._moved = True
            if o.person is not None and o.numbering == self._numbering:
                room = self._after(o, o.through)
                self._recent.append((o.person, rec if room is None else {**rec, "room_s": room}))

    def _days(self) -> list:
        """The log's day files in the people directory, (day, path), oldest first."""
        try:
            names = os.listdir(self.dir)
        except OSError:
            return []
        return sorted((m.group(1), os.path.join(self.dir, name))
                      for name in names if (m := FILE_RE.fullmatch(name)))

    def _remove_old(self, today):
        """Remove the day files older than the last KEEP_DAYS days before ``today`` (YYYY-MM-DD)."""
        cut = time.strftime("%Y-%m-%d", time.gmtime(calendar.timegm(time.strptime(today, "%Y-%m-%d"))
                                                      - KEEP_DAYS * 86400))
        for day, path in self._days():
            if day < cut:
                try:
                    os.unlink(path)
                except OSError:
                    pass

    # -- the live file --

    def _redraw(self, wall=None):
        """Forget every person's number, and the day's lines that carry one, once the UTC day has changed, by the wall
        clock ``wall`` or the one now."""
        day = time.strftime("%Y-%m-%d", time.gmtime(self.wall() if wall is None else wall))
        if day != self._numbers_day:
            self._numbers_day, self._numbers, self._numbering = day, {}, self._numbering + 1
            self._recent.clear()

    def _number(self, person) -> int:
        """``person``'s number until the next redraw: one drawn at random, so it says nothing of who came first."""
        if person not in self._numbers:
            taken, most, number = set(self._numbers.values()), 99, 0
            while most < 2 * len(self._numbers) + 2:
                most = most * 10 + 9
            while not number or number in taken:
                number = 1 + secrets.randbelow(most)
            self._numbers[person] = number
        return self._numbers[person]

    def live(self) -> dict:
        """What LIVE_FILE holds now (module docstring). An operation submitted before the numbers were last drawn has
        none, or it would join its person's old number to the new one."""
        now, hour = self.clock(), ACTIVE_MINUTES[-1] * 60
        with self._mu:
            wall = math.floor(self.wall() * 10) / 10    # one read, rounded down, so ``at`` is of the numbers' own day
            self._redraw(wall)
            active = {}
            for what, kept in (("people", self._people), ("networks", self._networks)):
                for key in [key for key, at in kept.items() if now - at > hour]:
                    del kept[key]
                active[what] = {str(m): sum(now - at <= m * 60 for at in kept.values()) for m in ACTIVE_MINUTES}
            rows = []
            for o in self._open.values():
                if not o.unfinished():
                    continue
                state, state_s = o.state(now)
                row = {"kind": o.kind, "at": o.at, "for_s": _seconds(max(0.0, now - o.submit)),
                       "state": state, "state_s": _seconds(max(0.0, state_s)),
                       "others_ahead": o.ahead, "others_behind": o.behind}
                if o.person is not None and o.numbering == self._numbering:
                    row["person"] = self._number(o.person)
                rows.append({key: value for key, value in row.items() if value is not None})
            return {"v": 1, "at": wall, "since": round(self._since, 1), **active,
                    "operations": rows,
                    "recent": [{**rec, "person": self._number(person)} for person, rec in self._recent]}

    def _write_live(self):
        """Replace LIVE_FILE when it is due. A write that fails leaves the old file, whose ``at`` says its age."""
        now = self.clock()
        with self._mu:
            busy = self._moved or any(o.unfinished() for o in self._open.values())
            if self._live_at is not None and now - self._live_at < (LIVE_WRITE_S if busy else LIVE_QUIET_S):
                return
            first = self._live_at is None
            self._live_at, self._moved = now, False
        from rsi_core.io import atomic_write_json
        with self._live_mu:
            if self._closed:
                return
            try:
                if first:
                    self._remove_cut_writes()
                atomic_write_json(os.path.join(self.dir, LIVE_FILE), self.live(), separators=(",", ":"), mode=0o600,
                                  fsync=False)
            except OSError:
                pass

    def _remove_cut_writes(self):
        """Remove what a front that died while it wrote the live file left of it, which holds numbers too."""
        for name in os.listdir(self.dir):
            if OWN_FILE_RE.fullmatch(name) and name.endswith(".tmp"):
                os.unlink(os.path.join(self.dir, name))
