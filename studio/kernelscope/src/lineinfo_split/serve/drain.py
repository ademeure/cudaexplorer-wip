"""A release's drain: while a flag file exists the serve starts no new op, and finishes what it holds.

A release's deploy script, or the self-host administrator's update and bundle install on the host, creates
the file, waits for ``/api/status``'s ``in_flight`` to reach 0 (:func:`release_reading`) and restarts the
serve. A drain that runs out of time in a release deploy removes the file and the serve carries on; one on
a self-hosted host goes on with its switch and restart all the same. A self-hosted serve is a people
front, which judges and counts its persons' requests itself, because their own serves never see the file
(people.py:PersonalFront._drained), and passes the drain on to each of them in its "draining" note
(:func:`front_note`): a person's serve then drains as one whose file stands, but hands no run over, because the
front's restart ends it. The file is the switch because only a process on the
box that may write the serve's workdir can create it, so no request can start or stop a drain.
A serve deletes it when it starts, so a restarted serve never begins drained, and it ignores and
deletes a file left by a release that was killed mid-drain: one older than STALE_S, or one whose
writer, named as ``<epoch seconds> <pid>`` on its first line, is no longer alive.
"""
from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
import time

RETRY_AFTER_S = 30
# a finished pending run's reply counts as in flight this long while its caller has not collected it
OWED_REPLY_S = 120
# The release bounds its own drain (KSCOPE_DRAIN_MAX_S in release-deploy.sh); past this, its writer died
STALE_S = 300
# A drain waits for a person's requests, but for an agent's only this long after it began: an agent's request
# counts until then, not until the restart, which ends what still runs. Past it an agent may send only
# _AGENT_PAST_GRACE, uncounted, and any other request of its gets 503 serve_draining, to be sent again after
# the restart, because even a read may write (drain2 r2: h5_meta's fetch, project_load's migration). A
# person meets a restarting serve for seconds, not minutes (the maintainer 2026-11-09 22:50Z); an agent retries a dropped call
# once. The restart, not a cancel, ends them, because a cancel kills a lane worker that may also hold a
# person's early GPU run, and a request that waits outside a lane has no run to cancel.
AGENT_GRACE_S = 20


NAME = ".serve-drain"

# A person's serve behind a personal front sees no drain file, because the file stands in the front's workdir: the
# front's "draining" note (personal_backend.py) gives it the drain's start, in epoch seconds, and None at its end
_front_began = None


def front_note(began) -> None:
    """The personal front's word that a release drains it since ``began`` (epoch seconds), or no longer (None)."""
    global _front_began
    _front_began = None if began is None else float(began)


def front_draining() -> bool:
    """Does a release drain the personal front this serve answers behind (:func:`front_note`)? Such a serve hands
    no run over (worker_pool._begin_hand_over reads :func:`file_stands`), so a release waits for its runs too."""
    return _front_began is not None


def path(workdir: str) -> str:
    """KSCOPE_DRAIN_FILE, else ``<workdir>/.serve-drain``."""
    return os.environ.get("KSCOPE_DRAIN_FILE") or os.path.join(workdir, NAME)


def begin(p: str) -> os.stat_result:
    """A release's drain begins: the file at ``p``, as ``<epoch seconds> <pid>`` with this process's pid, so a
    serve ends the drain once its writer is gone, put in place whole over any file there, so a serve never reads
    it half written. Returns its stat, which :func:`unlink_if_same` takes to remove this file and never another
    that replaced it. One release drains at a time: the caller holds its own lock around the drain
    (the self-host administrator's drain), so a file it replaces is one whose writer died."""
    from rsi_core.io import atomic_open
    # no fsync: the file lives for one drain, and a serve deletes any it finds when it starts
    with atomic_open(p, text=True, fsync=False) as f:
        f.write(f"{int(time.time())} {os.getpid()}\n")
        f.flush()
        st = os.fstat(f.fileno())
    return st


def release_reading(status) -> "tuple[str, int]":
    """How a release reads this serve's ``/api/status`` (a parsed reply, or None when it did not answer) while
    it drains: ("down", 0) with no reply, ("old", 0) from a serve that predates the drain, ("unseen", 0) from one
    that does not see this drain file, ("bad", 0) when the counts are not whole numbers or do not add up, which
    never allows a restart, ("held", 0) while a restart would cut a request, and ("empty", n) once only ``n``
    phased builds' background proofs run, which hold no request, so a restart goes ahead and ends them.
    release-deploy.sh's idle_wait reads it the same way, in its own copy, because it is shell."""
    if not isinstance(status, dict):
        return "down", 0
    if "draining" not in status:
        return "old", 0
    if status["draining"] is not True:
        return "unseen", 0
    by = status.get("in_flight_by") if isinstance(status.get("in_flight_by"), dict) else {}
    proofs = by.get("proofs") if type(by.get("proofs")) is int else 0
    n = status.get("in_flight")
    adds_up = not by or (all(type(v) is int and v >= 0 for v in by.values()) and sum(by.values()) == n)
    if not adds_up or type(n) is not int or n < 0:
        return "bad", 0
    # with in_flight_by the serve counts what holds a restart; busy is its op lock, which an agent's op holds
    # too, so it is read only from a serve that does not split the count
    if 0 <= proofs == n and (by or not status.get("busy")):
        return "empty", proofs
    return "held", 0


def draining(workdir) -> bool:
    """Is a live release draining this serve: its drain file stands in ``workdir`` (None: no workdir), or its
    personal front drains (:func:`front_note`)?"""
    return _front_began is not None or (workdir is not None and file_stands(workdir))


def file_stands(workdir: str) -> bool:
    """Does a live release's drain file stand for this serve, so its restart hands its pending runs over? A stale
    file is deleted, and said so in the log."""
    p = path(workdir)
    try:
        st = os.stat(p)
    except FileNotFoundError:
        return False
    except OSError as e:                        # unreadable: no release can be told apart from it
        print(f"[serve] drain file {p} ignored: {e}", file=sys.stderr, flush=True)
        return False
    why = _stale(p, st)
    if why is None:
        return True
    if unlink_if_same(p, st):
        return True                             # a release's fresh file replaced it meanwhile
    print(f"[serve] drain file {p} ignored and deleted: {why}", file=sys.stderr, flush=True)
    return False


def unlink_if_same(p: str, st) -> bool:
    """Delete the file ``st`` described (a stale one, or a release's own at its end), never another
    release's that replaced it since: move the name aside, and put it back if it is not the file
    ``st`` described. -> True when such a fresh file stands."""
    aside = f"{p}.stale-{os.getpid()}-{threading.get_ident()}"
    try:
        os.rename(p, aside)
    except FileNotFoundError:
        return False
    except OSError:
        return os.path.exists(p)
    try:
        # not statkey.from_stat: the rename above moves the file's ctime, so it would never match
        now = os.stat(aside)
        if (now.st_ino, now.st_dev, now.st_mtime_ns) != (st.st_ino, st.st_dev, st.st_mtime_ns):
            os.rename(aside, p)              # a release wrote a new one meanwhile: it stands
            return True
        os.unlink(aside)
    except OSError:
        pass
    return os.path.exists(p)


def _stale(p: str, st) -> "str | None":
    """Why the drain file at ``p`` belongs to no live release, or None."""
    age = time.time() - st.st_mtime
    if age > STALE_S:
        return f"it is {age:.0f} s old (a release drains for at most {STALE_S} s)"
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            fields = f.read(200).split()
    except OSError:
        return None
    if len(fields) >= 2 and _DIGITS.fullmatch(fields[1]) and int(fields[1]) > 0:
        try:
            os.kill(int(fields[1]), 0)
        except ProcessLookupError:
            return f"its writer, pid {fields[1]}, is gone"
        except OSError:
            pass                                # alive under another user, or not ours to ask
    return None


_DIGITS = re.compile(r"[0-9]+")         # str.isdigit takes "²", which int() refuses


def since(workdir: str) -> "float | None":
    """Seconds since this drain began (the front's note, or the file's ``<epoch>``, else its mtime), or None while
    the serve is not draining."""
    if _front_began is not None:
        return max(0.0, time.time() - _front_began)
    if not file_stands(workdir):
        return None
    p = path(workdir)
    try:
        began = os.stat(p).st_mtime
        with open(p, encoding="utf-8", errors="replace") as f:
            fields = f.read(200).split()
        if fields and _DIGITS.fullmatch(fields[0]):
            began = int(fields[0])
    except OSError:
        return 0.0
    return max(0.0, time.time() - began)


def agents_cut(workdir: str) -> bool:
    """Has this drain outlived AGENT_GRACE_S, so an agent's work stops and none starts?"""
    s = since(workdir)
    return s is not None and s >= AGENT_GRACE_S


def is_person(actor) -> bool:
    """A person at their page, whose requests a drain waits for (principal.resolve_actor)."""
    return str(actor or "").startswith("human:")


def clear(workdir: str) -> None:
    """At the serve's start: a drain belongs to the process it was meant to stop."""
    try:
        os.unlink(path(workdir))
    except FileNotFoundError:
        pass
    except OSError as e:                        # never stop a serve from starting
        print(f"[serve] drain file {path(workdir)} not removed at start: {e}", file=sys.stderr, flush=True)


# What a drain still answers, besides each op's read forms (kernel_marks.reads): the MCP tools that are no op
# and only read, and the cancels, which only shorten a drain. An MCP tool that is an op is judged as its op
# (mcp_binding.tool_op), so run {dry_run: true} is sassrun's dry run.
_MCP_READS = frozenset({"status", "help", "get_page", "get_version", "list_kernels", "artifact_slice",
                        "patches", "page_settings"})
_CANCELS = frozenset({"cancel", "gpu_queue_cancel", "compileiq_cancel"})
# The read forms kernel_marks does not list, because they mark no kernel either way: retention's policy,
# log and dry run, the MCP settings tool with nothing to change, and the workspaces listing
_READ_FORMS = {"retention": lambda body: body.get("dry_run") is not False,
               "settings": lambda body: not {"retention", "sched_default"} & set(body),
               "workspaces": lambda body: not {"remove", "erase", "prepare", "ttl_hours", "max_mib",
                                                 "results_hours"} & set(body)}
# What an agent may still send past the grace, when nothing counts its requests: a pending run's collect, so
# a run that finished is not lost, and a cancel, which only shortens the drain
_AGENT_PAST_GRACE = frozenset({"run_status", "run_result"}) | _CANCELS
# The ops kernel_marks counts as reads, because they mark no kernel, that a drain still refuses: a delete,
# and the Inline SASS block optimizer. That one keeps no file of its own, but it runs kbox_reschedule's
# engine (nvdisasm, the plan up to three times, the assembler for a rename) on the kernel's whole SASS,
# and nothing proves that this writes and starts nothing; a drain passes only an op that provably
# computes and returns
_NOT_READS = frozenset({"kernel_delete", "artifact_delete", "inline_sass_optimize"})
# The body of a request too large for the personal front to read (people.py: PARSE_MAX_BYTES), which passes judges
# as the costliest its op allows: only what passes whatever its body says passes.
UNREAD = object()


def passes(op: str, body=None) -> bool:
    """Does a release's drain let this request start? The one judgement of the HTTP door, the MCP door and
    dispatch: a read (kernel_marks.reads, _READ_FORMS, _MCP_READS), a collect (run_status and run_result, which
    are reads, and a phased build's upgrade, so a result is not lost to the restart) and a cancel pass, and
    what _NOT_READS lists (a delete, the block optimizer) never does. ``op`` is an /api op or an MCP tool
    mapped to its op. ``body`` None is the HTTP door before it reads the body: an op with any read form
    passes, for dispatch to judge with the body. ``body`` UNREAD is one the personal front did not read,
    which is work unless the op passes whatever its body says."""
    from .dispatch import _UPGRADE_OPS
    from . import kernel_marks as km
    if op.startswith("/"):
        # a plain POST route (handler.py:_POST_BODY_ROUTES): its write takes milliseconds and is atomic, so it
        # is counted while it runs and the restart waits for it; refusing it broke the page (drain3 r1)
        return True
    if op in _NOT_READS:
        return False
    if op in _MCP_READS or op in _CANCELS or op in _UPGRADE_OPS:
        return True
    if body is UNREAD:
        return False
    form = _READ_FORMS.get(op)
    if body is None:
        from .op_schemas import OP_SCHEMAS
        keys = (OP_SCHEMAS.get(op) or {}).get("request") or {}
        return (form is not None or op in km.READS or op in km._NO_WRITE_OF
                or any(k in keys for k in km._NO_WRITE))
    if form is not None and isinstance(body, dict) and form(body):
        return True
    return km.reads(op, body)


def refuses_now(workdir: str, op: str, body=None, person: bool = True) -> bool:
    """Does a release's drain refuse this new request now? A person's, and an agent's inside the grace, which
    are counted: all but what :func:`passes`. An agent's past the grace: all but _AGENT_PAST_GRACE."""
    if not draining(workdir):
        return False
    if not person and agents_cut(workdir):
        return op not in _AGENT_PAST_GRACE
    return not passes(op, body)


def refusal() -> dict:
    """The 503 a new op meets while the serve drains (HTTP adds Retry-After)."""
    return {"ok": False, "stage": "draining", "code": "serve_draining", "retry_after_s": RETRY_AFTER_S,
            "error": "The serve is restarting for a release; nothing was started. Send it again in "
                     f"about {RETRY_AFTER_S} s."}


class InFlight:
    """How many dispatches run now, every transport's and the serve's own, and MCP calls, whose tool
    may dispatch several ops one after another (status ``in_flight``): ``people``, a person's, and
    ``n``, everyone's."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.n = 0
        self.people = 0
        #: called, outside the lock, as each dispatch starts (the serve's: zygote.back_off); never raises
        self.on_enter = None

    @contextlib.contextmanager
    def held(self, person: bool = False):
        self.enter(person)
        try:
            yield
        finally:
            self.leave(person)

    def enter(self, person: bool = False) -> None:
        with self._lock:
            self.n += 1
            self.people += bool(person)
        if self.on_enter is not None:
            with contextlib.suppress(Exception):
                self.on_enter()

    def leave(self, person: bool = False) -> None:
        with self._lock:
            self.n -= 1
            self.people -= bool(person)

    def held_for(self, workdir: str) -> int:
        """What a release waits for: everyone's, or only a person's once the drain outlived
        AGENT_GRACE_S (the restart ends an agent's)."""
        return self.people if agents_cut(workdir) else self.n
