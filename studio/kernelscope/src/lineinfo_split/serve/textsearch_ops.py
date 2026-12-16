"""kernel_text_search {q, kernels}: which of the kernels ``kernels`` have source files that hold ``q``, with each
matching line (docs/KERNEL_TEXT_SEARCH.md). The page's kernel search asks it about the kernels its list shows, and
list_kernels' ``contains`` asks it about the rows that tool lists.

The scan runs in this serve's searcher, a process of its own (lineinfo_split.textsearch) that the first query starts
and that ends after two minutes without one. The serve process only hands the query on and waits for the answer, so
the scan costs it no CPU, and the searcher's idle priority and its own backing off keep the scan off CPUs anyone
else wants. One searcher serves the whole serve and answers one query at a time: a newer query, from the page or an
agent, stops the older one, which answers ``superseded``.

What a person can find is what their page can open: the searcher reads the names through the reader the page's open
of a kernel uses, in this serve's own data dir, and a person's serve sees no other person's files at all
(person_view.py).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import select
import subprocess
import threading
from rsi_core import forksafe
import time
from typing import Optional, Tuple

from .. import textsearch
from .validate import refuse, unknown_keys

KERNEL_TEXT_SEARCH_KEYS = frozenset({"q", "kernels"})

# How long past the searcher's own time cap (textsearch.WALL_S) a query waits for its answer, and how long it waits
# to hand the query over. Either one passing answers that query "search_timeout" and leaves the searcher be: at idle
# priority on a busy box it may get no CPU for a while, and stopping it would throw away the text it holds. A query
# line cut partway (one past the pipe's 64 KiB, to a searcher that got no CPU) is finished in the background, since
# half a line would run into the next query's. Only a searcher that has neither answered nor been seen to read a
# query line for STUCK_S while a query waits, or that takes no more of a cut line within STUCK_S, is stopped.
GRACE_S = 5.0
HANDOVER_S = 5.0
STUCK_S = 300.0
RETRY_MIN_S = 1.0                  # a query asks a new searcher again only with at least this much of its time left
_WRITE_CHUNK = 1 << 16             # bytes written to the query pipe at a time: its default size

# the codes of the answers that are no answer, and the HTTP status each goes out with
_STATUS = {"superseded": 409, "bad_request": 400, "search_timeout": 503, "searcher_ended": 503,
           "store_unreadable": 500, "search_failed": 500}


class Searcher:
    """This serve's searcher process for one data dir, started on demand, and the queries waiting on it."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self._lock = threading.Lock()          # the process and the table of waiting queries
        self._handover = threading.Lock()      # one query on the pipe at a time
        self._proc: Optional[subprocess.Popen] = None
        self._waiting: dict = {}               # query id -> [process, Event, answer]
        self._last_id = 0
        self._heard = time.monotonic()         # when the searcher last said anything
        self.priority: Optional[dict] = None   # what the searcher reported it set on itself

    def _start(self) -> subprocess.Popen:
        """A new searcher, started from this serve's interpreter with its import path (as zygote._ExecParent
        starts its parent), and the thread that reads its answers."""
        from multiprocessing import spawn
        spec = json.dumps({"path": list(__import__("sys").path), "data_dir": self.data_dir})
        code = ("import json, sys; spec = json.loads(sys.argv[1]); sys.path[:] = spec['path']; "
                "from lineinfo_split.textsearch import main; main(spec['data_dir'])")
        proc = subprocess.Popen([spawn.get_executable(), "-I", "-B", "-c", code, spec],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                close_fds=True)
        # the query pipe keeps its default size: every person's serve runs as one user, whose pipes share one quota
        # (fs.pipe-user-pages-soft), and the searcher reads a long query in as it arrives
        os.set_blocking(proc.stdin.fileno(), False)
        proc.pipe_size = _pipe_size(proc.stdin.fileno())
        threading.Thread(target=self._read_answers, args=(proc,), daemon=True,
                         name="kscope-textsearch-answers").start()
        return proc

    def _read_answers(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            self._heard = time.monotonic()
            try:
                answer = json.loads(line)
            except ValueError:
                continue
            if not isinstance(answer, dict):
                continue
            if answer.get("ready"):
                self.priority = answer.get("priority")
                continue
            with self._lock:
                wait = self._waiting.pop(answer.get("id"), None)
            if wait is not None:
                wait[2] = answer
                wait[1].set()
        # the searcher ended: on its own after its idle time, or stopped. Its queries get no answer from it, and
        # its pipes close here, so no ended searcher holds a descriptor of the serve's.
        proc.ended = True
        try:
            proc.wait(timeout=GRACE_S)
        except subprocess.TimeoutExpired:          # its output closed but it lives on: this serve stops it
            proc.stopped = True
            proc.kill()
            proc.wait()
        with self._handover:                   # never under a query's write
            for pipe in (proc.stdin, proc.stdout):
                with contextlib.suppress(OSError, ValueError):
                    pipe.close()
        with self._lock:
            if self._proc is proc:
                self._proc = None
            gone = [k for k, w in self._waiting.items() if w[0] is proc]
            ended = [self._waiting.pop(k) for k in gone]
        for wait in ended:
            wait[2] = _ended(proc)
            wait[1].set()

    def _stop(self, proc: subprocess.Popen) -> None:
        """End a searcher this serve gave up on (a cut handover, or silence past STUCK_S). Its queries answer
        search_timeout, not searcher_ended, so none is asked again of a new one: the box gave it no time."""
        proc.stopped = True
        with self._lock:
            if self._proc is proc:
                self._proc = None
        if proc.poll() is None:
            proc.kill()

    def search(self, q: str, names: list, wall_s: float = textsearch.WALL_S) -> dict:
        """The searcher's answer to one query, or an answer with ``ok`` false and a ``code`` saying why not, within
        HANDOVER_S + ``wall_s`` + GRACE_S. A query whose searcher ended on its own before it answered (its idle exit
        raced the query, or it died) is asked once more, of a new searcher, in the time it has left, unless a newer
        query was asked meanwhile: that one is what the person or agent wants now, and the old one would supersede
        it."""
        end = time.monotonic() + HANDOVER_S + wall_s + GRACE_S
        answer, qid = self._ask(q, names, wall_s, end)
        left = end - time.monotonic()
        if answer.get("code") == "searcher_ended" and left >= RETRY_MIN_S:
            again = self._ask(q, names, min(wall_s, left / 2), end, after=qid)
            if again is not None:
                answer = again[0]
        return answer

    def _ask(self, q: str, names: list, wall_s: float, end: float, after: Optional[int] = None):
        """One handover of the query and the wait for its answer, all by ``end``: ``(answer, query id)``, the id None
        when the pipe never came free. The query takes its id only once it holds the pipe, so ids reach the searcher
        in the order it reads them: the newest query is the last on the pipe. With ``after``, the id of this query's
        first try, None when a newer query has an id since, checked in that same step, so no query comes between the
        check and this try's line."""
        # the wait for the pipe, behind another query's handover included, counts against this one's handover time
        until = min(time.monotonic() + HANDOVER_S, end)
        if not self._handover.acquire(timeout=max(0.0, until - time.monotonic())):
            return _timed_out(), None
        finishing = False
        try:
            with self._lock:
                if after is not None and self._last_id != after:
                    return None
                if self._proc is None or not _alive(self._proc):
                    self._proc = self._start()
                    self._heard = time.monotonic()
                proc = self._proc
                self._last_id += 1
                qid = self._last_id
                wait = self._waiting[qid] = [proc, threading.Event(), None]
            line = json.dumps({"id": qid, "q": q, "names": names, "wall_s": wall_s},
                              separators=(",", ":")).encode("utf-8") + b"\n"
            written, gone = 0, False
            if not proc.stdin.closed:              # the reader closes it once the searcher ended
                # bytes a query's own write leaves in the pipe's buffer are not heard from the searcher, as it may
                # have read none of them; but a write past the pipe's whole size went in only as the searcher read
                size = getattr(proc, "pipe_size", None)
                written, gone = _write_all(proc.stdin.fileno(), line, until, heard_after=size or 0,
                                           on_progress=self._note_heard if size else None)
                if 0 < written < len(line) and not gone:
                    threading.Thread(target=self._finish_handover, args=(proc, line[written:]),
                                     name="textsearch-handover", daemon=True).start()
                    finishing = True               # the thread holds the pipe until the line is whole
        finally:
            if not finishing:
                self._handover.release()
        if written == len(line) and wait[1].wait(max(0.0, min(wall_s + GRACE_S, end - time.monotonic()))):
            return wait[2], qid
        with self._lock:
            self._waiting.pop(qid, None)
        if gone:
            proc.ended = True
        if written < len(line) and not _alive(proc):
            return _ended(proc), qid
        if time.monotonic() - self._heard > STUCK_S:
            self._stop(proc)
        return _timed_out(), qid

    def _note_heard(self) -> None:
        """A write went in that only the searcher's reading made room for (the background finisher's, into a pipe
        that was full, or a query's own past the pipe's whole size): it runs, as much as when it answers."""
        self._heard = time.monotonic()

    def _finish_handover(self, proc: subprocess.Popen, rest: bytes) -> None:
        """Write the rest of a query line whose handover ran out of time, holding the pipe meanwhile, so the next
        query's line starts on a line of its own and the searcher keeps the text it holds. Its query has answered
        search_timeout already, so the searcher's answer to it finds no one waiting and is dropped. A searcher that
        takes none of it for STUCK_S is stopped; one that ended meanwhile (the pipe broke) is left as it ended, so its
        other queries are asked again of a new one."""
        try:
            if proc.stdin.closed:
                return
            done, gone = _write_all(proc.stdin.fileno(), rest, time.monotonic() + STUCK_S, idle_s=STUCK_S,
                                    on_progress=self._note_heard)
            if gone:
                proc.ended = True
            elif done < len(rest):
                self._stop(proc)
        finally:
            self._handover.release()

    def close(self) -> None:
        """Stop the searcher (tests; a serve's own end closes its pipe, which ends it)."""
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.stopped = True
            proc.kill()
            proc.wait()


def _alive(proc: subprocess.Popen) -> bool:
    """Whether ``proc`` may still answer: not reaped, and its end not yet seen. Its output closing or a write to it
    breaking the pipe marks it ``ended``, since poll() says None while the reader thread waits on it."""
    return proc.poll() is None and not getattr(proc, "ended", False)


def _ended(proc: subprocess.Popen) -> dict:
    """The answer of a query whose searcher ended before it answered: searcher_ended when it ended on its own (its
    idle exit raced the query, or it died), which Searcher.search asks once more of a new one, else search_timeout."""
    if getattr(proc, "stopped", False):
        return _timed_out()
    return {"ok": False, "code": "searcher_ended", "error": "the searcher ended before it answered"}


def _timed_out() -> dict:
    return {"ok": False, "code": "search_timeout",
            "error": "the search got no CPU in time: the box is busy, so ask again later"}


def _write_all(fd: int, data: bytes, deadline: float, idle_s: Optional[float] = None,
               on_progress=None, heard_after: int = 0) -> Tuple[int, bool]:
    """Write ``data`` to the non-blocking pipe ``fd`` by ``deadline``, which each write that makes progress moves to
    at least ``idle_s`` from then when given, calling ``on_progress`` after each that takes the bytes written past
    ``heard_after``. Returns the bytes written, fewer than
    ``len(data)`` when the reader took too long or is gone, and whether it is gone: only a broken pipe says so. It
    waits with poll(), since select() refuses a descriptor past 1023 and a long-lived serve holds more than that."""
    done = 0
    poller = select.poll()
    poller.register(fd, select.POLLOUT)
    while done < len(data):
        left = deadline - time.monotonic()
        if left <= 0:
            break
        if not poller.poll(max(1, math.ceil(left * 1000))):
            continue
        try:
            done += os.write(fd, data[done:done + _WRITE_CHUNK])
        except BlockingIOError:
            continue
        except BrokenPipeError:
            return done, True
        except OSError:
            return done, False
        if on_progress is not None and done > heard_after:
            on_progress()
        if idle_s is not None:
            deadline = max(deadline, time.monotonic() + idle_s)
    return done, False


def _pipe_size(fd: int) -> Optional[int]:
    """How many bytes the pipe ``fd`` holds: more written in one go went in only as its reader read. None when the
    kernel will not say, and then no write counts as hearing from the reader."""
    try:
        return fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ)
    except (AttributeError, OSError):
        return None


_SEARCHERS: dict = {}
_SEARCHERS_LOCK = forksafe.fresh(threading.Lock())


def searcher_for(data_dir: str) -> Searcher:
    """The searcher of the serve whose data dir is ``data_dir``."""
    key = os.path.realpath(data_dir)
    with _SEARCHERS_LOCK:
        s = _SEARCHERS.get(key)
        if s is None:
            s = _SEARCHERS[key] = Searcher(key)
        return s


def checked(q, names) -> Tuple[Optional[list], int, Optional[str]]:
    """``(names, left_out, None)``: each name once, in the order given, but those that are no kernel name of the
    store (items.family.kernel_ok), which name nothing to read and are counted in ``left_out``. Or ``(None, 0,
    why)`` for a query the searcher refuses."""
    why = textsearch.query_refusal(q, names)
    if why is not None:
        return None, 0, why
    from ..items import family
    unique = list(dict.fromkeys(names))
    kept = [n for n in unique if family.kernel_ok(n)]
    return kept, len(unique) - len(kept), None


def text_search(data_dir: str, q: str, names: list) -> Tuple[int, dict]:
    """``(status, answer)`` of one query: 200 and the searcher's answer, or the status its code goes out with."""
    names, left_out, why = checked(q, names)
    if why is not None:
        return refuse(400, "request", "bad_request", why)
    answer = searcher_for(data_dir).search(q, names) if names else \
        {"ok": True, "kernels": [], "searched": 0, "of": 0, "cut": False, "timed_out": False, "skipped": {}}
    answer.pop("id", None)
    if answer.get("ok") and left_out:
        answer["of"] += left_out
        answer["searched"] += left_out
        answer["skipped"] = dict(answer.get("skipped") or {})
        answer["skipped"]["unreadable"] = answer["skipped"].get("unreadable", 0) + left_out
    if answer.get("ok"):
        return 200, {"stage": "done", **answer}
    return _STATUS.get(answer.get("code"), 500), {"stage": "request", **answer}


def _op_kernel_text_search(cfg, body: dict) -> Tuple[int, dict]:
    """Which of ``kernels`` (kernel names, in the order to list them) have a source file holding ``q``, at least 3
    characters matched ignoring ASCII case: the first 50 such kernels, each with up to 3 matching lines and a count
    of the rest, read at idle priority within a few seconds. ``cut`` says more kernels match, ``timed_out`` that the
    time ran out after ``searched`` of ``of`` kernels."""
    err = unknown_keys(body, KERNEL_TEXT_SEARCH_KEYS, "kernel_text_search")
    if err is not None:
        return err
    return text_search(cfg.data_dir, body.get("q"), body.get("kernels"))
