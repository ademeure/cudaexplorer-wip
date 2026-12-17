"""The in-flight journal of the GPU runs KernelBox holds for this process, and the follow loops of
a blocking GPU verb whose reply was pending (_follow_pending for call, _follow_pending_once for
call_once). rsi_core.mcp calls it through the module and re-exports its public names.

This module reads every transport name it needs (dispatch, call_async, the relay, the budget
clock, the client's identity), and the time and os modules, through rsi_core.mcp when a function
runs. So a test's patch of one of them on rsi_core.mcp, or one kbox_client forwards there, reaches
the code here, as it did when this code was part of mcp. A name this module owns, such as
_PENDING_POLL_S or _wait_clock, has this one binding, and a test patches it here."""
from __future__ import annotations

import asyncio
import contextvars
import json
import re
import sys
import threading
from contextlib import contextmanager
from typing import Optional, Tuple

from ._mcp_error import KboxMcpError


# Follow only blocking GPU pending replies; batch_result itself also reports pending.
_PENDING_TOOLS = frozenset({"run_cubin", "run_cubin_batch", "run_harness",
                            "profile_cubin", "profile_cubin_batch"})
#: One batch_result long-poll's wait_s: KernelBox's cap on one wait
#: (batch_jobs.MAX_WAIT_S), well inside proxies' 60 s idle bounds.
_PENDING_POLL_S = 30.0
#: What one poll request may take beyond its wait_s: the reply's way back.
_PENDING_POLL_MARGIN_S = 30.0
#: KernelBox's words for an id it does not know (batch_jobs.UNKNOWN_SID_MSG)
_UNKNOWN_SID = "Unknown or inaccessible submission_id"
#: KernelBox's words for a run that ended and whose result it dropped, by its full table or its byte budget
#: (batch_jobs.RESULT_DROPPED): the run is over, so it is neither lost nor to be cancelled again
_DROPPED = "result was dropped"


def _pending_sid(tool: str, result) -> Optional[str]:
    if tool not in _PENDING_TOOLS or not isinstance(result, dict) \
            or result.get("pending") is not True:
        return None
    sid = result.get("submission_id")
    return sid if isinstance(sid, str) and sid else None


def _poll_wait_s(left: float) -> float:
    """A tenth of what is left, at most 1 s, so the reply lands before the caller's deadline."""
    return max(0.0, min(_PENDING_POLL_S, left - min(1.0, left / 10.0)))


#: A journal's reader makes ``<journal>`` + this before it stops the writer, to say it will hand
#: the writer's runs over to a later process (:func:`handing_over`).
HANDOVER_SUFFIX = ".handover"


def handing_over() -> bool:
    """Whether the reader of this process's journal said it hands the runs over: this process is
    about to be stopped, and its runs go on at KernelBox for whoever collects them by their
    recorded ids. A client that stops waiting then leaves its run alone, and the reader cancels
    the runs it does not hand over (:func:`cancel_journal`'s ``keep``)."""
    try:
        path = _journal_path()
    except KboxMcpError:
        return False
    return path is not None and mcp.os.path.exists(path + HANDOVER_SUFFIX)


def _batch_cancel_quiet(url: str, token: str, sid: str) -> None:
    """Cancel a pending run nobody follows, on its own connection outside the caller's budget;
    never raises (:func:`cancel_batch`). A run being handed over is left running."""
    if not handing_over():
        cancel_batch(sid, url=url, token=token, timeout_s=15.0)


#: The outcomes of :func:`_cancel_once` that mean KernelBox answered the cancel.
_ANSWERED = frozenset({"freed", "cancelled"})


def _cancel_once(sid: str, url: str, token: str, timeout_s: float) -> str:
    """One ``batch_cancel`` -> "freed" (KernelBox answered and said the run's GPU work had ended),
    "cancelled" (KernelBox answered: it ended the run, or the run had ended, but it did not say the
    GPU work had stopped, because a Modal call whose cancel was not accepted yet runs on, an older
    KernelBox never says, and a relayed cancel carries only whether it was answered), "gone"
    (KernelBox holds no run of that id for this client, or the run ended and KernelBox dropped its
    result) or "failed". The journal forgets the run on any answer, and keeps it when the cancel
    failed, so a later cancel tries again."""
    try:
        if url == _relay.RELAY_URL or _relay.relay_env():
            got = "cancelled" if _relay.relay_cancel(sid, timeout_s) else "failed"
        else:
            reply = asyncio.run(mcp.call_async(url, token, "batch_cancel",
                                               {"submission_id": sid}, timeout_s))
            got = "freed" if isinstance(reply, dict) and reply.get("freed") is True else "cancelled"
    except KboxMcpError as e:
        got = "gone" if _UNKNOWN_SID in str(e) or _DROPPED in str(e) else "failed"
    except BaseException:                          # noqa: BLE001 — a cancel never raises
        got = "failed"
    if got != "failed":
        _journal_done(sid)
    return got


def cancel_batch(sid: str, *, url: str, token: str, timeout_s: float = 15.0) -> bool:
    """One ``batch_cancel`` for the run ``sid`` on a connection of its own, outside any caller's
    budget -> whether KernelBox answered it (a run that had already ended answers too); never
    raises. A relayed worker has no connection of its own, so its cancel goes through the serve
    out of band (:func:`relay_cancel`), never behind a call in flight. It goes as the client this
    context sends as: on an event loop's thread it runs on a thread of its own, in this context."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _cancel_once(sid, url, token, timeout_s) in _ANSWERED
    box: dict = {}
    t = threading.Thread(target=contextvars.copy_context().run,
                         args=(lambda: box.update(got=_cancel_once(sid, url, token, timeout_s)),),
                         name="kbox-batch-cancel", daemon=True)
    t.start()
    t.join(timeout_s + _relay.RELAY_CANCEL_GRACE_S + 3.0)
    return box.get("got") in _ANSWERED


# ---- the in-flight journal: the GPU runs KernelBox holds for this process ----
#
# A run KernelBox queued for a process (a submitted batch, a blocking verb that answered pending) keeps
# a GPU busy until it ends or is cancelled, whether or not that process lives to collect it. So every
# such run is recorded here before anything waits for it, and forgotten only once KernelBox says it
# ended (run_ended) or answers its cancel. The record is this process's own (cancel_unfinished), and,
# when the process that started this one handed it a journal file (KBOX_MCP_JOURNAL), also a line in
# that file. The parent reads the file once this process is dead (cancel_journal) and cancels what it
# names over a connection of its own, so a SIGKILL never leaves a run waiting at KernelBox for
# nobody. The file holds no token: a run's credential is named by its fingerprint and found again
# among the reader's own configured credentials.
#
# One window is left. KernelBox makes a run's submission_id itself, and no KernelBox tool takes a key
# the client chose (submit_cubin_batch, batch_cancel and batch_status know a run only by that id), so
# a process killed after KernelBox took a run and before the reply naming it was recorded leaves a run
# nobody can name. The file therefore records each GPU verb as it goes out ("send") and closes that
# record once its reply is in ("sent", or the run's "open" record), and the reader reports a verb
# that was still on its way when its writer died as a run that may be left at KernelBox, so the
# window is never silent. Only a key KernelBox accepts from the client could close it.

#: The append-only file this process records its GPU runs in; set by the process that will kill it.
JOURNAL_ENV = "KBOX_MCP_JOURNAL"
JOURNAL_SCHEMA = "kbox-mcp/journal@1"
#: The words a GPU verb sent under a stopped label refuses with.
STOPPED_WORDS = "the run was cancelled before KernelBox ran it"
#: The tools whose reply names a batch KernelBox queued, by its submission_id.
_SUBMIT_TOOLS = frozenset({"submit_cubin_batch"})
#: The tools that start a GPU run: a stopped label sends none of them.
_RUN_TOOLS = _SUBMIT_TOOLS | _PENDING_TOOLS
#: The tools whose answer can say a recorded run ended, read by its submission_id.
_SETTLE_TOOLS = frozenset({"batch_result", "batch_status", "batch_cancel"})
#: The longest record a journal line holds; the reader reports a longer line rather than read it.
_JOURNAL_LINE_MAX = 64 << 10
#: How many unreadable lines one read names before it only counts the rest.
_JOURNAL_PROBLEMS_MAX = 50
_journal_lock = threading.Lock()
_journal_runs: dict = {}            # submission_id -> entry: the runs this process has at KernelBox
_journal_pid = [None]               # whose they are: a forked child starts with none
# (label, stopped) of the runs this context starts (journal_label)
_JOURNAL_LABEL: "contextvars.ContextVar[tuple]" = contextvars.ContextVar(
    "rsi_mcp_journal_label", default=(None, None))
# (client id, weight) a cancel of a recorded run is sent as: the headers the run went with
_SENT_AS: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar("rsi_mcp_sent_as",
                                                                             default=None)


# what hears of this context's pending runs (pending_watch)
_PENDING_WATCH: "contextvars.ContextVar" = contextvars.ContextVar("rsi_mcp_pending_watch",
                                                                  default=None)


@contextmanager
def pending_watch(heard):
    """``heard(sid, reply)`` gets every pending reply of a blocking GPU verb sent inside the block:
    the one that names its run, then each poll's. So a caller that waits inside one call still
    learns the run's submission_id and where it is. What ``heard`` raises is dropped."""
    tok = _PENDING_WATCH.set(heard)
    try:
        yield
    finally:
        _PENDING_WATCH.reset(tok)


@contextmanager
def journal_label(label: Optional[str], stopped=None):
    """Label the GPU runs this context starts inside the block (:func:`cancel_unfinished` picks by
    it). ``stopped`` is the caller's cancel token: once it answers True, a GPU verb sent in the block
    refuses before it goes out, and a run KernelBox took meanwhile is cancelled as it is recorded. A
    thread started inside the block starts unlabelled unless it enters the block itself."""
    tok = _JOURNAL_LABEL.set((label, stopped))
    try:
        yield
    finally:
        _JOURNAL_LABEL.reset(tok)


def journal_stopped() -> bool:
    """Whether this context's cancel token (:func:`journal_label`) says stop; a token that raises
    stops nothing."""
    stop = _JOURNAL_LABEL.get()[1]
    try:
        return bool(stop()) if stop is not None else False
    except Exception:                              # noqa: BLE001
        return False


def run_ended(tool: str, reply, *, batch: bool = True) -> bool:
    """Whether ``reply``, KernelBox's answer to ``tool`` about one run, says the run is over: the
    only answers that end a run in the in-flight journal, and the rule kbox_client's batch loop
    stops by. ``batch`` is True for a submitted batch and False for a blocking verb's pending run.
    batch_result ends a batch only with its envelope (a ``results`` list) and a pending run with
    any reply that decoded and is not pending; batch_status ends either only with
    ``terminal: true``; batch_cancel's answer always does (the run stopped, or had ended). A
    refusal, a reply that did not decode, a missing payload and a running state never do, so the
    run stays recorded and is cancelled."""
    if not isinstance(reply, dict) or isinstance(reply, mcp._Undecoded):
        return False
    if tool == "batch_status":
        return reply.get("terminal") is True
    if tool == "batch_cancel":
        return True
    if tool == "batch_result":
        if reply.get("pending") is True:
            return False
        return isinstance(reply.get("results"), list) if batch else True
    return False


def _label_matches(have: Optional[str], want: Optional[str]) -> bool:
    return want is None or have == want or (have or "").startswith(want + ":")


def _journal_entries() -> dict:
    """This process's recorded runs; caller holds _journal_lock. A forked child inherits its
    parent's table, whose runs are the parent's to cancel, so it starts with none."""
    if _journal_pid[0] != mcp.os.getpid():
        _journal_runs.clear()
        _journal_pid[0] = mcp.os.getpid()
    return _journal_runs


def _journal_path() -> Optional[str]:
    raw = mcp.os.environ.get("KBOX_MCP_JOURNAL", "").strip()
    if not raw:
        return None
    if not mcp.os.path.isabs(raw):
        raise KboxMcpError("mcp-config", f"{JOURNAL_ENV}={raw!r} is not an absolute path, so "
                               "this process cannot record the GPU runs it starts")
    return raw


def _journal_append(path: str, rec: dict, create: bool = True) -> None:
    """One record in one write, with a newline before it, so a record another writer left short
    stays a line of its own and never joins this one. A write the file took only part of raises,
    and its writer then treats the record as never made. ``create=False`` (the reader marking a
    run done) never makes a file that is gone."""
    line = ("\n" + json.dumps(rec, separators=(",", ":"), sort_keys=True)).encode("utf-8")
    if len(line) > _JOURNAL_LINE_MAX:
        raise OSError(f"the {len(line)}-byte record is longer than the {_JOURNAL_LINE_MAX} bytes "
                      "a journal line holds")
    flags = (mcp.os.O_WRONLY | mcp.os.O_APPEND | getattr(mcp.os, "O_CLOEXEC", 0)
             | (mcp.os.O_CREAT if create else 0))
    fd = mcp.os.open(path, flags, 0o600)
    try:
        n = mcp.os.write(fd, line)
    finally:
        mcp.os.close(fd)
    if n != len(line):
        raise OSError(f"the journal took {n} of the record's {len(line)} bytes")


def _journal_boundary() -> str:
    try:
        named = _bounds._active_spec()
    except KboxMcpError:
        return ""
    return named[0] if named is not None else ""


def _journal_sending(tool: str, url: str) -> Optional[str]:
    """Record in the journal file that the GPU verb ``tool`` is going out, before it goes -> the
    record's id for :func:`_journal_sent`, or None with no journal file. A verb the file cannot
    record is refused before it is sent, so KernelBox never takes a run the reader cannot know of."""
    path = _journal_path()
    if path is None:
        return None
    send = mcp.os.urandom(8).hex()
    try:
        _journal_append(path, {"journal": JOURNAL_SCHEMA, "event": "send", "send": send,
                               "tool": tool, "url": url, "pid": mcp.os.getpid(),
                               "t": round(mcp.time.time(), 3)})
    except OSError as e:
        raise KboxMcpError("mcp-config", f"the {tool} call was not sent: this process's "
                               f"in-flight journal could not record it ({e})") from None
    return send


def _journal_sent(send: Optional[str]) -> None:
    """Close the "send" record of a verb whose reply is in (or that failed): a run it started is
    recorded by now, or there is none."""
    if send is None:
        return
    try:
        path = _journal_path()
        if path is not None:
            _journal_append(path, {"journal": JOURNAL_SCHEMA, "event": "sent", "send": send,
                                   "pid": mcp.os.getpid(), "t": round(mcp.time.time(), 3)})
    except (OSError, KboxMcpError) as e:
        sys.stderr.write(f"rsi_core.mcp: the in-flight journal could not record that a call's "
                         f"reply came ({e}); its reader will report a run that may be left\n")


def _journal_opened(sid: str, kind: str, tool: str, url: str, token: str,
                    send: Optional[str] = None) -> None:
    """Record the run ``sid`` KernelBox took for this context, before anything waits for it. A run
    that cannot be recorded could outlive this process at KernelBox, so it is cancelled and the
    call refused; so is one whose label's token says stop."""
    label, _stop = _JOURNAL_LABEL.get()
    client = mcp.client_identity()[0]
    rec = {"journal": JOURNAL_SCHEMA, "event": "open", "sid": sid, "kind": kind, "tool": tool,
           "url": url, "boundary": _journal_boundary(), "agent": mcp.token_fingerprint(token),
           "client": client, "label": label,
           "weight": (_SENT_AS.get() or mcp._USER_CLIENT.get())[1],
           "pid": mcp.os.getpid(), "t": round(mcp.time.time(), 3)}
    if send is not None:
        rec["send"] = send
    with _journal_lock:
        _journal_entries()[sid] = dict(rec, token=token)   # the token stays in this process
    try:
        path = _journal_path()
        if path is not None:
            _journal_append(path, rec)
    except (OSError, KboxMcpError) as e:
        cancel_batch(sid, url=url, token=token)
        raise KboxMcpError("mcp-config", f"the {tool} run (submission_id {sid}) could not "
                               f"be recorded in this process's in-flight journal ({e}), so it was "
                               "cancelled: a run nothing records could outlive this process at "
                               "KernelBox") from None
    if journal_stopped():
        cancel_batch(sid, url=url, token=token)
        raise KboxMcpError("mcp-tool", STOPPED_WORDS)


def _journal_done(sid: str) -> None:
    """Forget a run KernelBox said ended (or answered the cancel of). A file that cannot take the
    line keeps naming the run, so its reader sends one cancel too many, which KernelBox answers."""
    with _journal_lock:
        rec = _journal_entries().pop(sid, None)
    if rec is None:
        return
    try:
        path = _journal_path()
        if path is not None:
            _journal_append(path, {"journal": JOURNAL_SCHEMA, "event": "done", "sid": sid,
                                   "pid": mcp.os.getpid(), "t": round(mcp.time.time(), 3)})
    except (OSError, KboxMcpError) as e:
        sys.stderr.write(f"rsi_core.mcp: the in-flight journal could not record that run {sid} "
                         f"ended ({e}); its reader will cancel it once more\n")


def hand_off_run(sid: str) -> Optional[dict]:
    """Give the recorded run ``sid`` to another process, which collects it as
    :func:`collecting_handed` allows -> its journal record, which holds no token, or None when
    this process records no such run or one only a person's page can reach. The run leaves this
    process's own records, so nothing this process does at its end cancels it, but its journal file
    keeps naming it until the collector has taken it over (:func:`taken_over`): a process killed
    before then has its run cancelled, or handed over, from the file like any other (a serve's
    follow job, serve/run_follow.py)."""
    with _journal_lock:
        rec = _journal_entries().get(sid)
        if rec is None or rec["url"] == _relay.RELAY_URL:
            return None
        _journal_entries().pop(sid, None)
    return {k: v for k, v in rec.items() if k != "token"}


def taken_over(path: str, sid: str) -> bool:
    """The collector of run ``sid``, which the process whose journal file is ``path`` handed off
    (:func:`hand_off_run`), now holds it: the file marks it done, so a later read of the file
    cancels nothing of it. False when the file could not take the line; a read of it then cancels
    the run once, which KernelBox answers."""
    try:
        _journal_append(path, {"journal": JOURNAL_SCHEMA, "event": "done", "sid": sid,
                               "pid": mcp.os.getpid(), "t": round(mcp.time.time(), 3)},
                        create=False)
    except OSError:
        return False
    return True


def _journal_settled(tool: str, args, result, token: str) -> None:
    """Forget a recorded run that ``result`` says ended (:func:`run_ended`), when KernelBox gave
    that answer to the client and token the run went with: an answer to another client, or a
    refusal, says nothing about this client's run."""
    sid = args.get("submission_id") if isinstance(args, dict) else None
    if not isinstance(sid, str):
        return
    with _journal_lock:
        rec = _journal_entries().get(sid)
    if rec is None or rec["client"] != mcp.client_identity()[0] \
            or rec["agent"] != mcp.token_fingerprint(token):
        return
    if run_ended(tool, result, batch=rec["kind"] == "batch"):
        _journal_done(sid)


def _journal_reply(tool: str, args, reply, url: str, token: str, send: Optional[str]) -> Optional[str]:
    """Record what ``reply`` (None for a reply that is not a structured answer) says of a run,
    before anything waits for it: a pending or a submit reply opens the run it names, whose id this
    returns, and a settle tool's reply may say a recorded run ended. call() and call_once() both
    record through here."""
    sid, kind = _pending_sid(tool, reply), "pending"
    if sid is None and tool in _SUBMIT_TOOLS and isinstance(reply, dict) \
            and isinstance(reply.get("submission_id"), str) and reply["submission_id"]:
        sid, kind = reply["submission_id"], "batch"
    if sid is not None:
        _journal_opened(sid, kind, tool, url, token, send=send)
    elif tool in _SETTLE_TOOLS and reply is not None:
        _journal_settled(tool, args, reply, token)
    return sid


def _sent_as(rec: dict) -> tuple:
    return (rec["client"], rec.get("weight"))


def _cancel_records(rows: list, timeout_s: float) -> dict:
    """``batch_cancel`` for each ``(record, url, token)``, side by side, each as the client its run
    went as, all within ``timeout_s`` -> sid -> :func:`_cancel_once`'s outcome. A cancel still out
    at the end counts as failed."""
    got: dict = {}

    def one(rec, url, token):
        tok = _SENT_AS.set(_sent_as(rec))
        try:
            got[rec["sid"]] = _cancel_once(rec["sid"], url, token, timeout_s)
        finally:
            _SENT_AS.reset(tok)
    threads = [threading.Thread(target=one, args=row, name="kbox-batch-cancel", daemon=True)
               for row in rows]
    for t in threads:
        t.start()
    # past its deadline a cancel may still be closing its connection: a little slack, so an
    # answered cancel is not counted as failed
    relayed_rows = any(url == _relay.RELAY_URL for _r, url, _t in rows)
    end = (mcp.time.monotonic() + timeout_s
           + (_relay.RELAY_CANCEL_GRACE_S + 1.0 if relayed_rows else 0.5))
    for t in threads:
        t.join(max(0.0, end - mcp.time.monotonic()))
    return {rec["sid"]: got.get(rec["sid"], "failed") for rec, _u, _t in rows}


def _cancel_recorded(pick, timeout_s: float) -> Tuple[list, dict]:
    """Cancel every recorded run ``pick(record)`` chooses -> (the records, sid -> outcome)."""
    with _journal_lock:
        rows = [(r, r["url"], r["token"]) for r in _journal_entries().values() if pick(r)]
    return [r for r, _u, _t in rows], _cancel_records(rows, timeout_s)


def cancel_unfinished(label: Optional[str] = None, timeout_s: float = 5.0,
                      freed: Optional[list] = None) -> list:
    """Send ``batch_cancel`` for every run this process has at KernelBox (with ``label``, only that
    label's and those under ``label:``), side by side, within about ``timeout_s`` -> the ids
    KernelBox answered. Those whose GPU work KernelBox said had ended also go on ``freed``. A run
    whose cancel failed stays recorded, so a later cancel tries again."""
    recs, got = _cancel_recorded(lambda r: _label_matches(r.get("label"), label), timeout_s)
    if freed is not None:
        freed += [r["sid"] for r in recs if got[r["sid"]] == "freed"]
    return [r["sid"] for r in recs if got[r["sid"]] in _ANSWERED]


def cancel_labels(labels, timeout_s: float = 5.0) -> dict:
    """:func:`cancel_unfinished` for the runs of every label in ``labels`` at once ->
    ``{"cancelled": [ids KernelBox answered], "left": {label: [ids still recorded]}}``. A run left
    is one whose cancel failed: it stays recorded, so the next call tries it again."""
    want = set(labels)
    recs, got = _cancel_recorded(lambda r: r.get("label") in want, timeout_s)
    left: dict = {}
    for r in recs:
        if got[r["sid"]] == "failed":
            left.setdefault(r.get("label"), []).append(r["sid"])
    return {"cancelled": [r["sid"] for r in recs if got[r["sid"]] in _ANSWERED], "left": left}


def _journal_record_problem(rec) -> Optional[str]:
    if not isinstance(rec, dict) or rec.get("journal") != JOURNAL_SCHEMA:
        return f"is not a {JOURNAL_SCHEMA} record"
    event = rec.get("event")
    if event in ("send", "sent"):
        send = rec.get("send")
        if not isinstance(send, str) or not send or len(send) > 64:
            return f"is a {event} record without its id"
        if event == "send" and not (isinstance(rec.get("tool"), str)
                                    and isinstance(rec.get("url"), str)):
            return "is a send record without its tool and url"
        return None
    sid = rec.get("sid")
    if not isinstance(sid, str) or not sid or len(sid) > 256:
        return "names no submission_id"
    if event == "done":
        return None
    if event != "open":
        return f"has an unknown event {event!r}"
    if rec.get("kind") not in ("batch", "pending"):
        return f"records run {sid} with an unknown kind {rec.get('kind')!r}"
    for key in ("url", "agent", "client", "tool"):
        if not isinstance(rec.get(key), str) or not rec[key]:
            return f"records run {sid} without its {key}"
    weight = rec.get("weight")
    if weight is not None and (isinstance(weight, bool) or not isinstance(weight, int)):
        return f"records run {sid} with a weight that is not a whole number"
    if not isinstance(rec.get("boundary"), str):
        return f"records run {sid} without its boundary"
    return None


def read_journal(path: str) -> Tuple[list, list]:
    """``(open records, problems)``: the runs the journal at ``path`` names and never saw end, in
    the order they started, and words for each line it could not read (reported, never skipped
    quietly; its neighbours are still read) and for each GPU verb that was still on its way when
    the writer stopped. It reads the whole file a line at a time and keeps only what is still
    open, so a long journal costs no more memory than its open runs. A journal that does not exist
    names no run: its writer never recorded one."""
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return [], []
    except OSError as e:
        return [], [f"the in-flight journal {path} could not be read ({e}), so the runs it names "
                    "were not cancelled"]
    runs: dict = {}
    sending: dict = {}
    problems: list = []
    bad = 0

    def problem(words: str) -> None:
        nonlocal bad
        bad += 1
        if bad <= _JOURNAL_PROBLEMS_MAX:
            problems.append(words)
    n = 0
    try:
        with f:
            while True:
                raw = f.readline(_JOURNAL_LINE_MAX + 1)
                if not raw:
                    break
                n += 1
                if len(raw) > _JOURNAL_LINE_MAX:
                    while raw and not raw.endswith(b"\n"):   # the rest of the long line
                        raw = f.readline(_JOURNAL_LINE_MAX + 1)
                    problem(f"line {n} of the in-flight journal {path} is longer than "
                            f"{_JOURNAL_LINE_MAX} bytes, so a run it named may still be at "
                            "KernelBox")
                    continue
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    problem(f"line {n} of the in-flight journal {path} is not JSON, so a run it "
                            "named may still be at KernelBox")
                    continue
                why = _journal_record_problem(rec)
                if why is not None:
                    problem(f"line {n} of the in-flight journal {path} {why}")
                    continue
                event = rec["event"]
                if event == "send":
                    sending[rec["send"]] = rec
                elif event == "sent":
                    sending.pop(rec["send"], None)
                elif event == "open":
                    runs[rec["sid"]] = rec
                    if isinstance(rec.get("send"), str):
                        sending.pop(rec["send"], None)
                else:
                    runs.pop(rec["sid"], None)
    except OSError as e:
        problem(f"the in-flight journal {path} could not be read past line {n} ({e}), so a run "
                "it named after that may still be at KernelBox")
    if bad > _JOURNAL_PROBLEMS_MAX:
        problems.append(f"... and {bad - _JOURNAL_PROBLEMS_MAX} more unreadable lines in the "
                        f"in-flight journal {path}")
    for rec in sending.values():
        problems.append(f"process pid={rec.get('pid')} stopped while its {rec['tool']} call to "
                        f"{mcp.redact_urls(rec['url'])} was on its way, so KernelBox may hold a "
                        "run for it whose submission_id it never recorded; that run could not be "
                        "cancelled and ends at its own timeout")
    return list(runs.values()), problems


def _journal_credential(rec: dict) -> Tuple[Optional[Tuple[str, str]], Optional[str]]:
    """``((url, token), None)``: the credential among this process's configured ones whose URL is
    the one ``rec``'s run went to and whose fingerprint is the one it went with, or ``(None,
    why)``. A token rotated since the run was sent matches none, since the file never holds it."""
    url, sid = rec["url"], rec["sid"]
    if url == _relay.RELAY_URL:
        return None, (f"run {sid} went to a person's own KernelBox through their page, which only "
                      "that page can cancel")
    for got_url, token in _bounds._configured_credentials():
        if got_url == url and mcp.token_fingerprint(token) == rec["agent"]:
            return (got_url, token), None
    return None, (f"no KernelBox credential of this process matches the one run {sid} was sent "
                  f"with (at {mcp.redact_urls(url)}), so it was not cancelled and may still run "
                  "there")


@contextmanager
def collecting_handed(rec: dict):
    """Inside the block this context is the client of the run ``rec`` records (a journal record an
    earlier process stored when it handed the run over): its calls go as the client the run went
    as, and the run is recorded in this process's journal, so whoever stops this process cancels
    it or hands it over again. Yields ``(url, token)`` for the run, and raises when the record is
    not whole or no configured credential matches the one the run went with."""
    why = _journal_record_problem(rec)
    if why is None:
        cred, why = _journal_credential(rec)
    if why is not None:
        raise KboxMcpError("mcp-config", f"a run handed over by an earlier process cannot be "
                                         f"collected: {why}")
    tok = _SENT_AS.set(_sent_as(rec))
    try:
        _journal_opened(rec["sid"], rec["kind"], rec["tool"], cred[0], cred[1])
        yield cred
    finally:
        _SENT_AS.reset(tok)


def follow_handed(rec: dict, *, timeout_s: float) -> dict:
    """The reply of the blocking GPU verb whose pending run ``rec`` records, collected as
    :func:`collecting_handed` allows: what the verb would have answered had its caller lived."""
    with collecting_handed(rec) as (url, token):
        return _follow_pending(url, token, rec["tool"], rec["sid"],
                               deadline=mcp.time.monotonic() + timeout_s, total_s=timeout_s,
                               keep_open=False)


def cancel_handed(recs: list, timeout_s: float = 5.0) -> dict:
    """``batch_cancel`` for runs an earlier process handed over, from their journal records as
    stored (:func:`read_journal`'s open records), each as the client it went as -> sid ->
    "freed", "cancelled", "failed", or the words for a record this process cannot act on (it is
    not a whole record, or no configured credential matches the one its run went with)."""
    out: dict = {}
    rows = []
    for rec in recs:
        why = _journal_record_problem(rec)
        if why is None:
            cred, why = _journal_credential(rec)
        if why is not None:
            out[rec.get("sid") if isinstance(rec, dict) else repr(rec)] = why
        else:
            rows.append((rec, cred[0], cred[1]))
    out.update(_cancel_records(rows, timeout_s))
    return out


def cancel_journal(path: str, *, timeout_s: float = 5.0, keep=frozenset()) -> dict:
    """Read the in-flight journal of a process that is gone and send ``batch_cancel`` for every run
    it names that it never saw end, over this process's own connection, as the client each run went
    as, all within ``timeout_s`` -> ``{"cancelled": [ids KernelBox answered], "freed": [those whose
    GPU work KernelBox said had ended], "left": [ids still open], "problems": [words]}``. Each run
    KernelBox answered for is marked done in the file, so
    calling this again (once a failed cancel may succeed) sends only the runs left. Call it only
    once the writer and everything that inherited its journal are dead, so no run is recorded
    after the read. A record it cannot read, a run it has no credential for and a cancel KernelBox
    did not answer are each a problem. The runs whose ids ``keep`` names are handed over: they are
    left running and count as neither cancelled nor left."""
    recs, problems = read_journal(path)
    recs = [rec for rec in recs if rec["sid"] not in keep]
    rows, left = [], []
    for rec in recs:
        cred, why = _journal_credential(rec)
        if why is not None:
            problems.append(why)
            left.append(rec["sid"])
        else:
            rows.append((rec, cred[0], cred[1]))
    got = _cancel_records(rows, timeout_s)
    for rec, _u, _t in rows:
        if got[rec["sid"]] == "failed":
            problems.append(f"KernelBox did not answer the batch_cancel of run {rec['sid']} "
                            f"({rec['tool']}), so it may still run there")
            left.append(rec["sid"])
            continue
        try:
            _journal_append(path, {"journal": JOURNAL_SCHEMA, "event": "done", "sid": rec["sid"],
                                   "pid": mcp.os.getpid(), "t": round(mcp.time.time(), 3)},
                            create=False)
        except OSError:
            pass                                   # a later read cancels it once more
    return {"cancelled": [r["sid"] for r, _u, _t in rows if got[r["sid"]] in _ANSWERED],
            "freed": [r["sid"] for r, _u, _t in rows if got[r["sid"]] == "freed"],
            "left": left, "problems": problems}


class _FollowEnded(Exception):
    """A pending run's follow is over without a cancel: KernelBox said the run ended (``ended``),
    or holds no such run any more, which leaves its record for the cancel of whoever kills this
    process."""

    def __init__(self, err: "KboxMcpError", ended: bool):
        super().__init__(str(err))
        self.err = err
        self.ended = ended


def _status_after_refusal(url: str, token: str, sid: str, deadline: float,
                          keep_open: bool) -> Optional[dict]:
    """One batch_status for a run whose poll was refused, or None when it fails too."""
    t = max(1.0, min(10.0, deadline - mcp.time.monotonic()))
    ask = {"submission_id": sid}
    try:
        # the five-argument call stays the seam tests replace
        got = (mcp.dispatch(url, token, "batch_status", ask, t) if keep_open
               else mcp.dispatch(url, token, "batch_status", ask, t, keep_open=False))
    except Exception:                              # noqa: BLE001 — not known to have ended
        return None
    return got if isinstance(got, dict) else None


#: a pending run's unchanged waiting words are printed again after this long
_WAIT_LINE_EVERY_S = 60.0
_SECS_RE = re.compile(r"\d+ s so far")


def _wait_clock() -> float:
    return mcp.time.monotonic()


def _note_waiting(tool: str, sid: str, reply, seen: dict) -> None:
    """Tell the context's :func:`pending_watch` of a pending reply, and print the run's message
    when it changes (else once a minute); never raises, so the cancel can still run."""
    try:
        heard = _PENDING_WATCH.get()
        if heard is not None and isinstance(reply, dict):
            heard(sid, reply)
    except Exception:                              # noqa: BLE001 — the watcher is optional too
        pass
    try:
        msg = reply.get("message") if isinstance(reply, dict) else None
        if not isinstance(msg, str) or not msg.strip():
            return
        now, key = _wait_clock(), _SECS_RE.sub("", msg)
        if key == seen.get("key") and now - seen.get("at", now) < _WAIT_LINE_EVERY_S:
            return
        seen.update(key=key, at=now)
        sys.stderr.write(f"rsi_core.mcp: {tool} (submission_id {sid}) {msg}\n")
        sys.stderr.flush()
    except Exception:                              # noqa: BLE001 — a progress line is optional
        pass


def _follow_pending(url: str, token: str, tool: str, sid: str, *,
                    deadline: float, total_s: float, keep_open: bool,
                    first=None) -> dict:
    """Poll batch_result until the run ends or deadline passes; return what the blocking tool would
    have. A failed poll is never a resend, and stopping for any reason cancels the run."""
    attempt = 0
    seen: dict = {}
    asked_again = False         # a poll refused after the run finished is sent once more
    try:
        # inside the try: a Ctrl-C while the first line prints still cancels the run
        _note_waiting(tool, sid, first, seen)
        while True:
            if journal_stopped():
                raise KboxMcpError("mcp-tool", f"MCP call {tool} was stopped by its caller "
                                       f"while its run (submission_id {sid}) answered pending, so "
                                       "this client sent it batch_cancel")
            left = deadline - mcp.time.monotonic()
            if left <= 0:
                raise KboxMcpError(
                    "mcp-timeout", f"MCP call {tool} exceeded {total_s:.0f}s "
                    f"(KBOX_MCP_CALL_TIMEOUT_S) against {url}: its run "
                    f"(submission_id {sid}) answered pending and was still "
                    "running, so this client sent it batch_cancel")
            left = mcp.budget_clock.left(left)
            w = _poll_wait_s(left)
            req_t = max(0.05, min(left, w + _PENDING_POLL_MARGIN_S))
            poll = {"submission_id": sid, "wait_s": round(w, 1)}
            try:
                res = (mcp.dispatch(url, token, "batch_result", poll, req_t) if keep_open
                       else mcp.dispatch(url, token, "batch_result", poll, req_t,
                                      keep_open=False))
            except mcp.budget_clock.BudgetExpired:
                raise
            except KboxMcpError as e:
                if e.stage != "mcp-tool":
                    raise
                err = KboxMcpError("mcp-tool", str(e).replace("MCP tool batch_result failed",
                                                                  f"MCP tool {tool} failed", 1),
                                       hint=e.hint, detail=e.detail)
                if _DROPPED in str(e):
                    # The run ended and KernelBox dropped its result: its own words say so,
                    # and it is not lost, though a table drop's words begin as an unknown id's
                    raise _FollowEnded(err, ended=True) from e
                if _UNKNOWN_SID in str(e):
                    # Nothing to cancel, but a refusal never ends a run in the journal: the
                    # process that kills this one still sends the run its cancel.
                    raise _FollowEnded(KboxMcpError(
                        "mcp-tool", f"MCP tool {tool} failed: KernelBox lost its run "
                        f"(submission_id {sid}) after the pending reply; a server "
                        "restart or deploy loses a run. Nothing came back: "
                        "run it again", hint=e.hint,
                        detail={**(e.detail or {}), "lost_ids": [sid]}), ended=False) from e
                # The run's own failure, or a poll that failed while it runs? As kbox_client's
                # batch loop does, one batch_status says (run_ended): a run not known to have
                # ended is cancelled below, and a finished one is asked for once more.
                end = _status_after_refusal(url, token, sid, deadline, keep_open)
                if not run_ended("batch_status", end):
                    raise err from e
                if end.get("state") == "finished" and not asked_again:
                    asked_again = True
                    continue
                raise _FollowEnded(err, ended=True) from e
            except Exception as e:                 # noqa: BLE001
                # Poll retries read an existing job; they must never resend the GPU verb.
                attempt += 1
                # a session that a timeout ended under the poll is that poll's timeout
                lost = mcp._timeout_inside(e.ended_by if isinstance(e, mcp._EndedUnder)
                                           and e.ended_by is not None else e)
                if (lost or mcp._is_transient(e)) and deadline - mcp.time.monotonic() > 0:
                    mcp.budget_clock.sleep(min(1.5 * attempt, 5.0,
                                               max(0.0, deadline - mcp.time.monotonic())))
                    continue
                if lost:
                    continue                       # the deadline check above words it
                raise KboxMcpError(
                    "mcp-connect", f"cannot reach the KernelBox MCP server at {url} "
                    f"while following the pending run of {tool} (submission_id "
                    f"{sid}): {mcp._exception_detail(e)}{mcp._refusal_words(e, token)}; this "
                    "client sent it batch_cancel") from e
            attempt = 0
            if isinstance(res, dict) and res.get("pending") is True:
                _note_waiting(tool, sid, res, seen)
                continue                           # still running
            if run_ended("batch_result", res, batch=False):
                _journal_done(sid)                 # the run's answer: it ended
            else:
                # a reply that did not decode: the run is not known to have ended
                _batch_cancel_quiet(url, token, sid)
            return res
    except _FollowEnded as ended:
        if ended.ended:
            _journal_done(sid)                     # KernelBox said the run ended
        raise ended.err from ended.__cause__
    except BaseException:
        _batch_cancel_quiet(url, token, sid)
        raise


async def _follow_pending_once(s, tool: str, sid: str,
                               total_s: Optional[float],
                               deadline: Optional[float]):
    try:
        while True:
            if journal_stopped():
                raise KboxMcpError("mcp-tool", f"MCP call {tool} was stopped by its caller "
                                       f"while its run (submission_id {sid}) answered pending, so "
                                       "this client sent it batch_cancel")
            left = None if deadline is None else deadline - mcp.time.monotonic()
            if left is not None and left <= 0:
                raise TimeoutError(
                    f"MCP call {tool} exceeded {float(total_s):.0f}s: its run "
                    f"(submission_id {sid}) answered pending and was still "
                    "running, so this client sent it batch_cancel")
            w = _PENDING_POLL_S if left is None else _poll_wait_s(left)
            rt = mcp._read_timeout_kw(None if left is None
                                      else max(0.05, min(left, w + _PENDING_POLL_MARGIN_S)))
            coro = mcp._call_tool(s, "batch_result", {"submission_id": sid,
                                                      "wait_s": round(w, 1)}, **rt)
            try:
                res = await (coro if left is None
                             else asyncio.wait_for(coro, max(0.05, left)))
            except asyncio.TimeoutError:
                continue                           # the check above words it
            except Exception as e:                 # noqa: BLE001
                # SDK 408 loses only the poll, not the running job.
                if mcp._timeout_inside(e):
                    continue
                raise
            if not getattr(res, "isError", False):
                got = mcp._structured(res)
                if isinstance(got, dict) and got.get("pending") is True:
                    continue                       # still running
                if run_ended("batch_result", got, batch=False):
                    _journal_done(sid)             # the run's answer: it ended
                    return res
            # a refusal, or a reply that did not decode: the run is not known to have ended
            await _cancel_on(s, sid)
            return res
    except BaseException:
        await _cancel_on(s, sid)
        raise


async def _cancel_on(s, sid: str) -> None:
    """``batch_cancel`` for ``sid`` on the session ``s``, best effort; the journal forgets the run
    once KernelBox answers, or says it holds no such run or dropped the result of its ended run."""
    try:
        res = await asyncio.wait_for(mcp._call_tool(s, "batch_cancel", {"submission_id": sid}),
                                     10.0)
    except BaseException:                          # noqa: BLE001 — best effort
        return
    words = " ".join(getattr(c, "text", "") or "" for c in getattr(res, "content", None) or [])
    if not getattr(res, "isError", False) or _UNKNOWN_SID in words or _DROPPED in words:
        _journal_done(sid)


# Last, because rsi_core.mcp imports this module at its top: bound here, mcp is in sys.modules
# whichever of the two is imported first, and every function reads it only when it runs.
from . import mcp  # noqa: E402
from . import _mcp_relay as _relay  # noqa: E402
from . import _mcp_boundaries as _bounds  # noqa: E402
