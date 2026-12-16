"""The presses the personal front answered ``pending`` while they waited for their turn at the front
(so that every request is answered within about 0.3 s).

A press is a request for an op the serve may answer pending (serve/run_pending.py WAIT_OPS) that sent ``wait_s``,
so its client already reads a pending answer's reply by its id (``POST /api/run_result {id}``, webui/sassedit.js
postPress, webui/benchpair.js settle). When such an action has waited ACK_S at the front, the front answers it
pending with an id of its own (PREFIX), its place and an estimated wait, and keeps waiting for its turn. Once let
through, the press goes to the person's serve with ``wait_s`` 0, so the serve answers pending with its own run id
at once (or refuses it at once), and the front reads nothing large. A read of the front's id is answered by the
front while the press waits, and goes on to the serve under the serve's id after that; a refusal or reply, the
serve's or the front's, is kept and answered to every read until KEEP_S after the press ended, as the serve keeps a
collected reply. A reply cut short is kept as the front's failure, never as the bytes that came, and its press's
status says it failed. A kept 503 is answered 429 (Reply.send_to), because the page reads any 503 as its serve
restarting and reads again (webui/sassedit.js collectPress), so a refusal answered 503 never reached its person. A
reply too large to keep (KEPT_MAX) is answered 410, which the page takes as final too, saying that the run finished
and that its results are with the kernel's runs, and its press's status says it finished with its reply lost.

The page keeps the id it was first given, so which serve run each front id names is also written to a file of the
front's own (Presses.path), and a front that restarts for a release still answers a read of a press its serve took
up, whose run the restarted serve hands over, and one a release's drain refused while it waited, whose
refusal its page then reads. A press still waiting at the front when it stops is lost, as a request held
there was before.
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
import secrets
import threading
import time
import zlib
from dataclasses import dataclass, field

from rsi_core.io import atomic_write_json

PREFIX = "fq-"
# the presses one person may have waiting or under way at once, each with a request thread of the front's, and
# how many the front keeps for them in all, those that ended too; one is kept until KEEP_S after it ended and after
# its page last read it: a page reads its reply within seconds, and one that never does must not keep it for good
PER_PERSON = 16
KEPT_PER_PERSON = 64
KEEP_S = 600.0
# the most bytes of a refusal or reply the front keeps for a press; the serve's pending answer is small, and a
# reply the serve gives at once, inside a wait of 0, is a refusal
KEPT_MAX = 1 << 20
REPLY_LOST = ("The run ended, but its reply was too large for the front to keep, so neither the reply nor whether the "
              "run worked can be shown here. A run its serve recorded is with the kernel's runs.")


class Reply:
    """What the front would have written to a press's client, kept instead: the relay writes to this as it writes
    to its handler, and anything it reads comes from the handler it stands in for."""

    def __init__(self, handler):
        self._handler = handler
        self.status, self.headers_out, self.body, self.payload, self.payload_headers = None, [], bytearray(), None, None
        self.too_big = False
        self.close_connection, self._extra_headers = True, None
        self.wfile = self

    def __getattr__(self, name):
        return getattr(self._handler, name)

    def send_response(self, code, message=None):
        self.status = code

    def send_header(self, name, value):
        self.headers_out.append((name, value))

    def end_headers(self):
        pass

    def write(self, data):
        if len(self.body) + len(data) > KEPT_MAX:
            self.too_big = True
        else:
            self.body += data
        return len(data)

    def flush(self):
        pass

    def _send_json(self, code, payload, *, send_body=True):
        """Keep the front's own answer, in place of anything the relay wrote before it failed: a reply cut short is
        never kept as if it were whole (people.py's relay)."""
        self.status, self.payload, self.payload_headers = code, payload, self._extra_headers
        self.headers_out, self.body, self.too_big = [], bytearray(), False

    @property
    def failed(self):
        """Whether what is kept is no reply of the op's own: a refusal, the serve's or the front's (a reply cut
        short among them), or nothing at all."""
        return self.status is None or self.status >= 400

    @property
    def lost(self):
        """Whether the op's own reply came, whole, but was too large to keep: its run ended, and the reply, which said
        whether it worked, is gone."""
        return self.too_big and not self.failed

    def code(self):
        """The ``code`` of a kept refusal, the front's own or one its serve wrote (unzipped, as a press asks), else
        None."""
        answer = self.payload
        if answer is None and not self.too_big:
            # read as pending_id reads it, so a body of nested brackets is no code rather than an error raised in the
            # hop's finally, before its action is released
            encoding = next((value for name, value in self.headers_out if name.lower() == "content-encoding"), None)
            answer = small_json(encoding, bytes(self.body))
        return answer.get("code") if isinstance(answer, dict) else None

    def pending_id(self):
        """The serve's run id when what is kept is its pending answer (Answer.pending_id), else None: for a reply the
        relay did not read up front, one that came framed or with no Content-Length."""
        if self.payload is not None or self.too_big or self.status != 200:
            return None
        encoding = next((value for name, value in self.headers_out if name.lower() == "content-encoding"), None)
        return Answer(self.status, encoding, bytes(self.body)).pending_id()

    def send_to(self, handler):
        """Write the kept answer to the client of a read, a 503 as 429, and a reply too large to keep as 410 (the
        module's note)."""
        status = 429 if self.status == 503 else self.status
        if self.payload is not None:
            handler._extra_headers = self.payload_headers        # a refusal's Retry-After
            try:
                handler._send_json(status, self.payload)
            finally:
                handler._extra_headers = None
            return
        if self.lost:
            handler._send_json(410, {"ok": False, "stage": "request", "code": "queued_reply_lost", "error": REPLY_LOST})
            return
        if self.too_big or self.status is None:
            # a refusal too large to keep, or nothing written: the relay's own failure, a kept 503 answered 429
            handler._send_json(429, {"ok": False, "stage": "request", "code": "personal_backend_unavailable",
                                     "error": "the personal backend request could not complete"})
            return
        handler.send_response(status)
        for name, value in self.headers_out:
            if name.lower() not in ("connection", "content-length"):
                handler.send_header(name, value)
        handler.send_header("Content-Length", str(len(self.body)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(bytes(self.body))


def _unzipped(encoding, body):
    """A person's serve's small reply (its Content-Encoding, its whole ``body``) as its encoding decodes it, or None:
    at most PENDING_MAX bytes as sent and again once a gzip encoding is undone, so a reply that unzips larger is never
    expanded in the front, which every person shares. gzip's members are read one after another,
    GZIP_MEMBERS_MAX at most (a serve sends one), within one bound for them all, and each must end, so a cut one is
    none; bytes after a member that are not another member, such as the zero padding gzip.decompress
    skips, make it none too. The cap on members bounds the copying too, since each member's leftover input is a copy
   . A body in any other encoding is taken as it came."""
    if len(body) > PENDING_MAX:
        return None
    if encoding != "gzip":
        return body
    parts, size, rest = [], 0, body
    for _ in range(GZIP_MEMBERS_MAX):
        unzip = zlib.decompressobj(wbits=31)
        try:
            part = unzip.decompress(rest, PENDING_MAX + 1 - size)   # at least 1: 0 would mean no bound at all
        except zlib.error:
            return None
        parts.append(part)
        size += len(part)
        if size > PENDING_MAX or not unzip.eof:
            return None
        rest = unzip.unused_data
        if not rest:
            break
    else:
        return None                     # more members than any serve sends
    return b"".join(parts)


def small_json(encoding, body):
    """A person's serve's small reply (its Content-Encoding, its whole ``body``) as JSON, or None when it decodes to
    nothing (_unzipped) or is no JSON."""
    body = _unzipped(encoding, body)
    try:
        return None if body is None else json.loads(body)
    except (ValueError, RecursionError):        # RecursionError: a body of nothing but nested brackets
        return None


# the most bytes of a reply the front looks in for a pending answer or a refusal, as sent and decoded alike: a longer
# one is neither, so it is never read or decoded past this (a few KiB of gzip can hold many
# MiB), as webui/sassedit.js never reads one either
PENDING_MAX = 1 << 16
# the most gzip members _unzipped reads in one reply: a serve's reply is one member (gzip.compress, or one
# compressobj stream), so more is no reply of a serve's
GZIP_MEMBERS_MAX = 16


class Answer:
    """A small reply of a person's serve that the front read whole (its HTTP ``status``, its Content-Encoding and
    its ``body``), decoded and parsed at most once, however many things the front looks for in it: whether it is a
    pending answer (pending_id) or a refusal with a given code (refused_with). ``mcp``: the reply to an MCP call, whose
    tool's own answer is its JSON-RPC result's structuredContent (mcp_binding.handle_post)."""

    def __init__(self, status, encoding, body, mcp=False):
        self.status, self.encoding, self.body, self.mcp = status, encoding, body, mcp

    @functools.cached_property
    def _decoded(self):
        """The reply's bytes as its Content-Encoding decodes them, or None, as _unzipped reads every small reply of a
        serve's: no further than PENDING_MAX bytes as sent or decoded, so a pending answer followed by an empty gzip
        member, which main's gzip.decompress read, is still read (whole-branch round of warm-503)."""
        return _unzipped(self.encoding, self.body)

    @functools.cached_property
    def _tool(self):
        """(the op's own answer, whether its reply calls it a refusal), or (None, False) when the reply is neither
        JSON within PENDING_MAX bytes nor, for MCP, a JSON-RPC result in the shape handle_post writes. JSON nested
        deeper than the parser allows raises RecursionError, and is neither too. That
        depth depends on the interpreter: 5,000 levels raise no RecursionError on the venv's, and 32,768, which fit in
        PENDING_MAX, do."""
        try:
            reply = json.loads(self._decoded) if self._decoded is not None else None
        except (ValueError, RecursionError):
            reply = None
        if not isinstance(reply, dict):
            return None, False
        if not self.mcp:
            return reply, self.status >= 400
        result = reply.get("result")
        if reply.get("jsonrpc") != "2.0" or not isinstance(result, dict) \
                or not isinstance(result.get("structuredContent"), dict):
            return None, False
        return result["structuredContent"], result.get("isError") is True

    def pending_id(self):
        """The serve's run id when this is its pending answer (run_pending._pending_payload), else None."""
        answer, _refused = self._tool
        if self.status != 200 or answer is None or answer.get("pending") is not True:
            return None
        rid = answer.get("id")
        return rid if isinstance(rid, str) and rid and not rid.startswith(PREFIX) else None

    def refused_with(self, code):
        """Whether this is the serve's refusal with this ``code``, at the top of the reply in the shape
        launch.refusal.refuse writes ({ok: false, stage, code, error}, sent with an HTTP 4xx or 5xx), or the same as an
        MCP tool's error (isError, as structuredContent). Never a match inside a reply that succeeded, where a
        person's own strings can stand. It is looked in as decoded, no further than
        PENDING_MAX bytes (_decoded): the serve gzips a reply of handler._GZIP_MIN (4,096) bytes or more, and an MCP
        reply echoes its call's id, which may be long enough to take a refusal past
        that. A reply its HTTP status calls a success is never decoded to find out, which only an MCP reply's
        status cannot say, and one that does not hold the code's bytes is never parsed, which is most of them."""
        if not self.mcp and self.status < 400:
            return False
        decoded = self._decoded
        if decoded is None or code.encode() not in decoded:
            return False
        answer, refused = self._tool
        return refused and answer.get("ok") is False and answer.get("code") == code


@dataclass(eq=False)
class Press:
    id: str
    person: str
    action: object                  # its admission.Action
    made: float = field(default_factory=time.monotonic)
    reply: Reply | None = None      # what the relay wrote, once it is let through
    serve_id: str | None = None     # the serve's own pending id, once the serve answered pending
    drained: bool = False           # a release's drain refused it: kept in the file, read after a restart
    done_at: float | None = None    # when the relay ended (monotonic)
    read_at: float = 0.0            # when its page last read it (monotonic): kept while it is read (KEEP_S)


class Presses:
    """The presses the front answered pending, by id, each its person's alone. ``path``: the front's file of which
    serve run each id names (the module's note), read back here; None keeps them in memory only."""

    def __init__(self, path=None):
        self._mu = threading.Lock()
        self._by_id = {}
        self.path = path
        try:
            with open(path) as stream:
                named = json.load(stream)
        except (TypeError, OSError, ValueError):
            named = {}
        now = time.monotonic()
        for pid, row in (named.items() if isinstance(named, dict) else ()):
            person, serve_id = (row.get("person"), row.get("serve_id")) if isinstance(row, dict) else (None, None)
            if not (isinstance(pid, str) and pid.startswith(PREFIX) and isinstance(person, str)):
                continue
            if isinstance(serve_id, str) and serve_id and not serve_id.startswith(PREFIX):
                self._by_id[pid] = Press(pid, person, None, now, serve_id=serve_id, done_at=now)
            elif row.get("drained") is True:
                self._by_id[pid] = Press(pid, person, None, now, done_at=now, drained=True)

    def add(self, person, action):
        """A new press for ``person``'s waiting action -> it, or None when PER_PERSON of theirs wait or run, or the
        front keeps KEPT_PER_PERSON of theirs, and the action then waits as any other does."""
        with self._mu:
            self._expire()
            theirs = [press for press in self._by_id.values() if press.person == person]
            if len(theirs) >= KEPT_PER_PERSON or sum(press.done_at is None for press in theirs) >= PER_PERSON:
                return None
            press = Press(PREFIX + secrets.token_hex(8), person, action)
            self._by_id[press.id] = press
            return press

    def get(self, person, pid):
        """``person``'s press of id ``pid``, or None. A read keeps it: one that names a serve's run still going
        lasts as long as its page reads it."""
        with self._mu:
            self._expire()
            press = self._by_id.get(pid)
            if press is None or press.person != person:
                return None
            press.read_at = time.monotonic()
            return press

    def drop(self, press):
        with self._mu:
            self._by_id.pop(press.id, None)

    def forget(self, person):
        """Drop a removed person's presses, from the file too."""
        with self._mu:
            for pid in [pid for pid, press in self._by_id.items() if press.person == person]:
                del self._by_id[pid]
            self._save()

    def named(self, press):
        """Keep, in the file, which serve run ``press`` names (press.serve_id), once its serve answered it pending,
        or that a release's drain refused it (press.drained)."""
        with self._mu:
            self._expire()
            self._save()

    def _save(self):
        """Write which serve run each press names to ``path``, whole, as only the front reads and writes it, and
        remove it when it names none, so a people directory whose people were all removed holds nothing of theirs
        (people.personal_data_present). A write that fails costs only a read after a restart."""
        if self.path is None:
            return
        named = {pid: {"person": press.person, "serve_id": press.serve_id} if press.serve_id is not None
                 else {"person": press.person, "drained": True}
                 for pid, press in self._by_id.items() if press.serve_id is not None or press.drained}
        with contextlib.suppress(OSError):
            if not named:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(self.path)
                return
            atomic_write_json(self.path, named, mode=0o600)

    def _expire(self):
        now = time.monotonic()
        for pid in [pid for pid, press in self._by_id.items()
                    if press.done_at is not None and max(press.done_at, press.read_at) + KEEP_S <= now]:
            del self._by_id[pid]
