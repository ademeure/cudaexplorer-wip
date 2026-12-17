"""The Door's relay of a request to a backend and of its answer back (frontdoor.Door._proxy)."""
from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import http.client
import re
import struct
import threading
import zlib
from urllib.parse import urlsplit

import door_seen
from _frontdoor_consts import (
    ANSWERS_BUSY,
    ANSWERS_BUSY_CODE,
    BACKEND_START_WAIT_S,
    BACKEND_TIMEOUT_S,
    BODIES_BUSY,
    BODIES_BUSY_CODE,
    BUSY_HEADER,
    TEMPORARY_HEADER,
    VIEWER_BASE,
    _DROP,
    _DROP_RESPONSE,
    _duplicate_security_header,
    _fd,
)
from _frontdoor_http import _BackendConnection, _ClientGone
from _frontdoor_tokens import _shim, _visitor_retry

# a page's own charset declaration, and its head, where the door's scripts go (_relay)
_CHARSET_LINE = re.compile(rb"<meta\s+charset\s*=[^>]*>", re.I)
_HEAD_TAG = re.compile(rb"<head>", re.I)
# the shortest answer the door gzips, as a shorter one gains too little from it (_relay)
_GZIP_SHORTEST = 1024
# the header gzip.compress writes at the door's level, which is the same whatever it compresses (_packed)
_GZIP_HEADER = gzip.compress(b"", compresslevel=5, mtime=0)[:10]
# the q parameter of an Accept-Encoding entry, with a weight as RFC 9110 writes one: group 1 is set for the weight 0,
# which refuses that coding (_refusals)
_WEIGHT = re.compile(r"q\s*=\s*(?:(0(?:\.0{0,3})?)|0\.\d{1,3}|1(?:\.0{0,3})?)")


def _policy_edited(policy: str, edit) -> str:
    """Content-Security-Policy `policy` with each directive of each of its policies replaced by edit(name, directive),
    the name in lower case."""
    out = []
    for one in policy.split(","):
        parts = [p.strip() for p in one.split(";")]
        out.append("; ".join(p for p in (edit(p.split()[0].lower() if p else "", p) for p in parts) if p))
    return ", ".join(out)


def _policy_running(policy: str, script: bytes) -> str:
    """Content-Security-Policy `policy` with the hash of the inline `script` (one whole <script>...</script>) added
    to each script-src-elem and script-src directive of each of its policies, so a browser runs that script beside
    what the page already runs. A policy with neither directive is left as it is."""
    body = script[script.index(b">") + 1:script.rindex(b"</script>")]
    word = "'sha256-" + base64.b64encode(hashlib.sha256(body).digest()).decode() + "'"
    return _policy_edited(policy, lambda name, p: p + " " + word if name in ("script-src", "script-src-elem") else p)


def _policy_framed_by_self(policy: str) -> str:
    """Content-Security-Policy `policy` with each frame-ancestors directive saying 'self' alone. The viewer's atlas
    lists the names its owner's viewer answers there (KSCOPE_ALLOWED_HOSTS may hold a LAN or tailnet name), which
    the door would otherwise hand to everyone it serves; behind the door, KernelScope and the viewer share one
    origin, so 'self' is all a page needs."""
    return _policy_edited(policy, lambda name, p: "frame-ancestors 'self'" if name == "frame-ancestors" else p)


class BodyRoom:
    """What the door holds now of the request bodies on their way to a backend (Door.body_room), or of the answers on
    their way back (Door.answer_room), by the bytes of each it holds: at most BODY_ROOM bytes in all and each sender's
    share of one sender's (Door._share), counting only a body or an answer once it is over BODY_ROOM_FREE. A body is
    let in while what has arrived of the others leaves room for the whole of it (take), and then counts each piece as
    it arrives (Hold.grow), so a body that is only declared, or comes slowly, holds no more than it has sent. An
    answer counts what the door holds of it as that grows and falls (_counted)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._held = 0
        self._by_sender: dict = {}

    def _fits(self, sender, share: int, size: int) -> bool:
        """Whether ``size`` more bytes fit in the door's room and in ``sender``'s share. Called with the lock held."""
        return self._held + size <= _fd().BODY_ROOM and not (sender and self._by_sender.get(sender, 0) + size > share)

    def _add(self, sender, n: int) -> None:
        """Count ``n`` more bytes, or fewer when ``n`` is negative, in the room and in ``sender``'s share. Called with
        the lock held."""
        self._held += n
        if sender:
            left = self._by_sender.get(sender, 0) + n
            if left:
                self._by_sender[sender] = left
            else:
                self._by_sender.pop(sender, None)

    def take(self, sender, share: int, size: int) -> "Hold | None":
        """A place for a body of ``size`` bytes from ``sender``, who holds at most ``share`` bytes at once; '' is a
        sender with no share of their own, whom the door's whole room bounds alone -> a Hold, which counts nothing
        yet; or None when what has arrived of the door's, or the sender's, other bodies leaves no room for this one
        whole. A body of at most BODY_ROOM_FREE gets a Hold of no room, which counts nothing and is read as ever."""
        if size <= _fd().BODY_ROOM_FREE:
            return Hold(None, sender, share)
        with self._lock:
            if not self._fits(sender, share, size):
                return None
        return Hold(self, sender, share)


class Hold:
    """One body's or one answer's place in a BodyRoom: the bytes of it that the door holds (grow), all given back at
    once (give). The Hold of a small body, or of one the caller read already, has no room (``room`` None) and counts
    nothing."""

    def __init__(self, room: "BodyRoom | None", sender, share: int):
        self.room, self.sender, self.share, self.bytes = room, sender, share, 0

    def grow(self, n: int) -> bool:
        """Count ``n`` more bytes, or count nothing and say False when the door or the sender has no room for them. A
        negative ``n`` gives that many back, which always succeeds."""
        room = self.room
        if room is None:
            return True
        with room._lock:
            if n > 0 and not room._fits(self.sender, self.share, n):
                return False
            room._add(self.sender, n)
            self.bytes += n
        return True

    def give(self) -> None:
        """Give back all it counts, once however often it is called: the body has gone to the backend, or never will,
        or the answer has been written, or never will be."""
        room = self.room
        if room is None:
            return
        with room._lock:
            room._add(self.sender, -self.bytes)
            self.bytes = 0


class _DoorProxyMixin:
    # make_server gives each door its own two rooms: the request bodies it holds, and the answers it holds, which have
    # a room of their own so that a door busy sending answers never refuses an upload
    body_room = BodyRoom()
    answer_room = BodyRoom()

    def _share(self, who, backend) -> "tuple[object, int]":
        """Whose share of the door's rooms a body that ``who`` sends to ``backend``, and the answer to it, count in,
        and how many bytes that share is. ('', 0) for the owner and an agent of the owner's, whom the door's whole room
        bounds alone, and for a visitor and a public read. Every other sender has a share, so none of them alone fills
        a room: a guest by their sign-in, and an agent with its person. On a door that keeps people, a request to
        KernelScope counts in the person's BODY_ROOM_PER_PERSON, which is what the people front holds their bodies to
        behind the door (serve/people.py). Anything else counts in a share of BODY_ROOM_PER_SENDER, one body of the
        largest size: a guest's request on a door with no registry, and a person's upload to the ISA viewer, which
        takes that much and has no front behind it. An answer counts in the same share of the answer room."""
        if who[0] == "guest":
            sender = who[1]
        else:
            sender = self.tokens.agent_people.get(who[1]) if who[0] == "agent" and self.people is not None else ""
        if not sender:
            return "", 0
        if self.people is not None and backend == _fd().KSCOPE:
            return sender, _fd().BODY_ROOM_PER_PERSON
        return (sender, "largest"), _fd().BODY_ROOM_PER_SENDER

    def _proxy(self, backend, backend_path: str, who, base: str, body: "bytes | None" = None):
        """Relay this request to ``backend`` at ``backend_path``, signed as ``who``, with ``body`` when the caller read
        it already, else the request's body, read as the door has room for it (BodyRoom). A body that finds no room
        is answered 503, at once and unread when its whole length does not fit, and one longer than its sender's whole
        share 413. What the door holds of the answer counts in the same sender's share of the answer room while the
        door holds it (_relay). An error that leaves the relay, a failed write to the client among them, first clears
        the relay's frames, so nothing its traceback keeps still holds the body or the answer once their counts are
        back (_clear_ended)."""
        if body is not None:
            # a caller that read the body relays a visitor's or a public read (_frontdoor_preview), which has no share
            # of its own (_share), so its answer counts in the door's room alone
            sender, share, hold = "", 0, Hold(None, "", 0)
        else:
            (sender, share), size = self._share(who, backend), self._body_size()
            if sender and size > share:
                self._unread_closes()
                return self._json(413, {"error": f"A request to this studio holds at most {share >> 20} MiB."})
            hold = self.body_room.take(sender, share, size)
            if hold is None:
                self._unread_closes()
                return self._json(503, {"error": BODIES_BUSY, "code": BODIES_BUSY_CODE}, [("Retry-After", "5")])
        answer = Hold(self.answer_room, sender, share)
        try:
            self._relay(backend, backend_path, who, base, body, hold, answer)
        except BaseException as failed:
            _clear_ended(failed)
            raise
        finally:
            hold.give()
            answer.give()

    def _relay(self, backend, backend_path: str, who, base: str, body: "bytes | None", hold: Hold, answer: Hold):
        """_proxy's relay of a request with ``body``, or with the request's own body when ``body`` is None. That one
        is read here, each piece counted in ``hold`` as it arrives (Door._body), so that this frame's name for it is
        the only one: ``hold`` is given back once the body has gone to the backend, and the door then holds it no
        longer, however long the backend takes to answer. What the door holds of the answer counts in ``answer``."""
        if body is None:
            body = self._body(hold)
            if body is None:
                return                         # refused, and answered, or its client stopped sending
        # Each answer in place of the backend's drops the body first and gives its count back, so the body's room is
        # free while the answer is written to a client that may be slow to take it, and a failed write of it keeps
        # nothing of the body reachable.
        dup = _duplicate_security_header(self.headers.items())
        if dup is not None:
            body = None
            hold.give()
            return self._json(400, {"error": f"duplicate {dup} header"})
        headers = {k: v for k, v in self.headers.items() if k.lower() not in _DROP and k.lower() != "accept-encoding"}
        # A backend that encodes its answer itself reads all the codings the client named, in one field, as the door
        # reads them to choose its own gzip (_refusals), so it never encodes for a client the door would not.
        codings = self.headers.get_all("Accept-Encoding")
        if codings:
            headers["Accept-Encoding"] = ", ".join(codings)
        headers["Host"] = "%s:%d" % backend
        headers["X-Forwarded-Proto"] = self.forwarded_proto
        # One request per connection to the backend, said so, so a backend that answers before reading the body
        # never reads it as a next request that the door did not check or sign.
        headers["Connection"] = "close"
        route = urlsplit(backend_path or "/").path
        if base:
            headers["X-Forwarded-Prefix"] = base
            visitor_page = (who == ("public", "") and base == VIEWER_BASE
                            and (route.endswith("/") or route.lower().endswith(".html")))
            if "text/html" in (self.headers.get("Accept") or "") or visitor_page:
                # A page that gets the shim goes out without the backend's validators, so a navigation that
                # still sends some holds a page cached with an older shim. It goes unconditional and gets the
                # whole page with today's shim. A visitor's page of the viewer goes unconditional whatever
                # it accepts: the validators it may carry are the viewer's, for the page without the door's retry
                # script (an owner's, in the same browser), so a 304 would keep that page.
                for k in [k for k in headers if k.lower() in ("if-none-match", "if-modified-since")]:
                    del headers[k]
        if backend == _fd().KSCOPE:
            if who[0] == "agent":
                headers["Authorization"] = self.headers["Authorization"]
            elif who[0] == "visitor":
                # a visitor's guest request (_visitor_build), signed as their network's in a header of its own, which
                # the serve never takes for a person's (KernelScope's serve/principal.py VISITOR_HEADER)
                ts = str(int(_fd().time.time()))
                headers.update({"X-KScope-Visitor": who[1], "X-KScope-Visitor-Ts": ts, "X-KScope-Visitor-Sig":
                                hmac.new(self.actor_key, f"visitor\n{ts}\n{who[1]}".encode(), "sha256").hexdigest()})
            elif who[0] != "public":          # the owner or a guest; an anonymous bundle fetch is no one
                ts = str(int(_fd().time.time()))
                user = self.owner_actor if who[0] == "owner" else f"guest-{who[1]}"
                headers["X-KScope-Actor"] = user
                headers["X-KScope-Actor-Ts"] = ts
                headers["X-KScope-Actor-Sig"] = hmac.new(
                    self.actor_key, f"{ts}\n{user}".encode(), "sha256").hexdigest()
                if who[0] == "guest" and self.seen_key is not None:
                    # a person's network and browser, as tags only the door can make (section 10.1)
                    forwarded = (self.headers.get_all("X-Forwarded-For") or []) if self.forwarded_for else []
                    tags = door_seen.tags(self.seen_key, door_seen.client_network(self.client_address[0], forwarded),
                        door_seen.device_of(self.headers.get("Cookie") or ""))
                    if tags:
                        headers[door_seen.SEEN_HEADER] = tags
                        headers[door_seen.SEEN_SIG_HEADER] = door_seen.sign(self.actor_key, ts, user, tags)
            if self._temporary_of(who):
                headers[TEMPORARY_HEADER] = "1"   # their share links go in the temporary accounts' part of the store
                if self._busy():
                    headers[BUSY_HEADER] = "1"    # the front refuses their builds, actions and runs (door_load.py)
        if not self.hooks.backend_ready(backend, BACKEND_START_WAIT_S):
            body = None
            hold.give()
            return self._json(503, {"error": "this backend is starting, or failed to start "
                                             "(GET /_kg/api/status says which); retry"})
        if self._suspended_who(who):                   # suspended while this request waited for the backend
            body = None
            hold.give()
            return self._refuse_suspended()
        if self._held(who):
            # an erase began while this request waited for the backend, which a restart may have cleared of it
            body = None
            hold.give()
            return self._json(503, {"error": "Your data is being removed. Try again in a minute."},
                              [("Retry-After", "30")])
        # The hop watches this request's client while it waits, so a client that leaves frees this thread, and
        # it sends nothing to a program that is not the backend's, which answers as a backend that is down.
        conn = _BackendConnection(*backend, BACKEND_TIMEOUT_S, self.connection, self.hooks.backend_is_ours)
        resp = over = error = stream = None
        changed = self.command not in ("GET", "HEAD", "OPTIONS")
        try:
            if changed:
                self.hooks.on_mutation_start()
            conn.request(self.command, backend_path or "/", body=body or None, headers=headers)
            body = None
            hold.give()
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or ""
            encoded = resp.getheader("Content-Encoding")
            # KernelScope's file routes stream as they are sent, so a large download is never
            # held whole here and a body the backend cuts off ends here too.
            if (backend == _fd().KSCOPE and (route.startswith("/data/") or route in ("/api/store_export", "/api/h5_raw"))) \
                    or ctype.split(";", 1)[0].strip() in ("text/event-stream", "application/x-ndjson"):
                return self._proxy_stream(resp, base)
            # A page that sends its own Content-Security-Policy (KernelScope's, the viewer's) runs no inline script, so
            # the shim would only be refused; such a page uses relative URLs, or keeps its own under the mount (the
            # viewer's mount.js), and needs none. A visitor's page of the viewer still gets the script that loads it
            # again after the door's busy answer, named in the page's policy by its hash (_policy_running).
            policy = resp.getheader("Content-Security-Policy")
            html = base and "text/html" in ctype and not encoded
            page = html and not policy
            retry_page = html and policy and who == ("public", "") and base == VIEWER_BASE
            # An answer the door gzips for a client that takes gzip, by the codings that client's Accept-Encoding
            # fields name, read together (_refusals). Its coding is the door's choice, so it says Vary:
            # Accept-Encoding whichever coding it goes out in. A visitor's HEAD of a viewer page takes its GET's
            # decision, in headers only (head_of_retry below).
            refused = _refusals(self.headers.get_all("Accept-Encoding") or ())
            textual = not encoded and (ctype.startswith("text/") or "json" in ctype or "javascript" in ctype)
            gzips = textual and (self.command == "GET" or self.command == "HEAD" and retry_page)
            gz = gzips and _takes(refused, "gzip")
            # Every answer is read to its end here before its first byte goes out, so the backend is done with it
            # however slowly its client reads, and an answer the backend cuts short is a 502. One the door will
            # compress, and that is longer than _GZIP_WHOLE_MAX, is compressed as it is read (_gzipped). What the door
            # holds of an answer counts in ``answer`` (_counted), and an answer that finds no room there goes out as
            # it comes instead, from what the door holds of it, still gzipped where the door gzips it (_sent_on). A
            # page the door rewrites whole (one that gets the shim, or a visitor's page of the viewer, which gets the
            # retry script) is answered 503 below.
            rewrites = page or retry_page
            whole, pack = _fd()._GZIP_WHOLE_MAX, gz and not rewrites
            data, over = _read_held(resp, answer, whole + 1 if pack else None)
            piecewise, head, rest = over is None and pack and len(data) > whole, b"", None
            if piecewise:
                head, rest = data, _gzipped(resp, data)      # _gzipped empties head once it has packed it
                data, over = _gathered(rest, head, answer)
            elif over is None and resp.length:   # read1 hands back a body the backend cut short, where read() raises
                raise http.client.IncompleteRead(data, resp.length)
            if over is not None and not rewrites:
                if pack and rest is None:        # none of it is packed yet: all of it is, as it goes
                    data += over
                    head, rest, held = data, _gzipped(resp, data), []
                else:
                    held = [data, over]
                data = over = None               # so the pieces go once written (_sent_on)
                if rest is None:
                    rest = _as_it_comes(resp)
                else:
                    rest.stream()                # the client can unpack what it has while the backend pauses
                stream = _sent_on(held, answer, rest, head)     # sent below, once this try's errors are behind it
        except _ClientGone:
            self.close_connection = True       # the client has gone: it gets no answer
            return
        except (OSError, http.client.HTTPException) as exc:
            self.close_connection = True
            # answered below, once the error has gone with what it holds (a cut answer's bytes, as its partial)
            error = f"backend unavailable: {exc}"
        finally:
            if stream is None:
                # A backend answer that closes its connection takes the hop's socket from conn, so both are closed. A
                # close that fails changes nothing, as the door has read the answer, or given up on it, either way.
                if resp is not None:
                    _close_quietly(resp)
                _close_quietly(conn)
                if changed:
                    self.hooks.on_mutation_done()
        if stream is not None:
            # The change is reported before the answer's first byte goes out, as for an answer the door holds whole,
            # and not once a slow client has read it all; a report that fails leaves as it does there, never as the
            # backend's 502.
            try:
                if changed:
                    self.hooks.on_mutation_done()
                return self._proxy_stream(resp, base, stream, pack, gzips)
            finally:
                _close_quietly(resp)           # whether or not _proxy_stream got as far as closing it
                _close_quietly(conn)
        # Each answer in place of the backend's drops what the door holds of the backend's first, and gives its count
        # back (_answer_dropped).
        if error is not None:
            body = data = head = rest = held = over = None
            hold.give()                        # the body went with them
            return self._answer_dropped(who, base, answer, error)
        if over is not None:                   # a page longer than BODY_ROOM_FREE that found no room
            data = over = None
            return self._answer_dropped(who, base, answer)
        # A visitor's HEAD describes the visitor's GET: its policy names the retry script and it keeps no validator
        # of the viewer's, though no body comes to put the script in (and so it says no length below).
        head_of_retry = bool(retry_page and self.command == "HEAD")
        shim, retry = bool(page and data), bool(retry_page and data) or head_of_retry
        if (shim or retry) and data:
            # A visitor's page of the viewer comes again by itself after the door's busy answer (_visitor_retry).
            added = _shim(base) if shim else b""
            retry_script = _visitor_retry() if who == ("public", "") and base == VIEWER_BASE else b""
            if not _counted(answer, len(data) + len(added) + len(retry_script)):   # the page with the door's scripts
                data = None
                return self._answer_dropped(who, base, answer)
            # the scripts go into the page where it is (a bytearray, _read_held), so the door holds no second copy
            at = _end_of(_HEAD_TAG, data) or 0
            data[at:at] = added
            if retry_script:
                # That script goes after the page's own charset line where the page has one near its start: a
                # browser looks for the line in a page's first 1,024 bytes only, and the viewer names its charset
                # nowhere else.
                declared = _end_of(_CHARSET_LINE, data, at, at + 1024)
                at = declared if declared is not None else at + len(added)
                data[at:at] = retry_script
        shim = shim or retry                   # the page's bytes are the door's now, as with the shim
        # A HEAD has no body to measure, so it measures the GET's from the viewer's length (_said_length) and the
        # script the GET adds.
        got = len(data)
        if head_of_retry:
            said = _said_length(resp)
            got = said + len(_visitor_retry()) if said else 0
        gzips = gzips and (piecewise or got >= _GZIP_SHORTEST)
        gz = gz and gzips
        # A gateway on this box that puts its own shim in a page would first have to undo the door's gzip of it.
        # kg-edge says X-KG-Edge-Relay: 1 when it will compress the answer itself, so a page with the shim then leaves
        # the door plain, unless it may be one kg-edge passes on as it is (a 206, or Cache-Control: no-transform,
        # which is relay.rs's `rewritable`; any mention of no-transform counts here, so the door errs towards its
        # own gzip, which kg-edge can undo). Both gateways drop a client's own copy of that header, and the door
        # takes the word only from this box. Another proxy on this box may pass a client's copy on: that client
        # then gets its own page plain, as one that asks for no gzip does, and the answer still says it varies.
        # Everything else the door compresses as ever, and a gateway passes it on.
        vary = gzips
        if gz and shim and (self.headers.get("X-KG-Edge-Relay") or "").strip() == "1" \
                and self.client_address[0] in ("127.0.0.1", "::1", "::ffff:127.0.0.1") \
                and resp.status != 206 and "no-transform" not in (resp.getheader("Cache-Control") or "").lower():
            gz = False
        packed = streamed = None
        if gz and not piecewise and data:      # a HEAD's gzip is in its headers only
            # its gzipped copy counts on top of it while both are held (_packed)
            packed = _packed(data, answer)
            if packed is None:
                _counted(answer, len(data))    # the part of a gzipped copy that was made has gone
                if rewrites:                   # as for a page that found no room as it was read
                    data = None
                    return self._answer_dropped(who, base, answer)
                if not _takes(refused, "identity"):
                    # a client that takes no plain body gets it gzipped as it goes out, as an answer that finds no
                    # room as it is read does (_sent_on)
                    streamed = _sent_on([], answer, _gzipped(resp, data), data)
                else:
                    gz = False                 # it goes out plain, with its length, as to a client that takes no gzip
            else:
                data = packed                  # the plain bytes go, and their count with them
                _counted(answer, len(data))
        if streamed is not None:
            return self._proxy_stream(resp, base, streamed, True)
        # A write that fails leaves the answer in nothing its error keeps: _proxy clears this frame and the writer's.
        self._send_head(resp, base, shim, retry)
        if encoded:
            self.send_header("Content-Encoding", encoded)
        elif gz:
            self.send_header("Content-Encoding", "gzip")
        if vary:
            self.send_header("Vary", "Accept-Encoding")
        # A HEAD has no body either, so it says the length its GET would carry: the backend's (_said_length), as an
        # answer that goes out as it comes says it, where the door would send the GET's bytes as the backend sent
        # them, and none where it would change them, as it does a page that gets the door's scripts and an answer it
        # gzips, whose length only those bytes decide.
        length = len(data)
        if self.command == "HEAD":
            length = _said_length(resp)
            if page or retry_page or (textual and (length or 0) >= _GZIP_SHORTEST and _takes(refused, "gzip")):
                length = None
        if resp.status not in (204, 304) and length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()
        if self.command != "HEAD" and resp.status not in (204, 304):
            self.wfile.write(data)

    def _answer_dropped(self, who, base: str, answer: Hold, error: "str | None" = None) -> None:
        """Answer in place of a backend's answer that _relay has dropped: 502 naming ``error`` when the backend failed
        or cut its answer short, or else 503 for one that found no room. A visitor's read of the viewer gets the
        visitor's busy answer (_visitor_isa_busy: a page that loads itself again, for a page load), and anyone else
        ANSWERS_BUSY. The dropped answer's count in ``answer`` goes back first, so it is free while this answer is
        written to a client that may be slow to take it."""
        answer.give()
        if error is not None:
            self._json(502, {"error": error})
        elif who == ("public", "") and base == VIEWER_BASE:
            self._visitor_isa_busy()
        else:
            self._json(503, {"error": ANSWERS_BUSY, "code": ANSWERS_BUSY_CODE}, [("Retry-After", "5")])

    def _send_head(self, resp, base: str, shim: bool = False, retry: bool = False) -> None:
        """Send the backend's status and headers on, all but those the door sets itself (_DROP_RESPONSE) and, on a page
        whose bytes are the door's (``shim``), the validators. A viewer answer's policy says frame-ancestors 'self'
        (_policy_framed_by_self), whether the door holds the answer whole or sends it as it comes, and names the retry
        script where the door put it in, or would for a visitor's GET (``retry``, _policy_running). A Location on this
        origin outside ``base`` goes under it."""
        self.send_response(resp.status)
        for key, value in resp.getheaders():
            lowered = key.lower()
            if lowered in _DROP_RESPONSE or (shim and lowered in ("etag", "last-modified")):
                continue
            if lowered == "content-security-policy" and base == VIEWER_BASE:
                value = _policy_framed_by_self(value)
                if retry:
                    value = _policy_running(value, _visitor_retry())
            if lowered == "location" and base and value.startswith("/") and not value.startswith("//") \
                    and not value.startswith(base + "/"):
                value = base + value
            self.send_header(key, value)

    def _proxy_stream(self, resp, base, pieces=None, gzipped=False, vary=False):
        """Relay the body as it arrives, until the backend ends or resets it, or the client leaves (_ClientGone, an
        OSError), after which nothing more is written, as nothing is to a client that does not take the head (and no
        502 either, which _relay keeps for a backend that fails before the client has had a head). ``pieces`` are the
        body's pieces when the door has read some of it already (_relay's answer that found no room, _sent_on), and
        otherwise it is read as it comes (_as_it_comes).
        It goes out with the backend's Content-Encoding, and its connection closes after it. It says the backend's
        length, as a number, where http.client reads the body by one (_said_length), which it never does for a body
        sent in chunks. Without a length it goes to an HTTP/1.1 client in chunks, each written whole as it comes, so a
        client has every chunk the backend has sent while the backend pauses (an event stream's last event among
        them). The last chunk, which tells the client that the answer is whole, goes only once the backend's answer
        has ended whole, so a client sees an answer the backend cut short as cut; an HTTP/1.0 client gets it ended by
        the close. One the door gzips as it goes (``gzipped``) goes out with Content-Encoding gzip, Vary:
        Accept-Encoding and no length, and a backend that cuts it short leaves it without gzip's end too. One that
        goes out plain because its client takes no gzip (``vary``) says Vary: Accept-Encoding too."""
        self.close_connection = True
        length = None if gzipped else _said_length(resp)
        has_body = self.command != "HEAD" and resp.status not in (204, 304)
        chunked = has_body and length is None and self.request_version == "HTTP/1.1"
        try:
            self._send_head(resp, base)
            coding = "gzip" if gzipped else resp.getheader("Content-Encoding")
            if coding is not None:
                self.send_header("Content-Encoding", coding)
            if length is not None:
                self.send_header("Content-Length", str(length))
            elif chunked:
                self.send_header("Transfer-Encoding", "chunked")
            if gzipped or vary:
                self.send_header("Vary", "Accept-Encoding")
            self.end_headers()
        except OSError:
            # The client did not take the head (it reset, or its write timed out), so it gets no other answer: a 502
            # after it would follow the head's start, which stays in the write buffer, as a second answer.
            return
        try:
            if not has_body:
                return
            for chunk in _as_it_comes(resp) if pieces is None else pieces:
                if chunk:
                    if chunked:
                        self.wfile.write(b"%x\r\n" % len(chunk))       # the chunk's size, then its bytes
                    self.wfile.write(chunk)
                    if chunked:
                        self.wfile.write(b"\r\n")                      # and its end, now and not with the next one
                del chunk                      # written: the door keeps none of it while it waits for the next
            if chunked:
                self.wfile.write(b"0\r\n\r\n")                         # the last chunk, of no bytes, and no trailer
        except (OSError, http.client.HTTPException):
            pass                               # cut short, by the backend or the client: no last chunk goes
        finally:
            _close_quietly(resp)


def _close_quietly(closable) -> None:
    """Close ``closable``, the backend's answer or the door's connection to the backend. A close that fails changes
    nothing, as the answer has ended either way: the door has read it, sent it, or given up on it."""
    try:
        closable.close()
    except OSError:
        pass


def _as_it_comes(resp):
    """The rest of the backend's answer in the pieces it arrives in, of at most 16 KiB each, so that a slow client's
    floor is a write per timeout."""
    return iter(lambda: resp.read1(16 * 1024), b"")


def _said_length(resp) -> "int | None":
    """The length the backend's answer says it has, as http.client reads the body by it: the first Content-Length, as
    a number of at least 0, unless the body comes in chunks -> that number, or None. For a HEAD, whose body
    http.client takes as empty, it is the length of the GET's body that the HEAD describes."""
    said = resp.headers.get("Content-Length")
    if resp.chunked or said is None:
        return None
    try:
        length = int(said)
    except ValueError:
        return None
    return length if length >= 0 else None


def _counted(hold: Hold, n: int) -> bool:
    """Count in ``hold`` the ``n`` bytes the door holds of an answer now, once they are more than BODY_ROOM_FREE and
    nothing before, so a short answer counts nothing and is read as ever. A count that falls is given back at once.
    False, counting nothing more, when its sender's share or the door's room has no place for more."""
    want = n if n > _fd().BODY_ROOM_FREE else 0
    return want == hold.bytes or hold.grow(want - hold.bytes)


def _read_held(resp, hold: Hold, most: "int | None") -> "tuple[bytearray, bytes | None]":
    """The first ``most`` bytes of the backend's answer, or all of it when ``most`` is None, read as they arrive in
    pieces of at most BODY_PIECE (read1, so a backend that pauses holds back no piece that has come), each counted in
    ``hold`` as the door holds it (_counted) -> (those bytes, None); or (the bytes read before it, the piece) once a
    piece finds no room, and the caller sends the answer on as it comes. Of an answer the backend cuts short, the
    bytes that came. One it sent in chunks raises IncompleteRead, which names every byte read here when the backend
    cut off. A whole read named only the bytes of the chunks that had come whole, so the number differs when the cut
    falls inside a chunk, while the 502 and the shape of its error stay as they were."""
    data = bytearray()
    try:
        while most is None or len(data) < most:
            piece = resp.read1(_fd().BODY_PIECE if most is None else min(_fd().BODY_PIECE, most - len(data)))
            if not piece:
                break
            if not _counted(hold, len(data) + len(piece)):
                return data, piece
            data += piece
            del piece                          # it is in data now, and the next read may wait
    except http.client.IncompleteRead as cut:
        data += cut.partial
        raise http.client.IncompleteRead(data) from cut
    return data, None


def _gathered(rest, head: bytearray, hold: Hold) -> "tuple[bytearray, bytes | None]":
    """The pieces of ``rest``, an answer gzipped as it is read (_gzipped of ``head``), gathered, each counted in
    ``hold`` with what is left of ``head`` (_counted) -> (them, None); or (those gathered before it, the piece) once
    a piece finds no room, and the caller sends the answer on as it comes."""
    data = bytearray()
    for out in rest:
        if not _counted(hold, len(head) + len(data) + len(out)):
            return data, out
        data += out
        del out                                # it is in data now, and the next read may wait
    return data, None


def _sent_on(held: list, hold: Hold, rest, head):
    """The pieces of an answer that found no room in ``hold`` (_relay), as _proxy_stream writes them: those the door
    holds (``held``), then ``rest``'s as they come. Each is dropped once it has been written, and ``hold`` then counts
    only what the door still holds of the answer, before anything waits on the backend again: the pieces of ``held``
    still to go, and what is left of ``head``, the plain bytes that _gzipped has yet to pack. _gzipped hands on an
    empty piece once it has packed them, so their count goes before its next read. The piece that found no room,
    among ``held`` or in ``head``, was refused, so it may stay uncounted until it is written or packed: at most
    BODY_PIECE of the answer."""
    while held:
        yield held.pop(0)
        _counted(hold, len(head) + sum(map(len, held)))
    for piece in rest:
        yield piece
        del piece                              # written: the door keeps none of it while it waits for the next
        _counted(hold, len(head))


class _gzipped:
    """The backend's answer, of which ``head`` is read already, gzipped piece by piece as the rest of it is read: an
    iterator of the pieces of the gzip stream, as they come, some of them empty. ``head`` goes to the compressor a
    quarter of a BODY_PIECE at a time and is then emptied, and an empty piece follows, so its length is what the door
    still holds of it: the first bytes stay held whole until all of them are packed, counted as far as they fitted
    (the piece that found no room, when one did, is not). The rest is read as it arrives, in pieces of at most a
    quarter of a BODY_PIECE (read1), each dropped once packed, so no piece of the gzip stream reaches a BODY_PIECE, as
    in _packed. Its caller counts the compressed pieces it keeps (_gathered) or sends them on
    (_sent_on). Once the caller calls ``stream``, because the answer goes out as it comes, the compressor gives up all
    it holds (Z_SYNC_FLUSH) before each read of the backend, so the client can unpack all it has been sent while the
    backend pauses; an answer that does not stream is packed as ever. A body the backend cuts short raises before the
    gzip's end, with the number of bytes read. (A class with a function's name, as it is called like the generator it
    was.)"""

    def __init__(self, resp, head: bytearray):
        self._streams: list = []               # a cell the pieces read, so that they keep no name for this iterator
        self._pieces = _gzip_pieces(resp, head, self._streams)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._pieces)

    def stream(self) -> None:
        """Flush the compressor before each read of the backend from now on: the answer goes out as it comes."""
        self._streams.append(True)


def _gzip_pieces(resp, head: bytearray, streams: list):
    """_gzipped's pieces, flushed before each read once ``streams`` holds anything."""
    packer = zlib.compressobj(5, zlib.DEFLATED, 31)       # 31: in gzip's wrapper, at gzip.compress's level above
    step, got = _fd().BODY_PIECE // 4, len(head)
    with memoryview(head) as view:
        for at in range(0, len(view), step):
            yield packer.compress(view[at:at + step])
    head.clear()
    yield b""
    while True:
        if streams:
            yield packer.flush(zlib.Z_SYNC_FLUSH)
        try:
            chunk = resp.read1(step)
        except http.client.IncompleteRead as cut:       # a chunked answer cut short
            raise http.client.IncompleteRead(range(got + len(cut.partial))) from cut
        if not chunk:
            break
        got += len(chunk)
        out = packer.compress(chunk)
        del chunk                              # packed: the door keeps none of it while it waits for the next
        yield out
        del out
    if resp.length:                            # as in _relay: read1 hands back a body cut short
        # the error names only the number of bytes read, which a range of that length stands for here
        raise http.client.IncompleteRead(range(got), resp.length)
    yield packer.flush()


def _packed(data: bytearray, hold: Hold) -> "bytes | bytearray | None":
    """``data`` gzipped, the bytes gzip.compress gives at the door's level, with the gzipped copy counted in ``hold``
    on top of ``data`` while both are held -> the gzipped bytes; or None once the room has no place for them, when
    the caller counts ``data`` alone again. An answer that counts nothing beside the most its gzipped copy can be (in
    BODY_ROOM_FREE) is gzipped in one call, as ever; a longer one is gzipped a quarter of a BODY_PIECE at a time into
    one buffer, each output counted before it is kept, so the door holds no more than one output of the copy before
    the room is asked for it. That output is the blocks zlib ends in the step, which take the step's bytes and the
    block it was still filling (at most 16,384 symbols at gzip.compress's memory level): well under a piece."""
    n = len(data)
    # zlib's deflateBound at gzip.compress's window and memory level, and gzip's 18 bytes of header and end
    if n + n + (n >> 12) + (n >> 14) + (n >> 25) + 7 + 18 <= _fd().BODY_ROOM_FREE:
        return gzip.compress(data, compresslevel=5, mtime=0)
    packer, crc, packed = zlib.compressobj(5, zlib.DEFLATED, -15), 0, bytearray(_GZIP_HEADER)    # -15: bare deflate
    step = _fd().BODY_PIECE // 4
    with memoryview(data) as view:
        for at in range(0, len(view), step):
            crc = zlib.crc32(view[at:at + step], crc)
            out = packer.compress(view[at:at + step])
            if not _counted(hold, len(data) + len(packed) + len(out)):
                return None
            packed += out
            del out
    out = packer.flush() + struct.pack("<LL", crc, len(data) & 0xFFFFFFFF)     # gzip's end: the CRC-32 and the length
    if not _counted(hold, len(data) + len(packed) + len(out)):
        return None
    packed += out
    return packed


def _end_of(pattern: re.Pattern, data, *span) -> "int | None":
    """Where the first match of ``pattern`` in ``data`` ends (within ``span``, a start and an end, when given), or
    None. No match object outlives the call, since one would keep ``data`` alive beside its gzipped copy (_packed)."""
    found = pattern.search(data, *span)
    return None if found is None else found.end()


def _refusals(fields) -> dict:
    """What a request's Accept-Encoding ``fields``, read together as one list, say of each coding they name, by its
    token in lower case (x-gzip read as gzip, which it is): True when every entry for it gives it the weight 0,
    refusing it, and False when one takes it (RFC 9110, section 12.5.3). An entry whose q is not a weight is left
    out."""
    refused = {}
    for entry in ",".join(fields).lower().split(","):
        coding, *params = entry.split(";")
        coding, zero = coding.strip(), False
        for param in params:
            if param.split("=", 1)[0].strip() == "q":
                weight = _WEIGHT.fullmatch(param.strip())
                if weight is None:
                    break                      # not a weight: the entry is left out
                zero = weight.group(1) is not None
        else:
            if coding:
                coding = "gzip" if coding == "x-gzip" else coding
                refused[coding] = refused.get(coding, True) and zero
    return refused


def _takes(refused: dict, coding: str) -> bool:
    """Whether a client whose Accept-Encoding says ``refused`` (_refusals) takes ``coding``: as it names that coding,
    or as it names * when it does not name the coding. A coding it names neither way it takes only when that is
    identity, a body that is not encoded. A client that takes no coding the door can make still gets the plain body,
    as ever, and never a 406."""
    if coding in refused:
        return not refused[coding]
    if "*" in refused:
        return not refused["*"]
    return coding == "identity"


def _clear_ended(failed: BaseException) -> None:
    """Clear the frames of ``failed``'s traceback that have ended, below the one that caught it (_proxy's), so that
    the error keeps none of their names for a body or an answer whose count _proxy gives back as the error leaves."""
    ended = failed.__traceback__.tb_next
    while ended is not None:
        ended.tb_frame.clear()
        ended = ended.tb_next
