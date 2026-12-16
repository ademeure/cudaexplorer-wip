"""Authentication, session cookies, routing, login, account, and temporary-account mixin for frontdoor.Door."""
from __future__ import annotations

import contextlib
import hmac
import json
import math
import posixpath
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler
from urllib.parse import unquote, urlsplit

import door_challenge
import door_erase
import door_load
import door_logins
import door_people
import door_preview
import door_room
import door_seen
import door_temporary
from _frontdoor_consts import (
    ACCOUNT,
    BEFORE_MOVE,
    CLAIM_COOKIE,
    CLAIM_MADE,
    CLAIM_PENDING,
    CLAIM_REDEEMING,
    CLEAR_SITE,
    CONSOLE,
    COOKIE,
    CSRF_HEADER,
    DISK_LOW,
    FILM,
    FIRST_WORDS,
    FOREIGN_ASK,
    GATE,
    INVITE,
    JOIN,
    KNOWN_COOKIE,
    KSCOPE_BASE,
    LINE,
    LINE_REFUSED_FULL,
    LOGOUT,
    LOGOUT_NONCE,
    MAX_BODY,
    NOT_HERE,
    OLD_VIEWER_BASE,
    OTHER_SIGN_IN,
    OWNER_PROOF_ASKED,
    OWNER_PROOF_WRONG,
    OWNER_SUBJECT,
    PERSON_MAX_S,
    PRESENCE,
    PREVIEW_COOKIE,
    PUBLIC_BUNDLE,
    PUBLIC_INVITE_PATH,
    PUBLIC_PAGE,
    SEAT_ENDS_HEADER,
    SEATS_FULL,
    SESSION_S,
    SIGN_IN_LIMITED,
    SIGN_IN_WRONG,
    SIGN_OUTS_PER_HOUR,
    SIGN_UP_LIMITED,
    SIGN_UP_TRIES,
    SIGN_UPS_PAUSED,
    SIGNED_OUT,
    SIGNED_OUT_MARGIN_S,
    SUSPENDED,
    TEMPORARY,
    TEMPORARY_UNMADE,
    VIEWER_BASE,
    VISITOR_STATE_PATH,
    _DOT_SEGMENT,
    _PRINTABLE,
    _fd,
)
from _frontdoor_http import _digits, _length_over, _page_poll
from _frontdoor_pages import ACCOUNT_HTML, CHALLENGE_JS, PAGE_HEADERS, _q, login_page
from _frontdoor_preview import _span
from _frontdoor_tokens import _object, _session_digest, _utc, _write_private_json, audit, short_id


def _day(t: float) -> str:
    """``t`` as a day a person reads, such as "8 December 2026" (UTC)."""
    g = _fd().time.gmtime(t)
    return f"{g.tm_mday} {_fd().time.strftime('%B %Y', g)}"


def _length_read(raw: str) -> "int | None":
    """A Content-Length whose body the door reads, as a number: plain ASCII digits, at most MAX_BODY (_length_over,
    which counts more than 20 digits as over it). None for anything else."""
    if not _digits(raw) or _length_over(raw, MAX_BODY):
        return None
    return int(raw)


# Only the destination of a refused page load. The door handles its own pages before the fallback except for
# the console. KernelScope's API, data files and MCP can name a person's workspace, even through a file alias.
# Keep those and the control paths at sign-in. The queue has its own rule in _line.
_PROTECTED_PAGE = re.compile(r"^/(?:lineinfo/|isa/)?(?:_kg|account|owner|admin|console|api|data|mcp|kbox)(?:/|$)")


def _protected_page(path: str) -> bool:
    clean = posixpath.normpath("/" + unquote(path).lstrip("/"))
    return bool(_PROTECTED_PAGE.match(path) or _PROTECTED_PAGE.match(clean))


class _DoorAuthMixin:
    def log_message(self, *a):          # no paths or headers in logs
        pass

    def _send(self, code: int, body: bytes, ctype: str, headers=()) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in headers:
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, obj, headers=()) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json", headers)

    def send_header(self, keyword, value):
        if keyword.lower() == "cache-control":
            self._cache_control = f"{self._cache_control}, {value}" if self._cache_control else value
        self._said_connection |= keyword.lower() == "connection"
        self._said_referrer |= keyword.lower() == "referrer-policy"
        super().send_header(keyword, value)

    def end_headers(self):
        # A reply to a request that slid a person's session carries the new cookie, whichever path
        # answers it (a proxied page, a redirect, a refusal), but only when no shared cache may keep
        # it: a cache that stored a cookie beside a public asset would hand the session to the next
        # client. A reply with no Cache-Control is marked no-store; a cacheable one goes without, and
        # a later request of the person's slides it instead. A warned seat's SEAT_ENDS_HEADER is the person's
        # too, so it follows the same rule: a cached asset never tells another person their seat ends.
        fresh, self._fresh_cookie = self._fresh_cookie, None
        ends, self._seat_ends = self._seat_ends, None
        cc, self._cache_control = self._cache_control, ""
        # A session signed out while this request ran is not re-issued, nor an owner's cookie that a change of the
        # owner's login made meanwhile counts no more (_owner_cookie_counts): sent after the change's own reply in
        # another tab, it would replace that tab's new cookie and sign the owner out.
        value = fresh[0].split(";", 1)[0].partition("=")[2] if fresh else ""
        if fresh and self.signed_out and _session_digest(value) in self.signed_out:
            fresh = None
        if fresh and self.tokens.owner_session(value) and not self._owner_cookie_counts(value):
            fresh = None
        if fresh or ends is not None:
            said = {d.strip().split("=", 1)[0].lower() for d in cc.split(",") if d.strip()}
            if not said:
                BaseHTTPRequestHandler.send_header(self, "Cache-Control", "no-store")
            if not said or ({"no-store", "private"} & said and not {"public", "immutable"} & said):
                if fresh:
                    BaseHTTPRequestHandler.send_header(self, "Set-Cookie", fresh[0])
                    _fd().audit(f"re-issued {fresh[1]} at {_utc(_fd().time.time())}")
                if ends is not None:
                    BaseHTTPRequestHandler.send_header(self, SEAT_ENDS_HEADER, str(ends))
        # A reply after which the door closes the connection says so, or a kept-alive client sends its next
        # request into the closed socket.
        said, self._said_connection = self._said_connection, False
        if self.close_connection and not said:
            BaseHTTPRequestHandler.send_header(self, "Connection", "close")
        # Every reply tells the browser to name none of the door's addresses to the sites a page links to, a relayed
        # page's included (the ISA viewer sends no policy of its own). A reply that already set one keeps it alone,
        # because a browser given two takes the last, so the page's policy would hang on the order of its headers.
        said, self._said_referrer = self._said_referrer, False
        if not said:
            BaseHTTPRequestHandler.send_header(self, "Referrer-Policy", "no-referrer")
        super().end_headers()

    def _body(self, hold=None) -> "bytes | bytearray | None":
        """The request's body, read whole, or None when it was refused unread, after an answer that closes the
        connection: any Transfer-Encoding (an empty one too, as door_preview.body_length judges it), more than one
        Content-Length, or one that is not plain ASCII digits or is over MAX_BODY. Also None, with no answer, for a
        body whose client stopped sending before its declared length: there is no one left to answer, and a part of
        a body is never sent on as the whole. A relayed body with a place in the door's room (``hold``, a
        _frontdoor_proxy.Hold) is read piece by piece and counted as it arrives (_read_counted), and may be refused
        on the way. A caller that gets None answers nothing more."""
        if self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            self._json(400, {"error": "chunked request bodies are not accepted"})
            return None
        lengths = self.headers.get_all("Content-Length") or ["0"]
        raw = lengths[0]
        size = _length_read(raw) if len(lengths) == 1 else None
        if size is None:
            self.close_connection = True
            self._json(413 if _digits(raw) else 400, {"error": "bad or oversize body"})
            return None
        if hold is not None and hold.room is not None:
            return self._read_counted(size, hold)
        body = self._read(size) if size else b""
        if len(body) != size:
            self.close_connection = True
            return None
        return body

    def handle_expect_100(self) -> bool:
        """A client that sent Expect: 100-continue waits for the door's word before it sends its body. The door says
        it when it comes to read the body (_read) and not while it parses the request, as the base class does, so a
        request that the door answers unread is never first told to send its body."""
        self._continue_owed = True
        return True

    def _go_on(self) -> None:
        """Send the 100 Continue this request's client asked to wait for (handle_expect_100), once, just before the
        door first reads its body."""
        if self._continue_owed:
            self._continue_owed = False
            self.wfile.write(b"HTTP/1.1 100 Continue\r\n\r\n")

    def _read(self, n: int) -> bytes:
        """``n`` bytes of this request's body, after the 100 Continue its client asked to wait for. Every read of a
        request's body goes through here or _read_counted."""
        self._go_on()
        body = self.rfile.read(n)
        self._body_taken += len(body)
        return body

    def _read_counted(self, size: int, hold) -> "bytearray | None":
        """The ``size`` bytes of a relayed body over BODY_ROOM_FREE, read in pieces of at most BODY_PIECE, each counted
        in ``hold`` once it has arrived (_frontdoor_proxy.Hold), so the door holds no more of the body than has come.
        A piece the room has no place for is answered 503 with BODIES_BUSY. A body with a sender's share (every one
        but the owner's and their agents') must arrive whole within BODY_GRACE_S and a second for each BODY_MIN_RATE
        bytes, however slowly each piece is fed, or it is answered 408 with BODY_TOO_SLOW. After either answer what
        the client still sends is taken in and dropped (finish), so the answer reaches a client that is still
        sending, and the connection closes; it closes with no answer when the client closed its end, or when an
        owner's body waits past the read timeout. None in all three cases. The bytes read so far grow one bytearray,
        whose spare capacity the room does not count (an eighth at most)."""
        fd = _fd()
        end = fd.time.monotonic() + fd.BODY_GRACE_S + size / fd.BODY_MIN_RATE if hold.sender else None
        body, why = bytearray(), None
        self._go_on()
        try:
            while len(body) < size:
                left = self.timeout if end is None else end - fd.time.monotonic()
                if left <= 0:
                    why = "slow"
                    break
                self.connection.settimeout(min(left, self.timeout))
                piece = self.rfile.read1(min(size - len(body), fd.BODY_PIECE))
                if not piece:
                    why = "gone"
                    break
                self._body_taken += len(piece)
                if not hold.grow(len(piece)):
                    why = "full"
                    break
                body += piece
        except TimeoutError:
            # nothing came for the time left, which the deadline may have cut to milliseconds while the client is still
            # sending: a timed-out socket file reads no more, so finish drains from the socket itself
            self._rfile_spent = True
            why = "slow" if end is not None else "gone"
        finally:
            self.connection.settimeout(self.timeout)
        if why is None:
            return body
        self.close_connection = True
        if why == "full":
            self._unread_closes()
            self._json(503, {"error": fd.BODIES_BUSY, "code": fd.BODIES_BUSY_CODE}, [("Retry-After", "5")])
        elif why == "slow":
            self._unread_closes()
            self._json(408, {"error": fd.BODY_TOO_SLOW, "code": fd.BODY_TOO_SLOW_CODE})
        return None

    def _body_size(self) -> int:
        """The bytes _body would read of this request's body, its one Content-Length; 0 for a request with no body
        and for one whose body _body refuses unread."""
        lengths = self.headers.get_all("Content-Length") or ["0"]
        one = self.headers.get("Transfer-Encoding") is None and len(lengths) == 1
        return (_length_read(lengths[0]) if one else None) or 0

    def _unread_closes(self) -> None:
        """Close the connection after this reply when the request declared a body the door leaves unread, or framed
        it in a way the door does not read. Else the body would be read as the next request on the connection, one
        that no proxy in front ever checked. The replies of _route, of the relays that answer before reading
        the body, and of the line to a person without a seat (_in_line) call this. The door's own small routes (a
        sign-in, a sign-up, the account page) only close.
        What the client still sends of a body it declared is taken in and dropped before the close (finish): a body
        of the one length the door would have read (_body_size), less what a reader here already took (_read), and
        nothing of one it would have refused."""
        length = door_preview.body_length(self.headers)
        if length != 0:
            self.close_connection = True
            # body_length names only a length of at most six digits, and an upload declares more
            declared = self._body_size() if length is None else length
            self._unread = max(0, declared - self._body_taken)

    def finish(self) -> None:
        """End the connection. After a reply to a body the door left unread (_unread_closes), first take in and drop
        what the client still sends of it: at most the bytes it declared. No read starts later than UNREAD_DRAIN_S
        after the reply, and none waits longer than UNREAD_IDLE_S for bytes, so a body that takes longer to send
        still meets the close. A connection closed over unread bytes is reset, and a client that is still sending,
        or a gateway in front, then often loses the reply it was sent. Nothing of the body is held: each piece is
        dropped as it comes. The reads go through rfile, which may hold the body's first bytes from the parse of
        the headers, or through the socket itself once a read of rfile timed out (rfile then holds nothing, because
        a read waits only when its buffer is empty)."""
        left = self._unread
        if left:
            read = self.connection.recv if self._rfile_spent else self.rfile.read1
            with contextlib.suppress(OSError):
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)       # the reply is whole: the client sees its end now
                self.connection.settimeout(_fd().UNREAD_IDLE_S)
                end = _fd().time.monotonic() + _fd().UNREAD_DRAIN_S
                while left > 0 and _fd().time.monotonic() < end:
                    got = read(min(left, 1 << 16))
                    if not got:
                        break
                    left -= len(got)
        super().finish()

    def _cookie(self, name: str = COOKIE) -> str:
        """This request's cookie ``name``, or '' for none. For the session cookie also '' for one of a session that
        was signed out, so nothing that reads the cookie here takes an ended session for anyone."""
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == name:
                if name == COOKIE and self.signed_out and _session_digest(v) in self.signed_out:
                    return ""
                return v
        return ""

    def _public_preview(self) -> bool:
        """Whether the root shows a guest IDE without an invite cookie, even when registration needs an invite."""
        return self.preview is not None and self.preview_mode == "public"

    def _previewing(self) -> bool:
        """Whether this request, which has no sign-in, may read the preview: on a "public" door any may, and on a
        "link" door one whose preview cookie names an invite that has not expired, been used up or been
        withdrawn. One MAC and one lookup in memory, so a crowd with made-up cookies costs the door nothing. A
        suspended person's browser is never a visitor: it is told the one sentence (_route, _refuse_suspended)."""
        if self.preview is None or self._suspended_cookie():
            return False
        if self.preview_mode == "public":
            return True
        value = self._cookie(PREVIEW_COOKIE)
        if not self.tokens.check("preview", value):
            return False
        with self.used_lock:
            return value.split(".")[1] not in self.invites_used

    def _who(self) -> "tuple[str, str] | None":
        b = self.tokens.bearer(self.headers.get("Authorization") or "")
        if b is not None:
            return b
        if self._session():
            return "owner", ""
        guest = self._guest()
        if guest:
            return "guest", guest
        return None

    def _guest(self) -> str:
        """A guest session's id, or '': only a door made with guest_codes mints guest sessions, so
        each person who signs in with a code is their own principal at the serve, and none of them
        is the owner. On a door with a registry the id is the cookie's person, who must still be
        in it, and a cookie of the older kind, whose id is a nonce drawn at sign-in, is no one, as it
        is at the door's gate (_gate, _person). So the door judges a request the gateway sent on
        without asking the gate as the gate would have. A door with no registry still takes
        the older kind until it expires."""
        if not self.guest_codes:
            return ""
        if self.people is not None:
            return self._person()                     # which also spends the person's claims (spend_person)
        c = self._cookie()
        return c.split(".")[1] if self.tokens.check("guest", c) else ""

    def _slide_session(self, pid: str) -> None:
        """Re-issue a person's cookie once it is past half its life, so an active person is never
        signed out mid-task; an idle one's still lapses SESSION_S after its last re-issue, and no
        one's outlives PERSON_MAX_S from the sign-in the cookie carries. A cookie of the older kind
        is left to expire, because it names no person to re-issue for."""
        c = self._cookie()
        session = self.tokens.person_session(c) if self.people is not None else None
        if session is None or session[0] != pid:
            return
        _, signed_in, exp = session
        # a cookie the owner token's key alone signed, which counts only in the old key's window, is signed again
        # with the door's key at once (Tokens.use_door_key)
        old = not self.tokens.check("person", c)
        if not old and exp - _fd().time.time() > SESSION_S / 2:
            return
        value, ttl = self.tokens.mint_person(pid, signed_in)
        if not old and int(value.split(".")[0]) <= exp:
            return                    # at the cap: nothing to extend, the owner sends a new link
        self._fresh_cookie = (self._session_cookie(value, ttl, person=True), f"the session of guest-{pid}")

    def _slide_owner_session(self) -> None:
        """Re-issue the owner's cookie once it is past half its life, as _slide_session does a person's, so an
        active owner is never signed out; an idle one's lapses SESSION_S after its last re-issue. The owner signs
        in with the owner token, so no cap stops the renewals. The new cookie keeps the old one's nonce, and with
        it the console's CSRF token (Tokens.csrf) and the session's id in the audit lines."""
        since = self._owner_since()
        c = self._session()
        if not c:
            return
        exp, nonce, _ = c.split(".")
        # signed again at once when only the owner token's key signed it, as _slide_session does a person's
        old = not self.tokens.check(self.tokens.OWNER_SESSION, c)
        if not old and int(exp) - _fd().time.time() > SESSION_S / 2:
            return
        value = self._mint_owner_session(since, nonce)
        if self._owner_since() != since:
            return                        # the owner's login was set meanwhile, which ended this session
        self._fresh_cookie = (self._session_cookie(value), f"owner session {short_id(value)}")

    def _end_session(self, value: str) -> None:
        """Remember that the session of cookie ``value`` was signed out, in memory and in SIGNED_OUT, for as
        long as a cookie of it could be valid and an hour more: a re-issue never reaches past SESSION_S from
        now, or past the cookie's own expiry when an owner's cookie is dated ahead of the clock (_mint_owner_session),
        and none is sent once the session is here (end_headers). A person's session is their id and the second they signed in, so two
        sign-ins of one person within one second end together. SIGNED_OUT lies beside a writable registry, or in the
        door's signed_out_dir when it has no registry (load_signed_out) and does not only read it. A file that cannot be written leaves the sign-out
        in memory, which holds until this door restarts, and says so in the door's record."""
        now = int(_fd().time.time())
        exp = value.split(".", 1)[0]
        valid = max(now + SESSION_S, int(exp) if _digits(exp) and len(exp) <= 12 else 0)
        with self.signed_out_lock:
            for digest, forget in list(self.signed_out.items()):
                if forget < now:
                    del self.signed_out[digest]
            self.signed_out[_session_digest(value)] = valid + SIGNED_OUT_MARGIN_S
            if self.people is not None:
                home = None if self.people.read_only else self.people.path.parent
            else:
                home = None if self.signed_out_read_only else self.signed_out_dir
            if home is None:
                return
            try:
                _fd()._write_private_json(home / SIGNED_OUT,
                                    {"schema": "kernelgod-signed-out@1", "sessions": dict(self.signed_out)})
            except OSError:
                _fd().audit(f"a sign-out at {_utc(now)} could not be written, so it holds only until this door restarts")

    def _logout(self):
        """LOGOUT: a POST from the door's own origin ends this browser's session, a person's or the owner's.
        The session is remembered as ended (_end_session), so a copy of its cookie signs nobody in, and the
        reply expires the session and device cookies and tells the browser to drop what the page stored and
        cached (CLEAR_SITE). A browser with no session, or an expired one, gets the same reply, which still clears
        it. The reply's body says so ("cleared"), marked as the door's own, because a page cannot count on its fetch
        showing the Clear-Site-Data header, and a proxy's yes clears nothing. It echoes the page's nonce for this
        request too, so a replayed yes to an earlier log out clears nothing either. The page returns to the door's
        root as a visitor. When a temporary account's log out deletes it (door_temporary.py), the reply also
        reports the deletion ("erase", "done"). A gateway in front passes every
        sign-out POST here without its gate (studio/gateway/proxy.py _ungated_post); one from before that
        answered some itself, and the page then clears itself (signout.js)."""
        if self.command != "POST":
            self.close_connection = True
            return self._json(405, {"error": "POST"})
        if not _digits(self.headers.get("Content-Length") or "0") or \
                _length_over(self.headers.get("Content-Length") or "0", 4096) or \
                self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            return self._json(413, {"error": "a sign-out has no body"})
        # another site must not sign a visitor out and wipe their unbuilt edits (a form needs no preflight)
        if self._foreign_origin():
            self.close_connection = True
            return self._json(403, {"error": "sign out from the studio's own page"})
        body = self._body()
        if body is None:
            return
        c = self._cookie()
        person = self.tokens.person_session(c)
        # The studio page names the person it was served for ({"person"}), because its tab may have outlived its
        # sign-in: logging out whoever signed in since in this browser would end their session and clear their
        # unbuilt edits. A page that names nobody (an older page) logs out whoever is signed in.
        try:
            asked = _object(body)
        except ValueError:
            asked = {}
        named = asked.get("person")
        # The page's own random value for this log out ({"nonce"}), echoed beside "cleared", so the page tells this
        # answer from a recorded yes to an earlier log out that a proxy or a cache replays. Only a value of the
        # pages' own form is echoed.
        nonce = asked.get("nonce")
        nonce = nonce if isinstance(nonce, str) and LOGOUT_NONCE.fullmatch(nonce) else None
        signed_in = door_logins.OWNER if self._session() else person[0] if person is not None else None
        if isinstance(named, str) and named and signed_in is not None and named != signed_in:
            # marked as the door's own, so a page tells it from a proxy's answer, which shows nothing either way
            return self._json(409, {"error": OTHER_SIGN_IN, "refused": "logout"})
        if person is not None and not self._may_sign_out(person[0]):
            return self._json(429, {"error": "Too many sign-outs. You are still signed in. Try again in an hour."},
                              [("Retry-After", "3600")])
        deleted = None       # a temporary account's delete: True once done, False when a later pass finishes it
        if c and (person is not None or self._session() or self.tokens.check("guest", c)):
            temp_delete = (person is not None and asked.get("delete") is True
                           and self._temporary_of(("guest", person[0])))
            recorded_temp = False
            if temp_delete:
                # Record the explicit delete BEFORE ending the session or leaving the room: if recording fails, the
                # person stays signed in and can retry rather than falling through to a link-preserving expiry sweep.
                try:
                    recorded_temp = bool(self._record_temporary_delete(person[0]))
                except door_people.PeopleRefusal as exc:
                    _fd().audit(f"guest-{person[0]} tried to log out and delete their temporary account, "
                                f"which could not be recorded ({exc})")
                    # an account that expired by itself meanwhile is gone already: its log out still ends the
                    # session and clears the cookies, rather than leaving a dead one
                    if exc.code != "already_expired":
                        return self._json(exc.http_status, {"error": str(exc), "code": exc.code})
            self._end_session(c)
            if person is not None and self.room is not None:
                self.room.leave(person[0])          # their seat or place goes to the next person at once
            if recorded_temp:
                deleted = self.erasing.run(person[0])["done"]
                if deleted:
                    self.temporary.drop(person[0])
                _fd().audit(f"guest-{person[0]} logged out of their temporary account, which deletes it, at "
                            f"{_utc(_fd().time.time())}")
            _fd().audit(f"sign-out at {_utc(_fd().time.time())}: "
                  + (f"the session of guest-{person[0]}" if person is not None
                     else f"owner session {short_id(c)}" if self._session() else f"guest session guest-{c.split('.')[1]}"))
        # No claim of a sign-up signs this browser, or this person anywhere, in again. A claim that a sign-up bound
        # ends here only beside its pairing value, which the studio's pages send (signout.js): a service on another
        # port of the host name gets the claim cookie too, and must not end a browser's sign-up with it and so turn
        # that sign-up's own reply into signed_out. A claim no sign-up bound ends with its
        # cookie alone, so a sign-up already on its way with it binds nothing. The table tells the two apart under
        # the lock a sign-up's bind takes, so a sign-up that binds the claim meanwhile keeps
        # it.
        claim = self._claim_value(paired=False)
        self._drop_claims(person[0] if person is not None else "", claim,
                          unbound_only=bool(claim) and self._claim_value() != claim)
        said = {"ok": True, "cleared": True, "next": "/", **({"nonce": nonce} if nonce else {}),
                **({"erase": "delete", "done": deleted} if deleted is not None else {})}
        return self._json(200, said, [*self._gone_cookies(), CLEAR_SITE])

    def _may_sign_out(self, pid: str) -> bool:
        """Count one sign-out of person ``pid``; False past SIGN_OUTS_PER_HOUR within the hour."""
        now = _fd().time.time()
        with self.signed_out_lock:
            count, since = self.sign_outs.get(pid, (0, now))
            if now - since >= 3600:
                count, since = 0, now
            if count >= _fd().SIGN_OUTS_PER_HOUR:
                return False
            if len(self.sign_outs) >= 4096:          # the newest people only
                for old in [p for p, (_, t) in self.sign_outs.items() if now - t >= 3600]:
                    del self.sign_outs[old]
            self.sign_outs[pid] = (count + 1, since)
            return True

    @classmethod
    def _gone_cookies(cls) -> list:
        """The Set-Cookie headers that expire this browser's session, device, preview and sign-up claim cookies. A
        browser that leaves is a stranger again: an invite link's preview (PREVIEW_COOKIE) is not shown to the next
        person at this computer."""
        return [cls._gone_cookie(name) for name in (COOKIE, door_seen.DEVICE_COOKIE, PREVIEW_COOKIE, CLAIM_COOKIE)]

    @staticmethod
    def _gone_cookie(name: str) -> tuple:
        """The Set-Cookie header that expires this door's cookie ``name``, with the attributes it was set with."""
        return ("Set-Cookie", f"{name}=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax")

    def _was_someone_else(self, subject: str) -> bool:
        """Whether this request's browser holds a live session of anyone but ``subject``, a person's id or
        door_logins.OWNER. The reply that then signs ``subject`` in also clears what the page stored and cached
        for the one before (CLEAR_SITE)."""
        c = self._cookie()
        if self._session():
            return subject != door_logins.OWNER
        person = self.tokens.person_session(c) if c else None
        if person is not None:
            return person[0] != subject
        return bool(c) and self.tokens.check("guest", c)

    @staticmethod
    def _session_cookie(value: str, max_age: int = SESSION_S, person: bool = False) -> str:
        # A person's cookie is Lax, so a link to the studio from a chat or a mail opens it signed in; a
        # cross-site POST still carries no cookie, and the door refuses a cookie mutation from another origin
        # (_foreign_origin). The owner's stays Strict.
        return (f"{COOKIE}={value}; Path=/; Max-Age={max_age}; HttpOnly; Secure; "
                f"SameSite={'Lax' if person else 'Strict'}")

    def _person(self) -> str:
        """The signed-in person of this request's cookie, who must still be in the registry, or ''. A cookie of
        the older kind (a nonce, no person) is no one here, as it is to _guest on a door with a registry."""
        session = self._person_session()
        return session[0] if session else ""

    def _person_session(self) -> "tuple[str, int, int] | None":
        """(person id, sign-in time, expiry) of _person's session, or None."""
        if not self.guest_codes or self.people is None:
            return None
        session = self.tokens.person_session(self._cookie())
        known = session is not None and self.people.get(session[0]) is not None and not self._is_suspended(session[0])
        if known:
            self.claim_table.spend_person(session[0])
        return session if known else None

    def _is_suspended(self, pid: "str | None") -> bool:
        return self.suspended is not None and pid is not None and self.suspended.since(pid) is not None

    def _suspended_who(self, who) -> bool:
        """Whether this request's person is suspended: a guest, or the person an agent belongs to."""
        return self._is_suspended(who[1] if who[0] == "guest" else self.tokens.agent_people.get(who[1])
                                  if who[0] == "agent" else None)

    def _suspended_cookie(self) -> bool:
        """Whether this browser's cookie is a good session of a suspended person, whom _person calls nobody: the
        pages that would treat them as a stranger tell them the one sentence."""
        session = self.tokens.person_session(self._cookie()) if self.suspended is not None else None
        return session is not None and self._is_suspended(session[0]) and self.people.get(session[0]) is not None

    def _refuse_suspended(self, extra=()):
        """What a suspended person's browser or agent gets for any request: the one sentence, as a page to a
        page's request, with the ``extra`` headers a caller adds (the line's CLOSE_HEADER)."""
        if self.command == "GET" and "text/html" in (self.headers.get("Accept") or ""):
            page = f'<!doctype html><meta charset="utf-8"><title>Account suspended</title><p>{SUSPENDED}</p>'
            return self._send(403, page.encode(), "text/html; charset=utf-8", [*PAGE_HEADERS, *extra])
        return self._json(403, {"error": SUSPENDED, "code": "suspended"}, list(extra))

    def _owner_since(self) -> int:
        """When the owner's login was last set (door_logins.Logins.owner_since), or 0 on a door that keeps no logins."""
        return self.logins.owner_since() if self.logins is not None else 0

    def _mint_owner_session(self, since: int, nonce: "str | None" = None) -> str:
        """A new owner session cookie's value, dated now, or a second after ``since`` when that is later. ``since``
        is the owner's login time (_owner_since) as the caller read it before it checked the request, so the session
        counts (_session takes only one dated after the login time), and the caller then checks that the login time
        is still ``since``. A session made before a change is never dated after it, because a change's time is a
        second after the clock's (door_logins.Logins.add), and the date is that one clock read's."""
        at = max(int(_fd().time.time()), since + 1)
        return self.tokens.mint(self.tokens.OWNER_SESSION, SESSION_S, nonce, at=at)

    def _session(self) -> str:
        """The valid owner session cookie's value, or '' (_owner_cookie_counts)."""
        c = self._cookie()
        return c if self._owner_cookie_counts(c) else ""

    def _owner_cookie_counts(self, value: str) -> bool:
        """Whether ``value`` is a valid owner session cookie. A session dated at or before the owner's login time
        (door_logins.Logins.owner_since) is valid no more, so setting or changing the login signs every other owner
        session out, and _account gives the browser that set it a new cookie. A cookie carries no sign-in time, but
        its expiry less SESSION_S is the date it was made or last re-issued with (_mint_owner_session)."""
        return self.tokens.owner_session(value) and int(value.split(".")[0]) - SESSION_S > self._owner_since()

    def _foreign_origin(self) -> "str | None":
        site = (self.headers.get("Sec-Fetch-Site") or "").lower()
        if site in ("cross-site", "same-site"):
            return "use the Bearer token across origins"
        origin = self.headers.get("Origin")
        if origin is None:
            return None
        host = self.headers.get("Host") or ""
        ok = {"https://" + host}
        try:
            name = urlsplit("//" + host).hostname
        except ValueError:                    # a malformed Host: https only
            name = None
        if name in ("127.0.0.1", "localhost", "::1"):
            ok.add("http://" + host)
        return None if origin in ok else "use the Bearer token across origins"

    def _cookie_refusal(self) -> "str | None":
        why = self._foreign_origin()
        if why or (self.headers.get("Origin") is None and self.command in ("GET", "HEAD")):
            return why
        if not self.tokens.csrf_form(self._cookie(), self.headers.get(CSRF_HEADER) or ""):
            return "a session call needs the console's CSRF token (reload /_kg/console)"
        return None

    def _cors(self) -> list:
        origin = self.headers.get("Origin")
        if not origin:
            return []
        return [("Access-Control-Allow-Origin", origin), ("Vary", "Origin"),
                ("Access-Control-Allow-Headers", "Authorization, Content-Type"),
                ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                ("Access-Control-Max-Age", "600")]

    def parse_request(self) -> bool:
        """The standard parse of a request's line and headers, then the one count of an action (_count_action), so
        every request the door reads counts once, whatever its method: also an OPTIONS the door answers in do_OPTIONS
        and one with no do_ method here, which the base class answers 501 without any of the door's
        code."""
        self._continue_owed, self._body_taken = False, 0    # the last request's, on a connection kept open
        if not super().parse_request():
            return False
        self._count_action()
        return True

    def do_GET(self):
        self._route()

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_GET

    def do_OPTIONS(self):
        if urlsplit(self.path).path.startswith("/_kg/api/"):
            self._unread_closes()
            self._send(204, b"", "text/plain", self._cors())
        else:
            self._route()

    def _no_action(self) -> bool:
        """Whether this request of a signed-in person's is none of their actions. This is the one list of them, which
        PERSON_DATA.md ("Temporary accounts") gives word for word:

        1. the studio page's own polls (_page_poll, each with its own method);
        2. the presence ping (a POST of PRESENCE);
        3. the page's read of the account's state (a GET of ACCOUNT?state);
        4. its question whether it is still signed in (a GET of /_kg/login?signed-in);
        5. the line page's own asks (a GET of LINE that asks for no page);
        6. the gateway's question about a session (a GET of GATE);
        7. a log out (a POST of LOGOUT; one that deletes the account deletes it);
        8. a request of the Welcome's film (FILM or a path under it, with any method).

        Each is sent by a page or the gateway by itself, or ends the sign-in, or asks for the film, which the door
        answers the same for every reader without asking who they are (Door._film), so none of them keeps a temporary
        account.
        Each of the first seven is that method only, so another method to the same path, such as a keep posted to
        ACCOUNT?state, is an action. Every other request of theirs, to any path, with any
        method and whatever the answer, is an action (_count_action)."""
        parts = urlsplit(self.path)
        path, query = parts.path, parts.query
        get, post = self.command == "GET", self.command == "POST"
        page = "text/html" in (self.headers.get("Accept") or "")
        return (_page_poll(self.command, self.path, self.headers)
                or post and path == PRESENCE
                or get and path == ACCOUNT and query == "state"
                or get and path == "/_kg/login" and query == "signed-in"
                or get and path == LINE and not page
                or get and path == GATE
                or post and path == LOGOUT
                or path == FILM or path.startswith(FILM + "/"))

    def _count_action(self) -> None:
        """A temporary account's time starts again at a request of its person's or of their agent's, in this one place,
        as each request is parsed (parse_request), before any path answers, so no route
        can answer before its touch.
        Every request of an agent's counts, whatever its method; one of the person's counts unless it is on the list
        of non-actions (_no_action). These count for nothing, because the door refuses them or the account is on its
        way out: a suspended person's requests and their agents', a person's write that another site sent
        (_foreign_origin), and any request for an account an erase holds (_held) or the sweep has marked going
        (Temporary.touch), so a delete that finishes at a later pass still finishes."""
        if self.temporary is None:
            return
        who = self.tokens.bearer(self.headers.get("Authorization") or "")
        if who is None:
            if self._no_action():
                return
            if self.command not in ("GET", "HEAD", "OPTIONS") and self._foreign_origin():
                return
            # the cookie's person, read as _person reads it but without spending their claims, which stays the
            # paths' own business
            session = self.tokens.person_session(self._cookie()) if self.guest_codes else None
            if session is None or self._is_suspended(session[0]):
                return
            who = ("guest", session[0])
        elif who[0] != "agent" or self._suspended_who(who):
            return
        temporary = self._temporary_of(who) if who[1] else ""
        # on an invite-only door one left from before is never renewed, so it goes at most an hour (two with a tab
        # open) after the door's last start
        if temporary and not self._held(who) and self.registration != "invite":
            self.temporary.touch(temporary)

    def _route(self):
        self._fresh_cookie, self._cache_control, self._seat_ends = None, "", None
        path = urlsplit(self.path).path
        # A Bearer token on any path that is the owner's, or that the door does not know, is a try at the owner token
        # (_token_try). An agent's token, which the door makes and nobody types, goes on uncounted, and so does an
        # empty one, which guesses nothing (a client whose token setting is unset sends one).
        header = self.headers.get("Authorization") or ""
        bearer = self.tokens.bearer(header)
        tried = header.startswith("Bearer ") and header[7:].strip() and (bearer is None or bearer[0] == "owner")
        limited = tried and not self._token_try(owner=bearer is not None)
        if path in ("/_kg/login", TEMPORARY):
            self._game_pass = self.headers.get(door_challenge.HEADER, "") if self.command == "POST" else ""
            try:
                if not limited:
                    return self._temporary() if path == TEMPORARY else self._login()
            finally:
                # An early refusal spends the pass too, unless the temporary accounts' captcha is off.
                if self._game_pass and (path != TEMPORARY or door_temporary.challenge_required(self.people)):
                    self._spend_pass(self._challenge_network())
        if limited:
            self._unread_closes()
            return self._json(429, {"error": SIGN_IN_LIMITED}, [("Retry-After", "600")])
        if path == FILM or path.startswith(FILM + "/"):
            return self._film(path)                    # the same for every reader, before any sign-in (_frontdoor_film)
        if path == door_challenge.PATH:
            return self._challenge()
        if path == JOIN:
            return self._join()
        if path == INVITE:
            return self._invite_page_call()
        if path == PUBLIC_PAGE:
            return self._public_page_call()
        if path == ACCOUNT:
            return self._account()
        if path == PRESENCE and self.tokens.bearer(self.headers.get("Authorization") or "") is None:
            return self._presence()                    # an agent's request there goes the way all of its requests go
        if path == GATE:
            return self._gate()
        if path == LOGOUT:
            return self._logout()
        if path == LINE:
            return self._line()
        if path.startswith("/_kg/api/"):
            return self._api(path[len("/_kg/api/"):])
        if path == OLD_VIEWER_BASE or path.startswith(OLD_VIEWER_BASE + "/"):
            return self._viewer_moved()
        who = self._who()
        bundle = PUBLIC_BUNDLE.fullmatch(self.path)
        if (who is None and self.command == "GET" and bundle and self.bundle_token
                and hmac.compare_digest(bundle.group(1) or bundle.group(2), self.bundle_token)
                and door_preview.body_length(self.headers) == 0):
            who = ("public", "")
        previewing = who is None and self._previewing()
        page = self.command == "GET" and "text/html" in (self.headers.get("Accept") or "")
        # A browser that left its sign-up and comes back to the studio's address would be shown the preview as
        # nobody, since no page of the preview sends the claim's pairing value. One whose claim names a sign-up that
        # is under way or made goes to the sign-in page instead, whose ask signs it in by the claim.
        # A visitor whose claim no sign-up bound, or whose claim is spent, sees the preview.
        if previewing and page and self._claim_state(paired=False) in (CLAIM_PENDING, CLAIM_MADE, CLAIM_REDEEMING):
            return self._to_sign_in()
        shown = self.preview         # one read: a reload sets it to None for a moment
        if previewing and path in door_preview.GUEST_PATHS and shown is not None and shown.takes_builds():
            return self._visitor_build(path, shown)
        if previewing and path == door_preview.SHARE_PATH and shown is not None and shown.takes_shares():
            return self._visitor_share(path, shown)
        if previewing and path == PUBLIC_INVITE_PATH and shown is not None:
            return self._public_ask(shown)
        if previewing and path == VISITOR_STATE_PATH and shown is not None:
            return self._visitor_state(shown)
        if (previewing and (path == VIEWER_BASE or path.startswith(VIEWER_BASE + "/")) and self.preview_mode == "public"
                and shown is not None and self._visitor_isa(path, shown)):
            return
        if previewing and self._preview(path):
            return
        if who is None:
            # Deny unauthenticated requests before reading their bodies; close when a body remains, or when a
            # proxy in front could read the request's length differently (two lengths, an empty one).
            self._unread_closes()
            if self._suspended_cookie():
                return self._refuse_suspended()      # their cookie is good, so they are told why it opens nothing
            if page:
                return self._to_sign_in(guest=previewing and self._public_preview() and not _protected_page(path))
            # the refusal says what the visitor's page says about registering, as _preview serves it: a page
            # stamped "invite" offers no registration, and "open" and "closed" keep
            # SIGN_IN
            shown = (self.preview_closed if self._paused() else self.preview) if previewing else None
            by_invite = shown is not None and shown.box.get(door_preview.REGISTRATION_MARK) == "invite"
            sign_in = _fd().FIRST_WORDS["sign-in"]["refused-invite" if by_invite else "refused"]
            said = ({"error": sign_in, "code": door_preview.SIGN_IN_CODE} if previewing
                    else {"error": "sign in (/_kg/login) or send Authorization: Bearer <token>"})
            return self._json(401, said, [("WWW-Authenticate", 'Bearer realm="kernelgod"')])
        if (self.command not in ("GET", "HEAD", "OPTIONS")
                and self.tokens.bearer(self.headers.get("Authorization") or "") is None):
            # Sibling modal.run apps are same-site; cookie mutation still needs exact origin.
            why = self._foreign_origin()
            if why:
                self._unread_closes()
                return self._json(403, {"error": why})
        # From here to the relays below, an answer that sends nothing on reads no body either: it answers at once and
        # closes the connection when a body was declared (_unread_closes), so a request that goes nowhere never
        # makes the door hold a body. The exceptions read a body of their own: the owner's console (_console), and
        # the snapshot's answer to a person in line (_unseated), a visitor's kind of read of at most 16 KiB.
        down = self.hooks.unavailable()
        if down:
            self._unread_closes()
            self.close_connection = True
            return self._json(503, {"error": f"this container stopped serving ({down}); retry"},
                              [("Retry-After", "5")])
        elsewhere = self.hooks.redirect_elsewhere(self.headers.get("Host"))
        if elsewhere:
            self._unread_closes()
            if self.command in ("GET", "HEAD"):
                self.send_response(307)
                self.send_header("Location", elsewhere.rstrip("/") + self.path)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            return self._json(409, {"error": "this deployment now runs on another "
                                             "web function", "url": elsewhere})
        if who[0] == "agent" and self._suspended_who(who):
            self._unread_closes()
            return self._refuse_suspended()          # a suspended person's agents are suspended with them
        if self._held(who):
            # nothing of theirs may be written back while their data is removed (door_erase.py)
            self._unread_closes()
            return self._json(503, {"error": "Your data is being removed. Try again in a minute."},
                              [("Retry-After", "30")])
        if who[0] != "public":
            self.hooks.on_request()       # owner or agent activity; an anonymous fetch is neither
        if who[0] == "guest":
            self._slide_session(who[1])
        elif who[0] == "owner":
            self._slide_owner_session()
        if self.room is not None and self._unseated(who, path):
            return
        if path == CONSOLE:
            return self._console(who)
        if path in ("/", KSCOPE_BASE, VIEWER_BASE):
            self._unread_closes()
            self.send_response(302 if path == "/" else 301)
            self.send_header("Location", (KSCOPE_BASE if path == "/" else path) + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path == "/mcp":
            return self._proxy(_fd().KSCOPE, self.path, who, "")
        if path.startswith(VIEWER_BASE + "/"):
            # A temporary account still needs its seat, then searches under the visitor's limits. The viewer
            # folds leading slashes into one, so even that spelling must never fall through to the signed-in relay.
            if ("/" + path[len(VIEWER_BASE):].lstrip("/") == door_preview.ISA_SEARCH
                    and self._temporary_of(who)):
                if (self.preview_mode == "public" and shown is not None
                        and self._visitor_isa(path, shown, temporary=True)):
                    return
                self._unread_closes()
                return self._json(403, {"error": "Temporary accounts can search only via GET on a public preview."})
            return self._proxy(_fd().VIEWER, self.path[len(VIEWER_BASE):], who, VIEWER_BASE)
        if path.startswith(KSCOPE_BASE + "/"):
            return self._proxy(_fd().KSCOPE, self.path[len(KSCOPE_BASE):], who, KSCOPE_BASE)
        self._unread_closes()
        return self._json(404, NOT_HERE)

    def _viewer_moved(self) -> None:
        """Answer the ISA viewer's old path, /viewer or /viewer/<rest>?<query>, with a 308 to /isa/<rest>?<query>
       . It comes before any sign-in, so a visitor's and a waiting person's old links reach the door's
        answers for /isa/ too, and it reaches no backend. A 308 keeps the method, the body and the query, so a
        KernelScope page that kept an old .../viewer/ base still posts its decodes. The rest and the query come from
        urlsplit, which leaves out any scheme, host and fragment. A rest with a dot segment, plain or encoded, between
        slashes or backslashes (a browser reads a backslash as a slash), or a Location that is not all printable ASCII,
        gets the door's 404, so the Location is always a path on this origin that stays under /isa/ however a browser
        resolves it. The body stays unread, so a request that
        declared one has its connection closed after the answer (_unread_closes). Nothing stores the 308
        (no-store), so a door put back to one that serves the viewer at /viewer/ answers it there again at once,
        and a page opened at /isa/ in the meantime gets that door's answer for an unknown path (a 404, or the
        sign-in for someone not signed in) until it is opened at /viewer/ again."""
        url = urlsplit(self.path)
        rest = url.path[len(OLD_VIEWER_BASE) + 1:]
        location = VIEWER_BASE + "/" + rest + ("?" + url.query if url.query else "")
        self._unread_closes()
        if (any(_DOT_SEGMENT.fullmatch(part) for part in re.split(r"[/\\]", rest))
                or not _PRINTABLE.fullmatch(location)):
            return self._json(404, NOT_HERE)
        self.send_response(308)
        self.send_header("Location", location)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()


    def _challenge_network(self) -> str:
        return door_logins.wide_network_of(self._client_addr())

    def _spend_pass(self, network: str, *, login=False, known=False) -> bool | door_challenge.Reservation | None:
        key, self._game_pass = self._game_pass, ""
        return self.challenges.spend(network, key, login=login, known=known)

    def _challenge(self):
        if self.command in ("GET", "HEAD"):
            self._unread_closes()
            return self._send(200, CHALLENGE_JS, "text/javascript; charset=utf-8")
        if self.command != "POST":
            self._unread_closes()
            return self._json(405, {"error": "GET or POST"})
        length = door_preview.body_length(self.headers)
        if length is None or length > 4096:
            self._unread_closes()
            return self._json(413, {"error": "A captcha takes at most 4 KB."})
        if not self._own_page_post():
            self._unread_closes()
            return self._json(403, {"error": "Solve the captcha on this page."})
        body = self._body()
        if body is None:
            return
        try:
            status, reply = self.challenges.answer(self._challenge_network(), _object(body))
        except (ValueError, RecursionError):
            return self._json(400, {"error": "Send {} for a picture, or a click on one."})
        return self._json(status, reply, [("Retry-After", str(reply["wait"]))] if status == 429 else [])

    def _login(self):
        if self.command != "POST":
            self._unread_closes()                      # only a POST's body is ever read here
        if self.command == "GET" and urlsplit(self.path).query == "signed-in":
            # The sign-in page's own question. A link from another site brings no Strict owner cookie, so the door
            # sends a browser that is still signed in here too; this same-site request carries the cookie. Only the
            # cookie counts, because a page sends no token, and a token gets no quicker check here than elsewhere.
            # It carries the Strict claim cookie too, and the claim's pairing value that the join page kept, so a
            # browser whose own sign-up finished after it left the join page is signed in here, and one whose sign-up
            # is still under way is told so. Only the door's own pages ask, as at the join page's ask (_join). A claim
            # that signs this browser in to nothing says why, as there: the one sentence
            # of a suspension or of a gone account, or made_elsewhere for a browser on another network than its
            # sign-up's.
            if self._foreign_origin():
                return self._json(403, {"error": FOREIGN_ASK})
            signed = bool(self._session() or self._guest())
            if not signed and self._suspended_cookie():
                # A suspended person's cookie, which every other request of it is told already. A page that asks
                # after a delete whose answer it could not read (behind the gateway, whose gate answers a suspended
                # cookie with its own unmarked 401) shows the sentence, since nothing was erased, and clears nothing.
                return self._json(200, {"signed_in": False, "code": "suspended", "error": SUSPENDED})
            claimed, why = ([], "") if signed else self._redeem_claim()
            if why in ("suspended", "gone"):
                return self._claim_refusal(why)
            under_way = not (signed or claimed) and (why == "pending" or not why and self._claim_state() in (
                CLAIM_PENDING, CLAIM_MADE, CLAIM_REDEEMING))
            signed = signed or bool(claimed)
            headers = claimed
            # With a browser cookie, defer the captcha's prompt until the POST can check it against the username.
            if (not signed and self.logins is not None and not self._cookie(KNOWN_COOKIE)
                    and self.challenges.owed(self._challenge_network())):
                headers = [("X-KG-Challenge", "required")]
            # An expired tab with a pending sign-up needs sign-in to keep its original destination.
            if not signed and not under_way and not why and self._public_preview():
                headers.append(("X-KG-Preview", "1"))
            return self._json(200, {"signed_in": signed, **({"signing_up": True} if under_way else {}),
                                    **({"made_elsewhere": True} if why == "network" else {})}, headers)
        if self.command in ("GET", "HEAD"):
            page = self.signin_html if self.logins is not None else self.login_html or login_page()
            return self._send(200, page, "text/html; charset=utf-8",
                              [("Content-Security-Policy",
                                "default-src 'none'; script-src 'unsafe-inline'; "
                                "style-src 'unsafe-inline'; connect-src 'self'; "
                                "form-action 'self'; frame-ancestors 'none'"),
                               ("Referrer-Policy", "no-referrer")])
        if self.command != "POST":
            return self._json(405, {"error": "GET or POST"})
        if not _digits(self.headers.get("Content-Length") or "0") or \
                _length_over(self.headers.get("Content-Length") or "0", 4096):
            self.close_connection = True       # a sign-in is a few hundred bytes
            return self._json(413, {"error": "a sign-in body is at most 4 KB"})
        # No other site may sign a visitor's browser in, with a code or a token of its own (a form needs no
        # preflight): a browser names the site a POST comes from, and one that is not this door's is refused.
        # A script without an Origin can still use a token or code. Passwords need the page's Origin.
        if self._foreign_origin():
            self.close_connection = True
            return self._json(403, {"error": "sign in from the studio's own sign-in page"})
        body = self._body()
        if body is None:
            return
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            req = None
        if not isinstance(req, dict):
            return self._json(400, {"error": "a JSON object body"})
        if "username" in req or "password" in req:
            return self._password_sign_in(req)
        ok = by_code = owner_code = False
        person = None
        said = "wrong token or expired code"
        since = self._owner_since()          # an owner code is bound to it, and an owner session made below counts after it
        if isinstance(req.get("token"), str) and req["token"].strip():
            ok = self.tokens.bearer("Bearer " + req["token"]) == ("owner", "")
            if not self._token_try(owner=ok):
                return self._json(429, {"error": SIGN_IN_LIMITED}, [("Retry-After", "600")])
            said = ("That is not this deployment's owner token. Copy all of it; a "
                    "redeploy with new tokens ends old sign-ins.")
        elif isinstance(req.get("code"), str):
            by_code = True
            code = req["code"]
            ok, subject = self.tokens.check_code(code, since)
            said = ("This sign-in link expired or was already used. For a new one, run uv run deploy.py open "
                    "where you installed the studio.")
            owner_code = ok and subject == OWNER_SUBJECT
            person = None if owner_code else subject
            # a door with a registry mints guests' codes for people only, and a door without one never
            # does; an owner code is the owner's own link, good on any door
            if ok and not owner_code and (person is None) != (self.people is None):
                ok = False
            elif ok and person is not None and self.people.get(person) is None:
                ok, said = False, ("This sign-in link names a person this studio does not know. "
                                   "Ask its owner for a new link.")
            elif ok and self._is_suspended(person):
                ok, said = False, SUSPENDED              # and the code stays unused, for after a resume
            elif ok and person is not None and self.logins is not None and self.logins.username_of(person):
                # a code minted before the person set their login: nothing signs them in but their password
                ok, said = False, "This person signs in with their username and password."
            ok = ok and self._spend_code(code)
            # A spent link of a person this door knows: when this browser is still signed in as that person it
            # goes on to the studio (whose page says if their workspace was removed); otherwise only the owner
            # can send a new link.
            parts = code.split(".")
            named = parts[2] if len(parts) == 4 and parts[2] != OWNER_SUBJECT else None
            if not ok and named is not None and self.people is not None and self.people.get(named) is not None \
                    and not self._is_suspended(named):
                if self._guest() == named:
                    return self._json(200, {"ok": True}, self._preview_dropped())
                said = "This sign-in link expired or was already used. Ask the studio's owner for a new sign-in link."
        else:       # no token (or an empty box) and no code: nothing to check
            return self._json(400, {"error": "The owner token box is empty: paste the owner token."})
        if not ok:
            # answered at once, as every refusal of a token, a code or an invite is, so a refusal holds its
            # connection's thread no longer than its answer takes
            return self._json(403, {"error": said})
        # a code is a guest's sign-in when the door hands codes to other people (guest_codes). The
        # check that passed decides it, never which keys the body holds: an empty "token" beside a
        # guest's code must not make an owner session. An owner code makes an owner session on any door.
        kind = "guest" if self.guest_codes and by_code and not owner_code else self.tokens.OWNER_SESSION
        if kind == "guest" and person is not None:
            kind = "person"
            cookies = self._person_cookies(person)
            session = ""
        else:
            session = (self._mint_owner_session(since) if kind == self.tokens.OWNER_SESSION
                       else self.tokens.mint(kind, SESSION_S))
            if kind == self.tokens.OWNER_SESSION and self._owner_since() != since:
                return self._json(409, {"error": door_logins.OWNER_LOGIN_CHANGED})   # set again while this ran
            cookies = [("Set-Cookie", self._session_cookie(session)), *self._preview_dropped()]
            if self._was_someone_else(door_logins.OWNER if kind == self.tokens.OWNER_SESSION else ""):
                cookies.append(CLEAR_SITE)
        # a guest is named as the serve names them (Door._proxy), so their work traces to the code
        _fd().audit(f"sign-in with {f'code {short_id(code)}' if by_code else 'the owner token'} at {_utc(_fd().time.time())}: "
              + (f"guest session guest-{session.split('.')[1]}" if kind == "guest"
                 else f"person session guest-{person}, at most {PERSON_MAX_S // 86400} days" if kind == "person"
                 else f"owner session {short_id(session)}"))
        return self._json(200, {"ok": True}, cookies)

    def _own_page_post(self) -> bool:
        """Whether this POST is a same-origin JSON request, as only the door's own pages send: another site's
        form (text/plain, which needs no preflight) or fetch is neither."""
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        return not self._foreign_origin() and ctype == "application/json" and self.headers.get("Origin") is not None

    def _client_addr(self) -> str:
        """The client's address for the counts by address (failed sign-ins, a visitor's requests), or '' when
        the door cannot tell clients apart: a proxy on this box that does not forward addresses makes every client
        127.0.0.1, and so does one that forwards the address it was itself reached from on loopback (the gateway
        behind Tailscale Funnel), and one count for all of them would let anyone lock everyone out (a proxy that
        can tell its clients apart keeps the count by address then)."""
        addr = self.client_address[0]
        if self.forwarded_for:
            sent = self.headers.get_all("X-Forwarded-For") or []
            addr = (sent[-1].split(",")[-1].strip()[:64] if sent else "") or addr
        return "" if addr in ("127.0.0.1", "::1", "::ffff:127.0.0.1") else addr

    def _person_cookies(self, pid: str) -> list:
        """The reply headers of a person's new session: its cookie, a device cookie for a browser that has none,
        and, for a browser that was someone else's until now, a new device cookie and the clearing of what the
        page stored for them. The session's sign-in time is moved past one this person signed out of within the
        same second, which would otherwise end the new session too; a sign-in of theirs elsewhere in a second it
        was moved to is then the same session, and the two end together."""
        signed_in = int(_fd().time.time())
        while _session_digest(f".{pid}-{signed_in}.") in self.signed_out:
            signed_in += 1
        session, max_age = self.tokens.mint_person(pid, signed_in)
        cookies = [("Set-Cookie", self._session_cookie(session, max_age, person=True))]
        changed = self._was_someone_else(pid)
        if self.seen_key is not None and (changed or door_seen.device_of(self.headers.get("Cookie") or "") is None):
            cookies.append(("Set-Cookie", door_seen.new_device()[1]))
        if changed:
            cookies.append(CLEAR_SITE)
        return cookies + self._preview_dropped() + self._claim_dropped()

    def _preview_dropped(self) -> list:
        """The expiry of this browser's kg_preview cookie when it holds one, for every reply that signs it in: signed
        in, the preview is no longer theirs to fall back to when the session lapses or is forgotten."""
        return [self._gone_cookie(PREVIEW_COOKIE)] if self._cookie(PREVIEW_COOKIE) else []

    def _claim_dropped(self) -> list:
        """The expiry of this browser's sign-up claim cookie when it holds one of this door's, for every reply that
        signs a person in: the browser that takes the reply needs no claim. A claim another door on the same host made
        is left to that door. The door's row of the claim stays until it is used, ended or expires, or until a request
        comes in signed in as its person (ClaimTable.spend_person), because the reply of a sign-up may never reach
        the browser."""
        return [self._gone_cookie(CLAIM_COOKIE)] if self._claim_value(paired=False) else []


    def _password_try(self, username: str, *, browser: str | None = None) -> "tuple[object, int]":
        """Count one try of ``username``'s password as wrong, before it is checked, so tries made at the same
        moment cannot all pass: (give_back, 0), where ``give_back(right)`` takes the count back when the
        password was right, or was never checked. Or (None, the seconds to wait) when the try is refused,
        which reads no password and counts nowhere.

        The client's network has its own count of 10 per 10 minutes over all usernames. The username's
        tries are counted by where they come from (door_logins.NameTries), so that failing a person's
        sign-in does not keep the person out: a browser that signed in to the login before is
        under no count but its own wait, not the network's either, which strangers behind the same
        address could spend, and on a door that is told addresses the networks that failed on
        the name, the networks that did not, and the clients with no network each have a count. A door that
        is not told addresses has one count per username for every browser it does not know, as it always
        had. That is every client of a door behind a proxy that forwards no address, and there the known
        browser is what keeps a stranger from locking a person out."""
        address, name = self._address_key(), door_logins.fold(username)[:64]
        if browser is None:
            browser = self._known_browser(name)
        place = f"browser {browser}" if browser else door_logins.wide_network_of(self._client_addr())
        # each count is given back by the time it was taken at, never "the newest", which may be another
        # request's from the same address
        by_address = bool(address) and not browser
        at = self.fails.take_at(address, door_logins.ADDRESS_FAILS) if by_address else 0.0
        if at is None:
            return None, 600
        by_place = bool(browser or address)
        if by_place:
            wait_s, taken = self.name_tries.take(name, place, known=bool(browser))
        else:
            taken = self.name_fails.take_at(name, door_logins.USERNAME_FAILS)
            wait_s = 600 if taken is None else 0
        if wait_s:
            if by_address:
                self.fails.refund(address, at)
            return None, math.ceil(wait_s)

        def give_back(right: bool) -> None:
            if by_address:
                self.fails.refund(address, at)
            if by_place:
                self.name_tries.give_back(name, place, taken, right)
            else:
                self.name_fails.refund(name, taken)
        return give_back, 0

    def _typed_again(self, subject: str, username: str, password: str) -> "tuple[int, str, str, list] | None":
        """Whether ``password`` is that of ``subject``'s login ``username``, typed again to confirm a change to their
        own account: None when it is, else the refusal's status, code, words and headers. The code is password_now
        for a wrong or limited try, and the hash's own refusal code (busy) when no try was made. The try is counted
        and limited as a sign-in's (_password_try), so it is no faster a way to guess a password than the sign-in
        page."""
        give_back, wait_s = self._password_try(username)
        if wait_s:
            return 429, "password_now", SIGN_IN_LIMITED, [("Retry-After", str(wait_s))]
        try:
            right = self.logins.verify(username, password) == subject
        except door_people.PeopleRefusal as exc:          # too many sign-ins hashing at once: no try was made
            give_back(False)
            return exc.http_status, exc.code, str(exc), []
        if not right:
            return 403, "password_now", "Wrong password.", []
        give_back(True)
        return None

    def _spend_code(self, code: str) -> bool:
        """Mark the sign-in code ``code`` used -> whether it was unused, so each code is good once. A used code is
        remembered until it expires."""
        with self.used_lock:
            now = _fd().time.time()
            for c, exp in list(self.used_codes.items()):
                if exp < now:
                    del self.used_codes[c]
            if code in self.used_codes:
                return False
            self.used_codes[code] = int(code.split(".", 1)[0])
            return True

    def _give_back_code(self, code: str) -> None:
        """Make the sign-in code ``code``, which _spend_code marked used for a request that then failed, good again."""
        with self.used_lock:
            self.used_codes.pop(code, None)

    def _owner_code(self, proof, since: int) -> str:
        """``proof`` when it is the code of an owner sign-in link (uv run deploy.py open) made under the owner's login
        time ``since`` (Tokens.check_code) and not used yet, else ''."""
        if not isinstance(proof, str) or not proof.strip():
            return ""
        code = proof.strip()
        ok, subject = self.tokens.check_code(code, since)
        with self.used_lock:
            return code if ok and subject == OWNER_SUBJECT and code not in self.used_codes else ""

    def _owner_proof_refusal(self, proof, since: int) -> "tuple[int, str, str, list] | None":
        """Whether ``proof`` is what only the owner holds, which the owner's first login asks for: the code of a new
        owner sign-in link (_owner_code), or the owner token. None when it is, else the refusal's status, code
        (owner_proof), words and headers. A right code is not counted, as the sign-in page counts none; anything else
        counts as a try at the owner token (_token_try), so it is no faster a way to guess one than the sign-in page.
        A code is spent only with the login it sets (Door._account), so a refusal for another reason leaves the link
        good for the next try."""
        proof = proof.strip() if isinstance(proof, str) else ""
        if not proof:
            return 403, "owner_proof", OWNER_PROOF_ASKED, []
        if self._owner_code(proof, since):
            return None
        ok = self.tokens.bearer("Bearer " + proof) == ("owner", "")
        if not self._token_try(owner=ok):
            return 429, "owner_proof", SIGN_IN_LIMITED, [("Retry-After", "600")]
        if not ok:
            return 403, "owner_proof", OWNER_PROOF_WRONG, []
        return None

    def _token_try(self, owner: bool) -> bool:
        """Count a try at the owner token, the right one (``owner``) or a wrong one, against the client's network,
        before the request goes on -> whether it may. The right one is given back at once, so only wrong ones stay
        counted: door_logins.ADDRESS_FAILS of them in 10 minutes, in a count of their own beside the wrong
        passwords' (_password_try). Once a network has spent it, no try of it goes on, the right one included, so a
        guess at an owner token that its owner typed learns nothing more there, in the sign-in page's box or in an
        Authorization header. A network is an IPv4 address or an IPv6 /48 (door_logins.wide_network_of), because a
        home line is often given a /56 and a site a /48; an address that is not global counts by itself. A door
        that is not told addresses counts nothing here: it sees every client at its proxy's address, and one count
        for all of them would let anyone keep the owner out. A client the door sees at 127.0.0.1 has no network,
        and is not counted either."""
        address = self._client_addr() if self.forwarded_for and self.token_fails is not None else ""
        if not address:
            return True
        network = door_logins.wide_network_of(address) or address
        at = self.token_fails.take_at(network, door_logins.ADDRESS_FAILS)
        if at is None:
            return False
        if owner:
            self.token_fails.refund(network, at)
        return True

    def _password_sign_in(self, req: dict):
        """POST /_kg/login {"username", "password"}: the session of whoever holds that login, a person or the
        owner. A wrong username and a wrong password get the same answer after the same work (Logins.verify),
        and failures are limited by address and by username. The password is read here and goes nowhere else."""
        if self.logins is None:
            return self._json(404, {"error": "this studio signs nobody in with a password"})
        if not self._own_page_post():
            if self.headers.get("Origin") is None and self.challenges.owed(self._challenge_network()):
                return self._json(403, door_challenge.CLI_REQUIRED)
            return self._json(403, {"error": "sign in from the studio's own sign-in page"})
        username, password = req.get("username"), req.get("password")
        if set(req) != {"username", "password"} or not isinstance(username, str) or not isinstance(password, str):
            return self._json(400, {"error": "Type your username and your password."})
        # Use the same verified browser for the password limits and the network's captcha.
        browser = self._known_browser(door_logins.fold(username)[:64])
        give_back, wait_s = self._password_try(username, browser=browser)
        if wait_s:
            return self._json(429, {"error": SIGN_IN_LIMITED}, [("Retry-After", str(wait_s))])
        network = self._challenge_network()
        reservation = self._spend_pass(network, login=True, known=bool(browser))
        if reservation is None:
            give_back(False)
            return self._json(403, door_challenge.REQUIRED)
        outcome = "unchecked"
        refusal = None
        try:
            since = self._owner_since()                     # an owner session made below counts only after it
            subject = self.logins.verify(username, password)
            if subject is not None and subject != door_logins.OWNER and self.people.get(subject) is None:
                subject = None                             # a login whose person the owner forgot
            outcome = "wrong" if subject is None else "right"
        except door_people.PeopleRefusal as exc:          # too many sign-ins hashing at once: no try was made
            refusal = exc
        finally:
            self.challenges.finish(reservation, outcome)
        if refusal is not None:
            give_back(False)
            return self._json(refusal.http_status, {"error": str(refusal)})
        if subject is None:
            headers = [("X-KG-Challenge", "required")] if network and not browser else []
            return self._json(403, {"error": SIGN_IN_WRONG}, headers)
        give_back(True)
        if self._is_suspended(subject):              # said to the right password alone
            return self._json(403, {"error": SUSPENDED, "code": "suspended"})
        if subject == door_logins.OWNER:
            session = self._mint_owner_session(since)
            if self._owner_since() != since:          # the owner's login was set while this password was checked
                return self._json(409, {"error": door_logins.OWNER_LOGIN_CHANGED})
            _fd().audit(f"sign-in with the owner's password at {_utc(_fd().time.time())}: owner session {short_id(session)}")
            return self._json(200, {"ok": True}, [("Set-Cookie", self._session_cookie(session)),
                                                  *([CLEAR_SITE] if self._was_someone_else(subject) else [])]
                              + self._preview_dropped() + self._known_cookie(username))
        _fd().audit(f"sign-in with a password at {_utc(_fd().time.time())}: person session guest-{subject}, "
              f"at most {PERSON_MAX_S // 86400} days")
        return self._json(200, {"ok": True}, self._person_cookies(subject) + self._known_cookie(username))

    def _account(self):
        """ACCOUNT: the page (GET), who this browser is and whether it may set a login (GET ?state), and the
        setting of one (POST {"username", "password"}, and the "person" the page showed, which an older page leaves
        out). A person sets theirs once and it stays; the owner sets their first one with a new owner sign-in link or
        the owner token (owner_proof), and may set it again with the password it replaces (password_now). Nobody sets
        anyone else's, so there is no reset."""
        query = urlsplit(self.path).query
        if self.command != "POST":
            self._unread_closes()                      # only a POST's body is ever read here
        if self.command in ("GET", "HEAD") and not query:
            return self._send(200, ACCOUNT_HTML.encode(), "text/html; charset=utf-8", PAGE_HEADERS)
        since = self._owner_since()            # an owner's change is let in by it, and refused once it moves (add)
        owner_session = self._session()
        session = None if owner_session else self._person_session()
        subject = door_logins.OWNER if owner_session else session[0] if session else ""
        # The owner token could have made a session whose sign-in is from before the door's move to its own key, so
        # such a session of a person with no login sets none, which would let its maker in after the old key's window
        # ends (Tokens.before_move). The sign-in is the one this request was let in with, read once, so nothing that
        # happens while the body is read (the cookie's expiry, a sign-out, the window's end) changes the answer.
        moved = self.tokens.before_move(session[1]) if session else None
        if not subject and self._suspended_cookie():
            self.close_connection = True               # a post's body is not read, so nothing reads it as a request
            # a post here erases nothing, and says so as _erase_own's refusals do, so the studio page's delete tells
            # the person why rather than that the delete may have gone through
            return self._json(403, {"error": SUSPENDED, "code": "suspended",
                                    **({"refused": "erase"} if self.command == "POST" else {})})
        if self.command == "GET" and query == "state":
            if self.logins is None or not subject:
                return self._json(200, {"who": None, "username": None, "can_set": False, "erase": []})
            username = self.logins.username_of(subject)
            person = subject != door_logins.OWNER
            temporary = self._temporary_of(("guest", subject)) if person else ""
            moved = moved if username is None else None        # a person with a login keeps it, and needs no word
            return self._json(200, {"who": "person" if person else "owner",
                                    # whom the page shows: an erase it sends names them (Door._erase_own)
                                    "person": subject,
                                    "username": username,
                                    # an invite-only door keeps no temporary account (_account), so it offers none,
                                    # and a sign-in from before the door's move to its own key sets no login
                                    "can_set": not person or username is None and not moved
                                    and not (temporary and self.registration == "invite"),
                                    # which the page then says, in place of the form
                                    **({"before_move": self._before_move_words(moved)} if moved else {}),
                                    # a temporary account (door_temporary.py): deleted idle_s seconds after its last
                                    # action, or POLLING_IDLE_S while a tab of it stays open, unless a username and a
                                    # password keep it, and deleted with no password asked, since it has none. Its
                                    # open tabs ping PRESENCE every presence_s seconds (Door._presence).
                                    **({"temporary": True, "idle_s": door_temporary.IDLE_S,
                                        "presence_s": door_temporary.PRESENCE_EVERY_S} if temporary else {}),
                                    # what this person may erase of their own (Door._erase_own)
                                    "erase": ["delete"] if temporary else
                                    list(door_erase.MODES) if person and self.erasing is not None else [],
                                    # the invites they may make (_person_invite), where they may make any
                                    **({"invites": mine} if (mine := self._invites_of(subject)) else {})})
        if self.command != "POST":
            self.close_connection = True
            return self._json(405, {"error": "GET or POST"})
        if not _digits(self.headers.get("Content-Length") or "0") or \
                _length_over(self.headers.get("Content-Length") or "0", 8192):
            self.close_connection = True
            return self._json(413, {"error": "a login is at most 8 KB"})
        if not self._own_page_post():
            self.close_connection = True
            return self._json(403, {"error": "a login is set from the studio's own page"})
        body = self._body()
        if body is None:
            return
        try:
            req = _object(body)
        except ValueError:
            return self._json(400, {"error": "a JSON object body with a username and a password"})
        if self.logins is None:
            return self._json(404, {"error": "this studio signs nobody in with a password"})
        if not subject:
            return self._json(401, {"error": "Sign in first."})
        if "erase" in req:
            return self._erase_own(subject, req)
        # A login set and an invite may name the person the page showed (the studio's account box its data-kg-person,
        # the account page its ?state's person), because its tab may have outlived its sign-in: someone else who
        # signed in since in this browser sends their cookie with it, and would get the login or the invite.
        # One that names someone else is refused before anything is checked, counted or written. One that names
        # nobody (an older page) is taken as before.
        if "person" in req:
            if req["person"] != subject:
                return self._json(409, {"error": OTHER_SIGN_IN, "code": "other_sign_in"})
            req = {k: v for k, v in req.items() if k != "person"}
        if "invite" in req:
            return self._person_invite(subject, req)
        owner = subject == door_logins.OWNER
        if moved and self.logins.username_of(subject) is None:     # one with a login is refused below (has_login)
            return self._json(403, {"error": self._before_move_words(moved), "code": "before_move"})
        temporary = "" if owner else self._temporary_of(("guest", subject))
        if temporary:
            # Keeping a temporary account makes an account, so it meets a sign-up's refusals: an invite-only door
            # (one made before the owner chose invite-only stays temporary), the owner's pause and the busy box.
            if self.registration == "invite":
                return self._json(403, {"code": "invite_only",
                                        "error": "Accounts here are by invite, so a temporary one is not kept."})
            if self._paused():
                return self._json(503, {"error": SIGN_UPS_PAUSED, "code": "signups_paused", "retry": True},
                                  [("Retry-After", "3600")])
            if self._busy():
                return self._json(503, door_load.refusal(), [("Retry-After", str(door_load.RETRY_AFTER_S))])
        password_now = req.pop("password_now", None) if owner else None
        owner_proof = req.pop("owner_proof", None) if owner else None
        first_owner_login = False
        tries, counted_at = "", 0.0
        try:
            if set(req) != {"username", "password"}:
                raise door_people.PeopleRefusal("bad_login", "a login is a username and a password")
            username = door_logins.check_username(req["username"], owner=owner)
            door_logins.check_password(req["password"])
            if not owner and self.logins.username_of(subject) is not None:
                raise door_people.PeopleRefusal("has_login", "You already have a username and password.", 409)
            if owner and (current := self.logins.username_of(subject)) is not None:
                # The owner's login, once set, changes only with the password it replaces, so a page of this origin
                # that sends the owner's cookie cannot set a login of its own and keep the owner's powers once it
                # closes
                if not isinstance(password_now, str) or not password_now:
                    raise door_people.PeopleRefusal(
                        "password_now", "Type your password now to change your username or password. If this page "
                        "has no field for it, reload the page.", 403)
                wrong = self._typed_again(subject, current, password_now)
                if wrong:
                    # a busy hash (door_logins) made no try, so only a wrong or limited try names the password
                    status, code, error, headers = wrong
                    return self._json(status, {"error": error, "code": code}, headers)
            elif owner:
                # The owner's first login asks for a new owner sign-in link or the owner token, which a page of this
                # origin that sends the owner's cookie never holds, so such a page cannot set the owner's first login
                # and keep the owner's powers by it once it closes
                wrong = self._owner_proof_refusal(owner_proof, since)
                if wrong:
                    status, code, error, headers = wrong
                    return self._json(status, {"error": error, "code": code}, headers)
                first_owner_login = True
            if temporary:
                # Anyone can make a temporary account, so its answer that a name is taken counts against the address
                # as a sign-up's does (_new_account), and is given back when the name was free.
                tries = self._address_key()
                counted_at = self.fails.take_at(tries, door_logins.ADDRESS_FAILS) if tries else 0.0
                if counted_at is None:
                    raise door_people.PeopleRefusal("tries_limited", SIGN_UP_TRIES, 429)
            if (self.logins.taken(username) or temporary and self.people.labelled(username)) and not owner:
                raise door_people.PeopleRefusal("username_taken", "That username is taken. Choose another.", 409)
            if tries:
                self.fails.refund(tries, counted_at)
            hashed = door_logins.hash_password(req["password"])
            # A kept account's login is written first, and its row goes after: a person with a login is never
            # temporary (_temporary_of), and the sweep drops a row that names one, so nothing is undone when the
            # login cannot be written, and a door that stops in between keeps the account. The sweep looks and
            # deletes under the same lock, so it never deletes an account whose login is written here.
            with self.keeping or contextlib.nullcontext():
                if temporary and self._held(("guest", subject)):
                    raise door_people.PeopleRefusal("unknown_person", "Sign in first.", 401)   # the sweep took it
                # An owner link's code is spent here, with the first login it sets, so a refusal before this point
                # (a taken name, a busy hash) leaves the link good for another try, and of two posts of one code
                # only one sets a login. A login that is then not written gives the code back.
                link_code = self._owner_code(owner_proof, since) if first_owner_login else ""
                if link_code and not self._spend_code(link_code):
                    raise door_people.PeopleRefusal("owner_proof", OWNER_PROOF_WRONG, 403)
                try:
                    # by the door's clock, which the owner's sessions are judged by (_session); an owner's change
                    # is refused when another one landed since this request was let in
                    created = self.logins.add(username, hashed, subject, clock=_fd().time.time,
                                              expect_since=since if owner else None)
                except BaseException:
                    if link_code:
                        self._give_back_code(link_code)
                    raise
                if not owner and self.people.get(subject) is None:
                    self.logins.remove(subject)         # forgotten while the password was hashed
                    raise door_people.PeopleRefusal("unknown_person", "Sign in first.", 401)
            if temporary:
                self.temporary.drop(subject)            # else the sweep drops it at the person's time
        except door_people.PeopleRefusal as exc:
            return self._json(exc.http_status, {"error": str(exc), "code": exc.code})
        if owner:
            # The new login ends every owner session made before it (_session), this browser's too, so this browser
            # gets a new cookie. It keeps the old one's nonce, and with it the console's CSRF token (Tokens.csrf).
            # A change that landed meanwhile ends it too, and this login with it, so the browser gets no cookie and
            # is told to sign in again.
            value = self._mint_owner_session(created, owner_session.split(".")[1])
            if self._owner_since() != created:
                _fd().audit(f"the owner set a username and password at {_utc(_fd().time.time())}, and another change "
                            "overtook it")
                return self._json(409, {"error": door_logins.OWNER_LOGIN_CHANGED})
            self._fresh_cookie = (self._session_cookie(value), f"owner session {short_id(value)}")
        if temporary:
            _fd().audit(f"guest-{subject} kept their temporary account with a username and password at {_utc(_fd().time.time())}")
        _fd().audit(f"{'the owner' if owner else f'guest-{subject}'} set a username and password at {_utc(_fd().time.time())}")
        return self._json(200, {"ok": True, "who": "owner" if owner else "person", "username": username,
                                "can_set": owner,
                                **({"invites": mine} if not owner and (mine := self._invites_of(subject)) else {})})

    def _before_move_words(self, moved: int) -> str:
        """BEFORE_MOVE for a move on the second ``moved``, with the invite a sign-up needs on a door that takes none
        without one: every door but one whose preview is public and whose registration is open (Door._join's
        open_door)."""
        open_door = self.preview is not None and self.preview_mode == "public" and self.registration != "invite"
        invite = "" if open_door else " by a new invite from the studio's owner"
        return BEFORE_MOVE.format(day=_day(moved), invite=invite)

    def _erase_own(self, subject: str, req: dict):
        """POST ACCOUNT {"erase": "reset" or "delete", "password", "person"}: the signed-in person's erase of their
        own data (door_erase.py), with their password typed again and limited as a sign-in is. The caller checked
        that this is a same-origin JSON post from the door's own page. A delete ends every session of theirs, because
        the registry no longer holds them, and this reply clears this browser's cookies. A reset keeps the account
        and its sessions: it removes data, not the sign-in.

        Every refusal says it is the door's own ("refused": "erase"), and nothing was erased after one. The studio
        page tells it that way from a proxy's error, which may come after the door went on and erased. The yes
        echoes the page's own random value for this erase ({"nonce"}, of the pages' form LOGOUT_NONCE, and only
        then), so a page tells it from a recorded yes to an earlier erase that a proxy or a cache
        replays. Only the yes echoes it, and the door neither logs nor keeps it."""
        def refuse(status, error, headers=()):
            return self._json(status, {"error": error, "refused": "erase"}, headers)

        mode, password, nonce = req.get("erase"), req.get("password"), req.get("nonce")
        # A temporary account has no password (door_temporary.py), so its delete is confirmed by the typed word
        # "delete" instead, and it has no reset: its owner deletes it, or keeps it with a username and a password.
        temporary = bool(self._temporary_of(("guest", subject))) if subject != door_logins.OWNER else False
        if temporary:
            if set(req) - {"person", "nonce"} != {"erase", "confirm"} or mode != "delete" or req["confirm"] != "delete":
                return refuse(400, 'A temporary account is deleted with the word "delete".')
        elif (set(req) - {"person", "nonce"} != {"erase", "password"} or mode not in door_erase.MODES
                or not isinstance(password, str)):
            return refuse(400, "An erase is reset or delete, with your password.")
        echo = {"nonce": nonce} if isinstance(nonce, str) and LOGOUT_NONCE.fullmatch(nonce) else {}
        # The page names the person it showed (the studio page its data-kg-person, the account page its ?state's
        # person), because its tab may have outlived its sign-in: someone else who signed in since in this browser
        # sends their cookie with it, and with the same password would be erased instead. A page that names nobody
        # (an older one) is refused as well. Before the owner, the password and its count: it tells nothing.
        if req.get("person") != subject:
            return refuse(409, OTHER_SIGN_IN)
        if subject == door_logins.OWNER:
            return refuse(403, "The studio's owner keeps their account, because the studio needs one. Remove kernels "
                               "from the page instead.")
        if self.erasing is None:
            return refuse(404, "This studio keeps no data of yours apart from others', so it has nothing to erase.")
        username = self.logins.username_of(subject)
        if username is None and not temporary:
            return refuse(403, "Set a username and a password first: an erase asks for it.")
        if not temporary:
            wrong = self._typed_again(subject, username, password)
            if wrong:
                status, _, error, headers = wrong
                return refuse(status, error, headers)
        try:
            if not temporary:
                done = self.erasing.begin(subject, mode)["done"]
            elif self._record_temporary_delete(subject):
                done = self.erasing.run(subject)["done"]
            else:
                # kept in another tab since this request was read: the account now asks for its password
                return refuse(403, "Your account now has a username and a password, so type the password to delete "
                                   "it.")
        except door_people.PeopleRefusal as exc:
            return refuse(exc.http_status, str(exc))
        if mode == "delete":
            self._withdraw_invites_of(subject)        # nobody signs up on the invite of a person who is gone
        self._drop_claims(subject)
        _fd().audit(f"guest-{subject} {'reset their data' if mode == 'reset' else 'deleted their account'} at "
              f"{_utc(_fd().time.time())}" + ("" if done else ", the rest at the door's next pass"))
        if temporary and done:
            self.temporary.drop(subject)               # else the temporary sweep drops it once the erase is done
        if mode == "reset":
            return self._json(200, {"ok": True, "erase": mode, "done": done, "next": KSCOPE_BASE + "/", **echo})
        return self._json(200, {"ok": True, "erase": mode, "done": done, "next": "/_kg/login", **echo},
                          [*self._gone_cookies(), CLEAR_SITE])

    def _record_temporary_delete(self, pid: str) -> bool:
        """Record the delete of ``pid``'s account (door_erase.Erasing.record) if it is still temporary, under
        ``keeping``: a keep in another tab then either wrote its login first, and the account stays, or meets the
        pending erase and is refused (_account). True when recorded, and the caller runs it (Erasing.run) after the
        lock; PeopleRefusal when the record cannot be written."""
        with self.keeping or contextlib.nullcontext():
            if not self._temporary_of(("guest", pid)):
                return False
            self.erasing.record(pid, "delete")
            return True

    def _temporary_of(self, who) -> str:
        """The id of this request's person when their account is temporary (door_temporary.py), a guest or the person
        an agent belongs to, else ''. A person with a login is not, whatever the file says: their row goes just after
        the login is written (_account), and the sweep drops one a stop or a failed write left behind."""
        if self.temporary is None or who is None:
            return ""
        pid = who[1] if who[0] == "guest" else self.tokens.agent_people.get(who[1]) if who[0] == "agent" else None
        return pid if pid and self.temporary.holds(pid) and self.logins.username_of(pid) is None else ""

    def _offers_temporary(self) -> bool:
        """Whether a visitor may make a temporary account here: install.json allows it (make_server's
        temporary_accounts), the door can erase people, it shows a public preview, so strangers reach it already, and
        sign-up needs no invite (where it does, a visitor with none only compiles)."""
        return (self.temporary_offered and self.temporary is not None and self.erasing is not None
                and self.preview is not None and self.preview_mode == "public" and self.registration != "invite")

    def _temporary_refusal(self) -> "tuple | None":
        """Why the door cannot create a new temporary account right now, as ``(status, body, headers)``, or None:
        sign-ups paused or capped (_signups_closed), low disk, server overload (door_load.busy), this network or the
        whole door has made its accounts for now (door_logins.Signups.spent, counting nothing), or the room cannot
        seat a newcomer from this network right now (door_room.Room.can_seat_now). The visitor state reads the same
        answer, so a page never offers what the POST refuses."""
        closed = self._signups_closed()
        if closed is not None:
            return closed
        if self._disk_low():
            return 503, {"error": DISK_LOW, "code": "disk_low", "retry": True}, [("Retry-After", "3600")]
        if self._busy():
            return 503, door_load.refusal(), [("Retry-After", str(door_load.RETRY_AFTER_S))]
        limit = self.signups.spent(door_logins.network_of(self._client_addr())) if self.signups is not None else ""
        if limit:
            said, wait_s = SIGN_UP_LIMITED[limit]
            return 429, {"error": said, "code": "signup_limited", "retry": True}, [("Retry-After", str(wait_s))]
        if self.room is not None:
            why = self.room.can_seat_now(door_logins.wide_network_of(self._client_addr()))
            if why == door_room.NETWORK_FULL:
                return 503, {"error": LINE_REFUSED_FULL, "code": "network_full", "retry": True}, [("Retry-After", "60")]
            if why is not None:
                return 503, {"error": SEATS_FULL, "code": "seats_full", "retry": True}, [("Retry-After", "60")]
        return None

    def _temporary(self):
        """A POST of {} with a captcha pass when required makes a temporary account (door_temporary.py) and signs
        this browser in as it. A temporary account is an account, so it is refused, with nothing made, as a sign-up
        is: while sign-ups are paused or the studio holds all the accounts it takes (_signups_closed), the disk is
        low, the box is busy (door_load.py), no active seat can be reserved right now (door_room.Room.reserve_seat),
        or this network or the whole door has made its accounts for now (door_logins.Signups). It is refused too
        where the door makes none, and for a browser signed in already."""
        if self.command != "POST":
            self._unread_closes()
            return self._json(405, {"error": "POST"})
        length = self.headers.get("Content-Length") or "0"
        if not _digits(length) or _length_over(length, 64) or self.headers.get("Transfer-Encoding") is not None:
            self.close_connection = True
            return self._json(413, {"error": "a temporary account is asked for with {}"})
        if not self._own_page_post():
            self.close_connection = True
            return self._json(403, {"error": "a temporary account is made from the studio's own page"})
        body = self._body()
        if body is None:
            return
        if body.strip() not in (b"", b"{}"):
            return self._json(400, {"error": "a temporary account is asked for with {}"})
        if not self._offers_temporary():
            return self._json(404, {"error": "This studio makes no temporary accounts.", "code": "no_temporary"})
        if self._session() or self._person():
            return self._json(409, {"error": "You are signed in already.", "code": "signed_in"})
        refused = self._temporary_refusal()
        if refused is not None:
            return self._json(*refused)
        client_addr = self._client_addr()
        counted, limit = self.signups.take(door_logins.network_of(client_addr))
        if limit:
            said, wait_s = SIGN_UP_LIMITED[limit]
            return self._json(429, {"error": said, "code": "signup_limited", "retry": True},
                              [("Retry-After", str(wait_s))])
        pid = door_people.new_person_id()
        wide_net = door_logins.wide_network_of(client_addr)
        reserved = False
        try:
            with self.used_lock:                        # where accounts are made one at a time (_make_account)
                closed = self._signups_closed()
                if closed is not None:
                    self.signups.refund(counted)
                    return self._json(*closed)
                if self.room is not None:
                    why = self.room.reserve_seat(pid, wide_net)
                    if why is not None:
                        self.signups.refund(counted)
                        if why == door_room.NETWORK_FULL:
                            return self._json(503, {"error": LINE_REFUSED_FULL, "code": "network_full", "retry": True},
                                              [("Retry-After", "60")])
                        return self._json(503, {"error": SEATS_FULL, "code": "seats_full", "retry": True},
                                          [("Retry-After", "60")])
                    reserved = True
                if not door_temporary.challenge_required(self.people):
                    self._game_pass = ""  # Leave any pass unspent when the router finishes this request.
                elif not self._spend_pass(wide_net):
                    if reserved:
                        self.room.leave(pid)
                        reserved = False
                    self.signups.refund(counted)
                    return self._json(403, {"code": "challenge_required", "error": "Solve the captcha first."})
                # marked before the account exists, so no door that stops in between leaves one unmarked
                self.temporary.add(pid)
                try:
                    self.people.add("", pid=pid)
                except BaseException:
                    self.temporary.drop(pid)
                    raise
                if reserved:
                    self.room.confirm_seat(pid)
                    reserved = False
        except door_people.PeopleRefusal as exc:
            if reserved and self.room is not None:
                self.room.leave(pid)
            self.signups.refund(counted)
            # the registries' own words name their files on the box, which a visitor never reads, so the log keeps
            # them and the visitor gets plain words
            _fd().audit(f"a temporary account could not be made ({exc.code}): {exc}")
            return self._json(exc.http_status, {"error": TEMPORARY_UNMADE, "code": exc.code, "retry": True})
        except BaseException:
            if reserved and self.room is not None:
                self.room.leave(pid)
            self.signups.refund(counted)
            raise
        _fd().audit(f"made a temporary account at {_utc(_fd().time.time())}: new person guest-{pid}, deleted "
              f"{_span(door_temporary.IDLE_S)} after their last action, or {_span(door_temporary.POLLING_IDLE_S)} "
              "while a tab of it stays open")
        threading.Thread(target=self._prepare_person, args=(pid,), daemon=True, name="prepare-person").start()
        return self._json(200, {"ok": True, "person": pid, "next": KSCOPE_BASE + "/"}, self._person_cookies(pid))

    def _presence(self):
        """PRESENCE: a POST of {"person": id} from an open tab of a temporary account's, visible or hidden, every
        door_temporary.PRESENCE_EVERY_S, which says the tab is still open (Temporary.pinged), so the account goes 2
        hours after its last action rather than 1. ``person`` is the one a studio tab or line page was served for,
        and on the account page the account its first good read of ACCOUNT?state returned, so a tab left open from
        an account this browser has since left keeps nobody else's alive. The ping is no action: the door
        answers it here, so it moves no last action, takes no seat in the room, wakes no serve and never reaches one,
        and touches no idle clock. Anyone else's gets an answer and changes nothing: 403 from another site's page,
        403 for a suspended person, as any request of theirs gets (_refuse_suspended), 401 for nobody signed in, which
        the page reads as any 401 (signout.js), 409 for the owner, a person with a login or a tab of another person's,
        after which the tab stops, and 503 once the account's time is over, so a ping between its deadline and the
        sweep's next look keeps nothing, and while its delete is under way. An agent's request here never
        reaches this: it goes the way all of its requests go (_route), and so is its person's action, as it was
        before the ping. A body over 256 bytes is refused unread (413), and one that is no JSON object gets 400."""
        if self.command != "POST":
            self._unread_closes()
            return self._json(405, {"error": "POST"})
        if not self._own_page_post():
            self._unread_closes()
            return self._json(403, {"error": "a tab says it is open from the studio's own page"})
        # {"person": id} is short, and is read before the door asks who sent it, so a longer body is never read
        length = door_preview.body_length(self.headers)      # None for any length it does not take
        if length is None or length > 256:
            self.close_connection = True
            return self._json(413, {"error": 'a ping is {"person": id}'})
        try:
            tab = _object(self._read(length)).get("person")
        except (ValueError, RecursionError):           # deep nesting fits in a short body too
            return self._json(400, {"error": 'a ping is {"person": id}'})
        who = self._who()
        if who is None:
            if self._suspended_cookie():
                return self._refuse_suspended()
            return self._json(401, {"error": "sign in (/_kg/login)"})
        temporary = self._temporary_of(who) if who[0] == "guest" else ""
        if not temporary or tab != temporary:
            return self._json(409, {"error": "This tab is not of a temporary account signed in here.",
                                    "code": "not_temporary"})
        if self._held(who) or not self.temporary.pinged(temporary):
            return self._json(503, {"error": "Your data is being removed."}, [("Retry-After", "30")])
        return self._send(204, b"", "text/plain")

    @classmethod
    def _expire_temporary(cls, pid: str) -> None:
        """The temporary sweep's step for ``pid``, whose time without an action is over (door_temporary.py): the
        delete a person's own "Delete my account" runs (door_erase.py), and once the registry no longer holds them and
        no erase of theirs is pending, their row. A row that names nobody, as a door that stopped between the two
        writes of a new account leaves, or a person with a login, whose keep stopped before its row went, just goes.
        It looks and records the delete under ``keeping``, which a keep holds while it writes the login (_account),
        and runs it after. An action that reaches the door after this look came an hour or more after the last one,
        so the account goes all the same."""
        with cls.keeping or contextlib.nullcontext():
            if pid in cls.erasing.pending:
                return                                 # the erase thread finishes it, and a later pass drops the row
            if cls.people.get(pid) is None or cls.logins.username_of(pid) is not None:
                cls.temporary.drop(pid)
                return
            # Suspended temporary accounts always use explicit "delete" (revoking share links) even if an earlier
            # workspace hold call failed during suspension.
            mode = "delete" if (cls.suspended is not None and cls.suspended.since(pid) is not None) else "expire"
            last = cls.temporary.expire_if_due(pid, lambda: cls.erasing.record(pid, mode))
            if last is None:
                return                                 # they acted meanwhile, or a tab of theirs pinged
        done = cls.erasing.run(pid)["done"]
        cls.claim_table.drop(pid)
        _fd().audit(f"deleted the temporary account guest-{pid} at {_utc(_fd().time.time())}, "
              f"its last action, or the door's start, at {_utc(last)}"
              + ("" if done else ", the rest at the door's next pass"))
        if done:
            cls.temporary.drop(pid)

    def _held(self, who) -> bool:
        """Whether an erase holds this request's person, a guest or an agent they own: one is pending for them, or a
        delete has removed them since the request was let in (door_erase.py)."""
        if self.erasing is None:
            return False
        if who[0] == "agent" and who[1] not in self.tokens.agents:
            return True                                # revoked by a delete while this request waited
        whose = who[1] if who[0] == "guest" else self.tokens.agent_people.get(who[1]) if who[0] == "agent" else None
        return whose is not None and (whose in self.erasing.pending or self.people.get(whose) is None)

    def _to_sign_in(self, *, guest=False):
        """Send a browser to sign-in with its way back, or to the fixed root for a public guest page.
        A body the request still has is left unread, so its connection closes."""
        if door_preview.body_length(self.headers) != 0:
            self.close_connection = True
        self.send_response(302)
        self.send_header("Location", "/" if guest else "/_kg/login?next=" + _q(self.path))
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _gate(self):
        """GATE: 204 when this request's cookie signs in a person or the owner, else 401, with no body either way.
        A 204 names the account in X-KG-Account, guest-<id> for a person or OWNER_SUBJECT for the owner, so that a
        gateway in front can give each account its share of its connections (studio/gateway/proxy.py
        _person_session). A 401 carries ``X-KG-Preview: 1`` when the door would show this request its
        preview (_previewing), so a gateway in front passes a visitor only when the door would answer them
        (studio/gateway/proxy.py _preview_admits) and learns the door's preview mode from the door itself."""
        if self.command not in ("GET", "HEAD") or door_preview.body_length(self.headers) != 0:
            self.close_connection = True
            return self._json(405, {"error": "GET, with no body"})
        person = self._person()
        account = f"guest-{person}" if person else OWNER_SUBJECT if self._session() else ""
        if account:
            return self._send(204, b"", "text/plain", [("X-KG-Account", account)])
        return self._send(401, b"", "text/plain", [("X-KG-Preview", "1")] if self._previewing() else [])

