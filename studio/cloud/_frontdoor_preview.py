"""Public preview, visitor ISA/build/share, and seating-line mixin for frontdoor.Door."""
from __future__ import annotations

import json

import door_load
import door_logins
import door_preview
import door_room
import door_seen
import door_temporary
from _frontdoor_consts import (
    BODIES_BUSY,
    BODIES_BUSY_CODE,
    CLOSE_HEADER,
    KSCOPE_BASE,
    LINE,
    LINE_ACTION,
    LINE_BUTTON,
    LINE_DEMO,
    LINE_HEADER,
    LINE_QUIET,
    LINE_REFUSED,
    LINE_REFUSED_FULL,
    LINE_REFUSED_OTHER,
    LINE_TAB,
    LINE_TEXT,
    LINE_TITLE,
    LINE_TOO_MANY,
    PAGE_PERSON_HEADER,
    SEAT_LAST,
    SEAT_SOON,
    SEAT_TITLE,
    VIEWER_BASE,
    VISITOR_ISA_BUSY,
    VISITOR_ISA_BUSY_CODE,
    _fd,
)
from _frontdoor_http import _client_closed, _page_poll
from _frontdoor_pages import LINE_HTML, LINE_LOST, PAGE_HEADERS
from _frontdoor_tokens import _object, _visitor_isa_give, _visitor_isa_take


def _span(seconds: int) -> str:
    """A time as the line's words say it: whole minutes in minutes, anything else in seconds."""
    count, unit = (seconds // 60, "minute") if seconds >= 60 and seconds % 60 == 0 else (seconds, "second")
    return f"{count} {unit}{'' if count == 1 else 's'}"


class _DoorPreviewMixin:
    def _preview(self, path: str, pid: "str | None" = None) -> bool:
        """Answer a visitor, who has no sign-in, from the preview snapshot (door_preview.py), or say False for a
        request the snapshot does not hold, which _route then refuses as it refuses any request with no sign-in.
        The visitor's address is counted before anything else is looked at. Nothing here reaches a backend: a
        reply is bytes the door loaded at its start, and a body is read only for a POST to a path the snapshot
        has, and only up to door_preview.MAX_BODY. Nothing is held while a slow visitor sends or reads, so one
        visitor cannot keep the preview from another. A person ``pid`` waiting for a seat is answered the same way
        from the demo marked for the line (line_preview), counted as their person, not by address, and every answer
        closes its connection, at a gateway in front too, so the people who wait hold no connection between their
        loads (_in_line)."""
        # a visitor's pages say "closed" while the owner pauses sign-ups (show_preview)
        snap = (self.preview_closed if self._paused() else self.preview) if pid is None else self.line_preview
        if snap is None:                             # taken away by a reload since _route asked _previewing
            return False
        marks = [] if pid is None else [(CLOSE_HEADER, "1"), (LINE_HEADER, "1")]
        self.close_connection |= bool(marks)
        length = door_preview.body_length(self.headers)
        unread = length != 0
        if not snap.visits.take(self._client_addr() if pid is None else "person:" + pid):
            self.close_connection |= unread
            said = "Too many requests from your address. Try again in a few minutes." if pid is None else LINE_TOO_MANY
            self._json(429, {"error": said}, [("Retry-After", "60"), *marks])
            return True
        method = "GET" if self.command == "HEAD" else self.command
        if method == "GET" and not unread and path in ("/", KSCOPE_BASE):
            self.send_response(302)
            self.send_header("Location", KSCOPE_BASE + "/")
            self.send_header("Content-Length", "0")
            for k, v in marks:
                self.send_header(k, v)
            self.end_headers()
            return True
        if method not in ("GET", "POST") or (unread and (
                method != "POST" or length is None or length > door_preview.MAX_BODY
                or not snap.takes_post(self.path))):
            return False
        reply = snap.reply(method, self.path, self._read(length) if unread else b"")
        if reply is None and method == "GET" and path in (KSCOPE_BASE + "/", KSCOPE_BASE + "/index.html"):
            # the page reads its own query; the shell is one file, which the guide's pages link as index.html
            reply = snap.reply("GET", KSCOPE_BASE + "/")
        if reply is None:
            return False
        if pid is not None:
            reply = door_preview.for_person(reply, pid)
        self._send_preview_reply(reply, method, marks)
        return True

    def _send_preview_reply(self, reply: "door_preview.Reply", method: str, marks=()) -> None:
        """Send one of the snapshot's replies, as the client's validators and encodings ask, with ``marks``."""
        data, coding, etag = reply.choose(self.headers.get("Accept-Encoding") or "",
                                          self.headers.get("If-None-Match") or "" if method == "GET" else "")
        self.send_response(304 if data is None else reply.status)
        self.send_header("Cache-Control", reply.cache if method == "GET" else "no-store")
        self.send_header("ETag", etag)
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in marks:
            self.send_header(k, v)
        if reply.gz is not None:                     # a reply with no gzip has no zstd either (Snapshot.compress)
            self.send_header("Vary", "Accept-Encoding")
        if data is not None:
            self.send_header("Content-Type", reply.ctype)
            self.send_header("Content-Length", str(len(data)))
            if coding:
                self.send_header("Content-Encoding", coding)
            for k, v in reply.headers:
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD" and data is not None:
            self.wfile.write(data)

    def _visitor_build(self, path: str, snap):
        """A visitor's compile-only build, or one of its two SASS columns (door_preview.GUEST_PATHS), on a door whose
        preview lets visitors build (``snap``, the preview _route checked, Snapshot.takes_builds). The visitor's address
        is counted first, as for any preview request. Nothing is read of a request that is not a same-origin JSON POST
        (_own_page_post) of one plain length of at most door_preview.MAX_BUILD_BODY, which is read once; a build or a SASS
        pane read over that comes gzipped, up to door_preview.MAX_PACKED_BODY, and is unpacked within
        door_preview.unpack_body's bounds. The snapshot answers what it holds, the demo's own SASS columns; anything else goes to the serve, but never for a network the
        door cannot tell (door_seen.client_network: a loopback peer with no forwarded address, which would count
        everyone as one), and nothing but the compiler's status ask while the box is busy (door_load.py). A network
        has door_preview.BUILDS builds in each window. It goes signed as a visitor of that network
        (principal.VISITOR_HEADER in KernelScope's serve), which no person ever is: only a people front's guest relay
        reads it, and sends it to its guest serve alone (serve/guests.py)."""
        length = door_preview.body_length(self.headers)

        def refuse(status, error, code, headers=()):
            self._unread_closes()
            return self._json(status, {"error": error, "code": code}, list(headers))
        if not snap.visits.take(self._client_addr()):
            return refuse(429, "Too many requests from your address. Try again in a few minutes.", "visitor_too_many",
                          [("Retry-After", "60")])
        # a build or a SASS pane read whose JSON is over MAX_BUILD_BODY comes gzipped, and no other request
        # (door_preview.PACKED_PATHS, MAX_UNPACKED_BUILD)
        codings = self.headers.get_all("Content-Encoding") or []
        packable = path in door_preview.PACKED_PATHS
        packed = packable and codings == ["gzip"]
        most = door_preview.MAX_PACKED_BODY if packed else door_preview.MAX_BUILD_BODY
        if self.command != "POST" or not self._own_page_post() or length is None \
                or not 0 < length <= most or (packable and codings and not packed):
            # a page's own build over the size says so in a few words, a length too long for body_length
            # too; any other request is not one
            declared = (self.headers.get("Content-Length") or "").strip()
            too_big = self.command == "POST" and (length > most if length is not None
                                                  else declared.isascii() and declared.isdigit() and int(declared) > most)
            return refuse(400, door_preview.TOO_BIG if too_big else
                          f"A build in this preview is one JSON request of this page's, of at most "
                          f"{door_preview.MAX_BUILD_BODY >> 10} KiB.", "visitor_build_refused")
        def turn():
            """(the network this request counts for, None), or (None, the refusal it was answered)."""
            forwarded = (self.headers.get_all("X-Forwarded-For") or []) if self.forwarded_for else []
            network = door_seen.client_network(self.client_address[0], forwarded)
            if network is None:
                return None, refuse(403, "This preview cannot tell which network your request comes from, so it "
                                         "builds nothing for it.", "visitor_network_unknown")
            if path != door_preview.STATUS_PATH and self._busy():
                # the overload rule: a visitor's build and its SASS columns are work; the page's ask whether the
                # compiler is starting is not, and a refused build is not counted against the network
                return None, refuse(503, door_load.BUSY, door_load.CODE,
                                    [("Retry-After", str(door_load.RETRY_AFTER_S))])
            if path == door_preview.BUILD_PATH and not snap.builds.take(network):
                return None, refuse(429, f"Your network has built {door_preview.BUILDS} times in "
                                         f"{door_preview.BUILD_WINDOW_S / 60:.0f} minutes. Try again in a few minutes.",
                                    "visitor_builds_used", [("Retry-After", "60")])
            # a gzipped pane read costs the door what a build does, so it has a count of its own, apart from builds
            if path == door_preview.PANE_PATH and packed and not snap.panes.take(network):
                return None, refuse(429, f"Your network has read {door_preview.PANE_READS} big listings in "
                                         f"{door_preview.BUILD_WINDOW_S / 60:.0f} minutes. Try again in a few minutes.",
                                    "visitor_pane_reads_used", [("Retry-After", "60")])
            return network, None
        network = room = None
        if packed:
            # A gzipped build or pane read costs its unpacking and its parse, so it counts, among the network's builds
            # or its pane reads, before the door reads any of it, and its unpacked JSON counts in the door's room for
            # bodies until the serve has it (_frontdoor_proxy.BodyRoom). The snapshot holds no such request: each it
            # holds is smaller.
            network, refused = turn()
            if network is None:
                return refused
            # the whole cap and the gzip itself are counted before unpacking, so builds unpacked at once never hold
            # more than the room
            cap = door_preview.MAX_UNPACKED_BUILD + length
            room = self.body_room.take(door_preview.VISITOR_BUILD_SENDER, door_preview.VISITOR_BUILD_ROOM, cap)
            if room is None or not room.grow(cap):
                return refuse(503, BODIES_BUSY, BODIES_BUSY_CODE, [("Retry-After", "5")])
        try:
            body = self._read(length)
            if packed:
                body, why = door_preview.unpack_body(body, path)
                if body is None:
                    return refuse(400, door_preview.TOO_BIG if why == "big" else
                                  "A build in this preview is one JSON request of this page's.", "visitor_build_refused")
                room.grow(len(body) - cap)                    # what it holds now, the JSON alone, less than the cap
                del self.headers["Content-Encoding"]      # the serve gets the JSON itself (_relay copies the rest)
            else:
                reply = snap.reply("POST", self.path, body)
                if reply is not None:
                    return self._send_preview_reply(reply, "POST")
            if path == door_preview.BUILD_PATH:
                try:
                    parsed = json.loads(body)
                except (ValueError, RecursionError):
                    parsed = None
                if isinstance(parsed, dict) and parsed.get("share") and not snap.takes_shares():
                    return refuse(403, "Share links are off on this studio.", "visitor_shares_off")
            if network is None:
                network, refused = turn()
                if network is None:
                    return refused
            tag = door_seen.tags(self.seen_key or self.actor_key, network, None)
            return self._proxy(_fd().KSCOPE, path[len(KSCOPE_BASE):], ("visitor", tag), KSCOPE_BASE, body)
        finally:
            if room is not None:
                room.give()

    def _visitor_isa(self, path: str, snap, *, temporary: bool = False) -> bool:
        """Send a visitor's read of the ISA viewer on to it, on a door whose preview is "public", so anyone with the
        studio's address reads the ISA viewer as they read the preview, and say True; or say False,
        reading nothing, for a request that is not such a read, which _route then answers as before. A read is a GET or
        HEAD with no body of a path door_preview.isa_visitor_get takes, a GET with no body of a corpus search that
        door_preview.isa_visitor_search takes, or a same-origin JSON POST of at most door_preview.MAX_BODY to one of
        door_preview.ISA_POSTS. The visitor's address is counted first, as for any preview request, and
        at most VISITOR_ISA_AT_ONCE visitors' reads go to the viewer at once, VISITOR_ISA_PER_ADDRESS of them from one
        address; the viewer's scripts and styles (door_preview.isa_code_file) take turns of their own kind,
        VISITOR_ISA_FILES_AT_ONCE and VISITOR_ISA_FILES_PER_ADDRESS. The snapshot answers what it holds (the Atlas
        pane's reads), as _preview does, and
        anything else goes unsigned, as an anonymous fetch does, to the viewer, which holds the ISA's schemas and its
        corpus and no person's kernels, files or searches."""
        length = door_preview.body_length(self.headers)
        if path == VIEWER_BASE:
            if self.command not in ("GET", "HEAD") or length != 0:
                return False
            self.send_response(301)                      # as a person gets it (_route)
            self.send_header("Location", VIEWER_BASE + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return True
        route = path[len(VIEWER_BASE):]
        target = self.path[len(VIEWER_BASE):]
        search = self.command == "GET" and route == door_preview.ISA_SEARCH
        if self.command in ("GET", "HEAD") and length == 0 and (search or door_preview.isa_visitor_get(route)):
            body = b""
        elif (self.command == "POST" and route in door_preview.ISA_POSTS and self._own_page_post()
              and length is not None and 0 < length <= door_preview.MAX_BODY):
            body = None                                  # read once counted
        else:
            return False
        if not snap.visits.take(self._client_addr()):
            self._unread_closes()
            self._json(429, {"error": "Too many requests from your address. Try again in a few minutes.",
                             "code": "visitor_too_many"}, [("Retry-After", "60")])
            return True
        if search and not door_preview.isa_visitor_search(target):
            if temporary:
                self._json(403, {"error": "These corpus search options are unavailable to temporary accounts."})
                return True
            self._json(401, {"error": "Sign in to use these corpus search options.", "code": door_preview.SIGN_IN_CODE},
                       [("WWW-Authenticate", 'Bearer realm="kernelgod"')])
            return True
        if body is None:
            body = self._read(length)
        method = "GET" if self.command == "HEAD" else self.command
        reply = snap.reply(method, self.path, body)
        if reply is not None:
            self._send_preview_reply(reply, method)
            return True
        # '' when the door cannot tell clients apart (_client_addr), and then only the count of all visitors holds
        addr = self._client_addr()
        # a script or a style of the viewer's takes a turn of its own kind: an Atlas pane's frame loads about 30 of them
        # before it can say ready, and behind other visitors' reads of the viewer's API they took it past the pane's
        # 5 s, where it said "an older build"
        files = body == b"" and door_preview.isa_code_file(route)

        def gone() -> bool:
            return _client_closed(self.connection)
        if not _fd()._visitor_isa_take(addr, gone, files):
            if gone():
                self.close_connection = True             # its client left the line: there is nobody to tell
            else:
                self._visitor_isa_busy()
            return True
        try:
            self._proxy(_fd().VIEWER, target, ("public", ""), VIEWER_BASE, body)
        finally:
            _fd()._visitor_isa_give(addr, files=files)
        return True

    def _visitor_isa_busy(self) -> None:
        """Tell a visitor's read that the viewer is busy with other visitors (VISITOR_ISA_BUSY), and after how many
        seconds it may come again (Retry-After). A page load gets a small page that says so and loads itself again
        then, in a frame of the studio's own page too (the Atlas pane's). Any other read gets the JSON that the
        door's script on the viewer's pages reads, and comes again by that script (_frontdoor_tokens._visitor_retry).
        A HEAD gets the headers its GET would."""
        self.close_connection = True
        wait = _fd().VISITOR_ISA_RETRY_S
        if self.command in ("GET", "HEAD") and "text/html" in (self.headers.get("Accept") or ""):
            page = (f'<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="{wait}">'
                    f"<title>SASS ISA Viewer</title><p>The SASS ISA Viewer is busy with other visitors. This page "
                    f"tries again in {wait} seconds.</p>")
            return self._send(503, page.encode(), "text/html; charset=utf-8",
                              [("Retry-After", str(wait)), ("Referrer-Policy", "no-referrer"),
                               ("Content-Security-Policy", "default-src 'none'; frame-ancestors 'self'")])
        self._json(503, {"error": VISITOR_ISA_BUSY, "code": VISITOR_ISA_BUSY_CODE}, [("Retry-After", str(wait))])

    def _visitor_share(self, path: str, shown):
        """A visitor's read of one person's share link (door_preview.SHARE_PATH, its token in a header), on a door
        whose people share kernels by links (``shown``, the preview _route checked, Snapshot.takes_shares). The
        visitor's address is counted first, as for any preview request. Only a GET with no body goes on, with its
        headers, signed as a visitor of their network as a build is (_visitor_build), to the people front, which keeps
        the links, answers the read and counts the link's guests by that network (KernelScope's serve/person_links.py).
        The door logs no header."""
        def refuse(status, error, code, headers=()):
            self._unread_closes()
            return self._json(status, {"error": error, "code": code}, list(headers))
        if not shown.visits.take(self._client_addr()):
            return refuse(429, "Too many requests from your address. Try again in a few minutes.", "visitor_too_many",
                          [("Retry-After", "60")])
        if self.command != "GET" or door_preview.body_length(self.headers) != 0:
            return refuse(400, "A shared link is read with one GET.", "visitor_share_refused")
        forwarded = (self.headers.get_all("X-Forwarded-For") or []) if self.forwarded_for else []
        network = door_seen.client_network(self.client_address[0], forwarded)
        if network is None:
            return refuse(403, "This preview cannot tell which network your request comes from, so it opens no "
                               "shared link for it.", "visitor_network_unknown")
        tag = door_seen.tags(self.seen_key or self.actor_key, network, None)
        return self._proxy(_fd().KSCOPE, path[len(KSCOPE_BASE):], ("visitor", tag), KSCOPE_BASE, b"")

    def _visitor_state(self, shown):
        """A visitor's live check of whether a temporary account can be created right now (GET VISITOR_STATE_PATH):
        counted on the visitor's address, reads no body, and reports whether temporary accounts are offered and
        available right now (checking sign-ups closed, low disk, server load, and active seats) along with the exact
        reason when unavailable."""
        if not shown.visits.take(self._client_addr()):
            self._unread_closes()
            return self._json(429, {"error": "Too many requests from your address. Try again in a few minutes.",
                                    "code": "visitor_too_many"}, [("Retry-After", "60")])
        if self.command != "GET" or door_preview.body_length(self.headers) != 0:
            self._unread_closes()
            return self._json(400, {"error": "The visitor state is read with one GET.",
                                    "code": "visitor_state_refused"})
        offered = self._offers_temporary()
        refused = self._temporary_refusal() if offered else None
        available = offered and refused is None
        reason = refused[1]["error"] if refused is not None else ""
        code = refused[1]["code"] if refused is not None else ("" if offered else "no_temporary")
        # the switch itself too, which a stranger's checks compare across an update: with "load", whether the
        # captcha is asked follows the box's load
        switch = door_temporary.challenge_switch(self.people) if offered else ("off", None)
        return self._json(200, {
            "temporary_offered": offered,
            "temporary_available": available,
            "temporary_challenge": door_temporary.challenge_asked(*switch),
            "temporary_challenge_mode": switch[0],
            "reason": reason,
            "code": code,
            "builds": shown.takes_builds(),
            "shares": shown.takes_shares(),
        })

    # ------------------------------------------------------------------ the seats (door_room.py)

    def _unseated(self, who, path: str) -> bool:
        """Whether this request was answered here because its person holds no seat. A person's request for their
        workspace, the KernelScope page, the ISA viewer or MCP, and their agent's, goes on only while they hold a
        seat; the owner, an agent of the owner's and the public bundle path never need one. A request is counted as
        doing something unless it is the page's own poll (_page_poll), which keeps a place but takes only a seat
        nobody waits for, and gives it up first (door_room.Room._arrive)."""
        pid = who[1] if who[0] == "guest" else self.tokens.agent_people.get(who[1]) if who[0] == "agent" else None
        if not pid or not (path == "/mcp" or path.startswith((KSCOPE_BASE + "/", VIEWER_BASE + "/"))):
            return False
        agent = who[0] == "agent"
        # where the door is told client addresses, one network's people hold at most their share (door_room.py)
        network = door_logins.wide_network_of(self._client_addr())
        state = self.room.enter(pid, acted=agent or not _page_poll(self.command, self.path, self.headers),
                                network=network)
        # An agent has no button to press: its work at its person's turn takes the seat, and its work while they are
        # away puts them back in line, as their press would.
        if agent and state["state"] == door_room.TURN:
            state = self.room.take(pid, network)
        elif agent and state["state"] == door_room.AWAY:
            state = self.room.join(pid, network)
        if state["state"] == door_room.SEATED:
            # a seat warned before it goes at its limit: the reply says so, and the open page asks LINE for the words
            self._seat_ends = state.get("ends_s")
            return False
        # The demo is for the person's own browser. Their agent, and their open workspace page whose seat went to
        # someone waiting, get the 503 that says they wait, which reloads that page into the demo (line.js), and
        # never the demo's status or kernels as if they were the workspace's.
        demo = not agent and not self.headers.get(PAGE_PERSON_HEADER)
        self._in_line(pid, path, state, demo)
        return True

    def _in_line(self, pid: str, path: str, state: dict, demo: bool) -> None:
        """Answer a request of a person without a seat: from the demo while the door shows one (the preview, its page
        marked for the line) and ``demo``, a read it does not hold with its own refusal, else a page load goes to the
        line's own page and anything else gets a 503 that says where they are. Nothing of theirs reaches a backend,
        and no answer holds its connection open."""
        page = self.command == "GET" and "text/html" in (self.headers.get("Accept") or "")
        if demo and self.line_preview is not None and path.startswith((KSCOPE_BASE + "/", VIEWER_BASE + "/")):
            if self._preview(path, pid):
                return
            if not page:
                # A read the demo does not hold is refused as the demo refuses a visitor's, by its code, which the
                # page shows as its quiet line in the door's words for the person (preview.js keep). The page keeps
                # the refusal of its own API reads, so those are not asked again; a viewer read is asked again
                # (rounds three and four)
                self._unread_closes()
                self.close_connection = True
                return self._json(401, {"error": LINE_QUIET, "code": door_preview.SIGN_IN_CODE},
                                  [(CLOSE_HEADER, "1"), (LINE_HEADER, "1")])
        self._unread_closes()                           # what is left of a body is taken in before the close
        self.close_connection = True
        if page:
            self.send_response(302)
            self.send_header("Location", LINE)
            self.send_header("Content-Length", "0")
            self.send_header(CLOSE_HEADER, "1")
            self.end_headers()
            return
        said = (LINE_REFUSED.format(place=state["place"]) if state["state"] == door_room.WAITING
                else LINE_REFUSED_FULL if state["state"] == door_room.NETWORK_FULL else LINE_REFUSED_OTHER)
        self._json(503, {"ok": False, "code": "in_line", **state, "error": said},
                   [("Retry-After", "10"), (CLOSE_HEADER, "1")])

    def _line(self):
        """LINE: where a signed-in person is in the line, as JSON (GET), or, to a page load, the page that shows it
        and asks again by itself (LINE_HTML); their press at their turn (POST {"take": true}) or to join the line
        again (POST {"join": true}). Every answer comes from the room's memory and closes its connection, at a
        gateway in front too (CLOSE_HEADER), so a page that waits holds no connection between its asks. A person
        with a seat, or on a door without seats, is told "seated"."""
        self.close_connection = True
        close = [(CLOSE_HEADER, "1")]
        if self.command not in ("GET", "HEAD", "POST"):
            return self._json(405, {"error": "GET, or POST {\"take\": true} or {\"join\": true}"}, close)
        # who asks, before any body is read: the connection closes, so a body left unread is dropped with it
        pid = self._person()
        if not pid:
            if self._suspended_cookie():                # told why, as everywhere else
                return self._refuse_suspended(close)
            guest = self._public_preview() and self._who() is None
            if self.command == "GET" and "text/html" in (self.headers.get("Accept") or ""):
                return self._to_sign_in(guest=guest)
            if guest:
                close.append(("X-KG-Preview", "1"))
            return self._json(401, {"error": "sign in first"}, close)
        press = {}
        if self.command == "POST":
            if self._foreign_origin():
                return self._json(403, {"error": "ask from the studio's own page"}, close)
            length = door_preview.body_length(self.headers)       # None for any length it does not take
            if length is None or length > 1024:
                return self._json(413, {"error": "a press has a small body"}, close)
            try:
                press = _object(self._read(length))
            except (ValueError, RecursionError):        # (deep nesting fits in 1024 bytes)
                press = {}
            if press not in ({"take": True}, {"join": True}):
                return self._json(400, {"error": "POST {\"take\": true} or {\"join\": true}"}, close)
        page = self.command == "GET" and "text/html" in (self.headers.get("Accept") or "")
        temporary = self._temporary_of(("guest", pid))
        if page:
            # the page names the person it was served to, so its presence ping keeps only them (LINE_HTML's PERSON);
            # an id is letters, digits, - and _ only (door_people.PERSON_ID_RE), so it needs no escaping in the script
            page_html = LINE_HTML.replace(b"@PERSON@", pid.encode())
            return self._send(200, page_html, "text/html; charset=utf-8", [*PAGE_HEADERS, *close])
        room = self.room
        network = door_logins.wide_network_of(self._client_addr())
        state = ({"state": door_room.SEATED} if room is None else room.take(pid, network) if press.get("take")
                 else room.join(pid, network) if press.get("join") else room.ask(pid, network))
        # an open line tab of a temporary account tells the door it is open, as the studio's tabs do (_presence): the
        # answer names the person to ping for and how often
        ping = {"person": temporary, "presence_s": door_temporary.PRESENCE_EVERY_S} if temporary else {}
        return self._json(200, {"ok": True, **state, **self._line_words(state), **ping}, close)

    def _line_words(self, state: dict) -> dict:
        """What a line page shows for ``state``, and when it asks again: every few seconds near the front of the
        line or at a turn, less often further back or while the person's network holds its share, and once a minute
        away, where the asks keep the person away (door_room.Room.ask) and only a press or their agent's work brings
        them back. A seated person whose seat is warned before it goes at its limit is told the warning, and asked
        again each time its minutes left go down by one, so they are never more than a few seconds stale (clause
        check)."""
        if "ends_s" in state:
            ends = state["ends_s"]
            if ends <= door_room.LAST_WARN_S:
                return {"title": SEAT_TITLE, "text": SEAT_LAST, "warn": "last", "again_s": 5}
            held = state["held_s"] // 60 * 60           # whole minutes, rounded down
            left = -(-ends // 60) * 60                  # and rounded up, which "Within" makes true
            again = (ends - 1) % 60 + 1                 # until left goes down by a minute, or the last warning
            return {"title": SEAT_TITLE, "text": SEAT_SOON.format(held=_span(held) if held else "less than a minute",
                                                                  left=_span(left)),
                    "warn": "soon", "again_s": max(5, min(again, ends - door_room.LAST_WARN_S))}
        kind = state["state"] if state["state"] != door_room.AWAY else state["why"]
        if kind not in LINE_TEXT:                       # seated, or a person the room does not hold
            return {"again_s": 60}
        room = self.room
        times = (room.turn_s, room.idle_s, room.limit_s) if room is not None else \
            (door_room.TURN_S, door_room.SEAT_IDLE_S, door_room.SEAT_LIMIT_S)
        # At a turn, the time left, in steps of 5 s rounded down as the page asks every 5 s: a page that learns of
        # the turn late, as a hidden tab does, is not told the whole turn (clause check).
        turn = max(1, state["left_s"] // 5 * 5) if kind == "turn" else times[0]
        text = LINE_TEXT[kind].format(place=state.get("place"), turn=_span(turn), idle=_span(times[1]),
                                      limit=_span(times[2]), demo=LINE_DEMO if self.line_preview else "")
        press = LINE_BUTTON.get(kind)
        near = kind == "turn" or (kind == "waiting" and state["place"] <= 10)
        return {"title": LINE_TITLE[kind], "text": text, "lost": LINE_LOST.format(keep=door_room.LINE_KEEP_S // 60),
                **({"press": press[0], "button": press[1]} if press else {}),
                **({"tab": LINE_TAB} if kind == "turn" else {}),
                # what the demo says when a person who waits presses something only a workspace does
                **({"action": LINE_ACTION.format(place=state["place"])} if kind == "waiting" else {}),
                "again_s": 5 if near else 20 if kind in ("waiting", door_room.NETWORK_FULL) else 60}

