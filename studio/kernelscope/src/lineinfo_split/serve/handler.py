"""LiveHandler: the static webui, /data/* (realpath-confined to the data dir) and the JSON
API (docs/LIVE_LOOP.md).  API POSTs need Content-Type application/json and the server sends
no CORS headers, so a website cannot drive-by-POST code at localhost: do not add any."""
from __future__ import annotations

import contextlib
import gzip
import itertools
import json
import os
import posixpath
import re
import select
import socket
import stat
import sys
import threading
import time
import traceback
import zlib
from dataclasses import replace
from http.server import SimpleHTTPRequestHandler
from typing import Optional
from urllib.parse import quote, unquote

from rsi_core import forksafe, launch_key, proc

from .. import box_level, first_words
from . import drain as _drain
from . import page_identity, page_surface
from . import calllog, csp, page_assets, shellpack
from . import own_gpu as _own_gpu
from ..statkey import stat_key
from .cancel import CancelRoutesMixin
from .handler_api import ApiRoutesMixin
from .op_table import _OPS
from .principal import (_LOOPBACK_IPS, VISITOR_HEADER, _is_browser, foreign_request, gpu_priority_for_request,
                        is_loopback, listed_token, loopback_names_someone, loopback_peer_is_ours,
                        loopback_rule_decides, principal_required, takes_person_slots, resolve_actor, resolve_role,
                        vouched)
from .request_context import DispatchRequest
from .server import LiveServer
from .validate import _MAX_BODY
from .verdict import VERDICT_HEADER, data_cubin_verdict
from ..share_store import open_served_file
from ..served_lifetimes import http_files

# The JSON this server sends compresses ~6:1.  Below _GZIP_MIN the header costs more than
# it saves; above _GZIP_FILE_MAX a /data file streams rather than sit whole in RAM.
_GZIP_MIN = 4096
_GZIP_FILE_MAX = 16 * 1024 * 1024
_FILE_CHUNK = 1 << 20
_GZ_LOCK = forksafe.fresh(threading.Lock())
_GZ_MEMO: dict = forksafe.fresh({})          # one entry: the file most recently sent compressed
_GZ_EPOCH = 0


def _forget_gzip() -> None:
    global _GZ_EPOCH
    with _GZ_LOCK:
        _GZ_EPOCH += 1
        _GZ_MEMO.clear()


from .. import items as _items
_items.on_forget_scope(lambda _data_dir: _forget_gzip())


def _may_name_bundle(*parts) -> bool:
    """Whether a log line could spell a KernelBox bundle path, which holds the server's path secret,
    however it is escaped, dotted or cased: such a line is never logged."""
    text = " ".join(str(p) for p in parts)
    for _ in range(3):
        text = unquote(text)
    return "kbox" in text.lower()


def _gzip_file_body(key, raw: bytes) -> bytes:
    with _GZ_LOCK:
        hit = _GZ_MEMO.get(key)
        epoch = _GZ_EPOCH
    if hit is not None:
        return hit
    body = gzip.compress(raw, 6)
    with _GZ_LOCK:
        if epoch == _GZ_EPOCH:
            _GZ_MEMO.clear()
            _GZ_MEMO[key] = body
    return body


# Through a tunnel every uncompressed asset and every 304 costs a WAN round trip (~180 ms;
# a first page load once moved 28 MB of Monaco and app JS).  So webui text files go out
# gzipped, compressed once per (path, mtime, size) under a byte budget, and an asset whose
# URL pins its content (the shell's current ?v= token, or a hash-named vendor chunk) is
# immutable for a year.  Everything else keeps no-cache / no-store.
_STATIC_GZ_EXT = (".js", ".css", ".html", ".svg", ".json", ".map", ".txt", ".md", ".mjs", ".wasm")
_MEDIA_EXT = (".mp4", ".webm")              # served by byte range when asked (_maybe_serve_media_range)
_STATIC_CODED_BUDGET = 48 * 1024 * 1024     # compressed bytes kept, all files and codings
_STATIC_CODED: dict = {}                     # ((path, stat key), coding) -> body
_STATIC_CODED_BYTES = [0]
_STATIC_CODED_LOCK = forksafe.fresh(threading.Lock())
# a vendored chunk named by its build hash: `monaco.contribution-qLAYrEOP.js`
_HASHED_VENDOR_RE = re.compile(r"-[A-Za-z0-9_-]{8,}\.(?:js|mjs|css|wasm|map)$")
# zstd for a client that names it in Accept-Encoding (Chrome 123+ and Firefox 126+, over HTTPS only; Safari never), else
# gzip. Level 9 costs about what the gzip -6 does and sends 11 % less than gzip -9: a guest's first visit was 3.98 MB
# of the 4.50 MB gzip -9 sends, in 0.3 s of one core (lane PAGE-LOAD-GB, kit/pl_sizes.py). Level 19 would
# save another 11 % for 5 s of each person's serve, which the guest door pays once instead (door_preview.ZSTD_LEVEL).
# Up to level 19 the window is at most 8 MiB, the most a browser decodes (RFC 8878). A venv without zstandard (a hand-kept
# one, as the host's live serve's) offers gzip alone.
try:
    import zstandard
except ImportError:
    zstandard = None
CODINGS = ("zstd", "gzip") if zstandard is not None else ("gzip",)
ZSTD_LEVEL = 9


def encode(raw: bytes, coding: str) -> bytes:
    installed = page_assets.read(raw, coding)
    if installed is not None:
        return installed
    if coding == "gzip":
        return gzip.compress(raw, 6)
    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(raw)


def _pack_encoders(cpus: int):
    """A browser requests four packs together. Share at most two encoders across all browsers."""
    locks = tuple(forksafe.fresh(threading.Lock()) for _ in range(min(2, cpus)))
    return itertools.cycle(locks)


def _static_coded_body(key, raw: bytes, coding: str) -> bytes:
    """``raw`` in ``coding``, made once per file version; the oldest leave when the budget is full."""
    with _STATIC_CODED_LOCK:
        hit = _STATIC_CODED.get((key, coding))
    if hit is not None:
        return hit
    body = encode(raw, coding)
    with _STATIC_CODED_LOCK:
        while _STATIC_CODED and _STATIC_CODED_BYTES[0] + len(body) > _STATIC_CODED_BUDGET:
            k, v = next(iter(_STATIC_CODED.items()))
            del _STATIC_CODED[k]
            _STATIC_CODED_BYTES[0] -= len(v)
        if (key, coding) not in _STATIC_CODED:
            _STATIC_CODED[(key, coding)] = body
            _STATIC_CODED_BYTES[0] += len(body)
    return body


# Webui files an operator may replace alone from KSCOPE_WEBUI_OVERLAY, read per request.  A
# name here promises the page copes with either copy; nothing else there is served. The page's
# first words (first_words.py) reach it in its shell, which reads the overlay's copy first.
WEBUI_OVERLAY_FILES = ("/" + first_words.NAME,)
WEBUI_OVERLAY_MAX_BYTES = 64 * 1024


def _overlay_file(root: str, name: str) -> Optional[str]:
    """``root``/``name`` when it is a small plain file that stays under ``root`` after
    symlinks, and, for first_words.md, one whose every message reads: the shell takes an overlay's
    words only then (first_words.shell_tag), so the Welcome, which fetches the file, never shows a
    broken overlay's words beside the shipped About and sign-in dialog."""
    cand = os.path.join(root, name)
    try:
        real = os.path.realpath(cand)
        base = os.path.realpath(root)
        if os.path.commonpath((base, real)) != base or not os.path.isfile(real):
            return None
        if os.path.getsize(real) > WEBUI_OVERLAY_MAX_BYTES:
            return None
        if name == first_words.NAME:
            first_words.read(real)
        return real
    except (OSError, ValueError):                   # FirstWordsError is a ValueError
        return None


def _unknown_endpoint(path: str) -> dict:
    """The 404 of an unknown /api/ path names the closest ops and the HTTP catalog; only an
    HTTP caller meets it."""
    from . import op_schemas
    name = path[len("/api/"):] if path.startswith("/api/") else path
    near = op_schemas.close_matches(name, _OPS)
    return {"ok": False, "stage": "request", "code": "unknown_endpoint",
            "error": f"unknown API endpoint {path}"
                     + (f"; did you mean {', '.join('/api/' + n for n in near)}?" if near else ""),
            "hint": "GET /api/ops lists every op with its request schema"}


def _socket_inode(connection) -> Optional[int]:
    """The inode of a connection's own socket, which its row in principal.PROC_NET carries, or None without one."""
    try:
        return os.fstat(connection.fileno()).st_ino
    except (AttributeError, OSError, ValueError):
        return None


def _still_connected(connection) -> bool:
    """Whether a connection's own socket is still connected. Asked after principal.loopback_peer_is_ours read both
    rows: getpeername fails (ENOTCONN) once a reset took the socket out of the kernel's table, so a True ties that
    answer to this very socket, not only to its inode number, which a 32-bit counter hands out again in time."""
    try:
        connection.getpeername()
        return True
    except (AttributeError, OSError):
        return False


# Set by the webui on a SASS editor prefetch: same answer, but it warms no artifact lane.
PREFETCH_HEADER = "X-KScope-Prefetch"


def routes() -> dict:
    """Every route the serve answers by its own tables, as {"GET": paths, "GET_PREFIX": path prefixes, "POST":
    paths}, for a caller that must cover them all: the front door's test that a visitor with no sign-in is
    refused each one. Static files and the few paths do_GET and do_POST name themselves are not in it."""
    return {"GET": [*LiveHandler._GET_ROUTES, *LiveHandler._GET_JSON_ROUTES],
            "GET_PREFIX": list(LiveHandler._GET_PREFIX_ROUTES),
            "POST": [*(f"/api/{op}" for op in _OPS), *LiveHandler._POST_BODY_ROUTES]}


class LiveHandler(ApiRoutesMixin, CancelRoutesMixin, SimpleHTTPRequestHandler):
    """Static webui/ + /data/* + /api/* JSON.  Every API failure is structured JSON, never
    an HTML page or a stack trace (the trace stays in the op log)."""
    server: LiveServer  # type: ignore[assignment]
    _GET_ROUTES = {
        **ApiRoutesMixin._GET_ROUTES,
        "/api/sass_atlas.md": "_sass_atlas_get",
        "/api/isa_skim": "_isa_skim_get",
    }
    protocol_version = "HTTP/1.1"
    # Headers and body leave as two sends; with Nagle the second waited 40 ms for the
    # client's delayed ACK on every keep-alive GET.
    disable_nagle_algorithm = True
    # .xhtml and .xht are named here because the interpreter's own table lacks them, so the type, and with it
    # csp.download_only's answer, never depends on the host's mime files
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript; charset=utf-8",
                      ".xhtml": "application/xhtml+xml", ".xht": "application/xhtml+xml"}

    def handle_one_request(self) -> None:
        """The stdlib loop with a stamp on the first request byte: a browser preconnects and
        idles on the socket, so the accept time is not the request's start.  The peek goes
        through ``rfile``: a pipelined request may already sit in its buffer, and a socket
        MSG_PEEK would wait on an empty socket and drop it."""
        self._t_first_byte = None
        try:
            peek = getattr(self.rfile, "peek", None)
            head = peek(1) if peek is not None else self.connection.recv(1, socket.MSG_PEEK)
            if not head:
                self.close_connection = True
                return
        except OSError:                        # TimeoutError included
            self.close_connection = True
            return
        self._t_first_byte = time.monotonic()
        # per request: translate_path's answers, a socket-table lookup's answer when it found no row
        # (_from_another_account), and one item-store connection for all its reads
        self._translated, self._render_failed, self._another_this_request = {}, None, None
        from ..items import database
        with database.operation():
            super().handle_one_request()

    def parse_request(self) -> bool:
        """The stdlib parse, then the refusals in order: the name check (_named_or_refused: 421 for a Host the
        serve does not list, 403 for a foreign Origin), the launch key a launcher may require (_launch_key_or_refused:
        401 launch_key_needed), the serve's own-account rule (_own_account_or_refused: 401 not_this_account), a people
        front's visitor relay, the door's rule (principal.principal_required:
        401 unauthenticated), a serve with no MCP endpoint (_mcp_or_refused: 403), and then a person's serve's
        admission and visitor paths, or a people front's proxy, which answers the request itself
        (_personal_or_proxy). A refused request gets that answer and nothing else, and the connection closes
        because its body was never read."""
        if not super().parse_request():
            return False
        return (self._named_or_refused() and self._launch_key_or_refused() and self._own_account_or_refused()
                and self._visitor_or_on() and self._signed_or_refused() and self._mcp_or_refused()
                and self._personal_or_proxy())

    def _named_or_refused(self) -> bool:
        """Check the name a request was made for: every request on a serve with no door or gateway in front (no
        KSCOPE_ACTOR_KEY), and on one with the key every request that no door signature and no listed token vouches
        for (principal.vouched), which the serve takes for KSCOPE_LOCAL_ACTOR or for ``unknown``, and ``unknown``
        still compiles and runs. A browser on this computer is a loopback caller for every
        page it has open, so the serve answers such a request only when it was made for this computer by name, or for
        a name its operator listed, takes one other than a GET or a HEAD only from a page at such a name, and no API
        GET that a page of another site sent (principal.foreign_request). What a door or gateway signs, or a token names, keeps the public Host or passes
        the page's Origin on, so on a serve with the key it is not checked. Nor is the KernelBox bundle or install
        script GET, whose path's secret is the capability, which the gateway relays unsigned with the Host its
        GW_APPS names (as _signed_or_refused exempts it), nor anything on a serve that requires a principal, which
        answers every unvouched request with its 401 next. A person's own serve is exempt, because its front relays
        the browser's Origin to it as it came and names the person under the serve's boot key. The connection
        closes, because a body is never read."""
        if getattr(self.server, "person", None) is not None:
            return True
        if os.environ.get("KSCOPE_ACTOR_KEY"):
            from . import kbox_link
            if (principal_required() or vouched(self.headers)
                    or (self.command == "GET" and kbox_link.is_bundle_path(self.path))):
                return True
        refusal = foreign_request(self.command, self.headers, self.path)
        if refusal is None:
            return True
        self.close_connection = True
        # not a call: the call log keeps no row for it (calllog.note), and its timing is its own
        self._noted, self._t_recv = True, time.monotonic()
        self._send_json(*refusal, send_body=self.command != "HEAD")
        return False

    def _launch_key_or_refused(self) -> bool:
        """On a serve whose launcher made a launch key (rsi_core.launch_key: on a Mac, where the serve cannot tell
        which account a loopback caller runs as), a 401 for a request that carries neither the key nor a token the
        serve lists (principal.listed_token). A GET or HEAD whose query carries the key is the person opening the
        address the launcher printed: it gets the page that keeps the key in a cookie and moves on to the same
        address without it. The connection closes, because a body is never read."""
        key = launch_key.configured()
        if key is None or launch_key.carried(self.headers, key) or listed_token(self.headers):
            return True
        self.close_connection = True
        # not a call: the call log keeps no row for it (calllog.note), and its timing is its own
        self._noted, self._t_recv = True, time.monotonic()
        onward = launch_key.from_query(self.path, key) if self.command in ("GET", "HEAD") else None
        if onward is None:
            self._send_json(401, launch_key.refusal("IDE"), send_body=self.command != "HEAD")
            return False
        page = launch_key.landing_page(onward)
        self.send_response(200)
        self.send_header("Set-Cookie", launch_key.cookie_header(key))
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(page)))
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(page)
        return False

    def _visitor_or_on(self) -> bool:
        """A request the door signed as a visitor's, which a people front whose visitors build relays to its guest
        serve and answers here (serve/guests.py), whatever else it carries: a visitor is never a person, and reaches
        nothing else. Any other request goes on."""
        guests = getattr(getattr(self.server, "people", None), "guests", None)
        if guests is None or self.headers.get(VISITOR_HEADER) is None:
            return True
        guests.relay(self)
        return False

    def _personal_or_proxy(self) -> bool:
        """The front chooses a process; a backend always serves its one fixed workspace, and the guest serve only
        the visitors' paths (personal_backend.Person.paths)."""
        srv = self.server
        person = getattr(srv, "person", None)
        if person is not None:
            refusal = person.admit(self._request_actor(), self.headers, srv.usage)
            if refusal is None and person.paths is not None and self.path not in person.paths:
                refusal = 404, {"ok": False, "stage": "request", "code": "visitor_path",
                                "error": "This serve answers only a visitor's build and its SASS columns."}
            if refusal is not None:
                self.close_connection = True
                self._send_json(*refusal)
            return refusal is None
        front = getattr(srv, "people", None)
        # the person whose page this request is, which the front admits and then answers itself
        # (people.py:PersonalFront.proxy), so the page carries their workspace's policy
        self.admitted_person = None
        return front is None or not front.proxy(self)

    def _needs_workspace(self) -> bool:
        """Whether this request reads a workspace: the API, the MCP endpoint and the data files."""
        path = self._decoded_path(self.path)
        return path.startswith("/api/") or path == "/mcp" or self._is_data_path(path)

    def _public_page_file(self) -> bool:
        """A page file named by a plain path, one that decoding leaves as it is, so the routes
        (which match the raw path) and the file lookups (which decode it, some twice) all read the
        same name; and not a workspace route. A person's front answers nothing else itself
        (people.py:PersonalFront._page_file)."""
        raw = self.path.split("#", 1)[0].split("?", 1)[0]
        return "%" not in raw and self._decoded_path(raw) == raw and not self._needs_workspace()

    def _shell_seg(self, raw_path: str) -> Optional[str]:
        """The page shell a path names, a top-level .html (``/`` is index.html), or None."""
        seg = self._decoded_path(raw_path)
        if seg == "/":
            seg = "/index.html"
        return seg if seg.endswith(".html") and "/" not in seg[1:] else None

    def _query_name(self) -> Optional[str]:
        """The kernel a GET names in its query (``?name=``), for the workspace's clock."""
        _, _, query = self.path.partition("?")
        if not query:
            return None
        from urllib.parse import parse_qs
        names = parse_qs(query).get("name") or []
        return names[0] if names and isinstance(names[0], str) and names[0] else None

    def _declares_body(self) -> bool:
        # every Content-Length counts: "0" then "55" must not read as no body
        lengths = self.headers.get_all("Content-Length") or []
        return (self.headers.get("Transfer-Encoding") is not None or len(lengths) > 1
                or any(v.strip() not in ("", "0") for v in lengths))

    def handle_expect_100(self) -> bool:
        # the stdlib answers 100 Continue from inside its parse_request, so the refusals come
        # first, and a refused request never invites its body; parse_request checks the rest
        return (self._named_or_refused() and self._launch_key_or_refused() and self._own_account_or_refused()
                and self._signed_or_refused() and self._mcp_or_refused() and self._rate_or_refused()
                and super().handle_expect_100())

    def _rate_or_refused(self) -> bool:
        """A personal front's refusal, in place of 100 Continue, of a request its person's request
        rate would refuse (people.py:PersonalFront.refuses_before_continue)."""
        front = getattr(self.server, "people", None)
        return front is None or not front.refuses_before_continue(self)

    def _from_another_account(self) -> bool:
        """Whether this request's caller is a program on this computer that the serve cannot confirm as one of its own
        Unix account (principal.loopback_peer_is_ours): a caller on any loopback address (principal.is_loopback), or
        any caller of a connection the serve took on a loopback address of its own, whose socket carries another uid
        or cannot be found beside this connection's own socket (its inode), or whose connection is gone by the time
        both rows were read (_still_connected). Off Linux, where the lookup says ours, a connection gone by then (one
        its caller reset, whose reply could not arrive anyway) is another account's too. The answer is kept for the
        rest of the connection, which this handler lives as long as, when the lookup found the caller's row, this
        account's or another's. The answer of a lookup that found none (a read can skip a row) or could not read the
        table is kept for this request only (handle_one_request clears it), so a request looks up once at most and
        every part of it takes the caller for the same account, and the connection's next request looks again: a
        keyed serve that names a local person does not take its owner for nobody for as long as a browser keeps the
        connection open."""
        another = self.__dict__.get("_another_account")
        if another is None:
            another = self.__dict__.get("_another_this_request")
        if another is None:
            connection = getattr(self, "connection", None)
            try:
                server_end = connection.getsockname()
            except (AttributeError, OSError):          # no socket of its own, so no row can be its caller's
                server_end = None
            local = is_loopback(self.client_address[0]) or (server_end is not None and is_loopback(server_end[0]))
            ours = local and loopback_peer_is_ours(self.client_address, server_end, _socket_inode(connection))
            another = local and not (ours and _still_connected(connection))
            if not local or ours is not None:          # a row found, or no lookup to make: the connection's answer
                self._another_account = another
            else:
                self._another_this_request = another
        return another

    def _loopback_rule_refused(self) -> bool:
        """Whether the loopback rule (principal.resolve_actor) would name this request's caller, but the caller is a
        program of another Unix account (_from_another_account), which the rule is not for. Asked only where the rule
        names someone (principal.loopback_names_someone), and never on a person's own serve, which takes the name its
        front signed (_door_actor), nor on a public serve, whose loopback callers are anyone (human:public)."""
        srv = self.server
        return (getattr(srv, "person", None) is None and not getattr(srv, "public", False)
                and loopback_rule_decides(self.headers, self.client_address[0]) and loopback_names_someone()
                and self._from_another_account())

    def _own_account_or_refused(self) -> bool:
        """A 401, on a serve with no door or gateway in front (no KSCOPE_ACTOR_KEY), for a caller on a loopback
        address that the serve cannot confirm as a program of its own Unix account (_from_another_account) and that
        sends no listed token (principal.listed_token, whoever that token names). Such a serve takes a loopback caller
        for its one local person, and would run any other's work as nobody with its tools unsandboxed. A caller on
        this computer that dials a non-loopback address of the machine is not looked up, and is nobody, as any caller
        from the network is. A person's own serve and a public serve are exempt, as in _loopback_rule_refused, and so
        is the KernelBox bundle, whose path's secret is the capability. A serve that requires a principal refuses, in
        _signed_or_refused, every caller its door did not sign, of any account, except one that sends a listed token
        whose owner is not a guest, and the KernelBox bundle and install-script GETs. On a serve with the key an
        unsigned caller is nobody (_request_actor), as every unsigned one is there. The credentials and the path are
        read first, and the socket table only for a request they leave. The connection closes, because a body is never
        read."""
        srv = self.server
        if (os.environ.get("KSCOPE_ACTOR_KEY") or principal_required() or getattr(srv, "person", None) is not None
                or getattr(srv, "public", False) or self._door_actor() != "unknown" or listed_token(self.headers)):
            return True
        from . import kbox_link
        if (self.command == "GET" and kbox_link.is_bundle_path(self.path)) or not self._from_another_account():
            return True
        self.close_connection = True
        # not a call: the call log keeps no row for it (calllog.note), and its timing is its own
        self._noted, self._t_recv = True, time.monotonic()
        self._send_json(401, {"ok": False, "stage": "request", "code": "not_this_account",
                              "error": "this serve answers a program that calls it on a loopback address only when it "
                                       "can confirm that the program runs as the serve's own Unix account, and it "
                                       "could not confirm that for this connection",
                              "hint": "start the serve as your own account, the one your browser and agents run as "
                                      "(never run a browser as root). A browser on another computer must reach it "
                                      "through a connection your account opens on this one: OpenSSH's port "
                                      "forwarding does, but Tailscale SSH and some proxies connect as another "
                                      "account, so there run uv run local.py --ssh <this server> on your computer "
                                      "instead of ssh -L (docs/local.md, 'Open the Linux UI over SSH'). An agent of "
                                      "another account can instead send a token the serve lists in "
                                      "KSCOPE_ACTOR_TOKENS_JSON (Authorization: Bearer <token>), which gives an "
                                      "agent's standing, never the local person's"},
                        send_body=self.command != "HEAD")
        return False

    def _signed_or_refused(self) -> bool:
        if not (principal_required() and self._door_actor() == "unknown"):
            return True
        from . import kbox_link
        if self.command == "GET" and kbox_link.is_bundle_path(self.path):
            return True                 # the KernelBox bundle: its path's secret is the capability
        self.close_connection = True
        # not a call: the call log keeps no row for it (calllog.note), and its timing is its own
        self._noted, self._t_recv = True, time.monotonic()
        self._send_json(401, {"ok": False, "stage": "request", "code": "unauthenticated",
                              "error": "this server answers only requests signed by its front door",
                              # an agent that reads this must not go looking for a login: it names its route
                              "hint": "a person opens the studio through its sign-in URL, or "
                                      "through the gateway's address where studio/gateway fronts it; an agent "
                                      "paired on a folder needs no login and never uses the person's: it asks "
                                      "through the folder's go file, as the guide the page wrote into that "
                                      "folder says; any other agent sends a token the serve lists in "
                                      "KSCOPE_ACTOR_TOKENS_JSON (Authorization: Bearer <token>)"},
                        send_body=self.command != "HEAD")
        return False

    def _mcp_or_refused(self) -> bool:
        """A serve with no MCP endpoint (``KSCOPE_MCP=0`` or a public serve: ``LiveServer.mcp_on``)
        refuses ``/mcp`` for every method and every spelling of the path (``/%6dcp``, ``/mcp/``),
        here, before a method's handler runs, so a method the serve has no handler for is refused
        the same way. The connection closes, because a body is never read."""
        if getattr(self.server, "mcp_on", True):
            return True
        if page_surface.canonical(self.path) != "/mcp":
            return True
        self.close_connection = True
        # not a call: the call log keeps no row for it (calllog.note)
        self._noted, self._t_recv = True, time.monotonic()
        payload = {"ok": False, "code": "mcp_off",
                   "error": "the MCP endpoint is off on this server",
                   "hint": "use the page: an agent works through its agent folder's go file"}
        self._send_json(403, payload, send_body=self.command != "HEAD")
        return False

    def _allow_for(self, path: str) -> str:
        """The methods a path takes: an API endpoint and /mcp GET and POST, any other path GET and
        HEAD."""
        raw = path.split("?", 1)[0]
        return "GET, POST" if raw.startswith("/api/") or raw == "/mcp" else "GET, HEAD"

    def _refuse_request(self, code: int, payload: dict, *, allow: Optional[str] = None,
                        send_body: bool = True) -> None:
        """A refusal of the request's method as the serve's JSON, with an
        ``Allow`` header when given."""
        self._extra_headers = {"Allow": allow} if allow else None
        try:
            self._send_json(code, payload, send_body=send_body)
        finally:
            self._extra_headers = None

    def _client_gone(self) -> bool:
        """The client closed its end while this request waited (an aborted prefetch).  Only
        a read-only request may be dropped on this word."""
        sock = getattr(self, "connection", None)
        if sock is None:
            return False
        try:
            # a zero-timeout readiness check first (a socket with a timeout waits inside
            # recv); poll, not select, which refuses fds >= 1024
            poller = select.poll()
            poller.register(sock, select.POLLIN)
            if not poller.poll(0):
                return False
            data = sock.recv(1, socket.MSG_PEEK)
        except (ConnectionResetError, BrokenPipeError):
            return True
        except (OSError, ValueError):
            return False
        return data == b""

    def _accept_ms(self) -> int:
        """First request byte -> this handler started.  Zero on a healthy server."""
        t_recv = getattr(self, "_t_recv", None)
        t0 = getattr(self, "_t_first_byte", None)
        if not (t_recv and t0):
            return 0
        return int(max(0.0, t_recv - t0) * 1000)

    _EMPTY_OPTIONAL_CATALOGS = {
        "/data/index.json": {"schema": "lineinfo-split/index@1", "kernels": []},
        "/data/tindex.json": {"schema": "lineinfo-split/tindex@1", "kernels": [], "tdiffs": []},
        "/data/mindex.json": {"schema": "lineinfo-split/mindex@1", "matches": []},
        "/data/vindex.json": {"schema": "lineinfo-split/vindex@1", "versions": [], "aliases": {}},
        "/data/sindex.json": {"schema": "lineinfo-split/sindex@1", "traces": []},
        "/data/rindex.json": {"schema": "lineinfo-split/rindex@1", "runs": []},
    }

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        # below get_request's 30 s socket timeout, so a client stops reusing a socket
        # before the server closes it
        self.send_header("Keep-Alive", "timeout=25")
        # Without Cache-Control a browser applies heuristic freshness to data/*.json and
        # shows pre-compile state for minutes.
        # a stdlib error answered before the request line parsed (a bad version, a line too long)
        # comes here with no path
        path = getattr(self, "path", "")
        cache = self._cache_control_for(path)
        if cache == "no-store" and self._a_persons_request(path):
            # the one word on a person's answer: a route's own weaker header beside it would be a second opinion
            self._headers_buffer = [line for line in getattr(self, "_headers_buffer", [])
                                    if not line.lower().startswith(b"cache-control:")]
        self.send_header("Cache-Control", cache)
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        # only the report and H5Web frames may be framed, and only by this origin's own page (csp.py)
        frame = getattr(self, "path", "").split("?", 1)[0] in (csp.REPORT_FRAME_PATH, csp.H5WEB_FRAME_PATH)
        self.send_header("X-Frame-Options", "SAMEORIGIN" if frame else "DENY")
        # what a document from this serve may run and reach (csp.py); the shell names the scripts its packs run,
        # for its own response only (a kept-alive connection's next request gets none)
        self.send_header("Content-Security-Policy",
                         csp.policy(getattr(self, "path", ""), self.__dict__.pop("_csp_hashes", ()),
                                    host=csp.page_host(getattr(self, "headers", None))))
        # the run key whose GPU run the personal front charged unsettled and this request's parse found it asks for
        # none of, so the front gives that run back (mcp_binding.charged_arguments_refusal)
        unused = self.__dict__.pop("run_unused", None)
        if unused is not None:
            from .people import RUN_UNUSED_HEADER
            self.send_header(RUN_UNUSED_HEADER, unused)
        # the kernel whose build the personal front must let this request through as before its collect compiles
        # that build's proof (request_context.DispatchRequest.unadmitted, recompile_phased.proof_refusal)
        unadmitted = self.__dict__.pop("build_unadmitted", None)
        if unadmitted is not None:
            from .people import UNADMITTED_BUILD_HEADER
            self.send_header(UNADMITTED_BUILD_HEADER, unadmitted)
        # on a person's serve, the kernel whose build this request's reply leaves parked, whose room the personal front
        # keeps for the collect of its proof (request_context.DispatchRequest.parked, admission.Admission._build_of):
        # the kernel this serve's record booked with the build's token, and only while that record still holds the
        # build as the headers go, so never one a later dispatch of the same request already collected, as an agent's
        # propose_version collects its own build (worker_pool.parked_kernel)
        token = self.__dict__.pop("build_parked", None)
        kernel = None if token is None else self.server.parked_kernel(token)
        if kernel is not None:
            from .people import PARKED_BUILD_HEADER
            self.send_header(PARKED_BUILD_HEADER, kernel)
        super().end_headers()

    def _cache_control_for(self, path: str) -> str:
        """The app shell is no-store (under no-cache a reload still rendered a stale
        style.css); data and vendor files no-cache, so their 304s stay cheap; an asset whose
        URL pins its content is immutable.  A ?v= that is not the current token is a stale
        shell asking: no-store.  On a serve with people, a workspace's data and API answers are
        no-store too (_a_persons_answer)."""
        no_frag = path.split("#", 1)[0]
        p, _, query = no_frag.partition("?")
        if self._a_persons_request(path):
            return "no-store"
        if p.startswith("/vendor/"):
            if _HASHED_VENDOR_RE.search(p):
                return "public, max-age=31536000, immutable"
            return "no-cache"
        if p in ("", "/") or p.endswith((".html", ".css", ".js")):
            if p.endswith((".css", ".js")) and query:
                for kv in query.split("&"):
                    k, _, v = kv.partition("=")
                    if k == "v" and v and self._token_pins_file(p, v):
                        return "public, max-age=31536000, immutable"
            return "no-store"
        return "no-cache"

    def _a_persons_answer(self, path: str) -> bool:
        """Whether ``path`` (no query) answers from a workspace on a serve with people: its data files, its API
        and its MCP endpoint. Every person's page has the same address, so a browser that kept such an answer
        would hold one person's sources and results under the URL the next person on that browser asks for
       . These answers are therefore never stored (no-store), and never 304: _forget_validators drops a
        request's validators, so a copy the browser stored before this rule, or for someone else, is not
        confirmed as current. The page's own files are the same for everyone and keep their caching."""
        if getattr(self.server, "retention", "shared") != "personal" and getattr(self.server, "person", None) is None:
            return False
        return path == "/mcp" or path.startswith(("/api/", "/data/")) or path in ("/api", "/data")

    def _a_persons_request(self, path: str) -> bool:
        """_a_persons_answer for a request path, by the address as it was written and as it is served: the API
        is routed by the first (/api/version/..%2f.. is still a version read) and a file by the second
        (/%64ata/x and /vendor/..%2fdata/x are data files), so either one makes it a person's answer."""
        if getattr(self.server, "retention", "shared") != "personal" and getattr(self.server, "person", None) is None:
            return False
        raw = path.split("#", 1)[0].split("?", 1)[0]
        return self._a_persons_answer(raw) or self._a_persons_answer(self._decoded_path(raw))

    def _forget_validators(self) -> None:
        """Drop the validators of a request for a person's answer: If-Modified-Since and If-None-Match, and a
        Range that an If-Range guards, since the copy it would continue may be someone else's."""
        if self._a_persons_request(self.path):
            if self.headers.get("If-Range") is not None:
                del self.headers["Range"]
            for name in ("If-Modified-Since", "If-None-Match", "If-Range"):
                del self.headers[name]

    def _maybe_serve_static_coded(self, send_body: bool = True) -> bool:
        """A webui text asset, as zstd or gzip for a client that accepts one (_coding), with the stdlib's
        Last-Modified / 304 contract; anything else falls through."""
        coding = self._coding()
        clean = self._decoded_path(self.path)
        if coding == "zstd" and clean.lower().endswith(".html"):
            # never a page as zstd: a gateway in front of the serve may write into a page (kg-edge's shim), and
            # undoes only gzip to do it
            coding = "gzip" if self._accepts_gzip() else None
        if coding is None:
            return False
        if self._is_data_path(clean) or clean.startswith("/api/"):
            return False
        if not clean.lower().endswith(_STATIC_GZ_EXT):
            return False
        fs = self.translate_path(self.path)
        if csp.download_only(self.path, self.guess_type(fs)):
            return False                       # send_head sends it whole, as a download
        try:
            st = os.stat(fs)
        except OSError:
            return False
        if not stat.S_ISREG(st.st_mode) or not (_GZIP_MIN <= st.st_size <= _GZIP_FILE_MAX):
            return False
        ims = self.headers.get("If-Modified-Since")
        if ims is not None and self.headers.get("If-None-Match") is None:
            try:
                from email.utils import parsedate_to_datetime
                import datetime as _dt
                ims_dt = parsedate_to_datetime(ims)
                if ims_dt.tzinfo is None:
                    ims_dt = ims_dt.replace(tzinfo=_dt.timezone.utc)
                last = _dt.datetime.fromtimestamp(st.st_mtime, _dt.timezone.utc)
                if last.replace(microsecond=0) <= ims_dt:
                    self.send_response(304)
                    self.end_headers()
                    return True
            except (TypeError, IndexError, OverflowError, ValueError):
                pass
        try:
            with open_served_file(fs, refuse=self._refused()) as f:
                raw = f.read()
        except OSError:
            return False
        key = (fs, stat_key(fs))
        body = (_static_coded_body(key, raw, coding) if key[1] is not None
                and key[1][2:4] == (st.st_size, st.st_mtime_ns) and len(raw) == st.st_size
                else encode(raw, coding))
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(fs))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Encoding", coding)
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Last-Modified", self.date_time_string(st.st_mtime))
        self.end_headers()
        if send_body:
            try:
                self.wfile.write(body)
            except OSError:
                pass                           # client went away mid-stream
        return True

    def _maybe_serve_media_range(self, send_body: bool = True) -> bool:
        """A webui video asked for by byte range, as a browser's player asks (206, one range).
        The stdlib ignores Range and answers 200, and then the player cannot seek: a jump in
        pair.html's film or the guide's recording went back to the start. Only a GET with one
        well-formed range is answered here (416 when it starts past the end). No Range, HEAD,
        several ranges, an inverted range, or an If-Range the file no longer matches all fall
        through to the stdlib's whole-file 200, as RFC 9110 has a server ignore them, and a
        conditional GET falls through to its 304."""
        rng = (self.headers.get("Range") or "").strip()
        clean = self._decoded_path(self.path)
        if not send_body or not rng or self._is_data_path(clean) or clean.startswith("/api/"):
            return False
        if self.headers.get("If-Modified-Since") or self.headers.get("If-None-Match"):
            return False                       # a cache's check comes first: the stdlib's 304, or the whole file
        if not clean.lower().endswith(_MEDIA_EXT):
            return False
        m = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", rng)
        if m is None or m.group(1) == m.group(2) == "":
            return False
        fs = self.translate_path(self.path)
        try:
            f = open_served_file(fs, refuse=self._refused())
        except OSError:
            return False
        with f:
            st = os.fstat(f.fileno())          # the size and time of the bytes this answer sends
            if not stat.S_ISREG(st.st_mode):
                return False
            last = self.date_time_string(st.st_mtime)
            if_range = self.headers.get("If-Range")
            if if_range is not None and if_range.strip() != last:
                return False                   # the player's partial copy is of an older file
            size = st.st_size
            if m.group(1) and m.group(2) and int(m.group(2)) < int(m.group(1)):
                return False                   # an inverted range is ignored, even one past the end
            if m.group(1) == "":               # the last N bytes
                start, end = max(0, size - int(m.group(2))), size - 1
            else:
                start = int(m.group(1))
                end = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
            if start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(fs))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Last-Modified", last)
            self.end_headers()
            self._send_file_bytes(f, end - start + 1, start)
        return True

    def _send_file_bytes(self, f, length: int, start: int = 0) -> None:
        """Send at most the advertised length. Close a short reply even on keep-alive."""
        try:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(left, _FILE_CHUNK))
                if not chunk:
                    self.close_connection = True
                    break
                self.wfile.write(chunk)
                left -= len(chunk)
        except OSError:
            self.close_connection = True

    # Shell HTML fingerprints its own local <script>/<link> URLs with ?v=<token>, so a
    # client that ignored no-store on an earlier load has nowhere stale to serve from.
    _SHELL_ASSET_RE = re.compile(
        rb'\b(src|href)="(?!https?:|//|/?vendor/|data:)([^"?#]+\.(?:js|css))"')

    def _token_pins_file(self, url_path: str, token: str) -> bool:
        """Whether ?v=<token> pins the file this response carries. The shell names about 200 files, so one page
        load must not list the directory 200 times. A token digests each file's bytes, so a file whose own
        signature is the one that token was computed from still holds the bytes that URL means, whatever
        happened to the other files. Anything else takes the full check. The stat comes after the body was
        read, so a file replaced in between looks changed and is not pinned."""
        d = self.server.webui_dir
        with page_identity.TOKEN_LOCK:
            hit = page_identity.TOKEN_MEMO.get(d)
        if hit is not None and hit[1] == token:
            known = hit[0].get(url_path[1:])
            if known is not None:
                try:
                    if page_identity.file_signature(os.stat(os.path.join(d, url_path[1:]))) == known:
                        return True
                except OSError:
                    pass
        return token == self._shell_build_token()

    def _shell_build_token(self) -> str:
        return page_identity.webui_token(self.server.webui_dir, self.server.private_roots)

    def _maybe_serve_data_cubin(self, seg: str, send_body: bool = True) -> bool:
        """/data/*.cubin with its verdict header (the caller confined the path)."""
        if not self._is_data_path(seg):
            return False
        target = os.path.realpath(self.translate_path(self.path))
        if not (target.endswith(".cubin") and os.path.isfile(target)):
            return False          # judged by the file it names, not the URL's spelling
        try:
            with open_served_file(target) as f:
                data = f.read()
        except OSError:
            return False                      # the inherited handler answers 404
        from ..items import ItemError
        try:
            verdict = data_cubin_verdict(self.server.data_dir, target, data,
                                         workdir=getattr(self.server, "workdir", None))
        except ItemError:
            self.send_error(503, "The cubin's version could not be read")
            return True
        if verdict is None:
            self.send_error(409, "The cubin changed while it was being read")
            return True
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header(VERDICT_HEADER, verdict["header"])
        self.end_headers()
        if send_body:
            try:
                self.wfile.write(data)
            except OSError:
                pass                          # client went away mid-stream
        return True

    def _maybe_serve_data_json(self, seg: str, send_body: bool = True) -> bool:
        """/data/*.json with an ETag on every file (the inherited Last-Modified is whole
        seconds, so a rewrite within one second answered 304 with old bytes) and gzip up to
        _GZIP_FILE_MAX. A file stored gzip-encoded (a version's artifact) goes out as it is to
        a client that takes gzip, whatever its size, and decoded to one that does not
        (_send_stored_gzip)."""
        if not (self._is_data_path(seg) and seg.endswith(".json")):
            return False
        # the raw path, the one _data_escapes confined a moment ago
        target = self.translate_path(self.path)
        if not os.path.isfile(target):
            return False
        if send_body and seg.count("/") == 2 and seg not in self._EMPTY_OPTIONAL_CATALOGS:
            from types import SimpleNamespace
            from . import pipe_ops
            pipe_ops.prime_artifact(SimpleNamespace(workdir=getattr(self.server, "workdir", None),
                                                    data_dir=self.server.data_dir,
                                                    private_workspace=getattr(self.server, "personal_client", lambda: False)()),
                                    seg[len("/data/"):-len(".json")])
        try:
            fh = open_served_file(target)
        except OSError:
            return False
        with fh:
            # A publication replaces the path atomically. Take the validators,
            # cache key, overlay and length from the very file we will send.
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                return False
            # A point-in-time restore can put the old mtime back.
            idkey = (st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns)
            etag = '"%x-%x-%x-%x"' % idkey
            wd = getattr(self.server, "workdir", None)
            if wd:
                from .import_ops import overlay_name, overlaid_body
                logical = os.path.join(self.server.data_dir, seg.removeprefix('/data/'))
                ov = overlaid_body(self.server.data_dir, wd, target, idkey, stream=fh,
                                   logical_name=overlay_name(self.server.data_dir, logical, wd))
                if ov is not None:
                    return self._serve_overlaid(ov[0], etag[:-1] + "-" + ov[1] + '"', st, send_body)
            if self._not_modified(etag):
                return True
            decoded = _items.payload_stream(fh)
            if decoded is not fh:
                return self._send_stored_gzip(fh, decoded, etag, st, send_body)
            gz = (_GZIP_MIN <= st.st_size <= _GZIP_FILE_MAX and self._accepts_gzip())
            t_read = time.monotonic()
            raw = fh.read(st.st_size + 1) if gz else None
            if gz and len(raw) != st.st_size:
                self.send_error(503, "The artifact changed while it was being read")
                return True
            read_ms = (time.monotonic() - t_read) * 1000
            t_gzip = time.monotonic()
            body = _gzip_file_body((target,) + idkey, raw) if gz else None
            gzip_ms = (time.monotonic() - t_gzip) * 1000
            self._send_json_file_headers(
                st.st_size, len(body) if gz else st.st_size, etag, st, gz,
                timing=f"ks_file_read;dur={read_ms:.3f}, ks_gzip;dur={gzip_ms:.3f}")
            if send_body:
                if gz:
                    self.wfile.write(body)
                else:
                    self._send_file_bytes(fh, st.st_size)
        return True

    def _send_stored_gzip(self, fh, decoded, etag: str, st, send_body: bool) -> bool:
        """A data file stored gzip-encoded: as it is to a client that takes gzip, else decoded.
        A large decoded body streams in chunks. Only a decoder that reached the end can
        finish the reply, because the trailer's length is only a hint for X-JSON-Bytes."""
        decoded_errors = (EOFError, zlib.error, gzip.BadGzipFile, ValueError)    # ValueError: past DECODED_MAX
        if self._accepts_gzip():
            self._send_json_file_headers(_items.payload_claimed_size(fh), st.st_size, etag, st, True)
            if send_body:
                self._send_file_bytes(fh, st.st_size)
            return True
        claim = _items.payload_claimed_size(fh)
        try:
            head = decoded.read(_GZIP_FILE_MAX + 1)
            whole = len(head) <= _GZIP_FILE_MAX
            length = len(head) if whole else None
            if not whole and self.request_version != "HTTP/1.1":
                # HTTP/1.0 has no chunks. Measure and validate on this same descriptor
                # before promising success, then rewind it for the body.
                length = len(head)
                del head
                while block := decoded.read(_FILE_CHUNK):
                    length += len(block)
            # A concatenated stream cut between members still decodes cleanly.
            if length is not None and fh.tell() != st.st_size:
                self.send_error(503, "The artifact changed while it was being read")
                return True
        except decoded_errors as exc:
            self.send_error(500, f"the stored file is damaged: {exc}")
            return True
        self._send_json_file_headers(claim if length is None else length, length, etag, st, False)
        if not send_body:
            return True
        try:
            if whole:
                self.wfile.write(head)
            elif length is not None:
                self._send_file_bytes(decoded, length)
            else:
                block = head
                del head
                while block:
                    self.wfile.write(b"%x\r\n" % len(block))
                    self.wfile.write(block)
                    self.wfile.write(b"\r\n")
                    block = decoded.read(_FILE_CHUNK)
                if fh.tell() != st.st_size:
                    self.close_connection = True
                    return True
                self.wfile.write(b"0\r\n\r\n")
        except decoded_errors:
            # No final chunk. A close by itself looked like a complete download.
            self.close_connection = True
        return True

    def _not_modified(self, etag: str) -> bool:
        """Answer 304 when the client already holds ``etag``."""
        if etag not in (self.headers.get("If-None-Match") or ""):
            return False
        self.send_response(304)
        self.send_header("ETag", etag)
        self.send_header("Vary", "Accept-Encoding")
        self.end_headers()
        return True

    def _serve_overlaid(self, body: bytes, etag: str, st, send_body: bool) -> bool:
        """An in-memory /data body, with the file path's ETag, gzip and header rules."""
        if self._not_modified(etag):
            return True
        raw_len = len(body)
        gz = _GZIP_MIN <= raw_len and self._accepts_gzip()
        if gz:
            body = gzip.compress(body, 6)
        self._send_json_file_headers(raw_len, len(body), etag, st, gz)
        if send_body:
            self.wfile.write(body)
        return True

    def _send_json_file_headers(self, json_bytes: int, length: Optional[int], etag: str, st, gz: bool,
                                timing: Optional[str] = None) -> None:
        """A body of unmeasured length uses HTTP/1.1 chunks."""
        self.send_response(200)
        if timing:
            self.send_header("Server-Timing", timing)
        self.send_header("X-JSON-Bytes", str(json_bytes))
        self.send_header("Content-Type", "application/json")
        if length is None:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", str(length))
        for k, v in (getattr(self, "_extra_headers", None) or {}).items():
            self.send_header(k, v)                  # build_watch's event and sequence
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", self.date_time_string(st.st_mtime))
        self.send_header("Vary", "Accept-Encoding")
        if gz:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()

    def _maybe_serve_shell(self, raw_path: str) -> bool:
        """A top-level shell .html with cache-busted asset URLs; else False."""
        seg = self._shell_seg(raw_path)
        if seg is None:
            return False
        try:
            with open_served_file(self.translate_path(seg), refuse=self._refused()) as fh:
                body = fh.read()
        except OSError:
            return False
        token = self._shell_build_token().encode()
        body = self._SHELL_ASSET_RE.sub(
            lambda m: b'%s="%s?v=%s"' % (m.group(1), m.group(2), token), body)
        if getattr(self.server, "shell_pack", False):
            # each run of the shell's own files as one pack (shellpack.py), whose scripts its policy names
            body, self._csp_hashes = shellpack.packed_shell(body, token, lambda names: self._pack(names, token)[1])
        if seg == "/index.html":
            # the words of the page's first messages (webui/first_words.js), an overlay's copy first
            ov = self.server.webui_overlay
            body = body.replace(b"</head>", first_words.shell_tag(
                (ov and _overlay_file(ov, first_words.NAME), os.path.join(self.server.webui_dir, first_words.NAME)))
                + b"</head>", 1)
        # the page compares this with /api/status's identity and asks for a reload when they differ
        ident = page_identity.identity(self.server.webui_dir, self.server.private_roots)
        body = body.replace(b"</head>", b'<meta name="kg-identity" content="%s">\n</head>' % ident.encode(), 1)
        if getattr(self.server, "cpu_only", False):
            # the page hides its GPU verbs from the first paint, before its status arrives
            body = body.replace(b"<html", b'<html data-kg-cpu-only="1"', 1)
        if getattr(self.server, "retention", "shared") == "personal" or getattr(self.server, "person", None) is not None:
            body = body.replace(b"<html", b'<html data-kg-retention="personal"', 1)
        # whose browser storage this page's is (webui/personstore.js): on a studio with people, the person the
        # front admitted or this serve belongs to, and "owner" for anyone else it lets in. A serve without people
        # stamps nothing, and its page keeps what the browser stored.
        whose = self._storage_owner()
        if whose:
            body = body.replace(b"<html", b'<html data-kg-person="%s"' % whose.encode(), 1)
        # the top bar's workspace item takes its exact width from the first paint
        stamp = self.server.workspace_stamp(getattr(self, "admitted_person", None) is not None)
        body = body.replace(b"<html", b'<html data-kg-workspace="%s"' % stamp.encode(), 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return True

    def _storage_owner(self) -> str:
        """The name the page shell carries as ``data-kg-person``, or '' on a serve without people. An id
        that is not plain letters, digits, hyphens and underscores, or that reads "owner", is no name: "?", for which the page clears on every load."""
        person = getattr(self.server, "person", None)
        whose = getattr(self, "admitted_person", None) or (person.guest if person is not None else None)
        if whose is None:
            return "owner" if getattr(self.server, "retention", "shared") == "personal" else ""
        return whose if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", str(whose)) and whose != "owner" else "?"

    _PACK_LOCK = forksafe.fresh(threading.Lock())
    _PACK_ENCODERS = _pack_encoders(proc.effective_cpu_count())
    # (webui_dir, names) -> (build token, body, script hashes, {coding: body in it}, encoder lock), oldest first
    _PACKS: dict = forksafe.fresh({})

    def _pack(self, names: tuple, token: bytes, asked: bool = False, coding: "str | None" = None) -> tuple:
        """The pack of ``names`` (shellpack.pack) as the files are under ``token`` -> (body, script hashes), the body
        in ``coding`` (encode) when one is named, each made once. One is made at a time, so a burst of first page
        loads makes it once, and one that cannot be made is not kept. One ``asked`` for by its URL is made only when
        a page shell names it, so a pack of any other files costs this serve nothing (OSError)."""
        key = (self.server.webui_dir, names)
        with self._PACK_LOCK:
            hit = self._PACKS.get(key)
            if hit is None or hit[0] != token:
                if asked and not self._a_shell_names(names):
                    raise OSError("no shell names this pack")
                body, hashes = shellpack.pack(names, self._webui_bytes)
                hit = (token, body, hashes, {}, next(self._PACK_ENCODERS))
                self._PACKS.pop(key, None)
                # a serve's shells name about 13 runs, so the oldest past 32 is another web UI's (a test's)
                while len(self._PACKS) >= 32:
                    del self._PACKS[next(iter(self._PACKS))]
                self._PACKS[key] = hit
        _, body, hashes, coded, encoder = hit
        if coding is None:
            return body, hashes
        with encoder:
            if coding not in coded:
                coded[coding] = encode(body, coding)
            return coded[coding], hashes

    def _webui_bytes(self, name: str) -> bytes:
        with open_served_file(os.path.join(self.server.webui_dir, name), refuse=self.server.private_roots) as f:
            return f.read()

    def _a_shell_names(self, names: tuple) -> bool:
        """Whether a page shell of the web UI (a top-level .html) names this run of its own files (shellpack.runs)."""
        def names_it(shell):
            try:
                return names in shellpack.runs(self._webui_bytes(shell))
            except OSError:
                return False
        with os.scandir(self.server.webui_dir) as it:
            return any(names_it(e.name) for e in it if e.name.endswith(".html") and e.is_file())

    def _maybe_serve_pack(self, send_body: bool) -> bool:
        """A pack of the shell's own files (shellpack.py), as the files are now, or False for another path. Its
        Cache-Control follows its ?v= as a file's does (_cache_control_for), so it is immutable under the current
        token. A file it names that cannot go in a pack makes it a 404, as the file's own absence would."""
        names = shellpack.names(self.path)
        if names is None:
            return False
        current = self._shell_build_token()
        if shellpack.token(self.path) != current:
            # a shell from before the files changed; no-store, as any ?v= of another token (_cache_control_for)
            out, coding = shellpack.STALE_PACK, None
        else:
            coding = self._coding()
            try:
                out, _hashes = self._pack(names, current.encode(), asked=True, coding=coding)
            except (OSError, UnicodeDecodeError):
                self.send_error(404, "File not found")
                return True
        self.send_response(200)
        self.send_header("Content-Type", "text/javascript; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.send_header("Vary", "Accept-Encoding")
        if coding:
            self.send_header("Content-Encoding", coding)
        self.end_headers()
        if send_body:
            self.wfile.write(out)
        return True

    @staticmethod
    def _is_data_path(path: str) -> bool:
        return path == "/data" or path.startswith("/data/")

    @staticmethod
    def _unquoted_path(path: str) -> str:
        """The URL path decoded exactly once, with its dot segments as the request spelled them."""
        path = path.split("#", 1)[0].split("?", 1)[0]
        try:
            return unquote(path, errors="surrogatepass")
        except UnicodeDecodeError:
            return unquote(path)

    @staticmethod
    def _decoded_path(path: str) -> str:
        """Decode once and normalize like the static translator before workspace routing."""
        decoded = LiveHandler._unquoted_path(path)
        clean = "/" + posixpath.normpath(decoded).lstrip("/")
        if clean == "/.":
            clean = "/"
        return clean + "/" if decoded.endswith("/") and clean != "/" else clean

    def send_head(self):
        """The stdlib's static answer, with every file and listing opened through
        share_store.open_served: no link in a served tree reaches the share store, an index page
        and a directory listing included. A file csp.download_only names (a script or a stylesheet
        under /data or /reports, a project's page) goes out as a download, never with its own type."""
        import datetime
        import email.utils
        import urllib.parse
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            parts = urllib.parse.urlsplit(self.path)
            if not parts.path.endswith("/"):
                self.send_response(301)
                self.send_header("Location", urllib.parse.urlunsplit(
                    (parts[0], parts[1], parts[2] + "/", parts[3], parts[4])))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return None
            for index in getattr(self, "index_pages", ("index.html", "index.htm")):   # 3.11 has none
                index = os.path.join(path, index)
                if os.path.isfile(index):
                    path = index
                    break
            else:
                return self.list_directory(path)
        ctype = self.guess_type(path)
        if path.endswith("/"):
            self.send_error(404, "File not found")
            return None
        try:
            f = open_served_file(path, refuse=self._refused())
        except OSError:
            self.send_error(404, "File not found")
            return None
        try:
            fs = os.fstat(f.fileno())
            if "If-Modified-Since" in self.headers and "If-None-Match" not in self.headers:
                try:
                    ims = email.utils.parsedate_to_datetime(self.headers["If-Modified-Since"])
                except (TypeError, IndexError, OverflowError, ValueError):
                    ims = None
                if ims is not None:
                    if ims.tzinfo is None:
                        ims = ims.replace(tzinfo=datetime.timezone.utc)
                    if ims.tzinfo is datetime.timezone.utc:
                        last = datetime.datetime.fromtimestamp(
                            fs.st_mtime, datetime.timezone.utc).replace(microsecond=0)
                        if last <= ims:
                            self.send_response(304)
                            self.end_headers()
                            f.close()
                            return None
            # a script or a stylesheet under /data or /reports, and a project's page, goes out as a download (csp.py)
            download = csp.download_only(self.path, ctype)
            self.send_response(200)
            self.send_header("Content-type", "application/octet-stream" if download else ctype)
            if download:
                self.send_header("Content-Disposition", "attachment")
            self.send_header("Content-Length", str(fs[6]))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            return f
        except BaseException:
            f.close()
            raise

    def list_directory(self, path):
        """No serve lists a directory: it answers as a missing file does, so a folder of the webui or of
        the data names none of its files. (This is the class's only list_directory; a second definition
        would silently replace this one.)"""
        self.send_error(404, "File not found")
        return None

    def translate_path(self, path: str) -> str:
        """One answer per path within a request: the checks (_data_escapes, inside_share_dir) and
        the file served name the same target, and a ``/data/<kernel>.json`` answer reads the item
        store, which three resolutions per GET read three times."""
        memo = self.__dict__.setdefault("_translated", {})
        found = memo.get(path)
        if found is None:
            found = memo[path] = self._translate_path(path)
        return found

    def _translate_path(self, path: str) -> str:
        # /data/* resolves against the configured data dir (it may live outside webui/),
        # through the inherited mapping so MIME, Length and 304 behave like any static file
        clean = self._decoded_path(path)
        ov = self.server.webui_overlay
        # the overlay answers its one name only as spelled, never through a dot segment or traversal
        if ov and clean in WEBUI_OVERLAY_FILES and self._unquoted_path(path) == clean:
            cand = _overlay_file(ov, clean[1:])
            if cand:
                return cand
        if self._is_data_path(clean):
            rel = clean[len("/data/"):]
            if rel == "items" or rel.startswith("items/"):
                # an item's file is served from its live publication only, whichever reference the
                # page holds: a replaced, expired or removed one is a 404 like a missing file
                from .. import captures, items as _items
                try:
                    # a numscope report is rendered on its first open
                    return captures.numscope_html(self.server.data_dir, rel)
                except _items.ItemError as e:
                    if e.code in ("numscope_render_failed", "store_busy", "item_busy"):
                        # answered by name (_serve_files): a busy store is not a missing report
                        self._render_failed = (e.code, str(e))
                    return os.path.join(self.server.data_dir, "items", ".gone")
            saved = self.directory
            try:
                self.directory = self.server.data_dir
                # re-quoted: the inherited translator decodes again
                suffix = quote(clean[len("/data"):] or "/", safe="/", errors="surrogatepass")
                from ..items import views
                target = super().translate_path(suffix)
                if os.path.dirname(target) == os.path.realpath(self.server.data_dir):
                    from ..versions import current_artifact_path
                    from ..items import ItemError
                    try:
                        return current_artifact_path(self.server.data_dir,os.path.basename(target))
                    except (ItemError, FileNotFoundError):
                        return os.path.join(self.server.data_dir,'items','.gone')
                return target
            finally:
                self.directory = saved
        return super().translate_path(path)

    def _data_escapes(self) -> bool:
        # Fail closed: after symlinks the target must still be under the data dir.  An
        # escape answers 404 like a missing file; a 403 would leak that it exists.
        base = os.path.realpath(self.server.data_dir)
        real = os.path.realpath(self.translate_path(self.path))
        try:
            return os.path.commonpath((base, real)) != base
        except ValueError:  # different drives on Windows
            return True

    def _send_empty_optional_catalog(self, path: str, *, send_body: bool = True) -> bool:
        """An empty catalog until its producer creates the file: a fresh workspace is empty,
        not a failed load."""
        from .. import items
        from ..items import views
        filename = path.removeprefix('/data/') if path.startswith('/data/') else None
        name = views.catalog_name(filename) if filename and '/' not in filename else None
        if name is not None and os.path.isfile(os.path.join(self.server.data_dir,items.FORMAT_FILE)):
            self._send_catalog(path, name, send_body)
            return True
        payload = self._EMPTY_OPTIONAL_CATALOGS.get(path)
        if payload is None or os.path.lexists(os.path.join(self.server.data_dir,path.rsplit('/',1)[-1])):
            return False
        self._send_json(200,payload,send_body=send_body)
        return True

    def _send_catalog(self, path: str, name: str, send_body: bool) -> None:
        """A catalog rendered from the item store. A send that fails is no failed render: a response
        that the served-lifetime check cuts off, or whose client left, ends in
        served_lifetimes.deadline, which closes the connection. A catalog holds no family lease
        (views.render), so a delete can land between its snapshot and its first byte. Nothing has gone
        out then, so it is read and sent again until views.SNAPSHOT_WAIT_S ends, which also bounds its
        waits for the store, and then refused 503. It is always read again once, because
        a big catalog's first read alone may outlast that deadline."""
        from .. import items, served_lifetimes
        from ..items import views
        deadline, resent = time.monotonic() + views.SNAPSHOT_WAIT_S, False
        while True:
            try:
                with served_lifetimes.resendable():
                    try:
                        body = views.render(self.server.data_dir, name, deadline=deadline)
                    except Exception as error:          # refused below, outside the resend
                        refused = error
                    else:
                        refused = None
                        if body is None and path not in self._EMPTY_OPTIONAL_CATALOGS:
                            self.send_error(404, 'File not found')
                        else:
                            body = body if body is not None else json.dumps(
                                self._EMPTY_OPTIONAL_CATALOGS[path], separators=(',', ':')).encode()
                            self._send_json_bytes(200, body, send_body=send_body)
                break
            except served_lifetimes.Unsent:
                self._headers_buffer = []               # none of it went out
                if time.monotonic() < deadline or not resent:
                    resent = True
                    continue
                refused = items.ItemError('catalog_busy', 'Kernels it listed were deleted each time it was '
                                          'about to be sent, until its deadline.')
                break
        if refused is None:
            return
        if isinstance(refused, items.ItemError) and refused.code in views.BUSY:
            # a store busy for a moment, as the serve's other busy refusals say it
            self._extra_headers = {'Retry-After': str(views.RETRY_AFTER_S)}
            try:
                self._send_json(*views.busy_refusal(name, refused), send_body=send_body)
            finally:
                self._extra_headers = None
            return
        # with its traceback in the serve's log, because the request line alone names no cause
        print(f"[serve] {name} could not be rendered for {self.path}:\n"
              + "".join(traceback.format_exception(refused)), file=sys.stderr, flush=True)
        self._send_json(500, {'ok': False, 'stage': 'catalog', 'code': 'catalog_unreadable',
                              'error': f'{name} could not be rendered: {type(refused).__name__}: {refused}'},
                        send_body=send_body)

    def _accepts_gzip(self) -> bool:
        return self._accepts("gzip")

    def _coding(self) -> "str | None":
        """The first of CODINGS the client accepts, or None for the plain bytes."""
        return next((c for c in CODINGS if self._accepts(c)), None)

    def _accepts(self, coding: str) -> bool:
        """The client asked for ``coding`` and did not forbid it (``gzip;q=0``); an explicit name
        beats ``*`` wherever either stands (RFC 7231 ranks by specificity). ``*`` stands for gzip
        alone: a client that takes anything may still not know zstd."""
        q_named = q_star = None
        for part in (self.headers.get("Accept-Encoding") or "").lower().split(","):
            bits = part.split(";")
            name = bits[0].strip()
            if name != coding and (name != "*" or coding != "gzip"):
                continue
            q = 1.0
            for p in bits[1:]:
                k, _, v = p.partition("=")
                if k.strip() == "q":
                    try:
                        q = float(v.strip())
                    except ValueError:
                        q = 0.0                # unparsable q: do not guess
            if name == coding:
                q_named = q
            else:
                q_star = q
        q = q_named if q_named is not None else q_star
        return q is not None and q > 0

    def _send_json(self, code: int, payload: dict, *, send_body: bool = True) -> None:
        t_json = time.monotonic()
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        json_ms = (time.monotonic() - t_json) * 1000
        # every POST answer passes here once: logged before it leaves, so whoever holds the
        # answer also finds its record
        calllog.note(self, code, payload)
        self._send_json_bytes(code, body, send_body=send_body, json_ms=json_ms)

    def _send_json_bytes(self, code: int, body: bytes, *,
                         send_body: bool = True, json_ms=None) -> None:
        """_send_json for an already serialized reply (the artifact slice caches bodies)."""
        json_bytes = len(body)
        gz = json_bytes >= _GZIP_MIN and self._accepts_gzip()
        t_gzip = time.monotonic()
        if gz:
            body = gzip.compress(body, 5)
        response_timing = [f"ks_gzip;dur={(time.monotonic() - t_gzip) * 1000:.3f}"]
        if json_ms is not None:
            response_timing.append(f"ks_json;dur={json_ms:.3f}")
        t_recv = getattr(self, "_t_recv", None)
        if t_recv is not None:
            response_timing.append(f"ks_handler;dur={(time.monotonic() - t_recv) * 1000:.3f}")
        self.send_response(code)
        self.send_header("Server-Timing", ", ".join(response_timing))
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (getattr(self, "_extra_headers", None) or {}).items():
            self.send_header(k, v)                  # build_watch's event and sequence
        # fetch streams see decoded bytes: the real denominator for download progress
        self.send_header("X-JSON-Bytes", str(json_bytes))
        if gz:
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if send_body:
            # A socket timeout covers a whole sendall even while a slow peer progresses;
            # bounded writes make it measure a stalled transfer instead.
            try:
                view = memoryview(body)
                for offset in range(0, len(view), 64 * 1024):
                    self.wfile.write(view[offset:offset + 64 * 1024])
            except OSError as e:
                # the body already started: a second JSON response would corrupt it
                self.close_connection = True
                self.server.log_op({"op": "http_response", "ok": False,
                                    "stage": "response", "error": str(e)})

    def _read_json_body(self, max_body: int = _MAX_BODY):
        """-> (dict, None) or (None, (code, error_payload)). ``max_body`` is the byte cap."""
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip()
        if ctype != "application/json":
            return None, (415, {"ok": False, "stage": "request",
                                "code": "unsupported_media_type",
                                "error": "Content-Type must be application/json"})
        if self.headers.get("Transfer-Encoding") is not None:
            return None, (400, {"ok": False, "stage": "request", "code": "bad_request",
                                "error": "Transfer-Encoding is not supported; "
                                         "send one Content-Length"})
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            return None, (400, {"ok": False, "stage": "request", "code": "bad_request",
                                "error": "request must have exactly one Content-Length header"})
        try:
            length = int(lengths[0])
        except ValueError:
            length = -1
        if length <= 0:
            return None, (400, {"ok": False, "stage": "request", "code": "bad_request",
                                "error": "missing request body"})
        if length > max_body:
            return None, (413, {"ok": False, "stage": "request", "code": "too_large",
                                "error": f"body exceeds {max_body} bytes"})
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as e:
            return None, (400, {"ok": False, "stage": "request", "code": "bad_request",
                                "error": f"invalid JSON body: {e}"})
        if not isinstance(body, dict):
            return None, (400, {"ok": False, "stage": "request", "code": "bad_request",
                                "error": "JSON body must be an object"})
        return body, None

    def _run_locked(self, op_name: str, body: dict) -> None:
        """The HTTP binding of the op table.  A browser gets a boundary timeout or breaker
        hold in words it can act on (serve/boundary_words.py); a script keeps rsi_core's
        operator words, as /mcp does."""
        code, payload = self.server.dispatch(op_name, body, DispatchRequest.from_handler(self))
        # a busy refusal (429), or a release's drain or announced restart that dispatch's own check refused (503
        # serve_draining, release_soon)
        retry = (payload.get("retry_after_s") if code == 429 or payload.get("code") in ("serve_draining", "release_soon")
                 else None)
        if _is_browser(self.headers):
            from .boundary_words import for_web
            from .gpu_queue_ops import viewer_client
            payload = for_web(payload, can_cancel=payload.get("ok") is False
                              and viewer_client(self) is not None)
        if isinstance(retry, int):
            self._extra_headers = {"Retry-After": str(retry)}
            try:
                self._send_json(code, payload)
            finally:
                self._extra_headers = None
            return
        self._send_json(code, payload)

    def _request_actor(self) -> str:
        """The request's principal (principal.resolve_actor). A public serve's gateway runs on the
        same host, so there a loopback caller is ``human:public``, never the local human. A person's
        serve takes the one its front names (:meth:`_door_actor`). A program of another Unix account
        on this computer is never the local human (:meth:`_loopback_rule_refused`)."""
        if getattr(self.server, "person", None) is not None:
            return self._door_actor()
        actor = resolve_actor(self.headers, "" if self._loopback_rule_refused() else self.client_address[0])
        if actor == "human:local" and getattr(self.server, "public", False):
            return "human:public"
        return actor

    def _door_actor(self) -> str:
        """The principal the front door signed, without the loopback rule: in a person's serve, the
        one its front names under the serve's boot key (people.person_actor), because that serve
        holds neither the door's key nor the agents' tokens."""
        if getattr(self.server, "person", None) is not None:
            from .people import person_actor
            return person_actor(self.headers, self.server.person.boot_key)
        return resolve_actor(self.headers, "")

    def _resolve_principal(self, path: str) -> None:
        """The request's principal, the genuine-loopback fact require_local_python checks
        independently of the actor string, and its GPU queue line."""
        self._actor = self._request_actor()
        # a public serve's gateway runs on the same host, so its loopback is never the operator's; nor is a program
        # of another Unix account where the loopback rule would name it, so require_local_python keys on the same fact
        # as the actor (where the rule names nobody, every reader also needs an actor this caller cannot be)
        self._from_loopback = (self.client_address[0] in _LOOPBACK_IPS
                               and not getattr(self.server, "public", False)
                               and not self._loopback_rule_refused())
        self._gpu_priority = gpu_priority_for_request(self._actor, self.headers, path)
        self._via_mcp = path == "/mcp"
        # a signed person takes the capacity slots kept for people (KSCOPE_PERSON_OPS)
        # (in a person's own serve, _request_actor took the actor its front named under the boot key)
        self._signed_person = takes_person_slots(
            self._actor, self.headers, self._gpu_priority, self._via_mcp,
            front_named=getattr(self.server, "person", None) is not None)
        self._person_slots = getattr(self.server, "person_ops", 0) > 0 and self._signed_person
        # share_create's limits and its creator record read the client from the transport
        from .share_ops import note_client
        note_client(self._peer(), self.client_address[0], self.headers.get("User-Agent") or "")

    def _send_internal_error(self, op: str, e: Exception) -> None:
        self.server.log_op({"op": op, "name": "", "ok": False,
                            "stage": "internal", "trace": traceback.format_exc(limit=8)[-4000:]})
        self._send_json(500, {"ok": False, "stage": "internal",
                              "error": f"{type(e).__name__}: {e}"})

    @http_files
    def do_GET(self):  # noqa: N802 (http.server API)
        self._t_recv = time.monotonic()
        self._forget_validators()
        path = self.path.split("?", 1)[0]
        if path == csp.REPORT_FRAME_PATH:     # the same fixed page in every mode; it carries the report policy
            self._send_frame(csp.REPORT_FRAME_HTML)
            return
        if path == csp.H5WEB_FRAME_PATH:      # likewise, under the H5Web frame's policy
            self._send_frame(csp.H5WEB_FRAME_HTML)
            return
        if path == "/mcp":
            from . import mcp_binding
            mcp_binding.handle_other(self)
            return
        if getattr(self.server, "public", False):
            if path in page_surface.PUBLIC_FORBIDDEN_GETS:
                self._send_json(403, page_surface.public_post_refusal())
                return
            if (page := page_surface.get_refusal(
                    path, self.path.split("?", 1)[1] if "?" in self.path else "")) is not None:
                self._send_json(*page)                 # a read that runs an op: the page's keys only
                return
        if self._kbox_link_get():
            return
        route = self._GET_ROUTES.get(path)
        if route is None:
            route = next((r for prefix, r in self._GET_PREFIX_ROUTES.items()
                          if path.startswith(prefix)), None)
        if route is not None:
            getattr(self, route)()
            return
        if path in self._GET_JSON_ROUTES:
            self._get_json(path)
            return
        if path.startswith("/api/"):
            self._send_json(404, _unknown_endpoint(path))
            return
        if not self._serve_files(send_body=True):
            super().do_GET()                   # static webui/ (+ /data remap)

    def _refused(self) -> tuple:
        """The stores no file this response opens may lie in, judged on each opened file's own
        /proc link (share_store.open_served), so no link and no lookup that decodes the path a
        second time leads a static response into one: every store (server.py:
        LiveServer.private_roots), as one can sit below the webui root. A /data request may open
        its data root, which _data_escapes confines it to."""
        return () if self._is_data_path(self._decoded_path(self.path)) else self.server.private_roots

    def _serve_files(self, send_body: bool) -> bool:
        """The non-API GET/HEAD answers ahead of the stdlib's static files; False: none."""
        from ..share_store import inside_share_dir
        if inside_share_dir(self.translate_path(self.path)):
            # a symlink anywhere in a served tree must never reach a share link or its record
            self.send_error(404, "File not found")
            return True
        data_path = self._decoded_path(self.path)
        if self._is_data_path(data_path) and (
                self._data_escapes() or page_surface.never_served_data(data_path[len("/data"):])
                or (getattr(self.server, "public", False)
                    and page_surface.public_private_data(data_path[len("/data"):]))):
            self.send_error(404, "File not found")   # same answer as absent
            return True
        if getattr(self, "_render_failed", None):
            code, why = self._render_failed
            self._send_json(500 if code == "numscope_render_failed" else 503,
                            {"ok": False, "stage": "numscope" if code == "numscope_render_failed" else "items",
                             "code": code, "error": why},
                            send_body=send_body)
            return True
        return (self._send_empty_optional_catalog(data_path, send_body=send_body)
                or self._maybe_serve_data_json(data_path, send_body)
                or self._maybe_serve_data_cubin(data_path, send_body)
                # a shell's HEAD describes its GET (length, gzip), with the stamps it carries
                or self._maybe_serve_shell(self.path)
                or self._maybe_serve_pack(send_body)
                or self._maybe_serve_static_coded(send_body)
                or self._maybe_serve_media_range(send_body))

    # the POST paths that are not op-table ops: /mcp, the cancel, and these, which read a JSON body
    _POST_ROUTES = ("/mcp", "/api/cancel")
    _POST_BODY_ROUTES = ("/api/watch", "/api/draft_save", "/api/draft_drop", "/api/settings", "/api/page_settings",
                         "/api/first_open", "/api/gpu_warm_stop", "/api/guest_status")

    def _send_draining(self) -> None:
        """The 503 serve_draining of a release's drain (serve/drain.py), with its Retry-After."""
        self._extra_headers = {"Retry-After": str(_drain.RETRY_AFTER_S)}
        try:
            self._send_json(503, _drain.refusal())
        finally:
            self._extra_headers = None

    def do_POST(self):  # noqa: N802
        self._t_recv = time.monotonic()
        # the call log (serve/calllog.py): what /mcp says about this call; logged once
        self._call, self._noted = None, False
        # popped so the map does not grow; the request wall starts at the first byte
        try:
            self.server.accept_stamp(self.connection)
        except Exception:
            pass
        # Ops are seconds to minutes long, so POST keep-alive buys nothing, and closing
        # stops an unread body being parsed as a second request.
        self.close_connection = True
        path = self.path.split("?", 1)[0]
        self._resolve_principal(path)
        if path == _own_gpu.ANSWER_PATH:
            self._gpu_answer()
            return
        public = getattr(self.server, "public", False)
        # a person's own serve takes their own settings (handler_api.PERSONAL_KEYS, such as Compile
        # only or the scheduling preset), and _settings_update refuses every other key for a person
        own = path == "/api/settings" and getattr(self.server, "personal_client", lambda: False)()
        # the owner may still post what bills the owner (page_surface.PUBLIC_OWNER_POSTS), and the
        # route itself narrows what they may change
        owner = (path in page_surface.PUBLIC_OWNER_POSTS
                 and resolve_role(getattr(self, "_actor", None)) == "admin")
        if public and path in page_surface.PUBLIC_FORBIDDEN_POSTS and not own and not owner:
            self._send_json(403, page_surface.public_post_refusal())
            return
        if (path.startswith("/api/") and path[len("/api/"):] in _OPS
                and _drain.refuses_now(self.server.workdir, path[len("/api/"):],
                                       person=_drain.is_person(getattr(self, "_actor", None)))):
            # a release's drain (serve/drain.py): no new op starts, plain or stamped; reads answer
            self._send_draining()
            return
        if self.headers.get(_own_gpu.JOB_HEADER) is not None:
            # A GPU op of a tab on the person's own GPU: refused before any stream, or streamed
            self._gpu_stamped(path)
            return
        # a SASS editor prefetch is answered the same but warms no artifact lane
        self._prefetch = (path != "/mcp" and str(
            self.headers.get(PREFETCH_HEADER) or "").strip() == "1")
        if self._prefetch and box_level.holds_optional(box_level.current()):
            # a busy box starts no work ahead of need: the editor asks for its dump itself when it opens
            self._send_json(503, box_level.optional_refusal("The SASS editor's prefetch"))
            return
        if path == "/mcp":
            from . import mcp_binding
            mcp_binding.handle_post(self)
            return
        if path == "/api/cancel":
            # in this process: a cancel must never queue behind the op it interrupts
            self._op_cancel()
            return
        if path in self._POST_BODY_ROUTES:
            body, err = self._read_json_body()
            if err is not None:
                self._send_json(*err)
                return
            # a release's drain counts these routes as dispatch counts an op, so the restart waits for their
            # short writes, and refuses only an agent's past the grace
            counter = self.server.__dict__.get("_dispatching")
            person = _drain.is_person(getattr(self, "_actor", None))
            with counter.held(person) if counter is not None else contextlib.nullcontext():
                if counter is not None and _drain.refuses_now(self.server.workdir, path, body, person):
                    self._send_draining()
                elif path == "/api/watch":
                    self._post_watch(body)
                elif path == "/api/settings":
                    self._post_settings(body)
                elif path == "/api/gpu_warm_stop":
                    self._post_gpu_warm_stop(body)
                elif path == "/api/first_open":
                    self._post_first_open(body)
                elif path == "/api/guest_status":
                    # the arches whose scheduler a visitor's build waits for now, which the guest serve's front
                    # asks for the page (serve/guests.py GuestServe.loading); it reads only the lanes
                    from .guest_build import loading
                    self._send_json(200, {"ok": True, "loading": loading(self.server)})
                elif path == "/api/page_settings":
                    from . import page_settings
                    self._send_json(*page_settings.report(body, public=bool(getattr(self.server, "public", False))))
                else:
                    self._post_draft(path, body)
            return
        # the /api/<op> route set is the op table, the same dict the MCP catalog reads
        op_name = path[len("/api/"):] if path.startswith("/api/") else None
        if op_name is not None and op_name not in _OPS:
            op_name = None
        if op_name is None:
            self._send_json(404, _unknown_endpoint(path))
            return
        body, err = self._read_op_body(op_name)
        if err is not None:
            self._send_json(*err)
            return
        console = op_name in page_surface.OWNER_CONSOLE_OPS and page_surface.owner_console(
            getattr(self, "_actor", None))
        if public and not console and (page := page_surface.public_refusal(op_name, body)) is not None:
            self._send_json(*page)                 # the page's own ops, keys and paths only
            return
        try:
            self._run_locked(op_name, body)
        except Exception as e:                 # JSON, never HTML
            try:
                self._send_internal_error(op_name, e)
            except Exception:
                pass

    def _gpu_session(self) -> Optional[str]:
        """The session a stamped op's calls and their answers belong to: the person the request's
        principal names, the one a person's backend serves (people.py checked it at the door) or an
        admin of any other serve (own_gpu.relays)."""
        from .principal import person_of
        person = person_of(getattr(self, "_actor", None) or "")
        return person if isinstance(person, str) and person else None

    def _gpu_answer(self) -> None:
        """``POST /api/gpu_relay/answer``: one part of the tab's answer to a call (own_gpu.PageCalls).
        The call id and the session are checked from the headers before any body byte is read, and
        the connection closes, so a body left unread is never parsed as another request."""
        if not _own_gpu.relays(self.server, self._door_actor()):
            self._send_json(*_own_gpu.refusal(400, "page_gpu_unsupported",
                                              "This server does not run GPU work on your own Modal GPU."))
            return
        self._send_json(*_own_gpu.calls_of(self.server).answer(self._gpu_session(), self.headers,
                                                               self.rfile.read))

    def _read_op_body(self, op_name):
        """An op's JSON body, read as _read_json_body reads it -> (the body, None), or (None or the body, the refusal
        to send), which is also the refusal of a request that the personal front charged by other values than its body
        sets (mcp_binding.charged_arguments_refusal)."""
        body, err = self._read_json_body()
        if err is None:
            from .mcp_binding import charged_arguments_refusal
            err = charged_arguments_refusal(self, op_name, body)
        return body, err

    def _gpu_stamped(self, path: str) -> None:
        """A stamped op (own_gpu.py): its refusals come as plain JSON with a real status, before any
        stream; otherwise it runs on the person's own GPU and streams NDJSON (:meth:`_gpu_stream`)."""
        op_name = path[len("/api/"):] if path.startswith("/api/") else None
        rid, bad = _own_gpu.stamp_refusal(self.server, op_name if op_name in _OPS else None,
                                          self.headers, self._door_actor())
        if bad is not None:
            self._send_json(*bad)
            return
        body, err = self._read_op_body(op_name)
        if err is not None:
            self._send_json(*err)
            return
        if (self.server.__dict__.get("_dispatching") is not None
                and _drain.refuses_now(self.server.workdir, op_name, body,
                                       _drain.is_person(getattr(self, "_actor", None)))):
            # the door let a read form through for dispatch to judge; a stamped op is judged here, before
            # its stream begins, so the page meets a plain refusal it retries (serve/drain.py)
            self._send_draining()
            return
        if getattr(self.server, "public", False):
            # a page-only serve answers only its page's own ops and keys, stamped or not
            bad = page_surface.public_refusal(op_name, body)
            if bad is not None:
                self._send_json(*bad)
                return
        bad = _own_gpu.arch_refusal(_own_gpu.pinned(self.server), body.get("gpu_type"))
        if bad is not None:
            self._send_json(*bad)
            return
        session = self._gpu_session()
        if session is None:
            self._send_json(*_own_gpu.refusal(400, "bad_session_key", "This request has no session.",
                                              "Sign in again in this tab."))
            return
        from .dispatch import proof_unadmitted
        unadmitted = proof_unadmitted(self.server, op_name, body, DispatchRequest.from_handler(self))
        if unadmitted is not None:
            # the 409 its collect of a manual build's proof would answer inside the stream, said before it, with the
            # kernel named to the personal front, which sends it once more as that build (people.py:_admit_as_build)
            self.build_unadmitted = unadmitted[1]["name"]
            self._send_json(*unadmitted)
            return
        self._gpu_stream(op_name, body, rid, session)

    def _gpu_stream(self, op_name: str, body: dict, rid: str, session: str) -> None:
        """Run a stamped op and stream its reply as NDJSON: ``{"running": true}``, its ``kbox_call``
        lines, ``{}`` every 15 s while nothing else is written, then its result and ``{"end": true}``.
        For a client that accepts gzip the stream is gzip, flushed at every line, so each line
        reaches the page when it is written."""
        import zlib
        gz = zlib.compressobj(5, zlib.DEFLATED, 31) if self._accepts_gzip() else None
        started = {"on": False}

        def emit(obj):
            if not started["on"]:
                self.send_response(200)
                self.send_header("Content-Type", _own_gpu.NDJSON)
                if gz is not None:
                    self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                started["on"] = True
            line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
            self.wfile.write(line if gz is None else gz.compress(line) + gz.flush(zlib.Z_SYNC_FLUSH))
            self.wfile.flush()

        job = _own_gpu.calls_of(self.server).job(session, rid, emit, peer_gone=self._client_gone)
        stop = threading.Event()

        def beat():
            while not stop.wait(1.0):
                try:
                    if not job.heartbeat():
                        return
                except OSError:
                    return                          # the page went away; its calls notice
        try:
            job.emit({"running": True})
            threading.Thread(target=beat, name="own-gpu-heartbeat", daemon=True).start()
            try:
                code, payload = self.server.dispatch(
                    op_name, body, replace(DispatchRequest.from_handler(self), gpu_job=job))
            except Exception as e:                  # noqa: BLE001 - the op's own 500, as JSON
                self.server.log_op({"op": op_name, "name": "", "ok": False, "stage": "internal",
                                    "trace": traceback.format_exc(limit=8)[-4000:]})
                code, payload = 500, {"ok": False, "stage": "internal",
                                      "error": f"{type(e).__name__}: {e}"}
            if _is_browser(self.headers):
                from .boundary_words import for_web
                # on the person's own GPU the shared queue's Cancel reaches none of their runs
                payload = for_web(payload, can_cancel=False)
            if isinstance(payload, dict):
                # A run on the person's own GPU stages its rest on their KernelBox, which this serve's open
                # cannot reach (fetch_blob is not relayed), so the page promises no fetch on open.
                payload = dict(payload, own_gpu=True)
            calllog.note(self, code, payload)
            job.emit({"result": payload, "code": code, "end_line": True})
            job.emit({"end": True})
            if gz is not None:
                self.wfile.write(gz.flush())        # the gzip trailer; every line went out before it
                self.wfile.flush()
        except (BrokenPipeError, OSError):
            job.close()                             # the client went away mid-stream
        finally:
            stop.set()
            self.close_connection = True

    def _method_not_allowed(self, *, head: bool = False, allow: Optional[str] = None) -> None:
        # the body, if any, is never read, so the connection closes rather than parse it as the
        # next request
        self.close_connection = True
        allow = allow or self._allow_for(self.path)
        where = "API endpoints" if self.path.split("?", 1)[0].startswith("/api/") else "this path"
        self._refuse_request(405, {"ok": False, "stage": "request", "code": "method_not_allowed",
                                   "error": f"method {self.command} is not allowed for {where}"},
                             allow=allow, send_body=not head)

    def do_PUT(self):  # noqa: N802
        # no path takes PUT: the same structured, CORS-free 405 as the other spare verbs
        self._t_recv = time.monotonic()
        self.close_connection = True
        self._method_not_allowed()

    def _send_frame(self, body: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _peer(self):
        try:
            peer = self.client_address[0]
        except Exception:
            peer = "?"
        # Trust X-Forwarded-For only when the operator enabled it (KSCOPE_TRUST_XFF=1) AND the direct
        # socket peer is loopback — i.e. the request came through the LOCAL reverse proxy on this
        # host. A public direct caller's XFF is forgeable, so it is ignored and the socket peer is
        # the address; this is what stops rotating around the per-address rate limits.
        trust = (os.environ.get("KSCOPE_TRUST_XFF") or "").strip()
        if peer in ("127.0.0.1", "::1", "::ffff:127.0.0.1") and trust == "1":
            xff = self.headers.get("X-Forwarded-For")
            if xff:
                return xff.split(",")[-1].strip()  # the last hop the trusted local proxy appended
        return peer

    @http_files
    def do_HEAD(self):  # noqa: N802
        self._forget_validators()
        path = self.path.split("?", 1)[0]
        if path.startswith("/api/"):
            self._method_not_allowed(head=True)
        elif not self._serve_files(send_body=False):
            super().do_HEAD()

    def do_OPTIONS(self):  # noqa: N802
        # no path takes OPTIONS, PATCH or DELETE: the serve's JSON 405 on every path
        self._method_not_allowed()

    do_PATCH = do_OPTIONS
    do_DELETE = do_OPTIONS

    def _sass_atlas_get(self) -> None:
        from . import sass_atlas_ops
        sass_atlas_ops.sass_atlas_get(self)

    def _isa_skim_get(self) -> None:
        from . import sass_atlas_ops
        sass_atlas_ops.isa_skim_get(self)

    def log_message(self, fmt, *args):
        if (getattr(self.server, "person", None) is not None or getattr(self.server, "people", None) is not None):
            return  # a raw query can contain private source or names; its structured log is owned
        if _may_name_bundle(getattr(self, "path", ""), getattr(self, "requestline", ""), fmt, args):
            return                             # a bundle path holds the server's path secret
        if not self.path.startswith("/api/") and ("200" in str(args) or "206" in str(args)):
            return                             # skip successful static hits (206: a video player's seeks)
        if (os.environ.get("KSCOPE_ACCESS_LOG") == "errors" and fmt == '"%s" %s %s' and len(args) > 1
                and str(args[1])[:1] in "123"):
            return                             # a launcher's terminal keeps only the failed requests
        super().log_message(fmt, *args)
