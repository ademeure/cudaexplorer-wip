"""The launch key of a local IDE or ISA viewer on a computer where the IDE cannot tell which account a program that
calls it on loopback runs as, such as a Mac.

On Linux the IDE's serve reads which account owns a loopback caller's socket and refuses the programs of other
accounts (KernelScope's serve/principal.py, loopback_peer_is_ours). macOS has no such lookup, so there any program
on the computer, another login's or an SSH user's included, could reach 127.0.0.1 and be taken for the owner. So the
launcher (scripts/serve.py, and local.py --viewer) makes a secret at each start, writes it to a private file, and
names that file in KSCOPE_LAUNCH_KEY_FILE for the servers it starts. They then answer a request only when it carries
the key:

- a browser sends it as a cookie (HttpOnly, SameSite=Strict), which a server sets when the person opens the address
  the launcher printed or opened, the one that ends in ?launch_key=<key> (landing_page);
- the CLI and the MCP adapter that cx.py configures send it in the X-KScope-Launch-Key header, from the client record
  the launcher writes.

`local.py --ssh` relays the ports of a Linux server's IDE and viewer to this computer's loopback
(scripts/dedicated.py's forward), and runs each connection as the owner on the server, whichever local account
opened it, on every platform, so its relay always makes a key of its own and lets a connection on only when the first
request on it carries the key, or is one of the viewer's keyless GETs (admit).

Cookies on 127.0.0.1 are shared by every port, so the cookie's name carries a digest of the key: the IDE and the
viewer of one start share one cookie, and a viewer started alone keeps its own. Stdlib only, as rsi_core.secrets is,
so local.py can use it before any package is installed.
"""
from __future__ import annotations

import functools
import hashlib
import hmac
import html
import http.client
import io
import json
import os
import re
from pathlib import Path
import secrets
import select
import socket
import time
from typing import Optional
from urllib.parse import parse_qsl, urlencode, urlsplit

from .secrets import write_secret_file

ENV = "KSCOPE_LAUNCH_KEY_FILE"
HEADER = "X-KScope-Launch-Key"
QUERY = "launch_key"


def wanted() -> bool:
    """Whether a launcher on this computer should make a key: everywhere the IDE's serve cannot read which account
    owns a socket, which it can only on Linux and Android (KernelScope's serve/principal.py, reads_socket_owners)."""
    import sys
    return not (sys.platform.startswith("linux") or sys.platform == "android")


def make(path: Path) -> str:
    """A new key, written to ``path`` (mode 600, replacing an older key) for the servers to read."""
    key = secrets.token_urlsafe(32)
    Path(path).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_secret_file(path, key + "\n")
    return key


@functools.lru_cache(maxsize=4)
def _read(path: str) -> str:
    try:
        with open(path, "rb") as f:
            key = f.read(4096).decode().strip()
    except (OSError, UnicodeDecodeError):
        key = ""
    # a file that cannot be read gives a key nobody knows, so the server refuses every request rather than none
    return key or secrets.token_urlsafe(32)


def configured() -> Optional[str]:
    """The key this server requires, from the file KSCOPE_LAUNCH_KEY_FILE names, or None when it names none."""
    path = os.environ.get(ENV, "").strip()
    return _read(path) if path else None


def cookie_name(key: str) -> str:
    return "cx_launch_" + hashlib.sha256(key.encode()).hexdigest()[:16]


def _same(given: str, key: str) -> bool:
    return hmac.compare_digest(given.strip().encode("utf-8", "replace"), key.encode())


def carried(headers, key: str) -> bool:
    """Whether a request's headers carry ``key``, in HEADER or in the cookie of cookie_name."""
    if any(_same(value, key) for value in headers.get_all(HEADER) or []):
        return True
    name = cookie_name(key)
    for line in headers.get_all("Cookie") or []:
        for part in line.split(";"):
            got, sep, value = part.strip().partition("=")
            if sep and got == name and _same(value, key):
                return True
    return False


def from_query(path: str, key: str) -> Optional[str]:
    """Where to send the browser on to when the query of a request's ``path`` carries ``key`` (QUERY): the same path
    and query without it. None when it does not carry the key."""
    parts = urlsplit(path or "/")
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    if not any(name == QUERY and _same(value, key) for name, value in pairs):
        return None
    rest = urlencode([(name, value) for name, value in pairs if name != QUERY])
    onward = (parts.path or "/") + (f"?{rest}" if rest else "")
    # only a path of this server: "//host/" would be another site
    return onward if onward.startswith("/") and not onward.startswith("//") else "/"


def cookie_header(key: str) -> str:
    """The Set-Cookie value that keeps ``key`` in the browser until it closes."""
    return f"{cookie_name(key)}={key}; Path=/; HttpOnly; SameSite=Strict"


def landing_page(onward: str) -> bytes:
    """The page that answers the address with the key: it sets the cookie (cookie_header, sent beside it) and moves on
    to ``onward``. It moves on by itself rather than by a redirect, because a browser sends a SameSite=Strict cookie
    on a navigation this site starts, and not on a redirect of one that a file or another site started."""
    target = html.escape(onward, quote=True)
    return (f'<!DOCTYPE html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={target}">'
            f'<title>CUDA Explorer</title><p><a href="{target}">Continue</a></p>\n').encode()


def keyed_url(url: str, key: str) -> str:
    """``url`` with the key in its query, for the person to open."""
    return url + ("&" if "?" in url else "?") + urlencode({QUERY: key})


def opener_page(path: Path, url: str) -> Path:
    """A private page at ``path`` that moves the browser on to ``url``, so that a launcher hands the browser a file's
    name rather than the key itself, which another account could read in the opener's command line."""
    target = html.escape(url, quote=True)
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(f'<!DOCTYPE html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url={target}">'
                f'<title>CUDA Explorer</title><p><a href="{target}">Open CUDA Explorer</a></p>\n')
    return path


def refusal(server: str) -> dict:
    """The 401 reply of a request without the key, from ``server`` ("IDE" or "ISA viewer")."""
    return {"ok": False, "stage": "request", "code": "launch_key_needed",
            "error": f"this {server} answers only requests that carry the key its launcher made for this start, "
                     "because on this computer it cannot tell which account a program that calls it runs as",
            "hint": "open the address the launcher printed, the one that ends in ?launch_key=, in your browser; "
                    "the CLI and the MCP settings of uv run cx.py --config \"$CX_CONFIG\" send the key themselves "
                    f"(another program sends it in the {HEADER} header, from the file {ENV} names)"}


#: the most a relay reads of a request's head before it gives up on it (admit)
HEAD_MAX = 64 << 10


def _peek_head(sock: socket.socket, wait_s: float) -> Optional[bytes]:
    """The head of the first request on ``sock``, through its blank line, read with MSG_PEEK so that it stays in the
    socket for whoever reads next; None when it is not whole within ``wait_s`` or HEAD_MAX, or the peer closed."""
    deadline, head = time.monotonic() + wait_s, b""
    while True:
        end = head.find(b"\r\n\r\n")
        if end >= 0:
            return head[:end + 4]
        left = deadline - time.monotonic()
        if len(head) >= HEAD_MAX or left <= 0 or not select.select([sock], [], [], left)[0]:
            return None
        got = sock.recv(HEAD_MAX, socket.MSG_PEEK)
        if not got:
            return None
        if len(got) == len(head):
            time.sleep(0.01)            # the bytes so far are still unread, so the socket stays readable
        head = got


#: the GETs an ISA viewer answers without the key (sass-isa/viewer/server/http.py): the IDE's page reads them from its
#: own port, where a browser sends no cookie, and they answer from the public instruction tables alone
VIEWER_KEYLESS_GETS = frozenset({"/api/archs", "/api/atlas_index", "/api/atlas_resolve"})

_BARE_LF = re.compile(rb"(?<!\r)\n")

#: admit's verdicts: the connection goes on whole, or only the one keyless request goes on (its head, rewritten)
WHOLE, ONE = "whole", "one"


def _one_request(head: bytes) -> bytes:
    """``head`` with its Connection and Keep-Alive headers replaced by ``Connection: close``, so the server answers
    this one request and ends the connection."""
    lines = head[:-4].split(b"\r\n")
    kept = [ln for ln in lines[1:] if ln.split(b":", 1)[0].strip().lower() not in (b"connection", b"keep-alive")]
    return b"\r\n".join([lines[0], *kept, b"Connection: close"]) + b"\r\n\r\n"


def admit(sock: socket.socket, key: str, server: str, keyless=frozenset(),
          wait_s: float = 10.0) -> "tuple[Optional[str], Optional[bytes]]":
    """For a relay that copies a connection on without reading it as HTTP: what becomes of the first request on
    ``sock``, as ``(verdict, head)``.

    - ``(WHOLE, None)``: it carries ``key`` (carried), and the connection goes on whole. Nothing is read, only
      peeked, so the server gets every byte, and every later request on it comes from the same client.
    - ``(ONE, head)``: a GET with no body of a path in ``keyless`` (VIEWER_KEYLESS_GETS on a viewer's port), which
      the server answers without the key. Its head is read off the socket and comes back as the one request to send,
      ending in ``Connection: close``; nothing after it is ever sent on, so a keyless request opens no way to others.
    - ``(None, None)``: answered here, and the caller closes the connection. A GET whose query carries the key gets
      the landing page and the cookie (a HEAD the same headers), as a server's landing_page does, whether or not it
      carries the cookie too, so the key never goes on in a request line a server may log; a head with a bare LF,
      which a lenient server may read as two requests, and any other request get the refusal of ``server``. Only
      the first request of a connection is read: a later one on an admitted connection (keep-alive) goes on as it
      is, its query included."""
    try:
        head = _peek_head(sock, wait_s)
        if head is None:
            return None, None
        line, _, rest = head.partition(b"\r\n")
        parts = line.decode("latin-1").split()
        headers = http.client.parse_headers(io.BytesIO(rest))
        # a bare LF ends a head for a lenient server, so this "head" may hold a second request: none goes on
        method, target = (parts[0], parts[1]) if len(parts) == 3 and not _BARE_LF.search(head) else ("", "")
        onward = from_query(target, key) if method in ("GET", "HEAD") else None
        if onward is None and target and carried(headers, key):
            return WHOLE, None
        if onward is None and method == "GET" and target.split("?", 1)[0].split("#", 1)[0] in keyless \
                and not headers.get("Transfer-Encoding") and headers.get("Content-Length", "0").strip() == "0":
            sock.recv(len(head))
            return ONE, _one_request(head)
        if onward is not None:
            status, body = "200 OK", landing_page(onward)
            extra = f"Content-Type: text/html; charset=utf-8\r\nSet-Cookie: {cookie_header(key)}\r\n"
        else:
            status, body = "401 Unauthorized", json.dumps(refusal(server)).encode()
            extra = "Content-Type: application/json\r\n"
        sock.recv(len(head))            # the head is read, so closing does not reset what is sent below
        # a HEAD gets the GET's headers, its length included, and no body
        sock.sendall(f"HTTP/1.1 {status}\r\n{extra}Cache-Control: no-store\r\nContent-Length: {len(body)}\r\n"
                     "Connection: close\r\n\r\n".encode() + (b"" if method == "HEAD" else body))
        sock.shutdown(socket.SHUT_WR)
    except (OSError, ValueError, http.client.HTTPException):
        pass
    return None, None
