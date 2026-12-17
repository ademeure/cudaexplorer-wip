"""Regression tests for the public gateway without real secrets or TLS.

The production entry point adds TLS around the same ``GatewayServer`` and
``Handler``.  These tests keep sockets local and exercise routing, auth,
request framing, response rewriting, and header isolation.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import hmac
import http.client
import importlib.util
import itertools
import json
import os
import re
import select
import shutil
import signal
import socket
import ssl
import subprocess
import threading
import time
import zlib
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pytest
from rsi_core import testserve


HERE = Path(__file__).resolve().parents[2] / "studio/gateway"
# proxy.py reads its caps from the environment once, at import (its connection slots and account bounds among them),
# so drop every GW_ setting this process inherited first, as test_kg_edge_parity.py does for each kg-edge it starts:
# both gateways then run with the defaults, GW_MAX_CONNECTIONS=64 among them
for _name in [name for name in os.environ if name.startswith("GW_")]:
    del os.environ[_name]
SPEC = importlib.util.spec_from_file_location("gateway_proxy", HERE / "proxy.py")
proxy = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(proxy)


# Every X-Gw-<name>-Ms header the gateway sets (proxy._OWN_RESPONSE_HEADERS).
_GW_TIMINGS = ("Connect", "Upstream", "Headers", "Body", "Prepare", "Gzip")
# The gateway's mark on the ETag of a page it rewrites.
MARK = proxy._PAGE_ETAG_MARK
# A viewer page as a door serves it: the door's shim for its /viewer mount, then the page.
_DOOR_PAGE = (b'<!doctype html><html><head><script>(function(){var B="/viewer";})();</script>'
              b"<title>atlas</title></head><body>" + b"<p>row</p>" * 400 + b"</body></html>")
_DOOR_GZ = gzip.compress(_DOOR_PAGE, mtime=0)
_SMALL_PAGE = b"<html><head></head>x</html>"
# name -> (the page's Content-Security-Policy, whether the gateway gives it the shim)
_CSP_CASES = {
    # the door's login page (studio/cloud/frontdoor.py:login_page), which posts to the root-relative /_kg/login
    #; its policy as the door sends it
    "door-login": ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                   "connect-src 'self'; form-action 'self'; frame-ancestors 'none'", True),
    "default-inline": ("default-src 'self' 'unsafe-inline'", True),
    "no-script-directive": ("frame-ancestors 'none'", True),
    "self-only": ("script-src 'self'", False),
    "default-self": ("default-src 'self'; style-src 'unsafe-inline'", False),
    "nonce-beside-inline": ("script-src 'unsafe-inline' 'nonce-r4nd0m'", False),
    "hash-beside-inline": ("script-src 'self' 'unsafe-inline' 'sha256-abc='", False),
    "strict-dynamic": ("script-src 'unsafe-inline' 'strict-dynamic'", False),
    "elem-overrides": ("script-src 'unsafe-inline'; script-src-elem 'self'", False),
    "second-policy-forbids": ("script-src 'unsafe-inline', script-src 'self'", False),
    "upper-case": ("SCRIPT-SRC 'SELF'", False),
    "upper-case-inline": ("Default-Src 'UNSAFE-INLINE'", True),
    # a malformed nonce or hash, or a keyword with junk after it, does not override 'unsafe-inline'
    "empty-nonce": ("script-src 'unsafe-inline' 'nonce-'", True),
    "empty-hash": ("script-src 'unsafe-inline' 'sha256-'", True),
    "strict-dynamic-junk": ("script-src 'unsafe-inline' 'strict-dynamic'junk", True),
    "nonce-overpadded": ("script-src 'unsafe-inline' 'nonce-YWJj==='", True),
    "nonce-padded": ("script-src 'unsafe-inline' 'nonce-YWI='", False),
}
_REWRITE_CASES = {
    "small-gzip": (200, gzip.compress(_SMALL_PAGE, mtime=0),
                   {"Content_Type": "text/html", "Content_Encoding": "gzip"}),
    "partial-gzip": (206, _DOOR_GZ, {"Content_Type": "text/html", "Content_Encoding": "gzip",
                                     "Content_Range": f"bytes 0-{len(_DOOR_GZ) - 1}/{len(_DOOR_GZ)}"}),
    "no-transform-gzip": (200, _DOOR_GZ, {"Content_Type": "text/html", "Content_Encoding": "gzip",
                                          "Cache_Control": "max-age=0, no-transform"}),
    "no-transform-page": (200, _DOOR_PAGE, {"Content_Type": "text/html", "Cache_Control": "No-Transform"}),
    "digest-gzip": (200, _DOOR_GZ, {"Content_Type": "text/html", "Content_Encoding": "gzip", "Accept_Ranges": "bytes",
                                    "Content_Digest": "sha-256=:backend:", "Repr_Digest": "sha-256=:backend:"}),
    "digest-plain": (200, b"plain text, kept as sent", {"Content_Type": "text/plain", "Accept_Ranges": "bytes",
                                                        "Content_Digest": "sha-256=:backend:"}),
    "other-vary": (200, b".rule{color:#123456}" * 4096, {"Content_Type": "text/css", "Vary": "X-Accept-Encoding"}),
    "etag-gzip": (200, _DOOR_GZ, {"Content_Type": "text/html", "Content_Encoding": "gzip", "ETag": '"v1"',
                                  "Repr_Digest": "sha-256=:backend:"}),
    "etag-304": (304, b"", {"Content_Type": "text/html", "Content_Encoding": "gzip", "ETag": '"v1"',
                            "Repr_Digest": "sha-256=:backend:"}),
    "hop-vary": (200, b".rule{color:#123456}" * 4096, {"Content_Type": "text/css", "Connection": "Vary",
                                                       "Vary": "Accept-Encoding"}),
    "quoted-cc": (200, _SMALL_PAGE, {"Content_Type": "text/html", "Cache_Control": 'x="a,no-transform,b"'}),
}
# A reply past the 1 MiB that the gateway may hold whole, and the stand-in backend's cases of it by name: its
# status, its type and whether it comes chunked (/big/<name>)
_BIG_PAGE = b"<!doctype html><html><head><title>big</title></head><body>" + b"<p>row</p>" * 200_000 + b"</body></html>"
_BIG_CASES = {"page": (200, "text/html", False), "chunked-page": (200, "text/html", True),
              "missing": (404, "text/html", False), "signed-out": (401, "application/json", False)}


_NDJSON_GATE = threading.Event()     # the streamed answer's second line waits for it


class _Held:
    """One answer the stand-in backend holds (/held, /held-body, /held-stream), found by the id in the request's
    query: set when the backend holds the request, when the test lets it answer, and when the gateway closed the hop
    instead, with the time the hold began (since). A request finds only the answer its own test made, so one left over
    from another test sets nothing of this one's."""
    by_id: dict = {}

    def __init__(self):
        self.started, self.let_go, self.hop_closed = threading.Event(), threading.Event(), threading.Event()
        self.since = None
        self.id = str(len(_Held.by_id))
        _Held.by_id[self.id] = self


# The stand-in door's sessions: the cookies its gate says yes to (one of them a second late), the last one a second
# session of the first one's person, as a second browser of theirs holds.
_PEOPLE = ("kg_session=good", "kg_session=slow", "kg_session=twin")
# The accounts its gate names for them in X-KG-Account, as the real door does (frontdoor.py Door._gate).
_ACCOUNTS = {"kg_session=good": "guest-pgoodgoodgood", "kg_session=slow": "guest-pslowslowslow",
             "kg_session=twin": "guest-pgoodgoodgood"}
# The paths on which the stand-in door checks the session itself, as the real door does on every path its preview
# does not answer (frontdoor.py Door._route): a person gets their answer, and anyone else the door's refusal, before
# any body is read (_Backend._refuse_signed_out). Its account page answers as the real one does (_Backend._account).
_CHECKED = "/lineinfo/own/"
_ACCOUNT_PAGE = b"<!doctype html><title>Account</title>"
# The account page's GET ?state, as frontdoor.py Door._account answers it: for nobody, and for a person with no
# login set yet on a door that erases nothing.
_NOBODY_STATE = b'{"who": null, "username": null, "can_set": false, "erase": []}'
_PERSON_STATE = b'{"who": "person", "username": null, "can_set": true, "erase": []}'


class _Backend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []
    preview = "public"          # the door's preview mode, as its gate tells it: "public", "link" or "" for none
    accounts = _ACCOUNTS        # what its gate names in X-KG-Account; {} is a door older

    def log_message(self, *_args):
        pass

    def _send(self, code, body=b"", **headers):
        self.send_response(code)
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _person(self) -> bool:
        return self.headers.get("Cookie") in _PEOPLE

    def _refuse_signed_out(self):
        """The real door's answer to a request with no session it holds, on a path that needs one, sent without
        reading any body: a page load goes to the sign-in page, and anything else gets a 401 that says to sign in,
        with the door's own challenge (frontdoor.py Door._route)."""
        self.close_connection = True
        if self.command == "GET" and "text/html" in (self.headers.get("Accept") or ""):
            self._send(302, Location="/_kg/login?next=" + self.path)
        else:
            self._send(401, b'{"error": "sign in"}', Content_Type="application/json",
                       WWW_Authenticate='Bearer realm="kernelgod"')

    def _own_page_post(self) -> bool:
        """Whether this POST is a same-origin JSON request, as only the door's own pages send (frontdoor.py
        Door._own_page_post), for the loopback Host these tests use, where the door takes http as well as https."""
        host = self.headers.get("Host") or ""
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        return self.headers.get("Origin") in ("https://" + host, "http://" + host) and ctype == "application/json"

    def _account_refusal(self, length: int):
        """The real door's refusal of an account POST before it reads the body, with a close, or None: one over
        8 KiB gets a 413, and one that is not a same-origin JSON request a 403 (frontdoor.py Door._account)."""
        if length > 8192:
            return 413, b'{"error": "a login is at most 8 KB"}'
        if not self._own_page_post():
            return 403, b'{"error": "a login is set from the studio\'s own page"}'
        return None

    def _account(self):
        """The door's account page, as frontdoor.py Door._account answers it. A GET gets the page, whoever asks, and
        GET ?state says who this browser is: nobody for a session the door does not hold. A POST that do_POST did
        not refuse unread (_account_refusal) has had its body read, and then a person's login is set and anyone else
        is told to sign in. A GET's body is never read, so the connection closes after one, as the door's does."""
        if self.command == "POST":
            if self._person():
                return self._send(200, b'{"ok": true}', Content_Type="application/json")
            return self._send(401, b'{"error": "Sign in first."}', Content_Type="application/json")
        self.close_connection |= int(self.headers.get("Content-Length") or 0) > 0
        if "?" not in self.path:
            return self._send(200, _ACCOUNT_PAGE, Content_Type="text/html; charset=utf-8")
        self._send(200, _PERSON_STATE if self._person() else _NOBODY_STATE, Content_Type="application/json")

    def do_GET(self):
        type(self).seen.append((self.command, self.path, dict(self.headers)))
        if self.path == "/_kg/gate":
            # the door's gate: 204 for a person's session, 401 for anything else, which says X-KG-Preview: 1 when
            # the door would show the request its preview: any request on a door whose preview is "public", and on a
            # "link" door one whose kg_preview cookie a valid invite gave (frontdoor.py Door._gate); and for two
            # cookies a door in trouble: one that answers a second late, and one that fails with a 500
            cookie = self.headers.get("Cookie")
            if cookie == "kg_session=slow":
                time.sleep(1)
            person = self._person()
            self.send_response(204 if person else 500 if cookie == "kg_session=broken" else 401)
            if person and cookie in type(self).accounts:
                self.send_header("X-KG-Account", type(self).accounts[cookie])
            if not person and cookie != "kg_session=broken" and (type(self).preview == "public" or (
                    type(self).preview == "link" and cookie == "kg_preview=good")):
                self.send_header("X-KG-Preview", "1")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path.split("?", 1)[0] == "/_kg/account":
            self._account()
        elif self.path.startswith(_CHECKED):
            if self._person():
                self._send(200, b"a person's answer", Content_Type="text/plain")
            else:
                self._refuse_signed_out()
        elif self.path.endswith("b" * 64 + ".tar.gz"):
            self._send(404, b"File not found", Content_Type="text/html")     # a digest the serve does not offer
        elif self.path.startswith("/ndjson-cookie"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Set-Cookie", "kg_session=s; Path=/; HttpOnly")
            self.send_header("Set-Cookie", "other=1; Path=/x")
            self.send_header("Set-Cookie", _HOST_COOKIES[0])
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b'{"n": 1}\n')
        elif self.path.startswith("/ndjson-chunk-cut"):
            # a chunked NDJSON answer that breaks off after its first chunk, with no last chunk
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"9\r\n{\"n\": 1}\n\r\n")
            self.wfile.flush()
            self.close_connection = True
        elif self.path.startswith("/ndjson-location"):
            self._send(200, b'{"n": 1}\n', Content_Type="application/x-ndjson", Location="/target?from=backend")
        elif self.path.startswith("/ndjson-cut"):
            # an NDJSON answer that promises 100 bytes and breaks off after one line
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"n": 1}\n')
            self.wfile.flush()
            self.close_connection = True
        elif self.path.startswith("/ndjson-stream"):
            # an NDJSON answer in two lines, the second only once the client has read the first
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for line in (b'{"n": 1}\n', b'{"n": 2}\n'):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()
                _NDJSON_GATE.wait(10)
            self.wfile.write(b"0\r\n\r\n")
        elif self.path.startswith("/held"):
            # an answer the backend holds, as a long poll or a slow operation does, until the test lets it go or
            # the gateway closes this hop; /held-body first sends a buffered answer's head and the start of its
            # body, and /held-stream a streamed answer's head and first line
            held = _Held.by_id[self.path.rpartition("id=")[2]]
            started, let_go, hop_closed = held.started, held.let_go, held.hop_closed
            stream, body = self.path.startswith("/held-stream"), self.path.startswith("/held-body")
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b'9\r\n{"n": 1}\n\r\n')
                self.wfile.flush()
            elif body:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(b"held answer")))
                self.end_headers()
                self.wfile.write(b"held ")
                self.wfile.flush()
            held.since = time.monotonic()
            started.set()
            self.connection.settimeout(0.05)
            for _ in range(200):                       # 200 waits of 0.05 s
                if let_go.is_set():
                    break
                try:
                    if self.connection.recv(1) == b"":
                        hop_closed.set()            # the gateway closed the hop: nobody waits for this answer
                        self.close_connection = True
                        return
                except TimeoutError:
                    pass
            self.connection.settimeout(5)
            if stream:
                self.wfile.write(b'9\r\n{"n": 2}\n\r\n0\r\n\r\n')
            elif body:
                self.wfile.write(b"answer")
            else:
                self._send(200, b"held answer", Content_Type="text/plain")
        elif self.path.startswith("/redirect"):
            self._send(302, Location="/target?from=backend")
        elif self.path.startswith("/prefixed-redirect"):
            self._send(302, Location="/secretprefix/app/target?from=backend")
        elif self.path.startswith("/prefixed-fragment-redirect"):
            self._send(302, Location="/secretprefix/app#section")
        elif self.path.startswith("/host-cookies"):
            # the door's sign-up claim (frontdoor.py CLAIM_COOKIE), its clearing, and its other cookies
            self.send_response(200)
            for line in _HOST_COOKIES:
                self.send_header("Set-Cookie", line)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")
        elif self.path.startswith("/names-an-account"):
            # an app that answers with the gate's own header, which the gateway keeps from every browser, in a
            # buffered answer or, with ?ndjson, a streamed one
            streamed = self.path.endswith("?ndjson")
            body = b'{"n": 1}\n' if streamed else b"ok"
            self.send_response(200)
            self.send_header("X-KG-Account", "owner")
            if streamed:
                self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        elif self.path.startswith("/cookies"):
            self.send_response(200)
            self.send_header("Set-Cookie", "first=1; Path=/")
            self.send_header("Set-Cookie", "second=2; Path=/")
            self.send_header("Content-Length", "2")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b"ok")
        elif self.path.startswith("/doctype-page"):
            # a page with a doctype and no <head>, as the door's login page is
            self._send(200, b"<!DOCTYPE html>\n<title>x</title><body>x</body>", Content_Type="text/html")
        elif self.path.startswith("/two-csp-lines"):
            # two policies on two header lines: the second forbids inline scripts
            body = _SMALL_PAGE
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Security-Policy", "script-src 'unsafe-inline'")
            self.send_header("Content-Security-Policy", "default-src 'self'")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/csp-case/"):
            # a page with one of _CSP_CASES' policies (test_the_shim_goes_only_where_the_pages_csp_runs_it)
            self._send(200, _SMALL_PAGE, Content_Type="text/html",
                       Content_Security_Policy=_CSP_CASES[self.path.split("/")[2]][0])
        elif self.path.startswith("/csp-page"):
            self._send(200, b"<html><head></head><body>x</body></html>", Content_Type="text/html",
                       Content_Security_Policy="script-src 'self'")
        elif self.path.startswith("/compressed"):
            self._send(200, b"opaque-compressed-bytes", Content_Type="text/html",
                       Content_Encoding="gzip")
        elif self.path.startswith("/door-page"):
            # what a self-host door sends for a viewer page: its own shim inside, then gzip
            self._send(200, gzip.compress(_DOOR_PAGE, mtime=0), Content_Type="text/html",
                       Content_Encoding="gzip", Vary="Accept-Encoding")
        elif self.path.startswith("/conditional-page"):
            # a backend that answers its own weak tag with a 304, as the ISA viewer does
            if '"p1"' in (self.headers.get("If-None-Match") or ""):
                self.send_response(304)
                self.send_header("ETag", 'W/"p1"')
                self.end_headers()
            else:
                self._send(200, _SMALL_PAGE, Content_Type="text/html", ETag='W/"p1"')
        elif self.path.startswith("/rewrite-case/"):
            # one backend answer per case of the gateway's rewrite rules (_REWRITE_CASES)
            code, body, headers = _REWRITE_CASES[self.path.split("/")[2]]
            self._send(code, body, **headers)
        elif self.path.startswith("/big/"):
            # one of _BIG_CASES, sent with its length or in chunks of 64 KiB
            code, ctype, chunked = _BIG_CASES[self.path.split("/")[2]]
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            if code == 401:
                self.send_header("WWW-Authenticate", 'Bearer realm="kernelgod"')
            self.send_header(*(("Transfer-Encoding", "chunked") if chunked else ("Content-Length", str(len(_BIG_PAGE)))))
            self.end_headers()
            if self.command != "HEAD":
                for at in range(0, len(_BIG_PAGE), 1 << 16) if chunked else ():
                    piece = _BIG_PAGE[at:at + (1 << 16)]
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.write(b"0\r\n\r\n" if chunked else _BIG_PAGE)
        elif self.path.startswith("/csp-gzip-page"):
            self._send(200, gzip.compress(_DOOR_PAGE, mtime=0), Content_Type="text/html",
                       Content_Encoding="gzip", Content_Security_Policy="script-src 'self'")
        elif self.path.startswith("/brotli-page"):
            self._send(200, b"opaque-brotli-bytes", Content_Type="text/html",
                       Content_Encoding="br")
        elif self.path.startswith("/forged-timing"):
            # a backend that emits OUR header name: it must not survive, or
            # the browser reads "999, 4" and every timing becomes NaN
            self._send(200, b"ok", Content_Type="text/plain",
                       **{"X_Gw_%s_Ms" % n: "999" for n in _GW_TIMINGS})
        elif self.path.startswith("/hop-response"):
            self._send(200, b"ok", Connection="X-Backend-Secret",
                       X_Backend_Secret="must-not-pass")
        elif self.path.startswith("/no-content"):
            self.send_response(204)
            self.end_headers()
        elif self.path.startswith("/signed-out"):
            # the door's answer to an API call whose sign-in has lapsed
            self._send(401, b'{"error": "sign in"}', Content_Type="application/json",
                       WWW_Authenticate='Bearer realm="kernelgod"', X_Gw_Backend_Status="forged")
        elif self.path.startswith("/early-hints"):
            # an interim response first, then the real one — http.client
            # hands the proxy the 103
            self.wfile.write(b"HTTP/1.1 103 Early Hints\r\nLink: </x.css>; rel=preload\r\n\r\n")
            self.wfile.flush()
            self._send(200, b"real", Content_Type="text/plain")
        elif self.path.startswith("/not-modified"):
            self.send_response(304)
            self.end_headers()
        elif self.path.endswith("/huge"):
            self._send(200, b"x" * _HUGE, Content_Type="application/octet-stream")
        elif self.path.startswith("/large.css"):
            self._send(200, b".rule{color:#123456}" * 4096,
                       Content_Type="text/css")
        else:
            self._send(200, b"<!doctype html><html><head><title>x</title></head>ok",
                       Content_Type="text/html; charset=utf-8")

    do_HEAD = do_GET

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        refused = self._account_refusal(n) if self.path == "/_kg/account" else None
        if (self.path.startswith(_CHECKED) and not self._person()) or refused:
            type(self).seen.append((self.command, self.path, dict(self.headers), None))     # its body is never read
            if refused is None:
                return self._refuse_signed_out()
            self.close_connection = True
            return self._send(refused[0], refused[1], Content_Type="application/json")
        body = self.rfile.read(n)
        type(self).seen.append((self.command, self.path,
                                dict(self.headers), body))
        if self.path == "/_kg/account":
            return self._account()
        if self.path == "/_kg/join":
            # the door's join: one good code, one that makes it hang up without answering, any other a 403
            code = json.loads(body or b"{}").get("code")
            if code == "hang up":
                self.close_connection = True
                return
            if code == "good":
                self.send_response(200)
                self.send_header("Set-Cookie", "kg_session=good; Path=/; HttpOnly; SameSite=Lax")
                self.send_header("Set-Cookie", "kg_note=1; path = / ; Secure")
                self.send_header("Set-Cookie", "kg_other=1; Path=/elsewhere")
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
            else:
                self._send(403, b'{"error": "bad code"}', Content_Type="application/json")
            return
        if self.path == "/_kg/login":
            # the door's sign-in: one good password, every other one a 403
            good = json.loads(body or b"{}").get("password") == "good"
            self._send(200 if good else 403, b"{}", Content_Type="application/json")
            return
        self._send(200, b"ok", Content_Type="text/plain")


def _auth(user="alice", password="correct horse"):
    raw = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": "Basic " + raw}


@pytest.fixture()
def gateway():
    backend = ThreadingHTTPServer(("127.0.0.1", 0), _Backend)
    backend.daemon_threads = True
    testserve.serve(backend)

    proxy.PREFIX = "secretprefix"
    proxy.USER = "alice"
    proxy.PASS = "correct horse"
    proxy.BACKENDS = {"app": ("127.0.0.1", backend.server_address[1])}
    proxy.MAX_REQUEST_BODY = 8 * 1024 * 1024
    _Backend.seen.clear()
    server = proxy.GatewayServer(("127.0.0.1", 0), proxy.Handler)
    testserve.serve(server)
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        backend.shutdown()
        backend.server_close()


def _request(port, method, path, *, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    result = response.status, response.headers, data
    conn.close()
    return result


def test_prefix_and_basic_auth_are_fail_closed(gateway):
    code, headers, body = _request(gateway, "GET", "/not-secret/app/")
    assert (code, body) == (404, b"")
    assert headers["Cache-Control"] == "no-store"
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/")
    assert (code, body) == (401, b"")
    assert headers["WWW-Authenticate"].startswith("Basic ")
    # Invalid base64 is a calm 401, never an exception/connection drop.
    code, _headers, _body = _request(
        gateway, "GET", "/secretprefix/app/",
        headers={"Authorization": "Basic !!!not-base64!!!"})
    assert code == 401
    code, _headers, body = _request(
        gateway, "GET", "/secretprefix/app/", headers=_auth())
    assert code == 200 and b"<title>x</title>" in body


def test_an_ndjson_answer_streams_through_as_it_arrives(gateway):
    # "Your Modal GPU"'s relay sends a KernelBox call in the middle of one NDJSON answer and waits for the page's
    # reply on another request: the first line must reach the client while the backend still holds the rest.
    _NDJSON_GATE.clear()
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=3)
    try:
        conn.request("GET", "/secretprefix/app/ndjson-stream", headers=_auth())
        resp = conn.getresponse()
        assert resp.status == 200 and resp.getheader("Content-Type") == "application/x-ndjson"
        assert resp.getheader("Content-Length") is None and resp.getheader("X-Gw-Upstream-Ms") is not None
        assert resp.readline() == b'{"n": 1}\n'     # a buffered answer times out here
        _NDJSON_GATE.set()
        assert resp.read() == b'{"n": 2}\n'
    finally:
        _NDJSON_GATE.set()
        conn.close()


def _held(port, path, tls=None):
    """A client's raw GET of the stand-in backend's ``path`` through the gateway, over TLS with the client context
    ``tls`` if one is given, once the backend holds it: the client's socket and its _Held."""
    held = _Held()
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        if tls is not None:
            sock = tls.wrap_socket(sock)
        auth = _auth()["Authorization"]
        sock.sendall(f"GET /secretprefix/app/{path}?id={held.id} HTTP/1.1\r\nHost: x\r\n"
                     f"Authorization: {auth}\r\n\r\n".encode())
        assert held.started.wait(5)
    except BaseException:
        sock.close()
        raise
    return sock, held


def _served(port) -> bool:
    """Whether a GET through the gateway gets its 200 within a second, rather than a connection closed at accept."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        conn.request("GET", "/secretprefix/app/page", headers=_auth())
        return conn.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def _read_until(sock, marker: bytes) -> bytes:
    got = b""
    while marker not in got:
        piece = sock.recv(4096)
        assert piece, got
        got += piece
    return got


@pytest.mark.parametrize("path", ["held", "held-body", "held-stream"])
def test_a_request_whose_client_leaves_while_the_backend_holds_it_ends_at_once(gateway, path, monkeypatch):
    """a tab closed or reloaded on a long poll, an operation or an event stream leaves its connection. The
    gateway notices while it waits for the answer's head, its body or a streamed answer's next line, and closes the
    hop, so the connection's slot comes back while the backend would still be holding the answer: with one slot in
    all, the next client is served within 8 s of the hold's start, and the hold would last at least 10 s."""
    monkeypatch.setattr(proxy.GatewayServer, "_slots", threading.BoundedSemaphore(1))
    reading, read = threading.Event(), http.client.HTTPResponse.read

    def spied_read(self, *args):
        reading.set()
        return read(self, *args)

    monkeypatch.setattr(http.client.HTTPResponse, "read", spied_read)
    sock, held = _held(gateway, path)
    try:
        if path == "held-body":
            # the gateway sends a buffered body only whole, so the client sees nothing: it waits once it reads
            assert reading.wait(2), "the gateway reads the held body"
        elif path == "held-stream":
            _read_until(sock, b'{"n": 1}')     # the head and first line came; the rest waits on the backend
    finally:
        sock.close()
    assert held.hop_closed.wait(2), "the gateway closed its connection to the backend"
    _until(lambda: _served(gateway), 2)
    assert time.monotonic() - held.since < 8, "the next client was served while the backend would still hold"


def test_a_tls_client_that_leaves_while_the_backend_holds_its_request_ends_it_at_once(tls_gateway):
    """A TLS client that leaves while the backend holds the answer's head has its hop closed too, as every client
    reaches the gateway in production: the gateway watches the TCP connection under the client's TLS one."""
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
    sock, held = _held(tls_gateway, "held", tls=client)
    sock.close()
    assert held.hop_closed.wait(2), "the gateway closed its connection to the backend"


def test_a_client_that_shuts_down_its_sending_half_is_taken_as_gone(gateway):
    """A client that shuts down the sending half of its connection after its request is taken as gone (README): its
    answer is never written and its connection closes."""
    sock, held = _held(gateway, "held")
    try:
        sock.shutdown(socket.SHUT_WR)
        assert held.hop_closed.wait(2)
        assert sock.recv(4096) == b""
    finally:
        sock.close()


def test_bytes_a_waiting_client_sends_are_no_close_and_it_gets_its_held_answer(gateway):
    """Bytes a client sends while it waits, such as a pipelining client's next request, are not a close: the answer
    comes when the backend gives it."""
    sock, held = _held(gateway, "held")
    try:
        sock.sendall(b"GET /secretprefix/app/ HTTP/1.1\r\nHost: x\r\n")      # the start of a next request
        assert not held.hop_closed.wait(0.5)
        held.let_go.set()
        assert _read_until(sock, b"held answer").startswith(b"HTTP/1.1 200 ")
    finally:
        held.let_go.set()
        sock.close()


def test_a_backend_that_holds_an_answer_past_the_hops_timeout_is_still_a_502(gateway, monkeypatch):
    """The wait that now also watches the client keeps the hop's own timeout: a backend that holds its answer past it
    still gives the client a 502, as before."""
    monkeypatch.setattr(proxy, "_UPSTREAM_TIMEOUT_S", 0.5)
    sock, held = _held(gateway, "held")
    try:
        assert _read_until(sock, b"\r\n\r\n").startswith(b"HTTP/1.1 502 ")
    finally:
        held.let_go.set()
        sock.close()


def test_an_http10_client_gets_the_streamed_answer_unframed(gateway):
    # chunked framing is HTTP/1.1's: a 1.0 client gets the raw lines, and the close ends them
    _NDJSON_GATE.set()
    with socket.create_connection(("127.0.0.1", gateway), timeout=5) as sock:
        auth = _auth()["Authorization"]
        sock.sendall(f"GET /secretprefix/app/ndjson-stream HTTP/1.0\r\nAuthorization: {auth}\r\n\r\n".encode())
        raw = b""
        while chunk := sock.recv(65536):
            raw += chunk
    head, _, body = raw.partition(b"\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 200") and b"transfer-encoding" not in head.lower()
    assert b"connection: close" in head.lower()
    assert body == b'{"n": 1}\n{"n": 2}\n'


def test_a_backend_that_breaks_off_mid_answer_leaves_the_answer_cut(gateway):
    # fewer bytes than the backend's Content-Length: no last chunk, so the client cannot take it for whole
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        conn.request("GET", "/secretprefix/app/ndjson-cut", headers=_auth())
        resp = conn.getresponse()
        assert resp.status == 200 and resp.getheader("Transfer-Encoding") == "chunked"
        with pytest.raises(http.client.IncompleteRead):
            resp.read()
    finally:
        conn.close()


def test_a_chunked_backend_that_breaks_off_leaves_the_answer_cut(gateway):
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        conn.request("GET", "/secretprefix/app/ndjson-chunk-cut", headers=_auth())
        resp = conn.getresponse()
        assert resp.status == 200
        with pytest.raises(http.client.IncompleteRead):
            resp.read()
    finally:
        conn.close()


def test_an_http10_client_can_tell_a_cut_answer_by_the_backends_length(gateway):
    # the backend promised 100 bytes and sent 9: a 1.0 client gets the 100, so it sees the shortfall
    for extra in ("", "Connection: keep-alive\r\n"):
        with socket.create_connection(("127.0.0.1", gateway), timeout=5) as sock:
            auth = _auth()["Authorization"]
            sock.sendall(f"GET /secretprefix/app/ndjson-cut HTTP/1.0\r\nAuthorization: {auth}\r\n{extra}\r\n".encode())
            raw = b""
            while chunk := sock.recv(65536):
                raw += chunk
        head, _, body = raw.partition(b"\r\n\r\n")
        assert b"content-length: 100" in head.lower() and b"connection: close" in head.lower()
        assert body == b'{"n": 1}\n'


def test_a_streamed_answers_location_keeps_the_gateway_mount(gateway):
    _, buffered, _ = _request(gateway, "GET", "/secretprefix/app/redirect", headers=_auth())
    code, streamed, body = _request(gateway, "GET", "/secretprefix/app/ndjson-location", headers=_auth())
    assert (code, body) == (200, b'{"n": 1}\n') and streamed["Transfer-Encoding"] == "chunked"
    assert streamed["Location"] == buffered["Location"] and streamed["Location"].startswith("/secretprefix/app/")


def test_hop_timing_headers_name_the_slow_link(gateway):
    """The gateway times its own hop and says so in headers.

    A backend whose listen queue is full makes the kernel DROP the connect,
    and the client then waits out seconds of SYN backoff for a request the
    backend never saw — fast op, slow page, nothing in between to blame.
    The connect and the whole upstream exchange are the two numbers that
    separate "the network was slow" from "the server was slow"."""
    status, headers, _ = _request(
        gateway, "GET", "/secretprefix/app/", headers=_auth())
    assert status == 200
    connect = headers.get("X-Gw-Connect-Ms")
    upstream = headers.get("X-Gw-Upstream-Ms")
    assert connect is not None and upstream is not None
    assert int(connect) >= 0 and int(upstream) >= int(connect)


def test_a_backend_cannot_forge_or_duplicate_the_hop_timings(gateway):
    """One value per name, ours.  A duplicate header is joined by fetch into
    "999, 4", which parses as NaN — the page would then believe a gateway is
    in front of it and record no connect time at all."""
    status, headers, _ = _request(
        gateway, "GET", "/secretprefix/app/forged-timing", headers=_auth())
    assert status == 200
    for n in _GW_TIMINGS:
        name = "X-Gw-%s-Ms" % n
        values = headers.get_all(name)
        assert values is not None and len(values) == 1, (name, values)
        assert values[0] != "999", name
        float(values[0])


def test_a_success_carries_the_build_profile_split(gateway):
    """webui/buildprofile.js reads these four; each is present and numeric."""
    status, headers, _ = _request(
        gateway, "GET", "/secretprefix/app/", headers=_auth())
    assert status == 200
    for n in ("Headers", "Body", "Prepare", "Gzip"):
        value = headers.get("X-Gw-%s-Ms" % n)
        assert value is not None, n
        assert float(value) >= 0, n


def test_a_dead_backend_still_reports_its_connect_time():
    """The failed connect is the case these numbers exist for: a SYN that
    timed out must not answer 502 with no timing at all."""
    proxy.PREFIX = "secretprefix"
    proxy.USER = "alice"
    proxy.PASS = "correct horse"
    # port 1 on loopback: nothing listens, so connect() refuses at once
    proxy.BACKENDS = {"app": ("127.0.0.1", 1)}
    server = proxy.GatewayServer(("127.0.0.1", 0), proxy.Handler)
    testserve.serve(server)
    try:
        status, headers, body = _request(
            server.server_address[1], "GET", "/secretprefix/app/",
            headers=_auth())
    finally:
        server.shutdown()
        server.server_close()
    assert status == 502 and b"unavailable" in body
    assert headers.get("X-Gw-Upstream-Ms") is not None


def test_query_forwarding_html_shim_and_header_isolation(gateway):
    headers = {**_auth(), "Cookie": "gateway-secret=cookie", "X-Forwarded-For": "203.0.113.9"}
    code, response_headers, body = _request(
        gateway, "GET", "/secretprefix/app/page?q=two", headers=headers)
    assert code == 200
    assert b'var B="/secretprefix/app"' in body
    assert b"of.call(window,fix(u),o)" in body
    method, path, seen = _Backend.seen[-1]
    assert (method, path) == ("GET", "/page?q=two")
    assert "Authorization" not in seen and "Cookie" not in seen
    assert seen["X-Forwarded-Prefix"] == "/secretprefix/app"
    # the client's own address, never the copy it sent (a serve with KSCOPE_TRUST_XFF=1 keys its limits on it)
    assert seen["X-Forwarded-For"] == "127.0.0.1"
    assert response_headers["X-Content-Type-Options"] == "nosniff"
    assert proxy.GatewayServer.request_queue_size == 128
    # a page with its own CSP runs no inline script: it gets no shim, and its policy reaches the browser
    code, response_headers, body = _request(gateway, "GET", "/secretprefix/app/csp-page", headers=_auth())
    assert code == 200 and b"var B=" not in body
    assert response_headers["Content-Security-Policy"] == "script-src 'self'"


@pytest.mark.parametrize("case", sorted(_CSP_CASES))
def test_the_shim_goes_only_where_the_pages_csp_runs_it(gateway, case):
    """the gateway skipped the shim on every page with its own Content-Security-Policy, so the door's login
    page, whose policy allows inline scripts, posted the owner token outside the secret prefix and got an empty
    404. A page whose policy allows inline scripts gets the shim; one whose policy forbids them (KernelScope's)
    does not, and its policy reaches the browser as the backend sent it."""
    policy, shimmed = _CSP_CASES[case]
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/csp-case/" + case, headers=_auth())
    assert code == 200
    assert (b'var B="/secretprefix/app"' in body) is shimmed, body
    assert headers["Content-Security-Policy"] == policy


def test_a_policy_on_a_second_header_line_counts_too(gateway):
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/two-csp-lines", headers=_auth())
    assert code == 200 and b"var B=" not in body


def test_the_shim_goes_after_the_doctype_of_a_page_with_no_head(gateway):
    """the door's login page has no <head>, so the shim went in front of its doctype,
    and a page whose doctype is not first renders in quirks mode."""
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/doctype-page", headers=_auth())
    assert code == 200
    assert body.startswith(b"<!DOCTYPE html><script>(function(){var B=\"/secretprefix/app\""), body[:80]
    assert int(headers["Content-Length"]) == len(body)


def test_connection_nominated_headers_are_not_forwarded(gateway):
    headers = {**_auth(), "Connection": "X-Client-Secret",
               "X-Client-Secret": "must-not-pass"}
    code, _headers, _body = _request(
        gateway, "GET", "/secretprefix/app/page", headers=headers)
    assert code == 200
    assert "X-Client-Secret" not in _Backend.seen[-1][2]
    assert _Backend.seen[-1][2]["Connection"] == "close"      # the gateway's own, never the client's

    code, response_headers, body = _request(
        gateway, "GET", "/secretprefix/app/hop-response", headers=_auth())
    assert (code, body) == (200, b"ok")
    assert "X-Backend-Secret" not in response_headers


def _actor_sig(key: bytes, ts: str, user: str) -> str:
    """The gateway MAC format: HMAC-SHA256 over '<unix ts>\\n<user>'."""
    import hmac as hmac_mod
    return hmac_mod.new(key, f"{ts}\n{user}".encode(), "sha256").hexdigest()


def test_actor_identity_is_gateway_set_and_never_client_forged(gateway, monkeypatch):
    """The forwarded X-KScope-Actor is the PROVEN Basic principal, signed.

    Positive control first: a client-supplied actor header (signature and
    timestamp too) must be stripped; the backend sees only the gateway-set
    triple, and the signature verifies against the configured key over the
    forwarded timestamp — the timestamp is INSIDE the MAC, so a replayed
    pair cannot be refreshed.
    """
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])     # only lineinfo is signed
    proxy.ACTOR_KEY = "actor-signing-key"
    try:
        # non-canonical capitalization on purpose: header names are
        # case-insensitive on the wire, so only the _drop set (not the
        # gateway's own same-cased assignment) can strip this forgery
        headers = {**_auth(), "x-kscope-actor": "mallory",
                   "x-kscope-actor-sig": "f" * 64,
                   "x-kscope-actor-ts": "1"}
        before = int(time.time())
        code, _headers, _body = _request(
            gateway, "GET", "/secretprefix/lineinfo/page", headers=headers)
        assert code == 200
        seen = _Backend.seen[-1][2]
        assert seen["X-KScope-Actor"] == "alice"          # not mallory
        ts = seen["X-KScope-Actor-Ts"]
        assert ts.isdigit() and before <= int(ts) <= int(time.time()) + 1
        assert ts != "1"                                  # not the forgery
        want = _actor_sig(b"actor-signing-key", ts, "alice")
        assert seen["X-KScope-Actor-Sig"] == want         # not the forgery
        assert [v for k, v in seen.items()
                if k.lower() == "x-kscope-actor"] == ["alice"]
    finally:
        proxy.ACTOR_KEY = ""
    # Without GW_ACTOR_KEY the signature falls back to GW_PASS, so existing
    # deploys forward a verifiable identity with no new secret.
    code, _headers, _body = _request(
        gateway, "GET", "/secretprefix/lineinfo/page", headers=_auth())
    assert code == 200
    seen = _Backend.seen[-1][2]
    want = _actor_sig(b"correct horse", seen["X-KScope-Actor-Ts"], "alice")
    assert seen["X-KScope-Actor-Sig"] == want


@pytest.mark.linux
@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_start_sh_hands_the_actor_key_to_the_lineinfo_backend(tmp_path):
    """start.sh exports KSCOPE_ACTOR_KEY (GW_ACTOR_KEY, GW_PASS fallback) into the lineinfo backend env rather
    than argv. It names no local owner unless its caller exports one, which the serve then inherits. Without one,
    the serve requires a principal (KSCOPE_REQUIRE_PRINCIPAL=1), so a request the gateway did not sign gets a 401,
    and start.sh's own read of the serve's policy is signed as the gateway's login, its headers sent to curl on
    stdin and never in an argument. Its tools run sandboxed unless the caller says otherwise."""
    real_setsid = shutil.which("setsid")
    repo = tmp_path / "repo"
    gw = repo / "studio" / "gateway"
    gw.mkdir(parents=True)
    (repo / "studio" / "kernelscope").mkdir(parents=True)
    venv_bin = repo / "studio" / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    shutil.copy(HERE / "start.sh", gw / "start.sh")
    shutil.copy(HERE / "lib.sh", gw / "lib.sh")
    (gw / "proxy.py").write_text(
        "import sys, time\n"
        "if '--check' not in sys.argv:\n"
        "    time.sleep(30)\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "capture.json"
    argv_log = tmp_path / "argv.txt"
    up_stamp = tmp_path / "up"
    status_read = tmp_path / "status-read.txt"     # what the policy read sent curl: its stdin, then its argv
    (venv_bin / "python").write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, pathlib, sys\n"
        f"pathlib.Path({str(capture)!r}).write_text(json.dumps({{'env': dict(os.environ), 'argv': sys.argv[1:]}}))\n"
        f"pathlib.Path({str(up_stamp)!r}).touch()\n"
    )
    (venv_bin / "python").chmod(0o755)
    (bin_dir / "ss").write_text("#!/bin/bash\nexit 0\n")
    (bin_dir / "ss").chmod(0o755)
    (bin_dir / "curl").write_text(
        "#!/bin/bash\n"
        "for a in \"$@\"; do\n"
        "  if [[ \"$a\" == *\"/api/status\" ]]; then\n"
        f"    {{ cat; printf 'ARGV %s\\n' \"$*\"; }} > {str(status_read)!r}\n"
        f"    [[ -f {str(up_stamp)!r} ]] || exit 1\n"
        "    printf '{\"execution\":{\"nvcc_flags\":{\"policy\":\"safe\"}}}'\n"
        "    exit 0\n"
        "  fi\n"
        "  if [[ \"$a\" == https://* ]]; then exit 0; fi\n"
        "done\n"
        f"[[ -f {str(up_stamp)!r} ]] && exit 0 || exit 1\n"
    )
    (bin_dir / "curl").chmod(0o755)
    (bin_dir / "setsid").write_text(
        "#!/bin/bash\n"
        "if [[ \"$*\" == *\"lineinfo_split.cli\"* ]]; then\n"
        f"  printf '%s\\n' \"$@\" > {str(argv_log)!r}\n"
        "  shift\n"
        "  exec \"$@\"\n"
        "fi\n"
        f"exec {real_setsid or ''} \"$@\"\n"
    )
    (bin_dir / "setsid").chmod(0o755)

    def run_start(extra_env: str, caller_env=None):
        up_stamp.unlink(missing_ok=True)
        capture.unlink(missing_ok=True)
        argv_log.unlink(missing_ok=True)
        (gw / "gateway.env").write_text(
            "GW_PORT=19443\nGW_PREFIX=sec\nGW_USER=alice\nGW_PASS=pw-fallback\n"
            "GW_PUBLIC_IP=127.0.0.1\nGW_APPS=lineinfo:127.0.0.1:18321\nGW_EDGE=0\n"
            + extra_env
        )
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), **(caller_env or {})}
        try:
            subprocess.run(["bash", str(gw / "start.sh")], check=True, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=15)
        finally:
            pid_file = gw / "logs" / "gateway.pid"
            if pid_file.is_file():
                try:
                    os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
                except (OSError, ValueError):
                    pass
                pid_file.unlink(missing_ok=True)
        return json.loads(capture.read_text())["env"], argv_log.read_text()

    env_fb, argv_fb = run_start("")
    assert env_fb["KSCOPE_ACTOR_KEY"] == "pw-fallback"
    assert "KSCOPE_LOCAL_ACTOR" not in env_fb      # every account on the box reaches loopback
    assert env_fb["KSCOPE_ADMINS"] == "alice"
    assert "pw-fallback" not in argv_fb and "ACTOR_KEY" not in argv_fb and "GW_PASS" not in argv_fb
    assert env_fb["KSCOPE_REQUIRE_PRINCIPAL"] == "1" and env_fb["KSCOPE_TOOL_SANDBOX"] == "1"
    sent = dict(line.split(": ", 1) for line in status_read.read_text().splitlines() if ": " in line)
    curl_argv = next(line for line in status_read.read_text().splitlines() if line.startswith("ARGV "))
    want = hmac.new(b"pw-fallback", f"{sent['X-KScope-Actor-Ts']}\nalice".encode(), "sha256").hexdigest()
    assert sent["X-KScope-Actor"] == "alice" and sent["X-KScope-Actor-Sig"] == want, sent
    assert "pw-fallback" not in curl_argv and want not in curl_argv and "-H @-" in curl_argv, curl_argv

    env_in, _argv = run_start("", {"KSCOPE_LOCAL_ACTOR": "human:local", "KSCOPE_ADMINS": "alice,human:local",
                                   "KSCOPE_TOOL_SANDBOX": "0"})
    assert env_in["KSCOPE_LOCAL_ACTOR"] == "human:local"       # an operator's own choice still reaches the serve
    assert env_in["KSCOPE_ADMINS"] == "alice,human:local"
    # an operator who names a local owner keeps tokenless loopback calls (checked by name), and may turn the tool
    # sandbox off on a kernel that has none
    assert "KSCOPE_REQUIRE_PRINCIPAL" not in env_in and env_in["KSCOPE_TOOL_SANDBOX"] == "0"

    env_ex, argv_ex = run_start("GW_ACTOR_KEY=explicit-actor-key\n")
    assert env_ex["KSCOPE_ACTOR_KEY"] == "explicit-actor-key"
    assert "explicit-actor-key" not in argv_ex and "ACTOR_KEY" not in argv_ex


def test_start_sh_source_exports_the_actor_key_and_never_passes_it_as_an_argument():
    """A source pin kept beside the run above: the run logs only
    setsid's argv, in two configurations, so `env KSCOPE_ACTOR_KEY=...` before setsid, or an argument added only
    when GW_LINEINFO_PUBLIC is set, would pass it. The key is exported in the subshell, never an `env` argument
    (argv is world-readable in ps, and the key falls back to the password)."""
    text = (HERE / "start.sh").read_text()
    lineinfo = text.split("lineinfo)", 1)[1].split(";;", 1)[0]
    assert 'export KSCOPE_ACTOR_KEY="${GW_ACTOR_KEY:-$GW_PASS}"' in lineinfo
    launch = lineinfo.split("setsid nohup env", 1)[1].split("serve --host", 1)[0]
    assert "ACTOR_KEY" not in launch and "GW_PASS" not in launch


def _funnel_fn(name):
    """One function of funnel.sh, by its text (the script runs on load)."""
    text = (HERE / "funnel.sh").read_text()
    body = text[text.index(f"{name}() {{"):]
    return body[:body.index("\n}\n") + 3]


def test_funnel_source_never_echoes_the_password():
    """A source pin kept beside the run below: the run drives only
    the selftest's login, so `echo "$GW_PASS" >&2` on any other branch would pass it. No line that expands the
    password echoes it or hands it to curl's -u."""
    for line in (HERE / "funnel.sh").read_text().splitlines():
        code = line.split("#", 1)[0]
        if "${GW_PASS" in code or "$GW_PASS" in code:   # an expansion
            assert "echo" not in code and "-u " not in code, line


@pytest.mark.skipif(not shutil.which("curl") or not shutil.which("bash"),
                    reason="needs curl and bash")
def test_funnel_keeps_the_password_off_argv_and_output(gateway, tmp_path):
    """funnel.sh prints no password and puts none on a command line (argv
    is world-readable in ps): its selftest logs in through curl_auth, which
    hands curl the login as a -K config on stdin. Mechanism: a password
    that needs curl's config escaping logs in through the real curl, and a
    wrapper records the argv curl got."""
    script = HERE / "funnel.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    real = shutil.which("curl")
    (tmp_path / "curl").write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$@" > "$REC"\nexec {real} "$@"\n')
    (tmp_path / "curl").chmod(0o755)
    password = 'p"w\\ x\\"y\t#z\nq\r'
    proxy.PASS = password
    url = f"http://127.0.0.1:{gateway}/secretprefix/app/"

    def login(pw):
        rec = tmp_path / "argv"
        env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "REC": str(rec),
               "GW_USER": "alice", "GW_PASS": pw}
        out = subprocess.run(
            ["bash", "-c", _funnel_fn("curl_auth") +
             f"\ncurl_auth -s -m5 -o /dev/null -w '%{{http_code}}' {url}"],
            env=env, capture_output=True, text=True, check=True)
        return out.stdout, rec.read_text()

    status_code, argv = login(password)
    assert status_code == "200"
    assert password not in argv and "alice" not in argv and "-K" in argv
    assert login("correct horse")[0] == "401"


def test_mount_redirect_and_app_root_query_are_preserved(gateway):
    code, headers, _body = _request(
        gateway, "GET", "/secretprefix/app/redirect?x=1", headers=_auth())
    assert code == 302
    assert headers["Location"] == "/secretprefix/app/target?from=backend"
    code, headers, _body = _request(
        gateway, "GET", "/secretprefix/app/prefixed-fragment-redirect",
        headers=_auth())
    assert code == 302
    assert headers["Location"] == "/secretprefix/app#section"
    code, headers, _body = _request(
        gateway, "GET", "/secretprefix/app?x=1", headers=_auth())
    assert code == 301
    assert headers["Location"] == "/secretprefix/app/?x=1"

    # A backend that honors X-Forwarded-Prefix may already return a mounted
    # location. The gateway must not prepend the mount a second time.
    code, headers, _body = _request(
        gateway, "GET", "/secretprefix/app/prefixed-redirect", headers=_auth())
    assert code == 302
    assert headers["Location"] == "/secretprefix/app/target?from=backend"


@pytest.fixture()
def viewer_gateway(gateway, monkeypatch):
    """The gateway with an app named viewer, as GW_APPS names the ISA viewer, on the stand-in backend."""
    monkeypatch.setitem(proxy.BACKENDS, "viewer", proxy.BACKENDS["app"])
    return gateway


def test_the_viewer_app_is_served_at_isa(viewer_gateway, monkeypatch):
    """the app GW_APPS names viewer is served at /<prefix>/isa/, so no gateway.env changes. Its forwarded
    prefix, its shim, its own redirects and the landing page's card all say /isa/, and nothing is served there while
    GW_APPS names no viewer."""
    port = viewer_gateway
    code, _h, body = _request(port, "GET", "/secretprefix/isa/page?q=two", headers=_auth())
    assert code == 200 and b'var B="/secretprefix/isa"' in body
    method, path, seen = _Backend.seen[-1]
    assert (method, path, seen["X-Forwarded-Prefix"]) == ("GET", "/page?q=two", "/secretprefix/isa")
    code, headers, _b = _request(port, "GET", "/secretprefix/isa/redirect", headers=_auth())
    assert (code, headers["Location"]) == (302, "/secretprefix/isa/target?from=backend")
    code, headers, _b = _request(port, "GET", "/secretprefix/isa?x=1", headers=_auth())
    assert (code, headers["Location"]) == (301, "/secretprefix/isa/?x=1")
    code, _h, body = _request(port, "GET", "/secretprefix/", headers=_auth())
    assert code == 200 and b"<a href='isa/'" in body and b"<a href='app/'" in body and b"href='viewer/'" not in body
    monkeypatch.delitem(proxy.BACKENDS, "viewer")
    _Backend.seen.clear()
    for path in ("/secretprefix/isa/page", "/secretprefix/viewer/page"):
        code, _h, body = _request(port, "GET", path, headers=_auth())
        assert (code, body) == (404, b""), path
    assert _Backend.seen == []


# The ISA viewer's old paths, and where its 308 sends each.
_VIEWER_MOVES = [("/secretprefix/viewer/api/decode?arch=sm_100a", "/secretprefix/isa/api/decode?arch=sm_100a"),
                 ("/secretprefix/viewer/index.html", "/secretprefix/isa/index.html"),
                 ("/secretprefix/viewer/", "/secretprefix/isa/"), ("/secretprefix/viewer", "/secretprefix/isa/"),
                 ("/secretprefix/viewer?x=1", "/secretprefix/isa/?x=1")]


@pytest.mark.parametrize("method", ["GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS"])
def test_the_viewers_old_path_answers_a_308_to_isa_after_the_login(viewer_gateway, method):
    """An old /<prefix>/viewer/ link, or a KernelScope page that kept a .../viewer/ base: a 308 to the same path and
    query under /isa/, which keeps the method and the body, with no body of its own and stored by nobody, and only
    after the viewer's own login (without it, the 401 as before). No backend sees any of it, and the 308 reads a
    declared body, so it keeps the connection open."""
    port = viewer_gateway
    body = b'{"arch": "sm_100a"}' if method in ("POST", "PUT") else None
    for path, where in _VIEWER_MOVES:
        code, headers, data = _request(port, method, path, headers=_auth(), body=body)
        assert (code, headers["Location"], headers["Cache-Control"], data) == (308, where, "no-store", b""), path
        assert headers["Content-Length"] == "0" and headers["Connection"] != "close", path
        code, headers, _d = _request(port, method, path, body=body)
        assert code == 401 and headers["WWW-Authenticate"].startswith("Basic ") and "Location" not in headers, path
    assert _Backend.seen == []


def test_a_post_to_the_viewers_old_path_reaches_the_viewer_once_through_its_308(viewer_gateway):
    """A KernelScope page that kept .../viewer/index.html as its viewer base posts its decodes there (decode_batch,
    decode). A browser's fetch follows a 308 with the same method and body, as this client does by hand (http.client
    follows nothing), here on the same connection: the 308 reads the body, larger than a socket's buffers, so the
    client gets it and may send again. The 308 reaches no backend, and the viewer gets the POST once, at /isa/, with
    its body."""
    port = viewer_gateway
    sent = {**_auth(), "Content-Type": "application/json"}
    body = json.dumps({"arch": "sm_100a", "words": ["000000000000000000000000000000ff"] * 4096}).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("POST", "/secretprefix/viewer/api/decode_batch?arch=sm_100a", body=body, headers=sent)
        moved = conn.getresponse()
        moved.read()
        kept = conn.sock
        assert (moved.status, moved.will_close, _Backend.seen) == (308, False, [])
        conn.request("POST", moved.headers["Location"], body=body, headers=sent)
        assert conn.sock is kept                      # http.client would reopen a closed one without a word
        answer = conn.getresponse()
        code, data = answer.status, answer.read()
    finally:
        conn.close()
    assert (code, data) == (200, b"ok")
    assert [(s[0], s[1], s[3]) for s in _Backend.seen] == [("POST", "/api/decode_batch?arch=sm_100a", body)]
    assert _Backend.seen[0][2]["X-Forwarded-Prefix"] == "/secretprefix/isa"


def _answer_head(port, target: bytes) -> "tuple[int, list[bytes]]":
    """A GET of ``target`` with the gateway's login, sent byte for byte as no client library would send it: the
    answer's status and header lines, or (0, []) when the gateway hung up with no status line."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"GET " + target + b" HTTP/1.1\r\nHost: x\r\nConnection: close\r\nAuthorization: "
                     + _auth()["Authorization"].encode() + b"\r\n\r\n")
        got = b""
        while chunk := sock.recv(65536):
            got += chunk
    head = got.split(b"\r\n\r\n", 1)[0].split(b"\r\n")
    if not head[0].startswith(b"HTTP/1."):
        return 0, []
    return int(head[0].split()[1]), head[1:]


# Request targets that try to make the viewer's 308 send a browser to another host or scheme, or to put a header of
# their own in the answer: doubled, encoded and back slashes, dot segments, an absolute-form target, a query
# and a fragment that name another host, CR and LF plain and encoded, a tab, a space and bytes outside printable ASCII.
_CRAFTED_VIEWER_TARGETS = [
    b"/secretprefix/viewer//evil.example/x", b"/secretprefix/viewer/%2F%2Fevil.example",
    b"/secretprefix/viewer/%2f%2fevil.example/", b"/secretprefix/viewer/\\evil.example",
    b"/secretprefix/viewer/\\\\evil.example/x", b"/secretprefix/viewer\\evil.example", b"/secretprefix/viewer/..",
    b"/secretprefix/viewer/../../evil", b"/secretprefix/viewer/%2e%2e/%2e%2e/x", b"/secretprefix//viewer//evil.example",
    b"//secretprefix/viewer/x", b"http://evil.example/secretprefix/viewer/x",
    b"https://evil.example:443/secretprefix/viewer", b"/secretprefix/viewer/x?next=//evil.example",
    b"/secretprefix/viewer?//evil.example",
    b"/secretprefix/viewer/x#//evil.example", b"/secretprefix/viewer/@evil.example",
    b"/secretprefix/viewer/https://evil.example", b"/secretprefix/viewer/a%0d%0aLocation:%20//evil.example",
    b"/secretprefix/viewer/a\r\nLocation: //evil.example", b"/secretprefix/viewer/a\rLocation: //evil.example",
    b"/secretprefix/viewer/a\nLocation: //evil.example", b"/secretprefix/viewer/a\tb", b"/secretprefix/viewer/a b",
    b"/secretprefix/viewer/\xe9", b"/secretprefix/viewer/\x7f", b"/secretprefix/viewer/\x00",
]


@pytest.mark.parametrize("target", _CRAFTED_VIEWER_TARGETS)
def test_no_request_turns_the_viewers_308_into_a_redirect_off_this_origin(viewer_gateway, target):
    """Whatever the request names, the 308 sends a browser to a path under /<prefix>/isa/ on the origin it asked,
    never to another host or scheme, and no header of the request's gets into the answer: each target gets that
    308, with one Location of printable ASCII only, or a refusal with no Location, and reaches no backend. Only an
    LF answers with no status line at all: it ends the request line early, and the server takes it as HTTP/0.9."""
    status, lines = _answer_head(viewer_gateway, target)
    fields = [line.partition(b":") for line in lines]
    locations = [value.strip().decode("latin-1") for name, _, value in fields if name.strip().lower() == b"location"]
    assert not [name for name, _, _v in fields if name.strip().lower() == b"set-cookie"], (target, lines)
    if status == 308:
        assert len(locations) == 1, (target, lines)
        assert re.fullmatch(r"/secretprefix/isa/[\x21-\x7e]*", locations[0]), (target, locations)
        origin = urlsplit(urljoin("https://gw.example:8443/secretprefix/viewer/x", locations[0]))
        assert (origin.scheme, origin.netloc) == ("https", "gw.example:8443"), (target, locations)
    else:
        assert locations == [] and (status in (400, 404) or (status == 0 and b"\n" in target)), (target, status, lines)
    assert _Backend.seen == []


def test_no_app_may_be_named_as_the_viewers_mount():
    """/<prefix>/isa/ is the ISA viewer's, the app GW_APPS names viewer, so an app named isa would never be
    reached: the gateway refuses to start with one, and still takes the viewer by its name."""
    for spec in ("isa:1234", "viewer:8765,isa:127.0.0.1:8766"):
        with pytest.raises(SystemExit, match="'isa'"):
            proxy._parse_backends(spec)
    assert proxy._parse_backends("viewer:8765,lineinfo:8321") == {"viewer": ("127.0.0.1", 8765),
                                                                   "lineinfo": ("127.0.0.1", 8321)}


def test_head_reports_the_transformed_get_length(gateway):
    get_code, _get_headers, get_body = _request(
        gateway, "GET", "/secretprefix/app/page", headers=_auth())
    head_code, head_headers, head_body = _request(
        gateway, "HEAD", "/secretprefix/app/page", headers=_auth())
    assert (get_code, head_code, head_body) == (200, 200, b"")
    assert b"<title>x</title>" in get_body
    assert b'var B="/secretprefix/app"' in get_body
    assert int(head_headers["Content-Length"]) == len(get_body)


def test_encoded_html_is_not_corrupted_by_shim(gateway):
    code, headers, body = _request(
        gateway, "GET", "/secretprefix/app/compressed", headers=_auth())
    assert code == 200 and headers["Content-Encoding"] == "gzip"
    assert body == b"opaque-compressed-bytes"
    code, headers, body = _request(
        gateway, "GET", "/secretprefix/app/brotli-page", headers={**_auth(), "Accept-Encoding": "br, gzip"})
    assert code == 200 and headers["Content-Encoding"] == "br"
    assert body == b"opaque-brotli-bytes"


def test_gzip_html_from_a_door_gets_the_shim(gateway):
    """A self-host door behind the gateway gzips the viewer pages it serves (lineinfo/viewer/). The
    gateway's shim goes in ahead of the door's, so the page's /api/ calls get both mounts."""
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/door-page",
                                   headers={**_auth(), "Accept-Encoding": "gzip"})
    assert code == 200 and headers["Content-Encoding"] == "gzip"
    assert headers.get_all("Content-Encoding") == ["gzip"]
    assert headers.get_all("Vary") == ["Accept-Encoding"]
    page = gzip.decompress(body)
    assert page.startswith(b"<!doctype html><html><head>" + proxy._shim("/secretprefix/app")
                           + b'<script>(function(){var B="/viewer";')
    assert page.endswith(_DOOR_PAGE[len(b"<!doctype html><html><head>"):])
    assert int(headers["Content-Length"]) == len(body)

    # a client that takes no gzip gets the decoded page
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/door-page",
                                   headers={**_auth(), "Accept-Encoding": "gzip;q=0"})
    assert code == 200 and headers.get("Content-Encoding") is None
    assert body.startswith(b"<!doctype html><html><head>" + proxy._shim("/secretprefix/app"))

    # its HEAD cannot know the length the GET would have, so it sends none
    code, headers, body = _request(gateway, "HEAD", "/secretprefix/app/door-page",
                                   headers={**_auth(), "Accept-Encoding": "gzip"})
    assert (code, body) == (200, b"") and headers.get("Content-Length") is None


def test_a_gzip_page_with_its_own_csp_is_forwarded_untouched(gateway):
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/csp-gzip-page",
                                   headers={**_auth(), "Accept-Encoding": "gzip"})
    assert code == 200 and headers["Content-Encoding"] == "gzip"
    assert body == gzip.compress(_DOOR_PAGE, mtime=0)


def _case(port, name, method="GET", accept="gzip"):
    return _request(port, method, "/secretprefix/app/rewrite-case/" + name,
                    headers={**_auth(), "Accept-Encoding": accept})


def test_a_decoded_page_is_compressed_again_whatever_its_size(gateway):
    """A HEAD or a 304 of the page still says gzip, so the GET must be gzip too."""
    code, headers, body = _case(gateway, "small-gzip")
    assert code == 200 and headers["Content-Encoding"] == "gzip"
    assert gzip.decompress(body) == b"<html><head>" + proxy._shim("/secretprefix/app") + b"</head>x</html>"
    code, headers, _body = _case(gateway, "small-gzip", "HEAD")
    assert code == 200 and headers["Content-Encoding"] == "gzip"


def test_partial_and_no_transform_responses_are_never_rewritten(gateway):
    code, headers, body = _case(gateway, "partial-gzip")
    assert code == 206 and body == _DOOR_GZ and headers["Content-Encoding"] == "gzip"
    assert headers["Content-Range"] == f"bytes 0-{len(_DOOR_GZ) - 1}/{len(_DOOR_GZ)}"
    code, headers, body = _case(gateway, "no-transform-gzip")
    assert code == 200 and body == _DOOR_GZ and headers["Content-Encoding"] == "gzip"
    # no shim and no gzip for an unencoded page either, and its HEAD keeps the backend's length
    code, headers, body = _case(gateway, "no-transform-page")
    assert code == 200 and body == _DOOR_PAGE and headers.get("Content-Encoding") is None
    code, headers, _body = _case(gateway, "no-transform-page", "HEAD")
    assert int(headers["Content-Length"]) == len(_DOOR_PAGE)


def test_digests_and_ranges_go_only_with_the_bytes_they_describe(gateway):
    for method in ("GET", "HEAD"):
        code, headers, _body = _case(gateway, "digest-gzip", method)
        assert code == 200 and headers.get("Content-Digest") is None and headers.get("Repr-Digest") is None
        assert headers.get("Accept-Ranges") is None
    code, headers, body = _case(gateway, "digest-plain")
    assert body == b"plain text, kept as sent" and headers["Content-Digest"] == "sha-256=:backend:"
    assert headers["Accept-Ranges"] == "bytes"


def test_another_vary_field_still_gets_accept_encoding(gateway):
    code, headers, body = _case(gateway, "other-vary")
    assert code == 200 and headers["Content-Encoding"] == "gzip"
    assert sorted(headers.get_all("Vary")) == ["Accept-Encoding", "X-Accept-Encoding"]


def test_a_rewritten_page_and_its_head_and_304_describe_the_same_get(gateway):
    """The GET's bytes are the gateway's, so its ETag is the gateway's and its digests go, on the HEAD too; a
    304 keeps the backend's tag unless the request revalidated the gateway's (the next test); the encoding
    follows the client, so a client that takes no gzip sees none on any of them."""
    for name in ("etag-gzip", "etag-304"):
        for method in ("GET", "HEAD"):
            for accept, encoding in (("gzip", "gzip"), ("", None)):
                code, headers, _body = _case(gateway, name, method, accept)
                assert code == (304 if name == "etag-304" else 200)
                assert headers["ETag"] == ('"v1"' if name == "etag-304" else f'W/"v1{MARK}"')
                assert headers.get("Repr-Digest") is None
                assert headers.get("Content-Encoding") == encoding, (name, method, accept)
                assert headers.get_all("Vary") == ["Accept-Encoding"]
    code, headers, _body = _request(gateway, "GET", "/secretprefix/app/rewrite-case/etag-304",
                                    headers={**_auth(), "If-None-Match": f'W/"v1{MARK}"'})
    assert code == 304 and headers["ETag"] == f'W/"v1{MARK}"'
    # the identity page the gateway decodes for a client that takes no gzip says it varies
    code, headers, body = _case(gateway, "small-gzip", accept="")
    assert code == 200 and headers.get("Content-Encoding") is None and headers.get_all("Vary") == ["Accept-Encoding"]
    assert body.startswith(b"<html><head>" + proxy._shim("/secretprefix/app"))


def test_a_rewritten_pages_validator_is_the_gateways_own(gateway):
    """A rewritten page's ETag carries the gateway's mark, which comes off before the backend sees it, so the
    backend's 304 still answers it. A navigation with only unmarked validators holds a page cached before the
    mark, which can lack the shim, so it goes to the backend unconditional and gets the page whole."""
    url = "/secretprefix/app/conditional-page"
    mine = f'W/"p1{MARK}"'
    code, headers, body = _request(gateway, "GET", url, headers=_auth())
    assert code == 200 and headers["ETag"] == mine and b'var B="/secretprefix/app"' in body
    for mode in ("navigate", "cors"):
        code, headers, body = _request(gateway, "GET", url, headers={
            **_auth(), "If-None-Match": mine, "Sec-Fetch-Mode": mode})
        assert (code, body) == (304, b"") and headers["ETag"] == mine
        assert _Backend.seen[-1][2]["If-None-Match"] == 'W/"p1"'
    stale = {**_auth(), "If-None-Match": 'W/"p1"', "If-Modified-Since": "Sat, 24 Oct 2026 14:39:46 GMT"}
    code, headers, body = _request(gateway, "GET", url, headers={**stale, "Sec-Fetch-Mode": "navigate"})
    assert code == 200 and b'var B="/secretprefix/app"' in body and headers["ETag"] == mine
    assert "If-None-Match" not in _Backend.seen[-1][2] and "If-Modified-Since" not in _Backend.seen[-1][2]
    # a fetch (CSS, script, data) keeps the backend's own revalidation, as before
    code, headers, _body = _request(gateway, "GET", url, headers={**stale, "Sec-Fetch-Mode": "cors"})
    assert code == 304 and headers["ETag"] == 'W/"p1"'
    # a navigation with no tag at all (a page that has none) keeps its date validator
    since = "Sat, 24 Oct 2026 14:39:46 GMT"
    _request(gateway, "GET", url, headers={**_auth(), "If-Modified-Since": since, "Sec-Fetch-Mode": "navigate"})
    assert _Backend.seen[-1][2]["If-Modified-Since"] == since
    assert proxy._page_etag('"x"') == proxy._page_etag(f'W/"x{MARK}"') == f'W/"x{MARK}"'
    assert proxy._page_etag("not-a-tag") == "not-a-tag"


def test_vary_and_cache_control_are_read_as_their_tokens(gateway):
    # a Vary the backend names hop-by-hop is not forwarded, so the gateway sends its own
    code, headers, _body = _case(gateway, "hop-vary")
    assert code == 200 and headers["Content-Encoding"] == "gzip" and headers.get_all("Vary") == ["Accept-Encoding"]
    # no-transform inside a quoted value is no directive, so the page still gets the shim
    code, _headers, body = _case(gateway, "quoted-cc")
    assert code == 200 and body.startswith(b"<html><head>" + proxy._shim("/secretprefix/app"))
    assert proxy._header_tokens(['max-age=0, x="a,no-transform,b"']) == {"max-age", "x"}


def test_only_one_whole_gzip_member_is_decoded():
    one = gzip.compress(b"<html>page</html>", mtime=0)
    assert proxy._gunzip_page(one) == b"<html>page</html>"
    for other in (one + one, one + b"junk", one[:-3], b"not gzip at all", zlib.compress(b"x")):
        assert proxy._gunzip_page(other) is None


def test_gzip_html_past_the_decode_cap_is_forwarded_untouched(gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_MAX_DECODED_HTML", 1024)
    code, headers, body = _request(gateway, "GET", "/secretprefix/app/door-page",
                                   headers={**_auth(), "Accept-Encoding": "gzip"})
    assert code == 200 and headers["Content-Encoding"] == "gzip"
    assert body == gzip.compress(_DOOR_PAGE, mtime=0)


def test_large_text_response_is_gzipped_when_client_accepts_it(gateway):
    code, headers, compressed = _request(
        gateway, "GET", "/secretprefix/app/large.css",
        headers={**_auth(), "Accept-Encoding": "br, gzip, deflate"})
    assert code == 200
    assert headers["Content-Encoding"] == "gzip"
    assert "Accept-Encoding" in headers.get_all("Vary")
    raw = gzip.decompress(compressed)
    assert raw == b".rule{color:#123456}" * 4096
    assert len(compressed) < len(raw) // 10

    code, headers, identity = _request(
        gateway, "GET", "/secretprefix/app/large.css", headers=_auth())
    assert code == 200
    assert headers.get("Content-Encoding") is None
    assert identity == raw


def test_a_reply_past_the_bound_goes_on_as_it_arrives_whatever_its_type_and_status(gateway):
    """the gateway holds a reply whole only up to 1 MiB, to give a page its shim or compress it. A longer one,
    a page or an error among them, goes on as it arrives and as the backend sent it, so that no download can make the
    gateway hold it whole. A backend's 401 is still a Basic client's marked 403, and the HEAD of such a page describes
    that GET, with no shim."""
    for case, (code, _ctype, _chunked) in _BIG_CASES.items():
        status, headers, body = _request(gateway, "GET", f"/secretprefix/app/big/{case}",
                                         headers={**_auth(), "Accept-Encoding": "gzip"})
        assert (status, headers.get("Transfer-Encoding"), headers.get("Content-Encoding")) == (
            403 if code == 401 else code, "chunked", None), case
        assert body == _BIG_PAGE, case
        if code == 401:
            assert headers["X-Gw-Backend-Status"] == "401" and headers.get("WWW-Authenticate") is None
    status, headers, body = _request(gateway, "HEAD", "/secretprefix/app/big/page", headers=_auth())
    assert (status, headers["Content-Length"], body) == (200, str(len(_BIG_PAGE)), b"")


def test_oversized_and_chunked_requests_never_reach_backend(gateway):
    proxy.MAX_REQUEST_BODY = 4
    before = len(_Backend.seen)
    code, _headers, _body = _request(
        gateway, "POST", "/secretprefix/app/api", headers=_auth(), body=b"12345")
    assert code == 413 and len(_Backend.seen) == before

    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    conn.putrequest("POST", "/secretprefix/app/api")
    for key, value in _auth().items():
        conn.putheader(key, value)
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders(b"2\r\n{}\r\n0\r\n\r\n")
    response = conn.getresponse()
    assert response.status == 400 and response.read() == b""
    assert len(_Backend.seen) == before
    conn.close()


def test_authenticated_posts_reuse_one_connection(gateway):
    """Keep-alive across POSTs, the bit editor's whole cost model.

    A bit click fires POST /api/decode + POST /api/disasm. Server-side they
    take 6 ms and 10 ms; a fresh TLS handshake per POST added ~190 ms each
    over the public link. The proxy reads the body and re-frames the reply
    with its own Content-Length, so the connection is safe to reuse.
    """
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    headers = {**_auth(), "Content-Type": "application/json"}
    try:
        conn.request("POST", "/secretprefix/app/api", body=b'{"n":1}',
                     headers=headers)
        first = conn.getresponse()
        assert (first.status, first.read()) == (200, b"ok")
        assert first.will_close is False
        assert first.headers.get("Connection") != "close"
        sock = conn.sock
        assert sock is not None

        conn.request("POST", "/secretprefix/app/api", body=b'{"n":2}',
                     headers=headers)
        second = conn.getresponse()
        assert (second.status, second.read()) == (200, b"ok")
        assert conn.sock is sock          # ONE TCP connection, two POSTs
        assert [seen[3] for seen in _Backend.seen[-2:]] == [b'{"n":1}',
                                                            b'{"n":2}']
    finally:
        conn.close()


def test_rejected_requests_still_close_the_connection(gateway):
    """Every path that answers WITHOUT reading the body is a framing boundary.

    The unread bytes would otherwise be parsed as the next request line.
    """
    for path, headers, code in (
            ("/secretprefix/app/api", {}, 401),           # no credentials
            ("/not-secret/app/api", {}, 404),             # wrong prefix
            ("/secretprefix/nosuchapp/api", _auth(), 404),  # unknown app
            ("/secretprefix/", _auth(), 405),             # landing, wrong method
    ):
        conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        try:
            conn.request("POST", path, body=b'{"n":1}', headers=headers)
            response = conn.getresponse()
            assert response.status == code, (path, response.status)
            assert response.headers.get("Connection") == "close", path
            assert response.will_close is True, path
            assert response.read() == b""
            assert conn.sock is None, path   # http.client dropped the socket
        finally:
            conn.close()

    # The oversized-body rejection closes for the same reason.
    proxy.MAX_REQUEST_BODY = 4
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        conn.request("POST", "/secretprefix/app/api", body=b"12345",
                     headers=_auth())
        response = conn.getresponse()
        assert response.status == 413
        assert response.will_close is True
        response.read()
    finally:
        conn.close()
        proxy.MAX_REQUEST_BODY = 8 * 1024 * 1024

    # One rule for the whole rejection surface: a rejection closes even with
    # no body to strand, so nothing depends on reading the framing right.
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        conn.request("GET", "/not-secret/app/")
        response = conn.getresponse()
        assert response.status == 404
        assert response.will_close is True
        response.read()
    finally:
        conn.close()

    # A proxied answer still keeps the connection.
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        conn.request("GET", "/secretprefix/app/page", headers=_auth())
        response = conn.getresponse()
        assert response.status == 200
        response.read()
        assert response.will_close is False
    finally:
        conn.close()


def test_backend_failure_is_framed_and_keeps_the_connection(gateway):
    """The 502 answers AFTER the body was read and carries Content-Length.

    Nothing in the proxy is delimited by close, so this reply is reusable too.
    """
    proxy.BACKENDS["dead"] = ("127.0.0.1", 9)   # nothing listens there
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        conn.request("POST", "/secretprefix/dead/api", body=b'{"n":1}',
                     headers=_auth())
        response = conn.getresponse()
        assert response.status == 502
        assert int(response.headers["Content-Length"]) == len(response.read())
        assert response.will_close is False
        sock = conn.sock
        conn.request("POST", "/secretprefix/app/api", body=b'{"n":2}',
                     headers=_auth())
        after = conn.getresponse()
        assert (after.status, after.read()) == (200, b"ok")
        assert conn.sock is sock
    finally:
        conn.close()
        proxy.BACKENDS.pop("dead", None)


def _raw_request(port, method, path, *, headers, length, body):
    """Send a hand-framed request so Content-Length can be malformed."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest(method, path, skip_accept_encoding=True)
    for key, value in headers.items():
        conn.putheader(key, value)
    conn.putheader("Content-Length", length)
    conn.endheaders(body)
    return conn


def test_an_answer_that_never_reads_the_body_closes(gateway):
    """The proxy's OWN answers read nothing, so a declared body strands.

    Root, the landing page and the trailing-slash redirect all reply without
    touching a backend. On a kept-alive connection the unread bytes would be
    parsed as the next request line, so these must close whenever a body was
    declared -- and only then.
    """
    smuggled = b"GET /secretprefix/app/ HTTP/1.1\r\nHost: x\r\n\r\n"
    for method, path, headers, code in (
            ("GET", "/", {}, 200),                        # bare root
            ("GET", "/secretprefix/", _auth(), 200),      # landing page
            ("POST", "/secretprefix/app", _auth(), 301),  # trailing slash
    ):
        conn = _raw_request(gateway, method, path, headers=headers,
                            length=str(len(smuggled)), body=smuggled)
        try:
            response = conn.getresponse()
            assert response.status == code, (path, response.status)
            response.read()
            assert response.will_close is True, path
        finally:
            conn.close()

    # Without a body there is nothing to strand, so the same answers stay.
    for method, path, headers, code in (
            ("GET", "/", {}, 200),
            ("GET", "/secretprefix/", _auth(), 200),
            ("GET", "/secretprefix/app", _auth(), 301),
    ):
        code_got, _headers, _body = _request(gateway, method, path,
                                             headers=headers)
        assert code_got == code, (path, code_got)


def test_the_viewers_308_leaves_a_body_it_will_not_read_and_closes(viewer_gateway):
    """The viewer's 308 reads a body as _proxy would. A body _proxy refuses (a Transfer-Encoding, two lengths,
    a length of anything but digits, or one above MAX_REQUEST_BODY) stays unread, so the 308 closes, and the unread
    bytes, here a whole request, never reach a backend as the next one."""
    smuggled = (b"GET /secretprefix/isa/page HTTP/1.1\r\nHost: x\r\nAuthorization: "     # served if it were parsed
                + _auth()["Authorization"].encode() + b"\r\n\r\n")
    size = str(len(smuggled))
    for headers, length in (({"Transfer-Encoding": "chunked"}, size), ({"Content-Length": size}, size),
                            ({}, "+" + size), ({}, str(proxy.MAX_REQUEST_BODY + 1))):
        conn = _raw_request(viewer_gateway, "POST", "/secretprefix/viewer/api/decode", headers={**_auth(), **headers},
                            length=length, body=smuggled)
        try:
            response = conn.getresponse()
            response.read()
            assert (response.status, response.will_close) == (308, True), (headers, length)
        finally:
            conn.close()
    assert _Backend.seen == []


def test_a_content_length_no_other_parser_accepts_is_refused(gateway):
    """Only plain digits count. int() reads '-1' as bodyless and '+5' as 5.

    A length the proxy and an upstream disagree about is exactly how a body
    becomes the next request, so anything but digits closes or 400s.
    """
    # '-1' is not a body to int(), so the redirect would have been reusable.
    conn = _raw_request(gateway, "POST", "/secretprefix/app",
                        headers=_auth(), length="-1", body=b"")
    try:
        response = conn.getresponse()
        assert response.status == 301
        response.read()
        assert response.will_close is True
    finally:
        conn.close()

    # Surrounding whitespace is NOT one of these: the header parser strips it
    # before any of this code sees the value, exactly as every HTTP parser
    # does, so " 5 " is a plain 5 and is forwarded normally.
    code, _headers, _body = _request(
        gateway, "POST", "/secretprefix/app/api", headers=_auth(), body=b"12345")
    assert code == 200

    before = len(_Backend.seen)
    for bad in ("+5", "1_0", "5.0", "0x5"):
        conn = _raw_request(gateway, "POST", "/secretprefix/app/api",
                            headers=_auth(), length=bad, body=b"12345")
        try:
            response = conn.getresponse()
            assert response.status == 400, (bad, response.status)
            assert response.will_close is True, bad
            response.read()
        finally:
            conn.close()
    assert len(_Backend.seen) == before   # none of them reached the backend


def test_bodyless_statuses_are_not_given_a_length(gateway):
    """204 and 304 carry no body by definition and must not claim one.

    A 304's metadata describes the 200 it stands in for, so 'Content-Length:
    0' misdescribes it. They stay self-delimiting, so the connection lives on.
    """
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    try:
        for path, code in (("/no-content", 204), ("/not-modified", 304)):
            conn.request("GET", "/secretprefix/app" + path, headers=_auth())
            response = conn.getresponse()
            assert response.status == code
            assert response.headers.get("Content-Length") is None, code
            assert response.read() == b""
            assert response.will_close is False, code
        conn.request("GET", "/secretprefix/app/page", headers=_auth())
        after = conn.getresponse()
        assert after.status == 200 and b"<title>x</title>" in after.read()
    finally:
        conn.close()


def test_an_idle_connection_does_not_hold_a_thread(gateway):
    """Keep-alive costs one handler thread per connection while it waits.

    A client that completes TLS and then idles (or dribbles its headers) must
    not pin that thread for the whole transfer deadline, so the wait for a
    request runs on the much shorter idle timeout.
    """
    real = proxy.IDLE_TIMEOUT
    proxy.IDLE_TIMEOUT = 0.3      # the same knob, small enough to observe
    try:
        conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        conn.request("GET", "/secretprefix/app/page", headers=_auth())
        first = conn.getresponse()
        assert first.status == 200
        first.read()
        assert first.will_close is False       # the server offered reuse
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if conn.sock.recv(1, socket.MSG_PEEK) == b"":
                break                          # the server hung up on idle
            time.sleep(0.1)
        else:
            raise AssertionError("idle connection was never dropped")
        conn.close()
    finally:
        proxy.IDLE_TIMEOUT = real


def test_a_backend_interim_response_is_a_502_and_closes(gateway):
    """A 1xx from the backend cannot be followed by http.client: the real
    answer is lost. Forwarding the 103 as the whole exchange (with a
    Content-Length no 1xx may carry) was wrong; it is a backend failure."""
    conn = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
    conn.request("GET", "/secretprefix/app/early-hints", headers=_auth())
    r = conn.getresponse()
    body = r.read()
    assert r.status == 502, (r.status, body)
    assert b"interim 103" in body
    assert r.will_close is True
    conn.close()


def test_the_connection_cap_closes_the_excess_at_accept(gateway, monkeypatch):
    """Above MAX_CONNECTIONS a new connection is closed before any request is
    read, once its short wait for a slot has passed; releasing one slot admits
    the next. Positive control: with the semaphore widened again the same
    connection count is served."""
    monkeypatch.setattr(proxy, "_ACCEPT_WAIT_S", 0.2)    # shorter than a second, after which a kept one is evicted
    cap = proxy.GatewayServer._slots
    proxy.GatewayServer._slots = threading.BoundedSemaphore(2)
    try:
        held = []
        for _ in range(2):
            c = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
            c.request("GET", "/secretprefix/app/page", headers=_auth())
            r = c.getresponse(); r.read()
            assert r.status == 200 and r.will_close is False
            held.append(c)                       # kept alive: slots stay taken
        extra = socket.create_connection(("127.0.0.1", gateway), timeout=5)
        extra.settimeout(3)
        assert extra.recv(1) == b"", "the third connection must be closed at accept"
        extra.close()
        held[0].close()
        time.sleep(0.2)                          # the handler notices the close
        c = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        c.request("GET", "/secretprefix/app/page", headers=_auth())
        r = c.getresponse(); r.read()
        assert r.status == 200, "a freed slot admits the next connection"
        c.close(); held[1].close()
    finally:
        proxy.GatewayServer._slots = cap
    # positive control: the same third connection is served under the real cap
    held = []
    for _ in range(3):
        c = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        c.request("GET", "/secretprefix/app/page", headers=_auth())
        r = c.getresponse(); r.read()
        assert r.status == 200
        held.append(c)
    for c in held:
        c.close()


def test_one_address_cannot_take_every_connection_slot(gateway, monkeypatch):
    """Past GW_MAX_PER_ADDRESS connections from one address, its next connection is closed at accept,
    the way the global cap closes one, and closing one admits the next. Loopback is exempt,
    because behind Tailscale Funnel every client arrives from 127.0.0.1."""
    monkeypatch.setattr(proxy, "MAX_PER_ADDRESS", 2, raising=False)
    monkeypatch.setattr(proxy, "_ACCEPT_WAIT_S", 0.2)    # shorter than a second, after which a kept one is evicted
    accept = proxy.GatewayServer.get_request
    remote = {"on": True}

    def get_request(self):
        sock, addr = accept(self)
        return sock, (("203.0.113.5", addr[1]) if remote["on"] else addr)
    monkeypatch.setattr(proxy.GatewayServer, "get_request", get_request)

    def held_connection():
        c = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        c.request("GET", "/secretprefix/app/page", headers=_auth())
        r = c.getresponse(); r.read()
        assert r.status == 200 and r.will_close is False
        return c
    held = [held_connection() for _ in range(2)]
    extra = socket.create_connection(("127.0.0.1", gateway), timeout=5)
    extra.settimeout(3)
    assert extra.recv(1) == b"", "the address's third connection must be closed at accept"
    extra.close()
    held.pop().close()
    time.sleep(0.2)                              # the handler notices the close
    held.append(held_connection())               # a freed place admits the next connection
    remote["on"] = False                         # loopback: no per-address cap
    held += [held_connection() for _ in range(3)]
    for c in held:
        c.close()
    time.sleep(0.2)
    assert proxy.GatewayServer._per_address == {}, "every closed connection gives its place back"


# past a cap, a new connection waits briefly for a place, and an idle connection is closed to make one. Each
# case below takes the gateway's port and the slots it was given; test_kg_edge_parity.py runs them against kg-edge too.

def _client(port, tls=None):
    if tls is None:
        return http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    return http.client.HTTPSConnection("127.0.0.1", port, timeout=5, context=tls)


def _get(conn) -> int:
    conn.request("GET", "/secretprefix/app/page", headers=_auth())
    answer = conn.getresponse()
    answer.read()
    return answer.status


def _kept_alive(port, tls=None):
    """A signed-in client's connection, kept alive after one request."""
    conn = _client(port, tls)
    assert _get(conn) == 200
    return conn


def _closed_by_gateway(sock) -> bool:
    sock.settimeout(5)
    try:
        return sock.recv(1) == b""
    except ConnectionResetError:
        return True
    except TimeoutError:
        return False


def _a_silent_connection_is_evicted_before_a_kept_alive_one(port, tls=None):
    """Two slots, one held by a signed-in client's kept-alive connection and one by a connection that has sent nothing
    for a second (a browser's preconnect, a scanner, or one stalled before its TLS handshake): a new client is served,
    and the gateway closed the silent connection for it, never the signed-in one."""
    kept = _kept_alive(port, tls)
    silent = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        time.sleep(1.2)
        assert _get(_client(port, tls)) == 200
        assert _closed_by_gateway(silent), "the silent connection made the room"
        assert _get(kept) == 200
    finally:
        silent.close()
        kept.close()


def _a_new_connection_waits_for_the_slot_a_leaving_client_frees(port, tls=None):
    """One slot, held by a client still sending its request, which is never evicted: a new client is not closed at
    once, but waits, and is served when that client leaves 0.3 s later."""
    busy = socket.create_connection(("127.0.0.1", port), timeout=5)
    try:
        busy.sendall(b"GET /secretprefix/app/page HTTP/1.1\r\nHost: x\r\n")
        time.sleep(0.2)
        threading.Timer(0.3, busy.close).start()
        start = time.monotonic()
        assert _get(_client(port, tls)) == 200
        assert time.monotonic() - start < 1.5
    finally:
        busy.close()


def _a_kept_alive_connection_sending_its_next_request_is_not_evicted(port, tls=None):
    """Two slots, held by two kept-alive connections idle for a second, the older of which then starts its next
    request: it is idle no more, so a new client gets the other one's slot and is served, and the older one's
    request is answered."""
    older, newer = _kept_alive(port, tls), _kept_alive(port, tls)
    try:
        time.sleep(1.2)
        older.sock.sendall(b"GET /secretprefix/app/page HTTP/1.1\r\nHost: x\r\n")
        time.sleep(0.1)
        assert _get(_client(port, tls)) == 200
        assert _closed_by_gateway(newer.sock), "the idle connection made the room"
        older.sock.sendall(f"Authorization: {_auth()['Authorization']}\r\n\r\n".encode())
        assert _read_until(older.sock, b"\r\n\r\n").startswith(b"HTTP/1.1 200 ")
    finally:
        older.close()
        newer.close()


# name -> (the gateway's slots, the case)
_CAP_CASES = {
    "silent-first": (2, _a_silent_connection_is_evicted_before_a_kept_alive_one),
    "wait": (1, _a_new_connection_waits_for_the_slot_a_leaving_client_frees),
    "half-sent": (2, _a_kept_alive_connection_sending_its_next_request_is_not_evicted),
}


@pytest.mark.parametrize("case", sorted(_CAP_CASES))
def test_past_the_cap_a_new_connection_waits_and_an_idle_one_makes_room(gateway, monkeypatch, case):
    slots, check = _CAP_CASES[case]
    monkeypatch.setattr(proxy.GatewayServer, "_slots", threading.BoundedSemaphore(slots))
    check(gateway)


def test_a_connection_stalled_before_its_tls_handshake_is_evicted_first(tls_gateway, monkeypatch):
    monkeypatch.setattr(proxy.GatewayServer, "_slots", threading.BoundedSemaphore(2))
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
    _a_silent_connection_is_evicted_before_a_kept_alive_one(tls_gateway, client)


def _closed_line(total, address, cap=2, per_address=1):
    """The gateway's log line for ``total`` and ``address`` connections closed at accept by each cap."""
    return (f"gateway: new connections closed at accept since the last such line: {total} at the cap of "
            f"{cap} in all (GW_MAX_CONNECTIONS) and {address} at the cap of {per_address} from one address "
            f"(GW_MAX_PER_ADDRESS)")


def test_connections_closed_at_accept_are_counted_by_cap_in_a_line_at_most_once_an_interval(
        gateway, monkeypatch, capsys):
    """A connection closed at accept is counted by the cap that closed it, and a log line says how many each
    cap closed, never from where. The first close after a quiet interval (a minute; here 1.5 s) is written at
    once; the closes after it wait until an interval has passed since that line and go out together; a close
    just after that line waits a whole interval again; and nothing is written while nothing is closed."""
    interval = 1.5
    monkeypatch.setattr(proxy, "_CLOSED_LOG_S", interval, raising=False)
    monkeypatch.setattr(proxy, "_ACCEPT_WAIT_S", 0.05)  # each close comes after this wait for a place
    monkeypatch.setattr(proxy, "MAX_CONNECTIONS", 2)
    monkeypatch.setattr(proxy, "MAX_PER_ADDRESS", 1)
    monkeypatch.setattr(proxy.GatewayServer, "_slots", threading.BoundedSemaphore(2))
    accept = proxy.GatewayServer.get_request
    remote = {"on": True}

    def get_request(self):
        sock, addr = accept(self)
        return sock, (("203.0.113.5", addr[1]) if remote["on"] else addr)
    monkeypatch.setattr(proxy.GatewayServer, "get_request", get_request)

    def connect(from_remote, served):
        remote["on"] = from_remote
        if served:                                   # active partial request, so it keeps its slot
            s = socket.create_connection(("127.0.0.1", gateway), timeout=5)
            s.sendall(b"GET /secretprefix/app/page HTTP/1.1\r\nHost: gw\r\n")
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if from_remote and proxy.GatewayServer._per_address.get("203.0.113.5", 0) >= 1:
                    break
                if not from_remote and proxy.GatewayServer._slots._value == 0:
                    break
                time.sleep(0.01)
            return s
        with socket.create_connection(("127.0.0.1", gateway), timeout=5) as s:
            s.settimeout(3)
            assert s.recv(1) == b"", "closed at accept"

    def lines(until):
        """The gateway's lines about closes at accept, as soon as one comes, or [] when none came by the
        monotonic time ``until``."""
        while time.monotonic() < until:
            err = capsys.readouterr().err
            assert "203.0.113.5" not in err
            got = [line for line in err.splitlines() if "at accept" in line]
            if got:
                return got
            time.sleep(0.02)
        return []

    # the remote address takes its one place and a loopback client the last slot, and both are kept
    held = [connect(True, served=True), connect(False, served=True)]
    start = time.monotonic()
    connect(False, served=False)                 # the first close, by the cap in all: its line at once
    assert lines(start + interval / 2) == [_closed_line(1, 0)]
    connect(True, served=False)                  # three more within the interval, one by the cap per
    connect(False, served=False)                 # address, are held back until it has passed since the
    connect(False, served=False)                 # first line, which was written after `start`
    assert lines(start + 0.9 * interval) == []
    assert lines(start + interval + 5) == [_closed_line(2, 1)]
    connect(False, served=False)                 # just after that line: a whole interval again
    assert lines(start + 1.9 * interval) == []
    assert lines(start + 2 * interval + 5) == [_closed_line(1, 0)]
    quiet = time.monotonic()                     # nothing closed for an interval: nothing written, and the
    assert lines(quiet + interval + 0.1) == []   # next close is written at once
    closed = time.monotonic()
    connect(False, served=False)
    assert lines(closed + interval / 2) == [_closed_line(1, 0)]
    for c in held:
        c.close()


def test_a_close_counted_after_the_gateway_closed_is_written_at_once_and_starts_no_timer(monkeypatch, capsys):
    """server_close writes the closes still waiting for their line. A thread that closed a connection at
    accept may run after it, because daemon threads are not waited for: its count is written at once, and
    no timer is left behind to fire later."""
    monkeypatch.setattr(proxy, "_CLOSED_LOG_S", 60.0, raising=False)
    server = proxy.GatewayServer(("127.0.0.1", 0), proxy.Handler)
    server._closed_at_accept("total")            # the first: written at once
    server._closed_at_accept("total")            # the next waits for the minute's timer
    assert server._closed_log is not None
    server.server_close()                        # writes it, and the timer is cancelled
    server._closed_at_accept("address")          # a rejecting thread that ran late
    assert server._closed_log is None
    caps = {"cap": proxy.MAX_CONNECTIONS, "per_address": proxy.MAX_PER_ADDRESS}
    assert [line for line in capsys.readouterr().err.splitlines() if "at accept" in line] == [
        _closed_line(1, 0, **caps), _closed_line(1, 0, **caps), _closed_line(0, 1, **caps)]

def test_a_stopped_gateway_logs_the_closes_at_accept_it_had_not_logged_yet(tmp_path):
    """systemd and stop.sh stop the gateway with SIGTERM. It leaves through main()'s finally, which writes the
    closes at accept counted since the last line, and exits 0 within moments, with a connection still open."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl not available to mint a throwaway cert")
    shutil.copy(HERE / "proxy.py", tmp_path / "proxy.py")
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1",
                    "-nodes", "-keyout", str(tmp_path / "key.pem"), "-out", str(tmp_path / "cert.pem"),
                    "-days", "1", "-subj", "/CN=127.0.0.1"], check=True, capture_output=True)
    port = _free_port()
    (tmp_path / "gateway.env").write_text(
        f"GW_PORT={port}\nGW_PREFIX=secretprefix\nGW_USER=alice\nGW_PASS=correct horse\n"
        "GW_BIND=127.0.0.1\nGW_APPS=app:127.0.0.1:9\nGW_EDGE=0\n")          # this file tests the Python gateway
    env = {k: v for k, v in os.environ.items() if not k.startswith("GW_")}
    env.update(GW_MAX_CONNECTIONS="1", PYTHONDONTWRITEBYTECODE="1")
    log = tmp_path / "gateway.log"
    with log.open("wb") as out:
        proc = subprocess.Popen([os.sys.executable, "-B", str(tmp_path / "proxy.py")], stdout=out, stderr=out,
                                env=env)
    held = None
    try:
        _until(lambda: "gateway up on" in log.read_text() or proc.poll() is not None, 15)
        assert proc.poll() is None, log.read_text()
        # one connection through its TLS handshake and sending its request holds the one slot, and is never evicted,
        # so the next two are closed at accept, each after its 2 s wait for a slot
        client = ssl.create_default_context()
        client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
        held = client.wrap_socket(socket.create_connection(("127.0.0.1", port), timeout=5))
        held.sendall(b"GET /secretprefix/ HTTP/1.1\r\n")
        for _ in range(2):
            with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                s.settimeout(5)
                assert s.recv(1) == b"", "closed at accept"
        one = _closed_line(1, 0, cap=1, per_address=1)
        _until(lambda: one in log.read_text(), 5)    # the first at once, the second due in a minute
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(10) == 0, log.read_text()
        text = log.read_text()
        assert [line for line in text.splitlines() if "at accept" in line] == [one, one]
        assert "Traceback" not in text
    finally:
        if held is not None:
            held.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _dribble(port, gap, lines):
    """Send request lines one byte at a time with `gap` seconds between bytes;
    return (closed_by_server, elapsed)."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.settimeout(5)
    t0 = time.monotonic()
    closed = False
    try:
        for line in lines:
            for b in line.encode():
                try:
                    sock.sendall(bytes([b]))
                except (BrokenPipeError, ConnectionResetError):
                    closed = True
                    break
                time.sleep(gap)
                # did the server hang up? (FIN shows as an empty peek)
                sock.setblocking(False)
                try:
                    if sock.recv(1, socket.MSG_PEEK) == b"":
                        closed = True
                except (BlockingIOError, InterruptedError):
                    pass
                except (ConnectionResetError, OSError):
                    closed = True
                finally:
                    sock.setblocking(True)
                    sock.settimeout(5)
                if closed:
                    break
            if closed:
                break
        if not closed:
            sock.sendall(b"\r\n")
            try:
                data = sock.recv(4096)
            except (ConnectionResetError, socket.timeout):
                data = b""
            closed = (data == b"")
            if not closed:
                closed = b"HTTP/1." not in data
                if not closed:
                    return ("answered", time.monotonic() - t0, data[:12])
    finally:
        sock.close()
    return ("closed", time.monotonic() - t0, b"")


def test_dribbled_headers_end_at_the_total_deadline(gateway):
    """A client sending one byte every few hundred ms never trips an
    inactivity timeout; the TOTAL header budget must still end it. Positive
    control: the same dribble is served under the real budget."""
    lines = ["GET /secretprefix/app/page HTTP/1.1\r\n",
             "Host: x\r\n", "Authorization: " + _auth()["Authorization"] + "\r\n"]
    real = proxy.HEADER_DEADLINE
    proxy.HEADER_DEADLINE = 1.0
    try:
        verdict, dt, _ = _dribble(gateway, 0.15, lines)
        assert verdict == "closed", (verdict, dt)
        assert dt < 4.0, f"the dribble was allowed to run {dt:.1f}s past a 1s budget"
    finally:
        proxy.HEADER_DEADLINE = real
    verdict, dt, head = _dribble(gateway, 0.02, lines)   # ~2 s of dribble
    assert verdict == "answered" and head.startswith(b"HTTP/1.1 200"), (verdict, dt, head)


def _read_one_response(sock):
    """Read exactly one HTTP response (headers + Content-Length body)."""
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            return buf
        buf += chunk
    head, body = buf.split(b"\r\n\r\n", 1)
    n = 0
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            n = int(line.split(b":", 1)[1].strip())
    while len(body) < n:
        chunk = sock.recv(4096)
        if not chunk:
            break
        body += chunk
    return head + b"\r\n\r\n" + body


def test_a_stray_buffered_byte_starts_the_header_budget(gateway):
    """A byte of the NEXT request already sitting in the buffered reader is
    not visible on the socket; the wait for a request must still see it and
    start the header budget, not idle out on IDLE_TIMEOUT. Positive control:
    a clean kept-alive connection is NOT cut by the header budget."""
    real = proxy.HEADER_DEADLINE
    proxy.HEADER_DEADLINE = 1.0
    try:
        req = (b"GET /secretprefix/app/page HTTP/1.1\r\nHost: x\r\n"
               + ("Authorization: " + _auth()["Authorization"]).encode() + b"\r\n\r\n")
        # the stray byte rides in the SAME write as the request
        sock = socket.create_connection(("127.0.0.1", gateway), timeout=5)
        sock.sendall(req + b"G")
        first = _read_one_response(sock)
        assert first.startswith(b"HTTP/1.1 200"), first[:40]
        t0 = time.monotonic()
        sock.settimeout(5)
        rest = sock.recv(4096)                 # blocks until the server hangs up
        dt = time.monotonic() - t0
        assert rest == b"" and dt < 4.0, f"stray byte held the slot {dt:.1f}s"
        sock.close()
        # positive control: no stray byte -> the connection outlives the budget
        sock = socket.create_connection(("127.0.0.1", gateway), timeout=5)
        sock.sendall(req)
        first = _read_one_response(sock)
        assert first.startswith(b"HTTP/1.1 200")
        time.sleep(1.6)
        sock.setblocking(False)
        try:
            peek = sock.recv(1, socket.MSG_PEEK)
            assert peek != b"", "an idle clean connection was cut by the header budget"
        except BlockingIOError:
            pass                               # still open, nothing to read
        finally:
            sock.close()
    finally:
        proxy.HEADER_DEADLINE = real


def test_unsupported_methods_do_not_reveal_the_gateway(gateway):
    code, headers, body = _request(gateway, "TRACE", "/not-secret/app/")
    assert (code, body) == (404, b"")
    assert headers["Cache-Control"] == "no-store"
    code, _headers, body = _request(
        gateway, "TRACE", "/secretprefix/app/")
    assert (code, body) == (401, b"")
    code, _headers, body = _request(
        gateway, "TRACE", "/secretprefix/app/", headers=_auth())
    assert code == 501 and body


@pytest.fixture()
def tls_gateway(tmp_path):
    """The production TLS path with a throwaway self-signed cert."""
    if shutil.which("openssl") is None:
        pytest.skip("openssl not available to mint a throwaway cert")
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
         "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(key),
         "-out", str(cert), "-days", "1", "-subj", "/CN=127.0.0.1"],
        check=True, capture_output=True)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    backend = ThreadingHTTPServer(("127.0.0.1", 0), _Backend)
    backend.daemon_threads = True
    testserve.serve(backend)

    proxy.PREFIX = "secretprefix"
    proxy.USER = "alice"
    proxy.PASS = "correct horse"
    proxy.BACKENDS = {"app": ("127.0.0.1", backend.server_address[1])}
    server = proxy.GatewayServer(("127.0.0.1", 0), proxy.Handler)
    server.ssl_context = ctx
    testserve.serve(server)
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        backend.shutdown()
        backend.server_close()


def test_stalled_handshake_does_not_block_other_clients(tls_gateway):
    # Client A connects and never starts its TLS handshake.  While it stalls,
    # client B must still complete a full TLS request: the handshake runs on
    # B's own handler thread, not the accept loop (which A would otherwise
    # wedge indefinitely — the pre-fix gateway hangs here).
    stalled = socket.create_connection(("127.0.0.1", tls_gateway), timeout=5)
    try:
        cctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        cctx.check_hostname = False
        cctx.verify_mode = ssl.CERT_NONE
        conn = http.client.HTTPSConnection(
            "127.0.0.1", tls_gateway, timeout=5, context=cctx)
        conn.request("GET", "/secretprefix/", headers=_auth())
        response = conn.getresponse()
        assert response.status == 200 and b"<h1>tools</h1>" in response.read()
        conn.close()
    finally:
        stalled.close()


def test_config_and_backend_validation(tmp_path, monkeypatch):
    env = tmp_path / "gateway.env"
    env.write_text("\n".join([
        "GW_PORT=4444", "GW_PREFIX=abcdefgh", "GW_USER=u", "GW_PASS=p",
        "GW_APPS=one:1234,two:127.0.0.1:5678", "GW_PUBLIC_IP=127.0.0.1",
    ]))
    monkeypatch.delenv("GW_APPS", raising=False)
    monkeypatch.delenv("GW_BIND", raising=False)
    proxy._configure(env)
    assert proxy.PORT == 4444
    assert proxy.BACKENDS == {"one": ("127.0.0.1", 1234),
                              "two": ("127.0.0.1", 5678)}
    for bad in ("", "bad name:1234", "x:0", "x:not-a-port", "x:1,x:2"):
        with pytest.raises(SystemExit):
            proxy._parse_backends(bad)


def test_the_upstream_wait_outlasts_the_longest_ktime(monkeypatch):
    """A ktime may run KSCOPE_KTIME_TIMEOUT_MAX_S
    (1800 s) plus the serve's 10 s kill grace; a fixed 1800 s upstream wait
    turned its answer into this proxy's bare 502.  The wait follows the same
    knob, past it by a margin, and never drops under the old 1800 s."""
    monkeypatch.delenv("KSCOPE_KTIME_TIMEOUT_MAX_S", raising=False)
    base = proxy.upstream_timeout_s()
    assert base >= 1800 + proxy.KTIME_REPLY_GRACE_S + 60, base
    assert proxy._UPSTREAM_TIMEOUT_S == base
    monkeypatch.setenv("KSCOPE_KTIME_TIMEOUT_MAX_S", "3600")
    assert proxy.upstream_timeout_s() >= 3600 + proxy.KTIME_REPLY_GRACE_S + 60
    monkeypatch.setenv("KSCOPE_KTIME_TIMEOUT_MAX_S", "60")       # never lower
    assert proxy.upstream_timeout_s() >= 1800
    monkeypatch.setenv("KSCOPE_KTIME_TIMEOUT_MAX_S", "junk")
    assert proxy.upstream_timeout_s() == base


@pytest.mark.parametrize("method", ["POST", "OPTIONS", "PUT", "PATCH", "DELETE"])
def test_supported_methods_forward_their_body_and_path(gateway, monkeypatch, method):
    monkeypatch.setattr(_Backend, "do_" + method, _Backend.do_POST, raising=False)
    status, headers, data = _request(
        gateway, method, "/secretprefix/app/operation?q=1", headers=_auth(), body=b"payload")
    assert (status, data, headers["Content-Length"]) == (200, b"ok", "2")
    seen_method, path, _headers, body = _Backend.seen[-1]
    assert (seen_method, path, body) == (method, "/operation?q=1", b"payload")


def test_repeated_backend_response_headers_survive_framing(gateway):
    status, headers, data = _request(
        gateway, "GET", "/secretprefix/app/cookies", headers=_auth())
    assert (status, data) == (200, b"ok")
    assert headers.get_all("Set-Cookie") == ["first=1; Path=/", "second=2; Path=/"]
    assert headers.get_all("Content-Length") == ["2"]


@pytest.mark.linux
@pytest.mark.parametrize("pidfile", ["owned", "foreign", "missing"])
def test_gateway_pid_discovers_only_this_checkout(tmp_path, pidfile):
    script = tmp_path / "proxy.py"
    script.write_text("import time; time.sleep(30)\n")
    managed = subprocess.Popen(["python3", str(script)], cwd=tmp_path)
    foreign = subprocess.Popen(["python3", "-c", "import time; time.sleep(30)"])
    try:
        # Wait for Python's exec, so /proc/cmdline and pgrep describe the child.
        deadline = time.monotonic() + 5
        while str(script).encode() not in Path(f"/proc/{managed.pid}/cmdline").read_bytes():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        state = tmp_path / "gateway.pid"
        if pidfile != "missing":
            state.write_text(str(managed.pid if pidfile == "owned" else foreign.pid) + "\n")
        found = subprocess.check_output(
            ["bash", "-c", 'source "$1"; PIDFILE="$2"; gateway_pid',
             "gateway-test", str(HERE / "lib.sh"), str(state)], cwd=tmp_path, text=True)
        assert found.strip() == str(managed.pid)
        managed.terminate()
        managed.wait(timeout=5)
        found = subprocess.check_output(
            ["bash", "-c", 'source "$1"; PIDFILE="$2"; gateway_pid',
             "gateway-test", str(HERE / "lib.sh"), str(state)], cwd=tmp_path, text=True)
        assert found == ""
        assert foreign.poll() is None
    finally:
        for child in (managed, foreign):
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)


def test_shared_app_parser_keeps_named_hosts_and_default_loopback():
    result = subprocess.check_output(
        ["bash", "-c", 'source "$1"; GW_APPS="viewer:8765,lineinfo:localhost:8321"; '
         'visit() { printf "%s %s %s\\n" "$1" "$2" "$3"; }; for_each_app visit',
         "gateway-test", str(HERE / "lib.sh")], text=True)
    assert result.splitlines() == ["viewer 127.0.0.1 8765", "lineinfo localhost 8321"]


# ---- GW_LINEINFO_DOOR / GW_LINEINFO_PUBLIC: the lineinfo app's /mcp stays closed ----

_MCP_SPELLINGS = (
    "/mcp", "/mcp/", "//mcp", "/./mcp", "/x/../mcp", "/%6dcp", "/%6D%63%70", "/%256dcp",
    "/%2fmcp", "/mcp?x=1", "/mcp/?profile=core", "/%6dcp?x",
    # paths that do not decode are refused too: bad UTF-8, and an encoding nested too deep
    "/%ff", "/%2525252525256dcp",
)
_FORWARDED = ("/MCP", "/mcpx", "/mcp.js", "/api/status", "/xmcp", "/")


@pytest.fixture(params=["door", "public"])
def lineinfo_gateway(request, gateway, monkeypatch):
    """The gateway with a lineinfo app on the stand-in backend and one setting on."""
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])
    monkeypatch.setattr(proxy, "LINEINFO_DOOR", request.param == "door")
    monkeypatch.setattr(proxy, "LINEINFO_PUBLIC", request.param == "public")
    return gateway, request.param


def test_lineinfo_mcp_is_refused_for_every_method_and_spelling(lineinfo_gateway):
    port, _mode = lineinfo_gateway
    for method in ("GET", "POST", "HEAD", "PUT", "DELETE", "OPTIONS"):
        body = b'{"jsonrpc":"2.0"}' if method in ("POST", "PUT") else None
        for spelling in _MCP_SPELLINGS:
            status, headers, data = _request(
                port, method, "/secretprefix/lineinfo" + spelling, headers=_auth(), body=body)
            assert (status, data, headers["Connection"]) == (403, b"", "close"), \
                (method, spelling)
    assert _Backend.seen == []


def test_lineinfo_paths_other_than_mcp_still_reach_the_backend(lineinfo_gateway):
    port, _mode = lineinfo_gateway
    for path in _FORWARDED:
        status, _headers, _data = _request(
            port, "GET", "/secretprefix/lineinfo" + path, headers=_auth())
        assert status == 200 and _Backend.seen[-1][1] == path, path
        status, _headers, data = _request(
            port, "POST", "/secretprefix/lineinfo" + path, headers=_auth(), body=b"payload")
        assert (status, data) == (200, b"ok")
        assert _Backend.seen[-1][1::2] == (path, b"payload"), path


def test_a_door_also_closes_the_mcp_it_hands_its_serve(lineinfo_gateway):
    """A self-host door hands /lineinfo/mcp to its serve as /mcp, so door mode closes that path
    too; for a public serve started here it is an ordinary page path."""
    port, mode = lineinfo_gateway
    for spelling in ("/lineinfo/mcp", "/lineinfo/%6dcp", "/lineinfo//mcp/", "//lineinfo/mcp"):
        status, _headers, _data = _request(
            port, "GET", "/secretprefix/lineinfo" + spelling, headers=_auth())
        assert status == (403 if mode == "door" else 200), spelling


def test_a_door_gets_the_browsers_cookie_and_host(lineinfo_gateway):
    """The door signs in with its own cookie and checks a cookie request's Origin against
    https://<Host>, so door mode forwards both; every other app still gets neither."""
    port, mode = lineinfo_gateway
    headers = {**_auth(), "Cookie": "kg_session=abc", "Host": "gw.example:45678"}
    for app in ("lineinfo", "app"):
        status, _h, _d = _request(port, "GET", f"/secretprefix/{app}/page", headers=headers)
        assert status == 200
        seen = _Backend.seen[-1][2]
        if app == "lineinfo" and mode == "door":
            assert (seen.get("Cookie"), seen["Host"]) == ("kg_session=abc", "gw.example:45678")
        else:
            assert "Cookie" not in seen and seen["Host"].startswith("127.0.0.1:")
        assert "Authorization" not in seen


def test_only_the_lineinfo_app_gets_the_operators_signed_identity(lineinfo_gateway):
    """The gateway signs who the Basic client is only for the lineinfo app, the serve that checks it. Any other app,
    which may not be the operator's own, gets no actor header it could keep and replay to KernelScope within the
    signature's 5 minutes."""
    port, _mode = lineinfo_gateway
    signed = _ACTOR - {"authorization"}
    for app, want in (("lineinfo", signed), ("app", set())):
        assert _request(port, "GET", f"/secretprefix/{app}/page", headers=_auth())[0] == 200, app
        assert {k.lower() for k in _Backend.seen[-1][2]} & _ACTOR == want, app


def test_mcp_stays_open_with_both_settings_off_and_on_other_apps(gateway, monkeypatch):
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])
    status, _h, _d = _request(gateway, "GET", "/secretprefix/lineinfo/mcp", headers=_auth())
    assert status == 200 and _Backend.seen[-1][1] == "/mcp"
    monkeypatch.setattr(proxy, "LINEINFO_DOOR", True)
    status, _h, _d = _request(gateway, "GET", "/secretprefix/app/mcp", headers=_auth())
    assert status == 200 and _Backend.seen[-1][1] == "/mcp"


def test_lineinfo_settings_take_only_0_or_1(tmp_path, monkeypatch):
    monkeypatch.delenv("GW_APPS", raising=False)
    monkeypatch.delenv("GW_BIND", raising=False)
    base = ["GW_PORT=4444", "GW_PREFIX=abcdefgh", "GW_USER=u", "GW_PASS=p",
            "GW_APPS=lineinfo:8321"]
    env = tmp_path / "gateway.env"
    for door, public, want in (("", "", (False, False)), ("1", "0", (True, False)),
                               ("0", "1", (False, True))):
        env.write_text("\n".join(base + [f"GW_LINEINFO_DOOR={door}",
                                         f"GW_LINEINFO_PUBLIC={public}"]))
        proxy._configure(env)
        assert (proxy.LINEINFO_DOOR, proxy.LINEINFO_PUBLIC) == want
    for bad in ("yes", "true", "2", " 1x"):
        env.write_text("\n".join(base + [f"GW_LINEINFO_DOOR={bad}"]))
        with pytest.raises(SystemExit, match="GW_LINEINFO_DOOR"):
            proxy._configure(env)
    proxy.LINEINFO_DOOR = proxy.LINEINFO_PUBLIC = False


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _free_ports(count: int) -> list:
    """``count`` loopback port numbers that were free a moment ago, all different, because each stays bound until
    every number is read. A server still has to bind its own, so another socket can take one first."""
    socks = [socket.socket() for _ in range(count)]
    try:
        for s in socks:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in socks]
    finally:
        for s in socks:
            s.close()


@pytest.fixture()
def dead_port():
    """A loopback port that refuses every connection for the whole test, for a backend that is down. A socket
    bound to it and never listening holds it, so no other socket on the box can take it, as one could take a
    _free_port() number while the test still counts on the refusal."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        yield s.getsockname()[1]


@pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "curl", "openssl", "ss")),
                    reason="needs bash, curl, openssl and ss")
def test_start_sh_in_door_mode_proxies_a_door_that_is_down_and_starts_the_gateway(tmp_path, dead_port):
    """start.sh with GW_LINEINFO_DOOR=1 never launches or refuses the lineinfo backend: with
    nothing on the door's port it says so in one line, still starts the gateway, and that
    gateway refuses the lineinfo /mcp. Mechanism: a copy of the gateway directory with a
    throwaway cert, run for real on loopback, then stopped by its pid file."""
    gw = tmp_path / "a" / "b" / "gateway"
    gw.mkdir(parents=True)
    for name in ("proxy.py", "start.sh", "stop.sh", "lib.sh"):
        shutil.copy2(HERE / name, gw / name)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
         "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(gw / "key.pem"),
         "-out", str(gw / "cert.pem"), "-days", "1", "-subj", "/CN=127.0.0.1"],
        check=True, capture_output=True)
    gw_port, door_port = _free_port(), dead_port
    (gw / "gateway.env").write_text("\n".join([
        f"GW_PORT={gw_port}", "GW_PREFIX=secretprefix", "GW_USER=alice",
        "GW_PASS=correct horse", "GW_PUBLIC_IP=127.0.0.1",
        f"GW_APPS=lineinfo:{door_port}", "GW_LINEINFO_DOOR=1", "GW_EDGE=0", ""]))
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "GW_BIND": "127.0.0.1"}
    try:
        out = subprocess.run(["bash", str(gw / "start.sh")], env=env, capture_output=True,
                             text=True, timeout=30)
        assert out.returncode == 0, out.stdout + out.stderr
        door_lines = [ln for ln in out.stdout.splitlines() if ln.startswith("lineinfo")]
        assert door_lines == [f"lineinfo: proxying the self-host door at 127.0.0.1:{door_port} "
                              "as is, but nothing answers there yet (run "
                              "cudaexplorer start to start it)"]
        assert "refusing" not in out.stderr and "started gateway" in out.stdout
        ctx = ssl._create_unverified_context()
        for path, want in (("/secretprefix/lineinfo/%6dcp/", 403),
                           ("/secretprefix/lineinfo/page", 502)):
            conn = http.client.HTTPSConnection("127.0.0.1", gw_port, timeout=5, context=ctx)
            conn.request("POST", path, body=b"{}", headers=_auth())
            assert conn.getresponse().status == want, path
            conn.close()
    finally:
        subprocess.run(["bash", str(gw / "stop.sh")], env=env, capture_output=True, timeout=30)


@pytest.mark.skipif(not shutil.which("curl") or not shutil.which("bash"),
                    reason="needs curl and bash")
def test_the_door_note_says_when_the_door_answers(gateway):
    """lib.sh's one line for a door that is up; it never fails, up or down."""
    port = proxy.BACKENDS["app"][1]
    out = subprocess.run(
        ["bash", "-c", 'source "$1"; lineinfo_door_note 127.0.0.1 "$2"',
         "gateway-test", str(HERE / "lib.sh"), str(port)],
        capture_output=True, text=True, check=True, timeout=20)
    assert out.stdout == f"lineinfo: proxying the self-host door at 127.0.0.1:{port} as is\n"


_STUB_SERVE = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
here = os.path.dirname(os.path.abspath(sys.argv[0]))
argv = sys.argv[1:]
host, port = argv[argv.index("--host") + 1], int(argv[argv.index("--port") + 1])
with open(os.path.join(here, "seen.json"), "w") as f:
    json.dump({"pid": os.getpid(),
               "env": {k: v for k, v in os.environ.items() if k.startswith("KSCOPE_")}}, f)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"execution": {"nvcc_flags": {"policy": "safe"}}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

HTTPServer((host, port), H).serve_forever()
'''


@pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "curl", "openssl", "ss")),
                    reason="needs bash, curl, openssl and ss")
@pytest.mark.parametrize("public", ["0", "1"])
def test_start_sh_hands_a_public_lineinfo_kscope_public_and_no_local_actor(tmp_path, public):
    """GW_LINEINFO_PUBLIC=1 launches the lineinfo serve with KSCOPE_PUBLIC=1, and neither setting names a
    local owner: KSCOPE_LOCAL_ACTOR is not set (a public serve drops even the caller's) and the admins are the
    gateway login alone. Mechanism: start.sh
    runs for real from a copy whose checkout has a stand-in serve that records its environment."""
    root = tmp_path / "root"
    gw = root / "studio" / "gateway"
    gw.mkdir(parents=True)
    (root / "studio" / "kernelscope").mkdir()
    venv_bin = root / "studio" / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "stub_serve.py").write_text(_STUB_SERVE)
    (venv_bin / "python").write_text(
        '#!/bin/bash\nexec python3 "$(dirname "$0")/stub_serve.py" "$@"\n')
    (venv_bin / "python").chmod(0o755)
    for name in ("proxy.py", "start.sh", "stop.sh", "lib.sh"):
        shutil.copy2(HERE / name, gw / name)
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt",
         "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", str(gw / "key.pem"),
         "-out", str(gw / "cert.pem"), "-days", "1", "-subj", "/CN=127.0.0.1"],
        check=True, capture_output=True)
    gw_port, serve_port = _free_ports(2)
    (gw / "gateway.env").write_text("\n".join([
        f"GW_PORT={gw_port}", "GW_PREFIX=secretprefix", "GW_USER=alice",
        "GW_PASS=correct horse", "GW_PUBLIC_IP=127.0.0.1",
        f"GW_APPS=lineinfo:{serve_port}", f"GW_LINEINFO_PUBLIC={public}", "GW_EDGE=0", ""]))
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "GW_BIND": "127.0.0.1"}
    if public == "1":
        # a public serve drops a local owner its caller exported too, so no loopback request is that person's
        env["KSCOPE_LOCAL_ACTOR"] = "human:alice"
    seen_file = venv_bin / "seen.json"
    log = tmp_path / "start.out"
    try:
        # A file, not a pipe: the launched serve's and-list subshell keeps start.sh's stdout
        # open while the serve runs, so a pipe would not reach EOF.
        with log.open("w") as f:
            rc = subprocess.run(["bash", str(gw / "start.sh")], env=env, stdout=f,
                                stderr=subprocess.STDOUT, timeout=30).returncode
        assert rc == 0, log.read_text()
        assert "started lineinfo" in log.read_text()
        seen = json.loads(seen_file.read_text())["env"]
        assert seen["KSCOPE_ACTOR_KEY"] == "correct horse"
        assert "KSCOPE_LOCAL_ACTOR" not in seen
        if public == "1":
            assert seen.get("KSCOPE_PUBLIC") == "1"
        else:
            assert "KSCOPE_PUBLIC" not in seen and seen.get("KSCOPE_ADMINS") == "alice"
    finally:
        subprocess.run(["bash", str(gw / "stop.sh"), "--all"], env=env, capture_output=True,
                       timeout=30)
        if seen_file.exists():
            # stop.sh --all stops a serve this checkout owns; this catches one it missed,
            # checked by its command line so a reused pid is never signalled.
            pid = json.loads(seen_file.read_text())["pid"]
            try:
                if b"stub_serve.py" in Path(f"/proc/{pid}/cmdline").read_bytes():
                    os.kill(pid, signal.SIGTERM)
            except (FileNotFoundError, ProcessLookupError):
                pass


def test_a_copy_of_the_example_config_does_not_start(tmp_path):
    """gateway.env.example holds no secret values, so a gateway configured by copying it refuses to start
    rather than serve behind a login that every reader of the repository knows."""
    env = tmp_path / "gateway.env"
    shutil.copy(HERE / "gateway.env.example", env)
    with pytest.raises(SystemExit, match="missing required values: GW_PREFIX, GW_USER, GW_PASS"):
        proxy._configure(env)


@pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "openssl")), reason="needs bash and openssl")
def test_setup_refuses_a_blank_copy_and_names_the_old_example_values(tmp_path):
    """setup.sh over an existing gateway.env refuses a copy of the blank example, with the way out. One that still
    holds the values the example used to ship is kept, because a running gateway must not stop at its next
    restart, but setup.sh names those values loudly."""
    gw = tmp_path / "gw"
    gw.mkdir()
    for name in ("setup.sh", "lib.sh"):
        shutil.copy2(HERE / name, gw / name)
    shutil.copy(HERE / "gateway.env.example", gw / "gateway.env")

    def run():
        return subprocess.run(["bash", str(gw / "setup.sh")], cwd=gw, capture_output=True, text=True, timeout=60)
    blank = run()
    assert blank.returncode != 0 and "--force" in blank.stderr, (blank.returncode, blank.stdout, blank.stderr)
    # lib.sh keeps its own copy of the list proxy.py warns by: each key must be named
    (gw / "gateway.env").write_text("GW_PORT=45678\nGW_PUBLIC_IP=127.0.0.1\n" + "".join(
        f"{key}={value}\n" for key, value in proxy.OLD_EXAMPLE_VALUES.items()))
    (gw / "gateway.env").chmod(0o600)                   # the example's copy kept its 644, which setup.sh refuses
    old = run()
    assert old.returncode == 0, (old.stdout, old.stderr)
    warned = [line for line in old.stderr.splitlines() if line.startswith("WARNING")]
    assert warned and all(key in warned[0] for key in proxy.OLD_EXAMPLE_VALUES), old.stderr


def test_the_proxy_warns_of_the_old_example_values(tmp_path, capsys):
    """An installed gateway runs proxy.py with no start.sh, so proxy.py itself says loudly that its gateway.env holds
    a value the example used to ship. It only warns: the gateway still starts."""
    env = tmp_path / "gateway.env"
    env.write_text("GW_PORT=45678\nGW_PREFIX=deadbeefcafe0123456789ab\nGW_USER=someone\n"
                   "GW_PASS=some-generated-password\n")
    proxy._warn_example_values(proxy._load_env(env))
    err = capsys.readouterr().err
    assert "WARNING" in err and "GW_PREFIX GW_PASS" in err and "GW_USER" not in err, err


BUNDLE_TOKEN = "5e" * 32


@pytest.mark.parametrize("door", [False, True])
def test_only_the_exact_secret_bundle_path_passes_without_credentials(gateway, monkeypatch, door):
    """A user's Modal notebook fetches the KernelBox bundle with no credentials, at the KernelScope
    server's secret path (under lineinfo/lineinfo/ when lineinfo is a door): the gateway forwards
    that one GET, unsigned. Every other path, a wrong token and the public sha256 alone included,
    answers as any other path in the prefix does without Basic auth."""
    proxy.BACKENDS["lineinfo"] = proxy.BACKENDS["app"]
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", BUNDLE_TOKEN)
    monkeypatch.setattr(proxy, "LINEINFO_DOOR", door)
    sha = "a" * 64
    name = ("/lineinfo" if door else "") + f"/kbox/bundle/{BUNDLE_TOKEN}/{sha}.tar.gz"
    code, _headers, _body = _request(gateway, "GET", "/secretprefix/lineinfo" + name)
    assert code == 200
    method, path, headers = _Backend.seen[-1]
    assert (method, path) == ("GET", name)
    assert not {k.lower() for k in headers} & {"x-kscope-actor", "x-kscope-actor-sig",
                                                 "x-kscope-actor-ts", "authorization"}
    _Backend.seen.clear()
    unknown = _request(gateway, "GET", "/secretprefix/lineinfo/no-such-path")
    assert unknown[0] == 401
    other = ("" if door else "/lineinfo") + f"/kbox/bundle/{BUNDLE_TOKEN}/{sha}.tar.gz"
    for method, path in (("GET", "/secretprefix/lineinfo" + name + "?x=1"),
                         ("GET", "/secretprefix/lineinfo" + name + "#junk"),
                         ("GET", "/secretprefix/lineinfo" + other),
                         ("GET", "/secretprefix/lineinfo" + name.replace(BUNDLE_TOKEN, "5f" * 32)),
                         ("GET", "/secretprefix/lineinfo" + name.replace(BUNDLE_TOKEN, BUNDLE_TOKEN.upper())),
                         ("GET", "/secretprefix/lineinfo" + name.replace(f"{BUNDLE_TOKEN}/", "")),
                         ("GET", "/secretprefix/lineinfo/kbox/bundle/")):
        code, headers, body = _request(gateway, method, path)
        assert (code, body, headers.get("WWW-Authenticate")) == (
            unknown[0], unknown[2], unknown[1].get("WWW-Authenticate")), (method, path)
    # another app's paths keep the gateway's own login, whatever lineinfo is
    code, headers, _body = _request(gateway, "GET", "/secretprefix/app" + name)
    assert code == 401 and headers["WWW-Authenticate"].startswith("Basic ")
    for method in ("POST", "HEAD"):
        code, _headers, _body = _request(gateway, method, "/secretprefix/lineinfo" + name)
        assert code == 401, method
    code, _headers, _body = _request(gateway, "GET", "/lineinfo" + name)
    assert code == 404
    # the install script for uv run, under the same token: that one path passes too, and nothing near it
    script = ("/lineinfo" if door else "") + f"/kbox/script/{BUNDLE_TOKEN}/{sha}/kbox_install.py"
    code, _headers, _body = _request(gateway, "GET", "/secretprefix/lineinfo" + script)
    assert code == 200 and _Backend.seen[-1][:2] == ("GET", script)
    _Backend.seen.clear()
    for path in (script.replace(BUNDLE_TOKEN, "5f" * 32), script.replace("kbox_install.py", "x.py"),
                 script + "?x=1", script.replace(f"{sha}/", "")):
        code, headers, body = _request(gateway, "GET", "/secretprefix/lineinfo" + path)
        assert (code, body) == (unknown[0], unknown[2]), path
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", "")      # no token file: no path passes
    code, _headers, _body = _request(gateway, "GET", "/secretprefix/lineinfo" + name)
    assert code == 401
    code, _headers, _body = _request(gateway, "GET", "/secretprefix/lineinfo" + script)
    assert code == 401
    assert not _Backend.seen


def test_the_bundle_token_file_must_be_this_users_alone(tmp_path):
    tok = tmp_path / "kbox-bundle-token"
    tok.write_text(BUNDLE_TOKEN + "\n")
    tok.chmod(0o600)
    assert proxy._read_bundle_token(str(tok)) == BUNDLE_TOKEN
    tok.chmod(0o640)
    with pytest.raises(SystemExit, match="mode 600") as exc:
        proxy._read_bundle_token(str(tok))
    tok.chmod(0o600)
    tok.write_text("short\n")
    with pytest.raises(SystemExit, match="64 lowercase hex") as exc2:
        proxy._read_bundle_token(str(tok))
    assert BUNDLE_TOKEN not in str(exc.value) + str(exc2.value)


@pytest.mark.parametrize("case", ["missing", "mode 640", "short"])
def test_a_bad_bundle_token_file_closes_only_the_bundle_path(gateway, tmp_path, monkeypatch, capsys, case):
    """A bad GW_KBOX_BUNDLE_TOKEN_FILE starts the gateway anyway: one stderr line names the
    setting and says the bundle path stays closed, never the token, and a bundle request needs Basic."""
    tok = tmp_path / "kbox-bundle-token"
    if case != "missing":
        tok.write_text((BUNDLE_TOKEN if case == "mode 640" else "short") + "\n")
        tok.chmod(0o640 if case == "mode 640" else 0o600)
    port = proxy.BACKENDS["app"][1]
    env = tmp_path / "gateway.env"
    env.write_text("\n".join([
        "GW_PORT=4444", "GW_PREFIX=secretprefix", "GW_USER=alice", "GW_PASS=correct horse",
        f"GW_APPS=app:{port},lineinfo:{port}", f"GW_KBOX_BUNDLE_TOKEN_FILE={tok}"]))
    monkeypatch.delenv("GW_APPS", raising=False)
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", BUNDLE_TOKEN)   # a token from before must not survive
    capsys.readouterr()
    proxy._configure(env)
    err = capsys.readouterr().err
    assert proxy.BUNDLE_TOKEN == ""
    assert err.count("\n") == 1 and "GW_KBOX_BUNDLE_TOKEN_FILE" in err and "stays closed" in err, err
    assert BUNDLE_TOKEN not in err
    code, _headers, _body = _request(
        gateway, "GET", f"/secretprefix/lineinfo/kbox/bundle/{BUNDLE_TOKEN}/{'a' * 64}.tar.gz")
    assert code == 401
    assert not _Backend.seen


@pytest.mark.parametrize("case", ["mode 600", "mode 644", "mode 660", "a link"])
def test_a_gateway_env_others_could_read_or_a_link_is_read_with_a_warning(tmp_path, capsys, case):
    """gateway.env holds the Basic password and the signing key, so the gateway says when it is not as setup.sh
    leaves it, or as a service install keeps it (_private_holder): a file its group may change or others may read, or
    a link, gets one WARNING naming the file and the fix, and nothing the file holds. It is still read, so a running
    gateway keeps serving after an update; setup.sh refuses such a file."""
    text = "GW_PORT=4444\nGW_PREFIX=secretprefix\nGW_USER=alice\nGW_PASS=correct horse\n"
    env = tmp_path / "gateway.env"
    if case == "a link":
        (tmp_path / "kept-elsewhere.env").write_text(text)
        env.symlink_to(tmp_path / "kept-elsewhere.env")
    else:
        env.write_text(text)
        env.chmod(int(case.split()[1], 8))
    capsys.readouterr()
    assert proxy._load_env(env)["GW_PASS"] == "correct horse"
    err = capsys.readouterr().err
    warned = [line for line in err.splitlines() if line.startswith("WARNING")]
    if case == "mode 600":
        assert warned == [], err
    else:
        assert len(warned) == 1 and str(env) in warned[0] and "chmod 600" in warned[0], err
    assert "correct horse" not in err


def test_a_gateway_env_that_is_a_folder_stops_the_start_naming_it(tmp_path):
    """A gateway.env that is not a regular file stops the start with one line naming it, as kg-edge's load_env does,
    and never with a traceback that names only a file descriptor."""
    env = tmp_path / "gateway.env"
    env.mkdir()
    with pytest.raises(SystemExit) as stop:
        proxy._load_env(env)
    assert str(stop.value) == f"{env} is not a regular file"


@pytest.mark.parametrize("mode, owner, me, held", [
    (0o100600, 1000, 1000, True), (0o100400, 1000, 1000, True),          # setup.sh's gateway.env and key.pem
    (0o100640, 0, 1000, True), (0o100640, 0, 0, True),                   # root's, for the gateway's group
    (0o100640, 1000, 1000, False), (0o100604, 1000, 1000, False), (0o100660, 0, 1000, False),
    (0o100644, 0, 1000, False), (0o100600, 1001, 1000, False),           # the last: another user's
    (0o010600, 1000, 1000, False),                                       # a FIFO
])
def test_a_secret_file_is_its_owners_alone_or_roots_for_the_gateways_group(mode, owner, me, held):
    assert proxy._private_holder(mode, owner, me) is held


@pytest.mark.skipif(not all(shutil.which(t) for t in ("bash", "openssl")), reason="needs bash and openssl")
@pytest.mark.parametrize("case", ["gateway.env 644", "gateway.env link", "key.pem 644", "key.pem link"])
def test_setup_refuses_a_kept_secret_file_others_could_read_or_a_link(tmp_path, case):
    """setup.sh keeps an existing gateway.env and key.pem, so it refuses one that others could read, or a link, and
    names the fix, while the gateway itself only warns about such a file and keeps serving."""
    gw = tmp_path / "gw"
    gw.mkdir()
    for name in ("setup.sh", "lib.sh"):
        shutil.copy2(HERE / name, gw / name)
    (gw / "gateway.env").write_text(
        "GW_PORT=45678\nGW_PREFIX=secretprefix\nGW_USER=alice\nGW_PASS=correct horse\nGW_PUBLIC_IP=127.0.0.1\n")

    def run():
        return subprocess.run(["bash", str(gw / "setup.sh")], cwd=gw, capture_output=True, text=True, timeout=60)
    first = run()                                       # keeps gateway.env and writes key.pem and cert.pem
    assert first.returncode == 0 and (gw / "key.pem").is_file(), (first.stdout, first.stderr)
    name, how = case.split()
    if how == "link":
        (gw / name).rename(gw / f"{name}.kept")
        (gw / name).symlink_to(gw / f"{name}.kept")
    else:
        (gw / name).chmod(0o644)
    refused = run()
    remedy = "run ./setup.sh --force" if name == "gateway.env" else "remove key.pem and cert.pem"
    assert refused.returncode == 2 and f"chmod 600 {name}" in refused.stderr and remedy in refused.stderr, (
        refused.stdout, refused.stderr)
    assert "correct horse" not in refused.stdout + refused.stderr
    if name == "key.pem":                               # the remedy it names makes a new key and keeps gateway.env
        (gw / "key.pem").unlink()
        (gw / "cert.pem").unlink()
        again = run()
        assert again.returncode == 0 and "GW_PREFIX=secretprefix" in (gw / "gateway.env").read_text(), (
            again.stdout, again.stderr)


@pytest.mark.linux
@pytest.mark.parametrize("backend", ["404", "dead"])
def test_the_right_token_with_a_wrong_digest_answers_like_an_unknown_path(gateway, monkeypatch, backend, dead_port):
    """Behind the right token, a digest the serve does not offer (its 404) or a backend that is down
    (the gateway's 502) answers exactly as an unknown path does without Basic, so only a
    bundle that exists tells the token was right."""
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", BUNDLE_TOKEN)
    proxy.BACKENDS["lineinfo"] = proxy.BACKENDS["app"] if backend == "404" else ("127.0.0.1", dead_port)
    unknown = _request(gateway, "GET", "/secretprefix/lineinfo/no-such-path")
    code, headers, body = _request(
        gateway, "GET", f"/secretprefix/lineinfo/kbox/bundle/{BUNDLE_TOKEN}/{'b' * 64}.tar.gz")
    assert (code, sorted(headers.items()), body) == (unknown[0], sorted(unknown[1].items()), unknown[2])
    if backend == "404":
        assert _Backend.seen[-1][1] == f"/kbox/bundle/{BUNDLE_TOKEN}/{'b' * 64}.tar.gz"
        # with Basic it is an ordinary signed request, and the serve's 404 is no 401 to cost the login
        code, _headers, _body = _request(
            gateway, "GET", f"/secretprefix/lineinfo/kbox/bundle/{BUNDLE_TOKEN}/{'b' * 64}.tar.gz",
            headers=_auth())
        assert code == 404 and "X-KScope-Actor" in _Backend.seen[-1][2]


def test_the_start_line_never_names_the_prefix(monkeypatch, capsys):
    """The start line lands in the journal, and the prefix is the gateway's address."""
    class Server:
        def __init__(self, *a):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    def configure():
        proxy.PREFIX, proxy.PORT, proxy.BIND, proxy.CFG = "secretprefix", 8443, "127.0.0.1", {}
    monkeypatch.setattr(proxy, "_configure", configure)
    monkeypatch.setattr(proxy, "_tls_context", lambda: None)
    monkeypatch.setattr(proxy, "GatewayServer", Server)
    monkeypatch.setattr(proxy.sys, "argv", ["proxy.py"])
    proxy.main()
    err = capsys.readouterr().err
    assert "gateway up on https://127.0.0.1:8443/" in err and "secretprefix" not in err


# ---- the one-click invite: the door's join page and a person's cookie in place of Basic ----

_JOIN = "/secretprefix/lineinfo/_kg/join"
_ACTOR = {"x-kscope-actor", "x-kscope-actor-sig", "x-kscope-actor-ts", "authorization"}


@pytest.fixture()
def door_gateway(gateway, monkeypatch):
    """The gateway with a door as its lineinfo app (on the stand-in backend) and empty join, gate and account
    tables."""
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])
    monkeypatch.setitem(proxy.BACKENDS, "viewer", proxy.BACKENDS["app"])
    monkeypatch.setattr(proxy, "LINEINFO_DOOR", True)
    monkeypatch.setattr(proxy, "_JOIN_FAILS", {}, raising=False)
    monkeypatch.setattr(proxy, "_GATE_CACHE", {}, raising=False)
    monkeypatch.setattr(proxy, "_ACCOUNT_REQUESTS", {}, raising=False)
    monkeypatch.setattr(proxy, "BIND", "0.0.0.0")     # the public case: clients have their own addresses
    # and no Funnel on this box, so the test client's 127.0.0.1 is a client's own address in the counts by address
    # (gate calls, preview asks, visitors, seats, failed joins, the body budget), though no 127.x client meets the
    # per-address connection cap
    monkeypatch.setattr(proxy, "FRONT_PEER", "")
    return gateway


def _gate_calls():
    return [s for s in _Backend.seen if s[1] == "/_kg/gate"]


def test_the_join_page_passes_without_basic_and_nothing_near_it_does(door_gateway):
    port = door_gateway
    for method in ("GET", "HEAD"):
        code, _h, _b = _request(port, method, _JOIN)
        assert code == 200 and _Backend.seen[-1][:2] == (method, "/_kg/join"), method
        assert not {k.lower() for k in _Backend.seen[-1][2]} & _ACTOR
    code, headers, body = _request(port, "POST", _JOIN, body=b'{"code": "good"}',
                                   headers={"Content-Type": "application/json"})
    assert (code, body) == (200, b"{}") and _Backend.seen[-1][3] == b'{"code": "good"}'
    assert not {k.lower() for k in _Backend.seen[-1][2]} & _ACTOR
    # the door's cookie comes back scoped to the prefix; a repeated field and another path survive
    assert headers.get_all("Set-Cookie") == [
        "kg_session=good; Path=/secretprefix/; HttpOnly; SameSite=Lax",
        "kg_note=1; Path=/secretprefix/; Secure", "kg_other=1; Path=/elsewhere"]
    _Backend.seen.clear()
    for method, path, body in (("GET", _JOIN + "?code=x", None), ("POST", _JOIN + "?x", b"{}"),
                               ("PUT", _JOIN, b"{}"), ("DELETE", _JOIN, None),
                               ("POST", _JOIN, b"x" * 4097), ("GET", _JOIN, b"body"),
                               ("GET", _JOIN + "/", None), ("GET", "/secretprefix/app/_kg/join", None)):
        code, _h, _b = _request(port, method, path, body=body)
        assert code in (400, 401, 404, 413), (method, path)
    code, _h, _b = _request(port, "GET", _JOIN + "?code=x")
    assert code == 404
    assert _Backend.seen == []


def test_the_join_page_needs_basic_without_a_door(gateway, monkeypatch):
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])
    code, _h, _b = _request(gateway, "GET", _JOIN)
    assert code == 401 and _Backend.seen == []


def test_the_eleventh_failed_join_is_429_and_never_reaches_the_door(door_gateway):
    port = door_gateway
    for i in range(10):
        code, _h, _b = _request(port, "POST", _JOIN, body=b'{"code": "bad"}')
        assert code == 403, i
    assert len(_Backend.seen) == 10
    for body in (b'{"code": "bad"}', b'{"code": "good"}'):
        code, headers, _b = _request(port, "POST", _JOIN, body=body)
        assert (code, headers["Connection"]) == (429, "close")
    assert len(_Backend.seen) == 10
    # the page itself still loads, and the window passing lets the address try again
    assert _request(port, "GET", _JOIN)[0] == 200
    proxy._JOIN_FAILS["127.0.0.1"] = [t - proxy._JOIN_FAIL_WINDOW_S
                                      for t in proxy._JOIN_FAILS["127.0.0.1"]]
    assert _request(port, "POST", _JOIN, body=b'{"code": "good"}')[0] == 200


def test_a_failed_join_counts_even_when_the_client_resets_before_the_reply(door_gateway, monkeypatch):
    port = door_gateway
    def reset_after_status(self, method, app, backend_path, sign=True):
        self.send_response(403)        # the door's refusal, then the client's connection is gone
        raise ConnectionResetError("reset by the client")
    monkeypatch.setattr(proxy.Handler, "_proxy", reset_after_status)
    with pytest.raises((http.client.HTTPException, OSError)):
        _request(port, "POST", _JOIN, body=b'{"code": "bad"}')
    assert len(proxy._JOIN_FAILS.get("127.0.0.1", ())) == 1


@pytest.mark.linux
def test_a_join_the_gateway_could_not_hand_to_the_door_uses_up_no_try(door_gateway, monkeypatch, dead_port):
    """A door that is down or restarting refuses the gateway's connection, and the gateway answers the join
    or sign-in itself with a 502. The door never saw that try, so it costs the address none of its failed
    tries, however many there are. A door that took the POST and broke off may have checked it, so that one
    counts, and so does the door's own refusal."""
    port, door = door_gateway, proxy.BACKENDS["lineinfo"]
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", ("127.0.0.1", dead_port))
    for path, body in ((_JOIN, b'{"code": "bad"}'), (_LOGIN, b'{"username": "ann", "password": "bad"}')) * 6:
        code, headers, data = _request(port, "POST", path, body=body)
        assert (code, headers["Content-Type"]) == (502, "text/plain") and b"unavailable" in data, path
    # _join gives a try back after its 502 is written, so the last one may still be on its way
    _until(lambda: proxy._JOIN_FAILS == {})
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", door)
    assert _request(port, "POST", _JOIN, body=b'{"code": "hang up"}')[0] == 502
    assert _request(port, "POST", _JOIN, body=b'{"code": "bad"}')[0] == 403
    assert len(proxy._JOIN_FAILS["127.0.0.1"]) == 2


def test_the_failed_join_table_stays_bounded(monkeypatch):
    monkeypatch.setattr(proxy, "_JOIN_FAILS", {}, raising=False)
    monkeypatch.setattr(proxy, "_JOIN_FAIL_MAX_ADDRS", 3)
    for i in range(5):
        for _ in range(20):
            proxy._join_failed(f"10.0.0.{i}")
    assert list(proxy._JOIN_FAILS) == ["10.0.0.2", "10.0.0.3", "10.0.0.4"]
    assert all(len(v) == proxy._JOIN_FAIL_LIMIT for v in proxy._JOIN_FAILS.values())


# ---- wrong Basic logins, held by the client address they come from (README.md, after the connection caps) ----

_PAGE_OF_APP = "/secretprefix/app/page"


def _naming(address) -> dict:
    """Every header a forwarder may name a client in, each naming ``address``: the gateway reads none of them."""
    return {"X-Forwarded-For": address, "Forwarded": f"for={address}", "X-Real-IP": address}


def _request_from(source, port, path, headers):
    """A GET of ``path`` through the gateway at ``port`` from the client address ``source``: its status and headers."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5, source_address=(source, 0))
    try:
        conn.request("GET", path, headers=headers)
        response = conn.getresponse()
        response.read()
        return response.status, response.headers
    finally:
        conn.close()


_PASSWORDS = itertools.count()


def _a_new_wrong_password() -> str:
    """A wrong password no try has sent before, so it counts as a new wrong try and not as a repeat, which counts once
    (_BasicTries.decide)."""
    return f"wrong {next(_PASSWORDS)}"


def _wrong_auth() -> dict:
    """The gateway's username with a new wrong password."""
    return _auth(password=_a_new_wrong_password())


def _held_for(headers, data) -> int:
    """The seconds a held login's 429 says to wait, after checking that it is the gateway's plain 429."""
    seconds = int(headers["Retry-After"])
    assert "WWW-Authenticate" not in headers and headers["Cache-Control"] == "no-store"
    assert headers["Connection"] == "close" and headers["Content-Type"] == "text/plain; charset=utf-8"
    assert data == f"Too many wrong logins from here. Try again in {seconds} second{'' if seconds == 1 else 's'}.\n".encode()
    return seconds


def test_wrong_basic_logins_sent_back_to_back_are_soon_held(door_gateway):
    """door_logins.NameTries' numbers at the gateway: from one address for one username the first three wrong
    passwords cost nothing, and from the fourth on each wrong try sets a wait before the next try, 1 s, then 2 s, and
    doubling. Wrong tries sent back to back are held by the eighth at the latest, with a 429 that says to wait no
    longer than that step's wait, before any backend. A try sent after its step's wait is compared and sets the next,
    longer one, so the test fails only when the box pauses past the wait at each of the four steps, or for an hour.
    A right login after the wait gets in and starts the count over. The waits' lengths, and a right login held in a
    wait, are test_the_wait_doubles_up_to_ten_minutes_and_an_hour_forgets_it's, on a test clock."""
    port = door_gateway
    for i in range(4):
        code, got, _b = _request(port, "GET", _PAGE_OF_APP, headers=_wrong_auth())
        assert code == 401 and got["WWW-Authenticate"].startswith("Basic "), i
    _Backend.seen.clear()
    for wait in (1, 2, 4, 8):           # the wait the try before this one set
        code, got, data = _request(port, "GET", _PAGE_OF_APP, headers=_wrong_auth())
        if code == 429:
            break
        assert code == 401, wait        # the box paused past that wait, so this try was compared and set the next
    assert code == 429, "eight wrong tries back to back, none held"
    held = _held_for(got, data)
    assert 1 <= held <= wait and _Backend.seen == []
    time.sleep(held + 0.1)              # past the wait the held try did not lengthen
    assert _request(port, "GET", _PAGE_OF_APP, headers=_auth())[0] == 200        # a right login starts it over
    for _ in range(3):
        assert _request(port, "GET", _PAGE_OF_APP, headers=_wrong_auth())[0] == 401


def test_a_wrong_password_sent_again_and_again_counts_once(door_gateway):
    """The gateway hands each try's own password to the repeat rule (_BasicTries.decide): twelve tries with one wrong
    password count once, so none is held and the right login after them gets in, where twelve different wrong
    passwords would be held by the fifth. test_wrong_basic_logins_sent_back_to_back_are_soon_held is the other half:
    different wrong passwords do count."""
    port = door_gateway
    repeat = _wrong_auth()
    for i in range(12):
        assert _request(port, "GET", _PAGE_OF_APP, headers=repeat)[0] == 401, i
    assert _request(port, "GET", _PAGE_OF_APP, headers=_auth())[0] == 200


def _at_once(n, one) -> list:
    """What ``one()`` returns in each of ``n`` threads that start it at the same moment."""
    start, said = threading.Barrier(n, timeout=10), []

    def run():
        start.wait()
        said.append(one())

    threads = [threading.Thread(target=run) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return said


@pytest.mark.linux
def test_wrong_basic_logins_sent_at_once_are_held_as_a_sequence(door_gateway, monkeypatch):
    """Ten wrong Basic logins sent at once from one address get four 401s and six 429s, as ten in a row do: the
    gateway decides each try whole, its compare included, so no try is compared before the one ahead of it is
    counted. Each compare waits, up to 0.5 s, until all ten tries are inside a compare, so a gateway that compared
    outside its lock would let all ten in at once, while this one lets them in one at a time. Its red on such a
    gateway is likely but not guaranteed: it passes there if the later tries reach the hold
    check only after the first four wrong outcomes are recorded. The wait after the fourth is made ten minutes, so no
    pause on a busy box ends it at this gateway. kg-edge's compare cannot be slowed from here, so
    state.rs's test_a_burst_of_wrong_tries_from_one_address_is_held_as_a_sequence is its form of this."""
    right_login, inside = proxy.Handler._right_login, threading.Condition()
    comparing = [0]

    def slow_right_login(user, password):
        with inside:
            comparing[0] += 1
            inside.notify_all()
            inside.wait_for(lambda: comparing[0] >= 10, timeout=0.5)
        return right_login(user, password)

    monkeypatch.setattr(proxy.Handler, "_right_login", staticmethod(slow_right_login))
    monkeypatch.setattr(proxy._BasicTries, "wait_after", staticmethod(lambda wrong: 0.0 if wrong <= 3 else 600.0))
    codes = _at_once(10, lambda: _request_from("127.0.0.4", door_gateway, _PAGE_OF_APP, _wrong_auth())[0])
    assert sorted(codes) == [401] * 4 + [429] * 6, codes


@pytest.mark.linux
def test_one_address_failing_never_holds_another(door_gateway):
    """An address that keeps failing, on the owner's username and on others, holds only itself: from another address
    a right login gets in at once and a wrong one gets its plain 401. No header that names another client moves a
    held address out of its count, or moves another address into the held one's, because the gateway reads none."""
    port = door_gateway
    for i in range(10):
        headers = _wrong_auth() if i < 4 else _auth(user=f"guess{i}", password="wrong")
        assert _request_from("127.0.0.2", port, _PAGE_OF_APP, headers)[0] == 401, i
    for headers in (_auth(), {**_auth(), **_naming("203.0.113.9")}, {**_auth(user="other"), **_naming("127.0.0.3")}):
        assert _request_from("127.0.0.2", port, _PAGE_OF_APP, headers)[0] == 429, headers
    for headers in (_auth(), {**_auth(), **_naming("127.0.0.2")}):
        assert _request_from("127.0.0.3", port, _PAGE_OF_APP, headers)[0] == 200, headers
    code, got = _request_from("127.0.0.3", port, _PAGE_OF_APP, {**_wrong_auth(), **_naming("127.0.0.2")})
    assert code == 401 and got["WWW-Authenticate"].startswith("Basic ")
    assert _request_from("127.0.0.3", port, _PAGE_OF_APP, _auth())[0] == 200


def test_changing_the_username_does_not_reset_an_address_count(door_gateway):
    """One address gets ten wrong tries in ten minutes over all usernames, the failed join's numbers, so a guesser who
    changes the username every time is held as well: the right login after ten names waits until the first ages out,
    far longer than any wait on one username these tries could have started."""
    port = door_gateway
    for i in range(10):
        assert _request(port, "GET", _PAGE_OF_APP, headers=_auth(user=f"name{i}", password="wrong"))[0] == 401, i
    code, got, data = _request(port, "GET", _PAGE_OF_APP, headers=_auth())
    assert code == 429 and 2 < _held_for(got, data) <= 600


def test_a_loopback_peer_is_never_held(gateway):
    """The gateway counts no Basic try from a loopback peer (127.0.0.1, as behind Funnel's front): a forwarder there
    gives all its clients its own address, so one count would let any of them hold everyone, and the limit belongs in
    the forwarder (README.md). Wrong logins from there, past the wait and past an address's ten, hold no one."""
    port = gateway
    for i in range(12):
        code, got, _b = _request(port, "GET", _PAGE_OF_APP, headers=_wrong_auth())
        assert code == 401 and got["WWW-Authenticate"].startswith("Basic "), i
    assert _request(port, "GET", _PAGE_OF_APP, headers=_auth())[0] == 200


def test_a_loopback_peer_is_never_counted(monkeypatch):
    """::1 is a forwarder on this box on any bind, as 127.0.0.1 is, so no count by client address applies to it
    (_counted, as kg-edge's counted_addr). This gateway listens on IPv4 alone, so ::1 is the rule's, kept the same."""
    monkeypatch.setattr(proxy, "FRONT_PEER", "127.0.0.1")
    for bind in ("0.0.0.0", "::"):
        monkeypatch.setattr(proxy, "BIND", bind)
        assert not proxy._counted("::1") and not proxy._counted("127.0.0.1")
        assert proxy._counted("::2") and proxy._counted("127.0.0.2") and proxy._counted("203.0.113.9")


def _basic_tries_on_a_test_clock(monkeypatch):
    """A new _BasicTries and the one-item list whose number proxy.py's time.monotonic() returns, from 1000.0."""
    # imported here, so that a copy of this file alone, with no helpers on its path, still collects
    from module_clock import Clock
    now = [1000.0]
    monkeypatch.setattr(proxy, "time", Clock(monotonic=lambda: now[0]))
    return proxy._BasicTries(), now


def _not_compared():
    """The compare of a try that must be held, which must never run."""
    raise AssertionError("a held try was compared")


def _a_wrong_try(tries, name, address):
    """One Basic try that ``tries`` does not hold and whose password is wrong and new (Handler._decide_basic)."""
    assert tries.decide(name, address, _a_new_wrong_password(), lambda: False) == "wrong", (name, address)


def test_the_wait_doubles_up_to_ten_minutes_and_an_hour_forgets_it(monkeypatch):
    """After an address's fourth wrong try on a username its next try waits 1 s, right or wrong, each wrong try after a
    wait doubles the wait up to _BASIC_WAIT_MAX_S, and an hour with no wrong try forgets it. No other address waits for
    it."""
    tries, now = _basic_tries_on_a_test_clock(monkeypatch)
    for _ in range(4):
        _a_wrong_try(tries, "n", "203.0.113.1")
    assert tries.decide("n", "203.0.113.1", "", _not_compared) == 1
    now[0] += 1
    _a_wrong_try(tries, "n", "203.0.113.1")                         # the fifth, after its wait
    assert tries.decide("n", "203.0.113.1", "", _not_compared) == 2
    now[0] = 1001.9995                                              # 1.0005 s left: a half millisecond rounds up,
    assert tries.decide("n", "203.0.113.1", "", _not_compared) == 2  # as kg-edge rounds it
    _a_wrong_try(tries, "n", "203.0.113.2")
    assert [tries.wait_after(n) for n in range(3, 16)] == [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 600, 600]
    # Retry-After: the hold in nanoseconds rounded to whole milliseconds, then up to whole seconds, as kg-edge rounds it
    holds = (100_000, 1_000_000_001, 1_000_400_000, 1_000_500_000, 1_000_600_000, 599_999_900_000)
    assert [tries.retry_after(hold) for hold in holds] == [1, 1, 1, 2, 2, 600]
    now[0] += 3600
    _a_wrong_try(tries, "n", "203.0.113.1")                         # an hour with no wrong try forgets it
    _a_wrong_try(tries, "n", "203.0.113.1")                         # so this is the second of three free tries


def test_the_basic_tries_tables_stay_bounded_and_drop_the_key_used_longest_ago(monkeypatch):
    """Each table of wrong Basic logins keeps at most _BASIC_MAX_KEYS keys and drops the one used longest ago: an
    address used again before the table overflows outlasts one first seen after it."""
    monkeypatch.setattr(proxy, "_BASIC_MAX_KEYS", 3)
    tries = proxy._BasicTries()
    for address in ("10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.1", "10.0.0.4"):
        _a_wrong_try(tries, "n", address)
    assert list(tries._waits) == [("n", "10.0.0.3"), ("n", "10.0.0.1"), ("n", "10.0.0.4")]
    assert list(tries._counts) == [("address", "10.0.0.1"), ("name", "n"), ("address", "10.0.0.4")]
    assert list(tries._tags) == list(tries._waits)


def test_a_usernames_count_holds_only_the_addresses_that_failed_on_it(monkeypatch):
    """Thirty wrong tries on one username from addresses that had failed on it before hold the next such address, as
    door_logins.USERNAME_FAILS does, but never an address with no wrong try of its own on the name, so a crowd failing
    on the owner's username cannot keep the owner out from anywhere else. A right password counts nothing and starts
    its address over. The count holds an address only until its own wrong try on the name is forgotten."""
    tries, now = _basic_tries_on_a_test_clock(monkeypatch)
    now[0] = 65535.000000002        # a time whose float differences miss whole seconds by a few of their last bits
    _a_wrong_try(tries, "owner", "198.51.100.9")                    # ten seconds less than an hour before the others
    now[0] = 69125.000000002
    for i in range(10):              # each address's first try is its first on the name, and its next three count
        for _ in range(4):
            _a_wrong_try(tries, "owner", f"203.0.113.{i}")
    _a_wrong_try(tries, "owner", "198.51.100.1")                    # new to the name
    assert tries.decide("owner", "198.51.100.1", "", _not_compared) == 600    # and now it has failed on it
    assert tries.decide("owner", "198.51.100.2", "", lambda: True) == "ok"
    assert tries.decide("owner", "198.51.100.3", "", lambda: True) == "ok"
    assert ("address", "198.51.100.3") not in tries._counts
    _a_wrong_try(tries, "owner", "198.51.100.3")
    assert isinstance(tries.decide("owner", "198.51.100.3", "", _not_compared), int)
    now[0] = 69134.000000002
    assert tries.decide("owner", "198.51.100.9", "", _not_compared) == 1      # its wrong try is forgotten in 1 s
    now[0] = 69135.000000002                                                  # at the hour, as kg-edge forgets it
    assert tries.decide("owner", "198.51.100.9", "", lambda: True) == "ok"


def test_a_clean_addresss_right_logins_are_never_held_by_others(monkeypatch):
    """Four addresses fill the username's count, which holds them, and an address with no wrong try of its own still
    gets in with the right login every time, two sent at once included, which the lock decides one after the other.
    The test passes whether or not the two compares would have overlapped. Its first wrong try is compared too, and
    only after it does the username's count apply to that address."""
    tries, now = _basic_tries_on_a_test_clock(monkeypatch)
    for wrong in range(1, 9):       # each address's second wrong try on the name onward counts there
        for i in range(4):
            _a_wrong_try(tries, "owner", f"198.51.100.{i}")
        now[0] += tries.wait_after(wrong)
    _a_wrong_try(tries, "owner", "198.51.100.0")
    _a_wrong_try(tries, "owner", "198.51.100.1")                    # 4 x 7 + 2 = 30 on the name
    assert isinstance(tries.decide("owner", "198.51.100.2", "", _not_compared), int)
    assert _at_once(2, lambda: tries.decide("owner", "203.0.113.5", "", _slow(True))) == ["ok", "ok"]
    _a_wrong_try(tries, "owner", "203.0.113.5")
    assert isinstance(tries.decide("owner", "203.0.113.5", "", _not_compared), int)


def _slow(answer):
    """A compare that takes 10 ms and says ``answer``, so tries sent at once would overlap in it."""
    def compare():
        time.sleep(0.01)
        return answer
    return compare


def test_a_burst_of_wrong_tries_from_one_address_is_held_as_a_sequence(monkeypatch):
    """Ten wrong tries sent at once from one address, each with a slow compare, are held exactly as ten in a row: each
    try is decided whole under _BasicTries' lock, its compare included, so the fourth's 1 s wait holds the six after
    it, and every wrong try after the first counts on the username."""
    tries, _now = _basic_tries_on_a_test_clock(monkeypatch)
    said = _at_once(10, lambda: tries.decide("owner", "198.51.100.7", _a_new_wrong_password(), _slow(False)))
    assert (said.count("wrong"), said.count(1)) == (4, 6), said
    assert len(tries._counts["name", "owner"]) == 3 and tries._waits["owner", "198.51.100.7"][0] == 4


def test_a_repeated_wrong_password_counts_once_until_its_wrong_try_is_forgotten(monkeypatch):
    """A tab still sending the password from before a change: its first try counts and its repeats count nowhere, even
    beside a tab whose right logins start its address over, so they never hold the owner's new password. Only a repeat
    of the last wrong password is free, a repeat is held like any try while its address waits, and the tag goes an
    hour after the wrong try that set it, at the first try from any address (kg-edge's state.rs has the same test)."""
    tries, now = _basic_tries_on_a_test_clock(monkeypatch)
    key = ("owner", "203.0.113.1")
    for _ in range(20):
        assert tries.decide(*key, "old", lambda: False) == "wrong"
    assert tries._waits[key][0] == 1 and len(tries._counts["address", "203.0.113.1"]) == 1
    for _ in range(3):                                  # the other tab's right logins, each followed by a repeat
        assert tries.decide(*key, "new", lambda: True) == "ok"
        assert tries.decide(*key, "old", lambda: False) == "wrong"
    assert key not in tries._waits and len(tries._counts["address", "203.0.113.1"]) == 1
    for password in ("typo", "old", "typo", "old"):     # another wrong password in between makes it count again
        assert tries.decide(*key, password, lambda: False) == "wrong"
    assert tries._waits[key][0] == 4
    assert tries.decide(*key, "old", _not_compared) == 1
    now[0] += 1
    assert tries.decide(*key, "old", lambda: False) == "wrong" and tries._waits[key][0] == 4
    now[0] += 3599
    assert tries.decide("owner", "198.51.100.9", "other", lambda: False) == "wrong" and key not in tries._tags
    assert tries.decide(*key, "old", lambda: False) == "wrong" and tries._waits[key][0] == 1


def test_a_persons_cookie_reaches_the_door_unsigned_without_basic(door_gateway):
    port = door_gateway
    cookie = {"Cookie": "kg_session=good"}
    for path in ("/secretprefix/lineinfo/page", "/secretprefix/lineinfo/isa/x?q=1"):
        code, _h, body = _request(port, "GET", path, headers=cookie)
        assert code == 200 and b"<title>x</title>" in body
        method, seen_path, seen = _Backend.seen[-1]
        assert (method, seen_path) == ("GET", path[len("/secretprefix/lineinfo"):])
        assert seen["Cookie"] == "kg_session=good"
        assert not {k.lower() for k in seen} & _ACTOR
    code, _h, body = _request(port, "POST", "/secretprefix/lineinfo/api/x", headers=cookie, body=b"p")
    assert (code, body) == (200, b"ok") and not {k.lower() for k in _Backend.seen[-1][2]} & _ACTOR
    # the closed /mcp stays closed for a person too
    assert _request(port, "GET", "/secretprefix/lineinfo/mcp", headers=cookie)[0] == 403
    # the gate saw the cookie and Host only, and that the connection ends with its answer
    gate = _gate_calls()[0][2]
    assert {k.lower() for k in gate} == {"cookie", "host", "connection"} and gate["Cookie"] == "kg_session=good"
    assert gate["Connection"] == "close"


def test_every_request_to_a_backend_says_connection_close(door_gateway):
    """One request per backend connection, and the gateway says so. A backend that answers without reading a
    body, as the door does for some pages, then closes the connection rather than read that body as a next request,
    one that no rule here checked and that carries the client's own X-Forwarded-For. Each kind of request: a signed
    one, a person's and its gate call, a join, and the sign-in page."""
    port = door_gateway
    calls = [("GET", "/secretprefix/app/page", {**_auth(), "Connection": "keep-alive"}, None),
             ("GET", "/secretprefix/lineinfo/page", {"Cookie": "kg_session=good"}, None),
             ("POST", _JOIN, {}, b'{"code": "good"}'),
             ("GET", _LOGIN, {}, None)]
    for method, path, headers, body in calls:
        assert _request(port, method, path, headers=headers, body=body)[0] == 200, path
    said = [(s[1], s[2].get("Connection")) for s in _Backend.seen]
    assert said == [("/page", "close"), ("/_kg/gate", "close"), ("/page", "close"), ("/_kg/join", "close"),
                    ("/_kg/login", "close")]


_LOGIN = "/secretprefix/lineinfo/_kg/login"


def test_a_cookie_the_gate_refuses_gets_a_401_with_no_browser_prompt(door_gateway):
    port = door_gateway
    for cookie in ("kg_session=bad", "other=good", "kg_sessionx=good"):
        code, headers, _b = _request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": cookie})
        assert code == 401 and "WWW-Authenticate" not in headers, cookie
    assert len(_gate_calls()) == 1         # only the kg_session cookie was asked about
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate"]
    # never cached: a refused cookie is asked about again
    _request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=bad"})
    assert len(_gate_calls()) == 2 and proxy._GATE_CACHE == {}


def test_a_backend_401_reaches_a_basic_client_as_a_marked_403(door_gateway):
    """Chromium forgets a cached Basic login when a request that carried it gets any 401, so a request that
    passed Basic gets the backend's 401 as a 403 with the same body, no challenge and the status in its own
    header. HEAD says the same. A person's request, which carries no Basic login, keeps the 401."""
    for method in ("GET", "HEAD"):
        code, headers, body = _request(door_gateway, method, "/secretprefix/lineinfo/signed-out", headers=_auth())
        assert code == 403 and headers.get_all("X-Gw-Backend-Status") == ["401"], method
        assert "WWW-Authenticate" not in headers
        assert body == (b'{"error": "sign in"}' if method == "GET" else b"")
    code, headers, body = _request(door_gateway, "GET", "/secretprefix/lineinfo/signed-out",
                                   headers={"Cookie": "kg_session=good"})
    assert (code, body) == (401, b'{"error": "sign in"}')
    assert headers["WWW-Authenticate"] == 'Bearer realm="kernelgod"' and "X-Gw-Backend-Status" not in headers
    # any other status passes as it was
    code, headers, _b = _request(door_gateway, "GET", "/secretprefix/lineinfo/no-content", headers=_auth())
    assert code == 204 and "X-Gw-Backend-Status" not in headers


def test_a_gate_the_door_does_not_answer_is_a_503_and_never_a_sign_out(door_gateway, monkeypatch, dead_port):
    """A door that is down or restarting, slower than the gate's wait, or failing with a 5xx has not said no
    to a cookie, so a request on it gets a 503 that says to come back in two seconds, never the 401 or the
    sign-in page that would make everyone working at that moment look signed out. Nothing is cached, and the
    door's own no keeps today's answers."""
    port, door, path = door_gateway, proxy.BACKENDS["lineinfo"], "/secretprefix/lineinfo/lineinfo/api/status"
    monkeypatch.setattr(proxy, "_GATE_TIMEOUT_S", 0.3)
    page = {"Accept": "text/html"}
    said = b"The studio did not answer in time. Try again in a moment.\n"
    for backend, cookie in ((("127.0.0.1", dead_port), "kg_session=good"), (door, "kg_session=slow"),
                            (door, "kg_session=broken")):
        monkeypatch.setitem(proxy.BACKENDS, "lineinfo", backend)
        for method, headers, body in (("GET", {}, None), ("GET", page, None), ("POST", {}, b"{}")):
            code, got, data = _request(port, method, path, headers={"Cookie": cookie, **headers}, body=body)
            assert (code, got["Retry-After"], data) == (503, "2", said), (cookie, method)
            assert got["Cache-Control"] == "no-store" and got["Content-Type"].startswith("text/plain")
            assert "WWW-Authenticate" not in got and "Location" not in got
        # a HEAD gets the same head and no body, read off the socket because http.client reads none for a HEAD
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(f"HEAD {path} HTTP/1.1\r\nHost: x\r\nCookie: {cookie}\r\nAccept: text/html\r\n"
                         "Connection: close\r\n\r\n".encode())
            raw = b""
            while chunk := sock.recv(4096):
                raw += chunk
        head, _, rest = raw.partition(b"\r\n\r\n")
        assert head.startswith(b"HTTP/1.1 503 ") and b"\r\nRetry-After: 2\r\n" in head + b"\r\n", cookie
        assert rest == b"", cookie
        assert proxy._GATE_CACHE == {}, cookie
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate"] * 8     # the slow and the broken door's gate only
    # the door's no is still a no: a 401 for a page's own request, the sign-in page for a page load
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", door)
    assert _request(port, "GET", path, headers={"Cookie": "kg_session=bad"})[0] == 401
    code, got, _b = _request(port, "GET", path, headers={"Cookie": "kg_session=bad", **page})
    assert code == 302 and got["Location"].startswith(_LOGIN + "?next=")
    # and once the door answers, the same cookie that got a 503 is a person's
    assert _request(port, "GET", path, headers={"Cookie": "kg_session=good"})[0] == 200


def test_the_prefix_root_sends_a_person_to_the_door(door_gateway):
    port = door_gateway
    for path in ("/secretprefix/", "/secretprefix"):
        code, headers, body = _request(port, "GET", path, headers={"Cookie": "kg_session=good"})
        assert (code, headers["Location"], body) == (302, "/secretprefix/lineinfo/", b""), path
    # the owner still gets the landing page
    code, _h, body = _request(port, "GET", "/secretprefix/", headers=_auth())
    assert code == 200 and b"<title>GPU inspection tools</title>" in body


def test_a_persons_cookie_opens_no_other_app(door_gateway):
    port = door_gateway
    for path in ("/secretprefix/isa/", "/secretprefix/viewer/", "/secretprefix/app/page", "/secretprefix/lineinfox/"):
        code, _h, _b = _request(port, "GET", path, headers={"Cookie": "kg_session=good"})
        assert code == 401, path
    assert _Backend.seen == []


def test_a_cookie_does_nothing_without_a_door(gateway, monkeypatch):
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])
    monkeypatch.setattr(proxy, "_GATE_CACHE", {}, raising=False)
    code, _h, _b = _request(gateway, "GET", "/secretprefix/lineinfo/page",
                            headers={"Cookie": "kg_session=good"})
    assert code == 401 and _Backend.seen == []


def test_the_gate_answer_is_cached_for_a_while_by_the_cookies_hash(door_gateway, monkeypatch):
    port = door_gateway
    for _ in range(2):
        assert _request(port, "GET", "/secretprefix/lineinfo/page",
                        headers={"Cookie": "kg_session=good"})[0] == 200
    assert len(_gate_calls()) == 1
    assert list(proxy._GATE_CACHE) == [hashlib.sha256(b"kg_session=good").hexdigest()]
    # past its time the door is asked again
    monkeypatch.setitem(proxy._GATE_CACHE, next(iter(proxy._GATE_CACHE)),
                        (time.monotonic() - 1, "guest-pgoodgoodgood"))
    assert _request(port, "GET", "/secretprefix/lineinfo/page",
                    headers={"Cookie": "kg_session=good"})[0] == 200
    assert len(_gate_calls()) == 2


def test_a_cached_yes_counts_from_when_the_door_was_asked(door_gateway):
    """The gate's yes is kept _GATE_TTL_S from the ask, not from the answer, so a slow door cannot stretch it."""
    port = door_gateway
    real_ask = proxy._ask_gate

    def slow_ask(cookie, *more):                    # the door takes 1 s to answer the session's ask
        if cookie.startswith("kg_session="):
            threading.Event().wait(1.0)
        return real_ask(cookie, *more)
    proxy._ask_gate = slow_ask
    try:
        before = time.monotonic()
        assert _request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=good"})[0] == 200
    finally:
        proxy._ask_gate = real_ask
    expiry, account = proxy._GATE_CACHE[hashlib.sha256(b"kg_session=good").hexdigest()]
    assert expiry <= before + proxy._GATE_TTL_S + 0.1, "counted from the ask, not the answer"
    assert account == "guest-pgoodgoodgood"


def test_the_gate_names_the_account_it_confirmed_and_the_gateway_keeps_it(door_gateway):
    """The door's 204 names the account in X-KG-Account, and the gateway keeps that account with the yes, so each
    account can be given its own share of the connections."""
    port = door_gateway
    assert _request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=good"})[0] == 200
    assert len(_gate_calls()) == 1
    assert proxy._gate_cached("kg_session=good") == "guest-pgoodgoodgood"
    assert proxy._person_session("kg_session=good", "") == "guest-pgoodgoodgood"   # from the cache: no call
    assert len(_gate_calls()) == 1
    assert proxy._gate_cached("kg_session=nobody") == ""
    assert proxy._person_session("kg_session=nobody", "") == ""                    # a no is no account


@pytest.mark.parametrize("named", [None, "", "guest-", "guest-pGOODgoodgood", "guest-pgoodgoodgoo", "owners",
                                   "guest-pgoodgoodgood, owner"])
def test_a_yes_that_names_no_known_account_is_its_sessions_own_account(door_gateway, monkeypatch, named):
    """A 204 from a door older names no account, and one whose header is not an account the door gives
    (owner, guest-p plus 12 base-32 letters) is taken as no name too: the session is then an account of its own,
    keyed by the sha256 of its kg_session value, so that two such sessions never share a share."""
    monkeypatch.setattr(_Backend, "accounts", {} if named is None else {"kg_session=good": named})
    port = door_gateway
    assert _request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=good"})[0] == 200
    assert proxy._gate_cached("kg_session=good") == "cookie:" + hashlib.sha256(b"good").hexdigest()


@pytest.mark.parametrize("named", ["owner", "guest-pab234567cdef", "guest-pgoodgoodgood"])
def test_every_account_the_door_gives_is_kept_as_it_names_it(door_gateway, monkeypatch, named):
    """The owner, and a person whose id has the digits 2 to 7 that base 32 uses, are kept as the gate names them,
    never turned into a cookie: account (most real ids hold a digit)."""
    monkeypatch.setattr(_Backend, "accounts", {"kg_session=good": named})
    assert _request(door_gateway, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=good"})[0] == 200
    assert proxy._gate_cached("kg_session=good") == named


def test_a_session_with_other_cookies_beside_it_is_the_same_unnamed_account(monkeypatch):
    """The account of a yes that names none keys on the kg_session value, found as the door finds it (the first part
    of that name), so cookies added beside the session, or put before it, make it no other account."""
    monkeypatch.setattr(proxy, "_GATE_CACHE", {}, raising=False)
    monkeypatch.setattr(proxy, "_ask_gate", lambda cookie, host: (204, "", False, ""))
    want = "cookie:" + hashlib.sha256(b"s1").hexdigest()
    for header in ("kg_session=s1", "kg_session=s1; x=1", "a=2; kg_session=s1", "kg_session=s1; kg_session=s2"):
        assert proxy._person_session(header, "") == want, header
    assert proxy._person_session("kg_session=s2; kg_session=s1", "") != want
    assert len(proxy._GATE_CACHE) == 5             # each header keeps its own yes, as before


def test_the_gates_account_header_never_reaches_a_browser(door_gateway):
    """X-KG-Account is the door's word to the gateway alone: an answer that carries it, from any app, buffered or
    streamed, loses it."""
    for path in ("/secretprefix/lineinfo/names-an-account", "/secretprefix/app/names-an-account",
                 "/secretprefix/lineinfo/names-an-account?ndjson", "/secretprefix/app/names-an-account?ndjson"):
        for method in ("GET", "HEAD"):
            code, headers, _b = _request(door_gateway, method, path, headers=_auth())
            assert code == 200 and headers.get("X-KG-Account") is None, (path, method)


def test_a_browsers_own_account_header_never_reaches_a_backend(door_gateway):
    """A browser cannot name an account to the door or an app behind it: the gateway drops its X-KG-Account."""
    for path in ("/secretprefix/lineinfo/page", "/secretprefix/app/page"):
        assert _request(door_gateway, "GET", path, headers={**_auth(), "X-KG-Account": "owner"})[0] == 200
        assert not any(k.lower() == "x-kg-account" for k in _Backend.seen[-1][2]), path


def test_a_browsers_own_edge_relay_header_never_reaches_a_backend(door_gateway):
    """X-KG-Edge-Relay is the gateway's word to the door, which then leaves a page's gzip to the gateway (kg-edge's
    relay.rs, frontdoor's Door._proxy). A browser cannot say it: either gateway drops the browser's copy, however
    its name is spelled, and only kg-edge writes one of its own, with the value 1."""
    for name in ("X-KG-Edge-Relay", "x-kg-edge-relay", "X-Kg-Edge-Relay"):
        for path in ("/secretprefix/lineinfo/page", "/secretprefix/app/page"):
            assert _request(door_gateway, "GET", path, headers={**_auth(), name: "browser"})[0] == 200
            said = [v for k, v in _Backend.seen[-1][2].items() if k.lower() == "x-kg-edge-relay"]
            assert said in ([], ["1"]), (name, path, said)


def test_a_doors_root_cookie_is_scoped_to_the_prefix(door_gateway):
    port = door_gateway
    code, headers, _b = _request(port, "GET", "/secretprefix/lineinfo/cookies", headers=_auth())
    assert code == 200
    assert headers.get_all("Set-Cookie") == ["first=1; Path=/secretprefix/", "second=2; Path=/secretprefix/"]
    # a streamed answer too
    code, headers, _b = _request(port, "GET", "/secretprefix/lineinfo/ndjson-cookie", headers=_auth())
    assert code == 200
    assert headers.get_all("Set-Cookie") == ["kg_session=s; Path=/secretprefix/; HttpOnly", "other=1; Path=/x",
                                             _HOST_COOKIES[0]]
    # another app's cookie keeps its path
    code, headers, _b = _request(port, "GET", "/secretprefix/app/cookies", headers=_auth())
    assert headers.get_all("Set-Cookie") == ["first=1; Path=/", "second=2; Path=/"]


_HOST_COOKIES = ("__Host-kg_signup=v; Path=/; Max-Age=600; HttpOnly; Secure; SameSite=Strict",
                 "__Host-kg_signup=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax",
                 "__HOST-other=1; Path=/; Secure",
                 "kg_session=s; Path=/; HttpOnly", "kg__Host-x=1; Path=/")


def test_a_doors_host_only_cookie_keeps_its_root_path_and_its_other_cookies_are_scoped(door_gateway):
    """A browser takes a __Host- cookie only with Path=/, so the gateway leaves the door's sign-up claim and its
    clearing as they are (a claim scoped to the prefix would be dropped, and so would its clearing), whatever the
    prefix's case. Every other door cookie, a name that only holds the prefix included, is scoped as before."""
    code, headers, _b = _request(door_gateway, "GET", "/secretprefix/lineinfo/host-cookies", headers=_auth())
    assert code == 200
    assert headers.get_all("Set-Cookie") == [*_HOST_COOKIES[:3], "kg_session=s; Path=/secretprefix/; HttpOnly",
                                             "kg__Host-x=1; Path=/secretprefix/"]


def test_only_the_door_may_set_the_sign_up_claim(door_gateway):
    """Cookies ignore ports and paths, so a claim cookie another app behind the gateway set would be the door's
    (frontdoor.py CLAIM_COOKIE). The gateway drops it, and its clearing, from every other backend's answer, buffered
    or streamed, and leaves that backend's other cookies as they are."""
    code, headers, _b = _request(door_gateway, "GET", "/secretprefix/app/host-cookies", headers=_auth())
    assert code == 200
    assert headers.get_all("Set-Cookie") == list(_HOST_COOKIES[2:])
    code, headers, _b = _request(door_gateway, "GET", "/secretprefix/app/ndjson-cookie", headers=_auth())
    assert code == 200
    assert headers.get_all("Set-Cookie") == ["kg_session=s; Path=/; HttpOnly", "other=1; Path=/x"]


def test_one_address_may_hold_16_connections_or_half_of_a_smaller_global_cap(monkeypatch):
    """With GW_MAX_CONNECTIONS=8, a per-address cap of 16 would let one address take every slot,
    so the default is half of a cap below 32. One account's requests that wait for a place are the cap less a quarter
    of it rounded down, less the account's places, and at least one: 160 at 256, which covers the 118 that a cold page
    load of 150 requests needs, and 16 at the default 64 (kg-edge config.rs has the same)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("gw_caps", HERE / "proxy.py")
    monkeypatch.delenv("GW_MAX_PER_ADDRESS", raising=False)
    for total, per, waiting in (("", 16, 16), ("8", 4, 2), ("1", 1, 1), ("256", 16, 160)):
        monkeypatch.setenv("GW_MAX_CONNECTIONS", total)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert (mod.MAX_PER_ADDRESS, mod._ACCOUNT_WAITERS_MAX) == (per, waiting), (total, mod.MAX_PER_ADDRESS)


def test_a_browser_with_no_session_goes_to_the_doors_sign_in_page_and_never_sees_the_basic_prompt(door_gateway):
    port = door_gateway
    html = {"Accept": "text/html,application/xhtml+xml"}
    for path, back in (("/secretprefix/lineinfo/lineinfo/?k=a b", "/lineinfo/%3Fk%3Da%2520b"),   # the query as sent, quoted once more
                       ("/secretprefix/lineinfo/", "/"), ("/secretprefix/", "/"), ("/secretprefix", "/")):
        code, headers, _b = _request(port, "GET", path.replace(" ", "%20"), headers=html)
        assert (code, headers["Location"]) == (302, _LOGIN + "?next=" + back), path
        assert "WWW-Authenticate" not in headers
    # a wrong Basic login, a page's own fetch and a POST get a plain 401: no challenge, so no browser prompt
    wrong = _auth(password="wrong")
    for method, headers in (("GET", {}), ("GET", {**html, **wrong}), ("POST", html), ("GET", {"Accept": "*/*"})):
        code, got, _b = _request(port, method, "/secretprefix/lineinfo/lineinfo/api/status", headers=headers,
                                 body=b"{}" if method == "POST" else None)
        assert code in (302, 401) and "WWW-Authenticate" not in got, (method, headers)
        assert code == (302 if method == "GET" and "Accept" in headers and "html" in headers["Accept"] else 401)
    # every other app keeps the gateway's own login
    code, headers, _b = _request(port, "GET", "/secretprefix/viewer/", headers=html)
    assert code == 401 and headers["WWW-Authenticate"].startswith("Basic ")
    assert _Backend.seen == []
    # and the gateway's login still opens the door's paths for a script that sends it
    assert _request(port, "GET", "/secretprefix/lineinfo/lineinfo/page", headers=_auth())[0] == 200


def test_with_preview_off_the_doors_preview_header_never_reaches_a_basic_client(door_gateway):
    # A public door also marks its gate's 401, even when the gateway has disabled the preview.
    code, got, _ = _request(door_gateway, "GET", "/secretprefix/lineinfo/_kg/gate", headers=_auth())
    assert (code, got.get("X-Gw-Backend-Status")) == (403, "401")
    assert "X-KG-Preview" not in got


def test_with_preview_off_only_the_queue_pages_guest_redirect_goes_to_sign_in(door_gateway, monkeypatch):
    """Basic lets the page reach the door even when the browser has no door session."""
    root = "/secretprefix/lineinfo"
    html = {**_auth(), "Accept": "text/html,application/xhtml+xml"}
    queue = root + "/_kg/line"
    for path, status, location, expected in (
            (queue, 302, "/", _LOGIN + "?next=/_kg/line"),
            (queue + "?from=a%20b", 302, "/", _LOGIN + "?next=/_kg/line%3Ffrom%3Da%2520b"),
            (queue, 302, "/_kg/login?next=%2F_kg%2Fline", _LOGIN + "?next=%2F_kg%2Fline"),
            (queue, 302, "/?welcome", root + "/?welcome"),
            (queue, 303, "/", root + "/"),
            (root + "/_kg/account", 302, "/", root + "/"),
            ("/secretprefix/app/_kg/line", 302, "/", "/secretprefix/app/")):
        monkeypatch.setattr(_Backend, "do_GET",
                            lambda self, code=status, target=location: self._send(code, Location=target))
        code, got, body = _request(door_gateway, "GET", path, headers=html)
        assert (code, got["Location"], body) == (status, expected, b""), (path, status, location)


def test_the_sign_in_page_passes_without_basic_and_shares_the_failed_join_limit(door_gateway):
    port = door_gateway
    for path, seen in ((_LOGIN, "/_kg/login"), (_LOGIN + "?next=/lineinfo/", "/_kg/login?next=/lineinfo/"),
                       (_LOGIN + "?signed-in", "/_kg/login?signed-in")):
        code, _h, _b = _request(port, "GET", path)
        assert code == 200 and _Backend.seen[-1][:2] == ("GET", seen), path
        assert not {k.lower() for k in _Backend.seen[-1][2]} & _ACTOR
    body = b'{"username": "ann", "password": "good"}'
    code, _h, _b = _request(port, "POST", _LOGIN, body=body, headers={"Content-Type": "application/json"})
    assert code == 200 and _Backend.seen[-1][1] == "/_kg/login" and _Backend.seen[-1][3] == body
    for method, path, body in (("POST", _LOGIN + "?next=/x", b"{}"), ("PUT", _LOGIN, b"{}"),
                               ("POST", _LOGIN, b"x" * 4097), ("GET", _LOGIN + "/", None)):
        code, headers, _b = _request(port, method, path, body=body)
        assert code in (400, 401, 404, 413) and "WWW-Authenticate" not in headers, (method, path)
    # failed sign-ins and failed joins count together, by address
    _Backend.seen.clear()
    for i in range(10):
        path, body = (_LOGIN, b'{"username": "ann", "password": "bad"}') if i % 2 else (_JOIN, b'{"code": "bad"}')
        assert _request(port, "POST", path, body=body)[0] == 403, i
    for path in (_LOGIN, _JOIN):
        assert _request(port, "POST", path, body=b'{"username": "ann", "password": "good"}')[0] == 429
    assert len(_Backend.seen) == 10
    assert _request(port, "GET", _LOGIN)[0] == 200


# ---- sign-up and sign-in, end to end: a real door (studio/cloud/frontdoor.py, run alone) behind this gateway ----

class _Browser:
    """One browser: its own cookie jar, and the headers a page's own requests carry."""

    def __init__(self, port):
        self.port, self.jar = port, {}

    def call(self, method, path, body=None, html=False, extra=None):
        headers = {"Accept": "text/html" if html else "application/json"}
        headers.update(extra or {})
        if self.jar:
            headers["Cookie"] = "; ".join(f"{k}={v}" for k, v in self.jar.items())
        if body is not None:
            headers.update({"Origin": f"http://127.0.0.1:{self.port}", "Content-Type": "application/json"})
            body = json.dumps(body).encode()
        code, got, data = _request(self.port, method, "/secretprefix/lineinfo" + path, headers=headers, body=body)
        assert "WWW-Authenticate" not in got or got["WWW-Authenticate"].startswith("Bearer "), (method, path)
        for cookie in got.get_all("Set-Cookie") or ():
            pair, _, attrs = cookie.partition(";")
            assert "Path=/secretprefix/" in attrs, cookie
            name, _, value = pair.partition("=")
            self.jar[name.strip()] = value
        return code, got, data

    def challenge_pass(self):
        code, _, data = self.call("POST", "/_kg/challenge", {})
        assert code == 200
        code, _, data = self.call("POST", "/_kg/challenge", {"id": json.loads(data)["id"], "x": 300, "y": 400})
        assert code == 200
        return {"X-KG-Pass": json.loads(data)["pass"]}

    def actor(self):
        """The user the serve is told this browser is, or the status that refused it."""
        code, _h, _b = self.call("GET", "/lineinfo/api/status")
        seen = {k.lower(): v for k, v in _Backend.seen[-1][2].items()}
        return seen.get("x-kscope-actor") if code == 200 else code


_DOOR_OWNER = "owner-token-" + "o" * 24     # the real door's owner token (real_door)


@contextmanager
def _running_door(serve, tmp_path):
    """A door run alone as a process, with either gateway in front and the stand-in backend behind."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    owner = _DOOR_OWNER
    cfg = tmp_path / "door.json"
    cfg.write_text(json.dumps({"schema": "kernelgod-door@1", "port": port, "serve_port": serve,
                               "viewer_port": serve + 1 if serve < 65535 else serve - 1,
                               "state_dir": str(tmp_path / "state"), "owner": owner, "actor_key": "k" * 24,
                               "forwarded_proto": "http", "forwarded_for": True}))
    cfg.chmod(0o600)
    log = (tmp_path / "door.log").open("wb")
    # Only the door knows where its captcha's cable is, so this one's is always where _Browser.challenge_pass clicks.
    cloud = Path(__file__).resolve().parents[2] / "studio/cloud"
    run = (f"import runpy, sys; sys.path[:0] = [{str(cloud)!r}, {str(Path(__file__).resolve().parent)!r}]\n"
           "import door_challenge, known_racks; door_challenge.Racks = known_racks.Racks\n"
           f"runpy.run_path({str(cloud / 'frontdoor.py')!r}, run_name='__main__')")
    proc = subprocess.Popen([os.sys.executable, "-c", run, "serve", "--config", str(cfg)], stdout=log,
                            stderr=subprocess.STDOUT)
    try:
        end = time.monotonic() + 30
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert proc.poll() is None and time.monotonic() < end, (tmp_path / "door.log").read_text()
                time.sleep(0.1)

        def owner_call(path, body=None):
            code, _h, data = _request(port, "POST" if body is not None else "GET", path,
                                      headers={"Authorization": "Bearer " + owner},
                                      body=json.dumps(body).encode() if body is not None else None)
            return code, json.loads(data)
        yield owner_call, port
    finally:
        proc.terminate()
        proc.wait(10)
        log.close()


@pytest.fixture()
def real_door(door_gateway, tmp_path):
    with _running_door(proxy.BACKENDS["app"][1], tmp_path) as (owner_call, port):
        proxy.BACKENDS["lineinfo"] = ("127.0.0.1", port)
        yield door_gateway, owner_call, port, tmp_path


@pytest.mark.linux
def test_people_sign_up_with_one_invite_and_sign_in_with_their_passwords_through_the_gateway(real_door):
    gw, owner_call, door, tmp = real_door
    # a person from before the change: made by the owner's code, signed in at the door, holding only a cookie
    code, old = owner_call("/_kg/api/login-code", {"label": "from before"})
    _c, got, _d = _request(door, "POST", "/_kg/login", body=json.dumps({"code": old["code"]}).encode())
    before = _Browser(gw)
    before.jar["kg_session"] = got["Set-Cookie"].split(";")[0].split("=", 1)[1]
    # no link names a person who exists, so an invite for one is refused
    code, _refused = owner_call("/_kg/api/login-code", {"invite": True, "person": old["person"]["id"]})
    assert code == 410

    # a browser with no session is sent to the sign-in page, and the join and sign-in pages open with no login
    fresh = _Browser(gw)
    code, got, _d = fresh.call("GET", "/lineinfo/", html=True)
    assert (code, got["Location"]) == (302, "/secretprefix/lineinfo/_kg/login?next=/lineinfo/")
    assert fresh.call("GET", "/lineinfo/api/status")[0] == 401
    code, _h, page = fresh.call("GET", "/_kg/login?next=/lineinfo/", html=True)
    assert code == 200 and b"autocomplete=current-password" in page
    code, _h, page = fresh.call("GET", "/_kg/join", html=True)
    assert code == 200 and b"Create my account" in page

    # one invite for two: each signs up with a username and a password, and is their own person at the serve
    code, made = owner_call("/_kg/api/login-code", {"invite": True, "uses": 2})
    assert code == 200 and made["signup"] is True
    passwords = {"ann": "ann's long password", "bob": "bob's long password"}
    first, actors = {}, {}
    for name, password in passwords.items():
        first[name] = _Browser(gw)
        code, _h, data = first[name].call("POST", "/_kg/join", {"code": made["code"], "username": name,
                                                               "password": password})
        assert code == 200, data
        actors[name] = first[name].actor()
    assert all(a.startswith("guest-p") for a in actors.values()) and actors["ann"] != actors["bob"]
    assert actors["ann"] not in (before.actor(),) and before.actor().startswith("guest-p")

    # each signs in from a second browser with their password, and is the same person there
    for name, password in passwords.items():
        second = _Browser(gw)
        assert second.actor() == 401
        code, _h, data = second.call("POST", "/_kg/login", {"username": name, "password": password})
        assert code == 200, data
        assert second.actor() == actors[name] and second.jar["kg_session"]
        # the other person's password is not theirs
    # the person from before still gets in on their cookie
    assert before.actor() == "guest-" + old["person"]["id"]

    # a spent invite and a withdrawn one are refused (two failures from this address)
    third = _Browser(gw)
    code, _h, data = third.call("POST", "/_kg/join", {"code": made["code"], "username": "cyd",
                                                       "password": "cyd's long password"})
    assert code == 403 and b"used up" in data and third.actor() == 401
    code, gone = owner_call("/_kg/api/login-code", {"invite": True, "uses": 5})
    code, listed = owner_call("/_kg/api/invites")
    row = next(r for r in listed["invites"] if r["state"] == "open")
    assert owner_call("/_kg/api/invite-revoke", {"id": row["id"]})[0] == 200
    code, _h, data = third.call("POST", "/_kg/join", {"code": gone["code"], "username": "cyd",
                                                       "password": "cyd's long password"})
    assert code == 403 and b"withdrawn" in data

    # Loopback owes no captcha, but an offered pass must reach the door and be spent exactly once.
    thief = _Browser(gw)
    assert thief.call("GET", "/_kg/challenge")[0] == 200
    key = thief.challenge_pass()
    # Two failed joins and eight wrong passwords spend the ten tries. A request for a fresh
    # pass between them leaves all the remaining tries intact.
    for i in range(8):
        if i == 1:
            code, _, data = thief.call("POST", "/_kg/login", {"username": "ann", "password": passwords["ann"]},
                                       extra=key)
            assert code == 403 and json.loads(data)["code"] == "challenge_required"
        code, _h, data = thief.call("POST", "/_kg/login", {"username": "ann", "password": f"guess number {i}"},
                                   extra=key if i == 0 else {})
        assert code == 403 and json.loads(data) == {"error": "Wrong username or password."}, i
        assert thief.actor() == 401
    for password in ("guess number 9", passwords["ann"]):
        assert thief.call("POST", "/_kg/login", {"username": "ann", "password": password})[0] == 429
    # the sessions that exist are untouched
    assert first["ann"].actor() == actors["ann"] and before.actor() == "guest-" + old["person"]["id"]

    # no password, invite code or cookie reached the door's log or its files, and the hash is scrypt
    written = (tmp / "door.log").read_bytes() + b"".join(p.read_bytes() for p in (tmp / "state").iterdir())
    for secret in (*passwords.values(), made["code"], gone["code"], first["ann"].jar["kg_session"]):
        assert secret.encode() not in written
    rows = json.loads((tmp / "state" / "logins.json").read_text())["logins"]
    assert sorted(r["username"] for r in rows) == ["ann", "bob"] and all(r["n"] >= 1 << 15 for r in rows)


def test_failed_posts_sent_at_the_same_moment_do_not_slip_under_the_gateways_limit(door_gateway):
    port = door_gateway
    from concurrent.futures import ThreadPoolExecutor
    body = b'{"username": "ann", "password": "bad"}'
    with ThreadPoolExecutor(16) as pool:
        got = list(pool.map(lambda _i: _request(port, "POST", _LOGIN, body=body)[0], range(16)))
    assert got.count(403) == 10 and got.count(429) == 6
    assert sum(1 for s in _Backend.seen if s[1] == "/_kg/login") == 10


def test_funnels_front_is_never_counted_on_a_public_bind(door_gateway, monkeypatch):
    """Bound to 0.0.0.0 with Funnel's front connecting from 127.0.0.1, every Funnel client has that address, so
    _JOIN_FAIL_LIMIT wrong passwords from one of them must not lock every sign-in and join out: the front is never
    counted. The README says "ten wrong passwords (`_JOIN_FAIL_LIMIT`)", which is pinned here to the constant."""
    assert proxy._JOIN_FAIL_LIMIT == 10
    assert "with ten wrong passwords (`_JOIN_FAIL_LIMIT`)" in " ".join((HERE / "README.md").read_text().split())
    monkeypatch.setattr(proxy, "FRONT_PEER", "127.0.0.1")
    port = door_gateway
    tries = proxy._JOIN_FAIL_LIMIT + 2
    for _ in range(tries):
        assert _request(port, "POST", _LOGIN, body=b'{"username": "ann", "password": "bad"}')[0] == 403
    assert proxy._JOIN_FAILS == {}
    assert sum(1 for s in _Backend.seen if s[1] == "/_kg/login") == tries   # every try reached the door


@pytest.mark.parametrize("bind, peer, counted", [
    ("0.0.0.0", "127.0.0.1", False),       # Funnel's front, on a public bind
    ("127.0.0.1", "127.0.0.1", False),     # Funnel's front, on a loopback bind
    ("0.0.0.0", "127.0.0.2", True),        # any other loopback peer keeps today's count on a public bind
    ("127.0.0.1", "127.0.0.2", False),     # and today's exemption on a loopback bind
    ("0.0.0.0", "203.0.113.7", True),
    ("127.0.0.1", "203.0.113.7", True),
])
def test_only_funnels_front_joins_the_peers_that_are_never_counted(monkeypatch, bind, peer, counted):
    """The change is an allow-list of one peer, with ::1 beside it (test_a_loopback_peer_is_never_counted): every
    other peer keeps the rule it had."""
    monkeypatch.setattr(proxy, "BIND", bind)
    monkeypatch.setattr(proxy, "FRONT_PEER", "127.0.0.1")
    assert proxy._counted(peer) is counted


@pytest.mark.skipif(not shutil.which("bash"), reason="needs bash")
def test_funnels_front_is_the_address_funnel_sh_maps_the_gateway_to(tmp_path):
    """The real FRONT_PEER, which the tests above patch, is the address funnel.sh hands `tailscale funnel`, which
    Funnel's front then connects to and so from. Mechanism: funnel.sh's
    cmd_on runs with every other step it takes stubbed to pass, and timeout and tailscale are shell functions, the
    second recording what it is handed. The PATH holds no command, so no real tailscale can run."""
    handed = tmp_path / "tailscale-argv"
    stubs = "\n".join([
        "parse_env() { GW_PORT=18443; GW_PREFIX=p; GW_USER=u; }", "validate_fport() { :; }",
        "magicdns() { echo box.example.ts.net; }", "start_gateway() { GW_PID=7; }", "gw_listener_pid() { echo 7; }",
        "curl() { printf 401; }", "stop_gateway() { :; }", "funnel_on_port() { :; }", "save_state() { :; }",
        'die() { echo "$@" >&2; exit 1; }', 'timeout() { shift; "$@"; }',
        'tailscale() { printf "%s\\n" "$@" >> "$REC"; }', "FPORT=8443", ""])
    run = subprocess.run([shutil.which("bash"), "-c", stubs + _funnel_fn("cmd_on") + "\ncmd_on"],
                         env={"PATH": str(tmp_path / "no-commands"), "REC": str(handed)},
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert handed.read_text().splitlines() == [
        "funnel", "--bg", "--https=8443", f"https+insecure://{proxy.FRONT_PEER}:18443"]
    assert proxy.FRONT_PEER == "127.0.0.1"


# funnel.sh's outside commands as shell functions, for the runs below: tmux records each call, its new-session puts the
# case's listeners where ss reads them, and its display-message names its pane's process 4242; tailscale records any
# call it gets
_FUNNEL_STUBS = r'''
tmux() { printf 'tmux %s\n' "$*" >> "$REC"
         case "$1" in new-session) printf '%s' "$(<"$AFTER")" > "$NOW";; display-message) echo 4242;; esac; }
ss() { printf '%s\n' "$(<"$NOW")"; }
tailscale() { printf 'tailscale %s\n' "$*" >> "$REC"; [[ "$1" != ip ]] || echo 192.0.2.7; }
curl() { :; }
sleep() { :; }
seq() { local i; for ((i = $1; i <= $2; i++)); do echo "$i"; done; }
gw_running() { return 1; }
die() { echo "$@" >&2; exit 1; }
GW_PORT=18443; TMUX_SESS=gw-gateway
'''


def _listening(pid: int) -> str:
    """ss's line for a process listening on 127.0.0.1:18443."""
    return f'LISTEN 0 128 127.0.0.1:18443 0.0.0.0:* users:(("kg-edge",pid={pid},fd=9))'


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("awk"), reason="needs bash and awk")
@pytest.mark.parametrize("before, after, started", [
    ("", _listening(4242), True),                 # the listener is the process in funnel.sh's own tmux pane
    (_listening(999), _listening(999), False),     # something already listens on the port: nothing is started
    ("", _listening(999), False),                 # the listener is not the process funnel.sh started
])
def test_funnel_starts_only_its_own_gateway_on_loopback_backends(tmp_path, before, after, started):
    """funnel.sh publishes only the gateway it started: it starts none while anything listens on GW_PORT, and it takes
    the gateway's pid from its own tmux pane, whose process is the gateway (it execs proxy.py, which execs kg-edge), so
    a listener that is not that process is never adopted. Its gateway reaches the viewer and the serve on 127.0.0.1 and
    never asks tailscale for the tailnet address, so neither has to listen there. Mechanism: start_gateway runs with
    every outside command a shell function (_FUNNEL_STUBS) except awk, so gw_listener_pid reads ss's lines as it does
    on a box."""
    gw = tmp_path / "studio" / "gateway"
    gw.mkdir(parents=True)
    # lib.sh's example-value warning and kg-edge build, which this run skips
    (gw / "lib.sh").write_text("warn_example_values() { :; }\nbuild_kg_edge() { :; }\n")
    (tmp_path / "now").write_text(before)
    (tmp_path / "after").write_text(after)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "awk").symlink_to(shutil.which("awk"))
    rec = tmp_path / "calls"
    script = "".join([_FUNNEL_STUBS, f"LOG='{tmp_path}'\n", _funnel_fn("gw_listener_pid"), _funnel_fn("gw_port_taken"),
                      _funnel_fn("start_gateway"), 'start_gateway && echo "GW_PID=$GW_PID"\n'])
    run = subprocess.run([shutil.which("bash"), "-c", script], cwd=gw, stdin=subprocess.DEVNULL, capture_output=True,
                         text=True, timeout=60, env={"PATH": str(bin_dir), "REC": str(rec),
                                                     "NOW": str(tmp_path / "now"), "AFTER": str(tmp_path / "after")})
    calls = rec.read_text().splitlines() if rec.exists() else []
    launches = [c for c in calls if c.startswith("tmux new-session")]
    assert not [c for c in calls if c.startswith("tailscale")], calls
    if started:
        assert (run.returncode, run.stdout.strip()) == (0, "GW_PID=4242"), run.stderr
        assert len(launches) == 1 and "GW_APPS='viewer:127.0.0.1:8765,lineinfo:127.0.0.1:8321'" in launches[0]
    else:
        assert run.returncode != 0 and "GW_PID" not in run.stdout, (run.stdout, run.stderr)
        assert not launches or calls[-1].startswith("tmux kill-session"), calls


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("grep"), reason="needs bash and grep")
@pytest.mark.parametrize("status", ["gone", "still on", "unreadable"])
def test_funnel_off_keeps_its_saved_port_until_the_mapping_is_seen_gone(tmp_path, status):
    """`off` forgets the port `on` saved only once tailscale's status no longer shows that port's mapping. An `off`
    that could not confirm it, because the status still shows the mapping or could not be read, fails and keeps only
    the port, so it can be run again on the same port with no stopped gateway's pid to kill. A gateway.env that `on`
    would refuse changes none of this, because `off` reads it unchecked. Mechanism: cmd_off, funnel_on_port and the
    env readers run with the other steps stubbed, every gateway.env key "abc" (a bad GW_PORT), tailscale's status as
    the case has it, and clear_state and save_state leaving marks."""
    mark, saved = tmp_path / "cleared", tmp_path / "saved"
    (tmp_path / "gateway.env").write_text("GW_PORT=abc\n")    # so parse_env would never run setup.sh
    shown = {"gone": ":", "still on": "echo 'https://box.example.ts.net:10000 (Funnel on)'", "unreadable": "return 1"}
    stubs = "\n".join([
        "getkey() { echo abc; }", "load_state() { SAVED_FPORT=10000; GW_PID=4242; }", "stop_gateway() { :; }",
        'clear_state() { echo cleared > "$MARK"; }', 'save_state() { echo "$FPORT ${GW_PID:-none}" > "$SAVED"; }',
        'die() { echo "$@" >&2; exit 1; }', 'timeout() { shift; "$@"; }',
        f'tailscale() {{ [[ "$1 $2" == "funnel status" ]] || return 0; {shown[status]}; }}', "FPORT=8443", ""])
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "grep").symlink_to(shutil.which("grep"))
    script = "".join([stubs, _funnel_fn("read_env"), _funnel_fn("parse_env"), _funnel_fn("funnel_on_port"),
                      _funnel_fn("cmd_off"), "\ncmd_off"])
    run = subprocess.run([shutil.which("bash"), "-c", script], cwd=tmp_path,
                         env={"PATH": str(bin_dir), "MARK": str(mark), "SAVED": str(saved)},
                         stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    gone = status == "gone"
    assert (run.returncode == 0) == gone, run.stderr
    assert mark.exists() == gone
    assert (saved.read_text().split() if saved.exists() else None) == (None if gone else ["10000", "none"])


def _funnel_run(tmp_path, listening: str, *parts: str) -> "tuple[subprocess.CompletedProcess, list]":
    """A run of funnel.sh functions with _FUNNEL_STUBS, ss showing ``listening``, awk the real one and no other
    command, from a gateway dir whose lib.sh skips the example-value warning and the kg-edge build: the run and the
    outside calls it recorded."""
    gw = tmp_path / "studio" / "gateway"
    gw.mkdir(parents=True)
    (gw / "lib.sh").write_text("warn_example_values() { :; }\nbuild_kg_edge() { :; }\n")
    (tmp_path / "now").write_text(listening)
    (tmp_path / "after").write_text(_listening(4242))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "awk").symlink_to(shutil.which("awk"))
    rec = tmp_path / "calls"
    run = subprocess.run([shutil.which("bash"), "-c", "".join([_FUNNEL_STUBS, f"LOG='{tmp_path}'\n", *parts])],
                         cwd=gw, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                         env={"PATH": str(bin_dir), "REC": str(rec), "NOW": str(tmp_path / "now"),
                              "AFTER": str(tmp_path / "after")})
    return run, rec.read_text().splitlines() if rec.exists() else []


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("awk"), reason="needs bash and awk")
@pytest.mark.parametrize("recorded, killed", [("", False), ("4242", True), ("999", False)])
def test_funnel_stops_only_the_gateway_it_recorded(tmp_path, recorded, killed):
    """stop_gateway kills the process listening on GW_PORT only while it is the GW_PID funnel.sh recorded. With none
    recorded, as after an `off` that could not confirm Funnel was gone, a retried `off` leaves alone a gateway someone
    started since. Mechanism: stop_gateway runs with ss showing pid 4242 on the port and kill recording each call."""
    run, calls = _funnel_run(tmp_path, _listening(4242), 'kill() { printf "kill %s\\n" "$*" >> "$REC"; return 1; }\n',
                             f"GW_PID='{recorded}'\n", _funnel_fn("gw_listener_pid"), _funnel_fn("stop_gateway"),
                             "stop_gateway\n")
    assert run.returncode == 0, run.stderr
    assert calls[0] == "tmux kill-session -t gw-gateway", calls
    assert [c for c in calls if c.startswith("kill ")] == (["kill 4242", "kill -0 4242"] if killed else []), calls


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("sha256sum"), reason="needs bash and sha256sum")
def test_funnel_names_a_tmux_session_of_its_own_checkout(tmp_path):
    """Each checkout's funnel.sh starts and ends only its own tmux session, named from the checkout's physical path,
    so an `on` or a retried `off` in one checkout never ends the gateway another checkout started, and one run
    through a symlink to a checkout ends what a run through its real path started. No name starts with gw-gateway,
    which an older funnel.sh ends and tmux matches by prefix. Mechanism: funnel.sh's TMUX_SESS line, run from two
    gateway dirs, from the first again, and from a symlink to the first that bash's $PWD names."""
    line = next(l for l in (HERE / "funnel.sh").read_text().splitlines() if l.startswith("TMUX_SESS="))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "link-to-a").symlink_to(tmp_path / "a")
    names = []
    for checkout in ("a", "b", "a", "link-to-a"):
        run = subprocess.run([shutil.which("bash"), "-c", line + '\necho "$TMUX_SESS"'], cwd=tmp_path / checkout,
                             env={"PATH": os.environ["PATH"], "PWD": str(tmp_path / checkout)},
                             stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
        assert run.returncode == 0, run.stderr
        names.append(run.stdout.strip())
    assert names[0] == names[2] == names[3] != names[1], names
    assert all(re.fullmatch(r"gw-funnel-[0-9a-f]{12}", name) for name in names), names


@pytest.mark.skipif(not shutil.which("bash") or not shutil.which("awk"), reason="needs bash and awk")
def test_funnel_refuses_to_start_a_gateway_whose_apps_do_not_answer(tmp_path):
    """A gateway whose viewer or CUDA Explorer does not answer on 127.0.0.1 would publish only 502s, as for an older
    setup that started them on the tailnet address alone, so start_gateway refuses and names the app, and starts no
    gateway. Mechanism: start_gateway runs with curl answering for port 8765 alone."""
    run, calls = _funnel_run(tmp_path, "", 'curl() { [[ "$*" != *:8321/* ]]; }\n', _funnel_fn("gw_listener_pid"),
                             _funnel_fn("gw_port_taken"), _funnel_fn("start_gateway"), "start_gateway\n")
    assert run.returncode != 0 and "the CUDA Explorer does not answer on 127.0.0.1:8321" in run.stderr, run.stderr
    assert not [c for c in calls if c.startswith("tmux new-session")], calls


def test_a_gateway_behind_a_proxy_on_this_box_keeps_no_shared_count(door_gateway, monkeypatch):
    # bound to loopback (funnel.sh), every client has the proxy's address: one count would lock everyone out
    monkeypatch.setattr(proxy, "BIND", "127.0.0.1")
    port = door_gateway
    for _ in range(12):
        assert _request(port, "POST", _LOGIN, body=b'{"username": "ann", "password": "bad"}')[0] == 403
    assert proxy._JOIN_FAILS == {}


@pytest.mark.parametrize("peer, local, local_ok", [
    ("127.0.0.1", "127.0.0.1", True), ("127.0.0.2", "127.0.0.1", True), ("::1", "::1", True),
    ("::ffff:127.0.0.1", "::ffff:127.0.0.1", True), ("192.0.2.7", "192.0.2.7", True),
    ("::ffff:192.0.2.7", "192.0.2.7", True), ("192.0.2.8", "192.0.2.7", False), ("2001:db8::2", "2001:db8::1", False),
])
def test_a_local_peer_is_loopback_or_the_connections_own_address(peer, local, local_ok):
    """A connection to one of the machine's own addresses has that address at both ends (funnel.sh's tailnet address
    did), and one to loopback has a loopback peer; any other peer is another machine."""
    assert proxy._is_local_peer(peer, local) is local_ok


def test_a_backend_not_on_this_machine_is_sent_nothing(door_gateway, monkeypatch):
    """A test on one machine cannot place a backend elsewhere, so here every connection is taken for one that does not
    end on this machine. A Basic request gets the gateway's 502 saying so, a cookie the 503 of a door that did not
    answer, and a sign-in the 502, and the stand-in backend sees no request and no gate call."""
    monkeypatch.setattr(proxy, "_is_local_peer", lambda peer, local: False)
    port = door_gateway
    code, _h, body = _request(port, "GET", "/secretprefix/app/page", headers=_auth())
    assert code == 502 and b"not on this machine, so nothing was sent" in body
    assert _request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=good"})[0] == 503
    assert _request(port, "POST", _LOGIN, body=b'{"username": "ann", "password": "good"}')[0] == 502
    assert _Backend.seen == []


def test_a_gate_call_to_a_door_not_on_this_machine_is_given_back(visitor_gateway, monkeypatch):
    """A gate call to a door that is not on this machine sent nothing and cost the door nothing, so it is given back
    as one the door refused is: a misplaced door never uses up an address's gate calls or its visitor requests."""
    monkeypatch.setattr(proxy, "_GATE_ASK_LIMIT", 2)
    monkeypatch.setattr(proxy, "_is_local_peer", lambda peer, local: False)
    port = visitor_gateway
    for _ in range(4):                           # more requests than the address has gate calls
        assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=good"})[0] == 503
    assert proxy._GATE_ASKS["127.0.0.1"][1] == 0 and proxy._VISITS == {} and _Backend.seen == []


def test_at_most_half_the_connections_wait_on_gate_calls(door_gateway, monkeypatch):
    """At most _GATE_ASKING_MAX gate calls (half of GW_MAX_CONNECTIONS) are in flight at once. While that many wait on
    a door that answers slowly, a request whose session has no confirmation from the last 30 s gets the 503 of a door
    that did not answer at once, rather than a gate call of its own, so cookies cannot hold the rest of the gateway's
    connections on the door."""
    monkeypatch.setattr(proxy, "_GATE_ASKING_MAX", 2)
    port = door_gateway
    codes = []

    def ask():
        codes.append(_request(port, "GET", "/secretprefix/lineinfo/page", headers={"Cookie": "kg_session=slow"})[0])
    askers = [threading.Thread(target=ask) for _ in range(5)]
    for t in askers:
        t.start()
    for t in askers:
        t.join(20)
    assert len(_gate_calls()) <= 2 and 503 in codes and 200 in codes, (codes, len(_gate_calls()))


def test_a_sign_in_page_query_the_backend_cannot_be_sent_is_a_404(door_gateway):
    port = door_gateway
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"GET " + _LOGIN.encode() + b"?a=\xe9 HTTP/1.1\r\nHost: x\r\n\r\n")
        assert sock.recv(4096).startswith(b"HTTP/1.1 404 ") and _Backend.seen == []


# ---- a visitor with neither Basic nor a session, with the door's preview on (GW_LINEINFO_PREVIEW); the preview
# itself, through a real door and a TLS gateway, is studio/cloud/tests/test_door_preview_in_front.py ----

_PAGE = "/secretprefix/lineinfo/lineinfo/page"          # the door's /lineinfo/page, under one of its snapshot bases


def _seats(monkeypatch, seats, passes, waits=None):
    monkeypatch.setattr(proxy.GatewayServer, "_visitor_seats", threading.BoundedSemaphore(seats))
    monkeypatch.setattr(proxy.GatewayServer, "_visitor_passes", threading.BoundedSemaphore(passes))
    monkeypatch.setattr(proxy.GatewayServer, "_visitor_waits", threading.BoundedSemaphore(
        passes if waits is None else waits))


def _free_seats() -> int:
    return proxy.GatewayServer._visitor_seats._value


def _until(probe, seconds=5.0):
    end = time.monotonic() + seconds
    while not probe():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


@pytest.fixture()
def visitor_gateway(door_gateway, monkeypatch):
    """The door gateway with the preview on, empty counts of visitors and of their seats, and every seat free. Its
    door's preview is public, as the gate said lately, so a visitor's request costs no gate call."""
    monkeypatch.setattr(proxy, "LINEINFO_PREVIEW", True)
    monkeypatch.setattr(proxy, "_VISITS", {})
    monkeypatch.setattr(proxy, "_GATE_ASKS", {})
    monkeypatch.setattr(proxy, "_PREVIEW_ASKS", {})
    monkeypatch.setattr(_Backend, "preview", "public")
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", {proxy._NO_PREVIEW_COOKIE: (float("inf"), True)})
    monkeypatch.setattr(proxy, "_SEATED", {})
    _seats(monkeypatch, 16, 8)
    return door_gateway


def _pages():
    return [s for s in _Backend.seen if s[1] == "/lineinfo/page"]


def _keep(port, path=_PAGE, headers=None, conn=None):
    """A GET on a connection kept open: the connection, and whether the gateway said it would close it."""
    conn = conn or http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path, headers=headers or {})
    r = conn.getresponse()
    r.read()
    assert r.status == 200, (path, r.status)
    return conn, r.will_close


def _is_closed(conn) -> bool:
    conn.sock.settimeout(0.2)
    try:
        return conn.sock.recv(1, socket.MSG_PEEK) == b""
    except socket.timeout:
        return False


def test_a_visitors_requests_are_counted_by_address_before_anything_else(visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_VISITOR_LIMIT", 3)
    port = visitor_gateway
    assert _request(port, "GET", _PAGE)[0] == 200
    assert _request(port, "PUT", _PAGE, body=b"{}")[0] == 401                # a refused request counts too
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=bad"})[0] == 200   # the gate refused it
    for method, body in (("GET", None), ("POST", b"{}")):
        code, got, _b = _request(port, method, _PAGE, body=body)
        assert (code, got["Retry-After"], got["Connection"]) == (429, "60", "close"), method
    assert len(_pages()) == 2 and proxy._VISITS["127.0.0.1"][1] == 3
    assert _request(port, "GET", _PAGE, headers=_auth())[0] == 200          # the gateway's login is never counted


def test_a_visitors_build_posts_one_files_source_on_its_three_paths_only(visitor_gateway):
    """A door whose preview lets visitors build reads up to 96 KiB of a visitor's build and of its two SASS columns
    (door_preview.MAX_BUILD_BODY), so the gateway lets that through on those three paths, spelled exactly so, and keeps
    16 KiB everywhere else. A build or a pane read that comes gzipped may be 1 MiB (door_preview.MAX_PACKED_BODY), on
    those two paths alone."""
    port = visitor_gateway
    base = "/secretprefix/lineinfo/lineinfo/api/"
    assert proxy._VISITOR_PACKED_MAX_BODY == 960 << 10
    gz = {"Content-Encoding": "gzip"}
    # a refusal reads the length alone, so its body need not be that long
    def over(n, coded=False):
        return dict(gz if coded else {}, **{"Content-Length": str(n + 1)})
    for op in ("guest_build", "sass_pane", "sass_pipes"):
        assert _request(port, "POST", base + op, body=b"x" * proxy._VISITOR_BUILD_MAX_BODY)[0] == 200, op
        assert _request(port, "POST", base + op, body=b"x" * (proxy._VISITOR_BUILD_MAX_BODY + 1))[0] == 401, op
        if op == "sass_pipes":                     # never gzipped: the plain cap
            assert _request(port, "POST", base + op, headers=over(proxy._VISITOR_BUILD_MAX_BODY, True),
                            body=b"x")[0] == 401, op
            continue
        assert _request(port, "POST", base + op, headers=gz,
                        body=b"x" * proxy._VISITOR_PACKED_MAX_BODY)[0] == 200, op
        assert _request(port, "POST", base + op, headers=over(proxy._VISITOR_PACKED_MAX_BODY, True),
                        body=b"x")[0] == 401, op
    big = b"x" * (proxy._VISITOR_MAX_BODY + 1)
    for path in (base + "guest_build?again=1", base + "recompile", _PAGE):
        assert _request(port, "POST", path, body=big)[0] == 401, path
    assert [s[1] for s in _Backend.seen if s[0] == "POST"] == [
        "/lineinfo/api/guest_build", "/lineinfo/api/guest_build", "/lineinfo/api/sass_pane", "/lineinfo/api/sass_pane",
        "/lineinfo/api/sass_pipes"]


def test_a_person_behind_an_address_whose_visitors_used_up_its_window_still_gets_in(visitor_gateway, monkeypatch):
    """An office behind one address: its visitors' window is used up, and a person signed in there is not
    refused for it, whether the gate has to be asked about the cookie or confirmed it lately."""
    monkeypatch.setattr(proxy, "_VISITOR_LIMIT", 3)
    port = visitor_gateway
    assert [_request(port, "GET", _PAGE)[0] for _ in range(4)] == [200, 200, 200, 429]
    for _ in range(3):
        assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=good"})[0] == 200
    assert len(_gate_calls()) == 1, "a confirmed cookie is asked about again"
    assert proxy._VISITS["127.0.0.1"][1] == 3 and proxy._GATE_ASKS["127.0.0.1"][1] == 0


def test_gate_calls_for_cookies_that_confirm_nobody_are_limited_by_address(visitor_gateway, monkeypatch):
    """An address has _GATE_ASK_LIMIT gate calls for sessions the gate has not confirmed lately. Past them the gate is
    still asked, and each call is paid for with one of the address's visitor requests: a cookie the gate
    refuses goes the visitor's way, counted once, and one it confirms is a person's, given its count back."""
    monkeypatch.setattr(proxy, "_GATE_ASK_LIMIT", 2)
    port = visitor_gateway
    forged = {"Cookie": "kg_session=forged"}
    # each is asked about, refused and shown the door's preview as a visitor: two within the gate calls, two past them
    assert [_request(port, "GET", _PAGE, headers=forged)[0] for _ in range(4)] == [200] * 4
    assert len(_gate_calls()) == 4 and proxy._GATE_ASKS["127.0.0.1"][1] == 2
    assert proxy._VISITS["127.0.0.1"][1] == 4
    # past them a real person's uncached cookie is asked about too, confirmed, given its count back and cached
    good = {"Cookie": "kg_session=good"}
    assert _request(port, "GET", _PAGE, headers=good)[0] == 200
    assert len(_gate_calls()) == 5 and proxy._VISITS["127.0.0.1"][1] == 4
    assert _request(port, "GET", _PAGE, headers=good)[0] == 200
    assert len(_gate_calls()) == 5 and proxy._VISITS["127.0.0.1"][1] == 4


@pytest.mark.linux
def test_with_the_preview_on_a_gate_the_door_does_not_answer_is_a_503_too(visitor_gateway, monkeypatch, dead_port):
    """With the preview on, a cookie the gate could not judge is not taken for a visitor's either: the person
    gets the 503. A door that refused the connection (down or restarting) gives the gate call back, so an
    outage never uses up the address's calls and leaves its people looking signed out, as visitors, once the
    door is back. A door too slow or failing with a 5xx cost work, so those calls stay spent."""
    monkeypatch.setattr(proxy, "_GATE_ASK_LIMIT", 2)
    monkeypatch.setattr(proxy, "_GATE_TIMEOUT_S", 0.3)
    port, door, good = visitor_gateway, proxy.BACKENDS["lineinfo"], {"Cookie": "kg_session=good"}
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", ("127.0.0.1", dead_port))
    for _ in range(4):                           # more requests than the address has gate calls
        code, got, _b = _request(port, "GET", _PAGE, headers=good)
        assert (code, got["Retry-After"]) == (503, "2")
    assert proxy._GATE_ASKS["127.0.0.1"][1] == 0 and proxy._VISITS == {}
    # the door is back: the cookie is asked about and is a person's, not a visitor's
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", door)
    assert _request(port, "GET", _PAGE, headers=good)[0] == 200
    assert proxy._GATE_ASKS["127.0.0.1"][1] == 0 and proxy._VISITS == {}
    # a slow door and a failing one keep their calls spent; past the limit a call is paid for with a visitor
    # request, which a slow door keeps spent too
    for cookie in ("kg_session=slow", "kg_session=broken"):
        assert _request(port, "GET", _PAGE, headers={"Cookie": cookie})[0] == 503, cookie
    assert proxy._GATE_ASKS["127.0.0.1"][1] == 2
    calls = len(_gate_calls())
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=slow"})[0] == 503
    assert len(_gate_calls()) == calls + 1 and proxy._VISITS["127.0.0.1"][1] == 1
    # and as a gate call is, the visitor request is given back when the door refused the connection, and kept when
    # it failed with a 5xx
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", ("127.0.0.1", dead_port))
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=other"})[0] == 503
    assert proxy._VISITS["127.0.0.1"][1] == 1
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", door)
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=broken"})[0] == 503
    assert proxy._VISITS["127.0.0.1"][1] == 2


# ---- past its gate calls, an address pays for each gate call with one of its visitor requests: a session the
# gate confirms is a person's and is never counted, and one it refuses goes the visitor's way ----

_ACCOUNT = "/secretprefix/lineinfo/_kg/account?state"      # a door page outside the visitor's bases
_OWN = "/secretprefix/lineinfo/lineinfo/own/save"          # a path under them that holds a person's own work
_OWN_PAGE = "/secretprefix/lineinfo/lineinfo/own/page"


def _spend_gate_calls(port, monkeypatch, limit=3):
    """Spend the address's gate calls with made-up session cookies, as a crowd behind the address could; each is
    asked about, refused and taken for a visitor's, and counted as one."""
    monkeypatch.setattr(proxy, "_GATE_ASK_LIMIT", limit)
    for i in range(limit):
        assert _request(port, "GET", _PAGE, headers={"Cookie": f"kg_session=made-up-{i}"})[0] == 200
    assert proxy._GATE_ASKS["127.0.0.1"][1] == limit and proxy._VISITS["127.0.0.1"][1] == limit
    _Backend.seen.clear()


def _unsigned(seen) -> bool:
    return not {k.lower() for k in seen[2]} & _ACTOR


def test_past_its_gate_calls_a_persons_session_is_asked_about_and_stays_a_persons(visitor_gateway, monkeypatch):
    """A crowd of made-up cookies from one address spends its gate calls, and a signed-in person there whose session
    the gate has not confirmed lately is still asked about: confirmed, given back the visitor request the call cost,
    and cached, so their requests reach the door as a person's, on a door page outside the visitor's bases and with a
    POST past the visitor's 16 KiB, and none of them is counted."""
    port = visitor_gateway
    _spend_gate_calls(port, monkeypatch)
    good = {"Cookie": "kg_session=good"}
    code, _h, body = _request(port, "GET", _ACCOUNT, headers=good)
    assert (code, body) == (200, _PERSON_STATE)
    large = b"x" * (proxy._VISITOR_MAX_BODY + 1)
    code, _h, body = _request(port, "POST", _OWN, headers={**good, "Content-Type": "application/json"}, body=large)
    assert (code, body) == (200, b"ok"), "the visitor's body cap"
    assert [s[:2] for s in _Backend.seen] == [("GET", "/_kg/gate"), ("GET", "/_kg/account?state"),
                                              ("POST", "/lineinfo/own/save")]
    assert _Backend.seen[-1][3] == large
    assert all(_unsigned(s) and s[2]["Cookie"] == "kg_session=good" for s in _Backend.seen)
    assert list(proxy._GATE_CACHE) == [hashlib.sha256(b"kg_session=good").hexdigest()]
    assert proxy._VISITS["127.0.0.1"][1] == 3
    # with every confirmation lapsing at once, each request is asked about again and costs the
    # address nothing, so a person never uses up its visitor requests
    monkeypatch.setattr(proxy, "_GATE_TTL_S", 0.0)
    monkeypatch.setattr(proxy, "_VISITOR_LIMIT", 4)
    proxy._GATE_CACHE.clear()
    assert [_request(port, "GET", _ACCOUNT, headers=good)[0] for _ in range(4)] == [200] * 4
    assert len(_gate_calls()) == 1 + 4 and proxy._VISITS["127.0.0.1"][1] == 3


def test_past_its_gate_calls_a_made_up_session_is_a_visitors(visitor_gateway, monkeypatch):
    """A session the gate refuses is a visitor's, past the gate calls as within them: it reaches only what a visitor
    reaches, with a visitor's body cap, unsigned, and each request is counted once, for its gate call."""
    port = visitor_gateway
    _spend_gate_calls(port, monkeypatch)
    forged = {"Cookie": "kg_session=made-up"}
    assert _request(port, "GET", _PAGE, headers=forged)[0] == 200                     # the door's preview
    code, got, body = _request(port, "GET", _ACCOUNT, headers=forged)
    assert (code, body) == (401, b"") and "WWW-Authenticate" not in got               # the gateway's own 401
    own_page = {"Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}"}
    code, _h, _b = _request(port, "POST", "/secretprefix/lineinfo/_kg/account", headers={**forged, **own_page},
                            body=b'{"username": "ann", "password": "a long password"}')
    assert code == 401
    large = b"x" * (proxy._VISITOR_MAX_BODY + 1)
    code, _h, _b = _request(port, "POST", _OWN, headers={**forged, "Content-Type": "application/json"}, body=large)
    assert code == 401, "a person's body cap"
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate", "/lineinfo/page", "/_kg/gate", "/_kg/gate", "/_kg/gate"]
    assert all(_unsigned(s) for s in _Backend.seen)
    assert proxy._GATE_CACHE == {} and proxy._VISITS["127.0.0.1"][1] == 3 + 4
    # nor does it reach another app, the landing page, the closed /mcp, or another spelling of a door page the
    # gateway limits on its exact path; only the gate hears of it
    _Backend.seen.clear()
    for method, path in (("GET", "/secretprefix/viewer/"), ("GET", "/secretprefix/app/page"),
                         ("GET", "/secretprefix/lineinfo/mcp"), ("POST", "/secretprefix//lineinfo/_kg/login"),
                         ("POST", "/secretprefix/lineinfo//_kg/join"), ("GET", "/secretprefix/lineinfo/lineinfo/../x"),
                         ("GET", "/secretprefix/lineinfo/lineinfo/%2e%2e/x"), ("GET", _OWN_PAGE + "#x")):
        code, _h, _b = _request(port, method, path, headers=forged, body=b"{}" if method == "POST" else None)
        assert code in (401, 403), (method, path, code)
    code, got, body = _request(port, "GET", "/secretprefix/", headers=forged)
    assert (code, got["Location"]) == (302, "/secretprefix/lineinfo/") and b"<title>" not in body
    assert {s[1] for s in _Backend.seen} <= {"/_kg/gate"}


def test_past_its_gate_calls_a_session_never_takes_the_bundle_path_to_the_door(visitor_gateway, monkeypatch):
    """The KernelBox bundle path keeps its own rules (_public_bundle) for a session the gate refuses, as for anyone,
    and a visitor never reaches it. With a body length the bundle rule refuses, the right token gets the 401 an
    unknown path gets and never reaches the door, so the serve's answer for a digest it does not offer tells
    nothing."""
    port = visitor_gateway
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", BUNDLE_TOKEN)
    _spend_gate_calls(port, monkeypatch)
    for path in (f"/lineinfo/kbox/bundle/{BUNDLE_TOKEN}/{'b' * 64}.tar.gz",
                 f"/lineinfo/kbox/script/{BUNDLE_TOKEN}/{'b' * 64}/kbox_install.py"):
        code, got, _b = _request(port, "GET", "/secretprefix/lineinfo" + path,
                                 headers={"Cookie": "kg_session=made-up", "Content-Length": "0"})
        assert code == 401 and "WWW-Authenticate" not in got, path
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate"] * 2


def test_past_its_gate_and_visitor_calls_an_unconfirmed_session_gets_the_visitors_429(visitor_gateway, monkeypatch):
    """Once the address has spent its visitor requests too, a session the gate has not confirmed lately gets the
    visitors' 429 without a gate call, a person's too, and one the gate confirmed lately is still a person's and is
    never counted."""
    port = visitor_gateway
    _spend_gate_calls(port, monkeypatch)
    monkeypatch.setattr(proxy, "_VISITOR_LIMIT", 4)
    good, forged = {"Cookie": "kg_session=good"}, {"Cookie": "kg_session=made-up"}
    assert _request(port, "GET", _PAGE, headers=forged)[0] == 200                # the address's last visitor request
    for headers in (good, forged):
        code, got, _b = _request(port, "GET", _ACCOUNT, headers=headers)
        assert (code, got["Retry-After"], got["Connection"]) == (429, "60", "close"), headers
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate", "/lineinfo/page"] and proxy._VISITS["127.0.0.1"][1] == 4
    proxy._GATE_CACHE[hashlib.sha256(b"kg_session=good").hexdigest()] = (time.monotonic() + 30,
                                                                          "guest-pgoodgoodgood")
    assert _request(port, "GET", _ACCOUNT, headers=good)[:3:2] == (200, _PERSON_STATE)


def test_within_its_gate_calls_a_session_is_asked_about_as_before(visitor_gateway, monkeypatch):
    """The gate is asked about a session it has not confirmed lately while its address has gate calls left: a yes is
    cached and its call given back, and a no goes the visitor's way, so outside the visitor's bases it never reaches
    the door."""
    monkeypatch.setattr(proxy, "_GATE_ASK_LIMIT", 3)
    port = visitor_gateway
    good, forged = {"Cookie": "kg_session=good"}, {"Cookie": "kg_session=made-up"}
    for _ in range(2):
        assert _request(port, "GET", _ACCOUNT, headers=good)[:3:2] == (200, _PERSON_STATE)
    assert len(_gate_calls()) == 1 and proxy._GATE_ASKS["127.0.0.1"][1] == 0 and proxy._VISITS == {}
    assert list(proxy._GATE_CACHE) == [hashlib.sha256(b"kg_session=good").hexdigest()]
    _Backend.seen.clear()
    assert _request(port, "GET", _PAGE, headers=forged)[0] == 200                   # the door's preview
    code, got, body = _request(port, "GET", _ACCOUNT, headers=forged)
    assert (code, body) == (401, b"") and "WWW-Authenticate" not in got           # the gateway's own 401
    code, got, _b = _request(port, "GET", "/secretprefix/lineinfo/_kg/console", headers={**forged, "Accept": "text/html"})
    assert code == 302 and got["Location"].startswith(_LOGIN + "?next=")
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate", "/lineinfo/page", "/_kg/gate", "/_kg/gate"]
    assert proxy._GATE_ASKS["127.0.0.1"][1] == 3 and proxy._VISITS["127.0.0.1"][1] == 3


def test_with_the_preview_off_an_address_that_spent_its_gate_calls_changes_nothing(door_gateway, monkeypatch):
    """Without GW_LINEINFO_PREVIEW the gate is asked about every session it has not confirmed lately, whatever the
    address spent, and nothing is counted."""
    monkeypatch.setattr(proxy, "_GATE_ASKS", {"127.0.0.1": [time.monotonic(), proxy._GATE_ASK_LIMIT]})
    monkeypatch.setattr(proxy, "_VISITS", {})
    port = door_gateway
    good, forged = {"Cookie": "kg_session=good"}, {"Cookie": "kg_session=made-up"}
    assert _request(port, "GET", _ACCOUNT, headers=good)[:3:2] == (200, _PERSON_STATE)
    code, got, body = _request(port, "GET", _ACCOUNT, headers=forged)
    assert (code, body) == (401, b"") and "WWW-Authenticate" not in got
    code, got, _b = _request(port, "GET", _OWN_PAGE, headers={**forged, "Accept": "text/html"})
    assert code == 302 and got["Location"].startswith(_LOGIN + "?next=")
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate", "/_kg/account?state", "/_kg/gate", "/_kg/gate"]
    assert proxy._GATE_ASKS["127.0.0.1"][1] == proxy._GATE_ASK_LIMIT and proxy._VISITS == {}


def test_the_table_of_visitors_keeps_the_newest_and_a_window_ends(monkeypatch):
    # imported here, so that a copy of this file alone, with no helpers on its path, still collects
    from module_clock import Clock
    now = [100.0]
    monkeypatch.setattr(proxy, "time", Clock(monotonic=lambda: now[0]))
    table = {}
    monkeypatch.setattr(proxy, "_VISITOR_MAX_ADDRS", 2)
    assert [proxy._take(table, "a", 2) is not None for _ in range(3)] == [True, True, False]
    proxy._take(table, "b", 2), proxy._take(table, "c", 2)
    assert list(table) == ["b", "c"]
    row = table["b"]
    proxy._give_back(row)
    proxy._give_back(row)                        # never below nothing
    assert table["b"][1] == 0
    # a count given back after its window ended goes to that window, never to the next
    late = proxy._take(table, "b", 2)
    now[0] += proxy._VISITOR_WINDOW_S
    assert proxy._take(table, "b", 2) and proxy._take(table, "b", 2)
    proxy._give_back(late)
    assert proxy._take(table, "b", 2) is None


def test_a_gateway_behind_a_proxy_on_this_box_counts_no_visitor(visitor_gateway, monkeypatch):
    # bound to loopback (funnel.sh), every visitor has the proxy's address: one count would turn everyone away
    monkeypatch.setattr(proxy, "BIND", "127.0.0.1")
    monkeypatch.setattr(proxy, "_VISITOR_LIMIT", 2)
    assert [_request(visitor_gateway, "GET", _PAGE)[0] for _ in range(4)] == [200] * 4
    assert proxy._VISITS == {}


def test_a_visitor_reaches_only_the_prefix_root_the_doors_root_and_its_snapshot_bases(visitor_gateway):
    """The door's snapshot bases, and /isa/, the ISA viewer's new base there, let through ahead of the door's own
    move to it."""
    port = visitor_gateway
    for path, door in (("/secretprefix/lineinfo", "/"), ("/secretprefix/lineinfo/", "/"),
                       (_PAGE + "?k=1", "/lineinfo/page?k=1"), ("/secretprefix/lineinfo/isa/api/x", "/isa/api/x"),
                       ("/secretprefix/lineinfo/viewer/api/x", "/viewer/api/x")):
        _Backend.seen.clear()
        assert _request(port, "GET", path)[0] == 200, path
        assert [s[1] for s in _Backend.seen] == [door], path
    code, headers, _b = _request(port, "GET", "/secretprefix/")
    # the prefix root holds no seat, so its connection closes
    assert (code, headers["Location"], headers["Connection"]) == (302, "/secretprefix/lineinfo/", "close")


def _answers(port, requests) -> list:
    """What each request gets, as a client can tell answers apart, and what reached the backend."""
    _Backend.seen.clear()
    out = []
    for method, path in requests:
        body = b'{"username": "ann", "password": "bad", "code": "x"}' if method == "POST" else None
        headers = {"Accept": "text/html"} if method == "GET" else {"Content-Type": "application/json"}
        code, got, data = _request(port, method, path, headers=headers, body=body)
        out.append((method, path, code, got.get("Location"), got.get("WWW-Authenticate"), data))
    return out + [[s[1] for s in _Backend.seen]]


_BUNDLE = f"/secretprefix/lineinfo/lineinfo/kbox/bundle/{BUNDLE_TOKEN}/{'b' * 64}.tar.gz"
# Controls and bundles keep their refusals with the preview on. Other refused pages return to the public IDE.
_NOT_A_VISITORS = [
    ("POST", "/secretprefix//lineinfo/_kg/login"), ("POST", "/secretprefix///lineinfo/_kg/join"),
    ("POST", "/secretprefix/lineinfo/_kg/login/"), ("POST", "/secretprefix/lineinfo//_kg/login"),
    ("POST", "/secretprefix/lineinfo/lineinfo/../_kg/login"), ("GET", "/secretprefix//lineinfo/_kg/login"),
    ("GET", "/secretprefix/lineinfo/_kg/api/status"), ("GET", "/secretprefix/lineinfo/_kg/account"),
    ("GET", "/secretprefix/lineinfo/_kg/gate"), ("POST", "/secretprefix/lineinfo/_kg/invite"),
    ("GET", "/secretprefix/lineinfo/_kg/console"), ("GET", "/secretprefix/lineinfo/lineinfo/../_kg/console"),
    ("GET", "/secretprefix/lineinfo/lineinfo/%2e%2e/_kg/console"), ("GET", "/secretprefix/lineinfo/mcp"),
    ("GET", "/secretprefix/lineinfo/lineinfo/kbox/script/x"), ("GET", _BUNDLE), ("GET", _BUNDLE + "#junk"),
    ("GET", _BUNDLE.replace("lineinfo/lineinfo/", "lineinfo/")),
]
_GUEST_REDIRECTS = [
    "/secretprefix/lineinfo/viewer/%2E./x", "/secretprefix/lineinfo/isa/%2E./x", "/secretprefix/lineinfo/isa//x",
    "/secretprefix/lineinfo/lineinfo/./page", "/secretprefix/lineinfo/lineinfo//page",
    "/secretprefix//lineinfo/lineinfo/page", _PAGE + "#x", "/secretprefix/lineinfo/x",
    "/secretprefix/lineinfo/lineinfo", "/secretprefix/lineinfo/_kg/line",
]


def test_a_public_preview_returns_refused_pages_to_the_mounted_root(visitor_gateway):
    html = {"Accept": "text/html", "Referer": "https://elsewhere.example/"}
    for path in _GUEST_REDIRECTS:
        for method in ("GET", "HEAD"):
            code, got, body = _request(visitor_gateway, method, path + "?next=//elsewhere.example/&return=/x",
                                       headers=html)
            assert (code, got["Location"], body) == (302, "/secretprefix/lineinfo/", b""), path
            assert got["Cache-Control"] == "no-store" and "Set-Cookie" not in got
    for path in ("account", "owner", "admin", "console"):
        code, got, _ = _request(visitor_gateway, "GET", "/secretprefix/lineinfo/_kg/" + path, headers=html)
        assert (code, got["Location"]) == (302, _LOGIN + "?next=/_kg/" + path)
    for method in ("GET", "POST"):
        code, got, body = _request(visitor_gateway, method, "/secretprefix/lineinfo/_kg/line")
        assert (code, got.get("X-KG-Preview"), body) == (401, "1", b"")
        assert "Location" not in got and "Set-Cookie" not in got
    assert _Backend.seen == []


@pytest.mark.parametrize("token", ["", BUNDLE_TOKEN])
def test_with_the_preview_on_every_other_spelling_of_the_doors_pages_is_answered_as_with_it_off(
        visitor_gateway, monkeypatch, token):
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", token)
    requests = [r for r in _NOT_A_VISITORS if not (token and r[1] == _BUNDLE)]   # the exact path passes on its own
    monkeypatch.setattr(proxy, "LINEINFO_PREVIEW", False)
    off = _answers(visitor_gateway, requests)
    monkeypatch.setattr(proxy, "LINEINFO_PREVIEW", True)
    on = _answers(visitor_gateway, requests)
    assert on == off
    assert on[-1] == [] and all(a[2] in (302, 401, 403, 404) for a in on[:-1]), on


def test_the_exact_bundle_path_keeps_its_own_rules_with_the_preview_on(visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "BUNDLE_TOKEN", BUNDLE_TOKEN)
    code, _h, data = _request(visitor_gateway, "GET", _BUNDLE)   # a digest the serve does not offer: masked
    assert (code, data) == (401, b"") and [s[1] for s in _Backend.seen] == [_BUNDLE[len("/secretprefix/lineinfo"):]]


def test_a_visitor_with_two_cookie_fields_is_refused_before_the_gate_or_the_door(visitor_gateway):
    conn = http.client.HTTPConnection("127.0.0.1", visitor_gateway, timeout=5)
    conn.putrequest("GET", _PAGE)
    conn.putheader("Cookie", "kg_session=good")
    conn.putheader("Cookie", "other=1")
    conn.endheaders()
    r = conn.getresponse()
    assert (r.status, r.read(), r.will_close) == (401, b"", True)
    conn.close()
    assert _Backend.seen == []


def test_a_visitors_request_reaches_the_door_unsigned_with_its_own_address(visitor_gateway):
    forged = {"Authorization": "Bearer " + "x" * 32, "X-Forwarded-For": "203.0.113.9", "Cookie": "kg_session=bad",
              "X-KScope-Actor": "alice", "X-KScope-Actor-Ts": "1", "X-KScope-Actor-Sig": "0" * 64}
    assert _request(visitor_gateway, "GET", _PAGE + "?k=1", headers=forged)[0] == 200
    sent = {k.lower(): v for k, v in _Backend.seen[-1][2].items()}
    assert not _ACTOR & set(sent), sent                      # no signature, and no Authorization
    assert sent["x-forwarded-for"] == "127.0.0.1" and sent["cookie"] == "kg_session=bad"
    assert [s[1] for s in _Backend.seen] == ["/_kg/gate", "/lineinfo/page?k=1"]   # the gate refused the cookie first


def test_one_address_holds_at_most_six_seats_and_its_other_requests_pass(visitor_gateway, monkeypatch):
    port = visitor_gateway                       # bound to 0.0.0.0, so the gateway tells addresses apart
    held = [_keep(port) for _ in range(proxy._VISITOR_SEATS_PER_ADDRESS)]
    assert [w for _c, w in held] == [False] * 6 and proxy._SEATED == {"127.0.0.1": 6} and _free_seats() == 10
    conn, will_close = _keep(port)
    assert will_close, "the address's seventh connection passes, and closes"
    conn.close()
    for conn, _w in held:
        conn.close()
    _until(lambda: _free_seats() == 16 and proxy._SEATED == {})
    # bound to loopback, every client has the proxy's address, so nobody is held to six
    monkeypatch.setattr(proxy, "BIND", "127.0.0.1")
    held = [_keep(port) for _ in range(8)]
    assert not any(w for _c, w in held) and proxy._SEATED == {} and _free_seats() == 8
    for conn, _w in held:
        conn.close()


def test_a_seat_held_past_its_time_ends_with_the_next_reply(visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_VISITOR_SEAT_S", 0.5)
    conn, will_close = _keep(visitor_gateway)
    assert not will_close
    time.sleep(0.6)
    conn, will_close = _keep(visitor_gateway, conn=conn)
    assert will_close, "the seat outlived its time"
    conn.close()


def test_a_request_pipelined_behind_a_passing_one_is_dropped_with_the_connection(visitor_gateway, monkeypatch):
    _seats(monkeypatch, 0, 1)
    one = f"GET {_PAGE} HTTP/1.1\r\nHost: x\r\n\r\n".encode()
    with socket.create_connection(("127.0.0.1", visitor_gateway), timeout=5) as sock:
        sock.sendall(one + one)
        data = b""
        while chunk := sock.recv(65536):
            data += chunk
    assert data.count(b"HTTP/1.1 ") == 1 and b"Connection: close" in data and len(_pages()) == 1


def test_only_a_seated_connection_waits_the_visitors_short_idle_time(visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_VISITOR_IDLE_TIMEOUT", 0.3)
    port = visitor_gateway
    visitor, _w = _keep(port)
    basic, _w = _keep(port, headers=_auth())
    person, _w = _keep(port, headers={"Cookie": "kg_session=good"})
    # a seated connection that signs in, with Basic or a person's cookie, gives its seat back and waits as long as
    # anyone's
    signed_in, _w = _keep(port)
    cookie_in, _w = _keep(port)
    assert _free_seats() == 13
    _keep(port, headers=_auth(), conn=signed_in)
    _keep(port, headers={"Cookie": "kg_session=good"}, conn=cookie_in)
    assert _free_seats() == 15
    time.sleep(1.0)
    conns = (visitor, basic, person, signed_in, cookie_in)
    assert [_is_closed(c) for c in conns] == [True, False, False, False, False]
    for conn in conns:
        conn.close()


def test_a_visitor_seat_comes_back_when_the_connection_ends_in_an_error(visitor_gateway, monkeypatch):
    _seats(monkeypatch, 1, 0)

    def broken(self, *args, **kwargs):
        raise RuntimeError("the handler broke")
    monkeypatch.setattr(proxy.Handler, "_proxy", broken)
    with pytest.raises((http.client.HTTPException, OSError)):
        _request(visitor_gateway, "GET", _PAGE)
    # finish() runs before the socket is closed, so the client's seeing the close means the seat is back
    assert _free_seats() == 1


def _slow_body(port, headers: str, path: str = _PAGE, body: bytes = b'{"a": 1}', piece: int = 1) -> bytes:
    """A POST to ``path`` whose ``body`` comes ``piece`` bytes every 0.25 s, by default eight bytes one at a time; what
    came back before the connection closed, also when the gateway closed it while the body was still coming."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(body)}\r\nConnection: close\r\n{headers}\r\n".encode())
        try:
            for at in range(0, len(body), piece):
                time.sleep(0.25)
                sock.sendall(body[at:at + piece])
        except (BrokenPipeError, ConnectionResetError):
            pass                                          # closed by the gateway: what it sent first is still read
        data = b""
        try:
            while chunk := sock.recv(65536):
                data += chunk
        except ConnectionResetError:
            pass
        return data


def test_a_visitor_sending_a_slow_body_is_cut_off_at_its_deadline_and_a_signed_in_client_is_not(
        visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_VISITOR_BODY_S", 0.6)
    assert _slow_body(visitor_gateway, "") == b"" and _pages() == []
    basic = "Authorization: " + _auth()["Authorization"] + "\r\n"
    assert _slow_body(visitor_gateway, basic).startswith(b"HTTP/1.1 200 ") and len(_pages()) == 1


@pytest.mark.parametrize("which", ["join", "login", "logout"])
def test_a_door_post_sent_slowly_is_cut_off_at_the_visitors_body_deadline(door_gateway, monkeypatch, which):
    """A join, sign-in or sign-out passes without Basic, so its body has a visitor's deadline, in all and not per read:
    sent a byte every 0.25 s, it gets no answer once 0.6 s have passed, and the door never sees it."""
    monkeypatch.setattr(proxy, "_VISITOR_BODY_S", 0.6)
    path = {"join": _JOIN, "login": _LOGIN, "logout": _LOGOUT}[which]
    assert _slow_body(door_gateway, "", path) == b""
    assert [s for s in _Backend.seen if s[0] == "POST"] == []


def test_a_persons_post_sent_slowly_is_cut_off_at_its_deadline(visitor_gateway, monkeypatch):
    """A person's request, one the door's cookie lets in, must send its body within the visitor's allowance and one
    second more for each 32 KiB it declares, in all and not per read, so one account cannot hold connections by
    sending bodies slowly: eight bytes sent a byte every 0.25 s, 2 s in all, get no answer once 0.6 s have passed,
    and the door never sees them. A body of 512 KiB has 16.6 s in all, so the same person's, sent in 47 pieces over
    11.75 s, reaches the door, where one second for each 64 KiB would have cut it off after 8.6 s, even had its
    deadline started 3 s late. The gate confirms the person's session before either body, so its answer takes none of
    a body's time. A client with the gateway's login keeps an inactivity bound for its body, as before."""
    monkeypatch.setattr(proxy, "_VISITOR_BODY_S", 0.6)
    person = "Cookie: kg_session=good\r\n"
    assert _request(visitor_gateway, "GET", _PAGE, headers={"Cookie": "kg_session=good"})[0] == 200
    _Backend.seen.clear()
    assert _slow_body(visitor_gateway, person) == b"" and _pages() == []
    large = b"x" * (512 << 10)
    assert _slow_body(visitor_gateway, person, body=large, piece=11 << 10).startswith(b"HTTP/1.1 200 ")
    assert [s[3] for s in _pages()] == [large]
    basic = "Authorization: " + _auth()["Authorization"] + "\r\n"
    assert _slow_body(visitor_gateway, basic).startswith(b"HTTP/1.1 200 ") and len(_pages()) == 2


@pytest.mark.linux
def test_one_accounts_requests_in_flight_are_capped_whatever_its_sessions_and_addresses(visitor_gateway):
    """One account, the one the door's gate names, may have at most 32 requests in flight at once, from however many
    of its sessions and addresses: here two sessions of one person have 32 requests held at the door, each from an
    address of its own. Up to 16 more of its requests wait up to 2 s for a place: the gateway's 64 connections, less a
    quarter of them rounded down, less the 32. So a cold page load's burst waits rather than failing, and a quarter of
    the connections stays clear of the account's requests being handled or waiting. Of 17 more sent one right after
    another on either session, one gets a 503 at once, which shows that 16 wait. Another person's request sent only
    then is answered while all 16 still wait, and each of the 16 gets a 503 that says to come back in 2 s only when
    its own wait is over, at least 1.5 s after it was sent. None of the 17 reaches the door. On a gateway that lets
    only 8 wait, as main did before this bound, nine of the 17 get the 503 at once, so this fails there. Then the 17
    are sent again on the same connections, and once the one past the 16 waiting has its 503, eight of the 32 end and
    the 16 waiting take the places given back in turn, each before its wait is over. Each request is stamped before it
    is sent, so a waiter's 503 comes at least 2 s after its stamp whatever the test's own stalls, and each answer is
    stamped when select sees it, not when the test reads it. So only stalls, of the test or of the gateway, that add up
    to 1.5 s around one request, between its stamp and the moment select sees its answer, or that hold back the other
    person or the release, can fail a gateway that keeps this rule."""
    port, sessions, other = visitor_gateway, ("kg_session=good", "kg_session=twin"), "kg_session=slow"
    for cookie in (*sessions, other):                 # the gate's yes for each, kept 30 s, so none below asks it
        assert _request(port, "GET", _PAGE, headers={"Cookie": cookie})[0] == 200
    _Backend.seen.clear()
    turned_away = (503, "2", "text/plain; charset=utf-8")
    holds, conns, sent, arrived = [_Held() for _ in range(32)], [], {}, {}
    # the 17 and the other person all come from 127.0.0.1, which neither gateway caps per address
    crowd = [http.client.HTTPConnection("127.0.0.1", port, timeout=10) for _ in range(17)]
    conns += crowd

    def send_crowd():
        """One of the account's requests on each of the crowd's connections, on its two sessions in turn, each sent
        whole before the next, with a time taken just before it was sent."""
        arrived.clear()
        for i, conn in enumerate(crowd):
            sent[conn] = time.monotonic()
            conn.request("GET", _PAGE, headers={"Cookie": sessions[i % 2]})

    def watch(watched, enough):
        """Wait up to 10 s, until ``enough()``, for answers on the ``watched`` connections: each answer goes into
        ``arrived``, read whole, with the time select saw it come."""
        end = time.monotonic() + 10
        while not enough():
            waiting = {conn.sock: conn for conn in watched if conn not in arrived}
            left = end - time.monotonic()
            if not waiting or left <= 0:
                return
            ready, _w, _x = select.select(list(waiting), [], [], left)
            at = time.monotonic()
            for sock in ready:
                response = waiting[sock].getresponse()
                response.read()
                arrived[waiting[sock]] = (response, at)

    def refusal(response):
        return response.status, response.headers["Retry-After"], response.headers["Content-Type"]
    try:
        for i, held in enumerate(holds):
            # each from an address of its own, which shows that the account is counted across its addresses
            conns.append(http.client.HTTPConnection("127.0.0.1", port, timeout=10,
                                                    source_address=(f"127.0.0.{2 + i}", 0)))
            conns[-1].request("GET", f"/secretprefix/lineinfo/held?id={held.id}",
                              headers={"Cookie": sessions[i % 2]})
        assert all(held.started.wait(5) for held in holds), "the door holds all 32"
        send_crowd()
        watch(crowd, lambda: arrived)                 # the one past the 16 waiting
        person = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conns.append(person)
        person.request("GET", _PAGE, headers={"Cookie": other})
        watch([*crowd, person], lambda: len(arrived) == len(crowd) + 1)
        assert len(arrived) == len(crowd) + 1, "every request is answered"
        # a waiter's 503 comes 2 s after the gateway read it, so at least 1.5 s after it was sent
        waited = {conn: arrived[conn][1] - sent[conn] >= 1.5 for conn in crowd}
        at_once = [refusal(arrived[conn][0]) for conn in crowd if not waited[conn]]
        assert at_once == [turned_away], "only the one past the 16 waiting, at once"
        waiters = [conn for conn in crowd if waited[conn]]
        assert [refusal(arrived[conn][0]) for conn in waiters] == [turned_away] * 16, "each waited 2 s, then a 503"
        answer, answered_at = arrived[person]
        assert answer.status == 200, "another person is answered"
        assert all(arrived[conn][1] > answered_at for conn in waiters), "while the 16 still wait"
        assert len(_pages()) == 1, "only the other person's request reached the door"
        send_crowd()                                  # on the same connections, which each 503 kept
        watch(crowd, lambda: arrived)
        assert [refusal(response) for response, _at in arrived.values()] == [turned_away], "16 wait again"
        for held in holds[:8]:
            held.let_go.set()
        watch(crowd, lambda: len(arrived) == len(crowd))
        # each of the 16 still had most of its 2 s left, and a 503 would come only once that was over
        statuses = sorted(response.status for response, _at in arrived.values())
        assert statuses == [200] * 16 + [503], "the places given back are taken by the 16 waiting"
    finally:
        for held in holds:
            held.let_go.set()
        for conn in conns:
            conn.close()


_HUGE = 24 << 20      # past the kernel's send buffer (4 MiB on these boxes), so a reader that stops holds the write


def _slow_read(port, headers: str) -> int:
    """A GET of a huge reply whose reader waits 1.5 s before it reads: how many bytes of the reply it gets."""
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    sock.settimeout(10)
    sock.connect(("127.0.0.1", port))
    with sock:
        sock.sendall(f"GET /secretprefix/lineinfo/lineinfo/huge HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                     f"{headers}\r\n".encode())
        time.sleep(1.5)
        got = 0
        try:
            while chunk := sock.recv(1 << 20):
                got += len(chunk)
        except ConnectionResetError:
            pass
        return got


def test_a_visitor_reading_slowly_is_cut_off_at_the_replys_deadline_and_a_signed_in_client_is_not(
        visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_VISITOR_REPLY_S", 0.5)
    assert _slow_read(visitor_gateway, "") < _HUGE
    assert _slow_read(visitor_gateway, "Authorization: " + _auth()["Authorization"] + "\r\n") > _HUGE


@pytest.mark.parametrize("framing", ["close", "trickled-chunks", "http/0.9"])
def test_a_visitors_stream_ends_at_its_replys_deadline_while_the_door_pauses(visitor_gateway, monkeypatch, capfd,
                                                                             framing):
    """A visitor's reply has _VISITOR_REPLY_S from its first byte, and every wait for the door's next bytes is cut at
    that deadline too, and the hop to the door closed: a door that sends a line and pauses, framing its stream as the
    real door does (Connection: close, its end the close: frontdoor.py _proxy_stream), or one that sends a chunk's
    size a byte at a time, cannot hold the visitor's seat past it. Nor can a request that says HTTP/0.9, whose reply
    sends no head, so its first byte comes only after the wait for the door."""
    monkeypatch.setattr(proxy, "_VISITOR_REPLY_S", 0.5)
    stop, hop_closed = threading.Event(), threading.Event()

    class Door(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            if framing == "trickled-chunks":
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b'9\r\n{"n": 1}\n\r\n')
            else:
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'{"n": 1}\n')
            self.wfile.flush()
            try:
                while not stop.wait(0.1):
                    if framing == "trickled-chunks":
                        self.wfile.write(b"0")             # a chunk-size line that never ends
                        self.wfile.flush()
                    # the gateway sends nothing after its request, so a readable hop is one it closed
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1):
                        hop_closed.set()
                        return
            except OSError:
                hop_closed.set()

    door = ThreadingHTTPServer(("127.0.0.1", 0), Door)
    door.daemon_threads = True
    testserve.serve(door)
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", ("127.0.0.1", door.server_address[1]))
    version = "HTTP/0.9" if framing == "http/0.9" else "HTTP/1.1"
    try:
        with socket.create_connection(("127.0.0.1", visitor_gateway), timeout=5) as sock:
            sock.sendall(f"GET /secretprefix/lineinfo/lineinfo/stream {version}\r\nHost: x\r\n\r\n".encode())
            t0, got = time.monotonic(), b""
            while chunk := sock.recv(65536):
                got += chunk
            took = time.monotonic() - t0
        assert b'{"n": 1}' in got and took < 3, (took, got)
        assert got.startswith(b'{"n": 1}' if framing == "http/0.9" else b"HTTP/1.1 200 "), got
        assert hop_closed.wait(5)
    finally:
        stop.set()
        door.shutdown()
        door.server_close()
    assert "Traceback" not in capfd.readouterr().err


def test_no_client_header_that_says_where_a_request_came_from_reaches_a_backend(gateway):
    """The gateway writes X-Forwarded-For, X-Forwarded-Proto and X-Forwarded-Prefix itself, and drops the client's
    Forwarded, X-Real-IP and every X-Forwarded-*, so a backend that read one could not be told a false origin."""
    sent = {"Forwarded": "for=10.0.0.1;proto=https", "X-Real-IP": "10.0.0.1", "X-Forwarded-Port": "443",
            "X-Forwarded-Server": "elsewhere", "X-Forwarded-Host": "elsewhere.example"}
    assert _request(gateway, "GET", "/secretprefix/app/page", headers={**_auth(), **sent})[0] == 200
    seen = {k.lower(): v for k, v in _Backend.seen[-1][2].items()}
    assert not set(seen) & {k.lower() for k in sent}, seen
    assert (seen["x-forwarded-for"], seen["x-forwarded-proto"]) == ("127.0.0.1", "https")


def test_a_length_or_a_basic_name_int_or_compare_digest_refuses_gets_an_answer_and_no_traceback(gateway, capfd):
    """A Content-Length of 5,000 digits, which int() refuses, gets the 413 any body too long gets, or on a path that
    reads no body the answer it gets and a close. A Basic user name or password above ASCII, which compare_digest
    refuses in a str, gets the 401 a wrong one gets."""
    conn = _raw_request(gateway, "POST", "/secretprefix/app/x", headers=_auth(), length="9" * 5000, body=None)
    assert conn.getresponse().status == 413
    conn.close()
    conn = _raw_request(gateway, "POST", "/secretprefix/app/x", headers=_auth(), length="0" * 20 + "1", body=b"x")
    assert conn.getresponse().status == 200 and _Backend.seen[-1][3] == b"x"
    conn.close()
    conn = _raw_request(gateway, "GET", "/", headers={}, length="9" * 5000, body=None)
    response = conn.getresponse()
    assert (response.status, response.getheader("Connection")) == (200, "close")
    conn.close()
    for user, password in (("é", "x"), ("alice", "correct horsé")):
        code, got, _b = _request(gateway, "GET", "/secretprefix/app/", headers=_auth(user, password))
        assert code == 401 and got["WWW-Authenticate"].startswith("Basic "), (user, password)
    assert "Traceback" not in capfd.readouterr().err


def test_visitor_seats_fit_in_half_the_gateways_connections_and_the_preview_needs_a_door(tmp_path, monkeypatch):
    monkeypatch.delenv("GW_APPS", raising=False)
    monkeypatch.delenv("GW_BIND", raising=False)
    _seats(monkeypatch, 16, 8)                   # put back afterwards: _configure replaces them
    env = tmp_path / "gateway.env"
    base = ["GW_PORT=4444", "GW_PREFIX=abcdefgh", "GW_USER=u", "GW_PASS=p", "GW_APPS=lineinfo:8321"]
    door = ["GW_LINEINFO_DOOR=1"]
    preview = door + ["GW_LINEINFO_PREVIEW=1"]

    def configure(lines, visitors=None, connections=64):
        monkeypatch.setattr(proxy, "MAX_CONNECTIONS", connections)
        if visitors is None:
            monkeypatch.delenv("GW_VISITOR_CONNECTIONS", raising=False)
        else:
            monkeypatch.setenv("GW_VISITOR_CONNECTIONS", visitors)
        env.write_text("\n".join(base + lines))
        proxy._configure(env)
        return proxy.LINEINFO_PREVIEW, _free_seats(), proxy.GatewayServer._visitor_passes._value

    try:
        assert configure([]) == (False, 16, 8)
        assert configure(door + ["GW_LINEINFO_PREVIEW=0"]) == (False, 16, 8)
        assert configure(preview) == (True, 16, 8)                    # with 8 waiters, 32 of 64
        assert proxy.GatewayServer._visitor_waits._value == 8
        assert configure(preview, "15") == (True, 15, 7)
        assert configure(preview, connections=8) == (True, 2, 1)      # 4 of 8
        assert configure(preview, connections=2) == (True, 1, 0)      # no passing place, so nobody waits
        assert proxy.GatewayServer._visitor_waits._value == 0
        for value, connections in (("17", 64), ("2", 2), ("0", 64), ("x", 64), ("-1", 64), ("8 8", 64)):
            with pytest.raises(SystemExit, match="GW_VISITOR_CONNECTIONS must be a whole number from 1 to"):
                configure(preview, value, connections)
        with pytest.raises(SystemExit, match="needs a larger GW_MAX_CONNECTIONS"):
            configure(preview, connections=1)
        # a bad value never stops a gateway that shows no preview
        assert configure(door, "junk")[0] is False
        for lines, why in ((["GW_LINEINFO_PREVIEW=1"], "needs GW_LINEINFO_DOOR=1"),
                           (["GW_LINEINFO_PUBLIC=1", "GW_LINEINFO_PREVIEW=1"], "needs GW_LINEINFO_DOOR=1"),
                           (door + ["GW_LINEINFO_PREVIEW=yes"], "GW_LINEINFO_PREVIEW must be 0 or 1")):
            with pytest.raises(SystemExit, match=why):
                configure(lines)
    finally:
        proxy.LINEINFO_DOOR = proxy.LINEINFO_PUBLIC = proxy.LINEINFO_PREVIEW = False


def _held_post(port):
    """A visitor's POST whose two bytes of body have not been sent: it holds its seat or passing place."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("POST", _PAGE)
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", "2")
    conn.endheaders()
    return conn


def test_a_visitor_with_no_seat_waits_briefly_for_a_passing_place(visitor_gateway, monkeypatch):
    port = visitor_gateway
    _seats(monkeypatch, 0, 1)
    held = _held_post(port)
    _until(lambda: proxy.GatewayServer._visitor_passes._value == 0)
    threading.Timer(0.3, held.send, (b"{}",)).start()              # the held request ends a moment later
    assert _request(port, "GET", _PAGE)[0] == 200, "the visitor did not wait for the passing place"
    assert held.getresponse().status == 200
    held.close()
    # nobody frees one: a 503 once the wait is over
    monkeypatch.setattr(proxy, "_VISITOR_PASS_WAIT_S", 0.3)
    held = _held_post(port)
    _until(lambda: proxy.GatewayServer._visitor_passes._value == 0)
    start = time.monotonic()
    code, headers, _b = _request(port, "GET", _PAGE)
    assert (code, headers["Retry-After"], headers["Connection"]) == (503, "2", "close")
    assert time.monotonic() - start >= 0.3
    held.send(b"{}")
    held.getresponse().read()
    held.close()


def test_visitors_waiting_for_a_passing_place_are_no_more_than_the_passing_places(visitor_gateway, monkeypatch):
    port = visitor_gateway
    _seats(monkeypatch, 0, 1)
    held = _held_post(port)
    _until(lambda: proxy.GatewayServer._visitor_passes._value == 0)
    waiting = threading.Thread(target=_request, args=(port, "GET", _PAGE))
    waiting.start()
    _until(lambda: proxy.GatewayServer._visitor_waits._value == 0)
    start = time.monotonic()
    code, headers, _b = _request(port, "GET", _PAGE)              # nobody may wait beside the one waiting
    assert (code, headers["Retry-After"]) == (503, "2") and time.monotonic() - start < 0.5
    waiting.join(5)
    held.send(b"{}")
    held.getresponse().read()
    held.close()


def test_with_no_passing_place_a_visitor_with_no_seat_does_not_wait(visitor_gateway, monkeypatch):
    port = visitor_gateway
    _seats(monkeypatch, 1, 0)
    held = _held_post(port)
    _until(lambda: _free_seats() == 0)
    start = time.monotonic()
    assert _request(port, "GET", _PAGE)[0] == 503 and time.monotonic() - start < 0.5
    held.send(b"{}")
    held.getresponse().read()
    held.close()


def test_the_owner_gets_through_while_visitors_hold_every_place_they_may(visitor_gateway, monkeypatch):
    """With room for 8 connections, visitors hold a seat and a passing place, and 6 more arrive at once: one may
    wait for the passing place and the other 5 are turned away at once, so they do not hold the owner's room."""
    port = visitor_gateway
    monkeypatch.setattr(proxy.GatewayServer, "_slots", threading.BoundedSemaphore(8))
    monkeypatch.setattr(proxy, "_VISITOR_PASS_WAIT_S", 3.0)
    _seats(monkeypatch, 1, 1)
    held = [_held_post(port), _held_post(port)]                 # the seat and the passing place
    _until(lambda: _free_seats() == 0 and proxy.GatewayServer._visitor_passes._value == 0)
    answers = []
    crowd = [threading.Thread(target=lambda: answers.append(_request(port, "GET", _PAGE)[0])) for _ in range(6)]
    for t in crowd:
        t.start()
    try:
        _until(lambda: answers.count(503) == 5)
        assert proxy.GatewayServer._visitor_waits._value == 0          # the one waiting is still waiting
        assert [_request(port, "GET", _PAGE, headers=_auth())[0] for _ in range(5)] == [200] * 5
    finally:
        for conn in held:
            conn.send(b"{}")
            conn.getresponse().read()
            conn.close()
        for t in crowd:
            t.join(10)
    assert sorted(answers) == [200] + [503] * 5


def test_a_visitors_target_with_a_byte_above_ascii_is_refused_with_no_traceback(visitor_gateway, capfd):
    port = visitor_gateway
    for target in (_PAGE + "\xff", _PAGE + "?q=\xff", _PAGE + "?q=\x7f"):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(f"GET {target} HTTP/1.1\r\nHost: x\r\n\r\n".encode("latin-1"))
            assert sock.recv(4096).startswith(b"HTTP/1.1 401 "), repr(target)
    assert _Backend.seen == [] and "Traceback" not in capfd.readouterr().err


def test_a_seat_older_than_its_time_ends_whatever_the_connection_asks_next(visitor_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_VISITOR_SEAT_S", 0.5)
    port = visitor_gateway
    conn, will_close = _keep(port)
    assert not will_close and _free_seats() == 15
    # the bare root is no preview request: it gives the seat back, and the seat's age still counts
    conn, will_close = _keep(port, path="/", conn=conn)
    assert not will_close and _free_seats() == 16
    conn, will_close = _keep(port, conn=conn)
    assert not will_close and _free_seats() == 15
    time.sleep(0.6)
    conn, will_close = _keep(port, path="/", conn=conn)
    assert will_close, "the seat outlived its time on a request that was not the preview's"
    conn.close()


def test_a_join_with_a_length_int_refuses_gets_the_413_and_no_traceback(door_gateway, capfd):
    """A sign-in or join POST with a Content-Length of 5,000 digits, which int() refuses, gets the 413 any body too
    long gets, before the door hears of it."""
    for path in (_JOIN, _LOGIN):
        conn = _raw_request(door_gateway, "POST", path, headers={}, length="9" * 5000, body=None)
        assert conn.getresponse().status == 413, path
        conn.close()
    assert _Backend.seen == []
    # a length padded with zeros is the number it spells, however many zeros
    body = b'{"username": "ann", "password": "a long password"}'
    conn = _raw_request(door_gateway, "POST", _LOGIN, headers={"Content-Type": "application/json"},
                        length="0" * 20 + str(len(body)), body=body)
    assert conn.getresponse().status != 413
    conn.close()
    assert [s[:2] for s in _Backend.seen] == [("POST", "/_kg/login")] and _Backend.seen[0][3] == body
    assert "Traceback" not in capfd.readouterr().err


def test_a_join_on_a_seated_connection_gives_the_seat_back_before_its_body_is_read(visitor_gateway):
    port = visitor_gateway
    conn, _w = _keep(port)
    assert _free_seats() == 15
    conn.putrequest("POST", _JOIN)
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", "13")
    conn.endheaders()
    _until(lambda: _free_seats() == 16)
    conn.send(b'{"code": "x"}')
    assert conn.getresponse().status == 403
    conn.close()


# ---- a door whose preview is for invite links only: the gateway passes a visitor only when the door's gate says it
# would show them the preview (proxy._preview_admits), and keeps each answer briefly in a bounded table ----

@pytest.fixture()
def link_gateway(visitor_gateway, monkeypatch):
    """The visitor gateway in front of a door that shows its preview to a valid invite link's cookie only, with none
    of the gate's answers kept yet."""
    monkeypatch.setattr(_Backend, "preview", "link")
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", {})
    return visitor_gateway


def test_on_a_link_door_a_visitor_without_a_valid_link_costs_the_door_only_a_cached_answer(link_gateway):
    port = link_gateway
    for _ in range(3):
        code, _h, body = _request(port, "GET", _PAGE)
        assert (code, body) == (401, b"")
    code, headers, _b = _request(port, "GET", _PAGE, headers={"Accept": "text/html"})
    assert code == 302 and headers["Location"].startswith("/secretprefix/lineinfo/_kg/login?next=")
    assert _pages() == [] and len(_gate_calls()) == 1, "a visitor with no cookie is asked about once"
    assert "Cookie" not in _gate_calls()[0][2]
    # a made-up cookie costs one ask, counted against its address in the preview's own budget, and none after that
    for _ in range(3):
        assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=forged"})[0] == 401
    assert _pages() == [] and len(_gate_calls()) == 2 and _gate_calls()[1][2]["Cookie"] == "kg_preview=forged"
    assert proxy._PREVIEW_ASKS["127.0.0.1"][1] == 2 and proxy._VISITS["127.0.0.1"][1] == 7
    assert "127.0.0.1" not in proxy._GATE_ASKS, "a person's gate calls are not spent"


def test_a_link_cookie_does_not_make_the_guest_redirect_public(link_gateway):
    held = {"Cookie": "kg_preview=good"}
    for path in ("/missing", "/_kg/line"):
        code, got, _ = _request(link_gateway, "GET", "/secretprefix/lineinfo" + path,
                                headers={**held, "Accept": "text/html"})
        assert (code, got["Location"]) == (302, _LOGIN + "?next=" + path)
    code, got, _ = _request(link_gateway, "GET", "/secretprefix/lineinfo/_kg/line", headers=held)
    assert code == 401 and "X-KG-Preview" not in got
    assert [s[2].get("Cookie") for s in _gate_calls()] == [None]


def test_on_a_link_door_a_valid_links_cookie_reaches_the_door_and_a_person_costs_no_preview_ask(link_gateway):
    port = link_gateway
    for _ in range(3):
        assert _request(port, "GET", _PAGE, headers={"Cookie": "other=1; kg_preview=good"})[0] == 200
    assert len(_pages()) == 3
    assert [s[2].get("Cookie") for s in _gate_calls()] == [None, "kg_preview=good"]   # each answer asked once
    # a signed-in person's request asks the gate about their session only, as without the preview
    _Backend.seen.clear()
    for _ in range(2):
        assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=good"})[0] == 200
    assert [s[2].get("Cookie") for s in _gate_calls()] == ["kg_session=good"]
    # the join page and its POST pass on their own rules, with no ask about the preview
    _Backend.seen.clear()
    assert _request(port, "GET", _JOIN)[0] == 200
    assert _request(port, "POST", _JOIN, body=b'{"code": "good", "preview": true}',
                    headers={"Content-Type": "application/json"})[0] == 200
    assert _gate_calls() == []


def test_on_a_link_door_made_up_cookies_are_limited_by_address_and_the_answers_table_is_bounded(
        link_gateway, monkeypatch):
    monkeypatch.setattr(proxy, "_PREVIEW_ASK_LIMIT", 5)
    monkeypatch.setattr(proxy, "_GATE_CACHE_MAX", 3)
    port = link_gateway
    for i in range(10):
        assert _request(port, "GET", _PAGE, headers={"Cookie": f"kg_preview=forged{i}"})[0] == 401
    # no cookie, then four made-up ones, and past the address's limit no more asks
    assert len(_gate_calls()) == 5 and proxy._PREVIEW_ASKS["127.0.0.1"][1] == 5
    assert len(proxy._PREVIEW_GATE) == 3 and proxy._NO_PREVIEW_COOKIE in proxy._PREVIEW_GATE
    assert _pages() == []


def test_made_up_preview_cookies_never_push_a_visitors_yes_out_of_the_answers_table(link_gateway, monkeypatch):
    """Behind Funnel's front made-up kg_preview cookies are not counted, so a flood of them
    fills the answers table. The door says no to each, and a no other than the one for no cookie never pushes out a
    yes that still stands, so a visitor whose valid link the door said yes to keeps that answer and costs the door
    no new call, and the oldest noes go first. The visitor's first request asks about no cookie and then about
    theirs, so the calls are 2 and then one per made-up cookie."""
    monkeypatch.setattr(proxy, "FRONT_PEER", "127.0.0.1")
    monkeypatch.setattr(proxy, "_GATE_CACHE_MAX", 4)
    port = link_gateway
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 200
    for i in range(10):
        assert _request(port, "GET", _PAGE, headers={"Cookie": f"kg_preview=forged{i}"})[0] == 401
    assert len(_gate_calls()) == 12 and "127.0.0.1" not in proxy._PREVIEW_ASKS        # none of them counted
    kept = [proxy._NO_PREVIEW_COOKIE] + [hashlib.sha256(c).hexdigest() for c in (b"good", b"forged8", b"forged9")]
    assert list(proxy._PREVIEW_GATE) == kept                                          # the oldest noes went first
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 200
    assert len(_gate_calls()) == 12


def test_a_no_is_not_kept_where_it_would_push_out_a_yes_that_still_stands(monkeypatch):
    """In a full table holding only yeses and the answer for no cookie, a new no is
    not kept, and the yeses stay. A yes past its last use goes before it, as a no would. The answer for no cookie is
    the one no that is always kept, pushing out the oldest yes if it must, so a crowd with no cookie shares one
    answer."""
    good, forged = hashlib.sha256(b"good").hexdigest(), hashlib.sha256(b"forged").hexdigest()
    answers = {proxy._NO_PREVIEW_COOKIE: (float("inf"), False), good: (float("inf"), True)}
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", answers)
    monkeypatch.setattr(proxy, "_GATE_CACHE_MAX", 2)
    monkeypatch.setattr(proxy, "FRONT_PEER", "127.0.0.1")
    monkeypatch.setattr(proxy, "_PREVIEW_ASKING", threading.BoundedSemaphore(proxy._PREVIEW_ASKING_MAX))
    monkeypatch.setattr(proxy, "_ask_gate", lambda *args: (401, "", False, ""))
    assert not proxy._preview_admits("forged", "example.test", "127.0.0.1")
    assert list(answers) == [proxy._NO_PREVIEW_COOKIE, good]
    answers[good] = (time.monotonic() - proxy._PREVIEW_GRACE_S, True)          # stale, and past its grace too
    assert not proxy._preview_admits("forged", "example.test", "127.0.0.1")
    assert list(answers) == [proxy._NO_PREVIEW_COOKIE, forged]
    other = hashlib.sha256(b"other").hexdigest()
    answers.clear()
    answers.update({good: (float("inf"), True), other: (float("inf"), True)})
    assert not proxy._preview_admits("", "example.test", "127.0.0.1")        # the answer for no cookie is kept,
    assert list(answers) == [other, proxy._NO_PREVIEW_COOKIE]                 # so a crowd with no cookie shares it


def test_on_a_link_door_a_person_sharing_an_address_with_made_up_cookies_is_never_turned_away(
        link_gateway, monkeypatch):
    """Made-up preview cookies spend only the preview's own gate calls (_PREVIEW_ASKS): a signed-in person at the
    same address, whose session the gate has not confirmed lately, is still asked about as a person and passes as
    one, not as a visitor, so link visitors cannot spend the person's budget."""
    monkeypatch.setattr(proxy, "_PREVIEW_ASK_LIMIT", 3)
    monkeypatch.setattr(proxy, "_GATE_ASK_LIMIT", 3)
    monkeypatch.setattr(proxy, "_GATE_CACHE", {})
    port = link_gateway
    for i in range(5):
        assert _request(port, "GET", _PAGE, headers={"Cookie": f"kg_preview=forged{i}"})[0] == 401
    assert proxy._PREVIEW_ASKS["127.0.0.1"][1] == 3 and _pages() == []
    assert "127.0.0.1" not in proxy._GATE_ASKS
    asked = len(_gate_calls())
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_session=good"})[0] == 200
    assert len(_pages()) == 1 and len(_gate_calls()) == asked + 1, "the person was asked about, as a person"
    assert proxy._GATE_ASKS["127.0.0.1"][1] == 0, "and the call that confirmed them was given back"


def test_on_a_link_door_a_valid_link_s_answers_are_given_back_and_spend_no_budget(link_gateway, monkeypatch):
    """A visitor with a valid invite link's cookie, asked about again each time the answer lapses, spends none of
    the address's preview budget: only made-up or stale cookies do."""
    monkeypatch.setattr(proxy, "_PREVIEW_TTL_S", 0.0)
    port = link_gateway
    for _ in range(4):
        assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 200
    good = [s for s in _gate_calls() if s[2].get("Cookie") == "kg_preview=good"]
    assert len(good) == 4, "each lapsed answer was asked again"
    # each request also asks about a visitor with no cookie, which a link door says no to, so those calls are
    # spent; the four yeses about the valid cookie are given back
    bare = [s for s in _gate_calls() if s[2].get("Cookie") is None]
    assert bare and proxy._PREVIEW_ASKS["127.0.0.1"][1] == len(bare), (proxy._PREVIEW_ASKS, len(bare))


def test_when_the_door_is_slow_preview_asks_never_hold_more_than_a_few_connections(link_gateway, monkeypatch):
    """With every slot for a preview gate call taken (a slow door), no request waits on the gate: a visitor whose
    answer lapsed lately keeps it, and anyone with no answer gets the no at once, so a crowd of misses cannot hold
    the gateway's connections (a delayed gate once let misses fill all 64)."""
    busy = threading.Semaphore(0)                          # every slot taken
    monkeypatch.setattr(proxy, "_PREVIEW_ASKING", busy)
    good = hashlib.sha256(b"good").hexdigest()
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", {good: (time.monotonic() - 1, True)})   # lapsed a second ago
    port = link_gateway
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 200
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=forged"})[0] == 401
    assert _gate_calls() == [], "nothing waited on the gate"
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", {good: (time.monotonic() - 2 * proxy._PREVIEW_TTL_S, True)})
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 401, "too old to stand"
    # no answer outlives _PREVIEW_TTL_S: one in its grace stands only for the rest of the grace
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", {good: (time.monotonic() - proxy._PREVIEW_GRACE_S - 0.5, True)})
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 401
    assert proxy._PREVIEW_TTL_S - proxy._PREVIEW_GRACE_S > 0


def test_an_answer_the_gate_gave_is_kept_for_less_than_the_ttl_so_its_grace_ends_within_it(link_gateway):
    port = link_gateway
    real_ask = proxy._ask_gate

    def slow_ask(cookie, *more):                    # the door takes 1 s to answer the preview ask
        if cookie.startswith("kg_preview="):
            threading.Event().wait(1.0)
        return real_ask(cookie, *more)
    proxy._ask_gate = slow_ask
    try:
        before = time.monotonic()
        assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 200
    finally:
        proxy._ask_gate = real_ask
    expiry, said = proxy._PREVIEW_GATE[hashlib.sha256(b"good").hexdigest()]
    assert said is True
    assert expiry + proxy._PREVIEW_GRACE_S <= before + proxy._PREVIEW_TTL_S + 0.1, "counted from the ask, not the answer"
    assert expiry + proxy._PREVIEW_GRACE_S >= before + proxy._PREVIEW_TTL_S - 1


def test_a_door_with_no_preview_gets_no_visitor_and_an_unanswered_gate_is_never_kept(link_gateway, monkeypatch):
    monkeypatch.setattr(_Backend, "preview", "")
    port = link_gateway
    assert _request(port, "GET", _PAGE, headers={"Cookie": "kg_preview=good"})[0] == 401
    assert _pages() == [] and len(_gate_calls()) == 2
    monkeypatch.setattr(proxy, "_PREVIEW_GATE", {})
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", ("127.0.0.1", 9))      # nothing listens: the door is down
    assert _request(port, "GET", _PAGE)[0] == 401 and proxy._PREVIEW_GATE == {}


_LOGOUT = "/secretprefix/lineinfo/_kg/logout"


def test_a_sign_out_reaches_the_door_whatever_the_gate_says(door_gateway):
    """The gate says no also when it cannot ask the door and for a suspended person, and a sign-out the gateway
    stopped there never ended the session or expired its cookie: the page could only clear itself. The
    door's sign-out now gets every such POST, unsigned, with the browser's cookie and Origin, and the gate is
    not asked."""
    port = door_gateway
    for headers in ({"Cookie": "kg_session=bad"}, {"Cookie": "kg_session=good"}, {}, _auth()):
        _Backend.seen.clear()
        code, _h, body = _request(port, "POST", _LOGOUT, body=b"{}",
                                  headers={"Origin": "https://studio.example", **headers})
        assert (code, body) == (200, b"ok"), headers
        assert [s[:2] for s in _Backend.seen] == [("POST", "/_kg/logout")], headers
        seen = _Backend.seen[-1][2]
        assert seen.get("Cookie") == headers.get("Cookie") and seen["Origin"] == "https://studio.example"
        assert not {k.lower() for k in seen} & _ACTOR, headers


def test_no_other_request_passes_the_gate_by_way_of_the_sign_out(door_gateway):
    """Only a POST of the sign-out's exact path passes ungated, and it goes to the door's /_kg/logout whatever
    it was spelled as: every other method, spelling or neighbour takes the gate as before, and a sign-out with a
    query, a body past 4 KiB, a chunked body or two Cookie fields is refused before the door."""
    port = door_gateway
    stopped = {"Cookie": "kg_session=bad"}       # a cookie the gate refuses
    for method, path in (("GET", _LOGOUT), ("HEAD", _LOGOUT), ("PUT", _LOGOUT), ("DELETE", _LOGOUT),
                         ("POST", _LOGOUT + "/"), ("POST", _LOGOUT + "x"), ("POST", _LOGOUT + "/../gate"),
                         ("POST", "/secretprefix/lineinfo/_kg/%6cogout"), ("POST", "/secretprefix/lineinfo/_kg//logout"),
                         ("POST", "/secretprefix/lineinfo/lineinfo/_kg/logout"), ("POST", "/secretprefix/lineinfo/_kg/gate"),
                         ("POST", "/secretprefix/lineinfo/_kg/api/logout"), ("POST", "/secretprefix/app/_kg/logout")):
        code, _h, _b = _request(port, method, path, headers=stopped, body=b"{}" if method in ("POST", "PUT") else None)
        assert code in (401, 404, 405), (method, path, code)
    for path, body, extra in ((_LOGOUT + "?next=/x", b"{}", {}), (_LOGOUT + "?", b"{}", {}),
                              (_LOGOUT, b"x" * 4097, {})):
        code, _h, _b = _request(port, "POST", path, headers={**stopped, **extra}, body=body)
        assert code in (400, 404, 413), (path, code)
    # a length too long for int() to read is refused like any other too long a body
    conn = _raw_request(port, "POST", _LOGOUT, headers={}, length="9" * 5000, body=None)
    assert conn.getresponse().status == 413
    conn.close()
    # a length that is no number, and two lengths, are refused; so is a sign-out with no length at all
    for length in ("2x", "-2", ""):
        conn = _raw_request(port, "POST", _LOGOUT, headers=stopped, length=length, body=None)
        assert conn.getresponse().status == 400, length
        conn.close()
    conn = _raw_request(port, "POST", _LOGOUT, headers={"Content-Length": "2"}, length="2", body=b"{}")
    assert conn.getresponse().status == 400
    conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("POST", _LOGOUT, skip_accept_encoding=True)
    conn.endheaders()
    assert conn.getresponse().status == 400
    conn.close()
    conn = _raw_request(port, "POST", _LOGOUT + "#x", headers=stopped, length="2", body=b"{}")
    assert conn.getresponse().status == 404
    conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("POST", _LOGOUT)
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders(b"2\r\n{}\r\n0\r\n\r\n")
    assert conn.getresponse().status == 400
    conn.close()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("POST", _LOGOUT)
    conn.putheader("Cookie", "kg_session=good")
    conn.putheader("Cookie", "kg_session=bad")
    conn.putheader("Content-Length", "2")
    conn.endheaders(b"{}")
    assert conn.getresponse().status == 400
    conn.close()
    assert [s[1] for s in _Backend.seen if s[1] != "/_kg/gate"] == []


def test_the_sign_out_needs_basic_without_a_door(gateway, monkeypatch):
    monkeypatch.setitem(proxy.BACKENDS, "lineinfo", proxy.BACKENDS["app"])
    code, _h, _b = _request(gateway, "POST", _LOGOUT, body=b"{}", headers={"Cookie": "kg_session=good"})
    assert code == 401 and _Backend.seen == []


_TEMPORARY = "/secretprefix/lineinfo/_kg/temporary"


def test_a_visitors_ask_for_a_temporary_account_reaches_the_door_ungated(visitor_gateway):
    """A visitor has no session to show the gate, so on a gateway that shows visitors the preview the dialog's one
    press, a POST of exactly the door's /_kg/temporary, goes there unsigned as the sign-out does, with the browser's
    Origin and cookie, if any. The door decides whether to make the account (frontdoor.py Door._temporary). A body past
    4 KiB or a query is refused before the door. The test touches nothing in proxy.py, so test_kg_edge_parity.py runs it
    against kg-edge too."""
    port = visitor_gateway
    for headers in ({}, {"Cookie": "kg_preview=x"}, {"Cookie": "kg_session=bad"}):
        _Backend.seen.clear()
        code, _h, body = _request(port, "POST", _TEMPORARY, body=b"{}",
                                  headers={"Origin": "https://studio.example", **headers})
        assert (code, body) == (200, b"ok"), headers
        assert [s[:2] for s in _Backend.seen] == [("POST", "/_kg/temporary")], headers
        seen = _Backend.seen[-1][2]
        assert seen.get("Cookie") == headers.get("Cookie") and seen["Origin"] == "https://studio.example"
        assert not {k.lower() for k in seen} & _ACTOR, headers
    _Backend.seen.clear()
    for path, body in ((_TEMPORARY + "?x", b"{}"), (_TEMPORARY, b"x" * 4097)):
        code, _h, _b = _request(port, "POST", path, headers={"Origin": "https://studio.example"}, body=body)
        assert code in (400, 404, 413), path
    assert _Backend.seen == []


def test_a_gateway_that_shows_visitors_nothing_keeps_its_gate_on_the_temporary_account(door_gateway):
    """Without the preview the temporary account's POST keeps the gate, because the account's session would stand in
    for Basic there. Every other method and spelling keeps the gate too."""
    port = door_gateway
    _Backend.seen.clear()
    code, _h, _b = _request(port, "POST", _TEMPORARY, body=b"{}", headers={"Origin": "https://studio.example"})
    assert code in (401, 403) and [s[1] for s in _Backend.seen if s[1] != "/_kg/gate"] == []
    _Backend.seen.clear()
    stopped = {"Cookie": "kg_session=bad"}
    for method, path in (("GET", _TEMPORARY), ("PUT", _TEMPORARY), ("POST", _TEMPORARY + "/"),
                         ("POST", "/secretprefix/lineinfo/_kg/%74emporary"), ("POST", "/secretprefix/lineinfo/_kg//temporary"),
                         ("POST", "/secretprefix/lineinfo/lineinfo/_kg/temporary"), ("POST", "/secretprefix/app/_kg/temporary")):
        code, _h, _b = _request(port, method, path, headers=stopped, body=b"{}" if method in ("POST", "PUT") else None)
        assert code in (401, 404, 405), (method, path, code)
    assert [s[1] for s in _Backend.seen if s[1] != "/_kg/gate"] == []


def test_the_start_line_warns_when_the_cap_is_under_what_the_doors_seats_load(monkeypatch):
    # a seated page loads on about 6 connections and the visitors may hold half the cap,
    # so a door's 20 seats by default want 2 x 6 x 20; a connection past the cap is closed with no answer
    monkeypatch.setattr(proxy, "LINEINFO_DOOR", True)
    monkeypatch.setattr(proxy, "MAX_CONNECTIONS", 239)
    assert proxy._seats_warning().startswith("gateway: WARNING: GW_MAX_CONNECTIONS is 239, under 240 ")
    for cap in (240, 256):
        monkeypatch.setattr(proxy, "MAX_CONNECTIONS", cap)
        assert proxy._seats_warning() is None
    monkeypatch.setattr(proxy, "MAX_CONNECTIONS", 64)
    monkeypatch.setattr(proxy, "LINEINFO_DOOR", False)         # no door in front, so no seats
    assert proxy._seats_warning() is None


def test_the_start_names_the_caps_and_warns_when_the_accounts_behind_funnel_share_under_8(monkeypatch):
    # an earlier deploy check: behind Funnel every client is 127.0.0.1, which no per-address cap counts, so all its
    # accounts share GW_MAX_CONNECTIONS, and under 8 the start warns what a person then sees
    monkeypatch.setattr(proxy, "MAX_PER_ADDRESS", 4)
    monkeypatch.setattr(proxy, "BIND", "127.0.0.1")
    for cap in (8, 256):
        monkeypatch.setattr(proxy, "MAX_CONNECTIONS", cap)
        [line] = proxy._caps_lines()
        assert line == (f"gateway: caps: {cap} connections in all (GW_MAX_CONNECTIONS) and 4 from one client address "
                        "(GW_MAX_PER_ADDRESS), bind 127.0.0.1 (GW_BIND); a 127.x or ::1 client, as behind Funnel, has "
                        "no per-address cap, so all accounts there share the cap in all")
    monkeypatch.setattr(proxy, "MAX_CONNECTIONS", 7)
    assert proxy._caps_lines()[1] == ("gateway: WARNING: GW_MAX_CONNECTIONS is 7, under 8, and behind Funnel all "
                                      "accounts share it: while 7 connections are busy, the gateway closes each new "
                                      "connection after a wait of up to 2 s, before TLS and with no HTTP answer, so a "
                                      "request that needs a new connection gets no answer from the gateway at all")


def test_door_double_slash_kg_blocked_after_auth(lineinfo_gateway):
    port, mode = lineinfo_gateway
    if mode != "door":
        return
    for target in (
        "/secretprefix/lineinfo//_kg/gate",
        "/secretprefix//lineinfo/_kg/gate",
        "/secretprefix/lineinfo/%2f_kg/gate",
    ):
        status, _h, _b = _request(port, "GET", target, headers=_auth())
        assert status == 403, (target, status)
        assert _Backend.seen == []


def test_join_rejects_duplicate_cookie_headers(lineinfo_gateway):
    import socket
    port, mode = lineinfo_gateway
    if mode != "door":
        return
    raw = (
        b"POST /secretprefix/lineinfo/_kg/login HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Length: 2\r\n"
        b"Cookie: kg_session=a\r\n"
        b"Cookie: kg_session=b\r\n"
        b"Connection: close\r\n\r\n{}"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw)
        resp = b""
        while chunk := sock.recv(4096):
            resp += chunk
    assert b" 400 " in resp.split(b"\r\n", 1)[0], resp


def test_single_response_security_headers_deduped(gateway, monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class DupHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Strict-Transport-Security", "max-age=63072000")
            self.send_header("Strict-Transport-Security", "max-age=0")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), DupHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    monkeypatch.setitem(proxy.BACKENDS, "app", ("127.0.0.1", srv.server_address[1]))
    try:
        import socket as _sock
        import base64
        with _sock.create_connection(("127.0.0.1", gateway), timeout=5) as s:
            auth_b64 = base64.b64encode(f"{proxy.USER}:{proxy.PASS}".encode()).decode()
            s.sendall(
                f"GET /secretprefix/app/x HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                f"Authorization: Basic {auth_b64}\r\nConnection: close\r\n\r\n".encode()
            )
            raw = b""
            while chunk := s.recv(4096):
                raw += chunk
        head_lines = raw.split(b"\r\n\r\n", 1)[0].decode("latin-1").splitlines()
        sts = [ln for ln in head_lines[1:] if ln.lower().startswith("strict-transport-security:")]
        assert len(sts) == 1 and "max-age=63072000" in sts[0], head_lines
    finally:
        srv.shutdown()
        srv.server_close()


def test_prefix_ok_constant_time(monkeypatch):
    fake = proxy.Handler.__new__(proxy.Handler)
    monkeypatch.setattr(proxy, "PREFIX", "sec")
    assert fake._prefix_ok("/sec") and fake._prefix_ok("/sec/app")
    assert not fake._prefix_ok("/sec2") and not fake._prefix_ok("/")
    monkeypatch.setattr(proxy, "PREFIX", "")
    assert not fake._prefix_ok("/anything")


def test_large_and_chunked_responses_stream_above_threshold(gateway, monkeypatch):
    """>1 MiB Content-Length, unencoded chunked binary, and >1 MiB chunked text stream
    incrementally without gzipping, while <1 MiB chunked text still buffers and compresses."""
    import base64
    from http.server import BaseHTTPRequestHandler, HTTPServer

    released = threading.Event()
    big_bin = b"B" * (1_200_000)
    big_txt = b"T" * (1_200_000)
    small_txt = b"S" * 2048

    class StreamHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            if self.path == "/big-bin":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(big_bin)))
                self.end_headers()
                self.wfile.write(big_bin)
            elif self.path == "/chunked-bin":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b"5\r\nhello\r\n")
                self.wfile.flush()
                released.wait(3)
                self.wfile.write(b"5\r\nworld\r\n0\r\n\r\n")
            elif self.path == "/chunked-big-txt":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                half = len(big_txt) // 2
                for part in (big_txt[:half], big_txt[half:]):
                    self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
            elif self.path == "/chunked-small-txt":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(small_txt):x}\r\n".encode() + small_txt + b"\r\n0\r\n\r\n")
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def log_message(self, *_args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), StreamHandler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setitem(proxy.BACKENDS, "app", ("127.0.0.1", srv.server_address[1]))
    try:
        hdrs = dict(_auth(), **{"Accept-Encoding": "gzip"})
        c = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        try:
            # Incremental chunked binary before released is set
            c.request("GET", "/secretprefix/app/chunked-bin", headers=hdrs)
            r = c.getresponse()
            assert r.status == 200 and r.getheader("Transfer-Encoding") == "chunked"
            first = r.read(5)
            assert first == b"hello"
            released.set()
            assert r.read() == b"world"
        finally:
            c.close()

        code, rh, body = _request(gateway, "GET", "/secretprefix/app/big-bin", headers=hdrs)
        assert code == 200 and rh.get("Transfer-Encoding") == "chunked" and not rh.get("Content-Encoding")
        assert body == big_bin

        code, rh, body = _request(gateway, "GET", "/secretprefix/app/chunked-big-txt", headers=hdrs)
        assert code == 200 and rh.get("Transfer-Encoding") == "chunked" and not rh.get("Content-Encoding")
        assert body == big_txt

        code, rh, body = _request(gateway, "GET", "/secretprefix/app/chunked-small-txt", headers=hdrs)
        assert code == 200 and rh.get("Content-Encoding") == "gzip"
        assert gzip.decompress(body) == small_txt
    finally:
        srv.shutdown()
        srv.server_close()


def test_idle_keepalive_evicted_when_full_and_body_budget_enforced(gateway, monkeypatch):
    """>=1.0s idle keep-alive connections are evicted when GW_MAX_CONNECTIONS is full;
    <1.0s idle connections are not evicted; request body budget returns 503 + Retry-After: 5."""
    monkeypatch.setattr(proxy, "_ACCEPT_WAIT_S", 0.2)    # shorter than a second, after which a kept one is evicted
    cap = proxy.GatewayServer._slots
    proxy.GatewayServer._slots = threading.BoundedSemaphore(2)
    conns = []
    try:
        for _ in range(2):
            c = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
            c.request("GET", "/secretprefix/app/page", headers=_auth())
            r = c.getresponse(); r.read()
            assert r.status == 200 and not r.will_close
            conns.append(c)
        # Immediately (<1.0s idle) both slots are non-evictable -> excess closed at accept
        with socket.create_connection(("127.0.0.1", gateway), timeout=5) as extra:
            extra.settimeout(3)
            assert extra.recv(1) == b""
        # Wait past _IDLE_BEFORE_EVICT_S (1.0s) -> 3rd connection evicts one idle keep-alive slot
        time.sleep(1.15)
        c3 = http.client.HTTPConnection("127.0.0.1", gateway, timeout=5)
        c3.request("GET", "/secretprefix/app/page", headers=_auth())
        r3 = c3.getresponse(); r3.read()
        assert r3.status == 200
        conns.append(c3)
    finally:
        for c in conns:
            c.close()
        time.sleep(0.15)
        proxy.GatewayServer._slots = cap

    # Body budget check: past budget returns 503 with Retry-After: 5, then small POST succeeds
    monkeypatch.setattr(proxy, "_BODY_BUDGET_BYTES", 64)
    code, rh, _ = _request(gateway, "POST", "/secretprefix/app/page", body=b"x" * 128, headers=_auth())
    assert code == 503 and rh.get("Retry-After") == "5"
    code2, _, _ = _request(gateway, "POST", "/secretprefix/app/page", body=b"ok", headers=_auth())
    assert code2 == 200


def test_a_clients_x_kg_client_ip_never_reaches_a_backend(gateway):
    """X-KG-Client-IP names a visitor only when a proxy that GW_TRUSTED_PROXY lists sends it, and only kg-edge reads
    it there (README.md, "Behind a proxy that names each visitor"). No backend gets the field from any client, and
    the backend is told the address the request came from."""
    code, _headers, _body = _request(gateway, "GET", "/secretprefix/app/",
                                     headers={**_auth(), "X-KG-Client-IP": "203.0.113.9"})
    assert code == 200
    sent = {name.lower(): value for name, value in _Backend.seen[-1][2].items()}
    assert "x-kg-client-ip" not in sent, "a client's X-KG-Client-IP reached the backend"
    assert sent["x-forwarded-for"] == "127.0.0.1"
