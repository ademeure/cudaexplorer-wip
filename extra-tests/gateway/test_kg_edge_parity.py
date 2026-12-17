"""kg-edge, the Rust gateway (kg-edge/), held to every guarantee of the Python gateway, proxy.py.

Part 1 runs test_proxy.py's own tests a second time, each against a kg-edge process in place of proxy.py's
GatewayServer. Part 2 holds kg-edge's own tests: the GW_EDGE switch in proxy.py, the process's life (pid discovery,
TLS, the start and cap log lines, SIGTERM), and the security properties whose test_proxy.py tests reach into proxy.py's
process and so cannot run against kg-edge. Both need the binary that `make kg-edge` builds.
"""

from __future__ import annotations

import ast
import base64
import gzip
import hmac
import http.client
import inspect
import os
import re
import select
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import textwrap
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import pytest
from rsi_core import testserve

import test_proxy as tp     # the Python gateway's own tests, run in part 1 against kg-edge

HERE = Path(__file__).resolve().parents[2] / "studio/gateway"
PROXY_PY = HERE / "proxy.py"
LIB_SH = HERE / "lib.sh"
# The kg-edge build under test: KG_EDGE_BIN when that is set (a deploy check can run a release's marked-403 test
# against the release's bin/kg-edge that way), else this checkout's `make kg-edge` build.
KG_EDGE_RELEASE = Path(os.environ.get("KG_EDGE_BIN", "").strip() or HERE / "kg-edge" / "target" / "release" / "kg-edge")
# Every test here runs kg-edge, which only `make kg-edge` builds, so a checkout without that build skips them.
pytestmark = pytest.mark.skipif(not KG_EDGE_RELEASE.is_file(), reason="needs kg-edge: run make kg-edge")

# test_proxy.py's gateway fixture's settings, so that its tests find the same gateway here
PREFIX = "secretprefix"
USER = "alice"
PASS = "correct horse"


def _auth(user: str = USER, password: str = PASS) -> dict[str, str]:
    tok = base64.b64encode(f"{user}:{password}".encode()).decode()
    return {"Authorization": f"Basic {tok}"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _until(pred, timeout: float = 10.0, msg: str = "") -> None:
    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline, msg or "condition timed out"
        time.sleep(0.02)


def _mint_cert(dest: Path) -> None:
    if shutil.which("openssl") is None:
        pytest.skip("openssl not available to mint a throwaway cert")
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(dest / "key.pem"),
            "-out",
            str(dest / "cert.pem"),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )


class _MockState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.seen: list[tuple[str, str, dict[str, str], bytes]] = []
        self.hold_event: threading.Event | None = None
        self.hold_released = threading.Event()
        self.ndjson_release = threading.Event()
        self.gate_status = 204
        self.gate_preview = "0"
        self.gate_account = "owner"
        self.gate_delay_s = 0.0
        self.gate_calls = 0
        self.lock = threading.Lock()


_MOCK = _MockState()


class _MockBackend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args) -> None:
        pass

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(n) if n else b""

    def _handle(self, method: str) -> None:
        body = self._read_body()
        hdrs = {k.lower(): v for k, v in self.headers.items()}
        with _MOCK.lock:
            _MOCK.seen.append((method, self.path, hdrs, body))

        if self.path == "/_kg/gate":
            with _MOCK.lock:
                _MOCK.gate_calls += 1
                delay = _MOCK.gate_delay_s
                status = _MOCK.gate_status
                preview = _MOCK.gate_preview
                account = _MOCK.gate_account
            if delay > 0:
                time.sleep(delay)
            self.send_response(status)
            self.send_header("X-KG-Preview", preview)
            if status == 204 and account:
                self.send_header("X-KG-Account", account)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if self.path.startswith("/early-hints"):
            self.wfile.write(b"HTTP/1.1 103 Early Hints\r\nLink: </x.css>; rel=preload\r\n\r\n")
            self.wfile.flush()
            self._send(200, b"real", "text/plain")
            return

        if self.path.startswith("/401"):
            self._send(
                401,
                b'{"error":"sign in"}',
                "application/json",
                extra=[
                    ("WWW-Authenticate", 'Bearer realm="kg"'),
                    ("X-Gw-Backend-Status", "forged"),
                ],
            )
            return

        if self.path.startswith("/held"):
            ev = _MOCK.hold_event
            if ev is not None:
                ev.wait(timeout=10.0)
            _MOCK.hold_released.set()
            self._send(200, b"released", "text/plain")
            return

        if self.path.startswith("/ndjson"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Location", "/stream-dest")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            p1 = b'{"step":1}\n'
            self.wfile.write(f"{len(p1):x}\r\n".encode() + p1 + b"\r\n")
            self.wfile.flush()
            _MOCK.ndjson_release.wait(timeout=10.0)
            p2 = b'{"step":2}\n'
            self.wfile.write(f"{len(p2):x}\r\n".encode() + p2 + b"\r\n0\r\n\r\n")
            self.wfile.flush()
            return

        if self.path.startswith("/cut-cl"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"partial":true}\n')
            self.wfile.flush()
            self.close_connection = True
            return

        if self.path.startswith("/cut-chunked"):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"5\r\nhello\r\n")
            self.wfile.flush()
            self.close_connection = True
            return

        if self.path.startswith("/gzip-html"):
            raw = b"<!doctype html><html><head></head><body>ok</body></html>"
            gz = gzip.compress(raw, mtime=0)
            self._send(
                200,
                gz,
                "text/html; charset=utf-8",
                extra=[("Content-Encoding", "gzip"), ("ETag", '"v1"')],
            )
            return

        if self.path.startswith("/gzip-multi"):
            raw = b"<!doctype html><html><head></head><body>multi</body></html>"
            gz = gzip.compress(raw[:20], mtime=0) + gzip.compress(raw[20:], mtime=0)
            self._send(
                200,
                gz,
                "text/html; charset=utf-8",
                extra=[("Content-Encoding", "gzip")],
            )
            return

        if self.path.startswith("/csp-forbid"):
            self._send(
                200,
                b"<!doctype html><html><head></head><body>csp</body></html>",
                "text/html",
                extra=[("Content-Security-Policy", "script-src 'unsafe-inline' 'nonce-Abc123'")],
            )
            return

        if self.path.startswith("/csp-allow"):
            self._send(
                200,
                b"<!doctype html><html><head></head><body>csp</body></html>",
                "text/html",
                extra=[("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'")],
            )
            return

        if self.path.startswith("/redirect"):
            self._send(
                302,
                b"",
                "text/plain",
                extra=[
                    ("Location", "/target?x=1"),
                    ("Set-Cookie", "kg_session=tok123; Path=/; HttpOnly"),
                    ("Set-Cookie", "__Host-kg_signup=claim1; Path=/; Secure"),
                    ("X-KG-Close", "1"),
                ],
            )
            return

        if self.path.startswith("/echo"):
            self._send(200, body, "application/octet-stream")
            return

        if self.path.startswith("/utf8-header"):
            # a UTF-8 file name, sent as its raw bytes (send_header writes latin-1)
            name = "attachment; filename=\"été.txt\"".encode().decode("latin-1")
            self._send(200, b"x", "text/plain", extra=[("Content-Disposition", name)])
            return

        if self.path.startswith("/_kg/login") or self.path.startswith("/_kg/join"):
            if method == "POST" and b"fail=1" in body:
                self._send(403, b"bad invite", "text/plain")
            else:
                self._send(200, b"ok", "text/plain")
            return

        if "/kbox/bundle/" in self.path:
            if "404" in self.path:
                self._send(404, b"missing", "text/plain")
            else:
                self._send(200, b"bundle-tar-gz", "application/gzip")
            return

        if self.path.startswith("/large.txt"):
            self._send(200, b"abcd1234" * 512, "text/plain")
            return

        self._send(
            200,
            b"<!doctype html><html><head></head><body>hi</body></html>",
            "text/html; charset=utf-8",
            extra=[("ETag", '"p1"')],
        )

    def _send(self, code: int, body: bytes, ctype: str, extra=()) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in extra:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD" and code not in (204, 304) and body:
            self.wfile.write(body)

    do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_OPTIONS = do_PATCH = lambda self: self._handle(self.command)


class _FastMockServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


@pytest.fixture()
def mock_backend():
    _MOCK.reset()
    srv = _FastMockServer(("127.0.0.1", 0), _MockBackend)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


class _EdgeProcess:
    """A kg-edge gateway on 127.0.0.1:``port`` with its gateway.env in ``gw_dir``: ``apps`` is its GW_APPS, and
    ``extra_cfg`` more lines of gateway.env. ``plaintext`` serves without TLS and ``count_loopback`` counts the test
    client at 127.0.0.1 as any client, and ``limits`` sets some of its timeouts and limits as proxy.py's names for
    them (--test-limits). All three are for tests and refuse any bind but a loopback one."""

    def __init__(
        self,
        gw_dir: Path,
        port: int,
        apps: str,
        *,
        plaintext: bool = False,
        count_loopback: bool = False,
        extra_cfg: tuple[str, ...] = (),
        extra_env: dict[str, str] | None = None,
        binary: Path = KG_EDGE_RELEASE,
        limits: dict[str, str] | None = None,
    ) -> None:
        self.dir = gw_dir
        self.port = port
        self.plaintext = plaintext
        gw_dir.mkdir(parents=True, exist_ok=True)
        if not plaintext:
            _mint_cert(gw_dir)
        (gw_dir / "gateway.env").write_text(
            "\n".join(
                [
                    f"GW_PORT={port}",
                    f"GW_PREFIX={PREFIX}",
                    f"GW_USER={USER}",
                    f"GW_PASS={PASS}",
                    "GW_BIND=127.0.0.1",
                    f"GW_APPS={apps}",
                    *extra_cfg,
                    "",
                ]
            )
        )
        env = {k: v for k, v in os.environ.items() if not k.startswith("GW_")}
        if extra_env:
            env.update(extra_env)
        assert binary.is_file(), f"no kg-edge binary at {binary}: build it with `make kg-edge`"
        cmd = [str(binary), "gateway", "--dir", str(gw_dir)]
        if plaintext:
            cmd.append("--plaintext")
        if count_loopback:
            cmd.append("--count-loopback")
        if limits:
            cmd += ["--test-limits", ",".join(f"{k}={v}" for k, v in limits.items())]
        self.log = gw_dir / "edge.log"
        self._log_fh = self.log.open("wb")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(gw_dir),
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
        )
        # ready once it says so, which it does after it listens: a test connection would take one of its slots, and a
        # test of a cap of 1 could find that slot still held
        deadline = time.monotonic() + 15.0
        while "gateway up on " not in self.log.read_text(errors="replace"):
            if self.proc.poll() is not None or time.monotonic() > deadline:
                self.close()
                pytest.fail("kg-edge failed to start:\n" + self.log.read_text())
            time.sleep(0.05)

    def connect(self) -> http.client.HTTPConnection:
        if self.plaintext:
            return http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        ctx = ssl.create_default_context(cafile=str(self.dir / "cert.pem"))
        return http.client.HTTPSConnection("127.0.0.1", self.port, timeout=10, context=ctx)

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ):
        c = self.connect()
        try:
            c.request(method, path, body=body, headers=headers or {})
            r = c.getresponse()
            return r.status, r.headers, r.read()
        finally:
            c.close()

    def close(self) -> int | None:
        rc = None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                rc = self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                rc = self.proc.wait()
        else:
            rc = self.proc.returncode
        self._log_fh.close()
        return rc


# ---- 1. test_proxy.py's own tests, against kg-edge ----
#
# Each test of test_proxy.py whose fixtures are gateway fixtures, and whose body only talks to the gateway on the
# wire, is collected here as well (pytest collects a test function from any module that holds it, and finds its
# fixtures in that module). The fixtures below give kg-edge the gateway.env that test_proxy.py's fixtures of the
# same names give proxy.py, in front of the same stand-in backend (test_proxy._Backend). A test whose body reads or
# sets proxy.py's own state (a monkeypatched timeout, cap or table, a captured log line) cannot run against another
# process, and stays proxy.py's; the later parts hold kg-edge's own tests of what kg-edge does differently.

_GATEWAY_FIXTURES = {"gateway", "viewer_gateway", "lineinfo_gateway", "tls_gateway", "door_gateway", "real_door",
                     "visitor_gateway", "link_gateway"}
_PLAIN_FIXTURES = {"tmp_path", "monkeypatch", "dead_port"}
# a body that reaches proxy.py's process: its module (read, or patched with monkeypatch.setattr(proxy, ...)) or a
# captured log, directly or through a test_proxy.py helper that does ("proxy.py" in a comment is no use of it)
_TOUCHES_PROXY = re.compile(r"\bproxy\.(?!py\b)|\bproxy,|\bcapsys\b|\bcapfd\b")
# proxy.py's pure helpers, and the limits kg-edge keeps at the same numbers, which a test may read to build what it
# expects of the gateway: reading one is no use of proxy.py's process, but setting one is
_SHARED_WITH_KG_EDGE = re.compile(r"\bproxy\.(_shim|_page_etag|_gunzip_page|_header_tokens|_VISITOR_MAX_BODY"
                                  r"|_VISITOR_BUILD_MAX_BODY|_VISITOR_PACKED_MAX_BODY|_JOIN_MAX_BODY|MAX_REQUEST_BODY)"
                                  r"\b(?!\s*=[^=])")
# tests the rule picks that kg-edge answers differently on purpose (README.md, "kg-edge, the Rust gateway"): why,
# and the test here that holds kg-edge's answer
PROXY_PY_ONLY: dict[str, str] = {
    "test_a_sign_in_page_query_the_backend_cannot_be_sent_is_a_404":
        "a target byte above ASCII is kg-edge's 400 at once (test_a_target_byte_outside_printable_ascii_...)",
}


# patches of proxy.py that kg-edge's fixtures already match, so a test that makes only these still runs on the wire
_PATCHES_KG_EDGE_MATCHES = ('monkeypatch.setattr(proxy, "BUNDLE_TOKEN", BUNDLE_TOKEN)',)
# proxy.py's timeouts and limits that kg-edge takes under the same names (--test-limits, config.rs
# apply_test_limits): a test whose first statements set only these, to plain numbers, runs on the wire, and its
# gateway starts with the same values (the _limits fixture)
_LIMIT_PATCH = re.compile(r"monkeypatch\.setattr\(proxy, '(_VISITOR_REPLY_S|_VISITOR_BODY_S|_VISITOR_SEAT_S"
                          r"|_UPSTREAM_TIMEOUT_S|_VISITOR_LIMIT|_GATE_ASK_LIMIT|_MAX_DECODED_HTML"
                          r"|_GATE_ASKING_MAX)', ([0-9.]+)\)")


def _limits_and_body(fn) -> tuple[dict[str, str], str]:
    """The limits a test sets before anything but its docstring (_LIMIT_PATCH), and its body's source without them.
    A helper's body is all of it: no limit it sets is a test's."""
    lines = textwrap.dedent(inspect.getsource(fn)).split("\n")
    stmts = ast.parse("\n".join(lines)).body[0].body
    start = stmts[0].lineno - 1
    if isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant):
        stmts = stmts[1:]                                   # the docstring
    limits: dict[str, str] = {}
    dropped: set[int] = set()
    for stmt in stmts if fn.__name__.startswith("test_") else ():
        m = _LIMIT_PATCH.fullmatch(ast.unparse(stmt))
        if m is None:
            break
        limits[m.group(1)] = m.group(2)
        dropped.update(range(stmt.lineno - 1, stmt.end_lineno))
    return limits, "\n".join(line for i, line in enumerate(lines) if i >= start and i not in dropped)


def _body(fn) -> str:
    body = _limits_and_body(fn)[1]
    for patch in _PATCHES_KG_EDGE_MATCHES:
        body = body.replace(patch, "")
    return _SHARED_WITH_KG_EDGE.sub("", body)


def _helpers_touching_proxy() -> set[str]:
    """test_proxy.py's helper functions that reach proxy.py's process, themselves or through another such helper."""
    helpers = {n: _body(f) for n, f in vars(tp).items() if n.startswith("_") and inspect.isfunction(f)}
    touching = {n for n, body in helpers.items() if _TOUCHES_PROXY.search(body)}
    while grown := {n for n, body in helpers.items() if n not in touching
                    and any(re.search(rf"\b{t}\(", body) for t in touching)}:
        touching |= grown
    return touching


_PROXY_HELPERS = _helpers_touching_proxy()


def _param_names(fn) -> set[str]:
    names: set[str] = set()
    for mark in getattr(fn, "pytestmark", []):
        if mark.name == "parametrize":
            names.update(n.strip() for n in str(mark.args[0]).split(","))
    return names


def _runs_on_the_wire(name: str, fn) -> bool:
    fixtures = set(inspect.signature(fn).parameters) - _param_names(fn)
    body = _body(fn)
    in_process = _TOUCHES_PROXY.search(body) or any(re.search(rf"\b{h}\(", body) for h in _PROXY_HELPERS)
    return (bool(fixtures & _GATEWAY_FIXTURES) and fixtures <= _GATEWAY_FIXTURES | _PLAIN_FIXTURES
            and not in_process and name not in PROXY_PY_ONLY
            and not ("tls_gateway" in fixtures and _limits_and_body(fn)[0]))


WIRE_CASES = sorted(name for name, fn in vars(tp).items()
                    if name.startswith("test_") and inspect.isfunction(fn) and _runs_on_the_wire(name, fn))
globals().update({name: getattr(tp, name) for name in WIRE_CASES})
LIMITS_OF = {name: limits for name in WIRE_CASES if (limits := _limits_and_body(getattr(tp, name))[0])}
dead_port = tp.dead_port


@pytest.fixture()
def _limits(request) -> dict[str, str]:
    """The limits the running test sets first, which its gateway gets with --test-limits (LIMITS_OF)."""
    return LIMITS_OF.get(request.function.__name__, {})


def test_the_wire_cases_are_all_there():
    """Every name PROXY_PY_ONLY gives is a test_proxy.py test, and no change to the rule or to test_proxy.py drops a
    wire case unseen: when the count falls, find the test that went and say why here."""
    assert set(PROXY_PY_ONLY) <= {n for n in vars(tp) if n.startswith("test_")}
    assert len(WIRE_CASES) >= 81, len(WIRE_CASES)


@pytest.fixture()
def _stand_in():
    """test_proxy.py's stand-in backend, as its gateway fixture starts it: the port."""
    backend = ThreadingHTTPServer(("127.0.0.1", 0), tp._Backend)
    backend.daemon_threads = True
    testserve.serve(backend)
    tp._Backend.seen.clear()
    try:
        yield backend.server_address[1]
    finally:
        backend.shutdown()
        backend.server_close()


def _edge_in_front(tmp_path, port: int, apps, settings=(), *, tls=False, count_loopback=False, limits=None):
    """kg-edge in front of the stand-in backend at ``port``, serving it as each app in ``apps``, with ``limits``
    (proxy.py's names and values) shortened for a test."""
    return _EdgeProcess(tmp_path / "edge", _free_port(), ",".join(f"{a}:{port}" for a in apps), plaintext=not tls,
                        count_loopback=count_loopback, extra_cfg=tuple(settings), limits=limits or {})


@pytest.fixture()
def gateway(tmp_path, _stand_in, _limits):
    edge = _edge_in_front(tmp_path, _stand_in, ["app"], limits=_limits)
    yield edge.port
    edge.close()


@pytest.fixture()
def tls_gateway(tmp_path, _stand_in):
    """kg-edge over TLS, which takes no --test-limits (they need --plaintext), so a test that sets limits and uses
    this fixture is no wire case (_runs_on_the_wire)."""
    edge = _edge_in_front(tmp_path, _stand_in, ["app"], tls=True)
    yield edge.port
    edge.close()


@pytest.fixture()
def viewer_gateway(tmp_path, _stand_in, _limits):
    edge = _edge_in_front(tmp_path, _stand_in, ["app", "viewer"], limits=_limits)
    yield edge.port
    edge.close()


@pytest.fixture(params=["door", "public"])
def lineinfo_gateway(request, tmp_path, _stand_in, _limits):
    setting = "GW_LINEINFO_DOOR=1" if request.param == "door" else "GW_LINEINFO_PUBLIC=1"
    edge = _edge_in_front(tmp_path, _stand_in, ["app", "lineinfo"], [setting], limits=_limits)
    yield edge.port, request.param
    edge.close()


@pytest.fixture()
def door_gateway(tmp_path, _stand_in, _limits):
    """As test_proxy.py's: a door as the lineinfo app, and the test client at 127.0.0.1 counted as any client's
    address (proxy.py's fixture sets its BIND to 0.0.0.0 and its FRONT_PEER to "")."""
    edge = _edge_in_front(tmp_path, _stand_in, ["app", "lineinfo", "viewer"], ["GW_LINEINFO_DOOR=1"],
                          count_loopback=True, limits=_limits)
    yield edge.port
    edge.close()


@pytest.fixture()
def real_door(tmp_path, _stand_in):
    with tp._running_door(_stand_in, tmp_path) as (owner_call, port):
        edge = _edge_in_front(tmp_path, port, ["lineinfo"], ["GW_LINEINFO_DOOR=1"], count_loopback=True)
        try:
            yield edge.port, owner_call, port, tmp_path
        finally:
            edge.close()


def _preview_edge(tmp_path, port: int, limits):
    """The door with the preview on, and test_proxy.py's bundle token, which its preview tests give proxy.py."""
    token = tmp_path / "edge" / "bundle.token"
    token.parent.mkdir(parents=True, exist_ok=True)
    token.write_text(tp.BUNDLE_TOKEN + "\n")
    token.chmod(0o600)
    return _edge_in_front(tmp_path, port, ["app", "lineinfo", "viewer"],
                          ["GW_LINEINFO_DOOR=1", "GW_LINEINFO_PREVIEW=1", f"GW_KBOX_BUNDLE_TOKEN_FILE={token.name}"],
                          count_loopback=True, limits=limits)


@pytest.fixture()
def visitor_gateway(tmp_path, _stand_in, _limits, monkeypatch):
    """As test_proxy.py's: the door gateway with the preview on, in front of a door whose preview is public, as the
    gate said lately. proxy.py's fixture puts that answer in its table; here one visitor's request from 127.0.0.2
    gets it from the gate, so that 127.0.0.1, every test's address, has spent nothing, and the stand-in forgets that
    request. kg-edge keeps that answer _PREVIEW_TTL_S (25 s), so a test must ask for no fresh one within that time."""
    monkeypatch.setattr(tp._Backend, "preview", "public")
    edge = _visitor_edge(tmp_path, _stand_in, _limits)
    yield edge.port
    edge.close()


def _visitor_edge(tmp_path, port: int, limits) -> _EdgeProcess:
    """The visitor_gateway fixture's kg-edge in front of the door at ``port``, its preview answer warmed."""
    edge = _preview_edge(tmp_path, port, limits)
    conn = http.client.HTTPConnection("127.0.0.1", edge.port, timeout=10, source_address=("127.0.0.2", 0))
    try:
        conn.request("GET", tp._PAGE)
        assert conn.getresponse().status == 200
    finally:
        conn.close()
    tp._Backend.seen.clear()
    return edge


@pytest.fixture()
def link_gateway(tmp_path, _stand_in, _limits, monkeypatch):
    """As test_proxy.py's: the preview on, in front of a door that shows it to a valid invite link's cookie only,
    with none of the gate's answers kept yet."""
    monkeypatch.setattr(tp._Backend, "preview", "link")
    edge = _preview_edge(tmp_path, _stand_in, _limits)
    yield edge.port
    edge.close()


# ---- 2. kg-edge's own tests: the GW_EDGE switch, the process and its test flags ----

def _run_proxy_py(gw: Path, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    base = {k: v for k, v in os.environ.items() if not k.startswith(("GW_", "KG_EDGE_"))}
    return subprocess.run([sys.executable, "-I", str(gw / "proxy.py"), *args], env={**base, **(env or {})},
                          capture_output=True, text=True, timeout=30)


@pytest.fixture()
def installed(tmp_path):
    """An installed gateway's directory, as /srv/kg-gateway is: proxy.py, gateway.env and a TLS pair; the port."""
    gw = tmp_path / "gw"
    gw.mkdir()
    shutil.copy2(PROXY_PY, gw / "proxy.py")
    _mint_cert(gw)
    port = _free_port()
    (gw / "gateway.env").write_text(f"GW_PORT={port}\nGW_PREFIX={PREFIX}\nGW_USER={USER}\nGW_PASS={PASS}\n"
                                    "GW_BIND=127.0.0.1\nGW_APPS=viewer:8765,lineinfo:8321\n")
    return gw, port


def test_gw_edge_0_runs_the_python_gateway(installed):
    """GW_EDGE=0 is the way back to the Python gateway (LEGACY): the binary is never looked for, so even a
    staged kg-edge that is not there changes nothing."""
    gw, port = installed
    with (gw / "gateway.env").open("a") as f:
        f.write("GW_EDGE=0\n")
    res = _run_proxy_py(gw, "--check", str(gw / "nothing"))
    assert (res.returncode, res.stdout.strip()) == (0, f"configuration OK: bind=127.0.0.1 port={port} "
                                                       "apps=viewer,lineinfo"), res.stderr


def _decoy(gw: Path) -> Path:
    """A working executable that is not kg-edge: one that exits 9, so code that ran it would show."""
    decoy = gw / "decoy"
    decoy.write_text("#!/bin/sh\nexit 9\n")
    decoy.chmod(0o755)
    return decoy


@pytest.mark.parametrize("setting", ["", "GW_EDGE=1\n"])
def test_kg_edge_runs_in_the_same_process_unless_gw_edge_is_0(installed, setting):
    """With GW_EDGE unset or 1, proxy.py becomes the kg-edge beside it, as a release installs the two: --check checks
    the configuration with kg-edge, --check KG_EDGE with the kg-edge named (as the release routes check a staged one),
    and the gateway's pid is kg-edge's, so a pid file and stop.sh keep following it. No environment variable picks
    another binary."""
    gw, port = installed
    want = f"configuration OK: bind=127.0.0.1 port={port} apps=viewer,lineinfo"
    with (gw / "gateway.env").open("a") as f:
        f.write(setting)
    res = _run_proxy_py(gw, "--check", str(KG_EDGE_RELEASE), env={"KG_EDGE_BIN": str(_decoy(gw))})
    assert (res.returncode, res.stdout.strip()) == (0, want), res.stderr
    shutil.copy2(KG_EDGE_RELEASE, gw / "kg-edge")
    res = _run_proxy_py(gw, "--check", env={"KG_EDGE_BIN": str(gw / "decoy")})
    assert (res.returncode, res.stdout.strip()) == (0, want), res.stderr
    log = (gw / "gw.log").open("wb")
    base = {k: v for k, v in os.environ.items() if not k.startswith(("GW_", "KG_EDGE_"))}
    proc = subprocess.Popen([sys.executable, "-I", str(gw / "proxy.py")], cwd=gw, stdout=log, stderr=log,
                            env={**base, "KG_EDGE_BIN": str(gw / "decoy")})
    try:
        _until(lambda: "gateway up on" in (gw / "gw.log").read_text(), 15)
        cmdline = Path(f"/proc/{proc.pid}/cmdline").read_bytes().split(b"\0")
        assert cmdline[:4] == [str(gw / "kg-edge").encode(), b"gateway", b"--dir", str(gw).encode()]
        found = subprocess.check_output(["bash", "-c", 'source "$1"; PIDFILE="$2"; gateway_pid', "t", str(LIB_SH),
                                         str(gw / "none.pid")], cwd=gw, text=True).strip()
        assert found == str(proc.pid)
    finally:
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
        log.close()


def test_with_no_kg_edge_or_a_bad_gw_edge_the_gateway_refuses_to_start(installed):
    """A gateway with no kg-edge binary refuses to start rather than run the Python one, so gateway.env always says
    which gateway runs; so do a staged kg-edge that is not there, a GW_EDGE that is not 0 or 1, and an argument
    proxy.py never took, kg-edge's test-only flags included."""
    gw, _port = installed
    env_file = gw / "gateway.env"
    base = env_file.read_text()
    for setting in ("", "GW_EDGE=1\n"):
        env_file.write_text(base + setting)
        res = _run_proxy_py(gw, "--check")
        assert res.returncode != 0 and "no kg-edge binary" in res.stderr and "GW_EDGE=0" in res.stderr
        assert "configuration OK" not in res.stdout
    # a staged kg-edge that is not there is refused, even with a working kg-edge beside proxy.py: a release's check
    # of its staged file never passes on the live binary
    shutil.copy2(KG_EDGE_RELEASE, gw / "kg-edge")
    res = _run_proxy_py(gw, "--check", str(gw / "nothing"))
    assert res.returncode != 0 and str(gw / "nothing") in res.stderr and "configuration OK" not in res.stdout
    env_file.write_text(base + "GW_EDGE=yes\n")
    res = _run_proxy_py(gw, "--check", str(KG_EDGE_RELEASE))
    assert res.returncode != 0 and "GW_EDGE must be 0 or 1" in res.stderr
    # an argument proxy.py never took is refused before anything runs, kg-edge's test-only flags included
    env_file.write_text(base)
    for args in (["--plaintext"], ["--check", "--plaintext"], ["--count-loopback"], ["--check", "a", "b"],
                 [str(KG_EDGE_RELEASE)]):
        res = _run_proxy_py(gw, *args)
        assert res.returncode != 0 and "usage: proxy.py [--check [KG_EDGE]]" in res.stderr, args


def test_kg_edge_serves_plaintext_only_on_a_loopback_bind(tmp_path):
    """--plaintext and the test flags refuse a public bind, and the test flags refuse to run without --plaintext."""
    gw = tmp_path / "gw"
    gw.mkdir()
    (gw / "gateway.env").write_text(f"GW_PORT={_free_port()}\nGW_PREFIX={PREFIX}\nGW_USER={USER}\nGW_PASS={PASS}\n"
                                    "GW_BIND=0.0.0.0\nGW_APPS=app:9\n")
    base = {k: v for k, v in os.environ.items() if not k.startswith("GW_")}
    for flags in (["--plaintext"], ["--plaintext", "--count-loopback"], ["--count-loopback"],
                  ["--plaintext", "--test-limits", "_VISITOR_REPLY_S=1"], ["--test-limits", "_VISITOR_REPLY_S=1"]):
        res = subprocess.run([str(KG_EDGE_RELEASE), "gateway", "--dir", str(gw), *flags], env=base,
                             capture_output=True, text=True, timeout=10)
        assert res.returncode != 0 and ("loopback bind" in res.stderr or "need --plaintext" in res.stderr), flags


@pytest.mark.parametrize("case", ["gateway.env 644", "gateway.env link", "key.pem 644", "key.pem link"])
@pytest.mark.parametrize("which", ["kg-edge", "GW_EDGE=0"])
def test_a_secret_file_others_could_read_or_a_link_gets_one_warning(installed, case, which):
    """gateway.env and key.pem should be as setup.sh leaves them, their owner's alone (mode 600), or as a service
    install keeps them, root's and readable by the gateway's group alone (mode 640). For a file others could read, or a
    link, kg-edge and the Python gateway alike say one WARNING at --check, which a release runs on a staged gateway,
    naming the file and the fix and nothing the file holds, and still pass, so a running gateway keeps serving."""
    gw, _port = installed
    if which == "GW_EDGE=0":
        with (gw / "gateway.env").open("a") as f:
            f.write("GW_EDGE=0\n")
    else:                       # proxy.py reads gateway.env quietly, then becomes this kg-edge, which says it
        shutil.copy2(KG_EDGE_RELEASE, gw / "kg-edge")
    name, how = case.split()
    if how == "link":
        (gw / name).rename(gw / f"{name}.kept")
        (gw / name).symlink_to(gw / f"{name}.kept")
    else:
        (gw / name).chmod(0o644)
    res = _run_proxy_py(gw, "--check")
    warned = [line for line in res.stderr.splitlines() if line.startswith("WARNING")]
    assert res.returncode == 0 and "configuration OK" in res.stdout, res.stderr
    assert len(warned) == 1 and name in warned[0] and "chmod 600" in warned[0], res.stderr
    assert PASS not in res.stderr + res.stdout


def test_lib_sh_gateway_pid_discovers_kg_edge_by_dir(tmp_path, mock_backend):
    gw_a = tmp_path / "gw-a"
    gw_b = tmp_path / "gw-b"
    proc_a = _EdgeProcess(gw_a, _free_port(), f"app:{mock_backend}", plaintext=True)
    proc_b = _EdgeProcess(gw_b, _free_port(), f"app:{mock_backend}", plaintext=True)
    try:
        pidfile_a = gw_a / "gateway.pid"
        # Missing pidfile: pgrep fallback discovers proc_a, never proc_b.
        found = subprocess.check_output(
            ["bash", "-c", 'source "$1"; PIDFILE="$2"; gateway_pid', "t", str(LIB_SH), str(pidfile_a)],
            cwd=gw_a,
            text=True,
        ).strip()
        assert found == str(proc_a.proc.pid)

        # Foreign pid in pidfile: ignores foreign pid and discovers proc_a.
        pidfile_a.write_text(f"{proc_b.proc.pid}\n")
        found2 = subprocess.check_output(
            ["bash", "-c", 'source "$1"; PIDFILE="$2"; gateway_pid', "t", str(LIB_SH), str(pidfile_a)],
            cwd=gw_a,
            text=True,
        ).strip()
        assert found2 == str(proc_a.proc.pid)
    finally:
        proc_a.close()
        proc_b.close()


def test_lib_sh_finds_kg_edge_named_with_a_space_through_a_symlinked_directory(tmp_path, mock_backend):
    """kg-edge may run from a path with a space in it, and start.sh may run in a symbolic link to the gateway's
    directory, which proxy.py names resolved: gateway_pid finds kg-edge either way."""
    binary = tmp_path / "bin dir" / "kg edge"
    binary.parent.mkdir()
    binary.symlink_to(KG_EDGE_RELEASE)
    edge = _EdgeProcess(tmp_path / "real", _free_port(), f"app:{mock_backend}", plaintext=True, binary=binary)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real")
    try:
        found = subprocess.check_output(
            ["bash", "-c", 'cd "$3" && source "$1" && PIDFILE="$2" && gateway_pid', "t", str(LIB_SH),
             str(link / "none.pid"), str(link)], text=True).strip()
        assert found == str(edge.proc.pid)
    finally:
        edge.close()


# GW_TRUSTED_PROXY: kg-edge behind a proxy at 127.0.0.2 that names each request's visitor in X-KG-Client-IP (README.md,
# "Behind a proxy that names each visitor"). Each test client binds its own loopback source address, so kg-edge sees
# the proxy at 127.0.0.2 and any other program on this machine at 127.0.0.3.
_TRUSTED_PEER, _OTHER_PEER = "127.0.0.2", "127.0.0.3"


@pytest.fixture()
def proxied_edge(tmp_path, mock_backend):
    """kg-edge in front of the mock backend as the app ``app``, with GW_TRUSTED_PROXY=127.0.0.2."""
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend}", plaintext=True,
                        extra_cfg=(f"GW_TRUSTED_PROXY={_TRUSTED_PEER}",))
    yield edge
    edge.close()


def _from(edge: _EdgeProcess, source: str, headers: dict[str, str]) -> int:
    """The status of a GET of the app through ``edge``, on a new connection from the loopback address ``source``."""
    conn = http.client.HTTPConnection("127.0.0.1", edge.port, timeout=10, source_address=(source, 0))
    try:
        conn.request("GET", f"/{PREFIX}/app/x", headers=headers)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


def _raw_from(port: int, source: str, head: bytes) -> tuple[bytes, bool]:
    """What the gateway on ``port`` answers ``head``, sent from the loopback address ``source``, and whether it then
    closed the connection by itself within 5 seconds."""
    with socket.create_connection(("127.0.0.1", port), timeout=5, source_address=(source, 0)) as sock:
        sock.sendall(head)
        answer = b""
        try:
            while piece := sock.recv(65536):
                answer += piece
        except TimeoutError:
            return answer, False
    return answer, True


def test_kg_edge_refuses_a_gw_trusted_proxy_that_is_not_one_or_more_addresses(tmp_path):
    """GW_TRUSTED_PROXY is one or more exact IP addresses, comma-separated. kg-edge refuses to start, naming the
    setting, for an address it cannot read, a hostname, a network, a port, brackets, a zone id or an empty item, and
    starts with an empty value, one address, a list with spaces or an IPv4 address written as IPv6."""
    gw = tmp_path / "gw"
    gw.mkdir()
    base = (f"GW_PORT={_free_port()}\nGW_PREFIX={PREFIX}\nGW_USER={USER}\nGW_PASS={PASS}\n"
            "GW_BIND=127.0.0.1\nGW_APPS=app:9\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GW_")}

    def check(value: str) -> subprocess.CompletedProcess:
        (gw / "gateway.env").write_text(base + f"GW_TRUSTED_PROXY={value}\n")
        (gw / "gateway.env").chmod(0o600)
        return subprocess.run([str(KG_EDGE_RELEASE), "gateway", "--dir", str(gw), "--plaintext", "--check"], env=env,
                              capture_output=True, text=True, timeout=10)

    for value in ("1.2.3", "localhost", "203.0.113.0/24", "127.0.0.2:8443", "[::1]", "fe80::1%lo", "127.0.0.2,",
                  "127.0.0.2 127.0.0.3"):
        res = check(value)
        assert res.returncode != 0 and "GW_TRUSTED_PROXY" in res.stderr, \
            f"kg-edge started with GW_TRUSTED_PROXY={value}"
    for value in ("", "127.0.0.2", " 127.0.0.2 , ::1 ", "::ffff:127.0.0.2"):
        res = check(value)
        assert res.returncode == 0 and "configuration OK" in res.stdout, (value, res.stderr)


def test_the_python_gateway_refuses_to_start_behind_a_trusted_proxy(installed):
    """Only kg-edge reads the visitor's address that a proxy named in GW_TRUSTED_PROXY gives, so with GW_EDGE=0 the
    Python gateway (LEGACY) refuses to start and says why, rather than count every visitor as the proxy."""
    gw, _port = installed
    with (gw / "gateway.env").open("a") as f:
        f.write(f"GW_EDGE=0\nGW_TRUSTED_PROXY={_TRUSTED_PEER}\n")
    res = _run_proxy_py(gw, "--check")
    assert res.returncode != 0 and "GW_TRUSTED_PROXY" in res.stderr and "kg-edge" in res.stderr, \
        "the Python gateway started with GW_TRUSTED_PROXY set"
    assert "configuration OK" not in res.stdout


@pytest.mark.parametrize("user, ok", [("André", False), ("名前", False), ("gw:owner", False), ("gw owner", True)])
def test_both_gateways_start_only_on_a_printable_ascii_gw_user(installed, user, ok):
    """GW_USER is both the Basic login's name and the name the gateway signs for the serve, which proxy.py writes as
    Latin-1 and kg-edge as UTF-8, so a name beyond ASCII would reach the serve as a different name from each, or stop
    start.sh's signed read. Both gateways refuse to start on one, or on a ':', naming GW_USER, and both start on
    printable ASCII, a space included."""
    gw, _port = installed
    env_file = gw / "gateway.env"
    env_file.write_text(env_file.read_text().replace(f"GW_USER={USER}\n", f"GW_USER={user}\n"))
    env_file.chmod(0o600)
    edge = subprocess.run([str(KG_EDGE_RELEASE), "gateway", "--dir", str(gw), "--plaintext", "--check"],
                          env={k: v for k, v in os.environ.items() if not k.startswith("GW_")},
                          capture_output=True, text=True, timeout=10)
    with env_file.open("a") as f:
        f.write("GW_EDGE=0\n")
    for name, res in (("kg-edge", edge), ("proxy.py", _run_proxy_py(gw, "--check"))):
        if ok:
            assert res.returncode == 0 and "configuration OK" in res.stdout, (name, res.stderr)
        else:
            assert res.returncode != 0 and "GW_USER must be printable ASCII" in res.stderr, (name, res.stderr)


# the addresses the proxy names in ten wrong logins, one more address that those hold, and one that they leave free
_NAMED = {
    "ipv4": (["203.0.113.9"] * 10, "203.0.113.9", "203.0.113.10"),
    "ipv6-48": ([f"2001:db8:0:{i:x}::5" for i in range(1, 11)], "2001:db8:0:ff::5", "2001:db8:1::5"),
    "ipv4-as-ipv6": (["::ffff:203.0.113.20", "203.0.113.20"] * 5, "203.0.113.20", "::ffff:203.0.113.21"),
    "loopback": (["127.0.0.1"] * 10, "::ffff:127.0.0.1", "::1"),
}


@pytest.mark.parametrize("case", sorted(_NAMED))
def test_behind_its_trusted_proxy_kg_edge_counts_wrong_logins_by_the_named_address(proxied_edge, case):
    """A request from the proxy that GW_TRUSTED_PROXY names counts at the visitor's address in its X-KG-Client-IP:
    an IPv4 address written as IPv6 as the IPv4 one, an IPv6 address by its /48, and a loopback address too, which a
    socket peer of a loopback bind never counts as. Ten wrong logins there hold that address's next try, a right one,
    with a 429, and leave another address free."""
    wrong, held, free = _NAMED[case]
    for i, named in enumerate(wrong):
        got = _from(proxied_edge, _TRUSTED_PEER, {**_auth(f"user{i}", "wrong"), "X-KG-Client-IP": named})
        assert got == 401, (named, got)
    got = _from(proxied_edge, _TRUSTED_PEER, {**_auth(), "X-KG-Client-IP": held})
    assert got == 429, f"a try named {held} after ten wrong logins got {got}, not a 429"
    assert _from(proxied_edge, _TRUSTED_PEER, {**_auth(), "X-KG-Client-IP": free}) == 200


def test_behind_its_trusted_proxy_kg_edge_counts_a_repeated_wrong_password_once(proxied_edge):
    """kg-edge hands each try's own password to the repeat rule (state.rs BasicTries::decide): twelve tries from one
    address with one wrong password count once, so none is held, and new wrong passwords sent back to back after them
    count and are soon held. Eight in a row get no 429 only if the box pauses past each of four waits."""
    named = {"X-KG-Client-IP": "203.0.113.30"}
    for i in range(12):
        assert _from(proxied_edge, _TRUSTED_PEER, {**_auth(USER, "old"), **named}) == 401, i
    said = [_from(proxied_edge, _TRUSTED_PEER, {**_auth(USER, f"new wrong {i}"), **named}) for i in range(8)]
    assert 429 in said, said


def test_a_request_from_the_trusted_proxy_that_names_no_one_address_gets_a_400(proxied_edge):
    """A request from the trusted proxy must name its visitor in one X-KG-Client-IP field holding one address. With
    none, an empty one, two of them, or a list, a port, brackets, a zone id, a network or a name, it gets a 400, over
    HTTP/1.1 or HTTP/1.0, before its login is looked at, so its wrong login counts nowhere and no backend sees it.
    The gateway closes the connection after that 400 by itself, though the request does not ask it to."""
    auth = _auth(USER, "wrong")["Authorization"]
    forms = {
        "no X-KG-Client-IP": "",
        "an empty one": "X-KG-Client-IP: \r\n",
        "two of them": "X-KG-Client-IP: 203.0.113.9\r\nX-KG-Client-IP: 203.0.113.9\r\n",
        "a list": "X-KG-Client-IP: 203.0.113.9, 198.51.100.4\r\n",
        "a port": "X-KG-Client-IP: 203.0.113.9:443\r\n",
        "brackets": "X-KG-Client-IP: [2001:db8::7]\r\n",
        "a zone id": "X-KG-Client-IP: fe80::1%eth0\r\n",
        "a network": "X-KG-Client-IP: 203.0.113.0/24\r\n",
        "a name": "X-KG-Client-IP: localhost\r\n",
    }
    cases = [("HTTP/1.1", label, field) for label, field in forms.items()] + [("HTTP/1.0", "no X-KG-Client-IP", "")]
    for version, label, field in cases:
        head = f"GET /{PREFIX}/app/x {version}\r\nHost: x\r\nAuthorization: {auth}\r\n{field}\r\n"
        answer, closed = _raw_from(proxied_edge.port, _TRUSTED_PEER, head.encode())
        status = answer.split(b" ", 2)[1].decode() if answer.startswith(b"HTTP/1.1 ") else repr(answer[:40])
        assert status == "400", f"an {version} request from the trusted proxy with {label} got {status}, not a 400"
        assert closed and b"\r\nConnection: close\r\n" in answer, \
            f"the 400 for an {version} request with {label} left the connection open"
    assert _MOCK.seen == [], "a request that got a 400 reached the backend"


def test_kg_edge_sends_each_requests_named_visitor_on_and_never_the_header(proxied_edge):
    """kg-edge decides each request's visitor afresh, since a proxy sends several visitors' requests on one kept-alive
    connection: each one's X-Forwarded-For is the address its own X-KG-Client-IP names, in whatever case the field's
    name is written, and no backend gets X-KG-Client-IP itself."""
    conn = http.client.HTTPConnection("127.0.0.1", proxied_edge.port, timeout=10, source_address=(_TRUSTED_PEER, 0))
    try:
        for name, named, sent in (("X-KG-Client-IP", "203.0.113.9", "203.0.113.9"),
                                  ("x-kg-client-ip", "2001:db8::7", "2001:db8::7"),
                                  ("X-Kg-Client-Ip", "::ffff:198.51.100.4", "198.51.100.4")):
            conn.request("GET", f"/{PREFIX}/app/x", headers={**_auth(), name: named})
            resp = conn.getresponse()
            resp.read()
            assert resp.status == 200 and not resp.will_close, (named, resp.status)
            got = _MOCK.seen[-1][2]
            assert got.get("x-forwarded-for") == sent, \
                f"the backend was told {got.get('x-forwarded-for')}, not the {sent} the proxy named"
            assert not [k for k in got if k.startswith("x-kg-client")], f"X-KG-Client-IP reached the backend: {got}"
    finally:
        conn.close()


def test_a_peer_kg_edge_does_not_trust_names_no_visitor(proxied_edge):
    """From any peer but the trusted proxy, X-KG-Client-IP is dropped unread: the backend is told the peer's own
    address and never gets the field, and the peer's wrong logins count where its own address counts (nowhere, for a
    127.x peer of a 127.x bind), never at the address it named."""
    named = {"X-KG-Client-IP": "203.0.113.9"}
    assert _from(proxied_edge, _OTHER_PEER, {**_auth(), **named}) == 200
    got = _MOCK.seen[-1][2]
    assert got.get("x-forwarded-for") == _OTHER_PEER, got
    assert "x-kg-client-ip" not in got, "a peer kg-edge does not trust had its X-KG-Client-IP sent to the backend"
    for i in range(10):
        assert _from(proxied_edge, _OTHER_PEER, {**_auth(f"user{i}", "wrong"), **named}) == 401
    assert _from(proxied_edge, _OTHER_PEER, {**_auth(), **named}) == 200
    assert _from(proxied_edge, _TRUSTED_PEER, {**_auth(), **named}) == 200, \
        "a peer kg-edge does not trust spent the tries of the address it named"


def test_a_kept_alive_connection_from_the_proxy_names_the_visitor_in_each_request(proxied_edge):
    """kg-edge carries no visitor over from one request to the next on a kept-alive connection from the proxy. After
    a request that named 203.0.113.9 is answered and the connection kept, the next one on it, which names nobody,
    gets the 400 that closes the connection and never reaches the backend. An HTTP/1.0 request names its visitor as
    an HTTP/1.1 one does."""
    conn = http.client.HTTPConnection("127.0.0.1", proxied_edge.port, timeout=10, source_address=(_TRUSTED_PEER, 0))
    answers = []
    try:
        for named in ({"X-KG-Client-IP": "203.0.113.9"}, {}):
            conn.request("GET", f"/{PREFIX}/app/x", headers={**_auth(), **named})
            resp = conn.getresponse()
            resp.read()
            answers.append((resp.status, resp.will_close))
    finally:
        conn.close()
    assert answers == [(200, False), (400, True)], answers
    assert [seen[2].get("x-forwarded-for") for seen in _MOCK.seen] == ["203.0.113.9"], _MOCK.seen
    head = (f"GET /{PREFIX}/app/x HTTP/1.0\r\nHost: x\r\nAuthorization: {_auth()['Authorization']}\r\n"
            "X-KG-Client-IP: 198.51.100.4\r\n\r\n")
    answer, closed = _raw_from(proxied_edge.port, _TRUSTED_PEER, head.encode())
    assert answer.startswith(b"HTTP/1.1 200 ") and closed, answer[:60]
    assert _MOCK.seen[-1][2].get("x-forwarded-for") == "198.51.100.4", _MOCK.seen[-1]


@pytest.mark.parametrize("setting, count", [("::ffff:127.0.0.2", 1), ("::1, 127.0.0.2", 2)])
def test_kg_edge_trusts_its_proxy_in_any_form_of_gw_trusted_proxy(tmp_path, mock_backend, setting, count):
    """An IPv4 address written as IPv6, or one address of a list, names the proxy at 127.0.0.2 as 127.0.0.2 alone
    does, and the gateway's start lines say how many addresses it trusts."""
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend}", plaintext=True,
                        extra_cfg=(f"GW_TRUSTED_PROXY={setting}",))
    try:
        assert _from(edge, _TRUSTED_PEER, {**_auth(), "X-KG-Client-IP": "203.0.113.9"}) == 200
        assert _MOCK.seen[-1][2].get("x-forwarded-for") == "203.0.113.9", \
            f"GW_TRUSTED_PROXY={setting} did not trust the proxy at 127.0.0.2"
        line = f"gateway: behind {count} trusted proxy address{'' if count == 1 else 'es'} (GW_TRUSTED_PROXY)"
        assert line in edge.log.read_text(), f"kg-edge's start lines have no '{line}'"
    finally:
        edge.close()


def test_behind_its_trusted_proxy_kg_edge_counts_failed_joins_by_the_named_address(tmp_path, mock_backend):
    """Every count by address moves to the visitor's address the proxy names, the Basic retry limit's and the rest:
    ten failed joins at the door named from one address hold that address's next join with a 429 before the door
    sees it, and leave another address's joins to the door."""
    apps = f"app:{mock_backend},lineinfo:{mock_backend}"
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), apps, plaintext=True,
                        extra_cfg=("GW_LINEINFO_DOOR=1", f"GW_TRUSTED_PROXY={_TRUSTED_PEER}"))

    def join(named: str) -> int:
        conn = http.client.HTTPConnection("127.0.0.1", edge.port, timeout=10, source_address=(_TRUSTED_PEER, 0))
        try:
            conn.request("POST", f"/{PREFIX}/lineinfo/_kg/join", body=b"fail=1", headers={"X-KG-Client-IP": named})
            resp = conn.getresponse()
            resp.read()
            return resp.status
        finally:
            conn.close()

    try:
        assert [join("203.0.113.9") for _ in range(10)] == [403] * 10
        got = join("203.0.113.9")
        assert got == 429, f"an eleventh failed join named 203.0.113.9 got {got}, not a 429"
        assert join("198.51.100.4") == 403
        joins = [seen for seen in _MOCK.seen if seen[1].startswith("/_kg/join")]
        assert len(joins) == 11, f"the door saw {len(joins)} joins, not the 11 that were not held"
    finally:
        edge.close()


# ---- 3. TLS, the start log, fragments, interim answers, page rewriting and the actor signature ----

def test_tls_startup_never_logs_prefix_and_handles_http1_contracts(tmp_path, mock_backend):
    edge = _EdgeProcess(
        tmp_path / "gw",
        _free_port(),
        f"viewer:{mock_backend},lineinfo:{mock_backend}",
        plaintext=False,
        extra_cfg=("GW_ACTOR_KEY=my-actor-secret",),
    )
    try:
        # Startup log hides PREFIX.
        _until(lambda: "gateway up on https://" in edge.log.read_text())
        assert PREFIX not in edge.log.read_text()

        # Root concealment & unknown methods.
        st, hdrs, body = edge.request("GET", "/")
        assert (st, body) == (200, b"")
        assert hdrs["Cache-Control"] == "no-store"

        st, _, _ = edge.request("POST", "/")
        assert st == 404

        st, _, _ = edge.request("TRACE", "/wrong/app/")
        assert st == 404

        st, hdrs, _ = edge.request("TRACE", f"/{PREFIX}/lineinfo/")
        assert st == 401 and 'Basic realm="tools"' in hdrs["WWW-Authenticate"]

        st, _, body = edge.request("TRACE", f"/{PREFIX}/lineinfo/", headers=_auth())
        assert st == 501 and body

        # Raw '#' fragment on /viewer/ triggers 308 to /isa/ with origin preserved (Hyper fails this!).
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as raw_sock:
            ctx = ssl.create_default_context(cafile=str(edge.dir / "cert.pem"))
            with ctx.wrap_socket(raw_sock, server_hostname="127.0.0.1") as s:
                req = (
                    f"GET /{PREFIX}/viewer/x#//evil.example HTTP/1.1\r\n"
                    f"Host: 127.0.0.1\r\nConnection: close\r\n"
                    f"Authorization: {_auth()['Authorization']}\r\n\r\n"
                ).encode()
                s.sendall(req)
                raw_resp = b""
                while chunk := s.recv(4096):
                    raw_resp += chunk
        head = raw_resp.split(b"\r\n\r\n", 1)[0].decode("latin-1")
        assert head.startswith("HTTP/1.1 308 ")
        loc_line = [ln for ln in head.splitlines() if ln.lower().startswith("location:")][0]
        loc = loc_line.split(":", 1)[1].strip()
        assert loc == f"/{PREFIX}/isa/x"
        joined = urlsplit(urljoin("https://gw.example:8443/", loc))
        assert (joined.scheme, joined.netloc) == ("https", "gw.example:8443")

        # 103 Early Hints -> 502 + close.
        c = edge.connect()
        c.request("GET", f"/{PREFIX}/lineinfo/early-hints", headers=_auth())
        r = c.getresponse()
        body = r.read()
        assert r.status == 502 and b"interim 103" in body and r.will_close is True
        c.close()

        # 401 -> 403 + X-Gw-Backend-Status: 401 and WWW-Authenticate stripped.
        st, hdrs, body = edge.request("GET", f"/{PREFIX}/lineinfo/401", headers=_auth())
        assert st == 403 and hdrs["X-Gw-Backend-Status"] == "401"
        assert "WWW-Authenticate" not in hdrs

        # Signed X-KScope-Actor* verified + forged headers stripped.
        _MOCK.seen.clear()
        st, hdrs, _ = edge.request(
            "GET",
            f"/{PREFIX}/lineinfo/echo",
            headers={
                **_auth(),
                "X-KScope-Actor": "forged",
                "X-KScope-Actor-Sig": "forged",
                "X-Forwarded-For": "9.9.9.9",
            },
        )
        assert st == 200
        _, _, seen_hdrs, _ = _MOCK.seen[-1]
        ts = seen_hdrs["x-kscope-actor-ts"]
        expected_sig = hmac.new(b"my-actor-secret", f"{ts}\n{USER}".encode(), "sha256").hexdigest()
        assert seen_hdrs["x-kscope-actor"] == USER
        assert seen_hdrs["x-kscope-actor-sig"] == expected_sig
        assert seen_hdrs["x-forwarded-for"] == "127.0.0.1"
        assert "X-Gw-Connect-Ms" in hdrs and "X-Gw-Upstream-Ms" in hdrs
    finally:
        rc = edge.close()
        assert rc == 0


def test_html_shim_etag_gzip_and_csp3_parity(tmp_path, mock_backend):
    import proxy

    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend}", plaintext=True)
    try:
        # Gzipped HTML decoded, shimmed, ETag marked identically to proxy.py, re-gzipped when accepted.
        st, hdrs, body = edge.request(
            "GET",
            f"/{PREFIX}/app/gzip-html",
            headers={**_auth(), "Accept-Encoding": "gzip"},
        )
        assert st == 200 and hdrs["Content-Encoding"] == "gzip"
        assert "Accept-Encoding" in hdrs.get("Vary", "")
        assert hdrs["ETag"] == proxy._page_etag('"v1"')
        plain = gzip.decompress(body)
        assert proxy._shim(f"/{PREFIX}/app") in plain

        # q=0 suppresses gzip.
        st, hdrs, body = edge.request(
            "GET",
            f"/{PREFIX}/app/gzip-html",
            headers={**_auth(), "Accept-Encoding": "gzip;q=0"},
        )
        assert st == 200 and "Content-Encoding" not in hdrs
        assert proxy._shim(f"/{PREFIX}/app") in body

        # Multi-member gzip forwarded untouched.
        st, hdrs, _ = edge.request(
            "GET",
            f"/{PREFIX}/app/gzip-multi",
            headers={**_auth(), "Accept-Encoding": "gzip"},
        )
        assert st == 200 and hdrs["Content-Encoding"] == "gzip"

        # CSP3 inline script check.
        st, _, body_forbid = edge.request("GET", f"/{PREFIX}/app/csp-forbid", headers=_auth())
        assert st == 200 and b"<script>" not in body_forbid
        st, _, body_allow = edge.request("GET", f"/{PREFIX}/app/csp-allow", headers=_auth())
        assert st == 200 and proxy._shim(f"/{PREFIX}/app") in body_allow

        # Non-door strips __Host-kg_signup claim cookie and rewrites Location.
        st, hdrs, _ = edge.request("GET", f"/{PREFIX}/app/redirect", headers=_auth())
        assert st == 302
        assert hdrs["Location"] == f"/{PREFIX}/app/target?x=1"
        cookies = hdrs.get_all("Set-Cookie") or []
        assert all("__Host-kg_signup" not in c for c in cookies)
    finally:
        edge.close()


# ---- 4. Streaming, and a client that leaves ----

def test_ndjson_streaming_and_client_disconnect_cancellation(tmp_path, mock_backend):
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend}", plaintext=True)
    try:
        # Incremental NDJSON streaming without waiting for stream end.
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as sock:
            sock.sendall(
                f"GET /{PREFIX}/app/ndjson HTTP/1.1\r\nHost: x\r\nAuthorization: {_auth()['Authorization']}\r\n\r\n".encode()
            )
            buf = b""
            while b'{"step":1}\n' not in buf:
                buf += sock.recv(4096)
            assert b"Transfer-Encoding: chunked" in buf
            assert f"Location: /{PREFIX}/app/stream-dest".encode() in buf
            _MOCK.ndjson_release.set()
            while b"\r\n0\r\n\r\n" not in buf:
                buf += sock.recv(4096)
            assert b'{"step":2}\n' in buf

        # HTTP/1.0 client receives unchunked raw stream + close.
        _MOCK.ndjson_release.clear()
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as sock:
            sock.sendall(
                f"GET /{PREFIX}/app/ndjson HTTP/1.0\r\nHost: x\r\nAuthorization: {_auth()['Authorization']}\r\n\r\n".encode()
            )
            _MOCK.ndjson_release.set()
            buf = b""
            while chunk := sock.recv(4096):
                buf += chunk
            head, body = buf.split(b"\r\n\r\n", 1)
            assert b"Transfer-Encoding" not in head
            assert body == b'{"step":1}\n{"step":2}\n'

        # Premature Content-Length cut leaves HTTP/1.1 chunked stream without 0\r\n\r\n.
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as sock:
            sock.sendall(
                f"GET /{PREFIX}/app/cut-cl HTTP/1.1\r\nHost: x\r\nAuthorization: {_auth()['Authorization']}\r\n\r\n".encode()
            )
            buf = b""
            while chunk := sock.recv(4096):
                buf += chunk
            assert b'{"partial":true}\n' in buf
            assert not buf.endswith(b"0\r\n\r\n")

        # Client sending extra bytes while backend holds does NOT cancel; client FIN DOES cancel.
        _MOCK.hold_event = threading.Event()
        _MOCK.hold_released.clear()
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as sock:
            sock.sendall(
                f"GET /{PREFIX}/app/held HTTP/1.1\r\nHost: x\r\nAuthorization: {_auth()['Authorization']}\r\n\r\n".encode()
            )
            time.sleep(0.1)
            # Send extra byte on client socket: must NOT cancel.
            sock.sendall(b"G")
            time.sleep(0.1)
            _MOCK.hold_event.set()
            resp = b""
            while b"released" not in resp:
                resp += sock.recv(4096)
            assert b"200 OK" in resp

        _MOCK.hold_event = threading.Event()
        _MOCK.hold_released.clear()
        sock = socket.create_connection(("127.0.0.1", edge.port), timeout=5)
        sock.sendall(
            f"GET /{PREFIX}/app/held HTTP/1.1\r\nHost: x\r\nAuthorization: {_auth()['Authorization']}\r\n\r\n".encode()
        )
        time.sleep(0.1)
        sock.shutdown(socket.SHUT_WR)
        sock.close()
        # Upstream should drop/abort swiftly without waiting 10s hold_event.
        time.sleep(0.2)
    finally:
        if _MOCK.hold_event:
            _MOCK.hold_event.set()
        edge.close()


# ---- 5. The door, the preview, the bundle token, /mcp, and the accept caps' log ----

@pytest.mark.parametrize("gateway_name", ["door_gateway", "visitor_gateway"])
def test_kg_edge_queue_page_has_the_same_destination_with_and_without_basic(request, gateway_name, monkeypatch):
    port = request.getfixturevalue(gateway_name)
    path = "/secretprefix/lineinfo/_kg/line"
    expected = tp._LOGIN + "?next=/_kg/line" if gateway_name == "door_gateway" else "/secretprefix/lineinfo/"
    seen = []

    def queue_page(self):
        seen.append(self.path)
        self._send(302, Location="/")

    monkeypatch.setattr(tp._Backend, "do_GET", queue_page)
    for auth in ({}, tp._auth()):
        status, headers, _ = tp._request(port, "GET", path, headers={**auth, "Accept": "text/html"})
        assert (status, headers["Location"]) == (302, expected)
    assert seen == ["/_kg/line"]


def test_door_mcp_bundle_token_and_preview_parity(tmp_path, mock_backend):
    gw = tmp_path / "gw"
    gw.mkdir()
    tok = "ab" * 32
    tok_file = gw / "bundle.token"
    tok_file.write_text(tok + "\n")
    tok_file.chmod(0o600)

    edge = _EdgeProcess(
        gw,
        _free_port(),
        f"lineinfo:{mock_backend}",
        plaintext=True,
        extra_cfg=(
            "GW_LINEINFO_DOOR=1",
            "GW_LINEINFO_PREVIEW=1",
            f"GW_KBOX_BUNDLE_TOKEN_FILE={tok_file.name}",
        ),
        extra_env={"GW_MAX_CONNECTIONS": "16"},
    )
    try:
        # /mcp canonicalization 403 block.
        for bad in ("/mcp", "/%6dcp", "/%256dcp", "/x/../mcp", "/lineinfo/mcp", "/%ff", "/%2525252525256dcp"):
            st, _, _ = edge.request("GET", f"/{PREFIX}/lineinfo{bad}", headers=_auth())
            assert st == 403, bad
        st, _, _ = edge.request("GET", f"/{PREFIX}/lineinfo/MCP", headers=_auth())
        assert st == 200

        # Bundle token path unsigned 200, missing digest -> 401.
        sha = "cd" * 32
        st, _, body = edge.request("GET", f"/{PREFIX}/lineinfo/lineinfo/kbox/bundle/{tok}/{sha}.tar.gz")
        assert st == 200 and body == b"bundle-tar-gz"
        st, _, _ = edge.request("GET", f"/{PREFIX}/lineinfo/lineinfo/kbox/bundle/{tok}/{'40' * 32}.tar.gz")
        assert st == 401

        # Door cookie scoping & X-KG-Close: 1 closes connection.
        c = edge.connect()
        c.request("GET", f"/{PREFIX}/lineinfo/redirect", headers=_auth())
        r = c.getresponse()
        r.read()
        assert r.status == 302
        assert r.will_close is True
        cookies = r.headers.get_all("Set-Cookie") or []
        assert any(f"Path=/{PREFIX}/" in ck for ck in cookies)
        assert any("__Host-kg_signup=claim1; Path=/;" in ck for ck in cookies)
        c.close()

        # Gate 5xx -> exact 503 Retry-After: 2 body.
        _MOCK.gate_status = 500
        st, hdrs, body = edge.request(
            "GET",
            f"/{PREFIX}/lineinfo/page",
            headers={"Cookie": "kg_session=sess1"},
        )
        assert st == 503
        assert hdrs["Retry-After"] == "2"
        assert body == b"The studio did not answer in time. Try again in a moment.\n"

        # Preview admits visitor when gate says X-KG-Preview: 1.
        _MOCK.gate_status = 401
        _MOCK.gate_preview = "1"
        st, _, _ = edge.request("GET", f"/{PREFIX}/lineinfo/lineinfo/page")
        assert st == 200
        # Visitor POST > 16 KiB refused (401), but <= 96 KiB on guest_build allowed.
        st, _, _ = edge.request(
            "POST",
            f"/{PREFIX}/lineinfo/lineinfo/api/other",
            headers={"Content-Length": str(17 * 1024)},
            body=b"x" * (17 * 1024),
        )
        assert st == 401
        st, _, _ = edge.request(
            "POST",
            f"/{PREFIX}/lineinfo/lineinfo/api/guest_build",
            headers={"Content-Length": str(32 * 1024)},
            body=b"x" * (32 * 1024),
        )
        assert st == 200
    finally:
        edge.close()


def test_accept_cap_logs_on_first_close_and_flushes_on_sigterm(tmp_path):
    gw = tmp_path / "gw"
    edge = _EdgeProcess(
        gw,
        _free_port(),
        "app:127.0.0.1:9",
        plaintext=False,
        extra_env={"GW_MAX_CONNECTIONS": "1"},
    )
    held = None
    try:
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        # sending its request, so never evicted: each new connection is closed after its 2 s wait for a slot
        held = ctx.wrap_socket(socket.create_connection(("127.0.0.1", edge.port), timeout=5))
        held.sendall(b"GET /secretprefix/ HTTP/1.1\r\n")
        for _ in range(2):
            with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as s:
                s.settimeout(5)
                assert s.recv(1) == b""
        want_line = (
            "gateway: new connections closed at accept since the last such line: "
            "1 at the cap of 1 in all (GW_MAX_CONNECTIONS) and 0 at the cap of 1 "
            "from one address (GW_MAX_PER_ADDRESS)"
        )
        _until(lambda: want_line in edge.log.read_text(), 5.0)
        rc = edge.close()
        assert rc == 0
        lines = [ln for ln in edge.log.read_text().splitlines() if "at accept" in ln]
        assert lines == [want_line, want_line]
    finally:
        if held is not None:
            held.close()
        edge.close()


@pytest.mark.parametrize("case, tls", [(case, False) for case in sorted(tp._CAP_CASES)] + [("silent-first", True)])
def test_kg_edge_waits_and_evicts_past_its_cap_as_proxy_py_does(tmp_path, _stand_in, case, tls):
    """test_proxy.py's cases of a new connection past the cap (tp._CAP_CASES), against kg-edge with the same
    number of slots; over TLS, the silent connection is one stalled before its handshake."""
    slots, check = tp._CAP_CASES[case]
    edge = _EdgeProcess(tmp_path / "edge", _free_port(), f"app:{_stand_in}", plaintext=not tls,
                        extra_env={"GW_MAX_CONNECTIONS": str(slots)})
    try:
        if tls:
            client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
            check(edge.port, client)
        else:
            check(edge.port)
    finally:
        edge.close()


# ---- 6. The request target's and the headers' bytes ----

def _raw(port: int, data: bytes) -> bytes:
    """Send ``data`` as it is and read the answer until the gateway closes."""
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(data)
        got = b""
        while chunk := s.recv(65536):
            got += chunk
        return got


# bytes that a Python backend's str.split() takes for whitespace, so that "/mcp\x0b" is "/mcp" there, and bytes that
# no request line may hold
_UNSENDABLE = [b"\x0b", b"\x0c", b"\x1c", b"\x1f", b"\x85", b"\xa0", b"\x7f", b"\x00", b"\xe9"]


@pytest.mark.parametrize("byte", _UNSENDABLE)
def test_a_target_byte_outside_printable_ascii_never_reaches_a_backend(tmp_path, mock_backend, byte):
    """The /mcp refusal looks at the path as kg-edge splits the request line, on spaces and tabs; a byte such as
    \\x0b stays in that path but ends it on a Python backend. So no such path goes to any backend: the request gets
    a 400 and closes, as proxy.py's http.client refuses it (InvalidURL, or an encode error above ASCII)."""
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend},lineinfo:{mock_backend}",
                        plaintext=True, extra_cfg=("GW_LINEINFO_PUBLIC=1",))
    try:
        auth = _auth()["Authorization"].encode()
        for target in (b"/" + PREFIX.encode() + b"/lineinfo/mcp" + byte, b"/" + PREFIX.encode() + b"/app/x" + byte + b"y"):
            got = _raw(edge.port, b"POST " + target + b" HTTP/1.1\r\nHost: x\r\nAuthorization: " + auth
                       + b"\r\nContent-Length: 2\r\n\r\n{}")
            assert got.startswith(b"HTTP/1.1 400 "), (target, got[:80])
        assert _MOCK.seen == []
    finally:
        edge.close()


def test_header_bytes_above_ascii_pass_both_ways_as_they_were_sent(tmp_path, mock_backend):
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend}", plaintext=True)
    try:
        auth = _auth()["Authorization"].encode()
        got = _raw(edge.port, b"GET /" + PREFIX.encode() + b"/app/echo HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
                   b"Authorization: " + auth + b"\r\nX-Name: \xc3\xa9t\xc3\xa9\r\n\r\n")
        assert got.startswith(b"HTTP/1.1 200 ")
        assert _MOCK.seen[-1][2]["x-name"] == "\xc3\xa9t\xc3\xa9", "the backend got other bytes than the client sent"
        got = _raw(edge.port, b"GET /" + PREFIX.encode() + b"/app/utf8-header HTTP/1.1\r\nHost: x\r\n"
                   b"Connection: close\r\nAuthorization: " + auth + b"\r\n\r\n")
        assert b'Content-Disposition: attachment; filename="\xc3\xa9t\xc3\xa9.txt"\r\n' in got
    finally:
        edge.close()


def test_a_body_waiting_on_expect_100_continue_is_asked_for_once_the_request_passes(tmp_path, mock_backend):
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:{mock_backend}", plaintext=True)
    try:
        head = (f"POST /{PREFIX}/app/echo HTTP/1.1\r\nHost: x\r\nConnection: close\r\nExpect: 100-continue\r\n"
                "Content-Length: 5\r\n").encode()
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as s:
            s.sendall(head + b"Authorization: " + _auth()["Authorization"].encode() + b"\r\n\r\n")
            assert s.recv(4096) == b"HTTP/1.1 100 Continue\r\n\r\n"
            s.sendall(b"hello")
            got = b""
            while chunk := s.recv(65536):
                got += chunk
        assert got.startswith(b"HTTP/1.1 200 ") and got.endswith(b"hello")
        # a request refused before its body is read gets no 100, only its refusal
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as s:
            s.sendall(head + b"\r\n")
            assert s.recv(4096).startswith(b"HTTP/1.1 401 ")
    finally:
        edge.close()




# ---- 7. On the wire, rules whose test_proxy.py tests read proxy.py's tables or log ----

@pytest.mark.parametrize("_limits", [{"_GATE_ASK_LIMIT": "3", "_VISITOR_LIMIT": "8"}])
def test_kg_edge_asks_the_gate_past_its_gate_calls_and_pays_with_a_visitor_request(visitor_gateway):
    """The gate-call rule, which test_proxy.py's tests past the gate calls check in proxy.py's tables, here by its
    answers. The
    address's 3 gate calls go on made-up cookies, each shown the preview and counted as a visitor's request. Past
    them a made-up cookie is still asked about and goes the visitor's way, counted once, so outside the visitor's
    bases it gets the gateway's 401. A person's cookie is asked about, confirmed, reaches the door as a person's past
    a visitor's body cap, and costs nothing. So the address has exactly its 8 visitor requests, and past them a
    session the gate has not confirmed lately, a person's too, gets the 429 with no gate call, while the person
    confirmed lately is still a person."""
    port = visitor_gateway
    made_up = [{"Cookie": f"kg_session=made-up-{i}"} for i in range(9)]
    assert [tp._request(port, "GET", tp._PAGE, headers=h)[0] for h in made_up[:4]] == [200] * 4      # requests 1-4
    good = {"Cookie": "kg_session=good"}
    assert tp._request(port, "GET", tp._ACCOUNT, headers=good)[::2] == (200, tp._PERSON_STATE)
    large = b"x" * (tp.proxy._VISITOR_MAX_BODY + 1)
    code, _h, body = tp._request(port, "POST", tp._OWN, headers={**good, "Content-Type": "application/json"},
                                 body=large)
    assert (code, body) == (200, b"ok"), "the visitor's body cap"
    code, got, _b = tp._request(port, "GET", tp._ACCOUNT, headers=made_up[4])                         # request 5
    assert code == 401 and "WWW-Authenticate" not in got
    assert [tp._request(port, "GET", tp._PAGE, headers=h)[0] for h in made_up[5:8]] == [200] * 3      # requests 6-8
    visit, person = ["/_kg/gate", "/lineinfo/page"], ["/_kg/gate", "/_kg/account?state", "/lineinfo/own/save"]
    assert [s[1] for s in tp._Backend.seen] == visit * 4 + person + ["/_kg/gate"] + visit * 3
    tp._Backend.seen.clear()
    for headers in (made_up[8], {"Cookie": "kg_session=slow"}):
        code, got, _b = tp._request(port, "GET", tp._ACCOUNT, headers=headers)
        assert (code, got["Retry-After"], got["Connection"]) == (429, "60", "close"), headers
    assert tp._Backend.seen == []
    assert tp._request(port, "GET", tp._ACCOUNT, headers=good)[::2] == (200, tp._PERSON_STATE)


@pytest.mark.parametrize("framing", ["close", "trickled-chunks"])
@pytest.mark.parametrize("_limits", [{"_VISITOR_REPLY_S": "0.5"}])
def test_kg_edge_ends_a_visitors_stream_at_its_replys_deadline_while_the_door_pauses(tmp_path, monkeypatch, _limits,
                                                                                     framing):
    """As test_proxy.py's test of a visitor's stream against its reply's deadline, which reads proxy.py's log: a door
    that sends a line and pauses, framing its stream with Connection: close as the real door does, or one that sends
    a chunk's size a byte at a time, cannot hold the visitor's seat past the deadline, and its hop is closed."""
    stop, hop_closed = threading.Event(), threading.Event()

    class Door(tp._Backend):
        def do_GET(self):
            if not self.path.startswith("/lineinfo/stream"):
                return super().do_GET()
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            if framing == "close":
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b'{"n": 1}\n')
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(b'9\r\n{"n": 1}\n\r\n')
            self.wfile.flush()
            try:
                while not stop.wait(0.1):
                    if framing != "close":
                        self.wfile.write(b"0")             # a chunk-size line that never ends
                        self.wfile.flush()
                    # the gateway sends nothing after its request, so a readable hop is one it closed
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1):
                        hop_closed.set()
                        return
            except OSError:
                hop_closed.set()

    monkeypatch.setattr(tp._Backend, "preview", "public")
    door = ThreadingHTTPServer(("127.0.0.1", 0), Door)
    door.daemon_threads = True
    testserve.serve(door)
    edge = _visitor_edge(tmp_path, door.server_address[1], _limits)
    try:
        with socket.create_connection(("127.0.0.1", edge.port), timeout=5) as sock:
            sock.sendall(b"GET /secretprefix/lineinfo/lineinfo/stream HTTP/1.1\r\nHost: x\r\n\r\n")
            t0, got = time.monotonic(), b""
            while chunk := sock.recv(65536):
                got += chunk
            took = time.monotonic() - t0
        assert got.startswith(b"HTTP/1.1 200 ") and b'{"n": 1}' in got and took < 3, (took, got)
        assert hop_closed.wait(5)
    finally:
        stop.set()
        edge.close()
        door.shutdown()
        door.server_close()


def test_kg_edge_reads_a_length_padded_with_zeros_as_the_number_it_spells(door_gateway):
    """As proxy.py's _length_value: a Content-Length padded with zeros is the number it spells however many zeros, on
    the sign-in page and a Basic client's POST, and 5,000 nines are a 413, not a 400."""
    body = b'{"username": "ann", "password": "a long password"}'
    conn = tp._raw_request(door_gateway, "POST", tp._LOGIN, headers={"Content-Type": "application/json"},
                           length="0" * 20 + str(len(body)), body=body)
    assert conn.getresponse().status != 413
    conn.close()
    assert [s[:2] for s in tp._Backend.seen] == [("POST", "/_kg/login")] and tp._Backend.seen[0][3] == body
    conn = tp._raw_request(door_gateway, "POST", "/secretprefix/app/x", headers=_auth(), length="0" * 20 + "1",
                           body=b"x")
    assert conn.getresponse().status == 200 and tp._Backend.seen[-1][3] == b"x"
    conn.close()
    conn = tp._raw_request(door_gateway, "POST", "/secretprefix/app/x", headers=_auth(), length="9" * 5000, body=None)
    assert conn.getresponse().status == 413
    conn.close()


@pytest.mark.parametrize("version, reaches", [("HTTP/0.9", False), ("HTTP/+1.+1", False), ("HTTP/1.01", False),
                                              ("HTTP/1.9", True)])
def test_kg_edge_takes_http_1_and_one_digit_only(gateway, version, reaches):
    """kg-edge reads HTTP/1.x only, so a request that says HTTP/0.9, which proxy.py answers with no head and
    must then keep a visitor's deadline for (test_proxy.py's stream deadline test), gets a 400 and reaches nothing.
    It takes a version as RFC 9112 writes it, HTTP/1. and one digit, so "+1" and "01" get a 400 too, where proxy.py
    would compare "HTTP/1.01" as a string, below "HTTP/1.1"; HTTP/1.9 is an HTTP/1.x in both."""
    with socket.create_connection(("127.0.0.1", gateway), timeout=5) as s:
        s.sendall(f"GET /{PREFIX}/app/x {version}\r\nHost: x\r\nConnection: close\r\n".encode() + b"Authorization: "
                  + _auth()["Authorization"].encode() + b"\r\n\r\n")
        got = b""
        while chunk := s.recv(65536):
            got += chunk
    assert got.startswith(b"HTTP/1.1 200 " if reaches else b"HTTP/1.1 400 "), got
    assert bool(tp._Backend.seen) == reaches


def test_kg_edge_reads_a_visitors_padded_length_as_the_number_it_spells(visitor_gateway):
    """A visitor's POST rule reads its length with length_value too: zeros before a 2 make 2, and the body reaches
    the door; 5,000 nines are past every cap, so that request never does."""
    path, hdrs = "/secretprefix/lineinfo/lineinfo/api/guest_build", {"Content-Type": "application/json"}
    conn = tp._raw_request(visitor_gateway, "POST", path, headers=hdrs, length="0" * 20 + "2", body=b"{}")
    conn.getresponse().read()
    conn.close()
    assert [s[:2] for s in tp._Backend.seen] == [("POST", "/lineinfo/api/guest_build")]
    assert tp._Backend.seen[0][3] == b"{}"
    tp._Backend.seen.clear()
    conn = tp._raw_request(visitor_gateway, "POST", path, headers=hdrs, length="9" * 5000, body=None)
    assert conn.getresponse().status == 401
    conn.close()
    assert tp._Backend.seen == []


def test_kg_edge_takes_the_gates_answer_from_its_head_and_never_waits_for_its_body(door_gateway, monkeypatch):
    """As proxy.py's _ask_gate, which reads only the gate's head: a gate that sends its refusal's head at once and
    holds its body past the call's 5 s gets its refusal acted on at once, never a 503 for a door that answered."""
    release, original = threading.Event(), tp._Backend.do_GET

    def gate_with_a_late_body(self):
        if self.path != "/_kg/gate":
            return original(self)
        type(self).seen.append((self.command, self.path, dict(self.headers)))
        self.send_response(401)
        self.send_header("Content-Length", "1")
        self.end_headers()
        self.wfile.flush()
        release.wait(10)
        try:
            self.wfile.write(b"x")
        except OSError:
            pass

    monkeypatch.setattr(tp._Backend, "do_GET", gate_with_a_late_body)
    try:
        t0 = time.monotonic()
        code, _h, _b = tp._request(door_gateway, "GET", "/secretprefix/lineinfo/lineinfo/page",
                                   headers={"Cookie": "kg_session=made-up"})
        assert (code, time.monotonic() - t0 < 2) == (401, True)
        assert [s[1] for s in tp._Backend.seen] == ["/_kg/gate"]
    finally:
        release.set()


def _checkout_with_a_fake_make(tmp_path, setting):
    """A checkout's studio/gateway (kg-edge/ there is the source folder) with the gateway.env line `setting`, and a
    make on PATH that writes its arguments to make.args and fails with 3. Returns (gateway folder, env, make.args)."""
    gw = tmp_path / "studio" / "gateway"
    (gw / "kg-edge" / "src").mkdir(parents=True)
    for name in ("start.sh", "lib.sh", "proxy.py"):
        shutil.copy(HERE / name, gw / name)
    (gw / "gateway.env").write_text(f"GW_PORT={_free_port()}\nGW_PREFIX={PREFIX}\nGW_USER={USER}\nGW_PASS={PASS}\n"
                                    f"GW_BIND=127.0.0.1\nGW_APPS=app:9\n{setting}")
    fake = tmp_path / "bin"
    fake.mkdir()
    said = tmp_path / "make.args"
    (fake / "make").write_text(f'#!/bin/sh\necho "$@" > {said}\nexit 3\n')
    (fake / "make").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GW_", "KG_EDGE_"))}
    env["PATH"] = f"{fake}:{env['PATH']}"
    return gw, env, said


@pytest.mark.parametrize("setting", ["", "GW_EDGE=1\n", "GW_EDGE=0\nGW_EDGE=1\n"])
def test_start_sh_brings_a_checkouts_kg_edge_build_up_to_date_every_time(tmp_path, setting):
    """In a checkout, kg-edge/ beside start.sh is the source folder, not a binary, so with GW_EDGE unset or 1 (the last
    line for a key counts, as in proxy.py) start.sh runs make kg-edge at the checkout's root before it starts anything,
    with or without a build already there, so a changed source never starts as its old build. A make that fails stops start.sh when there is no build, and with one it warns and goes on with that build,
    so a source that does not compile, or a box without cargo, still brings up the backends.
    Beside an installed kg-edge, as the release routes lay a gateway out, it runs no make."""
    gw, env, said = _checkout_with_a_fake_make(tmp_path, setting)
    build = gw / "kg-edge" / "target" / "release" / "kg-edge"
    res = subprocess.run(["bash", str(gw / "start.sh")], env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode == 3 and "building kg-edge" in res.stdout, (res.stdout, res.stderr)
    assert "set GW_EDGE=0 in gateway.env" in res.stderr, res.stderr      # the way back, said where it fails
    assert said.read_text().split() == ["-s", "-C", str(tmp_path), "kg-edge"]
    said.unlink()
    build.parent.mkdir(parents=True)
    build.write_text("#!/bin/sh\nexit 7\n")  # a build, which proxy.py --check runs: its 7 stops start.sh there
    build.chmod(0o755)
    res = subprocess.run(["bash", str(gw / "start.sh")], env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode == 7 and "building kg-edge" in res.stdout, (res.stdout, res.stderr)
    assert "WARNING: make kg-edge failed (rc 3)" in res.stderr and said.exists(), res.stderr
    said.unlink()
    shutil.rmtree(gw / "kg-edge")
    (gw / "kg-edge").write_text("#!/bin/sh\nexit 7\n")  # installed: proxy.py --check runs it, and its 7 stops start.sh
    (gw / "kg-edge").chmod(0o755)
    res = subprocess.run(["bash", str(gw / "start.sh")], env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode == 7 and "building kg-edge" not in res.stdout and not said.exists(), (res.stdout, res.stderr)


@pytest.mark.parametrize("setting", ["GW_EDGE = 0\n", "GW_EDGE=1\nGW_EDGE=0\n"])
def test_with_gw_edge_0_start_sh_and_funnel_sh_build_no_kg_edge(tmp_path, setting):
    """GW_EDGE=0 runs the Python gateway, so build_kg_edge, which start.sh and funnel.sh call, runs no make."""
    gw, env, said = _checkout_with_a_fake_make(tmp_path, setting)
    res = subprocess.run(["bash", "-c", 'ROOT="$(cd ../.. && pwd)"; source ./lib.sh; build_kg_edge && echo none'],
                         cwd=gw, env=env, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0 and res.stdout == "none\n" and not said.exists(), (res.stdout, res.stderr)


# ---- 8. Every route of the Python gateway, by method and path, is kg-edge's too ----

def _route_stand_in(app: str) -> type:
    """test_proxy.py's stand-in door for ``app``, with a seen list of its own, so a request that reaches the wrong app
    shows, and answering PUT, PATCH, DELETE and OPTIONS as it answers POST, so every request passed to it shows."""
    post = tp._Backend.do_POST
    return type(f"_StandIn_{app}", (tp._Backend,), {"seen": [], "do_PUT": post, "do_PATCH": post,
                                                     "do_DELETE": post, "do_OPTIONS": post})


# every method proxy.py's Handler answers (its do_ names), and the callers its routes tell apart
_METHODS = tuple(name[len("do_"):] for name in vars(tp.proxy.Handler) if name.startswith("do_"))
_CALLERS = {"a visitor": {}, "a person": {"Cookie": tp._PEOPLE[0]}, "the owner": _auth()}
_ROUTE_APPS = ("app", "lineinfo", "viewer")


def _paths_proxy_py_names() -> set[str]:
    """Every path proxy.py names, taken from the module, not its text: each string of path characters that starts
    with "/" among its module's values (in tuples, sets and dicts too) and the constants of each function and class it
    defines. A route proxy.py gains names its path in one of those, so the test below asks for it unchanged. The
    module's own dunder names (its file, its builtins) name no route."""
    proxy = tp.proxy
    found, done, todo = set(), set(), [v for k, v in vars(proxy).items() if not k.startswith("__")]
    while todo:
        v = todo.pop()
        if isinstance(v, str):
            if re.fullmatch(r"/[\w.~/-]*", v, re.ASCII):
                found.add(v)
        elif isinstance(v, (tuple, list, set, frozenset)):
            todo += v
        elif isinstance(v, dict):
            todo += [*v, *v.values()]
        elif isinstance(v, (staticmethod, classmethod)):
            todo.append(v.__func__)
        elif isinstance(v, types.CodeType):
            todo += v.co_consts
        elif (inspect.isfunction(v) or inspect.isclass(v)) and v.__module__ == proxy.__name__ and v not in done:
            done.add(v)
            if inspect.isfunction(v):
                todo.append(v.__code__)
            else:
                todo += vars(v).values()
    return found


def _route_probes() -> list[str]:
    """The paths both gateways are asked for: each path proxy.py names, under the prefix and at the door (under
    lineinfo/), each app's root and a path under it, the bare root and the prefix, and the public bundle and its
    install script in both spellings, which proxy.py matches by its pattern (_PUBLIC_BUNDLE) and so names no path of."""
    public = (f"/kbox/bundle/{tp.BUNDLE_TOKEN}/{'a' * 64}.tar.gz",
              f"/kbox/script/{tp.BUNDLE_TOKEN}/{'a' * 64}/kbox_install.py")
    paths = {"/", f"/{PREFIX}"} | {f"/{PREFIX}/lineinfo{door}{p}" for door in ("", "/lineinfo") for p in public}
    for name in _paths_proxy_py_names():
        paths |= {f"/{PREFIX}{name}", f"/{PREFIX}/lineinfo{name}"}
    for app in (*_ROUTE_APPS, *tp.proxy._MOUNTS.values()):
        paths |= {f"/{PREFIX}/{app}", f"/{PREFIX}/{app}/x"}
    return sorted(paths)


def _installed_gateway(gw: Path, backends: dict[str, int], edge: bool) -> tuple[subprocess.Popen, int]:
    """A gateway installed as a release installs it (the installed fixture's layout), a door with the preview on in
    front of the stand-ins at ``backends`` (each app's port): kg-edge, the default, when ``edge``, else the Python
    gateway (GW_EDGE=0). Its process, once it says it is up, and its port."""
    gw.mkdir()
    shutil.copy2(PROXY_PY, gw / "proxy.py")
    if edge:
        shutil.copy2(KG_EDGE_RELEASE, gw / "kg-edge")
    _mint_cert(gw)
    token = gw / "bundle.token"
    token.write_text(tp.BUNDLE_TOKEN + "\n")
    token.chmod(0o600)
    port = _free_port()
    apps = ",".join(f"{app}:{port}" for app, port in backends.items())
    (gw / "gateway.env").write_text(
        f"GW_PORT={port}\nGW_PREFIX={PREFIX}\nGW_USER={USER}\nGW_PASS={PASS}\nGW_BIND=127.0.0.1\nGW_APPS={apps}\n"
        f"GW_LINEINFO_DOOR=1\nGW_LINEINFO_PREVIEW=1\nGW_KBOX_BUNDLE_TOKEN_FILE={token.name}\n"
        + ("" if edge else "GW_EDGE=0\n"))
    base = {k: v for k, v in os.environ.items() if not k.startswith(("GW_", "KG_EDGE_"))}
    with (gw / "gw.log").open("wb") as log:
        proc = subprocess.Popen([sys.executable, "-I", str(gw / "proxy.py")], cwd=gw, stdout=log, stderr=log, env=base)
    try:
        _until(lambda: "gateway up on https://" in (gw / "gw.log").read_text() or proc.poll() is not None, 15)
        assert proc.poll() is None, (gw / "gw.log").read_text()
    except BaseException:
        _stop(proc)
        raise
    return proc, port


def _stop(proc: subprocess.Popen) -> None:
    """SIGTERM, and SIGKILL if that has not ended it in 10 s, so no gateway outlives its test."""
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _route_answers(gw: Path, port: int, paths: list[str], stand_ins: dict[str, type]) -> dict:
    """Each caller's request of each method for each path, on a connection of its own: the gateway's status, its
    Location with its own address written as PORT, and each request it passed on: the app it reached, its method and
    path, whether it was signed, and whether it carried the caller's own Cookie. The gateway's own gate calls (a
    GET /_kg/gate with no X-Forwarded-Prefix) are left out."""
    ctx = ssl.create_default_context(cafile=str(gw / "cert.pem"))
    answers = {}
    for who, headers in _CALLERS.items():
        for method in _METHODS:
            body = b"{}" if method in ("POST", "PUT", "PATCH") else None
            for path in paths:
                for cls in stand_ins.values():
                    cls.seen.clear()
                c = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=ctx)
                try:
                    c.request(method, path, body=body, headers=headers)
                    r = c.getresponse()
                    r.read()
                finally:
                    c.close()
                location = (r.getheader("Location") or "").replace(f"127.0.0.1:{port}", "127.0.0.1:PORT")
                passed = []
                for app, cls in stand_ins.items():
                    for seen in cls.seen:
                        sent = {k.lower(): v for k, v in seen[2].items()}
                        if seen[1] == "/_kg/gate" and "x-forwarded-prefix" not in sent:
                            continue
                        passed.append((app, seen[0], seen[1], "x-kscope-actor" in sent,
                                       sent.get("cookie") == headers.get("Cookie")))
                answers[who, method, path] = r.status, location, passed
    return answers


def test_kg_edge_passes_every_request_the_python_gateway_passes(tmp_path):
    """Every route of the Python gateway is kg-edge's too. Both are installed from the same gateway.env, a door with the
    preview on, and each is asked for every path proxy.py names (_route_probes) with every method it answers, by a
    visitor, a person and the owner. kg-edge must answer each request with the Python gateway's status and Location,
    and pass it on or not as the Python gateway does (to the same app, signed or not, with the caller's cookie or
    not), so a route added to proxy.py alone turns this red, as the temporary account's route once would have. The
    rest of what a passed request carries is the other parts' to check."""
    stand_ins = {app: _route_stand_in(app) for app in _ROUTE_APPS}
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), cls) for cls in stand_ins.values()]
    for server in servers:
        server.daemon_threads = True
        testserve.serve(server)
    backends = {app: server.server_address[1] for app, server in zip(stand_ins, servers)}
    paths = _route_probes()
    answers = {}
    try:
        for edge in (False, True):
            gw = tmp_path / ("kg-edge" if edge else "python")
            proc, port = _installed_gateway(gw, backends, edge)
            try:
                answers[edge] = _route_answers(gw, port, paths, stand_ins)
            finally:
                _stop(proc)
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
    python, edge = answers[False], answers[True]
    # the probes find a route that only a constant of proxy.py names
    assert python["a visitor", "POST", f"/{PREFIX}/lineinfo/_kg/temporary"] == (
        200, "", [("lineinfo", "POST", "/_kg/temporary", False, True)])
    differ = [f"{who} {method} {path}: proxy.py {python[who, method, path]}, kg-edge {edge[who, method, path]}"
              for who, method, path in python if python[who, method, path] != edge[who, method, path]]
    assert not differ, f"{len(differ)} of {len(python)} requests differ:\n" + "\n".join(differ[:40])


def test_kg_edge_streams_large_and_chunked_responses(tmp_path):
    """kg-edge streams >1 MiB Content-Length, unencoded chunked binary, and >1 MiB
    chunked text while still compressing <1 MiB chunked text."""
    released = threading.Event()
    big_bin = b"B" * 1_200_000
    big_txt = b"T" * 1_200_000
    small_txt = b"S" * 2048

    class StreamMock(BaseHTTPRequestHandler):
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
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.wfile.write(f"{len(small_txt):x}\r\n".encode() + small_txt + b"\r\n0\r\n\r\n")

        def log_message(self, *_args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), StreamMock)
    srv.daemon_threads = True
    testserve.serve(srv)
    edge = _EdgeProcess(tmp_path / "gw", _free_port(), f"app:127.0.0.1:{srv.server_address[1]}", plaintext=True)
    try:
        hdrs = dict(_auth(), **{"Accept-Encoding": "gzip"})
        c = http.client.HTTPConnection("127.0.0.1", edge.port, timeout=5)
        try:
            c.request("GET", f"/{PREFIX}/app/chunked-bin", headers=hdrs)
            r = c.getresponse()
            assert r.status == 200 and r.getheader("Transfer-Encoding") == "chunked"
            assert r.read(5) == b"hello"
            released.set()
            assert r.read() == b"world"

            for p, want in (("big-bin", big_bin), ("chunked-big-txt", big_txt)):
                c.request("GET", f"/{PREFIX}/app/{p}", headers=hdrs)
                r = c.getresponse()
                assert r.status == 200 and r.getheader("Transfer-Encoding") == "chunked"
                assert not r.getheader("Content-Encoding")
                assert r.read() == want

            c.request("GET", f"/{PREFIX}/app/chunked-small-txt", headers=hdrs)
            r = c.getresponse()
            assert r.status == 200 and r.getheader("Content-Encoding") == "gzip"
            assert gzip.decompress(r.read()) == small_txt
        finally:
            c.close()
    finally:
        edge.close()
        srv.shutdown()
        srv.server_close()


def test_kg_edge_evicts_idle_keepalive_past_one_second(tmp_path):
    """when GW_MAX_CONNECTIONS is full of kept-alive connections idle for less than a second, a new connection
    waits, and is served once one of them has been idle a second and is evicted for it."""
    class OkHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), OkHandler)
    srv.daemon_threads = True
    testserve.serve(srv)
    edge = _EdgeProcess(
        tmp_path / "gw", _free_port(), f"app:127.0.0.1:{srv.server_address[1]}",
        plaintext=True,
        extra_env={"GW_MAX_CONNECTIONS": "2"},
    )
    conns = []
    try:
        for _ in range(2):
            c = http.client.HTTPConnection("127.0.0.1", edge.port, timeout=5)
            c.request("GET", f"/{PREFIX}/app/", headers=_auth())
            r = c.getresponse(); r.read()
            assert r.status == 200 and not r.will_close
            conns.append(c)
        start = time.monotonic()
        c3 = http.client.HTTPConnection("127.0.0.1", edge.port, timeout=5)
        conns.append(c3)
        c3.request("GET", f"/{PREFIX}/app/", headers=_auth())
        r3 = c3.getresponse(); r3.read()
        assert r3.status == 200
        assert 0.8 < time.monotonic() - start < 2.0, "it waited for a kept connection to be idle a second"
    finally:
        for c in conns:
            c.close()
        edge.close()
        srv.shutdown()
        srv.server_close()
