"""The studio's status says where its container runs and warns when that is not where requests enter Modal
(_app_control.placement), because each request then travels on to the container and back. trip_probe.py measures
that trip, and keeps a stopped studio's start out of it."""
from __future__ import annotations

import http.server
import re
import socket
import ssl
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "studio/cloud"))

import _app_control  # noqa: E402
import trip_probe  # noqa: E402


def test_a_container_far_from_the_ingress_gets_a_note(monkeypatch):
    monkeypatch.setenv("MODAL_REGION", "eu-west")
    monkeypatch.setenv("MODAL_CLOUD_PROVIDER", "CLOUD_PROVIDER_AZURE")
    out = _app_control.placement("us-east")
    assert out["region"] == "eu-west" and out["cloud"] == "azure" and out["requests_enter"] == "us-east"
    assert "us-east" in out["placement_note"] and "eu-west" in out["placement_note"]


def test_a_container_where_requests_enter_gets_none(monkeypatch):
    monkeypatch.setenv("MODAL_REGION", "us-east")
    monkeypatch.setenv("MODAL_CLOUD_PROVIDER", "CLOUD_PROVIDER_AWS")
    assert _app_control.placement("us-east") == {"region": "us-east", "cloud": "aws", "requests_enter": "us-east"}


def test_outside_modal_nothing_is_claimed(monkeypatch):
    monkeypatch.delenv("MODAL_REGION", raising=False)
    monkeypatch.delenv("MODAL_CLOUD_PROVIDER", raising=False)
    assert _app_control.placement("us-east") == {"region": None, "cloud": None, "requests_enter": "us-east"}


@pytest.mark.tree_scan
def test_the_status_carries_it_and_the_console_shows_it():
    control = (ROOT / "studio/cloud/_app_control.py").read_text()
    assert "**placement(a.ROUTING_REGION)" in control
    console = (ROOT / "studio/cloud/console.html").read_text()
    assert '["Placement", placementRow(st.container)]' in console


_CONNECT = socket.create_connection        # the real one, which each probe's stand-in connects through


def _probe(monkeypatch, url, status_of):
    """Run trip_probe.main against a local plain-HTTP server whose n-th reply has status ``status_of(n)`` ->
    (the paths it saw, the ports the probe connected to)."""
    seen, ports = [], []

    class Server(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen.append(self.path)
            self.send_response(status_of(len(seen)))
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(socket, "gethostbyname", lambda host: "127.0.0.1")

    def create_connection(address, timeout=None):
        ports.append(address[1])
        return _CONNECT(("127.0.0.1", server.server_port), timeout)
    monkeypatch.setattr(socket, "create_connection", create_connection)

    class PlainHttp:                                   # the local server speaks HTTP without TLS
        def wrap_socket(self, sock, server_hostname=None):
            return sock

    monkeypatch.setattr(ssl, "create_default_context", PlainHttp)
    monkeypatch.setattr(sys, "argv", ["trip_probe.py", url, "--n", "3"])
    try:
        trip_probe.main()
    finally:
        server.shutdown()
    return seen, ports


def test_the_trip_probe_connects_to_the_port_the_address_names(monkeypatch, capsys):
    seen, ports = _probe(monkeypatch, "https://studio.example:8443", lambda n: 200)
    assert len(seen) == 4 and set(ports) == {8443}
    _, ports = _probe(monkeypatch, "studio.example", lambda n: 200)
    assert set(ports) == {443}


def test_the_trip_probe_refuses_to_time_an_error_page(monkeypatch, capsys):
    with pytest.raises(SystemExit, match="status 503"):
        _probe(monkeypatch, "https://studio.example", lambda n: 503 if n > 1 else 200)
    with pytest.raises(SystemExit, match="https://"):
        _probe(monkeypatch, "http://studio.example", lambda n: 200)


def test_the_trip_probe_keeps_the_first_get_out_of_the_median(monkeypatch, capsys):
    """The probe's first GET wakes a stopped studio, which took 7 s on a test deployment, so it is reported on its own and the
    median and spread of the kept-alive GETs hold only the trip. Here the first reply is 0.5 s late."""
    seen = []

    class FirstIsLate(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen.append(self.path)
            if len(seen) == 1:
                time.sleep(0.5)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FirstIsLate)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    connect = socket.create_connection
    monkeypatch.setattr(socket, "gethostbyname", lambda host: "127.0.0.1")
    monkeypatch.setattr(socket, "create_connection",
                        lambda address, timeout=None: connect(("127.0.0.1", server.server_port), timeout))

    class PlainHttp:                                   # the local server speaks HTTP without TLS
        def wrap_socket(self, sock, server_hostname=None):
            return sock

    monkeypatch.setattr(ssl, "create_default_context", PlainHttp)
    monkeypatch.setattr(sys, "argv", ["trip_probe.py", "https://studio.example", "--n", "5"])
    try:
        trip_probe.main()
    finally:
        server.shutdown()
    out = capsys.readouterr().out
    assert len(seen) == 6 and set(seen) == {"/_kg/login?signed-in"}
    assert int(re.search(r"first GET \S+ \(includes the start of a stopped studio\): (\d+) ms", out)[1]) >= 500
    kept = r"kept-alive connection, n=5: median \d+ ms \(quartiles \d+ to \d+, \d+ to (\d+)\)"
    slowest = int(re.search(kept, out)[1])
    assert slowest < 400, out
