"""`cudaexplorer quiet` (kernelgod.py:cmd_quiet), the release window's reading of a self-hosted studio
(docs/self-hosting.md, "Update"): one JSON line of counts from the serve's own status, read as its owner,
and nothing else of it, so no person's label, id or data reaches the release loop's log. The serve is a fake status
server on loopback."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent

import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402

#: a front's status, with the parts that name people beside the counts
STATUS = {"in_flight": 1, "in_flight_by": {"requests": 1, "pending_replies": 0, "proofs": 0},
          "gpu_queue": {"shown": True, "hidden": 3, "entries": [{"agent": "codex", "client_tag": "0123abcd"}],
                        "totals": {"running": 1, "waiting": 3, "total": 4}, "age_ms": 120},
          "people_acted": {"count": 2, "within_s": 180},
          "workspace": {"label": "ann-label"}, "ops": [{"actor": "human:guest-ann", "op": "sassrun"}]}


class FakeStatus:
    """/api/status on a loopback port, answering ``code`` and ``bodies`` in turn (the last one again once they run
    out); ``signed`` notes whether each read was signed."""

    def __init__(self, code=200, body=None, bodies=None):
        self.code, self.signed = code, []
        self.bodies = [json.dumps(b).encode() for b in (bodies or [STATUS if body is None else body])]
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake.signed.append(bool(self.headers.get("X-KScope-Actor-Sig")) and self.path == "/api/status")
                body = fake.bodies.pop(0) if len(fake.bodies) > 1 else fake.bodies[0]
                self.send_response(fake.code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def install(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=True)
    made = []

    def serve(**kw):
        s = FakeStatus(**kw)
        monkeypatch.setattr(kernelgod, "ports_for", lambda cfg: {"serve": s.port})
        made.append(s)
        return s
    yield serve
    for s in made:
        s.close()


@pytest.mark.linux
def test_quiet_prints_one_line_of_counts_and_nothing_that_names_a_person(install, capsys):
    s = install()
    assert kernelgod.main(["quiet"]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and s.signed == [True]
    assert json.loads(out) == {"in_flight": 1, "gpu_queue": 4, "people_acted": 2, "people_acted_within_s": 180}
    assert "ann" not in out and "codex" not in out and "0123abcd" not in out


@pytest.mark.linux
def test_quiet_reads_again_until_the_gpu_queue_it_counts_is_fresh(install, monkeypatch, capsys):
    """The serve refreshes its copy of the queue when it is read, so the first read after a minute holds the copy of
    the last visit: quiet reads again, and counts the queue only from a fresh copy."""
    monkeypatch.setattr(kernelgod, "QUIET_GAP_S", 0.0)
    stale = {**STATUS, "gpu_queue": {**STATUS["gpu_queue"], "age_ms": 61000, "totals": {"total": 0}}}
    s = install(bodies=[stale, STATUS])
    assert kernelgod.main(["quiet"]) == 0
    assert json.loads(capsys.readouterr().out)["gpu_queue"] == 4 and len(s.signed) == 2
    # a copy that never turns fresh, or a read still pending, is an unknown queue, which the window reads as busy
    s = install(bodies=[stale])
    assert kernelgod.main(["quiet"]) == 0
    assert json.loads(capsys.readouterr().out)["gpu_queue"] is None and len(s.signed) == kernelgod.QUIET_READS


@pytest.mark.linux
@pytest.mark.parametrize("code, body", [(503, {"ok": False}), (200, ["not", "a", "status"])])
def test_quiet_exits_1_and_prints_nothing_on_stdout_when_the_status_is_not_one(install, capsys, code, body):
    install(code=code, body=body)
    assert kernelgod.main(["quiet"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "cudaexplorer: the serve's status answered HTTP" in err


def test_quiet_exits_1_when_nothing_answers(install, monkeypatch, capsys):
    s = install()
    port = s.port
    s.close()
    monkeypatch.setattr(kernelgod, "ports_for", lambda cfg: {"serve": port})
    assert kernelgod.main(["quiet"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and "the serve's status could not be read" in err


@pytest.mark.parametrize("status, counts", [
    ({}, {"in_flight": None, "gpu_queue": None, "people_acted": None, "people_acted_within_s": None}),
    # not whole numbers, or negative: unknown, which the window reads as busy
    ({"in_flight": True, "gpu_queue": {"totals": {"total": -1}}, "people_acted": {"count": 1.0, "within_s": "180"}},
     {"in_flight": None, "gpu_queue": None, "people_acted": None, "people_acted_within_s": None}),
    # a queue the serve has not read yet, one read too long ago, or one it does not show
    ({"in_flight": 0, "gpu_queue": {"shown": True, "pending": True}}, {"in_flight": 0, "gpu_queue": None,
                                                                      "people_acted": None,
                                                                      "people_acted_within_s": None}),
    ({"in_flight": 0, "gpu_queue": {"totals": {"total": 0}, "age_ms": 5001}},
     {"in_flight": 0, "gpu_queue": None, "people_acted": None, "people_acted_within_s": None}),
    ({"in_flight": 0, "gpu_queue": {"totals": {"total": 0}}},
     {"in_flight": 0, "gpu_queue": None, "people_acted": None, "people_acted_within_s": None}),
    ({"in_flight": 0, "gpu_queue": {"totals": {"total": 2}, "age_ms": 5000}},
     {"in_flight": 0, "gpu_queue": 2, "people_acted": None, "people_acted_within_s": None}),
    ({"in_flight": 0, "gpu_queue": {"visibility": "off", "shown": False}, "people_acted": []},
     {"in_flight": 0, "gpu_queue": None, "people_acted": None, "people_acted_within_s": None}),
])
def test_what_quiet_makes_of_a_status(status, counts):
    assert kernelgod.quiet_counts(status) == counts
