"""A release's drain of a self-hosted serve (kernelgod.py:drain_serve): before `cudaexplorer update`'s
switch and reload, a start over a running studio and the bundle installer's stop restart the serve, they write its drain
file (KernelScope's serve/drain.py) and wait for its status to say nothing a restart would cut runs, for
DRAIN_MAX_S at most, and the restart goes ahead either way. A stop typed by hand never drains.

The serve is a fake status server on loopback, which answers what each test scripts and notes whether the
drain file stood when it was asked."""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent

import installer                                      # noqa: E402
import kernelgod                                      # noqa: E402
from module_clock import Clock                        # noqa: E402

TARGET = "0" * 40
HELD = {"draining": True, "in_flight": 1, "in_flight_by": {"requests": 1, "pending_replies": 0, "proofs": 0}}
EMPTY = {"draining": True, "in_flight": 0, "in_flight_by": {"requests": 0, "pending_replies": 0, "proofs": 0}}


class FakeServe:
    """A serve's /api/status on a loopback port: ``replies`` in turn, the last one again once they run out.
    ``seen`` holds, for each read, whether the drain file stood and whether the read was signed."""

    def __init__(self, drain_file: Path, replies: list, on_read=None):
        self.drain_file, self.replies, self.on_read, self.seen = drain_file, list(replies), on_read, []
        serve = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                serve.seen.append((serve.drain_file.exists(), bool(self.headers.get("X-KScope-Actor-Sig"))))
                if serve.on_read is not None:
                    serve.on_read(len(serve.seen))
                body = json.dumps(serve.replies.pop(0) if len(serve.replies) > 1 else serve.replies[0]).encode()
                self.send_response(200)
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
def kg(tmp_path, monkeypatch):
    """An install with a running supervisor (its record), the serve's workdir, and quick drain reads."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("KSCOPE_DRAIN_FILE", raising=False)
    monkeypatch.setenv("KG_HOME", str(tmp_path / "kg"))
    installer.mint_secrets(tmp_path / ".config/cudaexplorer", cpu_only=True)
    store = tmp_path / "kg/data/kscope"
    (store / "work").mkdir(parents=True)
    (store / kernelgod.SEEDED).write_text("{}")         # seeded, so an update reloads
    record = {"pid": 4321, "start": "1", "reload": 1, "reloads": 0, "modules": []}
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: record)
    monkeypatch.setattr(kernelgod, "is_our_supervisor", lambda pid, start: True)
    monkeypatch.setattr(kernelgod, "DRAIN_POLL_S", 0.01)
    monkeypatch.setattr(kernelgod, "DRAIN_CONFIRM_S", 0.05)
    return SimpleNamespace(home=tmp_path / "kg", record=record, drain_file=store / "work/.serve-drain")


@pytest.fixture
def serve(kg, monkeypatch):
    made = []

    def make(replies, on_read=None):
        s = FakeServe(kg.drain_file, replies, on_read)
        monkeypatch.setattr(kernelgod, "ports_for", lambda cfg: {"serve": s.port})
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


def _reload_update(kg, monkeypatch):
    """An update's drain and its reload (kernelgod._update drains around its switch and restart_supervised),
    with a SIGHUP that notes whether the drain file stood and its writer, and a supervisor that reloads at
    once. Returns the notes and restart_supervised's (how, why)."""
    hups = []

    def kill(pid, sig):
        text = kg.drain_file.read_text() if kg.drain_file.exists() else None
        hups.append((pid, sig, text))
        kg.record["reloads"] += 1
    monkeypatch.setattr(kernelgod.os, "kill", kill)
    monkeypatch.setattr(kernelgod, "wait_ready", lambda limit_s, gone=None: None)
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: TARGET)
    with kernelgod.drain_serve():
        return hups, kernelgod.restart_supervised([], kg.home / "current", TARGET, 1, True)


@pytest.mark.linux
def test_an_update_waits_for_a_busy_serve_before_its_reload_and_the_file_is_gone_after(kg, serve, monkeypatch, capsys):
    s = serve([HELD, HELD, EMPTY, EMPTY])
    hups, (how, why) = _reload_update(kg, monkeypatch)
    assert why is None and "reload" in how
    # the file stood at every read, each read was signed, and the reload came only after two empty reads
    assert s.seen == [(True, True)] * 4
    [(pid, sig, text)] = hups
    assert pid == 4321 and sig == kernelgod.signal.SIGHUP
    assert text.split()[1] == str(os.getpid())          # <epoch seconds> <pid>, the writer the serve checks
    assert not kg.drain_file.exists()
    assert "drained the serve in" in capsys.readouterr().out


@pytest.mark.linux
def test_a_drain_that_runs_out_of_time_still_reloads_and_removes_its_file(kg, serve, monkeypatch, capsys):
    monkeypatch.setattr(kernelgod, "DRAIN_MAX_S", 0.3)
    s = serve([HELD])
    hups, (how, why) = _reload_update(kg, monkeypatch)
    assert why is None and len(s.seen) >= 2
    # the file stands through the reload, so nothing new starts only to be cut, and goes after it
    assert len(hups) == 1 and hups[0][2] is not None
    assert not kg.drain_file.exists()
    out = capsys.readouterr().out
    assert "gave up draining the serve" in out and "killed_by_restart" in out


@pytest.mark.linux
def test_another_drain_file_that_replaced_this_one_is_never_removed(kg, serve, monkeypatch):
    monkeypatch.setattr(kernelgod, "DRAIN_MAX_S", 0.3)
    other = kg.drain_file.parent / "other"

    def replace(n):                    # another release's drain, written over this one's during the wait
        if n == 1:
            other.write_text("1 1\n")
            os.replace(other, kg.drain_file)
    serve([HELD], on_read=replace)
    hups, (how, why) = _reload_update(kg, monkeypatch)
    assert why is None and len(hups) == 1
    assert kg.drain_file.read_text() == "1 1\n"
    # nothing left aside, beside the drains' lock
    assert sorted(p.name for p in kg.drain_file.parent.iterdir()) == [".serve-drain", ".serve-drain.lock"]


def test_a_supervisor_that_exited_during_the_drain_is_started_afresh_never_signalled(kg, serve, monkeypatch):
    serve([EMPTY])
    monkeypatch.setattr(kernelgod, "is_our_supervisor", lambda pid, start: False)
    monkeypatch.setattr(kernelgod.os, "kill", lambda *a: pytest.fail("signalled a pid read before the drain"))
    starts = []
    monkeypatch.setattr(kernelgod.subprocess, "run",
                        lambda argv, **kw: starts.append(argv[-2:]) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(kernelgod, "wait_ready", lambda limit_s, gone=None: None)
    monkeypatch.setattr(kernelgod, "_status_commit", lambda url, headers=None: TARGET)
    with kernelgod.drain_serve():
        how, why = kernelgod.restart_supervised([], kg.home / "current", TARGET, 1, True)
    assert why is None and "exited before its reload" in how and starts == [["start", "--no-systemd"]]


def _in_thread(fn):
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:          # noqa: BLE001 - the test reads it
            out["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out


@pytest.mark.linux
def test_a_drain_that_waits_for_another_keeps_its_protection_when_that_one_is_interrupted(kg, serve):
    # B borrows A's drain file, so A, interrupted, must not remove it while B still restarts on it
    serve([EMPTY])
    a_in, a_stop, b_tried, b_saw = threading.Event(), threading.Event(), threading.Event(), []

    def a():
        with kernelgod.drain_serve():
            a_in.set()
            a_stop.wait(30)
            raise RuntimeError("interrupted")

    def b():
        b_tried.set()
        with kernelgod.drain_serve():
            a_thread.join(30)                       # B's restart comes only after A has gone
            b_saw.append(kg.drain_file.exists())
    a_thread, a_out = _in_thread(a)
    assert a_in.wait(30)
    b_thread, _ = _in_thread(b)
    assert b_tried.wait(30)
    time.sleep(0.3)                                 # B waits for A's lock
    a_stop.set()
    b_thread.join(30)
    assert isinstance(a_out.get("error"), RuntimeError)
    assert b_saw == [True] and not kg.drain_file.exists()


@pytest.mark.linux
def test_a_drain_that_replaces_a_dead_ones_file_never_takes_another_drains_file(kg, serve, monkeypatch):
    # a file judged stale, then another drain's fresh one published before the replace, which the replacing
    # drain must not remove at its end while the other still relies on it
    serve([EMPTY])
    kg.drain_file.write_text("1 999999999\n")       # left by a drain whose writer died
    import rsi_core.io
    real_open, other, other_saw = rsi_core.io.atomic_open, [], []

    def b():                                        # the other drain, whose restart comes a little later
        with kernelgod.drain_serve():
            time.sleep(1.0)
            other_saw.append(kg.drain_file.exists())

    def atomic_open(path, **kw):                    # the other drain starts just as this one replaces the file
        if kw.get("overwrite", True) and not other and str(path) == str(kg.drain_file):
            other.append(_in_thread(b))
            time.sleep(0.3)
        return real_open(path, **kw)
    monkeypatch.setattr(rsi_core.io, "atomic_open", atomic_open)
    with kernelgod.drain_serve():
        time.sleep(0.5)
    other[0][0].join(30)
    assert other_saw == [True] and not kg.drain_file.exists()


def test_an_updates_restart_path_waits_once_and_the_old_serve_never_waits_after_the_switch(kg, serve, monkeypatch):
    # the new release's `cudaexplorer start` must not drain again (that made 90 s in all)
    s = serve([HELD])
    clock = [0.0]

    def sleep(dt):
        clock[0] += dt
    monkeypatch.setattr(kernelgod, "time", Clock(monotonic=lambda: clock[0], sleep=sleep))
    stops, switched_at = [], []

    def start_child(argv, env=None, **kw):          # the new release's `cudaexplorer start`, run here
        monkeypatch.setenv(kernelgod.DRAIN_HELD_ENV, env.get(kernelgod.DRAIN_HELD_ENV, ""))
        monkeypatch.setattr(kernelgod.os, "getppid", lambda: os.getpid())
        return SimpleNamespace(returncode=kernelgod.cmd_start(SimpleNamespace(no_systemd=True)))
    monkeypatch.setattr(kernelgod.subprocess, "run", start_child)
    monkeypatch.setattr(kernelgod, "systemd_user", lambda: False)
    monkeypatch.setattr(kernelgod, "running_pid", lambda: 4321)
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda a: stops.append((clock[0], len(s.seen))) or 0)

    def ports_taken(*a):
        raise SystemExit(kernelgod.EX_CONFIG)
    monkeypatch.setattr(kernelgod, "check_ports", ports_taken)
    with kernelgod.drain_serve():
        switched_at.append((clock[0], len(s.seen)))      # where the update switches `current`
        kernelgod.restart_supervised([], kg.home / "current", TARGET, 1, True, full=True)
    [(t_switch, reads)] = switched_at
    assert kernelgod.DRAIN_MAX_S <= t_switch <= kernelgod.DRAIN_MAX_S + 2
    assert stops == [(t_switch, reads)]              # stopped at once: no second wait, no read after the switch
    assert not kg.drain_file.exists()


def test_a_serve_that_answers_late_is_waited_on_and_one_nobody_listens_for_is_not(kg, monkeypatch, capsys):
    import socket
    monkeypatch.setattr(kernelgod, "DRAIN_READ_S", 0.2)
    monkeypatch.setattr(kernelgod, "DRAIN_MAX_S", 1.5)
    # nothing listens: two refused connections end the wait at once
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    port = closed.getsockname()[1]
    closed.close()
    monkeypatch.setattr(kernelgod, "ports_for", lambda cfg: {"serve": port})
    t0 = time.monotonic()
    with kernelgod.drain_serve():
        pass
    assert time.monotonic() - t0 < 1 and "nothing listens on the serve's port" in capsys.readouterr().out
    # a busy serve that answers late, and one that answers no HTTP, hold the drain to its bound
    for reply in (None, b"garbage\r\n\r\n"):
        late = socket.socket()
        late.bind(("127.0.0.1", 0))
        late.listen(16)

        def answer(late=late, reply=reply):
            while True:
                try:
                    c, _ = late.accept()
                except OSError:
                    return
                c.recv(4096)
                if reply is None:
                    time.sleep(0.5)                 # past the read's limit
                else:
                    c.sendall(reply)
                c.close()
        threading.Thread(target=answer, daemon=True).start()
        try:
            monkeypatch.setattr(kernelgod, "ports_for", lambda cfg, late=late: {"serve": late.getsockname()[1]})
            t0 = time.monotonic()
            with kernelgod.drain_serve():
                pass
            assert time.monotonic() - t0 >= 1.5 and not kg.drain_file.exists()
            assert "gave up draining the serve" in capsys.readouterr().out
        finally:
            late.close()


@pytest.mark.linux
def test_a_start_over_a_running_studio_drains_before_it_stops_it(kg, serve, monkeypatch):
    s = serve([EMPTY])
    stops = []
    monkeypatch.setattr(kernelgod, "running_pid", lambda: 4321)
    monkeypatch.setattr(kernelgod, "cmd_stop", lambda a: stops.append(kg.drain_file.exists()) or 0)

    def ports_taken(*a):
        raise SystemExit(kernelgod.EX_CONFIG)
    monkeypatch.setattr(kernelgod, "check_ports", ports_taken)
    assert kernelgod.cmd_start(SimpleNamespace(no_systemd=True)) == kernelgod.EX_CONFIG
    assert stops == [True] and len(s.seen) == 2 and not kg.drain_file.exists()


@pytest.mark.linux
def test_a_stop_by_hand_never_drains_and_the_installers_stop_does(kg, serve, monkeypatch):
    s = serve([EMPTY])
    stops = []
    monkeypatch.setattr(kernelgod, "stop_supervisor", lambda: stops.append(kg.drain_file.exists()) or 0)
    assert kernelgod.main(["stop"]) == 0
    assert stops == [False] and s.seen == []
    assert kernelgod.main(["stop", "--drain"]) == 0
    assert stops == [False, True] and len(s.seen) == 2 and not kg.drain_file.exists()


def test_no_supervisor_means_no_drain(kg, serve, monkeypatch):
    s = serve([HELD])
    monkeypatch.setattr(kernelgod, "supervisor_record", lambda: None)
    with kernelgod.drain_serve():
        assert not kg.drain_file.exists()
    assert s.seen == []


@pytest.mark.linux
def test_a_serve_that_does_not_see_the_file_is_not_waited_on(kg, serve, monkeypatch, capsys):
    s = serve([dict(EMPTY, draining=False)])
    with kernelgod.drain_serve():
        assert kg.drain_file.exists()
    assert len(s.seen) == 1 and not kg.drain_file.exists()
    assert "does not see the drain file" in capsys.readouterr().out


@pytest.mark.parametrize("status, reading", [
    (None, ("down", 0)),
    ({"busy": False}, ("old", 0)),
    (dict(EMPTY, draining=False), ("unseen", 0)),
    (EMPTY, ("empty", 0)),
    (HELD, ("held", 0)),
    # a phased build's background proof holds no request, so the restart goes ahead and ends it
    ({"draining": True, "in_flight": 2, "in_flight_by": {"requests": 0, "pending_replies": 0, "proofs": 2}},
     ("empty", 2)),
    # counts that do not add up, or are not whole numbers, never allow a restart
    ({"draining": True, "in_flight": 2, "in_flight_by": {"requests": 1, "pending_replies": 0, "proofs": 2}},
     ("bad", 0)),
    ({"draining": True, "in_flight": -1}, ("bad", 0)),
    # the op lock counts only for a serve that does not split its count
    ({"draining": True, "in_flight": 0, "busy": True}, ("held", 0)),
    (dict(EMPTY, busy=True), ("empty", 0)),
])
def test_the_status_reading_a_drain_waits_on(status, reading):
    from lineinfo_split.serve import drain
    assert drain.release_reading(status) == reading
