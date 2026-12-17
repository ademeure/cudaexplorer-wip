"""scripts/tutorial_tour_serves.sh judges only the serves.pids lines its own pid namespace wrote.

A PID names a process only in the namespace that recorded it, so a line another namespace wrote (a
container sharing the serve dir) must neither be signalled nor read as gone: `start` would otherwise
delete that live serve's data dir, and `stop` would drop its record.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# A pid namespace is a Linux idea, and the script reads it from /proc.
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="pid namespaces are Linux only")

SCRIPT = Path(__file__).resolve().parents[2] / "studio" / "kernelscope" / "scripts" / "tutorial_tour_serves.sh"
FOREIGN = "pid:[4026599999]"


def _run(*args, cwd):
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=cwd, capture_output=True, text=True, timeout=60)


def _gone_pid() -> int:
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_start_refuses_a_serve_recorded_in_another_pid_namespace(tmp_path):
    d = tmp_path / "serves"
    (d / "sm_90a" / "data").mkdir(parents=True)
    (d / "serves.pids").write_text(f"{_gone_pid()} 8421 sm_90a 12345 {FOREIGN}\n")
    r = _run("start", "--dir", str(d), "sm_90a:8421", cwd=tmp_path)
    assert r.returncode == 1 and "pid namespace" in r.stderr, r.stderr
    assert (d / "sm_90a" / "data").is_dir() and (d / "serves.pids").exists()


def test_stop_keeps_another_namespaces_line_and_drops_its_own_gone_ones(tmp_path):
    d = tmp_path / "serves"
    d.mkdir()
    own = os.readlink("/proc/self/ns/pid")
    foreign = f"{_gone_pid()} 8421 sm_90a 12345 {FOREIGN}"
    (d / "serves.pids").write_text(f"{foreign}\n{_gone_pid()} 8422 sm_100a 12345 {own}\n"
                                   f"{_gone_pid()} 8423 sm_103a 12345\n")
    r = _run("stop", "--dir", str(d), cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert "kept    sm_90a" in r.stdout and "gone    sm_100a" in r.stdout and "gone    sm_103a" in r.stdout, r.stdout
    assert (d / "serves.pids").read_text() == foreign + "\n"
    assert not list(d.glob(".tour-*"))



def test_a_line_with_no_start_time_keeps_its_namespace_in_the_fifth_field(tmp_path):
    """A serve whose start time could not be read was written as "PID PORT NAME  PIDNS", and read
    shifted the namespace into the start-time field. It is written "-" now, which the reader takes as no
    start time (never ours) with the namespace still fifth."""
    d = tmp_path / "serves"
    d.mkdir()
    (d / "serves.pids").write_text(f"{_gone_pid()} 8421 sm_90a - {FOREIGN}\n")
    r = _run("stop", "--dir", str(d), cwd=tmp_path)
    assert r.returncode == 0 and "kept    sm_90a" in r.stdout, r.stdout + r.stderr


def test_the_writer_puts_a_dash_where_it_could_not_read_a_start_time(tmp_path):
    """This exercises the writer itself. Under an empty /proc (bwrap) no start time can be read, so
    the line must still hold five fields, "-" in the fourth; the fake python never comes up."""
    import shutil
    import socket
    if not shutil.which("bwrap"):
        raise AssertionError("this test needs bwrap to hide /proc")
    d = tmp_path / "serves"
    (d / "sm_90a").mkdir(parents=True)
    (d / "sm_90a" / "tutorial_bake.json").write_text("{}")          # --reuse skips the bake
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    r = subprocess.run(["bwrap", "--dev-bind", "/", "/", "--tmpfs", "/proc", "bash", str(SCRIPT), "start",
                        "--dir", str(d), "--reuse", "--no-updated", f"sm_90a:{port}"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=120,
                       env={**os.environ, "TOUR_PYTHON": str(fake)})
    assert r.returncode != 0, r.stdout                                 # the serve never came up
    fields = (d / "serves.pids").read_text().split()
    assert len(fields) == 5 and fields[3] == "-", fields
