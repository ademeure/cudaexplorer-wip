"""rsi_core.testrun: one scratch directory per test run, reclaimed with it.

Every check runs the module in a child process with TMPDIR pointed at a
fresh directory and no inherited run, so it makes its own as a top-level
run does.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from rsi_core import pidreclaim, testrun

CORE = Path(__file__).resolve().parents[2] / "core"
#: reclaim judges only from the initial pid namespace
host_only = pytest.mark.skipif(
    not pidreclaim.sees_all_processes(),
    reason="this test runs in a pid namespace of its own, where reclaim is a no-op by design")


def _child(tmp: Path, code: str, **kw) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != testrun.ENV}
    env.update(TMPDIR=str(tmp), PYTHONPATH=str(CORE))
    return subprocess.run([sys.executable, "-c", "from rsi_core import testrun\n" + code],
                          env=env, capture_output=True, text=True, timeout=60, **kw)


def _runs(tmp: Path) -> list:
    return sorted(p.name for parent in tmp.glob("rsi-test-runs-*") for p in parent.iterdir())


def test_a_run_dir_goes_when_its_creator_exits(tmp_path):
    r = _child(tmp_path, "import os\n"
                         "d = testrun.run_dir(); assert os.environ[testrun.ENV] == d\n"
                         "assert testrun.run_dir() == d\n"
                         "a = testrun.subdir('a'); b = testrun.subdir('b', per_process=True)\n"
                         "t = testrun.mkdtemp('golden-verdicts-')\n"
                         "assert os.path.dirname(a) == os.path.dirname(b) == os.path.dirname(t) == d\n"
                         "assert os.path.basename(b) == f'b-{os.getpid()}'\n"
                         "open(os.path.join(a, 'f'), 'w').write('x')\n"
                         "print(d)\n")
    assert r.returncode == 0, r.stderr
    made = Path(r.stdout.strip())
    assert made.parent.parent == tmp_path and made.parent.name.startswith("rsi-test-runs-")
    assert not made.exists() and _runs(tmp_path) == []


def test_a_child_joins_the_run_and_never_removes_it(tmp_path):
    """A subprocess (an xdist worker, a nested pytest) inherits ENV: it uses
    the creator's directory and leaves it in place when it exits."""
    r = _child(tmp_path, "import os, subprocess, sys\n"
                         "d = testrun.run_dir()\n"
                         "c = subprocess.run([sys.executable, '-c', 'from rsi_core import testrun; "
                         "print(testrun.subdir(\"w\", per_process=True))'], capture_output=True, text=True)\n"
                         "w = c.stdout.strip(); assert os.path.dirname(w) == d, (w, d, c.stderr)\n"
                         "assert os.path.isdir(d) and os.path.isdir(w)\n")
    assert r.returncode == 0, r.stderr
    assert _runs(tmp_path) == []


def test_a_forked_child_does_not_remove_its_parents_run(tmp_path):
    """A fork inherits the exit handler; only the creator acts on it."""
    if not hasattr(os, "fork"):
        pytest.skip("no fork")
    r = _child(tmp_path, "import os, sys\n"
                         "d = testrun.run_dir()\n"
                         "pid = os.fork()\n"
                         "if pid == 0:\n"
                         "    sys.exit(0)\n"
                         "os.waitpid(pid, 0)\n"
                         "assert os.path.isdir(d), 'the forked child removed it'\n")
    assert r.returncode == 0, r.stderr
    assert _runs(tmp_path) == []


@host_only
def test_a_killed_runs_dir_is_reclaimed_by_the_next_run(tmp_path):
    """SIGKILL runs no exit handler: the directory stays until the next run
    that makes one sees its creator is gone. A live creator's directory and
    a name this module did not write stay."""
    r = _child(tmp_path, "import os, signal\n"
                         "print(testrun.run_dir(), flush=True)\n"
                         "os.kill(os.getpid(), signal.SIGKILL)\n")
    assert r.returncode == -signal.SIGKILL
    dead = Path(r.stdout.strip())
    assert dead.is_dir()
    parent = dead.parent
    foreign = parent / "not-a-run"
    foreign.mkdir()
    live = subprocess.Popen([sys.executable, "-c",
                             "from rsi_core import testrun; import sys; print(testrun.run_dir(), flush=True); "
                             "sys.stdin.read()"],
                            env={**{k: v for k, v in os.environ.items() if k != testrun.ENV},
                                 "TMPDIR": str(tmp_path), "PYTHONPATH": str(CORE)},
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        alive = Path(live.stdout.readline().strip())
        # making the live run's directory already reclaimed the dead one
        assert not dead.exists()
        r = _child(tmp_path, "print(testrun.run_dir())\n")
        assert r.returncode == 0, r.stderr
        assert alive.is_dir() and foreign.is_dir()
    finally:
        live.communicate("", timeout=30)
    assert not alive.exists()
    assert _runs(tmp_path) == ["not-a-run"]


@host_only
@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc")
def test_a_reused_pid_is_not_the_creator(tmp_path):
    """The name carries the creator's start time: a directory whose pid now
    belongs to another process (here: this one) is reclaimed."""
    parent = tmp_path / "p"
    parent.mkdir()
    stale = parent / f"{os.getpid()}-1-abcdefgh"
    stale.mkdir()
    mine = parent / f"{os.getpid()}-{testrun._start(os.getpid())}-abcdefgh"
    mine.mkdir()
    assert testrun.reclaim(str(parent)) == [str(stale)]
    assert mine.is_dir()


def test_an_explicit_run_dir_is_used_and_kept(tmp_path):
    keep = tmp_path / "mine"
    env = {k: v for k, v in os.environ.items() if k != testrun.ENV}
    env.update(TMPDIR=str(tmp_path), PYTHONPATH=str(CORE), **{testrun.ENV: str(keep)})
    r = subprocess.run([sys.executable, "-c", "from rsi_core import testrun; print(testrun.subdir('x'))"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(keep / "x") and (keep / "x").is_dir()


@host_only
def test_reclaim_refuses_a_symlinked_parent(tmp_path):
    """A parent named through a symlink is not this module's directory:
    nothing under its target is removed."""
    target = tmp_path / "elsewhere"
    target.mkdir()
    victim = target / "2147483647-1-abcdefgh"
    victim.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    assert testrun.reclaim(str(link)) == []
    assert victim.is_dir()
    assert testrun.reclaim(str(target)) == [str(victim)]


def test_a_running_multiprocessing_child_keeps_the_run_until_joined(tmp_path):
    """multiprocessing imported before the run dir: its exit join of a
    non-daemon child runs after the removal handler (LIFO), so the handler
    joins first; the child still reads its input."""
    if not hasattr(os, "fork"):
        pytest.skip("no fork")
    r = _child(tmp_path, "import multiprocessing as mp, multiprocessing.util, os, time\n"
                         "from pathlib import Path\n"
                         "d = Path(testrun.run_dir()); (d / 'input').write_text('x')\n"
                         "def work():\n"
                         "    time.sleep(0.5)\n"
                         "    print('input exists:', (d / 'input').exists(), flush=True)\n"
                         "mp.get_context('fork').Process(target=work).start()\n")
    assert r.returncode == 0, r.stderr
    assert "input exists: True" in r.stdout, r.stdout + r.stderr
    assert _runs(tmp_path) == []


def test_a_vanished_run_dir_is_made_again(tmp_path):
    """A reclaimer elsewhere took the live run's directory. The next
    subdir or mkdtemp makes it again instead of failing with Errno 2."""
    r = _child(tmp_path, "import shutil\nd = testrun.run_dir()\nshutil.rmtree(d)\n"
                         "print(testrun.subdir('x'))\nshutil.rmtree(d)\nprint(testrun.mkdtemp('y-'))\n")
    assert r.returncode == 0, r.stderr
    x, y = r.stdout.split()
    assert Path(x).name == "x" and Path(y).name.startswith("y-")
    assert Path(x).parent == Path(y).parent
