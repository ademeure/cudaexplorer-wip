"""Controls for testing/reap_leftovers.py: it kills what it should, and only that."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types

import psutil
import pytest

import reap_leftovers
from wait import wait_until


@pytest.fixture(autouse=True)
def _no_run_roots(monkeypatch):
    """A controller sweep here reaches only what its test started under tmp_path. It must not reach the
    nvdisasm daemons of the run executing these tests (RSI_TEST_RUN_DIR), nor the engines that name the
    run's SYNTH_TMP: a test here makes itself the owner session (RSI_REAP_SESSION), so with the run's
    SYNTH_TMP its sweep killed engines that other tests of the same leg had started and still used, and would kill a leg's live oracle daemons. A test that needs a SYNTH_TMP
    sets its own."""
    monkeypatch.delenv(reap_leftovers.RUN_DIR_ENV, raising=False)
    monkeypatch.delenv("SYNTH_TMP", raising=False)


def _orphan(exe, argv0, *args, env=None):
    """Start `exe` detached (its parent exits at once) with argv[0] `argv0`."""
    r = subprocess.run([sys.executable, "-c",
                        "import subprocess,sys; p=subprocess.Popen(sys.argv[2:], executable=sys.argv[1],"
                        " start_new_session=True, stdin=subprocess.DEVNULL,"
                        " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print(p.pid)",
                        exe, argv0, *args], capture_output=True, text=True, check=True, env=env)
    return int(r.stdout)


def _gone(pid, timeout=10):
    def _dead():
        try:
            return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return True

    try:
        return wait_until(_dead, timeout_s=timeout, poll_s=0.01)
    except TimeoutError:
        return False


def _config(tmp_path, worker=False):
    base = types.SimpleNamespace(getbasetemp=lambda: tmp_path, _basetemp=tmp_path)
    cfg = types.SimpleNamespace(_tmp_path_factory=base)
    if worker:
        cfg.workerinput = {"workerid": "gw0"}
    return cfg


def test_a_descendant_is_killed(tmp_path):
    child = subprocess.Popen(["sleep", "60"])
    try:
        names = reap_leftovers.reap(_config(tmp_path, worker=True))
        assert "sleep" in names and child.wait(timeout=10) is not None
    finally:
        child.kill()


@pytest.mark.skipif(sys.platform == "darwin", reason="macOS does not show another process's environment")
def test_an_xdist_worker_leaves_the_runs_shared_pool_workers_alone(tmp_path):
    """A resident workflow worker that one xdist worker spawned is
    shared by the run's other workers (one pool dir per cgroup scope). The
    spawner's sweep at its own end killed it while another worker's plan
    ran on it (EOF, "closed the connection without a report"). In a worker,
    pool members are left to their own idle exit; the controller, or a run
    without xdist, still kills its own."""
    env = dict(os.environ, **{reap_leftovers.POOL_MEMBER_ENV: "1"})
    pool = subprocess.Popen(["sleep", "60"], env=env)
    plain = subprocess.Popen(["sleep", "60"])
    try:
        reap_leftovers.reap(_config(tmp_path, worker=True))
        assert plain.wait(timeout=10) is not None
        assert pool.poll() is None, "a shared pool worker was killed by one xdist worker"
        reap_leftovers.reap(_config(tmp_path))             # CONTROL: the controller's sweep
        assert pool.wait(timeout=10) is not None
    finally:
        pool.kill()
        plain.kill()


def _engine(bindir, name="sass"):
    """A real ELF named like an engine that sleeps whatever its argv[0] (a
    multi-call coreutils `sleep` exits when renamed); the cpu tier has a host
    C compiler for nvcc."""
    exe = os.path.join(bindir, name)
    src = os.path.join(bindir, name + ".c")
    with open(src, "w") as f:
        f.write("#include <unistd.h>\nint main(void){sleep(60);return 0;}\n")
    subprocess.run(["cc", "-o", exe, src], check=True)
    return exe


def test_an_orphaned_engine_naming_the_run_is_killed_and_others_are_not(tmp_path, monkeypatch):
    monkeypatch.setenv(reap_leftovers.SESSION_ENV, f"{os.getpid()}:")  # the outermost session
    bindir = tempfile.mkdtemp(prefix="reap-bin-")   # outside the run's roots
    sass = _engine(bindir)                          # an engine by executable name
    ours = _orphan(sass, str(tmp_path / "sass"), "60")  # its command line names the run
    other = _orphan(sass, "sass", "61")                 # names no root of this run
    # a sibling dir whose name starts with the root's is another run's
    neighbour = _orphan(sass, str(tmp_path) + "-neighbour/sass", "62")
    try:
        # a worker never touches orphans: the run's other workers may use them
        reap_leftovers.reap(_config(tmp_path, worker=True))
        assert psutil.pid_exists(ours) and not _gone(ours, timeout=0.5)
        names = reap_leftovers.reap(_config(tmp_path))
        assert "sass" in names and _gone(ours)
        assert not _gone(other, timeout=0.5), "an unrelated engine process was killed"
        assert not _gone(neighbour, timeout=0.5), "a process under a sibling dir was killed"
    finally:
        for pid in (ours, other, neighbour):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        shutil.rmtree(bindir, ignore_errors=True)


def test_a_root_matches_as_a_whole_path():
    roots = ["/tmp/run-a"]
    for cmd in ("sass oracle --listen /tmp/run-a/oracle.sock", "sass --dir=/tmp/run-a", "sass /tmp/run-a"):
        assert reap_leftovers._names_a_root(cmd, roots), cmd
    for cmd in ("sass /tmp/run-ab/x", "sass /tmp/run-a-neighbour/x", "sass /tmp/run-a.bak"):
        assert not reap_leftovers._names_a_root(cmd, roots), cmd


def test_a_live_process_s_engine_child_is_not_swept(tmp_path, monkeypatch):
    """A worker's `seed-gen probe --in $SYNTH_TMP/...` names the run's root
    but is no orphan: the sweep must leave it to its parent (the rc=-9 in
    test_sm_legality). Its detached twin is swept in the same call."""
    monkeypatch.setenv(reap_leftovers.SESSION_ENV, f"{os.getpid()}:")
    bindir = tempfile.mkdtemp(prefix="reap-bin-")
    seed = _engine(bindir, "seed-gen")
    # a live non-engine owner (a stand-in for another session's xdist worker,
    # so not our descendant) waiting on its probe
    owner = _orphan(sys.executable, sys.executable, "-c",
                    "import subprocess,sys; subprocess.run(sys.argv[1:])",
                    seed, "probe", "--in", str(tmp_path / "oracle_1.bin"))
    detached = _orphan(seed, seed, "probe", "--in", str(tmp_path / "oracle_2.bin"))
    child = None
    try:
        (child,) = wait_until(lambda: psutil.Process(owner).children(), timeout_s=10)
        names = reap_leftovers.reap(_config(tmp_path))
        assert _gone(detached), "the detached engine was not swept"
        assert "seed-gen" in names
        assert not _gone(child.pid, timeout=0.5), "a live worker's probe was killed"
    finally:
        for pid in [owner, detached] + ([child.pid] if child else []):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        shutil.rmtree(bindir, ignore_errors=True)


def test_a_nested_session_leaves_a_borrowed_synth_tmp_alone(tmp_path, monkeypatch):
    """A pytest run in a subprocess of a test inherits the leg's SYNTH_TMP;
    only the session that owns it (RSI_REAP_SESSION) sweeps it. The nested
    session still sweeps its own temp root."""
    synth = tmp_path / "synth"
    base = tmp_path / "base"
    synth.mkdir()
    base.mkdir()
    monkeypatch.setenv("SYNTH_TMP", str(synth))
    bindir = tempfile.mkdtemp(prefix="reap-bin-")
    sass = _engine(bindir)
    shared = _orphan(sass, str(synth / "sass"), "60")   # the outer run's daemon
    own = _orphan(sass, str(base / "sass"), "61")       # the nested run's own
    try:
        monkeypatch.setenv(reap_leftovers.SESSION_ENV, f"{os.getppid()}:{synth}")  # a live owner
        assert reap_leftovers.reap(_config(base)) == ["sass"] and _gone(own)
        assert not _gone(shared, timeout=0.5), "a nested session swept the outer run's daemon"
        # an owner with another SYNTH_TMP does not own this one
        monkeypatch.setenv(reap_leftovers.SESSION_ENV, f"{os.getppid()}:{tmp_path / 'other'}")
        assert "sass" in reap_leftovers.reap(_config(base)) and _gone(shared)
    finally:
        for pid in (shared, own):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        shutil.rmtree(bindir, ignore_errors=True)


def test_an_engine_under_a_detached_engine_is_swept(tmp_path, monkeypatch):
    """The ancestor walk skips engine parents: a daemon's own engine child
    is as detached as the daemon."""
    monkeypatch.setenv(reap_leftovers.SESSION_ENV, f"{os.getpid()}:")
    bindir = tempfile.mkdtemp(prefix="reap-bin-")
    sass = _engine(bindir)
    # a detached engine (named `sass`) that forks and execs a `sass` child
    src = os.path.join(bindir, "fork.c")
    with open(src, "w") as f:
        f.write("#include <unistd.h>\nint main(int c,char**v){if(fork()==0)"
                "{execv(v[1],v+1);}sleep(60);return 0;}\n")
    launcher = os.path.join(bindir, "launch", "sass")
    os.makedirs(os.path.dirname(launcher))
    subprocess.run(["cc", "-o", launcher, src], check=True)
    top = _orphan(launcher, launcher, sass, str(tmp_path / "sass"), "60")
    try:
        (child,) = wait_until(lambda: psutil.Process(top).children(), timeout_s=10)
        reap_leftovers.reap(_config(tmp_path))
        assert _gone(child.pid) and _gone(top)
    finally:
        for pid in (top,):
            try:
                for c in psutil.Process(pid).children(recursive=True):
                    c.kill()
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        shutil.rmtree(bindir, ignore_errors=True)


def test_a_session_whose_owner_cannot_be_seen_is_borrowed(monkeypatch):
    """RSI_REAP_SESSION names the session that owns SYNTH_TMP by pid. From a pid namespace of its own (a
    sandbox that inherited the env) that pid is invisible, and "not running" read as "not borrowed" let the sandbox's
    pytest reap the host session's engine daemons."""
    class FakePsutil:
        @staticmethod
        def pid_exists(pid):
            return False
    monkeypatch.setenv("RSI_REAP_SESSION", "999999:/tmp/synth-x")
    monkeypatch.setenv("SYNTH_TMP", "/tmp/synth-x")
    monkeypatch.setattr(reap_leftovers, "_all_visible", lambda: False)
    assert reap_leftovers._synth_is_borrowed(FakePsutil) is True
    monkeypatch.setattr(reap_leftovers, "_all_visible", lambda: True)    # POSITIVE CONTROL: init namespace, owner gone
    assert reap_leftovers._synth_is_borrowed(FakePsutil) is False


def test_pool_workers_the_sweep_spares_idle_out_soon(monkeypatch):
    """Spared pool workers end by their idle exit: every unit that imports the
    sweep runs them with a seconds-long idle, not the pool's 2 h warm tier."""
    import importlib
    monkeypatch.delenv("KBOX_WORKFLOW_WARM_IDLE_S", raising=False)
    monkeypatch.delenv("KBOX_WORKFLOW_IDLE_S", raising=False)
    importlib.reload(reap_leftovers)
    assert float(os.environ["KBOX_WORKFLOW_WARM_IDLE_S"]) <= 10
    assert float(os.environ["KBOX_WORKFLOW_IDLE_S"]) <= 10


def test_the_warm_nvdisasm_daemons_a_run_started_go_with_it(tmp_path, monkeypatch):
    """The warm fork server outlived browser legs by its 600 s idle exit. The session that made the
    run dir stops the ones carrying it; a worker, a nested session and another run's stay. The sweep
    sees only this test's processes, so a matcher regression cannot kill the box's real nvdisasm."""
    ours_dir = str(tmp_path / f"{os.getpid()}-0-run")
    monkeypatch.setenv(reap_leftovers.RUN_DIR_ENV, ours_dir)
    bindir = tempfile.mkdtemp(prefix="reap-bin-")
    nvdisasm = _engine(bindir, "nvdisasm.real")      # an alias's name: the daemon is told by its socket
    ours = _orphan(nvdisasm, "nvdisasm", "/c/nvfs/nvfs_1.sock.warm")
    cold = _orphan(nvdisasm, "nvdisasm", "--binary", "SM120", "k.sock.warm")   # a cold call is never swept
    other = _orphan(nvdisasm, "nvdisasm", "/c/nvfs/nvfs_2.sock.warm",
                    env=dict(os.environ, **{reap_leftovers.RUN_DIR_ENV: str(tmp_path / "1-0-other")}))
    every = psutil.process_iter
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: (
        p for p in every(attrs) if p.pid in (ours, cold, other)))
    try:
        reap_leftovers.reap(_config(tmp_path, worker=True))     # the run's other workers may use it
        assert not _gone(ours, timeout=0.5)
        monkeypatch.setenv(reap_leftovers.RUN_DIR_ENV, ours_dir.replace(f"/{os.getpid()}-", "/1-"))
        reap_leftovers.reap(_config(tmp_path))                  # a nested session did not make the run dir
        assert not _gone(ours, timeout=0.5)
        monkeypatch.setenv(reap_leftovers.RUN_DIR_ENV, ours_dir)
        names = reap_leftovers.reap(_config(tmp_path))
        assert "nvdisasm.real" in names and _gone(ours)
        assert not _gone(cold, timeout=0.5), "a cold nvdisasm call was killed"
        assert not _gone(other, timeout=0.5), "another run's warm daemon was killed"
    finally:
        for pid in (ours, cold, other):
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        shutil.rmtree(bindir, ignore_errors=True)
