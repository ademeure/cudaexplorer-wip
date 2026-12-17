"""The successor of a one-arch warm parent (serve/zygote.py: replace_partial and its helpers), judged against
stand-in parents, so most of these run on any platform: a dead successor is never promoted, a warming one has a deadline, failed tries come back after a growing pause,
a ready successor takes over from a parent that failed, room and drains and busy serves are respected, an op
backs a warming successor off, and an idle retire racing a fork keeps the worker's parent."""
import multiprocessing
import os
import subprocess
import sys
import threading
import time
import types

import pytest

from lineinfo_split.serve import drain, zygote as zyg


class _Parent:
    """A stand-in warm parent with what replace_partial reads."""

    def __init__(self, only=None, state="ready", alive=True, ready_for=10.0, warming_for=0.0, pid=None):
        self.arch, self.only, self.state, self._is_alive = "sm_89", only, state, alive
        self.ready_at = time.monotonic() - ready_for
        self.started = time.monotonic() - warming_for
        self.pid = pid if pid is not None else 2 ** 22 + 1
        self.why, self.stopped, self._lock, self._forked = None, None, threading.Lock(), set()
        r, w = os.pipe()
        self._conn = types.SimpleNamespace(fileno=lambda: r)
        self._pipe = (r, w)

    def wait_ready(self, _timeout):
        return self.state == "ready"

    def warming_s(self):
        return time.monotonic() - self.started

    def alive(self):
        return self.state == "ready" and self._is_alive

    def stop(self, why=""):
        self.state, self.stopped = "failed", why or "stopped"

    def _fail(self, why):
        self.state, self.why = "failed", why


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """A serve owning sm_89 with two extra archs and a ready one-arch parent; ``started`` lists each successor
    replace_partial started (a _Parent, warming)."""
    monkeypatch.setenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", "sm_100a sm_120a")
    monkeypatch.setattr(zyg, "start_row_evidence_bake", lambda srv: False)
    monkeypatch.setattr(drain, "draining", lambda workdir: False)
    started = []

    def successor(*_a, **_k):
        started.append(_Parent(state="warming"))
        return started[-1]
    monkeypatch.setattr(zyg, "Zygote", successor)
    srv = types.SimpleNamespace(arch="sm_89", workdir=str(tmp_path), _lanes_lock=threading.Lock(), _closing=False,
                                _zygote=_Parent(only="sm_120a"), _zygote_next=None)
    srv.started = started
    return srv


def _turn(srv, quiet=True, room=True, idle=60.0, asked=None):
    def quiet_fn():
        if asked is not None:
            asked.append(1)
        return quiet
    zyg.replace_partial(srv, quiet_fn, lambda extra: room, lambda: idle)


def _ready_then_exit(conn, *_a):
    zyg.wire_send(conn, ["ready", 0.0, list(sys.path), []])
    os._exit(0)


def test_a_successor_that_died_after_its_ready_report_is_never_ready(monkeypatch):
    """Point 1: _settle read the buffered report and marked an exited process ready."""
    monkeypatch.setattr(zyg, "_zygote_main", _ready_then_exit)
    z = zyg.Zygote("sm_89", None)
    try:
        z._proc.join(30)
        assert not z.wait_ready(0.0) and z.state == "failed" and "after its ready report" in z.why
    finally:
        z.stop()


def test_a_dead_successor_is_not_promoted(serve):
    first = serve._zygote
    serve._zygote_next = _Parent(alive=False)
    _turn(serve)
    assert serve._zygote is first and serve._zygote_next is None and first.successor_fails == 1


def test_a_successor_warming_past_its_deadline_is_killed_and_counted(serve):
    """Point 2."""
    first, stuck = serve._zygote, _Parent(state="warming", warming_for=zyg._SUCCESSOR_WARM_S + 1)
    serve._zygote_next = stuck
    _turn(serve)
    assert stuck.state == "failed" and serve._zygote_next is None and first.successor_fails == 1


def test_failed_starts_are_tried_again_after_a_growing_pause_then_given_up(serve, monkeypatch):
    """Point 3: a start that raised was never tried again."""
    tries = []

    def raising(*_a, **_k):
        tries.append(time.monotonic())
        raise OSError(24, "Too many open files")
    monkeypatch.setattr(zyg, "Zygote", raising)
    monkeypatch.setattr(zyg, "_SUCCESSOR_RETRY_S", 0.1)
    end = time.monotonic() + 2.0
    while time.monotonic() < end:
        _turn(serve)
        time.sleep(0.02)
    assert len(tries) == zyg._SUCCESSOR_TRIES
    assert tries[2] - tries[1] >= 0.19 and tries[1] - tries[0] >= 0.09


def test_a_ready_successor_takes_over_from_a_failed_or_retired_parent(serve):
    """Point 4: it was killed instead."""
    serve._zygote.state = "failed"
    serve._zygote_next = nxt = _Parent()
    _turn(serve)
    assert serve._zygote is nxt and nxt.state == "ready"
    serve._zygote, serve._zygote_next = None, (nxt2 := _Parent())
    _turn(serve)
    assert serve._zygote is nxt2


def test_no_successor_without_room(serve):
    """Point 5."""
    _turn(serve, room=False)
    assert serve.started == []
    _turn(serve, room=True)
    assert len(serve.started) == 1


def test_no_successor_while_a_release_drains(serve, monkeypatch):
    """Point 6."""
    monkeypatch.setattr(drain, "draining", lambda workdir: True)
    _turn(serve)
    assert serve.started == []


def test_a_busy_serve_gets_its_successor_after_the_cap_and_stops_asking(serve):
    """Point 6: without a cap a busy serve never got it, and every worker was asked for status each turn."""
    asked = []
    serve._zygote.ready_at = time.monotonic() - 10
    _turn(serve, quiet=False, idle=0.0, asked=asked)
    assert serve.started == []
    serve._zygote.ready_at = time.monotonic() - zyg._SUCCESSOR_FORCE_S - 1
    _turn(serve, quiet=False, idle=0.0, asked=asked)
    assert len(serve.started) == 1 and serve.started[0].forced
    serve.started[0].state = "ready"
    _turn(serve, asked=asked)                   # promoted: a full parent asks nothing again
    asked.clear()
    for _ in range(3):
        _turn(serve, asked=asked)
    assert serve._zygote is serve.started[0] and asked == []


def test_no_successor_soon_after_an_op(serve):
    """Point 12: quiet alone let it start between two calls of one burst."""
    _turn(serve, idle=zyg._SUCCESSOR_AFTER_OP_S - 1)
    assert serve.started == []


def test_an_op_backs_a_warming_successor_off_without_counting_a_failure(serve):
    """Point 12: a successor warming beside an op slowed the op's compile on 2 CPUs."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        serve._zygote_next = nxt = _Parent(state="warming", pid=child.pid)
        zyg.back_off(serve)
        assert child.wait(10) == -9 and nxt.backed_off
        nxt.state = "failed"
        _turn(serve)
        assert serve._zygote_next is None and getattr(serve._zygote, "successor_fails", 0) == 0
    finally:
        child.kill()
        child.wait()


def test_a_forced_successor_is_not_backed_off(serve):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        serve._zygote_next = nxt = _Parent(state="warming", pid=child.pid)
        nxt.forced = True
        zyg.back_off(serve)
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


def test_a_worker_with_no_build_arch_takes_the_arch_its_parent_holds():
    """Point 7."""
    from lineinfo_split.serve.worker_lifecycle import WorkerPoolMixin
    me = types.SimpleNamespace(arch="sm_89")
    parent = types.SimpleNamespace(arch="sm_89", only="sm_120a")
    assert WorkerPoolMixin._worker_arch(me, None, parent) == "sm_120a"
    assert WorkerPoolMixin._worker_arch(me, "sm_100a", parent) == "sm_100a"


def test_an_idle_retire_keeps_a_parent_that_forked_meanwhile(serve):
    """Point 8: stop_taken killed a parent detached before a fork that then completed, so the worker lost the
    parent that reports its exit status."""
    parent = _Parent()
    parent._forked = [types.SimpleNamespace(is_alive=lambda: True)]
    zyg.stop_taken(parent, 3600, serve)
    assert parent.state == "ready" and serve._zygotes_left == [parent]


def test_send_frame_keeps_its_deadline_on_a_blocking_socket():
    """Point 10: macOS blocks a send on a blocking socket whose peer reads nothing, MSG_DONTWAIT or not."""
    ours, theirs = multiprocessing.Pipe()
    assert os.get_blocking(ours.fileno())
    closer = threading.Timer(5.0, theirs.close)
    closer.start()
    t0 = time.monotonic()
    try:
        with pytest.raises(zyg.WireBlocked):
            zyg.send_frame(ours, b"x" * (8 << 20), timeout=0.2)
        assert time.monotonic() - t0 < 2.0 and os.get_blocking(ours.fileno())
    finally:
        closer.cancel()
        theirs.close()
        ours.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a worker handle holds a pidfd (Linux)")
def test_a_late_exit_status_is_read_when_it_comes():
    """Point 8: past 2 s without a status the handle kept None for good, though the parent wrote 17 later."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    r, w = os.pipe()
    handle = zyg.ForkedWorker(child.pid, r)
    child.wait()
    assert handle.exitcode is None              # its parent has written nothing yet
    os.write(w, zyg._STATUS.pack(17))
    assert handle.exitcode == 17
    handle.close()
    os.close(w)


def test_an_op_never_kills_a_successor_whose_ready_report_maintenance_is_reading(serve, monkeypatch):
    """Back_off saw "warming", maintenance read the ready report and promoted the successor, and
    back_off then found the pipe empty and killed the new parent. Maintenance reads the report under the
    successor's _lock, so here it holds that lock with the pipe already empty and the state not yet "ready"."""
    killed = []
    monkeypatch.setattr(zyg.os, "kill", lambda pid, sig: killed.append(pid))
    serve._zygote_next = nxt = _Parent(state="warming")
    with nxt._lock:                              # _settle: the report read, the state about to become "ready"
        zyg.back_off(serve)
        nxt.state = "ready"
    assert killed == [] and not getattr(nxt, "backed_off", False)


def test_an_op_never_kills_a_successor_that_was_promoted_meanwhile(serve, monkeypatch):
    """back_off read ``_zygote_next`` before maintenance promoted it: the identity is checked again under
    _lanes_lock, the lock the promotion takes."""
    killed = []
    monkeypatch.setattr(zyg.os, "kill", lambda pid, sig: killed.append(pid))
    nxt = _Parent(state="warming")
    reads = iter([nxt, None])                    # the first read before the promotion, the second after it

    class Serve:
        _lanes_lock, _zygote = serve._lanes_lock, nxt

        @property
        def _zygote_next(self):
            return next(reads)
    zyg.back_off(Serve())
    assert killed == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a worker handle holds a pidfd (Linux)")
def test_closing_a_worker_handle_clears_its_descriptors_under_its_lock_before_closing_them(monkeypatch):
    """exitcode reads _status under _lock; a close() outside the lock that closed first and cleared later let that
    read land on a descriptor number another thread had just opened."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    r, w = os.pipe()
    handle = zyg.ForkedWorker(child.pid, r)
    child.wait()
    seen, real_close = [], os.close

    def close(fd):
        if fd == r:
            seen.append((handle._lock.locked(), handle._status))
        real_close(fd)
    monkeypatch.setattr(zyg.os, "close", close)
    handle.close()
    assert seen == [(False, -1)]
    assert handle.exitcode is None
    real_close(w)


def test_a_successors_admission_counts_its_own_bytes_against_the_cgroups_free_share(monkeypatch):
    """The worker budget counted the successor but the cgroup check did not, so a 64 GiB cgroup
    with 9 GiB free, a 2 GiB parent and a 4 GiB successor was admitted with 5 GiB left against an 8 GiB reserve."""
    from lineinfo_split.serve import worker_lifecycle, worker_pool
    gib = 1 << 30
    monkeypatch.setattr(worker_pool, "_worker_mem_budget_bytes", lambda: 64 * gib)
    monkeypatch.setattr(worker_pool, "_PERSON_CAP", None)
    monkeypatch.setattr(worker_pool, "_cgroup_pressure_bytes", lambda extra=0: max(0, 8 * gib - (9 * gib - extra)))
    monkeypatch.setattr(worker_lifecycle, "_box_short_of_warm_room", lambda extra=0: False)
    monkeypatch.setattr(worker_lifecycle, "_exact_sizes", lambda srv: None)
    monkeypatch.setattr(zyg, "rss_bytes", lambda srv: 2 * gib)
    monkeypatch.setattr(zyg, "pid_of", lambda srv: None)
    srv = types.SimpleNamespace(_lanes_lock=threading.Lock(), _lanes={})
    room = worker_lifecycle.WorkerPoolMixin._room_for_successor
    assert room(srv, 4 * gib) is False
    assert room(srv, 512 << 20) is True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a worker handle holds a pidfd (Linux)")
def test_a_kill_never_signals_a_descriptor_that_another_threads_close_let_go(monkeypatch):
    """_signal read _pidfd outside _lock, so a close() on another thread between the read
    and the signal could free the number for another process's pidfd, which then got the SIGKILL. Here that close()
    runs, and the number is taken by a victim's pidfd if it is free, between the read and the signal."""
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    r, w = os.pipe()
    handle = zyg.ForkedWorker(worker.pid, r)
    real_from_fd = zyg._pidfd.PidFd.from_fd

    def from_fd(fd, pid=None, *, own=True):
        closer = threading.Thread(target=handle.close)
        closer.start()
        closer.join(0.5)                        # blocks while _signal holds _lock
        if not closer.is_alive():               # the number is free: a new pidfd takes it
            v = zyg._pidfd.pidfd_open(victim.pid)
            if v != fd:
                os.dup2(v, fd)
                os.close(v)
        return real_from_fd(fd, pid, own=own)
    monkeypatch.setattr(zyg._pidfd.PidFd, "from_fd", staticmethod(from_fd))
    try:
        handle.kill()
        monkeypatch.undo()
        assert victim.poll() is None and worker.wait(10) == -9
    finally:
        for p in (worker, victim):
            p.kill()
            p.wait()
        os.close(w)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a worker handle holds a pidfd (Linux)")
def test_a_worker_is_not_taken_for_exited_when_no_descriptor_is_free_to_copy_its_pidfd(monkeypatch):
    """_wait took every os.dup failure (EMFILE, ENFILE) for the worker's exit, so is_alive() was
    False and join() returned at once for a worker that ran on."""
    import errno
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    r, w = os.pipe()
    handle = zyg.ForkedWorker(child.pid, r)
    monkeypatch.setattr(zyg.os, "dup", lambda fd: (_ for _ in ()).throw(OSError(errno.EMFILE, "Too many open files")))
    try:
        assert handle.is_alive()
        t0 = time.monotonic()
        handle.join(0.3)
        assert time.monotonic() - t0 >= 0.25 and handle.is_alive()
        child.kill()
        handle.join(10)
        assert not handle.is_alive()
    finally:
        child.kill()
        child.wait()
        handle.close()
        os.close(w)
