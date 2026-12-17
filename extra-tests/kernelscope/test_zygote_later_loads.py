"""The warm parent a serve with extra archs starts first (serve/zygote.py, partial_arch) loads one arch, reports
ready, and from then on only forks: it loads nothing while it is ready, so a fork is answered at once, never from
a half-loaded parent, and a worker's exit status comes at once. Each test starts it through zygote_for with a
stand-in for the engine loads (_standin_main), whose per-arch behaviour ZYG_TEST_PLAN names."""
import json
import multiprocessing
import os
import sys
import threading
import time
import types

import pytest

from rsi_core import pidfd as _pidfd

from lineinfo_split.serve import zygote as zyg

pytestmark = pytest.mark.skipif(not _pidfd.available(), reason="needs pidfd (Linux 5.3+)")

#: what the stand-in loaded in this process, in order (a forked worker sends its copy)
_LOADED: list = []


def _standin_main(conn, arch, data_dir, personal=False, optional_warm=True, skip_cold_rows=False, *rest):
    """_zygote_main with each arch's engine load replaced, per ZYG_TEST_PLAN[arch]: "" loads at once, "thread"
    loads on a helper thread for 12 s, as the scheduler's prewarm does, "long" takes 8.5 s in two steps, "exit"
    refuses with SystemExit; ZYG_TEST_PLAN["tiers"] == "exit" makes a reload of R/W tiers refuse too."""
    import kerneltools.sassedit as se
    from lineinfo_split import clang_setup
    from lineinfo_split.inline_sass import resident
    from lineinfo_split.serve import buildmemo, op_worker
    plan = json.loads(os.environ.get("ZYG_TEST_PLAN") or "{}")

    def prewarm(a, phases, data_dir=None, gate=None, **_k):
        gate = gate or (lambda: None)
        how = plan.get(a, "")
        if how == "exit":
            raise SystemExit(f"SYNTH-RW ARCH MISMATCH: no tables for {a}")
        if how == "thread":
            t = threading.Thread(target=time.sleep, args=(12,), daemon=True, name="sched-prewarm-test")
            t.start()
            gate()
            t.join()
        if how == "long":
            gate()
            time.sleep(0.5)
            gate()
            time.sleep(8)
        _LOADED.append(a)
        return True

    def tiers(a, mode=None):
        if plan.get("tiers") == "exit":
            raise SystemExit("SYNTH-RW ARCH MISMATCH")
        _LOADED.append(f"{a} tiers")
    op_worker._worker_prewarm = prewarm
    buildmemo.static_material = lambda a: {}
    se.warm_first_fill = lambda *_a, **_k: None
    clang_setup.warm_public_pch = lambda *a, **k: None
    resident.prewarm = tiers
    zyg._zygote_main(conn, arch, data_dir, personal, optional_warm, skip_cold_rows, *rest)


def _send_loaded(conn):
    conn.send(list(_LOADED))


def _exit_17_after(conn, delay):
    conn.close()
    time.sleep(delay)
    os._exit(17)


def _fork(z, target, *args):
    """(worker or None, the caller's end of its pipe, seconds the fork took)."""
    parent, child = multiprocessing.Pipe()
    t0 = time.monotonic()
    w = z.fork(target, (zyg.FdSlot(0), *args), {}, (child.fileno(),))
    took = time.monotonic() - t0
    child.close()
    return w, parent, took


def _loaded(z):
    w, conn, took = _fork(z, _send_loaded)
    assert w is not None, z.why
    try:
        assert conn.poll(30)
        return conn.recv(), took
    finally:
        conn.close()
        w.join(10)
        w.close()


@pytest.fixture
def serve(tmp_path, monkeypatch):
    """A serve owning sm_89 with sm_100a and sm_120a as extra archs, whose newest inline-SASS kernel is sm_120a's,
    -> start(plan): its first zygote, once ready."""
    monkeypatch.delenv("KERNELSCOPE_NO_PREWARM", raising=False)
    monkeypatch.setenv("KBOX_WORKFLOW_POOL", "0")
    monkeypatch.setenv("KSCOPE_ZYGOTE_EXTRA_ARCHS", "sm_100a sm_120a")
    monkeypatch.setattr(zyg, "_zygote_main", _standin_main)
    monkeypatch.setattr(zyg, "start_row_evidence_bake", lambda srv: False)
    work = tmp_path / "work"
    (work / "k").mkdir(parents=True)
    (work / "k" / "k.inline_sass.json").write_text(json.dumps({"blocks": 1, "arch": "sm_120a"}))
    srv = types.SimpleNamespace(arch="sm_89", workdir=str(work), data_dir=None, _lanes_lock=threading.Lock(),
                                _lanes={})
    zs = []

    def start(plan):
        monkeypatch.setenv("ZYG_TEST_PLAN", json.dumps(plan))
        z = zyg.zygote_for(srv)
        zs.append(z)
        assert z is not None and z.wait_ready(120), getattr(z, "why", None)
        return z
    start.srv = srv
    yield start
    for z in zs + [getattr(srv, "_zygote_next", None), *srv.__dict__.get("_zygotes_left", ())]:
        if z is not None:
            z._proc.kill()
            z.stop()


def test_a_fork_never_waits_for_a_load_on_a_helper_thread(serve):
    """A parent loading sm_100a on a helper thread answered no fork until the thread ended, and
    the serve retired it at its 10 s deadline."""
    z = serve({"sm_100a": "thread"})
    time.sleep(0.5)
    loaded, took = _loaded(z)
    assert took < 2.0, took
    assert loaded == ["sm_120a"]


def test_a_ready_parent_loads_nothing_however_quiet(serve):
    """A ready parent that loaded the next arch once the forks stopped held that load, and its
    assembler servers, for as long as forks kept coming. Now a ready parent never loads, busy or quiet."""
    z = serve({})
    for _ in range(4):
        assert _loaded(z)[0] == ["sm_120a"]
        time.sleep(0.4)
    time.sleep(6)                               # past the old 5 s hold
    assert _loaded(z)[0] == ["sm_120a"]


def test_a_refusal_after_ready_never_ends_the_parent(serve):
    """The old last step reloaded the first arch's R/W tiers, whose SystemExit ended a parent
    that was ready."""
    z = serve({"sm_100a": "exit", "sm_89": "exit", "tiers": "exit"})
    time.sleep(3)
    loaded, _took = _loaded(z)
    assert loaded == ["sm_120a"] and z.state == "ready"


def test_a_workers_exit_status_comes_while_the_parent_is_ready(serve):
    """A worker that ended while the parent was inside a load step had its status cached as None
    after 2 s."""
    z = serve({"sm_100a": "long"})
    w, conn, _took = _fork(z, _exit_17_after, 6.5)
    assert w is not None, z.why
    conn.close()
    w.join(20)
    assert w.exitcode == 17
    w.close()


def _ready_then_read_nothing(conn, *_a):
    zyg.wire_send(conn, ["ready", 0.0, list(sys.path), []])
    time.sleep(60)


def test_a_request_the_parent_does_not_read_fails_within_the_deadline(monkeypatch):
    """The request went out with a blocking send before the 10 s deadline started, so a parent
    that stopped reading held the fork, and stop() behind it, without a limit."""
    monkeypatch.setattr(zyg, "_zygote_main", _ready_then_read_nothing)
    z = zyg.Zygote("sm_89", None)
    try:
        assert z.wait_ready(60), z.why
        out = []
        big = b"x" * (8 << 20)                  # far past a socket's buffer
        t = threading.Thread(target=lambda: out.append(z.fork(len, (big,), {}, (0,))), daemon=True)
        t0 = time.monotonic()
        t.start()
        t.join(25)
        assert not t.is_alive(), "the fork still waits on its send"
        assert out == [None] and time.monotonic() - t0 < 25 and z.state == "failed"
    finally:
        z._proc.kill()
        z.stop()


def test_a_successor_warms_every_arch_replaces_the_first_and_the_first_leaves(serve):
    """The design that replaced loads in a ready parent: once the serve is quiet a successor warms every arch,
    forks come from it once it is ready, and the first leaves once no worker it forked is alive."""
    first = serve({})
    srv = serve.srv
    zyg.replace_partial(srv, lambda: False, lambda extra: True, lambda: 60.0)     # not quiet: nothing starts
    assert getattr(srv, "_zygote_next", None) is None
    zyg.replace_partial(srv, lambda: True, lambda extra: True, lambda: 60.0)
    successor = srv._zygote_next
    assert successor is not None and successor.only is None
    held, conn, _took = _fork(first, _exit_17_after, 3.0)   # a worker of the first, alive for 3 s
    assert successor.wait_ready(120), successor.why
    zyg.replace_partial(srv, lambda: True, lambda extra: True, lambda: 60.0)
    assert srv._zygote is successor and srv._zygotes_left == [first]
    assert _loaded(successor)[0] == ["sm_100a", "sm_120a", "sm_89"]
    zyg.replace_partial(srv, lambda: True, lambda extra: True, lambda: 60.0)      # the first's worker still lives: it stays
    assert first.state == "ready"
    conn.close()
    held.join(20)
    zyg.replace_partial(srv, lambda: True, lambda extra: True, lambda: 60.0)
    assert first.state == "failed" and srv._zygotes_left == []


def _read_request_then_nothing(conn, *_a):
    zyg.wire_send(conn, ["ready", 0.0, list(sys.path), []])
    conn.recv()
    time.sleep(60)


def test_descriptors_the_parent_never_acknowledges_fail_within_the_deadline(monkeypatch):
    """Where multiprocessing asks for an acknowledgement of passed descriptors (Python 3.14 on
    Linux), reduction.sendfds waited for it without a limit."""
    from multiprocessing import reduction
    monkeypatch.setattr(reduction, "ACKNOWLEDGE", True)
    monkeypatch.setattr(zyg, "_zygote_main", _read_request_then_nothing)
    z = zyg.Zygote("sm_89", None)
    try:
        assert z.wait_ready(60), z.why
        out = []
        t = threading.Thread(target=lambda: out.append(z.fork(len, ("x",), {}, (0,))), daemon=True)
        t.start()
        t.join(25)
        assert not t.is_alive(), "the fork still waits for the acknowledgement"
        assert out == [None] and z.state == "failed"
    finally:
        z._proc.kill()
        z.stop()
