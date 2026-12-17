"""sched_pool's resource rules: a fork pool fits its cgroup memory limit,
and a pool whose worker dies fails instead of hanging (2026-09-28: the
stall_pool gate's 12-worker slack_under pool had a worker OOM-killed in a
32G MemoryMax scope and waited for the lost task until its 3600 s timeout)."""
import functools
import os
import signal
import tempfile
import time
import unittest
from unittest import mock

import sched_pool

GiB = 2**30


def _square(x):
    return x * x


def _floor_owner(arch):
    return arch, sched_pool.get_tables(arch, True).pred_floors


def _classify_row(_):
    import analyze_deps

    text = f"MOV R12, {hex(os.getpid())}"
    previous = getattr(_classify_row, "last", None)
    answer = analyze_deps.classify_cached(text, allow_guess=True)
    _classify_row.last = answer
    again = analyze_deps.classify_cached(text, allow_guess=True)
    return os.getpid(), answer is again, answer is previous, answer


def _die_on_two(x):
    if x == 2:
        os.kill(os.getpid(), signal.SIGKILL)   # an OOM kill, as the scope does it
    return x


def _boom(x):
    if x == 0:
        raise ValueError("boom")
    time.sleep(1.5)
    return x


def _slow(x):
    time.sleep(0 if x == 0 else 1.5)
    return x


def _boom_beside_a_stuck_job(x):
    if x == 0:
        time.sleep(0.5)
        raise ValueError("boom")
    # a job that never finishes in the test's time and ignores SIGTERM
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(os.path.join(os.environ["RUN_POOL_TEST_DIR"], f"pid{x}"), "w") as f:
        f.write(str(os.getpid()))
    time.sleep(600)
    return x


def _cgroup_tree(root, rel, limits, current=None):
    """A fake cgroup v2 tree: ``limits`` maps a relative dir to memory.max,
    ``current`` to memory.current."""
    proc = os.path.join(root, "cgroup")
    with open(proc, "w") as f:
        f.write(f"0::{rel}\n")
    for d, v in limits.items():
        p = os.path.join(root, "fs", d)
        os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, "memory.max"), "w") as f:
            f.write(f"{v}\n")
    # every limited level reports its usage (0 unless given); None omits it
    usage = {d: 0 for d in limits}
    usage.update(current or {})
    for d, v in usage.items():
        if v is None:
            continue
        p = os.path.join(root, "fs", d)
        os.makedirs(p, exist_ok=True)
        with open(os.path.join(p, "memory.current"), "w") as f:
            f.write(f"{v}\n")
    return proc, os.path.join(root, "fs")


class SharedReaderTest(unittest.TestCase):
    """The pool fits what rsi_core.proc.container_headroom_bytes reads, a request included,
    and a cgroup file that is there but does not read leaves no room, so the pool refuses."""

    def _clamp(self, pc, root, deny=()):
        from rsi_core import proc
        real_open = os.open

        def fake_open(path, *a, **k):
            if os.fspath(path) in deny:
                raise PermissionError(13, "Permission denied", path)
            return real_open(path, *a, **k)
        with mock.patch.object(proc, "CGROUP_ROOT", root), \
                mock.patch.object(proc, "PROC_SELF_CGROUP", pc), \
                mock.patch.object(proc, "physical_ram_bytes", lambda: 377 * GiB), \
                mock.patch.object(proc.os, "open", fake_open), \
                mock.patch.object(sched_pool, "mem_available_kb",
                                  return_value=100 * 1024 * 1024):
            return sched_pool.clamp_workers(12)

    def test_a_memory_request_sizes_the_pool(self):
        with tempfile.TemporaryDirectory() as d:
            pc, root = _cgroup_tree(d, "/", {"": str(32 * GiB)})
            with open(os.path.join(root, "memory.low"), "w") as f:
                f.write(f"{8 * GiB}\n")
            # (0.9 * 8 - 4) GB holds one 3 GB worker; 32 GiB would hold 8
            self.assertEqual(self._clamp(pc, root), 1)

    def test_an_unreadable_limit_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            pc, root = _cgroup_tree(d, "/a", {"a": str(16 * GiB)})
            # (0.9 * 16 - 4) // 3 GB
            self.assertEqual(self._clamp(pc, root), 3)
            with self.assertRaisesRegex(SystemExit, "cannot hold"):
                self._clamp(pc, root, deny={os.path.join(root, "a", "memory.max")})

    def test_an_unreadable_cgroup_file_refuses(self):
        with tempfile.TemporaryDirectory() as d:
            pc, root = _cgroup_tree(d, "/a", {"a": str(16 * GiB)})
            with self.assertRaisesRegex(SystemExit, "cannot hold"):
                self._clamp(pc, root, deny={pc})


class ClampWorkersTest(unittest.TestCase):
    def _clamp(self, n, limit, avail_gb=100, used=0):
        from rsi_core import proc
        room = None if limit is None else limit - used
        with mock.patch.object(proc, "container_headroom_bytes", return_value=room), \
             mock.patch.object(sched_pool, "mem_available_kb",
                               return_value=avail_gb * 1024 * 1024):
            return sched_pool.clamp_workers(n)

    def test_a_32g_scope_fits_eight_workers(self):
        # (0.9 * 32 - 4 GB parent) // 3 GB per worker
        self.assertEqual(self._clamp(12, 32 * GiB), 8)

    def test_no_limit_keeps_the_pool(self):
        self.assertEqual(self._clamp(12, None), 12)

    def test_a_scope_short_of_one_worker_refuses(self):
        # (0.9 * 6 - 4) GB is less than one 3 GB worker
        with self.assertRaisesRegex(SystemExit, "cannot hold"):
            self._clamp(12, 6 * GiB)

    def test_a_scope_that_fits_one_worker_runs_one(self):
        # (0.9 * 8 - 4) GB = 3.2 GB: one 3 GB worker
        self.assertEqual(self._clamp(12, 8 * GiB), 1)

    def test_zero_workers_is_refused_even_when_memory_is_low(self):
        with self.assertRaises(ValueError):
            self._clamp(0, None, avail_gb=20)

    def test_memory_used_by_siblings_shrinks_the_pool(self):
        # 32 GiB, 16 used: (0.9 * 16 - 4) // 3 = 3 workers, not 8
        self.assertEqual(self._clamp(12, 32 * GiB, used=16 * GiB), 3)
        # 16 GiB, 9 used: (0.9 * 7 - 4) GB is less than one worker -> refuse
        with self.assertRaisesRegex(SystemExit, "cannot hold"):
            self._clamp(12, 16 * GiB, used=9 * GiB)

    def test_a_scope_too_small_for_the_parent_refuses(self):
        with self.assertRaisesRegex(SystemExit, "cannot hold"):
            self._clamp(12, 2 * GiB)

    def test_low_mem_available_still_halves(self):
        self.assertEqual(self._clamp(12, None, avail_gb=20), 6)


class RunPoolTest(unittest.TestCase):
    def test_only_the_requested_floor_is_shared_before_fork(self):
        class Tables:
            def __init__(self, path, arch, conservative):
                pass

            @functools.cached_property
            def pred_floors(self):
                return os.getpid()

        arches = ["sm_100a", "sm_90a"]
        with (
            mock.patch.object(sched_pool, "_TBLS", {}),
            mock.patch.object(sched_pool, "_FALLBACK_PATH", None),
            mock.patch.object(sched_pool, "_PRELOADED", False),
            mock.patch.object(sched_pool, "load_pipes"),
            mock.patch.object(sched_pool.sched_cache, "load_learned_purged"),
            mock.patch.object(sched_pool.predict_stall, "Tables", Tables),
            mock.patch.object(sched_pool.predict_stall, "LIFT_OFF", False),
        ):
            sched_pool.preload("tables", "learned", arches=arches, build_twins=False,
                               warm_arches=["sm_100a"])
            owners = dict(sched_pool.run_pool(_floor_owner, arches, 2))
            self.assertEqual(owners["sm_100a"], os.getpid())
            self.assertNotEqual(owners["sm_90a"], os.getpid())

    def test_a_worker_reuses_classifications_only_for_the_current_job(self):
        results = list(sched_pool.run_pool(_classify_row, range(3), 1))
        self.assertEqual(len(results), 3)
        pid, _, _, expected = results[0]
        for worker, reused, carried_over, answer in results:
            self.assertEqual(worker, pid)
            self.assertEqual(answer, expected)
            self.assertTrue(reused)
            self.assertFalse(carried_over)

    def test_every_result_comes_back(self):
        self.assertEqual(sorted(sched_pool.run_pool(_square, range(10), 3)),
                         [x * x for x in range(10)])

    def test_zero_workers_is_refused(self):
        with self.assertRaises(ValueError):
            list(sched_pool.run_pool(_square, range(3), 0))

    def test_no_jobs_yields_nothing(self):
        self.assertEqual(list(sched_pool.run_pool(_square, [], 3)), [])

    # 16 jobs of 1.5 s on 2 workers take ~11 s. An error or an early close
    # stops the workers and cancels the queue, so it returns at once
    def test_an_error_cancels_the_queued_jobs(self):
        t0 = time.monotonic()
        with self.assertRaisesRegex(ValueError, "boom"):
            list(sched_pool.run_pool(_boom, range(16), 2))
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_an_early_close_cancels_the_queued_jobs(self):
        t0 = time.monotonic()
        gen = sched_pool.run_pool(_slow, range(16), 2)
        self.assertEqual(next(gen), 0)
        gen.close()
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_an_error_beside_a_stuck_job_still_returns(self):
        # shutdown(wait=True) waited on a running job forever, and a
        # worker that ignores SIGTERM outlived the call
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.dict(os.environ, {"RUN_POOL_TEST_DIR": d}):
            t0 = time.monotonic()
            with self.assertRaisesRegex(ValueError, "boom"):
                list(sched_pool.run_pool(_boom_beside_a_stuck_job, range(3), 3))
            self.assertLess(time.monotonic() - t0, 10)
            pids = [int(open(os.path.join(d, f)).read()) for f in os.listdir(d)]
            self.assertTrue(pids)
            for pid in pids:
                self.assertFalse(os.path.exists(f"/proc/{pid}"),
                                 f"worker {pid} outlived run_pool")

    def test_a_dead_worker_fails_the_run_instead_of_hanging_it(self):
        def hung(*_a):
            raise AssertionError("run_pool hung on a dead worker")
        old = signal.signal(signal.SIGALRM, hung)
        signal.alarm(120)
        try:
            with self.assertRaisesRegex(RuntimeError, "worker died"):
                list(sched_pool.run_pool(_die_on_two, range(6), 2))
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)


if __name__ == "__main__":
    unittest.main()
