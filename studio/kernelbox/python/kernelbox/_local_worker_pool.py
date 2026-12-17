"""Reserve never-used workers per exact child environment for LocalGPU (two configurations at
most), refilled after cleanup; no arenas or used workers are cached. A reserve worker exits after
KBOX_LOCAL_WORKER_IDLE_S unused, so a quiet local GPU gets its device memory back."""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import time

from kerneltools import knobs

_enabled = ContextVar("local_worker_reserve", default=False)
_used = ContextVar("local_worker_reserve_used", default=None)
_lock = threading.Lock()
_pools = {}


#: How long an unused reserve worker waits before it exits, by default.
IDLE_DEFAULT_S = 300


@contextmanager
def local_worker_reserve():
    token = _enabled.set(True)
    used = set()
    used_token = _used.set(used)
    try:
        yield
    finally:
        _enabled.reset(token)
        _used.reset(used_token)
        for pool in used:
            pool.start(wait=False)


def get_pool():
    if not _enabled.get():
        return None
    # A ktime batch is six launches; each past the reserve spawned a 0.2-0.3 s daemon on a 1 ms
    # kernel's critical path. A clean worker holds ~0.6 GB.
    reserve = knobs.env_int("KBOX_LOCAL_WORKER_RESERVE", 6, low=0, high=8)
    if not reserve:
        return None
    # The GPU may be shared: six idle workers once held 3.3 GB for an hour. Five
    # minutes covers an edit loop's run, think and run again.
    idle_s = knobs.env_int("KBOX_LOCAL_WORKER_IDLE_S", IDLE_DEFAULT_S, low=20, high=3600)
    from ._worker_pool import KernelWorkerPool
    from ._worker_spawn import _worker_spawn_env
    env = _worker_spawn_env()
    key = (reserve, idle_s, tuple(sorted(env.items())))
    with _lock:
        pool = _pools.get(key)
        if pool is None:
            if len(_pools) >= 2:
                return None
            pool = KernelWorkerPool(reserve=reserve, spawn_env=env,
                                    defer_refill=True, idle_timeout_s=idle_s)
            pool.start(wait=False)
            _pools[key] = pool
        used = _used.get()
        if used is not None:
            used.add(pool)
        return pool


def wait_reserve_ready(timeout_s: float) -> bool:
    """Wait for every reserve pool's worker starts in flight, all within ``timeout_s`` -> False
    when the time ran out first, or when a pool was closed with a start still in flight. With no
    pool (the reserve off, or none made yet) it is ready at once."""
    deadline = time.monotonic() + timeout_s
    with _lock:
        pools = list(_pools.values())
    return all(pool.wait_ready(timeout_s=max(0.0, deadline - time.monotonic())) for pool in pools)


@atexit.register
def _close_pools():
    with _lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        pool.close(timeout_s=1.0)
