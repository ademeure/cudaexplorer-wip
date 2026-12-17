"""Parent-owned CUDA VMM slab pool across single-use workers.

Single-use workers map arenas via POSIX file descriptors owned by the parent Python
process. Returning drained and zeroed VMM handles to this bounded pool avoids
repeating cuMemCreate, cuMemRelease, and initial allocation zero-fills across runs
while guaranteeing zero-clearing and single-use worker isolation between tasks.

A slab enters the pool only from ``_worker_spawn._discard_ready_handle``, once the worker
daemon that imported it (not a sanitizer or profiler wrapping it) is confirmed dead: while we
keep the handle the driver no longer stops a still-mapped page from being reused, and the next
worker gets the slab without another zeroing. Every other free gives the memory back to the
driver (``_worker_spawn._free_arenas``, ``pool=False``).
"""
from __future__ import annotations

import atexit
import collections
import contextlib
import os
import threading

from kerneltools.knobs import env_int as _env_int


_ArenaMeta = collections.namedtuple(
    "_ArenaMeta",
    ("device", "domain", "ctx", "ctx_key", "read_back_domain"),
)

_LOCK = threading.Lock()
_OWNER_PID = os.getpid()

# Registered arenas keyed by int(ptr). Only explicitly registered slabs can re-enter
# the pool on free, so synthetic handles in unit tests always unmap directly.
_ARENA_META: dict[int, _ArenaMeta] = {}

# (ctx_key, device, domain) -> list of (handle, size, ptr, meta)
_BUCKETS: dict[tuple, list[tuple]] = {}

_STATS = {"hits": 0, "misses": 0, "returns": 0, "evictions": 0}


def unplaced_cap_bytes() -> int:
    """Maximum pooled bytes per (context, device) for unplaced slabs."""
    return _env_int("KBOX_VMM_ARENA_POOL_UNPLACED_MIB", 512, low=0, low_mode="clamp") * 1024 * 1024


def side_cap_bytes() -> int:
    """Maximum pooled bytes per (context, device, domain) for domain 0 and domain 1 slabs."""
    return _env_int("KBOX_VMM_ARENA_POOL_SIDE_MIB", 2048, low=0, low_mode="clamp") * 1024 * 1024


def cap_for_domain(domain: int | None) -> int:
    return unplaced_cap_bytes() if domain is None else side_cap_bytes()


def register_arena(ptr: int, *, device: int, domain: int | None,
                   ctx, ctx_key, read_back_domain: int | None = None) -> None:
    """Record allocation metadata so a clean teardown may return this slab to the pool."""
    if not ptr or ctx is None:
        return
    meta = _ArenaMeta(int(device), domain, ctx, ctx_key, read_back_domain)
    with _LOCK:
        _ARENA_META[int(ptr)] = meta


def forget_arena(ptr: int) -> _ArenaMeta | None:
    """Drop allocation metadata for a permanently unmapped slab."""
    if not ptr:
        return None
    with _LOCK:
        return _ARENA_META.pop(int(ptr), None)


def arena_meta(ptr: int) -> _ArenaMeta | None:
    if not ptr:
        return None
    with _LOCK:
        return _ARENA_META.get(int(ptr))


def acquire(ctx_key, device: int, domain: int | None, min_size: int):
    """Pop a clean, already-zeroed best-fit slab of at least ``min_size`` bytes, or None."""
    if min_size <= 0 or ctx_key is None or cap_for_domain(domain) <= 0:
        with _LOCK:
            _STATS["misses"] += 1
        return None
    key = (ctx_key, int(device), domain)
    with _LOCK:
        entries = _BUCKETS.get(key)
        if not entries:
            _STATS["misses"] += 1
            return None
        best_idx = None
        best_size = None
        for idx, (_h, sz, _ptr, _meta) in enumerate(entries):
            if sz >= min_size and (best_size is None or sz < best_size):
                best_idx = idx
                best_size = sz
        if best_idx is None:
            _STATS["misses"] += 1
            return None
        handle, size, ptr, meta = entries.pop(best_idx)
        if not entries:
            _BUCKETS.pop(key, None)
        _STATS["hits"] += 1
        return handle, size, ptr, meta.read_back_domain


def _append_and_evict_locked(handle, size: int, ptr: int, meta: _ArenaMeta) -> list[tuple]:
    if any(p == int(ptr) for entries in _BUCKETS.values() for _h, _s, p, _m in entries):
        # a second free of a pooled slab: pooling it twice would give two workers one slab, and
        # unmapping it would pull it from under the pooled entry, so do neither
        return []
    cap = cap_for_domain(meta.domain)
    if cap <= 0 or size > cap:
        _ARENA_META.pop(int(ptr), None)
        return [(handle, size, ptr)]
    key = (meta.ctx_key, meta.device, meta.domain)
    entries = _BUCKETS.setdefault(key, [])
    entries.append((handle, size, ptr, meta))
    _STATS["returns"] += 1
    total = sum(sz for _h, sz, _p, _m in entries)
    evicted = []
    while total > cap and entries:
        eh, esz, eptr, _em = entries.pop(0)
        total -= esz
        _ARENA_META.pop(int(eptr), None)
        _STATS["evictions"] += 1
        evicted.append((eh, esz, eptr))
    if not entries:
        _BUCKETS.pop(key, None)
    return evicted


def release_or_collect(handle, size: int, ptr: int, ctx_key) -> list[tuple]:
    """Return a clean zeroed slab to the pool, or return ``[(handle, size, ptr)]`` to unmap.

    Also returns any older slabs evicted to keep the bucket within its byte cap.
    """
    if not ptr or ctx_key is None:
        forget_arena(ptr)
        return [(handle, size, ptr)]
    with _LOCK:
        meta = _ARENA_META.get(int(ptr))
        if meta is None or meta.ctx_key != ctx_key:
            _ARENA_META.pop(int(ptr), None)
            return [(handle, size, ptr)]
        return _append_and_evict_locked(handle, int(size), int(ptr), meta)


def put_clean(handle, size: int, ptr: int, *, device: int, domain: int | None,
              ctx, ctx_key, read_back_domain: int | None = None) -> list[tuple]:
    """Return an unused clean slab acquired earlier after a sibling slot allocation failed."""
    if not ptr or ctx is None or ctx_key is None:
        forget_arena(ptr)
        return [(handle, size, ptr)]
    meta = _ArenaMeta(int(device), domain, ctx, ctx_key, read_back_domain)
    with _LOCK:
        _ARENA_META[int(ptr)] = meta
        return _append_and_evict_locked(handle, int(size), int(ptr), meta)


def _default_unmap_in_ctx(ctx, arenas: list[tuple]) -> None:
    from cuda.bindings import driver as cu
    pushed = False
    try:
        if ctx is not None:
            res = cu.cuCtxPushCurrent(ctx)
            pushed = int(res[0] if isinstance(res, tuple) else res) == 0
        for handle, size, ptr in arenas:
            with contextlib.suppress(Exception):
                if ptr:
                    cu.cuMemUnmap(ptr, size)
                    cu.cuMemAddressFree(ptr, size)
                cu.cuMemRelease(handle)
    finally:
        if pushed:
            with contextlib.suppress(Exception):
                cu.cuCtxPopCurrent()


def drain(unmap_in_ctx=None) -> int:
    """Unmap and release all pooled slabs cleanly -> count of slabs drained."""
    with _LOCK:
        popped = []
        for entries in _BUCKETS.values():
            for handle, size, ptr, meta in entries:
                _ARENA_META.pop(int(ptr), None)
                popped.append((handle, size, ptr, meta))
        _BUCKETS.clear()
    if not popped:
        return 0
    by_ctx: dict = {}
    ctx_objs: dict = {}
    for handle, size, ptr, meta in popped:
        by_ctx.setdefault(meta.ctx_key, []).append((handle, size, ptr))
        ctx_objs[meta.ctx_key] = meta.ctx
    unmap_fn = unmap_in_ctx or _default_unmap_in_ctx
    for ctx_key, arenas in by_ctx.items():
        with contextlib.suppress(Exception):
            unmap_fn(ctx_objs[ctx_key], arenas)
    return len(popped)


def stats() -> dict:
    with _LOCK:
        total_bytes = sum(sz for entries in _BUCKETS.values() for _h, sz, _p, _m in entries)
        buckets = {
            f"{k[1]}:{'unplaced' if k[2] is None else f'side{k[2]}'}": sum(sz for _h, sz, _p, _m in v)
            for k, v in _BUCKETS.items()
        }
        return {
            "total_bytes": total_bytes,
            "buckets": buckets,
            **_STATS,
        }


def _reset_for_test() -> None:
    with _LOCK:
        _ARENA_META.clear()
        _BUCKETS.clear()
        for k in _STATS:
            _STATS[k] = 0


def _drain_at_exit() -> None:
    if os.getpid() != _OWNER_PID:
        return
    with contextlib.suppress(Exception):
        drain()


atexit.register(_drain_at_exit)
