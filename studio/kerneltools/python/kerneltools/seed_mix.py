"""The ``mix`` fast fill behind ``"fast": "mix"`` (randn, rand, randbytes): random seed patterns at
memory speed with no period. The bytes are a pure function of (pattern, elem, count, seed, salt,
std, mean), whatever the threading or code path.

THE FORMAT (the definition; a change is a new name, not an edit):

* ``count <= MIX_DIRECT_MAX`` is drawn in full, iid from ``Generator(PCG64(SeedSequence(key,
spawn_key=(3,))))``: ``standard_normal`` (randn), ``random`` (rand), ``integers(0, 256)``
(randbytes), then narrowed. * Larger buffers combine three pools of real draws, A (``MIX_POOL_A``,
prime 2^20 - 3), B (prime 3 * 2^18 + 1) and C (prime 655373) from ``spawn_key=(0,)``, ``(1,)``,
``(4,)``. Segment ``k`` is ``MIX_SEG_MIN + (h1 >> 40) % MIX_SEG_MIN`` long and reads A at ``h1 %
P``, B at ``h2 % Q``, C at ``h3 % R`` (wrapping), h1..h3 being splitmix64 of ``k`` under the three
words of ``SeedSequence(key, spawn_key=(2,)).generate_state(3, uint64)``. Element ``t``: randn
``((+-A[a + t]) +- B[b + t]) +- C[c + t]`` with pools ``N(0, 1) * std / sqrt(3)`` (bits 0, 1, 2 of
h2 negate A, subtract B, subtract C; ``mean`` added after when nonzero); rand ``s - floor(s)`` of
the uniform sum; randbytes ``A ^ B ^ C``, A complemented on h2 bit 0. * Two stretches agree only
when segment offsets differ by one shift modulo all three primes: about 10^-13 per segment pair, so
nothing repeats at a fixed interval. Two pools align now and then (~15 stretches in 2 GiB), where
randn correlates at +-2/3; no kernel can find them without the seed, and rand and randbytes stay
independent. * Arithmetic is f64 for f64 buffers, else f32, adds only. bf16 rounds half away from
zero (``(bits + 0x8000) >> 16``), f16 is the f32 cast (inf past 65504), integers truncate through
int32 and wrap. Never NaN.

``key`` is ``[MIX_TAG, pattern code, seed & 0xFFFFFFFF, salt low 32, salt high 32]``.
``src/seedmix.c`` (``libkbox_seedmix.so``, ``make seedmix``) walks segments in threaded C, used
only after it reproduces the numpy reference here on a load-time self-check. ``KBOX_SEEDMIX=0``
forces numpy; ``KBOX_SEEDMIX_LIB`` names the library."""
from __future__ import annotations

import ctypes
import os
import threading
from collections import OrderedDict
from types import MappingProxyType
from typing import Optional

import numpy as np

# "mix1": the name is the format's.
MIX_TAG = 0x6D697831
MIX_PATTERNS = ("randn", "rand", "randbytes")
_PATTERN_CODE = MappingProxyType({"randn": 1, "rand": 2, "randbytes": 3})
# Distinct primes.
MIX_POOL_A = 1048573
MIX_POOL_B = 786433
MIX_POOL_C = 655373
# Lengths run MIX_SEG_MIN .. 2 * MIX_SEG_MIN - 1.
MIX_SEG_MIN = 32768
MIX_SEG_MAX = 2 * MIX_SEG_MIN - 1
# A buffer this small (elements) is one iid draw.
MIX_DIRECT_MAX = MIX_POOL_B
# Most threads one fill uses, and the smallest fill (bytes) split over threads.
MIX_MAX_THREADS = 8
MIX_THREAD_MIN_BYTES = 32 << 20

# Storage elem -> src/seedmix.c's elem code.
_ELEM_CODE = MappingProxyType({"f32": 0, "f64": 1, "f16": 2, "bf16": 3, "i32": 4, "u32": 5,
                               "i64": 6, "u64": 7, "i16": 8, "u16": 9, "i8": 10, "u8": 11})


def _key(pattern: str, seed: int, salt: int) -> list:
    s = int(salt) & 0xFFFFFFFFFFFFFFFF
    return [MIX_TAG, _PATTERN_CODE[pattern], int(seed) & 0xFFFFFFFF,
            s & 0xFFFFFFFF, s >> 32]


def _rng(key: list, stream: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence(key, spawn_key=(stream,))))


def _splitmix64(k: np.ndarray, key: int) -> np.ndarray:
    """splitmix64's output function on ``key + (k + 1) * golden`` (u64, wrapping)."""
    with np.errstate(over="ignore"):
        z = (k.astype(np.uint64) + np.uint64(1)) \
            * np.uint64(0x9E3779B97F4A7C15) + np.uint64(key)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _domain(pattern: str, elem: str):
    """The dtype the combine runs in."""
    if pattern == "randbytes":
        return np.uint8
    return np.float64 if elem == "f64" else np.float32


def _draw(rng, pattern: str, n: int, dom, scale: float) -> np.ndarray:
    if pattern == "randn":
        v = rng.standard_normal(n)
        if scale != 1.0:
            v *= scale
        return v.astype(dom)
    if pattern == "rand":
        return rng.random(n).astype(dom)
    return rng.integers(0, 256, size=n).astype(np.uint8)


def _immutable(a: np.ndarray) -> np.ndarray:
    """``a``'s values in a read-only array over immutable bytes, whose write flag cannot be turned
    back on: ``setflags(write=True)`` raises, where an array that owns its memory takes it."""
    return np.frombuffer(np.ascontiguousarray(a).tobytes(), dtype=a.dtype).reshape(a.shape)


class _Pools:
    """The three pools, each extended by MIX_SEG_MAX so a segment never wraps mid-read, A's
    negation or complement, and the segment keys. The arrays are over immutable bytes: the pool
    cache keeps them for later fills, and the generator token compares that cache as an object."""

    def __init__(self, pattern, dom, key, std):
        self.pattern = pattern
        scale = std / np.sqrt(3.0) if pattern == "randn" else 1.0
        pools = []
        for stream, size in ((0, MIX_POOL_A), (1, MIX_POOL_B),
                             (4, MIX_POOL_C)):
            p = _draw(_rng(key, stream), pattern, size, dom, scale)
            pools.append(np.concatenate([p, p[:MIX_SEG_MAX]]))
        a = pools[0]
        self.a, self.b, self.c = (_immutable(p) for p in pools)
        self.na = (_immutable(-a) if pattern == "randn" else
                   _immutable(~a) if pattern == "randbytes" else self.a)
        self.keys = tuple(int(k) for k in np.random.SeedSequence(
            key, spawn_key=(2,)).generate_state(3, dtype=np.uint64))

    def views(self) -> "_Pools":
        """These pools with each array a fresh view of the cached one, which is what the cache
        hands out: numpy lets a caller change a read-only array's dtype, shape or strides, which
        writes no byte, so a caller that does changes its own view, never the arrays later fills
        read."""
        out = object.__new__(_Pools)
        out.pattern, out.keys = self.pattern, self.keys
        out.a, out.b, out.c = self.a.view(), self.b.view(), self.c.view()
        out.na = out.a if self.na is self.a else self.na.view()
        return out


# The caches below fill at run time by design: the generator token
# (seed_patterns.GeneratorToken) checks that each is still the same object, not what it holds.
# Their entries are arrays over immutable bytes (_immutable), computed from a recipe alone, and
# each call hands out fresh views of them (_Pools.views, segments).
_RUN_TIME_STATE = frozenset({"_POOL_CACHE", "_SEG_CACHE"})
_POOL_CACHE: "OrderedDict[tuple, _Pools]" = OrderedDict()
_POOL_LOCK = threading.Lock()
_POOL_CACHE_MAX = 4


def _pools(pattern, dom, key, std) -> _Pools:
    ck = (pattern, np.dtype(dom).str, tuple(key), std)
    with _POOL_LOCK:
        hit = _POOL_CACHE.get(ck)
        if hit is not None:
            _POOL_CACHE.move_to_end(ck)
            return hit.views()
    p = _Pools(pattern, dom, key, std)
    with _POOL_LOCK:
        _POOL_CACHE[ck] = p
        while len(_POOL_CACHE) > _POOL_CACHE_MAX:
            _POOL_CACHE.popitem(last=False)
    return p.views()


_SEG_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_SEG_CACHE_MAX = 8


def segments(count: int, keys: tuple):
    """:func:`_segments`, cached: a streamed fill asks once per chunk. Each call hands out fresh
    views of the cached arrays, as :meth:`_Pools.views` does."""
    ck = (int(count), tuple(keys))
    with _POOL_LOCK:
        hit = _SEG_CACHE.get(ck)
        if hit is not None:
            _SEG_CACHE.move_to_end(ck)
            return tuple(a.view() for a in hit)
    seg = tuple(_immutable(a) for a in _segments(count, keys))
    with _POOL_LOCK:
        _SEG_CACHE[ck] = seg
        while len(_SEG_CACHE) > _SEG_CACHE_MAX:
            _SEG_CACHE.popitem(last=False)
    return tuple(a.view() for a in seg)


def _segments(count: int, keys: tuple):
    """``(starts, a_off, b_off, c_off, h2)`` of the segments covering ``count``;
    ``starts`` ends with ``count``."""
    nseg = count // MIX_SEG_MIN + 1
    k = np.arange(nseg, dtype=np.uint64)
    h1 = _splitmix64(k, keys[0])
    h2 = _splitmix64(k, keys[1])
    h3 = _splitmix64(k, keys[2])
    lengths = (np.uint64(MIX_SEG_MIN)
               + (h1 >> np.uint64(40)) % np.uint64(MIX_SEG_MIN)) \
        .astype(np.int64)
    starts = np.zeros(nseg + 1, dtype=np.int64)
    np.cumsum(lengths, out=starts[1:])
    last = int(np.searchsorted(starts, count, side="left"))
    starts = starts[:last + 1].copy()
    starts[-1] = count
    a_off = (h1[:last] % np.uint64(MIX_POOL_A)).astype(np.int64)
    b_off = (h2[:last] % np.uint64(MIX_POOL_B)).astype(np.int64)
    c_off = (h3[:last] % np.uint64(MIX_POOL_C)).astype(np.int64)
    return starts, a_off, b_off, c_off, np.ascontiguousarray(h2[:last])


def _cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _thread_count(nbytes: int, threads: Optional[int]) -> int:
    if threads is not None:
        return max(1, min(64, int(threads)))
    if nbytes < MIX_THREAD_MIN_BYTES:
        return 1
    return max(1, min(MIX_MAX_THREADS, _cpus()))


def _narrow(dst: np.ndarray, t: np.ndarray, elem: str, dom, mean: float):
    """Combined values ``t`` (scratch, ``dom``) -> ``dst`` (storage)."""
    if mean != 0.0:
        t += dom(mean)
    if elem == "bf16":
        u = t.view(np.uint32)
        u += np.uint32(0x8000)
        np.right_shift(u, np.uint32(16), out=u)
        np.copyto(dst, u, casting="unsafe")
    elif elem == "f16":
        with np.errstate(over="ignore"):      # inf past 65504 is the rule
            np.copyto(dst, t, casting="unsafe")
    elif dst.dtype == np.int32:
        np.copyto(dst, t, casting="unsafe")
    else:
        np.copyto(dst, t.astype(np.int32), casting="unsafe")


def _fill_numpy(out, lo, hi, pools, seg, elem, dom, mean):
    starts, a_off, b_off, c_off, h2 = seg
    direct = elem in ("f32", "f64") or dom == np.uint8
    scratch = None if direct else np.empty(MIX_SEG_MAX, dom)
    floor = np.empty(MIX_SEG_MAX, dom) if pools.pattern == "rand" else None
    pat = pools.pattern
    k = int(np.searchsorted(starts, lo, side="right")) - 1
    pos = lo
    while pos < hi:
        s, e = int(starts[k]), int(starts[k + 1])
        t0, t1 = pos - s, min(e, hi) - s
        n = t1 - t0
        a0, b0 = int(a_off[k]) + t0, int(b_off[k]) + t0
        c0 = int(c_off[k]) + t0
        bits = int(h2[k])
        dst = out[pos - lo:pos - lo + n]
        tgt = dst if scratch is None else scratch[:n]
        b, c = pools.b[b0:b0 + n], pools.c[c0:c0 + n]
        if pat == "randn":
            a = (pools.na if bits & 1 else pools.a)[a0:a0 + n]
            (np.subtract if bits & 2 else np.add)(a, b, out=tgt)
            (np.subtract if bits & 4 else np.add)(tgt, c, out=tgt)
            if scratch is None and mean != 0.0:
                tgt += dom(mean)
        elif pat == "rand":
            np.add(pools.a[a0:a0 + n], b, out=tgt)
            np.add(tgt, c, out=tgt)
            np.floor(tgt, out=floor[:n])
            np.subtract(tgt, floor[:n], out=tgt)
        else:
            a = (pools.na if bits & 1 else pools.a)[a0:a0 + n]
            np.bitwise_xor(a, b, out=tgt)
            np.bitwise_xor(tgt, c, out=tgt)
        if scratch is not None:
            _narrow(dst, tgt, elem, dom, mean if pat == "randn" else 0.0)
        pos += n
        k += 1


# The C fill, loaded on its first use (_c_fill), not at import: loading it runs a self-check of some
# 70 ms. The first load in the process records what it returned in _FIRST_FILL, None included, and
# never again, and the generator token (seed_patterns.GeneratorToken) checks that _LIB is still
# that fill: it checks these itself, not as module values. A load publishes them under this
# process's load lock and the token reads them under it, both through _lib_lock(), so a check from
# another thread never sees a load half done. The lock is re-entrant, so a
# check made on the loading thread itself, from a hook inside the load, does not deadlock, and
# each process has its own, in _LOCKS under its pid and start time (_proc_identity), so a forked
# child never waits on a lock a thread of its parent held. A test that models a process before its
# first load resets _LIB, _LIB_STATE and _FIRST_FILL.
_FILL_STATE = frozenset({"_LIB", "_LIB_STATE", "_FIRST_FILL", "_LOCKS"})
_LOCKS: dict = {}                               # {(pid, start time): that process's load lock}
_LIB: Optional[object] = None
_LIB_STATE = {"tried": False, "path": None, "why": None}
_FIRST_FILL: Optional[tuple] = None             # (what the process's first load returned,)


def _proc_identity() -> tuple[int, str]:
    """(pid, process start time) from /proc/self/stat, so recycled PIDs or PID namespaces never match
    an inherited ancestor lock in ``_LOCKS``."""
    pid = os.getpid()
    try:
        with open("/proc/self/stat") as f:
            raw = f.read()
        rparen = raw.rfind(")")
        if rparen != -1:
            fields = raw[rparen + 2:].split()
            if len(fields) > 19:
                return (pid, fields[19])
    except OSError:
        pass
    return (pid, "")


def _lib_lock():
    """This process's load lock. A child forked while another thread held its parent's lock would
    inherit that lock held by a thread the child does not have, so its first check or fill would
    wait forever, even from an at-fork callback. Keyed on
    (pid, /proc/self/stat start time) so neither PID reuse nor a new PID namespace can inherit a
    parent's held lock, with no at-fork handler of its own (core's test_fork_hook_ratchet counts
    them), and made with ``dict.setdefault`` so every thread of a child gets the same one, even two
    that an at-fork callback starts at once.

    On that first use, a load the parent had published, fill and record both, but not yet marked
    tried counts as tried, so the child never loads again and binds a fill (a fresh CDLL and
    function) the token does not know. The marking comes before the lock
    is in ``_LOCKS``, so no thread of the child can take the lock and load first. A load the parent
    had half published stays so, and the token answers "changed" on it, so the child's routes go
    off rather than trust it."""
    ident = _proc_identity()
    lock = _LOCKS.get(ident)
    if lock is None:
        if _FIRST_FILL is not None and _LIB is _FIRST_FILL[0]:
            _LIB_STATE["tried"] = True
        lock = _LOCKS.setdefault(ident, threading.RLock())
        for k in tuple(_LOCKS):
            if k != ident:
                _LOCKS.pop(k, None)
    return lock


#: The C loop's library name, as the ``seedmix`` make target builds it.
LIB_NAME = "libkbox_seedmix.so"


def seedmix_unit() -> str:
    """The unit directory that builds the C loop: the one holding this package's ``python/``
    directory, with ``src/seedmix.c``, a Makefile whose ``seedmix`` target builds
    ``build/lib/libkbox_seedmix.so``, and that ``build/``. The source and its make target move
    with this module, so the library is always the one built beside the code that loads it."""
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def default_lib_path() -> str:
    """Where the unit's build puts the library, ``<seedmix_unit()>/build/lib/`` + LIB_NAME."""
    return os.path.join(seedmix_unit(), "build", "lib", LIB_NAME)


def _packaged_lib_path() -> str:
    """Where a standalone wheel install bundles the library."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native", LIB_NAME)


def lib_path() -> str:
    """The one place the C loop is loaded from: ``KBOX_SEEDMIX_LIB``, else
    :func:`default_lib_path`, else a wheel-bundled ``kerneltools/_native/libkbox_seedmix.so``.
    A missing or failing library means the numpy reference fills (the same bytes, slower),
    and :func:`backend` says why."""
    override = os.environ.get("KBOX_SEEDMIX_LIB")
    if override:
        return override
    default = default_lib_path()
    if os.path.isfile(default):
        return default
    packaged = _packaged_lib_path()
    if os.path.isfile(packaged):
        return packaged
    return default


def _bind(path: str):
    lib = ctypes.CDLL(path)
    f = lib.kbox_seedmix_fill
    vp, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
    f.argtypes = [vp, i64, i64, i32, i32, vp, vp, vp, vp, vp, vp, vp, vp,
                  vp, i64, ctypes.c_double, i32]
    f.restype = i32
    if lib.kbox_seedmix_abi() != 2:
        raise OSError(f"{path}: ABI {lib.kbox_seedmix_abi()}, want 2 "
                      f"(rebuild: make -C {seedmix_unit()} seedmix)")
    return f


def _self_check(fill) -> Optional[str]:
    """The C fill against the numpy reference for every (pattern, elem) on synthetic pools
    that reach every edge (signed zeros, f16 overflow and subnormals, bf16 ties, a window
    starting mid-segment). Milliseconds, so every process checks before its first C fill.
    Returns a reason when they differ."""
    from types import SimpleNamespace
    rng = np.random.default_rng(12345)
    n_pool, n = 40000, 30000
    lengths = rng.integers(500, 3000, 40)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    k = int(np.searchsorted(starts, n)) + 1
    starts = starts[:k + 1].copy()
    starts[-1] = n
    nseg = len(starts) - 1
    offs = [rng.integers(0, n_pool - 3000, nseg).astype(np.int64)
            for _ in range(3)]
    h2 = rng.integers(0, 1 << 62, nseg, dtype=np.int64).astype(np.uint64)
    # -0.0 from all three pools stays -0 until a mean whose f32 is zero makes it +0.
    for o in offs:
        o[0] = 0
    h2[0] = 0
    seg = (starts, offs[0], offs[1], offs[2], h2)
    edges = np.array([0.0, -0.0, 65504.0, 65520.0, 7e4, 6e-8, 3e-8, -3e-8,
                      1.00390625, 1.01171875, 2.0 ** -24, 1e-50], np.float64)

    def pools(pattern, dom):
        if pattern == "randbytes":
            ps = [rng.integers(0, 256, n_pool).astype(np.uint8)
                  for _ in range(3)]
            na = ~ps[0]
        else:
            ps = []
            for _ in range(3):
                v = (rng.random(n_pool) if pattern == "rand" else
                     rng.standard_normal(n_pool) * rng.choice(
                         [1.0, 1e-6, 3e4, 1e-50], n_pool))
                v[rng.integers(0, n_pool, 400)] = rng.choice(edges, 400)
                if pattern == "randn":
                    v[:3000] = -0.0
                ps.append(v.astype(dom))
            na = -ps[0] if pattern == "randn" else ps[0]
        return SimpleNamespace(pattern=pattern, a=ps[0], na=na, b=ps[1],
                               c=ps[2])

    from .seed_patterns import ELEMS
    lo, hi = 1234, n - 77
    cases = [("randn", e, m) for e in _ELEM_CODE for m in (0.0, 1e-50)] + [
        ("randn", "f32", 0.25), ("randn", "bf16", -1.5),
        ("randn", "f16", 3.0), ("randn", "f64", 0.5)] + [
        ("rand", e, 0.0) for e in ("f32", "f64", "bf16", "f16")] + [
        ("randbytes", "u8", 0.0)]
    with np.errstate(over="ignore", invalid="ignore"):
        for pat, elem, mean in cases:
            dom = _domain(pat, elem)
            pl = pools(pat, dom)
            st = ELEMS[elem][0]
            want = np.zeros(hi - lo, st)
            got = np.zeros(hi - lo, st)
            _fill_numpy(want, lo, hi, pl, seg, elem, dom, mean)
            rc = fill(_ptr(got), lo, hi, _PATTERN_CODE[pat], _ELEM_CODE[elem],
                      _ptr(pl.a), _ptr(pl.na), _ptr(pl.b), _ptr(pl.c),
                      _ptr(starts), _ptr(offs[0]), _ptr(offs[1]), _ptr(offs[2]),
                      _ptr(h2), nseg, float(mean), 3)
            if rc != 0:
                return f"{pat}/{elem} mean={mean}: the C fill refused its arguments (rc {rc})"
            if want.tobytes() != got.tobytes():
                return (f"{pat}/{elem} mean={mean}: C and numpy bytes "
                        "differ")
    return None


def _load_c_fill():
    """``(the checked C fill or None, its library path, why not)``."""
    if os.environ.get("KBOX_SEEDMIX", "1").strip().lower() in (
            "0", "off", "false", "no"):
        return None, None, "KBOX_SEEDMIX=0"
    path = lib_path()
    try:
        fill = _bind(path)
    except (OSError, AttributeError) as e:
        return None, None, f"{path}: {e}"
    why = _self_check(fill)
    if why is not None:
        return None, None, f"{path}: {why}"
    return fill, path, None


def _c_fill():
    """The checked C fill function, or None (numpy), loaded on the first call. The process's first
    load also records its fill in ``_FIRST_FILL``. All of it is published under ``_lib_lock()``,
    which the generator token reads under too, so a check from another thread never sees a load
    half done, and the fill and its record go out in one assignment, so a check made on the
    loading thread itself between two of its lines (from a trace callback, say) never does either.

    That assignment is still two stores, the record first. A tracer at opcode granularity
    (``frame.f_trace_opcodes``) that checks between them sees the record without its fill and
    answers "changed", once, during the process's one first load. That
    fails closed: a KernelBox check made there sends that call's Runs down the general path and
    spends the one warning, and no byte is wrong."""
    global _LIB, _FIRST_FILL
    with _lib_lock():
        if not _LIB_STATE["tried"]:
            fill, path, why = _load_c_fill()
            _FIRST_FILL, _LIB = (_FIRST_FILL or (fill,)), fill
            _LIB_STATE.update(path=path, why=why)
            _LIB_STATE["tried"] = True
        return _LIB


def backend() -> dict:
    """Which path fills: ``{"path": "c" | "numpy", "lib", "why"}``."""
    fill = _c_fill()
    return {"path": "c" if fill is not None else "numpy",
            "lib": _LIB_STATE["path"], "why": _LIB_STATE["why"]}


def _ptr(a: np.ndarray) -> int:
    return a.ctypes.data


def _mix(out, pattern, elem, count, seed, salt, std, mean, lo, threads,
         fill):
    hi = lo + len(out)
    dom = _domain(pattern, elem)
    key = _key(pattern, seed, salt)
    if count <= MIX_DIRECT_MAX:
        v = _draw(_rng(key, 3), pattern, count, dom,
                  std if pattern == "randn" else 1.0)[lo:hi]
        if elem in ("f32", "f64") or dom == np.uint8:
            if mean != 0.0:
                v = v + dom(mean)
            np.copyto(out, v, casting="unsafe")
        else:
            _narrow(out, v.copy(), elem, dom, mean)
        return
    pools = _pools(pattern, dom, key, std)
    seg = segments(count, pools.keys)
    if fill is None:
        _fill_numpy(out, lo, hi, pools, seg, elem, dom, mean)
        return
    starts, a_off, b_off, c_off, h2 = seg
    if not out.flags.c_contiguous:
        raise ValueError("mix fill: the output must be contiguous")
    rc = fill(_ptr(out), lo, hi, _PATTERN_CODE[pattern], _ELEM_CODE[elem],
              _ptr(pools.a), _ptr(pools.na), _ptr(pools.b), _ptr(pools.c),
              _ptr(starts), _ptr(a_off), _ptr(b_off), _ptr(c_off), _ptr(h2),
              len(a_off), float(mean), int(threads))
    if rc != 0:
        # The C fill refuses its arguments before it writes anything, so the numpy reference,
        # which writes the same bytes, fills instead.
        _fill_numpy(out, lo, hi, pools, seg, elem, dom, mean)


def mix_fill(out: np.ndarray, pattern: str, elem: str, count: int, *,
             seed: int, salt: int, std: float = 1.0, mean: float = 0.0,
             lo: int = 0, threads: Optional[int] = None,
             use_c: Optional[bool] = None) -> None:
    """Write elements ``[lo, lo + len(out))`` of the ``count``-element fill into
    ``out`` (storage dtype, u16 for bf16). ``use_c`` None uses the checked C path when
    loaded; False forces numpy."""
    if pattern not in MIX_PATTERNS:
        raise ValueError(f"mix fill: pattern {pattern!r} is not one of "
                         f"{list(MIX_PATTERNS)}")
    if elem not in _ELEM_CODE:
        raise ValueError(f"mix fill: unknown elem {elem!r}")
    hi = lo + len(out)
    if not 0 <= lo <= hi <= count:
        raise ValueError(f"mix fill: range [{lo}, {hi}) is outside the "
                         f"{count}-element buffer")
    if hi == lo:
        return
    if pattern != "randn":
        std, mean = 1.0, 0.0
    fill = None if use_c is False else _c_fill()
    _mix(out, pattern, elem, count, seed, salt, float(std), float(mean), lo,
         _thread_count((hi - lo) * out.itemsize, threads), fill)
