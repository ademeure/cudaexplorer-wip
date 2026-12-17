"""Per-buffer L2 page sides (``page_side``) and the chip's side hash (``side_hash``), measured on
the buffers a kernel will really use (docs/PAGE_SIDE.md).

On a two-side GPU (``rsi_core.arches.L2_SIDE_ARCHES``) the side of an address is the side of its 2
MiB page's first byte (set by the physical page, so measured per allocation) XOR the parity of the
in-page bits 4..20 under the chip's hash mask::

page = (addr - (w_base & ~(2 MiB - 1))) >> 21 side = page_side[page] ^ (__popc(addr & side_hash) &
1)

This is cuda-side-boost's model turned around: the allocation is untouched and the kernel gets a
table. Sides come from latency: an atomic runs in the L2 slice owning its address, so the near side
answers sooner. Every access is an ``atom.add 0``, which leaves bytes alone.

``ps_hash`` times offset 0 and each single-bit offset of a scratch page from one SM at a time (a
ticket queue; concurrency would measure contention): the bits whose near/far group differs from
offset 0's are the mask, which every SM must agree on. ``ps_pages`` has every SM time probe
addresses off a queue, each judged against that SM's own near and far references taken under the
same load; between 35% and 65% of the way is not judged. Several addresses per page, two passes
with the queue reversed: every judgement of a page must agree, which checks the mask on this
buffer's memory. Labels are relative to SM 0, or absolute via calibration buffers placed on the
side0 and side1 locality domains.

Anything doubtful raises :class:`PageSideRefused`, never a guess. :func:`measure` runs in the
process owning the buffers; :func:`build_probe_payload` and :func:`classify_payload_result`
measure through any run_cubin@1 boundary."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import threading
import time
import zlib
from typing import Any, Callable, Optional

from rsi_core.io import atomic_write_json

PAGE_BYTES = 2 * 1024 * 1024
# The in-page bits a side hash may use, as cuda-side-boost.
HASH_LO_BIT, HASH_HI_BIT = 4, 20
HASH_BITS = tuple(range(HASH_LO_BIT, HASH_HI_BIT + 1))
# ps_hash row: offset 0, then 1 << b per hash bit.
NOFF = 1 + len(HASH_BITS)
# One byte per smid, the sm_side map's own ceiling.
MAX_SMS = 256
# Dependent atomics per timed measurement, a multiple of 4: ptxas unrolls the loop by 4 and only
# that body makes the end clock wait for the last atomic (sm_103a SASS).
ITERS = 32
assert ITERS % 4 == 0
# So every SM hosts one.
BLOCKS_PER_SM = 8

# The sm_side map's floors (5% per SM, 15% overall): below them a group boundary is noise.
# Measured (docs/PAGE_SIDE.md): B200/B300 131-135%, H100 67%; the one-L2 RTX PRO 6000 10.9%
# with an SM at 2.6%, refused.
MIN_MARGIN = 0.15
MIN_SM_GAP = 0.05
# Judged only at x <= 0.35 (near) or x >= 0.65 (far), x = (lat - near) / (far - near). Over 4608
# judgements H100 near x reached 0.300 and far began at 0.744; B200/B300 0.19 / 0.835.
JUDGE_MARGIN = 0.15
# A reference pair closer than this (relative) is no evidence of two sides.
MIN_REF_GAP = 0.05
# Extra passes over addresses no SM judged with confidence.
RETRY_PASSES = 2

SIDE_LABELS = ("relative", "absolute")


class PageSideRefused(RuntimeError):
    """The tables cannot be built honestly; the message says why."""


KERNEL_SRC = r"""
#define PS_NOFF 18
#define PS_PAGE (2ull << 20)

// atom.add 0: executed by the L2 slice that owns p, returns the word,
// changes nothing.
__device__ __forceinline__ unsigned int ps_atom0(const unsigned int* p) {
    unsigned int v;
    asm volatile("atom.global.add.u32 %0, [%1], 0;"
                 : "=r"(v) : "l"(p) : "memory");
    return v;
}

// Cycles for `iters` dependent atomics to p. `zero` is a runtime 0:
// p += v & zero chains each atomic on the last. Two untimed warm atomics:
// ptxas schedules the clock read right after the atomic before it, and
// the second warm one cannot issue until the first (a possible DRAM miss)
// has returned, so t0 is read after the miss, never during it.
__device__ __forceinline__ unsigned int ps_lat(const unsigned int* p,
                                               unsigned int iters,
                                               unsigned int zero) {
    unsigned int v = ps_atom0(p);
    p += (v & zero);
    v = ps_atom0(p);
    p += (v & zero);
    long long t0 = clock64();
    for (unsigned int i = 0; i < iters; i++) {
        v = ps_atom0(p);
        p += (v & zero);
    }
    long long t1 = clock64();
    return (unsigned int)(t1 - t0) | (v & zero);
}

__device__ __forceinline__ unsigned int ps_smid() {
    unsigned int s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

// One block per SM, one SM at a time: lat[smid * 18 + k] for offset 0
// (k = 0) and offset 1 << (k + 3) (k = 1..17) of the 2 MiB page at or
// after page_addr. ctl[0..max_sm) claims, ctl[max_sm] ticket,
// ctl[max_sm + 1] turn.
extern "C" __global__ void ps_hash(unsigned long long page_addr,
                                   unsigned int* lat, unsigned int* ctl,
                                   unsigned int max_sm, unsigned int iters,
                                   unsigned int zero) {
    if (threadIdx.x != 0) return;
    unsigned int smid = ps_smid();
    if (smid >= max_sm) return;
    if (atomicCAS(&ctl[smid], 0u, 1u) != 0u) return;
    const unsigned int* page = (const unsigned int*)
        ((page_addr + PS_PAGE - 1ull) & ~(PS_PAGE - 1ull));
    unsigned int my = atomicAdd(&ctl[max_sm], 1u);
    while (ps_atom0(&ctl[max_sm + 1]) != my) __nanosleep(500);
    unsigned int* row = lat + smid * PS_NOFF;
    row[0] = ps_lat(page, iters, zero);
    for (int k = 1; k < PS_NOFF; k++)
        row[k] = ps_lat(page + ((1u << (k + 3)) >> 2), iters, zero);
    __threadfence();
    atomicAdd(&ctl[max_sm + 1], 1u);
}

// Every SM (one block each) times its n_refs references refs[smid*n_refs+r]
// into reflat[smid*2*n_refs + r], then takes addresses off the queue
// ctl[max_sm] (lat[j], who[j] = smid; address 0 = skip), then times its
// references again into reflat[smid*2*n_refs + n_refs + r].
// reverse = 1 walks the queue from the end. sm_parity 1 / 2 lets only the
// even / odd smids take work (0: every SM), so two passes of opposite
// parity judge every address on two different SMs. ctl[0..max_sm) claims.
extern "C" __global__ void ps_pages(const unsigned long long* addrs,
                                    unsigned int n_addrs,
                                    const unsigned long long* refs,
                                    unsigned int n_refs,
                                    unsigned int* lat, unsigned int* who,
                                    unsigned int* reflat, unsigned int* ctl,
                                    unsigned int max_sm, unsigned int reverse,
                                    unsigned int sm_parity,
                                    unsigned int iters, unsigned int zero) {
    if (threadIdx.x != 0) return;
    unsigned int smid = ps_smid();
    if (smid >= max_sm) return;
    if (sm_parity && (smid & 1u) != sm_parity - 1u) return;
    if (atomicCAS(&ctl[smid], 0u, 1u) != 0u) return;
    const unsigned long long* my_refs = refs + (size_t)smid * n_refs;
    unsigned int* rl = reflat + (size_t)smid * 2u * n_refs;
    for (unsigned int r = 0; r < n_refs; r++)
        rl[r] = ps_lat((const unsigned int*)my_refs[r], iters, zero);
    for (;;) {
        unsigned int k = atomicAdd(&ctl[max_sm], 1u);
        if (k >= n_addrs) break;
        unsigned int j = reverse ? (n_addrs - 1u - k) : k;
        unsigned long long a = addrs[j];
        if (a == 0ull) continue;
        lat[j] = ps_lat((const unsigned int*)a, iters, zero);
        who[j] = smid;
    }
    for (unsigned int r = 0; r < n_refs; r++)
        rl[n_refs + r] = ps_lat((const unsigned int*)my_refs[r], iters, zero);
}

// The plain-payload builder's address lists, computed on the GPU (a payload
// cannot run host code between launches). For page t of the buffer
// [base, base + nbytes): addrs[t*18] = its first in-buffer word, then that
// word with bit k+3 flipped (k = 1..17) when the result stays in the buffer
// and the page, else 0. refs[s*18 + r] = the aligned scratch page plus
// (offset r XOR s << 7): 18 references per SM on distinct lines.
extern "C" __global__ void ps_addrs(unsigned long long base,
                                    unsigned long long nbytes,
                                    unsigned long long scratch,
                                    unsigned long long* addrs,
                                    unsigned int max_pages,
                                    unsigned long long* refs,
                                    unsigned int max_sm) {
    unsigned int t = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long end = base + nbytes;
    unsigned long long page0 = base & ~(PS_PAGE - 1ull);
    unsigned long long n_pages = ((end - 1ull) >> 21) - (base >> 21) + 1ull;
    if (t < max_pages) {
        unsigned long long* row = addrs + (size_t)t * PS_NOFF;
        for (int k = 0; k < PS_NOFF; k++) row[k] = 0ull;
        if (t < n_pages) {
            unsigned long long lo = page0 + (unsigned long long)t * PS_PAGE;
            unsigned long long hi = lo + PS_PAGE;
            if (lo < base) lo = base;
            if (hi > end) hi = end;
            unsigned long long a = (lo + 3ull) & ~3ull;
            if (a + 4ull <= hi) {
                row[0] = a;
                for (int k = 1; k < PS_NOFF; k++) {
                    unsigned long long b = a ^ (1ull << (k + 3));
                    if (b >= lo && b + 4ull <= hi) row[k] = b;
                }
            }
        }
    }
    if (t < max_sm) {
        unsigned long long page = (scratch + PS_PAGE - 1ull) & ~(PS_PAGE - 1ull);
        for (int r = 0; r < PS_NOFF; r++) {
            unsigned long long off = r ? (1ull << (r + 3)) : 0ull;
            refs[(size_t)t * PS_NOFF + r] = page + (off ^ ((unsigned long long)t << 7));
        }
    }
}
"""

KERNEL_FUNCS = ("ps_hash", "ps_pages", "ps_addrs")


def table_len(nbytes: int) -> int:
    """The ``page_side`` length for ``nbytes``: the most 2 MiB pages it can touch at any
    alignment (fixed before allocation). Bytes past the spanned pages are 0xFF, no side."""
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 1:
        raise ValueError(f"page_side: the target buffer needs >= 1 byte, "
                         f"got {nbytes!r}")
    return (nbytes + 2 * PAGE_BYTES - 2) // PAGE_BYTES


def pages_spanned(base: int, nbytes: int) -> int:
    return ((base + nbytes - 1) >> 21) - (base >> 21) + 1


def parity(x: int) -> int:
    return bin(x).count("1") & 1


def mask_hex(mask: int) -> str:
    return f"0x{mask:X}"


def side_of(addr: int, page_byte: int, mask: int) -> int:
    """The kernel formula, for tests and docs."""
    return page_byte ^ parity(addr & mask)


def classify_hash(lat: list, num_sms: int) -> dict:
    """``ps_hash`` latencies (``MAX_SMS`` rows of ``NOFF``) -> the mask, each SM's relative side
    and the margins. Refuses an unsampled SM, a weak gap or disagreeing SMs."""
    if not isinstance(num_sms, int) or not 1 <= num_sms <= MAX_SMS:
        raise PageSideRefused(f"{num_sms!r} SMs do not fit the per-SM tables")
    rows = len(lat) // NOFF
    if rows < num_sms:
        raise PageSideRefused(
            f"the hash probe returned {rows} SM rows for {num_sms} SMs")
    masks, near0, gaps, margins = [], [], [], []
    near_mean, far_mean = [], []
    unsampled = []
    for s in range(num_sms):
        v = [int(x) for x in lat[s * NOFF:(s + 1) * NOFF]]
        if any(x == 0 for x in v):
            unsampled.append(s)
            continue
        order = sorted(range(NOFF), key=lambda k: v[k])
        vs = [v[k] for k in order]
        cut = max(range(NOFF - 1), key=lambda i: vs[i + 1] - vs[i])
        low = set(order[:cut + 1])
        lo_vals = [v[k] for k in range(NOFF) if k in low]
        hi_vals = [v[k] for k in range(NOFF) if k not in low]
        lo_mean = sum(lo_vals) / len(lo_vals)
        hi_mean = sum(hi_vals) / len(hi_vals)
        gaps.append((min(hi_vals) - max(lo_vals)) / lo_mean)
        margins.append(hi_mean / lo_mean - 1.0)
        near_mean.append(lo_mean)
        far_mean.append(hi_mean)
        z = 0 in low
        near0.append(z)
        m = 0
        for k in range(1, NOFF):
            if (k in low) != z:
                m |= 1 << HASH_BITS[k - 1]
        masks.append(m)
    if unsampled:
        raise PageSideRefused(
            f"{len(unsampled)} of {num_sms} SMs got no hash-probe block "
            f"(smids {unsampled[:8]}...): the hash is SM-invariant only if "
            "every SM says so")
    agg = (sum(far_mean) / len(far_mean)) / (sum(near_mean) / len(near_mean)) - 1
    diag = {
        "num_sms": num_sms,
        "margin": round(agg, 4),
        "min_sm_gap": round(min(gaps), 4),
        "mean_near_cycles": round(sum(near_mean) / len(near_mean) / ITERS, 1),
        "mean_far_cycles": round(sum(far_mean) / len(far_mean) / ITERS, 1),
    }
    if agg < MIN_MARGIN or min(gaps) < MIN_SM_GAP:
        raise PageSideRefused(
            f"no clear second L2 side: near/far margin {agg:.1%} (floor "
            f"{MIN_MARGIN:.0%}), worst SM gap {min(gaps):.1%} (floor "
            f"{MIN_SM_GAP:.0%}) over offsets 0 and 1<<4..1<<20 of one page "
            f"(near {diag['mean_near_cycles']} vs far "
            f"{diag['mean_far_cycles']} cycles per atomic) — a group "
            "boundary that close is noise")
    distinct = sorted(set(masks))
    if len(distinct) != 1:
        counts = {mask_hex(m): masks.count(m) for m in distinct}
        raise PageSideRefused(
            f"the SMs disagree on the side hash ({counts}): the hash is one "
            "value per chip, so a split means the probe misjudged some SMs")
    mask = distinct[0]
    # The split leaves both groups non-empty, so the mask is nonzero.
    sm_side = [0 if near0[s] == near0[0] else 1 for s in range(num_sms)]
    diag.update({"sm_side0": sm_side.count(0), "sm_side1": sm_side.count(1)})
    return {"mask": mask, "sm_side": sm_side,
            # SM 0 is 0.
            "offset0_side": 0 if near0[0] else 1,
            "diag": diag}


def judge(lat: int, near: float, far: float, sm_side: int):
    """One probe latency against its SM's references -> ``(side, confidence)``; side None
    inside the JUDGE_MARGIN band."""
    span = far - near
    x = (lat - near) / span
    conf = abs(x - 0.5)
    if conf < JUDGE_MARGIN:
        return None, conf
    return (sm_side if x < 0.5 else 1 - sm_side), conf


def ref_pairs(reflat: list, n_refs: int, num_sms: int, ref_sides) -> dict:
    """Per SM (near, far) from the ``ps_pages`` reference timings. ``ref_sides(s, r)`` is a
    reference's relative side, or None when only the pair's order is known (faster is near)."""
    out = {}
    for s in range(num_sms):
        row = reflat[s * 2 * n_refs:(s + 1) * 2 * n_refs]
        if len(row) < 2 * n_refs or any(int(x) == 0 for x in row):
            continue
        vals = [(int(row[r]) + int(row[n_refs + r])) / 2.0
                for r in range(n_refs)]
        out[s] = vals
    return out


def classify_pages(probes: list, measurements: list, *, mask: int,
                   sm_side: list, refs: dict) -> dict:
    """Probe judgements -> one byte per page. ``probes``: ``[(page_index, page_base, addr)]``;
    ``measurements``: ``[(probe_index, lat, smid)]``; ``refs``: ``{smid: (near, far)}``. Refuses
    an address with under two confident judgements, disagreeing judgements, or a page whose
    probes disagree under the mask. Votes count per physical SM (``smid % MAX_SMS``)."""
    by_probe: dict = {}
    min_conf = 1.0
    for pi, lat, smid in measurements:
        pair = refs.get(smid)
        if pair is None:
            continue
        near, far = pair
        side, conf = judge(lat, near, far, sm_side[smid])
        by_probe.setdefault(pi, []).append((side, conf, smid))
        if side is not None:
            min_conf = min(min_conf, conf)
    pages: dict = {}
    unjudged = []
    for pi, (page, page_base, addr) in enumerate(probes):
        votes = [v for v in by_probe.get(pi, []) if v[0] is not None]
        sides = {v[0] for v in votes}
        if len(sides) > 1:
            raise PageSideRefused(
                f"page {page} address +0x{addr - page_base:X}: confident "
                f"judgements disagree ({[(v[0], v[2]) for v in votes]} as "
                "(side, smid)) — the probe cannot tell this address's side")
        if len({v[2] % MAX_SMS for v in votes}) < 2:
            # Two different SMs: one SM twice is one view.
            unjudged.append(pi)
            continue
        byte = votes[0][0] ^ parity((addr - page_base) & mask)
        pages.setdefault(page, set()).add(byte)
    if unjudged:
        return {"unjudged": unjudged}
    for page, got in sorted(pages.items()):
        if len(got) != 1:
            raise PageSideRefused(
                f"page {page}: its probe addresses disagree under the side "
                f"hash {mask_hex(mask)} — this memory does not follow the "
                "chip's hash (memory placed on one locality domain sits "
                "wholly on one side; its every byte is that side)")
    return {"pages": {p: next(iter(v)) for p, v in pages.items()},
            "min_confidence": round(min_conf, 4)}


def probe_addresses(base: int, nbytes: int, mask: int) -> list:
    """``[(page_index, page_base, addr)]``: per page its first in-buffer word, and that
    word with a mask bit and a non-mask bit (>= 12) flipped where they fit, the bits
    rotating per page. When none fits but both parities do, the first word of the other
    parity, or memory ignoring the hash would pass unchecked. A page with under 4 aligned
    bytes in the buffer is refused."""
    mbits = [b for b in HASH_BITS if mask >> b & 1]
    nbits = [b for b in HASH_BITS if b >= 12 and not mask >> b & 1]
    end = base + nbytes
    page0 = base & ~(PAGE_BYTES - 1)
    out = []
    for i in range(pages_spanned(base, nbytes)):
        lo = page0 + i * PAGE_BYTES
        hi = lo + PAGE_BYTES
        pb = lo
        lo, hi = max(lo, base), min(hi, end)
        a = (lo + 3) & ~3
        if a + 4 > hi:
            raise PageSideRefused(
                f"page {i} holds fewer than 4 aligned bytes of the buffer: "
                "no atomic can probe it")
        out.append((i, pb, a))
        flipped = False
        for bits, is_mask in ((mbits, True), (nbits, False)):
            for j in range(len(bits)):
                b = bits[(i + j) % len(bits)]
                c = a ^ (1 << b)
                if lo <= c and c + 4 <= hi:
                    out.append((i, pb, c))
                    flipped = flipped or is_mask
                    break
        if not flipped and mask:
            # Parity is constant on aligned blocks of the mask's lowest bit.
            step = mask & -mask
            c = (a | (step - 1)) + 1
            while c + 4 <= hi:
                if parity(c & mask) != parity(a & mask):
                    out.append((i, pb, c))
                    break
                c += step
    return out


# Per-chip record, keyed by GPU UUID, never the product name.

_CACHE_ENV = "KBOX_SIDE_HASH_CACHE"
_mem_cache: dict = {}
_mem_lock = threading.Lock()


def _cache_dir() -> Optional[str]:
    raw = os.environ.get(_CACHE_ENV)
    if raw is not None:
        raw = raw.strip()
        return None if raw in ("", "0", "off", "none") else raw
    home = os.path.expanduser("~")
    return os.path.join(home, ".cache", "kernelbox", "side_hash")


def _cache_path(uuid: str) -> Optional[str]:
    d = _cache_dir()
    if d is None:
        return None
    safe = "".join(c for c in uuid if c.isalnum() or c in "-_")
    return os.path.join(d, f"{safe}.json") if safe else None


def recorded(uuid: str) -> Optional[dict]:
    """The chip's recorded hash, or None: this process first, then disk."""
    with _mem_lock:
        hit = _mem_cache.get(uuid)
    if hit is not None:
        return dict(hit, source="process")
    path = _cache_path(uuid)
    if path and os.path.exists(path):
        try:
            with open(path) as fh:
                rec = json.load(fh)
            if rec.get("uuid") == uuid and isinstance(rec.get("mask"), int):
                return dict(rec, source="disk")
        except (OSError, ValueError):
            return None
    return None


def record(uuid: str, rec: dict) -> None:
    rec = dict(rec, uuid=uuid)
    with _mem_lock:
        _mem_cache[uuid] = rec
    path = _cache_path(uuid)
    if not path:
        return
    try:
        atomic_write_json(path, rec, sort_keys=True, fsync=False, mkdir=True)
    except OSError:
        pass  # a cross-check, never a reason to fail a run


def forget(uuid: str) -> None:
    with _mem_lock:
        _mem_cache.pop(uuid, None)
    path = _cache_path(uuid)
    if path:
        try:
            os.remove(path)
        except OSError:
            pass


def check_mask(mask: int, *, uuid: str, device_name, total_mem) -> dict:
    """The measured mask against the known table and this chip's record -> provenance fields; a
    mismatch refuses naming both."""
    from rsi_core.arches import known_side_hash
    known = known_side_hash(device_name, total_mem)
    out = {"known_side_hash": None, "known_source": None}
    if known is not None:
        out["known_side_hash"] = mask_hex(known["mask"])
        out["known_source"] = known["source"]
        if known["mask"] != mask:
            raise PageSideRefused(
                f"measured side hash {mask_hex(mask)} on {device_name!r}, "
                f"but its known mask is {mask_hex(known['mask'])} "
                f"({known['source']}): one of the two is wrong, so neither "
                "is used")
    prev = recorded(uuid)
    if prev is not None and prev["mask"] != mask:
        forget(uuid)
        raise PageSideRefused(
            f"measured side hash {mask_hex(mask)} on chip {uuid}, which "
            f"recorded {mask_hex(prev['mask'])} before ({prev.get('source')}"
            f", {prev.get('measured_utc')}): the record is dropped so the "
            "next run measures afresh, and this run is refused")
    out["chip_record"] = "agrees" if prev is not None else "new"
    return out


class _CudaProbe:
    """Compiles the probe once per process and context and runs it on the
    current context's device pointers."""

    _lock = threading.Lock()
    _modules: dict = {}

    def __init__(self, torch):
        from cuda.bindings import driver as cu
        from . import vmm
        self.torch = torch
        self.cu = cu
        self.vmm = vmm
        self.device = vmm.ensure_context()
        err, ctx = cu.cuCtxGetCurrent()
        vmm._check(err, "cuCtxGetCurrent")
        key = int(ctx)
        with self._lock:
            mod = self._modules.get(key)
            if mod is None:
                from .nvrtc import _compile_to_cubin
                # internal probe, integer-only (atomics, clocks): any math switch leaves its
                # cubin byte-identical, so it passes none and keeps its NVRTC cache entries
                code, _is_cubin = _compile_to_cubin(KERNEL_SRC, "ps_hash", math_flags=[])
                err, mod = cu.cuModuleLoadData(code)
                vmm._check(err, "cuModuleLoadData(pageside)")
                self._modules[key] = mod
        self.funcs = {}
        for name in KERNEL_FUNCS:
            err, fn = cu.cuModuleGetFunction(mod, name.encode())
            vmm._check(err, f"cuModuleGetFunction({name})")
            self.funcs[name] = fn

    def uuid(self) -> str:
        """The device UUID, spelled like torch's ``cudaDeviceProp.uuid`` (8-4-4-4-12 hex)."""
        cu = self.cu
        err, u = cu.cuDeviceGetUuid(self.device)
        self.vmm._check(err, "cuDeviceGetUuid")
        h = bytes(u.bytes).hex()
        return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"

    def domain_of(self, ptr: int):
        """The locality domain a buffer was placed on (CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL,
        22), -1 for one that is not localized, or None where the driver cannot say."""
        from .locality import pointer_domain
        err, ordinal = pointer_domain(ptr, LOCALITY_DOMAIN_ORDINAL)
        return ordinal if err == 0 else None

    def num_sms(self) -> int:
        cu = self.cu
        err, n = cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            self.device)
        self.vmm._check(err, "cuDeviceGetAttribute(SM count)")
        return int(n)

    def page(self):
        """One cuMemCreate 2 MiB page at a 2 MiB-aligned address -> ``(addr, free)``."""
        cu, vmm = self.cu, self.vmm
        prop = vmm._alloc_prop(self.device)
        err, handle = cu.cuMemCreate(PAGE_BYTES, prop, 0)
        vmm._check(err, "cuMemCreate(pageside scratch)")
        err, va = cu.cuMemAddressReserve(PAGE_BYTES, PAGE_BYTES, 0, 0)
        if int(err):
            cu.cuMemRelease(handle)
            vmm._check(err, "cuMemAddressReserve(pageside scratch)")
        err, = cu.cuMemMap(va, PAGE_BYTES, 0, handle, 0)
        if int(err):
            cu.cuMemAddressFree(va, PAGE_BYTES)
            cu.cuMemRelease(handle)
            vmm._check(err, "cuMemMap(pageside scratch)")
        desc = cu.CUmemAccessDesc()
        desc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        desc.location.id = int(self.device)
        desc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        err, = cu.cuMemSetAccess(va, PAGE_BYTES, [desc], 1)

        def free():
            cu.cuMemUnmap(va, PAGE_BYTES)
            cu.cuMemAddressFree(va, PAGE_BYTES)
            cu.cuMemRelease(handle)
        if int(err):
            free()
            vmm._check(err, "cuMemSetAccess(pageside scratch)")
        return int(va), free

    def zeros(self, n: int, dtype=None):
        return self.torch.zeros(max(1, n), dtype=dtype or self.torch.int32,
                                device="cuda")

    def u64(self, values: list):
        t = self.torch.tensor([int(v) for v in values] or [0],
                              dtype=self.torch.int64)
        return t.to("cuda")

    def launch(self, name: str, grid: int, block: int, args: list) -> None:
        import ctypes
        cu = self.cu
        vals, types = [], []
        for kind, v in args:
            vals.append(int(v))
            types.append(ctypes.c_uint64 if kind == "u64" else ctypes.c_uint32)
        err, = cu.cuLaunchKernel(self.funcs[name], grid, 1, 1, block, 1, 1,
                                 0, 0, (tuple(vals), tuple(types)), 0)
        self.vmm._check(err, f"cuLaunchKernel({name})")
        err, = cu.cuCtxSynchronize()
        self.vmm._check(err, f"pageside {name}")


def _u32_list(t) -> list:
    return [int(x) & 0xFFFFFFFF for x in t.cpu().tolist()]


def _hash_on(probe, page: int, num_sms: int) -> dict:
    lat = probe.zeros(MAX_SMS * NOFF)
    ctl = probe.zeros(MAX_SMS + 4)
    probe.launch("ps_hash", BLOCKS_PER_SM * num_sms, 32,
                 [("u64", page), ("u64", lat.data_ptr()),
                  ("u64", ctl.data_ptr()), ("u32", MAX_SMS),
                  ("u32", ITERS), ("u32", 0)])
    return classify_hash(_u32_list(lat), num_sms)


def _refs_for(page: int) -> list:
    """The 18 references per SM: offset 0 and each single bit, XOR the SM's own line (s << 7)."""
    return [page + o for o in payload_refs(0)]


def _passes(probe, addrs: list, refs: list, n_refs: int, num_sms: int,
            n_passes: int, first: int = 0) -> tuple:
    """Run ``ps_pages`` ``n_passes`` times -> ``(measurements, reflat lists)``; alternate passes
    walk the queue in opposite directions on even and odd SMs, so two SMs judge each address."""
    a_t = probe.u64(addrs)
    r_t = probe.u64(refs)
    meas, reflats = [], []
    for p in range(n_passes):
        lat = probe.zeros(len(addrs))
        who = probe.zeros(len(addrs))
        rl = probe.zeros(MAX_SMS * 2 * n_refs)
        ctl = probe.zeros(MAX_SMS + 4)
        probe.launch("ps_pages", BLOCKS_PER_SM * num_sms, 32,
                     [("u64", a_t.data_ptr()), ("u32", len(addrs)),
                      ("u64", r_t.data_ptr()), ("u32", n_refs),
                      ("u64", lat.data_ptr()), ("u64", who.data_ptr()),
                      ("u64", rl.data_ptr()), ("u64", ctl.data_ptr()),
                      ("u32", MAX_SMS), ("u32", (first + p) & 1),
                      ("u32", 1 + ((first + p) & 1)),
                      ("u32", ITERS), ("u32", 0)])
        lats, whos = _u32_list(lat), _u32_list(who)
        meas.append([(i, lats[i], whos[i]) for i in range(len(addrs))
                     if addrs[i] and lats[i]])
        reflats.append(_u32_list(rl))
    return meas, reflats


def _pair_refs(reflat: list, num_sms: int, mask: int) -> dict:
    """Reference rows -> {smid: (near, far)}: the mean of each ``offset & mask`` parity group,
    the faster being near. A pair closer than MIN_REF_GAP leaves that SM unjudged."""
    offs = payload_refs(0)
    out = {}
    for s, vals in ref_pairs(reflat, NOFF, num_sms, None).items():
        grp = ([], [])
        for r, v in enumerate(vals):
            grp[parity(offs[s * NOFF + r] & mask)].append(v)
        if not grp[0] or not grp[1]:
            continue
        a, b = sum(grp[0]) / len(grp[0]), sum(grp[1]) / len(grp[1])
        near, far = min(a, b), max(a, b)
        if near > 0 and (far - near) / near >= MIN_REF_GAP:
            out[s] = (near, far)
    return out


def _tables(probe, targets: list, *, mask: int, sm_side: list,
            num_sms: int, page: int) -> tuple:
    """Every target's probes measured and judged -> ``(per-target {page: byte}, diag)``."""
    probes, owner = [], []
    for ti, (base, nbytes) in enumerate(targets):
        for pr in probe_addresses(base, nbytes, mask):
            probes.append(pr)
            owner.append(ti)
    refs = _refs_for(page)
    addrs = [a for (_p, _pb, a) in probes]
    meas_lists, reflats = _passes(probe, addrs, refs, NOFF, num_sms, 2)
    measurements, ref_by_pass = [], []
    for ml, rl in zip(meas_lists, reflats):
        pairs = _pair_refs(rl, num_sms, mask)
        ref_by_pass.append(pairs)
        measurements.append((ml, pairs))
    retries = 0
    while True:
        flat, merged_refs = [], {}
        # Each pass is judged against its own references: tag smids with the pass.
        ext_side, tag = [], 0
        for ml, pairs in measurements:
            for s, pr in pairs.items():
                merged_refs[tag * MAX_SMS + s] = pr
            for (i, lat, smid) in ml:
                flat.append((i, lat, tag * MAX_SMS + smid))
            tag += 1
        ext_side = [sm_side[s % MAX_SMS] if s % MAX_SMS < num_sms else 0
                    for s in range(tag * MAX_SMS)]
        # Classify on global page ids (target, page).
        gprobes = [((owner[k], p), pb, a)
                   for k, (p, pb, a) in enumerate(probes)]
        res = classify_pages(gprobes, flat, mask=mask, sm_side=ext_side,
                             refs=merged_refs)
        if "pages" in res:
            break
        if retries >= RETRY_PASSES:
            bad = res["unjudged"]
            raise PageSideRefused(
                f"{len(bad)} probe address(es) got fewer than two confident "
                f"judgements after {2 + retries} passes (|x - 0.5| >= "
                f"{JUDGE_MARGIN} between the SM's near and far references); "
                f"first: page {gprobes[bad[0]][0][1]} of "
                f"target {gprobes[bad[0]][0][0]}")
        retries += 1
        again = set(res["unjudged"])
        sub = [addrs[i] if i in again else 0 for i in range(len(addrs))]
        ml, rl = _passes(probe, sub, refs, NOFF, num_sms, 1,
                         first=2 + retries - 1)
        pairs = _pair_refs(rl[0], num_sms, mask)
        ref_by_pass.append(pairs)
        measurements.append((ml[0], pairs))
    per_target = [dict() for _ in targets]
    for (ti, p), byte in res["pages"].items():
        per_target[ti][p] = byte
    gaps = [(f - n) / n for pairs in ref_by_pass for (n, f) in pairs.values()]
    diag = {"probes": len(probes), "passes": 2 + retries,
            "min_confidence": res["min_confidence"],
            "min_ref_gap": round(min(gaps), 4) if gaps else None,
            "judged_sms": min(len(p) for p in ref_by_pass)}
    return per_target, diag


def _calibrate(probe, placed: dict, *, mask: int, sm_side: list,
               num_sms: int, page: int) -> dict:
    """Relative -> absolute labels from side0- and side1-placed buffers: each must read one
    relative side, and the two must differ."""
    rel = {}
    for name in ("side0", "side1"):
        base, nbytes = placed[name]
        addrs = [base + o for o in (0, 1 << 12, 1 << 16, 1 << 20)
                 if o + 4 <= nbytes]
        probes = [(("cal", name), base & ~(PAGE_BYTES - 1), a) for a in addrs]
        meas, reflats = _passes(probe, addrs, _refs_for(page), NOFF,
                                num_sms, 2)
        flat, refs = [], {}
        for t, (ml, rl) in enumerate(zip(meas, reflats)):
            for s, pr in _pair_refs(rl, num_sms, mask).items():
                refs[t * MAX_SMS + s] = pr
            flat += [(i, lat, t * MAX_SMS + smid) for (i, lat, smid) in ml]
        ext = [sm_side[s % MAX_SMS] if s % MAX_SMS < num_sms else 0
               for s in range(2 * MAX_SMS)]
        # Placed memory sits on one side: raw sides, no hash parity.
        sides = set()
        for pi in range(len(probes)):
            votes = [judge(lat, *refs[smid], ext[smid])[0]
                     for (i, lat, smid) in flat if i == pi and smid in refs]
            votes = [v for v in votes if v is not None]
            if len(votes) < 2 or len(set(votes)) != 1:
                raise PageSideRefused(
                    f"calibration: the {name}-placed buffer's probe "
                    f"{pi} got no unanimous confident side ({votes})")
            sides.add(votes[0])
        if len(sides) != 1:
            raise PageSideRefused(
                f"calibration: the {name}-placed buffer reads both relative "
                "sides — it is not wholly on one side, so it cannot name one")
        rel[name] = sides.pop()
    if rel["side0"] == rel["side1"]:
        raise PageSideRefused(
            "calibration: the side0- and side1-placed buffers read the same "
            f"relative side ({rel['side0']}) — placement is not physical")
    return {"flip": rel["side0"], "relative_of_side0": rel["side0"]}


# CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL (cuda.h 13.4)
LOCALITY_DOMAIN_ORDINAL = 22


def _refuse_placed_targets(probe, targets: list) -> None:
    """Refuse a buffer placed on one locality domain by name, before any probe: all of it lives
    on that domain's side, so the side hash does not describe its pages. A driver that cannot say
    leaves it to the hash check, which refuses such pages as disagreeing."""
    domain_of = getattr(probe, "domain_of", None)
    for ti, (base, _nbytes) in enumerate(targets if domain_of else ()):
        ordinal = domain_of(base)
        if ordinal is not None and ordinal >= 0:
            raise PageSideRefused(
                f"target {ti} is placed on locality domain {ordinal} "
                "(CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL), so every byte of it is on that "
                "domain's side and the side hash does not describe its pages (page_side_placed). "
                "The run's placement echo already says its side; take the page_side fill off a "
                "placed buffer, or take the placement off")


def measure(torch, *, targets: list, want_hash: bool, uuid: str,
            device_name, sm_arch, total_mem=None, calibration=None,
            probe=None) -> dict:
    """Measure in this process on ``targets`` (``[(device_ptr, nbytes)]``) -> ``{"mask",
    "tables", "sm_side", "side_labels", "provenance"}``. ``calibration`` holds ``side0``/``side1``
    buffers placed on the two locality domains of a B200 or B300, or None; ``probe`` is the GPU
    seam."""
    from rsi_core.arches import l2_sides_refusal
    why = l2_sides_refusal(sm_arch, gpu=device_name)
    if why is not None:
        raise PageSideRefused(why)
    if not uuid:
        raise PageSideRefused("the GPU has no UUID: a side hash is recorded "
                              "per chip, and an unnamed chip cannot be named")
    t0 = time.monotonic()
    probe = probe or _CudaProbe(torch)
    chip = probe.uuid()
    if str(chip).removeprefix("GPU-") != str(uuid).removeprefix("GPU-"):
        raise PageSideRefused(
            f"the probe runs on chip {chip}, the run reports chip {uuid}: "
            "the tables would describe another board's memory")
    _refuse_placed_targets(probe, targets)
    num_sms = probe.num_sms()
    if num_sms > MAX_SMS:
        raise PageSideRefused(f"{num_sms} SMs exceed the {MAX_SMS}-entry "
                              "per-SM tables")
    timings = {"setup_s": round(time.monotonic() - t0, 4)}
    page, free = probe.page()
    try:
        t1 = time.monotonic()
        with _mem_lock:
            hot = _mem_cache.get(uuid)
        if hot is not None and hot.get("num_sms") == num_sms:
            fit = {"mask": hot["mask"], "sm_side": list(hot["sm_side"]),
                   "diag": dict(hot["diag"])}
            hash_source = "process"
            checks = {"known_side_hash": hot.get("known_side_hash"),
                      "known_source": hot.get("known_source"),
                      "chip_record": "agrees"}
        else:
            fit = _hash_on(probe, page, num_sms)
            hash_source = "measured"
            checks = check_mask(fit["mask"], uuid=uuid,
                                device_name=device_name, total_mem=total_mem)
            record(uuid, {"mask": fit["mask"], "sm_side": fit["sm_side"],
                          "num_sms": num_sms, "diag": fit["diag"],
                          "device_name": device_name,
                          "known_side_hash": checks["known_side_hash"],
                          "known_source": checks["known_source"],
                          "measured_utc": time.strftime(
                              "%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        timings["hash_s"] = round(time.monotonic() - t1, 4)
        mask, sm_side = fit["mask"], fit["sm_side"]
        tables, tdiag = [], None
        if targets:
            t2 = time.monotonic()
            per_target, tdiag = _tables(probe, targets, mask=mask,
                                        sm_side=sm_side, num_sms=num_sms,
                                        page=page)
            timings["pages_s"] = round(time.monotonic() - t2, 4)
            for (base, nbytes), got in zip(targets, per_target):
                n = pages_spanned(base, nbytes)
                tables.append(bytes(got[i] for i in range(n)))
        labels, cal = "relative", None
        if calibration is not None:
            t3 = time.monotonic()
            cal = _calibrate(probe, calibration, mask=mask, sm_side=sm_side,
                             num_sms=num_sms, page=page)
            timings["calibration_s"] = round(time.monotonic() - t3, 4)
            if cal["flip"]:
                tables = [bytes(b ^ 1 for b in t) for t in tables]
                sm_side = [s ^ 1 for s in sm_side]
            labels = "absolute"
    finally:
        free()
    timings["total_s"] = round(time.monotonic() - t0, 4)
    margins = {"hash_margin": fit["diag"]["margin"],
               "hash_min_sm_gap": fit["diag"]["min_sm_gap"],
               "near_cycles": fit["diag"]["mean_near_cycles"],
               "far_cycles": fit["diag"]["mean_far_cycles"],
               "floors": {"margin": MIN_MARGIN, "sm_gap": MIN_SM_GAP,
                          "judge_margin": JUDGE_MARGIN,
                          "ref_gap": MIN_REF_GAP}}
    if tdiag is not None:
        margins.update({"page_min_confidence": tdiag["min_confidence"],
                        "page_min_ref_gap": tdiag["min_ref_gap"]})
    prov = {
        "kind": "page_side@1",
        "uuid": uuid, "device_name": device_name, "sm_arch": sm_arch,
        "side_hash": mask_hex(mask), "hash_source": hash_source,
        **checks,
        "side_labels": labels, "calibration": cal,
        "num_sms": num_sms,
        "sm_side": "".join(str(s) for s in sm_side),
        "margins": margins,
        "probe": ({"probes": tdiag["probes"], "passes": tdiag["passes"],
                   "judged_sms": tdiag["judged_sms"]} if tdiag else None),
        "timings": timings,
    }
    return {"mask": mask, "tables": tables, "sm_side": sm_side,
            "side_labels": labels, "provenance": prov}


def check_run_outputs(outputs: list) -> list:
    """The evaluator's table gates on a payload's ``outputs`` without a GPU -> ``[(i, fill,
    ("output", j) | None, target_bytes | None)]``, else ValueError in its words. Output targets
    only: input sizes are known only to the evaluator."""
    import torch
    from ._spec_parse import _parse_output_spec
    from . import _page_side_run
    from .one_off_run import _normalize_outputs
    norm = _normalize_outputs(outputs)
    items = _page_side_run.plan(norm, [])
    if any(t is not None and t[0] == "input" for _i, _f, t in items):
        raise ValueError("check_run_outputs checks output targets only")
    os_ = [_parse_output_spec(o["spec"], torch.float32, 1) for o in norm]
    return _page_side_run.check_layout(torch, items, norm, os_, [])


def check_profile_buffers(buffers: list) -> list:
    """ncu_profile@1's checks of ``buffers`` -> the seed echoes the worker will report; no GPU."""
    from .ncu_run import _parse_buffers
    _bufs, seeds = _parse_buffers({"buffers": buffers})
    return seeds


def pad_table(table: bytes, length: int) -> bytes:
    """Pad a measured table with 0xFF to ``table_len``."""
    if len(table) > length:
        raise PageSideRefused(f"{len(table)} pages do not fit a "
                              f"{length}-byte page_side buffer")
    return bytes(table) + b"\xff" * (length - len(table))


def hash_bytes(mask: int) -> bytes:
    return struct.pack("<I", mask)


# Plain-payload measurement through any run_cubin@1 boundary.

P_SCRATCH, P_TARGET, P_HASHLAT, P_HASHCTL, P_ADDRS, P_REFS = range(6)
# Per pass p (0, 1): lat, who, reflat, ctl at 6 + 4 * p + k.
P_PASS0 = 6


def build_probe_payload(*, target_bytes: int, num_sms: int,
                        target_place: Optional[str] = None) -> dict:
    """A run_cubin@1 payload measuring the hash and a ``target_bytes`` scratch buffer's table
    twice (queue forward, then reversed) with the evaluator's kernels; read it with
    :func:`classify_payload_result`."""
    max_pages = table_len(target_bytes)
    n_addr = max_pages * NOFF
    u32 = lambda v: {"scalar": "uint32", "value": int(v)}       # noqa: E731
    u64 = lambda v: {"scalar": "uint64", "value": int(v)}       # noqa: E731
    out = lambda idx: {"ptr": "output", "idx": idx}              # noqa: E731
    none = {"return": {"mode": "none"}}

    def inline(nbytes):
        return {"return": {"mode": "inline", "max_bytes": nbytes}}

    outputs = [
        # 4 MiB holds one whole aligned page at any base.
        dict(spec=f"uint8;n={2 * PAGE_BYTES}", **none),
        dict(spec=f"uint8;n={target_bytes}", **none),
        dict(spec=f"uint32;n={MAX_SMS * NOFF}", **inline(4 * MAX_SMS * NOFF)),
        dict(spec=f"uint32;n={MAX_SMS + 4}", **none),
        dict(spec=f"int64;n={n_addr}", **inline(8 * n_addr)),
        dict(spec=f"int64;n={MAX_SMS * NOFF}", **none),
    ]
    for _ in range(2):
        outputs += [
            dict(spec=f"uint32;n={n_addr}", **inline(4 * n_addr)),
            dict(spec=f"uint32;n={n_addr}", **inline(4 * n_addr)),
            dict(spec=f"uint32;n={MAX_SMS * 2 * NOFF}",
                 **inline(4 * MAX_SMS * 2 * NOFF)),
            dict(spec=f"uint32;n={MAX_SMS + 4}", **none),
        ]
    if target_place:
        outputs[P_TARGET]["place"] = target_place
    grid = [BLOCKS_PER_SM * num_sms]
    steps = [
        {"kernel": 2, "grid": [(max(max_pages, MAX_SMS) + 63) // 64],
         "block": [64], "clear_outputs": False,
         "params": [out(P_TARGET), u64(target_bytes), out(P_SCRATCH),
                    out(P_ADDRS), u32(max_pages), out(P_REFS), u32(MAX_SMS)]},
        {"kernel": 0, "grid": grid, "block": [32], "clear_outputs": False,
         "params": [out(P_SCRATCH), out(P_HASHLAT), out(P_HASHCTL),
                    u32(MAX_SMS), u32(ITERS), u32(0)]},
    ]
    for p in range(2):
        b = P_PASS0 + 4 * p
        steps.append(
            {"kernel": 1, "grid": grid, "block": [32], "clear_outputs": False,
             "params": [out(P_ADDRS), u32(n_addr), out(P_REFS), u32(NOFF),
                        out(b), out(b + 1), out(b + 2), out(b + 3),
                        u32(MAX_SMS), u32(p), u32(1 + p), u32(ITERS),
                        u32(0)]})
    payload = {
        # Kernel i is (source[i], func_names[i]).
        "kernel_source": [KERNEL_SRC] * 3,
        "func_names": list(KERNEL_FUNCS),
        "eval_timeout_s": 30,
        "outputs": outputs,
        "plan": {"steps": steps},
    }
    return payload


def _out_bytes(res: dict, idx: int) -> bytes:
    o = res["outputs"][idx]
    data = o.get("data") or o.get("data_b64")
    if data is None:
        raise PageSideRefused(f"probe output {idx} came back without bytes "
                              f"({ {k: v for k, v in o.items() if k != 'head'} })")
    blob = base64.b64decode(data)
    if o.get("encoding", "zlib+b64") == "zlib+b64":
        blob = zlib.decompress(blob)
    if o.get("truncated"):
        raise PageSideRefused(f"probe output {idx} was truncated")
    return blob


def _u32s(b: bytes) -> list:
    return list(struct.unpack(f"<{len(b) // 4}I", b[:len(b) // 4 * 4]))


def _u64s(b: bytes) -> list:
    return list(struct.unpack(f"<{len(b) // 8}Q", b[:len(b) // 8 * 8]))


def payload_refs(scratch_page: int) -> list:
    """The reference addresses ``ps_addrs`` writes per SM, as scratch-page offsets."""
    out = []
    for s in range(MAX_SMS):
        for r in range(NOFF):
            off = (1 << (r + 3)) if r else 0
            out.append(off ^ (s << 7))
    return out


def classify_payload_result(res: dict, num_sms: Optional[int] = None, *,
                            target_bytes: Optional[int] = None) -> dict:
    """A :func:`build_probe_payload` result -> the mask, SM sides and each pass's target table
    (which must agree byte for byte), refusing like :func:`measure`. With ``target_bytes`` a
    pass is complete only when every spanned page was judged."""
    if not res.get("ok"):
        raise PageSideRefused(f"probe run failed: {res.get('error')}")
    if num_sms is None:
        gpu = res.get("gpu") or {}
        num_sms = gpu.get("num_sms")
    fit = classify_hash(_u32s(_out_bytes(res, P_HASHLAT)), int(num_sms))
    mask, sm_side, rel0 = fit["mask"], fit["sm_side"], fit["offset0_side"]
    addrs = _u64s(_out_bytes(res, P_ADDRS))
    tables, metas = [], []
    for p in range(2):
        b = P_PASS0 + 4 * p
        lat = _u32s(_out_bytes(res, b))
        who = _u32s(_out_bytes(res, b + 1))
        rl = _u32s(_out_bytes(res, b + 2))
        refs = _pair_refs(rl, num_sms, mask)
        probes, meas, missing = [], [], 0
        for j, a in enumerate(addrs):
            if not a:
                continue
            page = j // NOFF
            pb = (addrs[page * NOFF] & ~(PAGE_BYTES - 1))
            probes.append((page, pb, a))
            if lat[j]:
                meas.append((len(probes) - 1, lat[j], who[j]))
            else:
                missing += 1                  # an address no SM measured
        # One pass, every address once: one confident judgement suffices here.
        by = {}
        for pi, l_, s in meas:
            if s in refs:
                by[pi] = judge(l_, *refs[s], sm_side[s])
        pages, bad, confs = {}, [], []
        for pi, (page, pb, a) in enumerate(probes):
            side, conf = by.get(pi, (None, 0.0))
            if side is None:
                bad.append(pi)
                continue
            confs.append(conf)
            pages.setdefault(page, set()).add(side ^ parity((a - pb) & mask))
        split = sorted(pg for pg, v in pages.items() if len(v) != 1)
        n_pages = max(pages) + 1 if pages else 0
        if target_bytes is not None and addrs and addrs[0]:
            # The first row's first word is the buffer's first word.
            n_pages = max(n_pages, pages_spanned(addrs[0], int(target_bytes)))
        tables.append(bytes((next(iter(pages[i])) if i in pages
                             and len(pages[i]) == 1 else 0xEE)
                            for i in range(n_pages)))
        complete = bool(probes) and not bad and not split and all(
            i in pages for i in range(n_pages))
        metas.append({"probes": len(probes), "unjudged": len(bad),
                      "unmeasured": missing,
                      "pages_split": split, "complete": complete,
                      "min_confidence": round(min(confs), 4) if confs else None,
                      "judged_sms": len(refs)})
    return {"mask": mask, "side_hash": mask_hex(mask), "sm_side": sm_side,
            "offset0_side": rel0, "hash": fit["diag"],
            "tables": tables, "passes": metas,
            # Only two complete, non-empty tables can agree.
            "passes_agree": (tables[0] == tables[1] and bool(tables[0])
                             and all(m["complete"] for m in metas)),
            "gpu": res.get("gpu")}
