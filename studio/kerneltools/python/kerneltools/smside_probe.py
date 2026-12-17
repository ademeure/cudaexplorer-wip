"""The SM -> die-side probe for two-die Blackwell GPUs (B200, B300), CPU-only: the ``run_cubin@1``
payload that asks for the map, the probe kernels and the classification of their latencies.

One byte per SM indexed by ``%smid``: bit 7 the die side, bits 0..6 the SM's rank among its
side's SMs. A 32 MiB probe buffer sits in each die's memory, then a pointer-chase probe with every
SM hosting a block ``atomicMin``-records per-SM latency to each; an SM sits on the side it reaches
faster.

KernelBox measures the map itself on a driver with the CUDA 13.4 API (the ``{"fill": "sm_side"}``
output seed): it allocates each buffer with ``cuMemCreate`` on one locality domain and needs no
admin-only setting (:func:`build_direct_payload`, :func:`classify_direct`). A driver without that
API refuses with :data:`NO_LOCALITY_API`. Where the PTX ISA 9.5 locality registers read true values
(driver API 13050, CUDA 13.5, or later, two domains, sm_100 or later), KernelBox reads the map from
them instead, in one short launch of :func:`register_ptx`, checks it with :func:`classify_registers`
and falls back to the race when the check fails; the result's ``sm_side`` block names the
``method``. The same launch gives the :data:`SUPPLEMENTAL_FILL` map, which has no race fallback.
Any route to a GPU sends this payload (KernelScope over MCP); ``kernelbox.smside`` measures on the
local GPU and re-exports every name."""
from __future__ import annotations

import base64

# 2^22 u64 = 32 MiB per buffer: on the B300 16 MiB gave an 11% margin, 32 MiB 22% with every SM
# above 14%. L1 is bypassed below.
_CHAIN_LOG2 = 22
_CHAIN_N = 1 << _CHAIN_LOG2
_CHASE_HOPS = 1024
_BLOCKS_PER_SM = 8
# An odd multiplier makes (a*i + c) mod 2^k a full-cycle permutation, defeating prefetch.
_LCG_A = 2654435761
_LCG_C = 12345
_INIT_GRID = 4096
_INIT_BLOCK = 256
_PROBE_BLOCK = 32

_KERNEL_SRC = r"""
extern "C" __global__ void chain_init(unsigned long long* buf,
                                      unsigned int n_log2,
                                      unsigned int a, unsigned int c) {
    unsigned long long n = 1ull << n_log2;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x
             + threadIdx.x; i < n; i += stride)
        buf[i] = ((unsigned long long)a * i + c) & (n - 1ull);
}

extern "C" __global__ void smside_probe(const unsigned long long* side0,
                                        const unsigned long long* side1,
                                        unsigned int* lat,
                                        unsigned int max_sm,
                                        unsigned int hops) {
    if (threadIdx.x != 0) return;
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    if (smid >= max_sm) return;
    for (int side = 0; side < 2; side++) {
        const unsigned long long* buf = side ? side1 : side0;
        unsigned long long idx = (blockIdx.x * 7919u) & ((1ull << CHAIN_LOG2_SUB) - 1ull);
        unsigned long long t0 = clock64();
        for (unsigned int i = 0; i < hops; i++)
            asm volatile("ld.global.cg.u64 %0, [%1];"
                         : "=l"(idx) : "l"(buf + idx) : "memory");
        unsigned long long t1 = clock64();
        // (idx >> 63) is always 0 but keeps the chase chain live.
        unsigned int dt = (unsigned int)(t1 - t0) + (unsigned int)(idx >> 63);
        atomicMin(&lat[side * max_sm + smid], dt);
    }
}
""".replace("CHAIN_LOG2_SUB", str(_CHAIN_LOG2))

# The kernels and launch shapes both routes run, public for kernelbox's in-process measurement.
KERNEL_SRC = _KERNEL_SRC
CHAIN_BYTES = _CHAIN_N * 8
CHAIN_LOG2 = _CHAIN_LOG2
CHASE_HOPS = _CHASE_HOPS
BLOCKS_PER_SM = _BLOCKS_PER_SM
LCG_A, LCG_C = _LCG_A, _LCG_C
INIT_GRID, INIT_BLOCK, PROBE_BLOCK = _INIT_GRID, _INIT_BLOCK, _PROBE_BLOCK


# 256 is the format's ceiling: 128 per side fills the 7 rank bits.
MAX_SMS = 256


# The direct route's output seed: KernelBox measures the map on this GPU, before the first launch.
FILL = "sm_side"
# The map's fixed width (256 SMs, 128 per side in the 7 rank bits); 0xFF past the device's SMs.
MAP_BYTES = MAX_SMS
# What KernelBox's refusal block says when the driver has no CUDA 13.4 locality API.
NO_LOCALITY_API = "no_locality_api"
# The GPU has one die side, so there is no map to measure.
ONE_SIDE = "one_side"
# The supplemental-SM map: one byte per %smid, 1 for a supplemental SM, 0 for a guaranteed one, 0xFF
# for an id no SM has. It is read from %locality_domain_supplemental_sm only.
SUPPLEMENTAL_FILL = "sm_supplemental"
# What a refusal says when the locality registers cannot be read or did not pass the check.
NO_LOCALITY_SREG = "no_locality_sreg"
# How KernelBox made the sm_side map, named by the sm_side@1 block's "method" (and accepted as the
# seed's optional "method" to force one).
METHODS = ("register", "race")

_NOOP_SRC = 'extern "C" __global__ void sm_side_noop(unsigned char* map) {}\n'


def build_direct_payload(supplemental: bool = False) -> dict:
    """The ``run_cubin@1`` item whose one output KernelBox fills with the measured map (its
    ``sm_side`` result block says how). ``supplemental`` adds a second output with the
    :data:`SUPPLEMENTAL_FILL` map from the same register launch (its ``sm_supplemental`` block).
    The kernel launched after it does nothing. Pure."""
    fills = [FILL, SUPPLEMENTAL_FILL] if supplemental else [FILL]
    return {
        "kernel_source": _NOOP_SRC,
        "func_names": ["sm_side_noop"],
        "eval_timeout_s": 30,
        "outputs": [{"spec": f"uint8;n={MAP_BYTES}", "seed": {"fill": f},
                     "return": {"mode": "inline", "max_bytes": MAP_BYTES + 64}} for f in fills],
        # A clearing step would zero the measured map before it is returned.
        "plan": {"steps": [{"kernel": 0, "grid": [1], "block": [32], "clear_outputs": False,
                            "params": [{"ptr": "output", "idx": 0}]}]},
    }


class SmSideRefused(RuntimeError):
    """No honest map; ``code`` is :data:`ONE_SIDE` (a one-die GPU has nothing to measure),
    :data:`NO_LOCALITY_API` (the driver lacks the CUDA 13.4 locality API) or None."""

    def __init__(self, msg: str, code=None):
        super().__init__(msg)
        self.code = code


def classify_direct(res: dict):
    """A :func:`build_direct_payload` result -> ``(side_bytes, diag)``, cut to the device's SM
    count, or :class:`SmSideRefused`. The map is KernelBox's; this checks that the block and the
    returned bytes agree, so a worker that ignored the seed is refused, never trusted."""
    block = res.get("sm_side") if isinstance(res.get("sm_side"), dict) else None
    if not res.get("ok") or block is None or block.get("refused"):
        why = ((block or {}).get("refused") or res.get("error")
               or "the result carries no sm_side block (a KernelBox older than the fill)")
        raise SmSideRefused(f"KernelBox could not measure the map: {why}",
                            block.get("code") if block else NO_LOCALITY_API)
    n = block.get("num_sms")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= MAX_SMS:
        raise SmSideRefused(f"the sm_side block names {n!r} SMs")
    raw = _returned_map(res, 0, block)
    if any(b != 0xFF for b in raw[n:]):
        raise SmSideRefused("the map has entries past the device's SMs")
    diag = {k: v for k, v in block.items() if k not in ("kind", "sha256")}
    return raw[:n], diag


def _returned_map(res: dict, index: int, block: dict) -> bytes:
    """Output ``index``'s 256 bytes, refused unless they are the bytes ``block`` hashed."""
    import hashlib
    import zlib
    outs = res.get("outputs") or []
    out = (outs[index] if index < len(outs) else None) or {}
    blob = base64.b64decode(out.get("data") or out.get("data_b64") or "")
    raw = (zlib.decompress(blob)
           if out.get("encoding", "zlib+b64") == "zlib+b64" else blob)
    if len(raw) != MAP_BYTES or hashlib.sha256(raw).hexdigest() != block.get("sha256"):
        raise SmSideRefused(
            "the returned map is not the bytes KernelBox measured (length or sha256 differ)")
    return raw


def classify_supplemental(res: dict, num_sms: int) -> bytes:
    """The second output of a ``build_direct_payload(supplemental=True)`` result -> the
    supplemental map cut to ``num_sms``, or :class:`SmSideRefused`. A worker that left out the
    ``sm_supplemental`` block (older than the fill) is refused, never trusted."""
    block = (res.get("sm_supplemental") if isinstance(res.get("sm_supplemental"), dict)
             else None)
    if block is None or block.get("refused") or block.get("kind") != "sm_supplemental@1":
        why = ((block or {}).get("refused")
               or "the result carries no sm_supplemental@1 block (a KernelBox older than the "
                  "fill)")
        raise SmSideRefused(f"KernelBox could not read the supplemental SMs: {why}",
                            (block or {}).get("code") or NO_LOCALITY_SREG)
    raw = _returned_map(res, 1, block)
    if block.get("num_sms") != num_sms or any(b not in (0, 1) for b in raw[:num_sms]) or any(
            b != 0xFF for b in raw[num_sms:]):
        raise SmSideRefused(
            f"the supplemental map does not describe the {num_sms} SMs of the side map")
    return raw[:num_sms]


# The register route: each CTA's thread 0 ORs one bit per value it read into two per-%smid words,
# so an SM whose CTAs disagree shows two bits and one no CTA reached shows none. Each CTA stays
# resident for REG_SPIN_CYCLES so the short CTAs spread over every SM instead of finishing on the
# first few. PTX ISA 9.5 text that the driver's own JIT compiles (cuModuleLoadData), whatever
# NVRTC the worker has.
REG_KERNEL = "sm_locality_regs"
REG_SPIN_CYCLES = 200_000
_REG_PTX = """.version 9.5
.target {target}
.address_size 64

.visible .entry sm_locality_regs(.param .u64 p_dom, .param .u64 p_supp, .param .u32 p_max,
                                 .param .u32 p_spin)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra DONE;
    mov.u32 %r2, %smid;
    ld.param.u32 %r3, [p_max];
    setp.ge.u32 %p2, %r2, %r3;
    @%p2 bra DONE;
    mov.u32 %r4, %locality_domain_id;
    mov.u32 %r5, %locality_domain_supplemental_sm;
    min.u32 %r4, %r4, 31;
    min.u32 %r5, %r5, 31;
    mov.b32 %r9, 1;
    shl.b32 %r6, %r9, %r4;
    shl.b32 %r7, %r9, %r5;
    ld.param.u64 %rd1, [p_dom];
    ld.param.u64 %rd2, [p_supp];
    cvta.to.global.u64 %rd1, %rd1;
    cvta.to.global.u64 %rd2, %rd2;
    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd4, %rd1, %rd3;
    add.s64 %rd5, %rd2, %rd3;
    red.global.or.b32 [%rd4], %r6;
    red.global.or.b32 [%rd5], %r7;
    ld.param.u32 %r8, [p_spin];
    cvt.u64.u32 %rd6, %r8;
    mov.u64 %rd7, %clock64;
SPIN:
    mov.u64 %rd8, %clock64;
    sub.s64 %rd9, %rd8, %rd7;
    setp.lt.u64 %p3, %rd9, %rd6;
    @%p3 bra SPIN;
DONE:
    ret;
}}
"""


def register_ptx(cc_major: int, cc_minor: int) -> bytes:
    """The register probe's PTX for compute capability ``cc_major.cc_minor``, NUL-terminated as
    cuModuleLoadData wants it. The registers need sm_100 or later."""
    if (int(cc_major), int(cc_minor)) < (10, 0):
        raise ValueError(f"compute capability {cc_major}.{cc_minor} has no locality registers")
    return _REG_PTX.format(target=f"sm_{int(cc_major)}{int(cc_minor)}").encode() + b"\0"


class RegisterMapInvalid(ValueError):
    """The register launch gave a map that fails a check; the message says which."""


def classify_registers(dom_masks, supp_masks, num_sms: int, guaranteed):
    """The register launch's per-%smid bit masks -> ``(side_bytes, supplemental_bytes, diag)``,
    or :class:`RegisterMapInvalid`. Every present SM (ids below ``num_sms``) must be seen with one
    domain and one supplemental value, no id past them may be seen, there must be exactly two
    domains (0 and 1), and each side must hold at least the ``guaranteed`` SM count
    (CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT), an even count within the
    harvest range :func:`classify_latencies` accepts, at most 128 SMs (the 7 rank bits), and
    exactly its SMs past the guaranteed count flagged supplemental. Ranks within a side follow
    sorted %smid, exactly as :func:`classify_latencies` ranks them, so the map format and its
    readers do not change."""
    if isinstance(guaranteed, bool) or not isinstance(guaranteed, int) or guaranteed < 1:
        raise RegisterMapInvalid(
            f"the driver did not give the guaranteed SM count per domain ({guaranteed!r}), so "
            "the register map cannot be checked against it")
    dom_masks, supp_masks = list(dom_masks), list(supp_masks)
    unseen = [i for i in range(num_sms) if not dom_masks[i] or not supp_masks[i]]
    if unseen:
        raise RegisterMapInvalid(
            f"{len(unseen)} of {num_sms} SMs ran no probe CTA (smids {unseen[:8]})")
    past = [i for i in range(num_sms, len(dom_masks)) if dom_masks[i] or supp_masks[i]]
    if past:
        raise RegisterMapInvalid(
            f"CTAs ran on %smid {past[:8]}, at or past the device's {num_sms} SMs")
    split = [i for i in range(num_sms)
             if bin(dom_masks[i]).count("1") != 1 or supp_masks[i] not in (1, 2)]
    if split:
        raise RegisterMapInvalid(
            f"the CTAs of {len(split)} SMs read different or out-of-range register values "
            f"(smids {split[:8]})")
    sides = [dom_masks[i].bit_length() - 1 for i in range(num_sms)]
    supp = [supp_masks[i] >> 1 for i in range(num_sms)]
    if sorted(set(sides)) != [0, 1]:
        raise RegisterMapInvalid(
            f"%locality_domain_id read {sorted(set(sides))} over every SM, not exactly 0 and 1 "
            "(below driver API 13050 they read 0 everywhere)")
    n0 = sides.count(0)
    counts = (n0, num_sms - n0)
    if min(counts) < guaranteed:
        raise RegisterMapInvalid(
            f"the register split {counts[0]}/{counts[1]} leaves a side under the {guaranteed} "
            "SMs each domain is guaranteed")
    if max(counts) > MAX_SMS // 2 or not _plausible_split(*counts):
        raise RegisterMapInvalid(
            f"the register split {counts[0]}/{counts[1]} is outside the plausible harvest range "
            f"({_SIDE_MIN}..{_SIDE_MAX} per side, even counts, at most {MAX_SMS // 2})")
    flagged = tuple(sum(1 for i in range(num_sms) if supp[i] and sides[i] == s) for s in (0, 1))
    want = (counts[0] - guaranteed, counts[1] - guaranteed)
    if flagged != want:
        raise RegisterMapInvalid(
            f"%locality_domain_supplemental_sm flags {flagged[0]}/{flagged[1]} SMs, and the "
            f"split {counts[0]}/{counts[1]} over {guaranteed} guaranteed per side needs "
            f"{want[0]}/{want[1]}")
    rank = {0: 0, 1: 0}
    side_bytes = bytearray(num_sms)
    for smid in range(num_sms):
        s = sides[smid]
        side_bytes[smid] = (s << 7) | (rank[s] & 0x7F)
        rank[s] += 1
    diag = {"num_sms": num_sms, "side0_count": counts[0], "side1_count": counts[1],
            "guaranteed_per_side": guaranteed,
            "supplemental_side0": flagged[0], "supplemental_side1": flagged[1]}
    return bytes(side_bytes), bytes(supp), diag


def classify_latencies(lat0, lat1, num_sms: int, min_margin: float = 0.15):
    """Per-SM chase cycles to the side0 and side1 buffers -> ``(side_bytes, diag)``, or
    RuntimeError, once the caller has proved its buffers sit on different sides.
    Refuses an unsampled SM, a weak margin overall or on one SM, or an implausible split."""
    lat0, lat1 = list(lat0[:num_sms]), list(lat1[:num_sms])
    _refuse_unsampled(lat0, lat1, num_sms)

    sides = [0 if lat0[i] < lat1[i] else 1 for i in range(num_sms)]
    near = [min(a, b) for a, b in zip(lat0, lat1)]
    far = [max(a, b) for a, b in zip(lat0, lat1)]
    margin = (sum(far) / len(far)) / max(1, sum(near) / len(near)) - 1.0
    # An aggregate margin can hide near-ties: every SM must show a clear gap.
    per_sm_margin = min(
        (f - n) / n for n, f in zip(near, far) if n > 0)
    n0 = sides.count(0)
    diag = {
        "num_sms": num_sms, "side0_count": n0,
        "side1_count": num_sms - n0,
        "mean_near_cycles": round(sum(near) / len(near) / _CHASE_HOPS, 1),
        "mean_far_cycles": round(sum(far) / len(far) / _CHASE_HOPS, 1),
        "margin": round(margin, 4),
        "min_per_sm_margin": round(per_sm_margin, 4),
        "lat_side0": list(lat0), "lat_side1": list(lat1),
    }
    if margin < min_margin or per_sm_margin < 0.05:
        raise RuntimeError(
            f"latency margins too weak (aggregate {margin:.1%} vs "
            f"{min_margin:.0%} floor; worst single SM "
            f"{per_sm_margin:.1%} vs 5% floor) — an ambiguous SM would be "
            f"classified on noise; refusing to emit the map. diag: "
            f"{ {k: v for k, v in diag.items() if not k.startswith('lat_')} }")
    # One SKU ships any split from 70/78 to 78/70 in steps of 2 (TPC harvest), and 70 per side is
    # the guaranteed count. Accept any plausible split.
    n1 = num_sms - n0
    if not _plausible_split(n0, n1):
        raise RuntimeError(
            f"side split {n0}/{n1} is outside the plausible harvest "
            f"range (60..88 per side, even counts); refusing. "
            f"diag margins ok ({margin:.1%})")

    rank = {0: 0, 1: 0}
    side_bytes = bytearray(num_sms)
    for smid in range(num_sms):
        s = sides[smid]
        side_bytes[smid] = (s << 7) | (rank[s] & 0x7F)
        rank[s] += 1
    return bytes(side_bytes), diag


_SIDE_MIN, _SIDE_MAX = 60, 88


def _plausible_split(n0: int, n1: int) -> bool:
    """A harvest split both routes accept: each side 60..88 SMs, both even (whole TPCs)."""
    return _SIDE_MIN <= min(n0, n1) and max(n0, n1) <= _SIDE_MAX and n0 % 2 == 0 and n1 % 2 == 0


def _refuse_unsampled(lat0, lat1, num_sms: int) -> None:
    unsampled = [i for i in range(num_sms)
                 if lat0[i] == 0xFFFFFFFF or lat1[i] == 0xFFFFFFFF]
    if unsampled:
        raise RuntimeError(
            f"{len(unsampled)} SMs got no probe block (smids {unsampled[:8]}"
            "...); raise _BLOCKS_PER_SM and retry")
