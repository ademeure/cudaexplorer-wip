"""The timer phase dither: sub-tick times for one launch per event pair.

On an RTX PRO 6000 a launch's end event lands on the GPU's ~2.05 us completion tick, whose phase is
locked to what the stream ran before the start event (the L2 preparation), so every sample lands on
the same tick: means climb a staircase (0.50 us RMS off a line over 3-30 us) that more samples
cannot average out, and a random kernel before the start event cannot unlock it
(analysis/agent_audit/timing_sm120/README.md section 6).

So the dither goes inside the event pair: :data:`DITHER_KERNEL` spins ``base + frac(k * golden
ratio) * span`` ns on its k-th launch before the timed plan, with base one tick and span two, so
the end falls on a new phase every launch and the mean tracks the kernel without bias (0.022 us RMS
on silicon). A shorter base leaves dead zones. A reference item (the dither alone) is subtracted,
leaving the time per launch as in a stream; a null twin (:func:`null_twin_item`) measures each
launch config's gap, leaving the kernel alone for roofs. The verdicts keep the time per launch.

A summary can drop one far outlier exactly, not two: :func:`pick` falls back to medians with the
timer step, promotions take only rounds no summary cleaned, and :func:`charge_tail` charges the
candidate for a tail of its own."""
from __future__ import annotations

import base64
import copy
import math
import re
import struct

# The ptxas build (and its error, DitherError, which the dither's callers read here) lives in
# ptx_build, which the GPU-state kernel shares.
from kerneltools.ptx_build import DitherError, ptx_cubin  # noqa: F401  (DitherError re-exported)

# In its own module: its counter is the module's only state.
DITHER_KERNEL = "kbox_phase_dither"
# The tick the dither is sized for before the board is known (the RTX PRO 6000's).
DEFAULT_TICK_US = 2.05
# Two ticks of span put every sample set on at least two neighbouring ticks (spread 0.5-0.71 tick),
# which the phase guard reads; one tick of base clears the second launch's latency.
BASE_TICKS = 1.0
SPAN_TICKS = 2.0
# KernelBox times each item at least this long (kernelbox/_run_bench.py clamps benchtime), so a
# batch that gives a reference's time back out of its windows never trims one below it.
MIN_BENCHTIME_S = 0.01
# Below this outlier-free spread (in ticks) an item did not dither.
MIN_DITHER_SD_TICKS = 0.35
# Fence width in IQRs (at least a tick each): the 130-260 us samples a co-tenant's time slice adds,
# never a kernel's own spread.
FENCE_IQRS = 3.0

# sm_70 and up: ptxas builds it for the timed cubin's arch.
DITHER_PTX = """\
.version 7.0
.target sm_70
.address_size 64
.global .align 4 .u32 kbox_dither_k;
.visible .entry kbox_phase_dither(.param .u64 span_ns, .param .u64 base_ns)
{
\t.reg .pred %p;
\t.reg .b32 %k<3>;
\t.reg .b64 %t<3>, %r<3>;
\tld.param.u64 %r0, [span_ns];
\tld.param.u64 %r1, [base_ns];
\tmov.u64 %t0, %globaltimer;
\tld.global.u32 %k0, [kbox_dither_k];
\tadd.u32 %k1, %k0, 1;
\tst.global.u32 [kbox_dither_k], %k1;
\tmul.lo.u32 %k2, %k0, -1640531527;
\tcvt.u64.u32 %r2, %k2;
\tmul.lo.u64 %r2, %r2, %r0;
\tshr.u64 %r2, %r2, 32;
\tadd.u64 %r2, %r2, %r1;
spin:
\tmov.u64 %t1, %globaltimer;
\tsub.u64 %t2, %t1, %t0;
\tsetp.lt.s64 %p, %t2, %r2;
\t@%p bra spin;
\tret;
}
"""

# The same kernel as CUDA source, for NVRTC items.
DITHER_SOURCE = """\
__device__ unsigned int kbox_dither_k;
extern "C" __global__ void kbox_phase_dither(long long kbox_span_ns,
                                             long long kbox_base_ns) {
  unsigned long long kbox_g0, kbox_g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(kbox_g0) :: "memory");
  unsigned int kbox_k = kbox_dither_k++;
  long long kbox_r = kbox_base_ns + (long long)(
      ((unsigned long long)(kbox_k * 2654435769u)
       * (unsigned long long)kbox_span_ns) >> 32);
  do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(kbox_g1) :: "memory"); }
  while ((long long)(kbox_g1 - kbox_g0) < kbox_r);
}
"""


def dither_params(tick_us: float | None) -> tuple:
    t = float(tick_us or DEFAULT_TICK_US)
    return int(round(SPAN_TICKS * t * 1000)), int(round(BASE_TICKS * t * 1000))


def cubin_sm(data: bytes):
    """The SM a cubin was built for (ELF e_flags bits 8-15), or None. A CUDA-only target its notes
    record wins (rsi_core.edit_suspension.cuda_only_note)."""
    if len(data) < 52 or data[:4] != b"\x7fELF":
        return None
    from rsi_core.edit_suspension import cuda_only_note
    if noted := cuda_only_note(data):
        return noted
    sm = data[0x31]
    return sm if 20 <= sm <= 200 else None


def dither_ptx(salt: int | None = None) -> str:
    """:data:`DITHER_PTX`, or with ``salt`` one more unread global holding it, so the cubin's
    bytes differ per salt. KernelBox's grouped session starts a fresh session for an item whose
    cubin bytes are already loaded in the group, so a batch whose items each carry the dither
    gives each its own salt and keeps one session."""
    if salt is None:
        return DITHER_PTX
    return DITHER_PTX.replace(
        ".global .align 4 .u32 kbox_dither_k;",
        ".global .align 4 .u32 kbox_dither_k;\n"
        ".visible .global .align 4 .u32 kbox_dither_salt = %d;" % int(salt))


def dither_cubin(arch: str, *, ptxas: str | None = None, salt: int | None = None) -> bytes:
    """The dither built for ``arch``'s plain SM (it needs no arch feature, a plain cubin loads
    beside an ``a`` one, and not every SM has an ``a`` target), cached by SM, PTX hash and ptxas.
    ``salt``: :func:`dither_ptx`."""
    return ptx_cubin(arch, dither_ptx(salt), "dither", ptxas=ptxas)


def arch_of_item(item: dict) -> str | None:
    cubins = item.get("cubins") or item.get("cubins_b64")
    if not cubins:
        return None
    sm = cubin_sm(base64.b64decode(cubins[0]))
    return None if sm is None else "sm_%d" % sm



def why_not(item: dict, *, need_arch: bool = False) -> str | None:
    """Why the dither cannot go in front of this item's plan, or None. ``need_arch``: the first
    cubin's arch must be readable."""
    if not isinstance(item, dict) or not isinstance(item.get("plan"), dict):
        return "the item has no launch plan"
    steps = item["plan"].get("steps")
    if not isinstance(steps, list) or not steps:
        return "the item has no plan steps"
    if len(steps) >= 256:
        return "the plan already has 256 steps (the server's most)"
    for i, st in enumerate(steps):
        if not isinstance(st, dict):
            return f"step {i} is not a step"
        if "when" in st:
            return (f"step {i} has a `when` predicate (the step the dither "
                    "must precede is not known before the server resolves it)")
        if st.get("background"):
            return f"step {i} is a background step"
    src = item.get("kernel_source")
    if src is not None:
        if not item.get("func_names"):
            return ("a CUDA-source item without func_names (name the kernel, "
                    "e.g. --kernel, so a second source can be added)")
        return None
    cubins = item.get("cubins") or item.get("cubins_b64")
    if not cubins:
        return "the item has neither cubins nor kernel_source"
    if need_arch and arch_of_item(item) is None:
        return "the first cubin's arch cannot be read (not an ELF cubin)"
    return None


def _add_kernel(item: dict, *, cubin: bytes | None) -> int:
    names = item.setdefault("func_names", [])
    if item.get("kernel_source") is not None:
        src = item["kernel_source"]
        item["kernel_source"] = ([src] if isinstance(src, str) else list(src)) \
            + [DITHER_SOURCE]
        names.append(DITHER_KERNEL)
        return len(names) - 1
    key = "cubins" if "cubins" in item else "cubins_b64"
    if cubin is None:
        raise DitherError("dither: a cubin item needs the dither cubin "
                          "(dither_cubin(arch))")
    item[key] = list(item[key]) + [base64.b64encode(cubin).decode("ascii")]
    names.append(DITHER_KERNEL)
    return len(item[key]) - 1


def dither_step(index: int, tick_us) -> dict:
    """The plan step that runs the dither, kernel ``index`` of the item, sized for ``tick_us``."""
    span, base = dither_params(tick_us)
    return {"kernel": index, "grid": [1, 1, 1], "block": [32, 1, 1], "smem": 0,
            "params": [{"scalar": "int64", "value": span},
                       {"scalar": "int64", "value": base}],
            "cooperative": False}


def dither_item(item: dict, *, tick_us=None, cubin: bytes | None = None) -> dict:
    """A copy of ``item`` that runs the dither first, inside the event pair. The first step's
    output clear moves onto the dither, so it still happens in the L2 preparation, untimed.
    Raises :class:`DitherError` when :func:`why_not` says no."""
    why = why_not(item)
    if why:
        raise DitherError(f"dither: {why}")
    it = copy.deepcopy(item)
    k = _add_kernel(it, cubin=cubin)
    steps = it["plan"]["steps"]
    pre = dither_step(k, tick_us)
    first = steps[0]
    # A default stays a default: the server's default clear keeps a seeded output's seed.
    if "clear_outputs" in first:
        pre["clear_outputs"] = bool(first["clear_outputs"])
    if "poison_clear" in first:
        pre["poison_clear"] = bool(first["poison_clear"])
    first["clear_outputs"] = False
    steps.insert(0, pre)
    return it


# Benchmark keys the reference never carries: each is judged by the verify launch or acts on the
# item's outputs, and the reference checks nothing (verify false) and has one unread output, so
# KernelBox refuses the combination (kernelbox/_run_bench_spec.py). span reads the stamps the
# measured kernel writes into one of its outputs, which the reference has not, and pre_steps name
# the measured item's kernels and buffers.
REFERENCE_DROP = ("verify_sample", "poison_outputs", "inputs_unchanged", "verify_last_launch",
                  "readback_last_launch", "span", "pre_steps")


# The item keys the reference and the null twin copy from the item they measure beside: its timing
# and placement, and every exec_* key, so they run in the same worker session on the same SMs
# (one green context with the same split), and their launch gap is the measured item's.
SAME_RUN_KEYS = ("benchmark", "eval_timeout_s", "gpu_uuid", "place", "exec_side",
                 "exec_supplemental", "exec_sm_count", "exec_coschedule")


def reference_item(item: dict, *, tick_us=None, cubin: bytes | None = None) -> dict:
    """The dither alone, timed like the undithered ``item``, into one 4-byte output."""
    why = why_not(item)
    if why:
        raise DitherError(f"dither: {why}")
    ref = {k: copy.deepcopy(item[k]) for k in SAME_RUN_KEYS if k in item}
    if item.get("kernel_source") is not None:
        ref["kernel_source"] = DITHER_SOURCE
    else:
        if cubin is None:
            raise DitherError("dither: the reference item needs the dither cubin")
        ref["cubins" if "cubins" in item else "cubins_b64"] = [
            base64.b64encode(cubin).decode("ascii")]
    ref["func_names"] = [DITHER_KERNEL]
    step = dither_step(0, tick_us)
    step["clear_outputs"] = False
    ref["plan"] = {"steps": [step]}
    ref["outputs"] = [{"spec": "int32;n=1", "seed": {"fill": "zeros"},
                       "return": {"mode": "none"}}]
    ref["n"] = 1
    b = ref.get("benchmark")
    if isinstance(b, dict):
        for k in REFERENCE_DROP:
            b.pop(k, None)
        b["verify"] = False           # it writes nothing to check
    return ref


def prepare(item: dict, *, tick_us=None, twin: bool = False) -> tuple:
    """``(dithered item, reference item[, null twin])`` for ``item``.
    Raises :class:`DitherError`."""
    why = why_not(item, need_arch=True)
    if why:
        raise DitherError(f"dither: {why}")
    cubin = None
    if item.get("kernel_source") is None:
        cubin = dither_cubin(arch_of_item(item))
    out = (dither_item(item, tick_us=tick_us, cubin=cubin),
           reference_item(item, tick_us=tick_us, cubin=cubin))
    if twin:
        out += (null_twin_item(item, tick_us=tick_us, cubin=cubin),)
    return out


# The null twin. The launch gap is not one constant (README section 9): 0.75 us for an empty
# kernel whatever its block, dynamic smem, cluster or registers, 1.2 us more for a cooperative
# launch. So twin - reference is the gap per launch config, and dithered - twin the kernel. The
# twin launches one cluster, not the item's grid: an empty grid still pays CTA dispatch (6 us
# for 11280 CTAs), which a working kernel overlaps, so an identical-grid twin would read a
# many-CTA kernel far too fast.

# An empty kernel, one module per cluster shape.
NULL_TWIN_KERNEL = "kbox_null_twin"
# EIATTR_CTA_PER_CLUSTER (three u32): the cluster shape ``__cluster_dims__`` requires.
_EIATTR_CTA_PER_CLUSTER = 0x3D
NULL_TWIN_SOURCE = ('extern "C" __global__ void kbox_null_twin(int *kbox_p) { }\n')


def null_twin_ptx(cluster=None) -> str:
    """PTX of the empty twin (one unread pointer parameter), requiring ``cluster`` when given."""
    if cluster is None or tuple(cluster) == (1, 1, 1):
        return (".version 7.0\n.target sm_70\n.address_size 64\n"
                ".visible .entry kbox_null_twin(.param .u64 kbox_p)\n{\n\tret;\n}\n")
    x, y, z = (int(v) for v in cluster)
    return (".version 7.8\n.target sm_90\n.address_size 64\n"
            ".visible .entry kbox_null_twin(.param .u64 kbox_p)\n"
            ".explicitcluster\n.reqnctapercluster %d, %d, %d\n{\n\tret;\n}\n" % (x, y, z))


def null_twin_cubin(arch: str, cluster=None, *, ptxas: str | None = None) -> bytes:
    """The twin for ``arch`` and ``cluster``, cached like the dither. An empty twin declaring
    248 registers reads the same gap (README section 9)."""
    return ptx_cubin(arch, null_twin_ptx(cluster), "null twin", ptxas=ptxas)


def kernel_cluster(cubin: bytes, name: str):
    """The cluster shape kernel ``name`` requires (its ``.nv.info.<name>`` attribute), or None."""
    from rsi_core.elf_sections import iter_sections
    want = ".nv.info." + str(name)
    for sec, _base, off, size in iter_sections(cubin):
        if sec != want:
            continue
        pos, end = off, min(off + size, len(cubin))
        while pos + 4 <= end:
            fmt, attr, val = struct.unpack_from("<BBH", cubin, pos)
            payload = val if fmt == 4 else 0
            if fmt == 4 and attr == _EIATTR_CTA_PER_CLUSTER and val == 12 \
                    and pos + 16 <= end:
                shape = struct.unpack_from("<III", cubin, pos + 4)
                return tuple(shape) if shape[0] * shape[1] * shape[2] > 1 else None
            pos += 4 + payload
    return None


def launch_configs(item: dict) -> list:
    """Each plan step's ``{grid, block, smem, cooperative, cluster}``; ``cluster`` is "unknown"
    for a ``kernel_source`` item, which the server compiles."""
    steps = ((item.get("plan") or {}).get("steps") or []) if isinstance(item, dict) else []
    cubins = item.get("cubins") or item.get("cubins_b64") or []
    names = item.get("func_names") or []
    source = item.get("kernel_source") is not None
    decoded = {}
    out = []
    for st in steps:
        k = st.get("kernel", 0)
        if source:
            cl = "unknown"
        elif isinstance(k, int) and 0 <= k < len(cubins) and k < len(names):
            if k not in decoded:
                try:
                    decoded[k] = kernel_cluster(base64.b64decode(cubins[k]), names[k])
                except (ValueError, TypeError, struct.error):
                    decoded[k] = None
            cl = decoded[k]
        else:
            cl = None
        out.append({"grid": _dims3(st.get("grid")), "block": _dims3(st.get("block")),
                    "smem": st.get("smem") or 0,
                    "cooperative": bool(st.get("cooperative", item.get("cooperative", False))),
                    "cluster": list(cl) if isinstance(cl, tuple) else cl})
    return out


def _dims3(v):
    """Three ints where resolved, else as given (a server-side expression, or None)."""
    if isinstance(v, int) and not isinstance(v, bool):
        return [v, 1, 1]
    if isinstance(v, (list, tuple)) and v and all(
            isinstance(x, int) and not isinstance(x, bool) for x in v):
        return list(v) + [1] * (3 - len(v))
    return v


def twin_key(item: dict) -> str:
    """Items with equal keys share one twin: every step's block, smem,
    cooperative flag and cluster."""
    import json
    return json.dumps([{k: c[k] for k in ("block", "smem", "cooperative", "cluster")}
                       for c in launch_configs(item)], sort_keys=True)


def null_twin_item(item: dict, *, tick_us=None, cubin: bytes | None = None,
                   twins: dict | None = None) -> dict:
    """The launch of the undithered ``item`` with no work: each step becomes the empty twin with
    its block, smem, cooperative flag and cluster, on one cluster, the dither first, into one
    4-byte output. ``twins`` caches twin cubins by cluster. A ``kernel_source`` item's twin is
    CUDA source and launches no cluster (2- and 4-CTA clusters measured the plain gap)."""
    why = why_not(item)
    if why:
        raise DitherError(f"dither: {why}")
    tw = {k: copy.deepcopy(item[k]) for k in SAME_RUN_KEYS if k in item}
    cfgs = launch_configs(item)
    for i, c in enumerate(cfgs):
        # Ints only: an expression would need the plan's constants, which name the item's buffers.
        if not (isinstance(c["block"], list) and len(c["block"]) == 3
                and all(isinstance(x, int) and not isinstance(x, bool) for x in c["block"])
                and isinstance(c["smem"], int) and not isinstance(c["smem"], bool)):
            raise DitherError(f"dither: step {i}'s block or smem is not resolved "
                              "(the null twin copies ints only)")
    source = item.get("kernel_source") is not None
    index = {}
    if source:
        tw["kernel_source"] = [NULL_TWIN_SOURCE, DITHER_SOURCE]
        tw["func_names"] = [NULL_TWIN_KERNEL, DITHER_KERNEL]
        dither_k = 1
    else:
        if cubin is None:
            raise DitherError("dither: the null twin needs the dither cubin")
        arch = arch_of_item(item)
        blobs = []
        twins = {} if twins is None else twins
        for c in cfgs:
            tk = twin_blob_key(c)
            if tk not in index:
                if tk not in twins:
                    if arch is None:
                        raise DitherError("dither: the first cubin's arch cannot be read")
                    twins[tk] = null_twin_cubin(arch, tk)
                index[tk] = len(blobs)
                blobs.append(twins[tk])
        key = "cubins" if "cubins" in item else "cubins_b64"
        tw[key] = [base64.b64encode(b).decode("ascii") for b in blobs + [cubin]]
        tw["func_names"] = [NULL_TWIN_KERNEL] * len(blobs) + [DITHER_KERNEL]
        dither_k = len(blobs)
    pre = dither_step(dither_k, tick_us)
    pre["clear_outputs"] = False
    steps = [pre]
    for c in cfgs:
        cl = tuple(c["cluster"]) if isinstance(c["cluster"], list) else None
        steps.append({"kernel": 0 if source else index[twin_blob_key(c)],
                      "grid": list(cl) if cl else [1, 1, 1],
                      "block": list(c["block"]), "smem": c["smem"],
                      "params": [{"ptr": "output", "idx": 0}],
                      "cooperative": c["cooperative"], "clear_outputs": False})
    tw["plan"] = {"steps": steps}
    tw["outputs"] = [{"spec": "int32;n=1", "seed": {"fill": "zeros"},
                      "return": {"mode": "none"}}]
    tw["n"] = 1
    b = tw.get("benchmark")
    if isinstance(b, dict):
        for k in REFERENCE_DROP:
            b.pop(k, None)
        b["verify"] = False           # it writes nothing to check
    return tw



def _quantile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _samples_of(bench: dict):
    """Per-launch samples in ms, or None. Only a complete set whose mean matches the summary: a
    strided payload could skip exactly the slow launches of a ping-pong kernel."""
    s = bench.get("samples")
    if not isinstance(s, dict) or s.get("stride") != 1:
        return None
    from kerneltools.bench_samples import decode_samples
    xs = decode_samples(s)
    if not xs or len(xs) != bench.get("iters"):
        return None
    mean = bench.get("mean_ms")
    if not isinstance(mean, (int, float)) or abs(sum(xs) / len(xs) - mean) > 2e-6:
        return None
    return xs


def round_estimate(bench: dict, *, tick_ms: float | None = None,
                   samples=None) -> dict:
    """One timed item's robust mean per launch (ms): ``{mean_ms, sd_ms, se_ms, n, dropped,
    clean, method}``. Samples beyond the fence are time another context took. From samples
    this is exact; from a summary alone the largest sample is removed exactly when past the
    fence, and a remaining spread over 1.5 x max(IQR sigma, half a tick) means more than
    one outlier: not ``clean``."""
    xs = samples if samples is not None else _samples_of(bench)
    t = float(tick_ms or 0.0)
    if xs:
        xs = sorted(float(x) for x in xs)
        p25, p75 = _quantile(xs, 0.25), _quantile(xs, 0.75)
        fence = FENCE_IQRS * max(p75 - p25, t)
        keep = [x for x in xs if p25 - fence <= x <= p75 + fence]
        n = len(keep)
        mean = sum(keep) / n
        var = sum((x - mean) ** 2 for x in keep) / (n - 1) if n > 1 else 0.0
        sd = math.sqrt(var)
        return {"mean_ms": mean, "sd_ms": sd, "se_ms": sd / math.sqrt(n),
                "n": n, "dropped": len(xs) - n, "clean": True,
                "method": "samples, fenced"}
    n = int(bench["iters"])
    mean = float(bench["mean_ms"])
    var = float(bench.get("variance_ms2") or 0.0)
    out = {"n": n, "dropped": 0, "clean": True, "method": "summary"}
    if not all(isinstance(bench.get(k), (int, float)) for k in ("p25_ms", "p75_ms", "max_ms")):
        # No quartiles to fence with (an older reply): the plain mean.
        sd = math.sqrt(var)
        out.update(mean_ms=mean, sd_ms=sd, se_ms=sd / math.sqrt(n) if n else 0.0,
                   method="summary without quartiles")
        return out
    p25, p75 = float(bench["p25_ms"]), float(bench["p75_ms"])
    mx = float(bench["max_ms"])
    iqr = p75 - p25
    # A tick where known, else 5% of the median: an IQR of zero must not fence every sample.
    floor = max(t, 0.05 * float(bench.get("median_ms") or mean))
    fence = FENCE_IQRS * max(iqr, floor)
    if mx > p75 + fence and n > 2:
        ss = (n - 1) * var + n * mean * mean - mx * mx
        n, mean = n - 1, (n * mean - mx) / (n - 1)
        var = max(0.0, (ss - n * mean * mean) / (n - 1))
        out.update(n=n, dropped=1, peeled=True,
                   method="summary, largest sample removed")
        limit = 1.5 * max(iqr / 1.349, 0.5 * floor)
        if math.sqrt(var) > limit:
            out.update(clean=False, method="summary: more than one outlier "
                       "(sd %.3g us > %.3g us after removing the largest)"
                       % (math.sqrt(var) * 1e3, limit * 1e3))
    sd = math.sqrt(var)
    out.update(mean_ms=mean, sd_ms=sd, se_ms=sd / math.sqrt(n) if n else 0.0)
    return out


def phase_guard(estimates: list, *, tick_ms: float | None) -> dict:
    """Did these items really dither? Each clean one must spread at least
    :data:`MIN_DITHER_SD_TICKS`; with no coarse tick the span alone gives 0.58 of
    :data:`DEFAULT_TICK_US`, which stands in. ``{ok, why, min_sd_ticks}``."""
    tick_ms = tick_ms or DEFAULT_TICK_US / 1e3
    sds = [e["sd_ms"] / tick_ms for e in estimates if e.get("clean")]
    if not sds:
        return {"ok": False, "why": "no clean dithered item to read",
                "min_sd_ticks": None}
    lo = min(sds)
    if lo < MIN_DITHER_SD_TICKS:
        return {"ok": False, "min_sd_ticks": lo,
                "why": "a dithered item spread only %.2f of a tick (a dither "
                       "spreads at least 0.5): the phase stayed locked" % lo}
    return {"ok": True, "why": None, "min_sd_ticks": lo}


def reference(refs: list, *, tick_ms: float | None):
    """``(mean_ms, se_ms)`` pooled over the clean reference items, or ``(None, None)``."""
    est = [round_estimate(r, tick_ms=tick_ms) for r in refs if r]
    clean = [e for e in est if e["clean"]]
    if not clean:
        return None, None
    w = [e["n"] for e in clean]
    mean = sum(e["mean_ms"] * k for e, k in zip(clean, w)) / sum(w)
    se = math.sqrt(sum((e["se_ms"] * k) ** 2 for e, k in zip(clean, w))) / sum(w)
    return mean, se


def twin_blob_key(c: dict):
    return tuple(c["cluster"]) if isinstance(c["cluster"], list) else None


def launch_gap(twins: list, refs: list, *, tick_ms: float | None):
    """One launch config's gap: its clean null twins' pooled mean less the reference's
    (``{gap_ms, se_ms, n}``), or None when either has no clean item or a twin did not spread."""
    t, t_se = reference(twins, tick_ms=tick_ms)
    r, r_se = reference(refs, tick_ms=tick_ms)
    if t is None or r is None:
        return None
    # A twin whose phase stayed locked reads a tick, not its gap.
    est = [round_estimate(x, tick_ms=tick_ms) for x in twins if x]
    if not phase_guard(est, tick_ms=tick_ms)["ok"]:
        return None
    return {"gap_ms": t - r, "se_ms": math.hypot(t_se, r_se),
            "n": sum(1 for x in twins if x)}


def kernel_only(rows: list, gap: dict | None) -> dict | None:
    """The kernel alone: the rows' mean less ``gap``, with both errors; None without either."""
    if not rows or not gap:
        return None
    xs = [float(r["mean_ms"]) for r in rows]
    n = len(xs)
    m = sum(xs) / n
    se = (math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1
          else float(rows[0].get("mean_ci95_ms") or 0.0) / 1.96)
    k = m - gap["gap_ms"]
    return {"kernel_only_ms": k, "kernel_only_us": k * 1e3,
            "per_launch_us": m * 1e3,
            "gap_us": gap["gap_ms"] * 1e3, "gap_se_us": gap["se_ms"] * 1e3,
            "se_us": math.hypot(se, gap["se_ms"]) * 1e3}


def config_note(configs: dict) -> str | None:
    """None when every label launches alike; else what differs (``"launch configs differ: A grid
    188 block 128; B grid 376 block 128 smem 49152"``)."""
    def fmt(cfgs):
        parts = []
        for c in cfgs:
            s = "grid %s block %s" % ("x".join(map(str, _trim(c["grid"]))),
                                      "x".join(map(str, _trim(c["block"]))))
            if c["smem"]:
                s += " smem %d" % c["smem"]
            if c["cooperative"]:
                s += " cooperative"
            if c["cluster"]:
                s += " cluster %s" % ("x".join(map(str, c["cluster"]))
                                      if isinstance(c["cluster"], list) else c["cluster"])
            parts.append(s)
        return " + ".join(parts)
    shown = {lab: fmt(c) for lab, c in configs.items() if c is not None}
    if len(set(shown.values())) <= 1:
        return None
    return "launch configs differ: " + "; ".join(f"{lab} {s}" for lab, s in shown.items())


def _trim(dims):
    if not isinstance(dims, (list, tuple)):
        return [dims]                    # an expression, shown as written
    d = list(dims)
    while len(d) > 1 and d[-1] == 1:
        d.pop()
    return d


def less_reference(raw: dict, est: dict, ref_ms: float, ref_se_ms: float) -> dict:
    """One dithered item's stats less the reference (mean and median; the ci95 folds in its
    error), the raw dict's other keys kept."""
    m = est["mean_ms"] - ref_ms
    row = {k: v for k, v in raw.items() if not k.endswith("_ms")
           and not k.endswith("_us") and k not in ("variance_ms2", "variance_us2",
                                                  "samples")}
    row.update(mean_ms=m, median_ms=m, min_ms=raw["min_ms"] - ref_ms,
               max_ms=raw["max_ms"] - ref_ms,
               mean_ci95_ms=1.96 * math.hypot(est["se_ms"], ref_se_ms),
               variance_ms2=est["sd_ms"] ** 2, iters=est["n"],
               dithered=True, outliers_dropped=est["dropped"])
    for key in ("mean", "median", "min", "max", "mean_ci95"):
        row[key + "_us"] = row[key + "_ms"] * 1e3
    return row


def dithered_rounds(arms: dict, refs: list, *, tick_ms: float | None,
                    judge=None, twins: dict | None = None) -> dict:
    """Per-round dithered items (``arms``: label -> one dict per round, None where it did not
    run) and reference items -> the stats the verdicts take.

    ``arms``: each round's robust estimate less the pooled clean reference; a round unclean
    in any judged arm is dropped from all, so arms stay paired (``judge`` defaults to every
    label; others ride along). ``median_arms``: per-round medians less the reference median,
    the fallback for contaminated timings, judged with the timer step. ``strict_arms``:
    rounds no summary cleaned. ``raw_arms``: plain means, for :func:`charge_tail`. With
    ``twins`` (null twin benchmarks per label), ``gaps`` and ``kernel_only`` too. ``arms`` is
    None without a clean reference."""
    out = {"arms": None, "median_arms": None, "reference_ms": None,
           "reference_se_ms": None, "dropped_rounds": [], "estimates": {},
           "guard": None, "gaps": {}, "kernel_only": {}}
    out["median_arms"] = _median_arms(arms, refs)
    ref, ref_se = reference(refs, tick_ms=tick_ms)
    k = max(len(v) for v in arms.values())
    ran = [i for i in range(k) if all(i < len(rs) and rs[i] for rs in arms.values())]
    out["raw_arms"] = {lab: [float(rs[i]["mean_ms"]) - (ref or 0.0) for i in ran]
                       for lab, rs in arms.items()}
    est = {lab: [round_estimate(b, tick_ms=tick_ms) if b else None for b in rs]
           for lab, rs in arms.items()}
    out["estimates"] = est
    # each round's median row beside its mean over every launch (each less the reference's
    # median, as those rows subtract it) and the launches the fence cut, for a verdict that fell back
    # to medians; a reference with no clean round still has a median
    rmed = _ref_median(refs)
    if out["median_arms"] is not None and rmed is not None:
        out["own_median_rounds"] = {
            lab: [{"row": out["median_arms"][lab][j], "plain_ms": float(rs[i]["mean_ms"]) - rmed,
                   "plain_ci95_ms": float(rs[i].get("mean_ci95_ms") or 0.0),
                   "cut": int(est[lab][i]["dropped"]), "n": int(rs[i]["iters"])}
                  for j, i in enumerate(ran)]
            for lab, rs in arms.items()}
    if ref is None:
        out["why"] = "no clean reference item (the dither alone) came back"
        return out
    clean_refs = [e for e in (round_estimate(r, tick_ms=tick_ms) for r in refs if r)
                  if e["clean"]]
    out.update(reference_ms=ref, reference_se_ms=ref_se)
    judge = [lab for lab in (judge or arms) if lab in arms] or list(arms)
    keep = [i for i in ran if all(est[lab][i]["clean"] for lab in judge)]
    out["dropped_rounds"] = [i for i in range(k) if i not in keep]
    out["arms"] = {lab: [less_reference(rs[i], est[lab][i], ref, ref_se) for i in keep]
                   for lab, rs in arms.items()}
    # each kept round's row beside its mean over every launch (with the reference's error, as
    # the row's ci95 has it) and the launches the fence cut, for own_launches_verdict
    out["own_rounds"] = {
        lab: [{"row": out["arms"][lab][j], "plain_ms": float(rs[i]["mean_ms"]) - ref,
               "plain_ci95_ms": math.hypot(float(rs[i].get("mean_ci95_ms") or 0.0), 1.96 * ref_se),
               "cut": int(est[lab][i]["dropped"]), "n": int(rs[i]["iters"])}
              for j, i in enumerate(keep)]
        for lab, rs in arms.items()}
    # For a promotion: rounds where no judged item had a far sample peeled from a summary (its tail
    # cannot be bounded); charge_tail weighs the rest.
    strict = [i for i in keep if not any(est[lab][i].get("peeled") for lab in judge)]
    out["strict_rounds"] = strict
    out["strict_arms"] = {lab: [less_reference(rs[i], est[lab][i], ref, ref_se)
                                for i in strict] for lab, rs in arms.items()}
    # A display-only arm that did not spread must not fail a verdict it takes no part in.
    out["guard"] = phase_guard([e for lab in judge for e in est[lab] if e]
                               + clean_refs, tick_ms=tick_ms)
    for lab, tws in (twins or {}).items():
        g = launch_gap(tws or [], refs, tick_ms=tick_ms) if lab in arms else None
        if g is not None:
            out["gaps"][lab] = g
            ko = kernel_only(out["arms"][lab], g)
            if ko is not None:               # no round left: no kernel alone
                out["kernel_only"][lab] = ko
    return out


def _ref_median(refs: list):
    """The reference items' median of medians, or None."""
    meds = sorted(float(r["median_ms"]) for r in refs if r)
    if not meds:
        return None
    n = len(meds)
    return meds[n // 2] if n % 2 else (meds[n // 2 - 1] + meds[n // 2]) / 2


def _median_arms(arms: dict, refs: list):
    """Per-round medians less the reference median, where every arm
    ran; None without a reference."""
    ref = _ref_median(refs)
    if ref is None:
        return None
    k = max(len(v) for v in arms.values())
    keep = [i for i in range(k) if all(i < len(rs) and rs[i] for rs in arms.values())]
    out = {}
    for lab, rs in arms.items():
        rows = []
        for i in keep:
            raw = rs[i]
            row = {k2: v for k2, v in raw.items() if not k2.endswith("_ms")
                   and not k2.endswith("_us") and k2 not in (
                       "variance_ms2", "variance_us2", "samples")}
            m = float(raw["median_ms"]) - ref
            row.update(mean_ms=m, median_ms=m, min_ms=raw["min_ms"] - ref,
                       max_ms=raw["max_ms"] - ref,
                       mean_ci95_ms=float(raw.get("mean_ci95_ms") or 0.0),
                       variance_ms2=float(raw.get("variance_ms2") or 0.0),
                       iters=raw["iters"], dithered=False, median_fallback=True)
            for key in ("mean", "median", "min", "max", "mean_ci95"):
                row[key + "_us"] = row[key + "_ms"] * 1e3
            rows.append(row)
        out[lab] = rows
    return out


def charge_tail(rows: dict, raw: dict, base: str, cand: str) -> tuple:
    """Promotion rows with the candidate charged for its own slow launches: ``(rows, charge_ms)``.

    Robust rows leave far samples out as other contexts' time slices, which hit both arms
    alike; a kernel that is itself sometimes slow (lazy work every N launches) would hide that
    cost too. Each arm's cut is its plain mean less its promotion rows' mean, and each
    candidate row gets ``max(0, cut(cand) - cut(base))``. It never credits the candidate: noise
    costs power, never an honest verdict."""
    def cut(lab):
        rs, xs = rows.get(lab) or [], raw.get(lab) or []
        if not rs or not xs:
            return 0.0
        return sum(xs) / len(xs) - sum(r["mean_ms"] for r in rs) / len(rs)
    charge = max(0.0, cut(cand) - cut(base))
    if charge <= 0.0:
        return rows, 0.0
    out = dict(rows)
    out[cand] = []
    for r in rows[cand]:
        r = dict(r, tail_charge_ms=charge)
        for k in ("mean", "median"):
            r[k + "_ms"] = r[k + "_ms"] + charge
            r[k + "_us"] = r[k + "_ms"] * 1e3
        out[cand].append(r)
    return out, charge


def own_side(cuts_a: list, cuts_b: list) -> str | None:
    """``"a"`` or ``"b"`` when that side's far launches are its own, else None.

    ``cuts_a``, ``cuts_b``: the launches the fence cut from each side, one count per paired round.
    Another context's time slices land on either side at random, but a kernel that is itself slow
    every Nth launch is cut in every round while its rival is not. So a side's cut launches are its
    own when they show in at least ceil(3k/4) of the k rounds and the other side's in at most the
    rest (3 and 1 of 4). Measured on an RTX 5070 (1,348 Compares, the measurement on issue
    the reported case): this fired in 6 of 810 A/A Compares, none near a call, and caught 125 of 128 kernels
    slow in every round. Under 2 rounds there is nothing to tell apart."""
    k = len(cuts_a)
    if k < 2 or len(cuts_b) != k:
        return None
    need = -(-3 * k // 4)
    na = sum(1 for c in cuts_a if c)
    nb = sum(1 for c in cuts_b if c)
    if nb >= need and na <= k - need:
        return "b"
    if na >= need and nb <= k - need:
        return "a"
    return None


def own_launches_verdict(rounds_a: list, rounds_b: list, *, quantum_ms=None,
                         dithered: bool = False) -> dict | None:
    """The paired verdict over every launch when one side's far launches are its own
    (:func:`own_side`), else None. KernelScope's Compare and kbox's A/B both judge with it.

    Each round is ``{"row": the fenced row (paired_verdict's keys), "plain_ms": the mean over every
    launch, "plain_ci95_ms": that mean's ci95, "cut": launches the fence cut, "n": every launch
    timed}`` (``n`` defaults to the row's iters plus the cut, which a fenced row needs; a median
    row already counts every launch, so its caller passes ``n``). Both sides are then
    judged on every launch, so another context's time slice on the other side counts as well and
    the call stays fair both ways. Returns ``{"verdict", "a", "b", "own"}``: the rows judged, and
    ``own`` = ``{"side", "rounds", "other_rounds", "of", "cost_us", "mean_us"}``, where ``cost_us``
    is what counting every launch adds to the own side's time per launch beyond the other side's,
    and ``mean_us`` each side's mean over every launch (``{"a", "b"}``), the numbers the call is
    about, which a reader shows in place of the fenced means."""
    from kerneltools import ab_verdict as av
    side = own_side([r["cut"] for r in rounds_a], [r["cut"] for r in rounds_b])
    if side is None:
        return None

    def every_launch(r):
        # a dithered row's median is its mean (less_reference), so both become every launch's,
        # and its spread the one behind the plain ci95: the speedup, the median delta and a
        # pooled table then read what the call is about
        n = r.get("n")
        if not isinstance(n, int):
            n = r["row"].get("iters")
            n = n + r["cut"] if isinstance(n, int) else n
        row = dict(r["row"], mean_ms=r["plain_ms"], median_ms=r["plain_ms"],
                   mean_ci95_ms=r["plain_ci95_ms"], iters=n)
        if isinstance(n, int) and n > 0:
            row["variance_ms2"] = (r["plain_ci95_ms"] / 1.96) ** 2 * n
        for k in ("mean", "median", "mean_ci95"):
            if k + "_us" in row:
                row[k + "_us"] = row[k + "_ms"] * 1e3
        return row

    a = [every_launch(r) for r in rounds_a]
    b = [every_launch(r) for r in rounds_b]

    def cut_ms(rs):
        return sum(r["plain_ms"] - r["row"]["mean_ms"] for r in rs) / len(rs)

    own, other = (rounds_b, rounds_a) if side == "b" else (rounds_a, rounds_b)
    return {"verdict": av.paired_verdict(a, b, quantum_ms=quantum_ms, dithered=dithered),
            "a": a, "b": b,
            "own": {"side": side, "rounds": sum(1 for r in own if r["cut"]),
                    "other_rounds": sum(1 for r in other if r["cut"]), "of": len(own),
                    "cost_us": round((cut_ms(own) - cut_ms(other)) * 1e3, 4),
                    "mean_us": {s: round(sum(r["mean_ms"] for r in rows) / len(rows) * 1e3, 4)
                                for s, rows in (("a", a), ("b", b))}}}


def need_rounds(rounds: int) -> int:
    """Clean rounds a verdict needs before :func:`pick` prefers them:
    half, at least two (one of one)."""
    return min(rounds, max(2, -(-rounds // 2)))


def pick(st: dict, rounds: int, *, strict: bool = False) -> tuple:
    """``(arms, guard)``: the dithered means with at least :func:`need_rounds` clean rounds,
    else the medians with a not-ok guard (judged with the timer step), else ``(None, guard)``.
    ``strict``: only rounds no summary cleaned count."""
    lab = next(iter(st["median_arms"] or st["arms"] or {"": None}), None)
    arms = st.get("strict_arms" if strict else "arms")
    kept = len(arms[lab]) if arms and lab in arms else 0
    if arms and kept >= need_rounds(rounds):
        return arms, st["guard"]
    why = ("only %d of %d rounds came back without %s far outlier in an item "
           "(another context's time slices on the GPU): judged on medians, "
           "with the timer step" % (kept, rounds, "a" if strict else "more than one"))
    if st.get("arms") is None:
        why = "%s: judged on medians, with the timer step" % (
            st.get("why") or "no clean reference")
    return st.get("median_arms"), {"ok": False, "why": why, "fallback": "medians",
                                   "min_sd_ticks": None}


def per_launch(bench: dict, ref_bench: dict, *, tick_ms: float | None,
               twin_bench: dict | None = None) -> dict:
    """One dithered item's time per launch, from its benchmark, the reference item's (the dither
    alone) and optionally its null twin's: ``{row, dithered, guard, reference_ms,
    reference_se_ms, estimate, kernel_only}``. ``row`` is in the benchmark's own shape (``*_ms``
    and ``*_us``), the reference subtracted. ``dithered`` is true only when the phase guard
    passed, so the times are sub-tick; otherwise ``row`` holds the medians less the reference's,
    which sit on the tick. ``kernel_only`` (with a twin) is the kernel without its launch gap.
    KernelBox's ``kbox run`` and KernelScope's serve both read their single items through it."""
    st = dithered_rounds({"x": [bench]}, [ref_bench], tick_ms=tick_ms,
                         twins={"x": [twin_bench]} if twin_bench else None)
    picked, guard = pick(st, 1)
    ok = guard.get("ok") is True
    return {"row": picked["x"][0], "dithered": ok, "guard": guard,
            "reference_ms": st["reference_ms"], "reference_se_ms": st["reference_se_ms"],
            "estimate": (st["estimates"].get("x") or [None])[0],
            "kernel_only": st["kernel_only"].get("x") if ok else None}


# The stats a benchmark block holds per sample, which the dither's subtraction replaces.
_BLOCK_STATS = ("min", "max", "mean", "median", "mean_ci95", "p25", "p75", "iqr", "stddev")
# The worker's headline clause for an item with the spin inside each sample (KernelBox
# _bench_format.bench_headline, DITHER_IN_SAMPLE), which restamp_headline rewrites.
_IN_SAMPLE_CLAUSE = ("phase-dithered: the dither spin runs first inside each sample, so this "
                     "median includes it (kbox run subtracts the spin's own reference item): "
                     "not a kernel's time on its own")
_PLAN_STEPS = re.compile(r"per plan \((\d+) steps\)")


def restamp_headline(headline, *, dithered: bool, guard_why: str | None = None,
                     basis: str = "median"):
    """The worker's ``benchmark.headline`` for a dithered item (its time with the spin inside)
    restated for the time less the reference, in kbox run's words (KernelBox's bench_headline
    with DITHER_SUBTRACTED, or DITHER_UNSPREAD when the guard failed); None when ``headline`` is
    not in that form, so a caller drops it rather than keep words that no longer hold.
    ``basis`` (guard failed): what the number is, "mean" or "median" (pick's median fallback)."""
    if not isinstance(headline, str):
        return None
    at = headline.find("; " + _IN_SAMPLE_CLAUSE)
    if at < 0 or "; " not in headline[:at]:
        return None
    first, middle = headline[:at].split("; ", 1)        # what; L2 start; timer
    m = _PLAN_STEPS.search(first)
    plan = f"per plan ({m.group(1)} steps)" if m else ""
    if dithered:
        what = (f"{plan or 'per launch'}: the mean of phase-dithered samples of one launch "
                "each, the dither spin alone subtracted")
        dith = ("phase-dithered: the kernel's time per launch as in a stream (its run plus "
                "the gap between two launches): quote it for a kernel's time")
    else:
        what = ((f"{plan}: " if plan else "") + f"the {basis} of one launch per sample, the "
                "dither spin alone subtracted")
        dith = ("phase-dithered, but the phase guard did not pass"
                + (f" ({guard_why})" if guard_why else "")
                + ": it sits on the tick, so a difference under one tick is not resolved; "
                "run again for a dithered figure")
    return (f"{what}; {middle}; {dith}. Compare only with numbers taken with the same "
            "settings")


def _is_wall_time(key: str) -> bool:
    return key.startswith("wall_") and key.endswith(("_ms", "_us")) and not key.endswith(
        ("_ci95_ms", "_ci95_us", "stddev_ms", "stddev_us", "iqr_ms", "iqr_us"))


def dithered_block(raw: dict, ref_bench: dict, *, tick_ms: float | None) -> dict:
    """A dithered item's benchmark block in the worker's own shape, its times per launch: the
    reference (the dither alone) subtracted (:func:`per_launch`), the per-launch samples
    dropped. Every other key stays. ``dithered`` says whether the phase guard passed (sub-tick
    times); ``dither`` holds the reference's time and ci95 and the guard's spread in ticks."""
    pl = per_launch(raw, ref_bench, tick_ms=tick_ms)
    row = pl["row"]
    # warm-up samples hold the spin too: a caller that asked for launch times gets them shifted
    # (bench_dither.finish)
    out = {k: v for k, v in raw.items() if k not in ("samples", "samples_ms", "warmup_samples")
           and not any(k in (s + "_ms", s + "_us") for s in _BLOCK_STATS)
           and k not in ("variance_ms2", "variance_us2", "cv", "iters")}
    shift = float(row["min_ms"]) - float(raw["min_ms"])
    var = float(row.get("variance_ms2") or 0.0)
    sd = math.sqrt(var)
    mean = float(row["mean_ms"])
    out.update({k + "_ms": float(row[k + "_ms"])
                for k in ("min", "max", "mean", "median", "mean_ci95")})
    for k in ("p25", "p75"):
        if isinstance(raw.get(k + "_ms"), (int, float)):
            out[k + "_ms"] = float(raw[k + "_ms"]) + shift
    if isinstance(raw.get("iqr_ms"), (int, float)):
        out["iqr_ms"] = float(raw["iqr_ms"])
    out.update(variance_ms2=var, stddev_ms=sd, cv=sd / mean if mean > 0 else 0.0,
               iters=int(row["iters"]))
    # Every item of a batch subtracts the same reference, so its error cancels between two of
    # them: a paired verdict reads the item's own ci95, and an absolute time adds the
    # reference's (``dither.reference_ci95_us``) in quadrature.
    est = pl["estimate"] or {}
    own_se = est.get("se_ms") if pl["dithered"] else None
    if isinstance(own_se, (int, float)):
        out["mean_ci95_ms"] = 1.96 * float(own_se)
    for k in list(out):
        if k.endswith("_ms") and k[:-3] in _BLOCK_STATS:
            out[k[:-3] + "_us"] = out[k] * 1e3
    out["variance_us2"] = var * 1e6
    guard = pl["guard"] or {}
    out["dithered"] = pl["dithered"]
    # what was taken off every stat: the reference's mean, or its median when the guard fell back
    # to medians (no reference mean then)
    sub_ms = float(raw["min_ms"]) - float(row["min_ms"])
    ref_ci_ms = 1.96 * (pl["reference_se_ms"] or 0.0)
    # rounded: three copies of a block ride a reply (a run's sides and its execution)
    d = {"reference_us": round(sub_ms * 1e3, 3),
         "reference_ci95_us": round(ref_ci_ms * 1e3, 3)}
    # what the number is: a mean less the reference's, or medians when the guard fell back
    basis = "median" if row.get("median_fallback") else "mean"
    if basis == "median":
        d["basis"] = basis
    # the wall clock's times and the check launch's held the spin as well
    for k, v in raw.items():
        if (_is_wall_time(k) or k in ("check_launch_ms", "check_launch_us")) \
                and isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v) - (sub_ms if k.endswith("_ms") else sub_ms * 1e3)
    if isinstance(out.get("wall_mean_ms"), (int, float)) and out["wall_mean_ms"] > 0 \
            and isinstance(raw.get("wall_stddev_ms"), (int, float)):
        out["wall_cv"] = float(raw["wall_stddev_ms"]) / out["wall_mean_ms"]
    if "headline" in raw:
        hl = restamp_headline(raw.get("headline"), dithered=bool(pl["dithered"]),
                              guard_why=guard.get("why"), basis=basis)
        if hl is None:
            out.pop("headline", None)
        else:
            out["headline"] = hl
    if pl["dithered"]:
        # an absolute time (a single run) has the reference's error too
        d["absolute_ci95_us"] = round(math.hypot(out["mean_ci95_ms"], ref_ci_ms) * 1e3, 3)
    # what the estimate left out of the plain mean, signed: far samples (or, on medians, the tail)
    # are mostly other contexts' time slices, but a kernel's own slow (or fast) launches go too, so
    # a paired verdict charges side 1 for a cut beyond side 0's (charge_tail)
    cut_ms = float(raw["mean_ms"]) - sub_ms - float(row["mean_ms"])
    if abs(cut_ms) >= 5e-7:
        d["cut_us"] = round(cut_ms * 1e3, 4)
    # how many launches the fence cut, and the plain mean's own ci95 (the worker's, over every launch):
    # a paired verdict reads them to tell a kernel's own slow launches from time slices (own_side)
    cut_n = int(est.get("dropped") or 0)
    if cut_n and isinstance(raw.get("mean_ci95_ms"), (int, float)):
        d["cut_n"] = cut_n
        d["plain_ci95_us"] = round(float(raw["mean_ci95_ms"]) * 1e3, 4)
    if isinstance(guard.get("min_sd_ticks"), (int, float)):
        d["min_sd_ticks"] = round(float(guard["min_sd_ticks"]), 2)
    if not pl["dithered"] and guard.get("why"):
        d["guard_why"] = str(guard["why"])
    out["dither"] = d
    return out


def shift_samples(packed, ms: float):
    """A ``benchmark.samples`` dict (kerneltools.bench_samples) with every sample ``ms`` earlier,
    its count, total and stride kept; None for anything that does not decode. A dithered run that
    asked for every launch's time gets them less the reference, as its summary is."""
    from kerneltools.bench_samples import decode_samples
    import zlib
    xs = decode_samples(packed)
    if xs is None:
        return None
    ns = [round((x - ms) * 1e6) for x in xs]
    raw = struct.pack(f"<{len(ns)}i", *ns)
    return dict(packed, data=base64.b64encode(zlib.compress(raw)).decode("ascii"))
