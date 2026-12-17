"""The GPU run of a SASS Trace build: one ``run_cubin_batch`` dispatch of the base kernel twice (a warm-up
that shows its run-to-run variation, then the reference) and the instrumented kernel with the trace buffer
appended. The traced run must compute the same outputs (``ktime.runner.numeric_gate``); the traced warp
runs slower, never differently.

Crash mode (:func:`run_crash`, docs/SASS_TRACE.md §9) runs the traced kernel once, ungated, and KernelBox
reads the buffer when the launch fails or, at the watchdog, twice live and once after the kill.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from .. import abi as _abi
from .. import kbox_client
from .. import mcp_exec
from .. import operation_budget as budget_clock
from .. import smside_cache
from .. import stages
from ..ktime import runner as _kr
from ..ktime.model import KtimeError
from ..launch.base import size_text
from .decode import Decoded, decode_buffer, guard_report
from . import regs as _regs
from . import slots as _slots
from ..sasstext import base_opcode
from .driver import SasstraceBuild, ktime_to_sasstrace
from .model import (BUF_MAGIC, INLINE_RETURN_BYTES, KEEP_NEWEST, KIND_AR, READ_KINDS, READBACK_DEFAULT_BYTES, RING_MAX_BYTES,
                    RING_MIN_BYTES, STATUS_MAGIC, VOLUME_BLOB_MAX_BYTES, Layout, SasstraceError,
                    validate_ring_bytes, validate_warps)

__all__ = ["RunOutcome", "fit_capture", "resolve_ring", "run_build", "run_crash", "warps_of_launch"]

#: The fields of each launch's provenance a trace record keeps: the endpoint by its digest, and by
#: its URL only under KSCOPE_KEEP_ENDPOINT_URLS (saved_endpoint.py); exec_side is the locality domain
#: the plan's [exec] ran every launch on.
TRACE_PROVENANCE_KEYS = ("transport", "boundary", "endpoint_id", "endpoint", "gpu", "agent", "posture",
                         "exec_side")
# a hang is read twice live a quarter second apart, then after the kill; a fault once
CRASH_SNAPSHOTS = 2
CRASH_INTERVAL_S = 0.25
_AHEAD_MAX = 8
# accesses that can fault on their address (constant loads cannot)
_MEM_ROOTS = frozenset({
    "LD", "LDG", "LDL", "LDS", "LDSM", "LDGSTS", "ST", "STG", "STL", "STS", "STSM",
    "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "UTMALDG", "UTMASTG", "UTMAREDG",
    "UBLKCP", "UBLKRED"})


@dataclass
class RunOutcome:
    decoded: Decoded
    layout: Layout
    first_warp: int
    n_warps: int
    raw: bytes
    numeric: dict
    base_outputs: List[Any]
    provenance: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    operation_timeouts: dict = field(default_factory=dict)
    # printf output per run ({"base", "traced"}), each mcp_result.logs_to_stdout's tri-state echo
    stdout: dict = field(default_factory=dict)
    # crash mode: how the traced launch stopped, None when it finished
    stopped: Optional[dict] = None
    # a set by SM: which block ran on each chosen SM, [{smid, blocks}] (model.Layout.sm_resolved)
    sms: Optional[list] = None
    # an address map's run (§3e): addrmap.decode's map; its decoded holds no warp
    addrmap: Optional[dict] = None


def _dims(launch: dict) -> tuple:
    return tuple((list(launch.get(k, [1, 1, 1])) + [1, 1, 1])[:3] for k in ("grid", "block"))


def warps_of_launch(launch: dict) -> int:
    g, b = _dims(launch)
    return g[0] * g[1] * g[2] * ((b[0] * b[1] * b[2] + 31) // 32)


def _check_launch(build: SasstraceBuild, launch: dict) -> None:
    g, b = (tuple(d) for d in _dims(launch))
    if g != tuple(build.grid) or b != tuple(build.block):
        raise SasstraceError(
            "sasstrace_launch_mismatch",
            f"the instrumented cubin bakes grid {tuple(build.grid)} / block {tuple(build.block)} "
            f"into its warp index, but the launch is grid {g} / block {b}; rebuild for this launch")


def _check_budget(layout: Layout) -> None:
    """Refuse a buffer the result-leg budget cannot read back."""
    nbytes = layout.buf_bytes
    if not _kr.buffer_fits(nbytes):
        raise SasstraceError(
            "sasstrace_no_budget",
            f"the trace buffer of {size_text(nbytes)} ({layout.n_warps} warp(s) x "
            f"{size_text(layout.ring_bytes)} rings + the alignment slack) is over the "
            f"{size_text(_kr.readback_budget_bytes())} a run brings back (the result-leg budget): "
            "trace fewer warps, or keep fewer records per warp")


def fit_capture(ring_bytes: Optional[int], n_warps: int,
                readback_bytes: Optional[int] = None, table_warps: int = 0
                ) -> Tuple[int, int, Optional[str]]:
    """The ring and the warps a capture builds with, before any build -> ``(ring, warps, words)``.
    A capture is never refused for its size: absent, the ring is the largest whose buffer fits
    the budget (:func:`resolve_ring`); an asked ring that cannot fit is cut to the largest that
    does; and past what the smallest ring holds, the capture traces the most warps that fit, from
    the first, in whole warpgroups of 4 (a wgmma range never splits one). ``words`` say what was
    cut, None when nothing was. Only a buffer that cannot hold even one warp refuses.
    ``table_warps``: the grid's warps when the capture traces a set, whose header holds an entry for
    each (model.Layout), so the fit counts it."""
    with _abi.readback_budget(readback_bytes):
        asked = None if ring_bytes is None else validate_ring_bytes(ring_bytes)

        def fits(ring: int, n: int) -> bool:
            return _kr.buffer_fits(Layout(ring, n, table_warps=table_warps).buf_bytes)
        ring = asked if asked is not None else RING_MAX_BYTES
        while ring > RING_MIN_BYTES and not fits(ring, n_warps):
            ring >>= 1
        warps = n_warps
        if not fits(ring, warps):
            lo, hi = 0, n_warps
            while lo < hi:
                mid = (lo + hi + 1) // 2
                lo, hi = (mid, hi) if fits(ring, mid) else (lo, mid - 1)
            warps = lo - lo % 4 if lo >= 4 else lo
        if warps < 1:
            _check_budget(Layout(ring, 1, table_warps=table_warps))
        budget = _kr.readback_budget_bytes()
        # whether fewer warps would let a warp keep more records: the ring's alignment slack can stop even one warp
        # from taking the next size up
        fewer_help = warps > 1 and fits(ring << 1, 1)
    # each says what to change: warps are cut only once the ring is already the smallest, so only fewer warps help
    # there, while a ring cut with every warp kept names fewer warps only when they would help
    words = None
    if warps < n_warps:
        words = (f"Traced {warps:,} of {n_warps:,} warps, the most whose records fit the "
                 f"{size_text(budget)} a run brings back, even at the fewest records per warp. Choose fewer "
                 f"warps, or the warps you need, to trace all of them.")
    elif asked is not None and ring < asked:
        words = (f"Kept {size_text(ring)} of records per warp, not the {size_text(asked)} "
                 f"asked, to fit the {size_text(budget)} a run brings back."
                 + (" Fewer warps keep more records each." if fewer_help else ""))
    return ring, warps, words


def resolve_ring(ring_bytes: Optional[int], n_warps: int,
                 readback_bytes: Optional[int] = None) -> int:
    """The ring a capture builds with, checked against the result-leg budget before any build: absent, the
    largest ring whose buffer fits the budget (never below RING_MIN_BYTES); an explicit ring that cannot fit
    refuses."""
    with _abi.readback_budget(readback_bytes):
        if ring_bytes is None:
            ring = RING_MAX_BYTES
            while (ring > RING_MIN_BYTES
                   and not _kr.buffer_fits(Layout(ring, n_warps).buf_bytes)):
                ring >>= 1
        else:
            ring = validate_ring_bytes(ring_bytes)
        _check_budget(Layout(ring, n_warps))
    return ring


def inline_ring(n_warps: int, table_warps: int = 0) -> int:
    """The largest power-of-two ring whose buffer for ``n_warps`` still comes back inline
    (INLINE_RETURN_BYTES), never below RING_MIN_BYTES: the most a loop-free program's automatic ring takes
    (driver.auto_ring)."""
    ring = RING_MIN_BYTES
    while Layout(ring << 1, n_warps, table_warps=table_warps).buf_bytes <= INLINE_RETURN_BYTES:
        ring <<= 1
    return ring


def default_readback_bytes() -> int:
    """The read-back budget of a request that names no ``readback_bytes`` (docs/SASS_TRACE.md §2):
    READBACK_DEFAULT_BYTES, or the server's own budget when that is larger, only where KernelBox is
    known to return through a volume. Otherwise (a storeless or inline-only KernelBox, a serve that keeps
    nothing remote such as a person's own backend, one without volume returns, or one whose capabilities
    cannot be read) INLINE_RETURN_BYTES, or the server's budget when larger: the most one inline output
    carries, within what a storeless worker advertises it returns an item, so a loop's ring is the largest whose buffer
    fits it (8 warps: 1 MiB, 2,047 records each; the server's 8 MiB gave 512 KiB). A cold cache does not
    know a storeless server, so the capabilities are read first: one fetch, which the run would make anyway,
    cached once read. A volume server budget set past KernelBox's 256 MiB blob cap is clamped to it
    (VOLUME_BLOB_MAX_BYTES)."""
    inline_budget = max(INLINE_RETURN_BYTES, _kr.readback_budget_bytes())
    if kbox_client.inline_only(ask=False):
        return inline_budget
    caps = kbox_client.capabilities()
    if not (caps.get("run_cubin_return_volume") and caps.get("fetch_blob")) \
            or kbox_client.inline_only(ask=False):
        return inline_budget
    return min(max(READBACK_DEFAULT_BYTES, _kr.readback_budget_bytes()), VOLUME_BLOB_MAX_BYTES)


def buffer_arg(layout: Layout, first_warp: int) -> dict:
    _check_budget(layout)
    nbytes = layout.buf_bytes
    words = nbytes // 4
    return {"kind": "buffer", "elem": "u32", "count": words, "init": "bytes",
            "seed_bytes": layout.seed(first_warp), "read_back": words}


# words only the trace writes
_TRACE_TAGS = {STATUS_MAGIC: "b'WARP', a traced warp's status tag",
               BUF_MAGIC: "b'STRC', the trace header's magic"}


def _word(v, elem: str) -> Optional[int]:
    """The 32-bit word one read-back element carries, or None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if elem == "f32":
        try:
            return struct.unpack("<I", struct.pack("<f", float(v)))[0]
        except (OverflowError, struct.error):
            return None
    if elem in ("u32", "i32") and isinstance(v, int):
        return v & 0xFFFFFFFF
    return None


def trace_words_read(base, inst, args_spec: List[dict]) -> Optional[str]:
    """Where the traced run's outputs hold a trace tag the base's do not, in words, else None.

    A kernel reading past its buffers reads the trace buffer the worker places after them in the traced run
    only (llm.c matmul_backward_bias_kernel_naive read 32768 floats from a 4096-float buffer). A match is
    evidence, not proof: a kernel can compute a tag's value itself."""
    first, hits = None, 0
    for pi, arg in enumerate(args_spec):
        elem = arg.get("elem")
        if elem not in ("f32", "u32", "i32"):
            continue
        bo = base.outputs[pi] if pi < len(base.outputs) else None
        so = inst.outputs[pi] if pi < len(inst.outputs) else None
        bv, sv = (bo or {}).get("values"), (so or {}).get("values")
        if not isinstance(bv, list) or not isinstance(sv, list):
            continue
        for i, (x, y) in enumerate(zip(bv, sv)):
            w = _word(y, elem)
            if w in _TRACE_TAGS and _word(x, elem) != w:
                hits += 1
                if first is None:
                    name = arg.get("name")
                    first = (f"element [{i}] of param {pi}"
                             + (f" ({name!r})" if name else "")
                             + f" holds {_TRACE_TAGS[w]}")
    if first is None:
        return None
    return first + (f" (and {hits - 1} more element(s) hold a tag)" if hits > 1 else "")


def overrun_words(args_spec: List[dict], meta: Optional[List[dict]],
                  launch: dict, buffer: str = "trace buffer") -> Optional[str]:
    """Which of the kernel's buffers a write past the end most likely came from, in words, else None: the
    buffer placed right before the trace buffer (``buffer`` names it: ktime's record), and writable buffers
    holding fewer elements than the launch has threads. ``meta`` counts vector buffers in their own type
    (demo3_vregs counted a float4 buffer in floats and hid the mismatch beside ``n = 16384``)."""
    meta = meta or []
    g, b = _dims(launch)
    nthreads = g[0] * g[1] * g[2] * b[0] * b[1] * b[2]
    bufs, ints = [], []
    for pi, a in enumerate(args_spec or ()):
        m = meta[pi] if pi < len(meta) and isinstance(meta[pi], dict) else {}
        name = m.get("name") or f"param {pi}"
        if a.get("kind") == "scalar":
            if isinstance(a.get("value"), int) and not isinstance(a["value"], bool) \
                    and str(a.get("ctype") or a.get("elem") or "") in _abi.INT_ELEMS:
                ints.append((name, a["value"]))
            continue
        if a.get("kind") != "buffer":
            continue
        lanes = max(1, int(m.get("lanes") or 1))
        eb = _abi.ELEM_BYTES
        count = int(a.get("count") or 0)
        # a plan's dtype can retype the buffer, so its holding counts in bytes, never a lane ratio
        pbytes = m.get("vec_bytes") or (
            lanes * eb[m["elem"]] if m.get("elem") in eb else None)
        if pbytes and a.get("elem") in eb and (
                m.get("vec_bytes") or a["elem"] != m.get("elem")):
            held = count * eb[a["elem"]] // int(pbytes)
            vec = pbytes > eb[a["elem"]]
        else:
            held = count // lanes
            vec = lanes > 1
        base = (_abi.parse_param_type(m.get("type") or "") or {}).get("base") or a.get("elem")
        role = m.get("role") or a.get("role")
        writable = None if role is None else role != "input"
        bufs.append({"label": f"{name} ({held} {base})", "held": held,
                     "writable": writable, "apart": bool(a.get("pack") or a.get("place")),
                     "vector": (f"{name} = {{ n = {count} }} is {held} {base}"
                                if vec else None)})
    if not bufs:
        return None
    said, named = [], []
    if not any(x["apart"] for x in bufs):
        said.append(f"The buffer the worker places right before the {buffer} is "
                    f"{bufs[-1]['label']}.")
        named.append(bufs[-1])
    short = [x for x in bufs if x["writable"] is not False and x["held"] < nthreads]
    if short:
        least = min(x["held"] for x in short)
        big = [f"{n} = {v}" for n, v in ints if v > least]
        kind = "writable buffer(s)" if all(x["writable"] for x in short) else "buffer(s)"
        said.append(
            f"The launch runs {nthreads} threads"
            + (f" ({', '.join(big)})" if big else "")
            + f", and {len(short)} {kind} hold fewer elements than that: "
            + ", ".join(x["label"] for x in short)
            + f". A kernel that {'writes' if kind[0] == 'w' else 'reads or writes'} "
              "one element per thread runs past them: size them to the launch, or "
              "shrink the launch to fit them.")
        named += short
    vec = list(dict.fromkeys(x["vector"] for x in named if x["vector"]))
    if vec:
        said.append(f"The plan counts a vector buffer in its lanes: {'; '.join(vec)}.")
    return " ".join(said).rstrip(".") or None


# regs.py owns the register math; the plan asks it too
residency_words = _regs.residency_words


def _raw_of(res) -> bytes:
    """The trace buffer's bytes: the run returns them as bytes (``raw_params``), since a list of
    a 128 MiB buffer's 33 million words costs seconds and gigabytes; an older result's word list
    is packed back."""
    out = res.outputs[-1]
    if out is not None and "raw" in out:
        return bytes(out["raw"])
    vals = out["values"]
    return struct.pack(f"<{len(vals)}I", *[int(v) & 0xFFFFFFFF for v in vals])


# What a failure of the instrumented run alone means, by CUDA error: the base kernel ran clean beside it on
# the same GPU and inputs.
_INSTRUMENTED_ONLY = (
    ("ILLEGAL_INSTRUCTION",
     "the GPU refused an instruction the trace emitted. That is a sass_trace "
     "defect: report it with the kernel and this request"),
    ("LAUNCH_FAILED",
     "the kernel reached a trap. The traced warp runs several times slower than the kernel as built, so a "
     "kernel that relies on timing between blocks instead of synchronization can trap only when traced"),
    ("ILLEGAL_ADDRESS",
     "the instrumented build touched an address the kernel as built did not. Either the "
     "instrumentation is wrong (a sass_trace defect: report it) or the kernel reads "
     "past its buffers, and the trace buffer's allocation changed what lies there"),
    ("MISALIGNED_ADDRESS",
     "the instrumented build made a misaligned access the kernel as built "
     "did not: a sass_trace defect, report it with the kernel"),
    # the base's own launches passed the same assert with the same inputs and dims
    ("ASSERT",
     "a device-side assert() failed in the traced run only, and the kernel's own launches passed the "
     "same check with the same dims and inputs. So the traced run computed a different value for the "
     "check: either the instrumentation changed the program (a sass_trace defect: report it), or the "
     "checked value depends on timing between blocks (the traced warp runs several times slower) or "
     "on bytes past the end of a buffer (the trace buffer's allocation changes what lies there)"),
)


# The numeric gate's closing sentence for a trace (ktime's speaks of timing).
_GATE_TAIL = (" — the traced run computed different numbers, so this is not "
              "a trace of the kernel as built. There are three causes a trace cannot tell apart: the "
              "kernel reads past one of its buffers (the trace buffer's allocation changes what lies "
              "there; check the buffer sizes against what the grid reads), its result depends on timing "
              "between blocks rather than synchronization (the traced warp runs several times slower), or "
              "the instrumentation changed the program (a sass_trace defect: report it with the kernel)")


def instrumented_failure_words(r) -> Optional[str]:
    """The sentence for an instrumented run that failed beside passing base runs, or None. Each
    error is read in every spelling mcp_result knows (the runtime's cudaError names, CUDA's
    messages, "CUDA error: 700"), not by the driver's name alone (item 21)."""
    from .. import mcp_result
    raw = str((r.detail or {}).get("worker_error") or r.reason or "")
    for token, words in _INSTRUMENTED_ONLY:
        if mcp_result._names_cuda_error(raw, token):
            return (f"{raw} — the base kernel ran clean beside it in the same "
                    f"batch, so the instrumentation made the difference: {words}")
    return None


@budget_clock.bounded
def _param_bytes_slot(build: SasstraceBuild, args_spec: List[dict]) -> None:
    """A captured parameter buffer (docs/IMPORT_BINARY.md §8.8): the trace buffer's pointer must land
    where param-append put it."""
    from ..ktime import driver as _kdriver
    try:
        _kdriver.check_param_bytes_slot(args_spec, build.cubin, build.function,
                                        getattr(build, "param_offset", None))
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e


def run_build(build: SasstraceBuild, base_cubin: bytes, launch: dict,
              args_spec: List[dict], *, first_warp: int = 0, n_warps: int = 1,
              gpu_type: Optional[str] = None, eval_timeout_s: float = 60.0,
              deadline=None, readback_bytes: Optional[int] = None,
              meta: Optional[List[dict]] = None, launches: Optional[list] = None,
              warp_ids=None, sm_set=None) -> RunOutcome:
    """``meta``: the params' names, types and roles, so an overrun names buffers in the kernel's units.
    ``launches``: extended with every launch as ``(raw result, seed expects)``
    (smside_cache.launches), so the serve op can hold each to the sm_side map it read.
    ``warp_ids``: a set of warps in place of the range, on a build planned with ``warp_table``.
    ``sm_set``: a set by SM, ``(smids, in_block)``, on a build planned with ``warp_table`` "sm"."""
    first_warp, n_warps, layout = _selection_and_buffer(build, launch, args_spec, first_warp, n_warps,
                                                        warp_ids, sm_set)
    with _abi.readback_budget(readback_bytes):
        _check_capture_args(build, args_spec)
        buf = buffer_arg(layout, first_warp)
        # the numeric gate's readback: a head and whole-buffer digest of every plain buffer
        args_spec = _kr.gated_args(args_spec)
        # the base reads the plan's outputs; its warm-up and the traced run too when the budget allows,
        # else a head and whole-buffer digest
        def runs_of(checked):
            return [(base_cubin, build.function, launch, list(checked)),
                    (base_cubin, build.function, launch, list(args_spec)),
                    (build.cubin, build.function, launch,
                     list(checked) + [buf])]
        try:
            checked, _lean = _kr.checked_args(args_spec, runs_of)
        except KtimeError as e:
            raise ktime_to_sasstrace(e) from e
        runs = runs_of(checked)
        eval_timeout_s = budget_clock.left(eval_timeout_s)
        where = _kr.Where.current()
        stages.progress("dispatching",
                        f"3 launches on {gpu_type or 'the selected GPU'}: submitting to {where.display}")
        watch = _kr.BoundaryProgress(len(runs), gpu_type or "", where)
        with kbox_client.whole_step_scope():
            results = mcp_exec.run_cubin_batch_mcp(
                runs, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
                progress=watch, readback_storage="auto",
                # the traced run's last param is the trace buffer: its bytes, not a word list,
                # deflated inline when it fits, since rings are mostly unwritten zeros (§2)
                raw_params={2: (len(runs[2][3]) - 1,)},
                zlib_first={2: (len(runs[2][3]) - 1,)})
    stages.progress("reading back", "3 results")
    if launches is not None:
        launches.extend(smside_cache.launches(results))
    warm, base, inst = results
    for label, r in (("the warm-up run of the base kernel", warm),
                     ("the base (uninstrumented) run", base),
                     ("the instrumented run", inst)):
        if not r.ok:
            why = (residency_words(build.kit, launch, build.arch)
                   if r is inst and "COOPERATIVE_LAUNCH_TOO_LARGE" in str(r.reason)
                   else None)
            only = (instrumented_failure_words(r) if r is inst and why is None else None)
            raise SasstraceError("sasstrace_run_failed",
                                 f"{label} failed: {only or r.reason}"
                                 + (f". The likely cause: {why}" if why else ""),
                                 detail=r.detail)
    try:
        # an output the base cannot reproduce itself (a clock, an SM id) is reported unchecked
        gate = _kr.numeric_gate(base, [inst], args_spec, ["the traced run"],
                                base_warm=warm,
                                refusal_tail=_GATE_TAIL)
    except KtimeError as e:
        where = trace_words_read(base, inst, args_spec)
        if where is not None:
            raise SasstraceError(
                "sasstrace_run_failed",
                "the traced run's outputs hold the trace's own tag words where the base run's do not: "
                f"{where}. The likely cause: the kernel reads past the end of one of its buffers, and in "
                "the traced run the trace buffer lies there (the worker places it after the kernel's own), "
                "so the two runs read different bytes and their outputs differ. If so, the launch causes "
                "this, not the instrumentation: size the buffers (or the scalar args that bound the reads) "
                "so every read stays inside its buffer, then trace again. A kernel that computes a tag's "
                f"value itself on the traced path would match too; then the gate's words apply: {e}",
                detail=getattr(e, "detail", None)) from e
        raise ktime_to_sasstrace(e) from e
    raw = _raw_of(inst)
    amap = getattr(build, "addrmap", None)
    addrmap_doc = None
    if amap is not None:
        from . import addrmap as _addrmap
        sms = None
        addrmap_doc = _addrmap.decode(raw, layout, amap, n_warps)
        decoded = Decoded(first_warp=0, n_warps=n_warps, ring_bytes=layout.ring_bytes, warps=[],
                          guard=guard_report(raw, layout))
        if addrmap_doc["warps"]["entered"] != n_warps:
            raise SasstraceError(
                "sasstrace_decode",
                f"{addrmap_doc['warps']['entered']} of the launch's {n_warps} warps wrote their status record, "
                "so the address map does not cover the whole grid (a warp that never entered the copy)")
    else:
        layout, sms = _sm_resolved(raw, layout, launch)
        decoded = _decode_capture(raw, layout, first_warp, args_spec, meta, launch)
    provenance = {}
    per_launch = [mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {}) for r in results]
    try:
        uuids = _kr.batch_gpu_uuids(per_launch)
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e
    for p in per_launch:
        for k in TRACE_PROVENANCE_KEYS:
            if k in p:
                if k == "gpu" and p[k].get("uuid") and not provenance.get(k, {}).get("uuid"):
                    provenance[k] = p[k]
                else:
                    provenance.setdefault(k, p[k])
    # the record keeps the traced launch's page tables and every launch's beside them
    if any("page_side" in p for p in per_launch):
        provenance["page_side"] = per_launch[-1].get("page_side")
        provenance["page_side_launches"] = [p.get("page_side") for p in per_launch]
    for k, v in where.record().items():
        provenance.setdefault(k, v)
    provenance["same_gpu"] = _kr.batch_same_gpu(uuids)
    warnings = []
    for w in decoded.warps:
        for note in w.notes:
            warnings.append(f"warp {w.warp}: {note}")
    if decoded.guard:
        g = decoded.guard
        warnings.append(
            f"the kernel wrote {g['bytes']} byte(s) into the {layout.guard_bytes}-byte zero guard "
            f"in front of the trace header (offsets {g['first']}..{g['last']}): it writes past "
            "the end of one of its own buffers, which the worker places before the trace buffer; "
            "the trace is intact, but check the plan's buffer sizes against what the grid writes"
            + (f". {s}" if (s := overrun_words(args_spec, meta, launch)) else ""))
    if gate.get("partial"):
        warnings.append("the numeric gate compared only the read-back head of "
                        + ", ".join(f"param {pi} ({rb} of {n})"
                                    for pi, rb, n in gate["partial"]))
    nr = gate.get("not_read") or []
    if nr:
        warnings.append("the numeric gate compared nothing for "
                        + ", ".join(f"param {u['param']} ({u['why']})" for u in nr)
                        + ": give it a read_back to check it")
    for u in gate.get("unchecked") or []:
        bs = u.get("base_self") or {}
        how = (f"{bs.get('count', '?')} of {bs.get('n', '?')} element(s)"
               if "count" in bs or not bs.get("sha256_differs")
               else "their whole-buffer digests differ")
        warnings.append(
            f"param {u['param']} is not checked: the base kernel's own two launches differ on it ({how}), so "
            "it is a run-to-run value such as a clock or an SM id, and the traced warp runs slower by design")
    if not gate.get("compared"):
        warnings.append("the numeric gate compared no output: nothing shows the "
                        "instrumented kernel computed what the original does")
    return RunOutcome(decoded=decoded, layout=layout, first_warp=first_warp, sms=sms, addrmap=addrmap_doc,
                      n_warps=n_warps, raw=raw, numeric=gate,
                      base_outputs=list(base.outputs), provenance=provenance,
                      warnings=warnings,
                      operation_timeouts={"scope": "run_stage",
                                          "dispatch_timeout_s": eval_timeout_s},
                      stdout={"base": getattr(base, "stdout", None),
                              "traced": getattr(inst, "stdout", None)})


def _check_capture_args(build: SasstraceBuild, args_spec: List[dict]) -> None:
    """Both capture modes' preflights; the caller owns the readback-budget scope."""
    for pre in (_kr.buffer_cap_refusal(args_spec, own="the trace buffer"),
                _kr.kernel_params_cap_refusal(args_spec, own="the trace buffer"),
                _kr.expand_refusal(args_spec)):
        if pre is not None:
            raise ktime_to_sasstrace(pre)
    _param_bytes_slot(build, args_spec)


def _sm_resolved(raw: bytes, layout: Layout, launch: dict):
    """A set by SM's layout once the run's buffer says which block ran on each chosen SM ->
    ``(layout with its warp ids, sms)``; any other layout as it is, with None. One block an SM is
    what the set states, since an SM's rings are indexed by the SM alone: two traced blocks on one
    SM wrote into the same rings, so the capture refuses instead of returning their mix."""
    if not layout.sm_table:
        return layout, None
    g, b = _dims(launch)
    resolved, sms = layout.sm_resolved(raw, max(1, (b[0] * b[1] * b[2] + 31) // 32))
    over = [s for s in sms if len(s["blocks"]) > 1]
    if over:
        s = over[0]
        raise SasstraceError(
            "one_block_per_sm_broken",
            f"one block per SM does not hold for this launch: SM {s['smid']} ran blocks "
            f"{', '.join(str(x) for x in s['blocks'][:8])}"
            + (f" (and {len(over) - 1} more of the chosen SMs ran several blocks too)" if len(over) > 1 else "")
            + ". No records are returned, because an SM's rings would hold several blocks' records. "
            "Trace the blocks by name (warps: {\"blocks\": [...], \"in_block\": [...]})",
            detail={"sms": sms})
    return resolved, sms


def _decode_capture(raw: bytes, layout: Layout, first_warp: int,
                    args_spec: List[dict], meta, launch: dict, *,
                    partial: bool = False) -> Decoded:
    """Decode the final readback and qualify overwritten-header evidence."""
    try:
        return decode_buffer(raw, layout, first_warp=first_warp, profile=layout.profile, partial=partial)
    except SasstraceError as e:
        suspects = (overrun_words(args_spec, meta, launch)
                    if e.detail.get("header") == "overwritten" else None)
        if suspects is None:
            raise
        raise SasstraceError(e.code, f"{e}. {suspects}", detail=e.detail) from e


def _set_layout(build: SasstraceBuild, launch: dict, warp_ids) -> Layout:
    """The layout of a run that traces a set of warps: ``warp_ids`` are their global indices, sorted and
    distinct. The build must carry the per-warp header table (``warp_table``), and a warpgroup-MMA kernel
    takes whole warpgroups."""
    ids = tuple(int(w) for w in warp_ids)
    total = warps_of_launch(launch)
    table = getattr(build, "table_warps", 0)
    if not table:
        raise SasstraceError(
            "sasstrace_selection",
            "this build traces a range of warps; a set of warps needs a build planned with warp_table")
    if not ids or list(ids) != sorted(set(ids)) or ids[0] < 0:
        raise SasstraceError("sasstrace_selection",
                             f"a set of warps is sorted, distinct global warp indices, got {list(ids)[:8]}")
    validate_warps(ids[0], len(ids))
    if ids[-1] >= total or table != total:
        raise SasstraceError(
            "sasstrace_selection",
            f"the set of warps reaches warp {ids[-1]}, and the launch has {total} warp(s) "
            f"(the build was planned for {table})")
    _check_launch(build, launch)
    _slots.warpgroup_set_check(getattr(getattr(build, "facts", None), "texts", None) or [],
                               getattr(build, "block", (1, 1, 1)), ids)
    return Layout(ring_bytes=build.ring_bytes, n_warps=len(ids), profile=build.profile,
                  keep=getattr(build, "keep", None) or KEEP_NEWEST, table_warps=table, warp_ids=ids)


def _sm_layout(build: SasstraceBuild, launch: dict, sm_set) -> Layout:
    """The layout of a run that traces a set by SM: ``sm_set`` is ``(smids, in_block)``, sorted. The
    run resolves which warps those are (:func:`_sm_resolved`)."""
    smids, in_block = (tuple(int(v) for v in part) for part in sm_set)
    total = warps_of_launch(launch)
    if not getattr(build, "sm_table", False) or getattr(build, "table_warps", 0) != total:
        raise SasstraceError(
            "sasstrace_selection",
            f"a set of warps by SM needs a build planned with warp_table \"sm\" for this launch's "
            f"{total} warp(s)")
    validate_warps(0, len(smids) * len(in_block))
    _check_launch(build, launch)
    # every chosen SM traces the same warps of its block, so block 0 stands for them all
    _slots.warpgroup_set_check(getattr(getattr(build, "facts", None), "texts", None) or [],
                               getattr(build, "block", (1, 1, 1)), in_block)
    return Layout(ring_bytes=build.ring_bytes, n_warps=len(smids) * len(in_block), profile=build.profile,
                  keep=getattr(build, "keep", None) or KEEP_NEWEST, table_warps=total,
                  sm_table=True, sm_set=(smids, in_block))


def _selection_and_buffer(build: SasstraceBuild, launch: dict, args_spec: List[dict],
                          first_warp: int, n_warps: int, warp_ids=None, sm_set=None):
    """-> ``(first traced warp, traced warps, layout)`` of a range, of a set (``warp_ids``), or of
    a set by SM (``sm_set``), whose first warp is 0 until the run resolves it. An address map's build
    runs every warp of the launch, whatever the request names (§3e)."""
    amap = getattr(build, "addrmap", None)
    if amap is not None:
        _check_launch(build, launch)
        total = warps_of_launch(launch)
        return 0, total, Layout(ring_bytes=build.ring_bytes, n_warps=total, profile=build.profile,
                                addrmap_bytes=amap.region_bytes)
    if sm_set is not None:
        layout = _sm_layout(build, launch, sm_set)
        return 0, layout.n_warps, layout
    if warp_ids is not None:
        layout = _set_layout(build, launch, warp_ids)
        return layout.warp_ids[0], layout.n_warps, layout
    if getattr(build, "table_warps", 0):
        raise SasstraceError(
            "sasstrace_selection",
            "this build traces a set of warps (warp_table); a range needs a build planned without it")
    first_warp, n_warps = validate_warps(first_warp, n_warps)
    total = warps_of_launch(launch)
    if first_warp + n_warps > total:
        raise SasstraceError(
            "sasstrace_selection",
            f"warps {first_warp}..{first_warp + n_warps - 1} are outside the "
            f"launch, which has {total} warp(s)")
    _check_launch(build, launch)
    # a traced range never splits a warpgroup (a build without facts names no rows)
    _slots.warpgroup_selection(
        getattr(getattr(build, "facts", None), "texts", None) or [],
        getattr(build, "block", (1, 1, 1)), first_warp, n_warps)
    return first_warp, n_warps, Layout(ring_bytes=build.ring_bytes, n_warps=n_warps, profile=build.profile,
                                       keep=getattr(build, "keep", None) or KEEP_NEWEST)


def _last_row(w, build: SasstraceBuild) -> Optional[dict]:
    """The newest record a warp stored, the row that wrote it and the rows after it. Without a branch the
    warp stopped in those: on B300 both an out-of-bounds load and store ended the trace on the row before."""
    if not w.records:
        return None
    r = w.records[-1]
    tail = getattr(w, "tail", None)
    if tail is not None and tail.seq > r.seq:
        # keep "first": the ring stopped, and its last slot holds the warp's newest record (§2)
        r = tail
    addrs, texts = build.facts.addrs, build.facts.raw_texts
    slots = getattr(build, "slots", None) or []
    # an AR record names the async row, but the warp passed its wait row (or just the row before it)
    passed = r.row
    if r.kind == KIND_AR:
        at = next((s.at for s in slots if s.kind == KIND_AR and s.row == r.row
                   and s.reg == r.reg and getattr(s, "at", None) is not None), None)
        if at is not None:
            passed = at[0] if at[1] == "after" else at[0] - 1
    if r.kind in READ_KINDS:
        # A read record is taken before its row: the warp reached the row, so the row itself is next, and a
        # fault there is the row whose registers (and address) the record holds. It had not run the row
        # only when the row writes a record after it runs: a store or a reduction writes none, so the warp
        # may have run it and moved on (hang_bar's STG before its BAR.SYNC).
        writes = any(s.row == r.row and getattr(s, "at", None) is None and s.kind not in READ_KINDS
                     for s in slots)
        out = {"seq": r.seq, "row": r.row, "pc": int(addrs[r.row]), "sass": texts[r.row],
               "before": True, **({"not_run": True} if writes else {})}
        first_ahead = r.row
    else:
        out = {"seq": r.seq, "row": passed, "pc": int(addrs[passed]), "sass": texts[passed]}
        if passed != r.row:
            out["record_row"] = r.row
        first_ahead = passed + 1
    if first_ahead < len(addrs):
        out["next"] = {"pc": int(addrs[first_ahead]), "sass": texts[first_ahead]}
        # the rows up to the next recording one: stores, branches and barriers record nothing, so the warp
        # stopped among these (a record taken before a row's copy shows the row before it ran)
        recorded = set()
        for sl in slots:
            at = getattr(sl, "at", None)
            recorded.add(sl.row if at is None else at[0] - (at[1] == "before"))
        ahead = []
        for k in range(first_ahead, min(len(addrs), first_ahead + _AHEAD_MAX)):
            ahead.append({"pc": int(addrs[k]), "sass": texts[k]})
            if k in recorded and k != r.row:
                break
        out["ahead"] = ahead
        # one of the memory accesses here faulted, not necessarily `next`
        out["suspects"] = [a for a in ahead if base_opcode(a["sass"]) in _MEM_ROOTS]
    return out


def _stopped(sal: dict, reason, decoded: Decoded, live: List[Decoded],
             build: SasstraceBuild) -> dict:
    """``{trigger, error | timeout_s, reads, warps}``. A fault stops every warp at once; at the watchdog a
    warp whose newest record moved between the last two live reads is "moving", else "stuck"."""
    trigger = sal.get("trigger") or "watchdog"
    newest = [{w.warp: (w.total if w.seen else -1) for w in d.warps} for d in live]
    warps = []
    for w in decoded.warps:
        info = {"warp": w.warp, "records": w.total, "last": _last_row(w, build)}
        if not w.seen:
            info["state"] = "not_started"
        elif trigger == "error":
            info["state"] = "stopped"
        elif len(newest) < 2:
            # fewer than two live reads cannot tell moving from stuck; "stopped" is a fault's state
            info["state"] = "unknown"
        else:
            info["state"] = ("moving" if newest[-1].get(w.warp) != newest[-2].get(w.warp) else "stuck")
        if w.missing:
            info["missing"] = len(w.missing)
        warps.append(info)
    out = {"trigger": trigger,
           "reads": [{"phase": s.get("phase"), "t_s": s.get("t_s")}
                     for s in sal.get("snapshots") or []],
           "warps": warps}
    if trigger == "error":
        out["error"] = str(sal.get("error") or reason or "")
    else:
        out["timeout_s"] = sal.get("timeout_s")
        out["live_reads"] = len(live)
    if sal.get("errors"):
        out["read_errors"] = list(sal["errors"])
    return out


@budget_clock.bounded
def run_crash(build: SasstraceBuild, launch: dict, args_spec: List[dict], *,
              first_warp: int = 0, n_warps: int = 1, gpu_type: Optional[str] = None,
              eval_timeout_s: float = 10.0, deadline=None,
              readback_bytes: Optional[int] = None,
              meta: Optional[List[dict]] = None, launches: Optional[list] = None,
              warp_ids=None, sm_set=None) -> RunOutcome:
    """Crash mode: one traced launch; a launch that finishes decodes as usual with ``stopped`` None.
    ``launches``, ``warp_ids`` and ``sm_set`` are as :func:`run_build` takes them."""
    first_warp, n_warps, layout = _selection_and_buffer(build, launch, args_spec, first_warp, n_warps,
                                                        warp_ids, sm_set)
    kt = len(args_spec)
    with _abi.readback_budget(readback_bytes):
        _check_capture_args(build, args_spec)
        ok, why = mcp_exec.salvage_on_error_supported()
        if not ok:
            raise SasstraceError(
                "sasstrace_crash_unsupported",
                f"crash mode needs a KernelBox server that reads a failed or hung "
                f"launch's buffers (kbox_help('salvage'), on_error): {why}")
        buf = buffer_arg(layout, first_warp)
        eval_timeout_s = budget_clock.left(eval_timeout_s)
        where = _kr.Where.current()
        stages.progress("dispatching",
                        f"1 traced launch on {gpu_type or 'the selected GPU'} under a {eval_timeout_s:g} "
                        "s watchdog: the trace is read even if the kernel faults or hangs")
        watch = _kr.BoundaryProgress(1, gpu_type or "", where)
        (r,) = mcp_exec.run_cubin_batch_mcp(
            [(build.cubin, build.function, launch, list(args_spec) + [buf])],
            gpu_type=gpu_type, eval_timeout_s=eval_timeout_s, progress=watch,
            readback_storage="auto", raw_params={0: (kt,)},
            salvage={"params": [kt], "snapshots": CRASH_SNAPSHOTS,
                     "interval_s": CRASH_INTERVAL_S, "on_error": True})
    stages.progress("reading back", "the trace buffer")
    if launches is not None:
        launches.extend(smside_cache.launches([r]))
    warnings = ["crash mode: one traced launch with no base run and no numeric "
                "gate, so nothing checks that the traced run computed what the kernel as built computes"]
    stopped = None
    if r.ok:
        raw = _raw_of(r)
        layout, sms = _sm_resolved(raw, layout, launch)
        decoded = _decode_capture(raw, layout, first_warp, args_spec, meta, launch)
        warnings.append("crash mode: the kernel finished inside its watchdog")
    else:
        sal = r.salvage or {}
        snaps = [s for s in sal.get("snapshots") or [] if kt in (s.get("buffers") or {})]
        final = next((s for s in reversed(snaps) if s.get("phase") in ("after_kill", "after_error")), None)
        if final is None:
            errs = "; ".join(sal.get("errors") or [])
            raise SasstraceError(
                "sasstrace_run_failed",
                f"the traced run failed ({r.reason}) and no read of the trace buffer "
                f"came back with it" + (f": {errs}" if errs else ""),
                detail=r.detail)
        raw = bytes(final["buffers"][kt])
        try:
            layout, sms = _sm_resolved(raw, layout, launch)
        except SasstraceError as e:
            # the launch faulted or hung, which is what the caller came for: say that first
            raise SasstraceError(e.code, f"the traced launch stopped ({r.reason}), and {e}", detail=e.detail) from e
        decoded = _decode_capture(raw, layout, first_warp, args_spec, meta, launch, partial=True)
        live = []
        for snap in snaps:
            if snap.get("phase") != "live":
                continue
            try:
                live.append(decode_buffer(bytes(snap["buffers"][kt]), layout,
                                          first_warp=first_warp, profile=build.profile,
                                          partial=True))
            except SasstraceError as e:
                warnings.append(f"the live read at {snap.get('t_s')} s did not decode: {e}")
        stopped = _stopped(sal, r.reason, decoded, live, build)
    provenance = dict(mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {}))
    for k, v in where.record().items():
        provenance.setdefault(k, v)
    try:
        provenance["same_gpu"] = _kr.batch_same_gpu(_kr.batch_gpu_uuids([provenance]))
    except KtimeError as e:
        raise ktime_to_sasstrace(e) from e
    for w in decoded.warps:
        for note in w.notes:
            warnings.append(f"warp {w.warp}: {note}")
    if decoded.guard:
        g = decoded.guard
        warnings.append(
            f"the kernel wrote {g['bytes']} byte(s) into the {layout.guard_bytes}-byte "
            f"zero guard in front of the trace header (offsets {g['first']}.."
            f"{g['last']}): it writes past the end of one of its own buffers"
            + (f". {s}" if (s := overrun_words(args_spec, meta, launch)) else ""))
    return RunOutcome(decoded=decoded, layout=layout, first_warp=first_warp, sms=sms,
                      n_warps=n_warps, raw=raw, numeric={}, base_outputs=[],
                      provenance=provenance, warnings=warnings,
                      operation_timeouts={"scope": "run_stage",
                                          "dispatch_timeout_s": eval_timeout_s},
                      stdout={"base": None, "traced": getattr(r, "stdout", None)},
                      stopped=stopped)
