"""ktime runner: every instrumented shard and the base kernel in one GPU dispatch.

Each shard's own outputs must equal the base run's (docs/KTIME_PLAN.md D6/D7, gate 4); then
merge and report. The ktime buffer is the last kernel argument (the cuda-edit param-append).
Records are keyed by the warp's global index (D11) and laid out over the union of the warps any
shard captured, so the merge aligns warp for warp.
"""
from __future__ import annotations

import array
import functools
import dataclasses
import hashlib
import json
import os
from rsi_core import names as _names
import struct
import sys
from typing import List, Optional

import numpy as np

from .. import mcp_exec, operation_budget as budget_clock, smside_cache, stages
from . import regcount as regcount_mod
from . import merge as merge_mod
from . import report as report_mod
from . import schedule as schedule_mod
from . import select as select_mod
from . import timebase as timebase_mod
from . import gpu_state as gpu_state_mod
from .model import (LIFETIME_RECORD_MODES, META_WORDS, KtimeError, WarpFilter,
                    RECORD_LAYOUT_DETAILED_V1, RECORD_LAYOUT_DETAILED_V2,
                    RECORD_LAYOUTS, initial_batch_launches, slot0_offset)
from .. import abi as _abi
from .output_gate import (GATE_HEAD, _exact, _tol_of, discarded_args, gate_warning_texts,
                          gated_args, lean_args, leg_failure, numeric_gate, printed_record,
                          unchecked_fields)
from .boundary import (BoundaryProgress, Where, _session_lane, _warm_up_refusal, batch_gpu_uuids,
                       batch_same_gpu)


#: array('I') is the u32 wire word here (little-endian, 4 bytes)
_U32_ARRAY = array.array("I").itemsize == 4 and sys.byteorder == "little"


def exit_block_settle(build) -> dict:
    """The exit block's settle before its stores, in ns and as NANOSLEEP rows."""
    from . import epilogue
    req = (getattr(build, "plan_summary", None) or {}).get("request") or {}
    ns = int(req.get("settle_ns") or 0)
    return {"exit_block_settle_ns": ns, "exit_block_nanosleeps": len(epilogue.nanosleep_rows(ns))}


# D11: the ktime buffer must fit the result-leg byte budget; the driver falls back to a counted
# filter when it would not.
def readback_budget_bytes() -> int:
    """The request's ``readback_bytes`` (abi.readback_budget), else the env's."""
    return _abi.readback_total_bytes()


def _read_back_max() -> int:
    """The buffer ceiling in u32 words: the byte budget over 4, sasspatch's args_spec bound."""
    return readback_budget_bytes() // 4


def launch_words(table_words: int, warp_slots: int, words_per_warp: int,
                 dual: Optional[dict] = None, filt: Optional[dict] = None,
                 smem_ring: Optional[dict] = None) -> int:
    """u32 words of one launch's clock buffer: header, table words (D18 region L), records.

    ``filt``: a discard spread reaches ``(M - 1) * 128`` bytes and one record past the discard
    slot, at this launch's stride. ``dual``: at least what the dual layout names.
    ``smem_ring``: when ``storage == 'global'``, reserve aligned ring slots after records."""
    words = slot0_offset(table_words) // 4 + int(words_per_warp) * int(warp_slots)
    if filt and filt.get("discard_spread"):
        from . import direct as direct_mod
        n, m = int(filt["discard_slot"]), int(filt["discard_spread"])
        need = (slot0_offset(table_words) + 4 * int(words_per_warp) * (n + 1)
                + (m - 1) * direct_mod.DISCARD_LINE)
        words = max(words, -(-need // 4))
    if dual is not None:
        from . import dual_decode as dual_mod
        words = max(words, dual_mod.buffer_bytes(dual) // 4)
    if isinstance(smem_ring, dict) and smem_ring.get("storage") == "global":
        rb = int(smem_ring["bytes"])
        rec_end = int(smem_ring.get("records_end_bytes") or (4 * words))
        discard = int(bool(smem_ring.get("discard_ring")))
        need_bytes = rec_end + rb + (int(warp_slots) + discard) * rb
        words = max(words, -(-need_bytes // 4))
    elif getattr(smem_ring, "storage", None) == "global":
        rb = int(smem_ring.bytes)
        rec_end = int(getattr(smem_ring, "records_end_bytes", 0) or (4 * words))
        discard = int(bool(getattr(smem_ring, "discard_ring", False)))
        need_bytes = rec_end + rb + (int(warp_slots) + discard) * rb
        words = max(words, -(-need_bytes // 4))
    return words


def buffer_fits(nbytes: int) -> bool:
    """Does a buffer of ``nbytes`` read back in one item under the budget in effect?"""
    return int(nbytes) <= readback_budget_bytes()


def buffer_cap_refusal(args_spec, *, own: str = "ktime's own clock buffer",
                       gpu_state=None) -> Optional[KtimeError]:
    """``ktime_no_budget`` when the kernel's buffers plus ktime's own (and the GPU-state record)
    exceed the KernelBox worker's per-launch cap, else None.

    The cap is the worker's, read from kerneltools (``mcp_exec.worker_max_buffers``); without
    kerneltools there is no check and the worker refuses at dispatch."""
    cap = mcp_exec.worker_max_buffers()
    if cap is None:
        return None
    # mcp_exec.build_run_item's count: a pack group's members share one worker output
    groups, n = set(), 0
    for a in (args_spec or ()):
        if not isinstance(a, dict) or a.get("kind") != "buffer":
            continue
        pk = a.get("pack")
        if isinstance(pk, dict) and pk.get("group") is not None:
            groups.add(pk["group"])
        else:
            n += 1
    total = n + len(groups)
    state = gpu_state is not None and gpu_state_mod.validate(gpu_state).on
    own_n = 2 if state else 1
    if total + own_n <= cap:
        return None
    packed = (f" and {len(groups)} pack group(s) ({total} worker buffers)" if groups else "")
    whose = (f"{own} and the GPU-state record (gpu_state) would be buffers {total + 1} and "
             f"{total + 2}" if state else f"{own} would be buffer {total + 1}")
    return KtimeError("ktime_no_budget",
                      f"the KernelBox worker takes at most {cap} buffers per launch "
                      f"(kbox_protocol.h MAX_BUFS, read from "
                      f"kerneltools.launch_limits.WORKER_MAX_BUFFERS) and this kernel has {n} "
                      f"unpacked buffer parameter(s){packed}: {whose}. Fix: pack buffers into "
                      f"groups (the plan's [pack] / packs: one pointer per group), or give the "
                      f"kernel fewer buffer parameters"
                      + (", or leave gpu_state off" if state else ""),
                      {"buffers": n, "pack_groups": len(groups), "ktime_buffers": own_n,
                       "cap": cap})


def kernel_params_cap_refusal(args_spec, *,
                              own: str = "ktime's own clock buffer") -> Optional[KtimeError]:
    """``ktime_param_cap`` when a tensor-map kernel (kernelParams path) has no room for the
    appended parameter, else None; the dispatch gate would refuse only after every build."""
    rows = [a for a in (args_spec or ()) if isinstance(a, dict)]
    if not any(a.get("kind") == "tensor_map" for a in rows):
        return None
    from rsi_core.tensormap import MAX_KERNEL_PARAMS
    n = sum(1 for a in rows if not a.get("hidden"))
    if n + 1 <= MAX_KERNEL_PARAMS:
        return None
    return KtimeError("ktime_param_cap",
                      f"this kernel takes a tensor map, so it launches through the kernelParams "
                      f"path, which holds at most {MAX_KERNEL_PARAMS} parameters "
                      f"(WORKER_MAX_KERNEL_PARAMS), and it has {n}: {own} would be parameter "
                      f"{n + 1}. A run and profile launch it; instrumenting it needs a kernel "
                      f"with at most {MAX_KERNEL_PARAMS - 1} parameters",
                      {"params": n, "cap": MAX_KERNEL_PARAMS})


def expand_refusal(args_spec, names=None) -> Optional[KtimeError]:
    """The dispatch expansion cap (``mcp_exec.seed_preflight``) as ``ktime_dispatch_expand``,
    or None: refused before any shard is built."""
    why = mcp_exec.seed_preflight(args_spec, names=names)
    if why is None:
        return None
    return KtimeError(
        "ktime_dispatch_expand",
        # no fixed "Fix:": the dispatch's text names the routes that pass on this worker
        f"the dispatch would refuse this run's arguments: {why}",
        {"reason": why})


def _driver_mod():
    # lazy: the driver imports this module's neighbours
    from . import driver
    return driver


def _check_launch(build, launch: dict):
    g = tuple((list(launch.get("grid", [1, 1, 1])) + [1, 1, 1])[:3])
    b = tuple((list(launch.get("block", [1, 1, 1])) + [1, 1, 1])[:3])
    if g != tuple(build.grid) or b != tuple(build.block):
        raise KtimeError("ktime_launch_mismatch",
                         f"the instrumented cubins bake grid {tuple(build.grid)} / block "
                         f"{tuple(build.block)} into their slot math, but the launch is grid {g} "
                         f"/ block {b}; rebuild for this launch")
    shmem = int(launch.get("shmem", 0) or 0)
    # only a shard with ktime's own shared memory reads the planned dynamic shared bytes
    grown = any(_grown_shmem(sh) is not None for sh in build.shards)
    if grown and shmem != int(getattr(build, "shmem", 0) or 0):
        raise KtimeError("ktime_launch_mismatch",
                         f"the build was planned for {getattr(build, 'shmem', 0)} dynamic shared "
                         f"bytes (D14, D22: ktime's shared memory sits after them), but the "
                         f"launch asks for {shmem}; rebuild for this launch")


def _grown_shmem(sh) -> Optional[int]:
    """The dynamic shared bytes a shard launches with when ktime keeps shared memory of its own
    after the kernel's: a shared-memory ring (D14) or a counters area (D22). None otherwise."""
    ring = getattr(sh, "smem_ring", None)
    if ring and ring.get("storage") != "global":
        return int(ring["shmem_ring"])
    counters = getattr(sh, "counters", None)
    if counters:
        return int(counters["shmem"])
    return None


def _shard_launch(sh, launch: dict) -> dict:
    """A shard with ktime's own shared memory grows the launch's dynamic shared bytes to it."""
    grown = _grown_shmem(sh)
    return launch if grown is None else dict(launch, shmem=grown)


#: Bytes in front of the record the kernel writes (sasstrace's guard, sasstrace/model.py): the
#: worker allocates the record after the kernel's own buffers, so a kernel that writes past the end
#: of its last buffer lands here first, and the run refuses instead of decoding records the stray
#: stores may have reached (guard_overrun).
#: A plan whose 4096-float y took 16384 floats wrote 48 KiB into live records and drew a 1.41G-cycle
#: wait (KTIME-BIGWAIT).
GUARD_BYTES = 64 << 10
#: The word the guard holds, so a stray store of zero shows too (the record after the guard stays
#: zero-filled, which its decoders rely on). The run seeds only these bytes: the worker zero-fills
#: the rest, and a staged seed ships without its zero tail (mcp_exec SeedEncoder.seed).
GUARD_FILL = b"KTGD"
#: The fields of each dispatch's provenance a ktime document's ``run_provenance`` keeps (and a
#: probe's, ktime/probe.py). Where it ran comes first, the endpoint by its digest and by its URL only
#: under KSCOPE_KEEP_ENDPOINT_URLS (saved_endpoint.py); exec_side is the locality domain the plan's
#: [exec] ran on (one dispatch, one domain).
RUN_PROVENANCE_KEYS = ("transport", "boundary", "endpoint_id", "endpoint", "gpu", "submission_id",
                       "duration_s", "queue_wait_s", "agent", "dispatch", "posture",
                       "posture_downgraded", "posture_requested", "exec_side", "batch_timing")


def _guarded(arg: dict, g: int) -> dict:
    """A u32 buffer ``arg`` with ``g`` guard words of GUARD_FILL in front of it; the kernel's
    pointer is past them, so its layout is unchanged."""
    if not g:
        return arg
    return dict(arg, count=arg["count"] + g, read_back=arg["read_back"] + g, init="bytes",
                seed_bytes=GUARD_FILL * g, ptr_offset=4 * g)


def _guard_under_ceiling(words: int, guard_words: int) -> int:
    """``guard_words`` in 256-byte steps, cut to what the read-back ceiling leaves a buffer of
    ``words`` u32 words, and never below zero. KernelBox checks each buffer's read_back against
    the budget on its own, so the dispatch's inline total (fit_guard_words) is not enough: a
    buffer that rides the volume counts nothing there, yet its guard can still push it over."""
    return max(0, min(int(guard_words), _read_back_max() - int(words))) // 64 * 64


def _buf_arg(words: int, ring: bool = False, guard_words: int = 0) -> dict:
    """The ktime buffer's run_cubin@1 arg; ``ring`` adds ring_bytes advice to the refusal.
    ``guard_words`` go in front of the record (_guarded), as many as the read-back ceiling leaves
    (_guard_under_ceiling)."""
    cap = _read_back_max()
    if words > cap:
        raise KtimeError("ktime_no_budget",
                         f"ktime buffer of {words} words ({4 * words / (1 << 20):.1f} MiB) "
                         f"exceeds the run path's read_back ceiling of {cap} words under the "
                         f"result-leg budget of {readback_budget_bytes() / (1 << 20):.0f} MiB. "
                         f"Fix: readback_bytes on the request (the CLI's --readback-bytes, the "
                         f"SDK's readback_bytes, the serve body's readback_bytes), "
                         + ("a smaller ring (ring_bytes), " if ring else "")
                         + "warps.early (counted mode), a smaller grid or fewer points",
                         {"buffer_words": words, "ceiling_words": cap,
                          "budget_bytes": readback_budget_bytes()})
    return _guarded({"kind": "buffer", "elem": "u32", "count": words, "init": "zero",
                     "read_back": words}, _guard_under_ceiling(words, guard_words))


def build_drains(build) -> bool:
    """D21: did the build append the drain's two pointers (driver.builder), so every shard's
    launch carries them in front of its record?"""
    return any((getattr(sh, "smem_ring", None) or {}).get("drain") for sh in build.shards)


def drain_sizes_of(sh):
    """The ``DrainSizes`` of a drained shard's record (D21), or None."""
    dr = (getattr(sh, "smem_ring", None) or {}).get("drain")
    if not dr:
        return None
    from .driver.ringdrain import DrainSizes
    return DrainSizes.from_record(dr["sizes"])


def _drain_args(sh) -> List[dict]:
    """D21: the fixed and pool buffers of a drained shard, zero-filled and read back
    ``count_prefixed`` (row 0 whole, then the rows some warp wrote; the pool's slots up to its
    counter). A shard of the same build without the drain names the same two parameters with
    small buffers nothing reads back."""
    sizes = drain_sizes_of(sh)
    if sizes is None:
        return [{"kind": "buffer", "elem": "u32", "count": 4, "init": "zero", "read_back": 0}
                for _ in range(2)]
    out = []
    for nbytes, ret in ((sizes.fixed_bytes, sizes.fixed_return()),
                        (sizes.pool_bytes, sizes.pool_return())):
        out.append({"kind": "buffer", "elem": "u32", "count": nbytes // 4, "init": "zero",
                    "read_back": nbytes // 4,
                    "prefixed": {k: ret[k] for k in ("header_bytes", "record_bytes")}})
    return out


def _u32_bytes(vals) -> bytes:
    """An output's u32 ``values`` back to its bytes."""
    # one C pass; the masked struct path packs the same bytes
    if _U32_ARRAY:
        try:
            return array.array("I", vals).tobytes()
        except (OverflowError, TypeError):
            pass
    return struct.pack(f"<{len(vals)}I", *[int(v) & 0xFFFFFFFF for v in vals])


def drain_buffers(outputs) -> tuple:
    """D21: the fixed and pool buffers of a drained run, the two outputs in front of the record,
    each as its raw bytes or its u32 values packed; None for a buffer the run did not return."""
    def one(out) -> Optional[bytes]:
        if out is None:
            return None
        if "raw" in out:
            return bytes(out["raw"])
        return _u32_bytes(out["values"]) if "values" in out else None
    outs = list(outputs)
    return tuple(one(out) for out in outs[-3:-1]) if len(outs) >= 3 else (None, None)


def debug_safe_entry(entry: dict) -> dict:
    """A shard entry for the KTIME_DEBUG_DIR dump, which is JSON: a drained shard's buffers
    (D21) and zero-copy global-memory ring views are summarized by size so dumps stay JSON-safe."""
    out = entry
    drain = entry.get("drain")
    if drain:
        out = {**out, "drain": [None if b is None else len(b) for b in drain]}
    gr = entry.get("global_rings")
    if gr is not None:
        out = {**out, "global_rings": {
            "warps": len(gr),
            "non_empty": sum(1 for x in gr if x is not None),
            "words_per_warp": next((len(x) for x in gr if x is not None), 0),
        }}
    return out


def split_guard(raw: bytes, guard_bytes: int):
    """``(sasstrace.decode.zero_guard report of the first guard_bytes against GUARD_FILL, the
    record after them)``: the buffer as the worker reads it back, its own or a salvage read's,
    guard first."""
    from ..sasstrace.decode import zero_guard
    return zero_guard(bytes(raw[:guard_bytes]), GUARD_FILL), raw[guard_bytes:]


def guard_overrun(hits, args_spec, launch, what: str = "ktime's record") -> Optional[KtimeError]:
    """ktime_kernel_overrun when the kernel wrote into a launch's guard, else None. ``hits``:
    ``(label, guard bytes, zero_guard report)`` per launch. Any write refuses a finished capture:
    the kernel writes past the end of one of its own buffers, and nothing bounds how far (the rows
    of a strided overrun can step over the guard), so no record can be trusted. A fault or hang
    read keeps its partial record and warns with the text instead, because that record is the
    only account of where the kernel was."""
    from ..sasstrace.runner import overrun_words
    hit = [(label, g, rep) for label, g, rep in hits if rep]
    if not hit:
        return None
    where = overrun_words(args_spec, None, launch, "record")
    names = ", ".join(f"{label} {rep['bytes']} B at offsets {rep['first']}..{rep['last']}"
                      for label, _g, rep in hit)
    return KtimeError("ktime_kernel_overrun",
                      f"the kernel writes past the end of one of its own buffers: it wrote into "
                      f"the guard in front of {what} ({names}), so the records may be "
                      f"overwritten too and none can be trusted. Fix: the plan's buffer sizes "
                      f"against what the grid writes" + (f" ({where})" if where else ""),
                      {"guard": [dict(rep, shard=label, guard_bytes=g) for label, g, rep in hit]})


def guard_notes(launches, what: str = "ktime's record") -> List[str]:
    """The reply's warning for each guard size under GUARD_BYTES that a capture's launches ran
    with, naming those launches, so that nobody reads a capture with a smaller guard, or none, as
    guarded. ``launches``: ``(label, guard bytes)`` per launch, where the bytes are the guard the
    arg carried (its ``ptr_offset``), not the size asked for, because the read-back ceiling may
    cut it (_guard_under_ceiling). Only the read-back budget makes a guard smaller (that ceiling,
    or fit_guard_words), so each line names it as the reason. A launch with the whole guard adds
    nothing, and a launch with no guard gets its own words, never "0 of 65,536 bytes". Each line
    speaks only of the launches it names, because another launch of the same capture may carry a
    larger guard."""
    sizes: dict = {}
    for label, g in launches:
        if int(g) < GUARD_BYTES:
            sizes.setdefault(int(g), []).append(label)
    lines = []
    for g, labels in sorted(sizes.items()):
        who = labels[0] if len(labels) == 1 else ", ".join(labels[:-1]) + " and " + labels[-1]
        where = "that launch" if len(labels) == 1 else "those launches"
        if g <= 0:
            lines.append(f"{who} ran with no overrun guard in front of {what}, because the "
                         f"read-back budget left no room for one, so in {where} no guard catches "
                         f"a stray store past the end of the kernel's own buffers")
        else:
            lines.append(f"{who} ran with an overrun guard of {g:,} of the usual {GUARD_BYTES:,} "
                         f"bytes in front of {what}, because the read-back budget left no room "
                         f"for the whole guard, so in {where} a stray store past the end of the "
                         f"kernel's own buffers is caught only within those {g:,} bytes")
    return lines


def fit_guard_words(count, guarded: int = 1) -> int:
    """The guard words each of ``guarded`` read-back launches gets: GUARD_BYTES, or what the
    readback budget leaves once every other read is counted, so the guard never changes what a
    capture reads, refuses or times. ``count(g)``: the dispatch's readback bytes with ``g`` guard
    words per launch. The guard grows the buffers, which can move the dispatch past a size at
    which returns change form (mcp_exec AUTO_WHOLE_BYTES), so the guarded layout is counted again
    and the guard halves until it fits. This counts only the dispatch's inline total, while
    KernelBox also checks each buffer's read_back on its own, so each buffer arg cuts the guard
    further to what the read-back ceiling leaves it (_guard_under_ceiling), and ``count`` sees
    that cut. A caller therefore splits a read with the guard its arg carries (``ptr_offset``),
    which may be less than this."""
    budget = readback_budget_bytes()
    g = max(0, min(GUARD_BYTES, (budget - count(0)) // max(1, guarded))) // 256 * 64
    while g and count(g) > budget:
        g = g // 2 // 64 * 64
    return g


def dispatch_readback_bytes(runs, pre_launch=None) -> int:
    """The inline readback of ``(cubin, name, launch, args_spec)`` runs in one dispatch, counted
    as ``mcp_exec.spec_inline_bytes`` counts it."""
    return sum(mcp_exec.spec_inline_bytes(spec, readback_storage="auto", pre_launch=pre_launch)
               for *_, spec in runs)


def checked_args(gated: List[dict], layout, pre_launch=None) -> tuple:
    """-> ``(args, lean)`` for the runs the gate compares with the base.

    The full gated readback when ``layout(args)``'s dispatch fits the budget, else
    :func:`lean_args`. When even that does not fit because a tolerance-compared output must read
    back whole, refuse before dispatch, naming it."""
    budget = readback_budget_bytes()
    if dispatch_readback_bytes(layout(gated), pre_launch) <= budget:
        return gated, False
    lean = lean_args(gated)
    runs = layout(lean)
    need = dispatch_readback_bytes(runs, pre_launch)
    tol = [pi for pi, a in enumerate(gated) if isinstance(a, dict) and a.get("kind") == "buffer"
           and a.get("digest") is True and not _exact(a)
           and int(a.get("read_back") or 0) > GATE_HEAD]
    if need > budget and tol:
        reading = sum(1 for *_, sp in runs if any(int(sp[pi].get("read_back") or 0) for pi in tol))
        names = ", ".join(f"param {pi} (atol={_tol_of(gated[pi])[0]:g} "
                          f"rtol={_tol_of(gated[pi])[1]:g})" for pi in tol)
        raise KtimeError("ktime_no_budget",
                         f"{names} is compared within a tolerance, so each of the {reading} "
                         f"launches the numeric gate checks must read it back whole (a "
                         f"whole-buffer digest cannot judge a tolerance): the dispatch asks for "
                         f"{need} bytes, over the readback budget of {budget}. Fix: "
                         f"readback_bytes on the request, a smaller read_back, ktime_compare "
                         f"indices on that buffer, an exact compare (no tol), or fewer shards",
                         {"need_bytes": need, "budget_bytes": budget, "params": tol,
                          "launches": reading})
    return lean, True


def real_slot_warp(slot: int, wf, wpb: int, warps_total: int) -> Optional[int]:
    """The global warp a captured-mode ``slot`` holds, or None past the filter's real slots
    (D17's discard slot maps outside the filter and is never decoded)."""
    from . import lifetime as lifetime_mod
    wid = lifetime_mod.slot_warp(slot, wf, wpb)
    if wid < 0 or wid >= warps_total:
        return None
    cta = wid // wpb
    in_head = wf.ctas is None or wf.ctas[0] <= cta <= wf.ctas[1]
    in_tail = wf.tail_ctas is not None and wf.tail_ctas[0] <= cta <= wf.tail_ctas[1]
    if not (in_head or in_tail):
        return None
    if wf.warp_in_cta is not None and wid % wpb != wf.warp_in_cta:
        return None
    return wid


def dual_of(build) -> Optional[dict]:
    """D17 dual copy: the build's ``plan_summary.direct.dual`` layout, or None for one copy."""
    ps = getattr(build, "plan_summary", None) or {}
    d = ((ps.get("direct") or {}).get("dual") if isinstance(ps, dict) else None)
    if d is None:
        return None
    if not isinstance(d, dict) or not d:
        # read as one copy, region L's words would pass for direct records
        raise KtimeError("ktime_identity_gate", f"direct.dual is present but unreadable: {d!r}")
    from . import dual_decode as dual_mod
    dual_mod.check_dual(d)
    return dict(d)


def check_dual_build(build, dual: dict) -> None:
    """A dual-copy layout needs one lifetime slot per warp of the grid and no SM filter (its
    warps are its ranges)."""
    bx, by, bz = (list(build.block) + [1, 1, 1])[:3]
    gx, gy, gz = (list(build.grid) + [1, 1, 1])[:3]
    total = gx * gy * gz * ((bx * by * bz + 31) // 32)
    if int(dual["lifetime_slots"]) != total:
        raise KtimeError("ktime_identity_gate",
                         f"direct.dual: {dual['lifetime_slots']} lifetime slots, the grid has "
                         f"{total} warps")
    wf = getattr(build, "warps", None)
    if wf is not None and getattr(wf, "smids", None) is not None:
        raise KtimeError("ktime_selection",
                         f"a dual-copy direct capture takes its warps from its ranges "
                         f"({dual['ranges']}); an SM filter (smids {list(wf.smids)}) cannot "
                         f"narrow it. Fix: drop 'smids', or name the warps by ctas")


def direct_log_of(build, sh) -> Optional[dict]:
    """D17 phase 2: the firing log layout of measured shard ``sh``: its own, else the plan's when
    the build has this one shard; None without a log (a plan log with no ``K`` is the sizing
    alone: ``direct.log_why`` says why none was placed)."""
    own = getattr(sh, "direct_log", None)
    if own:
        return dict(own)
    shards = getattr(build, "shards", None) or []
    if len(shards) != 1 or shards[0] is not sh:
        return None
    ps = getattr(build, "plan_summary", None) or {}
    lg = (ps.get("direct") or {}).get("log") if isinstance(ps, dict) else None
    return dict(lg) if isinstance(lg, dict) and lg.get("K") else None


def shard_meta(sh) -> dict:
    """One ``shards[]`` row of the artifact (D11). A shard is named by its cubin's SHA-256: the
    build directory is gone when the op returns, and a path would publish a local layout."""
    sched = getattr(sh, "sched", None) or {}
    return {"id": sh.shard,
            "cubin_sha": hashlib.sha256(sh.cubin).hexdigest(),
            "identity": sh.identity, "notes": sh.notes,
            "points": [q.point.pid for q in sh.planned],
            # D5: the exit block's gather tier, in-place windows, gather MOVs and slot size
            "store_path": sched.get("store_path"),
            "store_widths": sched.get("store_widths"),
            "store_cache": sched.get("store_cache", "normal"),
            "store_width": sched.get("store_width", "auto"),
            "inplace": sched.get("inplace"),
            "block_movs": sched.get("block_movs"),
            # D5: the rows the exit epilogue added and the block's yield policy
            "exit_rows_added": sched.get("exit_rows_added"),
            # D5: {pc: "uniform" | "counted"} per EXIT
            "exit_modes": sched.get("exit_modes"),
            "exit_yield": sched.get("exit_yield"),
            # D5: inserted rows' wait bits the stale prune dropped (None: it did not run)
            "stale_pruned": sched.get("stale_pruned"),
            "words_per_warp": sched.get("words_per_warp"),
            # D11: clock-array index of the exit-time global timer (None with timebase off)
            "gt_slot": getattr(sh, "gt_slot", None),
            # D5: the indices of the block's own start and end stamps
            "block_slots": (list(sh.block_slots)
                            if getattr(sh, "block_slots", None) else None),
            # D5: the global timer words beside them
            "timer_slots": (list(sh.timer_slots)
                            if getattr(sh, "timer_slots", None) else None),
            # D5: the global timer read behind the entry stamp, and the layout that names it
            "record_layout_id": (getattr(sh, "record_layout", None)
                                 or RECORD_LAYOUT_DETAILED_V1),
            "entry_timer_slot": getattr(sh, "entry_timer_slot", None),
            "entry_timer": sched.get("entry_timer"),
            "entry_timer_why": sched.get("entry_timer_why"),
            # D14.7: the shared-memory ring's layout; None without a ring
            "ring": getattr(sh, "smem_ring", None),
            # D17 phase 2: absent without a log, so a phase-1 document is unchanged
            **({"direct_log": dict(sh.direct_log)}
               if getattr(sh, "direct_log", None) else {})}


def check_record_layout(sh) -> str:
    """The shard's per-warp record layout, or a refusal when this decoder does not know it or it
    disagrees with the entry timer word. A build pickled before the field is ``@1``."""
    layout = getattr(sh, "record_layout", None) or RECORD_LAYOUT_DETAILED_V1
    et = getattr(sh, "entry_timer_slot", None)
    if layout not in RECORD_LAYOUTS or (layout == RECORD_LAYOUT_DETAILED_V2) != (et is not None):
        raise KtimeError("ktime_identity_gate",
                         f"shard {getattr(sh, 'shard', '?')}: per-warp record layout {layout!r} "
                         f"(entry timer word {et}) is not one this decoder reads "
                         f"({', '.join(RECORD_LAYOUTS)}); rebuild with this engine",
                         {"record_layout": layout, "entry_timer_slot": et,
                          "known": list(RECORD_LAYOUTS)})
    return layout


def _entry_timer_why(build) -> Optional[str]:
    """Why no measured shard stored the entry timer word (D5), or None when one did."""
    shards = list(getattr(build, "shards", None) or ())
    if any(getattr(sh, "entry_timer_slot", None) is not None for sh in shards):
        return None
    for sh in shards:
        why = (getattr(sh, "sched", None) or {}).get("entry_timer_why")
        if why:
            return why
    return "the build stored no entry timer word (an older build)"


def validate_l2_start(value, *, hang: bool = False) -> Optional[str]:
    """A request's ``l2_start`` -> the value, or ``ktime_selection``: an unknown state, or
    ``warm`` for a hang capture, whose kernel may never finish its warm launch."""
    if value is None:
        return None
    from rsi_core.l2_policy import resolve_l2
    try:
        state, _mode = resolve_l2({"l2_start": value}, label="ktime")
    except ValueError as e:
        raise KtimeError("ktime_selection", str(e)) from e
    if hang and state == "warm":
        raise KtimeError("ktime_selection",
                         "l2_start 'warm' launches the kernel once before the capture, and a hang "
                         "capture's kernel may not finish: ask full-clean, full-dirty or none")
    return value


@dataclasses.dataclass
class TimedBase:
    """``ktime {time}`` (D12): one timed launch of the uninstrumented cubin, last in the
    capture's dispatch, so the GPU is warm from the shards. The caller gives KernelBox's
    ``benchmark``; the runner sets ``result`` (that launch's RunResult, its stats in
    ``mcp_result["benchmark"]``) or ``left_out`` (why it did not ride). The capture never reads
    it: its launches, gate and document are a capture's without it."""
    benchmark: dict
    result: object = None
    left_out: Optional[str] = None


@budget_clock.bounded
def run_build(build, base_cubin: bytes, launch: dict, args_spec: List[dict], *, gpu_type: str,
              eval_timeout_s: float = 60.0, texts=None, pcs=None, deadline=None,
              readback_bytes: Optional[int] = None, l2_start: Optional[str] = None,
              gpu_state=None, time_base: Optional[TimedBase] = None,
              launches: Optional[list] = None) -> dict:
    """-> the ktime@1 document (report.assemble output).

    ``gpu_state`` (D12): the GPU-state kernel runs right before every measured shard and the
    duration control; a hang capture refuses one. ``readback_bytes``: this request's result-leg
    budget (D14.7), else the build's, else the env's. ``l2_start``: the L2 state every launch
    starts from (kbox_help('l2_start')); ``warm`` launches each cubin once, uncaptured, first.
    ``time_base``: one more launch of the base, timed, after the shards (:class:`TimedBase`).
    ``launches``: extended with every launch as ``(raw result, seed expects)``
    (smside_cache.launches), so the serve op can hold each to the sm_side map it read."""
    budget = readback_bytes or getattr(build, "readback_bytes", None)
    from .driver import validate_readback_bytes
    validate_readback_bytes(budget)
    hang_run = getattr(build, "hang_layout", None) is not None
    validate_l2_start(l2_start, hang=hang_run)
    gstate = gpu_state_mod.validate(gpu_state)
    if hang_run:
        gpu_state_mod.hang_refusal(gstate)
    state, wire, note = mcp_exec.l2_start_request(l2_start, what="the ktime capture")
    # warm = the kernel's normal run: L2 is warmed by the uninstrumented base, never by the
    # shard being captured
    warm_kernel = (mcp_exec.WarmKernel(bytes(base_cubin), build.function, dict(launch),
                                       mcp_exec.kernel_param_count(args_spec)) if state == "warm"
                   else None)
    with _abi.readback_budget(budget), mcp_exec.l2_start_scope(wire, warm_kernel=warm_kernel):
        if hang_run:
            from . import hang
            if time_base is not None:
                time_base.left_out = "a hang capture runs no base launch to time"
            doc = hang.run(build, launch, args_spec, gpu_type=gpu_type,
                           eval_timeout_s=eval_timeout_s, launches=launches)
        else:
            doc = _run_build(build, base_cubin, launch, args_spec, gpu_type=gpu_type,
                             eval_timeout_s=eval_timeout_s, texts=texts, pcs=pcs,
                             deadline=deadline, **({"gpu_state": gstate} if gstate.on else {}),
                             **({"time_base": time_base} if time_base is not None else {}),
                             launches=launches)
    # a hang capture that hung returns no result, so no echo confirms the prep
    doc.update(mcp_exec.l2_start_record(wire, echoed=not hang_run
                                        or (doc.get("hang") or {}).get("outcome") == "completed"))
    if warm_kernel is not None:
        # which kernel warmed L2 (every item's l2_warm echo was checked)
        doc["l2_warm"] = mcp_exec.l2_warm_record(warm_kernel)
    ibl = doc.get("initial_batch_launches")
    if state == "warm" and isinstance(ibl, dict) and isinstance(ibl.get("total"), int):
        # every item launched its cubin once more, uncaptured
        ibl["l2_warm"] = ibl["total"]
        ibl["total"] *= 2
    if note:
        doc.setdefault("warnings", []).append(note)
    return doc


@dataclasses.dataclass
class CaptureLaunch:
    """One cubin's warm-up and retained launch, with its decoder layout."""
    role: str
    cubin: bytes
    launch: dict
    function: str = ""
    artifact: object = None
    ordinal: int = -1
    stride: int = 0
    words: int = 0
    warmup: object = None
    result: object = None
    raw: bytes = b""
    decoded: object = None
    timer_ref: object = None
    # {warp: buffer slot} when the records are the buffer's own slots (captured mode, detailed)
    slots: object = None
    # a measured launch's timebase.samples
    samples: object = None
    # (guard bytes in front of the record, sasstrace.decode.zero_guard of them) once read back
    guard: tuple = (0, None)
    # D21: (fixed, pool) bytes a drained shard's launch wrote, once read back
    drain: object = None

    @property
    def label(self):
        return ("the duration shard" if self.role == "duration" else
                f"shard {self.artifact.shard}" if self.artifact is not None else "base")

    def totals(self, warps):
        sh = self.artifact
        return report_mod.warp_totals(warps, sh.slot_of_pid, sh.entry_slot,
                                      [q.point.pid for q in sh.planned if q.point.kind == "exit"])

    def role_record(self):
        return {"role": self.role, **({"shard": self.artifact.shard}
                if self.artifact is not None else {})}


@dataclasses.dataclass
class CaptureBatch:
    """Ordered worker protocol with named base, measurement and duration legs."""
    base: CaptureLaunch
    variants: list
    args: list
    warm_args: list
    # guard words in front of each measured launch's record (size_guard, GUARD_BYTES)
    guard_words: int = 0
    # D21: every launch carries the drain's two buffers in front of its record (build_drains)
    drains: bool = False

    @classmethod
    def prepare(cls, build, base_cubin, launch, args, dual):
        filt = (((getattr(build, "plan_summary", None) or {}).get("direct") or {}).get("filter"))
        table_words = int(getattr(build, "table_words", 0) or 0)
        parts = [("measurement", sh) for sh in build.shards] + (
            [("duration", build.duration_shard)] if build.duration_shard is not None else [])
        for _role, sh in parts:
            check_record_layout(sh)
        if dual is not None:
            check_dual_build(build, dual)
        variants = []
        for ordinal, (role, sh) in enumerate(parts):
            stride = sh.sched["words_per_warp"]
            variants.append(CaptureLaunch(
                role=role, cubin=sh.cubin, launch=_shard_launch(sh, launch), artifact=sh, ordinal=ordinal,
                stride=stride, words=launch_words(
                    table_words, build.warp_slots, stride,
                    dual if role == "measurement" else None, filt,
                    smem_ring=(getattr(sh, "smem_ring", None) if role == "measurement" else None))))
        return cls(CaptureLaunch("base", base_cubin, launch, build.function), variants,
                   args, discarded_args(args), drains=build_drains(build))

    @property
    def measurements(self):
        return [leg for leg in self.variants if leg.role == "measurement"]

    @property
    def duration(self):
        return next((leg for leg in self.variants if leg.role == "duration"), None)

    @property
    def roles(self):
        return [(leg, warmup) for leg in [self.base] + self.variants for warmup in (True, False)]

    def variant_indices(self, *, warmup):
        return [i for i, (leg, discarded) in enumerate(self.roles)
                if leg is not self.base and discarded == warmup]

    def size_guard(self, checked, pre_launch=None) -> None:
        """Each measured launch's guard (fit_guard_words), the timed launch's reads counted too,
        since it carries the GPU-state record."""
        timed = (self.base.cubin, self.base.function, self.base.launch, list(self.warm_args))

        def count(g):
            self.guard_words = g
            return dispatch_readback_bytes(self.runs(checked) + [timed], pre_launch)
        self.guard_words = fit_guard_words(count, len(self.variants))

    def runs(self, checked):
        runs = [(self.base.cubin, self.base.function, self.base.launch, list(checked)),
                (self.base.cubin, self.base.function, self.base.launch, list(self.args))]
        for leg in self.variants:
            ring = bool(getattr(leg.artifact, "smem_ring", None))
            arg = _buf_arg(leg.words, ring=ring, guard_words=self.guard_words)
            leg.guard = (int(arg.get("ptr_offset", 0)), None)
            # D21: the drain's two buffers sit in front of the record, as the builder appended
            drain = _drain_args(leg.artifact) if self.drains else []
            runs.extend([(leg.cubin, self.base.function, leg.launch, list(self.warm_args)
                          + [dict(a, read_back=0) for a in drain] + [dict(arg, read_back=0)]),
                         (leg.cubin, self.base.function, leg.launch,
                          list(checked) + drain + [arg])])
        return runs

    def raw_params(self, runs) -> dict:
        """The params each measured launch reads back as bytes: its record, the last param,
        and with the drain (D21) the two buffers in front of it."""
        n = 3 if self.drains else 1
        return {i: tuple(range(len(runs[i][3]) - n, len(runs[i][3])))
                for i in self.variant_indices(warmup=False)}

    def bind(self, responses):
        roles = self.roles
        if len(responses) != len(roles):
            raise KtimeError("ktime_run_failed",
                f"the boundary returned {len(responses)} launches for {len(roles)} named capture legs")
        for (leg, warmup), response in zip(roles, responses):
            if warmup:
                leg.warmup = response
            else:
                leg.result = response


def _timed_launch(capture: CaptureBatch, runs: list, pre_launch, timed: TimedBase):
    """The timed base launch (the base's cubin and launch, nothing read back), or None with
    ``timed.left_out`` saying why: it rides only while the dispatch still fits the server's
    item cap and the readback budget with it, so it never refuses a capture."""
    run = (capture.base.cubin, capture.base.function, capture.base.launch,
           list(capture.warm_args))
    why = mcp_exec.dispatch_count_refusal(len(runs) + 1)
    if why is None and dispatch_readback_bytes(runs + [run], pre_launch) > readback_budget_bytes():
        why = f"its readback would pass the dispatch's budget of {readback_budget_bytes()} bytes"
    if why is not None:
        timed.left_out = f"the timed launch did not fit the capture's dispatch: {why}"
        return None
    return run


def _take_timed(results: list, n_capture: int, timed: TimedBase) -> list:
    """The capture's results; the last one, the timed launch's, goes to ``timed.result``. A
    dispatch that answered another count keeps them all, so the capture's own check refuses."""
    if len(results) != n_capture + 1:
        timed.left_out = f"the boundary answered {len(results)} launches for {n_capture + 1}"
        return results
    timed.result = results[-1]
    return results[:-1]


def _check_waves(summary: Optional[dict], results: list) -> None:
    """D7 THE SAME WAVES: the plan counted the grid's waves on ``num_sms`` SMs. Count them again on
    the SMs the run reports (its [exec] domain's, else the device's); a declaration that takes the
    launch to more waves there than the kernel's own count refuses, since the timing is then not
    the kernel's, and a persistent grid whose CTAs wait on each other could have hung. It runs
    before the shards' warm-up failures are read, so a shard that failed for the added wave says
    so; a hang ends the dispatch and leaves no count to read."""
    regs = (summary or {}).get("registers") or {}
    w = regs.get("waves")
    if regs.get("mode") != "same-waves" or not isinstance(w, dict):
        return
    ran = None
    for r in results:
        res = getattr(r, "mcp_result", None)
        if isinstance(res, dict):
            side, gpu = res.get("exec_side"), res.get("gpu")
            ran = ((side or {}).get("sm_count") if isinstance(side, dict) else None) \
                or ((gpu or {}).get("num_sms") if isinstance(gpu, dict) else None)
            if ran:
                break
    if not isinstance(ran, int) or ran == w["num_sms"]:
        return
    arch = ((summary or {}).get("identity") or {}).get("arch")
    waves = regcount_mod.Waves(w["ctas"], w["threads"], ran, w["smem_ctas"])
    base, declared = waves.at(regs["base"], arch), waves.at(regs["declared"], arch)
    if declared <= base:
        return
    raise KtimeError("ktime_run_failed",
                     f"the plan counted the grid's waves on {w['num_sms']} SMs, but the run went to a "
                     f"GPU with {ran}: there the declared {regs['declared']} registers take {declared} "
                     f"waves where the kernel's own {regs['base']} take {base}, so the timing is not "
                     f"the kernel's, and a shard that failed may have failed for it (register_mode "
                     f"'same-waves', D7). Fix: register_mode 'same-occupancy', or on the CLI name "
                     f"that GPU (--gpu-type) or its SM count (--num-sms {ran}); a serve takes the "
                     f"count from the GPU catalog, which then holds the wrong one for this GPU",
                     {"reason": "waves", "num_sms_planned": w["num_sms"], "num_sms_run": ran,
                      "waves_base": base, "waves_declared": declared})


def _run_build(build, base_cubin: bytes, launch: dict, args_spec: List[dict], *, gpu_type: str,
               eval_timeout_s: float = 60.0, texts=None, pcs=None, deadline=None,
               gpu_state=None, time_base: Optional[TimedBase] = None,
               launches: Optional[list] = None) -> dict:
    operation_timeouts = {"scope": "run_stage", "dispatch_timeout_s": eval_timeout_s,
                          "remaining_total_s_at_run_start": budget_clock.left()}
    _check_launch(build, launch)
    # the last guard before the GPU for a caller of run_build alone
    gstate = gpu_state_mod.validate(gpu_state)
    for pre in (buffer_cap_refusal(args_spec, gpu_state=gstate),
                kernel_params_cap_refusal(args_spec), expand_refusal(args_spec)):
        if pre is not None:
            raise pre
    # docs/IMPORT_BINARY.md §8.8: the clock buffer's pointer must land where param-append put it
    for sh in list(build.shards) + ([build.duration_shard] if build.duration_shard is not None
                                    else []):
        _driver_mod().check_param_bytes_slot(args_spec, sh.cubin, build.function,
                                             getattr(build, "param_offset", None),
                                             extra_ptrs=2 if build_drains(build) else 0)
    # Every cubin launches twice and the first launch is discarded: a first run pays cold
    # instruction- and constant-cache misses (a cold constant load shifted run 8's anchors by
    # 50 % on B200). Every plain buffer reads back a head and its digest for the numeric gate.
    args_spec = gated_args(args_spec)
    from . import lifetime as lifetime_mod
    # the lifetime record's run (D2.4), which a counters capture rides (D22)
    asked_mode = (getattr(build, "plan_summary", None) or {}).get("request", {}).get("capture_mode")
    minimal = asked_mode in LIFETIME_RECORD_MODES
    dur = build.duration_shard
    table_words = int(getattr(build, "table_words", 0) or 0)
    dual = dual_of(build)
    capture = CaptureBatch.prepare(build, base_cubin, launch, args_spec, dual)
    # D12: the GPU-state kernel runs before every measured launch (never the base or a warm-up),
    # so the shards and the control start from the same state; its record counts in the budget
    state_pre = (gpu_state_mod.pre_launch(gstate, build.arch) if gstate.on else None)
    # The readback budget is per dispatch: the base reads the plan's outputs, a discarded warm-up
    # nothing; the base's warm-up and the measured launches read them too when they fit, else
    # head plus digest (lean_args).
    checked, lean = checked_args(args_spec, capture.runs, state_pre)
    capture.size_guard(checked, state_pre)
    runs = capture.runs(checked)
    timed = (_timed_launch(capture, runs, state_pre, time_base) if time_base is not None
             else None)
    sent = runs + [timed] if timed is not None else runs
    state_runs = capture.variant_indices(warmup=False) if state_pre is not None else []
    eval_timeout_s = budget_clock.left(eval_timeout_s)
    operation_timeouts["effective_dispatch_timeout_s"] = eval_timeout_s
    where = Where.current()
    stages.progress("dispatching",
                    f"{len(sent)} launches on {gpu_type}: submitting to {where.display}")
    watch = BoundaryProgress(len(sent), gpu_type, where)
    # One worker for the whole batch on a box: the launches are state-equivalent by the
    # boundary's contract, and each launch past the worker reserve spawned a daemon (0.3 s).
    from .. import kbox_client
    lane = _session_lane(where)
    token = kbox_client.set_session_opt(lane)
    try:
        # one capture = one dispatch: the server's short lane (studio/kernelbox/docs/MCP_QUEUE.md)
        with kbox_client.whole_step_scope():
            all_results = mcp_exec.run_cubin_batch_mcp(
                sent, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
                progress=watch, readback_storage="auto",
                share_identical_cubins=lane is True,
                # a shard's warm-up is read for `ok` only: its clock buffer is never paged home
                discard_returns=capture.variant_indices(warmup=True),
                # a measured launch's clock buffer (its last param) comes back as bytes, and
                # with the drain (D21) its two buffers too
                raw_params=capture.raw_params(runs),
                **({"pre_launch": state_pre, "pre_launch_runs": state_runs}
                   if state_pre is not None else {}),
                **({"per_run": {len(runs): {"benchmark": time_base.benchmark}}}
                   if timed is not None else {}))
    finally:
        kbox_client.reset_session_opt(token)
    stages.progress("reading back", f"{len(sent)} results")
    if launches is not None:
        # The timed launch too: it read the map in the same dispatch. One that failed before it
        # ran names no chip and is left to the timing's own failure words, so an optional
        # timing never costs the capture.
        ran = [r for i, r in enumerate(all_results) if timed is None or i != len(runs) or r.ok
               or ((getattr(r, "mcp_result", None) or {}).get("gpu") or {}).get("uuid")]
        launches.extend(smside_cache.launches(ran))
    if timed is not None:
        all_results = _take_timed(all_results, len(runs), time_base)
    capture.bind(all_results)
    labels = [leg.label for leg in capture.variants]
    warm = capture.base.warmup
    if not warm.ok:
        refusal = _warm_up_refusal(warm, base_cubin, build, launch, args_spec,
                                   gpu_type, eval_timeout_s, where)
        try:
            budget_clock.left()
        except budget_clock.BudgetExpired as exc:
            exc.detail = refusal.detail
            raise
        raise refusal
    budget_clock.left()
    base = capture.base.result
    if not base.ok:
        raise KtimeError("ktime_run_failed",
                         f"the base (uninstrumented) run failed: "
                         f"{base.reason}", detail=base.detail)
    # After the base's own runs, at the kernel's count, and before the shards': a shard the
    # added wave kept from co-residing says why it failed.
    _check_waves(getattr(build, "plan_summary", None), all_results)
    # a forced build whose run fails or whose outputs differ refuses as every run does, and
    # says first that an unproven pair it shipped can be the cause
    forced = schedule_mod.outcome_of(getattr(build, "plan_summary", None))["forced_pairs"]
    for leg in capture.variants:
        if not leg.warmup.ok:
            # the base ran clean above, so a fault here is the instrumented copy's own, or under
            # force maybe an unproven pair's
            exc = leg_failure(f"the warm-up run of {leg.label}", leg.warmup, base_ok=True,
                              forced=bool(forced))
            raise schedule_mod.forced_refusal(exc, forced) if forced else exc
    # gate 4; the duration variant runs the same kernel, so it is gated like a shard
    provenance = [mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {})
                  for r in all_results]
    uuids = batch_gpu_uuids(provenance)
    # Missing GPU echoes stay unknown; submitted cubin hashes never become worker identities.
    # Where it ran comes first (the envelope's boundary and endpoint), so two boundaries' runs
    # never read as one series (docs/GPU_BACKENDS.md).
    run_provenance = {}
    for p in provenance:
        for k in RUN_PROVENANCE_KEYS:
            if k in p:
                if k == "gpu" and p[k].get("uuid") and not run_provenance.get(k, {}).get("uuid"):
                    run_provenance[k] = p[k]
                else:
                    run_provenance.setdefault(k, p[k])
    for k, v in where.record().items():
        run_provenance.setdefault(k, v)
    # the boundary's own clocks, under the phase they belong to (never summed)
    batch = next((p["batch"] for p in provenance if isinstance(p.get("batch"), dict)), None)
    tl = (batch or {}).get("timeline") or {}
    if isinstance(tl.get("submit_to_placed_s"), (int, float)):
        stages.phase_add(where.admitted_phase, tl["submit_to_placed_s"] * 1000.0,
                         "submit -> placed")
    if isinstance(tl.get("placed_to_finished_s"), (int, float)):
        stages.phase_add("running", tl["placed_to_finished_s"] * 1000.0, "placed -> finished")
    if isinstance(tl.get("collecting_s"), (int, float)):
        stages.phase_add("reading back", tl["collecting_s"] * 1000.0, "collecting on the boundary")
    under = "running" if tl else "dispatching"
    for key, label in (("queue_wait_s", "waiting for a GPU slot"),
                       ("duration_s", "running (boundary dispatch)")):
        val = run_provenance.get(key)
        if isinstance(val, (int, float)):
            stages.phase_add(under, val * 1000.0, label)
    if batch is not None:
        run_provenance["batch"] = batch
    run_provenance.update(scope="one run_cubin_batch dispatch",
        same_gpu=batch_same_gpu(uuids),
        launches=[{**capture.roles[i][0].role_record(), "warmup": capture.roles[i][1],
                   "gpu_identity_observed": isinstance(uuids[i], str) and bool(uuids[i]),
                   **({"kernels": p["kernels"]} if "kernels" in p else {}),
                   **{k: p[k] for k in ("input_transform", "mlop",
                                        "exec_side", "page_side")
                      if k in p},
                   "worker_timings": {k: v for k, v in p.get("worker_timings", {}).items()
                                      if k in ("seed_s", "readback_s", "run_s", "container_total_s")
                                      and isinstance(v, (int, float))}}
                  for i, p in enumerate(provenance)])
    try:
        gate = numeric_gate(base, [leg.result for leg in capture.variants], args_spec, labels,
                            base_warm=warm, forced=bool(forced))
    except KtimeError as exc:
        if not forced:
            raise
        raise schedule_mod.forced_refusal(exc, forced) from None
    gate_warnings = gate_warning_texts(gate, args_spec)
    compared = gate["compared"]
    # printf lines per measured launch, as multisets: warp order is not the kernel's
    printed = printed_record(base, [leg.result for leg in capture.variants], labels)
    if printed and printed.get("warning"):
        gate_warnings.append(printed.pop("warning"))
    # a build made before the warp filter existed has no filter
    wf = getattr(build, "warps", None) or WarpFilter()
    bx, by, bz = (list(build.block) + [1, 1, 1])[:3]
    wpb = (bx * by * bz + 31) // 32
    gx, gy, gz = (list(build.grid) + [1, 1, 1])[:3]
    warps_total = gx * gy * gz * wpb
    # a lifetime record stores no warp index: its slot names the warp (lifetime.slot_warp)
    decode = (functools.partial(lifetime_mod.decode,
                                warp_of=lambda s: lifetime_mod.slot_warp(s, wf, wpb))
              if minimal else merge_mod.decode_buffer)

    def _raw_of(res) -> bytes:
        out = res.outputs[-1]
        if out is not None and "raw" in out:
            return out["raw"]
        return _u32_bytes(out["values"])

    discarded_of: dict = {}
    # D17: a dual-copy capture's region D holds the instrumented copy's records and region L
    # every other warp's lifetime; under a ctas range the discard slot follows the range's slots
    discard = ((((getattr(build, "plan_summary", None) or {}).get("direct")
                 or {}).get("filter") or {}).get("discard_slot"))

    def _records(leg):
        """-> ``({global warp index: record}, tried, dropped)`` for one launch.

        Captured mode reads every slot (smids filtered on the host). Counted mode: ``tried`` is
        what the counters handed out, ``dropped`` those with no slot; a handed-out slot nobody
        wrote is reported, never read as unfired. D11 ring law: a record whose head and tail
        ranks differ, or whose rank does not map to its slot, is discarded and counted."""
        raw, wpw, label = leg.raw, leg.stride, leg.label
        rank_slot = getattr(leg.artifact, "rank_slot", None)
        if dual is not None and leg.role == "measurement":
            from . import dual_decode as dual_mod
            if int(dual["words_per_warp"]) != int(wpw):
                raise KtimeError("ktime_identity_gate",
                                 f"{label}: direct.dual says {dual['words_per_warp']} words per "
                                 f"warp, the shard {wpw}")
            out = {}
            for r in dual_mod.direct_records(raw, dual):
                if (wf.smids is not None and r["exit_id"]
                        and not wf.smids[0] <= r["smid"] <= wf.smids[1]):
                    continue
                out[r["warp"]] = r
            return out, len(out), 0
        if not wf.counted:
            # D18 dual: region L sits in the table words before slot 0
            recs = (decode(raw, build.warp_slots, wpw, table_words) if table_words and not minimal
                    else decode(raw, build.warp_slots, wpw))
            out = {}
            # slot k holds warp k unless the filter maps slots (a CTA range, a tail, one warp
            # per CTA, D17 ranges)
            plain = (wf.ctas is None and wf.tail_ctas is None and wf.warp_in_cta is None
                     and not wf.ranges)
            leg.slots = None if minimal else {}
            for slot, r in enumerate(recs):
                if discard is not None and slot >= discard:
                    # D17: the slot every warp outside the ctas range stored to
                    continue
                if (wf.smids is not None and r["exit_id"]
                        and not wf.smids[0] <= r["smid"] <= wf.smids[1]):
                    continue
                wid = ((slot if slot < warps_total else None) if plain
                       else real_slot_warp(slot, wf, wpb, warps_total))
                if wid is None:
                    # D17: the discard slot past the real ones
                    continue
                r["warp"] = wid            # the launch's own record: no copy
                out[wid] = r
                if leg.slots is not None:
                    leg.slots[wid] = slot
            if minimal:
                # no stored warp index: the warps of one CTA must name one SM
                lifetime_mod.check_cta_sms(out.values(), wpb)
            return out, (build.warp_slots if discard is None else discard), 0
        per = int(wf.slots_per_domain)
        if wf.smids is not None:
            # per-SM counters: SM s owns slots [s * per, (s + 1) * per)
            table = merge_mod.decode_table(raw, table_words)
            n_sm = wf.smids[1] - wf.smids[0] + 1
            counts = table[:n_sm]
            tried = sum(counts)
            recs = decode(raw, build.warp_slots, wpw, table_words)
            handed = [(s * per + j, j, wf.smids[0] + s)
                      for s, c in enumerate(counts) for j in range(min(c, per))]
        else:
            tried = merge_mod.decode_header(raw)
            counts = [tried]
            n = min(tried, build.warp_slots)
            recs = decode(raw, n, wpw)
            handed = [(slot, slot, None) for slot in range(n)]
        # without a ring a count past the cap stored nothing; a ring overwrites the first ones
        dropped = (0 if wf.ring_slots else sum(max(0, c - per) for c in counts))
        out = {}
        bad_rank = 0
        for slot, j, smid in handed:
            r = recs[slot]
            if not r["exit_id"]:
                gate_warnings.append(f"{label}: slot {slot} was handed out by the counter but "
                                     f"never written (exit_id 0); dropped")
                continue
            if smid is not None and r["smid"] != smid:
                gate_warnings.append(f"{label}: slot {slot} belongs to SM {smid} but its record "
                                     f"says SM {r['smid']}; dropped")
                continue
            if rank_slot is not None and rank_slot + 1 < len(r["clocks"]):
                head, tail = r["clocks"][rank_slot], r["clocks"][rank_slot + 1]
                if head != tail or wf.ring_slot(head) != j:
                    bad_rank += 1
                    continue
                r = dict(r, rank=head)
            if r["warp"] in out or r["warp"] >= warps_total:
                gate_warnings.append(
                    f"{label}: slot {slot} names warp {r['warp']}, which "
                    f"{'another slot already holds' if r['warp'] in out else 'is outside the grid'}; dropped")
                continue
            out[r["warp"]] = r
        if bad_rank:
            discarded_of[label] = bad_rank
            gate_warnings.append(f"{label}: {bad_rank} ring record(s) discarded: the head and "
                                 f"tail ranks differ or the rank does not map to the slot (two "
                                 f"warps shared the slot and interleaved, D11 THE RING LAW)")
        return out, tried, dropped

    for leg in capture.variants:
        g = leg.guard[0]
        rep, leg.raw = split_guard(_raw_of(leg.result), g)
        leg.guard = (g, rep)
        if drain_sizes_of(leg.artifact) is not None:
            leg.drain = drain_buffers(leg.result.outputs)
    overrun = guard_overrun([(leg.label, *leg.guard) for leg in capture.variants], args_spec,
                            launch)
    if overrun is not None:
        raise overrun
    # each launch whose guard the read-back budget cut, or left out, says so (guard_notes)
    gate_warnings.extend(guard_notes([(leg.label, leg.guard[0]) for leg in capture.variants]))
    for leg in capture.variants:
        leg.decoded = _records(leg)
    # the union of the warps any measured shard captured; the duration variant uses it too
    ids = sorted(set().union(*(set(leg.decoded[0]) for leg in capture.measurements)))
    known = {}
    for leg in capture.variants:
        for wid, r in leg.decoded[0].items():
            known.setdefault(wid, r)

    def _group_rows(leg) -> list:
        """One launch's records as select.choose_groups reads them."""
        sh = leg.artifact
        recs = [r for r in leg.decoded[0].values() if r["exit_id"]]
        tot, _ex = leg.totals(recs)
        gt = getattr(sh, "gt_slot", None)
        rows = []
        for r, t in zip(recs, tot):
            es = sh.entry_slot
            e = r["clocks"][es] if es is not None and r["clocks"][es] else None
            # a captured timer word is a stamp even when it reads 0 (a wrap lands there)
            g = (r["clocks"][gt] if gt is not None and gt < len(r["clocks"]) else None)
            rows.append({"warp": r["warp"], "cta": r["warp"] // wpb,
                         "smid": r["smid"], "entry_clk": e, "total": t,
                         "exit_clk": (e + t) if (e is not None and t is not None) else None,
                         "exit_ns": g, "rank": r.get("rank")})
        return rows

    # D5 timebase: the SM clock rate from the block's clock/timer pairs pooled over every
    # measured launch, and each launch's timer unwrap reference (timebase.py)
    tb_samples = []
    for leg in capture.measurements:
        sh = leg.artifact
        leg.samples = timebase_mod.samples(
            leg.decoded[0].values(), sh.entry_slot,
            getattr(sh, "block_slots", None),
            getattr(sh, "timer_slots", None), shard=sh.shard,
            # D5: the entry timer gives the body's own (clock, timer) span
            entry_timer_slot=getattr(sh, "entry_timer_slot", None))
        tb_samples += leg.samples
    clock_ghz = (lifetime_mod.align_records(capture.measurements[0].decoded[0].values(), build.arch)
                 if minimal else timebase_mod.clock_rate(
                     tb_samples, build.arch, body_why=_entry_timer_why(build)))
    # entry times are worked back at the body's measured rate, else the nominal, else the block's
    ghz = clock_ghz["body"] if clock_ghz else None
    ghz_how = clock_ghz.get("method") if clock_ghz else None
    for leg in capture.measurements:
        sh = leg.artifact
        ts = (sh.gt_slot,) if minimal else getattr(sh, "timer_slots", None)
        if ts:
            leg.timer_ref = timebase_mod.unwrap_ref(
                r["clocks"][ts[0]] for r in leg.decoded[0].values()
                if r["exit_id"] and ts[0] < len(r["clocks"]))

    # D11 warp groups: chosen from the reference launch (shard 0) and tagged in every shard, so
    # rows stay one per warp; each other launch's own choice is compared and reported
    group_of, group_info = {}, None
    if wf.groups and build.shards:
        # counted mode keeps the first warps to finish, so its groups are by exit order (D11)
        gwf = dataclasses.replace(wf, by="exit") if wf.counted else wf
        reference = capture.measurements[0]
        group_of, group_info = select_mod.choose_groups(gwf, _group_rows(reference), build.arch,
                                                        measured_ghz=ghz, measured_how=ghz_how)
        agreement = []
        for leg in capture.measurements[1:]:
            own, _info = select_mod.choose_groups(gwf, _group_rows(leg), build.arch,
                                                  measured_ghz=ghz, measured_how=ghz_how)
            rec = {"shard": leg.artifact.shard}
            for tag in ("early", "late"):
                ref = {w for w, g in group_of.items() if g in (tag, "both")}
                mine = {w for w, g in own.items() if g in (tag, "both")}
                if ref or mine:
                    # an empty reference or a wider own choice is a difference too
                    rec[tag] = {"same": len(ref & mine), "of": max(len(ref), len(mine))}
            agreement.append(rec)
        group_info["per_shard_agreement"] = agreement
        gate_warnings.extend(group_info.get("notes") or ())
        if any(v.get("same") != v.get("of") for a in agreement
               for v in a.values() if isinstance(v, dict)):
            gate_warnings.append("the early / late groups are the reference launch's (shard 0); "
                                 "another shard's own first and last warps differ "
                                 "(summary.selection.warps.per_shard_agreement)")

    def _laid_out(leg, wids=None) -> list:
        sh, d, wpw = leg.artifact, leg.decoded[0], leg.stride
        gt_slot, block_slots = getattr(sh, "gt_slot", None), getattr(sh, "block_slots", None)
        entry_slot = sh.entry_slot
        timer_slots = getattr(sh, "timer_slots", None) if leg.role == "measurement" else None
        ref = leg.timer_ref
        # each warp's entry time from its block sample, the one the rate pooled
        times = (timebase_mod.entry_times(leg.samples, ghz, ref)
                 if timer_slots is not None and ghz and ref is not None else {})
        out = []
        block_top = (max(block_slots) if block_slots else None) \
            if block_slots is not None else None
        for wid in (ids if wids is None else wids):
            r = d.get(wid)
            if r is None:
                # not captured in this launch: clocks unfired, meta from the launch that did
                k = known[wid]
                r = {"smid": k["smid"], "exit_id": k["exit_id"], "flags": k["flags"], "warp": wid,
                     "clocks": [0] * (wpw - META_WORDS)}
            row = {**r, "warp": wid, "cta": wid // wpb, "warp_in_cta": wid % wpb}
            if gt_slot is not None and gt_slot < len(r["clocks"]):
                # a stamp even when 0; None where this launch holds no record of the warp
                row["exit_ns"] = (r["clocks"][gt_slot] if (r["exit_id"] and wid in d) else None)
            if block_slots is not None and (block_top is None or block_top < len(r["clocks"])):
                # D5: the block's start and end stamps, entry-relative; None where one did not fire
                es = entry_slot
                e = (r["clocks"][es] if es is not None and r["clocks"][es] else None)
                bs, be = ((r["clocks"][block_slots[0]], r["clocks"][block_slots[1]])
                          if len(block_slots) == 2 else (r["clocks"][b] for b in block_slots))
                if r["exit_id"] and wid in d and e:
                    row["exit_block"] = {"start": merge_mod.rel(bs, e) if bs else None,
                                         "end": merge_mod.rel(be, e) if be else None}
                    # D5 timebase: the timer beside each stamp, the warp's entry in ns
                    if timer_slots is not None and ghz and ref is not None:
                        et = times.get(wid)
                        if et:
                            row["exit_block"]["start_ns"] = et["start_ns"]
                            row["exit_block"]["end_ns"] = et["end_ns"]
                            row["t0_ns"] = et["t0_ns"]
                else:
                    row["exit_block"] = None
            if group_of:
                row["group"] = group_of.get(wid)
            out.append(row)
        return out

    def _exit_timing(warps: list, totals: list, *, measure_ends=False) -> tuple:
        """Count invalid clocks once for both block cost and end-to-entry timing.

        A shared ring slot can carry another warp's clock. An intact block can
        give a cost without a body stamp, but cannot then extend a body span.
        """
        costs, bad = [], 0
        ends = [None] * len(totals) if measure_ends else None
        for i, (w, t) in enumerate(zip(warps, totals)):
            xb = w.get("exit_block")
            if not xb or xb["start"] is None or xb["end"] is None:
                continue
            if xb["end"] < xb["start"] or (t is not None and xb["start"] < t):
                bad += 1
                continue
            costs.append(xb["end"] - xb["start"])
            if ends is not None and t is not None:
                ends[i] = xb["end"]
        return costs, bad, ends

    def _clock_matrix(leg) -> Optional[np.ndarray]:
        """The merge's int64 [warps, clock words] matrix of ``_laid_out(leg)``, column-major,
        straight from the buffer: each warp's words, zeros where the launch holds no record. None
        unless the records are the buffer's slots (the merge then builds it from the rows)."""
        if leg.slots is None:
            return None
        rows = np.frombuffer(leg.raw, dtype="<u4", count=build.warp_slots * leg.stride,
                             offset=slot0_offset(table_words)).reshape(-1, leg.stride)
        at = np.fromiter((leg.slots.get(w, -1) for w in ids), np.int64, len(ids))
        m = np.zeros((len(ids), leg.stride - META_WORDS), np.int64, order="F")
        m[at >= 0] = rows[at[at >= 0], META_WORDS:]
        return m

    entries = []
    totals = []
    per_shard = []
    block_costs = []
    for leg in capture.measurements:
        sh, k = leg.artifact, leg.ordinal
        d, tried, dropped = leg.decoded
        warps = _laid_out(leg)
        sr = getattr(sh, "smem_ring", None)
        global_rings = None
        if isinstance(sr, dict) and sr.get("storage") == "global":
            rb = int(sr["bytes"])
            rw_words = rb // 4
            rec_end = int(sr.get("records_end_bytes") or (
                slot0_offset(table_words) + 4 * int(build.warp_slots) * int(leg.stride)))
            buf_lo_slot = int(sr["buf_lo_slot"])
            # Only a record this launch wrote holds the buffer's address: a warp another shard
            # captured (an SM filter) is laid out here with that shard's exit_id and no clocks.
            buf_lo = next((d[wid]["clocks"][buf_lo_slot] for wid in ids
                           if wid in d and d[wid]["exit_id"]
                           and buf_lo_slot < len(d[wid]["clocks"])), None)
            if buf_lo is None:
                global_rings = [None] * len(warps)
            else:
                ring0_off = rec_end + ((-(int(buf_lo) + rec_end)) & (rb - 1))
                global_rings = []
                for wid in ids:
                    sidx = leg.slots.get(wid) if leg.slots is not None else None
                    if sidx is None:
                        global_rings.append(None)
                    else:
                        off = ring0_off + int(sidx) * rb
                        if off + rb <= len(leg.raw):
                            global_rings.append(
                                np.frombuffer(leg.raw, dtype="<u4", count=rw_words, offset=off))
                        else:
                            global_rings.append(None)
        entries.append({"shard": k, "warps": warps,
                        "slot_of_pid": sh.slot_of_pid,
                        "entry_slot": sh.entry_slot,
                        "rings": list(sh.rings),
                        "loops": list(getattr(sh, "loops", [])),
                        "smem_ring": sr,
                        **({"global_rings": global_rings} if global_rings is not None else {}),
                        # D21: the drained ring's buffers as read back; None without
                        "drain": leg.drain,
                        # D17 phase 2: the direct firing log's layout
                        "direct_log": direct_log_of(build, sh)})
        tot, ex = leg.totals(warps)
        # D5 timebase: the exit stamp's time = entry + the warp's span at the run's rate
        if ghz:
            for w, t in zip(warps, tot):
                if w.get("t0_ns") is not None and t is not None:
                    w["t_exit_ns"] = round(w["t0_ns"] + t / ghz, 1)
        # raw same-launch denominators, before cross-shard clock alignment
        entries[-1]["warp_totals"] = tot
        costs, bad, ends = _exit_timing(warps, tot, measure_ends=dur is not None)
        totals.append({"shard": sh.shard, "totals": tot, "exits": ex, "exit_ends": ends})
        block_costs.append({"shard": sh.shard, "costs": costs, "bad": bad})
        per_shard.append({"shard": sh.shard, "tried": tried,
                          "captured": sum(1 for r in d.values() if r["exit_id"]),
                          "dropped": dropped,
                          "discarded": discarded_of.get(f"shard {sh.shard}", 0)})
    if wf.counted and len(build.shards) > 1:
        only_some = sum(1 for wid in ids
                        if any(wid not in leg.decoded[0] for leg in capture.measurements))
        if only_some:
            gate_warnings.append(f"the warp filter hands out slots in arrival order, so the "
                                 f"shards captured different warps: {only_some} of {len(ids)} "
                                 f"appear in some shards only (unfired in the others). Use a "
                                 f"'ctas' range without 'max_warps' or 'smids' for the same warps "
                                 f"in every shard")
    measured = {}
    dbad = 0
    if dur is not None:
        control = capture.duration
        d, tried, dropped = control.decoded
        captured = {wid for wid, r in d.items() if r["exit_id"]}
        duration_capture = {"tried": tried, "captured": len(captured),
                            "matched": len(captured.intersection(ids)), "dropped": dropped,
                            "discarded": discarded_of.get("the duration shard", 0)}
        dwarps = _laid_out(control)
        dtot, dex = control.totals(dwarps)
        measured = report_mod.measured_overhead(
            {"totals": dtot, "exits": dex, **duration_capture}, totals)
        # the control's block cost takes every warp it captured, not only the shards' warps
        every = sorted(d)
        # the same warps in the same order is the same layout (the usual case)
        dall = dwarps if every == ids else _laid_out(control, wids=every)
        dtot_all = dtot if dall is dwarps else control.totals(dall)[0]
        dcosts, dbad, _ = _exit_timing(dall, dtot_all)
        measured["exit_block_cost_duration"] = (report_mod._stats(dcosts) if dcosts else None)
        measured["duration_shard"] = {**duration_capture,
                                      "cubin_sha": hashlib.sha256(dur.cubin).hexdigest(),
                                      "identity": dur.identity, "notes": list(dur.notes),
                                      "points": [q.point.pid for q in dur.planned]}
    # D5: the block's stamps must rise (fired exit, block_start, block_end) in every launch
    bad_blocks = sum(b["bad"] for b in block_costs) + dbad
    if bad_blocks:
        gate_warnings.append(
            f"exit block stamps not monotone in {bad_blocks} warp record(s)"
            f"{' (' + str(dbad) + ' in the duration control)' if dbad else ''}: "
            f"the fired exit's stamp, block_start and block_end should "
            f"rise in that order")
    dbg = os.environ.get("KTIME_DEBUG_DIR")
    if dbg:
        debug_entries = entries + ([{"role": "duration", "shard": dur.shard, "warps": dwarps,
                                     "slot_of_pid": dur.slot_of_pid, "entry_slot": dur.entry_slot}]
                                   if dur is not None else [])
        os.makedirs(dbg, exist_ok=True)
        with open(os.path.join(dbg, f"{_names.cap_stem(build.function)}.shards.json"), "w") as f:
            json.dump([{**debug_safe_entry(e),
                        "slot_of_pid": {str(k): v for k, v in e["slot_of_pid"].items()},
                        "header_count": merge_mod.decode_header(leg.raw),
                        "table": merge_mod.decode_table(leg.raw, table_words),
                        "all_slots": decode(leg.raw, build.warp_slots, leg.stride, table_words)}
                       for leg, e in zip(capture.variants, debug_entries)], f)
    stages.progress("merging", f"{len(entries)} shard(s)")
    for e, leg in zip(entries, capture.measurements):
        matrix = _clock_matrix(leg)
        if matrix is not None:
            # the column merge's input, never built again from the rows
            e["clock_matrix"] = matrix
    # D2.4: the words the marks name stay same-launch beside the aligned columns
    raw_keys, raw_index = report_mod.mark_raw_keys([sh.planned for sh in build.shards])
    merged = merge_mod.merge_shards(entries, raw_keys=raw_keys, raw_index=raw_index)
    # the build's own warnings go in the document: the reader sees why a number looks as it does
    dual_life = None
    if dual is not None:
        # D17 dual copy: every original-copy warp's lifetime from region L
        from . import dual_decode as dual_mod
        # one timer epoch for both copies: region D's unwrap reference
        dual_life = dual_mod.lifetime_records(capture.measurements[0].raw, dual, build.arch,
                                              ref=capture.measurements[0].timer_ref)
        gate_warnings.extend(dual_life[2])
    merged["warnings"] = (list(build.warnings) + list(merged.get("warnings", [])) + gate_warnings
                          + list(measured.get("warnings") or ()))
    planned = []
    seen = set()
    for sh in build.shards:
        for q in sh.planned:
            if q.point.pid not in seen:
                seen.add(q.point.pid)
                q.shard = sh.shard
                planned.append(q)
    planned.sort(key=lambda q: q.point.pid)
    free = sum(1 for q in planned if q.perturbation == "free")
    overhead = {"points_free": free, "points_paid": len(planned) - free,
                "inserted_rows": sum(len(sh.identity and
                                         [0] * sh.identity.get("inserted", 0))
                                     for sh in build.shards),
                "base_outputs_compared": compared,
                # D5: rows the terminal exit block adds (widest shard), site rows before EXITs
                "exit_block_rows": max(
                    ((sh.sched or {}).get("exit_rows_added") or {}).get("block", 0)
                    for sh in build.shards),
                "exit_site_rows": max(
                    ((sh.sched or {}).get("exit_rows_added") or {}).get("sites", 0)
                    for sh in build.shards),
                # the exit block's settle, so its cost reads as a chosen wait
                **exit_block_settle(build),
                # D7/D11: the instrumentation's measured cost against the duration variant
                "measured": measured,
                # D5: the exit block's own cost from its start and end stamps
                "exit_block_cost": (report_mod._stats(
                    [c for b in block_costs for c in b["costs"]])
                    if any(b["costs"] for b in block_costs) else None),
                "exit_block_cost_per_shard": [
                    {"shard": b["shard"], "n": len(b["costs"]),
                     "med": report_mod._med_i(b["costs"]) if b["costs"] else None}
                    for b in block_costs]}
    shards_meta = [shard_meta(sh) for sh in build.shards]
    base_run = {"ok": True, "outputs_match": True, "warmup": True,
                "outputs_compared": compared,
                "outputs_partial": [list(p) for p in gate["partial"]],
                "cubin_sha256": base.cubin_sha256,
                # D7 gate 4: each output's tolerance and how the base's two launches differed
                "tolerance": {pi: dict(zip(("atol", "rtol"), _tol_of(a)))
                              for pi, a in enumerate(args_spec)
                              if a.get("kind") == "buffer"
                              and isinstance(a.get("tol"), dict)},
                "self_diff": dict(gate.get("base_self") or {}),
                # outputs that vary between the base's own launches (a clock): named, not compared
                **unchecked_fields(gate)}
    if lean:
        # only the base brought the plan's outputs back; the others their head and digest
        base_run["instrumented_readback"] = "head_and_digest"
    if printed:
        base_run["printed"] = printed
    if gate.get("selected"):
        base_run["outputs_selected"] = gate["selected"]
        merged["warnings"].append("ktime numeric comparison selects explicit elements of "
                              "some buffers; returned excluded values are retained but "
                              "not validated (base_run.outputs_selected). No reference "
                              "comparison is implied.")
    # what the request's schedule changed or left unproven; its label is the first warning
    # the gate refuses a mismatch, so a run here matched on every output it compared, and on
    # none when it compared none
    schedule_block = schedule_mod.outcome_of(getattr(build, "plan_summary", None),
                                             outputs_match=True if compared else None)
    if schedule_block["label"]:
        merged["warnings"].insert(0, schedule_block["label"])
    selection = dict(build.selection)
    # D11: what the ctas / smids ranges excluded (never a counted cap's drops); counted mode
    # knows the ctas range statically and nothing about the SM range
    if wf.counted:
        in_range = ((wf.ctas[1] - wf.ctas[0] + 1) * wpb if wf.ctas is not None else warps_total)
        excluded = warps_total - in_range
    else:
        excluded = warps_total - len(ids)
    if wf:
        # what the warp filter did, beside what it asked for
        did = {"mode": "counted" if wf.counted else "captured", "filter": wf.request(),
               "total": warps_total, "captured": sum(1 for wid in ids if known[wid]["exit_id"]),
               "excluded_by_filter": excluded,
               "slots": (build.warp_slots if discard is None else discard), "per_shard": per_shard}
        notes = []
        if wf.counted:
            did["order"] = "exit"
            did["per_sm"] = wf.per_sm
            did["not_captured"] = warps_total - excluded - did["captured"]
            did["ring_slots"] = wf.ring_slots
            # over the measured shards; the duration shard has its own record
            did["discarded"] = sum(p["discarded"] for p in per_shard)
            if wf.late:
                notes.append(f"the late group is by finish order: the last {wf.late} warps to "
                             f"finish{' on each SM' if wf.per_sm else ''} rode a ring of "
                             f"{wf.ring_slots} slots (rank = the exit block's atomic count)"
                             + (f"; {did['discarded']} ring record(s) two warps shared were "
                                f"discarded" if did["discarded"] else ""))
        elif wf.by == "launch":
            did["order"] = "launch"
            notes.append(f"the early and late groups are by launch order (linear CTA id), not "
                         f"measured start time: the buffer holds the first and last CTAs only "
                         f"({wf.request().get('ctas')} and {wf.request().get('tail_ctas')})")
        if group_info is not None:
            did.update({k: v for k, v in group_info.items() if k not in ("mode", "notes")})
            notes += list(group_info.get("notes") or ())
            did["group_counts"] = {tag: sum(1 for g in group_of.values() if g in (tag, "both"))
                                   for tag in ("early", "late")}
        if notes:
            did["notes"] = notes
        selection["warps"] = did
    doc = report_mod.assemble(build.arch, build.function, planned, merged, texts
                              or build.facts.texts, pcs
                              or [build.facts.origin(i) for i in range(len(build.facts.texts))],
                              overhead, shards_meta, base_run, selection=selection,
                              warps_total=warps_total, warps_excluded=excluded,
                              clock_ghz=clock_ghz)
    if dual_life is not None:
        from . import dual_decode as dual_mod
        recs_l, rate_l, _w = dual_life
        # an in-range warp's lifetime from its own direct record, before any SM filter
        drecs = dual_mod.direct_records(capture.measurements[0].raw, dual)
        dtot, _dx = capture.measurements[0].totals(drecs)
        dual_mod.attach(doc, recs_l, rate_l, dual, wpb, direct=drecs,
                        totals={r["warp"]: t for r, t in zip(drecs, dtot)})
    if minimal:
        doc["capture_mode"] = "lifetime"
        doc["summary"]["provenance"] = "measured warp clocks; one fitted offset per SM"
        doc["clock"]["timer"]["entry"] = "t0_cy preserves raw within-SM clock differences; entry clocks rebuilt per SM from their low 24 bits; one fitted offset per SM from entry and exit clock/globaltimer pairs"
        doc["clock"]["sentinel"] = "all-zero 16-byte record = unwritten"
        doc["record_layout"] = {"bytes": 16, "stores_per_warp": 1, "store_bits": 128,
            "words": ["clock_end - clock_start", "globaltimer_start", "globaltimer_end",
                      "virtual_smid << 24 | clock_start & 0xffffff"],
            "sm_bits": lifetime_mod.SM_BITS, "clock_start_bits": lifetime_mod.LO_BITS,
            "warp": "from the slot and the warp selection", "exit_block_measured": False}
        doc["summary"]["headline"] = f"Warp lifetimes · {sum(bool(w.get('exit_id')) for w in doc['warps'])} warps · one 128-bit store each"
    counted = next((sh.counters for sh in build.shards if getattr(sh, "counters", None)), None)
    if minimal and counted is not None:
        # D22: sums and counts per point, never waits or a timeline (counters.WHAT)
        from . import counters as counters_mod
        doc["capture_mode"] = "counters"
        doc["counters"] = counters_mod.document(counted, capture.measurements[0].decoded[0],
                                                clock_ghz)
        doc["record_layout"].update(
            bytes=4 * int(counted["words_per_warp"]),
            stores_per_warp=1 + int(counted["bytes_per_warp"]) // counters_mod.CHUNK_BYTES,
            words=doc["record_layout"]["words"] + [
                "then {sum, count} per counted point (counters.points[].slot), u32 each"])
        doc["summary"]["headline"] = counters_mod.headline(doc["counters"])
    if getattr(build, "plan_summary", None):
        doc["instrumentation_plan"] = build.plan_summary
    doc["schedule"] = schedule_block
    # submitted work, not a successful-launch count
    doc["initial_batch_launches"] = initial_batch_launches(len(build.shards), int(dur is not None))
    doc["operation_timeouts"] = operation_timeouts
    doc["run_provenance"] = run_provenance
    # D12: what state each measured launch started from (off: {"mode": "off"})
    doc["gpu_state"] = gpu_state_mod.document(
        gstate, state_pre,
        [(leg.role_record(), leg.result) for leg in capture.variants] if state_pre is not None else [],
        gpu=next((r.mcp_result["gpu"] for r in reversed(all_results)
                  if isinstance(getattr(r, "mcp_result", None), dict)
                  and isinstance(r.mcp_result.get("gpu"), dict)), None))
    return doc
