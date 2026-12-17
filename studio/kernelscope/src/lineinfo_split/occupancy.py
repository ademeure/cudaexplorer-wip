"""Register pressure -> achievable blocks/SM, registers only.

Occupancy is a step function: registers are allocated per warp in 256-register chunks (8 per
thread), so 41 and 46 registers/thread are identical while 40 and 46 are not; this module
reports the next cliff. Shared memory, block barriers and virtual resources are not modelled,
so the answer is an analytic upper bound, never measured occupancy. Pure: stdlib and
rsi_core.arches only.

The algorithm transcribes CUDA 13.4's cuda_occupancy.h (cudaOccMaxBlocksPerSMRegsLimit,
...WarpsLimit, ...MaxBlocksPerMultiprocessor): 256-register warp granularity, 4 sub-partitions,
max blocks per SM per capability (cc8.6 is 16, not Ada's 24). Warp slots come from the CUDA C
Programming Guide's table, kept in ``rsi_core.arches.WARP_SLOTS`` (which kerneltools' register
budget reads too), and are the one column with risk, labelled here by ``confidence`` ("high":
corroborated; "table": no local device). The table was checked once against NVIDIA's code over 46,592 (arch, block, regcount)
results; that sweep is out of tree, so re-run it after editing.

Registers live in four sub-partitions and a warp's allocation must fit in one, so warps are
floored per sub-partition before scaling: at 46 registers/thread, 16384 // 1536 = 10 warps per
sub-partition = 40 warps/SM, not the 42 a whole-SM division predicts. 65 registers in a
1024-thread block blows the 65536 per-block ceiling and the launch fails.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from rsi_core.arches import WARP_SLOTS, canonical_arch

__all__ = [
    "WARP_SIZE",
    "ArchOccupancy",
    "normalize_arch",
    "canon_arch",
    "known_archs",
    "arch_facts",
    "regs_limited",
    "advise",
]

WARP_SIZE = 32


@dataclass(frozen=True)
class ArchOccupancy:
    """Per-SM occupancy facts. ``confidence`` qualifies ``max_warps_per_sm``, the only field
    from a published table rather than NVIDIA's header."""

    name: str                     # canonical "sm_120" (no trailing a/f)
    major: int
    minor: int
    max_warps_per_sm: int         # maxThreadsPerMultiprocessor / 32
    max_blocks_per_sm: int        # cudaOccMaxBlocksPerMultiprocessor
    regs_per_sm: int              # regsPerMultiprocessor
    regs_per_block: int           # regsPerBlock (per-CTA hardware ceiling)
    max_regs_per_thread: int      # cudaOccRegAllocationMaxPerThread
    reg_alloc_granularity: int    # registers per WARP allocation chunk
    sub_partitions: int           # cudaOccSubPartitionsPerMultiprocessor
    max_threads_per_block: int
    confidence: str


def _entry(
    sm: int,
    *,
    blocks: int,
    confidence: str,
    max_regs_per_thread: int = 256,
    regs_per_sm: int = 65536,
    regs_per_block: int = 65536,
) -> ArchOccupancy:
    """A table entry, its warp slots from ``WARP_SLOTS``; the defaults hold for cc7.x..cc12.x."""
    return ArchOccupancy(
        name="sm_%d" % sm,
        major=sm // 10,
        minor=sm % 10,
        max_warps_per_sm=WARP_SLOTS[sm],
        max_blocks_per_sm=blocks,
        regs_per_sm=regs_per_sm,
        regs_per_block=regs_per_block,
        max_regs_per_thread=max_regs_per_thread,
        reg_alloc_granularity=256,
        sub_partitions=4,
        max_threads_per_block=1024,
        confidence=confidence,
    )


#: keyed by ``major * 10 + minor`` (the sm_NN digits). cc <= 6.x (different rules) and cc11.x
#: (no warp-slot count available) answer ``{"unknown_arch": ...}``.
_ARCHS: Dict[int, ArchOccupancy] = {
    70: _entry(70, blocks=32, confidence="table"),
    72: _entry(72, blocks=32, confidence="table"),
    # Turing: only 32 warps and 16 blocks/SM (the header special-cases minor 5)
    75: _entry(75, blocks=16, confidence="high"),
    80: _entry(80, blocks=32, confidence="high"),
    86: _entry(86, blocks=16, confidence="high"),
    87: _entry(87, blocks=16, confidence="table"),
    89: _entry(89, blocks=24, confidence="high"),
    90: _entry(90, blocks=32, confidence="high"),
    # cc10 block limits are per minor (10.0: 32, 10.1: 24, 10.3: 32)
    100: _entry(100, blocks=32, confidence="table"),
    101: _entry(101, blocks=24, confidence="table"),
    103: _entry(103, blocks=32, confidence="table"),
    120: _entry(120, blocks=24, confidence="high"),
    121: _entry(121, blocks=24, confidence="table"),
}


def _div_round_up(x: int, y: int) -> int:
    return (x + y - 1) // y


def _round_up(x: int, y: int) -> int:
    return y * _div_round_up(x, y)


#: an optional prefix, the digits and at most one feature letter. Strict: stripping every
#: trailing letter once turned the typo ``sm_120bogus`` into ``sm_120``.
_ARCH_RE = re.compile(r"(?:sm_|sm|compute_)?(?P<cc>\d+)[a-z]?\Z")


def normalize_arch(arch: Any) -> Optional[ArchOccupancy]:
    """``"sm_120a"`` / ``"SM_120"`` / ``"compute_120"`` / ``120`` -> the table entry, or None.
    One feature letter is ignored (it never changes register or slot counts); anything else
    unrecognised, cc <= 6.x and cc11.x return None."""
    if isinstance(arch, bool):          # bool is an int subclass; reject it
        return None
    if isinstance(arch, int):
        return _ARCHS.get(arch)
    if not isinstance(arch, str):
        return None
    m = _ARCH_RE.match(arch.strip().lower())
    if m is None:
        return None
    return _ARCHS.get(int(m.group("cc")))


#: real ``sm_`` arch names only: ``compute_`` is absent (a virtual arch JITs). ``[0-9]``, not
#: ``\d``: Python's ``\d`` matches every Unicode digit and JavaScript's does not, so ``SM١٢٠A``
#: once passed here, reached ``nvcc -arch=`` and was refused by the browser.
_CANON_ARCH_RE = re.compile(r"sm_?(?P<cc>[0-9]{2,3})(?P<feat>[a-z])?\Z")


def canon_arch(arch: Any) -> Optional[str]:
    """``"SM103a"`` / ``"sm_103A"`` / ``"sm103a"`` -> ``"sm_103a"``, or None (unknown never
    accepts). Used so a cosmetic difference never reads as an arch mismatch, and by
    serve/validate for the compiler argv."""
    if not isinstance(arch, str) or _CANON_ARCH_RE.match(arch.strip().lower()) is None:
        return None
    # the shape check is kscope's (browser parity); the spelling is the repo's canonicaliser
    return canonical_arch(arch)


def known_archs() -> List[str]:
    """Canonical names this module answers for, ascending (for error messages)."""
    return [_ARCHS[k].name for k in sorted(_ARCHS)]


def arch_facts(arch: Any) -> Dict[str, Any]:
    a = normalize_arch(arch)
    if a is None:
        return {"unknown_arch": arch if isinstance(arch, str) else str(arch)}
    return {
        "arch": a.name,
        "compute_capability": "%d.%d" % (a.major, a.minor),
        "max_warps_per_sm": a.max_warps_per_sm,
        "max_blocks_per_sm": a.max_blocks_per_sm,
        "regs_per_sm": a.regs_per_sm,
        "regs_per_block": a.regs_per_block,
        "max_regs_per_thread": a.max_regs_per_thread,
        "reg_alloc_granularity_per_warp": a.reg_alloc_granularity,
        "reg_alloc_step_per_thread": a.reg_alloc_granularity // WARP_SIZE,
        "sub_partitions": a.sub_partitions,
        "max_threads_per_block": a.max_threads_per_block,
        "confidence": a.confidence,
    }


def per_sm_limits(arch: Any) -> Dict[str, int]:
    """The arch's warp and CTA limits per SM, the Warp timeline graph's capacity, or an empty
    dict for an arch the table lacks."""
    a = normalize_arch(arch)
    if a is None:
        return {}
    return {"max_warps_per_sm": a.max_warps_per_sm, "max_blocks_per_sm": a.max_blocks_per_sm}


_UNBOUNDED = 1 << 30


def _regs_limit(
    a: ArchOccupancy, regcount: int, warps_per_block: int
) -> Tuple[int, int, int, Optional[str]]:
    """cudaOccMaxBlocksPerSMRegsLimit without partitioned global caching -> (blocks,
    regs_per_warp_alloc, regs_per_block_alloc, fail_reason); fail_reason names the check that
    rejected a configuration that cannot launch."""
    regs_per_warp_alloc = _round_up(regcount * WARP_SIZE, a.reg_alloc_granularity)
    regs_per_block_alloc = regs_per_warp_alloc * warps_per_block

    # The per-CTA check rounds warps up to the sub-partition count (a 1-warp block is charged
    # 4 warps' registers); it only checks, it does not consume them.
    regs_assumed_per_block = regs_per_warp_alloc * _round_up(
        warps_per_block, a.sub_partitions
    )

    if regcount > a.max_regs_per_thread:
        return 0, regs_per_warp_alloc, regs_per_block_alloc, (
            "regcount %d exceeds the %d registers/thread hardware maximum for %s"
            % (regcount, a.max_regs_per_thread, a.name)
        )
    if regs_assumed_per_block > a.regs_per_block:
        return 0, regs_per_warp_alloc, regs_per_block_alloc, (
            "block needs %d registers (hardware check charges %d) but the "
            "per-block ceiling is %d"
            % (regs_per_block_alloc, regs_assumed_per_block, a.regs_per_block)
        )
    if regs_per_block_alloc > a.regs_per_block:
        return 0, regs_per_warp_alloc, regs_per_block_alloc, (
            "block needs %d registers but the per-block ceiling is %d"
            % (regs_per_block_alloc, a.regs_per_block)
        )

    if regs_per_warp_alloc <= 0:
        # regcount 0 (never a real EIATTR value): registers cannot bind
        return _UNBOUNDED, regs_per_warp_alloc, regs_per_block_alloc, None

    regs_per_sub_partition = a.regs_per_sm // a.sub_partitions
    warps_per_sub_partition = regs_per_sub_partition // regs_per_warp_alloc
    warps_per_sm = warps_per_sub_partition * a.sub_partitions
    return (
        warps_per_sm // warps_per_block,
        regs_per_warp_alloc,
        regs_per_block_alloc,
        None,
    )


def _blocks(a: ArchOccupancy, regcount: int, warps_per_block: int) -> int:
    regs, _, _, _ = _regs_limit(a, regcount, warps_per_block)
    return min(regs, a.max_warps_per_sm // warps_per_block, a.max_blocks_per_sm)


def regs_limited(
    arch: str, regcount: int, block_threads: int
) -> Dict[str, Any]:
    """Blocks/SM this ``regcount`` allows and the next cliff.

    ``regcount`` is the driver's (EIATTR_REGCOUNT / numRegs), not the highest ``Rn`` in the
    text. Required keys: ``blocks_per_sm`` (0 = will not launch), ``warps_per_sm`` (resident,
    not the ceiling), ``regs_per_thread_alloc`` (after rounding, a multiple of 8),
    ``limited_by`` ("regs" | "warps" | "blocks") and ``next_threshold`` ({"regcount",
    "blocks_per_sm"} of the next higher regcount that drops blocks, or None); plus detail keys.

    On a tie ``limited_by`` prefers blocks > warps > regs, so registers are never blamed for a
    limit the ceiling imposed; the full set is ``limited_by_all``. Refusals:
    ``{"unknown_arch": arch}`` and ``{"invalid": reason, ...}``."""
    a = normalize_arch(arch)
    if a is None:
        return {
            "unknown_arch": arch if isinstance(arch, str) else str(arch),
            "known_archs": known_archs(),
        }
    if isinstance(block_threads, bool) or not isinstance(block_threads, int):
        return {"invalid": "block_threads must be an int", "block_threads": str(block_threads)}
    if isinstance(regcount, bool) or not isinstance(regcount, int):
        return {"invalid": "regcount must be an int", "regcount": str(regcount)}
    if block_threads < 1 or block_threads > a.max_threads_per_block:
        return {
            "invalid": "block_threads %d outside 1..%d for %s"
            % (block_threads, a.max_threads_per_block, a.name),
            "block_threads": block_threads,
            "arch": a.name,
        }
    if regcount < 0:
        return {"invalid": "regcount %d is negative" % regcount, "regcount": regcount}

    warps_per_block = _div_round_up(block_threads, WARP_SIZE)

    lim_regs, regs_per_warp_alloc, regs_per_block_alloc, fail = _regs_limit(
        a, regcount, warps_per_block
    )
    lim_warps = a.max_warps_per_sm // warps_per_block
    lim_blocks = a.max_blocks_per_sm
    blocks = min(lim_regs, lim_warps, lim_blocks)

    tied: List[str] = []
    if blocks == lim_blocks:
        tied.append("blocks")
    if blocks == lim_warps:
        tied.append("warps")
    if blocks == lim_regs:
        tied.append("regs")
    limited_by = "regs" if blocks == 0 else tied[0]

    # blocks/SM never increases with regcount, so the first drop a forward scan finds is the
    # cliff (at most 256 steps).
    next_threshold: Optional[Dict[str, int]] = None
    if blocks > 0:
        for r in range(regcount + 1, a.max_regs_per_thread + 1):
            b = _blocks(a, r, warps_per_block)
            if b < blocks:
                next_threshold = {"regcount": r, "blocks_per_sm": b}
                break

    warps_per_sm = blocks * warps_per_block
    return {
        "blocks_per_sm": blocks,
        "warps_per_sm": warps_per_sm,
        "regs_per_thread_alloc": regs_per_warp_alloc // WARP_SIZE,
        "limited_by": limited_by,
        "next_threshold": next_threshold,
        "arch": a.name,
        "arch_confidence": a.confidence,
        "regcount": regcount,
        "block_threads": block_threads,
        "warps_per_block": warps_per_block,
        "regs_per_warp_alloc": regs_per_warp_alloc,
        "regs_per_block_alloc": regs_per_block_alloc,
        "max_warps_per_sm": a.max_warps_per_sm,
        "occupancy_pct": round(100.0 * warps_per_sm / a.max_warps_per_sm, 1),
        "limits": {
            "regs": None if lim_regs >= _UNBOUNDED else lim_regs,
            "warps": lim_warps,
            "blocks": lim_blocks,
        },
        "limited_by_all": tied if blocks > 0 else ["regs"],
        "would_not_launch": blocks == 0,
        "would_not_launch_reason": fail,
        "shared_memory": "not modelled (see occupancy.py docstring)",
    }


def _plural_blocks(n: int) -> str:
    return "%d block%s/SM" % (n, "" if n == 1 else "s")


def _headroom_clause(before: Dict[str, Any]) -> str:
    """Regcount headroom left at the current occupancy."""
    nt = before["next_threshold"]
    if nt is None:
        return (
            "no regcount up to the %d/thread ceiling lowers it further"
            % arch_facts(before["arch"])["max_regs_per_thread"]
        )
    return "headroom: regcount <= %d holds %s, %d drops to %s" % (
        nt["regcount"] - 1,
        _plural_blocks(before["blocks_per_sm"]),
        nt["regcount"],
        _plural_blocks(nt["blocks_per_sm"]),
    )


def advise(
    arch: str, before_regcount: int, after_regcount: int, block_threads: int
) -> Dict[str, Any]:
    """Verdict on a regcount change -> {before, after, verdict, note}.

    ``verdict`` is "no-occupancy-change" or "occupancy-drops|rises: N -> M blocks/SM", so
    callers branch on the prefix. ``note`` says why (same 8-register step, or the warp ceiling
    bound anyway), which stops a search chasing registers it does not need. Refusals are
    returned at the top level, so a caller checking for "verdict" cannot mistake one."""
    b = regs_limited(arch, before_regcount, block_threads)
    if "blocks_per_sm" not in b:
        return b
    a_ = regs_limited(arch, after_regcount, block_threads)
    if "blocks_per_sm" not in a_:
        return a_

    nb, na = b["blocks_per_sm"], a_["blocks_per_sm"]
    if na < nb:
        verdict = "occupancy-drops: %d -> %d blocks/SM" % (nb, na)
    elif na > nb:
        verdict = "occupancy-rises: %d -> %d blocks/SM" % (nb, na)
    else:
        verdict = "no-occupancy-change"

    step_b, step_a = b["regs_per_thread_alloc"], a_["regs_per_thread_alloc"]

    if a_["would_not_launch"]:
        note = "regcount %d will not launch at %d threads/block: %s." % (
            after_regcount, block_threads, a_["would_not_launch_reason"],
        )
    elif b["would_not_launch"]:
        note = (
            "regcount %d could not launch at %d threads/block; %d fits and "
            "reaches %s (%s)."
            % (before_regcount, block_threads, after_regcount,
               _plural_blocks(na), _headroom_clause(a_))
        )
    elif na == nb and step_a == step_b:
        note = (
            "regcount %d -> %d stays inside the same %d-register allocation "
            "step (%d regs/thread allocated either way), so occupancy is "
            "unchanged at %s; %s."
            % (before_regcount, after_regcount,
               arch_facts(b["arch"])["reg_alloc_step_per_thread"],
               step_a, _plural_blocks(na), _headroom_clause(a_))
        )
    elif na == nb and a_["limited_by"] != "regs":
        note = (
            "the allocation step moved %d -> %d regs/thread but occupancy is "
            "held at %s by %s, not registers; %s."
            % (step_b, step_a, _plural_blocks(na), a_["limited_by"],
               _headroom_clause(a_))
        )
    elif na == nb:
        # limited_by breaks ties away from "regs", so regs alone binds here; the step grew
        # but not by a whole block.
        note = (
            "regcount %d -> %d moves across the %d-register allocation step "
            "(%d -> %d regs/thread) but registers still allow %s, so "
            "occupancy is unchanged; %s."
            % (before_regcount, after_regcount,
               arch_facts(b["arch"])["reg_alloc_step_per_thread"],
               step_b, step_a, _plural_blocks(na), _headroom_clause(a_))
        )
    elif na < nb:
        note = (
            "regcount %d -> %d crosses an allocation step (%d -> %d "
            "regs/thread), costing %d block(s)/SM: %d -> %d warps/SM, "
            "%.1f%% -> %.1f%% of the %d-warp ceiling; the highest regcount "
            "still holding %s is %d."
            % (before_regcount, after_regcount, step_b, step_a, nb - na,
               b["warps_per_sm"], a_["warps_per_sm"],
               b["occupancy_pct"], a_["occupancy_pct"], b["max_warps_per_sm"],
               _plural_blocks(nb),
               (b["next_threshold"]["regcount"] - 1)
               if b["next_threshold"] else before_regcount)
        )
    else:
        note = (
            "regcount %d -> %d drops the allocation step %d -> %d "
            "regs/thread, buying %d block(s)/SM: %d -> %d warps/SM, "
            "%.1f%% -> %.1f%% of the %d-warp ceiling; %s."
            % (before_regcount, after_regcount, step_b, step_a, na - nb,
               b["warps_per_sm"], a_["warps_per_sm"],
               b["occupancy_pct"], a_["occupancy_pct"], b["max_warps_per_sm"],
               _headroom_clause(a_))
        )

    return {"before": b, "after": a_, "verdict": verdict, "note": note}
