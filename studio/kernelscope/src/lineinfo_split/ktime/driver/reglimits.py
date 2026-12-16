"""Register-declaration limits: the block's launch ceiling, the setmaxnreg cap and growth advice."""
from __future__ import annotations

import math
from typing import Optional

from .. import model as model_mod
from .. import regcount as regcount_mod
from ..model import KtimeError


def _register_candidates(base, ceiling):
    values = {base, ceiling}
    values.update(range(regcount_mod.REG_FLOOR, ceiling + 1, regcount_mod.REG_ALLOC_STEP))
    return sorted(n for n in values if base <= n <= ceiling)


def _planned_ids(shards):
    return {q.point.pid for sh in shards if not sh.duration for q in sh.planned}


def _maxnreg_ceiling(ceiling: int, lv, regcount: int) -> int:
    """``ceiling`` lowered to the setmaxnreg declaration cap."""
    mx = getattr(lv, "maxnreg", None)
    cap = mx.declaration_cap(regcount) if mx is not None else None
    return ceiling if cap is None else min(ceiling, cap)


def threads_of_block(block) -> int:
    """Threads of a launch's block; 0 when unknown. A block no GPU launches refuses rather than
    reading as unknown, which would switch the register checks off."""
    if not block:
        return 0
    dims = (tuple(block) + (1, 1, 1))[:3]
    threads = int(math.prod(int(d) for d in dims))
    why = ("a dimension below 1" if any(int(d) < 1 for d in dims)
           else f"{threads} threads, past the {regcount_mod.BLOCK_THREADS_MAX} a CUDA block may "
                f"have" if threads > regcount_mod.BLOCK_THREADS_MAX else None)
    if why:
        raise KtimeError("ktime_launch_mismatch",
                         f"block {tuple(block)} cannot launch: {why}. Fix: a block of 1 to 1024 "
                         f"threads, every dimension at least 1",
                         {"reason": "block_geometry", "block": list(block)})
    return threads


def refuse_unlaunchable(function: str, regcount, threads: int, arch: str) -> None:
    """Refuse when the kernel's own declaration cannot launch with this block: nothing to measure."""
    why = (regcount_mod.block_register_limit(int(regcount), threads, arch)
           if isinstance(regcount, int) else None)
    if why:
        raise KtimeError("ktime_launch_mismatch",
                         f"{function}: the kernel declares {regcount} registers per thread, and "
                         f"{why}: the uninstrumented launch fails too. Fix: "
                         f"{regcount_mod.BLOCK_REGISTER_FIX} (__launch_bounds__ or -maxrregcount "
                         f"at compile time)",
                         {"reason": "block_registers", "base": int(regcount),
                          "block_threads": int(threads),
                          "max_block_registers": regcount_mod.max_block_registers(threads, arch)})


def register_cap_note(max_registers: Optional[int], regcount, threads: int, arch: str) -> Optional[str]:
    """A note for a ``max_registers`` the block cannot hold (a cap is a bound: never a refusal)."""
    if (max_registers is None or not isinstance(regcount, int) or max_registers <= regcount):
        return None
    over = regcount_mod.block_register_limit(max_registers, threads, arch)
    if not over:
        return None
    return (f"max_registers={max_registers} is more than this launch can use: {over}. ktime "
            f"declares at most {regcount_mod.max_block_registers(threads, arch)} registers.")


def launch_waves(arch: str, grid, threads: int, num_sms: Optional[int], static_bytes: int,
                 shmem: int, cluster) -> tuple:
    """``(regcount.Waves, None)``: the launch facts register_mode 'same-waves' counts waves
    with, or ``(None, why)`` when it cannot count them, and the mode keeps the same occupancy."""
    if not num_sms:
        return None, ("the GPU's SM count is unknown (num_sms, or the CLI's --num-sms or "
                      "--gpu-type; the serve reads it from the GPU catalog)")
    if cluster is not None and math.prod(cluster) != 1:
        # A cluster's CTAs must share a GPC, so SMs x CTAs per SM overstates what is resident.
        return None, (f"the kernel launches in clusters ({'x'.join(map(str, cluster))}), whose "
                      f"CTAs must share a GPC, so the SM count does not say how many are resident")
    if not grid or not threads:
        return None, "the launch's grid or block is unknown"
    ctas = math.prod(int(d) for d in (tuple(grid) + (1, 1, 1))[:3])
    smem = model_mod.smem_ctas(arch, model_mod.smem_alloc(static_bytes, shmem))
    return regcount_mod.Waves(ctas, int(threads), int(num_sms), smem), None


def waves_note(regcount: int, ceiling: int, arch: str, waves, why: Optional[str]) -> str:
    """The plan's sentence on what register_mode 'same-waves' allowed and why."""
    if waves is None:
        return (f"register_mode 'same-waves' keeps the same occupancy (up to {ceiling} "
                f"registers): {why}")
    n = waves.at(regcount, arch)
    if not n:
        return (f"register_mode 'same-waves' keeps the same occupancy (up to {ceiling} "
                f"registers): no CTA of this launch is resident at {regcount} registers")
    return (f"register_mode 'same-waves': {waves.ctas} CTAs on {waves.num_sms} SMs take {n} "
            f"wave(s) at the kernel's {regcount} registers ({waves.per_sm(regcount, arch)} CTA(s) "
            f"per SM), and still {n} at up to {ceiling} ({waves.per_sm(ceiling, arch)} per SM)")


def _block_ceiling(ceiling: int, regcount: int, threads: int, arch: str) -> int:
    """``ceiling`` lowered to the most registers a block of ``threads`` can launch with."""
    if not threads:
        return ceiling
    return min(ceiling, regcount_mod.max_block_registers(threads, arch))


def _growth_stop(declared: int, regcount, lv, threads: int, arch: str) -> Optional[tuple]:
    """``(why, fix)`` when no larger declaration can help (REG_MAX, launch limit, or the
    TRY_ALLOC cap), else None."""
    if declared >= regcount_mod.REG_MAX:
        return (f"{declared} registers: no growth is left", None)
    nxt = regcount_mod.next_declaration(declared)
    too_big = regcount_mod.block_register_limit(nxt, threads, arch)
    if too_big:
        return too_big, regcount_mod.BLOCK_REGISTER_FIX
    mx = getattr(lv, "maxnreg", None)
    cap = mx.declaration_cap(regcount) if mx is not None else None
    if cap is not None and nxt > cap:
        return (f"no larger declaration is allowed: the setmaxnreg cap "
                f"(the lowest USETMAXREG.TRY_ALLOC count) is {cap}", None)
    return None


def _measured_count(candidate) -> int:
    return sum(1 for sh in candidate["final_shards"] if not sh.duration)


def _growth_remedy(exc: KtimeError, regcount: int, ceiling: int, arch: str,
                   register_mode: Optional[str] = None, max_registers: Optional[int] = None, *,
                   block_threads: int = 0,
                   declaration_cap: Optional[int] = None, waves=None,
                   follows=None) -> Optional[dict]:
    """The request that lifts an R shortage the growth policy capped, or None.

    Only for pressure refusals more R lifts (``detail.r_growth_helps``). None when the next
    declaration cannot launch or passes the TRY_ALLOC cap. ``follows`` is
    ``register_remedy``'s: the modes the request can take. Words only: ktime never retries in
    another occupancy by itself, since occupancy is part of what is measured."""
    nxt = _growth_next(exc, ceiling)
    if nxt is None or (declaration_cap is not None and nxt > declaration_cap):
        return None
    remedy = regcount_mod.register_remedy(regcount, nxt, arch, register_mode,
                                         max_registers, block_threads, waves, follows)
    if remedy is not None:
        remedy["ceiling"] = ceiling
    return remedy


def _growth_next(exc: KtimeError, ceiling: int) -> Optional[int]:
    """The next allocation step past ``ceiling``, or None where more R cannot help."""
    detail = exc.detail or {}
    if (exc.code != "ktime_no_budget" or ceiling >= regcount_mod.REG_MAX
            or not detail.get("r_growth_helps")):
        return None
    return regcount_mod.next_declaration(ceiling)


def _growth_blocked(exc: KtimeError, ceiling: int, block_threads: int,
                    arch: str) -> Optional[dict]:
    """Details when more R would help but the block cannot launch the next declaration."""
    nxt = _growth_next(exc, ceiling)
    why = (regcount_mod.block_register_limit(nxt, block_threads, arch) if nxt is not None else None)
    if why is None:
        return None
    return dict(block_threads=int(block_threads), declare=nxt, why=why,
                max_registers=regcount_mod.max_block_registers(block_threads, arch))


def _growth_why(remedy: dict) -> str:
    return (f" {remedy['ceiling']} is the growth ceiling of the current request; a declaration of "
            f"{remedy['declare']} adds registers that are free at every row.")


def _max_block_registers(threads: int, arch: str) -> int:
    return regcount_mod.max_block_registers(threads, arch)


def _growth_launchable(declared: int, threads: int, arch: str = "sm_100a") -> bool:
    return not regcount_mod.block_register_limit(
        regcount_mod.next_declaration(declared), threads, arch)
