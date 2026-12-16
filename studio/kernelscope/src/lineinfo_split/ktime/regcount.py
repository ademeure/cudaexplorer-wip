"""ktime register-count policy: declarations, growth modes and occupancy (docs/KTIME_PLAN.md D7)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Optional

# Registers are allocated per warp in steps of 8 per thread, so rounding a declaration up
# to the next step changes no occupancy (B200, D7).
REG_ALLOC_STEP = 8

# A declared count below 16 behaves as 16 (D7, B200).
REG_FLOOR = 16

# 249..254 share REG_MAX's allocation.
REG_MAX = 255

# From the least growth to the most: each mode's ceiling is at least the one before it.
REGISTER_MODES = ("no-change", "same-occupancy", "same-waves", "lower-occupancy")
REGISTER_MODE_DEFAULT = "same-waves"

# The web UI's labels (launchrules.js REGISTER_LABELS); a refusal's Fix names them.
REGISTER_MODE_UI = {"no-change": "keep register count",
                    "same-occupancy": "same occupancy",
                    "same-waves": "same number of waves",
                    "lower-occupancy": "allow lower occupancy"}


def register_remedy(base: int, need: int, arch: str,
                    register_mode: Optional[str] = None,
                    max_registers: Optional[int] = None,
                    block_threads: Optional[int] = None,
                    waves: Optional["Waves"] = None,
                    follows: Optional[Callable[[str, int], bool]] = None) -> Optional[dict]:
    """The least request that lets ktime declare ``need`` registers for a kernel compiled
    at ``base``, or None when no request can (past REG_MAX or past what the block holds).

    The mode is the least permissive one reaching ``need``, never below the one asked
    for, and one ``follows(mode, need)`` accepts when it is given: a mode the rest of the
    request would then refuse is never named (a cooperative loops='ring' launch under
    'lower-occupancy'). Words and data only: ktime never retries with it, because occupancy
    is part of what is measured.
    """
    if need > REG_MAX or block_register_limit(need, block_threads, arch):
        return None
    floor = (REGISTER_MODES.index(register_mode)
             if register_mode in REGISTER_MODES else 0)
    mode = next((m for m in REGISTER_MODES[floor:]
                 if register_ceiling(base, arch, m, waves=waves) >= need
                 and (follows is None or follows(m, need))), None)
    if mode is None:
        return None
    capped = max_registers is not None and max_registers < need
    out = dict(register_mode=mode,
               mode_change=mode != register_mode, declare=need,
               max_registers_at_least=need if capped else None,
               warps_per_sm_before=register_warp_limit(base, arch),
               warps_per_sm_after=register_warp_limit(need, arch),
               block_threads=int(block_threads) if block_threads else None,
               max_block_threads=max_block_threads(need, arch))
    if waves is not None:
        out.update(waves_before=waves.at(base, arch), waves_after=waves.at(need, arch))
    return out


def register_mode_fix(remedy: dict) -> str:
    """The first sentence of a refusal a register_remedy lifts: the key and its occupancy
    cost, then the CLI flag and UI label."""
    mode = remedy["register_mode"]
    before = remedy["warps_per_sm_before"]
    after = remedy["warps_per_sm_after"]
    cap = remedy.get("max_registers_at_least")
    occ = (f"occupancy {before} -> {after} warps/SM" if after < before
           else f"occupancy stays at {before} warps/SM")
    w0, w1 = remedy.get("waves_before"), remedy.get("waves_after")
    if w0 and w1 and w1 > w0:
        # a persistent grid whose CTAs wait on each other may hang in more than one wave
        occ += f", the grid takes {w1} waves instead of {w0}"
    elif w0 and w1 == w0:
        occ += f", the grid still runs in {w0} wave(s)"
    blocks = remedy.get("max_block_threads")
    launch = (f" It launches only with blocks of at most {blocks} threads "
              f"({remedy['declare']} registers per thread)."
              if not remedy.get("block_threads") and blocks
              and blocks < BLOCK_THREADS_MAX else "")
    if not remedy.get("mode_change", True) and cap:
        return (f"Fix: max_registers: at least {cap}, or unset ({occ}). "
                f'CLI: --max-registers {cap}; register_mode "{mode}" '
                f"already allows it.{launch}")
    text = (f'Fix: register_mode: "{mode}" ({occ}). CLI: --register-mode '
            f'{mode}; UI: "{REGISTER_MODE_UI.get(mode, mode)}".')
    if cap:
        text += (f" max_registers must also be at least {cap}, or unset "
                 f"(CLI: --max-registers {cap}).")
    return text + launch


# Four SMSPs of 16K registers: 64 chunks of 8 registers per thread per warp.
_SM_WARPS = {70: 64, 75: 32, 80: 64, 86: 48, 89: 48, 90: 64,
             100: 64, 103: 64, 120: 48, 121: 48}

_CHUNKS_PER_SMSP = 64


def max_warps_per_sm(arch: str) -> int:
    match = re.fullmatch(r"sm_(\d+)[af]?", arch)
    sm = int(match.group(1)) if match else None
    if sm not in _SM_WARPS:
        raise ValueError(f"register occupancy is unknown for architecture {arch!r}")
    return _SM_WARPS[sm]


def register_warp_limit(regcount: int, arch: str) -> int:
    """Register-limited resident warps per SM. The declaration already includes the two
    hardware-reserved registers: do not add them again."""
    chunks = -(-max(REG_FLOOR, regcount) // REG_ALLOC_STEP)
    return 4 * min(max_warps_per_sm(arch) // 4, _CHUNKS_PER_SMSP // chunks)


# The CTA slots per SM on sm_100a. sm_86, sm_89 and sm_120 have fewer (16, 24, 24), which only
# makes this count high there: Waves says why a high count is safe.
MAX_CTAS_PER_SM = 32


def resident_ctas(arch: str, regcount: int, threads: int, smem_ctas: int) -> int:
    """Resident CTAs per SM: the least of the register, warp-slot and CTA-slot limits and
    ``smem_ctas``, the CTAs per SM the shared memory allows (registers never change it)."""
    warps = -(-int(threads) // 32)
    by_regs = register_warp_limit(regcount, arch) // max(1, warps)
    return max(0, min(by_regs, MAX_CTAS_PER_SM, int(smem_ctas)))


@dataclass(frozen=True)
class Waves:
    """The launch facts register_mode 'same-waves' counts waves with (D7 THE SAME WAVES).

    A wave is one resident CTA set on every SM, so a grid of ``ctas`` takes
    ceil(ctas / (resident CTAs per SM x num_sms)) waves. Registers move only the register
    limit, which is exact; the other limits are constants that may count high (the CTA
    slots, and the largest shared-memory split). A count that is high at every declaration
    never lets the wave count grow: it can only hold the declaration lower than needed."""
    ctas: int        # CTAs in the grid
    threads: int     # threads per CTA
    num_sms: int     # SMs the launch runs on
    smem_ctas: int   # CTAs per SM the shared memory allows

    def per_sm(self, regcount: int, arch: str) -> int:
        """Resident CTAs per SM at ``regcount`` registers per thread."""
        return resident_ctas(arch, regcount, self.threads, self.smem_ctas)

    def at(self, regcount: int, arch: str) -> int:
        """The waves the grid takes at ``regcount`` registers per thread; 0 when no CTA fits."""
        per_sm = self.per_sm(regcount, arch)
        return -(-self.ctas // (per_sm * self.num_sms)) if per_sm else 0

    def record(self, base: int, declared: int, arch: str) -> dict:
        """``ktime_plan@1.registers.waves``: the launch, and its CTAs per SM and waves at the
        kernel's own count and as declared."""
        return dict(ctas=self.ctas, threads=self.threads, num_sms=self.num_sms,
                    smem_ctas=self.smem_ctas,
                    **{k: dict(ctas_per_sm=self.per_sm(r, arch), waves=self.at(r, arch))
                       for k, r in (("base", base), ("declared", declared))})


def same_waves_ceiling(regcount: int, arch: str, waves: Waves) -> int:
    """The largest declaration at which the grid takes no more waves than at ``regcount``. A
    grid of one wave stays one wave, so a persistent grid whose CTAs wait on each other still
    co-resides. It is never below the same-occupancy ceiling, which keeps every limit."""
    top = register_ceiling(regcount, arch, "same-occupancy")
    base = waves.at(regcount, arch)
    if not base:
        return top
    return next((r for r in range(REG_MAX, top, -1) if waves.at(r, arch) == base), top)


BLOCK_THREADS_MAX = 1024

BLOCK_REGISTER_FIX = "shrink the block or reduce the kernel's register use"


def max_block_threads(regcount: int, arch: str) -> int:
    """The largest block that launches at ``regcount``: all its warps must be resident."""
    return min(BLOCK_THREADS_MAX, 32 * register_warp_limit(regcount, arch))


def max_block_registers(threads: int, arch: str) -> int:
    """The most registers per thread a block of ``threads`` can declare and still launch;
    0 past 1024 threads."""
    if int(threads) > BLOCK_THREADS_MAX:
        return 0
    warps = -(-int(threads) // 32)
    top = REG_MAX
    while top > REG_FLOOR and register_warp_limit(top, arch) < warps:
        top -= 1
    return top


def block_register_limit(declare: int, threads: Optional[int],
                         arch: str) -> Optional[str]:
    """Why a block of ``threads`` cannot launch at ``declare`` registers, or None."""
    if not threads:
        return None
    if int(threads) > BLOCK_THREADS_MAX:
        return (f"a {int(threads)}-thread block cannot launch at all: a "
                f"CUDA block has at most {BLOCK_THREADS_MAX} threads")
    top = max_block_registers(threads, arch)
    if declare <= top:
        return None
    return (f"a {int(threads)}-thread block cannot hold more than {top} "
            f"registers per thread (at {declare} a block launches with at "
            f"most {max_block_threads(declare, arch)} threads)")


def next_declaration(declared: int) -> int:
    return min(REG_MAX, -(-(int(declared) + 1) // REG_ALLOC_STEP)
               * REG_ALLOC_STEP)


def register_ceiling(regcount: int, arch: str, mode=REGISTER_MODE_DEFAULT,
                     max_registers=None, *, waves: Optional[Waves] = None) -> int:
    """Largest allowed total declaration under the requested growth policy. 'same-waves'
    without ``waves`` (no SM count, or a cluster launch) keeps the same occupancy."""
    if mode not in REGISTER_MODES:
        raise ValueError(f"register_mode must be one of {', '.join(REGISTER_MODES)}")
    if mode == "no-change":
        top = regcount
    elif mode == "lower-occupancy":
        top = REG_MAX
    elif mode == "same-waves" and waves is not None:
        top = same_waves_ceiling(regcount, arch, waves)
    else:
        warps_per_smsp = register_warp_limit(regcount, arch) // 4
        top = min(REG_MAX, REG_ALLOC_STEP * (_CHUNKS_PER_SMSP // warps_per_smsp))
    return min(top, max_registers) if max_registers is not None else top


def grown_regcount(regcount: int) -> int:
    """The largest count with the same allocation as ``regcount`` (next step up)."""
    top = -(-regcount // REG_ALLOC_STEP) * REG_ALLOC_STEP
    return max(REG_FLOOR, min(REG_MAX, top))


def _declared_count(regcount: int, grow: bool,
                    declared_regcount: Optional[int]) -> int:
    if declared_regcount is None:
        return grown_regcount(regcount) if grow else regcount
    if (type(declared_regcount) is not int
            or not regcount <= declared_regcount <= REG_MAX):
        raise ValueError(
            f"declared_regcount must be an integer from the original "
            f"declaration {regcount} through {REG_MAX}, got "
            f"{declared_regcount!r}")
    return declared_regcount
