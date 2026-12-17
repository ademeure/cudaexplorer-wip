"""The registers the instrumentation owns.

Vector registers are fresh, above the kernel's own ceiling, so they are free at every row. A cubin
declaring ``N`` may use ``R0..R(max(16, N) - 3)`` (docs/KTIME_PLAN.md D7, measured on B200), so the new
declaration is the highest fresh register + 3, and above 255 refuses. Uniform registers have no fresh tier:
the copy uses ones the function never names, below UR80 (which faults at decode, E0103).
Only the setup may borrow uniform registers dead on entry. In a function that
makes a system call every kit register must survive the call, so URs come from UR36..UR63 only. The dead
profile takes no fresh register: each record's scratch is dead at its row (sites.py), so only its uniform
registers come from here. Where too few URs are never named for the vector kit's set, the held kit (model.Kit)
holds one never-named UR, the record count, and keeps the rest of its state in one more fresh R.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Set

from rsi_core.arches import ur_max_index

from ..inline_sass import regflow_edge as _rfe
from ..ktime import liveness as liveness_mod
from ..ktime import regcount as regcount_mod
from ..ktime import regplan as _regplan
from ..ktime.model import UR_SILICON_MAX
from .model import (LANES, PROFILE_DEAD, PROFILE_USTGR, PROFILE_VECTOR, QUAD_META_PROFILES, Kit,
                    SasstraceError)
from .slots import NDEBUG_FIX, SYSCALL_KEPT_R_FROM, SYSCALL_KEPT_UR, named_units

__all__ = ["choose_kit", "ur_ceiling", "warp_limits", "block_room_words", "residency_words", "regcount_fix"]


def ur_ceiling(arch: str) -> int:
    """The highest UR index the kit may take on ``arch``."""
    return min(ur_max_index(arch), UR_SILICON_MAX)


def hidden_desc_units(texts: Sequence[str], ics: Optional[Sequence[int]],
                      arch: str) -> Set[int]:
    """UR indices sm_80/sm_89 global memory ops read as a descriptor they do not print (decoded from the
    instruction words); empty on other arches."""
    prog = _rfe.stall_mods()["program"]
    hidden = getattr(prog, "is_hidden_desc_arch", None)
    if hidden is not None and not hidden(arch):
        return set()
    if hidden is None or ics is None or len(ics) != len(texts):
        raise SasstraceError(
            "sasstrace_arch",
            f"on {arch} global memory ops read a UR descriptor their text "
            f"does not print; the kit needs the instruction words to keep "
            f"clear of it" + ("" if hidden else " (the regflow loaded "
                             "predates program.hidden_desc_urs: update sass-isa)"))
    out: Set[int] = set()
    for t, ic in zip(texts, ics):
        body = t.split(None, 1)[1] if t.strip().startswith("@") else t
        root = body.split(None, 1)[0] if body.strip() else ""
        enc = (int(ic) & ((1 << 64) - 1), int(ic) >> 64)
        out.update(prog.hidden_desc_urs(arch, root, enc))
    return out


def take_aligned(free: List[int], width: int, align: int) -> int:
    """The lowest ``align``-aligned run of ``width`` free indices, removed from ``free``."""
    s = set(free)
    for base in sorted(free):
        if base % align:
            continue
        if all(base + k in s for k in range(width)):
            for k in range(width):
                free.remove(base + k)
            return base
    raise SasstraceError(
        "sasstrace_ur_budget",
        f"no {width}-wide, {align}-aligned run of never-named uniform "
        f"registers is left ({len(free)} candidates: {sorted(free)[:12]}...)")


def take_one(free: List[int]) -> int:
    if not free:
        raise SasstraceError("sasstrace_ur_budget", "no never-named uniform register is left")
    v = min(free)
    free.remove(v)
    return v


def choose_kit(texts: Sequence[str], *, arch: str, regcount: int,
               profile: str, classify: Callable,
               ctrl: Optional[Sequence[Sequence[int]]] = None,
               syscalls: bool = False,
               ics: Optional[Sequence[int]] = None,
               entry_live: Optional[Sequence[str]] = None) -> Kit:
    """The kit for ``profile``. ``ctrl`` picks the ustgr read barrier: one no user row sets, so the store's
    late UR reads never delay a user wait, else 5 (shared with the kernel: correct, slower). The dead kit
    has vector's 7 uniform registers and no R, so its declaration is the kernel's own.
    Supply ``entry_live`` only for a trace whose copy can release the two setup temporaries.
    None requires a wholly fresh kit. An empty sequence proves no register live on entry."""
    if profile not in (PROFILE_VECTOR, PROFILE_USTGR, PROFILE_DEAD):
        raise ValueError(f"unknown profile {profile!r}")
    if not isinstance(regcount, int) or regcount < 3:
        raise SasstraceError(
            "sasstrace_regcount",
            f"the function's declared register count is {regcount!r}; the "
            "kit needs the cubin's EIATTR_REGCOUNT to place fresh registers")
    named = named_units(texts, classify)
    hidden = _regplan.hidden_desc_arch(arch)
    top = max(regcount - 3, max(named["R"], default=-1))
    free_from = top + 1
    if profile == PROFILE_VECTOR:
        # a 4-aligned quad, an even pair and a single; the last two fill any gap below the quad
        quad = -(-free_from // 4) * 4
        gap = list(range(free_from, quad))
        pair = next((g for g in gap if g % 2 == 0 and g + 1 in gap), None)
        if pair is None:
            pair = quad + 4
            singles = [g for g in gap] or [quad + 6]
        else:
            singles = [g for g in gap if g not in (pair, pair + 1)] or [quad + 4]
        r_lane = singles[0]
        r_quad: Optional[int] = quad
        r_addr: Optional[int] = pair
        r_tmp: Optional[int] = None
        highest = max(quad + 3, pair + 1, r_lane)
    elif profile == PROFILE_DEAD:
        r_lane = r_tmp = r_quad = r_addr = None
        highest = None
    else:
        # ustgr: laneid * 4, a value scratch and an even pair for this lane's value address
        pair = -(-free_from // 2) * 2
        gap = list(range(free_from, pair))              # 0 or 1 register
        singles = gap + [pair + 2, pair + 3]
        r_lane, r_tmp = singles[0], singles[1]
        r_quad = None
        r_addr = pair
        highest = max(pair + 1, r_lane, r_tmp)
    declared = regcount if highest is None else highest + 3
    if declared > regcount_mod.REG_MAX:
        raise SasstraceError(
            "sasstrace_regcount",
            f"the kernel declares {regcount} registers (ceiling R{top}); the {profile} profile "
            f"needs {len(_fresh(r_lane, r_tmp, r_quad, r_addr))} fresh registers up to R{highest}, "
            f"a declaration of {declared} > {regcount_mod.REG_MAX}. Fix: {regcount_fix()}",
            detail={"profile": profile, "base": regcount, "declared": declared})
    fresh = _fresh(r_lane, r_tmp, r_quad, r_addr)
    if syscalls and fresh and min(fresh) < SYSCALL_KEPT_R_FROM:
        # unreachable while every LEPC R20 names R20:R21, so the kit starts above it; kept as the check
        raise SasstraceError(
            "sasstrace_call",
            f"the kit's fresh registers start at R{min(fresh)}, below "
            f"R{SYSCALL_KEPT_R_FROM}: a system call may overwrite them")
    ceiling = ur_ceiling(arch)
    # Keep even the setup clear of implicit descriptors, including unprinted sm_8x reads.
    reserved = set(liveness_mod.UR_DESCRIPTOR_PAIR) | hidden_desc_units(texts, ics, arch)
    lo, hi = SYSCALL_KEPT_UR if syscalls else (0, ceiling)
    band_ur = range(lo, min(hi, ceiling) + 1)
    free = [i for i in band_ur if i not in reserved and i not in named["UR"]]
    n_free = len(free)
    prologue_only = ()
    ur_count = None
    try:
        ur_meta = take_aligned(free, 4, 4) if profile in QUAD_META_PROFILES else None
        ur_addr = take_aligned(free, 2, 2)
        if ur_meta is None:
            ur_meta = take_aligned(free, 2, 2)
        if entry_live is not None and len(free) < (5 if hidden else 3):
            # The address, mask, count, base and any descriptor live across user rows.
            # N dies in the prologue. With T borrowed too, the counter reuses the address.
            ur_desc = take_aligned(free, 2, 2) if hidden else None
            ur_base_lo = take_one(free)
            need = 2 - len(free)
            live = set(entry_live)
            prologue_only = tuple(i for i in band_ur if i in named["UR"] and i not in reserved
                                  and f"UR{i}" not in live)[:need]
            if len(prologue_only) < need:
                raise SasstraceError("sasstrace_ur_budget",
                                     f"setup needs {need} more URs dead on entry and found {len(prologue_only)}")
            ur_t, ur_n = (*free, *prologue_only)
        else:
            ur_t = take_one(free)
            ur_base_lo = take_one(free)
            ur_n = take_one(free)
            ur_desc = take_aligned(free, 2, 2) if hidden else None
    except SasstraceError as e:
        band = (f" in UR{lo}..UR{min(hi, ceiling)}, the ones a system call "
                f"keeps (the function calls vprintf or __assertfail)"
                if syscalls else "")
        held, why_held = None, None
        if profile == PROFILE_VECTOR and not hidden and entry_live is not None:
            try:
                held = _held_urs(band_ur, reserved, named["UR"], entry_live)
            except SasstraceError as h:
                why_held = str(h)
        if held is None:
            fallback = (f" The held kit, which holds a single uniform register (the record count), cannot "
                        f"start either: {why_held}." if why_held else "")
            # the held kit's one need a kernel's author can meet by naming fewer: one never named
            hint = " (the held kit needs one left unnamed)" if why_held and not n_free else ""
            raise SasstraceError(
                "sasstrace_ur_budget",
                f"the function names {len(named['UR'])} uniform registers (ceiling UR{ceiling}, the descriptor "
                f"pair UR4:UR5 excluded) and leaves {n_free} never named{band}; the {profile} profile needs "
                f"{_ur_need(profile, hidden)}: {e}.{fallback} Fix: a kernel that names fewer uniform "
                f"registers" + hint
                + (f", or a build without the call ({NDEBUG_FIX})" if syscalls else ""),
                detail={"named_ur": sorted(named["UR"]), "free": n_free}) from e
        ur_count, ur_addr, ur_meta, ur_t, ur_base_lo, ur_n, prologue_only = held
        ur_desc = None
        r_quad, r_addr, r_lane, r_tmp = _held_fresh(free_from)
        highest = max(r_quad + 3, r_addr + 1, r_lane, r_tmp)
        declared = highest + 3
        # the full kit's 7 fresh registers fit here, or the check above would have refused, so a kernel
        # that leaves it its URs gets a declaration of at most 255
        if declared > regcount_mod.REG_MAX:
            raise SasstraceError(
                "sasstrace_regcount",
                f"the kernel declares {regcount} registers (ceiling R{top}) and leaves {n_free} of its uniform "
                f"registers never named{band} (UR4:UR5 aside), too few for the vector profile's full set, so it "
                f"takes the held kit, which needs {len(_fresh(r_lane, r_tmp, r_quad, r_addr))} fresh registers up "
                f"to R{highest}, a declaration of {declared} > {regcount_mod.REG_MAX}. Fix: a kernel with fewer "
                f"live registers, or one that leaves two even pairs and one more uniform registers unnamed"
                f"{' in that band' if syscalls else ''}, whose full set takes 7 fresh registers (the other profiles "
                f"need more uniform registers still)",
                detail={"profile": profile, "base": regcount, "declared": declared, "held": True})
    sb_u = 5
    if ctrl:
        sets = {int(c[2]) for c in ctrl if 0 <= int(c[2]) < 6} | \
               {int(c[3]) for c in ctrl if 0 <= int(c[3]) < 6}
        for cand in range(5, -1, -1):
            if cand not in sets:
                sb_u = cand
                break
    return Kit(profile=profile, r_lane=r_lane, r_tmp=r_tmp, r_quad=r_quad,
               r_addr=r_addr, ur_addr=ur_addr, ur_meta=ur_meta, ur_t=ur_t,
               ur_base_lo=ur_base_lo, ur_n=ur_n, sb=0, sb_u=sb_u,
               declared_regcount=declared, base_regcount=regcount,
               ur_desc=ur_desc, prologue_only=prologue_only, ur_count=ur_count)


def _held_urs(band_ur, reserved: Set[int], named_ur, entry_live: Sequence[str]):
    """The held kit's URs: ``(count, addr pair, meta pair, t, base_lo, n, prologue_only)``. The count is a
    UR no kernel row names, held across the copy; the prologue's seven are dead on entry, so it may borrow
    them, and every one of them is free again before either path enters user code."""
    never = [i for i in band_ur if i not in reserved and i not in named_ur]
    if not never:
        raise SasstraceError(
            "sasstrace_ur_budget",
            "every uniform register the trace may take is named by the kernel, and the trace needs one that "
            "no kernel row names to count its records")
    live = set(entry_live)
    n_dead = None
    # the highest never-named UR that leaves the setup its two even pairs and three singles
    for count in reversed(never):
        dead = [i for i in band_ur if i not in reserved and i != count and f"UR{i}" not in live]
        n_dead = len(dead) if n_dead is None else n_dead
        try:
            addr = take_aligned(dead, 2, 2)
            meta = take_aligned(dead, 2, 2)
            t, base_lo, n = take_one(dead), take_one(dead), take_one(dead)
        except SasstraceError:
            continue
        return count, addr, meta, t, base_lo, n, tuple(sorted({addr, addr + 1, meta, meta + 1, t, base_lo, n}))
    raise SasstraceError(
        "sasstrace_ur_budget",
        f"its setup needs 7 uniform registers dead on entry beside the count (two even pairs and three singles), "
        f"and {n_dead} are")


def _held_fresh(free_from: int):
    """The held kit's fresh R: the vector kit's quad, pair and lane register, and one more for the slot
    arithmetic: ``(quad, pair, lane, tmp)``. The pair and the singles fill any gap below the quad first."""
    quad = -(-free_from // 4) * 4
    gap = list(range(free_from, quad))
    nxt = quad + 4
    pair = next((g for g in gap if g % 2 == 0 and g + 1 in gap), None)
    if pair is None:
        pair, nxt = nxt, nxt + 2
    singles = [g for g in gap if g not in (pair, pair + 1)]
    while len(singles) < 2:
        singles.append(nxt)
        nxt += 1
    return quad, pair, singles[0], singles[1]


def _ur_need(profile: str, hidden: bool) -> str:
    """The uniform registers a kit of ``profile`` takes, in words (the descriptor pair on sm_80/sm_89 too)."""
    if profile in QUAD_META_PROFILES:
        return ("11 (two even pairs, a 4-aligned quad, three singles)" if hidden
                else "9 (an even pair, a 4-aligned quad, three singles)")
    return ("9 (three even pairs, three singles)" if hidden
            else "7 (two even pairs, three singles)")


def _fresh(r_lane: int, r_tmp: Optional[int], r_quad: Optional[int],
           r_addr: Optional[int] = None) -> List[int]:
    out = ([] if r_lane is None else [r_lane]) + ([r_tmp] if r_tmp is not None else [])
    if r_quad is not None:
        out += [r_quad + k for k in range(4)]
    if r_addr is not None:
        out += [r_addr, r_addr + 1]
    return sorted(out)


def warp_limits(base: int, declared: int, arch: str) -> Dict[str, int]:
    """Register-limited resident warps per SM before and after the growth (blocks and shared memory may
    bind first)."""
    return {"before": regcount_mod.register_warp_limit(base, arch),
            "after": regcount_mod.register_warp_limit(declared, arch)}


#: what each profile a register refusal may offer costs, in the refusal's words
_WAY_WORDS = {PROFILE_USTGR: "profile 'ustgr' (4 fresh registers, slower stores)",
              PROFILE_DEAD: "profile 'dead' (no fresh register, but a row short of dead registers is not traced)"}


def regcount_fix(ways: Sequence[str] = ()) -> str:
    """The way out of a kit whose registers do not fit: each profile in ``ways``, which the caller found
    builds this launch, then a kernel with fewer live registers, which always does. A profile is never
    offered unchecked: the arch may lack it, its own registers may not fit either, or, for a kernel that
    took the held kit, it needs more uniform registers than the kernel leaves."""
    words = [_WAY_WORDS[p] for p in ways] + ["a kernel with fewer live registers"]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + ", or " + words[-1]


def _threads(block) -> int:
    b = (list(block) + [1, 1, 1])[:3]
    return int(b[0]) * int(b[1]) * int(b[2])


def block_room_words(base: int, declared: int, block, arch: str) -> Optional[str]:
    """Why no block of this shape fits an SM at ``declared`` when one fits at ``base``, else None: a
    certain CUDA_ERROR_OUT_OF_RESOURCES, cooperative or not."""
    threads = _threads(block)
    wpb = -(-threads // LANES)
    lim = warp_limits(base, declared, arch)
    if not wpb or lim["after"] // wpb or not lim["before"] // wpb:
        return None
    return (f"a {threads}-thread block needs {wpb} warps on one SM, and at "
            f"{declared} registers an SM holds {lim['after']} warps by registers (the "
            f"kernel as compiled, at {base}: {lim['before']}), so no block fits an SM")


def residency_words(kit, launch: dict, arch: str, num_sms: Optional[int] = None, *,
                    certain: bool = False) -> Optional[str]:
    """Why a cooperative launch may not have every block resident at the kit's register count, else None.
    ``certain`` answers only when the launch must fail (720); without it, explaining a 720 the GPU returned,
    the lost residency is the answer. Registers alone decide: every other limit only lowers residency
    (dsv4_fast_fusedplan_topk_csa_t1, 148 x 512 threads at 128 registers, lost its one block per SM)."""
    if not launch.get("cooperative"):
        return None
    g = (list(launch.get("grid", [1, 1, 1])) + [1, 1, 1])[:3]
    threads = _threads(launch.get("block", [1, 1, 1]))
    wpb = -(-threads // LANES)
    base, declared = int(kit.base_regcount), int(kit.declared_regcount)
    lim = warp_limits(base, declared, arch)
    before, after = lim["before"] // wpb, lim["after"] // wpb
    if after >= before:
        return None
    blocks = g[0] * g[1] * g[2]
    if num_sms is not None and after and blocks <= after * num_sms:
        return None
    if certain and after and num_sms is None:
        return None
    s = (f"a cooperative launch needs all {blocks} block(s) resident at once, and the "
         f"instrumented kernel declares {declared} registers against the original's "
         f"{base}: a {threads}-thread block then fits "
         + (f"{after} per SM" if after else "no SM at all")
         + f" by registers, where the original fits {before}")
    if num_sms is not None and after:
        s += (f", so {num_sms} SMs hold {after * num_sms} of the {blocks}. Fix: trace a "
              f"launch of at most {after * num_sms} blocks, if the kernel tolerates a smaller grid")
    elif not after:
        s += (". A block this size cannot be traced: the trace's fresh registers sit "
              "above the kernel's own, and an SM has no room for them at this block size")
    return s
