"""The register-declaration search: candidate scoring and the search over declarations."""
from __future__ import annotations

from typing import Dict, List, Optional

from ... import operation_budget as budget_clock
from .. import regplan as regplan_mod
from .. import regcount as regcount_mod
from .. import shard as shard_mod
from ..model import row_ref, ring_plans_on, KtimeError, point_homes, RING_LOOP_MODES, RING_NO_SCOREBOARD
from . import exitkit, loopmodes
from .reglimits import (_register_candidates, _planned_ids, _measured_count, _growth_remedy,
                        _growth_blocked, _growth_next, _growth_why)


def _shards_of(points, rp_all, unhomable=(), leftover_of_shard=None,
               leftover_alone=None) -> int:
    """The shards the build would make of ``points`` at ``rp_all``'s capacity (D6).

    Capacity victims ride later shards, so they count; ``unhomable`` points are dropped. With
    ``leftover_of_shard(pts)`` (the leftover of a shard's plan) the count follows the shard
    loop's retries: a fitted shard's leftovers share one retry shard, and a point failing there
    too gets its own (planned beside the anchors by ``leftover_alone``, ``leftover_of_shard``
    by default). The fitter packs by home count, so under R-first homes the fit alone
    under-counts (k_ldg: 2 fitted, 4 built)."""
    fit = [q for q in points if q.pid not in set(unhomable)]
    try:
        shards = shard_mod.assign_shards(fit, rp_all.slots)
    except KtimeError:
        # Anchors with their producer stamps (D4.6) do not fit: the build drops stamps first.
        try:
            shards = shard_mod.assign_shards(fit, rp_all.slots, stamps=False)
        except KtimeError:
            return len(points) + 1
    if leftover_of_shard is None:
        return len(shards)
    anchors = [q for q in fit if q.anchor]
    anchor_pids = {q.pid for q in anchors}
    by_pid = {q.pid: q for q in fit}

    def failed(leftover) -> list:
        return [lo.pid for lo in leftover if lo.reason == "no_home"
                and lo.pid not in anchor_pids and lo.pid in by_pid]

    n = 0
    for pts in shards:
        n += 1
        again = failed(leftover_of_shard(list(pts)))
        if not again:
            continue
        twice = failed(leftover_of_shard(anchors + [by_pid[p] for p in again]))
        if len(twice) < len(again):
            n += 1
        for p in twice:
            if not failed((leftover_alone or leftover_of_shard)(anchors + [by_pid[p]])):
                n += 1
    return n


def _growth_pays(own: dict, big: dict, *, arch: str, desc_bank) -> bool:
    """D7/D5: does capacity plan ``big`` beat the incumbent ``own``?

    Owner's order: fewer shards (a launch costs more than a point), more points homed, fewer
    block gathers (counted on the built block), fewer couriers. A tie keeps the incumbent."""
    def couriers(c):
        return c["rp_all"].report["homes_ur"]

    def homed(c):
        return len(c["rp_all"].planned)

    def movs(c):
        return exitkit._capacity_movs(c, arch=arch, desc_bank=desc_bank)

    def ring(c):
        return _ring_words(c.get("smem_ring"))

    return ((ring(big), -big["shards"], homed(big), -movs(big), -couriers(big))
            > (ring(own), -own["shards"], homed(own), -movs(own), -couriers(own)))


def _ring_words(sr) -> int:
    """Sample words a ring plan records per pass (D14): a bracket counts two, an arrival one. A
    packed bracket (D14.6) counts two as well: its wait rides the tag word."""
    if sr is None:
        return 0
    return sum(b.words - (0 if getattr(b, "packed", False) else 1) for b in sr.batches)


def _loop_boxes(candidate) -> int:
    """D8: the loops whose clock a measured shard carries, so the page draws their boxes."""
    return len({lp.header for sh in candidate["final_shards"] if not sh.duration
                for lp in (getattr(sh, "loops", ()) or ())})


def _limited_score(candidate, *, arch, desc_bank):
    """Rank a candidate: ring words (D14), lanes copy, strict counted kit, more loop boxes (D8
    THE LOOP CLOCK OUTRANKS THE POINTS), more points, fewer shards, register-limited
    occupancy, then fewer gathers and couriers, more banks, and finally the smaller
    declaration. Within one occupancy plateau a larger declaration buys no warps, so its room
    goes to R homes and banks first."""
    measured = [sh for sh in candidate["final_shards"] if not sh.duration]
    declared = candidate["lv"].budget_units.r_declared
    copies = [dict(candidate, rp_all=sh.allocation) for sh in measured]
    moves = sum(exitkit._capacity_movs(c, arch=arch, desc_bank=desc_bank) for c in copies)
    # D14.5: the candidate copies the ring with every lane only if every measured shard can.
    lanes_copy = min((int(c.get("lanes_copy") or 0) for c in copies), default=0)
    banks = min((int(c.get("bank_tier", -len(exitkit._STORE_TIERS)))
                 for c in copies), default=-len(exitkit._STORE_TIERS))
    couriers = sum(len({id(h) for q in sh.planned for h in point_homes(q) if h.courier})
                   for sh in measured)
    return (_ring_words(candidate.get("smem_ring")),
            # D14.5: lanes copy ~50 cy per 512 B against ~1,500 for one lane (k_loop at 16).
            lanes_copy,
            # D11.3: a counted kit proved with every home reserved beats a lenient one.
            int(bool(candidate.get("kit_strict", True))),
            _loop_boxes(candidate),
            # points differ between candidates only where one lost them (no home beside
            # the anchors, or the max_shards cut), and a lost point is not traded for a launch
            len(_planned_ids(candidate["final_shards"])), -len(measured),
            regcount_mod.register_warp_limit(declared, arch),
            -moves, -couriers, banks, -declared)


def _blocked_growth(finish_failed, planned: set) -> List[dict]:
    """Declarations whose plan homed points the chosen one does not and then failed to finish:
    ``{declarations, pids, code, error}`` per refusal, smallest first."""
    out: Dict[tuple, dict] = {}
    for declared, homed, exc in finish_failed:
        gain = set(homed) - set(planned)
        if not gain:
            continue
        rec = out.setdefault((exc.code, str(exc)), dict(
            declarations=[], pids=set(), code=exc.code, error=str(exc)))
        rec["declarations"].append(declared)
        rec["pids"] |= gain
    return [dict(r, declarations=sorted(set(r["declarations"])), pids=sorted(r["pids"]))
            for r in sorted(out.values(), key=lambda r: min(r["declarations"]))]


def _left_names(pids, left_out) -> str:
    by = {r.get("pid"): r for r in left_out}
    out = []
    for pid in sorted(pids):
        r = by.get(pid) or {}
        out.append(f"{r.get('kind') or 'point'} {row_ref(r['row'])}"
                   if r.get("row") is not None else f"pid {pid}")
    return ", ".join(out)


def _decl_list(decls) -> str:
    decls = sorted(set(decls))
    if not decls:
        return "none"
    if decls == _register_candidates(decls[0], decls[-1]) and len(decls) > 2:
        return f"{decls[0]}..{decls[-1]}"
    return ", ".join(str(d) for d in decls)


def _budget_blockers(budget, points, left_out, *, arch: str, loops: str, register_mode: str,
                     max_registers: Optional[int], regcount: int, ceiling: int,
                     growth_capped: bool = False, waves=None) -> Optional[dict]:
    """``{"why", "fix"[, "search"]}``: what kept the register knobs from homing ``left_out``,
    from the planner's own search, or None.

    Growth that homed some points but failed to finish names those points only; a ring on an
    arch without the base law rescues no loop point; an early stop names the declarations
    tried; else the limit that set the growth ceiling and the change that lifts it."""
    dropped = {r.get("pid") for r in left_out if r.get("kind") not in ("entry", "exit")}
    if not dropped:
        return None
    declared = budget["lv"].budget_units.r_declared
    search = budget.get("search") or {}
    knobs = f"register_mode '{register_mode}'" + (
        f", max_registers {max_registers}" if max_registers is not None
        else "")
    parts: List[str] = []
    fix: List[str] = []
    rest = set(dropped)
    for rec in search.get("blocked") or ():
        got = rest & set(rec["pids"])
        if not got:
            continue
        rest -= got
        decls = rec["declarations"]
        span = _decl_list(decls)
        reason = rec["error"].split(" Fix:")[0].rstrip(". ")
        every = got == dropped
        who = "these points" if every else _left_names(got, left_out)
        verb = "have" if every or len(got) > 1 else "has"
        parts.append(f"Register growth ({knobs}) homes {who}: at {span} registers {who} {verb} a "
                     f"home in the measured shards, but that plan fails: {reason}.")
        if rec["code"] == "ktime_ring_budget":
            fix.append(f"keep register_mode '{register_mode}' and drop the ring (loops "
                       f"\"last\"): only the ring failed for {'them' if every else who} at "
                       f"{span} registers")
        else:
            fix.append("change what that failure names")
    seen = len(dropped) - len(rest)
    if seen:
        parts.append(f"So ktime kept the {declared}-register plan, where no register is free for "
                     f"{'them' if not rest else 'those'}.")
    if rest and seen:
        # No growth claim for these: a finished grown plan the search did not pick may have
        # homed them.
        parts.append(f"No failed grown plan covers {_left_names(rest, left_out)}.")
    pts = rest
    ring_loop = (pts and loops in RING_LOOP_MODES and not ring_plans_on(arch)
                 and any(q.pid in pts and q.loop_header is not None for q in points))
    if ring_loop:
        parts.append(f"loops \"ring\" cannot be planned on {arch} at all (the shared-memory base "
                     f"law is not measured there), so it rescues none of these loop points.")
        fix.append("loops \"last\" instead of the ring")
    if pts and not search.get("complete", True):
        tried = search.get("tried") or []
        parts.append(f"The register search stopped early (the planning budget expired) after "
                     f"declaration(s) {_decl_list(tried)}, before the {ceiling}-register ceiling; "
                     f"the larger declarations were not tried.")
        fix.append("a longer total_timeout (the CLI's --total-timeout)")
    elif pts and not growth_capped and ceiling < regcount_mod.REG_MAX:
        mode_top = regcount_mod.register_ceiling(regcount, arch, register_mode, None,
                                                 waves=waves)
        mode_binds = (register_mode != "lower-occupancy" and mode_top <= ceiling)
        cap_binds = max_registers is not None and max_registers <= ceiling
        limits = " and ".join(
            ([f"the register_mode '{register_mode}' ceiling ({mode_top})"]
             if mode_binds else [])
            + ([f"your max_registers {max_registers}"] if cap_binds else []))
        if limits:
            parts.append(f"ktime tried declarations {regcount}..{ceiling}, "
                         f"the limit set by {limits}.")
        if mode_binds:
            n = waves.at(regcount, arch) if waves is not None else 0
            fix.append("register_mode \"lower-occupancy\" (it declares more at a lower occupancy"
                       + (f", and the grid may then take more than its {n} wave(s)" if n else "")
                       + (f", up to max_registers {max_registers}" if max_registers is not None
                          and not cap_binds else "") + ")")
        if cap_binds:
            fix.append(f"raise or clear max_registers {max_registers}")
    if not parts:
        return None
    out = {"why": " ".join(parts), "fix": " and ".join(fix) or None}
    if seen:
        out["search"] = True
    return out


def _ur_short(candidate) -> bool:
    """Does a candidate's full or final shard plan show uniform pressure (``ur_short``)?"""
    plans = [candidate.get("rp_all")] + [
        sh.allocation for sh in candidate.get("final_shards") or ()]
    return any(p is not None and (getattr(p, "report", None) or {}).get("ur_short") for p in plans)


def _tried_text(errors, candidates, regcount: int, ceiling: int, declared: int) -> str:
    """The clause an exhausted search ends its refusal with. the reported case item 6: when no declaration
    gave any plan and every one failed on the ring's scoreboards, it says so and does not point
    at the register count; any other mix keeps the declarations clause."""
    tried = sorted({count for count, _stage, _e in errors})
    if (not candidates and len(tried) > 1
            and all(getattr(e, "code", None) == "ktime_ring_budget"
                    and str((getattr(e, "detail", None) or {}).get("why") or "")
                    .startswith(RING_NO_SCOREBOARD)
                    for _count, _stage, e in errors)):
        # what was tried, and no more: a declaration above the ceiling (another register_mode)
        # may give the ring registers live to every EXIT, whose scoreboard pick differs from
        # the batch-local one (smemring._ring_barrier_pick)
        return (f" (each of the {len(tried)} register declarations ktime tried, "
                f"{regcount}..{ceiling}, failed on the ring's scoreboards.)")
    return (f" (ktime tried register declarations {regcount}..{ceiling} and none gave a plan; "
            f"the reason above is the one at {declared} registers.)")


def _ring_registers_short(errors) -> list:
    """D8 THE ENTRY SCRATCH: the declarations whose planning trial seated no immediate
    ring for the registers' sake alone (``loopmodes.ring_registers_short`` on that trial's own
    refusal), which the planner's entry-scratch retry may change. A refusal at the finish came
    after rings were seated, so only the plan phase counts. ``errors``: ``(declared, phase,
    KtimeError)`` as the search collects them."""
    return sorted({declared for declared, phase, exc in errors
                   if phase == "plan" and exc.code == "ktime_loop_immediate_budget"
                   and loopmodes.ring_registers_short(exc.detail)})


def _pick_limited_budget(plan_under, regcount, ceiling, *, arch, desc_bank, no_growth_advice=False,
                         warnings, finish, eligible_pids, orders=(False, True),
                         r_first_when_short=False, register_mode=None, max_registers=None,
                         block_threads=0, declaration_cap=None, waves=None, remedy_follows=None):
    """One finite search of completed plans; preserve a same-cap reference.

    ``r_first_when_short`` (homes='auto'): try R-first only when the declaration's UR-first
    plan is short of URs or failed, since the per-stamp home choice already moves every stamp
    an R can hold."""
    declarations = _register_candidates(regcount, ceiling)
    reference_top = min(regcount_mod.grown_regcount(regcount), ceiling)
    candidates, errors = [], []
    # A grown declaration that homed every point and failed to finish must not leave the base
    # declaration's "no home" as the only reason (register_mode looked ignored).
    finish_failed = []
    tried = set()
    reference = finished_reference = None
    evaluated = 0
    certified = False
    complete = True
    reference_complete = False
    try:
        for index, declared in enumerate(declarations):
            ur_first = None
            for prefer_r in orders:
                if (prefer_r and r_first_when_short and ur_first is not None
                        and not _ur_short(ur_first)):
                    continue
                # A trial a forked child finished is kept even past the deadline, like a
                # serial trial that finished before expiry.
                try:
                    candidate = plan_under(False, prefer_r, declared_regcount=declared)
                except KtimeError as exc:
                    errors.append((declared, "plan", exc))
                    tried.add(declared)
                    evaluated += 1
                    continue
                candidate.update(prefer_r=prefer_r, grow=declared > regcount)
                if declared <= reference_top and (reference is None or _growth_pays(
                        reference, candidate, arch=arch, desc_bank=desc_bank)):
                    reference = candidate
                try:
                    finish(candidate)
                except KtimeError as exc:
                    candidate["finish_error"] = exc
                    errors.append((declared, "finish", exc))
                    # The points the measured shards held when the finish refused.
                    finish_failed.append((declared, set(
                        (exc.detail or {}).get("planned_pids") or ()), exc))
                    tried.add(declared)
                    evaluated += 1
                    continue
                if declared <= reference_top and (finished_reference is None or _growth_pays(
                        finished_reference, candidate, arch=arch, desc_bank=desc_bank)):
                    finished_reference = candidate
                candidate["score"] = _limited_score(candidate, arch=arch, desc_bank=desc_bank)
                if not candidate.pop("_from_memo", False):
                    budget_clock.left()
                candidates.append(candidate)
                tried.add(declared)
                evaluated += 1
                if not prefer_r:
                    ur_first = candidate
            if declared >= reference_top:
                reference_complete = True
            # Finish the occupancy plateau in both home orders: a larger declaration on it can
            # remove transfers after every point fits (dram_read_normal256: 16 -> 24 removes
            # 11 R2URs). Past it, a complete single shard cannot be beaten just to save moves.
            plateau_complete = (
                index + 1 == len(declarations)
                or regcount_mod.register_warp_limit(declarations[index + 1], arch)
                < regcount_mod.register_warp_limit(declared, arch))
            # Not in ring mode: a larger declaration can widen the ring and beat this one.
            # Nor short of a loop clock's registers: a larger one can draw its box (D8).
            if plateau_complete and any(_measured_count(c) == 1 and not c.get("ring_mode")
                                        and c.get("kit_strict", True)
                                        and not c.get("clock_short")
                                        and _planned_ids(c["final_shards"]) == eligible_pids
                                        for c in candidates):
                certified = True
                break
    except budget_clock.BudgetExpired:
        if not reference_complete or not candidates:
            raise
        complete = False
        warnings.append("Total planning budget expired; this preview contains the "
                        "best completed feasible candidate, not a completed search.")
    # A capacity winner that fails final allocation cannot erase an earlier same-cap plan
    # that works, unless it draws more loop boxes (D8: a box outranks a point).
    reference_ids = (_planned_ids(finished_reference["final_shards"])
                     if finished_reference is not None else set())
    reference_boxes = _loop_boxes(finished_reference) if finished_reference is not None else 0
    feasible = [c for c in candidates if _planned_ids(c["final_shards"]) >= reference_ids
                or _loop_boxes(c) > reference_boxes]
    if not feasible:
        if errors:
            # Never prescribe growth this search already exhausted.
            declared, phase, exc = max(errors, key=lambda e: (e[0], e[1] == "finish"))
            failures = {}
            for count, stage, error in errors:
                key = (error.code, str(error))
                item = failures.setdefault(key, dict(code=error.code,
                    error=str(error), declarations=[], phases=[]))
                if count not in item["declarations"]:
                    item["declarations"].append(count)
                if stage not in item["phases"]:
                    item["phases"].append(stage)
            detail = dict(exc.detail, register_search=dict(
                base=regcount, ceiling=ceiling, evaluated=evaluated,
                reported_declaration=declared, reported_phase=phase,
                failures=list(failures.values()),
                ring_registers_short=_ring_registers_short(errors)))
            said = str(exc).rstrip()
            # past a TRY_ALLOC cap growth cannot help.
            remedy = (None if no_growth_advice
                      else _growth_remedy(exc, regcount, ceiling, arch, register_mode,
                                          max_registers, block_threads=block_threads,
                                          declaration_cap=declaration_cap, waves=waves,
                                          follows=remedy_follows))
            # A block too big for the grown declaration: the fix is the block or the kernel.
            blocked = (None if no_growth_advice or remedy is not None else
                       _growth_blocked(exc, ceiling, block_threads, arch))
            head = why = ""
            if blocked is not None:
                head = (f"Register growth cannot help: {blocked['why']}. "
                        f"Fix: {regcount_mod.BLOCK_REGISTER_FIX}. ")
                said = said.replace("Fix: " + regplan_mod.PRESSURE_OTHER_WAYS, "Other ways: "
                                    + regplan_mod.PRESSURE_OTHER_WAYS)
                said = said.replace(regplan_mod.PRESSURE_GROWTH_HINT, ".")
                detail["register_block_limit"] = {k: v for k, v in blocked.items() if k != "why"}
            if remedy is not None:
                # The fix first, so the message has one "Fix:"; regplan's becomes the others.
                head = regcount_mod.register_mode_fix(remedy) + " "
                why = _growth_why(remedy)
                said = said.replace("Fix: " + regplan_mod.PRESSURE_OTHER_WAYS, "Other ways: "
                                    + regplan_mod.PRESSURE_OTHER_WAYS)
                said = said.replace(regplan_mod.PRESSURE_GROWTH_HINT, ".")
                detail["register_remedy"] = remedy
            elif (remedy_follows is not None and regplan_mod.PRESSURE_GROWTH_HINT in said
                  and not remedy_follows("lower-occupancy", _growth_next(exc, ceiling) or ceiling)):
                # regplan's hint names a mode the rest of the request would refuse (item 3)
                said = said.replace(regplan_mod.PRESSURE_GROWTH_HINT, ".")
            raise KtimeError(exc.code, head + said + ("" if said.endswith(".") else ".")
                             + _tried_text(errors, candidates, regcount, ceiling, declared)
                             + why, detail) from exc
        raise KtimeError("ktime_selection", "no register candidate preserves "
                         "the reference plan's points under max_registers")
    best = max(feasible, key=lambda c: c["score"])
    best["search"] = dict(evaluated=evaluated, total=len(orders) * len(declarations),
                          complete=complete, early_stop=certified,
                          policy="allocation-endpoints-and-exact-cap",
                          reference_pids=sorted(reference_ids),
                          reference_refusal=(str(reference["finish_error"])
                                             if finished_reference is None
                                             and reference is not None
                                             and "finish_error" in reference else None),
                          tried=sorted(tried),
                          blocked=_blocked_growth(finish_failed,
                                                  _planned_ids(best["final_shards"])))
    declared = best["lv"].budget_units.r_declared
    warnings.append(f"register ceiling {ceiling}: selected declaration {declared} from "
                    f"{evaluated} evaluated home-order candidates; {_measured_count(best)} "
                    f"planned measurement shard(s). Register-limited warps per SM: "
                    f"{regcount_mod.register_warp_limit(regcount, arch)} -> "
                    f"{regcount_mod.register_warp_limit(declared, arch)}.")
    return best
