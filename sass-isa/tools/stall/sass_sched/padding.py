"""Always-legal raise-only stall pads and barrier hoists."""

from __future__ import annotations


def _pad_range(stalls, ylds, j, i, floor=2, can_touch=None,
               respect_yield=False):
    """Pad stalls latest-first until [j, i) accumulates ``floor`` cycles (rule S7).
    Raise-only, so floor-safe. Keeps stall>=12 => y=0 by clearing yield, or with
    ``respect_yield`` caps a y=1 row at 11 instead."""
    moved = False
    need = floor - sum(stalls[j:i])
    k = i - 1
    while need > 0 and k >= j:
        if can_touch is None or can_touch(k):
            cap = 11 if (respect_yield and ylds[k] == 1) else 15
            add = min(cap - stalls[k], need)
            if add > 0:
                stalls[k] += add
                need -= add
                moved = True
                if stalls[k] >= 12 and ylds[k] == 1:
                    ylds[k] = 0
        k -= 1
    return moved


def _pad_path(stalls, ylds, rows, need, can_touch=None, respect_yield=False):
    """Raise stalls latest-first until the issue distance over ``rows`` (a path
    that may take a branch; a row twice counts twice) reaches ``need``."""
    from analyze_deps import effective_issue_gap
    rows = list(rows)
    order = list(dict.fromkeys(reversed(rows)))

    def dist():
        return sum(effective_issue_gap(stalls[k], ylds[k]) for k in rows)
    while dist() < need:
        for k in order:
            if can_touch is not None and not can_touch(k):
                continue
            cap = 11 if (respect_yield and ylds[k] == 1) else 15
            if stalls[k] < cap:
                stalls[k] += 1
                if stalls[k] >= 12 and ylds[k] == 1:
                    ylds[k] = 0
                break
        else:
            return False
    return True


# Guard-law pad rounds: padding one short path can leave another short,
# as on both arms of a diamond.
GUARD_PAD_ROUNDS = 16


def _guard_rows(rec):
    """Rows that time the guard record's path, producer up to the row before the reader."""
    path = getattr(rec, "path", None)
    return list(path[:-1]) if path else list(range(rec[0], rec[1]))


def _pad_setwait(diags, stalls, ylds):
    """Pad the generator's flagged sub-2-cycle set->wait sites (rule S7). The wait
    rides the first consumer, the deadline, so it never moves earlier."""
    moved = False
    for kind, i, _b, detail in diags:
        if kind == "setwait_lt2":
            moved |= _pad_range(stalls, ylds, detail[0], i)
    return moved


def _repair_barriers(hazards, plan, stalls, ylds):
    """Always-legal repairs for verifier-flagged sites; anything unrepairable stays
    flagged. Hoist: an S1/S4 record's offender gains the barrier bit (an early
    wait on a zero counter is a free no-op). Pad: S7 sub-2-cycle set->wait."""
    changed = False
    for h in hazards:
        if h.rule in ("S1", "S4") and h.i >= 0:
            bit = 1 << h.bar if 0 <= h.bar <= 5 else 0
            if not bit and h.j >= 0:
                idx = plan.wrtdb[h.j]
                if idx == 7:
                    idx = plan.readb[h.j]
                bit = 1 << idx if idx != 7 else 0
            if bit and not plan.watdb[h.i] & bit:
                plan.watdb[h.i] |= bit
                changed = True
        elif h.rule == "S7" and h.j >= 0:
            changed |= _pad_range(stalls, ylds, h.j, h.i)
    return changed
