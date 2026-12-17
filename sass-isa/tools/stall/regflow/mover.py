#!/usr/bin/env python3
"""regflow.mover: the transitive "as early / as late as possible" cone mover.

mobility.py moves one instruction; this moves its dependence cone: earliest
pulls the in-block transitive producers along, latest pushes the consumers.
The answer is a stable list-schedule of the movement window in which cone
members take priority and every register, memory and fence edge is kept, so
set-move legality holds by construction and the scheduler gate re-verifies
the result. Regimes 1/2/3 are mobility's; regime 3 discharges each crossed
WAR/WAW with a proven rename, re-adding undischargeable edges until stable.

The window is the maximal fence-free run around the target inside its block;
a fence target refuses. ``--pin`` and ``--no-move-memory`` freeze rows via
pivot edges. Silicon use rides measured/tools/regflow_parity.py's run_move_parity, on the packed_his
path of kerneltools.regflow_emit.apply_move, never text reassembly (sass_assemble has a non-WIDE bug).
"""

import os
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

from regflow import memdeps  # noqa: E402
from regflow import mobility as rmob  # noqa: E402
from regflow import pairs as rpairs  # noqa: E402
from regflow.program import Program, name_of, units_of  # noqa: E402
from regflow.rename import KernelAnalysis  # noqa: E402

# regime-3 rounds each add an edge; past the cap, degrade to regime 1
_MAX_R3_ROUNDS = 16


def _dag_regime(regime):
    """The regime whose blocking edges form the DAG: 1 keeps every edge, 2 and
    3 drop the false deps."""
    return 1 if regime == 1 else 2


def _pair_edges(ma, window, dag_regime):
    """Every must-precede pair (a, b), a < b in `window`, that `dag_regime` forbids reordering."""
    win = sorted(window)
    edges = set()
    for ia, a in enumerate(win):
        for b in win[ia + 1:]:
            if ma._blocking(a, b, dag_regime):
                edges.add((a, b))
    return edges


def _pivot_edges(fixed, window):
    """Pivot edges freezing each row in `fixed` to its original relative order."""
    edges = set()
    for x in sorted(fixed):
        for y in window:
            if y < x:
                edges.add((y, x))
            elif y > x:
                edges.add((x, y))
    return edges


def _cone(window, edges, i, direction):
    """Transitive producers (up) or consumers (down) of `i` within `window`, `i` included."""
    preds, succs = {x: set() for x in window}, {x: set() for x in window}
    for (a, b) in edges:
        succs[a].add(b)
        preds[b].add(a)
    nbr = preds if direction == "up" else succs
    cone, stack = {i}, [i]
    while stack:
        x = stack.pop()
        for y in nbr[x]:
            if y not in cone:
                cone.add(y)
                stack.append(y)
    return cone


def _list_schedule(window, cone, edges, direction):
    """Deterministic stable topological order of `window`: the cone is pulled
    toward the direction, the rest keeps its order, every edge holds."""
    win = sorted(window)
    preds = {x: set() for x in win}
    succs = {x: set() for x in win}
    for (a, b) in edges:
        succs[a].add(b)
        preds[b].add(a)
    placed, placed_set = [], set()
    if direction == "up":
        key = lambda x: (0 if x in cone else 1, x)
        while len(placed) < len(win):
            ready = [x for x in win if x not in placed_set
                     and preds[x] <= placed_set]
            placed.append(min(ready, key=key))
            placed_set.add(placed[-1])
        return placed
    # down: emit from the back, cone first, then the largest index
    key = lambda x: (0 if x in cone else 1, -x)
    while len(placed) < len(win):
        ready = [x for x in win if x not in placed_set
                 and succs[x] <= placed_set]
        placed.append(min(ready, key=key))
        placed_set.add(placed[-1])
    return list(reversed(placed))


def _window(ma, i):
    """The fence-bounded segment [ws, we) containing i in its block; None for a fence."""
    cfg = ma.ka.liveness.cfg
    b = cfg.block_of[i]
    s, e = cfg.blocks[b]
    if ma.fence[i]:
        return None
    ws = s
    for j in range(s, i):
        if ma.fence[j]:
            ws = j + 1
    we = e
    for j in range(i + 1, e):
        if ma.fence[j]:
            we = j
            break
    return ws, we



def _cand(insts, a, b, kind, u):
    """Rename candidates discharging the dropped (kind, u) edge of a < b: the
    later writer's web first, then the other side."""
    if kind == "war":  # a reads u, b writes u
        prim = (b, insts[b].owner_of(u, "w"))
        fb = (a, insts[a].owner_of(u, "r"))
    else:  # waw: both write u
        prim = (a, insts[a].owner_of(u, "w"))
        fb = (b, insts[b].owner_of(u, "w"))
    return [(ci, cr) for ci, cr in (prim, fb) if cr is not None]


def _reordered_ka(ma, global_seq, cache):
    """Fresh KernelAnalysis of the reordered texts, cached by their identity."""
    ka, p = ma.ka, ma.p
    key = tuple(global_seq)
    got = cache.get(key)
    if got is None:
        texts = [p.texts[old] for old in global_seq]
        got = KernelAnalysis(
            Program(texts, addrs=p.addrs, name=p.name, arch=p.arch,
                    branch_targets=p.branch_targets_raw),
            mode=ka.mode, max_reg=ka.budget["max_index"],
            assume_unknown_noncontrol=ka.assume_unknown_noncontrol)
        cache[key] = got
    return got


def _discharge_cone(ma, global_seq, new_pos, crossed, cache):
    """Discharge every dropped WAR/WAW of the ``crossed`` pairs by a proven
    rename -> (ok, discharges_json, undischargeable_edges)."""
    p = ma.p
    insts = p.insts
    ka2 = _reordered_ka(ma, global_seq, cache)

    # per crossed pair, the original-index window the swap spans
    win_ext = set()
    for a, b, _k, _m in crossed:
        lo, hi = sorted((new_pos[a], new_pos[b]))
        for pos in range(lo, hi + 1):
            win_ext.add(global_seq[pos])

    plan = rmob._Discharge(ma, ka2, new_pos, win_ext)
    failed = []
    for a, b, kind, mask in crossed:
        for unit in units_of(mask):
            why = plan.edge(_cand(insts, a, b, kind, unit),
                            {"pair": [a, b], "kind": kind, "reg": name_of(unit)},
                            diagnostic=False)
            if why is not None:
                failed.append((a, b, kind, unit))
    if failed:
        return False, None, failed
    if plan.chosen:
        rewrites, why = plan.compose()
        if rewrites is None:
            return False, None, [("compose", None,
                                  ",".join(sorted(set(why))), None)]
    else:
        rewrites = []
    # Even a zero-mask independent pair requires the fresh regime-1 scan.
    renamed = plan.rescan(rewrites)
    for a, b, _kind, _mask in crossed:
        if renamed._blocking(a, b, 1):
            return False, None, [(a, b, "rescan", None)]
    return True, plan.report(rewrites) if plan.chosen else None, []


def _crossed_dropped(ma, global_seq, new_pos, window):
    """Every pair a < b in the window now swapped: one entry per dropped
    WAR/WAW edge, or (kind=None, mask=0) for an independent pair, so the
    regime-1 re-scan covers every swapped pair."""
    win = sorted(window)
    out = []
    for ia, a in enumerate(win):
        for b in win[ia + 1:]:
            if new_pos[a] > new_pos[b]:
                edges = ma._dropped(a, b)
                if edges:
                    for kind, mask in edges:
                        out.append((a, b, kind, mask))
                else:
                    out.append((a, b, None, 0))
    return out


def move_cone(ka, his, i, direction, regime=1, relaxations=(),
              pins=(), no_move_memory=False, arch=None, emit=False):
    """Cone move toward `direction` ('earliest' or 'latest') -> the answer
    dict (new_order, cone, renames, schedule verdict, packed_his on --emit)."""
    ma = rmob.MobilityAnalysis(ka, relaxations)
    p = ka.program
    down = direction == "latest"
    dirn = "down" if down else "up"
    res = {"inst": i, "direction": direction, "regime": regime,
           "relaxations": ma.relaxations, "no_move_memory": bool(no_move_memory),
           "pins": sorted(set(pins)), "verdict": None, "refused": False,
           "reasons": [], "cone": [], "moved_insts": [], "new_order": None,
           "renames": None, "limits": [], "schedule": None,
           "cycle_delta": None}
    if direction not in ("earliest", "latest"):
        res["refused"] = True
        res["reasons"] = ["bad_direction"]
        res["verdict"] = "cannot"
        return res
    if regime not in (1, 2, 3):
        # an unknown regime must not run as 2 without the regime-3 discharge
        res["refused"] = True
        res["reasons"] = ["bad_regime"]
        res["verdict"] = "cannot"
        return res
    if not (0 <= i < p.n):
        res["refused"] = True
        res["reasons"] = ["inst_out_of_range"]
        res["verdict"] = "cannot"
        return res
    res["text"] = p.texts[i]
    if ma.unavailable:
        res["refused"] = True
        res["reasons"] = [ma.unavailable]
        res["verdict"] = "cannot"
        return res
    bad_pin = [x for x in pins if not (0 <= x < p.n)]
    if bad_pin:
        res["refused"] = True
        res["reasons"] = ["pin_out_of_range"]
        res["verdict"] = "cannot"
        return res
    win = _window(ma, i)
    if win is None:
        res["refused"] = True
        res["reasons"] = ["target_is_fence"]
        res["verdict"] = "cannot"
        return res
    ws, we = win
    window = list(range(ws, we))
    res["block"] = ma.ka.liveness.cfg.block_of[i]
    res["window"] = [ws, we]

    # pins and --no-move-memory freeze via pivot edges; a frozen target cannot move
    fixed = {x for x in pins if ws <= x < we}
    if no_move_memory:
        fixed |= {x for x in window
                  if ma.mem_cls[x] != memdeps.NON_MEM}
    if i in fixed:
        res["refused"] = True
        res["reasons"] = ["target_frozen_no_move_memory"
                          if (no_move_memory and i not in pins)
                          else "target_pinned"]
        res["verdict"] = "cannot"
        return res

    dagr = _dag_regime(regime)
    base_edges = _pair_edges(ma, window, dagr) | _pivot_edges(fixed, window)
    cone = _cone(window, base_edges, i, dirn)
    res["cone"] = sorted(cone)

    cache = {}
    discharges = None
    if regime == 3:
        edges = set(base_edges)
        for _round in range(_MAX_R3_ROUNDS):
            seq = _list_schedule(window, cone, edges, dirn)
            global_seq = (list(range(0, ws)) + seq + list(range(we, p.n)))
            new_pos = {old: pos for pos, old in enumerate(global_seq)}
            crossed = _crossed_dropped(ma, global_seq, new_pos, window)
            if not crossed:
                discharges = None
                break
            ok, dis, failed = _discharge_cone(ma, global_seq, new_pos,
                                              crossed, cache)
            if ok:
                discharges = dis
                break
            # add the undischargeable edges back as must-precede and recompute
            added = False
            for a, b, _k, _u in failed:
                if isinstance(a, int) and (a, b) not in edges:
                    edges.add((a, b))
                    added = True
            if not added:  # compose/rescan failure: degrade
                edges = _pair_edges(ma, window, 1) | _pivot_edges(fixed, window)
            cone = _cone(window, edges, i, dirn)
        else:  # cap hit: regime-1 fallback
            edges = _pair_edges(ma, window, 1) | _pivot_edges(fixed, window)
            cone = _cone(window, edges, i, dirn)
            seq = _list_schedule(window, cone, edges, dirn)
            global_seq = (list(range(0, ws)) + seq + list(range(we, p.n)))
            new_pos = {old: pos for pos, old in enumerate(global_seq)}
            discharges = None
        res["cone"] = sorted(cone)
    else:
        seq = _list_schedule(window, cone, base_edges, dirn)
        global_seq = (list(range(0, ws)) + seq + list(range(we, p.n)))
        new_pos = {old: pos for pos, old in enumerate(global_seq)}

    res["new_order"] = list(global_seq)
    res["moved_insts"] = sorted(x for x in window if new_pos[x] != x)

    # what bounded the move: frozen cone members, and whether i reached the edge
    frozen_in_cone = sorted(fixed & (cone - {i}))
    if frozen_in_cone:
        res["limits"].append({"kind": "frozen_cone_members",
                              "insts": frozen_in_cone})
    edge_pos = ws if not down else we - 1
    if new_pos[i] != edge_pos:
        res["limits"].append({"kind": "dependence_bound",
                              "reached": new_pos[i],
                              "window_edge": edge_pos})

    # discharge rewrites first, then the reorder
    base_texts = list(p.texts)
    stale_lines = []
    if discharges is not None:
        res["renames"] = discharges
        for idx, _old, new in discharges["rewrites"]:
            base_texts[idx] = new
            stale_lines.append(idx)
    his = list(his) if his is not None else [0] * p.n
    moved_texts = [base_texts[old] for old in global_seq]
    moved_his = [his[old] for old in global_seq]
    res["his_body_stale"] = sorted(new_pos[idx] for idx in stale_lines)

    gate = rmob._schedule_gate(arch, p.texts, his, moved_texts, moved_his,
                               p.addrs, new_order=global_seq,
                               cfg=ka.liveness.cfg)
    res["schedule"] = gate
    if regime == 2:
        # regime 2 dropped WAR/WAW that nothing renames, so the emitted order
        # changes semantics: hypothetical, never appliable
        res["verdict"] = "hypothetical (regime-2, requires renames)"
    elif gate["status"] == "verified":
        res["verdict"] = "can (verified)"
    elif gate["status"] == "refused":
        res["verdict"] = "statically-movable-but-scheduler-refused"
    else:
        res["verdict"] = "statically-movable-unverified"
    if "cycle_delta" in gate:
        res["cycle_delta"] = gate["cycle_delta"]
    if emit and regime == 2:
        res["emit_refused"] = "regime2_requires_renames"
        emit = False
    if emit and gate.get("suspended"):
        # A suspended arch has no payload
        res["emit_refused"] = "suspended_ki327"
        emit = False
    if emit and gate["status"] != "verified":
        # a refused gate would pack the hazardous schedule, an unavailable one
        # stripped words: gate the payload, not the verdict string
        res["emit_refused"] = "schedule_%s" % gate["status"]
        emit = False
    if emit:
        res["moved_texts"] = moved_texts
        res["moved_his"] = ["0x%x" % h for h in rmob.strip_ctrl(moved_his, moved_texts)]
        if gate.get("packed_his"):
            res["moved_his"] = gate["packed_his"]
    elif "packed_his" in gate:
        del gate["packed_his"]
    return res
