#!/usr/bin/env python3
"""regflow.mobility: three-regime within-block mobility.

How far can row i move inside its block? Only i moves, so the answer comes from
its pairwise edges to each row it would cross, plus motion fences that never
move and nothing crosses (control flow, RW.barrier rows, memdeps.FENCE_ROOTS,
B-register ops, indirect roots, LDGSTS and its fillers, uncertified unknown
roots). Edges: per-unit register RAW/WAR/WAW (poison and barrier rows read
and write everything) plus memdeps memory edges.

Regimes: 1 binds every edge; 2 keeps only true RAW (and WAR/WAW into a merging
def or touching an opaque row); 3 is 2 with each dropped WAR/WAW discharged by
a real rename, legal in the original and the moved geometry and re-scanned on
every crossed pair (bounds are contiguous). Regime 2 is never appliable: its
raw reorder corrupts values (`FADD R4,R2,R3; FADD R2,R5,R6`), so it is
"hypothetical (regime-2, requires renames)" with no --emit payload.

``request_move`` gates on a conservative want_barriers schedule of the moved
sequence with zero hazards ("can (verified)"); otherwise
"statically-movable-but-scheduler-refused", or "statically-movable-unverified"
without a bundle. Stall/yield/barrier bits (41-57) are stripped first; renamed
lines keep stale his body bits, flagged in ``his_body_stale``.
"""

import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402
from analyze_deps import CTRL_FLOW, dead_transfer  # noqa: E402
from rsi_core.sass_text import never_transfers  # noqa: E402
from regflow import costmodel  # noqa: E402
from regflow import memdeps  # noqa: E402
from regflow import pairs as rpairs  # noqa: E402
from regflow import regflow_native  # noqa: E402
from regflow.program import (ALL_MASK, CALL_OVERLAY, CERTIFIED_CONTROL,  # noqa: E402
                             CERTIFIED_NONCONTROL, Inst, Program,
                             analyze_text, is_indirect_root, name_of,
                             units_of)
from regflow.rename import KernelAnalysis  # noqa: E402
from ldgsts_fill import ldgsts_filler  # noqa: E402

# \b never fires inside an alnum run, so 0xB0 / SB0 / B2R never match; "B0" does
_BREG_RE = re.compile(r"\bB\d+\b")
# CTRL_FLOW + cfg's BOUNDARY_ROOTS|BSSY + the convergence/side-effect class
_FENCE_ROOTS = (frozenset(CTRL_FLOW) | frozenset(CERTIFIED_CONTROL)
                | memdeps.FENCE_ROOTS)

# stall 41-44 | yield 45 | wrtdb 46-48 | readb 49-51 | watdb 52-57
_CTRL_MASK = 0x1FFFF << 41

_MEM_CLS_CACHE = {}
_MEM_CLS_KEY = None


def _classify_mem_cached(inst):
    """Memoize memdeps.classify_mem by (root, text), invalidating if rules change."""
    global _MEM_CLS_CACHE, _MEM_CLS_KEY
    if inst.barrier or inst.opaque or inst.unknown:
        return memdeps.OPAQUE_MEM
    cur_key = (id(memdeps.classify_mem), memdeps.MOVABLE_ROOTS, sass_rw.rw_generation())
    if _MEM_CLS_KEY != cur_key:
        _MEM_CLS_CACHE = {}
        _MEM_CLS_KEY = cur_key
    key = (inst.root, inst.text)
    got = _MEM_CLS_CACHE.get(key)
    if got is None:
        got = memdeps.classify_mem(inst)
        _MEM_CLS_CACHE[key] = got
    return got


def is_motion_fence(inst, assume_unknown_noncontrol=False, mem_cls=None):
    """Nothing crosses a motion fence and it never moves; ``mem_cls`` is an
    optional precomputed memdeps.classify_mem(inst)."""
    if inst.barrier:
        return True
    root = inst.root
    if root in _FENCE_ROOTS or is_indirect_root(root):
        return True
    if root == "LDGSTS" or ldgsts_filler(inst.text):
        # the LDGSTS fill rule: a shared store between the fillers and their
        # LDGSTS can land after the copy, so neither side moves
        return True
    if inst.unknown and root not in CERTIFIED_NONCONTROL \
            and not assume_unknown_noncontrol:
        # no rule: the root cannot be certified non-control
        return True
    if _BREG_RE.search(inst.text):
        return True
    # fail-closed polarity: register-only roots off the certified-movable
    # allowlist and non-invariant special-register reads fence too, so a new
    # sync root fences the day it appears
    if mem_cls is None:
        mem_cls = memdeps.classify_mem(inst)
    if mem_cls == memdeps.FENCE_LIKE:
        return True
    return False


def _move_seq(n, i, to):
    """Move row i to slot `to` -> (seq, perm): seq[new] = old, perm[old] = new."""
    seq = [x for x in range(n) if x != i]
    seq.insert(to, i)
    perm = [0] * n
    for new, old in enumerate(seq):
        perm[old] = new
    return seq, perm


def strip_ctrl(his, texts=None):
    """High words with bits 41-57 zeroed; body and reuse bits kept. Given the texts, a waiting NOP
    (ptxas 13.5's fence, sass_sched.words.is_fence_nop) keeps a wait on every scoreboard."""
    from sass_sched.words import WAIT_KEEP_MASK, is_fence_nop
    t = texts if texts is not None else [None] * len(his)
    return [((h or 0) & ~_CTRL_MASK) | (WAIT_KEEP_MASK if x is not None and is_fence_nop(x, h or 0)
                                         else 0) for h, x in zip(his, t)]


class _Discharge:
    """A joint rename plan over the original and reordered geometry: union
    legality, disjoint placements, closed-loop composition and a fresh regime-1
    rescan."""

    def __init__(self, motion, reordered, positions, window):
        self.motion = motion
        self.original = motion.ka
        self.reordered = reordered
        self.positions = positions
        self.window = frozenset(window)
        self.chosen = {}
        self.placed = []

    def edge(self, candidates, record, diagnostic=True):
        whys = []
        for inst, reg in candidates:
            key = (inst, reg)
            if key in self.chosen:
                self.chosen[key]["edges"].append(record)
                return None
            member, why = rpairs.make_member(self.original, inst, reg,
                                             "%d:%s" % key)
            if member is None:
                if diagnostic:
                    whys.append("%d:%s:%s" % (inst, reg, ",".join(why)))
                continue
            if member.pinned:
                if diagnostic:
                    whys.append("%d:%s:pinned:%s" %
                                (inst, reg, ",".join(member.query["reasons"])))
                continue
            query = self.reordered.rename_query(self.positions[inst], reg)
            if query["refused"]:
                if diagnostic:
                    whys.append("%d:%s:post_move:%s" %
                                (inst, reg, ",".join(query["reasons"])))
                continue
            post_targets = set(query["targets"])
            occurrences = {row for row, _reg in member.query["web"]["occs"]}
            avoid = 0
            for row in sorted(self.window - occurrences):
                avoid |= self.motion.eff_r[row] | self.motion.eff_w[row]
            region = frozenset(member.region) | self.window
            for target in member.query["targets"]:
                if target not in post_targets:
                    continue
                delta = int(target[len(member.cls):]) - member.cur
                shifted = rpairs._shift(member.units_mask, delta)
                if shifted & avoid or any((region & other_region)
                                          and (shifted & other_mask)
                                          for other_region, other_mask in self.placed):
                    continue
                self.placed.append((region, shifted))
                self.chosen[key] = {"member": member, "target": target,
                                    "edges": [record]}
                return None
            if diagnostic:
                whys.append("%d:%s:no_union_legal_target" % key)
        return sorted(whys)

    def compose(self):
        moves = [(plan["member"], plan["target"])
                 for _key, plan in sorted(self.chosen.items())]
        rewrites, _per_inst, why = rpairs.compose_rewrites(self.original, moves)
        return rewrites, why

    def rescan(self, rewrites):
        p = self.motion.p
        texts = list(p.texts)
        insts = list(p.insts)
        mem_cls = list(self.motion.mem_cls)
        eff_r = list(self.motion.eff_r)
        eff_w = list(self.motion.eff_w)
        for row, _old, text in rewrites:
            texts[row] = text
            (root, reads, writes, gen, kill, opaque, barrier, kills,
             poison, unknown, exact, regs, failed) = analyze_text(text)
            if (dead_transfer(root, text) or (
                    (root in CALL_OVERLAY or is_indirect_root(root))
                    and never_transfers(text, root))):
                root, gen, kill = "NOP", reads, 0
                opaque = barrier = kills = poison = unknown = False
            inst = Inst()
            inst.idx, inst.text, inst.root = row, text, root
            inst.reads, inst.writes = reads, writes
            inst.gen, inst.kill = gen, kill
            inst.opaque, inst.barrier, inst.kills = opaque, barrier, kills
            inst.poison, inst.unknown, inst.exact = poison, unknown, exact
            inst.regs, inst.failed = regs, failed
            inst._owners = None
            insts[row] = inst
            mem_cls[row] = _classify_mem_cached(inst)
            eff_r[row] = ALL_MASK if (barrier or poison) else reads
            eff_w[row] = ALL_MASK if (barrier or poison) else writes
        program = Program.__new__(Program)
        program.texts = texts
        program.n = p.n
        program.addrs = p.addrs
        program.name = p.name
        program.arch = p.arch
        program.insts = insts
        program.branch_targets_raw = p.branch_targets_raw
        motion = MobilityAnalysis.__new__(MobilityAnalysis)
        motion.ka, motion.p = self.original, program
        motion.relaxations, motion._relax = self.motion.relaxations, self.motion._relax
        motion.mem_cls = mem_cls
        motion.fence = self.motion.fence
        motion.eff_r = eff_r
        motion.eff_w = eff_w
        return motion

    def report(self, rewrites):
        return {"renames": [{"anchor": [inst, reg],
                             "web": plan["member"].query["web"]["ids"],
                             "target": plan["target"], "discharges": plan["edges"]}
                            for (inst, reg), plan in sorted(self.chosen.items())],
                "rewrites": rewrites, "closed_loop_verified": True}


class MobilityAnalysis:
    """Per-row memory classes, fences and effective register sets."""

    def __init__(self, ka, relaxations=()):
        self.ka = ka
        self.p = ka.program
        self.relaxations = memdeps.check_relaxations(relaxations)
        self._relax = frozenset(self.relaxations)
        insts = self.p.insts
        flag = ka.assume_unknown_noncontrol
        self.mem_cls = [_classify_mem_cached(x) for x in insts]
        self.fence = [is_motion_fence(x, flag, mem_cls=c)
                      for x, c in zip(insts, self.mem_cls)]
        # CALL/RET and register-touching opaque rows read and write everything
        self.eff_r = [ALL_MASK if (x.barrier or x.poison) else x.reads
                      for x in insts]
        self.eff_w = [ALL_MASK if (x.barrier or x.poison) else x.writes
                      for x in insts]
        # function-level gate: an unresolved CFG has no trustworthy blocks, and
        # an uncertified unknown root may hide a branch landing mid-block
        self.unavailable = None
        if ka.liveness.unresolved:
            self.unavailable = "cfg_unresolved"
        elif self.p.unknown_control_roots and not flag:
            self.unavailable = "unknown_root_control_risk"

    # -- pairwise edges ------------------------------------------------------

    def _reg_edges(self, a, b):
        """Register edges for the ordered in-block pair a < b."""
        out = []
        raw = self.eff_w[a] & self.eff_r[b]
        if raw:
            out.append(("raw", raw))
        war = self.eff_r[a] & self.eff_w[b]
        if war:
            out.append(("war", war))
        waw = self.eff_w[a] & self.eff_w[b]
        if waw:
            out.append(("waw", waw))
        return out

    def _keeps_false_deps(self, a, b):
        """Regime-2 keep rule for a < b: WAR/WAW survive iff the later write
        merges (predicated) or either endpoint is opaque."""
        insts = self.p.insts
        return insts[a].opaque or insts[b].opaque or not insts[b].kills

    def _blocking(self, a, b, regime):
        """[(kind, mask)] blocking the reorder of a < b under ``regime``
        (regime 3's discharges are the caller's); memory edges always bind."""
        keep = regime == 1 or self._keeps_false_deps(a, b)
        out = []
        for kind, mask in self._reg_edges(a, b):
            if kind == "raw" or keep:
                out.append((kind, mask))
        if memdeps.ordered(self.mem_cls[a], self.mem_cls[b], self._relax):
            out.append(("mem", 0))
        return out

    def _dropped(self, a, b):
        """The WAR/WAW edges regime 2 drops for the pair a < b."""
        if self._keeps_false_deps(a, b):
            return []
        return [(k, m) for k, m in self._reg_edges(a, b) if k != "raw"]

    def _edge_record(self, blocker, moved, kinds):
        """Binding-edge JSON: the blocker, its top edge kind and reason."""
        kind, mask = kinds[0]        # _blocking builds in priority order
        rec = {"inst": blocker, "kind": kind,
               "text": self.p.texts[blocker]}
        if kind == "mem":
            rec["mem"] = {"moved": self.mem_cls[moved],
                          "blocker": self.mem_cls[blocker]}
        else:
            rec["reg"] = name_of((mask & -mask).bit_length() - 1)
            if self.p.insts[blocker].opaque or self.p.insts[moved].opaque:
                rec["opaque"] = True
        return rec

    # -- regime 1/2 scans ----------------------------------------------------

    def _scan(self, i, regime, direction):
        """-> (slots, binding-record) for moving i ``direction`` (regime 1/2)."""
        return regflow_native.run(
            "mobility_scan", _mobility_scan_py, self, i, regime, direction)

    # -- regime 3: discharge machinery ---------------------------------------

    def _edge_candidates(self, i, j, direction, kind, u):
        """Rename candidates discharging the dropped (kind, u) edge between i
        and crossed j: the later writer's web first, then the other side."""
        insts = self.p.insts
        if direction == "up":               # pair (j, i): i is later
            prim = (i, insts[i].owner_of(u, "w"))
            fb = (j, insts[j].owner_of(u, "r" if kind == "war" else "w"))
        elif kind == "war":                 # pair (i, j): j writes u
            prim = (j, insts[j].owner_of(u, "w"))
            fb = (i, insts[i].owner_of(u, "r"))
        else:                               # down-WAW
            prim = (i, insts[i].owner_of(u, "w"))
            fb = (j, insts[j].owner_of(u, "w"))
        return [(ci, cr) for ci, cr in (prim, fb) if cr is not None]

    def _discharge(self, i, direction, k, dropped):
        """Discharge every dropped WAR/WAW for moving i by k -> (ok, json, fail)."""
        return regflow_native.run(
            "mobility_discharge", _discharge_py, self, i, direction, k, dropped)

    def _scan3(self, i, direction, limit=None):
        """Regime 3: regime-2 statics plus per-extent cumulative discharge."""
        lim2, bind2 = self._scan(i, 2, direction)
        if limit is not None:
            lim2 = min(lim2, limit)
        best, best_dis = 0, None
        binding = bind2
        blocked = False
        dropped = []
        for k in range(1, lim2 + 1):
            j = i - k if direction == "up" else i + k
            a, b = (j, i) if direction == "up" else (i, j)
            for kind, mask in self._dropped(a, b):
                dropped.append((j, kind, mask))
            if not dropped:
                best = k
                continue
            ok, dis, failrec = self._discharge(i, direction, k, dropped)
            if not ok:
                binding, blocked = failrec, True
                break
            best, best_dis = k, dis
        if not blocked and limit is not None and best == lim2:
            # clipped by the caller's limit, not by an edge
            _full2, binding = self._scan(i, 2, direction)
            if best < _full2:
                binding = {"kind": "limit"}
        return best, binding, best_dis

    # -- queries ---------------------------------------------------------------

    def query(self, i, regimes=(1, 2, 3)):
        p = self.p
        res = {"inst": i, "relaxations": self.relaxations,
               "refused": False, "reasons": [], "regimes": {}}
        if not (0 <= i < p.n):
            res["refused"] = True
            res["reasons"] = ["inst_out_of_range"]
            return res
        res["text"] = p.texts[i]
        if self.unavailable:
            res["refused"] = True
            res["reasons"] = [self.unavailable]
            return res
        cfg = self.ka.liveness.cfg
        b = cfg.block_of[i]
        res["block"] = b
        res["block_range"] = list(cfg.blocks[b])
        for r in regimes:
            if r == 3:
                up, bu, du = self._scan3(i, "up")
                dn, bd, dd = self._scan3(i, "down")
                res["regimes"]["3"] = {
                    "up_slots": up, "down_slots": dn,
                    "binding_edge_up": bu, "binding_edge_down": bd,
                    "discharges_up": du, "discharges_down": dd}
            else:
                up, bu = self._scan(i, r, "up")
                dn, bd = self._scan(i, r, "down")
                res["regimes"][str(r)] = {
                    "up_slots": up, "down_slots": dn,
                    "binding_edge_up": bu, "binding_edge_down": bd}
        return res

    def query_all(self, regimes=(1, 2, 3)):
        return [self.query(i, regimes) for i in range(self.p.n)]


def _mobility_scan_py(ma, i, regime, direction):
    """LEGACY: MobilityAnalysis._scan's Python body."""
    cfg = ma.ka.liveness.cfg
    b = cfg.block_of[i]
    s, e = cfg.blocks[b]
    if ma.fence[i]:
        return 0, {"kind": "self_fence", "root": ma.p.insts[i].root}
    rng = (range(i - 1, s - 1, -1) if direction == "up"
           else range(i + 1, e))
    k = 0
    for j in rng:
        if ma.fence[j]:
            return k, {"inst": j, "kind": "fence",
                       "root": ma.p.insts[j].root,
                       "text": ma.p.texts[j]}
        a, c = (j, i) if direction == "up" else (i, j)
        kinds = ma._blocking(a, c, regime)
        if kinds:
            return k, ma._edge_record(j, i, kinds)
        k += 1
    return k, {"kind": "block_boundary", "block": b}


def _discharge_py(ma, i, direction, k, dropped):
    """LEGACY: MobilityAnalysis._discharge's Python body."""
    ka, p = ma.ka, ma.p
    crossed = [i - t if direction == "up" else i + t
               for t in range(1, k + 1)]
    to = i - k if direction == "up" else i + k
    seq, perm = _move_seq(p.n, i, to)
    try:
        ka2 = KernelAnalysis(
            Program([p.texts[old] for old in seq], addrs=p.addrs,
                    name=p.name, arch=p.arch,
                    branch_targets=p.branch_targets_raw),
            mode=ka.mode, max_reg=ka.budget["max_index"],
            assume_unknown_noncontrol=ka.assume_unknown_noncontrol)
    except (regflow_native.Unusable, AssertionError):
        raise
    except Exception as exc:      # pragma: no cover — fail closed
        return False, None, {"kind": "discharge_failed",
                             "why": "post_move_analysis: %s" % exc}

    def fail(j, kind, u, why):
        return False, None, {
            "inst": j, "kind": kind, "reg": name_of(u),
            "text": p.texts[j], "undischarged": True, "why": why}

    plan = _Discharge(ma, ka2, perm, crossed + [i])
    for j, kind, mask in dropped:
        for unit in units_of(mask):
            why = plan.edge(ma._edge_candidates(i, j, direction, kind, unit),
                            {"inst": j, "kind": kind, "reg": name_of(unit)})
            if why is not None:
                return fail(j, kind, unit, why)
    rewrites, why = plan.compose()
    if rewrites is None:
        return False, None, {"kind": "discharge_failed",
                             "why": sorted(set(why))}
    renamed = plan.rescan(rewrites)
    for j in crossed:
        a, b = (j, i) if direction == "up" else (i, j)
        kinds = renamed._blocking(a, b, 1)
        if kinds:
            record = renamed._edge_record(j, i, kinds)
            record["undischarged"] = True
            record["why"] = ["renamed_scan_still_blocked"]
            return False, None, record
    return True, plan.report(rewrites), None


# The scheduler gate: fail closed, degrade loudly.


def _scheduler(arch):
    """-> (Scheduler|None, why): the process's one conservative engine for ``arch``
    (sass_sched.load, which keys the reference-free switch and every bundle file, resolves arch
    aliases and keeps no failure, so the next call after a fixed bundle builds)."""
    if not arch:
        return None, "arch_unknown"
    try:
        from sass_sched import load
        return load(arch, "conservative"), None
    except Exception as exc:  # sass_sched.Unavailable and a refusal that asks for a restart alike
        return None, "%s: %s" % (type(exc).__name__, str(exc)[:200])


def _schedule_gate(arch, texts, his, moved_texts, moved_his, addrs,
                   new_order=None, cfg=None):
    """Schedule the original and moved sequences from stripped control bits ->
    gate JSON (verified/refused/unavailable + cycle delta). With ``new_order``
    and ``cfg``: the advisory costmodel record (never a refusal), and the order
    is first checked by sass_sched.fast.fence_crossing (a crossing is refused)."""
    if new_order is not None:
        try:
            from sass_sched import fast as _fast
            cross = _fast.fence_crossing(list(texts), list(new_order),
                                         list(addrs), his=list(his))
            fence = None if cross is None else _fast.crossing_reason(
                list(texts), cross)
        except Exception as exc:          # fail closed
            fence = "fence check failed: %s: %s" % (type(exc).__name__,
                                                    str(exc)[:200])
        if fence is not None:
            return {"status": "refused", "arch": arch, "fence": fence}
    sched, why = _scheduler(arch)
    if sched is None:
        return {"status": "unavailable", "note": "scheduler_unavailable",
                "why": why}
    out = {"arch": arch}
    try:
        # the stripped words still name ptxas's program and each moved row's original row, so
        # the wait guard keeps the barriers no checked dependency explains (sass_sched.wait_keep)
        n = len(texts)
        ptxas = (list(texts), list(his), list(addrs), list(range(n)))
        ks0 = sched.schedule_kernel(list(texts), strip_ctrl(his, texts),
                                    addrs=list(addrs), want_barriers=True, ptxas=ptxas)
        ks1 = sched.schedule_kernel(list(moved_texts),
                                    strip_ctrl(moved_his, moved_texts),
                                    addrs=list(addrs), want_barriers=True,
                                    ptxas=(ptxas[:3] + (list(new_order),)
                                           if new_order is not None else
                                           (list(moved_texts), list(moved_his), list(addrs),
                                            list(range(len(moved_texts))))))
    except Exception as exc:
        out["status"] = "refused"
        out["exception"] = "%s: %s" % (type(exc).__name__, str(exc)[:300])
        return out
    ok = not ks1.hazards and not ks1.barrier_hazards and not ks1.infeasibilities
    out["status"] = "verified" if ok else "refused"
    if ks1.infeasibilities:
        out["infeasibilities"] = [str(x)[:300] for x in ks1.infeasibilities[:4]]
    out["orig"] = {"cycles": sum(ks0.stalls), "hazards": len(ks0.hazards),
                   "barrier_hazards": len(ks0.barrier_hazards)}
    out["moved"] = {"cycles": sum(ks1.stalls), "hazards": len(ks1.hazards),
                    "barrier_hazards": len(ks1.barrier_hazards)}
    out["cycle_delta"] = sum(ks1.stalls) - sum(ks0.stalls)
    from rsi_core.edit_suspension import SuspendedEditError
    try:
        out["packed_his"] = ["0x%x" % h
                             for h in ks1.packed_his(strip_ctrl(moved_his, moved_texts),
                                                     allow_hazards=True)]
    except SuspendedEditError as exc:
        # The analysis stands, but there is no payload to --emit
        out["packed_his"] = None
        out["suspended"] = str(exc)
    if ok and new_order is not None and cfg is not None:
        # score_gate_safe funnels every fault into one error record
        out["costmodel"] = costmodel.score_gate_safe(
            arch, list(texts), ks0, list(moved_texts), ks1,
            list(new_order), cfg)
    return out


def request_move(ka, his, i, to, regime=1, relaxations=(), arch=None,
                 emit=False):
    """Verdict and predicted cycle delta for moving row i to ``to``."""
    ma = MobilityAnalysis(ka, relaxations)
    p = ka.program
    res = {"inst": i, "to": to, "regime": regime,
           "relaxations": ma.relaxations, "verdict": None,
           "static": None, "schedule": None}
    if not (0 <= i < p.n and 0 <= to < p.n):
        res["verdict"] = "cannot"
        res["static"] = {"movable": False, "reasons": ["inst_out_of_range"]}
        return res
    if regime not in (1, 2, 3):
        # an out-of-range regime must never run as regime 2
        res["verdict"] = "cannot"
        res["static"] = {"movable": False, "reasons": ["bad_regime"]}
        return res
    if ma.unavailable:
        res["verdict"] = "cannot"
        res["static"] = {"movable": False, "reasons": [ma.unavailable]}
        return res
    cfg = ka.liveness.cfg
    if cfg.block_of[i] != cfg.block_of[to]:
        res["verdict"] = "cannot"
        res["static"] = {"movable": False, "reasons": ["cross_block_move"]}
        return res
    direction = "up" if to < i else "down"
    extent = abs(to - i)
    discharges = None
    if extent == 0:
        bound, binding = 0, None
    elif regime == 3:
        bound, binding, discharges = ma._scan3(i, direction, limit=extent)
    else:
        bound, binding = ma._scan(i, regime, direction)
    movable = extent <= bound
    res["static"] = {"movable": movable, "direction": direction,
                     "extent": extent, "bound": bound,
                     "binding_edge": None if movable else binding,
                     "discharges": discharges}
    if not movable:
        res["verdict"] = "cannot"
        return res

    # regime-3 discharge rewrites first, then the reorder; renamed lines' body
    # bits are stale
    base_texts = list(p.texts)
    stale_lines = []
    if discharges is not None:
        for idx, _old, new in discharges["rewrites"]:
            base_texts[idx] = new
            stale_lines.append(idx)
    seq, perm = _move_seq(p.n, i, to)
    his = list(his) if his is not None else [0] * p.n
    moved_texts = [base_texts[old] for old in seq]
    moved_his = [his[old] for old in seq]
    res["moved_from_to"] = {"old_index": i, "new_index": to}
    res["his_body_stale"] = sorted(perm[idx] for idx in stale_lines)

    gate = _schedule_gate(arch, p.texts, his, moved_texts, moved_his,
                          p.addrs, new_order=seq, cfg=cfg)
    res["schedule"] = gate
    if regime == 2:
        # regime 2 assumed renames it never computed: a hypothetical, never an
        # appliable verdict
        res["verdict"] = "hypothetical (regime-2, requires renames)"
    elif gate["status"] == "verified":
        res["verdict"] = "can (verified)"
    elif gate["status"] == "refused":
        res["verdict"] = "statically-movable-but-scheduler-refused"
    else:
        res["verdict"] = "statically-movable-unverified"
    if emit and regime == 2:
        # never hand out an appliable payload for a hypothetical answer
        res["emit_refused"] = "regime2_requires_renames"
        emit = False
    if emit and gate.get("suspended"):
        # A suspended arch has no payload; never the stripped words
        res["emit_refused"] = "suspended_ki327"
        emit = False
    if emit and gate["status"] != "verified":
        # gate the payload, not the verdict string: a refused gate's words are
        # the hazardous schedule, an unavailable gate's would be stripped
        res["emit_refused"] = "schedule_%s" % gate["status"]
        emit = False
    if emit:
        res["moved_texts"] = moved_texts
        res["moved_his"] = ["0x%x" % h for h in strip_ctrl(moved_his, moved_texts)]
        if gate.get("packed_his"):
            res["moved_his"] = gate["packed_his"]
    elif "packed_his" in gate:
        del gate["packed_his"]      # bulky; --emit opts in
    return res
