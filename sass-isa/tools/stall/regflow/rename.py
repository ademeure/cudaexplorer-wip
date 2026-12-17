#!/usr/bin/env python3
"""regflow.rename: the rename engine.

A rename moves a web closure, never a textual register: the closure pulls every
occurrence of its webs and the full unit set of each carrying token
(`FADD R5, R4, R5` welds two R5 webs), and every unit shifts by one delta that
keeps each occurrence's alignment.

Interference, with S = the points where the closure W is live-in plus its
defs: a target unit is illegal iff live at some p in S (b), live-out at a def
of W (a), or written by a row in S other than W's defs (c). Clause (c) relaxes
at a member web's own last-use reader where the web is value-dead-out
(operands are read before dests are written; silicon-proven by dual-path
parity; loop-carried webs never qualify). ``exclude_webs`` drops a joint
solve's co-members from (a)-(c); only solve_groups' mutual rule makes that
sound.

Structural refusals are reason-coded (entry webs, R1, opaque or barrier rows in
the web, values reaching CALL/RET or a poison fence, unresolved control,
unknown-root control risk, simple-mode cross-block webs, S spanning a poison
row). A rule-exact opaque row neither fences nor refuses spanning webs. An
unknown root refuses every rename in the function unless its control is
certified or --assume-unknown-noncontrol is set. Every rewrite is closed-loop
checked: classify(new_text) must equal the renamed sets.
"""

import functools
import os
import re
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import sass_rw  # noqa: E402
from rsi_core.arches import ur_max_index  # noqa: E402
from regflow import budget as _budget  # noqa: E402
from regflow import regflow_native  # noqa: E402
from regflow.liveness import Liveness, Webs  # noqa: E402
from regflow.program import (CLASS_BASE, CLASS_SIZE, CLASS_ORDER,  # noqa: E402
                             N_UNITS, R1_UNIT, class_of, name_of, units_of)

_NAME_RE = re.compile(r"^(UR|UP|R|P)(\d+)$")
_REG_WORD_RE = re.compile(r"\b(?:UR|UP|R|P)\d+\b")
_UNIT_NAMES = tuple(name_of(u) for u in range(N_UNITS))
_ORIG_NAME_OF = name_of


def _name_key(name):
    m = _NAME_RE.match(name)
    return (CLASS_ORDER.index(m.group(1)), int(m.group(2)))


@functools.lru_cache(maxsize=1024)
def _sub_pat(keys):
    return re.compile(r"\b(?:%s)\b" % "|".join(keys))


def _sub_multi(text, mapping):
    """Simultaneous whole-token substitution (R4->R6 while R6->R8)."""
    if all(_NAME_RE.match(k) is not None for k in mapping):
        return _REG_WORD_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
    pat = _sub_pat(tuple(sorted(mapping, key=len, reverse=True)))
    return pat.sub(lambda m: mapping[m.group(0)], text)


class KernelAnalysis:
    def __init__(self, program, mode="simple", max_reg=None, regcount=None,
                 assume_unknown_noncontrol=False):
        if mode not in ("simple", "full"):
            raise ValueError("mode must be 'simple' or 'full'")
        from .program import is_hidden_desc_arch
        if is_hidden_desc_arch(program.arch):
            # sm_8x ops read a UR descriptor pair from a non-textual field, which
            # a text rename cannot rewrite: refuse the arch
            raise ValueError(
                f"rename/analysis unsupported on hidden-descriptor arch "
                f"{program.arch}: descriptor UR reads live in an unrenamable "
                f"encoding field (see regflow/program.py hidden_desc_urs)")
        self.program = program
        self.mode = mode
        self.assume_unknown_noncontrol = bool(assume_unknown_noncontrol)
        self.liveness = Liveness(program)
        self.webs = Webs(program, self.liveness.cfg)
        self.budget = _budget.compute(program.max_r_index, max_reg, regcount,
                                      arch=program.arch)
        self._batch = None  # lazy per-web interference masks (batch F1)
        self._qual = None  # lazy per-web last-use relax points
        self._webunits = None  # lazy per-web unit masks

    def web_unit_masks(self):
        """Per-web unit bitsets, cached (shared with pairs.py)."""
        if self._webunits is None:
            out = []
            for w in self.webs.webs:
                mk = 0
                for u in w.units:
                    mk |= 1 << u
                out.append(mk)
            self._webunits = out
        return self._webunits

    def _qual_points(self):
        """Per-web sorted last-use relax points (clause (c)): rows that read the
        web, are not its defs, write something, and where it is value-dead-out."""
        if self._qual is None:
            live = self.webs.live
            insts = self.program.insts
            out = []
            for k, w in enumerate(self.webs.webs):
                defs_k = {d for (d, _u) in w.defs}
                out.append(tuple(sorted(
                    {j for (j, _u) in w.uses
                     if j not in defs_k and insts[j].writes
                     and not live.live_out(j, k)})))
            self._qual = out
        return self._qual

    def _live_excl(self, unit_mask, web_live_mask, excl_bits):
        """`unit_mask` minus units carried only by excluded live webs here."""
        ex = web_live_mask & excl_bits
        if not ex:
            return unit_mask
        wu = self.web_unit_masks()
        drop = 0
        while ex:
            low = ex & -ex
            drop |= wu[low.bit_length() - 1]
            ex ^= low
        keep = web_live_mask & ~excl_bits
        while keep and drop:
            low = keep & -keep
            drop &= ~wu[low.bit_length() - 1]
            keep ^= low
        return unit_mask & ~drop

    # -- batch interference precompute (DESIGN §Interference, batch form) ---

    def _batch_masks(self):
        """Per-web forbidden masks and S-spanning flags in one pass, so
        ``renames_all`` is not O(n^2): forb[k] = OR(live_in | writes over S_k)
        | OR(live_out at k's defs); bar/poi flag a barrier or poison point in
        S_k. Answer-identical to the reference path (differential-tested): own
        def bits stay in (c), but any target overlapping W is refused anyway.
        Segments are each web's runs of live-in rows (Webs.live.runs) and each
        OR comes from a doubling sparse table: ~O(n log n) for the kernel."""
        if self._batch is not None:
            return self._batch
        self._batch = regflow_native.run("batch_masks", _batch_masks_py, self)
        return self._batch

    # -- web closure -------------------------------------------------------

    def _closure(self, i0, reg0):
        """-> (occs, web_ids, reasons): occurrences, member webs, refusals."""
        insts = self.program.insts
        webs = self.webs
        occs, web_ids, reasons = set(), set(), set()
        stack = [(i0, reg0)]
        while stack:
            j, rn = stack.pop()
            if (j, rn) in occs:
                continue
            inst = insts[j]
            attr = inst.regs.get(rn)
            if attr is None:
                reasons.add("barrier_instruction" if inst.barrier
                            else "opaque_instruction")
                break
            occs.add((j, rn))
            new_webs = []
            for u in sorted(attr.write_units):
                new_webs.append(webs.def_web[(j, u)])
            for u in sorted(attr.read_units):
                new_webs.append(webs.use_web[(j, u)])
            for k in new_webs:
                if k in web_ids:
                    continue
                web_ids.add(k)
                w = webs.webs[k]
                if w.has_entry:
                    reasons.add("entry_web")
                for (d, u) in w.defs:
                    owner = insts[d].owner_of(u, "w")
                    if owner is None:
                        reasons.add("barrier_instruction"
                                    if insts[d].barrier else
                                    "opaque_instruction")
                    else:
                        stack.append((d, owner))
                for (jj, u) in w.uses:
                    owner = insts[jj].owner_of(u, "r")
                    if owner is None:
                        reasons.add("barrier_instruction"
                                    if insts[jj].barrier else
                                    "opaque_instruction")
                    else:
                        stack.append((jj, owner))
            if reasons & {"barrier_instruction", "opaque_instruction"}:
                break
        return occs, web_ids, reasons

    # -- the query ---------------------------------------------------------

    def rename_query(self, inst_idx, reg, to=None, use_batch=False,
                     exclude_webs=frozenset()):
        """One F1 query. ``use_batch=False`` is the reference path (S and the
        mask from scratch); ``use_batch=True`` uses ``_batch_masks``
        (answer-identical, what ``renames_all`` uses). ``exclude_webs``: joint
        solves only, reference path only."""
        return regflow_native.run(
            "rename_query", _rename_query_py,
            self, inst_idx, reg, to, use_batch, exclude_webs)

    def _closed_loop_ok(self, j, mapping, delta, new_text):
        """classify(new_text) must equal the expected renamed sets."""
        inst = self.program.insts[j]
        un = _UNIT_NAMES if name_of is _ORIG_NAME_OF else None
        exp_r = {un[u] if un else name_of(u) for u in units_of(inst.reads)}
        exp_w = {un[u] if un else name_of(u) for u in units_of(inst.writes)}
        add_r, add_w = set(), set()
        for rn in mapping:
            a = inst.regs[rn]
            for u in a.read_units:
                exp_r.discard(un[u] if un else name_of(u))
                add_r.add(un[u + delta] if un else name_of(u + delta))
            for u in a.write_units:
                exp_w.discard(un[u] if un else name_of(u))
                add_w.add(un[u + delta] if un else name_of(u + delta))
        exp_r |= add_r
        exp_w |= add_w
        try:
            rw = sass_rw.classify(new_text)
        except Exception:
            return False
        return set(rw.reads) == exp_r and set(rw.writes) == exp_w

    def renames_all(self, use_batch=True):
        """Batch F1: one query per (row, written textual reg), via
        ``_batch_masks`` by default; ``use_batch=False`` runs the reference
        path (differential-tested byte-identical)."""
        if (use_batch and regflow_native.mode() != "0"
                and "rename_query" not in vars(self)
                and type(self).rename_query is KernelAnalysis.rename_query):
            return regflow_native.run("renames_all_prep", _renames_all_py, self, use_batch)
        return _renames_all_py(self, use_batch)


def _batch_masks_py(ka):
    """LEGACY: _batch_masks' Python body."""
    p = ka.program
    insts = p.insts
    n = p.n
    live_in, live_out = ka.liveness.live_in, ka.liveness.live_out
    contrib = [live_in[q] | insts[q].writes for q in range(n)]
    levels = [contrib]
    j = 1
    while n and (1 << j) <= n:
        prev, half = levels[-1], 1 << (j - 1)
        levels.append([prev[q] | prev[q + half]
                       for q in range(n - (1 << j) + 1)])
        j += 1

    def seg_or(a, b):
        k = (b - a + 1).bit_length() - 1
        lv = levels[k]
        return lv[a] | lv[b - (1 << k) + 1]

    nbar = [0] * (n + 1)
    npoi = [0] * (n + 1)
    for q in range(n):
        nbar[q + 1] = nbar[q] + (1 if insts[q].barrier else 0)
        npoi[q + 1] = npoi[q] + (1 if (insts[q].poison
                                       and not insts[q].barrier) else 0)
    nw = len(ka.webs.webs)
    forb = [0] * nw
    bar = [False] * nw
    poi = [False] * nw
    qual = ka._qual_points()

    def close(k, a, b):
        qs = [q for q in qual[k] if a <= q <= b]
        if qs:
            prev = a
            for q in qs:
                if prev <= q - 1:
                    forb[k] |= seg_or(prev, q - 1)
                forb[k] |= live_in[q]
                prev = q + 1
            if prev <= b:
                forb[k] |= seg_or(prev, b)
        else:
            forb[k] |= seg_or(a, b)
        if nbar[b + 1] > nbar[a]:
            bar[k] = True
        if npoi[b + 1] > npoi[a]:
            poi[k] = True

    for k, a, b in ka.webs.live.runs():
        close(k, a, b)
    for k, w in enumerate(ka.webs.webs):
        for (d, _u) in w.defs:
            forb[k] |= contrib[d] | live_out[d]
            if insts[d].barrier:
                bar[k] = True
            elif insts[d].poison:
                poi[k] = True
    return forb, bar, poi


def _rename_query_py(ka, inst_idx, reg, to=None, use_batch=False,
                     exclude_webs=frozenset()):
    """LEGACY: rename_query's Python body."""
    p = ka.program
    res = {"inst": inst_idx, "reg": reg, "mode": ka.mode,
           "assume_unknown_noncontrol": ka.assume_unknown_noncontrol,
           "refused": True, "reasons": [], "web": None,
           "targets": [], "chosen": None, "rewrites": [],
           "closed_loop_verified": False}
    if not (0 <= inst_idx < p.n):
        res["reasons"] = ["inst_out_of_range"]
        return res
    inst = p.insts[inst_idx]
    if inst.barrier:
        res["reasons"] = ["barrier_instruction"]
        return res
    if inst.opaque:
        res["reasons"] = ["opaque_instruction"]
        return res
    if reg not in inst.regs:
        res["reasons"] = ["register_not_in_instruction"]
        return res
    if ka.liveness.unresolved:
        res["reasons"] = ["cfg_unresolved"]
        return res
    if (p.unknown_control_roots
            and not ka.assume_unknown_noncontrol):
        res["reasons"] = ["unknown_root_control_risk"]
        res["unknown_roots"] = p.unknown_control_roots
        return res

    occs, web_ids, reasons = ka._closure(inst_idx, reg)
    units = set()
    for k in web_ids:
        units |= ka.webs.webs[k].units
    def_insts = sorted({d for k in web_ids
                        for (d, _u) in ka.webs.webs[k].defs})
    use_sites = sorted({nd for k in web_ids
                        for nd in ka.webs.webs[k].uses})
    occ_insts = {j for (j, _r) in occs}
    res["web"] = {
        "ids": sorted(web_ids),
        "units": [name_of(u) for u in sorted(units)],
        "defs": sorted([d, name_of(u)] for k in web_ids
                       for (d, u) in ka.webs.webs[k].defs),
        "uses": [[j, name_of(u)] for (j, u) in use_sites],
        "occs": sorted([j, rn] for (j, rn) in occs),
    }
    classes = {class_of(u) for u in units}
    if len(classes) > 1:
        reasons.add("mixed_class")
    cls = min(classes) if classes else None
    W = 0
    for u in units:
        W |= 1 << u
    if cls == "R" and (W >> R1_UNIT) & 1:
        reasons.add("reserved_r1")

    live_in, live_out = ka.liveness.live_in, ka.liveness.live_out
    web_mask = 0
    for k in web_ids:
        web_mask |= 1 << k
    live = ka.webs.live
    if use_batch:
        S = None
        bforb, bbar, bpoi = ka._batch_masks()
    else:
        S = sorted(live.rows_live_in(web_ids) | set(def_insts))
    cq = ka.liveness.callret_qualifies
    cF = ka.liveness.callret_F
    callret_relax = cq and (W & cF) == 0
    spanned = False
    if web_ids & ka.webs.barrier_reach:
        spanned = True
        if not callret_relax:
            reasons.add("spans_call_ret")
    if web_ids & ka.webs.poison_reach:
        reasons.add("reaches_opaque")
    if use_batch:
        if any(bbar[k] for k in web_ids):
            spanned = True
            if not callret_relax:
                reasons.add("spans_call_ret")
        if any(bpoi[k] for k in web_ids):
            reasons.add("spans_opaque")
    else:
        for q in S:
            if p.insts[q].barrier:
                spanned = True
                if not callret_relax:
                    reasons.add("spans_call_ret")
            elif p.insts[q].poison:
                reasons.add("spans_opaque")

    if ka.mode == "simple":
        blocks = {ka.liveness.cfg.block_of[j]
                  for j in (occ_insts | set(def_insts))}
        if len(blocks) != 1:
            reasons.add("cross_block")
        else:
            b = blocks.pop()
            _s, e = ka.liveness.cfg.blocks[b]
            if any(live.live_out(e - 1, k) for k in web_ids):
                reasons.add("live_at_block_exit")

    if reasons:
        res["reasons"] = sorted(reasons)
        return res
    res["refused"] = False

    forb = 1 << R1_UNIT
    if use_batch:
        if exclude_webs:
            raise ValueError("exclude_webs is reference-path only")
        for k in web_ids:
            forb |= bforb[k]
    else:
        excl_bits = 0
        for k in exclude_webs:
            excl_bits |= 1 << k
        excl_bits &= ~web_mask
        if excl_bits:
            for q in S:
                forb |= ka._live_excl(live_in[q], live.webs_in(q), excl_bits)
            for d in def_insts:
                forb |= ka._live_excl(live_out[d], live.webs_out(d), excl_bits)
        else:
            for q in S:
                forb |= live_in[q]
            for d in def_insts:
                forb |= live_out[d]
        excl_def_bits = {}
        for k in exclude_webs:
            if (web_mask >> k) & 1:
                continue
            for (d, u) in ka.webs.webs[k].defs:
                excl_def_bits[d] = excl_def_bits.get(d, 0) | (1 << u)
        qual = ka._qual_points()
        for k in web_ids:
            skip = qual[k]
            defs_k = {d for (d, _u) in ka.webs.webs[k].defs}
            Sk = live.rows_live_in((k,)) | defs_k
            for q in Sk:
                if q in skip:
                    continue
                forb |= (p.insts[q].writes
                         & ~excl_def_bits.get(q, 0))

    if callret_relax and spanned:
        forb |= cF

    base_off = CLASS_BASE[cls]
    locs = [u - base_off for u in units]
    lo, hi = min(locs), max(locs)
    if cls == "R":
        hi_allowed = min(ka.budget["max_index"], CLASS_SIZE["R"] - 1)
    elif cls == "UR":
        hi_allowed = ur_max_index(p.arch)
    else:
        hi_allowed = CLASS_SIZE[cls] - 1
    align = max(p.insts[j].regs[rn].align for (j, rn) in occs)
    deltas = []
    for delta in range(-lo, hi_allowed - hi + 1):
        if delta == 0 or delta % align:
            continue
        shifted = W << delta if delta > 0 else W >> -delta
        if (shifted & forb) or (shifted & W):
            continue
        deltas.append(delta)

    qbase = inst.regs[reg].base
    res["targets"] = ["%s%d" % (cls, qbase + d) for d in deltas]
    res["align"] = align

    if to is not None:
        m = _NAME_RE.match(to)
        if m is None or m.group(1) != cls or \
                (int(m.group(2)) - qbase) not in deltas:
            res["refused"] = True
            res["reasons"] = ["target_not_eligible"]
            return res
        delta = int(m.group(2)) - qbase
    elif deltas:
        delta = deltas[0]
    else:
        res["refused"] = True
        res["reasons"] = ["no_free_targets"]
        return res
    res["chosen"] = "%s%d" % (cls, qbase + delta)

    by_inst = {}
    for (j, rn) in sorted(occs):
        a = p.insts[j].regs[rn]
        by_inst.setdefault(j, {})[rn] = "%s%d" % (cls, a.base + delta)
    rewrites = []
    for j in sorted(by_inst):
        old = p.texts[j]
        new = _sub_multi(old, by_inst[j])
        if not ka._closed_loop_ok(j, by_inst[j], delta, new):
            res["refused"] = True
            res["reasons"] = ["closed_loop_failed"]
            res["chosen"], res["rewrites"] = None, []
            return res
        rewrites.append([j, old, new])
    res["rewrites"] = rewrites
    res["closed_loop_verified"] = True
    return res


def _renames_all_py(ka, use_batch=True):
    """LEGACY: renames_all's Python body."""
    out = []
    flag = ka.assume_unknown_noncontrol
    for i, inst in enumerate(ka.program.insts):
        if inst.barrier or inst.opaque:
            if inst.writes:
                out.append({"inst": i, "reg": None, "mode": ka.mode,
                            "assume_unknown_noncontrol": flag,
                            "refused": True,
                            "reasons": ["barrier_instruction"
                                        if inst.barrier else
                                        "opaque_instruction"],
                            "web": None, "targets": [], "chosen": None,
                            "rewrites": [],
                            "closed_loop_verified": False})
            continue
        for rn in sorted(inst.regs, key=_name_key):
            if inst.regs[rn].write_units:
                out.append(ka.rename_query(i, rn, use_batch=use_batch))
    return out
