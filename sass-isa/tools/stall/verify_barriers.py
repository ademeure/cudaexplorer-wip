#!/usr/bin/env python3
"""Check scoreboard barriers on a proposed schedule.

    python3 verify_barriers.py --cubin kernel.cubin [--cfg] [--strict] [--show N]
    python3 verify_barriers.py --selfcheck

--cubin prints every hazard in each kernel of a cubin with the rows around it, and exits 1
when any hazard is blocking. --selfcheck runs the synthetic probes in barrier_selfcheck.py.
"""

import argparse
import bisect
import collections
import os
import sys
from collections import namedtuple

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]   # stall/, then sass-isa/tools for rsi_core
import sass_rw
import silicon_rules
from analyze_deps import (  # noqa: F401
    BRANCH_TGT_RE, _HIDDEN_DESC_BASES, classify_cached, decode_ctrl, load_pipes, pipe_of, refine_metas)
from predict_stall import ARCH_ALIAS, DEFAULT_PIPES  # noqa: F401
import stall_laws
from rsi_core.arches import canonical_arch
# guard_may_skip: a write that may not happen ends no earlier window or
# event
from rsi_core.sass_text import (depbar_form, may_fall_through, may_skip, may_take,  # noqa: F401
                                guard_may_skip, never_runs as guard_never_runs)
from barrier_rules import (  # noqa: F401
    ANY_GROUP, _arch_pipe, arch_rule_sets, bar_sync_completes_sts, BAR_SYNC_STS_READ_ARCHES,
    BAR_SYNC_STS_READ_GAP, BOUNDARY_ROOTS, convert_holds_source,
    COUNTED_INORDER_RTOKEN, COUNTED_INORDER_W_ARCHES,
    COUNTED_INORDER_WQ, COUNTED_INORDER_WQ_ARCHES, COUNTED_INORDER_WROOTS,
    COUNTED_PTXAS_WROOTS, COVER_R_OK, cover_r_set, DEFAULT_DATA, _depbar_count,
    depbar_group_waits, DEPBAR_LE_COVER, DEPBAR_RE, depbar_le, depbar_set, depbar_set_waits,
    depbar_token_index, DMMA_S1_ARCHES,
    DMMA_SB_ARCHES, dop_raw_law, DOP_RAW_PRODUCERS, dsetp_pred_law, Ev, F64_CONVERT_WAR,
    FENCE_S_WAITERS, _fixed_lat_roots, _FLEET_ARCHES, FLOWBREAK, FP64_FIXED_LAT_ARCHES, _fp64_grp,
    FP64_INORDER_ARCHES, FP64_INORDER_ROOTS, FP64_RCOVER_ARCHES,
    FP64_UNCLASSIFIED_ARCHES, fp64_war_arch,
    FP64_WAR_ARCHES, GRP, guard_of, guarded_cover_grps, GUARDED_RCOVER_FORMS,
    guarded_rcover_forms, GUESS_RULE, Hazard, HEXRE, HFP16_S1_ARCHES, HFP16_S1_ROOTS,
    HMMA_DEMAND_ARCHES, HMMA_NOOP_ARCHES, HMMA_S1_ARCHES, IMMA_FIXED_ARCHES, imma_raw_law,
    IMMA_RAW_PRODUCERS, IMMA_S1_ARCHES, IMMA_SB_ARCHES, indexed_ldc, LANE_RE, MBAR_ROOTS,
    opcode_tok, OWSB_GMEM_W, OWSB_XU_ROOTS, R2UR_S1_ARCHES, rcls, _rq, S2_ROOTS, S3_ROOTS,
    S4_FP64_ROOTS, S4_UNSB_ROOTS, S4_XU_ROOTS, S5_ROOTS, sb_consumer_class, sb_raw_table,
    _strict_grps, STRICT_TENSOR_SELF_ARCHES, _STRICT_TQ_SELF, _STRICT_XU_PREFIX,
    syncs_init_token_waiter, SYNCS_ROOTS, syncs_tok, token_drained_inline,
    token_index_allowed, token_index_pin, TOKEN_WAITERS, UN_AGE, UNSB_CAP, UNSB_OVERFLOW_HELD_ROOT,
    UNSB_OVERFLOW_ROOT, UNSB_OVERFLOW_ROOTS, USYNCS_ARCHES,
    VL_W_ROOTS, WAR_SAMEPIPE_OK, _wq,
    XU_ORDER_PAIRS, xu_order_pairs, xu_ordered_forms, XU_RCOVER, _XU_RCOVER,
    XU_RCOVER_ARCHES, _XU_RCOVER_BIT, XU_RCOVER_BIT_ONLY, xu_rcover_coverer,
    xu_rcover_reader, xu_war_result_rows)
from barrier_flow import (  # noqa: F401
    ALL_PRED, _block_of, branch_target, BREG_RE, BSSY_RE, bsync_pairs, call_target,
    _cfg_build, collective_regions, _falls_through, is_collective, _landing_scopes,
    _pred_writes, pred_writes, ReturnProof, _RW_UNSURE, _rw_unsure_sync, scan_transfers,
    _split_blocks, uniform_exit_arch, UNIFORM_EXIT_ARCHES, uniform_reg, UR_HELD_MEM_ROOTS,
    UR_STORE_ROOTS, ur_war_sources)
from barrier_scan import (  # noqa: F401
    blocking, undercoverage_vs_reference, _unsb_push, verify_barriers)
from module_parts import share
from analyze_deps import refine_metas

share(__name__, ("barrier_rules", "barrier_flow", "barrier_scan"))


def _refine_only_dep(h, metas, texts):
    """True iff h's register edge exists only after refine_metas: NVIDIA schedules keep
    accept_doc there (generated ones still fail closed)."""
    if h.i < 0 or h.j < 0 or not h.reg or h.rule not in ("S1", "S4"):
        return False
    rmetas = refine_metas(texts, metas)
    jr, ir = metas[h.j], metas[h.i]
    jf, iff = rmetas[h.j], rmetas[h.i]
    # the meta side (0 reads, 1 writes) of producer j and of consumer i the edge joins
    sides = {("S1", "raw"): (1, 0), ("S1", "waw"): (1, 1), ("S4", "war"): (0, 1)}.get(
        (h.rule, h.kind[:3]))
    if sides is None:
        return False
    a, b = sides
    return h.reg in jf[a] and h.reg in iff[b] and (h.reg not in jr[a] or h.reg not in ir[b])


def classify_wl(h, metas, texts, arch=""):
    """``arch``: no 'war-floor' class for fp64-producer events on FP64_WAR_ARCHES."""
    if h.rule in ("S1", "S4") and "unsb-overflow" in h.note:
        return "unsb-overflow-summary"  # past UNSB_CAP: provenance folded
    if h.rule == "S1":
        pr = metas[h.j][3] if h.j >= 0 else ""
        if pr.startswith("ATOM") and h.reg and rcls(h.reg) == "P":
            return "atom-spin"          # @P BRA spin-poll, ~4.9k sites
        if pr in ("LDSM", "LDCU"):
            return "classifier-suspect"  # rangeonly hits 1,416 + 396
        if pr == "S2UR":
            return "s2ur-launch-const"   # SR_CgaSize preamble, 595
        if pr == "LDS" and texts[h.j].startswith("@"):
            return "predicated-lds"      # hand-tuned lib sites, 539
        if pr in ("POPC", "FLO", "REDUX"):
            return "xu-chain-unverified"  # 116 + 282 + 9 (spec Q5)
        if pr == "MOVM":
            return "movm-tensorq-unverified"  # P(wrt)=0.28: NVIDIA elides
        if h.kind.startswith("waw") and pr in ("LDTM", "STTM"):
            return "ldtm-rangeonly"      # 12.9k-19.5k MINE (spec Q5)
        if h.kind in ("raw", "waw") and pr in ("LDG", "LD", "LDL", "LDS"):
            # cfg-mode: an in-flight load dest reached only via a reconvergence skip path
            # (an unrolled body over-fetches, the exit BREAK sits before the waits).
            # Trip-count-correlated, which a path-insensitive walk cannot prove; 645/645
            # carry a load producer, so the class only documents.
            return "skippath-vl-load"
    elif h.rule == "S4":
        if "lane-disjoint" in h.note:
            return "lane-disjoint-sttm"  # 72 documented sites
        if "floor-met" in h.note:
            pr = metas[h.j][3] if h.j >= 0 else ""
            if GRP.get(pr) == "fp64" and fp64_war_arch(arch):
                return None              # queue-delayed pipe: unclassified
            return "war-floor"           # >=4cy same / >=6cy cross pipe
    elif h.rule == "S5":
        return "s5-ptxas-elision"        # 4-26% elisions, fail closed
    elif h.rule == "S6" and metas[h.i][3] == "FENCE":
        return "fence-16"                # 16/321,761 documented
    # an S1 / S4 edge only the refined metas carry
    return ("refined-meta-only" if h.rule in ("S1", "S4") and _refine_only_dep(h, metas, texts)
            else None)


def _push_read(lst, ev_r, same_index):
    """Queue a row's read-barrier event.  On a shared index the read goes before the
    write: operands are collected before the result lands."""
    if same_index:
        lst.insert(len(lst) - 1, ev_r)
    else:
        lst.append(ev_r)


def _completes_after(f, e, canon):
    """True when ``f`` (newer than ``e`` on the same index) cannot release its slot while
    ``e`` is pending: only orders with evidence.  A guarded
    ``f`` arms whether or not it runs; a never-running row counts for nothing."""
    if guard_never_runs(f.guard):
        return False
    if e.kind == "W":
        if f.kind != "W":
            return False
        wq = _wq(e.grp)
        if _wq(f.grp) == wq and (
                wq in COUNTED_INORDER_WQ or canon in COUNTED_INORDER_WQ_ARCHES.get(wq, ())
                or (e.root == f.root and canon in COUNTED_PTXAS_WROOTS.get(e.root, ()))):
            return True
        return (canon in COUNTED_INORDER_W_ARCHES
                and e.root in COUNTED_INORDER_WROOTS
                and f.root in COUNTED_INORDER_WROOTS)
    if e.root in COUNTED_INORDER_RTOKEN:
        # a predicated FLUSH may never have armed: it neither proves nor is proven
        return (f.kind == "R" and f.root == e.root
                and not f.guard and not e.guard)
    return False


def counted_drain(evs, cnt, canon="", runs_between=None):
    """Which events of ``evs`` (oldest first) a ``DEPBAR.LE SBn, cnt`` retires:
    ``e`` is done once ``cnt`` events can only complete after it.  ``runs_between(e, f)``:
    every path from ``e`` to the DEPBAR runs ``f``; the cfg engine passes None."""
    if cnt <= 0:
        return [True] * len(evs)
    out = []
    for k, e in enumerate(evs):
        n = 0
        for j in range(k + 1, len(evs)):
            if not _completes_after(evs[j], e, canon):
                continue
            if runs_between is None or runs_between(e, evs[j]):
                n += 1
                if n >= cnt:
                    break
        out.append(n >= cnt)
    return out


def counted_drain_rows(texts, roots, setters, cnt, arch):
    """``counted_drain`` for a planner: which ``setters`` ([(row, "W" | "R")], oldest
    first) a ``DEPBAR.LE SBn, cnt`` retires.  The caller vouches every setter runs on
    every path; a subset only drops newer events that could have counted, so it is
    sound."""
    canon = ARCH_ALIAS.get(arch, arch)
    rows = [r for r, _k in setters]
    grps = _strict_grps([texts[r] for r in rows], [roots[r] for r in rows],
                        canon)
    fg = _fp64_grp(canon)
    evs = [Ev(k, -1, r, 0, roots[r], fg if g == "fp64" else g, (),
              guard_of(texts[r]))
           for (r, k), g in zip(setters, grps)]
    return counted_drain(evs, cnt, canon)


def f64_convert_war(root, text):
    return root in F64_CONVERT_WAR and convert_holds_source(
        opcode_tok(text).split("."))


def syncs_phase_read(root, text, wrtdb=7):
    'True for a SYNCS.PHASECHK, or a SYNCS.CCTL (mbarrier invalidate) that sets a\n    completion token (``wrtdb``).'
    if root not in SYNCS_ROOTS:
        return False
    tok = syncs_tok(text)
    return tok.startswith("SYNCS.PHASECHK") or (tok.startswith("SYNCS.CCTL") and wrtdb != 7)


def src_hold(fp64_war, root, text):
    """A reader that holds its sources uncollected on a throttled-fp64 arch (DMMA, a
    64-bit convert): no elision applies.  The generator's fp64_hold."""
    return fp64_war and (root == "DMMA" or f64_convert_war(root, text))


def syncs_held_read(root, text, wrtdb=7):
    """The SYNCS phase-read hold (``syncs_phase_read``) on a row that sets a completion token: its wait
    can end the hold.  A PHASECHK with no token (TRT-LLM's ``TRYWAIT PT``) has no wait to
    end it, and ptxas rewrites its registers about 100 cycles after issue, as the
    tokenless invalidate holds nothing."""
    return wrtdb != 7 and syncs_phase_read(root, text, wrtdb)


def held_reader(fp64_war, root, text, wrtdb=7):
    """A reader with no measured read time: an fp64 source hold (``src_hold``), a SYNCS
    phase read whose completion token ends it (``syncs_held_read``), or the overflow summary
    (UNSB_CAP) that folded one of those (UNSB_OVERFLOW_HELD_ROOT).  No distance is safe,
    so no elision applies and its S4 record at or past the floor reads "held", never
    "floor-met" (war_floor)."""
    return (root == UNSB_OVERFLOW_HELD_ROOT or src_hold(fp64_war, root, text)
            or syncs_held_read(root, text, wrtdb))


def _owsb_hold(fp64_war, grp, root, text):
    if not fp64_war:
        return False
    return grp == "dmma" or f64_convert_war(root, text)


def _xu_reader(fp64_war, grp, root, text):
    return grp == "xu" and not src_hold(fp64_war, root, text)


def _xu_rcovered(fp64_war, grp, root, text, canon):
    """An R event the XU completion cover may retire.  An overflow summary names only
    its newest folded row, so it retires only where every narrow-XU form is admitted."""
    if root in UNSB_OVERFLOW_ROOTS:
        ent = XU_RCOVER.get(canon)
        if ent is None or ent[0] is not None:
            return False
    return (_xu_reader(fp64_war, grp, root, text)
            and xu_rcover_reader(canon, text))


def _war_elided(table, reader_root, overwriter_root, sp, reader_hold=False):
    "Class-and-distance read-barrier elision (silicon_rules ``war_elision``): may\n    ``overwriter_root`` overwrite ``reader_root``'s source ``sp`` cycles later with no\n    read barrier or wait."
    if not table or reader_hold:
        return False
    d = table.get((reader_root, overwriter_root))
    return d is not None and sp >= d








COVER_W_OK = frozenset(("xu_wq", "smemq", "tmemq", "tensorq",
                        "s2ur_wq",
                        # fp64: FP64_INORDER_ARCHES only (_fp64_grp)
                        "fp64_wq",
                        # REDUX elides its first write barrier under the second on
                        # all 7 arches; hmma_wq is Turing-only
                        "redux_wq", "hmma_wq"))


# WAW same-pipe exemption: every bb0/dj0 WAW sample was LDS-over-LDS or DFMA-over-DFMA
WAW_SAMEPIPE_OK = COVER_W_OK | frozenset(("fp64_wq", "fp64x_wq"))


def _cover_w_ok(wq):
    """W-queue in-order cover acceptance, with strict mode's wide-XU and tensor queues."""
    return wq in COVER_W_OK or wq.startswith((_STRICT_XU_PREFIX, _STRICT_TQ_SELF))


def _waw_samepipe_ok(wq):
    """WAW same-pipe exemption: WAW_SAMEPIPE_OK plus the wide-XU and accepted tensor
    queues; a refused tensor queue is not provably in order."""
    return wq in WAW_SAMEPIPE_OK or wq.startswith((_STRICT_XU_PREFIX, _STRICT_TQ_SELF))


#: An unscoreboarded read survives a guard- or lane-disjoint overwrite (the write
#: half dies there).  Off, only a SYNCS read survives one (tests/test_unsb_disjoint_keep.py runs both).
UNSB_READ_DISJOINT_KEEP = True
WAR_FLOOR_SAME, WAR_FLOOR_CROSS = 4, 6  # documented S4 floors (cycles)


# the S4 same-pipe test is raise-only against label moves.  Sibling arches inherit
# sm_103a's labels without silicon, and a pipe move must never turn a sub-floor overwrite
# floor-met.
def _war_label_evidence(arch):
    """The roots whose live label is measured on ``arch`` itself; empty otherwise."""
    import analyze_deps
    if analyze_deps._resource_state()._PIPES_ARCH != ARCH_ALIAS.get(arch, arch):
        return frozenset()
    return analyze_deps._resource_state()._PIPES_MEASURED


def _war_held_label(root, arch):
    """``root``'s label as the class floors hold it: a measured live label, else
    silicon_rules' frozen pipe_of map, else the live label."""
    if root in _war_label_evidence(arch):
        return pipe_of(root)
    return silicon_rules.pipe_of(arch, root) or pipe_of(root)


def _war_prior_label(root, arch):
    import war_prior_labels
    return war_prior_labels.prior_label(ARCH_ALIAS.get(arch, arch), root) or pipe_of(root)


def war_labels(root, arch=""):
    """The labels war_floor compares for ``root``: its live label, and with ``arch`` its held
    and prior labels too. The cfg walk's packer takes them once per root (cfgwalk_native)."""
    if not arch:
        return (pipe_of(root),)
    return (pipe_of(root), _war_held_label(root, arch), _war_prior_label(root, arch))


def war_floor_of(labels, other_labels):
    """war_floor from two roots' war_labels of one arch: the max over the labels, each
    WAR_FLOOR_SAME where the two agree, else WAR_FLOOR_CROSS."""
    return max(WAR_FLOOR_SAME if a == b else WAR_FLOOR_CROSS
               for a, b in zip(labels, other_labels))


def war_floor(root, other, arch=""):
    """The S4 WAR floor between overwriter ``root`` and reader ``other``: the max over the
    live, held and prior labels.  reference_waits.restore, the sassedit gate and
    KernelScope read its floor-met / sub-floor note.

    A reader with no measured read time (``held_reader``) has no safe distance, so its
    record at or past the floor reads "held", never "floor-met" (on GB202 a
    barrier-free DMMA read its A/B stale at 6-48 cycles and a 64-bit convert its source at 3-8, and
    nothing measures when a PHASECHK or a token-setting invalidate reads).  A consumer
    excuses "held" only where the input's own window is unchanged."""
    return war_floor_of(war_labels(root, arch), war_labels(other, arch))

















CFG_EDGE_CLASSES = ("ft", "brft", "br", "bsync", "sync", "call", "jt")
CFG_RET_CAP = 10  # below sm_120a's measured ret_rel (39)
CfgEdgeBounds = namedtuple("CfgEdgeBounds", "bra_taken bsync call ret")
_NO_EDGE_BOUNDS = CfgEdgeBounds(0, 0, 0, 0)
_EDGE_BOUNDS = {}  # (fleet arch, law digest) -> CfgEdgeBounds


def cfg_edge_bounds(arch):
    """The arch's CfgEdgeBounds (cycles past the branch row's issue) from the timing law's
    ``control`` section: bra_taken, bsync, call_rel + ret_rel and ret_rel; 0 for a value
    the law lacks, an arch outside the fleet or no readable law.  The memo's digest and
    the section come from ONE law read, so a reload cannot file one law's bounds under
    another's digest."""
    canon = canonical_arch(arch, alias=True)
    if canon not in _FLEET_ARCHES:
        return _NO_EDGE_BOUNDS
    try:
        L = stall_laws._timing_resolve().law()
        key = (canon, L["_sha"])
        ctl = ((L.get("archs") or {}).get(canon) or {}).get("control") or {}
        if not isinstance(ctl, dict):
            return _NO_EDGE_BOUNDS
    except Exception:  # noqa: BLE001 -- no law: credit nothing
        return _NO_EDGE_BOUNDS
    hit = _EDGE_BOUNDS.get(key)
    if hit is None:
        def num(name):
            v = ctl.get(name)
            v = v.get("value") if isinstance(v, dict) else None
            return int(v) if isinstance(v, (int, float)) \
                and not isinstance(v, bool) and v > 0 else 0
        call = num("call_rel") + num("ret_rel") if num("call_rel") and num("ret_rel") else 0
        hit = _EDGE_BOUNDS[key] = CfgEdgeBounds(num("bra_taken"), num("bsync"), call,
                                                num("ret_rel"))
    return hit


def cfg_edge_charge(cls, root, stall, skips, bounds):
    """The age an edge of class ``cls`` adds past its branch row's stall ``stall`` (root
    ``root``) under ``bounds`` (cfg_edge_bounds).  ``skips``: the row may not run, so
    only a taken edge ('br') keeps a charge.  An unknown class raises KeyError."""
    if cls not in CFG_EDGE_CLASSES:
        raise KeyError(cls)
    if cls == "br":
        if root == "RET":
            v = bounds.ret - stall if bounds.ret > stall else 0
            return v if v < CFG_RET_CAP else CFG_RET_CAP
        v = bounds.bra_taken
    elif skips:
        return 0
    elif cls == "bsync":
        v = bounds.bsync
    elif cls == "call":
        v = bounds.call
    else:
        return 0
    return v - stall if v > stall else 0


# Event-age saturation: every blocking threshold (S7's 2, the elision distances, the S4
# floors 4/6) sits below it, so a capped age never passes a check its true age fails.
# Saturated ages make states equal and the freeze keeps the latest rep, so the cap can
# add records, never drop one.
CFG_AGE_CAP = 16
CFG_FOLLOW_JUMP_TABLES = True
CFG_CALL_DEPTH = 8  # return-stack depth; deeper recursion refuses (X3 'call-depth')
_CFG_RET_LOST = -1  # return-stack marker for frames dropped at CFG_CALL_DEPTH
# per-kernel visit floor; the cap scales with block count so widening can converge
CFG_MAX_VISITS = 20000
# exact entry states per block before the walk widens to one joined, tainted state: a
# cutlass GEMM had 13k+ distinct leftover-event subsets per block
CFG_JOIN_AFTER = 64


def gdj(a, b):
    return bool(a) and bool(b) and (a == "@!" + b[1:] or b == "@!" + a[1:])


def uniform_dests(regs):
    """The uniform registers among ``regs``: what a write must not leave pending at an
    EXIT."""
    return tuple(x for x in regs if uniform_reg(x) and x not in ("URZ",
                                                                 "UPT"))


def _exit_uniform(counters, unsb, i, emit, covered, age,
                  blocks=lambda ev: True):
    """The EXIT check on row ``i``, after its own waits (S8): every write in flight to a
    uniform register refuses.  Predicate-blind (fail closed): a wait on an idle index is
    free, so the generator waits regardless of guards."""
    for ev, nosb in [(e, False) for lst in counters for e in lst] + [(u, True) for u in unsb]:
        ur = uniform_dests(ev.regs) if ev.kind == "W" else ()
        if not ur or (not nosb and covered(ev)):
            continue
        note = "cls=%s,%s write in flight at EXIT" % (rcls(ur[0]), ev.root)
        if nosb:
            emit("S1", "exit-uniform-nosb", i, ev.pos, ur[0], -1, age(ev), blocks(ev), "nosb," + note
                 + (",unsb-overflow" if ev.root in UNSB_OVERFLOW_ROOTS else ""))
        else:
            emit("S1", "exit-uniform", i, ev.pos, ur[0], ev.b, age(ev), blocks(ev), note)


def gdj_on(a, b, regs):
    """gdj for a hit on ``regs``.  A per-lane guard pair (@P0 / @!P0) makes rows disjoint
    only for per-lane registers: when lanes disagree both rows run, and a uniform register
    is one copy for the warp."""
    if not gdj(a, b):
        return False
    if any(uniform_reg(x) for x in regs):
        return a.lstrip("@!").startswith("UP")
    return True


def hit_reg(a, b, regs):
    if gdj(a, b) and not gdj_on(a, b, regs):
        return next(x for x in regs if uniform_reg(x))
    return regs[0]


def guard_rewritten(guard, pw):
    """True when the predicate writes ``pw`` may change ``guard``."""
    return bool(guard) and guard.lstrip("@!") in pw


def dj_guard(e):
    """The guard event ``e`` may use in a disjointness test: none once its predicate may
    have been rewritten.  The cover rules keep ``e.guard``: whether the setter ran
    is fixed at issue."""
    return "" if e.prw else e.guard


def keeps_live(e, g2, hits, note):
    """True when a toucher at guard ``g2`` leaves event ``e`` pending (guard- or
    lane-disjoint).  A rewritten predicate voids the proof but the toucher may still not
    have run on every lane, so the event stays live: consuming it would hide a later
    hazard from the gates that subtract the input's own records."""
    return gdj_on(e.guard, g2, hits) or "lane-disjoint" in note


def mark_rewritten(lists, pw):
    if pw:
        for lst in lists:
            for e in lst:
                if not e.prw and guard_rewritten(e.guard, pw):
                    e.prw = True


def lane_disjoint(t1, t2):
    m1, m2 = LANE_RE.search(t1), LANE_RE.search(t2)
    if not m1 or not m2:
        return False
    a1, b1 = int(m1.group(1)), int(m1.group(2))
    a2, b2 = int(m2.group(1)), int(m2.group(2))
    return b1 < a2 or b2 < a1


def _sts_hold(holds, ev):
    """File a pending STS read event under what a CTA sync can still change: ``holds`` is
    [neither synced nor used, used, synced].  Both flags only rise, so a synced, used
    event is done."""
    if ev.kind == "R" and ev.root == "STS" and not (ev.fu and ev.sync):
        holds[1 if ev.fu else 2 if ev.sync else 0].append(ev)


def _shared_store_sync(text, root, holds, unscoreboarded, same_block=None, canon="",
                       stall=0):
    """Complete or mark STS source holds at an unguarded CTA sync without draining SB
    counters.

    An unguarded plain BAR.SYNC completes the holds only where silicon showed that it
    waits for the earlier shared stores to read their sources, and only when every later
    row issues at least the measured gap behind it (``bar_sync_completes_sts``: sm_80 and
    sm_89 at a stall of 6 or more).  On an H100 a source overwritten 6 cycles after the
    barrier reached the store in almost every run, so everywhere else, and below
    the gap, a plain BAR.SYNC is treated like BAR.SYNC.DEFER_BLOCKING (what
    ``__syncthreads`` compiles to on sm_90a and later): it completes nothing and marks
    the holds synced.  ``canon`` is the arch as ``arch_rule_sets`` spells it and
    ``stall`` the BAR row's stall count.  A later LDS's issue proves nothing
    about the store, which can still read its sources after it (transpose_banks on
    H100).  A synced hold leaves at a wait that covers it, such as the wait on the
    LDS's result (the in-order queue cover, COVER_R_OK), or at a later plain BAR.SYNC
    that completes holds.  An
    unguarded LDS's own write is that same completion, so the registers it writes leave a
    synced hold (_touch, _touch_unsb), and a later write of them lands after the LDS's
    (S1 on its result).  That needs the LDS's write barrier: the linear scan ages out an
    unscoreboarded write and clears it at a branch, which would lose the protection, so
    an LDS without one may write the registers but leaves the hold whole.  A guarded LDS
    gets no exemption: a lane that skips it writes nothing.  The
    exemption stays with synced holds, where origin/main already trusted the next LDS;
    without a sync the overwrite stays a WAR unless the class elision clears it.  Memory
    completion is no watdb/DEPBAR drain: S7/S9 and counted DEPBAR accounting do not
    change.  A row reads only the ``holds`` lists it can change (_sts_hold), so a long
    pending list costs nothing here; an event outside ``same_block`` stays outside, so
    it leaves."""
    if root != "BAR" or guard_of(text):
        return
    op = opcode_tok(text)
    if op != "BAR.SYNC" and op != "BAR.SYNC.DEFER_BLOCKING":
        return
    immediate = op == "BAR.SYNC" and bar_sync_completes_sts(canon, stall)
    take = (0, 2) if immediate else (0, 1)
    evs = [ev for k in take for ev in holds[k] if same_block is None or same_block(ev.pos)]
    for k in take:
        holds[k] = []
    for ev in evs:
        if immediate:
            ev.fu = True
        else:
            ev.sync = True
        _sts_hold(holds, ev)
    for events in unscoreboarded:
        events[:] = [ev for ev in events if not ev.fu]


def _waits(pend, ever, i, wat, age, cross, retire, emit):
    """S8: row i's wait bits retire every event pending on their index, before the row's
    own sets: X2 on an idle index, S7 under 2 cycles after its latest set.  The index is
    drained before retiring (retire's unsb sibling check reads the drained state)."""
    for b in range(6):
        if not (wat >> b) & 1:
            continue
        evs, pend[b] = pend[b], []
        if not evs:
            emit("X2", "wait-idle" if (ever >> b) & 1 else "wait-never-set", i, -1, "", b, 0,
                 False, "")
            continue
        last = evs[-1]
        if age(last) < 2 and last.root != "USETMAXREG":
            emit("S7", "fast-wait", i, last.pos, "", b, age(last), not cross(last), last.root)
        for e in evs:
            retire(e)


def _depbar(pend, t, canon, retire, between=None):
    """An executed DEPBAR row: ``DEPBAR.LE SBn, k`` retires the events it provably drained
    (counter := min(counter, k), counted_drain; ``between()`` is its path test), a
    bare ``DEPBAR {..}`` drains the lists it names.  A counted drain over a joined
    (tainted) list could retire events a real path keeps, and a register count may be
    any count: both retire nothing (fail closed), as does a spelling the parser does not
    know."""
    f = depbar_form(t)
    if f is None or not f.known or f.guarded:
        return
    if f.sb is None:  # bare DEPBAR {5,4,...}: full drain
        for sb in sorted(f.listed):
            evs, pend[sb] = pend[sb], []
            for ev in evs:
                retire(ev)
    elif f.count is not None:
        sb, cnt = f.sb, f.count
        evs = pend[sb]
        if any(ev.taint for ev in evs):
            return
        done = counted_drain(evs, cnt, canon,
                             between() if between is not None and cnt > 0 and evs else None)
        pend[sb] = [ev for ev, d in zip(evs, done) if not d]
        for ev, d in zip(evs, done):
            if d:
                retire(ev, full=cnt == 0, le=True)


# The event machine both engines share: a row touching a pending event.  Each engine
# marks e.cov / e.sibw / e.xcu when it retires a covering event, and passes the event's
# age in cycles and whether a block boundary lies between (the linear INFO downgrade).

def _touch(sc, e, i, root, g2, rd, wr, age, cross, emit):
    """Row i reads or writes a register of the pending scoreboarded event ``e``: an S1
    RAW / WAW or an S4 WAR record unless a waited cover, an in-order pipe or an elision
    proves the order."""
    texts, gq = sc.texts, _wq(sc.grps[i])
    if e.kind == "W":
        if rd.isdisjoint(e.regs) and wr.isdisjoint(e.regs):
            return
        hit = "waw" if rd.isdisjoint(e.regs) else "raw"
        e.fu = True
        wq = _wq(e.grp)
        if _cover_w_ok(wq) and e.cov:
            return  # a later same-pipe op already waited
        if hit == "waw" and gq == wq and _waw_samepipe_ok(wq) \
                and root not in _fixed_lat_roots(sc.arch):
            # a fixed-latency member can land first, so it is no in-order overwrite
            if g2:
                e.fu = False  # a guarded overwrite leaves the old value in some lanes
            else:
                left = tuple(x for x in e.regs if x not in wr)  # only the regs it writes
                if left:
                    e.regs, e.fu = left, False
            return
        hits = [x for x in e.regs if x in (rd if hit == "raw" else wr)]
        reg = hit_reg(dj_guard(e), g2, hits)
        rule, note = "S1", "cls=" + rcls(reg)
        if hit == "waw" and lane_disjoint(texts[e.pos], texts[i]) \
                and not any(map(uniform_reg, hits)):
            note += ",lane-disjoint"
    else:  # an overwrite of a held source (S4)
        if e.sync and root == "LDS" and not g2:
            # the write lands with the LDS's result, so after the store's read (the
            # in-order queue); with a write barrier a later write lands after it too (S1
            # on the scoreboarded write, which no scan ages out), so its registers leave
            if sc.wrtdb[i] != 7:
                left = tuple(x for x in e.regs if x not in wr)
                if left:
                    e.regs = left
                else:
                    e.fu = True
            return
        if wr.isdisjoint(e.regs) or (gq == _wq(e.grp) and gq in WAR_SAMEPIPE_OK):
            return  # untouched, or an in-order pipe: the writeback cannot beat the read
        held = held_reader(sc.fp64_war, e.root, texts[e.pos], sc.wrtdb[e.pos])
        if _war_elided(sc.welide, e.root, root, age, held):
            return  # class/distance elision; the event stays live
        e.fu = True
        if e.sibw or (_rq(e.grp) in sc.cover_r_ok and e.cov):
            return  # its own wrtdb or a later same-queue op was waited
        if sc.xu_rw and e.cov and _xu_rcovered(sc.fp64_war, e.grp, e.root, texts[e.pos], sc.canon):
            return  # a later narrow-XU completion was waited
        hits = sorted(wr.intersection(e.regs))
        reg = hit_reg(dj_guard(e), g2, hits)
        floor = war_floor(root, e.root, sc.arch)
        rule, hit = "S4", "war"
        note = "sub-floor" if age < floor else "held" if held else "floor-met"
        if e.xcu and _xu_reader(sc.fp64_war, e.grp, e.root, texts[e.pos]):
            note += ",xucov-unproven"
        if lane_disjoint(texts[e.pos], texts[i]) and not any(map(uniform_reg, hits)):
            note += ",lane-disjoint"
        if sc.war_floors and age >= floor and e.grp not in sc.floors_na:
            return  # the whitelist, never for queue-delayed groups
    blk = not cross and not gdj_on(dj_guard(e), g2, hits) and "lane-disjoint" not in note
    if keeps_live(e, g2, hits, note):
        e.fu = False
    emit(rule, hit, i, e.pos, reg, e.b, age, blk, note)


def _touch_unsb(sc, u, i, root, g2, rd, wr, age, cross, emit):
    """``_touch`` for an unscoreboarded event: True when ``u`` stays pending.  A toucher
    ends it whether it flags or not, unless an order or a disjoint guard keeps it."""
    texts, gq, uq = sc.texts, _wq(sc.grps[i]), _wq(u.grp)
    fixed = root in _fixed_lat_roots(sc.arch)
    held = False
    if u.kind == "W":
        if rd.isdisjoint(u.regs) and wr.isdisjoint(u.regs):
            return True
        hit = "waw" if rd.isdisjoint(u.regs) else "raw"
        if hit == "waw" and gq == uq and _waw_samepipe_ok(uq) and not fixed:
            if guard_may_skip(g2):
                return True  # a guarded overwrite may not run
            left = tuple(x for x in u.regs if x not in wr)  # only the regs it writes
            if left:
                u.regs = left
            return bool(left)
    else:
        if u.sync and root == "LDS" and not g2:
            if sc.wrtdb[i] != 7:
                u.regs = tuple(x for x in u.regs if x not in wr)  # as _touch: they leave
            return bool(u.regs)
        if wr.isdisjoint(u.regs) or (gq == uq and uq in WAR_SAMEPIPE_OK):
            return True  # untouched, or an in-order pipe overwrite
        if (u.grp == "dmma" or u.root in OWSB_XU_ROOTS) and root in OWSB_GMEM_W \
                and sc.wrtdb[i] != 7 and not _owsb_hold(sc.fp64_war, u.grp, u.root, texts[u.pos]):
            return True  # owsb: a wrtdb-carrying load's writeback trails issue by memory latency
        held = held_reader(sc.fp64_war, u.root, texts[u.pos], sc.wrtdb[u.pos])
        if _war_elided(sc.welide, u.root, root, age, held):
            return True  # class/distance elision
        if u.sib is not None and u.sib.waited:
            return False  # the linear scan's read of a waited write row (the walk drops it there)
        hit = "war"
    hits = [x for x in u.regs if x in (rd if hit == "raw" else wr)]
    reg = hit_reg(dj_guard(u), g2, hits)
    note = "nosb,cls=" + rcls(reg)
    if hit != "raw" and u.root not in UNSB_OVERFLOW_ROOTS \
            and lane_disjoint(texts[u.pos], texts[i]) and not any(map(uniform_reg, hits)):
        note += ",lane-disjoint"
    if u.root in UNSB_OVERFLOW_ROOTS:
        note += ",unsb-overflow"
    dj = gdj_on(dj_guard(u), g2, hits)
    blk = not cross and not dj and "lane-disjoint" not in note
    if hit == "war":
        floor = war_floor(root, u.root, sc.arch)
        note += ",sub-floor" if age < floor else ",held" if held else ",floor-met"
        if u.xcu and _xu_reader(sc.fp64_war, u.grp, u.root, texts[u.pos]):
            note += ",xucov-unproven"
        if not (sc.war_floors and age >= floor and u.grp not in sc.floors_na):
            emit("S4", "war-nosb", i, u.pos, reg, -1, age, blk, note)
    else:
        emit("S1", hit + "-nosb", i, u.pos, reg, -1, age, blk, note)
    if u.kind == "W" and sc.uexit and uniform_dests(u.regs) and (dj or "lane-disjoint" in note):
        return True  # a disjoint toucher may not have run
    if hit == "waw" and guard_may_skip(g2) and fixed and gq == uq and _waw_samepipe_ok(uq):
        return True  # the guarded fixed-latency overwrite may not run
    if u.kind == "R" and keeps_live(u, g2, hits, note) \
            and (UNSB_READ_DISJOINT_KEEP or u.root in SYNCS_ROOTS):
        return True  # a disjoint overwriter leaves the read pending
    if u.root in UNSB_OVERFLOW_ROOTS:
        left = tuple(x for x in u.regs if x not in ((rd | wr) if u.kind == "W" else wr))
        if left:
            u.regs = left
        return bool(left)
    return False


class _Touchable:
    """The pending scoreboarded events a row touches, in pend-list order: what a scan of
    every pending list meets.  Up to SCAN pending events a row scans them (indexing a few
    costs more); past it they are indexed by register, write and read events apart (only
    a write touches a read), so a row reads only the events it touches.  An entry goes
    stale once its event is used (a used event is never touched again, so it stays used)
    or loses that register (a partial write only narrows); ``hits`` prunes the stale entries it meets,
    and an engine drops an event it retires.  ``pend``: the engine's lists (the walk's
    unscoreboarded index 6 is not read); ``order``: an event's place in them."""
    __slots__ = ("pend", "order", "w", "r")
    SCAN = 32

    def __init__(self, pend, order):
        self.pend, self.order, self.w, self.r = pend, order, None, None

    def add(self, ev):
        if self.w is not None and not ev.fu:
            ix = self.w if ev.kind == "W" else self.r
            for x in ev.regs:
                ix[x][ev] = None

    def drop(self, ev):
        if self.w is not None and not ev.fu:
            ix = self.w if ev.kind == "W" else self.r
            for x in ev.regs:
                evs = ix.get(x)
                if evs:
                    evs.pop(ev, None)

    def hits(self, rdwr, wr):
        """The unused events a row with registers ``rdwr`` (written: ``wr``) touches."""
        lists = self.pend[:6]
        if self.w is None:
            if sum(map(len, lists)) <= self.SCAN:
                return [ev for lst in lists for ev in lst if not ev.fu and ev.regs
                        and not (rdwr if ev.kind == "W" else wr).isdisjoint(ev.regs)]
            self.w, self.r = collections.defaultdict(dict), collections.defaultdict(dict)
            for lst in lists:
                for ev in lst:
                    self.add(ev)
        got = {}
        for ix, regs in ((self.w, rdwr), (self.r, wr)):
            for x in regs:
                evs = ix.get(x)
                if evs:
                    for ev in [ev for ev in evs if ev.fu or x not in ev.regs]:
                        del evs[ev]
                    got.update(evs)
        return sorted(got, key=self.order)








_CFG_EMPTY = (0, ((),) * 7, ())  # (ever_mask, per-index event reps, order)


class _PEv:
    """Mutable walk event; frozen between blocks by _cfg_freeze.

    sync: an STS hold a deferred CTA sync follows.  cov: in-order coverage, set at retire
    time exactly where the linear scan's comparison would cover.  taint: survived a
    widening join, so it never covers in order nor is drained by a counted DEPBAR.
    b == 6: unscoreboarded, dropped at its first toucher (an R event survives a
    disjoint one; a W event does not)."""
    __slots__ = ("kind", "b", "pos", "age", "root", "grp", "regs",
                 "guard", "fu", "cov", "sib", "sibw", "seq", "taint", "sync",
                 "prw", "xcu")

    def __init__(self, kind, b, pos, root, grp, regs, guard, seq):
        self.kind, self.b, self.pos, self.age = kind, b, pos, 0
        self.root, self.grp, self.regs, self.guard, self.seq = root, grp, regs, guard, seq
        self.sib = None
        # prw: dj_guard; xcu: a narrow-XU R event behind a waited
        # completion XU_RCOVER does not admit
        self.fu = self.cov = self.sibw = self.taint = self.sync = self.prw = self.xcu = False


def _cfg_freeze(pend, ever, extra=0):
    """Canonical hashable state: (ever_mask, per-index rep tuples, seq order).  Duplicate
    sib-free reps keep only the latest, which retire-time coverage reaches least often:
    the fail-closed direction."""
    cap = CFG_AGE_CAP
    kept, reps = [], []
    hassib = False
    for lst in pend:
        if not lst:
            kept.append(lst)
            reps.append(lst)
            continue
        rs = [(e.kind, e.pos,
               e.age + extra if e.age + extra < cap else cap,
               e.root, e.grp, e.regs, e.guard, e.fu, e.cov, e.sibw, e.taint,
               e.sync, e.prw, e.xcu, None) for e in lst]
        n = len(rs)
        sibs = [e.sib for e in lst]
        nfree = sibs.count(None)
        if nfree != n:
            hassib = True
        if len(set(rs)) != n:
            last = {}
            for ix in range(n):
                if sibs[ix] is None:
                    last[rs[ix]] = ix
            if len(last) != nfree:
                sel = [ix for ix in range(n)
                       if sibs[ix] is not None or last[rs[ix]] == ix]
                lst = [lst[ix] for ix in sel]
                rs = [rs[ix] for ix in sel]
        kept.append(lst)
        reps.append(rs)
    seqs = []
    for b, kl in enumerate(kept):
        if kl:
            seqs += [(e.seq, (b, ix)) for ix, e in enumerate(kl)]
    if hassib:
        coord = {id(kept[c[0]][c[1]]): c for _s, c in seqs}
        lists = tuple(
            tuple(r if e.sib is None else r[:14] + (coord[id(e.sib)],)
                  for e, r in zip(kl, rs))
            for kl, rs in zip(kept, reps))
    else:
        lists = tuple(map(tuple, reps))
    seqs.sort()
    return (ever, lists, tuple([c for _s, c in seqs]))


def _cfg_thaw(state):
    ever, lists, order = state
    pend = []
    sibs = []
    new = _PEv.__new__
    for b, reps in enumerate(lists):
        out = []
        for rep in reps:
            e = new(_PEv)
            (e.kind, e.pos, e.age, e.root, e.grp, e.regs, e.guard, e.fu,
             e.cov, e.sibw, e.taint, e.sync, e.prw, e.xcu, sc) = rep
            e.b = b
            e.sib = None
            e.seq = 0
            if sc is not None:
                sibs.append((e, sc))
            out.append(e)
        pend.append(out)
    for e, sc in sibs:
        e.sib = pend[sc[0]][sc[1]]
    rank = 0
    for b, ix in order:
        pend[b][ix].seq = rank
        rank += 1
    return pend, ever, rank


def _cfg_intern(state, tab):
    """``state`` with each part replaced by its canonical copy in ``tab`` (memory only)."""
    hit = tab.get(state)
    if hit is not None:
        return hit

    def one(x):
        return tab.setdefault(x, x)
    ever, lists, order = state
    lists = one(tuple(one(tuple(one(rep) for rep in lst)) for lst in lists))
    return one((ever, lists, one(order)))


def _join_order(k):
    return (k[1], k[0])


class _CfgJoinAcc:
    """The widening join of every frozen state added, each component in the fail-closed
    direction: events union, ages min, fu/cov/sibw/sync AND, prw OR, and every
    surviving event is tainted, since the union fabricates co-existence.  Adding s1, s2,
    ... one by one equals joining them pairwise in that order; ``add`` says whether the
    join changed."""
    __slots__ = ("ever", "maps", "seen", "order", "repc", "built", "dirty",
                 "out")

    def __init__(self):
        self.ever = 0
        self.maps = [{} for _ in range(7)]
        self.seen = [set() for _ in range(7)]
        self.order = [[] for _ in range(7)]
        self.repc = [{} for _ in range(7)]
        self.built = [((), []) for _ in range(7)]  # per index: reps, coords
        self.dirty = [False] * 7
        self.out = None

    def add(self, st):
        changed = False
        ever = self.ever | st[0]
        if ever != self.ever:
            self.ever = ever
            changed = True
        for b, reps in enumerate(st[1]):
            if not reps:
                continue
            m = self.maps[b]
            seen = self.seen[b]
            repc = self.repc[b]
            ch = False
            for rep in reps:
                if rep in seen:
                    continue
                seen.add(rep)
                key = (rep[0], rep[1], rep[3], rep[4], rep[5], rep[6])
                old = m.get(key)
                if old is None:
                    m[key] = [rep[2], rep[7], rep[8], rep[9], rep[11],
                              rep[12], rep[13]]
                    order = self.order[b]
                    order.insert(bisect.bisect_right(
                        order, (rep[1], rep[0]), key=_join_order), key)
                    ch = True
                    continue
                # ages min, fu/cov/sibw/sync AND, prw OR (rewritten on a side),
                # xcu AND (a note, both sides)
                new = [min(old[0], rep[2]), old[1] and rep[7], old[2] and rep[8],
                       old[3] and rep[9], old[4] and rep[11], old[5] or rep[12],
                       old[6] and rep[13]]
                if new != old:
                    old[:] = new
                    repc.pop(key, None)
                    ch = True
            if ch:
                self.dirty[b] = True
                changed = True
        if changed:
            self.out = None
        return changed

    def state(self):
        if self.out is not None:
            return self.out
        lists = []
        coords = []
        for b in range(7):
            if self.dirty[b]:
                m = self.maps[b]
                repc = self.repc[b]
                lst = []
                for key in self.order[b]:
                    rep = repc.get(key)
                    if rep is None:
                        kind, pos, root, grp, regs, guard = key
                        age, fu, cov, sibw, sync, prw, xcu = m[key]
                        rep = repc[key] = (
                            kind, pos, age, root, grp, regs, guard,
                            bool(fu), bool(cov), bool(sibw), True,
                            bool(sync), bool(prw), bool(xcu), None)
                    lst.append(rep)
                self.built[b] = (tuple(lst), [
                    (key[1], b, key[0], (b, ix))
                    for ix, key in enumerate(self.order[b])])
                self.dirty[b] = False
            lst, cs = self.built[b]
            lists.append(lst)
            coords.extend(cs)
        coords.sort()
        self.out = (self.ever, tuple(lists), tuple([c[3] for c in coords]))
        return self.out


def _cfg_unsb_push(p6, u, qf, held=None):
    """Walk-side twin of _unsb_push with the same fail-closed union (walk ages count up,
    so the youngest keeps the S4 floors unmet longest) and the same held summary."""
    ql = [x for x in p6 if x.kind == u.kind and qf(x.grp) == qf(u.grp)]
    if len(ql) >= UNSB_CAP:
        old = next((x for x in ql if x.root not in UNSB_OVERFLOW_ROOTS), None)
        if old is None:
            # a widened join can queue only summaries (their keys differ): the first takes
            # in the second, held if either is
            summ, old = ql[0], ql[1]
            if old.root == UNSB_OVERFLOW_HELD_ROOT:
                summ.root = UNSB_OVERFLOW_HELD_ROOT
            p6.remove(old)
        else:
            want = (UNSB_OVERFLOW_HELD_ROOT if held is not None and old.kind == "R"
                    and held(old) else UNSB_OVERFLOW_ROOT)
            summ = next((x for x in ql if x.root == want), None)
            if summ is None:
                summ = _PEv(old.kind, 6, old.pos, want, old.grp, (), "", old.seq)
                summ.age = old.age
                summ.taint = True
                p6[p6.index(old)] = summ
            else:
                p6.remove(old)
        summ.regs = tuple(sorted(set(summ.regs) | set(old.regs)))
        summ.pos = max(summ.pos, old.pos)
        summ.age = min(summ.age, old.age)
        summ.seq = max(summ.seq, old.seq)
    p6.append(u)


def _cfg_seq(ev):
    """The seq ``ev`` sorts by in its pend list.  Each list is in seq order, except that a
    read queued just before its own write (_push_read) has the next seq: it takes the
    write's, so this never falls along a list (the retire windows and the touch order)."""
    s = ev.sib
    return s.seq if ev.kind == "R" and s is not None and s.b == ev.b else ev.seq


def _cfg_unmarked(pend, marked, key, seq):
    """The pending scoreboarded events a retire at ``seq`` under cover ``key`` still has to
    mark: those older than ``seq`` that no earlier retire of this block visit under ``key``
    reached.  Events only enter newest, so an older event pending now was pending, and
    marked, at that retire.  A short list is read whole, and a long one a few past each
    end: the caller tests seq, and a mark is idempotent.  ``marked``: key -> the _cfg_seq
    the next window starts at."""
    lo = marked.get(key, -1)
    marked[key] = max(lo, seq - 1)
    return [x for lst in pend[:6] if lst for x in (
        lst if len(lst) <= 16 else  # read whole: cheaper than bisecting
        lst[bisect.bisect_left(lst, lo, key=_cfg_seq):bisect.bisect_left(lst, seq, key=_cfg_seq)])]


def _cfg_retire(sc, pend, ev, full, bit, le, marked):
    """Retire walk event ``ev`` (a wait bit, a full or a counted DEPBAR) and mark the
    earlier pending events its in-order queue covers; barrier_scan's retire is the
    linear twin.  A tainted (joined) event covers nothing: co-existence is unknown.
    Each cover key reads only the window it has not marked (_cfg_unmarked)."""
    texts, strict, xcanon, fp64_war = sc.texts, sc.strict, sc.canon, sc.fp64_war
    counted = le and not full  # a counted drain proves this event alone
    if ev.kind == "W":
        if ev.sib is not None:  # own wrtdb waited => the sibling R's operands were read (S4)
            ev.sib.sibw = True
            ev.sib.sib = None
            ev.sib = None
        # the waited writeback kills the row's unsb R event, unless another pending W
        # shares the row (a loop duplicate a counted DEPBAR left in flight)
        if any(u.kind == "R" and u.pos == ev.pos for u in pend[6]) \
                and not any(x.kind == "W" and x.pos == ev.pos for lst in pend[:6] for x in lst):
            pend[6][:] = [u for u in pend[6]
                          if u.kind != "R" or u.pos != ev.pos or u.root in UNSB_OVERFLOW_ROOTS]
        wq = _wq(ev.grp)
        # a guarded setter covers as an unguarded one
        if counted and not ev.taint and not guard_never_runs(ev.guard):
            # _completes_after reads ev's group and root only
            for x in _cfg_unmarked(pend, marked, ("C", ev.grp, ev.root), ev.seq):
                if (x is not ev and x.kind == "W" and not x.taint
                        and x.root not in UNSB_OVERFLOW_ROOTS and x.seq < ev.seq
                        and _completes_after(ev, x, xcanon)):
                    x.cov = True
            pend[6][:] = [u for u in pend[6]
                          if u.kind != "W" or u.seq > ev.seq or u.taint
                          or u.root in UNSB_OVERFLOW_ROOTS or not _completes_after(ev, u, xcanon)]
        if _cover_w_ok(wq) and not ev.taint and not counted \
                and not (strict and guard_never_runs(ev.guard)):
            for x in _cfg_unmarked(pend, marked, ("W", wq), ev.seq):
                if x is not ev and x.kind == "W" and x.seq < ev.seq and _wq(x.grp) == wq:
                    x.cov = True
            pend[6][:] = [u for u in pend[6]
                          if u.kind != "W" or u.seq > ev.seq or _wq(u.grp) != wq]
        # XU completion cover: a waited narrow-XU completion proves every earlier
        # narrow-XU op read its sources.  Only a full wait (a counted drain need not have
        # waited for this event), on XU_RCOVER_BIT_ONLY arches only a wait bit.
        if strict and full and ev.grp == "xu" and not ev.taint \
                and (bit or not sc.xu_bit or (le and sc.dle)) \
                and not guard_never_runs(ev.guard):
            cov_ok = sc.xu_rw and xu_rcover_coverer(xcanon, texts[ev.pos])
            for x in _cfg_unmarked(pend, marked, ("X", cov_ok), ev.seq) + pend[6]:
                if x.kind == "R" and x.seq < ev.seq \
                        and _xu_reader(fp64_war, x.grp, x.root, texts[x.pos]):
                    if cov_ok and _xu_rcovered(fp64_war, x.grp, x.root, texts[x.pos], xcanon):
                        x.cov = True
                    else:
                        x.xcu = True   # the note only
            if cov_ok:
                pend[6][:] = [u for u in pend[6] if u.kind != "R" or u.seq > ev.seq or not
                              _xu_rcovered(fp64_war, u.grp, u.root, texts[u.pos], xcanon)]
    elif ev.sib is not None:  # retired R: drop W's back-link (only .waited was ever read)
        ev.sib.sib = None
        ev.sib = None
    rq, grcov = _rq(ev.grp), sc.grcov
    # B2: a guarded setter covers no other read, except GUARDED_RCOVER_FORMS on a wait bit
    g_only = strict and bool(ev.guard)
    if rq in sc.cover_r_ok and not ev.taint and not counted \
            and not (g_only and not (full and bit and ev.kind == "R"
                                     and not guard_never_runs(ev.guard)
                                     and opcode_tok(texts[ev.pos]) in grcov)):
        for x in _cfg_unmarked(pend, marked, ("R", rq, g_only), ev.seq):
            if (x is not ev and x.kind == "R" and x.seq < ev.seq and _rq(x.grp) == rq
                    and (not g_only or opcode_tok(texts[x.pos]) in grcov)):
                x.cov = True
        pend[6][:] = [u for u in pend[6]
                      if u.kind != "R" or u.seq > ev.seq or _rq(u.grp) != rq
                      or (g_only and opcode_tok(texts[u.pos]) not in grcov)]


def _cfg_sim_block(pend, ever, nseq, s, e_end, sc, emit, rowc):
    """One block under the linear machine's event semantics; mutates pend.  Blocking
    drops the linear bb() term (the walk is the proof) but keeps the disjointness tests.
    ``sc``: the verify call (barrier_scan._Scan); ``rowc``: a per-walk cache of facts
    pure in the row.  Past a few pending events, the touch scan, the CTA sync, the cover
    marks and the aging read only the events they can change, not every pending one."""
    texts, metas, stalls, grps = sc.texts, sc.metas, sc.stalls, sc.grps
    wrtdb, readb, watdb, vl_w, s4_unsb = sc.wrtdb, sc.readb, sc.watdb, sc.vl_w, sc.s4_unsb
    fp64_war, xo, uexit, xcanon = sc.fp64_war, sc.xo, sc.uexit, sc.canon
    marked = {}             # _cfg_retire's cover windows
    live = _Touchable(pend, lambda ev: (ev.b, _cfg_seq(ev), ev.kind == "W"))
    holds = [[], [], []]    # _shared_store_sync's STS reads
    for ev in [ev for lst in pend for ev in lst if ev.root == "STS"]:
        _sts_hold(holds, ev)
    # aging reads only the pending events under the age cap: a capped age stays capped
    # (stall >= 0), and a retired event leaves
    young = dict.fromkeys(ev for lst in pend[:6] for ev in lst if ev.age != CFG_AGE_CAP)

    def retire(ev, full=True, bit=False, le=False):
        live.drop(ev)
        young.pop(ev, None)
        _cfg_retire(sc, pend, ev, full, bit, le, marked)

    for i in range(s, e_end):
        t = texts[i]
        reads, writes, _sig, root, _isbar = metas[i]
        w, r, wat = wrtdb[i], readb[i], watdb[i]
        rc = rowc[i]
        if rc is None:
            rd, wr = set(reads), set(writes)
            rc = rowc[i] = (
                guard_of(t), _pred_writes(t, writes), rd, wr, rd | wr,
                xu_ordered_forms(t, xo) if xo else (),
                bool(root in s4_unsb
                     or (fp64_war and f64_convert_war(root, t))
                     or indexed_ldc(root, t) or syncs_phase_read(root, t, w)))
        g2, pw, rd, wr, rdwr, xrd, unsb_rd = rc

        if wat:
            _waits(pend, ever, i, wat, lambda ev: ev.age, lambda ev: False,
                   lambda ev: retire(ev, bit=True), emit)
        if root == "DEPBAR" and not may_skip(t):
            _depbar(pend, t, xcanon, retire)

        if uexit and root == "EXIT":
            _exit_uniform(pend[:6], pend[6], i, emit,
                          lambda ev: _cover_w_ok(_wq(ev.grp)) and ev.cov,
                          lambda ev: ev.age)

        if root == "BAR":
            _shared_store_sync(t, root, holds, [pend[6]], canon=xcanon, stall=stalls[i])

        if reads or writes:
            for ev in live.hits(rdwr, wr):  # a read event is touched only by a write (S4)
                _touch(sc, ev, i, root, g2, rd, wr, ev.age, False, emit)
            # a toucher kills an unscoreboarded event whether it flags or not
            if pend[6]:
                pend[6][:] = [u for u in pend[6]
                              if (rdwr if u.kind == "W" else wr).isdisjoint(u.regs) or _touch_unsb(
                                  sc, u, i, root, g2, rd, wr, u.age, False, emit)]

        # XU issue order: every pending unscoreboarded read of a form this orderer
        # orders issued before it (an overflow summary stays: it names one read)
        if xrd:
            pend[6][:] = [u for u in pend[6]
                          if u.kind != "R" or u.root in UNSB_OVERFLOW_ROOTS
                          or opcode_tok(texts[u.pos]) not in xrd]

        ev_w = None
        if w != 7:
            if pend[w]:
                lastv = pend[w][-1]
                emit("X1", "reset-live", i, lastv.pos, "", w, lastv.age,
                     False, root)
            ev_w = _PEv("W", w, i, root, grps[i],
                        tuple(writes), g2, nseq)
            nseq += 1
            pend[w].append(ev_w)
            live.add(ev_w)
            young[ev_w] = None
            ever |= 1 << w
        if r != 7:
            if pend[r] and r != w:
                lastv = pend[r][-1]
                emit("X1", "reset-live", i, lastv.pos, "", r, lastv.age,
                     False, root)
            rregs = (tuple(x for x in reads if rcls(x) == "R")  # mask scope
                     + ur_war_sources(root, t, reads))
            ev_r = _PEv("R", r, i, root, grps[i], rregs,
                        g2, nseq)
            nseq += 1
            if ev_w is not None:
                ev_r.sib = ev_w
                ev_w.sib = ev_r
            _push_read(pend[r], ev_r, r == w)
            live.add(ev_r)
            young[ev_r] = None
            _sts_hold(holds, ev_r)
            ever |= 1 << r
        # unscoreboarded events: the linear UN_AGE aging and flow-break clear are not
        # modeled, so events die only at touch, cover or sibling wait (fail closed)
        if root in vl_w and writes and w == 7:
            u = _PEv("W", 6, i, root, grps[i],
                     tuple(writes), g2, nseq)
            nseq += 1
            _cfg_unsb_push(pend[6], u, _wq)
        if unsb_rd and r == 7:
            rregs = (tuple(x for x in reads if rcls(x) == "R")
                     + ur_war_sources(root, t, reads))
            if rregs:
                u = _PEv("R", 6, i, root, grps[i], rregs,
                         g2, nseq)
                nseq += 1
                # a read still younger than every floor joins the held summary too: a
                # widened join's list is in row order, not age order, so it can fold one
                _cfg_unsb_push(pend[6], u, _rq, held=lambda e: e.age < WAR_FLOOR_CROSS or held_reader(
                    fp64_war, e.root, texts[e.pos], wrtdb[e.pos]))
                _sts_hold(holds, u)

        # per path: a join keeps the marked copy
        if pw:
            mark_rewritten(pend, pw)

        st = stalls[i]
        if st:
            if st < 0:  # a negative stall lowers a capped age too
                young = dict.fromkeys(ev for lst in pend[:6] for ev in lst)
            for ev in [*young, *pend[6]]:
                a = ev.age + st
                ev.age = a if a < CFG_AGE_CAP else CFG_AGE_CAP
            young = {ev: None for ev in young if ev.age != CFG_AGE_CAP}
    return ever, nseq


def _cfg_noreturn_calls(texts, roots, starts, ends, block_of, edges, jt, row_of):
    """The CALL rows whose callee reaches no RET: nvcc leaves a loop on sm_80/sm_89 with
    `@P0 CALL.REL.NOINC` into the rest of the kernel, which ends in EXIT. The walk follows such a CALL
    as a jump, since a return point pushed there is never popped, and each lap through another such
    exit made a new return stack, so the walk ran into its visit cap on every kernel of 4k rows.
    Edges are build_cfg's (a CALL's own block falls through to its return row) and the jump tables'."""
    nb = len(starts)
    preds = [[] for _ in range(nb)]
    for b in range(nb):
        for v, _cls in edges[b]:
            preds[v].append(b)
        for t in jt.get(ends[b] - 1, ()):
            preds[block_of[t]].append(b)
    returns = {b for b in range(nb) if roots[ends[b] - 1] == "RET"}
    todo = list(returns)
    while todo:
        for p in preds[todo.pop()]:
            if p not in returns:
                returns.add(p)
                todo.append(p)
    out = set()
    for b in range(nb):
        last = ends[b] - 1
        if roots[last] == "CALL":
            ct = call_target(texts[last], row_of)
            if ct is not None and block_of[ct] not in returns:
                out.add(last)
    return frozenset(out)


def _cfg_walk(sc, info, addrs, his=None, ylds=None, calls=None):
    """Bounded all-paths walk of the verify call ``sc`` (barrier_scan._Scan); returns its
    Hazard records.  A hazard found again on another path keeps its first spacing, but
    blocking wins over INFO.  Events in flight at a transfer build_cfg drops refuse
    (X3 'transfer-unresolved'), and so does a walk past CFG_MAX_VISITS (X3
    'cfg-truncated').  ``calls`` (a dict) gathers {CALL row: {(producer row, scoreboard or
    -1)}}: the register events pending at each X3 'call-unresolved', over every path."""
    texts, metas, arch, uexit = sc.texts, sc.metas, sc.arch, sc.uexit
    n = len(texts)
    grid = addrs if addrs else [16 * k for k in range(n)]
    starts, ends, block_of, edges, entries = _cfg_build(texts, metas, grid)
    a2i = {a: k for k, a in enumerate(grid)}
    row_of = a2i.get
    roots = [m[3] for m in metas]
    from sass_sched.cfg import proven_landings, unknown_transfers
    # a proven jump table is walked like any branch (Llama-1B had 20 X3 on ptxas's own
    # words, one per BRX)
    jt = proven_landings(texts, roots, a2i, None) if CFG_FOLLOW_JUMP_TABLES else {}
    if jt:
        starts, ends, block_of, edges, entries = _split_blocks(
            starts, ends, edges, entries, {t for ts in jt.values() for t in ts}, n)
    unk = unknown_transfers(texts, grid, metas)
    noret = _cfg_noreturn_calls(texts, roots, starts, ends, block_of, edges, jt, row_of)
    # a register a landing cannot meet: control leaves only by EXIT, no row reads it
    # and only the producer writes it
    readers, writers = collections.Counter(), collections.defaultdict(set)
    for k, m in enumerate(metas):
        readers.update(set(m[0]))
        for x in m[1]:
            writers[x].add(k)
    # ... and at a jump table, over the rows control can reach once it lands
    scopes = (_landing_scopes(texts, metas, roots, starts, ends, block_of, edges,
                              a2i, unk) if unk.closed else {})

    # an EXIT is an implicit consumer of a uniform destination
    exits = frozenset(k for k, r in enumerate(roots) if r == "EXIT")
    # sm_8x: a global-memory op reads a UR descriptor pair its text never names
    hidden_ur = (sc.canon or "").rstrip("a") in _HIDDEN_DESC_BASES

    def unmet(ev, at=None):
        if not (unk.closed and ev.kind == "W"):
            return False
        if hidden_ur and any(x.startswith("UR") for x in ev.regs):
            return False
        scope = scopes.get(at)
        if uexit and uniform_dests(ev.regs) and (exits if scope is None else exits & scope[0]):
            return False
        if scope is None:
            return all(not readers[x] and writers[x] <= {ev.pos} for x in ev.regs)
        rows, reads = scope
        return all(x not in reads and (writers[x] & rows) <= {ev.pos} for x in ev.regs)
    out, seen = [], {}  # seen: record key -> its index in out

    def emit(rule, kind, i, j, reg, bar, sp, blk, note=""):
        sev = "HAZ" if blk else "INFO"
        if sev == "INFO" and not info:
            return
        key = (rule, kind, i, j, reg, bar)
        k = seen.get(key)
        if k is not None:
            if sev == "HAZ" and out[k].sev == "INFO":
                out[k] = Hazard(rule, kind, i, j, reg, bar, sp, sev, note)
            return
        seen[key] = len(out)
        out.append(Hazard(rule, kind, i, j, reg, bar, sp, sev, note))

    # A work item is (block, frozen state, return stack of the resolved CALLs'
    # continuations), so a RET returns the callee's exit state to its caller.
    # cfgwalk_native (VB_NATIVE_WALK, on by default, 0 is off) gives the same records.
    nat_mode, nat = native_walk_mode(), None
    if nat_mode != "0" and calls is None:  # the native walk gathers no calls
        import cfgwalk_native
        nat, why = cfgwalk_native.walk(
            sys.modules[__name__],
            (texts, metas, sc.stalls, sc.wrtdb, sc.readb, sc.watdb, sc.war_floors, info,
             sc.vl_w, sc.s4_unsb, sc.floors_na, sc.grps, sc.strict, sc.fp64_war, sc.welide,
             sc.cover_r_ok, sc.dle, sc.grcov, sc.xo, arch, uexit),
            dict(starts=starts, ends=ends, block_of=block_of, edges=edges,
                 entries=entries, jt=jt, unk=unk, scopes=scopes,
                 exits=exits, hidden_ur=hidden_ur, readers=readers,
                 writers=writers, row_of=row_of, noret=noret),
            Hazard)
        cfgwalk_native.note(nat_mode, why)
        if nat is not None and nat_mode in ("1", "auto"):
            return nat
    ebounds = cfg_edge_bounds(arch)
    visited = set()
    itab = {}                       # _cfg_intern's table, this walk only
    work = collections.deque()
    nexact = collections.Counter()  # distinct exact states pushed, per key
    jacc = {}                       # (block, stack) -> its _CfgJoinAcc
    rowc = [None] * n               # row -> _cfg_sim_block's row facts
    for rb in entries:
        k0 = (rb, _CFG_EMPTY, ())
        if k0 not in visited:
            visited.add(k0)
            work.append(k0)
            nexact[(rb, ())] += 1
    cap = max(CFG_MAX_VISITS, len(starts) * (CFG_JOIN_AFTER + 16))
    visits, truncated = 0, False
    while work:
        if visits >= cap:
            truncated = True
            break
        visits += 1
        b, state, ret = work.popleft()
        pend, ever, nseq = _cfg_thaw(state)
        ever, nseq = _cfg_sim_block(pend, ever, nseq, starts[b], ends[b], sc, emit, rowc)
        last = ends[b] - 1
        term = roots[last]
        lost = term == "RET" and ret and ret[-1] == _CFG_RET_LOST
        # A jump table is followed only while no unscoreboarded write is in flight: the
        # walk drops one at a guard-disjoint touch, so a case reading it under the opposite
        # guard would pass a later reader.  Except a write nothing past the landings
        # touches (NVIDIA's `LDC R1` stack-pointer load in every switch).
        follow = last in jt and all(ev.kind != "W" or unmet(ev, last) for ev in pend[6])
        dropx = ((last in unk.rows and not follow)
                 or (term == "RET" and ((not ret and last in unk.rets) or last in unk.unproven
                                        or (ret and ret[-1] is None))))
        if lost and any(ev.regs for lst in pend for ev in lst):
            emit("X3", "call-depth", last, -1, "", -1, 0, True, term)
        elif dropx and any(ev.regs and not ((term.startswith(("BRX", "JMX")) or last in unk.bsync)
                                            and unmet(ev, last))
                           for lst in pend for ev in lst):
            # a register event flows where code may read or overwrite it: refuse (the
            # generator drains there); register-less tokens stay INFO
            emit("X3", "transfer-unresolved", last, -1, "", -1, 0, True, term)
        elif any(pend) and (dropx or (term == "RET" and (not ret or lost))
                            or (term == "BREAK" and not edges[b])):
            # a RET with no call on the path, or a BREAK off the last row: events flow
            # into the unmodeled caller
            emit("X3", "cfg-unresolved", last, -1, "", -1, 0, False, term)
        # a jump table's edges charge nothing (unmeasured)
        out_edges = [(v, "jt" if last in jt and cls == "brft" else cls, ret) for v, cls in edges[b]]
        if follow:
            out_edges.extend((block_of[t], "jt", ret) for t in jt[last])
        if term == "RET" and ret and ret[-1] is not None and not lost:
            out_edges.append((ret[-1], "br", ret[:-1]))
        if term == "CALL":
            # walk the callee from the CALL's out-state; build_cfg's own fall-through
            # edge stays (every event pending, fewer cycles)
            ct = call_target(texts[last], row_of)
            if ct is not None and last in noret:
                # code no RET is reached from: no return point to pop, so none is pushed
                out_edges.append((block_of[ct], "ft", ret))
            elif ct is not None:
                cont = next((v for v, cls in edges[b] if cls == "call"), None)
                inner = ret + (cont,)
                if len(inner) > CFG_CALL_DEPTH:
                    # deeper than any real kernel nests: the outermost return points
                    # fold into one lost marker
                    if any(ev.regs for lst in pend for ev in lst):
                        emit("X3", "call-depth", last, -1, "", -1, 0, True, term)
                    inner = (_CFG_RET_LOST,) + inner[2:]
                out_edges.append((block_of[ct], "ft", inner))
            elif (any(ev.regs for lst in pend[:6] for ev in lst)
                  or any(ev.regs for ev in pend[6] if ev.kind == "W"
                         or last in unk.calls or last in unk.abs_returns)):
                # a register event flows into an unknown callee: refuse (S11).  Late
                # source reads stay INFO at a CALL.ABS that never returns (the assert
                # path, where NVIDIA leaves STG/LDG sources uncovered).
                emit("X3", "call-unresolved", last, -1, "", -1, 0, True, term)
                if calls is not None:
                    # which producers: an edit's gate tells the input's own
                    calls.setdefault(last, set()).update(
                        (ev.pos, ev.b if ev.b < 6 else -1) for k, lst in enumerate(pend)
                        for ev in lst if ev.regs and (k < 6 or ev.kind == "W"
                                                      or last in unk.calls
                                                      or last in unk.abs_returns))
            elif any(pend):


                emit("X3", "cfg-unresolved", last, -1, "", -1, 0, False, term)
        frozen = {}   # edge charge -> this visit's out-state (one freeze each)
        tstall, tskip = sc.stalls[last], may_skip(texts[last])
        for v, cls, r2 in out_edges:
            extra = cfg_edge_charge(cls, term, tstall, tskip, ebounds)
            st2 = frozen.get(extra)
            if st2 is None:
                st2 = frozen[extra] = _cfg_freeze(pend, ever, extra)
            key = (v, r2)
            if nexact[key] >= CFG_JOIN_AFTER:
                # widened mode: one joined state per key (monotone on a finite
                # lattice, so it converges)
                acc = jacc.get(key)
                if acc is None:
                    acc = jacc[key] = _CfgJoinAcc()
                    acc.add(st2)
                elif not acc.add(st2):
                    continue
                k2 = (v, acc.state(), r2)
            else:
                k2 = (v, st2, r2)
            if k2 not in visited:
                exact = k2[1] is st2
                # equal states share their reps (an A/B worker once held 33 GB)
                k2 = (v, _cfg_intern(k2[1], itab), r2)
                visited.add(k2)
                work.append(k2)
                if exact:
                    nexact[key] += 1
    if truncated:
        emit("X3", "cfg-truncated", -1, -1, "", -1, 0, True,
             "visits=%d" % cap)
    if nat is not None and not _native_same(out, nat):
        from sass_sched.cfg import LANDINGS, function_key
        fk = function_key(texts)
        land = {b: ts for (k, b), ts in (LANDINGS.get() or {}).items()
                if k == fk} or None
        _native_differs(nat_mode, out, nat, (texts, his, (), dict(
            stalls=sc.stalls, ylds=ylds, wrtdb=sc.wrtdb, readb=sc.readb, watdb=sc.watdb,
            arch=arch, war_floors=sc.war_floors, info=info, addrs=addrs,
            strict=sc.strict, cfg=True), land))
    return out


def native_walk_mode():


    m = (os.environ.get("VB_NATIVE_WALK") or "").strip().lower() or "1"
    return m if m in ("1", "auto", "shadow", "shadow-strict") else "0"


def _native_same(a, b):
    import cfgwalk_native
    return cfgwalk_native.records_equal(a, b)


def _native_differs(mode, py, nat, inputs):
    import cfgwalk_native
    cfgwalk_native.report_mismatch(py, nat, inputs)
    if mode == "shadow-strict":
        raise AssertionError("cfgwalk shadow: the native walk differs from "
                             "the Python walk")


def _window(texts, ctr, j, i, lo_pad=2, hi_pad=2):
    """The rows from producer j to consumer i with their control fields, middle elided."""
    lo, hi = max(0, j - lo_pad), min(len(texts), i + hi_pad + 1)
    out = []
    for x in range(lo, hi):
        if hi - lo > 14 and j + 3 < x < i - 3:
            if x == j + 4:
                out.append("    ...")
            continue
        out.append("%+4d|st%2d w%d r%d wat%02x| %s" % (
            x - i, ctr[x][0], ctr[x][2], ctr[x][3], ctr[x][4], texts[x][:86]))
    return out


def run_cubin(args):
    """Print every kernel's hazards in one cubin; exit 1 when any is blocking."""
    import extract_dataset
    path, kernels, err = extract_dataset.parse_cubin(args.cubin)
    if err:
        print("ERROR: %s" % err)
        sys.exit(2)
    nblock = 0
    for k in kernels:
        hz = verify_barriers(k["texts"], k["his"], arch=k["arch"], war_floors=args.war_floors,
                             addrs=k.get("addrs"), cfg=args.cfg, strict=args.strict)
        blk = blocking(hz)
        nblock += len(blk)
        print("%s [%s]: %d inst, %d blocking, %d info" % (
            k["name"][:70], k["arch"], len(k["texts"]), len(blk), len(hz) - len(blk)))
        ctr = [decode_ctrl(h) for h in k["his"]]
        for h in blk[:args.show]:
            print("  %s %s i=%d j=%d reg=%s b=%d sp=%d %s" % (
                h.rule, h.kind, h.i, h.j, h.reg, h.bar, h.spacing, h.note))
            for ln in _window(k["texts"], ctr, max(h.j, 0), h.i):
                print("    %s" % ln)
    sys.exit(1 if nblock else 0)


def main():
    ap = argparse.ArgumentParser(description="Check the scoreboard barriers of a schedule.")
    ap.add_argument("--cubin", help="verify every kernel of one cubin (exit 1 on a blocking hazard)")
    ap.add_argument("--selfcheck", action="store_true",
                    help="synthetic probes: each rule fires on a violation and not on its fix")
    ap.add_argument("--war-floors", action="store_true",
                    help="accept S4 overwrites past the documented floors")
    ap.add_argument("--cfg", action="store_true",
                    help="prove cross-block and loop-carried coverage on every CFG path")
    ap.add_argument("--strict", action="store_true",
                    help="the demand mode for generated schedules; never for NVIDIA's words")
    ap.add_argument("--learned", default=os.path.join(DEFAULT_DATA, "learned_rw_v3.json"))
    ap.add_argument("--show", type=int, default=2, help="hazard windows printed per kernel")
    args = ap.parse_args()
    if not (args.selfcheck or args.cubin):
        ap.error("give --cubin or --selfcheck")
    sass_rw.load_learned(args.learned)
    load_pipes(DEFAULT_PIPES)
    if args.selfcheck:
        from barrier_selfcheck import run_selfcheck
        run_selfcheck()
    else:
        run_cubin(args)


if __name__ == "__main__":
    main()
