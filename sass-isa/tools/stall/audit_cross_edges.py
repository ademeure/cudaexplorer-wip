#!/usr/bin/env python3
"""CFG-aware cross-edge cycle-budget audit.

The linear checkers (lc_verify, predict_stall's repair pass, audit_lift_holes)
reset dependency tracking at every block leader, so they cannot see a
fixed-latency dependency across a branch or reconvergence edge. Per kernel this
builds the block graph (sass_sched.cfg), and for each dependency (p, c) that
crosses an edge computes the minimum issue-cycle distance over CFG paths
(Dijkstra over blocks, one ``CHARGES`` charge per crossed edge), flagging any
below the linear floor of its pair class.

Modes: --his audits NVIDIA's own schedule (calibration: it must be about
clean); --predicted P audits stalls from a pickle ({(name, n_inst): [...]} or
{name: [...]}); this tool never runs the predictor.

Cross-edge evidence floors: the linear floors were mined with tracking reset
at leaders, so crossing spans were never evidence, and 7,800 of 7,808 --his
flags were NVIDIA spacings across a zero-charge 'ft' edge. Each run therefore
records NVIDIA's confirmed below-floor cross-edge spacings ("xevidence", tiered
by ``_ev_tier``); merged into xedge_floors.pkl they relax a floor to the
smallest clean-tier spacing with support >= XEDGE_MIN_N. Sparse, waity or
charged evidence never relaxes anything. brft=7 is the join-edge drain:
NVIDIA's cross-fallthrough spacings sit at most 7 below the floors.
``CHARGES`` calibrate this audit on NVIDIA's words, not silicon: verify_barriers'
cfg walk charges the silicon bound instead (``cfg_edge_charge``).

Limits: indirect branches and unresolved BRA targets get no taken edge; BREAK
only falls through; a BSYNC that no BSSY arming reaches drops its edge
(bssy_unresolved); waits add unmodeled latency, so distance is a lower
bound ('c-waits'); provably disjoint guards downgrade to INFO; Dijkstra stops
at the max floor and --max-settled blocks (trunc_dij); a linear floor applied
across an edge assumes path-independent latency, which --his calibration tests.

Usage:
  audit_cross_edges.py --his --chunk-dir POOL --kernels 200 --out his.pkl
  audit_cross_edges.py --predicted preds.pkl --chunk-dir ... --out ...
  audit_cross_edges.py --selfcheck      # synthetic fire/clean probes
"""

import argparse
import collections
import heapq
import os
import pickle
import random
import sys
import tempfile
from collections import namedtuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import sass_rw
import predict_stall  # noqa: F401  (patches sass_rw.load_learned)
from analyze_deps import classify_cached, decode_ctrl
import analyze_deps
from mine_floors_strict import kind_of
from stall_knobs import ARCH_ALIAS
from verify_barriers import gdj, guard_of
from sass_sched.cfg import build_cfg as _cfg_build_cfg

from rsi_core import paths as rsi_paths  # noqa: E402
DEFAULT_DATA = rsi_paths.sched_data_dir()
DEFAULT_LEARNED = os.path.join(DEFAULT_DATA, "learned_rw_v3.json")
DEFAULT_FLOORS = os.path.join(DEFAULT_DATA, "floors_full_v10.pkl")
DEFAULT_XEDGE = "xedge_floors.pkl"
XEDGE_MIN_N = 5  # clean cross-edge observations needed before a floor relaxes

# NVIDIA-calibrated drains for this audit only (verify_barriers.cfg_edge_charge)
CHARGES = {"ft": 0, "brft": 7, "br": 10, "bsync": 11, "sync": 15,
           "call": 32}
UE_CAP = 16        # upward-exposed reads kept per (block, reg)
MAX_SETTLED = 512  # blocks settled per Dijkstra (trunc_dij counts hits)
# floors_full_v10 has D-op producers for sm_90a only (newer arches keep fp64
# minima in FP64LAWS), so these deps are counted, not judged
DOPS = ("DFMA", "DADD", "DMUL", "DSETP")

# severity FLAG = blocking; INFO = provably-disjoint guards
Flag = namedtuple("Flag", "sev cls kind p c reg psig csig floor dist "
                          "deficit path note")


def _trim_cls_cache(limit=1_500_000):
    if len(analyze_deps.cls_cache) > limit:
        analyze_deps.cls_cache.clear()


def build_cfg(texts, metas, addrs, st):
    """(starts, ends, block_of, edges) with edges[b] = [(succ, charge_class)]:
    an adapter over sass_sched.cfg.build_cfg, whose counters land in ``st``."""
    c = _cfg_build_cfg(texts, addrs, metas, stats=st)
    starts = [s for s, _e in c.blocks]
    ends = [e for _s, e in c.blocks]
    return (starts, ends, list(c.block_of),
            [c.raw_succ[b] for b in range(len(starts))])


BlockSum = namedtuple("BlockSum",
                      "ue_r ue_w w_kill fence lo_w lo_r keys")


def summarize_block(texts, metas, ctrls, s, e, st):
    """Per-block summary under the linear miner's conventions: ue_r/ue_w
    upward-exposed reads and first writes; w_kill registers written unguarded
    (only these prune paths: ``@P1 MOV R4`` leaves the old producer live);
    lo_w/lo_r the last unscoreboarded writer and reader not fenced after."""
    ue_r, ue_w, w_any = {}, {}, set()
    w_kill = set()
    lw, lr = {}, {}
    fence = False
    for i in range(s, e):
        reads, writes, _sig, _root, isbar = metas[i]
        if isbar:
            fence = True
            lw.clear()
            lr.clear()
        wrt, rdb = ctrls[i][2], ctrls[i][3]
        unguarded = not guard_of(texts[i])
        for r in reads:
            if not fence and r not in w_any:
                lst = ue_r.setdefault(r, [])
                if len(lst) < UE_CAP:
                    lst.append(i)
                elif len(lst) == UE_CAP:
                    st["ue_trunc"] += 1
            lr[r] = (i, rdb)
        for r in writes:
            if not fence and r not in w_any:
                ue_w[r] = i
            w_any.add(r)
            if unguarded:
                w_kill.add(r)
            lw[r] = (i, wrt)
            # the last reader survives a write: the floors were mined with
            # analyze_deps tracking WAR that way
    lo_w = {r: i for r, (i, w) in lw.items() if w == 7}
    lo_r = {r: i for r, (i, rb) in lr.items() if rb == 7}
    keys = frozenset(ue_r) | frozenset(ue_w)
    return BlockSum(ue_r, ue_w, w_kill, fence, lo_w, lo_r, keys)


def dijkstra(b0, edges, bcost, charges, horizon, st, block_ok=None):
    """{block: (dist, (parent, charge_class))}: min cycles from past b0's
    terminator to each block entry, pruned at horizon / MAX_SETTLED.
    block_ok(x) gates passing through x, never entering it."""
    dist = {}
    heap = []
    for succ, cls in edges[b0]:
        c = charges[cls]
        if c <= horizon:
            heapq.heappush(heap, (c, succ, b0, cls))
    while heap:
        d, b, par, cls = heapq.heappop(heap)
        if b in dist:
            continue
        dist[b] = (d, (par, cls))
        if len(dist) >= MAX_SETTLED:
            st["trunc_dij"] += 1
            break
        if block_ok is not None and not block_ok(b):
            continue
        out = d + bcost[b]
        for succ, ecls in edges[b]:
            nd = out + charges[ecls]
            if nd <= horizon and succ not in dist:
                heapq.heappush(heap, (nd, succ, b, ecls))
    return dist


def trace_path(dist, b0, b):
    """Edge-class sequence and block chain (first-after-b0 .. dest)."""
    cls, blocks = [], []
    while True:
        _d, (par, c) = dist[b]
        cls.append(c)
        blocks.append(b)
        if par == b0 or len(cls) > 16:  # self-loops have parent b0
            break
        b = par
    return tuple(reversed(cls)), tuple(reversed(blocks))


def _ev_tier(path, blocks, p, c, b0, bC, cls, ctrls, metas, starts, ends):
    """Tier of a confirmed below-floor observation. clean: pure fall-through,
    unscoreboarded producer, no wait or fence in (p..c], so the stall sum is
    the real spacing; only clean relaxes a floor. waity (a wait, fence or
    scoreboarded producer) and charged (a charged edge) are lower bounds."""
    if any(e != "ft" for e in path):
        return "charged"
    if cls in ("raw", "waw") and (ctrls[p][2] != 7 or ctrls[p][3] != 7):
        return "waity"
    if ctrls[c][4]:
        return "waity"

    def dirty(i):
        return ctrls[i][4] != 0 or metas[i][4]

    for i in range(p + 1, ends[b0]):
        if dirty(i):
            return "waity"
    for b in blocks[:-1]:
        for i in range(starts[b], ends[b]):
            if dirty(i):
                return "waity"
    for i in range(starts[bC], c):
        if dirty(i):
            return "waity"
    return "clean"


def _war_sb_ordered(p, c, b0, bC, ctrls, starts, ends):
    """True iff the WAR p->c is scoreboard-ordered: b0's tail after p or bC's
    head through c (both on every path) waits on an index p allocated. A wait
    retires every setter, so it follows p's operand reads."""
    own = 0
    for b in (ctrls[p][2], ctrls[p][3]):
        if b != 7:
            own |= 1 << b
    if not own:
        return False
    for i in range(p + 1, ends[b0]):
        if ctrls[i][4] & own:
            return True
    for i in range(starts[bC], c + 1):
        if ctrls[i][4] & own:
            return True
    return False


def load_xfloors(path, min_n=XEDGE_MIN_N):
    """xedge_floors.pkl -> {cls: {key: relaxed_floor}} or None: the smallest
    distance whose cumulative clean count reaches min_n; sparse keys stay out."""
    if not path or not artifact_io.exists(path):
        return None
    ev = artifact_io.load_pickle(path)
    out = {"raw": {}, "waw": {}, "war": {}}
    for cls in out:
        for key, hist in ev.get(cls, {}).items():
            cum = 0
            for d in sorted(hist):
                cum += hist[d]
                if cum >= min_n:
                    out[cls][key] = d
                    break
    return out


Cand = namedtuple("Cand", "dist m kind reg sev cwaits path blocks b0 bC")


def audit_kernel(texts, stalls, ctrls, addrs, arch, floors, charges,
                 horizon, st, kname, xfloors=None):
    n = len(texts)
    metas = [classify_cached(t) for t in texts]
    starts, ends, block_of, edges = build_cfg(texts, metas, addrs, st)
    nb = len(starts)
    st["n_blocks"] += nb

    pre = [0] * (n + 1)
    for i in range(n):
        pre[i + 1] = pre[i] + stalls[i]
    bcost = [pre[e] - pre[s] for s, e in zip(starts, ends)]
    summ = [summarize_block(texts, metas, ctrls, s, e, st)
            for s, e in zip(starts, ends)]

    fr, fw, fx = floors["raw"], floors["waw"], floors["war"]
    found = {}  # (p, c, cls) -> Cand (min dist wins)

    def consider(cls, p, c, reg, kind, m, b0, bC):
        """lb (kill-free) violation -> confirm with kill-aware paths."""
        st["cand_viol"] += 1
        ok = lambda x: reg not in summ[x].w_kill and not summ[x].fence
        d2 = dijkstra(b0, edges, bcost, charges, horizon, st, block_ok=ok)
        ent = d2.get(bC)
        if ent is None:
            st["kill_safe"] += 1
            return
        dist = (pre[ends[b0]] - pre[p]) + ent[0] + (pre[c] - pre[starts[bC]])
        if dist >= m:
            st["kill_safe"] += 1
            return
        key = (p, c, cls)
        old = found.get(key)
        if old is not None and old.dist <= dist:
            return
        sev = "FLAG"
        if gdj(guard_of(texts[p]), guard_of(texts[c])):
            sev = "INFO"
        path, blocks = trace_path(d2, b0, bC)
        found[key] = Cand(dist, m, kind, reg, sev, bool(ctrls[c][4]),
                          path, blocks, b0, bC)

    for b0 in range(nb):
        sm = summ[b0]
        if not sm.lo_w and not sm.lo_r:
            continue
        e0 = ends[b0]
        tails_w = {r: pre[e0] - pre[i] for r, i in sm.lo_w.items()}
        tails_r = {r: pre[e0] - pre[i] for r, i in sm.lo_r.items()}
        mintail = min(list(tails_w.values()) + list(tails_r.values()))
        if mintail >= horizon:
            continue
        lb = dijkstra(b0, edges, bcost, charges, horizon - mintail, st)
        lo_keys = frozenset(tails_w) | frozenset(tails_r)
        for bC, (D, _par) in lb.items():
            smc = summ[bC]
            hit = lo_keys & smc.keys
            if not hit:
                continue
            head0 = pre[starts[bC]]
            for r in sorted(hit):
                tw = tails_w.get(r)
                if tw is not None:
                    psig = metas[sm.lo_w[r]][2]
                    kind = kind_of(r)
                    for c in smc.ue_r.get(r, ()):
                        st["cand"] += 1
                        m = fr.get((arch, psig, kind, metas[c][2]))
                        if m is None:
                            st["no_floor"] += 1
                            if psig.startswith(DOPS):
                                st["no_floor_fp64"] += 1
                        elif tw + D + (pre[c] - head0) < m:
                            consider("raw", sm.lo_w[r], c, r, kind,
                                     m, b0, bC)
                        else:
                            st["lb_safe"] += 1
                    c = smc.ue_w.get(r)
                    if c is not None:
                        st["cand"] += 1
                        m = fw.get((arch, psig, metas[c][2]))
                        if m is None:
                            st["no_floor"] += 1
                        elif tw + D + (pre[c] - head0) < m:
                            consider("waw", sm.lo_w[r], c, r, "-",
                                     m, b0, bC)
                        else:
                            st["lb_safe"] += 1
                tr = tails_r.get(r)
                if tr is not None:
                    c = smc.ue_w.get(r)
                    if c is not None:
                        st["cand"] += 1
                        m = fx.get((arch, metas[sm.lo_r[r]][2],
                                    metas[c][2]))
                        if m is None:
                            st["no_floor"] += 1
                        elif tr + D + (pre[c] - head0) < m:
                            consider("war", sm.lo_r[r], c, r, "-",
                                     m, b0, bC)
                        else:
                            st["lb_safe"] += 1

    # only dist < min(linear, xedge) still flags
    flags, evrecs = [], []
    for (p, c, cls), cd in sorted(found.items()):
        if cls == "war" and _war_sb_ordered(p, c, cd.b0, cd.bC, ctrls,
                                            starts, ends):
            st["war_sb_ordered"] += 1
            continue
        tier = _ev_tier(cd.path, cd.blocks, p, c, cd.b0, cd.bC, cls,
                        ctrls, metas, starts, ends)
        ekey = ((arch, metas[p][2], cd.kind, metas[c][2]) if cls == "raw"
                else (arch, metas[p][2], metas[c][2]))
        if cd.sev == "FLAG":  # guard-disjoint deps never execute together
            st["xev_" + tier] += 1
            evrecs.append((cls, ekey, cd.dist, tier))
        note = []
        if cd.cwaits:
            note.append("c-waits")
        if cd.sev == "INFO":
            note.append("guard-disjoint")
        note.append("ev:" + tier)
        xf = xfloors[cls].get(ekey) if xfloors is not None else None
        if xf is not None:
            if cd.dist >= min(cd.m, xf):
                st["xedge_ok"] += 1
                continue
            note.append("xf=%d" % xf)
        flags.append(Flag(cd.sev, cls, cd.kind, p, c, cd.reg, metas[p][2],
                          metas[c][2], cd.m, cd.dist, cd.m - cd.dist,
                          cd.path, ",".join(note)))
    return flags, evrecs, block_of, starts, ends


def _window(texts, stalls, lo, hi, mark, cap=8):
    lo, hi = max(0, lo), min(len(texts), hi)
    out = []
    for x in range(lo, hi):
        if hi - lo > cap and lo + 2 < x < hi - (cap - 3):
            if x == lo + 3:
                out.append("    ...")
            continue
        out.append("%s%5d|st%2d| %s" % (">" if x in mark else " ",
                                        x, stalls[x], texts[x][:84]))
    return out


def run_dir(args, charges):
    floors = artifact_io.load_pickle(args.floors)
    horizon = max(max(t.values()) for t in floors.values())
    xfloors = load_xfloors(args.xedge)
    if xfloors is None:
        print("xedge evidence: NONE (pure linear floors; %r)" % args.xedge)
    else:
        print("xedge evidence: %s (relaxable keys raw=%d waw=%d war=%d, "
              "min_n=%d)" % (args.xedge, len(xfloors["raw"]),
                             len(xfloors["waw"]), len(xfloors["war"]),
                             XEDGE_MIN_N))
    preds = None
    if args.predicted:
        preds = artifact_io.load_pickle(args.predicted)

    files = artifact_io.paths(args.chunk_dir, ".pkl")
    name = os.path.basename(os.path.normpath(args.chunk_dir))
    rng = random.Random("%s:%d" % (name, args.seed))
    rng.shuffle(files)
    nf = min(len(files), 16)
    quota = -(-args.kernels // nf)

    st = collections.Counter()
    idiom = collections.Counter()
    examples = collections.defaultdict(list)
    deficits = collections.Counter()
    xev = collections.Counter()  # (cls, key, dist, tier) -> n
    for path in files[:nf]:
        data = artifact_io.load_pickle(path)
        krng = random.Random("%s:%s:%d" % (name, os.path.basename(path),
                                           args.seed))
        idx = (range(len(data)) if quota >= len(data)
               else sorted(krng.sample(range(len(data)), quota)))
        for ki in idx:
            k = data[ki]
            texts, his, addrs = k["texts"], k["his"], k["addrs"]
            n = len(texts)
            if not n:
                continue
            arch = ARCH_ALIAS.get(k["arch"], k["arch"]) or "?"
            ctrls = [decode_ctrl(h) for h in his]
            if preds is not None:
                stalls = preds.get((k["name"], n)) or preds.get(k["name"])
                if stalls is None or len(stalls) != n:
                    st["pred_missing"] += 1
                    continue
            else:
                stalls = [c[0] for c in ctrls]
            try:
                flags, evrecs, block_of, starts, ends = audit_kernel(
                    texts, stalls, ctrls, addrs, arch, floors, charges,
                    horizon, st, k["name"], xfloors=xfloors)
            except Exception:
                st["kern_err"] += 1
                continue
            st["n_kern"] += 1
            st["n_inst"] += n
            if preds is None:  # evidence from NVIDIA's schedules only
                for rec in evrecs:
                    xev[rec] += 1
            for fl in flags:
                st["flags" if fl.sev == "FLAG" else "flags_info"] += 1
                if fl.sev != "FLAG":
                    continue
                st["flags_" + fl.cls] += 1
                deficits[(fl.cls, fl.deficit)] += 1
                key = (arch, fl.cls, fl.kind, fl.psig, fl.csig,
                       ">".join(fl.path))
                idiom[key] += 1
                if len(examples[key]) < 4:
                    pb, cb = block_of[fl.p], block_of[fl.c]
                    win = _window(texts, stalls, fl.p - 1, ends[pb],
                                  {fl.p})
                    win.append("    -- edge(s) %s --" % ">".join(fl.path))
                    win += _window(texts, stalls, starts[cb], fl.c + 2,
                                   {fl.c})
                    examples[key].append({
                        "kernel": k["name"][:80], "p": fl.p, "c": fl.c,
                        "reg": fl.reg, "floor": fl.floor, "dist": fl.dist,
                        "note": fl.note, "win": win})
        del data
        _trim_cls_cache()
        print("  %s: %d kernels, %d inst, %d flags" % (
            os.path.basename(path), st["n_kern"], st["n_inst"],
            st["flags"]), flush=True)
    res = {"config": {"mode": "predicted" if preds is not None else "his",
                      "chunk_dir": args.chunk_dir, "kernels": args.kernels,
                      "seed": args.seed, "charges": charges,
                      "floors": args.floors, "horizon": horizon,
                      "xedge": args.xedge if xfloors is not None else None,
                      "xedge_min_n": XEDGE_MIN_N},
           "stats": st, "idiom": idiom, "deficits": deficits,
           "examples": dict(examples), "xevidence": xev}
    if args.out:
        artifact_io.dump_pickle_atomic(res, args.out)
        print("wrote %s" % args.out)
    report(res, args.show)
    return res


def report(res, show):
    st = res["stats"]
    print("\n== cross-edge audit [%s] charges=%s horizon=%d ==" % (
        res["config"]["mode"], res["config"]["charges"],
        res["config"]["horizon"]))
    print("kernels %d  inst %d  blocks %d  kern_err %d" % (
        st["n_kern"], st["n_inst"], st["n_blocks"], st["kern_err"]))
    print("edges: " + "  ".join("%s=%d" % (c, st["edge_" + c])
                                for c in ("ft", "brft", "br", "bsync",
                                          "sync", "call")))
    print("unaudited: term_indirect=%d bra_unresolved=%d pred_missing=%d"
          " ue_trunc=%d trunc_dij=%d" % (
              st["term_indirect"], st["bra_unresolved"],
              st["pred_missing"], st["ue_trunc"], st["trunc_dij"]))
    print("deps: cand=%d no_floor=%d (fp64-raw %d) lb_safe=%d "
          "cand_viol=%d kill_safe=%d" % (
              st["cand"], st["no_floor"], st["no_floor_fp64"],
              st["lb_safe"], st["cand_viol"], st["kill_safe"]))
    print("xedge: relaxed-ok=%d war_sb_ordered=%d  evidence clean=%d "
          "waity=%d charged=%d" % (
              st["xedge_ok"], st["war_sb_ordered"], st["xev_clean"],
              st["xev_waity"], st["xev_charged"]))
    fpm = 1e6 * st["flags"] / max(st["n_inst"], 1)
    print("FLAGS %d (raw=%d waw=%d war=%d)  info(gdj)=%d  flags/M=%.2f" % (
        st["flags"], st["flags_raw"], st["flags_waw"], st["flags_war"],
        st["flags_info"], fpm))
    if res["deficits"]:
        print("deficit histogram (cls, floor-dist):")
        for (cls, d), v in sorted(res["deficits"].items()):
            print("  %-4s %3d: %d" % (cls, d, v))
    print("\ntop idioms (arch cls kind psig -> csig via path):")
    for key, v in res["idiom"].most_common(20):
        arch, cls, kind, ps, cs, path = key
        print("[%6d] %s %s %-2s %s -> %s  via %s" % (
            v, arch, cls, kind, ps, cs, path))
        for e in res["examples"].get(key, [])[:show]:
            print("    %s p=%d c=%d reg=%s floor=%d dist=%d %s" % (
                e["kernel"][:60], e["p"], e["c"], e["reg"], e["floor"],
                e["dist"], e["note"]))
            for ln in e["win"]:
                print("     %s" % ln)


def run_selfcheck(args, charges):
    # the analytic classifier covers every probe; the learned table is optional
    if os.path.exists(os.path.expanduser(args.learned)):
        sass_rw.load_learned(args.learned)
    floors = {
        "raw": {("sm_100a", "ISETP", "P", "IMAD"): 13,
                ("sm_100a", "IMAD", "R", "IMAD"): 4},
        "waw": {("sm_100a", "IMAD", "MOV"): 6},
        "war": {("sm_100a", "IMAD", "MOV"): 5},
    }
    ch = dict(charges, br=2)
    fails = []

    def go(rows, ch_=None, horizon=16, xfloors=None, ctrls=None):
        texts = [r[0] for r in rows]
        stalls = [r[1] for r in rows]
        addrs = [16 * i for i in range(len(rows))]
        if ctrls is None:
            ctrls = [(r[1], 0, 7, 7, 0, 0) for r in rows]
        st = collections.Counter()
        flags, ev, _b, _s, _e = audit_kernel(
            texts, stalls, ctrls, addrs, "sm_100a", floors, ch_ or ch,
            horizon, st, "probe", xfloors=xfloors)
        go.ev = ev
        return [f for f in flags if f.sev == "FLAG"]

    def chk(name, flags, want):
        got = sorted(set(f.cls for f in flags))
        ok = got == sorted(want)
        print("  %-40s want=%-8s got=%-8s %s" % (
            name, ",".join(want) or "-", ",".join(got) or "-",
            "ok" if ok else "FAIL"))
        if not ok:
            fails.append(name)

    # ISETP->P-consumer (floor 13) across a taken BRA (charge 2):
    # tail 1+2, edge 2, head 0 -> dist 5 < 13.
    cross = [("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
             ("BRA 0x30", 2),
             ("NOP", 1),
             ("@P0 IMAD R5, R6, R6, R6", 1)]
    chk("raw cross taken edge fires", go(cross), ["raw"])
    # same site with the branch stall raised: 1+12+2 = 15 >= 13 -> clean.
    chk("raised stall is clean",
        go([cross[0], ("BRA 0x30", 12)] + cross[2:]), [])
    # kill on the only path: intermediate block rewrites P0.
    chk("kill path suppresses", go([
        ("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
        ("BRA 0x20", 2),
        ("ISETP.NE.AND P0, PT, R3, RZ, PT", 1),
        ("@P0 IMAD R5, R6, R6, R6", 1)]), [])
    # A guarded rewrite in an intermediate block must not kill the path. The
    # rewrite is a PLOP3 (no PLOP3|IMAD floor), so only the ISETP dep is floored.
    chk("guarded overwrite does NOT kill", go([
        ("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
        ("BRA 0x20", 2),
        ("@P1 PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0", 1),
        ("BRA 0x40", 2),
        ("@P0 IMAD R5, R6, R6, R6", 1)]), ["raw"])
    # control: an unguarded rewrite kills the only path
    chk("unguarded overwrite still kills", go([
        ("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
        ("BRA 0x20", 2),
        ("PLOP3.LUT P0, PT, PT, PT, PT, 0x80, 0x0", 1),
        ("BRA 0x40", 2),
        ("@P0 IMAD R5, R6, R6, R6", 1)]), [])
    # uppercase branch-target hex must still produce the taken edge
    chk("uppercase target fires", go([
        ("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
        ("BRA 0xA0", 2),
        ("NOP", 1), ("NOP", 1), ("NOP", 1), ("NOP", 1),
        ("NOP", 1), ("NOP", 1), ("NOP", 1), ("NOP", 1),
        ("@P0 IMAD R5, R6, R6, R6", 1)]), ["raw"])
    # guarded-branch fallthrough crosses a brft edge (charge 2 here):
    # tail 1+2, edge 2, head 0 -> 5 < 13; brft=12 -> 15 >= 13 clean.
    gft = [("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
           ("@P1 BRA 0x30", 2),
           ("@P0 IMAD R5, R6, R6, R6", 1),
           ("EXIT", 5)]
    chk("brft fallthrough fires", go(gft, ch_=dict(ch, brft=2)), ["raw"])
    chk("brft clean at charge 12", go(gft, ch_=dict(ch, brft=12)), [])
    # loop-carried RAW (floor 4): writer at loop tail, reader at head;
    # tail 1+1, edge 1, head 0 -> 3 < 4; raising the edge charge clears.
    loop = [("IMAD R5, R4, R4, R4", 1),
            ("IMAD R4, R2, R2, R2", 1),
            ("@P0 BRA 0x0", 1)]
    chk("loop-carried fires", go(loop, ch_=dict(ch, br=1)), ["raw"])
    chk("loop-carried clean at charge 5", go(loop, ch_=dict(ch, br=5)), [])
    # scoreboarded producer (wrtdb!=7) is the barrier verifier's job.
    sb = [("ISETP.NE.AND P0, PT, R2, RZ, PT", 1),
          ("BRA 0x30", 2),
          ("NOP", 1),
          ("@P0 IMAD R5, R6, R6, R6", 1)]
    chk("scoreboarded producer skipped",
        go(sb, ctrls=[(sb[0][1], 0, 0, 7, 0, 0)]
                     + [(r[1], 0, 7, 7, 0, 0) for r in sb[1:]]), [])

    # cross-edge evidence: a pure fall-through below floor 13 is tier clean
    ftp = [("ISETP.NE.AND P0, PT, R2, RZ, PT", 5),
           ("@P0 IMAD R5, R6, R6, R6", 1),
           ("BRA 0x10", 2)]
    chk("ft probe fires without evidence", go(ftp), ["raw"])
    if not (len(go.ev) == 1 and go.ev[0][2:] == (5, "clean")):
        print("  evidence-tier clean FAIL: %r" % (go.ev,))
        fails.append("evidence-tier clean")
    key = ("sm_100a", "ISETP", "P", "IMAD")
    ev5 = {"raw": {key: {5: 5}}, "waw": {}, "war": {}}
    ev4 = {"raw": {key: {5: 4}}, "waw": {}, "war": {}}
    ev_deep = {"raw": {key: {6: 5}}, "waw": {}, "war": {}}

    def xload(ev):
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            pickle.dump(ev, f)
        out = load_xfloors(f.name)
        os.unlink(f.name)
        return out
    chk("xedge n=5 evidence relaxes", go(ftp, xfloors=xload(ev5)), [])
    chk("xedge n=4 stays fail-closed", go(ftp, xfloors=xload(ev4)), ["raw"])
    chk("dist below evidence still fires",
        go(ftp, xfloors=xload(ev_deep)), ["raw"])
    # waity window (consumer waits) is recorded but must NOT be clean
    chk("waity consumer still fires",
        go(ftp, ctrls=[(5, 0, 7, 7, 0, 0), (1, 0, 7, 7, 1, 0),
                       (2, 0, 7, 7, 0, 0)]), ["raw"])
    if not (len(go.ev) == 1 and go.ev[0][3] == "waity"):
        print("  evidence-tier waity FAIL: %r" % (go.ev,))
        fails.append("evidence-tier waity")
    # interior barrier ALLOCATION (no wait) is time-neutral: still clean
    ftpa = [("ISETP.NE.AND P0, PT, R2, RZ, PT", 4),
            ("LDG.E R9, desc[UR4][R8.64]", 1),
            ("@P0 IMAD R5, R6, R6, R6", 1),
            ("BRA 0x20", 2)]
    chk("interior alloc-only window fires",
        go(ftpa, ctrls=[(4, 0, 7, 7, 0, 0), (1, 0, 0, 7, 0, 0),
                        (1, 0, 7, 7, 0, 0), (2, 0, 7, 7, 0, 0)]), ["raw"])
    if not any(r[2:] == (5, "clean") for r in go.ev):
        print("  evidence-tier alloc-clean FAIL: %r" % (go.ev,))
        fails.append("evidence-tier alloc-clean")
    # charged path (taken BRA) evidence must be tier=charged
    chk("charged-path probe fires", go(cross), ["raw"])
    if not any(r[3] == "charged" for r in go.ev):
        print("  evidence-tier charged FAIL: %r" % (go.ev,))
        fails.append("evidence-tier charged")

    # WAR suppression: the NOP waits p's own barrier before MOV overwrites R6
    # (war floor IMAD|MOV = 5; dist 2 would otherwise fire)
    wsb = [("IMAD R5, R6, R6, R6", 1),
           ("NOP", 1),
           ("MOV R6, R7", 1),
           ("BRA 0x10", 2)]

    def wsb_ctrls(wait, realloc=None):
        ct = [(1, 0, 0, 7, 0, 0),      # p: wrtdb=0
              (1, 0, 7, 7, wait, 0),   # waiter (watdb mask)
              (1, 0, 7, 7, 0, 0),
              (2, 0, 7, 7, 0, 0)]
        if realloc is not None:
            ct[realloc] = (1, 0, 0, 7, wait, 0)  # re-alloc idx0 + wait
        return ct
    chk("war wait-on-own-barrier suppresses",
        go(wsb, ctrls=wsb_ctrls(0b000001)), [])
    chk("war wait-on-other-barrier fires",
        go(wsb, ctrls=wsb_ctrls(0b000010)), ["war"])
    # a re-allocation by the waiter itself only strengthens the wait
    chk("war re-alloc keeps counter ordering",
        go(wsb, ctrls=wsb_ctrls(0b000001, realloc=1)), [])
    print("selfcheck: %s" % ("ALL OK" if not fails
                             else "FAILURES: %s" % ", ".join(fails)))
    sys.exit(1 if fails else 0)


def parse_charges(spec):
    ch = dict(CHARGES)
    if spec:
        for kv in spec.split(","):
            k, v = kv.split("=")
            if k not in ch:
                raise SystemExit("unknown charge class %r (have %s)"
                                 % (k, sorted(ch)))
            ch[k] = int(v)
            if ch[k] < 0:
                # Dijkstra needs non-negative edge weights
                raise SystemExit("charge %s=%d: must be >= 0" % (k, ch[k]))
    return ch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--his", action="store_true",
                      help="audit NVIDIA's schedule (calibration)")
    mode.add_argument("--predicted", metavar="PKL",
                      help="audit our schedule from a stalls pickle "
                      "({(name, n): [stall,...]} or {name: [...]})")
    mode.add_argument("--selfcheck", action="store_true",
                      help="synthetic fire/clean probes")
    ap.add_argument("--chunk-dir",
                    default=os.path.join(DEFAULT_DATA, "chunks_lib_cusolver"))
    ap.add_argument("--kernels", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--floors", default=DEFAULT_FLOORS)
    ap.add_argument("--xedge", default=DEFAULT_XEDGE,
                    help="cross-edge evidence floors pickle ('none' or a "
                    "missing file disables relaxation -- fail-closed)")
    ap.add_argument("--learned", default=DEFAULT_LEARNED)
    ap.add_argument("--charges", default=None,
                    help="override edge charges, e.g. br=10,bsync=11")
    ap.add_argument("--out", default=None, help="result pickle path")
    ap.add_argument("--show", type=int, default=1,
                    help="example windows per idiom")
    args = ap.parse_args()
    os.nice(19)
    charges = parse_charges(args.charges)
    if args.selfcheck:
        run_selfcheck(args, charges)
        return
    sass_rw.load_learned(args.learned)
    run_dir(args, charges)


if __name__ == "__main__":
    main()
