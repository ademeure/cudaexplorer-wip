#!/usr/bin/env python3
"""Classify every remaining under-prediction: does any hide a real hardware
hazard, or are they all compiler heuristics and placement choices?

An under is hazard-bound when issuing earlier would break a mined hardware
minimum (NVIDIA's tightest spacing for the pair), else it is binned: bimodal
cell, train placement, boundary or drain placement, compiler-version
dichotomy, or unexplained. The certificate rate is the share NVIDIA itself
schedules at our shorter distance. Floors come from predict_stall.PairFloors
(SAFEFIX=1, repair's chain). --nvidia instead walks NVIDIA's own schedule and
flags every dependency below the chain (target: 0 flags).

Usage:
  under_forensics.py --tables T.json --chunk-dir DIR --learned L.json
                     [--deps deps_all_v4.pkl] [--workers 20] [--limit N]
                     [--nvidia] [--no-calib]
"""

import argparse
import collections
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import predict_stall
import kernel_predict
import stall_laws
from analyze_deps import block_leaders, classify_cached, decode_ctrl, kind_of
from stall_laws import war_kind
from mine_floors_strict import MAX_D, full_sig, guard_only_reg, guard_reg_of
from stall_floors import _dep_floor, _raw_floor  # pooled + the silicon laws


EXC_BUDGET = 0.005  # the share of kernels allowed to raise
_MIND = None  # floor source, parent-loaded and fork-COW-inherited
_BIMODAL = None  # optional bimodal-cell map, same lifecycle


def build_mindist(deps_path):
    """Corpus-wide MINIMUM dependency distances (hardware-accepted spacing)."""
    st = artifact_io.load_pickle(deps_path)
    mind = {}
    for key, _c in st.raw.items():
        if len(key) == 5:
            arch, pk, kind, ck, D = key
        else:
            arch, pk, ck, D = key
            kind = "R"
        k2 = (arch, pk, kind, ck)
        if k2 not in mind or D < mind[k2]:
            mind[k2] = D
    waw = {}
    for (arch, pk, ck, D), _c in st.waw.items():
        k2 = (arch, pk, ck)
        if k2 not in waw or D < waw[k2]:
            waw[k2] = D
    war = {}
    for (arch, pk, ck, D), _c in st.war.items():
        k2 = (arch, pk, ck)
        if k2 not in war or D < war[k2]:
            war[k2] = D
    return {"raw": mind, "waw": waw, "war": war}


def _role_kind(kd, r, guard):
    if kd == "R" or kd == "UR":
        return kd
    return kd + (".G" if r == guard else ".D")


def _calib_kernel(chain, a, k, metas, fsigs, gds, cat, calib, examples, gonly=None):
    """--nvidia walk of NVIDIA's own timeline under the miner's clean-window
    conventions: flag each dependency spaced below the chain and accumulate
    (count, min spacing, chain floor) per strict key into ``calib``.  ``gonly``:
    each row's guard-only register (guard_only_reg), whose WAR is the guard-read
    kind (stall_laws.war_kind), as in the verifier and the repair."""
    if gonly is None:
        gonly = [guard_only_reg(t) for t in k["texts"]]
    texts, addrs = k["texts"], k["addrs"]
    n = len(texts)
    leaders = block_leaders(texts, metas, addrs)
    clock = 0
    last_w = {}  # reg -> (clock, sig_key, full_sig, clean)
    last_r = {}  # reg -> (clock, sig_key, full_sig, clean, the reader's guard-only reg)

    def _flag(cls, key, D, fl, root, i):
        e = calib.get(key)
        if e is None:
            calib[key] = [1, D, fl]
        else:
            e[0] += 1
            if D < e[1]:
                e[1] = D
        cat[(a, "NVIDIA-FLAG", cls)] += 1
        if len(examples[(a, "NVIDIA-FLAG")]) < 12:
            examples[(a, "NVIDIA-FLAG")].append(
                f"{k['name'][:36]}@{addrs[i]:#x} {cls} {key} "
                f"D={D} floor={fl} cons={root}")

    for i in range(n):
        if i in leaders:
            last_w.clear()
            last_r.clear()
        stall, _y, wrtdb, readb, watdb, _ru = decode_ctrl(k["his"][i])
        reads, writes, sk, root, barrier = metas[i]
        fs = fsigs[i]
        dirty_here = watdb != 0 or wrtdb != 7 or readb != 7
        if watdb == 0:  # consumer carries no wait (miner convention)
            for r in reads:
                lw = last_w.get(r)
                if lw is not None and lw[3]:
                    D = clock - lw[0]
                    if 0 < D <= MAX_D:
                        kd = kind_of(r)
                        kr = _role_kind(kd, r, gds[i])
                        fl = chain.raw(a, lw[1], kd, sk, lw[2], kr, fs)
                        if D < fl:
                            _flag("raw", ("raw", a, lw[2], kr, fs),
                                  D, fl, root, i)
            for r in writes:
                lw = last_w.get(r)
                if lw is not None and lw[3]:
                    D = clock - lw[0]
                    if 0 < D <= MAX_D:
                        fl = chain.dep("waw", a, lw[1], sk, lw[2], fs,
                                       kind=kind_of(r))
                        if D < fl:
                            _flag("waw", ("waw", a, lw[2], fs),
                                  D, fl, root, i)
                lr = last_r.get(r)
                if lr is not None and lr[3]:
                    D = clock - lr[0]
                    if 0 < D <= MAX_D:
                        fl = chain.dep("war", a, lr[1], sk, lr[2], fs,
                                       kind=war_kind(kind_of(r), r, lr[4]))
                        if D < fl:
                            _flag("war", ("war", a, lr[2], fs),
                                  D, fl, root, i)
        if barrier:
            last_w.clear()
            last_r.clear()
        if dirty_here:
            for d_ in (last_w, last_r):
                for r in d_:
                    e = d_[r]
                    if e[3]:
                        d_[r] = e[:3] + (False,) + e[4:]
        if wrtdb == 7 and readb == 7:
            for r in writes:
                last_w[r] = (clock, sk, fs, True)
        if readb == 7:
            for r in reads:
                last_r[r] = (clock, sk, fs, True, gonly[i])
        clock += stall


def analyze_chunk(job):
    chunk_path, tables_path, conservative, nvidia = job
    chunk = artifact_io.load_pickle(chunk_path)
    mind = _MIND
    chain = mind if isinstance(mind, predict_stall.PairFloors) else None
    bimodal = _BIMODAL

    cat = collections.Counter()
    examples = collections.defaultdict(list)
    calib = {}
    n_kern = n_err = 0

    for k in chunk:
        n_kern += 1
        arch = k["arch"] or "?"
        tbl = kernel_predict.tables_for(tables_path, arch, conservative)
        a = tbl.arch
        n = len(k["texts"])
        metas = [classify_cached(t) for t in k["texts"]]
        fsigs = [full_sig(t) for t in k["texts"]]
        if chain is not None:
            gds = [guard_reg_of(t) for t in k["texts"]]
        gonly = [guard_only_reg(t) for t in k["texts"]]
        if nvidia:
            _calib_kernel(chain, a, k, metas, fsigs, gds, cat, calib,
                          examples, gonly)
            continue
        try:
            preds = kernel_predict.predict_kernel(tbl, k["addrs"], k["texts"],
                                                 k["his"])
        except Exception:
            n_err += 1  # counted; budget-gated in main
            continue
        acts = [(h >> 41) & 0xF for h in k["his"]]

        # Pass 1: walk our schedule against the full PairFloors chain. A site
        # is unsafe only when our spacing is below both the floor and
        # NVIDIA's own spacing at this exact site.
        t_ours = 0
        t_act = 0
        last_w = {}
        last_r = {}
        viol_at = {}
        leaders = block_leaders(k["texts"], metas, k["addrs"]) \
            if chain is not None else set()
        for i in range(n):
            reads, writes, sk, root, barrier = metas[i]
            _s, yld, wrtdb, readb, watdb, _r = decode_ctrl(k["his"][i])
            # the clean-window bit gates the chain's unknown-pair tier, as in repair
            cw0 = chain is not None and watdb == 0
            if i in leaders:
                # a cross-leader window is outside the fallback's evidence
                for d_ in (last_w, last_r):
                    for r2 in d_:
                        e = d_[r2]
                        if e[5]:
                            d_[r2] = e[:5] + (False,) + e[6:]
            for r in reads:
                lw = last_w.get(r)
                if lw is not None and lw[2] == 7:
                    d = t_ours - lw[0]
                    da = t_act - lw[3]
                    if chain is not None:
                        kd = kind_of(r)
                        hw_min = chain.raw(a, lw[1], kd, sk, lw[4],
                                           _role_kind(kd, r, gds[i]),
                                           fsigs[i], cw0 and lw[5])
                    else:
                        hw_min = _raw_floor(mind, a, lw[1], kind_of(r), sk,
                                            None, lw[4])
                    if hw_min is not None and d < hw_min and d < da:
                        viol_at[i] = ("raw", lw[1], r, d, hw_min, da)
            for r in writes:
                lw = last_w.get(r)
                if lw is not None and lw[2] == 7 and i not in viol_at:
                    d = t_ours - lw[0]
                    da = t_act - lw[3]
                    if chain is not None:
                        hw_min = chain.dep("waw", a, lw[1], sk, lw[4],
                                           fsigs[i], cw0 and lw[5],
                                           kind=kind_of(r))
                    else:
                        hw_min = _dep_floor(mind, "waw", a, lw[1], sk, kind_of(r))
                    if hw_min is not None and d < hw_min and d < da:
                        viol_at[i] = ("waw", lw[1], r, d, hw_min, da)
                lr = last_r.get(r)
                if lr is not None and lr[2] == 7 and i not in viol_at:
                    d = t_ours - lr[0]
                    da = t_act - lr[3]
                    if chain is not None:
                        hw_min = chain.dep("war", a, lr[1], sk, lr[4],
                                           fsigs[i], cw0 and lr[5],
                                           kind=war_kind(kind_of(r), r, lr[6]))
                    else:
                        hw_min = _dep_floor(mind, "war", a, lr[1], sk, kind_of(r))
                    if hw_min is not None and d < hw_min and d < da:
                        viol_at[i] = ("war", lr[1], r, d, hw_min, da)
            if barrier:
                last_w.clear()
                last_r.clear()
            if chain is not None and (watdb != 0 or wrtdb != 7 or
                                      readb != 7):
                # a wait or alloc dirties every tracked window (fallback tier only)
                for d_ in (last_w, last_r):
                    for r2 in d_:
                        e = d_[r2]
                        if e[5]:
                            d_[r2] = e[:5] + (False,) + e[6:]
            fs_i = fsigs[i]
            cl_w = wrtdb == 7 and readb == 7
            cl_r = readb == 7
            for r in writes:
                last_w[r] = (t_ours, sk, wrtdb, t_act, fs_i, cl_w)
            for r in reads:
                last_r[r] = (t_ours, sk, readb, t_act, fs_i, cl_r, gonly[i])
            t_ours += preds[i]
            t_act += acts[i]

        # Pass 2: categorize each under-prediction
        for i in range(n):
            reads, writes, sk, root, barrier = metas[i]
            stall_p, act = preds[i], acts[i]
            if stall_p >= act:
                continue
            # a violation shows at the consumer: attribute it to the nearest under at or before
            viol = viol_at.get(i + 1) or viol_at.get(i)
            if viol:
                cat[(a, "HAZARD-RISK", root)] += 1
                if len(examples[(a, "HAZARD-RISK")]) < 8:
                    examples[(a, "HAZARD-RISK")].append(
                        f"{k['name'][:36]}@{k['addrs'][i]:#x} {root} "
                        f"pred={stall_p} act={act} {viol}")
            elif bimodal and bimodal.get((a, root, stall_p, act), 0) > 0:
                cat[(a, "bimodal-cell", root)] += 1
            elif root in ("NOP",) or stall_laws.is_train_filler(
                    k["texts"][i]):
                cat[(a, "train/pad-placement", root)] += 1
            else:
                cat[(a, "heuristic-no-hazard", root)] += 1

    return cat, examples, calib, n_kern, n_err


def main():
    global _MIND, _BIMODAL

    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--learned", required=True)
    from rsi_core import paths as rsi_paths
    ap.add_argument("--deps", default=os.path.join(
        rsi_paths.sched_data_dir(), "deps_all_v4.pkl"))
    ap.add_argument("--miss", default=None,
                    help="miss pickle for bimodal-cell detection")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conservative", action="store_true")
    ap.add_argument("--nvidia", action="store_true",
                    help="calibration: check NVIDIA's OWN schedules "
                         "against the floor chain (clean-window walk, no "
                         "prediction); target 0 flags")
    ap.add_argument("--no-calib", action="store_true",
                    help="ignore the floors_calib overlay")
    args = ap.parse_args()

    if predict_stall.SAFEFIX:
        mind = predict_stall.PairFloors.load(
            calib="/nonexistent-no-calib" if args.no_calib else None)
        print("using SAFEFIX floor chain: bundle floors_full + "
              "floors_strict + unknown-pair fallback"
              + (" + calib overlay" if mind.calib is not None else ""),
              flush=True)
    else:
        if args.nvidia:
            ap.error("--nvidia calibration requires SAFEFIX=1 (the chain)")
        from rsi_core import paths as rsi_paths
        ffp = os.path.join(rsi_paths.sched_data_dir(), "floors_full_v10.pkl")
        if artifact_io.exists(ffp):
            print("using supported floors (floors_full_v10.pkl)", flush=True)
            mind = artifact_io.load_pickle(ffp)
        else:
            print("building hardware-minimum tables from mined corpus...",
                  flush=True)
            mind = build_mindist(args.deps)
    _MIND = mind
    _BIMODAL = None

    if args.miss:
        # a cell is bimodal when NVIDIA emits our predicted value for the same
        # (arch, root) elsewhere
        miss = artifact_io.load_pickle(args.miss)
        exact_cells = collections.Counter()
        for (arch, kind, root, pred, act), c in miss.items():
            if kind == "P":
                exact_cells[(arch, root, pred)] += c
        bimodal = {}
        for (arch, kind, root, pred, act), c in miss.items():
            if kind != "U":
                continue
            if exact_cells.get((arch, root, pred), 0) > 10 * c or \
                    exact_cells.get((arch, root, pred), 0) > 100:
                bimodal[(arch, root, pred, act)] = 1
        _BIMODAL = bimodal

    import sched_pool
    chunks = artifact_io.paths(args.chunk_dir, ".pkl")
    if args.limit:
        chunks = chunks[: args.limit]
    jobs = [(c, args.tables, args.conservative, args.nvidia)
            for c in chunks]

    cat = collections.Counter()
    examples = collections.defaultdict(list)
    calib = {}
    kern_total = err_total = 0
    # fork, not 3.14's forkserver: workers inherit the floor chain as COW pages
    with get_context("fork").Pool(args.workers,
                                  initializer=sched_pool.worker_init,
                                  initargs=(args.learned,)) as pool:
        for i, (c, ex, cb, nk, ne) in enumerate(
                pool.imap_unordered(analyze_chunk, jobs)):
            kern_total += nk
            err_total += ne
            cat.update(c)
            for kk, v in ex.items():
                examples[kk].extend(v[: max(0, 8 - len(examples[kk]))])
            for kk, (cnt, mn, fl) in cb.items():
                e = calib.get(kk)
                if e is None:
                    calib[kk] = [cnt, mn, fl]
                else:
                    e[0] += cnt
                    if mn < e[1]:
                        e[1] = mn
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(jobs)}", flush=True)

    # a predictor that raises must never shrink the population silently
    print(f"kernels: err={err_total}/{kern_total}", flush=True)
    if kern_total == 0 or err_total > EXC_BUDGET * kern_total:
        sys.exit(f"{err_total} of {kern_total} kernels raised (budget "
                 f"{100 * EXC_BUDGET:.2f}%): investigate before trusting this run")

    if args.nvidia:
        tot = sum(c for (_a, c_, _r), c in cat.items()
                  if c_ == "NVIDIA-FLAG")
        print(f"\n===== NVIDIA calibration walk: {tot} flags, "
              f"{len(calib)} keys =====")
        for (a_, c_, r_), c in sorted(cat.items()):
            print(f"  {a_} {c_} {r_}: {c}")
        for kk, v in examples.items():
            print(f"\nexamples {kk}:")
            for e in v:
                print(f"  {e}")
        return

    archs = sorted({a for (a, _c, _r) in cat})
    print("\n===== UNDER-prediction forensics =====")
    for a in archs:
        tot = sum(c for (aa, _c, _r), c in cat.items() if aa == a)
        print(f"\n{a}: {tot} unders")
        bycat = collections.Counter()
        for (aa, c_, r_), c in cat.items():
            if aa == a:
                bycat[c_] += c
        for c_, c in bycat.most_common():
            print(f"  {c_:24s} {c:8d} ({100*c/tot:.1f}%)")
        hz = [(r_, c) for (aa, c_, r_), c in cat.items()
              if aa == a and c_ == "HAZARD-RISK"]
        hz.sort(key=lambda x: -x[1])
        for r_, c in hz[:8]:
            print(f"    hazard-risk root: {r_:14s} {c}")
    for kk, v in examples.items():
        if kk[1] == "HAZARD-RISK":
            print(f"\nexamples {kk}:")
            for e in v:
                print(f"  {e}")


if __name__ == "__main__":
    main()
