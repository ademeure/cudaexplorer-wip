#!/usr/bin/env python3
"""Loop-carried dependency verifier: the conservative schedule checked around loop back edges.

Repair and under_forensics walk linearly and never see a value carried around
a loop's back edge. This emits the conservative schedule, finds single-block
loops and checks every carried RAW/WAW/WAR (c <= p, spaced t[c] + T_loop -
t[p]) against the repair floors. A site is flagged only below both the floor
and NVIDIA's own carried spacing there. The instruction itself counts as a
toucher, so an accumulator `FFMA R4, .., R4` carries x -> x at T_loop.

Usage: lc_verify.py --tables T --chunk-dir DIR --learned L [--conservative]
                    [--deps raw,waw,war | --raw-only]
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import predict_stall
import kernel_predict
import stall_laws
import silicon_rules
import sched_cache
import sched_pool
import stall_floors
import stall_loops
from analyze_deps import kind_of, refine_metas, war_reads
from mine_floors_strict import guard_reg_of

# floor source loaded in the parent: PairFloors (SAFEFIX=1) or the legacy
# floors_full_v10 dict
_MIND = None


def floor_for(mind, a, kindcls, psig, kind, csig, pfs=None, cfs=None,
              kr=None, clean=True):
    if isinstance(mind, predict_stall.PairFloors):
        if kindcls == "raw":
            return mind.raw(a, psig, kind, csig, pfs, kr, cfs, clean)
        m = mind.dep(kindcls, a, psig, csig, pfs, cfs, clean, kind=kind)
        # a loop edge charges the silicon law regardless of cover; the gate's
        # loop edges model cover, so this reports and gates nothing
        law = silicon_rules.dep_law(kindcls, a, psig, csig, kind)
        return law if law is not None and (m is None or law > m) else m
    if kindcls == "raw":
        v = stall_laws.bank_read_raise(
            mind["raw"].get((a, psig, kind, csig)), a, psig, kind, csig,
            (kr or "").endswith(".G"))
        # the silicon RAW law and full-sig floor, as PairFloors.raw charges them
        law = silicon_rules.raw_law(a, psig, csig, kind, None, pfs)
        return law if law is not None and (v is None or law > v) else v
    return stall_floors._dep_floor(mind, kindcls, a, psig, csig, kind)


def verify_chunk(job):
    chunk_path, learned, conservative, deps = job
    check_waw = "waw" in deps
    check_war = "war" in deps
    chunk = artifact_io.load_pickle(chunk_path)
    mind = _MIND
    cat = collections.Counter()
    examples = []
    for ki, k in enumerate(chunk):
        cat[("meta", "kern", "-")] += 1
        arch = k["arch"] or "?"
        tbl = sched_pool.get_tables(arch, conservative)
        a = tbl.arch
        inv = sched_cache.load_kernel_invariants(
            chunk_path, ki, chunk=chunk, learned=learned)
        # the scheduler's dependency view (a bank move reads its whole
        # predicate bank); refine_metas is idempotent
        metas = refine_metas(k["texts"], inv["metas"])
        ctrls, acts = inv["ctrls"], inv["acts"]
        fsigs = inv["fsigs"]
        fil = [stall_laws.is_train_filler(t) for t in k["texts"]]
        try:
            preds = kernel_predict.predict_kernel(tbl, k["addrs"], k["texts"],
                                                 k["his"],
                                                 _pre=(metas, ctrls, fil))
        except Exception:
            cat[("meta", "err", "-")] += 1  # budget-gated in main
            continue
        # single-block loops (inner branches staying in the body allowed)
        for h, b in stall_loops.iter_loop_bodies(
                metas, k["texts"], k["addrs"], allow_inner_within=True):
            body = range(h, b + 1)

            # relative issue times in the body, predicted and actual periods
            tp = [0] * (b - h + 1)
            ta = [0] * (b - h + 1)
            cum_p = cum_a = 0
            for off, x in enumerate(body):
                tp[off] = cum_p
                ta[off] = cum_a
                cum_p += preds[x]
                cum_a += acts[x]
            Tp = cum_p
            Ta = cum_a
            # a carried window crosses the back edge: mined tiers only
            body_clean = False

            # index the latest touchers once: RAW/WAW suppress writers already
            # seen this iteration, WAR does not suppress earlier readers
            writers, readers = {}, {}
            for x in body:
                for r in metas[x][1]:
                    writers[r] = x
                for r in war_reads(metas[x][0]):
                    readers[r] = x
            seen_writes = set()
            for off, x in enumerate(body):
                rd, wr, sk, root, barrier = metas[x]
                kinds = [("raw", rd, writers, 2)]
                if check_waw:
                    kinds.append(("waw", wr, writers, 2))
                if check_war:
                    kinds.append(("war", wr, readers, 3))
                for dep, regs, latest, scorefield in kinds:
                    for r in regs:
                        x2 = latest.get(r)
                        if (x2 is None or x2 < x or
                                (dep != "war" and r in seen_writes)):
                            continue
                        if ctrls[x2][scorefield] != 7:
                            continue  # the producer's scoreboard covers this edge
                        off2 = x2 - h
                        sp_pred = tp[off] + Tp - tp[off2]
                        sp_act = ta[off] + Ta - ta[off2]
                        kd = kind_of(r)
                        kr = kd
                        if dep == "raw" and kd in ("P", "UP"):
                            kr += (".G" if r == guard_reg_of(k["texts"][x])
                                   else ".D")
                        fl = floor_for(mind, a, dep, metas[x2][2], kd, sk,
                                       pfs=fsigs[x2], cfs=fsigs[x],
                                       kr=kr if dep == "raw" else None,
                                       clean=body_clean)
                        cat[("checked", dep, a)] += 1
                        if fl is not None and sp_pred < fl and sp_pred < sp_act:
                            cat[("HAZARD", dep, a)] += 1
                            if len(examples) < 12:
                                examples.append(
                                    f"{a} {k['name'][:30]} loop[{h}:{b}] "
                                    f"{dep.upper()} {metas[x2][3]}@{x2}->"
                                    f"{root}@{x} r={r} sp_pred={sp_pred} "
                                    f"floor={fl} sp_act={sp_act}")
                seen_writes.update(wr)
    return cat, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--learned", required=True)
    ap.add_argument("--conservative", action="store_true")
    # loop-carried kinds to check; RAW is always on
    ap.add_argument("--deps", default="raw,waw,war",
                    help="comma-separated subset of raw,waw,war "
                         "(raw is always checked; default: all three)")
    ap.add_argument("--raw-only", action="store_true",
                    help="legacy RAW-only behaviour (== --deps raw)")
    # COW-shared Tables (sched_pool): 12 workers fit ~50 GB
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    if args.raw_only:
        deps = ("raw",)
    else:
        sel = {d.strip().lower() for d in args.deps.split(",") if d.strip()}
        bad = sel - {"raw", "waw", "war"}
        if bad:
            ap.error(f"--deps: unknown kind(s) {sorted(bad)} "
                     "(choose from raw,waw,war)")
        deps = tuple(d for d in ("raw", "waw", "war")
                     if d in sel or d == "raw")

    args.workers = sched_pool.clamp_workers(args.workers)
    global _MIND
    if predict_stall.SAFEFIX:
        _MIND = predict_stall.PairFloors.load()
        print("lc_verify: SAFEFIX floor chain (bundle floors_full + "
              "floors_strict + unknown-pair fallback"
              + (" + calib overlay)" if _MIND.calib is not None else ")"),
              flush=True)
    else:
        from rsi_core import paths as rsi_paths
        ffp = os.path.join(rsi_paths.sched_data_dir(), "floors_full_v10.pkl")
        _MIND = artifact_io.load_pickle(ffp)
    # learned/pipes/Tables load once here, COW-inherited by the pool
    sched_pool.preload(args.tables, args.learned,
                       modes=(args.conservative,))
    sched_pool.freeze()

    chunks = artifact_io.paths(args.chunk_dir, ".pkl")
    if args.limit:
        chunks = chunks[: args.limit]
    jobs = [(c, args.learned, args.conservative, deps) for c in chunks]
    cat = collections.Counter()
    examples = []
    # fork: workers inherit _MIND and the tables as COW pages; a dead worker
    # fails the run instead of hanging it
    for c, ex in sched_pool.run_pool(verify_chunk, jobs, args.workers):
        cat.update(c)
        examples.extend(ex[: max(0, 12 - len(examples))])
    # counters keyed ("checked"/"HAZARD", kind, arch)
    archs = sorted({a for (t, kc, a) in cat if t == "checked"})
    print(f"\n=== loop-carried verification "
          f"({'conservative' if args.conservative else 'exact'}) "
          f"[deps: {','.join(deps)}] ===")
    total_hz = 0
    for a in archs:
        for kc in deps:
            chk = cat[("checked", kc, a)]
            hz = cat[("HAZARD", kc, a)]
            total_hz += hz
            print(f"  {a}: {chk} loop-carried {kc.upper()} deps checked, "
                  f"{hz} HAZARD ({100*hz/max(chk,1):.4f}%)")
    if total_hz:
        print(f"  *** {total_hz} loop-carried HAZARD(s) — investigate ***")
    for e in examples:
        print(f"    {e}")
    # swallowed per-kernel exceptions must never shrink the population silently
    nk = cat[("meta", "kern", "-")]
    ne = cat[("meta", "err", "-")]
    print(f"  kernels={nk}  err={ne} predict exceptions "
          f"({100*ne/max(nk,1):.4f}%)")
    if nk == 0:
        sys.exit("FAIL-OPEN GUARD: zero kernels checked — refusing to "
                 "exit 0.")
    if ne > 0.005 * nk:
        sys.exit(f"FAIL-OPEN GUARD: {ne}/{nk} kernels raised in predict "
                 f"(>0.5%) — the verified population was silently shrunk.")


if __name__ == "__main__":
    main()
