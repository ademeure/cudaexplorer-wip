#!/usr/bin/env python3
"""Non-monotonic lift-hole audit for predicted stall schedules.

Why it gates: a lift that raises an intermediate row's stall can push an
uncovered edge's total spacing onto a value NVIDIA never emits for that pair,
and silicon evidence covers few pairs while some floors sit at the boundary
with zero margin.

Stages: mine builds per-(arch, class, reg kind, producer sig, consumer sig)
issue-spacing histograms of NVIDIA's scoreboard-uncovered edges over the
mineable corpus. audit runs the predictor and, for each lifted row, flags every
uncovered edge across it (<= 32-row window) whose spacing has no support while
NVIDIA's has some, triaged as above-max (benign over-stall), comb-* (support
within 2 cycles on both sides: the hole shape) or gap-* (a wider pinch);
-low means spacing <= 16, -tail the sparse zone. report re-prints a flags pkl.

Keys are analyze_deps.sig_key, the predictor's latency-table granularity: the
full opcode fragments support into false flags, the bare root pools widths
with different latencies into false support. Edges are extracted as
analyze_deps.analyze_kernel does (an edge whose producer barrier is waited by
the consumer is scoreboard-ordered and skipped), and since the predictor
changes only stall bits, coverage is the same on both schedules.

Usage (standing gate):
  audit_lift_holes.py mine --chunk-dir POOL [--chunk-dir POOL2 ...] [--out pair_hist.pkl]
  audit_lift_holes.py audit --set NAME=POOL \
      [--set NAME2=POOL2] [--hist pair_hist.pkl] --out flags.pkl \
      [--workers 2] [--exact] [--min-pair-n 20] [--top 20]
  audit_lift_holes.py report --flags flags.pkl [--top 20]
"""

import argparse
import bisect
import collections
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import analyze_deps
import predict_stall
import kernel_predict  # patches sass_rw.load_learned (F32x2 purge)
import sched_pool
from analyze_deps import (
    classify_cached, decode_ctrl, DEFAULT_PIPES, block_leaders,
)
from mine_floors_strict import kind_of, full_sig, guard_reg_of
from stall_knobs import ARCH_ALIAS
from analyze_deps import pipe_of

# Producer pipes whose latency can exceed the flat unknown-pair caps (16/15/8),
# the only classes a cap can under-serve (pipes.json via sched_pool).
HILAT_PIPES = frozenset(("pipe_tensor", "pipe_fp64", "pipe_xu"))

WINDOW = 32  # max producer->consumer distance in instructions
CAP = 64  # spacing histogram cap in issue cycles; key -1 = overflow
SHAPES = ("comb-low", "comb-tail", "gap-low", "gap-tail", "above-max")
from rsi_core import paths as rsi_paths  # noqa: E402
DEFAULT_DATA = rsi_paths.sched_data_dir()
DEFAULT_LEARNED = os.path.join(DEFAULT_DATA, "learned_rw_v3.json")
DEFAULT_TABLES = os.path.join(
    DEFAULT_DATA, os.environ.get("SASS_SCHED_TABLES", "tables_v10.json"))
DEFAULT_HIST = "pair_hist.pkl"


def _trim_cls_cache(limit=1_500_000):
    # classify_cached's module cache is unbounded; cap worker RSS
    if len(analyze_deps.cls_cache) > limit:
        analyze_deps.cls_cache.clear()


def kernel_edges(texts, metas, his, addrs):
    """Scoreboard-uncovered dep edges {(p, c, cls, kind)} with c - p <= WINDOW.

    kind is the consumer's register class for raw, '-' otherwise. The
    consumer's watdb applies before its own reads and writes (analyze_deps).
    """
    n = len(texts)
    leaders = block_leaders(texts, metas, addrs)

    edges = set()
    last_w = {}  # reg -> (idx, bar, gen-at-alloc)
    last_r = {}
    bar_gen = [0] * 6
    waited_gen = [0] * 6
    for i in range(n):
        if i in leaders:
            last_w.clear()
            last_r.clear()
            bar_gen = [0] * 6
            waited_gen = [0] * 6
        _st, _y, wrtdb, readb, watdb, _ru = decode_ctrl(his[i])
        reads, writes, _sk, _root, barrier = metas[i]
        if watdb:
            for b in range(6):
                if watdb & (1 << b):
                    waited_gen[b] = bar_gen[b]
        for r in reads:
            lw = last_w.get(r)
            if lw is not None and i - lw[0] <= WINDOW and (
                    lw[1] == 7 or waited_gen[lw[1]] < lw[2]):
                edges.add((lw[0], i, "raw", kind_of(r)))
        for r in writes:
            lw = last_w.get(r)
            if lw is not None and i - lw[0] <= WINDOW and (
                    lw[1] == 7 or waited_gen[lw[1]] < lw[2]):
                edges.add((lw[0], i, "waw", "-"))
            lr = last_r.get(r)
            if lr is not None and i - lr[0] <= WINDOW and (
                    lr[1] == 7 or waited_gen[lr[1]] < lr[2]):
                edges.add((lr[0], i, "war", "-"))
        if wrtdb != 7:
            bar_gen[wrtdb] += 1
        if readb != 7:
            bar_gen[readb] += 1
        if barrier:
            last_w.clear()
            last_r.clear()
        else:
            for r in writes:
                last_w[r] = (i, wrtdb,
                             bar_gen[wrtdb] if wrtdb != 7 else 0)
            for r in reads:
                last_r[r] = (i, readb,
                             bar_gen[readb] if readb != 7 else 0)
    return edges


def edge_shape(h, us):
    """Triage an unsupported spacing ``us`` against the pair histogram: comb
    (pinched between observed neighbours <= 2 cycles away), gap (a wider
    pinch, more like a bimodal convention) or above-max (no support above).
    """
    below = above = None
    for d in h:
        if 0 <= d < us:
            if below is None or d > below:
                below = d
        elif d > us:
            if above is None or d < above:
                above = d
    if above is None and not h.get(-1, 0):
        return "above-max"
    comb = (below is not None and us - below <= 2
            and above is not None and above - us <= 2)
    return ("comb-" if comb else "gap-") + ("low" if us <= 16 else "tail")


def mine_chunk(path):
    chunk = artifact_io.load_pickle(path)
    hist = collections.defaultdict(collections.Counter)
    n_inst = n_kern = 0
    for k in chunk:
        arch = ARCH_ALIAS.get(k["arch"], k["arch"]) or "?"
        texts, his, addrs = k["texts"], k["his"], k["addrs"]
        try:
            metas = [classify_cached(t) for t in texts]
            edges = kernel_edges(texts, metas, his, addrs)
        except Exception:
            continue
        pre = [0] * (len(texts) + 1)
        for i, hi in enumerate(his):
            pre[i + 1] = pre[i] + ((hi >> 41) & 0xF)
        for p, c, cls, kind in edges:
            d = pre[c] - pre[p]
            key = (arch, cls, kind, metas[p][2], metas[c][2])
            hist[key][d if d <= CAP else -1] += 1
        n_inst += len(texts)
        n_kern += 1
    _trim_cls_cache()
    return {k: dict(v) for k, v in hist.items()}, n_inst, n_kern


def cmd_mine(args):
    chunks = []
    for d in args.chunk_dir:
        chunks += artifact_io.paths(d, ".pkl")
    print(f"mining {len(chunks)} chunks from {len(args.chunk_dir)} dirs",
          flush=True)
    hist = collections.defaultdict(collections.Counter)
    n_inst = n_kern = 0
    with get_context("fork").Pool(args.workers, initializer=sched_pool.worker_init,
              initargs=(args.learned, args.pipes)) as pool:
        for i, (h, ni, nk) in enumerate(pool.imap_unordered(mine_chunk,
                                                            chunks)):
            for key, c in h.items():
                hist[key].update(c)
            n_inst += ni
            n_kern += nk
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(chunks)} ({n_inst/1e6:.1f}M inst, "
                      f"{len(hist)} pair keys)", flush=True)
    out = {"hist": {k: dict(v) for k, v in hist.items()},
           "window": WINDOW, "cap": CAP, "n_inst": n_inst,
           "n_kernels": n_kern, "chunk_dirs": args.chunk_dir,
           "learned": args.learned}
    artifact_io.dump_pickle_atomic(out, args.out)
    print(f"wrote {args.out}: {n_inst/1e6:.1f}M inst, {n_kern} kernels, "
          f"{len(hist)} pair keys")


# Caps audit: a clean-window dep bound by the flat or class cap can
# under-serve the hardware only with a high-latency producer. The walk mirrors
# mine_floors_strict's clean-window semantics.

_PFL = None


def _cap_init(learned, pipes, ff, fs):
    sched_pool.worker_init(learned, pipes)
    global _PFL
    _PFL = predict_stall.PairFloors.load(ff, fs, None)


def cap_audit_kernel(arch, texts, metas, his, addrs):
    """Yield (cls, kind, prod_root, prod_pipe, prod_idx, cons_idx) for every
    clean-window uncovered dep bound by the cap tier with a HILAT producer."""
    n = len(texts)
    leaders = block_leaders(texts, metas, addrs)
    fsigs = [full_sig(t) for t in texts]
    # reg -> (idx, sk, fs, clean): barrier-free producer, no wait between
    last_w = {}
    last_r = {}
    for i in range(n):
        if i in leaders:
            last_w.clear()
            last_r.clear()
        _st, _y, wrtdb, readb, watdb, _ru = decode_ctrl(his[i])
        reads, writes, sk, root, barrier = metas[i]
        fs_c = fsigs[i]
        dirty_here = watdb != 0 or wrtdb != 7 or readb != 7
        if watdb == 0:
            g = None
            for r in reads:
                lw = last_w.get(r)
                if lw is not None and lw[3]:
                    kind = kind_of(r)
                    kr = kind
                    if kind in ("P", "UP"):
                        if g is None:
                            g = guard_reg_of(texts[i]) or ""
                        kr = kind + (".G" if r == g else ".D")
                    if _PFL.flatcap_bound("raw", arch, lw[1], kind, sk,
                                          lw[2], kr, fs_c):
                        pp = pipe_of(lw[4])
                        if pp in HILAT_PIPES:
                            yield ("raw", kr, lw[4], pp, lw[5], i)
            for r in writes:
                lw = last_w.get(r)
                if lw is not None and lw[3]:
                    if _PFL.flatcap_bound("waw", arch, lw[1], "-", sk,
                                          lw[2], "-", fs_c):
                        pp = pipe_of(lw[4])
                        if pp in HILAT_PIPES:
                            yield ("waw", "-", lw[4], pp, lw[5], i)
                lr = last_r.get(r)
                if lr is not None and lr[3]:
                    if _PFL.flatcap_bound("war", arch, lr[1], "-", sk,
                                          lr[2], "-", fs_c):
                        pp = pipe_of(lr[4])
                        if pp in HILAT_PIPES:
                            yield ("war", "-", lr[4], pp, lr[5], i)
        if barrier:
            last_w.clear()
            last_r.clear()
        if dirty_here:
            for d in (last_w, last_r):
                for r in d:
                    e = d[r]
                    if e[3]:
                        d[r] = (e[0], e[1], e[2], False, e[4], e[5])
        if wrtdb == 7 and readb == 7:
            for r in writes:
                last_w[r] = (i, sk, fs_c, True, root, i)
        if readb == 7:
            for r in reads:
                last_r[r] = (i, sk, fs_c, True, root, i)


def caps_chunk(path):
    chunk = artifact_io.load_pickle(path)
    flagged = collections.Counter()  # (arch, cls, kind, prod_root, pipe)
    examples = collections.defaultdict(list)
    n_inst = n_flag = 0
    for k in chunk:
        arch = ARCH_ALIAS.get(k["arch"], k["arch"]) or "?"
        texts, his, addrs = k["texts"], k["his"], k["addrs"]
        try:
            metas = [classify_cached(t) for t in texts]
            hits = list(cap_audit_kernel(arch, texts, metas, his, addrs))
        except Exception:
            continue
        for cls, kind, proot, pipe, p, c in hits:
            fk = (arch, cls, kind, proot, pipe)
            flagged[fk] += 1
            n_flag += 1
            if len(examples[fk]) < 4:
                examples[fk].append({
                    "kernel": k["name"][:80], "edge": (p, c),
                    "p_text": texts[p][:100], "c_text": texts[c][:100]})
        n_inst += len(texts)
    _trim_cls_cache()
    return dict(flagged), dict(examples), n_inst


def cmd_caps(args):
    chunks = []
    for spec in args.set:
        d = os.path.expanduser(spec.split("=", 1)[-1])
        chunks += artifact_io.paths(d, ".pkl")
    print(f"cap-audit {len(chunks)} chunks  floors_full={args.floors_full} "
          f"floors_strict={args.floors_strict}", flush=True)
    flagged = collections.Counter()
    examples = collections.defaultdict(list)
    n_inst = n_flag = 0
    with get_context("fork").Pool(args.workers, initializer=_cap_init,
              initargs=(args.learned, args.pipes, args.floors_full,
                        args.floors_strict)) as pool:
        for i, (fl, ex, ni) in enumerate(
                pool.imap_unordered(caps_chunk, chunks)):
            for fk, c in fl.items():
                flagged[fk] += c
                n_flag += c
            for fk, es in ex.items():
                examples[fk] += es[:max(0, 8 - len(examples[fk]))]
            n_inst += ni
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(chunks)} ({n_inst/1e6:.1f}M inst, "
                      f"flat-cap hilat flags={n_flag})", flush=True)
    res = {"flagged": dict(flagged), "examples": dict(examples),
           "n_inst": n_inst, "floors_full": args.floors_full,
           "floors_strict": args.floors_strict, "sets": args.set}
    if args.out:
        artifact_io.dump_pickle_atomic(res, args.out)
        print(f"wrote {args.out}")
    print_caps_report(res, args.top)


def print_caps_report(res, top):
    flagged = collections.Counter(res["flagged"])
    n_flag = sum(flagged.values())
    fpm = 1e6 * n_flag / max(res["n_inst"], 1)
    print(f"\nB1 FLAT-CAP-BOUND HIGH-LATENCY producer sites: {n_flag} "
          f"({res['n_inst']/1e6:.1f}M inst, {fpm:.3f}/M)")
    print("  (binding floor = the structural 16/15/8 cap tier; producer "
          "pipe in tensor/fp64/xu — the only cap under-serve surface)")
    if not n_flag:
        print("  none — every high-latency clean-window unknown pair is "
              "mined-tier bound (no cap under-serve surface).")
        return
    print(f"\ntop {top} (arch cls kind pipe prod_root  count):")
    for (arch, cls, kind, proot, pipe), cnt in flagged.most_common(top):
        print(f"[{cnt:8d}] {arch} {cls} {kind:5s} {pipe:11s} {proot}")
        for e in res["examples"].get((arch, cls, kind, proot, pipe), [])[:1]:
            print(f"           e.g. {e['kernel'][:48]} edge={e['edge']}")
            print(f"           P: {e['p_text']}")
            print(f"           C: {e['c_text']}")


_HIST = None
_TBLS = {}
_CFG = {}


def _audit_init(learned, pipes, hist_path, tables_path, conservative,
                min_pair_n, min_nv_sup):
    sched_pool.worker_init(learned, pipes)
    global _HIST
    _HIST = artifact_io.load_pickle(hist_path)["hist"]
    _CFG.update(tables=tables_path, cons=conservative,
                min_pair_n=min_pair_n, min_nv_sup=min_nv_sup)


def audit_chunk(job):
    chunk_path, ds = job
    chunk = artifact_io.load_pickle(chunk_path)
    st = collections.Counter()
    pair_n = collections.Counter()  # pairkey -> flags
    pair_shape = collections.Counter()  # (pairkey, shape) -> flags
    trans = collections.defaultdict(collections.Counter)  # pk -> (nv, our)
    examples = collections.defaultdict(list)
    for k in chunk:
        arch = ARCH_ALIAS.get(k["arch"], k["arch"]) or "?"
        texts, his, addrs = k["texts"], k["his"], k["addrs"]
        n = len(texts)
        tbl = _TBLS.get(arch)
        if tbl is None:
            tbl = predict_stall.Tables(_CFG["tables"], arch, _CFG["cons"])
            _TBLS[arch] = tbl
        try:
            preds = kernel_predict.predict_kernel(tbl, addrs, texts, his)
            metas = [classify_cached(t) for t in texts]
        except Exception:
            st[(ds, "kern_err")] += 1
            continue
        acts = [(hi >> 41) & 0xF for hi in his]
        st[(ds, "n_inst")] += n
        st[(ds, "n_kern")] += 1
        lifted = [i for i in range(n) if preds[i] > acts[i]]
        st[(ds, "n_lifted")] += len(lifted)
        if not lifted:
            continue
        edges = kernel_edges(texts, metas, his, addrs)
        pre_nv = [0] * (n + 1)
        pre_us = [0] * (n + 1)
        for i in range(n):
            pre_nv[i + 1] = pre_nv[i] + acts[i]
            pre_us[i + 1] = pre_us[i] + preds[i]
        for p, c, cls, kind in edges:
            j = bisect.bisect_right(lifted, p)  # a lifted i with p < i < c?
            if j >= len(lifted) or lifted[j] >= c:
                continue
            st[(ds, "n_span")] += 1
            nv = pre_nv[c] - pre_nv[p]
            us = pre_us[c] - pre_us[p]
            if us == nv:
                continue
            st[(ds, "n_span_moved")] += 1
            pk = (arch, cls, kind, metas[p][2], metas[c][2])
            h = _HIST.get(pk)
            if h is None:
                st[(ds, "skip_no_hist")] += 1
                continue
            tot = sum(h.values())
            if tot < _CFG["min_pair_n"]:
                st[(ds, "skip_thin_hist")] += 1
                continue
            if us > CAP:
                st[(ds, "skip_over_cap")] += 1
                continue
            if h.get(us, 0) > 0:
                continue  # NVIDIA supports our spacing
            nv_sup = h.get(nv, 0) if nv <= CAP else h.get(-1, 0)
            if nv_sup < _CFG["min_nv_sup"]:
                st[(ds, "skip_nv_nosup")] += 1
                continue
            shape = edge_shape(h, us)
            st[(ds, "flags")] += 1
            st[(ds, f"flags_{shape}")] += 1
            pair_n[pk] += 1
            pair_shape[(pk, shape)] += 1
            trans[pk][(nv, us, shape)] += 1
            if len(examples[pk]) < 6:
                neigh = {d: h.get(d, 0)
                         for d in range(max(0, us - 3), us + 4)}
                examples[pk].append({
                    "ds": ds, "kernel": k["name"][:80], "arch": arch,
                    "edge": (p, c, cls, kind), "nv": nv, "our": us,
                    "nv_sup": nv_sup, "shape": shape, "neigh": neigh,
                    "hist_total": tot, "hist_over_cap": h.get(-1, 0),
                    "lifted_in": lifted[j:bisect.bisect_left(lifted, c)][:8],
                    "p_text": texts[p][:100], "c_text": texts[c][:100],
                })
    _trim_cls_cache()
    return (st, pair_n, pair_shape,
            {k: dict(v) for k, v in trans.items()}, dict(examples))


def print_report(res, top):
    st = res["stats"]
    sets = sorted({d for (d, _f) in st})
    cols = [("n_kern", "n_kern"), ("n_inst", "n_inst"),
            ("lifted", "n_lifted"), ("span", "n_span"),
            ("flags", "flags")] + [(s, f"flags_{s}") for s in SHAPES]
    print(f"\n{'set':14s} " + " ".join(f"{l:>11s}" for l, _ in cols)
          + f" {'flags/M':>9s}")
    tot = collections.Counter()
    for d in sets:
        for _l, c in cols:
            tot[c] += st[(d, c)]
        fpm = 1e6 * st[(d, 'flags')] / max(st[(d, 'n_inst')], 1)
        print(f"{d:14s} " + " ".join(f"{st[(d, c)]:11d}" for _l, c in cols)
              + f" {fpm:9.2f}")
    fpm = 1e6 * tot['flags'] / max(tot['n_inst'], 1)
    print(f"{'TOTAL':14s} " + " ".join(f"{tot[c]:11d}" for _l, c in cols)
          + f" {fpm:9.2f}")
    skips = collections.Counter()
    for (d, f), v in st.items():
        if f.startswith("skip_") or f == "kern_err":
            skips[f] += v
    if skips:
        print("skips: " + "  ".join(f"{k}={v}" for k, v in
                                    sorted(skips.items())))

    def _show(pk, shapes=None):
        tr = collections.Counter(
            {t: c for t, c in res["trans"][pk].items()
             if shapes is None or t[2] in shapes}).most_common(4)
        trs = " ".join(f"{a}->{b}({sh})x{c}" for (a, b, sh), c in tr)
        print(f"          {trs}")
        for e in res["examples"].get(pk, []):
            if shapes is None or e["shape"] in shapes:
                print(f"          e.g. {e['ds']} {e['kernel'][:48]} "
                      f"nv={e['nv']} our={e['our']} neigh={e['neigh']} "
                      f"tot={e['hist_total']}")
                print(f"          P: {e['p_text']}")
                print(f"          C: {e['c_text']}")
                break

    print(f"\ntop {top} flagged pairs (arch cls kind prod->cons):")
    for pk, cnt in res["pair_n"].most_common(top):
        arch, cls, kind, ps, cs = pk
        shs = " ".join(f"{s}={n}" for s in SHAPES
                       if (n := res["pair_shape"].get((pk, s), 0)))
        print(f"[{cnt:7d}] {arch} {cls} {kind:2s} {ps} -> {cs}  {shs}")
        _show(pk)

    comb = collections.Counter()
    for (pk, sh), n in res["pair_shape"].items():
        if sh.startswith("comb"):
            comb[pk] += n
    print(f"\ntop {top} comb pairs (bypass-hole shape: our spacing "
          f"pinched <=2cy between observed values):")
    for pk, cnt in comb.most_common(top):
        arch, cls, kind, ps, cs = pk
        print(f"[{cnt:7d}] {arch} {cls} {kind:2s} {ps} -> {cs}")
        _show(pk, ("comb-low", "comb-tail"))


def cmd_audit(args):
    jobs = []
    for spec in args.set:
        name, d = spec.split("=", 1)
        d = os.path.expanduser(d)
        jobs += [(path, name) for path in artifact_io.paths(d, ".pkl")]
    conservative = not args.exact
    print(f"auditing {len(jobs)} chunks, conservative={conservative}, "
          f"tables={args.tables}, hist={args.hist}", flush=True)
    st = collections.Counter()
    pair_n = collections.Counter()
    pair_shape = collections.Counter()
    trans = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    with get_context("fork").Pool(args.workers, initializer=_audit_init,
              initargs=(args.learned, args.pipes, args.hist, args.tables,
                        conservative, args.min_pair_n,
                        args.min_nv_sup)) as pool:
        n_inst = n_flags = 0
        for i, (s, pn, psh, tr, ex) in enumerate(
                pool.imap_unordered(audit_chunk, jobs)):
            st.update(s)
            pair_n.update(pn)
            pair_shape.update(psh)
            for pk, c in tr.items():
                trans[pk].update(c)
            for pk, es in ex.items():
                examples[pk] += es[:max(0, 50 - len(examples[pk]))]
            n_inst += sum(v for (_d, f), v in s.items() if f == "n_inst")
            n_flags += sum(v for (_d, f), v in s.items() if f == "flags")
            print(f"  {i+1}/{len(jobs)} chunks ({n_inst/1e6:.1f}M inst, "
                  f"flags={n_flags})", flush=True)
    res = {"config": {"tables": args.tables, "hist": args.hist,
                      "conservative": conservative, "sets": args.set,
                      "min_pair_n": args.min_pair_n,
                      "min_nv_sup": args.min_nv_sup,
                      "pred_floors": os.environ.get("PRED_FLOORS",
                                                    "pred_floors.pkl")},
           "stats": st, "pair_n": pair_n, "pair_shape": pair_shape,
           "trans": {k: dict(v) for k, v in trans.items()},
           "examples": dict(examples)}
    artifact_io.dump_pickle_atomic(res, args.out)
    print(f"wrote {args.out}")
    print_report(res, args.top)


def cmd_report(args):
    res = artifact_io.load_pickle(args.flags)
    print(f"config: {res['config']}")
    print_report(res, args.top)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    mp = sub.add_parser("mine")
    mp.add_argument("--chunk-dir", action="append", required=True)
    mp.add_argument("--out", default=DEFAULT_HIST)
    mp.add_argument("--learned", default=DEFAULT_LEARNED)
    mp.add_argument("--pipes", default=DEFAULT_PIPES)
    mp.add_argument("--workers", type=int, default=4)

    apr = sub.add_parser("audit")
    apr.add_argument("--set", action="append", required=True,
                     help="name=chunk_dir (repeatable)")
    apr.add_argument("--hist", default=DEFAULT_HIST)
    apr.add_argument("--tables", default=DEFAULT_TABLES)
    apr.add_argument("--out", required=True)
    apr.add_argument("--learned", default=DEFAULT_LEARNED)
    apr.add_argument("--pipes", default=DEFAULT_PIPES)
    apr.add_argument("--workers", type=int, default=2)
    apr.add_argument("--exact", action="store_true",
                     help="exact mode (default: conservative)")
    apr.add_argument("--min-pair-n", type=int, default=20,
                     help="min total pair observations to judge support")
    apr.add_argument("--min-nv-sup", type=int, default=1,
                     help="min support required at NVIDIA's spacing")
    apr.add_argument("--top", type=int, default=20)

    rp = sub.add_parser("report")
    rp.add_argument("--flags", required=True)
    rp.add_argument("--top", type=int, default=20)

    cp = sub.add_parser("caps", help="standing audit: flat-cap-bound "
                        "high-latency-producer clean-window sites")
    cp.add_argument("--set", action="append", required=True,
                    help="name=chunk_dir (repeatable; name unused)")
    cp.add_argument("--floors-full", default=None,
                    help="floors_full pickle (default: bundle-resolved)")
    cp.add_argument("--floors-strict", default=None,
                    help="floors_strict pickle (default: bundle-resolved)")
    cp.add_argument("--out", default=None)
    cp.add_argument("--learned", default=DEFAULT_LEARNED)
    cp.add_argument("--pipes", default=DEFAULT_PIPES)
    cp.add_argument("--workers", type=int, default=2)
    cp.add_argument("--top", type=int, default=20)

    args = ap.parse_args()
    if args.cmd == "mine":
        cmd_mine(args)
    elif args.cmd == "audit":
        cmd_audit(args)
    elif args.cmd == "caps":
        cmd_caps(args)
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
