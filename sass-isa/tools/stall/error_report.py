#!/usr/bin/env python3
"""Error analysis for the stall predictor: confusion matrices, per-root,
per-kernel and per-delta views and exact-vs-conservative comparisons, as PNG
graphs plus a markdown report. ``collect`` aggregates predictions into a
pickle; ``plot`` renders it (needs matplotlib).

Usage:
  error_report.py collect --tables T.json --learned L.json \
      --set train=POOL --set heldout=POOL2 \
      [--conservative] --out report_data.pkl
  error_report.py plot --data report_data.pkl --outdir report
"""

import argparse
import collections
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io


def collect_chunk(job):
    import sass_rw  # noqa
    import kernel_predict
    from analyze_deps import classify_cached

    chunk_path, tables_path, conservative = job
    chunk = artifact_io.load_pickle(chunk_path)
    agg = {
        "conf": collections.Counter(),  # (arch, pred, act) -> n
        "root_delta": collections.Counter(),  # (arch, root, delta) -> n
        "act_hist": collections.Counter(),  # (arch, act) -> n
        "pred_hist": collections.Counter(),  # (arch, pred) -> n
        "kernels": [],  # (arch, name, n, miss, ucyc, ocyc)
        "under_examples": collections.Counter(),  # (arch, root, pred, act) -> n
        "n_kern": 0,
        "err": 0,  # predict exceptions (budgeted)
    }
    for k in chunk:
        agg["n_kern"] += 1
        arch = k["arch"] or "?"
        tbl = kernel_predict.tables_for(tables_path, arch, conservative)
        a = tbl.arch
        try:
            preds = kernel_predict.predict_kernel(tbl, k["addrs"], k["texts"],
                                                 k["his"])
        except Exception:
            agg["err"] += 1
            continue
        n = len(k["texts"])
        miss = ucyc = ocyc = 0
        for i in range(n):
            act = (k["his"][i] >> 41) & 0xF
            pred = preds[i]
            root = classify_cached(k["texts"][i])[3]
            agg["conf"][(a, pred, act)] += 1
            agg["act_hist"][(a, act)] += 1
            agg["pred_hist"][(a, pred)] += 1
            d = act - pred
            if d != 0:
                miss += 1
                agg["root_delta"][(a, root, d)] += 1
                if d > 0:
                    ucyc += d
                    agg["under_examples"][(a, root, pred, act)] += 1
                else:
                    ocyc += -d
        agg["kernels"].append((a, k["name"][:60], n, miss, ucyc, ocyc))
    return agg


def merge_agg(total, part):
    for key in ("conf", "root_delta", "act_hist", "pred_hist",
                "under_examples"):
        total[key].update(part[key])
    total["kernels"].extend(part["kernels"])
    total["n_kern"] += part["n_kern"]
    total["err"] += part["err"]


def cmd_collect(args):
    sets = {}
    for s in args.set:
        name, path = s.split("=", 1)
        sets[name] = os.path.expanduser(path)

    data = {}
    for name, cdir in sets.items():
        chunks = artifact_io.paths(cdir, ".pkl")
        if args.limit:
            chunks = chunks[: args.limit]
        jobs = [(c, args.tables, args.conservative) for c in chunks]
        total = {
            "conf": collections.Counter(),
            "root_delta": collections.Counter(),
            "act_hist": collections.Counter(),
            "pred_hist": collections.Counter(),
            "kernels": [],
            "under_examples": collections.Counter(),
            "n_kern": 0,
            "err": 0,
        }
        import sched_pool
        with Pool(args.workers, initializer=sched_pool.worker_init,
                  initargs=(args.learned,)) as pool:
            for i, part in enumerate(pool.imap_unordered(collect_chunk, jobs)):
                merge_agg(total, part)
                if (i + 1) % 20 == 0:
                    print(f"  {name}: {i+1}/{len(jobs)}", flush=True)
        data[name] = total
        print(f"{name}: {sum(total['conf'].values())} instructions, "
              f"kernels={total['n_kern']}, err={total['err']} predict "
              f"exceptions "
              f"({100*total['err']/max(total['n_kern'],1):.4f}%)",
              flush=True)

    artifact_io.dump_pickle_atomic(
        {"sets": data, "conservative": args.conservative}, args.out
    )
    print(f"wrote {args.out}")
    # fail when a set lost >0.5% of kernels to exceptions or did nothing (the pickle stays)
    bad = [name for name, tot in data.items()
           if tot["n_kern"] == 0 or tot["err"] > 0.005 * tot["n_kern"]]
    if bad:
        sys.exit(f"FAIL-OPEN GUARD: set(s) {bad} had zero kernels or "
                 f">0.5% predict exceptions — population silently shrunk.")


def cmd_plot(args):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blob = artifact_io.load_pickle(args.data)
    sets = blob["sets"]
    mode = "conservative" if blob.get("conservative") else "exact"
    os.makedirs(args.outdir, exist_ok=True)
    report = [f"# Stall predictor error report ({mode} mode)\n"]

    for sname, agg in sets.items():
        archs = sorted({a for (a, _p, _x) in agg["conf"]})
        report.append(f"\n## Set: {sname}\n")

        # summary table
        report.append("| arch | n | exact% | under% | over% | under cyc/Kinst"
                      " | over cyc/Kinst |")
        report.append("|---|---:|---:|---:|---:|---:|---:|")
        for a in archs:
            n = ex = un = ov = 0
            for (aa, p, x), c in agg["conf"].items():
                if aa != a:
                    continue
                n += c
                if p == x:
                    ex += c
                elif p < x:
                    un += c
                else:
                    ov += c
            ucyc = sum(c * d for (aa, r, d), c in agg["root_delta"].items()
                       if aa == a and d > 0)
            ocyc = sum(c * -d for (aa, r, d), c in agg["root_delta"].items()
                       if aa == a and d < 0)
            report.append(
                f"| {a} | {n} | {100*ex/n:.3f} | {100*un/n:.3f} | "
                f"{100*ov/n:.3f} | {1000*ucyc/n:.2f} | {1000*ocyc/n:.2f} |")

        # figure 1: confusion heatmaps (pred vs act)
        fig, axes = plt.subplots(1, len(archs), figsize=(5.2 * len(archs), 5),
                                 squeeze=False)
        for ai, a in enumerate(archs):
            M = np.zeros((16, 16))
            for (aa, p, x), c in agg["conf"].items():
                if aa == a:
                    M[p][x] += c
            with np.errstate(divide="ignore"):
                L = np.log10(np.maximum(M, 0.1))
            ax = axes[0][ai]
            im = ax.imshow(L, origin="lower", cmap="viridis", vmin=0)
            ax.plot([0, 15], [0, 15], "r--", lw=0.8, alpha=0.6)
            ax.set_xlabel("actual stall")
            ax.set_ylabel("predicted stall")
            ax.set_title(f"{a} (log10 count)")
            fig.colorbar(im, ax=ax, shrink=0.8)
        fig.suptitle(f"{sname}: predicted vs actual stall ({mode})")
        fig.tight_layout()
        fig.savefig(f"{args.outdir}/{sname}_confusion.png", dpi=130)
        plt.close(fig)

        # figure 2: error magnitude, by count and by cycles
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for a in archs:
            deltas = collections.Counter()
            for (aa, r, d), c in agg["root_delta"].items():
                if aa == a:
                    deltas[d] += c
            xs = sorted(deltas)
            n_a = sum(c for (aa, _p, _x), c in agg["conf"].items() if aa == a)
            axes[0].plot(xs, [100 * deltas[d] / n_a for d in xs],
                         marker="o", ms=3, label=a)
            axes[1].plot(xs, [1000 * deltas[d] * abs(d) / n_a for d in xs],
                         marker="o", ms=3, label=a)
        for ax, ttl, yl in ((axes[0], "miss rate by delta", "% of instructions"),
                            (axes[1], "cycle impact by delta",
                             "error cycles / 1000 inst")):
            ax.axvline(0, color="k", lw=0.5)
            ax.set_xlabel("actual - predicted (cycles); >0 = UNDER (risk)")
            ax.set_ylabel(yl)
            ax.set_title(ttl)
            ax.set_yscale("log")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.suptitle(f"{sname}: error magnitude ({mode})")
        fig.tight_layout()
        fig.savefig(f"{args.outdir}/{sname}_deltas.png", dpi=130)
        plt.close(fig)

        # figure 3: top roots by under / over (cycle-weighted)
        fig, axes = plt.subplots(len(archs), 2,
                                 figsize=(13, 3.6 * len(archs)),
                                 squeeze=False)
        for ai, a in enumerate(archs):
            for col, sgn, ttl in ((0, 1, "UNDER cycles (correctness risk)"),
                                  (1, -1, "OVER cycles (perf loss)")):
                agg2 = collections.Counter()
                for (aa, r, d), c in agg["root_delta"].items():
                    if aa == a and d * sgn > 0:
                        agg2[r] += c * abs(d)
                top = agg2.most_common(14)
                ax = axes[ai][col]
                if top:
                    roots, vals = zip(*top)
                    ax.barh(range(len(roots)), vals,
                            color="tab:red" if sgn > 0 else "tab:blue")
                    ax.set_yticks(range(len(roots)))
                    ax.set_yticklabels(roots, fontsize=8)
                    ax.invert_yaxis()
                ax.set_title(f"{a}: {ttl}", fontsize=10)
                ax.set_xlabel("total error cycles")
        fig.suptitle(f"{sname}: error sources by opcode root ({mode})")
        fig.tight_layout()
        fig.savefig(f"{args.outdir}/{sname}_roots.png", dpi=130)
        plt.close(fig)

        # figure 4: per-kernel concentration and inflation
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
        for a in archs:
            ks = [k for k in agg["kernels"] if k[0] == a and k[2] >= 50]
            if not ks:
                continue
            mr = sorted((k[3] / k[2] for k in ks), reverse=True)
            axes[0].plot(np.linspace(0, 100, len(mr)),
                         [100 * v for v in mr], label=a)
            misses = sorted((k[3] for k in ks), reverse=True)
            cum = np.cumsum(misses) / max(sum(misses), 1)
            axes[1].plot(np.linspace(0, 100, len(cum)), 100 * cum, label=a)
            ur = sorted((1000 * k[4] / k[2] for k in ks), reverse=True)
            axes[2].plot(np.linspace(0, 100, len(ur)), ur, label=a)
        axes[0].set_title("per-kernel miss rate (sorted)")
        axes[0].set_ylabel("% missed")
        axes[1].set_title("miss concentration (cum. share)")
        axes[1].set_ylabel("% of all misses")
        axes[2].set_title("per-kernel UNDER cycles/Kinst (sorted)")
        axes[2].set_ylabel("under cycles / 1000 inst")
        for ax in axes:
            ax.set_xlabel("kernel percentile")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle(f"{sname}: kernel-level views ({mode})")
        fig.tight_layout()
        fig.savefig(f"{args.outdir}/{sname}_kernels.png", dpi=130)
        plt.close(fig)

        # figure 5: stall-value distributions, actual vs predicted
        fig, axes = plt.subplots(1, len(archs),
                                 figsize=(4.6 * len(archs), 4),
                                 squeeze=False)
        for ai, a in enumerate(archs):
            ah = [agg["act_hist"].get((a, v), 0) for v in range(16)]
            ph = [agg["pred_hist"].get((a, v), 0) for v in range(16)]
            x = np.arange(16)
            ax = axes[0][ai]
            ax.bar(x - 0.2, ah, 0.4, label="actual")
            ax.bar(x + 0.2, ph, 0.4, label="predicted")
            ax.set_yscale("log")
            ax.set_title(a)
            ax.set_xlabel("stall value")
            ax.legend(fontsize=8)
        fig.suptitle(f"{sname}: stall-value distribution ({mode})")
        fig.tight_layout()
        fig.savefig(f"{args.outdir}/{sname}_stalldist.png", dpi=130)
        plt.close(fig)

        # worst under cells and worst kernels
        report.append(f"\n### {sname}: top UNDER cells (correctness focus)\n")
        report.append("| arch | root | pred | act | n | cycles |")
        report.append("|---|---|---:|---:|---:|---:|")
        top_u = sorted(agg["under_examples"].items(),
                       key=lambda kv: -kv[1] * (kv[0][3] - kv[0][2]))[:25]
        for (a, r, p, x), c in top_u:
            report.append(f"| {a} | {r} | {p} | {x} | {c} | {c*(x-p)} |")

        report.append(f"\n### {sname}: worst kernels by UNDER cycles/inst\n")
        report.append("| arch | kernel | n | miss% | under cyc/Kinst |")
        report.append("|---|---|---:|---:|---:|")
        ks = sorted((k for k in agg["kernels"] if k[2] >= 200),
                    key=lambda k: -k[4] / k[2])[:15]
        for a, name, n, miss, ucyc, ocyc in ks:
            report.append(f"| {a} | `{name}` | {n} | {100*miss/n:.1f} | "
                          f"{1000*ucyc/n:.1f} |")

    rp = f"{args.outdir}/REPORT.md"
    with open(rp, "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"wrote {rp} + PNGs in {args.outdir}/")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--tables", required=True)
    c.add_argument("--learned", required=True)
    c.add_argument("--set", action="append", required=True,
                   help="name=chunkdir")
    c.add_argument("--conservative", action="store_true")
    c.add_argument("--workers", type=int, default=20)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--out", required=True)
    p = sub.add_parser("plot")
    p.add_argument("--data", required=True)
    p.add_argument("--outdir", required=True)
    args = ap.parse_args()
    if args.cmd == "collect":
        cmd_collect(args)
    else:
        cmd_plot(args)


if __name__ == "__main__":
    main()
