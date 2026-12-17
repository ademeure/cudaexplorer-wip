#!/usr/bin/env python3
"""Experiment: what happens if we split device code inside CUTLASS itself?

Runs ``splitter.split_tree`` (cuda parse mode) over the CUTLASS project closure of a minimal
SIMT-SGEMM TU, then checks SASS identity by compiling the original vs the all-split shadow tree
and diffing per function. A measurement harness, not product code: it writes only a scratch dir
and a temporary ``<include_root>/_lis_driver.cu`` copy of tests/cutlass/gemm_sgemm.cu (removed on
exit; ``split_tree`` needs the main TU under ``project_root``).

Run:
    PYTHONPATH=src .venv/bin/python scripts/cutlass_split_experiment.py
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from lineinfo_split import nvtools, verify          # noqa: E402
from lineinfo_split.splitter import split_tree       # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INC = os.path.realpath(os.path.join(REPO, "work", "cutlass", "include"))
TU = os.path.join(REPO, "tests", "cutlass", "gemm_sgemm.cu")
ARCH = "sm_89"


def categorize(stderr: str):
    """Return (n_errors, distinct_sites, category_counts, sample_lines)."""
    err_lines = [ln for ln in stderr.splitlines() if ": error:" in ln]
    sites = sorted({m.group(1) for ln in err_lines
                    if (m := re.search(r"/shadow/([^ (]+\(\d+\)): error", ln))})
    cats = Counter()
    for ln in err_lines:
        m = re.search(r"error:\s*(.*)$", ln)
        if m:
            msg = re.sub(r'"[^"]*"', '"X"', m.group(1))
            msg = re.sub(r"\d+", "N", msg)
            cats[msg.strip()] += 1
    files = sorted({re.sub(r"\(\d+\)$", "", s) for s in sites})
    return len(err_lines), sites, files, cats


def main():
    if not nvtools.have_toolchain():
        print("NO TOOLCHAIN — cannot run experiment"); return 1
    if not os.path.exists(os.path.join(INC, "cutlass", "gemm", "device", "gemm.h")):
        print(f"NO CUTLASS at {INC}"); return 1

    scratch = os.environ.get("LIS_SCRATCH") or tempfile.mkdtemp(prefix="cutlass_split_")
    shadow = os.path.join(scratch, "shadow")
    vwork = os.path.join(scratch, "vwork")
    shutil.rmtree(shadow, ignore_errors=True)
    os.makedirs(vwork, exist_ok=True)
    driver = os.path.join(INC, "_lis_driver.cu")
    shutil.copy(TU, driver)
    try:
        # -- 1. parse + split the whole CUTLASS closure of this TU -------------
        t0 = time.time()
        r = split_tree(driver, project_root=INC, shadow_dir=shadow, arch=890,
                       extra_includes=[INC], parse_mode="cuda")
        t_split = time.time() - t0
        touched = [f for f in r.files
                   if f.stmts_transformed or f.stmts_tracked or f.stmts_skipped]

        print("=" * 78)
        print("CUTLASS whole-tree split  (parse mode: %s)" % r.parse_mode)
        print("=" * 78)
        print(f"parse+split wall            : {t_split:5.1f}s")
        print(f"files in project closure    : {len(r.files)}")
        print(f"files with device candidates: {len(touched)}")
        print(f"candidate statements (tree) : {r.num_targets}")
        print(f"  actually split            : {r.stmts_transformed}")
        print(f"  tracked-verbatim          : {r.stmts_tracked}")
        print(f"  skipped                   : {r.stmts_skipped}")
        print(f"parse notes                 : {len(r.notes)}")
        for n in r.notes:
            print("    -", n)

        # -- 2. compile ORIGINAL vs SHADOW(all-split), diff SASS --------------
        orig_extra = ["-I", INC]
        split_extra = verify.shadow_include_flags(shadow, INC, [INC])
        smain = os.path.join(shadow, r.files[0].path)

        oc = os.path.join(vwork, "orig.cubin")
        sc = os.path.join(vwork, "split.cubin")
        t = time.time()
        r1 = nvtools.compile_cubin(driver, oc, arch=ARCH, opt="-O3", extra=orig_extra)
        t_orig = time.time() - t
        t = time.time()
        r2 = nvtools.compile_cubin(smain, sc, arch=ARCH, opt="-O3", extra=split_extra)
        t_split_c = time.time() - t

        print("-" * 78)
        print(f"orig  compile               : {t_orig:5.1f}s  rc={r1.returncode}")
        print(f"shadow(all-split) compile   : {t_split_c:5.1f}s  rc={r2.returncode}")

        if r1.returncode != 0:
            print("ORIGINAL failed to compile — aborting:\n", r1.stderr[-1500:])
            return 1

        if r2.returncode != 0:
            n_err, sites, files, cats = categorize(r2.stderr)
            print("-" * 78)
            print("SHADOW TREE DOES NOT COMPILE")
            print(f"  errors (nvcc-capped)      : {n_err}")
            print(f"  distinct broken sites     : {len(sites)}")
            print(f"  distinct broken files     : {len(files)}")
            print("  broken files:")
            for f in files:
                print("      ", f)
            print("  error categories:")
            for msg, c in cats.most_common():
                print(f"      {c:3d}  {msg}")
            print("-" * 78)
            print("VERDICT: all-split tree is not even COMPILABLE, so SASS-identity")
            print("cannot hold. The per-statement fallback (split_tree_verified)")
            print(f"would need ~{r.num_targets} isolated compiles "
                  f"(~{r.num_targets * (t_orig):.0f}s "
                  f"= ~{r.num_targets * t_orig / 3600:.1f}h) — INFEASIBLE.")
            return 0

        # -- SASS diff (only reached if the shadow tree compiled) -------------
        obf = nvtools.by_function(nvtools.disasm(oc))
        sbf = nvtools.by_function(nvtools.disasm(sc))
        allf = list(dict.fromkeys(list(obf) + list(sbf)))
        print("-" * 78)
        print(f"functions: {len(allf)}")
        allident = True
        for fn in allf:
            oi = [i.sass for i in obf.get(fn, [])]
            si = [i.sass for i in sbf.get(fn, [])]
            ident = oi == si
            allident &= ident
            print(f"  {'IDENT ' if ident else 'DIFFER'} {len(oi):5d}->{len(si):5d}  {fn[:60]}")
        print("VERDICT:", "SASS IDENTICAL end-to-end" if allident else "SASS DIFFERS")
        return 0
    finally:
        try:
            os.remove(driver)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
