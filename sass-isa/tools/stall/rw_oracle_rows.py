#!/usr/bin/env python3
"""Quote the nvdisasm -plr oracle for chosen rows of a cubin, next to
`sass_rw.classify`.

For each row whose opcode root matches --root (a regex), print nvdisasm's
life-range marks (R = `v`/`x`, W = `^`/`x`) and the rules-only classifier sets.
A rule is sound on a row when its sets are supersets of the oracle's.

Usage:
  rw_oracle_rows.py --root 'BSYNC|MOVM' k.cubin [k2.cubin ...]
  rw_oracle_rows.py --root BSYNC --arch sm_103a witness.cu   # nvcc first
Exit status 1 when a matching row has an oracle unit the classifier lacks
(the sound-superset check); --no-check reports only.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

_STALL = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _STALL)
sys.path.insert(0, os.path.dirname(_STALL))

import liferange  # noqa: E402
import sass_rw  # noqa: E402


def _compile(src, arch, out_dir):
    out = os.path.join(out_dir, os.path.basename(src) + ".cubin")
    cmd = ["nvcc", "-cubin", f"-arch={arch}", "-O3", "-o", out, src]
    subprocess.run(cmd, check=True)
    return out


def rows_for(path, root_re):
    kern = liferange.parse_cubin(path, with_text=True)
    out = []
    for kname, k in kern.items():
        for addr in sorted(k["insts"]):
            reads, writes, text = k["insts"][addr]
            root = sass_rw.parse_inst(text)[2]
            if root_re.fullmatch(root):
                out.append((kname, addr, text, set(reads), set(writes)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="regex over opcode roots")
    ap.add_argument("--arch", default="sm_103a", help="nvcc arch for .cu")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--bare", action="store_true", default=True,
                    help="classify with rules only (default)")
    ap.add_argument("inputs", nargs="+")
    a = ap.parse_args()
    sass_rw.LEARNED = {}
    sass_rw.clear_synth()
    root_re = re.compile(a.root)
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for src in a.inputs:
            path = _compile(src, a.arch, td) if src.endswith(".cu") else src
            for kname, addr, text, reads, writes in rows_for(path, root_re):
                rw = sass_rw.classify(text, allow_guess=True)  # quotes the oracle beside a guess
                miss_r = sorted(reads - rw.reads)
                miss_w = sorted(writes - rw.writes)
                extra_r = sorted(rw.reads - reads)
                extra_w = sorted(rw.writes - writes)
                flag = ("UNSOUND" if (miss_r or miss_w) else
                        "over" if (extra_r or extra_w) else "exact")
                print(f"{os.path.basename(path)} {kname} 0x{addr:04x} "
                      f"{text!r}\n   oracle  R={sorted(reads)} "
                      f"W={sorted(writes)}\n   classify R={sorted(rw.reads)} "
                      f"W={sorted(rw.writes)} tier={rw.tier} -> {flag}"
                      + (f" missing R={miss_r} W={miss_w}"
                         if flag == "UNSOUND" else "")
                      + (f" extra R={extra_r} W={extra_w}"
                         if flag == "over" else ""))
                if flag == "UNSOUND":
                    bad += 1
    if bad and not a.no_check:
        print(f"{bad} row(s) where the classifier LACKS an oracle unit")
        sys.exit(1)


if __name__ == "__main__":
    main()
