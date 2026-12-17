"""Build the pinned noise cubins from ``noise.cu`` (``python -m kernelbox.stress.noise_build
[--arch sm_120a] [--check]``). ``--check`` (CI, via test_noise_pin.py) rebuilds into a temp
file and compares with the pins in ``plan.py``; otherwise the committed cubin is rewritten.
Needs CUDA 13.4's nvcc, no GPU."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile

from . import plan as pl


def check(arch=pl.DEFAULT_ARCH) -> dict:
    """Rebuild into a temp file and report the sha256s against the committed pins."""
    src_sha = hashlib.sha256(open(pl.SRC, "rb").read()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="kbox_noise_build_") as d:
        _, cub_sha = pl.build(arch, out=os.path.join(d, "noise.cubin"))
    committed = None
    p = pl.module_path(arch)
    if os.path.isfile(p):
        committed = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return {"arch": arch, "src_sha256": src_sha, "built_cubin_sha256": cub_sha,
            "committed_cubin_sha256": committed,
            "pinned_src_sha256": pl.PINNED_SRC_SHA256,
            "pinned_cubin_sha256": pl.PINS.get(arch),
            "src_matches_pin": src_sha == pl.PINNED_SRC_SHA256,
            "cubin_matches_pin": cub_sha == pl.PINS.get(arch),
            "committed_matches_pin": committed == pl.PINS.get(arch)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kernelbox.stress.noise_build")
    ap.add_argument("--arch", default=pl.DEFAULT_ARCH)
    ap.add_argument("--check", action="store_true", help="report the pins, do not write")
    a = ap.parse_args(argv)
    if a.check:
        r = check(a.arch)
        for k, v in r.items():
            print("%-24s %s" % (k, v))
        ok = r["src_matches_pin"] and r["cubin_matches_pin"] and r["committed_matches_pin"]
        return 0 if ok else 1
    src_sha, cub_sha = pl.build(a.arch)
    print("%s  src %s  cubin %s  %s" % (
        pl.module_path(a.arch), src_sha[:16], cub_sha[:16],
        "PINNED" if cub_sha == pl.PINS.get(a.arch) else "NOT THE PIN: update plan.PINS/PINNED_SRC_SHA256"))
    return 0 if cub_sha == pl.PINS.get(a.arch) and src_sha == pl.PINNED_SRC_SHA256 else 1


if __name__ == "__main__":
    sys.exit(main())
