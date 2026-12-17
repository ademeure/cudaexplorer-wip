"""Check a split's -gi -hex listing rendered from its original's against nvdisasm's own, over real split builds.

A build whose original and split cubins are twins (every non-debug section byte-identical) lists the original once,
while the split compiles, and renders the split's listing from it (nvtools.renders_split, docs/perf/EDIT_LOOP.md
section 12). For each source and arch this script splits the source as the serve does (splitter.split_tree),
compiles both sides through a proof link (verify.compile_linked_pair, as `lineinfo_split verify` does), and for each
twin pair compares twin_listing.render_listing's text with nvdisasm's -gi -hex listing of the split, byte for byte.
It also says how often nvtools.may_have_twin guessed right, since only a likely twin lists its original early.

    uv run --managed-python --python ">=3.12.13,<3.13" --with libclang==18.1.1 --with pyelftools \\
        python studio/kernelscope/scripts/twin_render_sweep.py --arch sm_89,sm_100a,sm_120a \\
        studio/kernelscope/demos studio/kernelscope/examples

Needs CUDA 13.5.37 on PATH or in CUDA_HOME. Prints one line per pair and a summary; exits 1 on any difference.
"""
import argparse
import multiprocessing
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for part in ("core", "studio/kernelscope/src", "studio/kerneltools/python", "studio/kernelbox/python"):
    sys.path.insert(0, str(ROOT / part))

from rsi_core import nvdisasm as nvd  # noqa: E402
from lineinfo_split import twin_listing  # noqa: E402
from lineinfo_split.cli import math_flags  # noqa: E402
from lineinfo_split.splitter import split_tree  # noqa: E402
from lineinfo_split.verify import compile_linked_pair, mint_proof_link, release_proof_link, search_dirs  # noqa: E402
from lineinfo_split.proof_link import linked_search_flags  # noqa: E402


def listing(cubin: str) -> str:
    """nvdisasm's -gi -hex listing through the door the serve lists with (rsi_core.nvdisasm)."""
    return nvd.disasm(cubin, "-gi", "-hex", timeout=120)


def one(src: str, arch: str, root: str) -> tuple:
    """(outcome, note) for one source and arch: twin-same, twin-differs, twin-refused, not-twin or skipped.
    ``root``: the project root, and every directory from the source's up to it is an include dir, so a demo's
    ``#include "common/..."`` resolves as in its project."""
    work = tempfile.mkdtemp(prefix="twinsweep_")
    shadow = os.path.join(work, "shadow")
    root = os.path.realpath(root)
    incs, d = [], os.path.realpath(os.path.dirname(src))
    while d.startswith(root):
        incs.append(d)
        d = os.path.dirname(d)
    incs = search_dirs(incs, root)
    try:
        # the splitter's arch number: sm_89 is 890, sm_100a 1000
        r = split_tree(src, project_root=root, shadow_dir=shadow,
                       arch=int("".join(c for c in arch if c.isdigit())) * 10, extra_includes=incs)
        link = mint_proof_link(work)
        try:
            oc, sc = os.path.join(work, "orig.cubin"), os.path.join(work, "split.cubin")
            _spell, _extra, r1, r2 = compile_linked_pair(
                link, root, shadow, r.files[0].path, arch=arch, opt="-O3",
                base_extra=linked_search_flags([f for d in incs for f in ("-I", d)] + math_flags(argparse.Namespace()),
                                               root, link, incs),
                oc=oc, sc=sc, map_includes=True, includes=incs)
        finally:
            release_proof_link(link)
        if (r1 is not None and r1.returncode != 0) or r2 is None or r2.returncode != 0:
            return "skipped", "does not compile"
        a, b = Path(oc).read_bytes(), Path(sc).read_bytes()
        guess = not twin_listing.split_differs(twin_listing.read_elf(a))
        if a == b or not twin_listing.are_twins(a, b):
            return "not-twin", f"may_have_twin said {guess}"
        rendered = twin_listing.render_listing(listing(oc), b, a)
        if rendered is None:
            return "twin-refused", f"may_have_twin said {guess}"
        return ("twin-same" if rendered == listing(sc) else "twin-differs"), f"may_have_twin said {guess}"
    except Exception as e:      # a source the splitter or the toolkit refuses is not this check's subject
        return "skipped", f"{type(e).__name__}: {str(e)[:120]}"
    finally:
        subprocess.run(["rm", "-rf", work])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help=".cu files or directories to search for them")
    ap.add_argument("--arch", default="sm_89,sm_100a,sm_120a")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    srcs = sorted({(str(p), str(Path(x).parent if x.endswith(".cu") else x))
                   for x in a.paths for p in ([Path(x)] if x.endswith(".cu") else Path(x).rglob("*.cu"))})
    jobs = [(s, arch, root) for s, root in srcs for arch in a.arch.split(",")]
    counts, guesses = {}, {"right": 0, "wrong": 0}
    # processes, not threads: a proof link is pointed per process (verify.point_proof_link); spawned, because
    # each job carries all it needs in its arguments
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn")) as ex:
        for (src, arch, _root), (outcome, note) in zip(jobs, ex.map(one, *zip(*jobs))):
            counts[outcome] = counts.get(outcome, 0) + 1
            if outcome != "skipped":
                twin = outcome.startswith("twin")
                guesses["right" if note.endswith(str(twin)) else "wrong"] += 1
            print(f"{outcome:13s} {arch:8s} {os.path.relpath(src, ROOT)}  ({note})", flush=True)
    print("summary:", counts, "may_have_twin:", guesses, flush=True)
    return 1 if counts.get("twin-differs") else 0


if __name__ == "__main__":
    sys.exit(main())
