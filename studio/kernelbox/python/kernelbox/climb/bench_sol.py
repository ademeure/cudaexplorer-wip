"""Where KernelBox keeps its boards' measured speed-of-light curves, and the newest one per board.

``bench.py sol`` writes ``studio/kernelbox/bench/<board>/sol.json`` (``kbox-bench-sol@1``).
``kbox climb``'s score prices a shape on the whole curve, so it reads the file itself through
:func:`board_sol`. The peak table reads only the peaks, from the package's measured_gpu_peaks.json
that ``bench.py peaks`` distills from the same files, so the library it moves into never looks
inside KernelBox (``climb.roofs.measured_by_board``).

This module stays in KernelBox: finding the bench by the checkout's layout is KernelBox's
knowledge, not the library's."""
from __future__ import annotations

import os

from kerneltools.climb import roofs


def bench_dir() -> tuple:
    """``(directory, None)`` holding ``<board>/sol.json``, or ``(None, why)``:
    ``KBOX_BENCH_DIR``, then a parent kernelbox checkout identified by layout (root
    CLAUDE.md rule 2), then a refusal."""
    env = os.environ.get("KBOX_BENCH_DIR")   # roofs.BENCH_DIR_ENV, spelled out for the env scan
    if env:
        return ((os.path.abspath(env), None) if roofs.has_sol(env) else
                (None, f"{roofs.BENCH_DIR_ENV}={env} holds no readable <board>/sol.json"))
    seen = set()
    # The real file first (an install of symlinks points back into its checkout).
    for start in (os.path.dirname(os.path.realpath(__file__)),
                  os.path.dirname(os.path.abspath(__file__)), os.getcwd()):
        d = start
        while d not in seen:
            seen.add(d)
            for root in (d, os.path.join(d, "studio", "kernelbox")):
                b = os.path.join(root, "bench")
                if (os.path.isfile(os.path.join(b, "bench.py"))
                        and os.path.isdir(os.path.join(root, "python", "kernelbox"))
                        and roofs.has_sol(b)):
                    return b, None
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent
    return None, (f"no kernelbox bench/<board>/sol.json found from this install or the "
                  f"working directory: set {roofs.BENCH_DIR_ENV} to a checkout's "
                  "studio/kernelbox/bench")


def sol_files() -> list:
    """Every ``bench/<dir>/sol.json`` as ``(path, doc)``, skipping unreadable or foreign files."""
    base, _why = bench_dir()
    return [] if base is None else roofs.sol_files(base)


def board_sol(board: str | None):
    """``(path, doc)`` of the newest ``sol.json`` measured on ``board``, or ``(None, None)``."""
    return roofs.newest_sol(sol_files(), board) if board else (None, None)
