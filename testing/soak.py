#!/usr/bin/env python3
"""Run tests many times at once, to prove a flake fix under load: each round runs every test given in
JOBS separate pytest processes side by side, and the whole thing ROUNDS times.

    python3 testing/soak.py [--rounds 10] [--jobs 8] [--timeout 600] TEST... [-- PYTEST_ARGS...]

TEST is a node id or a file, from the repo root (`studio/kernelscope/tests/test_x.py::test_y`). Each
process gets its own TMPDIR and runs `python -m pytest -q -p no:cacheprovider TEST... PYTEST_ARGS` in the
test's unit directory (the nearest directory holding a pytest.ini or pytest options in pyproject.toml), with the venv's python.
It prints one line per round and a closing line `soak: P passed, F failed of N runs (load L/C at start)`,
and exits 1 when any run failed. A failed run's output is kept under the printed directory.
The load the runs add is the point: a test that passes JOBS-wide on a busy box no longer counts on free CPU.
"""
from __future__ import annotations

import argparse
import os
import signal
import contextlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def unit_dir(test: str) -> Path:
    """The nearest directory above TEST's file that holds a pytest.ini or a pyproject.toml with pytest options,
    else the repo root."""
    p = (ROOT / test.split("::", 1)[0]).resolve()
    for d in [p] + list(p.parents):
        if d.is_dir() and ((d / "pytest.ini").exists() or "[tool.pytest" in _text(d / "pyproject.toml")):
            return d
        if d == ROOT:
            break
    return ROOT


def _text(p: Path) -> str:
    try:
        return p.read_text()
    except OSError:
        return ""


def python() -> str:
    venv = ROOT / "studio" / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds one run may take")
    # Not /tmp: on a shared machine it is often a small tmpfs that other runs fill, and a soak's run logs and
    # pytest temp trees add up.
    ap.add_argument("--out", default=os.path.expanduser("~/.cache/rsi-tier/soak"),
                    help="directory under which each soak keeps its runs' logs and temp trees")
    ap.add_argument("tests", nargs="+")
    a = ap.parse_args(argv)
    cwd = unit_dir(a.tests[0])
    if any(unit_dir(t) != cwd for t in a.tests):
        ap.error("every TEST must sit in one unit (one pytest root)")
    rel = [str((ROOT / t.split("::", 1)[0]).resolve().relative_to(cwd)) + ("::" + t.split("::", 1)[1] if "::" in t else "")
           for t in a.tests]
    os.makedirs(a.out, exist_ok=True)
    keep = Path(tempfile.mkdtemp(prefix="soak-", dir=a.out))
    load = os.getloadavg()[0]
    passed = failed = 0
    for r in range(a.rounds):
        procs = []
        for j in range(a.jobs):
            tmp = keep / f"r{r}j{j}"
            tmp.mkdir()
            env = dict(os.environ, TMPDIR=str(tmp))
            log = (tmp / "out.log").open("w")
            cmd = [python(), "-m", "pytest", "-q", "-p", "no:cacheprovider", *rel, *extra]
            procs.append((subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True), log, tmp))
        t0 = time.monotonic()
        bad = 0
        for p, log, tmp in procs:
            try:
                rc = p.wait(timeout=max(1.0, a.timeout - (time.monotonic() - t0)))
            except subprocess.TimeoutExpired:
                rc = None
            # the run's own group: a test's subprocess that outlived pytest would overlap the next round
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(p.pid, signal.SIGKILL)
            if rc is None:
                rc = p.wait()
                log.write(f"\nsoak: killed after {a.timeout:.0f}s\n")
            log.close()
            if rc == 0:
                passed += 1
            else:
                failed += 1
                bad += 1
        print(f"soak: round {r + 1}/{a.rounds}: {a.jobs - bad} passed, {bad} failed, "
              f"{time.monotonic() - t0:.1f}s, load {os.getloadavg()[0]:.0f}/{os.cpu_count()}", flush=True)
    print(f"soak: {passed} passed, {failed} failed of {passed + failed} runs "
          f"(load {load:.0f}/{os.cpu_count()} at start; outputs under {keep})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
