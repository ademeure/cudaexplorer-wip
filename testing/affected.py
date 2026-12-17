# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pytest==9.1.1", "numpy==2.5.3", "zstandard==0.25.0", "pyelftools==0.33", "blake3==1.0.10",
#                 "mcp==1.30.0", "h5py==3.16.0", "modal==1.5.5", "libclang==18.1.1",
#                 "pytest-xdist==3.8.0", "pytest-timeout==2.4.0", "psutil==7.2.2", "playwright==1.60.0"]
# ///
"""make quick: the cpu tests a change reaches, run as the tier runner's legs (testing/tier.py).

    uv run testing/affected.py                 # the change since the merge base with main, committed or not
    uv run testing/affected.py --list          # what it would run, and why
    uv run testing/affected.py --base HEAD~3 --depth 1 --sample 30 --whole

The change is every file that differs from the merge base with QUICK_BASE (default main, else origin/main),
including uncommitted and untracked files. A test file is selected when

- it changed itself, or a conftest.py above it changed;
- it imports a changed Python file, directly or through other files (testing/depgraph.py; --depth N stops after
  N hops);
- it names a changed file in its text, by repo-relative path or by file name (a script run as a subprocess, a
  JSON table, a JavaScript page), unless the name is too common to mean anything;
- it carries the `tree_scan` mark and belongs to a unit the change reaches, because such a test reads the tree
  instead of importing it.

A Cargo workspace with a changed file runs its `cargo test` too. When the selected tests' recorded seconds pass
SLOW_S, each leg runs the regular tier's sample of its slow tests (--rotate) and keeps the changed test files
whole; --whole runs everything selected. --sample PCT keeps PCT % of the reached files that did not change,
chosen by a hash of the seed (testing/sample.py)."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import depgraph  # noqa: E402
import sample as sampling  # noqa: E402
import tier  # noqa: E402
import units as units_toml  # noqa: E402

#: recorded seconds of selected tests above which quick samples the slow ones, as the regular tier does
SLOW_S = 600.0
#: file names that too many tests mention for a mention to mean the test reads that file
COMMON_NAMES = {"__init__.py", "conftest.py", "README.md", "AGENTS.md", "Makefile", "Cargo.toml", "Cargo.lock",
                "pyproject.toml", "index.html", "app.py", "main.py", "utils.py", "config.py", "lib.rs", "mod.rs",
                "main.rs", "setup.py", "cli.py", "server.py", "build.rs"}


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True,
                          timeout=120).stdout


def base_ref(given: str | None) -> str:
    """The merge base of HEAD and ``given``, else of QUICK_BASE, main or origin/main, the first that resolves. None
    resolving is an error, never HEAD: a clean tree would then look unchanged and the quick pass on no test."""
    candidates = [given] if given else [os.environ.get("QUICK_BASE"), "main", "origin/main"]
    for ref in filter(None, candidates):
        try:
            return git("merge-base", "HEAD", ref).strip()
        except subprocess.CalledProcessError:
            continue
    tried = ", ".join(filter(None, candidates))
    raise SystemExit(f"[quick] no merge base of HEAD and {tried} (a ref that does not exist, or a shallow checkout "
                     "that lacks the history): pass --base with a ref that resolves, or fetch more history")


def changed_files(base: str) -> list[str]:
    """Every file that differs from ``base`` in the working tree, deleted ones included, and every untracked
    file git does not ignore."""
    diff = git("diff", "--name-only", "--no-renames", base).split("\n")
    untracked = git("ls-files", "--others", "--exclude-standard").split("\n")
    return sorted({p for p in (*diff, *untracked) if p})


def is_test_file(path: str) -> bool:
    return path.startswith("extra-tests/") and Path(path).name.startswith("test_") and path.endswith(".py")


def all_test_files(units: list) -> list[str]:
    out = []
    for u in units:
        for t in u.test_paths(ROOT):
            p = ROOT / t
            files = [p] if p.is_file() else sorted(p.rglob("test_*.py"))
            out += [str(f.relative_to(ROOT)) for f in files if "__pycache__" not in f.parts]
    return sorted(set(out))


def import_roots(units: list) -> list[str]:
    roots = [*tier.shared_imports(), "testing", "."]
    for u in units:
        roots += [*u.pythonpath, *(t for t in u.tests if (ROOT / t).is_dir())]
    seen, out = set(), []
    for r in roots:
        if r not in seen:
            seen.add(r)
            out.append(r)
    return out


def select(changed: list[str], units: list, depth: int | None) -> dict[str, str]:
    """{test file: why it runs} for the ``changed`` files."""
    tests = all_test_files(units)
    why: dict[str, str] = {}
    for f in changed:
        if is_test_file(f) and (ROOT / f).is_file():
            why[f] = "changed"
    for f in changed:
        if Path(f).name == "conftest.py" and f.startswith("extra-tests/"):
            folder = str(Path(f).parent) + "/"
            for t in tests:
                if t.startswith(folder):
                    why.setdefault(t, f"under the changed {f}")
    py = [f for f in changed if f.endswith(".py")]      # a deleted module still reaches what imports it
    if py:
        graph = depgraph.Graph(import_roots(units), root=ROOT)
        hops = graph.reach(py, depth)
        for t in tests:
            if hops.get(t, 0) > 0:
                why.setdefault(t, f"imports the change ({hops[t]} hop{'s' if hops[t] > 1 else ''})")
    names = {f: Path(f).name for f in changed if Path(f).name not in COMMON_NAMES and not is_test_file(f)}
    if names:
        patterns = {f: re.compile(re.escape(f) + "|" + r"(?<![\w.-])" + re.escape(n) + r"(?![\w.-])")
                    for f, n in names.items()}
        for t in tests:
            if t in why:
                continue
            text = (ROOT / t).read_text(errors="replace")
            hit = next((f for f, pat in patterns.items() if pat.search(text)), None)
            if hit:
                why[t] = f"names {hit}"
    reached = {u.name for u in (units_toml.owner(units, f) for f in [*changed, *why]) if u}
    for u in units:
        if u.name not in reached:
            continue
        for t in all_test_files([u]):
            if t not in why and "tree_scan" in (ROOT / t).read_text(errors="replace"):
                why[t] = f"a tree scan of {u.name}"
    return why


def recorded_seconds(files: list[str], units: list) -> float:
    """The recorded seconds of every test in ``files`` (rsi_pytest's durations files; unrecorded tests count 0)."""
    import rsi_pytest
    total, wanted = 0.0, set(files)
    for u in units:
        try:
            data = json.loads((rsi_pytest.durations_dir() / f"{u.name}.json").read_text())
        except (OSError, ValueError):
            continue
        total += sum(v for k, v in data.get("tests", {}).items() if k.split("::")[0] in wanted)
    return total


def cargo_legs(changed: list[str], units: list) -> list[str]:
    return sorted({ws for u in units for ws in u.cargo for f in changed if f.startswith(ws + "/")})


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], prog="testing/affected.py")
    tier.add_run_options(p)
    p.add_argument("--base", default=None, help="the ref whose merge base the change is measured from")
    p.add_argument("--depth", type=int, default=None, help="import hops to follow (default: all)")
    p.add_argument("--whole", action="store_true", help="never sample the slow tests (WHOLE=1)")
    p.add_argument("--sample", type=float, default=float(os.environ.get("SAMPLE") or 100),
                   help="the percent of reached, unchanged test files to run (SAMPLE, default 100)")
    p.add_argument("--sample-seed", default=os.environ.get("SAMPLE_SEED") or None)
    p.add_argument("paths", nargs="*", help="treat these files as the change instead of the diff")
    args = p.parse_args(argv)
    args.whole = args.whole or os.environ.get("WHOLE") == "1"
    units = units_toml.load()
    # explicit paths replace the diff, so they need no Git base (a shallow checkout has none)
    base = None if args.paths else base_ref(args.base)
    changed = sorted(set(args.paths)) if args.paths else changed_files(base)
    why = select(changed, units, args.depth)
    seed = args.sample_seed or sampling.default_seed(ROOT)
    if args.sample < 100:
        kept = sampling.pick([t for t, w in why.items() if w != "changed"], args.sample, seed)
        why = {t: w for t, w in why.items() if w == "changed" or t in kept}
    only: dict[str, list] = {}
    stray = []
    for t in sorted(why):
        owner = units_toml.test_owner(units, t)
        if owner is None:
            stray.append(t)
        else:
            only.setdefault(owner.name, []).append(t)
    if stray:
        print(f"[quick] these tests belong to no unit's `tests` in units.toml, so no leg would run them: "
              f"{', '.join(stray)}")
        return 1
    if args.units:
        wanted = set(args.units.split(","))
        only = {k: v for k, v in only.items() if k in wanted}
    workspaces = cargo_legs(changed, units) if args.cargo else []
    print(f"[quick] {len(changed)} changed file(s) {'named' if base is None else 'since ' + base[:12]}; "
          f"{sum(map(len, only.values()))} test file(s) "
          f"in {len(only)} unit(s){', sample ' + format(args.sample, 'g') + '% seed ' + seed if args.sample < 100 else ''}"
          f"{'; cargo: ' + ', '.join(workspaces) if workspaces else ''}")
    if args.list:
        for unit, files in only.items():
            for t in files:
                print(f"  {unit:12} {t}  ({why[t]})")
        return 0
    if not only and tier.caller_selects(*tier.split_paths(extra)):
        # the caller asked for some tests by -k, -m, --deselect or path, and none is left to run; a Cargo leg the
        # change reaches does not answer a pytest selection
        print("[quick] the change reaches no test of the units asked for, so your selection runs none")
        return 1
    if not only and not workspaces:
        print("[quick] the change reaches no test")
        return 0
    rotate = None
    if not args.whole and recorded_seconds([t for v in only.values() for t in v], units) > SLOW_S:
        rotate = f"{tier.default_slot()}/{tier.ROTATE_N}"
        extra = ["--rotate-never-empty", *(f"--rotate-keep={t}" for t in why if why[t] == "changed"), *extra]
    args.tier = args.tier or "cpu"
    keep_cargo = args.cargo
    args.cargo = False
    code = tier.run(args, extra, only=only, rotate=rotate, record=True) if only else 0
    if keep_cargo and workspaces:
        legs = [tier.Leg(f"cargo {ws}", units_toml.owner(units, ws), "cpu", "cargo",
                         ["cargo", "test", "--locked", "--release", "--manifest-path", str(ROOT / ws / "Cargo.toml")],
                         ROOT, 2, 4.0) for ws in workspaces]
        log_dir = tier.log_dir_for_run()
        tier.run_legs(legs, log_dir, tier.membudget.budget_gb(), int(os.environ.get("KG_CPUS") or os.cpu_count()), [])
        code = max(code, tier.report(legs, log_dir, 0.0, {"cargo": workspaces}))
    return code


if __name__ == "__main__":
    sys.exit(main())
