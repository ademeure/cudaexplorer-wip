# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["pytest==9.1.1", "numpy==2.5.3", "zstandard==0.25.0", "pyelftools==0.33", "blake3==1.0.10",
#                 "mcp==1.30.0", "h5py==3.16.0", "modal==1.5.5", "libclang==18.1.1",
#                 "pytest-xdist==3.8.0", "pytest-timeout==2.4.0", "psutil==7.2.2", "playwright==1.60.0"]
# ///
"""The tier runner: every unit's tests of the chosen tiers, as concurrent pytest legs that share the machine's
memory and cores (docs/dev/TEST_TIERS.md).

    uv run testing/tier.py run --tier cpu,corpus,browser               # make check-extreme
    uv run testing/tier.py run --tier cpu,corpus,browser --regular     # make check-regular
    uv run testing/tier.py run --tier gpu,modal --no-cargo             # make check-gpu
    uv run testing/tier.py run --tier cpu --units kernelbox -- -k smoke
    uv run testing/tier.py run -- extra-tests/kernelbox/test_x.py::test_y   # one file or test, in its unit's leg

A leg is one unit's tests of one tier: `python -m pytest --tier <tier>` over the unit's test folders
(units.toml `tests`), with the unit's pythonpath first, under the repository's pytest plugin
(testing/rsi_pytest.py). A unit's tests marked `timing` leave its parallel leg and run afterwards in a serial
leg of their own, so no other leg disturbs their clocks. Each Cargo workspace a unit names is a leg too.

The runner starts the longest legs first and a leg only while its memory charge (testing/membudget.py) and its
workers fit what the running legs leave free. A leg that fails has its failed tests rerun alone once, which
tells a failure under load from one that fails every time; both stay red, and the ones that pass alone are
written to the flake ledger (testing/flake_ledger.py). The logs, each leg's progress file and run.json go to
TIER_LOG_DIR, else ~/.cache/rsi-tier/runs/<UTC time>/.

Keep the dependencies equal to tests/unit.py's, plus the test-only ones: pytest-xdist, pytest-timeout, psutil (the
leftover sweep of testing/reap_leftovers.py) and playwright (the browser tier, at tests/editor.py's version, so both
share one Chromium download). extra-tests/testing/test_units.py checks it."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import membudget  # noqa: E402
import units as units_toml  # noqa: E402

#: a test recorded at this many seconds or more belongs to one slot of ROTATE_N (rsi_pytest.ROTATE_S)
ROTATE_N = 16
#: a leg running longer than this is killed as hung (TIER_LEG_DEADLINE, seconds)
LEG_DEADLINE_S = float(os.environ.get("TIER_LEG_DEADLINE", 3 * 3600))
#: the tests a failed leg reruns alone, at most
RERUN_MAX = 20
#: the ``@<group>`` xdist's loadgroup adds to a grouped test's id in its reports (rsi_pytest.strip_group_suffix)
GROUP_SUFFIX = re.compile(r"@[^@\[\]:]+$")
#: the tiers each make target runs
EXTREME_TIERS = ("cpu", "corpus", "browser")
GPU_TIERS = ("gpu", "modal")
#: variables a leg never inherits: they would change what the tests do or where they deploy
DROPPED_ENV = ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "MODAL_SERVER_URL", "KG_LIVE", "RSI_PROGRESS_FILE",
               "RSI_PROGRESS_OWNER", "PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT",
               "PYTEST_XDIST_TESTRUNUID")


def shared_imports() -> tuple:
    """tests/unit.py's import roots, which every leg also gets: one list for make test and the tiers."""
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        from unit import IMPORTS
    finally:
        sys.path.pop(0)
    return tuple(IMPORTS)


@dataclass
class Leg:
    name: str                      # "<unit> <tier>", "<unit> <tier> timing" or "<unit> cargo <dir>"
    unit: units_toml.Unit
    tier: str
    kind: str                      # pytest | timing | cargo
    argv: list
    cwd: Path
    workers: int = 1
    charge_gb: float = 0.0
    paths: list = field(default_factory=list)
    log: Path | None = None
    progress: Path | None = None
    proc: subprocess.Popen | None = None
    started: float = 0.0
    ended: float = 0.0
    peak_gb: float = 0.0
    rc: int | None = None
    status: str = "waiting"        # waiting | running | pass | red | hung | skipped
    note: str = ""
    failed: list = field(default_factory=list)
    passed_alone: list = field(default_factory=list)
    counts: str = ""


# ---- planning

def pytest_available(plugin: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(plugin) is not None


def leg_env(unit: units_toml.Unit, paths: list) -> dict:
    """The leg's environment: the unit's pythonpath first, then make test's import roots, testing/ (the plugin and
    the shared helpers) and the unit's own test folders, so a test imports its folder's helpers by name."""
    env = {k: v for k, v in os.environ.items() if k not in DROPPED_ENV}
    entries = [*unit.pythonpath, *shared_imports(), "testing", *(p for p in unit.tests if (ROOT / p).is_dir())]
    seen, roots = set(), []
    for e in entries:
        if e not in seen:
            seen.add(e)
            roots.append(str(ROOT / e))
    env.update(KBOX_MCP_OFFLINE="1", SASS_SCHED_DATA=str(ROOT / "scheduler"), PYTHONNOUSERSITE="1",
               PYTHONPATH=os.pathsep.join(roots))
    # pytest-xdist and pytest-timeout load by their entry points, as in a pytester run inside a test
    env.pop("PYTEST_DISABLE_PLUGIN_AUTOLOAD", None)
    if sys.platform != "linux":            # the suites' platform skips are no bug here (rsi_pytest.skips_allowed)
        env.setdefault("RSI_SKIPS_OK", "1")
    return env


def pytest_argv(tier: str, paths: list, workers: int, timing: str, extra: list) -> list:
    argv = [sys.executable, "-m", "pytest", "-c", str(HERE / "pytest.ini"), "--rootdir", str(ROOT),
            "--import-mode=importlib", "-q", "-rfE", "--tier", tier, "--timing", timing]
    if workers > 1 and timing != "only":
        argv += ["-n", str(workers), "--dist", "loadgroup"]
    return [*argv, *extra, *paths]


def count_test_files(paths: list) -> int:
    """How many test files ``paths`` (repo-relative folders or files) hold: more workers than files buys little."""
    n = 0
    for p in paths:
        path = ROOT / p.split("::")[0]
        n += sum(1 for _ in path.rglob("test_*.py")) if path.is_dir() else 1
    return max(1, n)


def plan(units: list, tiers: tuple, extra: list, cargo: bool, cores: int, jobs: int | None,
         budget: float, only: dict | None = None) -> list:
    """The legs of a run. ``only`` ({unit name: [test paths]}) narrows each unit to those paths (make quick)."""
    legs = []
    for unit in units:
        paths = only.get(unit.name, []) if only is not None else unit.test_paths()
        for tier in tiers:
            if tier not in unit.tiers or (only is not None and not paths):
                continue
            name = f"{unit.name} {tier}"
            missing = [m for m in unit.requires if not pytest_available(m)]
            if missing:
                legs.append(Leg(name, unit, tier, "pytest", [], ROOT, status="skipped",
                                note=f"needs {', '.join(missing)}, which this environment lacks ({unit.guide})"))
                continue
            if not paths:
                legs.append(Leg(name, unit, tier, "pytest", [], ROOT, status="skipped",
                                note=f"no tests in {', '.join(unit.tests) or 'units.toml'} yet"))
                continue
            gbw = unit.gb_per_worker(tier)
            cap = jobs or unit.max_jobs(tier, cores) or max(1, cores // 2)
            workers = membudget.workers_that_fit(budget, gbw, min(cap, count_test_files(paths)))
            if not pytest_available("xdist"):
                workers = 1
            charge = membudget.leg_charge_gb(workers, gbw, unit.gb_leg_min(tier))
            legs.append(Leg(name, unit, tier, "pytest", pytest_argv(tier, paths, workers, "defer", extra),
                            ROOT / unit.cwd, workers, charge, paths))
    if cargo and shutil.which("cargo"):
        for unit in units:
            for ws in unit.cargo:
                if (ROOT / ws / "Cargo.toml").is_file():
                    legs.append(Leg(f"{unit.name} cargo {ws}", unit, "cpu", "cargo",
                                    ["cargo", "test", "--locked", "--release", "--manifest-path",
                                     str(ROOT / ws / "Cargo.toml")], ROOT, 2, 4.0))
    elif cargo:
        legs.append(Leg("cargo", units[0], "cpu", "cargo", [], ROOT, status="skipped",
                        note="cargo is not on PATH, so no Rust tests ran"))
    return legs


def timing_leg(leg: Leg, extra: list) -> Leg | None:
    """The serial leg for the tests ``leg`` deferred: none when its plugin recorded that it would select none."""
    record = leg.progress.with_suffix(".timing.json") if leg.progress else None
    if record and record.is_file():
        try:
            if not json.loads(record.read_text()).get("selected"):
                return None
        except (OSError, ValueError):
            pass
    elif not leg.unit.timing.get(leg.tier):
        return None
    return Leg(f"{leg.name} timing", leg.unit, leg.tier, "timing",
               pytest_argv(leg.tier, leg.paths, 1, "only", extra), leg.cwd, 1,
               membudget.leg_charge_gb(1, leg.unit.gb_per_worker(leg.tier), leg.unit.gb_leg_min(leg.tier)),
               leg.paths)


# ---- running

def start(leg: Leg, log_dir: Path) -> None:
    slug = re.sub(r"[^\w.-]+", "_", leg.name)
    leg.log, leg.progress = log_dir / f"{slug}.log", log_dir / f"{slug}.progress"
    env = leg_env(leg.unit, leg.paths)
    env["RSI_PROGRESS_FILE"] = str(leg.progress)
    with open(leg.log, "wb") as out:
        out.write(f"$ (cd {leg.cwd} && {' '.join(leg.argv)})\n".encode())
        out.flush()
        leg.proc = subprocess.Popen(leg.argv, cwd=leg.cwd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
    leg.started, leg.status = time.monotonic(), "running"


def kill_group(proc: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def finish(leg: Leg) -> None:
    leg.ended, leg.rc = time.monotonic(), leg.proc.returncode
    text = leg.log.read_text(errors="replace") if leg.log and leg.log.exists() else ""
    summary = [line for line in text.splitlines() if line.startswith("[rsi] ")]
    if summary:
        leg.counts = " ".join(w for w in summary[-1].split() if re.match(r"(passed|failed|error|skipped|xfailed)=", w))
    leg.failed = sorted({GROUP_SUFFIX.sub("", m.group(1))
                         for m in re.finditer(r"^(?:FAILED|ERROR) (\S+::\S+?)(?: - .*)?$", text, re.M)})
    if leg.status == "hung":
        return
    if leg.rc == 0:
        leg.status = "pass"
    elif leg.rc == 5 and leg.kind == "timing":
        leg.status, leg.note = "pass", "no timing tests"
    elif leg.rc == 5 and leg.tier not in leg.unit.must_select:
        # the tier is declared, but its tests may not exist yet, or a make quick narrowed the leg to none of them
        leg.status, leg.note = "pass", f"no test in the {leg.tier} tier"
    else:
        leg.status = "red"
        if leg.rc == 5:
            leg.note = f"the {leg.tier} tier selected no test, and units.toml's must_select says it must"


#: pytest options by which a caller narrows the tests a leg selects, as a named path does
SELECTING = ("-k", "-m", "--deselect")


def caller_selects(options: list, named: list) -> bool:
    """Whether the caller's own arguments narrow the selection: a named test path, or a -k, -m or --deselect, its
    value apart, after "=", or attached to a short option (-kEXPR)."""
    return bool(named) or any(a in SELECTING or a.startswith("--deselect=") or a[:2] in ("-k", "-m")
                              for a in options)


#: why a caller's selection may have found nothing besides itself: tests left out before pytest reads its -k
EMPTY_WHY = "your -k, -m, --deselect or test path selected no test in this run"
EMPTY_OPTIN = "; a test that opts in by an environment variable (optin_env) is left out while it is unset"
EMPTY_SAMPLED = ("; this run samples the slow tests (--rotate), so the ones it matches may be outside this slot's "
                 "sample: WHOLE=1, or a run without --regular, runs them all")


def empty_note(sampled: bool) -> str:
    return EMPTY_WHY + (EMPTY_SAMPLED if sampled else "") + EMPTY_OPTIN


def refuse_empty_selection(legs: list, sampled: bool = False) -> bool:
    """True, with each leg that selected nothing turned red, when no pytest or timing leg of a run whose caller
    narrowed the selection (caller_selects) selected a test, no leg at all included: a mistyped -k or a path with no
    test of the tier never reads as green. One leg that selects nothing beside one that runs tests stays a pass,
    since a -k or path meant for one unit, tier or the timing leg need not match the others."""
    ran = [leg for leg in legs if leg.kind in ("pytest", "timing") and leg.rc is not None]
    if any(leg.rc != 5 or leg.status == "hung" for leg in ran):
        return False
    for leg in ran:
        leg.status, leg.note = "red", empty_note(sampled)
    return True


def hung_tests(leg: Leg) -> list:
    """The tests the progress file shows started and not finished (rsi_pytest's progress lines)."""
    started: dict = {}
    try:
        for line in leg.progress.read_text(errors="replace").splitlines():
            kind, _, rest = line.partition("\t")
            nodeid = rest.split("\t", 1)[0]
            if kind == "S":
                started[nodeid] = True
            elif kind == "R":
                started.pop(nodeid, None)
    except OSError:
        pass
    return list(started)


def run_legs(legs: list, log_dir: Path, budget: float, cores: int, extra: list, quiet: bool = False) -> None:
    """Run ``legs`` (and the timing legs they call for) within ``budget`` GB and ``cores`` workers."""
    waiting = sorted([leg for leg in legs if leg.status == "waiting"], key=lambda leg: -leg.charge_gb)
    timing: list = []
    running: list = []
    last_sample = 0.0
    while waiting or running or timing:
        used_gb = sum(leg.charge_gb for leg in running)
        used_cores = sum(leg.workers for leg in running)
        for leg in list(waiting):
            fits = used_gb + leg.charge_gb <= budget and used_cores + leg.workers <= max(cores, leg.workers)
            if fits or not running:
                waiting.remove(leg)
                start(leg, log_dir)
                running.append(leg)
                used_gb += leg.charge_gb
                used_cores += leg.workers
                if not quiet:
                    print(f"[tier] start {leg.name}: {leg.workers} worker(s), charged {leg.charge_gb:.1f} GB "
                          f"of {budget:.1f}", flush=True)
        if not waiting and not running and timing:
            leg = timing.pop(0)            # timing legs run one at a time, after everything else
            start(leg, log_dir)
            running.append(leg)
            if not quiet:
                print(f"[tier] start {leg.name}: alone", flush=True)
        time.sleep(0.5)
        now = time.monotonic()
        if now - last_sample >= 3:
            last_sample = now
            groups = membudget.group_rss_gb()
            for leg in running:
                leg.peak_gb = max(leg.peak_gb, groups.get(leg.proc.pid, 0.0))
        for leg in list(running):
            if leg.proc.poll() is None and now - leg.started > LEG_DEADLINE_S:
                leg.status = "hung"
                leg.note = f"killed after {LEG_DEADLINE_S:.0f} s; still running: {', '.join(hung_tests(leg)[:3])}"
                kill_group(leg.proc)
            if leg.proc.poll() is not None:
                running.remove(leg)
                finish(leg)
                if not quiet:
                    print(f"[tier] {leg.status:5} {leg.name} in {leg.ended - leg.started:.0f} s {leg.counts}",
                          flush=True)
                if leg.kind == "pytest" and leg.status in ("pass", "red"):
                    follow = timing_leg(leg, extra)
                    if follow:
                        legs.append(follow)
                        timing.append(follow)


def rerun_alone(leg: Leg, log_dir: Path) -> None:
    """Rerun each failed test of ``leg`` by itself, serially, to tell a failure under load from a steady one."""
    import flake_ledger
    for nodeid in leg.failed[:RERUN_MAX]:
        argv = [a for a in leg.argv if a not in leg.paths]
        argv = _without_xdist(argv) + [nodeid]
        env = leg_env(leg.unit, leg.paths)
        out = subprocess.run(argv, cwd=leg.cwd, env=env, capture_output=True, text=True,
                             timeout=LEG_DEADLINE_S, stdin=subprocess.DEVNULL)
        (log_dir / "alone.log").open("a").write(f"$ {' '.join(argv)}\n{out.stdout}{out.stderr}\n")
        if out.returncode == 0:
            leg.passed_alone.append(nodeid)
    if leg.passed_alone:
        flake_ledger.record(leg.unit.name, leg.tier, leg.passed_alone)


def _without_xdist(argv: list) -> list:
    out, skip = [], 0
    for i, a in enumerate(argv):
        if skip:
            skip -= 1
            continue
        if a == "-p" and i + 1 < len(argv) and argv[i + 1] == "xdist":
            skip = 1
            continue
        if a in ("-n", "--dist"):
            skip = 1
            continue
        out.append(a)
    return out


# ---- reporting

def report(legs: list, log_dir: Path, wall_s: float, meta: dict) -> int:
    width = max((len(leg.name) for leg in legs), default=10)
    print(f"\n{'leg':{width}}  status   seconds  peak GB  est GB  tests")
    for leg in legs:
        secs = f"{leg.ended - leg.started:7.0f}" if leg.ended else "      -"
        over = " OVER ITS ESTIMATE" if leg.charge_gb and leg.peak_gb > leg.charge_gb else ""
        print(f"{leg.name:{width}}  {leg.status:7} {secs}  {leg.peak_gb:7.1f}  {leg.charge_gb:6.1f}  "
              f"{leg.counts}{over}{'  ' + leg.note if leg.note else ''}")
        if leg.passed_alone:
            print(f"{'':{width}}  {len(leg.passed_alone)} of its failures passed alone (a failure under load, "
                  f"still a bug): {', '.join(leg.passed_alone[:5])}")
    red = [leg for leg in legs if leg.status in ("red", "hung")]
    print(f"\n[tier] {len(legs) - len(red)} of {len(legs)} legs green in {wall_s:.0f} s; logs in {log_dir}")
    if red:
        print("[tier] red: " + "; ".join(f"{leg.name} ({leg.log})" for leg in red))
    record = dict(meta, wall_s=round(wall_s, 1), legs=[{
        "name": leg.name, "unit": leg.unit.name, "tier": leg.tier, "kind": leg.kind, "status": leg.status,
        "rc": leg.rc, "seconds": round(leg.ended - leg.started, 1) if leg.ended else None, "workers": leg.workers,
        "charge_gb": round(leg.charge_gb, 2), "peak_gb": round(leg.peak_gb, 2), "counts": leg.counts,
        "failed": leg.failed, "passed_alone": leg.passed_alone, "note": leg.note, "log": str(leg.log or "")}
        for leg in legs])
    (log_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    return 1 if red else 0


# ---- entry points

def default_slot() -> int:
    """The regular tier's slot when none is named: HEAD's first-parent commit count mod ROTATE_N, so each
    commit moves on to the next slot."""
    try:
        n = subprocess.run(["git", "-C", str(ROOT), "rev-list", "--count", "--first-parent", "HEAD"],
                           capture_output=True, text=True, timeout=30).stdout.strip()
        return int(n) % ROTATE_N
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def log_dir_for_run() -> Path:
    base = os.environ.get("TIER_LOG_DIR")
    if base:
        d = Path(base)
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        d = cache / "rsi-tier" / "runs" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    d.mkdir(parents=True, exist_ok=True)
    return d


def select_units(names: str | None) -> list:
    every = units_toml.load()
    if not names:
        return every
    by = units_toml.by_name(every)
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in by]
    if unknown:
        raise SystemExit(f"tier: no unit named {', '.join(unknown)} in units.toml (units: {', '.join(by)})")
    return [by[n] for n in wanted]


#: pytest options whose value can follow as a separate argument, which is then not a test path
VALUED = {"-k", "-m", "-p", "-c", "-n", "--ignore", "--ignore-glob", "--deselect", "--rootdir", "--basetemp",
          "--confcutdir", "--timing", "--rotate", "--part", "--only-test", "--dist", "--timeout"}


def split_paths(extra: list) -> tuple[list, list]:
    """(pytest options, test paths) of the arguments after `--`: a path is an argument that names an existing file
    or folder under extra-tests/, with or without a ``::test`` part, and is not an option's value."""
    options, paths = [], []
    for before, arg in zip([None, *extra], extra):
        target = (ROOT / arg.split("::")[0]).resolve()
        if before not in VALUED and not arg.startswith("-") and target.is_relative_to(ROOT / "extra-tests") \
                and target.exists():
            paths.append(str(target.relative_to(ROOT)) + ("::" + arg.split("::", 1)[1] if "::" in arg else ""))
        else:
            options.append(arg)
    return options, paths


def by_unit(units: list, paths: list) -> dict:
    """{unit name: the ``paths`` its test folders hold}."""
    out: dict = {}
    for p in paths:
        owner = units_toml.test_owner(units, p.split("::")[0])
        if owner is None:
            raise SystemExit(f"tier: {p} is in no unit's test folders (units.toml `tests`)")
        out.setdefault(owner.name, []).append(p)
    return out


def run(args, extra: list, only: dict | None = None, rotate: str | None = None, record: bool = True) -> int:
    tiers = tuple(t.strip() for t in args.tier.split(",") if t.strip())
    bad = [t for t in tiers if t not in units_toml.TIERS]
    if bad:
        raise SystemExit(f"tier: unknown tier {', '.join(bad)} (tiers: {', '.join(units_toml.TIERS)})")
    units = select_units(args.units)
    extra, named = split_paths(extra)
    narrowed = caller_selects(extra, named)
    if named:                      # run just these files or tests, each in its own unit's leg
        only = by_unit(units, named)
    cores = int(os.environ.get("KG_CPUS") or os.cpu_count() or 1)
    budget = membudget.budget_gb()
    if rotate:
        extra = ["--rotate", rotate, *extra]
    if record:
        extra = ["--record-durations", *extra]
    legs = plan(units, tiers, extra, args.cargo, cores, args.jobs, budget, only)
    if args.list:
        for leg in legs:
            print(f"{leg.name}: {leg.status} {leg.note or ' '.join(leg.argv)}")
        return 0
    log_dir = log_dir_for_run()
    print(f"[tier] tiers {','.join(tiers)}, {len([leg for leg in legs if leg.status == 'waiting'])} legs, "
          f"budget {budget:.1f} GB, {cores} cores{', sample ' + rotate if rotate else ''}; logs in {log_dir}",
          flush=True)
    if sys.platform != "linux" and os.environ.get("RSI_SKIPS_OK", "1") == "1":
        print(f"[tier] on {sys.platform} a skipped test is reported, not a failure (RSI_SKIPS_OK=1); the tiers are "
              "strict on Linux", flush=True)
    t0 = time.monotonic()
    previous = signal.getsignal(signal.SIGINT)

    def stop(signum, frame):
        for leg in legs:
            if leg.proc and leg.proc.poll() is None:
                kill_group(leg.proc)
        raise SystemExit(130)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        run_legs(legs, log_dir, budget, cores, extra)
        empty = narrowed and refuse_empty_selection(legs, sampled=bool(rotate))
        for leg in legs:
            if leg.status == "red" and leg.failed and leg.kind != "cargo" and not args.no_rerun:
                rerun_alone(leg, log_dir)
    finally:
        signal.signal(signal.SIGINT, previous)
    meta = {"tiers": list(tiers), "sample": rotate, "budget_gb": round(budget, 1), "cores": cores,
            "units": [u.name for u in units]}
    code = report(legs, log_dir, time.monotonic() - t0, meta)
    if empty:
        print(f"[tier] red: {empty_note(bool(rotate))}", flush=True)
    return 1 if empty else code


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], prog="testing/tier.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the tiers' legs")
    add_run_options(r)
    r.add_argument("--regular", nargs="?", const="auto", default=None, metavar="K/N",
                   help=f"the regular tier: every test recorded under 0.25 s or never recorded, and one slot in "
                        f"{ROTATE_N} of the slower ones (default: HEAD's commit count mod {ROTATE_N}; SLOT=K)")
    return p


def add_run_options(r) -> None:
    r.add_argument("--tier", default="cpu", help="comma-separated tiers (cpu, corpus, gpu, modal, browser)")
    r.add_argument("--units", default=os.environ.get("UNITS") or None, help="comma-separated unit names")
    r.add_argument("--jobs", type=int, default=None, help="workers per leg (default: what memory and cores allow)")
    r.add_argument("--no-cargo", dest="cargo", action="store_false", help="leave the Cargo test legs out")
    r.add_argument("--no-rerun", action="store_true", help="do not rerun a red leg's failures alone")
    r.add_argument("--list", action="store_true", help="print the legs and their commands, run nothing")


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    args = parser().parse_args(argv)
    rotate = None
    if args.regular is not None:
        slot = os.environ.get("SLOT")
        rotate = args.regular if args.regular != "auto" else f"{int(slot) if slot else default_slot()}/{ROTATE_N}"
    return run(args, extra, rotate=rotate)


if __name__ == "__main__":
    sys.exit(main())
