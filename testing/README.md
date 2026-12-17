# testing: the test runner

This folder holds the repository's test runner. `make test` and `make extra-tests` do not use it: they stay the
plain, quick pytest runs of `tests/unit.py` and `tests/extra.py`. The runner is what `make quick` and the
`make check-*` targets run, and [docs/dev/TEST_TIERS.md](../docs/dev/TEST_TIERS.md) says what each tier runs and
when to run it.

| File | What it does |
|---|---|
| `tier.py` | Runs each unit's tests of the chosen tiers as concurrent pytest legs (`make check-regular`, `check-extreme`, `check-gpu`) |
| `affected.py`, `depgraph.py` | `make quick`: the tests a change reaches, through the import graph and by name |
| `rsi_pytest.py`, `pytest.ini` | The pytest plugin every leg loads: tier marks, the timing mark, the sample, durations, and the rules below |
| `units.py` | The one reader of `units.toml` |
| `membudget.py` | The memory budget and each leg's charge and peak |
| `sample.py` | `make quick SAMPLE=PCT`'s file sample |
| `flake_ledger.py` | The tests that failed in a run and passed alone (`make flakes`) |
| `soak.py` | Runs tests many times side by side, to prove a flake fix under load |
| `module_clock.py`, `standin.py`, `row_rw_fixture.py`, `wait.py` | Helpers the suites import by name |

The runner's own tests are in `extra-tests/testing/`.

## Where tests live

Every unit in `units.toml` names its test folders in `tests`, all under `extra-tests/`, one folder per unit as a
rule (`extra-tests/kernelscope/` for the `kernelscope` unit). Every folder under `extra-tests/` belongs to exactly
one unit, which `extra-tests/testing/test_units.py` checks, so a new folder needs a line in `units.toml`.

A suite folder looks like this:

```
extra-tests/kernelscope/
  conftest.py          fixtures for this folder (optional)
  kshelpers.py         helpers, imported by plain name: from kshelpers import make_kernel
  test_*.py            the tests
  fixtures/            data the tests read
```

A leg's `sys.path` holds, in this order, the unit's `pythonpath` from `units.toml`, the import roots of
`tests/unit.py` (`IMPORTS`), `testing/` and the unit's own test folders. So a test imports the unit's packages,
the shared helpers (`from module_clock import Clock`) and its folder's helpers by name. A test finds the
repository root as `Path(__file__).resolve().parents[2]`. A leg runs pytest from the repository root, unless the
unit sets `cwd` in `units.toml`, which suits a suite whose tests open files by paths relative to the unit's own
folder.

## Run the tests

```sh
uv run testing/tier.py run --units kernelscope                        # one unit's cpu tests
uv run testing/tier.py run --tier cpu,corpus --units kernelbox,core   # several units and tiers
uv run testing/tier.py run -- extra-tests/kernelbox/test_x.py         # one file, in its unit's leg
uv run testing/tier.py run -- extra-tests/kernelbox/test_x.py::test_y -x
uv run testing/tier.py run --units kernelscope --list                 # the legs and their commands
make quick                                                            # what your change reaches
make check-extreme UNITS=kernelscope TIER_ARGS=--no-cargo
```

Everything after `--` goes to pytest. An argument there that names a file or folder under `extra-tests/` replaces
the unit's test folders, so only those tests run. A plain pytest run of one file with the plugin is
`pytest -c testing/pytest.ini --rootdir . --import-mode=importlib <file>`, with the same `PYTHONPATH` as a leg,
which `--list` prints.

## How a run works

`tier.py` plans one leg per unit and tier the unit declares in `tiers`. A leg runs
`python -m pytest --tier <tier> --timing defer -n <workers>` over the unit's test folders. Its workers are as many
as its test files, the unit's `jobs` cap and half the cores allow, and no more than the memory budget holds at
the unit's `gb_per_worker`. A leg is charged its workers times `gb_per_worker`, and at least the unit's
`gb_leg_min`. The runner starts the largest legs first and a leg only while its charge fits what the running legs
leave of the budget and its workers fit the free cores. A leg bigger than the whole budget runs alone.

The budget is `KG_MEM_MAX_GB` when set, else the memory available when the run starts (the cgroup's room too, on
Linux) less `KG_MEM_RESERVE_GB`, which defaults to 10% of the machine's memory and at least 2 GB. `KG_CPUS`
overrides the core count. Every 3 seconds the runner reads the resident memory of each leg's process group, and
the summary prints each leg's peak beside its charge, with `OVER ITS ESTIMATE` when the peak was higher. Raise
the unit's figure in `units.toml` when you see that.

Tests marked `timing` leave the parallel leg and run afterwards in a serial leg of their own, one leg at a time,
so that no other leg disturbs their clocks. Each Cargo workspace a unit lists in `cargo` is a leg of
`check-regular` and `check-extreme` when `cargo` is on `PATH`, and `--no-cargo` leaves them out.

A leg that runs longer than `TIER_LEG_DEADLINE` seconds (3 hours by default) is killed, and the summary names
the tests it was still running, from the progress file the plugin writes. When a leg is red, the runner reruns
each of its failed tests alone, at most 20. A test that then passes failed under load, which is still a bug in
the test or the code, so the leg stays red, and the test goes into the flake ledger, which `make flakes` prints.

Each run writes `<leg>.log`, `<leg>.progress`, `alone.log` and `run.json` to `TIER_LOG_DIR`, else
`~/.cache/rsi-tier/runs/<UTC time>/`. The plugin records each test's duration in
`~/.cache/rsi-tier/durations/<unit>.json` (`RSI_DURATIONS_DIR`), which the regular tier's sample and the order
of the legs read. Durations recorded on a busy machine only add tests and lower recorded ones.

## The rules the plugin enforces

These hold in every leg, and `extra-tests/testing/test_rsi_pytest.py` proves that removing any line tagged
`# guard: <name>` in `rsi_pytest.py` turns one of its controls red.

- **Tiers.** A test has the tier of its mark (`cpu`, `corpus`, `gpu`, `modal`, `browser`), or `cpu` with none. A
  fixture can imply a tier: `kbox_boundary` is `gpu`, `browser` is `browser`, `sched_bundle` and `corpus_root`
  are `corpus`, `modal_app` is `modal`. A test of a tier its unit does not declare in `units.toml` fails the run,
  because no target would ever run it.
- **No silent passes.** A module that collects no test fails, and so does a skip under `--tier`: a test that
  needs something this machine lacks belongs in another tier, or under `optin_env("NAME", ...)`, which deselects it
  while the variable is unset. A known red is carried only as `xfail(strict=True, reason="#<issue>: ...")`. A run
  whose own `-k`, `-m`, `--deselect` or test path selects no test in any leg (the timing leg included), or in no
  leg at all, is red too; a declared tier with no tests yet passes and says so, unless the unit's `must_select`
  names it.
- **Timing.** A wall-clock budget or a race window is marked `timing` and runs in the serial timing leg.
- **Sample.** `--rotate K/N` runs every test recorded under 0.25 s or never recorded, every test marked
  `tree_scan` and one slot in N of the slower ones (`docs/dev/TEST_TIERS.md`).
- **Nets.** Every test sees a Modal environment that does not exist unless it is marked `modal_live`, and a
  real `modal deploy` from a test is refused. No test may signal pid 1 or below, or its own process group.
- **Helpers.** `nonempty(xs, what)` fails a check over nothing, and `two_arches(arches, key)` picks sm_100a and
  one other arch for a test that asserts the same thing on each arch.

## Related tools

- `python3 testing/soak.py --rounds 10 --jobs 8 <test>` reruns tests side by side to prove a flake fix.
- `python3 testing/flake_ledger.py report` lists the tests that failed under load most often.
