# Test tiers: what runs when, and what it costs

The repository has more tests than a workstation can run after every change, so the tests are split by how
much they cost and when they are worth it. Every test belongs to one unit (`units.toml`) and one tier, and the
tier runner in `testing/` ([testing/README.md](../../testing/README.md)) runs them.

| Command | What runs | When |
|---|---|---|
| `make test` | About 30 files of the riskiest CPU checks, as plain pytest (`tests/unit.py`) | Before every commit; seconds |
| `make extra-tests` | Every other file under `extra-tests/`, as plain pytest (`tests/extra.py`) | When you want everything without the runner |
| `make quick` | The cpu tests your change reaches, as tier legs | While you work, and before you push |
| `make check-regular` | Every cpu, corpus and browser test recorded under 0.25 s or never recorded, every test marked `tree_scan`, one slot in 16 of the slower ones, and the Rust tests | Before a merge to `main` |
| `make check-extreme` | Every cpu, corpus and browser test, and the Rust tests | Before a release, and before a change to a pinned schema, engine or scheduler bundle |
| `make check-gpu` | The gpu and modal tiers, which no other target runs | With a CUDA device, or KernelBox through `KBOX_MCP_URL` |

`make test` and `make extra-tests` do not load the runner's pytest plugin, so they ignore tiers and run what
their environment allows. The `check-*` targets and `make quick` load it, and a test then runs only in its own
tier.

## The tiers

A test's tier is its mark, and a test with none is `cpu`.

- **cpu** needs nothing but the checkout and the runner's environment: no GPU, no network, no CUDA toolkit
  unless the test says so with `optin_env`.
- **corpus** reads large data a checkout may not hold in full: the scheduler bundle (the `sched_bundle`
  fixture), a SASS corpus (`corpus_root`), or a long gate over many kernels.
- **browser** drives the web pages in Chromium (the `browser` fixture).
- **gpu** runs kernels on a CUDA device or through KernelBox (`kbox_boundary`).
- **modal** talks to a real Modal environment (`modal_app`).

A unit declares the tiers it has tests in (`tiers` in `units.toml`). A leg of a declared tier that selects no
test is red, so a unit cannot silently lose a tier, and a test of a tier its unit does not declare fails its
run, so no test sits where no target runs it.

## How the regular tier's sample is chosen

The rule is `--rotate K/N` in `testing/rsi_pytest.py`, which `testing/tier.py run --regular` passes to every
pytest leg.

- A test's cost is its recorded duration, `~/.cache/rsi-tier/durations/<unit>.json`, which every tier run
  updates. A test recorded under 0.25 s (`rsi_pytest.ROTATE_S`), or never recorded, runs every time.
- A test recorded at 0.25 s or more belongs to one slot of 16 (`tier.ROTATE_N`): the first 32 bits of the
  sha256 of its repo-relative id, mod 16. It runs when the run's slot is its own. The cases of one parametrized
  test fall in different slots, so each run samples a wide sweep, and the 16 slots together run every case.
- A test marked `tree_scan` runs every time. Such a test (an import ratchet, a lint, a layer table) reads the
  files it checks instead of importing them, so no import edge leads a change to it. `scripts/tree_scan_lint.py`,
  one of `make lint`'s lints, refuses a test that lists and reads the tree without the mark.
- The run's slot is `SLOT=K` when given, else HEAD's first-parent commit count mod 16, so each commit moves on
  to the next slot.
- `run.json` records the sample as `"sample": "K/16"`, and each leg writes the tests it left out to
  `<leg>.rotated.txt` beside its log.

Durations belong to the machine that recorded them. A machine with none treats every test as unrecorded and
runs everything, so the first regular run on a new machine costs as much as an extreme one.

## What a regular run cannot tell you

A regression that only a slow test catches is found when that test's slot comes up, which is within 16 runs,
not in the next one. When that is too late for a change, run the tests you care about by name
(`uv run testing/tier.py run -- extra-tests/<unit>/test_x.py`) or run the extreme tier.

## make quick

`make quick` (`testing/affected.py`) takes every file that differs from the merge base with `main`, committed or
not, and selects the test files that changed, sit under a changed `conftest.py`, import a changed Python file
directly or through other modules, or name a changed file in their text. It adds the `tree_scan` tests of every
unit the change reaches, and the `cargo test` of a Cargo workspace with a changed file. `QUICK_ARGS=--list`
prints the selection and why each file is in it. When the selected tests' recorded time passes 10 minutes, each
leg runs the regular tier's sample of its slow tests and keeps the changed test files whole; `WHOLE=1` runs
everything selected, and `SAMPLE=PCT` keeps only PCT % of the reached files that did not change.

The import graph over-approximates: a module that many others import, such as `rsi_core`, reaches most of the
suite. `QUICK_ARGS="--depth 1"` follows one hop only.

## Timing tests

A test with a wall-clock budget or a race window is marked `timing`. Its unit's parallel leg leaves it out, and
after every parallel leg has finished it runs in a serial leg of its own, `<unit> <tier> timing`, one leg at a
time, so that no other leg disturbs its clock.

## Measured costs

On an Apple Silicon Mac, with `KG_CPUS=6` and `--jobs 4`, before the full suites moved into `extra-tests/`
(about 240 test files):

| Run | Wall time | Notes |
|---|---|---|
| `make test` | 14 s (pytest 10.7 s) | 513 tests |
| `make check-extreme TIER_ARGS=--no-cargo` | 173 s | 23 legs; the corpus and browser legs had no tests yet |
| `make quick`'s selection | 0.2 s warm, 6.5 s with no import cache | 2,270 Python files parsed |

The suites before the move held about 77,700 tests in about 3,000 files. There the extreme tier took 72 to 89
minutes and about 15 to 18 CPU-hours on a 128-thread Linux machine, with a memory peak of 64 to 71 GiB. The
regular tier at 0.25 s and 16 slots took 23 minutes and 3.2 CPU-hours on a 24-thread Linux machine with a 54 GB
budget, 22% of the extreme tier's CPU time. On that machine memory, not CPU, set the wall time: the largest legs
could not run side by side. Expect the same of a workstation, and give the runner `KG_MEM_MAX_GB` when other work
shares the machine.

## On macOS

The suites were written for Linux, where a skip in a tier run is a failure: a test that needs what a machine
lacks belongs in another tier or under `optin_env`. Many tests need Linux itself (`/proc`, `strace`, cgroups), so
on other systems the runner sets `RSI_SKIPS_OK=1` and a skip is reported instead of failing the run. The tiers
are strict on Linux only.
