# numscope: agent guide

## What it is

numscope compares a candidate's output arrays with a reference. It reports several error views, not one
score: ULP distance on the candidate's own dtype grid, an IEEE-754 pathology taxonomy and several references,
as a table, JSON or a self-contained HTML report. It reads arrays and dumped files and never runs a kernel.
KernelBox's `run_cubin@1` `numscope` option and KernelScope's `numscope_diff` route call it.

## Commands

- **Test**, CPU only: `make extra-tests ARGS="extra-tests/numscope"` at the root. KernelBox's numscope hook
  has its own tests in `extra-tests/kernelbox/test_numscope_*.py`.
- **CLI.** `python -m numscope <verb>`, with `outputs`, `studio`, `profile`, `reference`, `binary`,
  `list-golden` or `demo`. `--json` prints the summary.

## Rules

- **Import only numpy at load time.** Load `torch`, `mpmath`, `h5py` and `tg_opdump` on the path that needs
  them, because KernelBox imports numscope inside every GPU container. Never import KernelBox, which imports
  numscope.
- **Names other units import.** Never rename or drop `numscope.json_safe`, because KernelScope imports it.
- **Two ULP definitions.** Never compare a numscope ULP number with one from `kernelbox/error.py`
  (`compute_errors`, `ulp_error`), because the two can disagree.

## Docs

- [docs/AGENT_REFERENCE.md](docs/AGENT_REFERENCE.md): entry points, a task router, invariants, pitfalls,
  inputs and outputs, the directory map.
- [README.md](README.md): the error model, reading a report, the JSON shape and the KernelBox handoff.
