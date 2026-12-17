# numscope agent reference

This is the reference for agents and developers working in `studio/numscope/`, with the commands and rules
that [the README](../README.md) leaves out. Read the section a task needs.

## The numscope guide

### Overview

Numerical accuracy analysis: compare a candidate's output arrays with a
reference and report several error views (ULP distance, error categories,
references), not one score.

### What it is

- The engine compares arrays and never runs a kernel: a GPU run dumps its
  tensors and numscope reads the files. The `scripts/` drivers do run code and
  feed the engine: `aten_fp32_numscope.py` runs the registry's CUDA kernels on a
  local GPU (its CPU test checks planning only), and the `sweep_*.py` sweeps run
  PyTorch ops on either device (their CPU tests run real sweeps).
- Floats get ULP (unit in the last place) distance on the candidate's own
  dtype grid, an IEEE-754 pathology taxonomy and several references
  (mpmath golden, the correctly rounded same dtype, each dtype's floor).
  Ints and bools get an exact match.
- Output: a terminal table, JSON for agents (`summary()`, `to_dict()`,
  `diagnose()`) and a self-contained HTML report.
- A flat package: `pyproject.toml` maps `numscope` to this directory.
- Callers: KernelBox's `run_cubin@1` `numscope` option
  (`kernelbox/_numscope_hook.py`: `compare_arrays`/`compare_exact`,
  `compare_outputs`, `to_html_multi`, each from the package; it attaches
  summaries, never raw values, plus the HTML as an artifact); KernelScope's
  `/api/numscope_diff` and run verdicts (`serve/numscope_ops.py`,
  `serve/run/verdict.py`: `compare_files`, `save_html` and `json_safe`).

### Entry points

- Python (`__init__.py`): `compare_outputs` (`outputs.py`), `compare_files`
  (`ingest.py`, .h5/.npz/.npy), `profile_op`, `profile_arrays`,
  `profile_sweep` (`report.py`), `profile_binary` (`binary.py`),
  `save_html` (`html.py`), `metrics.compare_arrays`.
- CLI `python -m numscope` (`cli.py:main`): `outputs`, `profile`,
  `reference`, `binary`, `list-golden`, `demo`; `--json` prints `summary()`.
- KernelBox drives numscope over its reference registry: the registry FP32
  accuracy report on a GPU (`../kernelbox/scripts/aten_fp32_numscope.py`, the
  main in-repo consumer), the precision sweeps and the demo gallery (same
  dir), and `python -m kernelbox.registry_ref` (a registry op against its
  aten reference).

### Common tasks

| Task | Start at | Proof |
|---|---|---|
| ULP or taxonomy bug | `metrics.py` | `tests/test_metrics.py`, `tests/test_edge_cases.py` |
| Multi-output compare | `outputs.py:compare_outputs` | `tests/test_outputs.py` |
| Reading a bundle file | `ingest.py:compare_files` | `tests/test_ingest.py` |
| References and samplers | `references.py`, `sampling.py` | `tests/test_references_sampling.py` |
| JSON or HTML report | `report.py`, `report_plot.py`, `html.py` | `tests/test_report.py`, `tests/test_html.py` |
| Registry FP32 sweep (KernelBox's) | `../kernelbox/scripts/aten_fp32_numscope.py` | `../kernelbox/tests/test_aten_fp32_numscope.py` |

### Test tiers

- cpu only: `uv run tests/extra.py extra-tests/numscope` from the repository root.
- GPU data reaches numscope as dumped arrays; there is no gpu tier.

### Pitfalls

- `.h5` is read with `h5py` plus `tg_opdump.format.decode` (bf16 and fp8
  arrive as exact float32 with their true dtype). The pyproject `h5` extra
  lists only `h5py`; `tg_opdump` comes from the torchgraph distribution.
- Renaming `json_safe`, or dropping it from `__init__.py`, would break
  KernelScope's `/api/numscope_diff` and its run verdicts.
- KernelBox's `sweep_*.py` and `error_budget.py` use `kernelbox/error.py`,
  not `metrics.py`.

### Data and env overrides

- Inputs: candidate and reference bundles (`.h5`, `.npz`, `.npy`, arrays
  or `{name: array}` dicts), optional aligned inputs.
- Output: `*.numscope.html` and `summary()` JSON; the KernelBox MCP stores
  the HTML as an artifact.
- One env knob: `NUMSCOPE_PROFILE_HTML=1` logs the HTML
  and plot build times to stderr (`html.py`, `report_plot.py`).

### Directory map

| Path | What |
|---|---|
| `metrics.py` | ULP machinery, taxonomy, exact compare |
| `outputs.py`, `ingest.py` | multi-output compare; bundle readers |
| `references.py`, `sampling.py` | golden and dtype references; samplers |
| `report.py`, `report_plot.py`, `html.py`, `*_template.html` | report, JSON, plot payload, HTML |
| `binary.py` | 2D binary-op maps |
| `cli.py`, `examples.py` | CLI and demos |

## Rules

Paths are relative to `studio/numscope/`.

- Measure ULP distance on the candidate dtype's grid, checked against `np.nextafter`. `float8_e5m2` is not on the
  grid, so pass an explicit wider `dtype`.
- Give every element exactly one taxonomy category, and count pathologies apart from rounding error.
- Treat the excess series (against the correctly rounded same dtype) as the defect signal, because a
  dtype-inherent overflow is agreement, not a bug.
- Keep special values and the worst errors in the bounded HTML dot sample, and compute tables and percentiles
  over the full data.
