# Authoring kernels from scratch → run → visualise → save

The "write code as text, automatically visualise results" workflow.

> **2026-09-23.** The KernelScope Author pane (deleted 2026-08-19) and the
> serve ops behind it (`/api/author_run`, `/api/author_report`,
> `/api/suite_run`, `/api/harness_run`) are gone. The Python front door, the
> `.h5` format and the HTML report below are current.

## The front door

### `kbox.author_case` / `author_suite` — Python, portable, no GPU

`studio/kernelbox/python/kernelbox/authoring.py`. Compose a CUDA source, seeded
input specs, and a **host-torch reference** into a self-describing `.h5`. Runs
entirely on CPU (this host has no GPU) — inputs + reference outputs are
generated with a static seed and written as exact bytes, so determinism travels
with the file.

```python
import kernelbox as kbox
kbox.author_case("saxpy.h5",
    kernel_source=SRC, func_name="saxpy",
    inputs=[kbox.input_spec("f32",[1024],name="x"),
            kbox.input_spec("f32",[1024],name="y")],
    reference=lambda t: 2.0*t.x + t.y,          # host torch, t is name-keyed
    grid=[4,1,1], block=[256,1,1], seed=7)
```

`author_suite(dir, ..., cases=[kbox.case("small",{"n":16},seed=1), ...])` writes
one file per case (grid/block/defines may be `case -> value` callables).
Examples: `studio/kernelbox/examples/authoring/` — 6 kernels (saxpy, gelu, row
softmax/layernorm, tiled matmul, row cumsum) + `author_all.py` (regenerates the
gitignored `data/`).

## The on-disk format (one convention, every consumer)

Flat `load_test` convention — input datasets `in00_<name>`, `in01_<name>`, …
(order-prefixed because HDF5 iterates alphabetically and the positional launch
binds `[*inputs, *outputs, uint32 n]`); outputs `expected_0`, `expected_1`, ….
Optional `got_0`, `got_1`, … record what the CANDIDATE actually produced,
next to the reference: every loader (`kernelbox.h5.load_test`) SKIPS
`got_*`, so re-running the file stays
launch-identical while accuracy tooling diffs got-vs-expected in place (the
H5 explorer's diff tab auto-pairs them; role badge `got`). The producer is
`author_case(candidate=…, candidate_label=…)`, which records a host-side
stand-in.
The kernel source, entry, seed, `grid`/`block`/`smem`, `defines`, `n`, and the
input/output specs ride in the file's HDF5 attrs (`__attrs__`) — the file fully
describes itself. The TENSORS (inputs + `expected_<i>`) are read unchanged by
`kbox iterate` (`h5` / `h5_suite` state) and the H5 explorer.

Caveat: those consumers read only the tensor datasets and DROP the file
attrs. So the
attrs are a self-describing *record*; re-executing an authored `.h5` needs a
driver that reads them back (kernel source + geometry + `n` + params) and puts
them in the run/test state. They are not auto-applied on reload.

## Running authored define-driven kernels

The example kernels are parameterized by compile-time `#define`s (COLS, TILE, …).
`run_cubin` now **forwards NVRTC `defines`** to the worker (they were silently
dropped before — `kernelbox/mcp/validate.py` `validate_run_cubin_item`), so a
define-driven source kernel runs over the boundary.

## Accuracy reports — "H5 → HTML", TorchGraph-style

`python -m kernelbox.report -o out.html case1.h5 case2.h5 …` renders one or
more case files into ONE self-contained HTML report (no external fetches):
per-output metric cards (max |err|, RMSE, max rel, ULP max/p99, mismatches
at the recorded tolerances, exact %), an error-vs-input-value scatter
(elementwise cases — WHERE an approximation diverges), a block-max |err|
heatmap over the output's index space, log|err| + ULP histograms, and
worst-offender tables. Multiple files become a variant comparison
(identical-input detection, overlay scatter, grouped ULP histogram, timing
bars from recorded boundary timings). The raw .h5 bytes ride along base64
with an inline H5Web browser — the prebuilt bundle from the torchgraph
sibling (`torch_graph/h5web_bundle/`) resolved as an ARTIFACT (env
`KBOX_H5WEB_BUNDLE_DIR` overrides the parent walk; CDN fallback at view
time when absent). Python API: `kernelbox.report.report_html(paths, out=…)`.

## The GELU lab — the worked variants example

`studio/kernelbox/examples/authoring/gelu_lab.py`: four GELU implementations
— exact erf scalar (`gelu_erf.cu`), llm.c tanh scalar (`gelu.cu`),
float4/LDG.128 ×4 exp2-tanh (`gelu_tanh_x4.cu`), and the aten registry's C
kernel (`kernelbox.ref_kernels.registry` "gelu", `GELU_APPROXIMATE=0` via
an explicit `params` binding) — authored on identical seeded inputs
(uniform [-6,6]) against the exact-erf reference, rendered into one
combined report. It records honest host SIMULATIONS as `got_*`
(`got_kind=host-sim:…`). The tanh approximation's ~4.7e-4 error bump
near |x|≈2 is plainly visible in the overlay scatter; the exp2 variant adds
a visible ULP-tail on top.

## Projects — save/load everything

`serve/project_ops.py` — `/api/project_save|projects|project_load|
project_delete`. A project is the durable JSON bundle to reconstruct an
EXPERIMENT: the harness (reference + input/output specs + dims + seed +
geometry + defines + tolerances) plus `attempts` `[{name, source, function,
grid?, block?, smem?, defines?, params?}]` and `baseline`/`selected`
(attempt names); top-level `source`/`function` stay the selected attempt
for v1 readers, and old single-kernel projects load as one attempt.
Hermetic (pure state under `<data_dir>/projects/`, available on
`--no-allow-run`); id is a filesystem-safe slug (re-save overwrites);
path-escape attempts are sluggified.

## Verified

Tests: `test_authoring` (kbox composer), `test_authoring_examples` (the
examples and the GELU lab), `test_project_ops`. The 2026-07-20 live runs of
the deleted `/api/author_run` path are in the legacy repo's history.
