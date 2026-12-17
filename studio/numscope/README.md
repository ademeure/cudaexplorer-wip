# numscope

**A numerical microscope for kernel accuracy.** Compare a candidate kernel's
output against a reference — for *anything*, from a single elementwise op to a
fused kernel with many inputs and **many outputs** — and get a rich, multi-axis
error picture with interactive plots, instead of a single "percent accurate"
number.

The core job: ingest a **candidate** output bundle and a **reference** output
bundle (both produced kernelbox/registry-side on the GPU) and analyze accuracy
per output. numscope never runs kernels — it only compares the resulting arrays,
so it works regardless of how many inputs/outputs a kernel has or where it ran.

numscope is a **standalone** package: its core depends only on `numpy`. `torch`
is imported lazily (only when you hand it a torch tensor), `mpmath` only for the
true golden, `h5py` only to read `.h5` bundles. It imports nothing from the
surrounding repo at module load and never imports KernelBox (KernelBox imports
numscope).

---

## Why (what it does differently)

It was inspired by [Herbie](https://herbie.uwplse.org/)'s lovely
accuracy-vs-value plot, but deliberately fixes the things that make a single
error score misleading:

| Problem with one error number | What numscope does |
| --- | --- |
| Error collapsed to one scalar | A **categorical taxonomy** (each output element classified) **plus the full ULP-error distribution** (percentiles, histogram, ECDF). |
| Bakes in which inputs "matter" | **Explicit, recorded broad-spectrum sampling** across the whole float range; error is shown **as a function of input/output regime**, so you see *where* a kernel is good or bad. |
| Weak on overflow→∞, NaN, near-zero | First-class IEEE-754 **pathology categories**: spurious/missing inf, spurious/missing NaN, sign error, normal/subnormal flush-to-zero, spurious-nonzero — counted separately from rounding. |
| FP64-centric | **Multi-reference**: candidate vs an mpmath **true golden**, vs the **correctly-rounded same dtype** (the *excess*/genuine-bug signal), and vs each dtype's **precision floor** (fp32/bf16/fp16). |

The key idea: comparing a candidate against the *true* math conflates
dtype-inherent limits with real bugs (an fp32 kernel *must* overflow at
`exp(89)`). numscope also compares against the **correctly-rounded same-dtype**
value, so a shared overflow becomes agreement and only genuine defects survive —
cleanly separating "your kernel overflows where fp32 must" from "your kernel
overflows too early."

---

## Install

`scripts/mkvenv.sh` already installs numscope editable in `studio/.venv`. To install it there by hand,
from the repo root:

```bash
uv pip install --python studio/.venv/bin/python -e studio/numscope            # core (numpy only)
uv pip install --python studio/.venv/bin/python -e "studio/numscope[all]"     # + torch, mpmath, h5py
```

Extras: `[golden]` (mpmath true value), `[torch]` (tensor inputs), `[h5]`
(read `.h5` bundles), `[all]`.

Merely adding the
monorepo root to `sys.path` is not sufficient because the package lives under
`studio/numscope`.

## The main path — compare any kernel's outputs

Hand numscope a candidate output bundle and a reference output bundle (single
array, list, or `{name: array}` for many outputs). Each output is compared on
its own dtype grid; floats get the full ULP/taxonomy analysis, int/bool outputs
get exact-match:

```python
import numscope as ns
# e.g. a fused layernorm kernel: bf16 `y`, fp32 `rstd`, int64 `mask`
rep = ns.compare_outputs(candidate_outputs, reference_outputs, op="fused_ln")
print(rep.render())                  # per-output table, worst output flagged
ns.save_html(rep, "fused.html")      # output selector + per-output interactive report
```

From disk (the kernelbox handoff — dump candidate + reference tensors, then):

```python
rep = ns.compare_files(
    "candidate.h5", "reference.h5", inputs="inputs.h5", op="fused_ln"
)  # .h5/.npz/.npy; aligned inputs become localization axes
```

For multidimensional RMSNorm/transformer outputs, pass the same-shape activation
and any output-shaped broadcast context (for example `batch`, `token`, `head`,
`channel`, or row RMS), or an explicit flat length-N axis, through `inputs={...}`.
For matmul, raw `A`/`B` do not
align with `M×N` output elements; pass broadcast row/column norms or conditioning
proxies instead. Non-aligned tensors are ignored and recorded in
`report.meta["input_axis_provenance"]`. Spatial HTML and bounded full-JSON
`position_slices` still localize output dimensions; those per-dimension slices
are marginal summaries, so use the exact worst record's joint `pos` for one
specific token/channel/row coordinate. Exact integer/boolean outputs currently
report flat mismatch indices; aligned inputs are recorded as
`ignored_exact_output` rather than presented as localization evidence.

## Quickstart — single op (the "mini" self-contained path)

When you don't have a reference handy, numscope can sample inputs and compute a
true (mpmath) golden itself — handy for quick analysis without the GPU:

```python
import numpy as np, numscope as ns

def my_log1p(xs):                    # the classic log(1+x) cancellation bug
    return np.log(1.0 + xs.astype(np.float32)).astype(np.float64)

rep = ns.profile_op("log1p", my_log1p, "float32")   # samples + golden chosen for you
ns.save_html(rep, "log1p.html")      # interactive report (metric/ref/category/zoom)

# compare against a KernelBox registry op's aten reference, no GPU (self-test):
from kernelbox.registry_ref import from_registry
rep = from_registry("exp", candidate=my_exp_fn)

# arbitrary arrays / reductions / matmul:
rep = ns.profile_arrays(candidate, truth_fp64, dtype="bfloat16", op="layernorm")
rep = ns.profile_reduction(my_sum, "float32", name="sum")   # error vs reduction size N

# how error scales with a *contracted* dim (matmul K, dot/reduction length):
# run(size, rng) -> (candidate_out, truth_fp64_out); every output element is
# tagged with its size, so the 1D plot shows the error distribution vs the size.
rep = ns.profile_sweep(run, "bfloat16", sizes=[1,2,4,...,8192], size_label="reduction size K")
```

A single matmul's *spatial* (`pos×pos`) map is just per-element dot-product
noise — K is contracted away. To see how matmul error grows with K you must
**sweep** K (`profile_sweep`): the typical band and the cancellation-driven
worst case then plot against K with a real distribution at each point.

**Binary ops** get a 2D `(a, b)` error-map heatmap (cancellation diagonal,
`b→0` ridge, overflow corners), with a metric selector + category filter:

```python
rep = ns.profile_binary("hypot", my_hypot_kernel, "float32")
ns.save_html(rep, "hypot.html")
```

**A/B several kernels** for one op, overlaid against the same golden + floor:

```python
rep = ns.profile_candidates("exp", {"v1": kern_v1, "v2": kern_v2}, "bfloat16")
```

### Interactive HTML

Every report is a self-contained, dependency-free page. The 1D plot has a live
y-**metric** selector (ULP / relative / absolute / correct mantissa bits / BF16
RNE mismatch / signed),
an **x-axis** selector (input value · output value · each 1:1 input · output
position dim), a **reference** selector (golden ↔ fp64 ↔ any you pass),
**category-filter** chips ("only pathologies" isolates spurious-inf/NaN across
the input range), log↔linear, and drag-to-zoom. The heatmap and multi-output
reports share these.

Every report also carries a **generalized 2D error map**: bin the compared
elements by *any two* axes (input value · output value · output position dims),
and color each cell by the aggregated error (max / p99 / p75 / median / mean / count)
for the chosen metric and reference. It subsumes the binary `(a, b)` plane (pick
two 1:1 inputs) and adds **spatial** maps (output `pos dim0 × pos dim1` — where
in the tensor the error lands) and **input × output** maps. ⚠ Pathology cells
are drawn in their vivid category color so they pop out of the error ramp.
(A reduction/contraction dim is summed away, so it is *not* an output-element
axis — position dims show the output's structure instead.)

Displayed dots are a bounded browser sample, but not a blind random sample:
numscope always pins candidate-disagreement special values and deterministic
worst-error representatives (ULP, absolute error, relative error above p50 ULP,
and lowest correct-mantissa-bits), then spends the remaining budget on uniform
position and optional random samples. The worst-offender tables and percentile
lines use full data.

## Quickstart — CLI

```bash
# the main path: compare candidate vs reference output bundles (.h5/.npz/.npy)
numscope outputs --candidate cand.npz --reference ref.npz --inputs inputs.npz --out report.html

# single-op self-tests (no GPU):
numscope reference exp --dtype float32     # a dtype's libm vs the TRUE golden
numscope binary hypot --dtype float32 --out hypot.html   # 2D (a,b) heatmap

# single output bundle from a kernel run (candidate vs golden for a named op):
numscope profile exp --candidate-npy out.npy --inputs-npy in.npy --dtype bf16

numscope list-golden     # ops with a true (mpmath) golden
numscope demo log1p --out demo.html      # demos: log1p | exp | hypot
```

A KernelBox registry op against its aten reference (no GPU), and the registry's op list:
`python -m kernelbox.registry_ref exp --dtype bfloat16`, `python -m kernelbox.registry_ref --list`.
Regenerate the full demo gallery (registry + binary + unary + 2D-map showcase
pages, plus an index) from `studio/kernelbox` with `python scripts/numscope_gallery.py [--out DIR]`.

## The kernelbox handoff

numscope never needs a GPU — it compares **arrays**. The candidate and reference
both come from the kernelbox/registry side; numscope ingests them:

```python
# kernelbox side: dump the candidate + reference output tensors (any # of outputs)
np.savez("cand.npz", **candidate_outputs)     # {name: array}
np.savez("ref.npz",  **reference_outputs)     # e.g. registry aten / an FP64 kernel
np.savez("inputs.npz", x=x)                   # optional aligned real input axes
```
```bash
numscope outputs --candidate cand.npz --reference ref.npz --inputs inputs.npz \
  --dtypes y=bfloat16,rstd=float32
```

`.h5` bundles need `h5py` and torchgraph's `tg_opdump`: its `decode` gives
bf16/fp8 values as exact float32 with their true dtype, which numscope uses as
the grid. Every dataset under `tensors/` is an output; a file without one is
refused. A remote GPU run must *dump* the
output tensors (for example to an `.h5` bundle) for numscope to ingest. For the **fp64 reference** numscope uses torch/numpy float64 — the
same reference kbox-arena's `kbox_fp64.py` uses — and an external FP64 kernel's output can be
passed as the reference bundle directly.

The main in-repo consumer is KernelBox's `scripts/aten_fp32_numscope.py`: it runs registry
ops' FP32 CUDA
kernel and aten reference on the GPU side, then feeds the output bundles
through `compare_outputs` to produce per-op reports. Two things to know when
reading those reports: the per-case pass/fail verdict is computed on **full
tensors** before numscope ever sees the data, while the aggregate analysis
bundles handed to `compare_outputs` may be subsampled (mismatch-preserving:
all mismatch/non-finite positions retained up to half the cap, so pathology
counts and worst-ULP stay exact; provenance in `meta["analysis_sample"]`).
Flags, sampling design, and current findings:
`docs/PRECISION_ANALYSIS.md` § `scripts/aten_fp32_numscope.py`.

---

## The error model

**ULP distance** is measured on the *candidate's* dtype grid (fp8 e4m3fn/fp16/
bf16/fp32/fp64) as `|candidate − truth| / ulp_size(truth)`, validated against
`np.nextafter`. It behaves sanely from subnormals to the overflow boundary.
`float8_e4m3fn` (1-4-3, max finite 448) has no numpy dtype and no infinity, so
its grid is a 128-entry magnitude table; rounding is round-to-nearest-even
straight from float64, and the top code stands in for the virtual +inf step so
an overflowing value never reports 0 ULP against 448. Torch's fp8 cast agrees
everywhere it stays finite (it stores NaN past the top, and it double-rounds
through float32 immediately beside a midpoint). `float8_e5m2` is NOT on the
grid — pass an explicit wider `dtype` for it.

**Correct mantissa bits** is a bucketed, monotone view of ULP distance. Values
within 0.5 ULP retain full precision; a 1 ULP miss loses one mantissa bit, 2-3
ULP loses two, and so on. In that mode, sampled HTML dots are dark green when
candidate and reference round to the same BF16 RNE value, and red otherwise.
The BF16 check rounds first, then treats BF16 zero/subnormal results as one
equivalence class for comparison.

**Taxonomy** (every element gets exactly one; ⚠ marks pathologies):

| category | meaning |
| --- | --- |
| `finite` | both finite & comparable; magnitude error in ULPs |
| `nan_match` / `inf_match` | agreement on NaN / same-signed ∞ |
| ⚠ `spurious_inf` / `missing_inf` | overflowed when it shouldn't / failed to overflow |
| ⚠ `spurious_nan` / `missing_nan` | produced / missed a NaN |
| ⚠ `sign_error` | finite, opposite (nonzero) sign |
| ⚠ `flush_to_zero` | reference is normal nonzero, candidate exactly 0 |
| ⚠ `flush_subnormal_to_zero` | reference is below-normal/subnormal nonzero, candidate exactly 0 |
| ⚠ `spurious_nonzero` | reference 0, candidate nonzero |

Each report carries several **series** against one shared truth: `candidate`
(vs golden), `excess (vs round-to-nearest)` (the genuine-defect signal), and a
`<dtype> floor` for each dtype (correctly-rounded vs golden — the inherent
precision floor). On the plot, the gap between the candidate curve and its floor
is the error the kernel *adds*.

## Reading a report

`render()` — compact terminal view (here: a deliberately sloppy fp32 `exp`):

```
numscope · exp · candidate=float32 · truth=golden(mpmath dps=50)
  sample: broad_spectrum n=4007 (log-uniform |x| over [2^min_exp, 2^max_exp], rounded to dtype grid)
  verdict: 1/4007 genuine defects (worst: missing_inf); excess p99=1.57e+04 ULP, max=9.42e+04 ULP; 33 dtype-inherent over/underflow vs math

  series                         p50      p99      max     within1ULP  flag(s)
 *candidate                           0 1.65e+04 9.42e+04    92.15%       34
 Δexcess (vs round-to-nearest)        0 1.57e+04 9.42e+04    92.41%        1
  float32 floor                       0   0.463   0.499   100.00%       35
  bfloat16 floor                      0   0.431     0.5   100.00%       35
  float16 floor                       0   0.414   0.491   100.00%       57

  genuine defects (vs correctly-rounded float32):
    missing_inf               1  (0.02%)
  dtype-inherent over/underflow vs math: 33
```

Each **series** is one ULP-error distribution vs its reference. `*candidate` is
the kernel vs the true golden; `Δexcess` is the genuine-defect signal (vs the
correctly-rounded fp32 value — dtype-inherent overflow cancels here, so only
33-vs-1 separates "must overflow" from a real bug); the `<dtype> floor` rows are
the best any kernel of that dtype could do. The candidate↔floor gap is the error
the kernel *adds*.

### Output for LLMs / MCP (JSON)

`rep.diagnose()` is one grounded paragraph (also embedded in the JSON):

> exp [float32] vs golden: 1/4007 genuine defects (worst: missing_inf); excess
> p99=1.57e+04 ULP … Finite error concentrates near input≈3.85 … ≈35595× the
> float32 rounding floor. Worst sample: input=88 → finite (ulp=9.4e+04,
> candidate=1.642e+38, truth=1.652e+38).

`rep.summary()` (compact) and `rep.to_dict()` (full) are JSON-safe (NaN/±inf →
`"nan"`/`"inf"`); `--json` on any CLI command emits `summary()`:

```
{ op, candidate_dtype, truth, sample, primary, verdict, diagnosis,
  series: { "<label>": {
      n, dtype, categories: {<cat>: {count, frac}}, pathologies, finite_compared,
      ulp:        {mean, rms, max, p50, p90, p99, p100},   # ULP-error stats
      within_ulp: {"0","0.5","1","2","4", ...},            # fraction within N ULP
      bias_ulp,                                            # mean signed ULP (+ = candidate high)
      rel:        {p50, p99, p100},                        # relative error
      headline } } }
```

Values are in ULPs of the candidate dtype unless named `rel` (relative) or
`bias` (signed ULP). `to_dict()` adds, per series, a `histogram`,
`regime_by_axis` (every aligned input/output axis), `regime_by_input` (the
backward-compatible primary axis), `regime_by_truth`, and `worst` (top offenders
with their input values) — concrete cases for an LLM to investigate. Compact
multi-output summaries preserve each float output's quantitative spectrum plus
its grounded verdict and localization diagnosis.

## Not in scope / future

- numscope **analyses** accuracy; it does not rewrite expressions the way Herbie
  does. A clean hook to shell out to Herbie for hard cases is a natural future
  addition.
- The float-ladder x-axis gives every binade equal width; ops whose interesting
  behavior lives in a few binades may look squished (use a focused input range).

## Layout

```
numscope/
  metrics.py     ULP machinery + IEEE-754 taxonomy + exact (int/bool) compare
  outputs.py     compare_outputs: multi-output (N-in/M-out) reference-vs-kernel
  ingest.py      compare_files: read .h5/.npz/.npy output bundles
  references.py  mpmath true golden + fp64 (libm) + correctly-rounded dtype refs
  sampling.py    broad-spectrum + special-value + critical-point samplers
  report.py      AccuracyReport: multi-reference/metric + A/B assembly, JSON
  report_plot.py the HTML plot payload (points, full-data bins, examples)
  binary.py      profile_binary: 2D (a,b) error-map heatmap for binary ops
  html.py        self-contained interactive HTML (1D / heatmap / multi-output)
  cli.py         `numscope` command line
  examples.py    runnable demos
  tests/         CPU-only regression suite
```

Run the tests from this directory with the canonical environment:
`../.venv/bin/python -m pytest tests -q`.
