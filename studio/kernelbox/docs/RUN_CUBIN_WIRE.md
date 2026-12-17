# `run_cubin@1` Wire Reference

`run_cubin@1` is the JSON execution contract between KernelBox MCP tools and
the GPU worker in `kernelbox.one_off_run`, whose module docstring is the full item
schema (`kbox_help('run_cubin')` is the agent-facing version). It executes pre-built cubins or
NVRTC CUDA C++ sources without importing or executing untrusted caller Python.

## Payload Shape

A single item (`run_cubin@1`) accepts top-level keys including:

- Kernel input (exactly one):
  - `cubins_b64`: list of base64-encoded cubin blobs, paired with `func_names`.
  - `kernel_source`: string or list of CUDA C++ source strings, paired with
    `func_names` (1..16 distinct kernels in one source or one per source), optional
    `defines`, optional `kernel_scratch_mib`, optional `math`
    (`"fast"` default or `"ieee"`), and optional `return_compiled`.
- Execution plan and item-level launch context:
  - `plan`: validated declarative launch plan (`{"steps": [...]}`), with
    optional `vars`.
  - `n`: item-level scalar context (`int >= 1`, default `1`) used when
    resolving plan expressions and output specs.
  - `cooperative`, `exec_side`, `exec_supplemental`, `exec_sm_count`,
    `exec_coschedule`, and `launch_attrs` (cluster, L2 window, smem carveout).
- Inputs and outputs:
  - `inputs`: list of input tensor specs (up to `_MAX_INPUTS`) supporting
    `"spec"` (e.g. `"float32;n=n"`), `"distribution"` (`"randn"` / `"normal"`,
    `"rand"` / `"uniform"`, `"randint"`, `"bernoulli"`, `"special"`,
    `"zeros"`, `"ones"`, `"arange"`, `"raw"` with `"data_b64"` and optional
    `"encoding"`, or `"file"` with `"path": "staging/<name>"`), plus optional
    distribution params (`"mean"`, `"std"`, `"low"`, `"high"`, `"p"`) and
    `"transform"` (`seed` lives on the item or `repeat` as `"seed": int`).
  - `outputs`: list of output buffer specs (`"spec"`, optional `"seed"`
    supporting `"data_b64"`, `"fill"`, `{"pattern": ...}` from
    `kerneltools.seed_patterns`, `"file": "staging/<name>"`, `"page_side"`,
    `"side_hash"`, `"sm_side"`, and `"sm_supplemental"`, optional `"return"`,
    optional `"expected"`, and `"role"` in `{"output", "input", "probe"}`).
- Reliability, benchmarking, and diagnostics:
  - `benchmark`: timing controls (`benchtime`, `warmup`, `launches`, `l2_mode`,
    `pre_steps`, power/clock sampling, optional reference compare).
  - `l2_start` and `warm_steps`: item-level L2 state preparation (`"full-clean"`,
    `"full-dirty"`, `"warm"`, `"none"`) and explicit warmup steps.
  - `eval_timeout_s`: per-launch watchdog (extended automatically when
    `sanitizer` or `coredump` diagnostics are enabled).
  - `salvage`: live arena snapshots taken before and after killing a hung worker.
  - `own_session` and `share_identical_cubins`: session isolation controls for
    grouped batches.


## Minimal Example

```json
{
  "kernel_source": "extern \"C\" __global__ void add1(const float* x, float* y, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] + 1.0f; }",
  "func_names": ["add1"],
  "seed": 42,
  "inputs": [{"dtype": "float32", "shape": [256], "distribution": "randn"}],
  "outputs": [{"spec": "float32;n=256", "return": {"mode": "inline"}}],
  "plan": {
    "steps": [{
      "kernel": 0,
      "grid": [2, 1, 1],
      "block": [128, 1, 1],
      "params": [{"ptr": "input", "idx": 0}, {"ptr": "output", "idx": 0}, {"scalar": "int32", "value": 256}]
    }]
  }
}
```

## Batch Modes and Reference Ordering

`evaluate_run_payloads` (object path) and `evaluate_run_payloads_json` (JSON
wire path) share `_BatchContext` for seed memoization (`_BatchSeedMemo`) and
cross-item reference tracking (`new_refs_ctx`).

- `batch_session=False`: each item runs in an isolated `KernelSession` via
  `_run_isolated` (`_evaluate_run_payload`) and tears down its worker and GPU
  arenas in `RunContext.finish`.
- `batch_session=True`: adjacent state-equivalent items share one `KernelSession`
  via `_evaluate_grouped_objects` (at most `_MAX_GROUP_ENTRIES = 62` cubin
  entries per group so two cubin scrub kernels fit alongside them). Every output
  and scratch buffer is scrubbed before each item; compare items default to
  separate sessions unless explicit `own_session=false` opts in, and if
  destruction after a fault is unconfirmed, remaining items in that group fail
  closed with `aborted_after_destroy_failure` without running.

## Limits and Refusal Contracts

- Batch length is capped at `_MAX_RUN_BATCH_ITEMS`; oversized batches return a
  single batch-rejection envelope instead of launching.
- Raw JSON payloads are capped at `_MAX_RUN_PAYLOAD_BYTES`; object payloads pass
  `_check_object_payload_size`.
- Unknown top-level payload keys, malformed plans, missing mangled/extern
  symbols, output byte totals exceeding `output_bytes_cap`, and requested
  `return_compiled` on pre-built `cubins_b64` payloads fail validation before
  GPU execution.
- Seeded outputs are preserved across step 0 unless `clear_outputs=true` is
  explicitly requested (which zeroes all outputs and records a warning).
- Unconfirmed arena teardown marks the session `_poisoned` and attaches
  `teardown_error` rather than silently reusing leaked GPU memory.
