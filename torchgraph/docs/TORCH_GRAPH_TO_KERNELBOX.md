# torch_graph ↔ kernelbox data flow

This doc is the single reference for how `torch_graph/` (aten graph capture) hands work off to `studio/kernelbox/` (CUDA kernel iterate loop). It covers the CUDA reference registry, the op-dump format, the `kbox_render` contract, and a worked end-to-end example. It is written so an agent can read it once and then correctly execute tasks like "add a new op to the registry and verify with `kbox batch`" or "capture a model and replay one fragment in `kbox iterate`".

## 1. Overview — what hands off to what

```
  PyTorch model / training step
            │
            ▼
  torch_graph.capture_aten_graphs()                  (torch_graph/export.py)
  torch_graph.extract_training_step()                (torch_graph/extract.py)
            │  → AtenCapture (FX fw/bw graphs + source map)
            ▼
  ┌─────────────────────────────┬──────────────────────────────┐
  │                             │                              │
  ▼                             ▼                              ▼
 aten .py file             H5 tensor dump               CUDA ref registry
 (export_aten_program)     (dump_grouped_tensors)       cuda_ref_kernels/registry.py
            │                   │                              │
            │                   ▼                              │
            │             torch_graph.kbox_render              │
            │             render(h5, "unique", out=dir)        │
            │                   │                              │
            │                   ▼                              │
            │             <stem>_kbox/*.py                     │
            │             (init_once + run, h5_suite)          │
            │                   │                              │
            └──────────┬────────┴──────────────────────────────┘
                       ▼                                      ▼
              kbox iterate <file>.py                   kbox batch --registry \
              (hot-reload, verify, bench)               torch_graph.cuda_ref_kernels.registry
```

Handoff surfaces:

- **aten `.py` file** (`export_aten_program`): editable pure-aten program; rarely consumed by kernelbox directly but is the source for inline-CUDA replacements (§6).
- **Op dump** (`dump_grouped_tensors` in `torch_graph/op_dump.py`; format `torchgraph-opdump@2`, [OPDUMP_FORMAT.md](OPDUMP_FORMAT.md)): self-describing bundle of the selected tensors + per-group op records + source metadata, read through `tg_opdump`. This is the primary bridge to kernelbox.
- **kbox test scripts** (`torch_graph.kbox_render.render` in `torch_graph/kbox_render.py`): small `init_once()` + `run(inputs)` files that point at per-test `.h5` data files and follow the kernelbox iterate contract ([ITERATE.md, "Test File Contract"](../../studio/kernelbox/docs/ITERATE.md#test-file-contract)).
- **run_cubin items for a hosted KernelBox** (`kbox <h5> --remote`, `torch_graph/kbox_remote.py`): one registry-kernel item per captured op, checked against its captured output through the MCP (§5.1).
- **`kernelbox.ref_kernels.registry`** (file `studio/kernelbox/python/kernelbox/ref_kernels/registry.py`; `torch_graph.cuda_ref_kernels` is its import alias): the dict `OPS` of 241 aten reference kernel entries (roughly one per Core Aten IR op), consumed directly by `kbox batch --registry` (`_run_registry` in `studio/kernelbox/python/kernelbox/batch_cli.py`). Needs the `kbox` extra (`torchgraph/docs/EXTRACT_MODIFY_RUN.md`, "Install"). Check the size with `python -c "from torch_graph.cuda_ref_kernels.registry import OPS; print(len(OPS))"`.

## 2. The shared surface: `cuda_ref_kernels/registry.py`

Every op is registered with the declarative `op(name, ...)` DSL in
`registry.py`, which lowers through `registry_dsl.make_entry(...)` and
writes into the global `OPS` dict:

```python
op("mm", kernel=_MM_KERNEL,
   dims={"M": dim(256, perf_multiple_of(256), min=1),
         "K": dim(256, perf_multiple_of(256), min=1),
         "N": dim(256, perf_multiple_of(256), min=1)},
   tensors=[_stable_f32("A", ("M", "K")),
            _stable_f32("B", ("K", "N"))],
   outputs=[f32_out("C", ("M", "N"))],
   expected=lambda t, d: [torch.ops.aten.mm.default(t.A, t.B)],
   plan=launch("A", "B", out("C"), u32("M"), u32("K"), u32("N"),
               threads=["N", "M"], block=[16, 16]))
```

### 2.1 Schema

| Field | Type | Purpose |
|------|------|---------|
| `kernel` | `str` (CUDA source) | A full `extern "C" __global__ void k(...)` CUDA kernel source. For trivial ops the `_unary()`/`_binary()` helpers in `registry.py` template it. The current registry should contain real kernels only; copy-body placeholder scans are retained as regression checks. |
| `tensors` | `list[TensorSpec]` | Named input tensor specs such as `f32("x", ("N", "C"))` or `i64("idx", "n")`. The DSL generates `inputs(dims, seed)` from these specs. |
| `outputs` | `list[OutputSpec]` | Named output specs such as `f32_out("C", ("M", "N"))`. These become the kbox output buffers and shape metadata. |
| `dims` | `dict[str, int | DimSpec]` | Default and fuzzable dimensions. Use `dim(...)` plus rules such as `min=`, `perf_multiple_of(...)`, `values=`, or `power_of(...)` when the test runner may vary a dimension. |
| `params` / `derived` | `dict` | Scalar constants and derived expressions, e.g. `derived={"total": "N * C * H * W"}`. They are available to `expected` as `d[...]` and to `launch(...)` params. |
| `expected` | `callable(TensorArgs, dims) → [Tensor]` | Ground truth. Must return a **list** of tensors. `TensorArgs` exposes named inputs (`t.x`, `t.weight`) and index access. Use `.flatten()` only when the registered output spec is intentionally flat. |
| `plan` | `LaunchSpec | dict | False` | Declarative launch plan. Most entries use `launch(...)`, `out(...)`, `u32(...)`, and friends; `plan=False` is for entries that should not export a launch plan. |
| `paths` | `tuple[PathSpec]` | Optional dimension-specialized implementations with predicates and defines. Use this when an op has multiple kernel variants. |
| `dispatch` | `callable(inputs, kernel, dims) → [Tensor]` or `None` | Optional legacy/custom launch override. New entries should prefer `plan`. |
| `atol` | `float` | Absolute tolerance for normal inputs (default `1e-5`). |
| `fuzz_atol` | `float` | Tolerance for adversarial inputs (`--fuzz`, `--probe`). Defaults to `atol`. NaN/inf mismatches are NEVER tolerated regardless of this value — the historical `>= 1e20` carve-out was removed 2026-06-12 (see the §7 gotcha; a guard test pins that no op carries `fuzz_atol >= 1e20`). |

### 2.2 Canonical example: `gelu` (elementwise auto launch)

(DSL illustration — the LIVE gelu entry has since been post-hoc upgraded with
an explicit `_GELU_KERNEL`, an `approximate` flag, an explicit plan, and
`semantic_variants`; see `registry.py`. The shape below remains the canonical
*minimal* entry form.)

```python
op("gelu",
   kernel=_unary("(x * 0.5f * (1.0f + erff(x * 0.7071067811865476f)))"),
   tensors=["x"],
   expected=lambda t, d: [torch.ops.aten.gelu.default(t.x)])
```

Annotated:

- `op("gelu", ...)` — name is the `torch.ops.aten.<name>` key kernelbox will look up.
- `kernel=_unary(...)` — expands to a full `extern "C" __global__ void k(const float *in0, float *out0, unsigned int n)` kernel that reads `x = in0[i]` and writes `out0[i] = <expr>`. The kernel knows nothing about `gelu`; the math is entirely in the CUDA expression.
- `tensors=["x"]` — shorthand for a default float32 1D input named `x`.
- `expected=lambda t, d: [...]` — the reference. Returns a list of length 1.
- Omitted fields default through the DSL: `dims={"n": 1024}`, one default output, auto launch plan, `atol=1e-5`, `fuzz_atol=atol * 1.2`.

### 2.3 Canonical example: `mm` (2D grid, declarative launch)

```python
op("mm", kernel=_MM_KERNEL,
   dims={"M": dim(256, perf_multiple_of(256), min=1),
         "K": dim(256, perf_multiple_of(256), min=1),
         "N": dim(256, perf_multiple_of(256), min=1)},
   tensors=[_stable_f32("A", ("M", "K")),
            _stable_f32("B", ("K", "N"))],
   outputs=[f32_out("C", ("M", "N"))],
   expected=lambda t, d: [torch.ops.aten.mm.default(t.A, t.B)],
   atol=1e-2, rtol=1e-2, fuzz_atol=8192.0, fuzz_rtol=5e-2,
   plan=launch("A", "B", out("C"), u32("M"), u32("K"), u32("N"),
               threads=["N", "M"], block=[16, 16]))
```

Here the output spec is 2D, so `expected` returns the raw `mm` output
shape. The launch plan passes input pointers, output pointer, and
`M/K/N` scalars to the kernel and maps the output axes to a 2D launch
grid via `threads=["N", "M"]`.

### 2.4 Per-op source of truth

Use **registry entries** (`op(...)` in `registry.py`) for aten reference
kernels. Registry mode runs under `kbox batch --registry` with multi-seed,
size-fuzz, fuzz, and probe support. The old standalone per-op files were
deleted after drifting from `registry.py`; do not add new `aten_*.py`
siblings.

## 3. `torch_graph/kbox_render.py` contract

| Function | Purpose |
|----------|---------|
| `list_groups(dump, section, strategy)` | The replayable `tg_opdump.Group` records of (section, strategy), with `section`/`strategy`/`index` filled in. `dump` is a path or an open `tg_opdump.Dump`. |
| `render(dump, select, *, out, section=None, strategy="line", validate=False, groups=None)` | `select="group"`: one script per group (`groups=` narrows it). `"unique"`: structurally identical groups share one `grp_<fn>.py` over an `h5_suite`; the rest as `"group"`. `"section"`: one chained script at `out` (a file path), every op of the section topologically sorted. Returns the written paths. |
| `detect_unique_groups(groups)` | The buckets `"unique"` uses: groups whose ops match once tensor names are made positional (`I0`/`O0`). |
| `kbox_cli()` | `python -m torch_graph kbox <h5> [--section ...] [--strategy ...] [--list \| --group SEL \| --all \| --chain] [--validate] [--out-dir ...]`. |

Consumes: one op dump, `torchgraph-opdump@2` or `@1` (through the v1
adapter); see [OPDUMP_FORMAT.md](OPDUMP_FORMAT.md). Scripts are printed from
the op records (call + tagged arguments). Nothing parses Python text.

Emits, per group:

1. A `.py` script with:
   - A docstring: group name, tensor metadata table, op summary, and the `kbox iterate <file>` command to run it.
   - `init_once()` returning `{"h5": "data/<name>.h5"}` or `{"h5_suite": "data/grp_<fn>/"}`.
   - `def run(inputs):` — one local per op (`addmm = torch.ops.aten.addmm.default(inputs.p2, ...)`). A name the group has not produced yet is read from `inputs` (`inputs["copy"]` when the name clashes with a `TensorDict` attribute). Returns `[<last_meaningful_outputs>]`.
2. A data file: `data/<stem>.h5` (or a `data/grp_<fn>/` directory for uniquified suites). Keys are the FX names for inputs and `expected_<name>` (or `expected_<i>_<name>`) for expected outputs. bf16/fp16 are stored as float32 plus a `torch_dtype` attr; fp8 as its raw bytes plus `torch_dtype` and `stored_as`, which kernelbox decodes through `tg_opdump`. A captured non-contiguous layout rides a `torch_strides` attr.

File naming (`_group_filename`):

- `fw_NNN_<primary_op>.py` for forward
- `bw_NNN_<primary_op>.py` for backward
- `opt_NNN_<primary_op>.py` for optimizer
- `grp_<module_type_snake>.py` or `grp_<primary_op>.py` for uniquified structures

**`watch_files`**: generated scripts do *not* emit a `watch_files` key — only `h5` or `h5_suite`. Kernelbox's iterate loop (`_collect_watch` in `studio/kernelbox/python/kernelbox/iterate.py`) auto-watches the referenced h5/h5_suite paths; a test file can additionally declare either a module-level `watch_files = [...]` list or a `"watch_files"` key in the state dict to add extra watched paths.

Group selection: `list_groups` filters by `section` (`forward`/`backward`/`optimizer`) and `strategy` (`"line"` or `"module"` — matching the `group_by` passed to `dump_grouped_tensors`).

## 4. Op dump schema

The format (layout, records, argument tags, storage encodings, version 1) is
specified in [OPDUMP_FORMAT.md](OPDUMP_FORMAT.md); `tg_opdump` is its one
reader. In short:

```
/_meta          attrs: format = "torchgraph-opdump@2", sections, num_groups,
                       graph_code(s), primal_map, tensor_namespace_* (fw+bw)
/_meta/records  gzip JSON: {"sections": {label: [group records with their ops]}}
/tensors        each tensor once: p0, add_3 ... (one graph); fw__p0, bw__d0 ... (fw+bw)
/<label>/<group>/<N_op>/input::fp32::2x16x32___add_3    hard links, for h5web browsing
```

Short-name convention (`short_name` in `torch_graph/_utils.py`): `primals_N → pN`,
`tangents_N → dN`, everything else kept verbatim. In a true combined dump the
kind prefix is applied after shortening. `tg_opdump` resolves names by section,
prefers the declared prefix and falls back to legacy flat keys; a sectionless
lookup returns no result when both copies exist.

Forward/backward AOT graphs routinely share saved tensors under the same FX
name but attach different section-specific provenance. The old flat merge
therefore overwrote metadata even when the underlying values were equal.
Namespacing every combined root preserves both metadata records and also makes
the schema safe for custom captures with different values. Backward saved
tensors do not receive positional forward parameter names or forward
assignment aliases; their valid source-line/module attribution is retained.

Browse link names: `"<tag>::<dtype_short>::<shape>___<display_name>"` where `tag ∈ {input, output}`, `dtype_short` uses the `_DTYPE_SHORT` map (`torch_graph/op_dump.py`, e.g. `fp32`, `bf16`, `i64`), shape is `x`-joined, and `display_name` is the human alias (or short FX name). These are HDF5 hard links — zero data duplication across sections or ops. The records list them, so no reader parses the names.

Fragments: `dump_grouped_tensors` only processes `capture.forward_graphs[0]` and `capture.backward_graphs[0]` . Multi-fragment models (graph breaks) are not unpacked into separate sections by this dumper — callers wanting per-fragment H5s must iterate fragments externally.

Sections dict → H5 layout:

- Single graph, single strategy: `"<strategy>"` or `"groups"`.
- Multiple strategies: one section per strategy name (e.g. `"line"`, `"module"`).
- `which="both"` (or `inputs_only=True`): `"<kind>/<strategy>"` (e.g. `"forward/line"`, `"backward/line"`).

Validation references: `extra-tests/torchgraph/test_h5_roundtrip.py` checks dtype preservation, `extra-tests/torchgraph/test_kbox_render.py` exercises the full pipeline on CPU and GPU, and `extra-tests/torchgraph/test_opdump_golden.py` pins the rendered scripts, their replay values and every reader's decode on both format versions.

## 5. End-to-end worked example

Minimal recipe for a small MLP (adapted from `extra-tests/torchgraph/test_kbox_render.py`):

```python
# capture.py
import torch, torch.nn as nn
from torch_graph.export import capture_aten_graphs
from torch_graph.op_dump import dump_grouped_tensors
from torch_graph.kbox_render import render

class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32); self.fc2 = nn.Linear(32, 16); self.ln = nn.LayerNorm(16)
    def forward(self, x):
        return self.ln(self.fc2(torch.relu(self.fc1(x))))

device = "cuda" if torch.cuda.is_available() else "cpu"   # capture runs on CPU too
model = SmallMLP().to(device)
x = torch.randn(2, 16, device=device)

# a. capture: forward + backward, with the model's real tensors recorded
#    (inputs go positionally, not as a tuple; without record_real_tensors
#    the dump falls back to synthetic data for every parameter)
_, capture = capture_aten_graphs(model, x, run_backward=True,
                                 loss_fn=lambda out: out.sum(),
                                 record_real_tensors=True)

# b. dump H5
dump_grouped_tensors(capture, "mlp.h5", group_by=["line"], which="both",
                     include_params=True)

# c. generate kbox scripts
paths = render("mlp.h5", "unique", out="mlp_kbox/", section="forward")
print(paths)
```

Running it:

```bash
python capture.py
# → mlp_kbox/grp_linear.py (both Linear layers, one h5_suite),
#   fw_001_detach.py (relu + detach), fw_003_native_layer_norm.py, and mlp_kbox/data/

# d. iterate one (local CUDA GPU + the KernelBox build)
kbox iterate mlp_kbox/fw_001_detach.py --once
```

Steps a-c run on CPU with the torch_graph-only install. `kbox iterate` needs kernelbox, a local CUDA GPU and the full KernelBox setup (`make -C studio/kernelbox setup` builds the `kbox` CLI; `torchgraph/docs/EXTRACT_MODIFY_RUN.md`, "Install"). With only a hosted KernelBox, use §5.1.

Or via CLI (`torch_graph/__main__.py`; `--list` prints the groups, `--group SEL` renders some of them, `--chain` one chained script):

```bash
python -m torch_graph kbox mlp.h5 --section forward --strategy line --out-dir mlp_kbox/
```

`dump_capture_bundle` (`torch_graph/capture_artifacts.py`) runs `dump_grouped_tensors` then `render(..., "unique")` in one call.

**e. What a passing verification looks like.** `kbox iterate <file> --once` prints a single line showing max-abs-diff between `run()` output and `expected_*` datasets, e.g.:

```
PASS fw_001_detach  (1)  max_abs_err=0.00e+00
```

Chained validation (`render(..., "section", validate=True)`) appends `if __name__ == "__main__": kbox.iterate(__file__)` so `python fw_chain.py` runs it standalone.

For the registry, batch verification:

```bash
kbox batch --registry torch_graph.cuda_ref_kernels.registry --seeds 10
kbox batch --registry torch_graph.cuda_ref_kernels.registry --seeds 100 -S   # + size fuzz
kbox batch --registry torch_graph.cuda_ref_kernels.registry --probe --depmap # + probe + depmap
```

Each registered op prints `PASS <name> (<n>)` or `FAIL <name>: <reason>`; the summary includes pass/fail counts and the placeholder count (`0` for the current registry). Exit code is non-zero on any fail.

**Edit an op and install it back.** The same capture exports an editable pure-ATen program that you can install into the model; [EXTRACT_MODIFY_RUN.md](EXTRACT_MODIFY_RUN.md) explains the workflow, and its §8 is this recipe:

```python
# after capture.py's step a, same process (or append it to capture.py)
from torch_graph.export import export_aten_program
from torch_graph.auto_install import install_from_file

export_aten_program(capture, "mlp_aten.py")   # also writes mlp_aten.meta
# edit mlp_aten.py now; `python mlp_aten.py --cpu` compares it with the capture
install_from_file(model, "mlp_aten.py")       # forward and backward now run the file
model(x).sum().backward()
```

`skip_weight_stubs` defaults to False: the file keeps a module-level stub for every weight, so it runs standalone (its `--cpu` check). Pass `skip_weight_stubs=True` only for a program that always receives the live parameters, as `auto_install` does: it skips allocating those stubs. The `--cpu` check passes on an unedited file and fails, by design, where an edit changed a value.

**Editing a forward op means editing its backward too.** The exported `backward` is explicit ATen ops, not re-derived from your forward, so an edit to the forward alone gives gradients that silently disagree with it. In `backward`, an op's gradient sits under the `# grad of <module>` header that matches the forward op's header, in locals named after it (`fn1_gelu` becomes `grad_fn1_gelu_backward`). Some ops have a named partner (`gelu`: `gelu_backward`; `relu`: `threshold_backward`; `_softmax`: `_softmax_backward_data`); others are written out as plain ops. Example: `aten.gelu(x, approximate='tanh')` needs `aten.gelu_backward(grad, x, approximate='tanh')`.

### 5.1 On a hosted GPU (KernelBox MCP, no local GPU)

Run §5 steps a-b first: they write `mlp.h5` (step c renders local `kbox iterate` scripts; `--remote` does not need it). Then install the CPU-only client from the repo root. Install CPU torch first, unless your venv already has a torch: `torchgraph/pyproject.toml` sends torch to the CUDA index, so in a venv without torch the second line would pull CUDA torch and its nvidia wheels (several GB). With a torch present, that line keeps it, adds no CUDA wheels, and puts kernelbox in without its dependencies (about 1 GB with CPU torch; the `kbox` extra instead pins torch 2.12 with CUDA, about 4.8 GB):

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cpu   # skip if your venv has torch
uv pip install -e 'torchgraph[remote]' && uv pip install --no-deps -e studio/kernelbox/python \
  -e studio/kerneltools/python
```

> **Hosted install.** No CUDA toolkit is needed: the worker compiles the kernels. Tell the client which KernelBox to use (it refuses to send billed GPU work to one you did not name). The install's operator gives you its URL and your token. On the client, set `KBOX_MCP_TOKEN_FILE` to a file holding the raw token on one line (chmod 600), or `KBOX_MCP_TOKEN` to the token itself (it wins over the file, and an `export` of it lands in your shell history; `rsi_core/mcp.py` reads both). With `KBOX_MCP_BOUNDARY` instead of a URL, the boundary's own `token_file` or `token` in `boundaries.json` is used, else `KBOX_MCP_TOKEN_FILE`; `KBOX_MCP_TOKEN` is ignored there. For operators only: [MCP_AUTH.md](../../studio/kernelbox/MCP_AUTH.md) covers the server's tokens and tiers; there `KBOX_MCP_TOKEN` is the server's own admin token, not this client setting.
> ```bash
> export KBOX_MCP_URL=https://<your install's host>/mcp  # or KBOX_MCP_BOUNDARY=<name>
> export KBOX_MCP_TOKEN_FILE=~/.config/kernelbox-mcp/token  KBOX_MCP_PRIORITY=background
> python -m torch_graph kbox mlp.h5 --remote --section both --out-dir mlp_kbox/
> #  11 op(s) bound, 20 view(s) skipped, 1 refused (multi_output 1; see refused.txt)
> python -m torch_graph kbox-submit mlp_kbox/remote --gpu-type L4
> ```

`--remote` (`torch_graph/kbox_remote.py`) writes one run_cubin@1 item per captured compute op, not per group, to `<out-dir>/remote/request.json`. `manifest.json` says where each op came from and how it was bound (variant, dims, tolerance and its rule, CPU residual; among equal-fit variants the one matching the call's bool arguments, so `sum(x, [0], True)` binds `dim_0_keepdim_true`, and a `variant_note` when the label still contradicts one); `refused.txt` lists every op not emitted, with the next step. `kbox-submit` sends the items with `kernelbox.remote_run.Remote`, in calls split by the server's item cap and by size, prints `PASS`/`FAIL`/`ERROR` per op, writes `results.json` (removed first; `status` done, partial or failed) and exits 0, 1 (a mismatch) or 2 (an item did not run). A failed call keeps the finished calls' verdicts and marks the rest ERROR "not run"; a server whose GPU app is still importing after a deploy is retried for up to 300 s. `--only <id>` re-runs items (ERROR and FAIL lines print it); `--bench` also times each op.

**Checking an edited op on the GPU.** Each item is checked against a captured value, and an edit to the exported `.py` (§5) is not captured. Capture an eager model that makes the same change, with the same weights and input, then dump, `--remote` and `kbox-submit` it. For the tanh GELU edit: build the model with `nn.GELU(approximate="tanh")`, `load_state_dict` the original's weights, run §5 steps a-b on it, then `kbox-submit <out-dir>/remote --only fw_gelu,bw_gelu_backward`. The edited ops bind the matching variant (`approximate_tanh` in `manifest.json`). Capturing the installed model instead gets your edited forward ops, but its backward section does not hold your edited backward ops.

**How an op is bound** (`kernelbox.ref_kernels.remote_item`). Each item uses the registry kernel for the op's ATen name. Tensor args map to the entry's `tensors` by position (a `cat` list of the entry's count flattens), leading dims fold when the spec has lower rank, and a dim no tensor fixes comes from the call's int arguments (`embedding_dense_backward`'s `num_weights`). `{add,sub,mul,div}.Tensor` with a Python number binds the `*_scalar` entry with that number as its `scalar` (an explicit table). A `semantic_variant` is accepted only if it passes two gates, and the best-fitting one wins:

1. Its own input shapes at the bound dims equal the captured shapes (a variant
   that renames axes is probed on the CPU for its own shapes). Without this
   gate an addmm with a `[N]` bias would bind the same-shape kernel, which
   reads out of bounds.
2. Its CPU reference reproduces every captured output within the tolerance.

If no variant passes, the op is refused. A tuple op's outputs are its captured getitems, and they must be exactly the buffers the entry writes (one item, one `expected` per output). The item carries the kernel source, only the plan steps that launch, the dims and context as plan `vars`, the inputs as exact `raw` bytes (int64 indices where the entry declares them), and the captured outputs as `expected`. The item's `n` is the first input's element count, the registry's launch convention.

**What is compared, and what a PASS proves.** The GPU kernel's output is compared with the value torch produced in your run, on the server, with `|got - want| <= atol + rtol*|want|`. The tolerance is the entry's registry `atol` and `rtol` (as `kbox batch` applies them); an `--atol`/`--rtol` override is recorded in the manifest. Nothing is loosened automatically. NaN and inf positions must match. A PASS proves only that this op computes correctly on these exact values on that GPU, for every output it names. It says nothing about other shapes, the chained model, or torch's own CUDA kernels. A FAIL shows, per failing output, max_abs and max_rel against the tolerance, failed/numel, the NaN/inf mismatch count, the 3 worst elements in captured-shape coordinates (got, want), the CPU-replay residual (inside tolerance by construction, so the kernel or GPU differs, not the binding) and the `--only` command.

**A registry buffer larger than the result** (`sum` allocates `d0+d1` for a `d1` result) is compared whole, never by prefix: the buffer is seeded with a NaN sentinel, step 0 keeps the seed (`clear_outputs: false`), and `expected` is the captured result followed by the sentinel. A kernel that writes past the result, or skips a result element (it keeps the sentinel), fails. One corner: a kernel that writes a NaN into the tail matches the sentinel, so that is not a pass signal for those elements (the manifest's `tail.note` says so). A captured result holding a NaN is refused, since a skipped element would look the same.

**bf16** runs the registry's bf16 tier (`OPS_BF16`): the base entry's gates on the exactly upcast values, its reference rounded to bf16, then the bf16 kernel. Three refusals are its own: `bf16_variant` (the tier's kernels carry no variant flags, e.g. gelu's tanh form), `no_launch_plan` (its plan does not launch at these shapes, e.g. `n % 8 == 0`) and `bf16_contract` (inputs must be finite, zero or normal, `|x| <= 2^32`). The tolerance is the entry's atol and `rtol >= 2^-7`, one bf16 ulp, because the captured and the kernel's values are each rounded to bf16 (an exact entry, atol 0, stays exact); a bf16 PASS line prints that rule, e.g. `PASS (bf16 tolerance: rtol >= 2^-7 …, atol 0.05)`, and `results.json` records it. fp16, and bf16 `mm`/`addmm`/`bmm` (absent from the tier), are refused: the registry has no kernel of that precision. The tier's kernels need sm_90 or newer (H100, B200, ...): `kbox-submit` holds bf16 items back, as ERROR "not run", for an older `--gpu-type` such as L4.

**Refused ops, and what to do today.** Views (`t`, `view`, `getitem`, `split`) need no kernel and are skipped. On a small transformer block (embedding, layer_norm, attention, SiLU MLP; fw + bw) 43 of 46 compute ops bind: layer_norm forward (twice) and `_softmax_backward_data` stay refused.

| code | next step today |
|---|---|
| `multi_output` (layer_norm forward) | the registry entry must write every output the op returns: it writes `out` only and must write `mean` and `rstd` too. Meanwhile check it in torch. |
| `no_registry_kernel` (`_softmax_backward_data`, custom ops) | add a registry entry (§2), check it with `kbox batch --registry`, re-run `--remote`; or check the op in torch. |
| `scalar_arg`, `list_arg` | a number in an op outside the scalar table, a list in an op other than `cat`, or a `cat` of another count than the entry's: check it in torch. |
| `dtype`, `bf16_variant`, `bf16_contract` | fp16, a bf16 op the tier lacks, a bf16 variant or input it cannot take: capture in fp32 (`model.float()`). |
| `binding_unproven` | no variant reproduces your value. The residual is printed; compare the op's literal args with the entry's `semantic_variants` and add the missing one. |
| `output_size_mismatch` | a buffer the sentinel tail cannot cover (smaller, several outputs, bf16, a captured NaN): check it in torch. |
| `no_launch_plan`, `not_in_h5`, `too_large`, `empty` | shapes the plan cannot launch / dump with `include_params=True` / `--max-inline-mib` / nothing to check. |

**Live runs.** The study MLP and a small transformer block pass on Modal L4 (fp32) and H100 (bf16) from the CPU-only client.

**Next steps:** the registry entries that close the remaining refusals (layer_norm's `mean`/`rstd`, `_softmax_backward_data`), `cat` of 2 tensors, fp16 and bf16 matmuls (no registry kernel yet), staged uploads (`stage_blob`) for big tensors, the `run_harness` route for refused ops, and a bound item handed to `kbox climb` as the incumbent. (In a hand-written multi-step item, a later step keeps the outputs an earlier step wrote unless it sets `clear_outputs: true`.)

## 6. Round-trip editing: aten → inline CUDA → verify

The `torch_graph.cuda_inline.load_cuda` helper (a content-hashed wrapper over
`torch.utils.cpp_extension.load_inline`) is no longer part of the package.
Call `torch.utils.cpp_extension.load_inline` directly, and give the module a
content-hashed name so an edited source recompiles and two xdist workers never
import each other's build.

Typical workflow: edit the captured aten `.py` to replace a call like `out = torch.ops.aten.mm.default(x, w)` with a call into the compiled extension, then run a generated `kbox iterate` script that points at the same tensors to compare bit-identically against the pre-edit reference. `kbox iterate --bench` reports timing after a pass so replacements can be benchmarked before committing.

## 7. Gotchas / cross-subsystem invariants

- **Expected output shape must match `outputs`.** The `expected`
  lambda should return tensors with the same logical shape as the
  registered output specs. Call `.flatten()` only when the output spec
  is intentionally flat. Example: `mm` returns the raw 2D aten output
  because its output spec is `f32_out("C", ("M", "N"))`.
- **`expected` must return a list.** `_verify` wraps scalars in a list
  but shape checks and error messages expect a list-of-tensors. Always
  `return [torch.ops.aten.<op>(...)]`.
- **Launch metadata matters.** Prefer `plan=launch(...)`, which lowers
  to `_plan_dispatch` and supplies pointer/scalar params plus output/grid
  metadata. Use a custom `dispatch(inputs, kernel, dims)` only for
  legacy or genuinely unusual launch behavior; when you do, make sure
  output specs and launch metadata agree with the tensors the kernel
  writes.
- **`kbox batch --registry` is the convention.** The entry point is `_run_registry` in `studio/kernelbox/python/kernelbox/batch_cli.py`. Registry-mode runs all ops in `OPS`; the current registry should report zero placeholders. Flags: `-s/--seeds`, `-S/--sizes`, `-f/--filter`, `--fuzz N`, `--probe`, `--depmap`, `--depth shallow|adversarial|deep`.
- **Registry dotted-name validation.** `--registry` is validated against `[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*` before any path manipulation (in `_run_registry`). Paths like `../../etc/` are rejected.
- **NaN/inf mismatches always fail.** No tolerance excuses a NaN or infinity mismatch. No registry op may carry `fuzz_atol >= 1e20` (guard test in `extra-tests/kernelbox/test_kbox_batch_compare.py`).
- **Registry op count drift.** Treat `len(torch_graph.cuda_ref_kernels.registry.OPS)` as authoritative. When this page was written the count was 241, all real kernels; update any count-bearing docs when adding ops.
- **Do not reintroduce per-op file mode for aten kernels.** The
  standalone `aten_*.py` surface was deleted after drifting from
  `registry.py`. For one-off iteration, materialize a temporary test
  script from the registry entry instead of committing a second source
  of truth.
- **Section discovery.** `Dump.groups` reads the labels from `_meta.sections` (top-level fallback), supports combined `<kind>/<strategy>` and flat `<strategy>`/`groups` labels, and keeps an explicitly requested section as the graph kind of a flat single-graph dump. Thus `render(..., section="forward")` works for both combined and forward-only dumps.
- **`render(..., "unique")` collapses duplicates.** Two groups are "same" iff their ops match once tensor names are made positional (`I0/O0/...`): same calls, same literals (`detect_unique_groups`). Instances live under `data/grp_<fn>/<instance>.h5`; kernelbox's `h5_suite` contract tests each one ([ITERATE.md, "State Dictionary Keys"](../../studio/kernelbox/docs/ITERATE.md#state-dictionary-keys)).
- **Op records, not replay text.** `dump_grouped_tensors(scripts_dir=...)` still writes one standalone `.py` per group, printed from the records. The v1 `replay_script` attributes are written only with `replay_scripts=True`, for readers that still parse them; the `/scripts` store is gone. New readers use `tg_opdump.open(path).groups(...)`.
- **Generated scripts do not emit `watch_files`.** To watch a helper module edit, add `watch_files = ["my_helper.py"]` at module level in the generated file (manual edit) or set `"watch_files"` in the state dict returned from `init_once()` — both are honored by `_collect_watch` in `studio/kernelbox/python/kernelbox/iterate.py`.
