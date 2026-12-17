# llm.c import fixture (multi-file CUDA project proof of concept)

Curated from [karpathy/llm.c](https://github.com/karpathy/llm.c) @ `f1e2ace`
(MIT — see `LICENSE`), 2026-07-21.  This is the proof workload for
CUDA Explorer's multi-file projects: a project bundle holds several `.cu`
files and their headers, and each compilation target builds to its own cubin.

- `train/` — project (a) **llmc-train**: `train_gpt2.cu` + its exact
  `nvcc -M` include closure (21 `llmc/` headers).  ONE compilation target,
  25 `__global__` entries defined across 9 headers, mostly bf16 (`floatX`)
  C++ template kernels — nothing extern "C".  MULTI_GPU/NCCL/cuDNN stay
  `#if`-gated OFF (their files are deliberately not part of the closure).
  ONE local edit vs upstream, marked `[kernelscope import]` in
  `llmc/cuda_utils.cuh`: CUDA 13 removed the int-device `cudaMemAdvise`
  overload.
- `dev_cuda/` — project (b) **llmc-dev-cuda**: the 22 independent
  `dev/cuda/*.cu` microbenchmark TUs + shared `common.h`, unmodified.
  22 targets → 22 cubins; kernel spellings collide across targets by
  design (the per-target identity test).
- `demo.sh` — **the one command.** `examples/llmc/demo.sh [PORT]` (default
  8410, or `make llmc-demo` from `studio/kernelscope`) resolves the python
  venv, the sass oracle and cuda-edit from THIS checkout, starts a serve if
  nothing answers on the port, installs both projects, copies the captures
  into `<data>/kqv/`, installs the launch plans, and prints the URL plus
  three kernels to try. Running it again updates the same serve — it never
  starts a second one. Every missing tool is refused by name, with the env
  var that overrides it (`KSCOPE_PYTHON`, `SASS_SERVE_BIN`, `CUDA_EDIT`);
  there is no fallback to another checkout.
- `build_projects.py` — assembles both `lineinfo-split/project@2` bundles;
  `--post http://127.0.0.1:8410` installs them into a running serve (this is
  what `demo.sh` calls).
  (`serve_demo.sh` was the older serve-only launcher; it is deleted — it fell
  back to a hard-coded second checkout's binaries.)
- `plans/`, `gen_plans.py`, `install_plans.py` — a TOML launch plan for
  every kernel of both bundles. See "Launch plans" below.

Curation rule (manual, never automated): kernel-bearing files + transitive
headers; C-only files that the closure does not pull stay out.

## Launch plans

`plans/<project>/<target>/<kernel>.toml` holds one plan per kernel: 148
built kernels, plus `set_vector` of `nccl_all_reduce`, whose target does not
build without the MPI and NCCL headers. A template kernel's file name carries
its template arguments (`norm_kernel1__bf16.toml`). Each plan is plain TOML
(`docs/LAUNCH_PLAN.md`), and every number in it names the llm.c line it
copies.

`gen_plans.py` writes them, from one table per `dev/cuda` file
(`gen_plans_dev1.py`, `gen_plans_dev2.py`) and one for `train_gpt2.cu`
(`gen_plans_train.py`), on the model in `gen_plans_core.py`. It finds each cited line by searching the bundled source
for a literal snippet, so an edit to the source stops it by name rather
than leaving a stale line number. `python gen_plans.py` rewrites `plans/`;
`--check` exits 1 when `plans/` is not its output. `plans/inventory.json` is
the kernel list a build produced (symbol, template arguments, parameter
names); the generator refuses a built kernel without a plan, and a plan for
a parameter the kernel lacks. `--inventory URL` refreshes the inventory from
a serve, which builds every target. `plans/manifest.json` pairs each plan
with its symbol, parameter names, launch and buffer bytes.
`tests/test_llmc_plans.py` evaluates every plan with the serve's own
evaluator and compares the launch and buffer sizes with the manifest.

What the plans choose:

- **dev/cuda**: sizes from the file's `main()`. The block size is
  `block_sizes[0]`, the first one `main()` sweeps, unless the host launcher
  fixes or raises it; the plan's header says which. Grid, dynamic shared
  memory and template arguments come from the host launcher of that kernel
  variant.
- **train_gpt2**: GPT-2 124M at `main()`'s B = 4, T = 1024. The launchers
  are the `llmc/*.cuh` host functions; each plan names the `train_gpt2.cu`
  call site too. Buffers are sized as `train_gpt2.cu` allocates them: a
  view into a larger allocation (the `acts.output` scratch) gets the whole
  allocation.
- **Fills**: `make_random_float` becomes `randn` with the file's `srand`
  seed and salt = `main()`'s draw number. A buffer that llm.c fills on the
  GPU (an activation, a gradient) gets a `randn` stand-in with salts from
  101 up. Train weights follow llm.c's fresh-model init (seed 42, salt =
  parameter tensor index + 1, layernorm weights 1, biases 0). Token ids are
  a `seq` wrapping at V, so every id is in [0, V). Outputs are zero; memset
  patterns are `bits`. The seeds llm.c draws with `random_u32` (the
  `wte`/`wpe` backward and AdamW seeds) replay its xorshift from
  `rng_state` 13371337.
- **Where main()'s own numbers cannot run**, the plan's header says why and
  what it runs instead:
  - B halved to fit the run's 2 GiB buffer cap: `classifier_fused`,
    `crossentropy_softmax_backward`, `softmax_forward`.
  - C = 768 for `layernorm_backward` kernel 9, which asserts `C % 256 == 0`.
  - Block 64 for `layernorm_backward` kernel 10: at block 32 its launcher's
    shared memory ends where the kernel writes its last-block flag.
  - Block 512 for `global_norm` kernel 4, whose grid must stay under 1024
    blocks.
  - Block 256 for `matmul_backward_bias` kernel 9: at block 32 it writes
    past `dbias_buffer` on a 148-SM GPU.
  - T = 256 for `attention_backward` kernel 1, the naive one: at T = 1024 it
    runs past the GPU boundary's 2 s per-launch watchdog, even at B = 1, and
    at T = 512 its SASS trace's instrumented run still does.
- **Grids that count SMs** use the symbolic `"N*num_sms"` form, so they
  follow the GPU that runs them. Where the SM count also sizes a buffer,
  the plan uses 148 (a B300) for both.

The six `llmc-train` kernels the project binds to the GPT-2 captures
(`build_projects.py` `_H5`) run their plan instead: a plan outranks the
project's entry overrides. The captures stay in `<data>/kqv/` for the H5
explorer, and `POST /api/project_run {..., "plan": false}` still runs on
the bindings.

### Installing the plans

```bash
python examples/llmc/install_plans.py --base http://127.0.0.1:8410
```

It posts each plan through the op the launch pane uses:
`POST /api/plan {project, target, function: <symbol>, source, format: "toml"}`.
The serve evaluates a plan when it saves it, against the target's built
signature, so a target must be built at the project's current revision
first. The script builds a target the serve has never built. A stale one
(built from an older revision of the project) it rebuilds only when its
SASS patch stack is empty (`GET /api/patches`), because a build empties that
stack; a stale target with patches is skipped by name, and
`--rebuild-stale` rebuilds it anyway. A target whose source no longer
defines any of its plans' kernels (a user replaced it) is not built at all:
the serve's pre-build scan says so, and a build would only change the build
the user has.

It never writes over a plan the serve already has: that file is a user's
edit, reported as `kept` (or `unchanged` when it is this text). The one
exception is an earlier generator's plan that nobody edited. Each plan
carries a `# plan fingerprint:` line, the sha256 of the rest of its text,
and a served plan whose line still matches is replaced and reported as
`updated`. A kernel whose symbol or parameter names differ from the
manifest's (an edited target) is skipped by name.

`--dry-run` reports and writes nothing; `--no-build` builds nothing;
`--project` limits it to one project. The exit status is 1 when a plan
fails to evaluate or the serve refuses one. On a loaded host the serve's
own hard timeout can stop an op (60 s for a plan save, 300 s for a build);
the script asks once more, and running it again installs whatever is
still missing, since what went in comes back as `unchanged`. A save the
timeout stopped can leave the plan file without its evaluation, which a
run would not use: the next install saves that same text again and
reports it as `evaluated`. The projects must be on the serve first
(`build_projects.py --post`).
