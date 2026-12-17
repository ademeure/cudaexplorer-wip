# Shapes and tasks in a launch plan

A launch has one authoring format, the TOML plan of [LAUNCH_PLAN.md](LAUNCH_PLAN.md). The run_cubin@1
`args_spec` (`args.json`) is the wire form that KernelBox's workers read. It is produced from the plan and
never written by hand. A `kbox climb` or bench task is a plan too, one with a `[task]` table.

This page is the contract for what a plan holds beyond a single launch (named shapes, expressions in every
count and fill parameter, and the task layer with its reference and checks), for the bridge that turns a
plan into the wire form for KernelBox, and for how climb and bench read plans.

## 1. What the plan holds

Three top-level keys of `plan_eval.PLAN_KEYS` carry this layer: `shapes`,
`default_shape` and `task`. A plan without them resolves as a single launch.

### 1.1 Named shapes: `[shapes.<name>]`

The plan already had shape variables: `[dims]`, names whose values are ints
or expressions over other dims. A shape is a named set of dims values. Each
`[shapes.<name>]` table overlays `[dims]`:

* **dims**: any key that is not reserved; an int, or an expression over the
  merged dims (resolved by the one resolver, `abi.resolve_dims`, so a shape
  may define a derived name too: `pages = "cdiv(L, P)"`);
* **reserved keys**: `target` (bool), `check` (`"all"` | `"args"`), `note`
  (string), the launch keys `grid`, `block`, `smem`, `cooperative` (they
  replace the top-level value for this shape), and `args` (a table by
  parameter name; each entry replaces the top-level binding of that name
  for this shape). These words cannot be dim names in a shape;
* the name is a word (`[A-Za-z0-9_-]`, at most 64 characters).

`default_shape = "<name>"` says which shape a one-launch consumer runs;
absent, the first shape in the file. `--shape NAME` picks another
(`lineinfo-split ktime|sass-trace|trace|explain`, `kernelbox.ktime(...,
shape=)`, `plan-args`, the kbox verbs).

**Evaluation.** `plan_eval.evaluate` takes the shape in the job
(`job["shape"]`, else the default). `select_shape` merges it into one flat
state (dims overlay, launch keys, arg bindings) and the unchanged
`resolve_state` resolves it, so every existing rule (fills, caps, roles,
tolerances, packs, tensor maps) applies per shape with no second code path.
The one difference is what `fast` means on a random fill: a task plan keeps
fill rules 2, so an absent `fast` draws in full, `fast = true` is the 64 KiB
tile, and only `fast = "mix"` draws the mix fill
([LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.0, "A task plan keeps fill rules 2").
The resolved plan records `shape_name`, `shapes` and `shape_role`
(`{target, check, note}`). Every other shape, and every task variant that
rebinds inputs, is then resolved in the same evaluation without writing,
drawing or hashing anything (`_check_other_shapes`: no digests,
`recipe_data`), so a plan that evaluates green has no shape whose launch
does not resolve, and no variant that changes a buffer's size; a refusal
names the shape. The check applies the worker's recipe caps, not the
serve's 2 GiB run total: a big non-default shape evaluates green, and the
serve refuses it only once it is the `default_shape` (it runs through
`plan-args` and the kbox verbs). A shape table holds dims and the reserved
keys only: `num_sms` (the GPU's count) and any other plan key (`atol`,
`timeout`, ...) are refused there by name, and so is `smem` beside
`shmem`.

**The serve.** The serve evaluates and runs the default shape: the Plan
tab, `/api/sassrun`, trace, ktime, profile and the project ops all read the
one resolved plan, as before. The plan summary carries `shape_name`, `shapes`
and `task`, and the Plan tab's status line shows "task T · shape X (of 3:
a, b, c)". To run another shape in the serve, set `default_shape`. The
format convert (toml ↔ python) refuses a plan with `[shapes]` or `[task]`
(`plan_convert_task`): a python plan converts back from one evaluated
shape, which would drop the others.

### 1.2 Expressions everywhere

The grammar is `abi.eval_dim`'s: integers, dims names, `+ - * / %`,
parentheses, and `ceil_div`, `min`, `max`, plus:

* `//`, a synonym of `/` (both floor division), so a climb expression
  reads the same;
* `cdiv`, a synonym of `ceil_div`;
* a parenthesized geometry string, `"(N // 128, M // 128, 1)"` (and
  `"(num_sms, 1, 1)"` for the symbolic grid). A bare geometry list stays
  ints only (`["32"]` stays refused).

An expression is taken by every integer fill parameter (`cols`,
`block`, `group`, `pair`, `lo`, `hi`, `pool`, `wrap`), each entry of a
fill's `shape` list, an integer fill's `value`, counts (`n`, spec `n=`,
h5 `n`), integer scalars, `grid`, `block`, `smem` and a pack's `bytes`. Floats stay literals (`std = 0.0118`, a float scalar): the grammar
is integer arithmetic and nothing else. `num_sms` stays a grid-X symbol:
a buffer sized by one GPU's count is the wrong size on another (LAUNCH_PLAN
.md's `SM_SIDE_BYTES` note), so size a workspace by an upper bound.
`[task.sol]` counts evaluate with a 2^62 bound, not the 2^40 dims bound
(2·M·N·K of a 16k GEMM is past 2^40).

### 1.3 The task layer: `[task]`

A plan with a `[task]` table is a `kbox climb` and bench task. The
evaluator validates the table (closed keys, types, names against the
kernel's buffers and roles) and resolves it for the evaluated shape
(`resolved["task"]`); the serve otherwise ignores it (a note says so).
Climb and bench.py act on it and apply their own policy (ranges, the
variant grammar, the peaks).

```
[task]            name, summary, arch, entry, baseline ("baseline.cu"),
                  holdout (false)
[task.check]      reference ("ref.py:fn"), inout, fixed, scratch,
                  max_bad_frac, input_variants, variant_tol,
                  deterministic (true), suspicious_speedup (5.0),
                  allow_device_globals (false)
[task.check.compare]  per output name: kind (allclose | topk_gather |
                  cosine), values, input, k, min, range
[task.sol]        bytes, flops (expressions over the shape's dims),
                  peak_bw, peak_flops (a row name or a number)
[task.timing]     rounds, benchtime, warmup, l2_start | l2_mode, accept,
                  eval_timeout_s, baseline_arm, min_gain, confirm, dither
[task.build]      nvcc_flags
[task.provenance] repo, commit, path, license, copyright
```

What maps onto keys the plan already had:

| climb `@1` | plan |
|---|---|
| `[check] outputs = [3]` (indices) | top-level `outputs = ["o"]` (names, the existing role override; the order is the order the reference returns them in) |
| `[check] atol`, `rtol` (a number) | top-level `atol`, `rtol` |
| `[check] atol`, `rtol` (a list, per output) | `tol = { ids = { atol = 0, rtol = 0 }, wts = { ... } }` |
| `[[shape]] B = 2` | `[shapes.<name>] B = 2` |
| arg `count = "B * HQ * 128"` | `[args] q = { fill = "randn", n = "B * HQ * 128", seed = 71 }` |
| arg `init`, `fill_params = {lo, hi}` | `fill`, and the params flat in the fill table (the plan's quantized-fill form) |
| arg `shape` (reshape for the reference) | the fill table's `shape` |
| arg `vary = false` | `[task.check] fixed = ["bias"]` |
| an output with no `init` | `{ fill = "zero", n = ... }` (a task binds every parameter) |

New meanings:

* `inout`: outputs whose starting bytes the kernel reads (not poisoned).
  See "Outputs are written whole" below: an output the kernel does not
  write in full is declared here too.
* `fixed`: inputs every hidden variant keeps as written.
* `scratch`: buffers the kernel writes that are never checked: no poison,
  no compare, no determinism compare (the worker's repeat skips them), the
  reference gets `None`, exempt from the input-unchanged check. They start
  from their fill once per launch item; a kernel that reuses one across
  timed launches resets it itself. A scratch buffer is not an output: list
  the checked outputs in `outputs`.
* `max_bad_frac`: a number (every output) or `{name = frac}`.
* `input_variants`: each entry is
  * a string in climb's grammar, `BASE[*SCALE][+OFFSET]`: every float input
    not in `fixed`;
  * `{ variant = "randn*8", inputs = ["q", "k"] }`: the same, on the named
    inputs only;
  * `{ name = "short", args = { seq_lens = { fill = ..., ... } } }`: those
    inputs rebound with plan fill tables (resolved per shape, expressions
    allowed; a seeded fill takes the hidden seed; the count may not change).
    It may carry `variant`/`inputs` too, for the float inputs it does not
    rebind.
  * `{ name = "clustered", build = "clustered" }`: a host builder (below).
    It may carry `args`, `variant` and `inputs` too; they apply first.
  A variant's name is its string, or `name` (defaults to `variant`); names
  are distinct and `args` is reserved (the inputs as written).
* `build`: a function in the reference's file (`[task.check] reference`),
  `fn(args, p, rng) -> {param name: numpy array}`. `args` is the
  reference's args list of the variant's inputs before the builder (as
  written, or as the variant's `args` and `variant` left them), `p` the
  shape's dims, `rng` a `numpy.random.Generator` seeded from the hidden
  variant seed (bench: the run's salt; climb: the workdir's secret), so a
  kernel cannot predict it. Each returned array replaces that input or
  inout buffer: exactly its count, cast to its elem (floats round to
  nearest even, bf16 through `seed_patterns.bf16_bits_from_f32`; integers
  must be exact and in range). A fixed, scratch or pure output buffer is
  refused. The bytes ship with the launch (an inline seed, at most 12 MiB
  an item) and are proven: the worker must echo an inline seed, an
  input's sha256 after the launch must be the host's, and an inout's
  bytes (which the kernel rewrites) also seed a twin buffer no step
  touches, whose sha256 after the launch must be the host's. The twin sits
  in the same buffer arena as the kernel's buffers, so a kernel could reach
  it by pointer arithmetic: that can only hide a worker that failed to
  apply the bytes, never pass a wrong output of its own (a known limit).
  Structured inputs
  (clustered top-k maxima) and trap fills (a finite sentinel where a
  correct kernel never reads) are builder output. The plan checks the name
  is an identifier; climb init and `bench.py validate` load the function.
* `compare`: `[task.check.compare]`, a table by output name. An output it
  leaves out is `allclose`. Each entry is a table:
  * `kind = "allclose"` (the default): the element compare below, with
    `atol`, `rtol`, `variant_tol` and `max_bad_frac`;
  * `kind = "topk_gather", values = "<output>", input = "<input>", k =
    <int expr>`: an integer index output of rows x k (rows = its count //
    k) into `input` (rows x n, n = the input's count // rows; a count that
    does not divide is refused). It passes when every index is in [0, n),
    unique in its row, and `input[row, index]` equals the reference's
    `values` output at that position exactly: the gathered element is an
    element of the input, so the output's atol/rtol do not apply to it.
    Return large integers in an integer array. The gather check preserves
    those integers even when the kernel's `values` output is floating point.
    An element still holding the poison fails. The index elem must be
    i32, u32, i64 or u64 (narrower, a poison word can be a valid index,
    and an unwritten element among ties would pass), and a 32-bit one's
    rows must hold at most 0x7F7F7F7F elements.
    Any valid index set passes under ties (KernelBench-Hard
    05_topk); the `values` output is checked by its own entry (allclose
    against the sorted reference: "sorted descending"). The reference
    still returns an index array (any valid one);
  * `kind = "cosine", min = <float in (0, 1]>`: the cosine similarity of
    the output and the reference (float64, flattened, each scaled by its
    largest magnitude first) is at least `min` less 1e-12; every element
    of the output must be finite and written, and every element of the
    reference finite (a reference with a NaN or an infinity has no
    direction: refused in words); both norms 0 pass, one 0 fails
    (KernelBench-Mega's check, `min = 0.98`). The cosine does not see
    scale (0.5 x the reference has cosine 1): `norm = [lo, hi]` (numbers,
    0 <= lo <= hi, hi > 0) also bounds |got| / |want| (both all zeros
    still pass);
  * any entry may add `range = [<lo expr>, <hi expr>]`: only elements at
    flat offsets [lo, hi) are compared with the reference, and they alone
    must not keep the poison; the rest are not compared at all. The
    determinism and timed-launch checks still compare whole buffers
    between launches from the same start, so a kernel writes the same
    bytes (or nothing) outside the range every time.
  `k` and `range` evaluate per shape (as the `sol` counts do) and ride
  each shape of the plan-args reply (`shapes[i]["compare"]`, with `rows`
  and `n`); the task-level copy keeps the kinds and names. The plan checks
  the names, the kinds, the closed keys, an integer index elem, `values`
  another output of the same count, `input` an input buffer, `min` in (0,
  1] and 0 <= lo < hi <= count. `max_bad_frac` is for allclose only: a
  topk_gather or cosine output with one is refused (give it per output).
  `kbox climb` and `bench.py` judge every output through one function,
  `kernelbox.climb.refcheck.judge`.
* **an any_of reference**: where the right answer is not unique (a
  near-tie a kernel may break either way: the 8th and 9th logits of a
  top-8 router), the reference returns `{"any_of": [r1, r2, ...]}`, each
  `r` a usual return (a list, a tuple, a dict by output, one array; at
  most 64). `kbox climb` and `bench.py` pass a check when every output
  matches ONE alternative, the same for all
  (`refcheck.reference_alternatives`); climb then compares such a case
  element by element (no hash shortcut) and records how many alternatives
  its cached reference holds; bench's row says which one it used. A usual
  return is judged as before.
* `variant_tol`: `{<variant name> = {atol, rtol}}`; a number applies to
  every output, a table `{name = number}` per output.
* `holdout = true` keeps a task out of guides and suite indexes.
* `[task.provenance]`: where a ported task came from, and its licence.

**Outputs are written whole.** The contract for a task author: an
output bound as `{ fill = "zero", n = ... }` (every pure output) is written
in full by every launch of a correct kernel, the reference included. Climb
and bench poison such an output before the check. An element left at the poison fails the
launch. Declare the output `[task.check] inout` when its kernel
legitimately does not write every element or reads the zero start:

- padding or a rounded-up tail the kernel never touches;
- triangular, banded or masked outputs;
- sparse scatter;
- accumulation into zeros: split-K, atomics, histograms.

An `inout` output keeps its declared start fill and is not poisoned.

One launch per timed call is the unit: a task times one kernel launch
(cooperative included, up to `k * num_sms` CTAs). A multi-kernel sequence
is not part of the format.

## 2. The bridge: `lineinfo-split plan-args`

kernelbox never imports kernelscope (the units.toml layers, which api-check enforces), so a plan
reaches the kbox verbs through a subprocess, as `kernelbox.ktime` passes
`--plan-file`:

```
lineinfo-split plan-args PLAN.toml --source K.cu [--cubin K.cubin]
    [--kernel K] [--shape NAME ... | --all-shapes] [--variants]
    [--num-sms N | --gpu-type G] [--arch A] [--no-digests]
    [--worker-caps] [--expected-dir DIR] [-o OUT.json]
```

* The parameter names come from `--source` (libclang, the serve's
  `serve_entry_args`, which also works without a cubin); `--cubin`
  resolves a C++ kernel's symbol, and without it a C++ kernel is refused in
  the resolver's words. `--kernel` defaults to `[task] entry`, else the
  source's only kernel.
* Each shape resolves through `plan_file.evaluate` and `plan_file.args_spec`
  (the serve's own resolvers, in the serve's order).
* **Task mode is always on in the bridge** (`recipe_data`): a plan
  materializes `rand`, `perm` and `ones` (inputs.h5); the bridge sends them
  as the worker's own recipes (`ones` = `constant` 1). Nothing is drawn;
  the shared generator checks the layout (`seed_patterns.check_perm`,
  `quant_params`). The bytes a plan draws for these fills equal the
  worker's recipe bytes for every element type, so the serve's path and
  the bridge's launch the same bytes.
* A symbolic grid resolves to ints from `--num-sms`, else the GPU catalog
  for `--gpu-type` (the cached catalog of the boundary the environment
  selects, then the in-tree one); none known is refused in words, never
  guessed. Under the plan's `[exec]` only `--gpu-type` sizes it: the
  `[exec]` table's `sm_count`, else that GPU's per-domain count.
  `kernelbox.plan_args` passes the count its own catalog gives an arch
  whose GPUs agree. On an arch whose GPUs differ (sm_89) it passes a named
  GPU's own in-tree count, runs plan-args for a named GPU with
  `KBOX_MCP_OFFLINE=1` so that no cached catalog is read, and for a run
  that names no GPU passes the count of the default GPU the run lands on.
  The reply keeps the symbol (`grid_expr`) and says where the count came
  from (`num_sms: {num_sms, from}`).
* `--no-digests` skips each recipe fill's sha256 (seconds per GiB); the
  worker then does not check the bytes, as climb's args never did.
  `--worker-caps` applies the worker's buffer caps (one generated buffer up
  to `seed_patterns.MAX_EXPAND_BYTES`, no total), not the serve's 2 GiB
  run total. The caps are arguments of the serve's resolvers
  (`resolve_args`, `two_tier_refusal`, `total_alloc_refusal`), never
  swapped globals.
* What an args_spec cannot carry is refused (`cluster`, `param_bytes`,
  `packs`, and, without `--expected-dir`, an input that ships bytes: an h5
  dataset or an array); what a
  kbox verb sets with its own flags is noted (`bench`, `timeout`, `gpu`).
  The serve's derived `read_back` is dropped; a plan's own `readback`
  rides. Each parameter says whether the plan `bound` it (a task refuses an
  unbound buffer: the signature's heuristic default is not a task input).
* `--expected-dir`: each `[expected]` output is written there as raw
  storage bytes, listed with its tolerances. An input that ships bytes (an
  h5 dataset or an array) is written there too, as the buffer's whole
  storage (zero-padded as the serve pads it), and its row reads
  `{kind, elem, count, init: "bytes", bytes_file, sha256}`. `kbox run`
  inlines it as a `data_b64` seed when the call that carries it fits
  1900 KiB encoded (seeds, expected and cubins as sent) and refuses a
  bigger call with the sizes and the next step.

Output (`-o`, else stdout), versioned, read fail-closed by
`kernelbox.plan_args.check`:

```json
{"format": "lineinfo-split/plan-args@1",
 "plan": {"path": "...", "sha256": "..."}, "source": "...",
 "kernel": "decode_attention_gqa", "symbol": "decode_attention_gqa",
 "params": [{"index": 0, "name": "q", "kind": "buffer", "elem": "bf16",
             "ctype": null, "role": "input", "bound": true, "tol": null}],
 "default_shape": "check_b2_s264", "shapes_all": ["check_b2_s264", "..."],
 "task": {"name": "...", "outputs": ["o"], "check": {...},
          "sol": {"peak_bw": "gddr7"}, "timing": {...}, ...},
 "shapes": [{"name": "check_b2_s264", "dims": {"HQ": 64, "B": 2, ...},
             "target": false, "check": "all", "note": "",
             "grid": [128, 1, 1], "grid_expr": null, "block": [256, 1, 1],
             "smem": 0, "cooperative": false, "num_sms": null,
             "args_spec": [...run_cubin@1...],
             "fill_shapes": {"2": [8, 128]},
             "sol": {"bytes": 2228224, "flops": 17301504},
             "variants": {"short": {"3": {...args_spec entry...}}},
             "expected_names": []}],
 "notes": []}
```

## 3. The kbox verbs

`--plan-file K.toml [--shape NAME] [--source K.cu]` rides `kbox run`, `kbox sass ab --remote`,
`kbox compileiq start` and `kbox profile` (`python -m kernelbox.profile_cli`, NCU through
`profile_cubin_batch` from `--args` or a plan). A flag given outranks the plan, which is the serve's
request-over-plan rule. A bare `.cubin` target needs `--source`, because a cubin does not carry parameter
names. `kbox climb init` takes a task directory or its `task.toml`. Climb itself is described in
[CLIMB.md](../../kernelbox/docs/CLIMB.md).

## 4. Climb and bench read plans

* `climb.task.load_task` reads only plans (a `[task]` table). A file with
  `[launch]`, `[[shape]]` or `format = "kbox-climb-task@1"` is the retired
  format and is refused by name (`climb.task.refuse_v1`). It reads a plan
  through the bridge (`--all-shapes --variants --no-digests --worker-caps
  --num-sms <catalog>`) and builds `Task`, `Shape` and `Arg` objects. `Shape.sol` holds the per-shape counts
  (score and the speed-of-light gate read them; no second grammar re-reads
  the string) and `Shape.variant_args` the rebound inputs.
* **A workdir freezes the reply.** `climb init` writes it to
  `task.plan-args.json` beside the task copy (outside the snapshot, whose
  sha256 it is bound to, with the SM count and the task.toml it was
  resolved from), and `climb.json` records its own sha256; every later
  command reads it back and refuses when it is missing or changed. It is never regenerated: its
  content also depends on kernelscope's resolver, and a climb's task must
  not change under it. `climb why` and `best --launch` keep the positional
  `args.json` (from the frozen args_spec), since a candidate may rename
  parameters.
* **The identity** (`climb.task.task_identity`, `identity_sha256`) is what a
  task makes a judge do: per shape its name, dims, target, check, note,
  launch, SOL counts, and per argument (keyed by index; names may differ,
  moe's `weights` is `wts`) its role, count, element type, `fixed`,
  reference shape, `read_back` and the worker's seed recipe
  (`remote_run.buffer_seed`, digests left out), or a scalar's type and
  value; the check keys with the variants' names and order (both seed the
  hidden inputs), what each variant draws (its grammar text, the inputs it
  targets, its builder, and per shape the recipes it rebinds) and the
  outputs' order; per shape each output's comparator; the peaks, the
  timing and the build. A builder and a comparator enter the identity only
  when the task has them, so a task without them keeps the identity it had.
* `bench.py` reads tasks through `climb.task.load_task` and keeps the
  suite's own rules (the name is the directory's, the arch the suite's,
  every random fill states its seed, no `fast` input). `judged_by` records
  `task.identity`: a standing check that the resolver still reads the file
  as the task the result was measured on.

### An example: `decode_attention_gqa`

This is `studio/kernelbox/bench/sm120/decode_attention_gqa/task.toml`, abridged. The same file also
drives a single launch, for example `lineinfo-split ktime baseline.cu --kernel decode_attention_gqa
--plan-file task.toml --shape b1_s32768`.

```toml
grid = "B * HQ"
block = 256
outputs = ["o"]
atol = 1e-4
rtol = 0.01
default_shape = "check_b2_s264"

[dims]
HQ = 64
HKV = 8

[args]
q = { fill = "randn", n = "B * HQ * 128", seed = 71 }
K = { fill = "randn", n = "B * S * HKV * 128", seed = 72 }
V = { fill = "randn", n = "B * S * HKV * 128", seed = 73 }
o = { fill = "zero", n = "B * HQ * 128" }
B = "B"
S = "S"
HQ = "HQ"
HKV = "HKV"
scale = 0.08838834764831845     # 1 / sqrt(128)

[shapes.check_b2_s264]
B = 2
S = 264

[shapes.b1_s32768]
target = true
check = "args"
B = 1
S = 32768

[task]
name = "decode_attention_gqa"
summary = "Decode attention: ..."
arch = "sm_120a"
entry = "decode_attention_gqa"

[task.check]
reference = "ref.py:decode_attention_gqa"
input_variants = ["randn*8", "randn*0.001", "neg", "zeros", "rand"]
variant_tol = { "randn*8" = { atol = 8e-4 }, "randn*0.001" = { atol = 1e-7 } }

[task.sol]
bytes = "2 * 2 * B * S * HKV * 128 + 2 * 2 * B * HQ * 128"
flops = "4 * B * HQ * S * 128"
peak_bw = "gddr7"
peak_flops = "bf16_tc"

[task.timing]
benchtime = 0.2
```

## 5. Compatibility with single-launch plans

* A plan without `shapes`, `default_shape` or `task` resolves as a single
  launch, and its resolved JSON has no shape or task keys.
* `//`, `cdiv`, a parenthesized geometry and an expression in a fill
  parameter are the only grammar a single-launch plan would not have needed.
* `check`, `reference` and `compare` stay tolerated KernelBox iterate keys
  (they mean nothing to a plan); the task layer lives under `[task]`, so a
  plan that happens to carry them is not reinterpreted.
* `plan_file.args_spec` (ktime, sass-trace) applies the serve's caps unless
  a caller asks for the worker's caps; the recipe rows and `--no-digests` are
  the bridge's.
* `seed_patterns.check_perm` is the validation `_perm_bytes` runs itself, so
  the bridge's check and a `perm` fill's drawn bytes cannot disagree.

## 6. What the format leaves to later work

The format carries what the KernelBench-Hard and KernelBench-Mega ports asked for: integer expressions
everywhere, per-output tolerances, the gather, cosine and sub-range comparators, bounded `randint` and
`offsets` fills, host builders for structured inputs and trap fills, per-input variant targets, scratch
buffers, the AWQ fills, per-shape SOL counts, provenance and holdout, an any_of reference for ties, and a
per-task `l2_start`. These asks are not carried yet:

- a scratch buffer zeroed before every launch, which needs a worker memset (a scratch buffer resets
  itself today), and `num_sms` inside a count, which is refused;
- data-dependent SOL bytes;
- a sampled-row reference, more than 16 buffers, and state that evolves across launches.

## 7. Where the code is

* The plan: `lineinfo_split/plan_task.py` (`select_shape`, `_resolve_task`, `WORKER_RECIPE`),
  `plan_eval.py` (`_check_other_shapes`), `abi.py` (the grammar), `gridsym.py`, `plan_file.py`
  (`plan_args`, the preflight's `--shape`), `cli.py` (`plan-args`, `--shape`), `serve/plan_ops.py`
  (summary, convert), `serve/run/` (source-only entry resolution, caps arguments) and
  `webui/launchpane.js` (the status line).
* KernelBox: `plan_args.py` (the reader), `climb/task.py` (the loader and the identity),
  `climb/variants.py`, `climb/core.py`, `climb/refcheck.py` (`judge` and the comparators),
  `climb/roofs.py` (`task_sol`), `climb/score.py` (`measured`) and `bench/bench.py`.
