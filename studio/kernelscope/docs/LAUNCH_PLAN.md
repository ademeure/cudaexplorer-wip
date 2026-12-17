# The launch plan

This page is the developer contract for KernelScope launch plans: the file format, every key, how the
serve evaluates and stores a plan, how the verbs read it, and how the Plan tab edits it. For a hands-on
introduction that builds a plan and runs it, read the user tutorial,
[Launch a kernel with a plan](../../../docs/LAUNCH_PLAN.md), first.

The Plan tab of the Execution pane (§3) is an editor for a **plan file**, one small file that says how to
launch a kernel, what to feed it, and what to expect back. The server evaluates it and stores the result,
and every run, trace and profile reads that result.

The plan comes in **two formats with one meaning**:

| format | file | what it is | evaluated |
|---|---|---|---|
| `toml` (**default**) | `<stem>.toml` | **data** — the same keys as the Python state dict, as TOML. Nothing runs. | in the serve process (`tomllib` + the one resolver), no sandbox needed |
| `python` | `<stem>.py` | **code** — the KernelBox iterate contract: `init_once()` → state dict, optional `run(inputs)` for a CPU reference | in a subprocess (30 s, resource limits) |

Pick `toml` when you pass sizes, fills, h5 datasets and numbers — the common
case. Pick `python` when an input must be computed or a reference must be run
on the host. The pane's footer select switches (§1.0). At most **one** of the
two files exists per subject.

Default generation reads the built kernel's signature and launch defaults
directly. Project defaults and input bindings keep their project precedence;
`plan-new` reads the cubin compiled from its source and the source's launch
hint. Constructing a default does not evaluate the plan being constructed.
A launch preview includes the selected plan and reports pending evaluation
without executing its code. The public dry-run response describes the same
prepared launch that a run or exported item consumes.

## 1. The file

Subject → path:

* artifact `(name, function)`: `<workdir>/<name>/plans/<function>.{toml|py}`
* project `(pid, tid, function)`: `<data_dir>/projects/<pid>.plans/<tid>__<function>.{toml|py}`

Beside it the evaluator writes `<function>.resolved.json`
(`lineinfo-split/plan@1`, its `format` names the producer) and
`<function>.inputs.h5` (every materialized array; inputs as `<param>`,
expected as `ref_<param>`). Arrays keep their shape: a buffer declared
2-D/3-D is stored as an ND dataset. A format switch keeps the old file as
`<function>.<ext>.prev` (one level, overwritten); when that move fails the
save is refused and both files stay as they were.

The resolved plan records what of the workspace's own code the evaluation
ran beyond the plan's text: `header: {name, sha256}` for a header module
(§1.4), and `modules_beside`, the sorted names of the modules
the evaluation loaded, or began to load, from the plan's directory or the
header's or a folder below one (a module the plan imports from beside it, a
submodule from a namespace package's folder there, or a module
that a library imports in place of its own, as torch tries
`import opt_einsum` while it loads and goes on when that raises
ImportError), the header itself not among them (`plan_eval.evaluate`,
`_BesideFinds`). `modules_beside` is there only
when there is such a module, so an ordinary plan's resolved plan does not
change. The plan read reply's `resolved` carries both, and a conversion's
saved data records no maker while either is there.

**Named plans** ([PLAN_SWEEPS.md](PLAN_SWEEPS.md) S1). A function may keep
several plans: `<function>@<name>.{toml|py}` beside `<function>.{toml|py}`,
which is the plan named `main`. Each has its own `<function>@<name>.resolved.json`,
`.inputs.h5`, evaluation lock, staleness, trust grant and fill-rule stamp.
The plan ops take `plan_name`; a verb takes `plan: "<name>"` (§2, "The plan
layer in the resolver").

**Shape points** (S2). A run at a `[shapes.<name>]` point other than the
plan's default evaluates the plan at that point into
`<stem>+<shape>.resolved.json` and `<stem>+<shape>.inputs.h5` (a cache, keyed
by the plan, its text and header hashes, the shape and the fill rules; not
store-versioned).

**In-file plans** ([PLAN_DEFINES.md](PLAN_DEFINES.md) §3 and §7). A block
comment in the `.cu` source whose first non-blank line is exactly `#plan`
holds a TOML plan for every `__global__` kernel defined below it, up to the
next `#plan` block. It is the plan's lowest layer: the plan file (or a posted
plan) merges on top of it one level deep, and with no plan file it is the
whole plan. A build that is kept writes it beside the plan files as
`<stem>.infile.json` (a sidecar, never a plan file), and the plan's `hash`
covers both texts. The CLI reads it from `--source` (or a `.cu` target) with
no `--plan-file`.

### 1.0 The declarative plan (toml)

The default for a new kernel. The generated default for `saxpy(const float*
x, const float* y, float* out, float a, int n)` is:

```toml
# CUDA Explorer plan for saxpy_live · saxpy   (keys: plan_generate {name, function, comments: true}; repo: docs/LAUNCH_PLAN.md)
grid = [16, 1, 1]       # blocks (sized to cover n)
block = [256, 1, 1]     # threads per block
smem = 0                # dynamic shared memory bytes
atol = 1e-5             # verification tolerances for `expected`
rtol = 1e-5
bench = false           # true, or { benchtime = 0.5, warmup = 10, wall_time = false, l2_start = "full-clean", launches = 1 }: time it
#   launches: N launches per timed sample (1..1024 or "auto"); every time is per launch
#   wall_time adds wall-clock stats beside the GPU-event ones;
#   l2_start: full-clean (default), full-dirty, warm (the kernel's own previous run), or none; l2_mode still works
#   preparation runs outside the timing events
#   timed = false in the table keeps it for timed runs and leaves a plain run untimed
# cooperative = true    # a cooperative grid launch (what grid.sync() needs);
#                       # the whole grid must fit on the GPU at once
trace = { warp = 0 }    # value trace: warp index, -1 = all

[args]                  # by parameter NAME
x = { fill = "randn", n = 4096 }               # const float * (input)
y = { fill = "randn", n = 4096 }               # const float * (input)
out = { fill = "zero", n = 4096 }            # float * (output, zeroed)
a = 1.0                                      # float (scalar)
n = 4096                                     # int (scalar: the element count)

[expected]              # by output name
# out = { h5 = "ref.h5", dataset = "out" }
```

An omitted random seed means `1`; regenerated defaults omit the seed field.
Seeds `0` and `1` include the argument index so buffers differ. Other seeds
ignore the argument index: matching seed, fill, element type, size, and fill
options produce identical values across buffers. An optional integer `salt`
in `0..2147483647` overrides this choice explicitly, including `salt = 0`.
So a seed-1 fill gives other bytes when the buffer sits at another parameter
position (another kernel's signature): to compare two kernels' outputs with
`run {same_as}`, state `seed >= 2` or a `salt` on both. A `same_as` whose
inputs differ names such buffers in its `hint`.
For example,
`{ fill = "e2m1_uniform", n = 1024, seed = 20260910, salt = 3 }` preserves
that exact stream even if the buffer moves to another argument index. The
same `salt` field rides HTTP `input` / `input.per_buffer` fills and CLI/API
`args_spec` buffer entries (`ktime --args @file`). It is retained in resolved
plans, conversions, generated recipes and their byte hashes. Omitting it keeps
the seed defaults above. Salt applies to random fills and `lis`; constant,
index-only, H5 and literal-byte inputs refuse it.


Rules:

* The keys are the Python state dict's keys (§1 table; `plan_eval.PLAN_KEYS`,
  closed — a typo is refused by name). `[args]`, `[expected]`, `[dims]` are
  tables; everything else is a top-level key. Arrays are `[a, b, c]`, inline
  tables are `{ k = v }`; `1e-5` is a float, `true`/`false` are booleans.
* Every scalar parameter takes a value: a number or a dims expression in
  `[args]` (or `n`, `params`, `extra_params` in a python plan). One left out
  is refused at the contract (`code: "scalar_unbound"`, naming it); a launch
  used to fill it with the thread count (1.0 for a float) and say nothing
 . An integer scalar named like one of `[dims]`
  takes that dim (a float never does), and an empty tag struct needs none.
  A python plan's `params` entry `{scalar, value}` binds one, and KernelBox's
  `{scalar, expr}` is a dims expression; neither defaults to 0. The plan is
  judged alone, so a run request's `args` cannot fill a scalar the plan
  leaves out. An evaluation made before this rule that left a scalar out is
  stale, so a GPU verb evaluates it again.
* A buffer's element type is its pointer's (`float*` f32, `uint4*` u32). An
  `[args]` table may retype it with `dtype` (a spec name: `float16`,
  `bfloat16`, `uint8`, ...): `x = { fill = "randn", n = 4096, dtype =
  "float16" }` is an f16 buffer of 4096 elements behind any pointer, and the
  evaluation notes it (fp16 data behind a `uint4*`, say). The
  resolved row carries `elem_override`, and the run's wire carries the type
  (`args[i].elem`), because the run otherwise types a parameter from the
  kernel's facts; the fill's digest is bound to it as to the count, so a
  request's `args[i].elem` that differs drops the digest and the run draws
  the fill again. A vector pointer counts in its new lanes (`uint4*` as f16:
  8), in bytes when they do not divide. A pack member takes no `dtype` (its
  bytes are the group's).
* A pointer takes a fill table `{ fill = "randn" | "lis" | "linspace" |
  "seq" | "constant" (value = V) | "zero" | "randbytes", n = N, seed = S }` (a
  recipe — the KernelBox worker makes it for each Run, on the GPU or on its
  CPU as "Where a fill's bytes are made" below says; nothing is uploaded,
  nothing is built on the serve; `seq` is a recipe too — the index as a value),
  `ones` / `rand` (real data, built on the serve and shipped by
  `inputs.h5`), a spec string `"float32;n=4096"`
  (zeroed — a recipe), an h5 dataset `{ h5 = "path", dataset = "name" }`,
  or a **list of numbers** (real data). `randbytes` is **u8 only**:
  full-range random bytes from `randn`'s exact generator; any other
  element type is refused. `rand` is **float only**: its stream is
  uniform `[0, 1)`, which has no integer meaning — for bounded random
  integers use `randint` (or `perm` for distinct ones). The **quantized
  fills** (§1.3: `e4m3_randn`, `e2m1_randn`, `q2_randn`, `nvfp4_randn`,
  `e4m3_f32_randn`, their `*_scales` twins, the AWQ triple `u4_awq` /
  `u4_awq_scales` / `u4_awq_zeros`, `e4m3_uniform`, `e2m1_uniform`,
  `q2_uniform`, `ue8m0`, `e5m2`) are recipes too, each with one storage
  element (u8; f32 for `e4m3_f32_randn_scales`; bf16 for the AWQ scales and
  zeros); they take their layout params (`std`, `lo`, `hi`, `cols`,
  `block`, `group`, `pair`, `signed`, `frac`) in the same table. An h5
  dataset is real data and slow, because the serve reads the file and sends
  its bytes to the GPU's worker, while a recipe is made on the worker and
  nothing is uploaded. So bind an h5 dataset only for bytes that no recipe
  makes, such as a captured case or a real checkpoint, and make random
  weights, scale codes and activations with recipes. The real-data fills
  below and a pack group (§1.2) are built on the serve and sent as bytes too.
* **`std = S`** and **`mean = M`** on `randn` give `z * S + M` over the
  same N(0, 1) draws `z` (`S` a finite number > 0, default 1; `M` any
  finite number, default 0; float buffers only): `{ fill = "randn", n = N,
  seed = 1, std = 0.02 }` for N(0, 0.02) weights, `std = 0.1, mean =
  -0.05` for a decaying log-gate. The arithmetic is f64, then the value
  rounds to the element exactly as plain `randn` does, so `std = 1, mean =
  0` and no keys are the same bytes. Both work with `fast`.
* **`randint`** draws uniform integers in `[lo, hi]`, both ends included:
  `{ fill = "randint", n = "B", lo = 1, hi = "L", seed = 3 }` (paged
  attention's `seq_lens`). `lo` and `hi` are required and may be dims
  expressions. Any element: an integer buffer must hold the range, and a
  float buffer must hold every integer in it exactly (to 256 for bf16,
  2048 for f16, 2^24 for f32). Like `perm`, the serve ships it as data and
  a task (the plan-args bridge) as the worker's recipe.
* **`offsets`** is the balanced segment-offset table, no randomness and no
  `seed`: `n = parts + 1` integers, `offsets[i] = i * (total // parts) +
  min(i, total % parts)`, so the first `total % parts` parts get one item
  more and `offsets[parts] = total`. `{ fill = "offsets", n = "E + 1",
  total = "T * top_k" }` gives MoE expert offsets under balanced routing.
  Integer buffers only; `total` (required, a dims expression allowed)
  must fit the element.
* **The mix fill is the default for `randn`, `rand` and `randbytes`**
  (fill rules 3): three pools of real draws, combined element by element at
  offsets that change every 32-64 Ki elements, written at memory speed. The
  buffer has no period, and `randn` stays exactly N(0, std^2). The resolved
  recipe says `fast = "mix"`, and `fast = false` asks for the full draw. The
  format is `kerneltools.seed_mix`'s docstring. A worker that does not list
  `fast:mix` in `run_cubin_seed_tuning` refuses a big mix fill at dispatch.
* **A task plan keeps fill rules 2.** In a plan with a `[task]` table
  ([PLAN_TASKS.md](PLAN_TASKS.md)), a `randn`, `rand` or `randbytes` fill with
  no `fast` draws in full, `fast = true` is the 64 KiB tile, and only
  `fast = "mix"` draws the mix fill, so recorded task results stay valid.
  Write `fast` explicitly on each random fill before you add or remove a
  `[task]` table.
* **`fast = true`** on a quantized fill (any but the AWQ triple) generates
  one 64 KiB tile and fills the buffer with rotations of it, which is many
  times faster for big buffers. `fast = 262144` sets the tile size in bytes
  (4096 or more). The rotation moves whole elements, rows and scale groups,
  so quantized weights still decode exactly. On `randn`/`randbytes` a tile
  repeats, so a periodic input can hide an indexing bug.
* **`wrap = N`** on `seq` or `linspace` makes the index cycle: element `i`
  gets `i % N`. `seq` gives the counter itself (`0 1 2 … N-1 0 1 …`);
  `linspace` sweeps `0 … 1` over each period. It is exactly periodic, so a
  1 GiB index buffer costs one period of work. Also optional. One file is reserved: the plan's own `<stem>.inputs.h5`, the
  one beside it, is rewritten by every evaluation, so a binding that reaches
  it under any spelling or through any symlink is refused. Bind
  `<stem>.data.h5` (the conversion's freeze file), a copy, or any other
  file, another plan's or another version's `<stem>.inputs.h5` included.
* **Where a fill's bytes are made**, and what they cost each Run. The GPU
  routes below need a buffer of 1 MiB or more, and a smaller buffer costs
  little wherever it is made. A route the worker cannot serve falls back to
  its CPU, which makes the same bytes.
  * `zero`, `constant` and `bits`: on the GPU, in one fill (`bits` when the
    buffer is a whole number of 32-bit words). Each worker hashes the recipe
    once, not each Run.
  * `seq` and `linspace` with `wrap`: the worker's CPU makes one period once,
    and the GPU copies it across the buffer each Run. A period over 1 MiB, or
    one no shorter than the buffer, is made whole on the worker's CPU.
  * `randn` and `randbytes` as the mix fill (the default): the worker's CPU
    makes them each Run at memory speed, and hashes the recipe once per worker.
  * `randn` and `randbytes` with a tile (`fast = true` in a task plan, or a
    size in bytes): the worker's CPU makes one tile, and the GPU writes its
    rotations.
  * the full draw (`fast = false`), `seq` and `linspace` without `wrap`,
    `lis` and the quantized fills (§1.3): the worker's CPU, each Run.
  * A CPU-made recipe of 1 GiB or less that carries a digest is made once
    and kept in the worker's 1 GiB byte cache, so a later Run on the same
    warm worker copies its bytes instead. That includes the mix fill, but
    not a request that keeps nothing.
  * `ones`, `rand`, `perm`, `randint` and `offsets`: built on the serve and
    shipped as data. A task (the plan-args bridge) sends them as recipes
    instead, and then the worker makes `ones` (a constant) and `offsets` on
    the GPU and the others on its CPU.
* A scalar takes a number.
* `outputs = ["y"]` (top level) makes the named buffers the outputs and
  every other buffer an input, whatever the signature says. A conversion
  carries it. A compare reads its roles on both sides, the reference's
  too, so a buffer it calls an input is never judged as an output (§1.12).
* `[dims]` holds at most 256 names.
* **`n` once**: with a `[dims]` table, any count — a fill's `n`, a spec's
  `n=`, an h5 binding's `n`, a scalar, `grid`/`block`/`smem` — may be a dims
  expression string: `"n"`, `"ceil_div(n, 256)"`, `"2*n"`. So may every
  integer fill parameter (`cols`, `block`, `group`, `pair`, `lo`, `hi`,
  `pool`, `wrap`, an integer `value`) and each entry of a fill's `shape`.
  The grammar is integers, the dims, `+ - * / // %` (`/` and `//` both
  floor), parentheses, `ceil_div` (also `cdiv`), `min`, `max`; a geometry
  string may be a tuple, `"(N // 128, M // 128, 1)"`.
* **Named shapes** (`[shapes.<name>]`, `default_shape`) and the **task
  layer** (`[task]`, a `kbox climb` / bench task) are
  [PLAN_TASKS.md](PLAN_TASKS.md): a shape overlays `[dims]`; the serve
  evaluates and runs the default shape, and every other shape is checked
  in the same evaluation. `[sweep]` (`points`, `product`, `draw`,
  `max_points`) lists the points the `sweep` op runs, generated ones as
  ordinary shapes ([PLAN_SWEEPS.md](PLAN_SWEEPS.md) §1).
* `cooperative = true` asks for a **cooperative grid launch** — the launch
  mode `grid.sync()` needs. It is off unless the plan says so. The generated
  default carries it as a commented-out line (annotated form only).
* `grid = "num_sms"` is a **symbolic grid**: dim X becomes the SM count of
  the GPU that runs the kernel. `"N*num_sms"` scales it (N is an int
  1..64). See "Symbolic grid" below.
* `[expected]`: `out = { h5 = "ref.h5", dataset = "out" }` (a basename
  resolves next to the plan, else under the H5 read roots) or a list of
  numbers. The run compares the full buffer with `atol`/`rtol`. No
  reference to give (a gemm with no CPU twin): see "Outputs without a
  reference" (§1.8).
* **`set_row = K`** on an h5 reference judges the output as rows of K
  elements, each row against the reference's row as an unordered multiset,
  so a top-k whose indices come out in another order passes. The compare is
  exact, ties follow the reference, and the buffer's count must be a whole
  number of rows. `expected_verdict.outputs[name]` then says
  `compare: "set"` with `rows`, `bad_rows` and `first_rows`. Code:
  `plan_resolve._set_row`, `serve/run/verdict.py:_host_set_verdict`.
* Errors are structured like the python ones: stage `parse` (TOML syntax,
  with tomllib's line/column), `contract` (keys, names, counts), `write`.
* The serve-process guard is **two-tier** and refuses **before** anything
  is built — a declarative plan can never grow the serve:
  * a **recipe fill** (`zero`/`lis`/`linspace`/`seq`/`constant`/`randn`/
    `randbytes`, the quantized fills of §1.3, and spec strings) is
    regenerated on the worker, so its cap is a **byte budget**:
    `sasspatch._MAX_GEN_BUF_BYTES`, 4 GiB, env `KSCOPE_MAX_GEN_BUF_BYTES`;
  * **value-carrying** data (arrays, h5 bindings, `rand`/`ones`)
    ships its bytes and keeps the element cap
    (`sasspatch._MAX_BUF_ELEMS`, 64 Mi).
  The all-buffers total stays capped at 2 GiB
  (`KSCOPE_RUN_MAX_TOTAL_BYTES`), or at a named boundary's own cap
  (`KSCOPE_RUN_MAX_TOTAL_BYTES_BY_BOUNDARY`, [RUN_CAPS.md](RUN_CAPS.md)). A bad env
  value keeps the default and says so once on stderr.

### 1.3 Quantized random fills

A quantized kernel reads narrow codes plus a scale table. Constant codes
are a poor test: a GEMV with all-1.0 weights cannot catch a wrong k
index, and a constant scale table cannot catch a wrong block index. These
fills give RANDOM codes and RANDOM scales, still as ~200-byte recipes. The
worker and the plan evaluator expand them with one module,
`kerneltools.seed_patterns` (the generator is the spec; no host-side copy).
Each has one storage element: `u8`, except `e4m3_f32_randn_scales`, whose
buffer is `f32`, and `u4_awq_scales` / `u4_awq_zeros`, whose buffers are
`bf16`.

| fill | what the bytes are | layout params |
|---|---|---|
| `e4m3_randn` | fp8 e4m3 codes `[rows, cols]`, never a NaN code | `cols` (required), `std`, `lo`, `hi`, `block` (128), `pair` |
| `e4m3_randn_scales` | the ue8m0 scale of each `block x block` block, `[ceil(rows/block), ceil(cols/block)]` | the same params as its codes |
| `e2m1_randn` | fp4 e2m1 nibbles, LOW nibble first, `[rows, cols/2]` | `cols`, `std`, `lo`, `hi`, `group` (32), `pair` |
| `e2m1_randn_scales` | one ue8m0 scale per `group` along a row, `[rows, cols/group]` | the same params as its codes |
| `q2_randn` | Q2 2-bit codes, four per byte little-end-first, `[rows, cols/4]` | `cols`, `std`, `group` (16), `pair` |
| `q2_randn_scales` | two e5m2 bytes (s1 = signed outlier, s2 >= 0) per group, `[rows, cols/group, 2]` | the same params as its codes |
| `nvfp4_randn` | NVFP4 codes: e2m1 nibbles, LOW nibble first, `[rows, cols/2]` | `cols`, `std`, `group` (16), `pair` |
| `nvfp4_randn_scales` | one ue4m3 byte (e4m3, sign 0) per 16 codes of a row, `[rows, cols/group]` | the same params as its codes |
| `e4m3_f32_randn` | fp8 e4m3 codes `[rows, cols]` | `cols`, `std`, `group` (128), `pair` |
| `e4m3_f32_randn_scales` | one **f32** scale per 128 codes of a row (per-token-group), `[rows, cols/group]`, count in f32 values | the same params as its codes |
| `u4_awq` | AWQ int4 codes of `W[K, N]`, two per byte ALONG K (even k in the low nibble), `[K/2, N]` | `cols` (= N, required), `std` (0.02), `group` (128, even, divides K), `pair`, `frac` (false) |
| `u4_awq_scales` | one **bf16** scale per `group` rows of K and column, `[K/group, N]` | the same params as its codes |
| `u4_awq_zeros` | one **bf16** zero-point per `group` rows of K and column, `[K/group, N]`: an integer 0..15, or with `frac = true` a fractional one | the same params as its codes |
| `e4m3_uniform` | uniform over the 254 finite e4m3 codes | none |
| `e2m1_uniform`, `q2_uniform` | every byte is valid: exactly `randbytes` | none |
| `ue8m0` | scale exponents, uniform over `lo..hi` (1..254) | `lo`, `hi` (127) |
| `e5m2` | finite e5m2 bytes: exponent `lo..hi` (0..30), random mantissa | `lo`, `hi` (15), `signed` (false) |

A `*_randn` pair draws a hidden weight sample `x ~ N(0, std)` per chunk from a
generator seeded by `(seed, pair, c)`, so the codes fill and the scales fill
of one weight, given the same params, pair exactly. `pair` defaults to the
parameter index, so two buffers that must agree state the same `pair`. The
NVFP4, fp8+f32 and AWQ fills take their scales from the sample, as a real
checkpoint does. The host references for kernels that read them are
`seed_patterns.dequant_nvfp4`, `dequant_e4m3_f32` and `dequant_u4_awq`, over
the same bytes, and `kerneltools.seed_patterns` documents every format.
The default exponent range keeps a chain finite: nothing saturates at a
4-sigma block maximum.

A large quantized fill drawn in full can be slow, and the plan check then
refuses it with code `slow_plan` ([SLOW_PLANS.md](SLOW_PLANS.md) §3). Give
both halves `fast = true`, or set `allow_slow = true` when recorded results
depend on the exact bytes. A count that does not fit the stated layout is
refused at evaluation, and a worker that does not advertise the pattern
(`capabilities.run_cubin_seed_patterns`) refuses the run before any bytes ship.

### 1.2 Pack groups (`packs`)

A kernel with more than 16 pointer params does not fit the worker's
16-buffers-per-direction layout. A plan may **pack** several pointers into
ONE `uint8` buffer at **stated** byte offsets — offsets are written in the
plan, never computed:

```toml
[packs]
qk = { bytes = 4096 }                # the group's total size (or a dims expr)

[args]
q = { pack = "qk", offset = 0,    fill = "randn", n = 512, seed = 1 }
k = { pack = "qk", offset = 2048, fill = "zero",  n = 512 }
```

Rules (all refused by name at evaluation):

* `packs.<group>` takes only `bytes` (closed subkeys). The group ships as
  literal bytes, so `bytes` is capped by the value-carrying tier (64 Mi).
* A pack binding takes `pack`, `offset` and one content binding (a fill
  table, an h5 binding, or a bare `n` = zeroed). Its subkeys are closed.
* An unknown group name is refused with the declared group list.
* `offset` must be `>= 0`, a multiple of the member's element size, and
  `offset + n * elem_bytes` must fit the group's `bytes`.
* Members of one group must not overlap. Gaps are zero-filled.
* A packed member MAY carry `expected` — it is always judged on the
  HOST, over the member's own readback slice of the group's return (the
  same mechanism bf16 expected always used; the run forces that member's
  `read_back` to its full count). The worker-side whole-buffer compare
  stays refused at the item layer (the worker's output is the group).
  The member's slice end (`offset + n * elem_bytes`) is bounded by the
  volume-staging cap (`KSCOPE_HEAD_FULL_MAX_BYTES`, 32 MiB): a group
  return over the inline result-leg budget rides the task-store volume
  (below), and only past the staging cap does the run refuse in words.

On the wire (`mcp_exec.build_run_item`): one `uint8;n=<bytes>` output per
group, member seeds composed at their offsets, and the member's kernel
param becomes `{"ptr": "output", "idx": <group>, "offset": <bytes>}`, which
the worker's launch plan resolves. Readback fetches each group once and
slices it per member on the host. A group return over the inline result-leg
budget (`abi.py:readback_total_bytes`) rides the task-store volume, bounded by
`KSCOPE_HEAD_FULL_MAX_BYTES` (32 MiB). The layout rides the plan layer
(`resolved.json` carries per-row `pack` and top-level `packs`), and the run
re-validates it against the final buffer counts: a layout that a request
override broke is dropped with `pack_note`. Code:
`sasspatch._validate_args_spec`, `mcp_exec.build_run_item`.

### 1.5 Die-side placement (`places`)

A B200 or B300 is two dies, and each die has its own DRAM and L2 side, which the CUDA driver calls a
**locality domain**. Which side a buffer lives on changes its bandwidth, so a plan may pin a
buffer to one:

```toml
[places]
weights = "side0"
acts    = "side1"

[args]
weights = { fill = "randn", n = 1048576 }
acts    = "float32;n=1048576"          # a spec string can be placed too
```

`places` is a top-level table keyed by parameter name, like `tol`, because an output's usual
spelling is a bare spec string, which cannot carry a subkey. The policies are `side0`, `side1`,
`any` (KernelBox picks one domain) and `stripe` (16 MiB chunks alternating the two domains,
two at least). Evaluation refuses by name an unknown or non-string policy, a name that is not a
buffer parameter, a pack group member (the group ships as one buffer, §1.2), and kernelbox's
alias `both`, since the worker echoes `stripe` and a plan asking for `both` could never match
its own echo. A request override that breaks a placement refuses the run rather than dropping
it, because a dropped placement would credit the number to a side the buffer never had.

**How it is placed.** KernelBox makes each placed buffer itself with `cuMemCreate` on a locality
domain, which needs a driver with the CUDA 13.4 API or newer (branch 615 or later; Modal's images reach
it through `cuda-compat-13-5`). It reads each chunk's domain back from the driver and echoes the
`mlop` block (the name predates the locality route): `placed_backend: "locality"` and, per
buffer in `placed`, its policy and the read-back `side` (0 or 1, or 2 for a stripe).

**On several GPUs.** A plan with `gpu_count` or `multi_gpu` may use `places` too. KernelBox then
makes one copy of each placed buffer per GPU, each on that GPU's own locality domain of the asked
side, and maps GPU `i`'s copy at the buffer's address plus `i * (1 << 40)`, as it maps every other
buffer of a multi-GPU run ("Multiple GPUs in one process"). Every GPU can read and write every copy.
The echo's entry for such a buffer also carries `copies` (the number of GPUs), and its `side` is
the read-back of every copy's chunks together, so a copy on the wrong side fails the echo check.

**The echo is the check.** A worker that ignores `place` still answers ok, so the run refuses
(`stage: place-echo`) unless `placed_backend` is `"locality"`, every placed buffer is named with
the policy asked for, and its side is one that policy can produce. KernelBox refuses by name a
GPU with one locality domain (`one_side`: an H100, an RTX PRO 6000) and a driver without the
API (`no_locality_api`). The serve refuses a placement on a one-domain arch before anything
ships, from the cubin's own arch (`rsi_core.arches.locality_refusal`).

**Cost.** Each placed buffer is its own allocation: one domain rounds up to the allocation
granularity (2 MiB on a B200), and a stripe to whole 16 MiB chunks. The allocation gate prices
it at that rounded size, so place large buffers, not scalars. The gate is a floor: a GPU with a
coarser granularity only moves the refusal into the worker, never into a wrong number.

The placement and the chip's UUID land in the run's provenance. A timing taken with placement is
not comparable to one taken without it, nor to one taken on another chip, because the same SKU
ships different SM harvest splits.

### 1.5c Cluster, L2 and carveout launch keys

Six optional top-level keys set CUDA launch attributes that every launch of
a run carries. The KernelBox worker sets them for the run and puts back what
it changed afterwards, so the next run and the next timing start as if
nothing had been set.

```toml
cluster = [8, 1, 1]
preferred_cluster = [16, 1, 1]          # sm_100+: try 16-block clusters, fall back to 8
cluster_policy = "spread"               # or "default", "load_balancing"
portable_cluster_size = "allow_non_portable"   # or "default", "require_portable"
l2_window = { param = "w", hit_ratio = 1.0, hit_prop = "persisting", miss_prop = "streaming" }
l2_persist_bytes = 33554432             # the persisting L2 set-aside
smem_carveout = 100                     # prefer the most shared memory (0: the most L1)
```

* `preferred_cluster` is `CU_LAUNCH_ATTRIBUTE_PREFERRED_CLUSTER_DIMENSION`:
  the GPU groups blocks into the larger cluster where it has room and falls
  back to the regular `cluster` elsewhere, which suits big clusters on a
  70-SM side. Its x and y must be multiples of the cluster's, its z must be
  the cluster's, and it must divide the grid; the plan check refuses
  otherwise (`preferred_cluster_not_multiple`, `preferred_cluster_grid`).
  When the plan states no `cluster`, the worker checks it against the
  cubin's `__cluster_dims__` at launch.
* `cluster_policy` is `CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE`.
  `"rubin_dsmem_locality"` (policy 3) is for Rubin-class GPUs only and is
  refused (`cluster_policy_rubin_only`).
* `portable_cluster_size` is `CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE`
  (attribute 17). The worker opts a function into a non-portable cluster
  size when its cubin requires more than 8 blocks per cluster, or when
  `preferred_cluster` asks for more than 8, unless the plan says
  `"require_portable"`, which then refuses such a launch.
* These three act only on a launch with a cluster. A run whose launches had
  no cluster fails (`launch_attrs_no_cluster`). A GPU older than sm_90 (or
  sm_100 for `preferred_cluster`) refuses them (`launch_attrs_arch`).
* `l2_window` is `CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW` over one buffer
  parameter. `bytes` defaults to the rest of the buffer from `offset` (of a
  pack member, the rest of the member) and is capped at the GPU's maximum
  window
  (`CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE`, attribute 109), a
  member's default too; an explicit `bytes` over that maximum is refused
  (`l2_window_too_big`).
  `hit_ratio` (0 to 1, default 1) of the lines get `hit_prop` (default
  `"persisting"`), the rest `miss_prop` (default `"streaming"`; CUDA takes
  only `"normal"` or `"streaming"` for misses).
* `l2_persist_bytes` is the persisting set-aside (`cuCtxSetLimit` with
  `CU_LIMIT_PERSISTING_L2_CACHE_SIZE`), capped at the GPU's maximum
  (attribute 108). Persisting lines need a set-aside, so a window with
  `hit_prop = "persisting"` and no set-aside persists nothing. Under MIG the
  set-aside is disabled and the run refuses (`l2_persist_unavailable`).
* After the run the worker calls `cuCtxResetPersistingL2Cache` and puts the
  limit back. Within the run, the timing's L2 start (`l2_start`) is not
  built to evict persisting lines, so a timed launch may start with the
  window's lines already in L2: keeping them there is what the key is for.
* The window is not side-aware: a persisting line lives in the L2 slice that
  owns its address, so on a B200 a window over far memory still crosses the
  die fabric (help {topic: "sides"}).
* `run` (with or without `bench`), `ktime`, `sass_trace` and `trace` carry
  them to every launch they make. `profile` launches under Nsight Compute
  without the cluster and L2 keys, so it refuses a plan that sets any of them
  (`launch_attrs_verb`); it carries `smem_carveout`.
  The keys are for one GPU (`launch_attrs_multi_gpu`). `l2_window` and
  `l2_persist_bytes` with `[exec]` are refused for now (`exec_side_l2`),
  because the persisting L2 on one domain's green context is unproven on
  silicon.
* A replayed launch ([IMPORT_BINARY.md](IMPORT_BINARY.md) §8.7) applies its
  captured preferred cluster as `preferred_cluster`, unless the plan states
  its own. A captured policy, size mode or access policy window is dropped
  with a note, as before; the plan's own keys set them.

A source can fix the cluster itself with `__cluster_dims__(x, y, z)`, and a
launch then has to ask for that shape or for none. Written with doubled
brackets, `__cluster_dims__((x, y, z))` is one argument whose value is its
last number, so nvcc compiles cluster `[z, 1, 1]` silently. A build reply
names such places (`cluster_dims_warning`), and the editor marks them as
warnings.

A run's `launch.launch_attrs` is what the plan asked, and
`launch.launch_attrs_echo` is the worker's echo of what it set. A KernelBox
server or worker that predates the keys is refused by name
(`launch_attrs_unsupported`), never run without them.

#### The shared-memory carveout (`smem_carveout`)

`smem` sizes each block's dynamic shared memory. It does not choose how the SM
splits its combined L1 and shared-memory pool (256 KiB on a B200, with
shared-memory carveouts up to 228 KiB), so without another key the driver
picks the split. `smem_carveout` states a preference, which the worker sets
on every launch of the run as
`CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`, and also sets on each
launched function as `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`,
because Nsight Compute's kernel replay did not follow the launch attribute alone.
After the run the worker puts each function's attribute back to the driver's
choice (-1), so the next run starts from it.

| Value | Meaning |
|---|---|
| `-1` or `"default"` | The driver chooses, as with no key. Nothing is set. |
| `0` or `"max_l1"` | Prefer the most L1 and the least shared memory. |
| `1` to `99` | Prefer that percentage of the GPU's maximum shared memory, rounded up to a carveout the GPU supports. |
| `100` or `"max_shared"` | Prefer the most shared memory and the least L1. |

Any other value is refused before dispatch (`bad_smem_carveout`). The
carveout is a preference the driver may override, and a run cannot read back
the split it got, so profile the same plan and read Nsight Compute's
`launch__shared_mem_config_size`. `profile` carries `smem_carveout` and no
other launch key.

#### One die's SMs (`[exec]`)

`places` decides where memory lives, and `[exec]` decides which SMs run the launch.

```toml
[exec]
side = 1                 # locality domain 1: one die of a B200 or B300, or "any"
# supplemental = true    # also the domain's supplemental SMs (driver API 13050)
# sm_count = 32          # only 32 of them (even)
# coschedule = 8         # the split's coscheduledSmCount (even, at most 32)
```

The run item then carries `exec_side` (and `exec_supplemental`, `exec_sm_count`,
`exec_coschedule`), and KernelBox runs the worker in a green context made from that domain's SMs:
70 of a B200's 148, or 76 and 72 with the supplemental SMs. `side = "any"` takes every domain's
guaranteed SMs at once (140 on a B200, exactly 70 per die), and needs driver API 13050 (CUDA 13.5).
`sm_count` asks the split for fewer SMs, which is how a kernel's per-side scaling is measured, and
`coschedule` sets how many SMs the split keeps together for clusters. The counts follow the
driver's rules (`sm_count` even, `coschedule` even and at most 32, `sm_count` a multiple of it),
and the plan check refuses others by name (`exec_sm_count`, `exec_coschedule`), as it refuses
`side = "any"` with `supplemental = true` (`exec_any_supplemental`). A KernelBox server without
`capabilities.run_cubin_exec_split` refuses `"any"`, `sm_count` and `coschedule` by name
(`exec_split_unsupported`). A grid of `num_sms` blocks sizes to the domain, because KernelBox resolves
`num_sms` against it, and `%smid` stays physical, so an `sm_side` map and `places` mean the same
sides as on the whole GPU. The worker is a plain process, so a fault stays in it.

The serve sizes a symbolic grid under `[exec]` with the GPU catalog's
measured `locality_domain_sms` (70 on a B200), or with `sm_count` when the
plan sets it. Where neither gives a reliable count, a grid of `num_sms` is
refused (`exec_side_num_sms`). The run refuses (`stage: exec-side-echo`)
unless the result's `exec_side` block names the domain, the supplemental
choice and the granted count the plan asked for. KernelBox refuses a GPU with
one locality domain (`one_side`), a driver without the locality API
(`no_locality_api`), and splits the driver refuses (`exec_split_refused`).
`[exec]` does not combine with `gpu_count` or `multi_gpu` (`exec_multi_gpu`),
and an NCU profile and a trace refuse it (`exec_side_profile`,
`exec_side_trace`), because they run on the whole GPU. A `cluster` under
`[exec]` needs `capabilities.run_cubin_exec_side_cluster`.

### 1.6 The SM to die-side map (`fill = "sm_side"`)

Runnable examples with exactly 70 active SMs per side, persistent dual-reader
controls and saved plans: [two-side DRAM gallery](../demos/dram_bandwidth/SIDES.md).

A kernel that wants to know **which side it is running on** reads its own
`%smid` and indexes a map:

```toml
[args]
sm_side = { fill = "sm_side" }     # u8, always 256 bytes
```

```cuda
extern "C" __global__ void k(const unsigned char* sm_side, ...) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    unsigned char e = sm_side[smid];
    int side = e >> 7;              // 0 or 1
    int rank = e & 0x7f;            // this SM's rank within its own side
}
```

In hand-written SASS the read is `S2R Rx, SR_VIRTUALSMID` — `SR_SMID` does
not assemble.

**The buffer is always 256 bytes, never `num_sms`.** 256 is the format's own
ceiling (128 per side is exactly the 7 rank bits), so one fixed buffer holds
any chip's map. The bytes past a chip's SM count are `0xFF` (side 1, rank
127, which no real SM has), so an out-of-range `%smid` reads a value the
kernel can detect. Stating any other `n`, a non-`u8` buffer or any option is
refused.

#### It is measured, and it belongs to one chip

The map cannot be computed. It is measured by racing a pointer chase into a
buffer in one die's memory against one into the other die's memory and asking
which is nearer for each SM. It needs a two-die B200 or B300. On a one-die GPU
(an RTX PRO 6000 or an RTX 5070, sm_120a) there is nothing to measure, and the
run refuses with words that say so.

KernelBox measures the map itself, in its own process, on a driver with the CUDA 13.4 API
(branch 615 or later, or a Modal GPU, whose KernelBox image carries the CUDA compatibility
driver). It allocates each buffer with `cuMemCreate` on one locality domain
(`CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`), checks where the driver put it
(`CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL`) and returns the map as the
`{"fill": "sm_side"}` output seed of `run_cubin@1`. Every token may use it. An older driver
refuses with `no_locality_api`, and the refusal says an operator can open it with a CUDA 13.4
driver.

It is also specific to **one physical board**. The same SKU ships SM harvest
splits from 70/78 through 78/70, so a map from one chip is wrong bytes on the
next. The serve measures on first use and caches under the chip's UUID —
never under the product name or the SM count, which would collide two boards
that differ.

**Where the map is checked.** A Modal boundary may hand each dispatch a
different container and chip, so a run ships the cached map of the chip the
GPU type last resolved to and names that chip (`outputs[j].measured_on`). On
that chip KernelBox uses the bytes as sent. On another chip it measures that
chip's map in the run's own container before the first launch, and the reply
says so in `sm_side_remeasured`. The serve accepts a re-measured map only when
its bytes, digests and chip all agree and the bytes pass the probe's own checks
(`smside_ops.check_maps`), and only then caches it under the chip that ran.
`run`, `compare`, `sweep`, `bench_pair`, `profile`, `ktime`, `sass_trace` and
`trace` all measure in place and hold every launch to this rule.

The probe runs only when no map of the GPU type is cached yet, in its own
dispatch (timeout `KSCOPE_SM_SIDE_PROBE_TIMEOUT_S`, 180 s). A run that landed
on another chip and could not measure in place runs again, up to 3 runs in all,
and then refuses with `sm_side_wrong_chip`. A plan with `gpu_count` above 1
refuses the fill (`sm_side_multi_gpu`), the serve-less `--plan-file` path
refuses it, and an exported item refuses it (`export_needs_sm_side`). An
`sm_side` fill works under `[exec]`, because a green context keeps the
physical `%smid`.

### 1.6b Page sides (`fill = "page_side"`, `fill = "side_hash"`)

On a GPU with two L2 sides (H100/H200/GH200, B200, B300: sm_90a, sm_100a,
sm_103a) every address belongs to one side. A kernel can compute
the side of any address of a buffer from two tables:

```toml
[args]
w = { fill = "randn", n = 1048576 }
t = { fill = "page_side", buffer = "w" }   # u8; length derived from w
h = { fill = "side_hash" }                  # u32, n = 1
```

```cuda
extern "C" __global__ void k(const float* w, const unsigned char* page_side,
                             const unsigned int* side_hash, float* out) {
    const float* p = w + blockIdx.x * 1024;            // any address in w
    unsigned long long addr = (unsigned long long)p;
    unsigned long long base = (unsigned long long)w & ~((2ull << 20) - 1);
    int side = page_side[(addr - base) >> 21]
             ^ (__popcll(addr & side_hash[0]) & 1);    // 0 or 1
    // ...
}
```

That is `side = page_side[(addr - (w_base & ~(2 MiB-1))) >> 21] ^
(__popc(addr & side_hash) & 1)`. The table has one byte per 2 MiB page of
`w`, counted from the page that holds `w`'s first byte. `side_hash` holds
the in-page address bits whose parity flips the side; it is one constant
per chip.

**The length is derived.** `page_side` is `table_len(bytes of w)` =
`(bytes + 2*2 MiB - 2) // 2 MiB`: the most pages that many bytes can
touch at any alignment. So one length fits wherever the allocator puts
`w`. The bytes past the pages `w` really spans are `0xFF`, neither side, so
a stray index reads a value the kernel can detect. Stating `n` is allowed
only when it equals the derived length; any other `n` is refused, naming
the derived one. `side_hash` is always one `u32`.

**It is measured per run.** The KernelBox evaluator measures both tables on
the real buffer, after allocation and before any launch, and writes them as
the buffer's seed, so every reset restores them. The serve holds no cache: the
worker answers with a `page_side@1` block (chip UUID, mask, labels, per-buffer
page counts), and every result is verified against it on run, ktime, NCU
profile, SASS trace and value traces. How the measurement works:
[KernelBox's PAGE_SIDE.md](../../kernelbox/docs/PAGE_SIDE.md).

By default the side labels are relative (side 0 is SM 0's side). On a B200 or
B300 with the locality API they are absolute, the numbering `places` and
`sm_side` use, and a run that also uses either refuses relative labels. A
table is the kernel's input, never a judged output. Refused before anything
runs: other keys than `fill`, `buffer` and a matching `n`; a `buffer` that is
not another buffer parameter; a wrong element type; a table or its target in a
pack group; and a cubin whose arch has one L2 side
(`mcp_result.dispatch_arch_refusal`).

### 1.7 Tensor maps (`CUtensorMap` parameters) and `[buffers]`

A TMA kernel takes a tensor as a `const __grid_constant__ CUtensorMap`
parameter: a 128-byte descriptor the host encodes with
`cuTensorMapEncodeTiled` from the tensor's device address and its geometry.
The serve never knows a device address. So the plan states the geometry
and names the buffer, and the KernelBox worker encodes the descriptor
against that buffer's worker address at launch (its launch plan's
`{"tma_desc": {...}}` parameter). A tensor a kernel reads ONLY through a map
has no pointer parameter; the `[buffers]` table declares it.

```toml
[buffers]      # buffers no pointer parameter reaches: only a tensor map
b = { role = "input", dtype = "uint8", fill = "ue8m0", n = 58720256, shape = [7168, 8192], seed = 595, salt = 11, lo = 17, hi = 19, fast = true }

[args]
b_tmap = { tensor_map = "b", dtype = "uint8", global_dim = [128, 7168, 64], global_strides = [8192, 128], box_dim = [128, 128, 1], swizzle = "128b" }
sfb = { fill = "ue8m0", n = 7340032, seed = 595, lo = 56, hi = 64 }   # a pointer parameter, as ever
```

The binding mirrors `cuTensorMapEncodeTiled`. Every list is innermost
dimension first:

| key | meaning | default |
|---|---|---|
| `tensor_map` | the buffer the map reads: a `[buffers]` name or a pointer parameter's name | required |
| `dtype` | `uint8`, `float16`, `bfloat16`, `float32`, `float64` | required |
| `global_dim` | the tensor's size per dimension, in elements (rank 1..5) | required |
| `global_strides` | bytes between consecutive indices of dimensions 1.., `rank - 1` entries, each a multiple of 16 | packed |
| `box_dim` | the tile one TMA copy moves, 1..256 per dimension | required |
| `element_strides` | 1..8 per dimension | all 1 |
| `swizzle` | `none`, `32b`, `64b`, `128b` | `none` |
| `l2_promotion` | `none`, `64b`, `128b`, `256b` | `none` |
| `oob_fill` | `none`, `nan_request_zero_fma` (float types only) | `none` |
| `interleave` | `none` only | `none` |
| `offset` | bytes from the buffer's start to the tensor's first element, a multiple of 16 | `0` |

Any integer may be a dims expression (`"K / 256"`). The resolved row keeps
the canonical map (`kind: "tensor_map"`, every default written out); the
module that owns the vocabulary, the checks and the wire form is
`rsi_core.tensormap` (`core/rsi_core/tensormap.py`), shared with KernelBox.

A `[buffers]` entry is a spec string (`"uint8;n=4096"`, zeroed) or a table
with `dtype` and one content binding: a fill table, an h5 binding, or `n` /
`shape` (zeroed). It becomes a buffer row after the signature's parameters,
so every name-keyed table reaches it like a pointer buffer: `outputs` (a map
a kernel stores through), `[expected]`, `tol`, `readback`, `places`. The
positional keys (`inputs`, a spec list in `outputs`, `params`) follow the
signature only. The run returns, records and saves it under its name.

A tensor map can write a buffer even when the signature has no pointer to it.
For a comparison with a pinned acceptance predicate, declare every such
buffer that the kernel only reads with `role = "input"`. For a buffer the
kernel writes, use `role = "output"` or list the buffer in `outputs`.
If you use both forms, they must agree. A pin refuses an undeclared role
before dispatch with `hidden_role_under_pin`. Other runs still treat a
buffer omitted from `outputs` as an input when it has no declared role.

Refused by name, at evaluation and again over the run's final sizes (the
shared validator, `sasspatch._validate_args_spec`):

* a `CUtensorMap` parameter with no binding (`tensor_map_unbound`; there is no
  default map, because the geometry is the kernel's contract);
* a map that reaches past its buffer (the reach is `offset + element bytes x
  global_dim[0] + sum((global_dim[i] - 1) x global_strides[i - 1])`), and a
  request that shrinks the buffer under it;
* an `offset` that is negative or not a multiple of 16, and the encode rules
  the driver would refuse (strides, box sizes, element strides);
* a `[buffers]` entry no map reads, one named like a parameter, one without
  `dtype`, and an interleaved map;
* an evaluation made against another signature (`plan_stale`);
* a dtype that some deployed worker encodes wrong or none encodes (`int32`,
  `int8`, 16-bit and 64-bit integers, TF32, sub-byte types). A TMA copy moves
  bytes unchanged, so a same-size type loads the identical tile: `float32` for
  int32 data, `uint8` for int8, `float64` for an INT64 map, and a `uint8` map
  counted in bytes for packed fp4 (`16U4_ALIGN8B`).

#### Several maps in one buffer (`offset`)

Every buffer, a `[buffers]` entry included, is one of the worker's 16
per-direction buffers. A kernel that reads more tensors than that (a grouped
GEMM reads 4 per group) puts several tensors in one buffer and gives each map
the byte `offset` where its tensor starts. Offsets are stated, never
computed. Two ways:

One buffer, one recipe; each map states where its tensor starts:

```toml
[buffers]
a = { dtype = "uint8", fill = "ue8m0", n = 3670016, seed = 595, salt = 20, lo = 17, hi = 19 }

[args]
A_tmap0 = { tensor_map = "a", offset = 0,      dtype = "uint8", global_dim = [128, 248, 28], global_strides = [3584, 128], box_dim = [128, 64, 1], swizzle = "128b" }
A_tmap1 = { tensor_map = "a", offset = 888832, dtype = "uint8", global_dim = [128, 176, 28], global_strides = [3584, 128], box_dim = [128, 64, 1], swizzle = "128b" }
```

Or a pack group (§1.2): each member has its own content binding, and a map
over a member starts at the member (plus its own `offset`, 0 unless stated):

```toml
[packs]
sf = { bytes = 1048576 }

[buffers]
sfa0 = { dtype = "uint8", pack = "sf", offset = 0,      fill = "ue8m0", n = 524288, seed = 595, salt = 40, lo = 56, hi = 64 }
sfa1 = { dtype = "uint8", pack = "sf", offset = 524288, fill = "ue8m0", n = 524288, seed = 595, salt = 41, lo = 56, hi = 64 }

[args]
SFA_tmap0 = { tensor_map = "sfa0", dtype = "float64", global_dim = [65536], box_dim = [128] }
SFA_tmap1 = { tensor_map = "sfa1", dtype = "float64", global_dim = [65536], box_dim = [128] }
```

The first form is the one for big tensors: the buffer is ONE worker-side
recipe, so nothing ships. A pack group ships as literal bytes, capped by the
value-carrying tier (64 Mi), so it suits small tensors that each want their
own fill.

On the wire the map's `tma_desc` carries `offset` (the member's offset plus
the map's own). A run with a nonzero offset needs the server's
`run_cubin_tma_offset` capability and its `tma_offset_maps` echo.

A launch with a tensor map holds at most 64 kernel parameters
(`WORKER_MAX_KERNEL_PARAMS`), and ktime and the SASS trace add one of their
own. A struct whose members are tensor maps cannot be bound, and a descriptor
declared as the kernel's own struct is refused (`param_type_unmodeled`):
declare it `const __grid_constant__ CUtensorMap`.

Every verb that launches a kernel binds the maps the same way, through
`launch/layers.py` `bind_plan_tensor_maps`: run, ktime, SASS trace, CUDA trace
and profile, from the serve, its MCP tools, the UI and the `lineinfo-split`
CLI with `--plan`. Profile needs the server's `profile_cubin_tma_desc`
capability and still refuses packed buffers. `kbox run`, `kbox sass ab
--remote` and `kbox climb` take the plan with `--plan-file`.
`POST /api/launch_preview` answers `tensor_map_unbound` for every launching
verb whose plan leaves a map unbound.

### 1.1 The python plan

The file follows the KernelBox iterate contract: `init_once()` (or `init()`)
returns one state dict; optional `run(inputs)` computes a CPU reference and
fills `expected`. It may import ONE shared header module (§1.4).
CUDA Explorer rules (they hold for TOML too, minus `run`):

| key | meaning |
|---|---|
| `args` | dict by parameter NAME. A pointer takes a numpy array / torch tensor, a spec string `"float32;n=4096"`, a fill dict `{"fill": "randn"\|"lis"\|"linspace"\|"constant"\|"zero"\|"randbytes"\|"seq"\|"rand"\|"ones"\|"perm"\|"randint"\|"offsets", "n", "seed", "value"}` (plus `std` on randn, `pool`/`group` on perm, `lo`/`hi` on randint, `total` on offsets) — or a QUANTIZED fill (§1.3: `e4m3_randn`, `e2m1_randn`, `q2_randn`, `nvfp4_randn`, `e4m3_f32_randn`, their `*_scales` twins, the AWQ triple, `e4m3_uniform`, `e2m1_uniform`, `q2_uniform`, `ue8m0`, `e5m2`; one storage element each, layout params `std`/`lo`/`hi`/`cols`/`block`/`group`/`pair`/`signed`/`frac` in the same table) — `{"h5": path, "dataset": name}` (holding exactly the buffer's count, else `h5_count_mismatch`; `{<dim>}` and `{shape}` in either string name the point), or a pack binding `{"pack": group, "offset": bytes, …}` (§1.2). A scalar takes a number. Missing pointers get the derived default. **Size rule:** `randn`/`lis`/`linspace`/`seq`/`constant`/`zero`/`bits`/`randbytes` and the quantized fills are RECIPES — the KernelBox worker makes them for each Run, on the GPU or on its CPU (§1.0, "Where a fill's bytes are made"), nothing is uploaded, `n` is bounded by the 4 GiB byte budget (`KSCOPE_MAX_GEN_BUF_BYTES`). A numpy array, an h5 dataset, `rand`/`ones`/`perm`/`randint`/`offsets` are real data (a task's plan-args bridge sends those as worker recipes): capped at 64 Mi elements; ≥ 1 MiB is staged once on the GPU side by content (sha256) and reused across runs; below that it rides inline. An h5 dataset is the slow choice: the serve reads and hashes the file at every run, though one of 1 MiB or more is sent only once by content, so bind one only for bytes no recipe makes, such as a captured case or a real checkpoint, and make random weights, scale codes and activations with recipes (§1.0). `run(inputs)` sees the identical values either way (bf16 as `torch.bfloat16`). |
| `packs` | `{group: {"bytes": N}}` — named pack groups; see §1.2. |
| `buffers` | `{name: binding with dtype}` — buffers only a tensor map reads; a `CUtensorMap` parameter's `args` entry is a tensor-map binding. See §1.7. |
| `outputs` | list of param names that are outputs (else: from the signature; `const T*` = input) |
| `shape` (per buffer) | a buffer may declare 2-D/3-D: a spec string `"bfloat16;shape=64,64"` (count = the product; an `n=` beside it must agree), a fill dict key `"shape": [R, C]` (then `n` is optional), or simply a 2-D/3-D numpy array. `run(inputs)` sees the array with that shape. |
| `expected` | dict by output name (or list in output order): full-buffer compare on the worker with `atol`/`rtol` → PASS/FAIL. An h5 reference `{h5, dataset}` must hold exactly the buffer's count (`h5_count_mismatch`); its `h5` and `dataset` may name the point: `{<dim>}` and `{shape}` (`dataset = "out_{n}"`). A `[shapes.<name>.expected]` table overlays it by name at that shape ([PLAN_SWEEPS.md](PLAN_SWEEPS.md) §2). |
| `inputs`, `outputs`, `params`, `extra_params`, `n` | the KernelBox positional keys still work |
| `grid`, `block` | Positive int or list/tuple of 1–3 positive ints (Python or NumPy integers); omitted axes become 1. Floats, booleans, numeric strings inside literal lists, and mappings are refused without coercion. Scalar dim expressions remain supported; `dims` = name→int. `grid` (only) may be symbolic: `"num_sms"` / `"N*num_sms"` in dim X — see "Symbolic grid". The plan contract applies the run's launch caps ([RUN_CAPS.md](RUN_CAPS.md)) in the run's words: grid per axis, block, then grid x block total threads, with a string worked out over `dims` exactly as the run will. A symbolic X is known only on the GPU, so only its y and z are checked; the total is checked only when the plan states both `grid` and `block`. |
| `smem` | Nonnegative byte count or dim expression. The plan contract refuses what the run refuses, in the run's sentence (`sasspatch.shmem_over_cap`): an int 0..233472, the worker's opt-in ceiling, with a dim expression worked out over `dims` first. The device's own per-block maximum, smaller on every GPU (help {topic: "plan_keys"} gives it by arch, from `ktime/model.py:smem_per_block_max`), is checked when the run knows the target GPU's arch (`smem_over_arch_limit`, [RUN_CAPS.md](RUN_CAPS.md)); else the GPU refuses in words below the ceiling. |
| `cooperative` | `true` = a **cooperative grid launch** (what `grid.sync()` needs). It needs a kernelbox worker with protocol v6, and the grid must fit on the GPU at once — a grid that does not fails with the driver's own error (`COOPERATIVE_LAUNCH_TOO_LARGE`). Default `false`. |
| `gpu` | gpu_type |
| `allowed_arches` | A non-empty list of SM architecture names (such as `["sm_100a", "sm_103a"]`) that hard-locks the plan to matching GPUs. A run, timing, trace, profile, sweep, pair or export on any other GPU, or on a server with no matching selectable GPU, refuses immediately with `code = "gpu_arch_locked"` and no rebuild prompt, and Run preboot starts no GPU for it. A `ktime` check, a `plan_only` capture and a dry run that names no GPU are answered, since they use none. A capture of an earlier version, `plan: false`, a program's steps and KernelBox used directly do not read the key. |
| `atol`, `rtol` | verification tolerances (default 1e-5) |
| `tol` | per output buffer: `{"out": {"atol": 1e-2, "rtol": 1e-2}}`. Either field may be missing — the plan-level `atol`/`rtol` fills it. A name that is not an output buffer is refused in words. |
| `bench` | `True` or `{"benchtime": s, "warmup": n, "wall_time": bool, "l2_start": "full-clean", "launches": 1, "launch_window_us": 200}`. `benchtime` is the Perf target time in seconds, more than 0 and at most 1 (1000 ms); a larger value is refused with that limit, never clamped. `l2_start` is the L2 state each timed launch starts from: `full-clean` (default), `full-dirty`, `warm`, `none`; `l2_mode` (`memset_read`, `read`, `none`, `memset`) still works. Preparation runs outside timing events. `launches` (1..1024 or `"auto"`, which fits a sample to `launch_window_us`) chains that many launches between one event pair; every time is per launch, and `timing.launches_per_sample` says how many. `power` is KernelBox's `benchmark.power`: `true` samples board power during the timed launches (KernelBox's default when the key is left out), `false` does not, and `"raw"` also returns every reading; anything else is refused. `phased` asks for phased timing: `true` for the defaults of the server that runs it, or an object of integer milliseconds `{pre_ms, idle_ms, measure_ms, interval_ms, post_ms}` for a settle phase, the idle warm-up, the measured phase and its intervals, and a cool-down. In a Compare, a bench pair or a program compare, `true` or an empty table measures 1000 ms when the server's default is longer, and the reply's note says so. Its names, types and floors are `studio/kerneltools/python/kerneltools/phased.py:schema`'s, and a value out of shape or under a floor is refused in its words; a ceiling is the bound of the KernelBox server that runs it, which advertises `run_cubin_phased_timing` with its bounds, so the plan check leaves ceilings to that server and a serve whose capability cache holds its bounds refuses at once. A plan's `phased` table configures Power independently of its Perf settings (`plan_eval.py:split_bench`). Callers that take the plan's bench without a `phased_timing` choice use its Power phases, including when the table also holds Perf settings. The resolved plan keeps those phases in `bench_phased`; implicit measurements and Power select them independently of every Perf key. Explicit Perf (`phased_timing: "off"`) uses the Perf settings or their defaults in either case. A request that directly supplies `bench.phased` also selects phased timing. A phased run adds no default `benchtime` and implies `power = "raw"` unless explicitly set; a server without the capability refuses before staging. The keys a phased item cannot honour (`benchtime`, `launches`, `launch_window_us`, `wall_time`, `launch_times` and the L2 preparations other than `l2_start = "warm"`) never reach a phased run. `launch_times = true` records every launch's time: KernelBox returns the timed samples (`benchmark.samples`) and times each warm-up launch alone (`benchmark.warmup_samples`), the evaluated plan spells it `samples`, which the check also takes so an evaluated bench checks again as itself, the run reply's `timing.launch_times` carries both in µs (`launch_times.py`), and the Timing tab draws them against the launch number with a CSV download. Off, the default, the run asks for nothing more and costs what it did. The web UI's Timing tab shows every key as a control (Perf & power settings, `webui/benchform.js`) that writes this table through the plan op's `update`, and sends `phased_timing: "plan"` on Power and `"off"` on Perf. `timed` says whether a plain run (a run request that names no bench of its own, a compare included) is timed: `false` keeps the table's settings for Perf, Power, a request's `bench: true` (so a timed compare is `compare` with `bench: true`) and pair timing and leaves a plain run untimed, `true` or leaving it out times plain runs with the table, and it never reaches KernelBox; the Timing tab's settings write `timed = false` when they change a plan whose `bench = false`, and its "Time plain runs" box is the only control that changes it. A program's `bench` takes `timed` the same way (`program_ops.py:parse_program`). Any other key is refused by name. |
| `trace` | `{"warp": 0 \| -1 \| N}` |
| `readback` | max elements to return: an int caps every buffer; a table `{ name = N }` caps the named buffers only (0 = nothing; a name that is not a buffer is refused). Each value may be a dims expression (`"n // 2"`), evaluated at the plan's point. A request's own per-arg `read_back` still wins. |
| `saved` | how many leading values of each output the run's `.h5` keeps, when the plan needs more than the Saved outputs setting (256 by default, [SETTINGS.md](SETTINGS.md)): the same grammar as `readback` (an int for every output, or a table `{ name = N }`, each a dims expression if need be). The file keeps the larger of the two, with the output's `ref_` and `diff_` datasets cut alike; a count below the setting changes nothing. The plan's count may save more than Saved outputs allows, even past the most a person's server saves, but never more values than the run reads back (its read-back window, or the staged rest an open fetches), so never more than a run saved before the setting. It never changes what the run returns, judges or answers. A lesson that reads whole outputs or diffs two runs names it (`saved = { y = "rows * cols" }`); a plan that names none resolves exactly as before. |
| `ktime_compare` | Ktime-only comparison selection, e.g. `{ stamps = [4] }` compares element 4 against the base run while other returned elements remain readable. Lists must be nonempty, unique, and within the buffer. The effective readback must include the selection; when size or readback is unspecified in the plan, final bounds are checked after request resolution, before instrumentation or dispatch. Omission keeps normal full comparison. Excluded elements are explicitly unvalidated in `base_run.outputs_selected`; this is not an expected-reference comparison and does not change ordinary Run verification. CLI/SDK typed buffer args use the same `ktime_compare: [4]` field. The saved ktime result retains the requested readback for selected buffers in `base_run.outputs_selected`, with base/variant labels and excluded counts; non-finite values use the ordinary Run JSON string tokens. |
| `capture` | `"both"` (default) or `"outputs"`: with `"outputs"` the input buffers keep a 16-element glimpse and nothing is staged or fetched for them — the H5 pane's full-data upgrade covers outputs only. The right default for a plan whose inputs are recipes (they regenerate from the plan; a full fetch would just download random weight bytes). A request's own `capture` wins. |
| `save_h5` | default true |

`kernel` / `kernel_source` are ignored (the subject IS the kernel); the eval
reply says so in `notes`. `run(inputs, kernel)` is refused with the reason.

The key vocabulary is **closed** (`plan_eval.PLAN_KEYS`): a state dict with an
unknown key fails at stage `contract` with the key named — a typo never
becomes a silently-ignored setting. Three names (`compare`, `reference`,
`check`) carry an explicit hint in the check reply explaining that run comparison
targets are controlled per run from the UI chooser or request rather than the
plan file. `sass_trace` is not a plan key: the
verb's own request carries its `warps {first, count}` and `ring_bytes`
([SASS_TRACE.md](SASS_TRACE.md)), and a plan that names it is refused like any
unknown key. bf16 buffers ride the worker as int16;
their `expected` is judged **host-side** (`serve/run.host_expected_verdict`:
widen to f32, `|got − want| ≤ atol + rtol·|want|`, worst-8 list, nan/inf
counts) and `expected_verdict.source` says `host` / `worker` /
`worker+host`. A bf16 expected forces full readback of that buffer; the
per-buffer readback cap follows the byte budget (`abi.py:readback_total_bytes`, 64 MiB by
default, 8 MiB behind Modal's web front), and a buffer over it is refused in words before the dispatch.
Worker comparisons of `u16`, `u32` and `u64` expectations require
`run_cubin_compare_elem` so the worker interprets signed storage as unsigned.
A mismatch in any returned part of an expected buffer fails the check even
if the worker reports a whole-buffer match.

Every OUTPUT buffer's resolved row carries `tol: {atol, rtol}` — the
effective pair after the fallback — and `expected.atol` / `expected.rtol`
repeat it. A row carries `shape: [..]` when the buffer is 2-D/3-D. Both ride
the plan layer to the run: the compare verdict uses the tolerance, and the
run record states it by name under `tol`.

**`fill_digest`**: the evaluator hashes each recipe fill's storage bytes, the
bytes the worker's `kerneltools.seed_patterns.pattern_bytes` regenerates, and
writes the digest on the row as `"<alg>:<hex>"` (`rsi_core.digest`: `blake3`
where available, else `sha256`). A run ships the recipe with that digest and
expands nothing on the serve: the worker regenerates the fill and checks it.
A digest in an algorithm the worker does not list
(`capabilities.run_cubin_seed_digests`) is checked on the serve in bounded
memory first (`mcp_seeds._worker_digest`). A recipe row without a digest is
expanded on the serve only up to `KSCOPE_DISPATCH_EXPAND_MAX_BYTES` (256 MiB),
and a request that resizes the buffer drops the digest.

`run(inputs)`: `inputs` is the list of INPUT-role buffers in signature order
(the KernelBox contract) that ALSO answers by name (`inputs["x"]`). Scalars
and output-role buffers are not in it, so a read-modify-write buffer (saxpy's
`float* y`) is absent even when `args` seeds it: `run()` reads its initial
value from the plan's own variables (keep the array in a module global, or
build it in `init_once()` and reuse it). Inputs bound to H5 (`{"h5": path, "dataset": name}`)
are loaded for `run()` (confined to the serve's H5 read roots, capped at the
run's max elements; a basename-only path resolves next to the plan file).
`run()` may return `{"expected": {...}}` (the KernelBox state shape) or the
`{name: array}` dict directly. An `expected` shorter than the output buffer
is refused — pad it to the buffer's element count.

A plan file that exists but has no usable evaluation is NEVER silently
replaced: a GPU verb on that subject evaluates it first, or refuses before
anything is built or run (§2 "Stale evaluations").

### 1.4 The header module

Many plans repeat the same setup — find a suite, load it, build the
state dict. A **header module** holds that code once. A python plan
declares it at top level and imports it:

```python
HEADER = "suite_common"
import suite_common


def init_once():
    return suite_common.plan_state(FUNCTION, SEED, FILLS, PACKS, PACK_BINDS)
```

* `HEADER` is **one** name per plan, matching `[a-z][a-z0-9_]{0,63}`. The
  name is the file name AND the module name, so no dot and no separator
  can reach the store. A second `HEADER`, a non-string, or a bad name is
  refused at stage `contract` (`plan_eval.header_name` — it reads the
  text with `ast`, so a plan READ never runs anything).
* **Resolution order**, when the plan is evaluated:
  1. `<workdir>/<artifact>/plans/<name>.py` — the plan's own copy (what
     the clone action writes; it is the plan DIRECTORY, so the artifact's
     other plans see it too. A project plan looks in its own
     `<data_dir>/projects/<pid>.plans`);
  2. `<workdir>/plan_headers/<name>.py` — the shared store.
  A local copy **shadows** the shared file. Nothing found = stage
  `contract`, with both paths named.
* The header runs in the **same** rlimit'd subprocess as the plan, just
  before the plan body, and is registered as the module `<name>`
  (`plan_eval.load_header`). Same sandbox, same 30 s wall, same minimal
  env — no new execution surface. A header that raises is stage
  `import`, with the file named.
* A toml plan has no header: it is data and imports nothing.

A symlink at a searched path, a name a loaded module already holds, a plan
whose own file name is the header and a local header named like a plan in the
directory are all refused by name. A plan read (`POST /api/plan`) adds
`header: {name, path_kind, path, used_by, exists}`.

Two ops own the file (`serve/plan_header.py`): `POST /api/plan_header` reads
or saves it (`scope` is `shared` or `local`), and `POST /api/plan_header_clone`
copies the shared file into the plan's own directory. A save writes python
that a later run executes, so it is refused for any caller who may not run
local python. In the pane, a plan with a header gets a footer chip that opens
it, and while the header editor holds unsaved text every verb refuses.

### 1.8 Outputs without a reference (`digests`, `same_as`)

A plan without `[expected]` makes a run say only `outcome.state: "ran"`,
which is no claim about correctness. Three ways to judge the outputs, cheapest
first (serve/run_digests.py):

* **`same_as`**: every run reply leads with `digests`, each buffer's
  whole-buffer sha256 (16 hex; the worker hashes the buffer before any
  readback cap; inputs too, since a `[buffers]` row a TMA store writes is
  an input by role; null for a pack-group member or a capture that was off, and for a buffer
  that came back only in part from a run that kept only the selected elements: `readback_storage`
  "selected", or the default "auto" once a run's buffers total 1 MiB on a KernelBox that slices
  returns on the GPU, so a baseline wants "full"; a `same_as` run
  takes "full" itself, and a baseline whose digests are all null is refused before the GPU), and its rindex row keeps the full digests and an
  `inputs_key`. `run {name, function, same_as: <run_id>}` compares this
  run's digests with that stored run's: `same_as.state` is `identical`,
  `differ` (names the buffers), `incomplete` (a buffer with no digest) or
  `not_comparable` (other inputs, or other output names; never a match).
  With no `[expected]`, `outcome` reads it as the expected verdict. Inputs
  compare by what decides their bytes, not by launch geometry, and only bit
  equality counts. `same_as_outputs: [...]` compares only the named outputs.
* **`compare`**: `ref_set {name, version: "current"}` pins the trusted
  version, then `run {compare: true, ref: "ref"}` runs both cubins in one
  dispatch on the same inputs (`ref_compare` times the same two as one
  `bench_pair`, [SAME_BOARD_COMPARE.md](SAME_BOARD_COMPARE.md) section 14) and reports per-buffer
  diffs against `atol`/`rtol`, or the acceptance predicate (`ref_config`).
  Twice the GPU time, and element-level. The reference side is bound by name
  from its own frozen signature (`serve/ref_signature.py`), and the reply's
  `ref_binding` says how. A buffer the reference lacks is not compared, and
  under a pinned predicate it refuses (`ref_cannot_supply`). A signature the
  binding cannot reconcile refuses with `ref_signature_differs` or
  `ref_signature_unknown`. Add new parameters at the end, or pin a reference
  built from the same signature.
* **The plan's `ref`**: `ref = "v_…"` names a saved build to check
  against, any kernel's (an fp64 version, a plain loop), and `ref_launch = {
  grid, block, shmem }` that build's own launch when it needs another (dims
  expressions work, `num_sms` does not). They are the defaults of a
  `run {compare: true}`'s `ref` and `ref_launch` (`plan_launch.py:_plan_ref`);
  a request's own `ref` wins.
* **`[expected]`** (§1.0): a reference array in an h5 or a literal, judged
  within `atol`/`rtol` on every run. A run's own `.h5` (`h5_path` on the
  reply, datasets `out_<param>`, bounded by the readback, newest runs kept)
  is where a trusted run's values can be taken from.

**The determinism check (`repeat`).** None of the above says whether the
kernel gives the same bits every time. `run {name, function, repeat: N}`
(`true` is 2; at most 1000) asks KernelBox to run the run under test N times in
one dispatch from the same start state, and compares each later run's judged
outputs with the first in 32-bit words. The reply's `repeat` is `{runs,
stable, judged, unstable, first_unstable_run, ...}`, and a later run that
differs makes `outcome.state` `fail` ("not deterministic: ..."). `repeat` with
`sanitize` and on an early run's collection is refused. Code:
`mcp_exec._ask_repeat`, `serve/run/execute.py:repeat_ask`.

### 1.9 Program plans (a launch sequence across a project's targets)

A project target is one translation unit, so a host `main.cu` that launches
`blur -> scale -> histogram` on the same buffers is not a kernel any target
builds. A **program plan** is that launch list, as data (host code stays out
of scope). Code: `serve/program_ops.py`.

```toml
gpu_type = "H100"            # optional; bench / timeout too
[buffers]                    # shared by every step: one fill each
img  = { fill = "rand", n = 16777216, seed = 11 }
out  = { fill = "zero", n = 16777216 }
bins = { fill = "zero", n = 256 }
[[steps]]                    # in launch order
kernel = "blur::blur3x3"     # target::function
grid = [256, 256]
block = [16, 16]
args = { in = { buf = "img" }, out = { buf = "out" } }   # by parameter name
[[steps]]
kernel = "scale::scale_bias"
grid = 65536
block = 256
args = { x = { buf = "out" }, s = 0.5, b = 0.25, n = 16777216 }
[expected]                   # optional: the END state, byte for byte
bins = { sha256 = "<64 hex>" }
[versions]                   # optional: the compare baseline per target
histo = "v_..."
```

* `plan {project, program, source}` saves it
  (`<data_dir>/projects/<pid>.programs/<name>.toml`) and writes each step as
  an ordinary TOML plan that the usual evaluator resolves.
* `project_run {id, program}` builds what is stale and merges the steps into
  one run_cubin item: one output per buffer, seeded by the first step that
  touches it and never cleared between steps. Every scalar must be bound.
* Only the end state is judged: `[expected]` by sha256, or `compare: true`,
  which runs each target's `[versions]` entry (else its pinned reference)
  against the current builds and, with `bench: true`, times both chains in
  ABBA rounds. `bench: true` times the whole chain (`timing.chain`), never
  one step.
* `project_run {id, program, dry_run: "submit"}` returns the items for
  KernelBox's `submit_cubin_batch`.
* Refused by name: steps with packs, tensor maps, imported parameter bytes,
  warm steps or a sanitizer (`program_unsupported`), a buffer two steps size
  differently (`program_buffer_size`), and more than 16 buffers.

### 1.10 Read-only buffers (`role: "input"`)

CUDA Explorer seeds every buffer as a KernelBox OUTPUT (seed patterns, fill
sha256s), so an older KernelBox's `benchmark.l2_note` counted inputs a
kernel only reads ("the output buffers (512 MiB)" for a GEMV that writes
32 KB). Now each `run_cubin` item CUDA Explorer builds for
`run` (single, compare), `dry_run: "submit"` and a program run sends
`outputs[i].role = "input"` for a buffer parameter the **built** kernel
declares as a pointer to const (`float const*`, `const float*`;
`abi.read_only_params`, the program route's `const_pointee` reading too).
Code: `serve/run/entry.py` `_built_read_only_params` and `_wire_args`,
`mcp_exec.build_run_item`. Nothing else changes: the seeds, the sha256s,
the run record's spec and `inputs_key` are the same.

Fail closed: the role is left out, so the buffer counts as written, unless
the signature is the built cubin's own (a C++ kernel's demangled symbol, or
for an extern "C" kernel a source whose parse is proven to match the build).
If KernelBox sees a role-input buffer change, the reply's `role_warning`
names the parameter.

### 1.11 Probe buffers (`probes`)

A buffer the kernel writes with values that change every launch (a
`%globaltimer` stamp log, a per-launch counter log) cannot pass KernelBox's
bench check: the check launch after the timed launches compares every output
with the first launch, a stamp log differs or sits at its start state where
the first launch stamped, and the run loses `median_us` (KTIME_FEEDBACK
2.12). Name such buffers in a top-level list:

```toml
outputs = ["out", "stamps"]    # optional, as before
probes = ["stamps"]
```

Each run item sends such a buffer as KernelBox `outputs[i].role = "probe"`
(capability `run_cubin_probe_outputs`). The buffer is read back like any
output, but KernelBox's check launch leaves it out
(`benchmark.verify.ignored_probes`), and it is never verified: `[expected]`
on it is refused, and `compare`, `same_as` and the outcome skip it. The reply
carries `probes: {buffers, bench_check, verified: false, note}`. A name that is
not a buffer parameter, a probe on an input (`probe_on_input`), a probe with
`[expected]` or in a pack group (`probe_conflict`), and a compare with probes
under a pinned predicate (`probe_under_pin`) are refused. Only `run` (single
and compare) applies probes.

### 1.11b Span timing (`bench.span`)

A bench time is a CUDA-event time: it holds the launch's own overhead (1.3 to
2.3 us on a B200) and the event tick (about 2 us). A kernel that runs a few
microseconds cannot be compared on it. A span is the kernel's own time: from
the earliest CTA's entry to the last CTA's exit, read from `%globaltimer`
stamps the kernel writes itself. Name the buffer that holds them:

```toml
grid = 128
bench = { span = "stamps" }
[args]
stamps = { fill = "zero", n = 512 }   # unsigned long long*: 4 words for each of the 128 CTAs
```

Each CTA writes one record of four 64-bit words at index `4 * cta`, where
`cta` is the linear block index:

```cuda
__device__ __forceinline__ unsigned long long now_ns() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__global__ void k(..., unsigned long long* stamps) {
  const unsigned long long entry = now_ns();
  ...                                   // the kernel's work
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    unsigned long long* r = stamps + 4ull * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z));
    r[0] = entry; r[1] = now_ns(); r[2] = smid;   // r[3] is unused: a record is one 32-byte sector
  }
}
```

The run sends KernelBox `benchmark.span = {output}` (capability
`run_cubin_bench_span`). The worker zeroes the records before every timed
sample, reads them after it, outside the timing, and reports `bench.span`
beside the event times: `median_us`, `cv`, `entry_spread_us` and `tick_ns`.
The buffer becomes a probe (§1.11). A sample with a missing or inconsistent
record withholds the span with its reason (`bench.span.withheld`), and the
event times stand. A span does not combine with `gpu_count`, more than one
launch per sample, or phased timing, and the plan check refuses a buffer that
is not a 64-bit integer output large enough for every CTA (`span_param`).
`bench_pair` judges the pair on spans too (`timing.span`).

### 1.11c A pre-phase (`bench.pre`)

A kernel in a persistent megakernel starts from what the component before it
left: its own code and data warm in some caches, cold in others. A pre-phase
times it from such a state. `bench.pre` names another function of the same
build, which runs before every timed launch:

```toml
bench = { pre = "warm_entry" }
# or, on another launch shape:
bench = { pre = { function = "warm_entry", grid = 148, block = 128, smem = 0 } }
```

The function must take the kernel's first parameters, by name and kind (the
same parameters, or a leading part of them), because it runs on the kernel's
arguments; a mismatch is refused as `pre_params`. Its grid, block and dynamic
shared memory default to the kernel's, so with a grid of one CTA per SM each
SM usually runs the pre-phase and then the kernel, though the hardware does
not promise the same CTA the same SM.

The run sends KernelBox `benchmark.pre_steps` (capability
`run_cubin_bench_pre_steps`): the function runs after each timed sample's L2
preparation and before its start event, and before every warmup and check
launch, untimed. A pre-phase should leave every checked buffer as it found
it, because the check launch judges the outputs with its writes included. It
needs one launch per sample. Only `run` and `bench_pair` resolve it; program
plans and a compare against a saved `ref` refuse it (`pre_params`).

### 1.11d Code cold at a level (`code_cold.cuh`)

A component of a persistent megakernel starts with its code wherever the code
before it left it: in L2 near its SMs, in L2 only as the other die left it, or
in no cache. A pre-phase (§1.11c) cannot set that up. A GPU shared by time
slices runs other work between two launches, so the state a separate launch
leaves in L2 does not last, and every launch loads the first 64 KB of its
kernel's code into each GPC's instruction cache. So the kernel sets the state
up itself, inside the timed launch, by calling CUDA Explorer's prologue first,
and the run times what follows with a span (§1.11b).

The prologue is `src/lineinfo_split/code_cold.cuh`, and `help {topic:
"code_cold"}` prints it with the words below. Paste it above the kernel
unchanged, because its `__sass__` block (one `LEPC` row, which reads the
code's address) must be in the file KernelScope builds, so the kernel follows
the inline SASS rules (`extern "C"`, no `CALL`).

```cuda
// ... code_cold.cuh, pasted ...
extern "C" __global__ void k(unsigned long long* cold, unsigned long long cold_words,
                             const unsigned char* flush, unsigned long long flush_bytes,
                             unsigned long long code_bytes, int level,
                             unsigned long long* stamps /* , the kernel's own */) {
  ks_code_cold(cold, cold_words, flush, flush_bytes, code_bytes, level);
  __syncwarp();                                // the grid syncs can leave warp 0 diverged
  const unsigned long long entry = now_ns();   // the span starts after the prologue
  // ... the code being timed, then the span record ...
}
```

```toml
grid = "num_sms"
cooperative = true                          # the prologue's grid syncs trap in a plain launch
bench = { span = "stamps" }                 # the event times include the prologue, the span does not
probes = ["cold"]                           # the record changes every launch; the reply reads it
readback = { flush = 0 }
[args]
cold = { fill = "zero", n = 512 }           # 16 words, and 2 for each CTA
cold_words = 512
flush = { fill = "zero", n = 536870912 }    # two L2 sizes or more
flush_bytes = 536870912
code_bytes = 51264                          # yours: the LEPC row to the function's end
level = 1                                   # 0 off, 1 near_l2, 2 far_l2, 3 dram
```

`code_bytes` is the code the prologue prepares, from its `LEPC` row on: the
function's last row's offset plus 16, minus the `LEPC` row's offset, both read
from the build's SASS. Less leaves the rest of the kernel as it was, and less
than 14 KB is flagged `probe_outside`, since the probe itself ends 12 to 13 KB
after the `LEPC` row; more reads past the function, and past the end of the
module's code it faults.

At every level but `off`, the prologue evicts the instruction caches by
running other code, flushes L2 by reading `flush`, warms `code_bytes` of the
kernel's code at the level asked (`near_l2` loads it, `far_l2`
bulk-prefetches it, `dram` warms nothing), and then probes: thread 0 of every
CTA times 8 KB of the prepared code. A grid sync follows each step. The rates
it compares against were measured on a B200 and an RTX PRO 6000.

The run's reply carries `code_cold` when a buffer named in `probes` holds a
record (first word `KS_CC_MAGIC`): `level`, `reached` (the level most CTAs'
probes found the code at), `states`, `by_domain`, `cycles_per_kb`,
`as_asked`, `preempted`, `phases_us`, `flags` and `rates`. On a GPU without
a rate table, `reached` is null. Every launch pays the flush (512 MiB took
about 445 us on an RTX PRO 6000) and the evictor. Only `run` and its compare
decode the record.

### 1.12 Buffers a compare does not judge (work space)

A kernel often writes buffers that are not results: scratch, activations,
a split-order log. Three ways to keep them out of a compare's verdict:

```toml
outputs = ["logits", "kv"]          # 1. every other buffer is an input
tol = { act = { atol = 1e30 } }     # 2. an atol that accepts any value
readback = { scratch = 0 }          # 3. read none of it back
```

1. **`outputs`**: the named buffers are the outputs, the rest inputs, on
   both sides of the compare. An input is listed as `role: "input"` and
   skipped. A name resolves through the signature the plan was evaluated
   against (a renamed parameter keeps its role); the run refuses a name
   that is no longer a buffer of the kernel.
2. **An all-accepting tolerance**: an `atol` of `1e30` or more
   (`acceptance.ALL_ACCEPTING_ATOL`) accepts every finite value, so the
   buffer is **not judged**: its compare row carries `not_judged: "<why>"`
   and the verdict lists it as `{role: "not_judged", why, skipped: true,
   verified: false}`. NaN/Inf in it are not judged either (the reason
   counts the ones in the read-back window). The whole-buffer digest rule
   does not apply to it: a window whose digests differ is no reason to fail.
3. **The plan's `readback = 0`** on an output: not judged the same way, and
   no `compare_capture_off` refusal. A `read_back: 0` from the REQUEST is
   not the plan's say-so and still refuses, unless the plan's tolerance
   already leaves the buffer unjudged (2.).

A buffer with an `[expected]` reference is never unjudged: the plan judges
it there, with the same tolerance.

A not-judged buffer never fails the verdict and never counts toward a pass:
a compare whose every output is not judged fails closed ("no output-role
buffers were compared"). The outcome's `n` and `differ` leave it out, and
its `note` says `not judged: <names>` when nothing else needs the note.

**A pin judges every buffer the kernel writes.** Under a pinned predicate
(`ref_config` acceptance) none of the three ways applies: a plan cannot take
a written buffer out of a pin. A buffer the plan's `outputs` call an input
but the kernel writes (`sig_role: "output"` on its compare row) is judged by
the pin. The verdict lists it as `{role: "output", plan_role: "input"}` and
adds a note that names it. A plan `readback = 0` on such a buffer refuses
before any dispatch (`compare_capture_off`, naming the pin). `run {dry_run: "submit"}`'s
`compare_outputs` and CompileIQ still check every buffer the kernel writes.
Tier-2 numscope leaves a not-judged buffer out. Every other buffer keeps its
fail-closed rules exactly.

### 1.13 Defines (`[defines]`)

A TOML plan may set preprocessor defines, `[defines] VEC = 4`, which reach nvcc as `-DVEC=4`
through the same check as a request's `defines` (`clang_setup.validate_defines`). A build reads them
from every main TOML plan of the artifact before it compiles, under the request's whole set, else
the launch and build record's, name by name. nvcc compiles the file once, so two plans that give one
name two values refuse the build (`plan_defines_conflict`), and a run under a plan whose defines the
build in force did not compile refuses (`plan_defines_mismatch`). A python plan cannot set defines.
The design, with the in-file plan and the defines inline SASS reads, is
[PLAN_DEFINES.md](PLAN_DEFINES.md).

## 2. The API

All ops take a subject: `{name, function}` or `{project, target, function}`,
plus `plan_name` for one of the function's named plans (absent or `"main"`:
`<function>.toml`; the header ops take none). The read reports `plan_name`
and `plans` (every plan of the function: `{name, format, path, evaluated,
hash8}`, `main` first). `copy_from: "<function>@<name>"` copies a named plan.
`plan_eval {..., shape}` evaluates one `[shapes.<name>]` point into its cache
(the plan itself first when it is stale) and replies with that point's
`resolved`; an unknown shape refuses `shape_not_found`.
The request vocabulary is closed (each plan op's key set, `plan_ops.PLAN_*_KEYS`); unknown keys → 400. An
artifact function that is not an entry of the built cubin resolves to the
cubin's ONLY entry with a `symbol_note` (static viewer artifact vs `_live`
twin); more than one entry → refused with the list. Every run record and
`.h5` carries `plan: {hash, dir, name, hash8, shape}` so history can name the
plan, and the point, that ran.

`format` (`toml` | `python`) names a plan format; absent = the file that
exists, else `toml`. Hermetic = runs no user code: every toml path is, a
python save/eval/write is not (the predicates read the body's `format`/`to`;
an unsaid format on a write counts as not hermetic). A read gets the
serve's hermetic hard timeout (60 s). A body that evaluates (a save,
`plan_eval`, a `write`) gets the bulk tier (300 s) in either format: a toml
evaluation runs no user code, but it digests every fill, and three 128 MiB
`e4m3_randn` fills took 180 s on a loaded box (`serve._PLAN_EVALUATES`).

| op | what | hermetic |
|---|---|---|
| `POST /api/plan {…, format?}` | read: `{ok, source, format, formats, default_format, generated, exists, path, resolved, resolved_stale, stale_why?, on_run?, at_risk?, summary, h5, previous?, notes?}`. When there is no file, `source` is the generated default in `format` (else toml) and `generated: true`. `previous` names the other format's `.prev` file when one exists. `resolved_stale` is true when the last evaluation exists but is stale; `stale_why` lists why (or says there is no valid evaluation), and `on_run` is what a GPU verb would do with the plan: `{action: "use"}`, `{action: "evaluate", why}`, or `{action: "refuse", code, cause, why, error, fixes, grant_required?}` (`grant_required` names what a `plan_trust` grant covers, for a python plan under ask whose exact text is not granted yet); absent when there is neither a plan file nor a resolved plan, and `refuse` (`no_plan_file`) for a resolved plan whose plan file is gone. `at_risk` is `{fills, why, fixes}` for an evaluation that may predate the fill rules, each fill with the `rule` its recorded digest was checked to be; it is information and changes no `on_run` ("Stale evaluations" below). Answered without running anything. | yes |
| `POST /api/plan {…, source, format?, allow_broken?}` | save in `format` (else the existing file's, else toml), then evaluate. Reply adds `saved`, `eval`, `broken`, `retired` (the other format's file moved to `.prev`). A plan that does not evaluate is refused (400, `code: plan_broken`, `saved: false`, `broken: true`, the evaluation under `eval`) and every plan file goes back as it was (the plan, the other format's file, the resolved plan, inputs.h5), so the previous plan stays the one the verbs run. `allow_broken: true` saves it anyway as `broken`; the Plan tab's editor sends it, since it saves the draft as you type and holds the verbs while the plan is broken. A save the evaluation could not judge lands either way: no kernel signature yet (`stage: subject`), no evaluator to run it (`spawn`), or a python plan awaiting its grant. A python plan this caller may never run (an agent, a non-loopback request, trust `never`) is refused (403, `saved: false`) and the old plan stays. | toml: yes · python: no |
| `POST /api/plan {…, copy_from, source?}` | save another function's SAVED plan as this one's, then evaluate (as a save). `copy_from` is `"<function>"` (same artifact or project target) or `"<artifact>:<function>"` (a lone `::` is a C++ scope). Without `source` the file is copied as written; with a toml `source` its keys go over the copy (a top-level key replaces, a table such as `[args]` merges key by key) and the merged plan is re-rendered. Reply adds `copied_from {name, function, format, merged?}`. Refused in words: no saved plan (`code: no_plan`), the same plan, a format change (`plan_convert` converts), a python plan with `source` or across plan directories, a toml plan that names a file in its own plan directory when copied to another. | as the save |
| `POST /api/plan_eval {…, source?, format?}` | evaluate the file (a `source` is saved first, and stays saved even when it does not evaluate: this op exists to show the evaluation; `/api/plan` refuses such a save). **toml: in-process** (parse + resolve, same writer). **python: a subprocess** (30 s cap, own process group killed on timeout, minimal env, `RLIMIT_AS` 8 GiB / `RLIMIT_FSIZE` 4 GiB / no core — `KSCOPE_PLAN_EVAL_MEM_BYTES`, `KSCOPE_PLAN_EVAL_FILE_BYTES`; stdout/stderr capped; no kernelbox import; numpy always, torch optional). `ok` = the plan evaluated; else `stage` (`parse`, `import`, `init`, `run`, `contract`, `write`, `timeout`, `subject`), `error`, `tb`, `stderr`. Writes the resolved plan + inputs.h5; a failure drops the stale resolved file. A toml evaluation's `eval.memory {rss_mib, peak_mib, peak_rise_mib, fills_mib}` says what it cost the serve process (now, its peak, how far this evaluation raised it) and the MiB of recipe fills it hashed; it reads no stored version. An op whose worker dies by SIGKILL (`exitcode=-9`) says that this is most often the memory limit, with its own cgroup's `memory.max`, `peak` and `oom_kill` (resolved from /proc/self/cgroup; nothing when it cannot be resolved, never the root's). A body that says `format: "toml"` on a python file is refused in words (the hermetic claim must hold). | `format: "toml"` only |
| `POST /api/plan_generate {…, format?, write?}` | the default plan text in `format`; `write: true` saves + evaluates it (retiring the other format's file), and the reply adds `saved`, `eval`, `broken`, `retired?` and the new text's read state: `resolved`, `summary`, `h5`, `path`, `exists`, `previous?`, `import?`, `on_run?`, `resolved_stale`, `stale_why?`, `resolved_error?` and `at_risk?` (`plan_ops.py:_WRITTEN_KEYS`) | when not writing, or toml |
| `POST /api/plan_convert {…, to, write?}` | the plan in the other format: **toml → python** = the parsed state as the dict `init_once()` returns (comments are not carried); **python → toml** = from the plan's last good evaluation: recipes and user h5 bindings pass through, buffers the evaluator materialized (arrays, `ones`/`rand`, computed `expected`) are **frozen** into `<stem>.<sha256>.data.h5`, named by the exact evaluated H5 bytes (materialized even without `write`, without changing an earlier conversion’s data; a toml → python → toml round trip retains its earlier H5 bindings and freezes newly computed arrays separately) and referenced; an `outputs` role override is carried. A resolved.json that a toml plan produced does not count as the python plan's evaluation. A python plan with no valid evaluation, a toml that does not parse, no file, or the same format → refused in words. `write: true` saves + evaluates + retires the old file, and the reply adds what a `plan_generate` write adds (`saved`, `eval`, `broken`, `retired?`, and `resolved` … `at_risk?`, `on_run?` among them). Reply: `{source, format, from, notes, …}`. | when not writing, or `to: "toml"` |

`summary` = `{grid, block, shmem, cooperative, buffers, expected:[names], gpu_type, bench, warp, format, notes}`.

The header module has two ops of its own — `POST /api/plan_header` and
`POST /api/plan_header_clone` (§1.4).

### 2.1 A plan file on the command line (no serve)

`lineinfo-split ktime | sass-trace | trace | explain ... --plan-file k.toml`
and `kernelbox.ktime(..., plan="k.toml")` / `kernelbox.sass_trace(...,
plan=)` take a TOML plan in place of the `run_cubin@1` args_spec, with no
serve. `src/lineinfo_split/plan_file.py` resolves it through the functions
the serve's run ops use too (`src/lineinfo_split/launch/`), in the serve's
order: the signature (`launch.entry.resolve_entry_args` over the built cubin
and the source; for trace/explain, the source parse the trace binds by),
`plan_eval.evaluate` → `resolve_state`, `launch.wire.wire_from_resolved`,
then for ktime/sass-trace the args_spec (`resolve_args`, `resolve_inputs`,
the two-tier cap, `ktime_compare`, `tol`, `pack`, `place`, the allocation
cap) and for trace/explain the `finalize_trace_inputs` hook /api/trace
hands `run_trace_mcp` (`serve/run/trace.py` `plan_trace_kwargs`). The plan
reader imports nothing from the serve. A flag given
on the command line (`--grid`, `--block`, `--shmem`, `--gpu-type`,
`--timeout`) is the request layer and outranks the plan; the plan's `gpu`
also picks the GPU the arch resolves from.

- TOML only: a python plan runs user code, which only a serve evaluates,
  behind its trust gate.
- The CLI has no launch & build record, so the layers are flags > plan >
  default, where the serve's are request > plan > record > default: a plan
  launch must name grid and block (plan or flags; refused otherwise), and an
  omitted smem is 0 where a serve may inherit stored bytes. The evaluation's
  signature defaults come from the 1 x 32 dry run, as the serve's do for a
  kernel with no record; the args_spec is then derived under the final
  launch.
- `--kernel` may be a C++ kernel's source name: the serve's entry resolver
  maps it to the cubin symbol the capture works on (the files keep the
  given name).
- A bare `.cubin` target needs `--source k.cu`: the plan binds parameters by
  name, and the names come from the source.
- An h5 binding resolves relative to the plan file's directory, confined as
  on the serve (that directory, the evaluation's private work dir, and
  `KSCOPE_H5_ROOTS`).
- `fill = "sm_side"` is refused: the serve measures it per GPU, and the CLI
  has no such step.
- `explain --against ref.cu` hands both traces the same plan (by parameter
  index), so the two captures run on one input.

- `--shape NAME` picks a named shape of a plan with `[shapes]`
  ([PLAN_TASKS.md](PLAN_TASKS.md)); without it the plan's `default_shape`.

`lineinfo-split plan-args k.toml --source k.cu [--shape NAME | --all-shapes]`
prints the plan as run_cubin@1 launches, one per shape (versioned JSON,
`lineinfo-split/plan-args@1`): the form `kbox run`, `kbox sass ab
--remote`, `kbox compileiq`, `kbox profile` and `kbox climb` read for their
own `--plan-file` ([PLAN_TASKS.md](PLAN_TASKS.md) §2).

Over MCP, with no shell: `run {name, function, patch_id?, dry_run: "submit"}`
(`/api/sassrun` over HTTP; `serve/launch_request_ops.py`) answers a BUILT kernel's
launch as the `run_cubin` item a `run` of the same request would dispatch:
the run verb's own resolver (request > plan > stored launch > default, args,
fills, pack groups, tensor maps, every gate), a missing or stale plan
evaluation evaluated first as a run does (a pending one refuses, never a
silent fall-back), and the run's timeout, bench (request or plan), expected
outputs and readback on the item. The reply's `submit` is `{items: [item],
gpu_type}`, the arguments `submit_cubin_batch` takes verbatim (`items[0]`
alone is a `run_cubin` call). The cubin is the original build, or with
`patch_id` that patch's verified bytes, inline as base64, with the plan's
`cluster` dims injected when it names one (`cluster_injected`); an item over
KernelBox's per-item cap refuses (`item_too_large`: `run` stages the cubin).
KernelBox's `ok` says the launch ran: the plan's expected outputs ride the
item (`expected_outputs`) and their verdicts say it is right. A large fill
may ride as a staged seed on the serve's KernelBox server (`boundary` names
it): submit there. Ask with `max_bytes: 0` (the cubin's base64 is often over the
default cap). The exported item is the one a real run sends, and it passes KernelBox's own
pre-dispatch gate.

`lineinfo-split plan-new k.cu --kernel K [-o k.toml] [--comments]` writes the
default `plan_generate` would give for a kernel with no launch record, with
no serve: it compiles the source for the signature and renders
`plan_render.default_plan_facts` from signature, launch and derived input facts
(default launch 1 x 32), and it states the launch it assumed in the file (`# launch
assumed: ...`) and on the terminal.

### The plan layer in the resolver

`run.resolve_launch` layers **request > plan > launch_spec > default** for
run / profile / trace / ktime / sass_trace. `launch_from` says `"plan"`. A request's
`args` merge over the plan's (or, with no plan args, the record's) PER PARAMETER: a
parameter it names takes its fields over the layer's entry, the rest keep the layer's, and `launch_from.args`
says `"request+plan"` (or `"request+launch_spec"`); only the request's own entries are
remembered (`run.merge_args_layers`), so a one-scalar override keeps the plan's buffer counts. A request's `input` merges the same way (`run.merge_input_layers`):
a top-level key it names (`seed`, `salt`, `pattern`, `value`, `fast`, `wrap`) takes its value
and the rest keep the layer's, except that a request naming `pattern` brings its whole global
fill (the layer's seed or value never rides onto another pattern); `per_buffer` merges PER BUFFER, a buffer it names taking its
entry whole and the rest keeping the layer's (a buffer by index or by name is one buffer;
an ambiguous name refuses, and so does one layer naming a buffer twice, `{"x": ..., "0": ...}`,
by name, on every verb and in a plan file; one spelling in each of two layers is a merge). Over the plan or, with no plan input, the record;
`launch_from.input` says `"request+plan"` (or `"request+launch_spec"`, and `stored_launch`
then lists `input`, as it lists `args` for a merge over the record), and only the
request's own keys are remembered, each buffer and parameter under its index. A trace still never
inherits the record's input, so there the request merges over the plan alone, and a
trace's launch preview shows those fills (`run.trace_input_rule`). `project_run` and `project_trace` merge `input` over
the project's defaults, the entry's override and the plan the same way, and `launch_from`
names every layer a merged `args` or `input` took (`"request+plan"`, `"plan+project"`, ...);
`project_trace` says it too. A request with
`plan: false` skips the layer; `plan: "<name>"` names the function's named
plan `<function>@<name>.toml` (`"main"` is the default one);
`plan: {project, target[, name]}` names a project
subject's plan; absent = the artifact plan (when a plan file or a resolved plan
exists; an artifact a project built, with no plan of its own, reads its
target's, by name too). A named plan that is not there refuses `plan_not_found`;
a project that does not exist refuses `unknown_project` (a deleted project's
kept `<pid>.plans` still resolve), and naming one creates no directory (only a
save makes `projects/<pid>.plans`).
A plan binds by position, so every launching verb checks the parameters its
evaluation was made against (the wire's `signature`: name, kind, element type)
against the kernel it launches (`run.plan_signature_check`): another count, or
another kind or element type at any position, refuses `plan_signature_mismatch`
(a project plan written for another kernel, or the artifact's own plan after a
rebuild changed the signature); names alone differing run, and the reply's
`plan_args_renamed` lists `{param, plan, kernel}` (a name the plan gave another
position is a parameter that moved, and refuses; a tensor map then binds by
position too). A stale project plan is
evaluated against its own target's signature, then checked against the
artifact's ([PLAN_SWEEPS.md](PLAN_SWEEPS.md) §0).
`shape: "<name>"` runs that `[shapes.<name>]` point of the plan
(`plan_lookup.plan_for_launch` → its cache, evaluated in place when missing or
stale; a hermetic caller answers `plan_pending`); an unknown shape, a plan
without shapes, no plan or `plan: false` refuse `shape_not_found` with the
plan's `shapes`. Every reply that layered a plan says `launch_plan: {name,
hash8, shape}` (plus `project`, `target` for a project subject's plan). `POST /api/launch_preview` forwards `plan` as it forwards
`stored_launch`, so a preview answers for the layers the request picks.
The project ops take the same key, and default it to the entry's own
target. `project_run` and `project_trace` layer the plan it names, even
another target's, and the run `project_run` hands its launch to reads
that same plan for expected values, readback and bench.

### A version's own launch

A plan file belongs to a function, not to a version, so a plan saved for v2 (a
new tile size and so a new grid) is in force for every version of that
function, older ones too. A run, ktime, profile or sass_trace by `version_id`,
and a compare's reference side (the request's `ref`, the pinned one or the
plan's), launch under the plan in force. The ledger that records which plan
each state was made or saved under ([EXPERIMENT_TREE.md](EXPERIMENT_TREE.md),
"Each state keeps its launch plan") decides only the warning. When the state's
own plan launched it otherwise, `launch_plan_mismatch` names the keys that
differ and the state's own launch as its plan wrote it (`made_under.launch`),
never as numbers to pass back, for the reason below. The rows it reads are those of the very plan file the run
resolved, found by the build's symbol (`serve/plan_versions.py:_subject_rows`),
so another function's history never hides or fakes the warning. A look
state or a reference of this kernel that the ledger has no row for warns that
its own plan is not known.

The serve never puts a version's old launch back by itself, because that launch
is right only for the problem its own plan set, and the request's `args` or the
plan in force can set another one, so a run would compute part of its output
with no error, since a plan can size a buffer with a literal as well as with a dim.
Work from here on a version brings its own plan back. A launch that changes with
the code goes on the run, on a `bench_pair` side (`grid`, `block`, `plan`), in
`ref_launch`, or in a `[shapes]` point. Nothing is written into a version, which
stays immutable, and the ledger keeps the newest 64 rows per plan, so a state
older than that has no known plan.

### Stale evaluations

A GPU verb runs the kernel's plan as last evaluated only while that
evaluation is fresh. The verbs are every op that layers the plan: run
(`/api/sassrun`), CUDA trace, SASS trace, ktime, profile, and the project
ops `project_run` / `project_trace`. `plan_lookup.plan_for_launch` is the one
place that decides. The evaluation is stale when:

* there is none: never evaluated, the last evaluation failed (a failure
  drops `resolved.json`), or `resolved.json` is unreadable;
* the plan file is gone (deleted, or no longer readable as UTF-8 text) and
  its `resolved.json` stayed. That evaluation belongs to no plan and is
  never used. A GPU verb cannot evaluate a file that is not there, so it
  refuses with cause `no_plan_file` (below). On a project build, such an
  orphan in the artifact's own plan directory is still the artifact's plan
  layer: it refuses rather than fall through to the target's plan, and the
  plan read says so instead of showing the target's plan as inherited.
  Delete the orphan to inherit again;
* the plan file changed since it was evaluated: the file's sha256 is not
  the resolved plan's `hash`. A save in the pane evaluates at once, so this
  is an edit made on disk (an editor, a checkout, a copied data dir);
* a python plan with `HEADER` (§1.4): the header module that would run now
  is not the file the evaluation ran. The evaluation records it as
  `header: {name, sha256}`. An evaluation made before this stamp existed
  has none, and its header is not judged.

**The fill rules are information, never staleness.** An evaluation records
the fill rules it drew under as `fill_rules` (`seed_policy.FILL_RULES`,
currently 3: `randn`, `rand` and `randbytes` draw the mix fill when `fast` is
absent or `true`, outside a task plan, and an explicit seed other than 0 or 1
salts 0, where rules 1 salted by the parameter index). Nothing evaluates a
plan again because of them, since that would move the input bytes under
every expected value computed from the old ones. An old evaluation is used as
it is, digests included.

An evaluation made before the stamp existed has no `fill_rules`. For it, the
plan read (`at_risk`) and the preview and dry runs (`plan_at_risk`) name the
fills that would have drawn other bytes under rules 1, and the fix is to state
`salt = <parameter index>` on each named fill, or to re-evaluate and
regenerate the expected values. When the worker refuses such a recipe, the
reply's `hint` adds the same fix (`plan_wire.annotate_fill_mismatch`).

**A stale evaluation is evaluated in place** before anything is built or
dispatched. This is the code path of `POST /api/plan_eval` without
`source`: toml in-process, python in the evaluator subprocess with its
caps. The op reports the progress phase `evaluating the plan` while it
runs. The reply carries `plan_evaluated: [{label, format, why, reasons,
elapsed_ms, inputs?, plans?, by?, lock?}]`, where `inputs` counts the inputs
files the evaluation wrote and `plans` is 2 when a plan and its shape point
were evaluated together, and the Execution pane shows a `plan evaluated first`
chip with the reason in its title. A reply that fails later carries the
evaluation in its `timings` phases only.

A check of the working copy evaluates a stale toml plan in place and never a
python one (`plan_lookup.EVALUATE_TOML`), within a 60 s budget
(`plan_lookup.CHECK_EVAL_BUDGET_S`). Every evaluation of one plan subject holds
the subject's lock, and an op that writes a plan file holds it from the write
through the evaluation of what it wrote (`plan_files.install_and_evaluate`).

**A plan this request cannot evaluate is refused**, before any build or
dispatch: HTTP 409 with `{ok: false, stage: "plan", code:
"plan_unevaluated", cause, error, hint, fixes, plan: {label, format, path,
stale}, grant_required?, eval?}`. `error` names the plan, why its
evaluation is unusable and why this request cannot make a new one.
`cause` is one of:

| cause | when |
|---|---|
| `trust` | a python plan under `trust.local_python = never`, `ask` without a grant for this exact text (`grant_required` says what to grant with `/api/plan_trust`), or a principal that may not run local python |
| `no_plan_file` | a resolved plan whose plan file is gone |
| `eval_error` | the evaluation ran and failed; `eval` has its `stage` and `error` |
| `timeout` | the evaluation hit its cap (`KSCOPE_PLAN_EVAL_TIMEOUT_S`) |

`fixes` lists what to do. For `trust`: write the plan as toml (the pane's
format select converts it; a toml plan is data and needs no trust), raise
`trust.local_python` to `ask` or `always` (the settings, or
`KSCOPE_TRUST_LOCAL_PYTHON`), or send `"plan": false` to run the
stored/default launch on purpose. A project op checks the causes it can
know without running anything (`trust`) before its build gate.
It evaluates an evaluable plan after the build, because the evaluation
needs the built kernel's signature.

**Hermetic callers never evaluate.** The launch preview, a `sassrun` or
`project_run` dry run and the plan read say what a run would do instead.
The preview and the dry runs carry `plan_pending: [{label, format, why,
reasons, action: "evaluate", note}]`, and their plan values are then the
last evaluation's, or absent when there is none. When a run would refuse
for a cause known without running anything (`trust`,
`no_plan_file`), they return that refusal. They also carry
`plan_at_risk` for an evaluation that may predate the fill rules, stale or
not. The plan read answers `stale_why`, `on_run` and `at_risk` (§2
table). The ktime and SASS trace `plan_only` modes belong to their GPU verbs
and do evaluate.

Not covered: `crossval` launches only what its request says and never
reads the plan. The plan's own launch facts (grid, args) are not compared
with the kernel's current signature: a kernel edited after its plan was
evaluated keeps the evaluation until the plan changes. A run reads the
arrays its resolved plan names (`inputs.h5`, `data.h5`) when it resolves
its inputs, after it read the resolved plan and outside the lock; a save
of the same plan that lands in between hands it the new arrays with the
old plan. Recipe fills carry their digest and are safe; h5-bound inputs
and expected values are not checked against the evaluation that wrote
them.

`/api/sassrun` also: sends `outputs[].expected` to the worker
(`mcp_exec.build_run_item(expected=…)`), returns the worker compare as
`expected_verdict` (`{pass, outputs:{name:{param, pass, exact, atol, rtol,
max_abs, max_rel, n_bad, n_diff, numel, worst, first_diffs, nan, inf,
nonfinite_mismatch}}, source:"worker"}`; on a compare run it is per side plus
top-level), honors plan `bench`, `tol`, `shape`, `pack`/`packs` (§1.2 —
re-validated against the final counts; a broken layout is dropped with
`pack_note`), `readback` (as `read_back` on the args), `gpu_type`, and
echoes `plan_launch`. `first_diffs` is
`[{idx, ref, out, abs, rel}]` — the first 3 beyond tolerance in index order,
else the first 3 that differ at all. An older worker sends neither
`first_diffs` nor `n_diff`, and then neither is reported.

A request `bench: false` turns timing OFF and beats a plan whose `bench` is
set. `bench: true` means the DEFAULT bench object — `{benchtime: 0.25,
warmup: 10}`, `plan_eval.DEFAULT_BENCH`, the same pair the pane sends and a
plan file's `bench = true` resolves to. Any other non-object is refused.
`/api/trace` takes the plan's `trace.warp`, or its `trace.warps` (a set of
warps, [HEADLESS.md](HEADLESS.md) "Choosing the warps a CUDA trace records"), when the
request has neither `warp` nor `warps`, and binds the plan's `pack`/`packs` as the run does (one
shared buffer per group, `pack_note` for a dropped group — [RUN_CAPS.md](RUN_CAPS.md)
"Trace packed launches"). The plan's `smem` is the trace's bytes, 0
included: the record fills a zero for an `extern __shared__` kernel only
when no plan set it, so a plan's `smem = 0` there is refused by name
(`kernels_needing_smem`, the error naming the plan), and the trace
preview (`POST /api/launch_preview`) shows the plan's bytes. Project ops layer the project plan between the override and
the request. Plan keys are never written into the launch-spec record.

### `cooperative`: two verbs honour it, one refuses it

`cooperative` rides the wire only when it is **true**, so a plan that does
not ask for it leaves every request and every run item byte-identical to
what they were before the key existed.

* **`/api/sassrun`** puts it on the run's `launch` block (and so on the run
  record) and on the `run_cubin@1` item as `"cooperative": true`
  (`mcp_exec.build_run_item`). A request key of the same name works too, and
  an explicit `cooperative: false` beats a plan that says true — the plan
  layer only fills what the request left absent.
* **The worker must echo it.** An older KernelBox would launch the kernel
  plainly and answer `ok`, so a result without `cooperative: true` is refused
  (`stage: cooperative-echo`). The echo is load-bearing; the capability dict
  is only a hint ([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md) §7).
* **`/api/trace` honours it per kernel**: the request's key wins, else each
  kernel's own plan's, and only the kernel's step is cooperative, never the
  probe's attach launch. The instrumented kernel uses more registers, so a
  grid that fills the GPU exactly can fail with
  `COOPERATIVE_LAUNCH_TOO_LARGE` only when traced, and the error says so.
  `sass_trace` launches cooperatively too and refuses such a grid before the
  GPU.
* **`/api/profile` launches it cooperatively too**, under Nsight Compute's
  kernel replay, and the echo is checked there as well (`stage:
  profile-echo`).
* **A plain launch of a `grid.sync()` kernel traps** with
  `CUDA_ERROR_LAUNCH_FAILED (719)`, and every 719 from a launch that was not
  cooperative names this key.

### Symbolic grid

A plan or a run request may say `grid = "num_sms"` (or `"N*num_sms"`, N an
int 1..64). Dim X then becomes the SM count of the GPU that runs the
kernel — the right size for a persistent or cooperative grid. Y and Z stay
literal ints (`grid = ["2*num_sms", 4, 1]` is fine; the symbol anywhere
else is refused in words). The match is a WORD match: a dims name that
merely contains it (`num_sms_total`) stays an ordinary dim expression.
The one parser is `lineinfo_split/gridsym.py`.

When the boundary advertises `run_cubin_grid_symbols`, the expression rides
the `run_cubin@1` plan step and KernelBox resolves it against the real device,
so a catalog that drifts cannot change the launched grid. The serve always
resolves a number too, from the GPU catalog
(`kerneltools/data/gpu_catalog.json`), to size buffers, check the launch caps
and render the preview, and it refuses in words when the catalog does not
know the count. A worker without the capability gets the resolved literal
grid. `/api/trace` and `/api/profile` launch the resolved literal. The run's
`launch` block and the preview carry `grid_expr` and `grid_num_sms` beside the
resolved `grid`. A symbolic grid is never written into the launch-spec record.

## 3. The Plan tab and the verbs (`webui/launchpane.js`)

The launch surface lives in the output pane, called the **Execution** pane
(`#outputPane`, pane id `output`). There is no standalone launch pane and no
launch pill. It has two homes there ([OUTPUT_PANE.md](OUTPUT_PANE.md)):

* **Overview**, the first tab (`#exTop`, above the results): the verbs and
  their options. `LaunchPanel.reveal()` / `arm(..., {reveal: true})` open
  the pane on this tab.
* **Plan**, the second tab (`#launchBody`, tab id `launch`): the plan
  editor.

Overview, top → bottom: toolbar `[run] [time]` (`run` is
UNTIMED, `bench: false`; `[time]` is its own button — the run engine with
the plan's bench block, else the default bench body) · `[warp timeline] [CUDA
trace] [SASS trace] [NCU profile] [build]` (verb ids `ktime`, `trace`,
`sass_trace`, `profile`, `build`; `build` only compiles, which its hover says)
and `[everything]` on the same row · the plan line: `plan ›` (opens Plan) and
what the plan resolved to (`grid … · block … · smem … · coop` — `coop`
appears only when the plan resolved `cooperative`; what a Run checks against
is left to the compare choice beside it, and the hover has the whole line) ·
the **compare** target chooser (`#lxCompareSel`, `ks:compare@2` in `localStorage`:
`off`, `ref · v_…` (`ref · source ref` when the pin is the source's own twin, `ref
(nothing pinned)` when nothing is pinned), `source ref (else)`, `original`, `state B · v_…`;
`off` by default except for tutorials and marked starting kernels with a source reference,
which start on `source ref (else)` (see [Comparisons](COMPARISONS.md)). **Perf** follows the same
chooser while **Power** runs solo, with no silent fallback — an unavailable target
shows `#lxCmpWarn` with **Run alone** and **Turn off**), plus **expected**
(`#lxExpected`, shown when the plan defines `[expected]`, default checked;
unchecking passes `expected: false`), and when comparing, the input sets
dropdown and a seed field (see INPUT_CHECKS.md); the **CUDA trace** tab also
exposes **vs else** (`#edTraceRef`, sending `reference: false` when unchecked) · the note answering the last verb press, in the plan
line's place. The tab after a run is Settings › Tab after
run (`output.afterRun`), and what the CUDA trace records is its tab's
`CUDA ops` box and block choice; multi-perf left the Overview, and nothing on the page starts it since.

Plan, top to bottom: one line naming the subject, the plan summary and the
verb that Ctrl/⌘-Enter presses; the plan's notes and the last verb's note; the
result line; the plan editor; a status line (`saved · plan ok`, `unsaved…`,
`plan broken (stage): error`, `not saved: why`, or for a stale evaluation the
read's `on_run`, such as `the next run evaluates it first` or, in red, why
runs refuse); and a footer with `regenerate default`, `re-evaluate`, the nvcc
build chip and the file path. The verbs follow the same state: under `refuse`
every GPU verb greys with the serve's reason (`launchrules.js:planRefusal`)
while build stays free, and a broken plan greys them too
(`launchrules.js:planBroken`).

The format select (`#lxFormat`, in the footer) converts a saved plan on the
server (`plan_convert {write: true}`) and keeps the old file as
`<stem>.<ext>.prev`. The trace warp box lives on the CUDA trace tab
(`#edWarp`), and the after-recompile mode is the source strip's `then` select
(`#edAutoRun`, owned by `liveedit.js`). Other modules use the global
`LaunchPanel` API (`register`, `setSubject`, `launch`, `armedMode`,
`lastGpuVerb`, `reveal`).

### 3.1 ktime capture options and CPU preview

The **ktime** disclosure keeps loop mode, coverage and register policy on
one collapsed summary line. Open it for a total register ceiling, shard
limit, wait shape, point/warp selection JSON, persistent capture, settle
time and dispatch timeout. Blank register ceiling means Auto; an explicit
ceiling includes reserved registers and must fit the base declaration.
It is separate from the compiler's register limit. Capture options reset
when the selected subject changes; the existing loop-mode preference stays.

**Preview** saves/evaluates the launch plan through the existing owner, then
posts the same capture options with `plan_only: true` to `/api/ktime`.
A compiled cubin is required; a configured GPU is not. The server returns
`{ok: true, stage: "ktime-plan", plan: <ktime_plan@1>}` without creating a
capture or retained run. The preview leaves the last measured timeline
intact. It names planned coverage, measurement/duration shards and the
register declaration; collapsed details retain omissions, pending checks
and a JSON download. **Keep N registers** sets the ceiling to the reported
base declaration. This CPU plan does not measure occupancy or runtime.

Edits clear the preview immediately, before idle save. A reply for earlier
launch text is refused even if it arrives before that save. A changed artifact
or patch stack marks an existing preview as earlier. Replies from an older subject,
artifact or patch generation cannot publish after navigation, including
switching away and back. `LaunchPanel.launch("ktime", {planOnly: true})`
uses the same request owner. `SassEdit.runKtime` forwards an explicit
allowlist, preserving canonical false, zero, empty objects and null values;
the server owns policy validation. Selection syntax errors appear beside
the controls before any request is sent.

## 4. Timing and capture state

### One L2 start state: `l2_start`

Every GPU instrument takes the same setting, `l2_start`, the L2 state its
timed or captured launches start from (`kbox_help('l2_start')`):

| State | What runs before the launch |
| --- | --- |
| `full-clean` (default) | Memset the scratch kernels are handed, then read a buffer no kernel is handed (`l2_mode` `memset_read`): L2 holds clean lines no kernel can hit. |
| `full-dirty` | A read sweep, then the memset (`memset`): L2 holds dirty scratch lines. The sweep drops lines a kernel loaded evict_last, which the memset's writes do not. |
| `warm` | The kernel's own previous run: the full-clean preparation, then the kernel's normal launch once, untimed and uncaptured, with nothing between it and the timed or captured launch. ktime and the SASS and CUDA traces warm with the UNINSTRUMENTED kernel, never the instrumented copy they capture. |
| `none` | No preparation: whatever came before. |
| `invalidated` | NCU only: `cache_control` `all` (NCU's `none` is `cache_control` `none`). |

Where it goes: `bench.l2_start` (sassrun, the plan's `bench`, KernelBox
`benchmark(l2_start=)`), `l2_start` on `/api/ktime`, `/api/sass_trace` and
`/api/trace` and `--l2-start` on the `ktime`, `sass-trace` and `trace`
commands, and `l2_start` on KernelBox `profile_cubin`. Every result records
the state it ran in: the benchmark's `l2_start` beside `l2_mode`, the ktime,
SASS trace and CUDA trace documents' `l2_start`, NCU's `report.l2_start`.

What warm runs: the preparation, the launch once, the resets that give the
measured launch what one launch sees, then the measured launch. ktime and the
SASS trace warm with the uninstrumented base cubin, and the document records
which kernel warmed L2 as `l2_warm`. The resets write every byte of their
buffers before the start event, so those lines end up resident and dirty, and
large buffers can evict part of the warm working set: use `full-clean` for a
repeatable cold start. Warm refuses a block trace, a hang capture (ktime),
crash mode (SASS trace) and a plan that hands a kernel scratch.
`kbox_help('l2_start')` has the whole account.

A capture whose launch hung or faulted (a salvaged hang, crash mode) returns
no result to echo its state: its document records `l2_start: unconfirmed` and
the asked state as `l2_start_requested`. A block trace's two sides must echo
the same state; when a side hung (unconfirmed) the diff is still made, and the
result and its stored tdiff carry both sides' `l2_start` and a warning that
the comparison may not be like for like.

A named state is sent only to a KernelBox server that advertises
`run_cubin_l2_start`; against an older one a capture records
`l2_start: none` and says why in a warning. A result that does not echo the
state it was sent is refused.

### Timing pane preparation and NCU clocks

Output → Timing exposes L2 preparation and NCU clock control. L2 preparation
uses one setting, `bench.l2_mode` (the web pane's spelling; `bench.l2_start`
above names the same states, plus `warm`):

| Mode | Operation before timing |
| --- | --- |
| `memset_read` (default) | Memset the scratch kernels are handed, then read a separate buffer no kernel is handed. The memset means a run cannot reuse what the previous run wrote to scratch; the read leaves L2 holding clean lines no kernel can hit. |
| `read` | The read sweep only. Prior dirty lines are written back and evicted; scratch keeps what the previous run wrote. |
| `none` | No preparation; reuse the cache state left by previous work. |
| `memset` | A read sweep, then the memset; L2 keeps dirty scratch lines. Advanced diagnostic mode. |

Every sweep reads with an L2 evict_last policy, so it also displaces lines a
kernel loaded evict_last, then demotes its own lines to evict_normal (worker
protocol 10). These are cache eviction operations, not hardware invalidation. The read
buffer is twice the device L2 (at least 256 MiB), is never passed to a kernel,
and has a small checksum output. Scratch is initialized once when allocated.
A worker that cannot build the read kernel or buffer fails the request; it
never skips the sweep silently (worker protocol 7).
Preparation runs outside the GPU-event interval but can affect memory-system
state. None does not guarantee warm data, and read does not promise an empty L2.

Browser overrides retain the plan's sampling duration and warmup count; Run
remains untimed. Results always record `l2_mode`; historical results without it
retain their previous interpretation. The initial and per-sample preparation
both use the selected mode.

Legacy booleans (`l2_flush`, `l2_dirty`, `l2_read_only`) remain supported, but
do not mix them with `l2_mode`. KernelBox Python sessions accept
`benchmark(l2_start=...)` and `l2_flush(mode=...)` too.

NCU clock control selects base, boost, or unchanged/dynamic for Profile and
requests a measured clock in the report. Boost requires a supporting NCU
version; it may fall back to base. These controls do not alter NCU replay's
separate cache policy.

## Multiple GPUs in one process

The Plan tab's **GPUs and memory placement** controls include a **Multi-GPU**
toggle and a GPU count. They bind integer arguments to the current GPU id or
the participating GPU count, and place each buffer on side 0,
side 1 or alternating chunks. They save and evaluate the same TOML plan that
agents edit through `plan`. Python plans can express the same fields directly
or convert to TOML to use the controls. The plan summary names the device count
and placement; format conversion preserves both and the GPU id bindings.

Agents can also send `plan` with TOML `source` and an `update` object containing
`multi_gpu`, `gpu_count`, `args` and `places`. Table entries merge into existing bindings;
a null entry removes that binding. The resulting plan must evaluate before it
is saved.

A plan can select multiple CUDA devices with `gpu_count`. All buffers are
replicated with identical starting bytes, and the virtual address for device
`i` is the device-zero address plus `i * (1 << 40)`. The devices need mutual
peer access and CUDA VMM. This is one worker process with several CUDA contexts.

```toml
multi_gpu = true
gpu_count = 2
grid = 1
block = 32

[args]
x = "float32;n=1024"
out = "float32;n=1024"
gpu = { gpu_id = true }
total = { num_gpu = true }
```

The kernel's `gpu` and `total` arguments must be 32-bit or 64-bit integers. They receive the
device ordinal and actual participating device count, respectively. On a fixed
server, a plan without GPU constants or an explicit count uses device 0.
Binding either constant without a count implies all available devices, up to 8.
`gpu_count = "auto"` also selects that dynamic count. `multi_gpu = false` forces
device 0, and conflicts with an explicit count greater than one. An explicit
count fails if it exceeds the available devices; it never silently shrinks.

Modal uses one GPU unless `multi_gpu = true`. With that toggle enabled,
an omitted or automatic count requests 2 GPUs. An explicit count requests
exactly that many, up to Modal's limit of 8. The UI shows automatic selection
without an explicit toggle as an indeterminate checkbox; checking it records
the explicit permission Modal requires. Format conversion preserves these settings.

Every `gpu` binding receives the
CUDA device ordinal; every pointer receives the corresponding device's replica.
Use the 1 TiB stride inside the kernel to address a peer's buffer. All selected
devices launch back to back, and only GPU zero supplies the checked outputs and
timing results. A `kbox run --plan-file` uses the same plan. Captured opaque
parameter buffers are not supported in this mode. A plan may still use `places`
(§1.5). Each GPU then gets its own copy of a placed buffer, made on that GPU's own
locality domain of the asked side and mapped at the same 1 TiB stride, and every GPU
can read and write every copy.
NCU profiling refuses multi-GPU plans until its replay can relaunch the helpers.
Block-scoped inline SASS tracing currently refuses plans with GPU selection;
source-level tracing carries the selection to the worker.

### Every GPU's buffers in the run .h5 (`h5_every_gpu`)

By default the run's .h5 holds GPU zero's buffers only, because GPU zero is the
one that is checked and timed. The Plan tab's **Save every GPU's inputs and
outputs in the .h5** tickbox, beside the GPU count, sets the plan key
`h5_every_gpu = true`. With it on, the .h5 also holds one dataset per buffer and
GPU, named `<buffer>_0` to `<buffer>_<N-1>`:

```toml
multi_gpu = true
gpu_count = 4
h5_every_gpu = true

[args]
out = "int32;n=256"
gpu = { gpu_id = true }
```

A run of this plan writes `out_out` (GPU zero's output) exactly as before, and
beside it `out_0` to `out_3`. Inputs are read from each GPU before the first
launch, and every other buffer after it. Each copy carries the attributes
`gpu`, `param`, `buffer`, `role`, `captured`, `count` and `read_back`. Each copy
keeps a buffer's explicit `read_back`, else its first 65,536 elements, and the
copies share GPU zero's readback budget, so a run past it refuses before it
dispatches. The reply's `per_gpu_h5` says what they added.

It needs a fixed `gpu_count` of 2 to 8, so `"auto"` refuses with code
`h5_every_gpu_count`, and on one GPU it does nothing. Only `run` saves the
copies: `profile` refuses multi-GPU plans, ktime and the traces write no run
.h5, and `bench_pair` and an exported launch request carry GPU zero's buffers
only. The KernelBox server must advertise `run_cubin_per_gpu_readback` (the
`run_cubin@1` item key `per_gpu_readback`, `kbox_help('run_cubin')`), or the
run refuses before it dispatches.
