# Agent benchmark tasks

Kernel tasks for agents that make kernels faster by hill-climbing: try an
idea, check it, time it, keep it or drop it. Each task is one directory in
the `kbox climb` task format: a KernelScope TOML launch plan with named
shapes and a `[task]` table (docs/CLIMB.md "The task format",
studio/kernelscope/docs/PLAN_TASKS.md). A task says what to compute, how
to launch it, how to check an answer, and how fast the answer could be.

| Suite | GPU | Tasks |
|---|---|---|
| [sm120/](sm120/README.md) | RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, GDDR7) | 9 LLM-inference ops |

## A task directory

| File | What |
|---|---|
| `task.toml` | the launch plan: the args, the shapes, the check, the speed of light |
| `baseline.cu` | a reasonable first kernel with the entry's signature (its parameter names are the names the plan binds) |
| `ref.py` | the numpy reference `[task.check] reference` names |
| `README.md` | the problem, the model it comes from, the SOL formula, the ideas |
| `baseline.result.json` | the baseline measured on the GPU (`bench.py run --json`) |

## Task format, in short

`task.toml` holds (the example: [sm120/rope_neox/task.toml](sm120/rope_neox/task.toml)):

- the launch: `grid`, `block`, `smem`, as numbers or expressions of the
  dims (`"T"`, `"(N // 128, M // 128, 1)"`, `"2 * num_sms"`);
  `cooperative = true` for a cooperative grid launch (`grid.sync()`; every
  item asks for one, and a result that does not echo it fails); `outputs`, the buffers the
  kernel writes, by name, in the order the reference returns them;
  `atol`/`rtol`, or `tol = { name = { atol, rtol } }` per output;
  `default_shape`.
- `[dims]`: the dims every shape shares (`HQ = 32`).
- `[args]`: one binding per kernel parameter, by its name in `baseline.cu`:
  a fill table `{ fill = "randn", n = "T * HQ * 128", seed = 62 }` (every
  plan fill, kernelscope/docs/LAUNCH_PLAN.md §1.0 and §1.3: `randn` with
  optional `std`/`mean`, bounded `randint`, balanced `offsets`, `perm`, the
  quantized pairs and the AWQ int4 triple; counts and integer fill params
  such as `cols`, `pool`, `lo`, `hi`, `total` are expressions) or a scalar
  value (`T = "T"`, `eps = 1e-6`).
- `[shapes.<name>]`: the shape's dims (`T = 4096`), `target = true` for the
  shapes that `bench.py` times and scores (`kbox climb` times every shape:
  a target must get faster, and no shape may get slower), `check = "args"` to check a shape on
  its args only (every target here: they are big). Expressions are
  integers: `/` and `//` both floor.
- `[task]`: `name` (the directory name), `summary`, `arch = "sm_120a"`,
  `entry` (the kernel's `extern "C"` name).
- `[task.check]`: `reference = "ref.py:fn"`; `inout`, outputs it also
  reads; `fixed`, inputs the variants keep; `max_bad_frac`, one number or
  one per output; `input_variants`, the extra inputs every check shape is
  run on (a table variant may name a `build` function of ref.py: below);
  `variant_tol`, tolerances per variant.
- `[task.check.compare]`: how an output is compared, by output name
  (below); an output it leaves out is compared element by element.
- `[task.sol]`: `bytes` and `flops` as expressions; `peak_bw` (`gddr7`,
  `copy`, or GB/s) and `peak_flops` (`fp32`, `bf16_tc`, `fp8_tc`,
  `fp4_tc`, `int8_tc`). Optionally the bytes split into kinds, which must
  add up to `bytes`: `streamed` (read from DRAM every launch), `resident`
  (read every launch from lines that stay in L2 from one launch to the
  next) and `written` (written every launch, an in-place rewrite
  included), with `resident_args`, the input or in-out buffers the
  resident bytes live in ("Speed of light" below).
- `[task.timing]`: `benchtime`, `warmup`, `l2_start` (or `l2_mode`), `rounds`.

The reference is `fn(args, p)`: one entry per kernel parameter (a numpy
array for an input or `inout` buffer, bf16 and f16 as float32; `None` for
a pure output; a number for a scalar) and the shape's params. It returns
one array per output, in `outputs` order. An fp8 output is a `u8` buffer,
so the reference returns its codes; codes compare exactly, and
`max_bad_frac` allows the rare one-code tie. Where the right answer is not
unique (a near-tie a kernel may break either way: a top-8 router whose 8th
and 9th logits are within rounding), it returns `{"any_of": [r1, r2,
...]}`, each `r` a usual return (at most 64): a check passes on the first
alternative every output matches (the row's `alternative` says which, of
how many), never on outputs that each match a different one.

A builder variant, `{ name = "clustered", build = "clustered" }`, calls
`clustered(args, p, rng)` from ref.py: `args` are the variant's inputs as
the reference would get them, `rng` a `numpy.random.Generator` seeded from
the run's salt and the variant. It returns `{param name: array}`; each
array replaces that input (or inout) buffer, cast to its elem (floats
round to nearest even; integers must be exact and in range; the count must
match). The bytes are uploaded with the check (12 MiB a case at most), the
reference reads them, and the check fails unless the worker echoes an
inline seed and an input's sha256 after the launch is the host's (an
inout's bytes, which the kernel rewrites, also seed a twin buffer no step
touches, and the twin must hash as built; the twin shares the kernel's
buffer arena, so a kernel could reach it, which can only hide a worker
that failed to apply the bytes, never pass a wrong output).
Structured inputs (KernelBench-Hard's clustered top-k maxima) and trap
values (a large finite sentinel where a correct kernel never reads) are
built this way. tests/fixtures/topk_toy is a small example.

A check compares every element: integers exactly; floats NaN where the
reference has NaN, the same infinity, else `|got - want| <= atol + rtol *
|want|`. Outputs start filled with `0xFFFFFFFF` (NaN in every float
width), so an element the kernel never writes fails. `max_bad_frac`
forgives near misses only: a `u8` (FP8) code one step off with the same
sign bit and not a NaN code; another integer inside the range the
reference writes (two ids swapped at a near-tie); a finite float within
`max(|want|, atol + rtol * |want|)` of a finite want. An unwritten element,
or any other wrong one, always fails.

`[task.check.compare]` changes that per output (`kbox climb` judges the
same way, through `kernelbox.climb.refcheck.judge`):

- `idx = { kind = "topk_gather", values = "vals", input = "x", k = "K" }`:
  `idx` holds rows x k indices into `x` (rows x n). Every index must be in
  [0, n), unique in its row, and `x[row, index]` must equal the
  reference's `vals` at that place exactly (the gathered element is an
  element of `x`: no tolerance applies). Under ties any valid index set
  passes; `vals` keeps its own compare (sorted values). An element still
  holding the poison fails; the index elem must be 32 bits or more (i32,
  u32, i64, u64), where no poison word is a valid index. A topk_gather
  output is judged whole: `validate` refuses one `run` would sample (the
  per-output caps and the batch budget, `check_returns`).
- `h = { kind = "cosine", min = 0.98 }`: the cosine similarity of the
  output and the reference is at least `min`; a NaN, an infinity or an
  unwritten element of the output fails, and a reference that is not
  finite is refused in words; both all zeros pass, one all zeros fails.
  The cosine does not see scale: add `norm = [lo, hi]` to bound |got| /
  |want| (both all zeros still pass). On a sampled output it is the sample's cosine.
- `range = [lo, hi]` on any entry (expressions of the dims): only elements
  at flat offsets [lo, hi) are compared; the others are not compared at
  all, and need not be written. The repeat and timed-launch checks still
  want the same bytes from launches with the same start. A ranged output
  is judged whole too (a sample could miss the range): `validate` refuses
  one `run` would sample.

`max_bad_frac` applies to the element compare only, and never forgives an
element still holding the poison.

An input variant is `BASE[*SCALE][+OFFSET]`, `BASE` one of `randn`,
`rand`, `neg` (-|randn|), `abs`, `zeros`, `ones`; `eps` is 2^-23. It
refills every float input the kernel reads, except those in `fixed`, with
a new seed; a table variant may name its inputs or rebind them with fills
of their own (docs/CLIMB.md "Hidden input variants"). Integer and
quantized inputs keep their fill, a quantized one with a float element
too (the AWQ bf16 scales and zeros).

## Running a task

`kbox climb` is the agent's loop. `bench.py` is the suite
author's tool and needs no GPU on this host; `run` and `sol` go through
the KernelBox MCP boundary.

```bash
source <the AGENT_LOOP.md §7 shell>          # PY, PYTHONPATH; KBOX_MCP_BOUNDARY: a boundary whose default GPU is sm_120a
cd studio/kernelbox/bench
$PY bench.py validate                        # every task, every reference, no GPU (~6 s)
$PY bench.py run sm120/softmax_vocab         # baseline.cu: checks + timings, one batch
$PY bench.py run sm120/softmax_vocab --kernel my.cu --json out.json
$PY bench.py sol                             # re-measure sm120/sol.json
$PY bench.py table                           # write the result tables into the READMEs
$PY bench.py run sm120/softmax_vocab --timing kbh --json kbh.json   # KBH's timing
$PY bench.py run sm120/kbh06_sonic_moe_swiglu --split   # a multi-GB run: one call per item (the server caps a call's time)
$PY convert.py                               # KBH / KBM numbers on our roofs
$PY convert.py timing out.json kbh.json      # one kernel, both timings
$PY convert.py verify-upstream CLONE         # the pinned KBH facts against upstream
```

`--timing kbh` times the way KernelBench-Hard does, on our board: every
timed launch starts from a full-dirty L2 (the worker sweeps, then memsets its
272 MiB scratch; KBH zeroes 128 MiB, the whole L2, which may leave a few of the
kernel's lines, where ours leaves none), one launch per event pair,
the median. KBH's event pair also brackets a Python call, tens of us at
small shapes, which ours does not. It is opt-in, and `table` refuses its
results. `convert.py` rescales KBH's fractions and KBM's times to our
roofs (its docstring has the method and the corrections). The formulas,
peaks and flush it takes from upstream are pinned by digest
(`UPSTREAM["verified_digest"]`, checked by make check); after changing any
of them, run `verify-upstream` on a clone of `UPSTREAM["repo"]` at
`UPSTREAM["commit"]` and record the new digest.

Ports from KernelBench-Hard and -Mega: only `benchmarks/hard` and
`benchmarks/mega` are licensed (MIT, [NOTICE](NOTICE)); never copy the
kernelbench.com site, the published agent solutions or the HF traces. A
port is an `sm120/kbh<NN>_<name>` (or `kbm...`) task with upstream's
shapes and inputs, a numpy reference and `[task.provenance]`; `convert.py`
finds it through `KBH[problem]["port"]` and prints its baseline (median,
% of our SOL, and the fraction KBH's own formula gives that time) beside
upstream's cells.

`run` builds the kernel with `nvcc -arch=sm_120a` and the task's
`[task.build] nvcc_flags` (`-O3 -lineinfo` by default), with
`--use_fast_math` unless they say `--no-fast-math`, as
`kbox climb` builds it (the result's `math` names it, `NVCC_PREPEND_FLAGS` and
`NVCC_APPEND_FLAGS` included; cached on the compiler version, the flags, those
two variables and every included file), then sends one
`run_cubin_batch` (with `--split`, one call per item, for a task whose
multi-GB run does not fit the server's per-call timeout: each item keeps
every check; the result records `calls`):

- every check shape, on the args and on every variant, outputs poisoned;
- every target shape on its args, twice: outputs poisoned, and outputs
  pre-filled with random bytes from a per-run seed (stale). A kernel that
  skips work when its output looks written fails the stale check. An output up to
  8 MiB (256 KiB for the stale check) comes back in full. A bigger one is
  checked on 512 random 256-byte chunks, the first and last included,
  which `sample.cu` copies out after the kernel. A kernel that skips 1% of
  an output fails with probability 99.4%;
- every target shape timed twice, interleaved, from the same poisoned
  outputs.

Every run reseeds all inputs with a fresh random salt, so a kernel
cannot memorize an answer. `--salt N` reproduces a run, and `--salt 0`
uses the seeds as written; `table` refuses both, since the inputs were
known in advance. A random fill in a
task must name its `seed`, so the salt can move it. The host builds the
same inputs, runs the reference (once per shape and variant: a target's
two checks share it), and compares each input's sha256 with the one the
worker echoes. The echo of each pure output must be its poison or stale
fill too, so a worker that skipped the fill cannot pass a check.
A deterministic task (`[task.check] deterministic`, true by default) launches
each poisoned check twice, restoring the inputs and outputs between the
two, and needs the same bytes both times. That catches a kernel that
skips its work from its second launch on, through module state such as a
`__device__` counter. One that waits longer is caught after the timed
launches (below). No task input may use a `fast` (tiled) fill: it repeats
one tile, and a kernel could read the tile and rebuild the rest.

The run fails when a check fails, when no check ran (`--no-check`), when a
timed shape has no passing check, when a time beats the speed of light
by more than 10% plus the 2 us timer grid (a skipped launch, not a
result), or when it ran on another GPU than the one `sol.json` measured
(measure that GPU with `bench.py sol --out F` and pass `--sol F`). The
result records the salt, whether it was chosen, the version of the gates
(`JUDGE_VERSION` in `bench.py`, bumped with any change that can flip a
verdict or move a score), the sha256 of `task.toml`, the reference and
`sol.json`, and the task's identity (`task.identity`: what the plan
resolves to, so a resolver change that reads the same file as another
task is caught too). `table` refuses a result that failed, that misses any check
the plan makes (or any output in a check), or that was judged by other
gates or by files that have changed since. It rebuilds each
`baseline.cu` and needs the code sha256 the result recorded
(`cubin_code_sha256`: every section but the debug ones, since `-lineinfo`
writes the checkout's directory into `.debug_line`; nvcc's code is
deterministic), so an edited baseline or header cannot keep an old
result, and a checkout anywhere can check it. (The hash of the path in
nvcc's names for internal-linkage symbols, `_INTERNAL_<hash>_`, is zeroed:
`cooperative_groups` puts one in every cooperative kernel. Not a baseline
whose code names the path: `__FILE__` / `assert` strings; keep them out of
`baseline.cu`.) It judges
the rows itself and does not trust the result's `ok`: every target needs
a time row, and each row's SOL time, curve and bytes are recomputed from
`sol.json` and the task, and the speed gate applied to its median. A
result file is the run's record, not a proof: `table` cannot tell a
hand-edited median from a measured one.

The timed launches run back to back on the same buffers and module. A
check item launches the kernel at most twice; a timed item launches it
more than ten times. So a kernel could do the work on its first launches
and skip it later: count its launches in a `__device__` variable, hide a
mark in its own output, or test whether its output looks like an answer.
The worker's timed-launch check catches that (`benchmark.verify`):
after the timed launches it runs one more from the item's start
state (inputs restored, outputs poisoned again) and needs the outputs of
the first launch; where the timed launches kept their outputs, a launch
from that state must rewrite elements put back to their start. `bench.py`
fails a time whose check did not run, failed, did not judge every output,
or (on a deterministic task) wrote other bytes. It also fails a shape
whose median sits below the check launch's time / 1.5 less two timer
steps in every rep: the check launch does all the work from the start
state. One rep is not enough, since a single launch on the shared GPU can
take several times its median. A counter that skips from the fourth launch on
passes every check item and fails here (verified on an RTX PRO 6000). A
mark in an input is caught the same way: the check launch starts from
restored inputs, and the rewrite launch from the marked state must still
write. What is left is a skip that rewrites every reset element and
either saves under a third of the time or hides in the two timer steps
(at a shape whose check launch takes under ~6 us, the median gate does
nothing).

## Speed of light

`sm120/sol.json` holds three measured curves: a 16-byte vector copy, a
read-only sweep and an in-place read-modify-write (`sm120/sol/sol.cu`),
each timed at 10 sizes from 64 KiB to 1 GiB with the same timer and L2
preparation as the tasks. Two more read curves: `read_warm`, bytes the
launch before left in L2 (loads that ask L2 to keep their lines, timed
`l2_start` warm and none), with `resident_max_bytes`, the largest size that
stays resident; and `read_dirty`, the read from a full-dirty L2, the roof
for a run with `--timing kbh`. Each curve is the faster of two kernels at each
size (a grid-stride loop over 1504 CTAs, and one tile per CTA). A task's SOL time is the matching curve at the
task's bytes: `inplace` when it has `inout` outputs, `read` when its outputs
are under 10% of its bytes, else `copy`. The curve, not a line: below
about 400 MB the copy ends with up to ~80 MB of its writes still in L2, so
it beats any fixed + bytes/bandwidth line there, and so can a task. The
two-term fit over sizes of 256 MiB and more is kept too. `sol.json` also
holds the measured peaks: `mma.sync` FP8, BF16, block-scaled FP4 (NVFP4)
and INT8, and FFMA; a task whose `[task.sol]` names `peak_flops` is judged
against the larger of its flop time and its bytes time. A shape whose SOL
is under two launch floors is flagged `launch_bound`: the timer and the
launch, not the kernel, set its time there.

The per-GPU peak table, `kerneltools.climb.roofs.peak_table()` (KernelScope's
`status.peaks` and a run's `timing.sol`), does not read this directory. It
reads the package's `data/measured_gpu_peaks.json`, which `bench.py peaks`
distills from the newest `sol.json` of each board, so the measured peaks
ship with the package and the library that `roofs` moves into never looks
inside KernelBox. After `bench.py sol` writes a new `sol.json`, run
`python3 studio/kernelbox/bench/bench.py peaks`; `tests/test_bench_peaks.py`
fails until you do, because the file records each `sol.json`'s sha256.
`kbox climb`'s score prices shapes on the whole curves, so it reads this
directory itself (`kernelbox.climb.bench_sol`), found from its own install,
then from the working directory, by the checkout's layout. An install
outside a checkout names it:

- `KBOX_BENCH_DIR` — the directory holding the boards' sol.json files (default: this bench/, found by the checkout's layout). `kbox climb`'s score reads it, and the peak table reads the sol.json files under it instead of the packaged measured_gpu_peaks.json

Byte kinds (`kerneltools.climb.roofs`). A task that declares them is priced
on DRAM and L2 apart: the bytes time is the longer of the DRAM traffic
(streamed + written, plus any resident bytes that cannot stay) on its
cold curve and the resident bytes on `read_warm`. That is how a decode
step that keeps its weights in L2 across tokens (KernelBench-Mega's leader
runs at 101.5% of the cold read roof) is judged without being called
faster than light. The rules that keep it from opening a hole:

- resident bytes are never free: they cost L2's measured bandwidth plus
  the launch, so the SOL never drops to the launch floor;
- they count only when the task is timed `warm` or `none` (`[task.timing] l2_start`):
  from a full-clean or full-dirty start they cross DRAM like the rest;
- they count only up to `resident_max_bytes` (what the warm curve showed
  stays in L2); the rest cross DRAM;
- they must live in distinct input or in-out buffers `resident_args`
  names (a pure output is written every launch, never read back), and
  cannot exceed those buffers' bytes, the lines' footprint: the same
  buffers every timed launch. An in-out buffer's rewrite is `written`;
  timed warm, up to that buffer's bytes it stays dirty in L2 and is priced
  there.

Timed warm or none, the bench relaunches the kernel on the same buffers,
so bytes the task declares streamed can come from L2 too. The speed gate
then uses the shorter of the SOL and that replay bound (every byte read,
up to the budget from L2, the rest from DRAM), so honest reuse beyond the
declaration is never refused; the score keeps the declared SOL. The same
replay makes a warm gate weak at small shapes: a kernel that memoizes its
answer across the timed launches (identical inputs; the salt moves them
only between runs) runs near the launch floor, which a 20 MB warm read
barely exceeds, and no timing can tell that from honest L2 reuse. So
`bench.py` refuses warm or none timing (validate, run and table) unless
every target's gate threshold (gate / 1.10 - 2 us) is at least two launch
floors (5.8 us), where a memoized answer falls below it; a smaller shape
is timed full-clean. (A cold "witness" launch cannot close that gap: a
kernel can tell the full-clean prep from a back-to-back launch, and before worker protocol 10 an
honest evict_last kernel looked warm after the prep.) `[task.timing]`
reaches the none state with `l2_start = "none"` (or `l2_mode = "none"`,
back to back) and the warm state with `l2_start = "warm"`. A task
without kinds is priced as before. Worker protocol 10 fixed the evict_last case:
before it, the full-clean prep did not
evict evict_last lines, so up to ~32 MiB could stay in L2 across "cold"
launches. Every prepared time echoes `l2_prep`, and `table` refuses a suite
that mixes preps.

`kbox climb` scores against `[task.sol] peak_bw` with bytes over peak, and,
when it finds the board's sol.json, against this speed of light too
(`kerneltools.climb.roofs.task_sol`, the same pricing as `bench.py`): its
`sol_us`, `pct_sol`, `sol_limit` and `launch_bound`. Both numbers are in
the tables.
