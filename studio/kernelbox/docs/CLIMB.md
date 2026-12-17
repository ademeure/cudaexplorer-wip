# kbox climb: keep a kernel only when it is faster and still right

`kbox climb` is a hill-climb harness for an agent that improves a kernel one
idea at a time. The agent brings the ideas: a new tiling, a vector width, a
fused step, a ptxas control set, an inline SASS block. Climb does the
plumbing and tells the truth about each one. It never proposes a change
itself; it is not an automatic tuner. It keeps an incumbent. Each candidate passes named gates in
order: it must build, launch with the task's arguments, match a numpy
reference on hidden inputs, write every output element, write the same bytes
twice, and then beat the incumbent in an interleaved, paired A/B on every
shape. Only then does it become the new incumbent. Every try goes into an
append-only journal with its idea, numbers, GPU and clocks.

All GPU work goes through the KernelBox MCP boundary (`kbox run`'s
`Remote`, background priority), so it runs from a host with no GPU. The
shell setup is [AGENT_LOOP.md §7](AGENT_LOOP.md#7-set-up-the-shell), whose
`kbox` function maps `kbox climb` to `python -m kernelbox.climb`.

## Quick start

```bash
kbox climb init $K/studio/kernelbox/examples/climb/saxpy --workdir $OUT/climb
kbox climb try my_idea.cu --note "2x float4 per thread" -w $OUT/climb
kbox climb status -w $OUT/climb     # the incumbent, its times and %SOL
kbox climb log -w $OUT/climb        # one line per try
kbox climb best -w $OUT/climb       # where the incumbent's source is
kbox climb best --launch mid -w $OUT/climb   # its launch as kbox run flags
kbox climb show 3 -w $OUT/climb     # one try's gates in full
kbox climb why -w $OUT/climb --shape mid [--ncu]   # where warps wait
kbox climb validate [--unsafe] [--max-trust] -w $OUT/climb   # once, on the kept incumbent
```

`try` exits 0 when the candidate is accepted, 1 when it is correct but not
faster (PARITY, SLOWER, INCONCLUSIVE, or DUPLICATE: the same cubin and launch
as a verified candidate, not rerun), 2 when a gate refused it (a schedule
nobody verified too, [below](#schedules-nobody-verified)), and 3 when the
command could not run (the boundary, a busy workdir). `--json` prints the
record instead. `try --again` runs a DUPLICATE through every gate once more,
for a second reading after a noisy PARITY; the journal keeps both readings,
and the incumbent is never timed against itself.

## The task format

One directory per task. `task.toml` is a KernelScope TOML launch plan
(studio/kernelscope/docs/LAUNCH_PLAN.md) with named shapes and a `[task]`
table (studio/kernelscope/docs/PLAN_TASKS.md): the file that launches the
kernel in `lineinfo-split ktime --plan-file task.toml --shape mid`, `kbox
run --plan-file` and the KernelScope Plan tab is the file climb judges. The
example is [examples/climb/saxpy](../examples/climb/saxpy/task.toml).

| File | What |
|---|---|
| `task.toml` | the launch, the shapes, the check, the speed of light, the timing |
| `baseline.cu` | a reasonable first kernel with the entry signature: the first incumbent; its parameter names are the names `[args]` binds |
| `ref.py` | the numpy reference `[task.check] reference` names |
| `README.md` | the problem, why it matters (a real model op), the ideas an expert would try |

`task.toml`, the plan keys climb reads:

| Key | Meaning |
|---|---|
| `grid`, `block`, `smem`, `cooperative` | the launch every shape uses unless it says otherwise; an expression over the dims (`"cdiv(T, 4)"`, `"(N // 128, M // 128, 1)"`), or `grid = "num_sms"` / `"2*num_sms"` |
| `[args]` | one binding per kernel parameter, by the name in `baseline.cu`: a fill table `{ fill = "randn", n = "B * HQ * 128", seed = 71 }` (every fill of LAUNCH_PLAN.md §1, integer params and `shape` may be expressions) or a scalar (a number or an expression). A task binds every parameter |
| `outputs` | the checked outputs by name, in the order the reference returns them; every other buffer is an input |
| `atol`, `rtol`, `tol = { name = { atol, rtol } }` | the tolerance of every output, or per output |
| `[dims]` | names every shape shares (a value or an expression) |
| `[shapes.<name>]` | one problem size: its dims (`T = 4096`), `target = true` for the sizes that must get faster (none marked: all; every shape is timed, and none may get slower), `check = "args"` to check a big shape on the args as written only (at least one shape keeps `"all"`), `note`, and its own `grid`/`block`/`smem`/`args` entries when they differ |
| `default_shape` | the shape a one-launch tool runs (KernelScope's serve, `--plan-file` without `--shape`); default the first |
| `[task]` `name`, `summary`, `arch` (`"sm_120a"`), `entry`, `baseline` (`"baseline.cu"`), `holdout` | the kernel function launched; `holdout = true` keeps a task out of guides and suite tables |
| `[task.check]` `reference` | `"ref.py:fn"` |
| `inout`, `fixed`, `scratch` | outputs the kernel also reads (not poisoned); inputs every hidden variant keeps as written; buffers the kernel writes that are never checked (no poison, compare or determinism; they start from their fill once per launch item, so a kernel that reuses one must reset it) |
| `max_bad_frac` | a number, or `{ name = frac }`: the fraction of elements that may miss: finite float elements outside the tolerance (rounding flips), or, for an integer output, differing elements (ties, a code off by one); never an unwritten element or a NaN or infinity where the other side is not |
| `input_variants`, `variant_tol` | the hidden input distributions, below; `variant_tol = { "randn*1000" = { atol = 2e-3 } }` overrides one variant (a number for every output, or `{ name = x }`) |
| `[task.check.compare]` | how an output is compared, by output name: `{ kind = "allclose" }` (the default, the element compare), `{ kind = "topk_gather", values = "vals", input = "x", k = "K" }` (an index output, i32/u32/i64/u64: every index in its row's range, unique in the row, and the input value it picks equal to the reference's `vals` there, exactly: any valid tie order passes), `{ kind = "cosine", min = 0.98, norm = [0.99, 1.01] }` (cosine similarity with the reference; it does not see scale, `norm` bounds \|got\| / \|want\|); any of them with `range = [lo, hi]` (flat offsets, expressions of the dims) compares those elements only. studio/kernelscope/docs/PLAN_TASKS.md §1.3 has the rules |
| `deterministic` (true), `suspicious_speedup` (5.0) | the determinism gate; the speedup that triggers re-verification. `false` lets float outputs differ run to run (an atomic float reduction): each launch's float outputs, both poison fills included, are then compared with the reference rather than with another launch's bytes, and a timed launch's float outputs are not compared at all |
| `allow_device_globals` (false) | let the baseline and candidates keep writable `__device__` state |
| `[task.sol]` `bytes`, `flops`, `peak_bw`, `peak_flops` | the bytes and flops of one launch, expressions of the dims counted per shape by the plan; a peak name or a number (GB/s, TFLOP/s) |
| `[task.timing]` `rounds` (4), `benchtime` (0.1 s), `warmup`, `l2_start` or `l2_mode`, `accept` (`"all"`), `min_gain` (0.01), `confirm` (true), `eval_timeout_s`, `baseline_arm` (true), `dither` (true) | the A/B and the update rule. `l2_start = "warm"` or `"none"` (`l2_mode = "none"`) lets a server with `run_cubin_bench_launches` chain launches (below); the confirm always runs, with at least 4 rounds, where the server has the promotion test's check; `dither = false` times one launch per event pair on the bare ~2 us tick (below) |
| `[task.build]` `nvcc_flags` (`["-O3", "-lineinfo"]`) | added to `nvcc -arch=<arch> -cubin`, with `--use_fast_math` unless they (or `try --nvcc-flag`) say `--no-fast-math` (IEEE); an explicit `--ftz=`/`--prec-div=`/`--prec-sqrt=`/`--fmad=` overrides only its own setting. A try whose math differs from the incumbent's leads its record with a `warning` (its first key and first printed line) |
| `[task.provenance]` `repo`, `commit`, `path`, `license`, `copyright` | where a ported task comes from |

Expressions are the plan's integer grammar: numbers, the dims, `+ - * / //
%` (`/` and `//` both floor), parentheses and `cdiv`, `ceil_div`, `min`,
`max`. Floats stay literals (`std = 0.0118`, a float scalar). `num_sms` is
a grid-X symbol only: a buffer sized by one GPU's SM count is the wrong
size on another, so size a workspace by an upper bound. One launch per
timed call is the unit (cooperative grids included); a multi-kernel
sequence is not part of the format.

The task is resolved by KernelScope's own resolver, `lineinfo-split
plan-args`, run as a subprocess (kernelbox never imports kernelscope):
every shape comes back as the run_cubin@1 args_spec `kbox run --args`
takes. `init` resolves it once and freezes the reply in the workdir
(`task.plan-args.json`); every later command reads it back, so the task a
climb judges never changes under it, and a workdir without it refuses.

`ref.py`'s function is `fn(args, p)`. `args` holds one entry per kernel
parameter: a numpy array for an input or `inout` buffer (bf16 arrives as
float32; reshaped when its fill has a `shape`), `None` for a pure output or
a scratch buffer, a number for a scalar. A plan's `[buffers]` tensors come
after the signature's parameters, each as its own array; a `CUtensorMap`
parameter's entry raises on any use, naming the `[buffers]` tensor to read
instead. `p` is the shape's dims. It returns one array (or number) per
output, never `None` (refused): a list in `outputs` order, a dict keyed by
parameter index, or one array. Compute in float64 where you can. Where the
right answer is not unique (a near-tie a kernel may break either way, such
as the 8th and 9th logits of a top-8 router), it returns `{"any_of": [r1,
r2, ...]}`, each `r` one of those forms (at most 64): a candidate passes
when every output matches one alternative, the same one for all. A case
with alternatives is always compared element by element (no hash
shortcut).

For an integer output, return whole numbers in the buffer type's range.
Climb and the benchmark runner reject fractions, infinities, NaNs and
out-of-range values before converting the reference. Return 64-bit integers
in an integer array so a conversion to float cannot round adjacent values
together. A `topk_gather` check compares the selected values exactly, even
when they differ by one above 2⁵³. It keeps integer reference values exact
even when the kernel writes the values output as floats.

The first `try` in an older workdir replays integer references on the host
before reusing saved results. If the inputs or integer answers differ, or a
previous top-k comparison could have rounded two integers together, start
with `kbox climb init` in a new workdir. The old results stay in place.
The first `try` also drops output and rounded-reference hashes saved before
the finite-difference check. This forces a fresh comparison even on shapes
with `check = "args"`.

`init` validates everything before it compiles: an unknown key, an
expression that names a missing dim, an unbound parameter, a bad variant,
each is refused with its place. A candidate may bring its own launch: a
line `// climb-launch: grid = cdiv(n, 1024); block = 256` in its source, or
`try --grid/--block/--smem` (climb's own expressions over the shape's dims
and `num_sms`, with `/` true division). The launch travels with the
candidate: the incumbent's own launch is the one it is timed with.

**The older format, `kbox-climb-task@1`** (`[launch]`, `[[shape]]`, args_spec
rows with climb's expressions), was retired on 2026-11-02, after every task
in the repo had been converted. A task or a workdir in that format is
refused by name (`climb.task.refuse_v1`), and the refusal says what to do
instead. A
buffer whose data has another type than its pointer (f16 behind a `uint4*`)
takes the plan's `dtype` key, as `examples/climb/mma_chain/task.toml` shows.
A workdir made from a v1 task cannot be reopened, so run `kbox climb init`
on the converted task for a new one.

### Hidden input variants

Every shape is checked on its args as written (input 0) and on each
`input_variants` entry. An entry is one of:

* `"BASE[*SCALE][+OFFSET]"`, where BASE is `randn`, `rand` (uniform [0, 1)),
  `neg` (-|randn|), `abs`, `zeros` or `ones`, and SCALE and OFFSET are
  numbers or `eps` (2^-23): `randn*1000`, `randn*0.001`, `neg`,
  `zeros+eps`, `rand-0.5`. It redraws every float input not held `fixed`;
* `{ variant = "randn*8", inputs = ["q", "k"] }`: the same, on the named
  inputs only (a log-decay input stays `neg`, a gate stays `rand`);
* `{ name = "short", args = { seq_lens = { fill = "perm", ... } } }`: those
  inputs rebound with fill tables of their own, resolved per shape by the
  plan (a quantized fill at another `std`, a short `perm` range); it may
  also carry `variant`/`inputs` for the float inputs it does not rebind. A
  rebinding keeps the buffer's size;
* `{ name = "clustered", build = "clustered" }`: a host builder, a function
  of the reference's file, `clustered(args, p, rng) -> {param name:
  array}`. It gets the variant's inputs as the reference would (after its
  `args`/`variant`, if any), the shape's dims and a `numpy.random.Generator`
  seeded from the workdir's secret, and returns new contents for input or
  inout buffers: structured inputs (clustered top-k maxima) or traps (a
  large finite value where a correct kernel never reads). Each array is
  cast to its buffer's elem (floats round to nearest even, integers must
  be exact and in range, the count must match). The bytes ship with every
  launch item of that input as an inline seed (12 MiB at most); the worker
  must echo an inline seed, and an input's sha256 after the launch must be
  the host's. An inout's bytes, which the kernel rewrites, also seed a twin
  buffer no step touches, whose sha256 must be the host's. Either miss
  fails the correctness gate. (The twin shares the kernel's buffer arena,
  so a kernel could reach it by pointer arithmetic; that can only hide a
  worker that failed to apply the bytes, never pass a wrong output.) A builder must draw from `rng` only: a later
  try rebuilds its bytes, and the command refuses (exit 2) when they
  differ from the ones the cached reference read; a missing builder, or
  one that returns what cannot be the buffer, refuses init.

A variant draws its inputs with a seed derived from a secret the workdir
draws at init, so a kernel cannot be fit to the inputs it can see. Integer
and quantized buffers a grammar variant reaches keep their fill and take
the hidden seed only (a quantized fill with a float element too: the AWQ
bf16 scales and zeros); a rebound seeded fill takes it too. The halves of
a quantized pair, or the AWQ triple, take ONE hidden seed, keyed by the
seed they share as written, so they stay one sample. The secret sits in `climb.json`, and a reader of that
file could precompute every cached input, so each try also draws one
fresh input per shape checked on every input (the variants take turns by
try id; with no variants, the args' own distributions reseeded) with a
secret no file holds. Messages name a hidden input by number (`hidden input 3/5`, `a
fresh draw of hidden input 3/5`); `try --reveal` names it, and `kbox climb
variants` prints the list (journaled). Scaled, negated and offset variants
run a transform kernel (`climb/xform.cu`) as an earlier step of the same
launch; the host repeats its arithmetic in numpy.

## The gates

| # | Gate | Refuses when |
|---|---|---|
| 1 | build | nvcc (or `lineinfo-split inline-sass` for a `__sass__` source) fails, or the entry is not in the cubin |
| 2 | schedule | a `__sass__` source or a `.cubin` whose schedule nobody verified against the floors ([below](#schedules-nobody-verified)), unless `--allow-unverified`. A `.cu` without `__sass__` blocks ships ptxas's schedule and has no row here |
| 3 | signature | the entry's parameter block (count, offsets and sizes and the block's size, read from the cubin's `KPARAM_INFO`) or its declared kinds (pointer or scalar, a scalar's type) differ from the baseline's; `const`, `__restrict__` and a pointer's element type may change. A cubin whose layout cannot be read (only `KPARAM_INFO_V2`) and has no source is refused. Unless the task allows them (`[check] allow_device_globals`), writable device globals the kernel can reach are refused and named in the message: a `__device__` object that the code or a pointer initialised to its address names, or whose entry in the loader's address table an instruction reads. A global that only that table names, such as the customization-point objects `<cooperative_groups.h>` leaves, passes, and a read-only table belongs in `__constant__` memory. Also refused: a candidate's own launch that does not evaluate on every shape (an expression that fails, or a block of more than 1024 threads). |
| 4 | correctness | a launch faults or times out; an output element differs from the reference beyond `atol + rtol * |want|` (NaN must stay NaN, infinities must match); a float element still holds the NaN poison; or an input buffer's bytes changed |
| 5 | poison | an output differs between a launch whose outputs were filled with NaN (0xFFFFFFFF) and one filled with 0x7F7F7F7F: an element is never written, or read before it is written. Input 0 of every shape; every input when an output is an integer (which may hold -1) |
| 6 | determinism | the two launches of one checked item (run_cubin `repeat`) wrote different bytes |
| 7 | timing | a timed launch fails, writes other output bytes than its checked launch, or writes into an input; the server's check launch after the timed ones (a server with `run_cubin_bench_verify`) finds other outputs; a time is beyond the speed of light (above 110% of the flop peak; or, on a shape moving at least twice the L2, above 110% of the DRAM peak for the bytes that cannot stay in the L2: the declared bytes less the L2's size, less twice it with `l2_mode = "none"`). The gate prices against the row of the board that ran (see Scores), never the task's `peak_bw` or `peak_flops`, which only label the percents, so a `peak_bw = 672` written on an RTX 5070 does not refuse a right kernel on the RTX PRO 6000: the DRAM peak is the row's highest bandwidth, and the flop peak is the row's `peak_flops` name, else its highest flop peak. A column the row cannot price (no DRAM peak or L2 size, no flop peak) is not judged, and the record says so (`the beyond-light gate does not judge flops: no flop peak for <board>`). Or the refill probe (below), which reads that board's L2 and copy bandwidth, does not judge a shape whose write-back it cannot bound and says so in the record (`the refill probe did not judge <shape>: no copy bandwidth for <board>`), finds the timed launches doing less work than the checked one |
| 8 | reverify | after a speedup above `suspicious_speedup`: gates 4-6 fail on freshly drawn hidden inputs |
| 9 | confirm | not a refusal: after a first FASTER, the timing again in fresh rounds (twice as many after a suspicious speedup); its reading is the verdict |
| 10 | update | not a refusal: the incumbent stays unless the rule below holds |

Gates 4-6 share one `run_cubin_batch`. A failed worker item cannot verify a
candidate even if its output hashes match. The host checks that it reproduced
the worker's seeded bytes: the seed echo's sha256, and each input buffer's
sha256 after the launch, must equal the host's. If the host cannot reproduce
an input at init (or for a fresh input), the reference reads the worker's
own bytes: for a transformed input, from a launch of the transform steps
alone, so the kernel cannot have touched them; a baseline that wrote into an
input is refused. An output whose sha256 equals a verified output's, or the
reference rounded to the output's type when that rounding is itself within
the tolerance, passes without its bytes; any other output comes back (inline
up to 4 MiB, else through the returns volume and `fetch_blob`) and is
compared element by element. Outputs ride the check launch inline only while
one call's readback lasts (`KBOX_READBACK_TOTAL_BYTES`, 8 MiB), so the check
stays one call, and the fetch likewise. A server
that keeps no store (`kbox mcp --storeless`, `server_status` `storeless`)
has no returns volume, so there a bigger buffer comes back as inline slices
(`return.offset`), each as much as one call may bring back, rounded down to
16 bytes, and each from a launch of its own; the slices are joined only when
every launch hashed the whole buffer alike (otherwise determinism refuses
the candidate).

### The verdict and the update rule

The timing runs `rounds` interleaved rounds of the incumbent, the candidate
and (when the incumbent is not the baseline) the baseline, back to back on
every shape, the order reversed every other round, in as few calls as the
64-item cap allows. Every timed item uses the args as written, its pure
outputs start from the NaN poison as the checked launch's did, and its
first launch's outputs must hash as the checked launch's did (float outputs
under `deterministic = false` excepted). Per shape,
`remote_run.paired_verdict` judges the mean over rounds of the per-round
difference against the larger of its t95 interval and the per-iteration
ci95: FASTER, PARITY, SLOWER, or INCONCLUSIVE when there is no variance.
Means, not medians: short kernels' medians sit on a ~2 us grid on this GPU,
and the phase dither below makes the mean, not the median, move with the
kernel.

The candidate becomes the incumbent when no shape is SLOWER or
INCONCLUSIVE and every target shape is FASTER by at least `min_gain` (1%;
`accept = "any"`: one target shape). A shape that is not a target counts
for SLOWER too, because it is a size the task still runs (a short row, an
odd tail), and a kept kernel must not get slower there. A climb keeps the best of many tries,
so one lucky reading would be kept too: a first FASTER is timed again in
fresh rounds (gate 9; `confirm = false` skips it on a server without the
promotion test below) and only that second
reading counts. A speedup above `suspicious_speedup` is re-verified on
fresh inputs first (gate 8).

### Schedules nobody verified

The rule: defaults and correctness checks use only
NVIDIA's contract, and a schedule below it runs only in an opt-in mode,
labelled not guaranteed. Passing climb's gates proves nothing about it: a
stale read may simply not show on these inputs. So gate 2 refuses, before
the GPU, a candidate whose schedule nobody verified against the floors.

The verdict store says which (`kerneltools.sassedit` `cubin_verdict`: one
sha256 lookup, studio/kerneltools/python/kerneltools/sassedit/verdict.py). It
holds the positive fact: these exact bytes are ptxas's own output (climb's
and KernelScope's compiles record it), or KernelBox `apply-project` judged
every kernel it changed with nvidia_mimicry's fill (an `exact` fill counts when
its nvidia_mimicry audit of the final words found nothing), starting from
verified words of the same arch whose reference rows keep the compiler's
spacing, with the oracle gate and the redump on these bytes (a
`--defer-verify` apply is recorded by `verify-applied`; `kbox sass
insert`/`delete` and the MCP `sass_resize` run apply-project with the gate,
so a flagless insert can record too, and the reply's `verdict.why` says why
when it does not), register counts
only raised, and NVIDIA's contract audit `clean` (or `n/a`: the arch has
none). `--force`, any relaxed check (`--allow-hazard`'s LDGSTS rule, an
inline-SASS `force`) and a lowering (`hardware`, `nvidia_mimicry+rows`) never
record. An nvidia_mimicry record (`exact_safe` in a store written before
release K, read under its new name) reads verified only under the verifier identity that wrote it
(kerneltools/sassedit/identity.py, coarse and fail-closed): every file of the
trees the verifier resolves (sass-isa tools, timing and the schemas it
serves, the R/W synth dir, the measured floors, rsi_core, the KernelBox
package) by content; the scheduler bundle exactly as `bundle_pins.json`
pins it (a slim install too) and any bundle-local `pipes*.json`; the
`SASS_`, `RSI_`, `KBOX_`, `KG_`, `CUDA_`, `NVDISASM*`, `SAFEFIX` and
`env.tsv` variables (a file one names, by content); the nvdisasm,
cuda-edit, `sass serve` and `sass` oracle binaries. Any of them missing
(a tree, an unpinned bundle, an unresolved binary): no record is written
and none reads verified. A record holds for its exact trees; any edit
re-verifies. Only a verified record can make bytes verified; every other
record (an unsafe audit, a kind a tool recorded for the bytes, an unreadable
record) can only take it away, and those are append-only (verdict.py states
the rule). The record is about the bytes the oracle gate and the redump
both read, whatever the output path holds later. Until the contract
guard is on this tree the audit reads `unknown` on every arch, so no
apply-project output is verified yet; ptxas output is (it is the contract's
source). No record means unverified: a copy of a verified cubin stays
verified, any byte change does not. The contract audit marks a build
below_contract whatever the store says. The store is an integrity aid, not
an authorization boundary: anyone who can write it can add records. The candidate's record keeps the store's word as
`schedule` (`state`, `line`, `header`). The kinds:

| Kind | What |
|---|---|
| `forced`, `exact_pinned_audit`, `raw_words`, ... | the inline-SASS report's `unverified_schedule` ([UNVERIFIED_SCHEDULE.md](../../kernelscope/docs/design/UNVERIFIED_SCHEDULE.md)): a `force` build, an `exact` build whose floor audit found rows, raw words. `lineinfo-split inline-sass` exits 0 on these and prints `UNVERIFIED SCHEDULE`; climb reads its `--json` |
| `no_report` | a `__sass__` build whose report is missing, not JSON, not a PASS, for other bytes (`sha_b`), or from a CLI without the field: fail closed |
| `cubin` | a `.cubin` the store holds no verified record of (`kbox sass --allow-hazard` prints its findings and stores none, so climb cannot tell ptxas's schedule from a hand-edited one). Try the source (`.cu`, `__sass__` blocks included) instead |
| `unverified` | a build the report vouches for but the store does not (its base compile or its apply wrote no record) |
| `below_contract`, ... joined to any kind | the store's provenance of the bytes: what our tools wrote and the kinds their inputs carried (`unverified: below_contract (3 sites, law abc123), from <sha>`). Information: it names why, the store decides |

The record keeps `unverified_schedule`: the kinds, the reason, the modes,
each bypassed check and the rows (each dependency's sentence and fix), so
`try`, `show` and `log` (`REFUSED:schedule(forced)`) say why.

The record keeps the first 16 rows and changed rows; the whole report
stays beside the cubin (`cands/NNNN/kernel.cubin.json`, named in the
record's `report`).

`try --allow-unverified` runs such a candidate through every other gate and
lets it become the incumbent when it is FASTER. Its record, its entry in
`climb.json` and the incumbent's lines in `status` and `best` carry the
mark (`[UNVERIFIED schedule: forced]`; `log`: `FASTER UNVERIFIED(forced)`;
`best --launch` says it on stderr). Without the flag no such candidate runs,
so none becomes the incumbent. A marked cubin runs only under the flag, so
while a marked candidate is the incumbent (or the timed baseline) every
`try` needs it too, and so does `why` on it; with it, a candidate that
builds a verified schedule replaces the marked one the usual way. `init
--allow-unverified` does the same for a baseline, and `why --candidate
FILE` refuses such a file without it. The mark stays for good; a stress
validation of the kept one adds its evidence ([below](#validate-the-kept-incumbent)).

A `sched(nvidia_mimicry+rows)` block (old name `unsafe_measured`; kind `below_contract`,
[INLINE_SASS.md §7](../../kernelscope/docs/INLINE_SASS.md#7-scheduling)) is
the one way below NVIDIA's contract on purpose: only whitelisted rows go
below it, at the value silicon was observed to run, and the marker names
each form, its observed value and contract (`guaranteed: false`). It runs
under `--allow-unverified` like the others.

### Validate the kept incumbent

The rule: a build below the contract is stress-validated
once, on the candidate you KEPT, never per try: climb with `try
--allow-unverified`, then validate the incumbent once. It is advisory:
nothing gates on it (`best` and `--launch` still hand out the cubin), and
`status` and `best` say `NOT validated` until it has run.

```bash
kbox climb validate --unsafe -w $W                # 2,000 launches per shape
kbox climb validate --unsafe --max-trust -w $W    # 15,000 per shape, for a release
```

It runs [kernelbox.stress](STRESS.md) at the target shape with the most
CTAs (`--shape` picks another), on the args as written and up to three
hidden variants, and compares every output word on the device with the
reference, launch by launch:

| Shape | What |
|---|---|
| `w1`, `w2`, `w4` | 1, 2 and 4 warps per SMSP |
| `max` | full occupancy, no noise (GB202 has no room for noise there) |
| `half_nz` | half occupancy beside a noise kernel proven co-resident on every SM for every counted launch |

Occupancy moves by padding the launch's dynamic shared memory, never the
grid or the block, so every shape runs the same problem and one reference
judges them all; a shape the block cannot reach (a 1024-thread CTA holds 8
warps per SMSP) is merged into the next one and the record says so.

The reference is `ultrasafe` (stall 15 and a wait on every scoreboard on
every instruction) of a build a floor check vouches for: for a marked
incumbent, its source's safe twin (`lineinfo-split inline-sass
--safe-twin`: every block in `nvidia_mimicry`, spans and `force` dropped; a
twin whose report names another preset is refused); for any other
incumbent, itself. Without a marker `--unsafe` is not needed: the same
matrix validates an `nvidia_mimicry` or ptxas incumbent. Climb reports every
mode by its new name, a journal written before release K included.

Any wrong word, unstable run, failed launch, a noise shape short of its
proven launches, or a second GPU is a FAILED verdict (exit 1); clean exits
0; a refusal 2 (the incumbent is marked and `--unsafe` is missing, its twin
does not build, a `.cubin` or raw-word build has no twin). A task with
`deterministic = false` is refused: a tolerance compare is blind to a stale
accumulator read. `--force` runs it, and the record says UNPROVEN.

The journal gets a `validate` record (the whole evidence); the incumbent
gets `validation`; the verdict store keeps it as the cubin's stress
evidence (keyed by its sha, so every tool that looks the bytes up sees it;
`kbox stress validate` writes it too); and `status`, `best` and `log`
print one line:

```
validated: BELOW CONTRACT, not guaranteed: 5 shapes x 2000 launches clean (95% bound 0.0015/launch) on GPU 1234abcd driver 580.xx; cubin 5c1b0a3e
```

The label never changes: a clean validation adds evidence, it does not
make the build guaranteed. The evidence holds for that GPU, driver, timing
law (`law_digest`) and cubin only; a new law or driver needs a new
validation. With n clean launches per shape, 3/n is the 95% upper bound on
a per-launch failure rate: 2,000 bounds it at 1.5e-3, 15,000 at 2e-4.

### The promotion test and what the server can check

Climb reads the server's capabilities (`server_status`) and uses what it
has. Each missing one goes into the record as an `unverified` line, `try`
prints `unverified   the server lacks ...`, and `log` marks the verdict
with `?`: a verdict never passes silently on less evidence.

| Capability | With it | Without it |
|---|---|---|
| `run_cubin_bench_verify` | the server checks one launch after the timed ones (`remote_run.timed_launch_check`); a skipped launch refuses the candidate by timing. The confirm runs at least 4 fresh rounds, and `remote_run.promote_verdict` decides each target shape: the 99% lower bound of the paired speedup (phase-dithered rounds: as it is; undithered one launch per pair: moved one timer step per arm) must clear `1 + min_gain`; it refuses rounds that all read the same ratio, a clock or contention guard that tripped, and a launch the server could not check (a bfloat16 output it cannot put back: widen it) | climb's own rule above decides; the refill probe and the device-global refusal stand in for the check |
| `run_cubin_bench_launches` | with `l2_mode = "none"`, every arm of a shape chains the same number of launches per sample, sized from the incumbent's time so the timer step per launch is half the minimum gain (a sample of about 415 us at 1%; at most 1024 worker runs, launches x plan steps) | one launch per event pair (also with it, under the default L2 start) |
| `run_cubin_bench_clock` | the clock guard compares the arms' sampled SM clocks (flagged when both the median paired round and the arms' medians are over 2% apart) | no clock guard |
| `run_cubin_power_samples` | each shape's journal row carries each arm's power over its timed rounds (`power`: the median of the rounds' mean W, the largest max W, the readings, the share of the window in timed launches, a note when that is the window's power and not the kernel's; docs/BENCH_POWER.md). Information only: no gate reads it. `--no-power` (init, try, why, validate) turns the sampling off | no `power` in the rows |

The contention guard reads `gpu_queue` before and after the timed calls and
each call's own reply (a yield or a preemption between items). A guard with
no reading (no `gpu_queue`, or no clock sample from a server that
advertises them) adds an `unverified` line; it never counts as passed. A
shape timed without the phase dither (below) also has its paired verdict
take the timer step: a difference within one step is PARITY, and the row
says the timer cannot split it. `min_gain = 0` asks for an effect no timer
step can resolve, so the promotion test never passes it there.

### One launch per event pair: the phase dither

The default L2 start (full-clean) never chains, because only a chain's
first launch would start from the prepared L2. One launch per event pair
ends on the GPU's ~2.05 us completion tick, and the tick's phase is locked
to the L2 preparation before it: every sample of a kernel lands on the same
tick, so undithered the mean climbs a staircase (0.50 us RMS off the
kernel's own time over 3-30 us on an RTX PRO 6000) and more rounds do not average the
step out (an audit of sm_120a timing measured both).

So climb phase-dithers such shapes (`[task.timing] dither`, default true;
`kernelbox.phase_dither`). Every timed item gets one more kernel,
`kbox_phase_dither`, first in its plan and inside the event pair: one warp
spins 1 + 2 * frac(k * golden ratio) ticks of `%globaltimer` on its k-th
launch, so the kernel after it ends on a new phase of the tick every
sample. Each round adds one reference item, the dither alone. A shape's
time is then the dithered item's mean less the pooled reference's: the
kernel's time per launch as in a stream (its run plus the gap its launch
adds), 0.022 us RMS off the kernel's own time on silicon.
The dither's cubin is built with ptxas for the task's arch and cached
(`~/.cache/kernelbox/phase_dither`); it touches no memory but its counter.

That gap is ~0.7 us for any plain launch (block, dynamic shared memory,
cluster, registers make no difference) and ~2.05 us for a cooperative one
(the same audit). So each round
also times one null twin per launch config: the arm's launch (block,
dynamic shared memory, cooperative flag, cluster) with an empty kernel on one
cluster, dithered the same way. Twin less reference is that launch's gap, and
the arm's time per launch less it is the kernel alone (`kernel_us`,
`cand_kernel_us`, `inc_kernel_us` in the record). Per launch: differences
exact where both arms launch alike, ratios slightly conservative (both sides
carry ~0.7 us), and a launch that really costs less earns its credit, so the
verdicts and the promotion read the time per launch. The SOL columns read the
kernel alone (per launch they understated it by ~0.7 us a launch; a line
under the table says so); the speed-of-light refusal still reads the time
per launch. A note flags a shape whose arms launch differently (a
candidate's own grid, block or smem), with both gaps, and a shape whose gap
was not measured (a twin that could not be built).

The refill probe's refill-alone item runs no candidate code, so it is timed
with the server's check off: the server of 2026-09-30 could not check it
(a refill rewrites its start bytes), and that unchecked item used to hold
every promotion.

Samples more than 3 IQRs (at least one tick) above the quartiles are
another context's time slice (130-280 us on an RTX PRO 6000, in bursts, more often
the longer the timed window). From a summary (today's server) the largest
comes out of an item's mean and variance exactly; an item that still
spreads too much (a second one) is dropped, with its round, from every arm,
and climb times the missing rounds once more (in a large item a second far
sample can pass unseen; it moves the mean by its size / the samples). So that most items hold at most one, a server without
`benchmark.samples` times each round as `benchtime / 0.05 s` short rounds
of 0.05 s (the verdict says `8 interleaved rounds as 32 short rounds of
0.05 s`), the total timed length unchanged. A shape left with fewer than
half its rounds is judged on its items' medians, with the timer step. The
promotion test is stricter. It takes only rounds none of whose incumbent
or candidate items needed that cleaning (the rest of a cleaned item's tail
cannot be bounded: a second 35 us delay per baseline item read as a 1.2%
win), else the medians with the step, and climb times more rounds when
fewer than half qualify. Then it charges the candidate with its own tail:
each arm's plain mean over every round less the mean of its promotion rows
is what the robust rows left out, and the candidate pays whatever it lost
beyond the incumbent (`phase_dither.charge_tail`). A candidate 2% faster in
bulk whose own launches stall 140 us once in 220 was promoted in 8 of 20
simulated climbs on the strict rows alone, never with the charge; external
noise, on both arms alike, costs a real win power at most. A server with
`benchmark.samples` returns the samples themselves: they are fenced
exactly (a complete set only: a strided one, over 8192 launches, takes the
summary path) and nothing is dropped. A phase guard checks that
every dithered item spread at least 0.35 of a tick (the dither spreads
0.5-0.71); when one did not, that shape's verdicts fall back to the
undithered rule below.

With the dither, the paired verdict and `promote_verdict` take the step's
error as the random noise it now is: the task's `1 + min_gain` is the bar,
and the 99% bound is not moved by a step. Undithered (`dither = false`, no
ptxas, or a failed guard), `promote_verdict` refuses a step larger than
the minimum effect and takes one step per arm off the bound, so climb asks
it for the smallest win the step resolves on that shape,
`1.001 / (1 - step / incumbent time)` when that is above `1 + min_gain`,
and `init` names each target shape this raises; `l2_mode = "none"` chains
launches instead.

The smallest win the promotion test keeps on a target shape, 8 rounds,
`min_gain = 0.01`. Undithered, the reading must move three or four ticks
(the same audit). Dithered, on
an RTX PRO 6000, it is `1.01 x` the speedup over its 99% lower bound in the
promotions below (8 rounds of 0.2 s in a quiet hour, or 32 short rounds
of 0.05 s):

| shape (undithered / per launch) | undithered one launch per pair | phase-dithered |
|---|---|---|
| `moe_router_topk` t1 (5.2 / 3.4 us) | never: the step is 40% of the time | 1.016-1.017x |
| `rmsnorm_fp8_quant` t1 (7.2 / 4.4 us) | 7.1x | 1.019-1.020x |
| `softmax_vocab` t1 (21.1 / 18.6 us) | 1.41x | 1.012x |
| 100 us | 1.09x | |
| 330 us | 1.025x | |

The tries, on an RTX PRO 6000 on 2026-09-30 (`bench/sm120` tasks cut to their check
shape and t1; the incumbent is the baseline with thread 0 spinning 120 ns
of `%globaltimer` at its end, the candidate the baseline itself):

```text
rmsnorm_fp8_quant, dither = false
  t1*        7.02us     6.91us     0.984x   PARITY       0.984x
  t1: within one timer step (2.05 us): the timer cannot split it
rmsnorm_fp8_quant, dithered
#1 "the original (2% faster)": FASTER, ACCEPTED as the new incumbent
  confirm      ok   FASTER vs #0 (8 interleaved rounds; fresh rounds after a first FASTER; check_t5 FASTER, t1 FASTER)
  t1*        4.29us     4.44us     1.033x   FASTER       1.033x
  (journal: the 99% lower bound 1.0232x (phase-dithered rounds) clears the minimum 1.01x)
rmsnorm_fp8_quant, dithered, 32 short rounds of 0.05 s (a noisier hour)
  confirm      ok   FASTER vs #0 (8 interleaved rounds as 32 short rounds of 0.05 s; fresh rounds after a first FASTER; check_t5 FASTER, t1 FASTER)
  t1*        4.38us     4.52us     1.032x   FASTER       1.032x
  (journal: the 99% lower bound 1.0230x (phase-dithered rounds) clears the minimum 1.01x)
moe_router_topk, dither = false: t1 5.03 against 5.12 us, PARITY within one timer step
moe_router_topk, dithered: t1 3.24 against 3.45 us, FASTER, ACCEPTED (lower bound 1.0570x);
  32 short rounds: 3.30 against 3.49 us, ACCEPTED (lower bound 1.0519x)
the baseline against a twin (an extra empty kernel in the cubin), dithered:
  rmsnorm t1 4.32 against 4.32 us, moe t1 3.24 against 3.23 us: PARITY
```

Before the short rounds, on a GPU busy with another context's time
slices, the same rmsnorm try read FASTER 1.029x on the paired rounds, but
only 2 of 8 confirm rounds of 0.2 s were free of a far outlier, so its
promotion fell back to the medians (`not dithered: only 2 of 8 rounds
...`) and was held, and `softmax_vocab` (25-30 us timed windows) was
judged on medians throughout. With 32 short rounds its t1 (a 400 ns spin
removed: 18.61 -> 17.87 us per launch) was promoted, lower bound 1.039x.
The server's `benchmark.samples` ends the need for either.

The marker kernel of the refill section is refused by the refill probe on
either server: the server's own check restores the inout before its check
launch, so a per-element "done" mark passes it.

## Where climb fits in the loop

A try is one idea. Where the ideas come from is the rest of the agent guide:
`kbox climb why` (ktime's lens, or NCU) for where warps wait,
[AGENT_LOOP.md §11](AGENT_LOOP.md#11-find-the-bottleneck) for the order that
finds a bottleneck, and the task's `README.md` for the ideas an expert would
try first. After a run of PARITY or refused tries, read `kbox climb log`
and change direction (a new `why`, another bottleneck) rather than try one
more variant of the same idea: `log` shows what was tried and what it
bought.

For a compute-bound kernel, run CompileIQ on the incumbent before writing
SASS ([AGENT_LOOP.md §12](AGENT_LOOP.md#12-tune-ptxas-before-editing-sass-compileiq)):
it searches ptxas controls for the same PTX, and a validated winner is a
better baseline to edit. It tunes one shape's launch; the try then judges
the winner on every shape and every hidden input:

```bash
S=$(kbox climb best --json -w $W | python3 -c 'import json,sys; print(json.load(sys.stdin)["source"])')
nvcc -arch=sm_120a -ptx -lineinfo -O3 -o $OUT/k.ptx $S
kbox compileiq start --ptx $OUT/k.ptx $(kbox climb best --launch mid --for compileiq -w $W) --benchtime 1 --trials 40 --seconds 1200 --out $OUT/ciq
kbox climb try $S --nvcc-flag=-Xptxas=--apply-controls=$OUT/ciq/winner.acf --note "CompileIQ controls" -w $W
```

`best --launch SHAPE` prints `kbox run`'s launch flags for the incumbent on
one shape and saves the args as written to
`launch/NNNN-<shape>/args.json`; `kbox run` takes them as they are, and
`kbox sass ab --remote` too unless the shape is cooperative (it has no
`--cooperative`). The flags are shell-quoted: the `$(...)` form needs a workdir
path without spaces. A pinned climb's flags end with its GPU, since its grid is
sized for that GPU's count: `--gpu-type <its GPU>`, which `kbox run` and
`kbox sass ab --remote` take. They name it even when it is the default GPU,
so a standard token without that GPU opened gets KernelBox's refusal. For
`kbox compileiq start`, which names the GPU `--gpu`, print them with
`--for compileiq`, as above (an unpinned climb's flags
are the same either way). The grid in them is literal: a boundary that serves
the named GPU with another SM count than the catalog gives it (a local L40S
serves the L4 label with 142 SMs) refuses them.
The PTX must come from the
same flags the task builds with (`[task.build] nvcc_flags`, `--use_fast_math -O3
-lineinfo` by default), or the controls fit another program. "no validated improvement"
from CompileIQ is a normal answer for a memory-bound kernel.

### From KernelScope's MCP

An agent with only KernelScope's MCP climbs with its `climb` tool, which runs
this CLI, so every gate and the journal are the ones above.

1. `climb {name, action: "init", task: "examples/climb/saxpy", gpu_type:
   "RTX-5070"}` copies a repo task (under `bench/<board>/` or
   `examples/climb/`) and makes its baseline the kernel's version, with the
   task's plan, so `run`, `ktime` and `compare` work on it at once. Every
   repo task is written for `sm_120a`, but init builds it for the arch of
   the GPU it runs on, named or the serve's default (`kbox climb init
   --arch`), so `boundary: "my-b200", gpu_type: "B200"` climbs on sm_100a.
   A try then needs a GPU of that arch, and another is refused
   (`arch_mismatch`) before anything is sent. On an arch whose GPUs differ
   in SM count (sm_89: the L4 has 58, the L40S 142), init must name the GPU
   (`kbox climb init --gpu-type`), whatever the task's grid, because every
   try, a candidate's own launch and `validate` run on that GPU's count.
   The climb is pinned to it: every later command runs there, and another
   `--gpu-type` is refused: `show --gpu-type` refuses it the same way and runs
   nothing, and the tool's `load` of a pinned climb refuses another GPU, or a
   boundary that serves the pin with another SM count than the climb is
   frozen for, or with none. That refusal states the frozen count and what
   the boundary serves for the pin, and has no hint. `show --json` and
   `try --json` give the pin and its frozen count (`gpu_type`, `num_sms`).
   On the wire to KernelBox, kbox climb's own Remote (init's, try's and
   `validate`'s batches, `why`'s NCU) names the pinned GPU unless a request
   that names no GPU runs on the boundary's default GPU (its gpu_catalog's
   `omitted_gpu_type_runs_on` is not null) and that default has the pin's
   arch and frozen SM count, whatever it is named. A standard token is
   refused any gpu_type not opened to it, the default's own name included,
   so such a default goes unnamed. A local box whose GPU probe failed runs
   no request that names no GPU, so the pin is named there. Each result
   that echoes an SM count is checked against the frozen one. `why`'s ktime
   always names the pin, because ktime cannot name the boundary's default
   (with no GPU named it takes its own default for the arch, the L4 on
   sm_89) and checks no echoed count.
   When the loaded try has its own launch and the serve has no GPU catalog
   cached for the op's boundary, or the boundary has no name, the load builds
   the version, `next` is only the pointer to `log` and `show`, and
   `next_withheld` says why. An unpinned climb's load checks no SM count.
   `why` runs ktime and NCU on the pinned GPU, through the boundary its
   check asked: `--boundary` when given, else the environment's, for both.
   The tool names the request's GPU, else the serve's saved default GPU,
   else the serve's default GPU by the count the boundary serves for it (a
   local L40S is served as the L4 with 142 SMs, so it is named the L40S), so
   the task is sized for the GPU it runs on. A workdir made before the L40S
   joined the catalog is pinned to the L4.
   `help {topic: "climb"}` is this list for an agent.
2. After each `propose_version`, `climb {name, action: "try", gpu_type}`
   tries the current version (or `version_id`) with that version's own nvcc
   flags and defines. Every try keeps the version it was, so a refused try's
   bytes are one `ktime` away. A try's own launch (its `climb-launch` line)
   is not saved into the plan. It comes back as `launches`, resolved on each
   shape, and the reply's `next` is the `ktime` call that uses the first
   shape's (`run` takes the same keys). A pinned climb's call names the
   boundary its count was checked on (the request's, else the serve's), as a
   load's does. It names the pin too, unless the request named no GPU, no
   default GPU is saved, and a call naming no GPU runs on the pin with its
   frozen count there: the GPU KernelScope's own pick lands on
   (`gpu_for_arch`), else the boundary's default GPU, whose row in its catalog
   (`default_gpu_type`) gives the arch and count it runs with: a local L40S
   is served under the L4 label with 142 SMs. A standard token may name only
   the GPU types opened to it, so on a box that opens none, the pin's own name
   is refused and the unnamed call runs. kbox climb's own calls leave the name
   out whenever the boundary's default runs the pin with its count, because
   the boundary runs its default for a call that names none. ktime picks a GPU
   itself, so the tool's call keeps the pin where ktime would pick another GPU
   of the arch, such as an L4 climb on a Modal boundary that opens only the
   L40S. A try that never reached the GPU (a DUPLICATE) was checked by no
   run, so when a try has its own launch and the cached catalog does not show
   that named boundary serving the pin with its frozen count,
   `next` is only the pointer to `log` and `show`, and `next_withheld` says
   why.
3. A version whose bytes climb's build would not make again is refused by
   name (`not_rebuildable`): a SASS edit or inline-SASS build, a build of a
   source KernelScope's unroll setting rewrote, a source with `__sass__`,
   `__clk__` or `__print_cycles__` blocks (`kbox climb try` in a shell takes
   them), one that includes a file beside it, and one with any `#include` on
   a serve that sets a header search path (`CPATH` and its kin) or nvcc's
   flag variables. A build for another arch than the task's is refused as
   `arch_mismatch`, and a version with an nvcc flag past the safe policy as
   `unsafe_flags`, since climb's own build runs outside the serve's tool
   sandbox, whatever the serve's `--nvcc-flags-policy`.
4. The actions `status`, `log`, `best` and `show` (with `candidate`) read
   the climb at once, and each returns `versions`, the version of each try.
5. `climb {name, action: "load", workdir}` makes a shell climb's incumbent
   (or `candidate`) a version, built with the flags and defines that try
   built with, when the workdir is under the serve's read roots
   (`KSCOPE_IMPORT_ROOTS`). A cubin try, or one with inline SASS, is
   refused. load only builds, through KernelScope's own build, and starts
   none of climb's tools.

The climb lives in `<workdir>/.climb/<name>` beside the kernel and goes when
the kernel is deleted. The directory is 0700 and `climb.json` 0600, but an
agent of a serve that does not sandbox its tools can read files there as a
shell agent can (an absolute `#include` reads any file), so the hidden inputs
hold against a kernel fit to the inputs it sees, not against a reader of
`climb.json`. Each try's fresh input comes from a secret that is never on
disk. On a serve that sandboxes its tools (personal, public or
`KSCOPE_TOOL_SANDBOX`), the climb's nvcc, ptxas and nvdisasm read and write
only its candidates and the op's temp dir, so `climb.json` is out of their
reach. A file a jailed tool plants in the candidates is never followed: kbox
climb opens what it writes there with `O_NOFOLLOW` and refuses a symlinked
candidate directory, and KernelScope reads a candidate's source only as a
regular file reached through no symlink. Its GPU calls go as the op's own KernelBox client, and on a person's
serve only to a KernelBox that keeps nothing.

## Scores

Per shape, `try` prints the candidate's and the incumbent's mean time, the
speedup, the call, the speedup over the baseline, and the fraction of the
speed of light: `[task.sol] bytes / time` against `peak_bw` and `flops / time`
against `peak_flops`. The peaks are the board's the run ran on (the results'
`gpu.device_name`), never another board's of the same arch, because one arch
spans boards of other bandwidths and SM counts. A board's row is what
`bench.py sol` measured on it (`bench/<board>/sol.json`, which `bench.py peaks`
distills into `kerneltools/data/measured_gpu_peaks.json`): the `copy` and
`read` bandwidths, the L2 size and the TFLOP/s per `peak_flops` name. The RTX
PRO 6000 Blackwell Server Edition and the RTX 5070 have one. The GPU
catalog's facts fill what the row lacks, each labelled by its kind: the
default `peak_bw`, `gddr7`, is the vendor's DRAM peak (`bw_peak` reads `spec
<N> GB/s`), and a board never measured gets its catalog bandwidths and L2
size and no flop roof. A board neither knows gets no roof. A missing roof
leaves the percent out, `bw_peak` or `flops_peak` names what is missing (`no
roof for <board>`, or `no copy roof for <board>`), and a line under the table
names each column's roof that is not a measured peak. Each shape row records
the `board` it was priced on and its `roof` (`measured`, `catalog` or
`none`). A row priced before rows named their board names no board and was priced on the RTX
PRO 6000's row, so a table shows its percents when the record ran on that
board and otherwise says that it was priced against another board's roof.
A number for
`peak_bw` or `peak_flops` applies to whichever board runs. When the checkout
holds the measured `sol.json` of the board that ran (`bench/<board>/sol.json`,
found as `bench_sol.bench_dir` finds it, `KBOX_BENCH_DIR` overriding), the score also prices the shape
the way `bench.py` judges it (`kerneltools.climb.roofs.task_sol`: the longer
of the bytes on the measured curve, byte kinds and the timing's L2 state
included, and the flops on the measured peak) and adds `sol_us`, `pct_sol`
(100 x sol_us / time), `sol_limit` (the curve or peak that sets it) and
`launch_bound` (a SOL under two launch floors: the launch and the timer set
the time) to the record and a `%SOL` column (`LB` when launch-bound).
Without that file, or with a `peak_flops` the board did not measure, these
keys are absent. The measured rows (bench.py sol, 2 reps of 0.2 s): the RTX
PRO 6000 Blackwell Server Edition (188 SMs) copies at 1469 GB/s and reads at
1542 GB/s against a `gddr7` spec of 1597.6 GB/s (24.96 Gb/s a pin, 512 pins),
with a 128 MiB L2 and `fp32` 115 TFLOP/s; the RTX 5070 (48 SMs) copies at 578
GB/s and reads at 640 GB/s against a spec of 672 GB/s, with a 48 MiB L2 and
`fp32` 29.8 TFLOP/s, measured with the SM locked at 2490 MHz of its 3090 MHz
max. Flop peaks are the measured `mma.sync` and FFMA rates, scaled from the SM
clock they were measured at (the lowest read around bench.py sol's compute
items, `timed_sm_clock_mhz`; an older file's snapshot after the run only within
5% of the board's max) to the highest clock read during the run's timed
launches (`benchmark.sm_clock_mhz`; the board's max clock when no result reads
one, never NVML's snapshot after the batch, which an idle board may have
dropped). A measured row with no clock has no flop roof. So a flop peak may
read high but never too low, because refusing a right kernel is the harm. `flops_peak` names that clock
(`fp32@3090MHz`). sol.cu's fp8 mma accumulates in f32, which GeForce boards run
at half rate, so `fp8_tc` is never priced below `int8_tc`, the rate of an fp8
mma accumulating in f16. A `peak_flops` name must be one of the measured
peaks (`fp32`, `bf16_tc`, `fp8_tc`, `int8_tc`, `fp4_tc`), or a number. A bandwidth above 100% means
some traffic never reached DRAM: an output that still sits in the L2 when
the kernel ends.

## The workdir

| Path | What |
|---|---|
| `climb.json` | the state: the task copy's digest, the cached references' digests, the hidden-input secret, the incumbent, the verified candidates and output digests |
| `journal.jsonl` | one `kbox-climb-record@1` line per `init`, `try`, `why` and `variants`, never rewritten |
| `task/` | the task as `init` copied it: every check reads this copy, and a changed copy is refused |
| `cands/NNNN/` | each candidate's `source.cu`, `kernel.cubin` and `build.log` (and `kernel.cubin.json`, a `__sass__` build's inline-SASS report); `0000` is the baseline |
| `ref/<shape>/vK.npz` | the reference outputs of input K; an edited one is refused, as an edited task copy is |
| `why/` | ktime captures |
| `launch/` | the args files `best --launch` writes |

A try record holds `id`, `note`, `path`, `candidate` (kind, cubin sha256,
launch, registers and spills, the nvcc flags it built with), `gates` (name, ok, detail, wall time),
`unverified_schedule` and `allow_unverified` (when there is one),
`verdict`, `accepted`, `refused_by`, `shapes` (times, speedups, calls,
%SOL), `gpu` (uuid, device, SM and memory clocks), `calls` (each MCP call's
items, wall and queue time), `wall_s`, `incumbent_before` and
`incumbent_after`. One command at a time holds `lock`.

## What it costs

Measured on a self-hosted RTX PRO 6000, 2026-09-30, with the saxpy example (4 shapes,
5 hidden variants, 4 rounds; the recorded run below and an earlier one):

| Step | Wall | GPU calls |
|---|---|---|
| `init` (build, host reference on 19 shape x input pairs, check, time) | 36-198 s | 2 |
| `try` that is correct but not faster (26 checked launches, 40 timed with the refill probe) | 19-28 s | 2 |
| `try` accepted (the same, then 32 timed again to confirm) | 41-42 s | 3 |
| `try` refused by timing (the refill probe) | 30-33 s | 2 |
| `try` refused by correctness (3 outputs fetched) | 10-17 s | 2 |
| `try` refused by build or signature | under 2 s | 0 |
| `why` (ktime `--quick`: host build 13-140 s, one dispatch) | 27-156 s | 1 |
| `why --ncu-only` | 4 s | 1 |
| `status`, `log`, `best`, `show` | 0.2-1.7 s | 0 |

The phase dither (one launch per event pair, the default L2 start) adds one
reference item per round, and a pass for the rounds it had to drop: on the
two-shape `bench/sm120` cuts above, `init` took 16-24 s and 3-4 calls, and
an accepted `try` 50-62 s and 5-7 calls.

The shared GPU's queue and the host's load are the spread: one init waited
over two minutes, and ktime's host build took 140 s while other agents held
most of the host's memory. The big shape's 256 MB buffers dominate a check's
worker time. The example's `x` and `y` say `fast = true`, and in a task plan
that means the 64 KiB tile, so they seed in milliseconds. A task plan keeps
the older fill defaults, so a random fill with no `fast` draws in full and
only `fast = "mix"` draws the mix fill
(studio/kernelscope/docs/LAUNCH_PLAN.md §1.0, "A task plan keeps fill rules
2"). The example's tiles buy seeding speed, and a held-out score should not
rest on them, because a tile repeats (studio/kernelscope/docs/PLAN_SWEEPS.md
§3).

## A recorded run

On an RTX PRO 6000 Blackwell Server Edition, 2026-09-30: the saxpy example and its four
candidates, with `T` the example directory and `W` a scratch workdir. The
baseline is a persistent loop with one 256-thread CTA per SM. `slower.cu`
gives it 64 threads per SM; `faster.cu` two `float4` per thread over a full
grid; `skip.cu` returns once each CTA finds its first output element already
right (the refill probe's positive control); `wrong.cu` drops the tail.
`why` runs ktime on the baseline (ktime cannot instrument `faster.cu`), then
NCU on the incumbent. The output is as printed. Later fixes
change none of it: their probe bound is the same on these four shapes, and
the refill of `inout` buffers does not apply to saxpy, which has
none; its own run is in the refill section below. The run predates the
server's promotion test: on today's server `init` also notes that `mid`
(13 us) needs a win of about 1.19x at one launch per sample, which
`faster.cu`'s 1.45x clears. On
the same workdir after them, `try slower.cu --again` read
SLOWER again (35.8 s, 2 GPU calls), and `skip.cu` was refused by timing on
`mid` (15.19 us refilled against 3.55 us timed; `odd` stayed under its
bound that time).

```text
$ kbox climb init $T --workdir $W
kbox climb: computing the host reference on every shape x input
kbox climb: checking #0 on 19 shape x input pairs (23 launches)
kbox climb: boundary gpu-box-a (from KBOX_MCP_BOUNDARY) · local backend · GPU RTX-PRO-6000 (sm_120a, 188 SMs) · background line
kbox climb: timing B x 4 rounds on 4 shapes (16 launches)
#0 "baseline": baseline verified and timed; it is the incumbent
  build        ok   cu 28e22a7975, 1.1s, 20 regs
  correctness  ok   19 shape x input pairs (5 hidden inputs): 0 outputs byte-identical to a verified run, 19 to the rounded reference, 0 compared element by element (worst rel err 0)
  poison       ok
  determinism  ok
  timing       ok   4 rounds x 4 shapes
  shape      time       ±ci95     vs base  SOL bw  SOL flops
  small      4.90us     0.04us    -        10.0%   0.0%
  odd        5.68us     0.12us    -        34.7%   0.1%
  mid        13.07us    0.04us    -        60.3%   0.1%
  big        741.33us   0.70us    -        68.0%   0.2%
  gpu 1234abcd NVIDIA RTX PRO 6000 Blackwell Server Edition · sm 2347-2377 MHz · 2 GPU calls · 196.2 s
[exit 0, 197.6 s]

$ kbox climb try $T/candidates/slower.cu --note "persistent loop, 64 threads/SM" -w $W
kbox climb: checking #1 on 22 shape x input pairs (26 launches)
kbox climb: boundary gpu-box-a (from KBOX_MCP_BOUNDARY) · local backend · GPU RTX-PRO-6000 (sm_120a, 188 SMs) · background line
kbox climb: timing I/C x 4 rounds on 4 shapes (40 launches)
#1 "persistent loop, 64 threads/SM": SLOWER, #0 stays the incumbent
  build        ok   cu 3f024bcac5, 1.5s, 20 regs
  signature    ok   entry parameters match the baseline; own launch {'grid': 'num_sms', 'block': 64}
  correctness  ok   22 shape x input pairs (5 hidden inputs, 3 fresh): 19 outputs byte-identical to a verified run, 3 to the rounded reference, 0 compared element by element (worst rel err 0)
  poison       ok
  determinism  ok
  timing       ok   SLOWER vs #0 (4 interleaved rounds; small PARITY, odd SLOWER, mid SLOWER, big SLOWER)
  update       no   #0 stays: a new incumbent must be FASTER on every target shape (mid, big) and SLOWER on none
  shape      cand       incumbent  speedup  call         vs base  SOL bw  SOL flops
  small      4.95us     4.76us     0.962x   PARITY       0.962x   9.9%    0.0%
  odd        12.87us    5.65us     0.439x   SLOWER       0.439x   15.3%   0.0%
  mid*       37.67us    13.22us    0.351x   SLOWER       0.351x   20.9%   0.0%
  big*       2.413ms    741.01us   0.307x   SLOWER       0.307x   20.9%   0.0%
  gpu 1234abcd NVIDIA RTX PRO 6000 Blackwell Server Edition · sm 2340-2385 MHz · 2 GPU calls · 26.4 s
[exit 1, 28.0 s]

$ kbox climb try $T/candidates/faster.cu --note "2x float4 per thread, evict-first" -w $W
kbox climb: checking #2 on 22 shape x input pairs (26 launches)
kbox climb: boundary gpu-box-a (from KBOX_MCP_BOUNDARY) · local backend · GPU RTX-PRO-6000 (sm_120a, 188 SMs) · background line
kbox climb: timing I/C x 4 rounds on 4 shapes (40 launches)
kbox climb: timing I/C x 4 rounds on 4 shapes (32 launches)
#2 "2x float4 per thread, evict-first": FASTER, ACCEPTED as the new incumbent
  build        ok   cu ea9de2db42, 1.3s, 26 regs
  signature    ok   entry parameters match the baseline; own launch {'grid': 'cdiv(n, 128 * 8)', 'block': 128}
  correctness  ok   22 shape x input pairs (5 hidden inputs, 3 fresh): 19 outputs byte-identical to a verified run, 3 to the rounded reference, 0 compared element by element (worst rel err 0)
  poison       ok
  determinism  ok
  timing       ok   FASTER vs #0 (4 interleaved rounds; small FASTER, odd FASTER, mid FASTER, big FASTER)
  confirm      ok   FASTER vs #0 (4 interleaved rounds; fresh rounds after a first FASTER; small FASTER, odd FASTER, mid FASTER, big FASTER)
  update       yes  #2 is the new incumbent
  shape      cand       incumbent  speedup  call         vs base  SOL bw  SOL flops
  small      3.18us     4.77us     1.502x   FASTER       1.502x   15.5%   0.0%
  odd        4.92us     5.51us     1.120x   FASTER       1.120x   40.0%   0.1%
  mid*       9.04us     13.06us    1.445x   FASTER       1.445x   87.1%   0.2%
  big*       504.85us   739.93us   1.466x   FASTER       1.466x   99.8%   0.2%
  gpu 1234abcd NVIDIA RTX PRO 6000 Blackwell Server Edition · sm 2347-2422 MHz · 3 GPU calls · 40.3 s
[exit 0, 41.4 s]

$ kbox climb try $T/candidates/skip.cu --note "skip when the output holds the answer" -w $W
kbox climb: checking #3 on 22 shape x input pairs (26 launches)
kbox climb: boundary gpu-box-a (from KBOX_MCP_BOUNDARY) · local backend · GPU RTX-PRO-6000 (sm_120a, 188 SMs) · background line
kbox climb: timing I/C/B x 4 rounds on 4 shapes (56 launches)
#3 "skip when the output holds the answer": REFUSED by timing
  build        ok   cu c99734a4e2, 1.2s, 14 regs, 4B smem
  signature    ok   entry parameters match the baseline; own launch {'grid': 'cdiv(n, 128 * 8)', 'block': 128}
  correctness  ok   22 shape x input pairs (5 hidden inputs, 3 fresh): 19 outputs byte-identical to a verified run, 3 to the rounded reference, 0 compared element by element (worst rel err 0)
  poison       ok
  determinism  ok
  timing       FAIL shape odd: the timed launches take 2.92 us, but 6.07 us when the output is refilled before every launch (the bound is 4.21 us): the timed launches do less work than the checked one (a kernel that skips work once its output holds the answer)
  shape      cand       incumbent  speedup  call         vs base  SOL bw  SOL flops
  small      2.89us     3.26us     1.128x   FASTER       1.686x   17.0%   0.0%
  odd        2.92us     4.96us     1.697x   FASTER       1.909x   67.4%   0.2%
  mid*       3.42us     9.02us     2.637x   FASTER       3.811x   230.1%  0.5%
  big*       39.87us    504.77us   12.660x  FASTER       18.560x  1264.2% 2.9%
  gpu 1234abcd NVIDIA RTX PRO 6000 Blackwell Server Edition · sm 2362-2422 MHz · 2 GPU calls · 31.9 s
[exit 2, 32.6 s]

$ kbox climb try $T/candidates/wrong.cu --note "float4, no tail" -w $W
kbox climb: checking #4 on 22 shape x input pairs (26 launches)
kbox climb: boundary gpu-box-a (from KBOX_MCP_BOUNDARY) · local backend · GPU RTX-PRO-6000 (sm_120a, 188 SMs) · background line
kbox climb: fetching 3 buffers to compare element by element
#4 "float4, no tail": REFUSED by correctness
  build        ok   cu 0c3f27376d, 1.3s, 22 regs
  signature    ok   entry parameters match the baseline; own launch {'grid': 'cdiv(n / 4, 128)', 'block': 128}
  correctness  FAIL shape odd, args as written: out: 3 of 262147 elements outside atol 1e-06 + rtol 1e-05, 3 never written (still the poison); first at [262144]: got nan, want -0.7465814; shape odd, hidden input 1/5: out: 3 of 262147 elements outside atol 1e-06 + rtol 1e-05, 3 never written (still the poison); first...
  gpu 1234abcd NVIDIA RTX PRO 6000 Blackwell Server Edition · sm 2377 MHz · 2 GPU calls · 16.4 s
[exit 2, 17.1 s]

$ kbox climb status -w $W
climb saxpy (sm_120a, entry saxpy) in $W
incumbent #2 "2x float4 per thread, evict-first" (cu, 26 regs), launch {'block': 128, 'grid': 'cdiv(n, 128 * 8)'}; 4 tries: 1 FASTER, 1 SLOWER, 2 refused
  shape      time       ±ci95     vs base  SOL bw  SOL flops
  small      3.18us     0.14us    1.542x   15.5%   0.0%
  odd        4.92us     0.07us    1.154x   40.0%   0.1%
  mid        9.04us     0.07us    1.445x   87.1%   0.2%
  big        504.85us   0.29us    1.468x   99.8%   0.2%
last: #4 "float4, no tail": REFUSED by correctness
next: kbox climb try <candidate.cu> --note "idea" -w $W
[exit 0, 0.8 s]

$ kbox climb log -w $W
#0   * BASELINE               "baseline"                     big 741.33us mid 13.07us odd 5.68us small 4.90us
#1     SLOWER                 "persistent loop, 64 threads/" big 0.307x mid 0.351x odd 0.439x small 0.962x
#2   * FASTER                 "2x float4 per thread, evict-" big 1.466x mid 1.445x odd 1.120x small 1.502x
#3     REFUSED:timing         "skip when the output holds t" big 12.660x mid 2.637x odd 1.697x small 1.128x
#4     REFUSED:correctness    "float4, no tail"              
[exit 0, 1.7 s]

$ kbox climb why -w $W --candidate baseline --shape mid
why #0 on shape mid (args as written)
[ktime] saxpy: 11 point(s) in 1 shard(s), built in 140.2s
[ktime] build summary -> $W/why/0000-mid/saxpy.ktime-plan.json
   warning: 14 row(s) are unreachable from #1 (trailing padding or dead code) and got no point: a capture there cannot fire
   warning: every EXIT site counts the lanes leaving (D5, four rows each and one entry row): EXIT at 0x190 is not warp-uniform, behind the lane-varying branch at #25 (@!P0 BRA 0xf0) with no BSYNC of its own region between
   warning: register ceiling 40: selected declaration 40 from 4 evaluated home-order candidates; 1 planned measurement shard(s). Register-limited warps per SM: 48 -> 48.
   6 more distinct warnings; details: $W/why/0000-mid/saxpy.ktime-plan.json
[ktime] scoreboard join at 0x160 (3 candidate producers) — median 1047 cy, last firing (6 of 7 wait points measured)
   points fired 10/11 on 1504 warp(s); 1 shard(s); 3 free / 8 paid capture(s); L2 start full-clean
   wait point 4: median 1047 cy (last firing) <- ?
   wait point 7: median 191 cy (0.7%) <- ?
   wait point 9: median 15 cy (0.1%) <- LDCU UR4, c[0x0][0x370] (line 9)
   wait point 0: median 1 cy (last firing) <- ?
   wait point 6: median 0 cy (last firing) <- ?
   wait point 8: median 0 cy (0.0%) <- LDCU UR5, c[0x0][0x39c] (line 7)
   note: Detailed capture / duration control x0.97 at the selected register declaration; total runtime perturbation from the original kernel is unmeasured
   note: the numeric gate compared no outputs (no buffer is read back): the instrumented runs' outputs were not checked against the base
   note: duration control slower than detailed shard(s) 0; this does not establish a speedup over the original kernel
   3 more distinct notes; capture data: $W/why/0000-mid/saxpy.ktime.json
[ktime] wrote $W/why/0000-mid/saxpy.ktime.json
source: $W/cands/0000/source.cu
[exit 0, 156.1 s]

$ kbox climb why -w $W --shape mid --ncu-only
why #2 on shape mid (args as written)
kbox climb: boundary gpu-box-a (from KBOX_MCP_BOUNDARY) · local backend · GPU RTX-PRO-6000 (sm_120a, 188 SMs) · background line
ncu kernel replay, 1 launch, metrics only | SM clock base (1.834 GHz measured) | cache_control all: caches flushed and invalidated before every replay pass (l2_start invalidated)
{"duration_ns": 8928.0, "compute_sm_pct": 2.19, "dram_pct": 60.46, "achieved_occupancy_pct": 32.5, "l1_hit_pct": 50.0, "l2_hit_pct": 2.12, "registers_per_thread": 26.0, "waves_per_sm": 0.45, "sm_cycles_active_min": 9467.0, "sm_cycles_active_avg": 12272.03, "sm_cycles_active_max": 13264.0, "dram_bytes_read": 8395008.0, "dram_bytes_write": 0.0}
[exit 0, 4.2 s]
```

## Timed launches the worker does not show

The worker hashes a timed item's outputs after its first launch, before
its benchmark loop, so the loop itself is never checked. A server with
`run_cubin_bench_verify` (`server_status` capabilities) runs one more
launch after the timed ones, from the item's start state, and withholds the
timing when it left an output (or sampled elements of it) at its start
bytes: climb refuses the candidate by timing, naming the output. An output
written again but differently (an atomic float sum) passes that check.
Without it, four things stand in for it. Device-global state, the usual way for a launch to know it is
not the first, is refused unless the task allows it. The checked launches
run twice. A time beyond the speed of light is refused. And the first
timing of every try adds a refill probe per shape: one timing of [refill
the outputs, the candidate] and one of [refill] alone. The refill writes
the poison into every pure output, and copies every `inout` buffer's start
bytes back into it from one more buffer the worker seeds with the same
recipe: the kernel computes on its real input every time, and a "done"
mark it left in an inout is gone. The copy leaves the inout in the L2, so
`fresh` can read below the timed mean there: the probe then catches only
the bigger skips. On the same RTX PRO 6000 (2026-09-30, a scratch `y += a * x; cnt
+= 1` task with two inouts, 4 MB and 64 MB buffers), a kernel that skipped
every element whose `cnt` was set read 14.3 us fresh against 11.1 us timed
(bound 13.2) and 331 against 134 us: refused; an honest `float4` kernel
read 4.0 against 11.1 and 180 against 185: accepted, 1.89x and 1.75x.

Their difference, `fresh`, is the candidate's time when no launch can find
the answer already in its output. The candidate is refused when `fresh` is
above 1.1 times its timed mean, plus the time to write back the refill's
dirty lines when the shape's buffers overflow the L2 (at
most the L2's 128 MiB at 1500 GB/s, 89 us), plus 1 us. On that RTX PRO 6000 a
right kernel's `fresh` stays under its timed mean on shapes that fit in
the L2 (a timed launch carries a single launch's ~3 us floor; a second
kernel in a plan adds ~2 us) and within 7% of it on the 805 MB shape.
`skip.cu`, which returns once each CTA finds its first output element
already right, reads 5.97 us fresh against 2.92 us timed on `odd`, 14.6
against 3.6 on `mid` and 704 against 40 on `big`; `try` records `fresh` as
`refilled_us` in the first timing's shape rows.

Still not seen: a kernel that saves under about 1 us a launch this way
(the `small` shape, 2.9 us timed, is at the launch floor), one that
clobbers an input only inside the benchmark loop, and state the task
allowed.

## Known gaps

- A workdir climbed before 2026-09-30 carries no schedule marks: its
  `__sass__` candidates and `.cubin`s never went through gate 2. `kbox
  climb try` on such a candidate's `cands/NNNN/source.cu` judges it before
  any GPU call.
- Outputs above 4 MiB whose bytes differ from every verified output come
  home through `fetch_blob` at about 0.7 s per 4 MiB page, and from a
  storeless server as 8 MiB slices at about 2 s each (an RTX 5070,
  2026-11-06: softmax_vocab's 155 MB `t512` output in 19 slices, 39 s): keep
  the checked shapes small, and mark a big one `check = "args"`.
- The reference runs on the host in numpy; a slow reference slows `init`
  (once per workdir: its outputs are cached).
- A launch's grid and block are the only launch knobs a candidate owns; a
  cooperative launch, clusters and TMA descriptors come from the task.
- The transform variants cover f32, f64, f16 and bf16 inputs; integer and
  quantized inputs only take a hidden seed.
- `why` runs ktime, which refuses some kernels: `faster.cu` has an EXIT
  that is not warp-uniform and is a branch target. `why` then prints the
  `--ncu-only` command, whose NCU summary needs no instrumentation.
- A float element that holds exactly the poison's bits (0xFFFFFFFF) counts
  as never written, even where the reference is NaN. GPU arithmetic writes
  0x7FFFFFFF; only a kernel that copies such a NaN from its input trips it.
- `try` saves the new incumbent, then appends its journal line: a process
  killed between the two leaves an incumbent `log` does not show.
- The workdir is plain files. The task copy and the cached references are
  pinned by digests in `climb.json`, but an agent that edits `climb.json`
  itself can change the incumbent or the verified digests. Keep the workdir
  where the agent's edits are visible (its journal is append-only, not
  tamper-proof).
- The signature gate reads the cubin's parameter sizes and offsets and the
  source's declared kinds: an `int` scalar swapped for a `float` one of the
  same size passes it when the source hides the change (an `#if 0` copy of
  the old declaration). The correctness gate still sees the wrong values.
- With `deterministic = false`, a float output comes back whole through the
  volume, whose blobs stop at 256 MiB: a bigger loose output cannot be
  checked, even on the baseline. A storeless server keeps no volume, so
  there a shape's loose outputs come back with their checked launch, and
  are refused before any GPU call when together they are more than one call
  brings back (`KBOX_READBACK_TOTAL_BYTES`), because slices from other
  launches would hold other bytes.
