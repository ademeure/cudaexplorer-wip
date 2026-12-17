# Slow plans: what makes a call slow, and the fast form of each

A call to a kernel should cost a few seconds. Four plan choices can make one cost far more without
changing the kernel: drawing big random buffers on a CPU, timing many points one call at a time,
building kernels a run never launches, and paying a call's fixed cost more often than needed. On a
billed GPU, such as a Modal container, the costliest are those that keep the GPU waiting, so this page
gives them first. `help {topic: "speed"}` gives the same list to an agent, and the plan check refuses
the slow fills by itself (§3).

## 1. What a call costs

Measured on an idle GPU, so a busy queue adds its wait to each call:

- One `run` costs about 2.5 s, and a build (`propose_version`) about 7 s (`help {topic: "loop"}`).
- One KernelBox `run_cubin_batch` cost 1.4 to 2.2 s, and 42 arms in one call cost 16 s, on an RTX PRO
  6000.

Most of a small call is its fixed cost, so work that fits in one call should go in one call.

## 2. Where a fill's bytes are made

A fill is a recipe, and where its bytes are made decides what waits for them
([LAUNCH_PLAN.md](LAUNCH_PLAN.md) "Where a fill's bytes are made" lists every route):

- **On the GPU.** `zero`, `constant`, `bits`, a wrapped `seq` or `linspace`, and a `randn` or `randbytes`
  tile cost the GPU a fill or a copy, from 1 MiB up and within the limits listed there.
- **On the GPU worker's CPU, while the worker holds the GPU.** Every other recipe, the default random
  fills among them: the KernelBox worker expands it into host bytes and copies them into buffers already
  on the GPU (`kernelbox/_run_repeat.py`, `_apply_output_seeds`), so a billed container is paid for
  the whole draw. A warm worker keeps a recipe of 1 GiB or less that carries a digest in its 1 GiB byte
  cache, and a later Run there copies it instead.
- **On the serve, before the dispatch.** The serve streams every recipe once when it evaluates the plan,
  to hash it, and remembers the hashes of up to 64 recipes of 16 MiB or more. It builds `ones`, `rand`,
  `perm`, `randint` and `offsets` itself and ships them as data, except in a task, whose plan-args bridge
  sends them all to the worker as recipes (the worker then writes `ones` and `offsets` on the GPU), and
  in a capture verb on the command line, which sends `rand` as one. It also composes the members of a
  pack group into one buffer of literal bytes and ships that.

## 3. Fills the plan check refuses, and their fast forms

The forms of one fill differ in draw rate by up to two orders of magnitude, and the check refuses a
plan for a form that is slow by construction. A fill matches when its buffer is at least what a CPU
draws in 2 s at its form's rate in the table below, rounded up to a whole MiB (to a tenth of a GiB from
1 GiB) as the table's third column shows, and its form has another at least twice as fast at the job's
rates. The plan is then refused before anything runs. Once a fill refuses the plan, neither it nor any
fill the check reads after it is drawn or hashed, so the draw-time checks of a later buffer (such as a
quantized layout, randn's std and mean, a carried digest, or the build of a fill KernelScope makes)
wait until the slow buffers are fixed or allowed. The refusal gives two sentences for each such buffer:
who draws it, how fast and from which size the check refuses it, then the faster form. The second
ends ", or set `allow_slow = true` in the plan, which turns this refusal into a warning.": the
evaluation's notes then carry the same sentences, and the plan's other checks still run, so one of them
can still refuse it. A program plan
([LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.9) takes `allow_slow = true` at its top as well, and writes it into
each step's plan. A `[task]` plan is never refused for this, only warned, and a fill that carries a
`digest` is left alone, because both keep the bytes their results were earned on.

The evaluation raises code `slow_plan` at stage `contract`, and each caller wraps it in its own words. A
`run` answers `plan_unevaluated`, with the sentences in its `error` and `slow_plan` in `eval.code`.
Saving the plan answers `plan_broken`, with the same `eval`. The command line raises a `PlanFileError`
whose words are the plan's path, `contract:` and the sentences. In a `sweep` a point the check refuses is
a `refused` row of code `plan_unevaluated`, whose error is cut at 400 characters (a `run` of that point
gives the whole refusal), while the other points still run.

The check reads only the point an evaluation runs, so a slow `big` shape does not stop a run of the small
default shape. A run of any shape evaluates the default shape first, though, so a slow default stops
every shape until it is fixed or the plan sets `allow_slow`. An evaluation saved before this check
existed is used as it stands until the plan is evaluated again, which an edit makes it do, and the check
then refuses that save with `plan_broken`. Code: `plan_slow.py`, called from
`plan_resolve._bind_fill_table` and, for a fill the worker draws from a bare recipe,
`plan_resolve._bind_worker_recipe`.

The patterns, the ones that hold a billed GPU first:

1. **A quantized fill drawn in full**, its default unless it says `fast = true`. The GPU worker's CPU
   draws it while the worker holds the GPU. `fast = true` draws whole chunks of rows in full (a block-row
   of an e4m3 fill, which is its `block` rows, and 64 rows of the others) until they reach 64 KiB, as one
   tile, and fills the rest of the buffer with rotated copies of it, so the bytes change and the values
   repeat with the tile; the scale half of a pair draws the scales of the code half's tile rows, and
   `e4m3_uniform` draws a 64 KiB tile of elements. On the two halves of a
   code/scale pair it moves whole rows and whole scale groups, so the weights still decode exactly as the
   format says; give both halves `fast = true` and the same `pair`. A buffer that one tile covers gains
   nothing from it, and the check refuses a full draw only from where the tile makes it at least twice as
   fast. For most layouts that is below the table's size, but rows so wide that the tile passes about
   half of that size are refused only from about twice the tile, and the sentence names that size. The
   AWQ triple (`u4_awq` and its scales and zeros) has no fast form, so the check leaves it alone.

   ```toml
   w  = { fill = "e4m3_randn",        n = 16777216, cols = 4096, pair = 1, fast = true }  # 4096 x 4096 codes
   sw = { fill = "e4m3_randn_scales", n = 1024,     cols = 4096, pair = 1, fast = true }  # 32 x 32 block scales
   ```

2. **`randn` or `randbytes` drawn in full**, which a plan asks for with `fast = false`, and a `[task]`
   plan gets when it gives no `fast`. The GPU worker's CPU draws it while the worker holds the GPU.
   Outside a `[task]` plan, `randn`, `rand` and `randbytes` draw the mix fill, at memory speed, when `fast`
   is absent or `true` and the fill carries no `digest`; the bytes then change. In a `[task]` plan
   `fast = true` draws the 64 KiB tile, whose rate the table lacks, so the check leaves it alone, and only
   `fast = "mix"` draws the mix fill.

   ```toml
   x = { fill = "randn", n = 16777216, std = 0.02 }      # the mix fill
   ```

3. **A quantized fill drawn as its tile and still slow.** The worker's CPU draws it as in 1. Its faster
   form is `fill = "randbytes"` with `fast = "mix"` (the mix fill in any plan), for a u8 buffer whose
   values do not matter, as when timing a kernel whose
   speed does not depend on them. Any byte value can then appear, an e4m3 NaN code included, and KernelBox
   on a local GPU whose start-up check passed makes a `randbytes` mix fill of 32 MiB or more on the GPU
   when its byte cache does not already hold it. At the rates below no tile is refused under the 4 GiB
   generated-fill cap (`KSCOPE_MAX_GEN_BUF_BYTES`), which refuses a bigger fill first, and the job drew
   no tile at under half the `randbytes` mix fill's rate, so this pattern matches nothing today.

4. **`rand` drawn in full**, with `fast = false`. CUDA Explorer (the serve, or the command line) draws it
   before the dispatch and ships it as data, so no GPU waits for the draw, but it holds it to 64 Mi
   elements, below the size the check refuses from. In a task's plan-args bridge and in a capture verb
   it is a recipe, which the worker's CPU draws as in 1, and which the check refuses in a capture verb
   and only warns of in a task.

| Fill and form | Rate | Refused from | Faster form, and the job's speed-up at 64 MiB |
|---|---|---|---|
| `q2_randn` in full | 5.0 MiB/s | 10 MiB | `fast = true`, 459 times |
| `nvfp4_randn` in full | 18 MiB/s | 36 MiB | `fast = true`, 162 times |
| `e2m1_randn` in full | 19 MiB/s | 39 MiB | `fast = true`, 199 times |
| `e4m3_f32_randn` in full | 59 MiB/s | 118 MiB | `fast = true`, 103 times |
| `e4m3_randn` in full | 79 MiB/s | 159 MiB | `fast = true`, 63 times |
| `e4m3_uniform` in full | 315 MiB/s | 631 MiB | `fast = true`, 11 times |
| `randn` bf16 in full | 286 MiB/s | 573 MiB | the mix fill, 17 times |
| `randn` f32 in full | 318 MiB/s | 637 MiB | the mix fill, 11 times |
| `randbytes` in full | 286 MiB/s | 573 MiB | the mix fill, 11 times |
| `rand` f32 in full | 602 MiB/s | 1.2 GiB | the mix fill, 6 times |
| a quantized tile (pattern 3) | 2.2 to 5.9 GiB/s | 4.5 GiB and up | `randbytes`, 0.5 to 1.2 times, so none |

A fill, form or element type the table lacks (the scale halves, `ue8m0`, `e5m2`, an f16 `randn`, a tile
of another size) matches nothing. Each rate is the higher of the measurement in §6 and the rate the docs
gave before it, so a busy machine never makes the check refuse a smaller buffer than it should, while
the speed-up a sentence names comes from the job's rates alone, so none promises more than the job saw.

## 4. Time every point in one call

`run {name, function, bench: true}` times one point in one GPU dispatch, and every call pays the fixed
cost of §1, on a billed GPU as well. When the plan's `[shapes]` or `[sweep]` declares the points, one
`sweep` call times them all: it compiles nothing, and it sends every point to the GPU in one dispatch
while they fit KernelBox's limits (64 items, [PLAN_SWEEPS.md](PLAN_SWEEPS.md) §1). On a public serve a
sweep is that one dispatch or nothing: at most 16 points, or 8 with a compare, and a point joins the
others' dispatch only while their inputs fit and their readback stays within 32 MiB
(`sweep_ops._chunks`), so points with big readbacks need a dispatch each, which a public serve refuses.
A private serve splits a bigger sweep into several dispatches of the one call. A sweep times its points
with `bench: true`, or with `compare: true` alone. It takes a run's `plan`, `patch_id`, `compare`, `ref`,
`bench`, `gpu_type` and `repeat`, but no `version_id` or `phased_timing`, and it takes its reference from
its request alone, so a plan's `ref` and `ref_launch` do not reach it. A timed `run` of a plan that
declares 2 or more points says in its notes that a run per point pays a call's fixed cost each time,
and points to `help {topic: "speed"}` for when one `sweep` call times them together.

```toml
[dims]
M = 256
K = 4096

[shapes]
small = { M = 256 }
big = { M = 4096 }

[sweep]
product = { M = [512, 1024, 2048] }   # generated points join the declared shapes
```

Then `sweep {name, function, gpu_type, bench: true}` times every point, and
`sweep {name, function, gpu_type, bench: true, points: ["big"]}` times a subset. A sweep runs one
cubin, so it cannot vary a C++ `[defines]` value. It can vary a dim, a
shape and a `[sass_defines]` value (`help {topic: "defines"}`).

## 5. Build only the kernels a run needs

A build compiles every `__global__` in its source file into one cubin, and no key narrows it, so a file
of six kernels costs six kernels' compile on every build even when the run launches one. Put the kernel
under experiment in a file of its own. When the file must stay whole,
`propose_version {split: {verify_kernels: ["<symbol>"]}}` checks only that kernel's split, which took a
build of the 11-kernel layernorm_backward.cu from 11.6 s to 8.1 s ([LIVE_LOOP.md](LIVE_LOOP.md)), but
the compile itself still covers every kernel. An unchanged build usually replays from its memo without
running nvcc (`serve/buildmemo.py` says when it cannot).

## 6. Where the rates come from

One measurement job timed every fill form at 64 MiB on a Linux server's CPU, through
`kerneltools.seed_patterns.iter_pattern_bytes`, the generator the worker's CPU draws with, and took each
form's best of up to three runs. (The serve hashes some full draws, such as a `randn` or
`randbytes` with `fast = false`, or with no `fast` in a `[task]` plan, and no `wrap` or `randn` keys,
through its own NumPy chunks instead, `plan_eval._legacy_fill_chunks`, whose rate the job did not
time.) `plan_slow._MEASURED_MB_S` keeps its
numbers beside the docs' own. The docs gave these rates before it: about 50 MB/s for `e4m3_randn` and
5 MB/s for `q2_randn` drawn in full ([SEED_PATTERNS.md](../../kernelbox/docs/SEED_PATTERNS.md#fast-fills) "Fast fills"), 0.1 to 0.3 GB/s for a full draw, and 5 to 10 GB/s for the mix fill
([LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1), and the table takes the top of each range. The job measured the mix
fill at 2.6 to 3.8 GB/s, which is why the speed-ups come from the job's rates.
