# Experiments in CUDA Explorer

These are small experiments to try in the IDE. Change something, press **Build**, and
click a source line to see the instructions it became. Building and inspecting needs no
GPU, so a [CPU-only setup](local.md#build-and-inspect-kernels-on-linux) can do all of it.
**Run** checks the output against a CUDA reference on a GPU, which costs money on Modal.
In an inline SASS example, the reference is the code in the `else` block.

## What a new workspace holds

A new workspace starts with up to eighteen examples. Each one opens with a comment that
says what to try. An example written for a newer GPU than yours is left out. On your own
Linux machine, `local.py` starts with one of them. Add `--demos` for all.

| Kernel | What it shows | Oldest GPU |
| --- | --- | --- |
| `demo_saxpy_fma` | Two rounded instructions against one fused multiply-add. Opens first. | `sm_80` |
| `base_sass` | One SASS instruction at a time on edge cases such as `-0`, `inf` and `nan` | `sm_90` |
| `demo_scoreboards` | Every control word written by hand: stalls, scoreboards and waits | `sm_80` |
| `demo_registers` | Register banks, an aligned group of four, operand reuse and last use | `sm_80` |
| `base_microbenchmark` | Time one instruction with the SM clock, in a template you change | `sm_80` |
| `base_multifile` | Two `.cu` files and a shared header in the SASS line info | any |
| `demo_inline_sass` | Inline SASS basics on a small matrix multiply, chapter by chapter. Follow a tile through the register banks. | `sm_90` |
| `demo_softmax_rows` | A row softmax that refines one reciprocal per row with two fused operations | `sm_80` |
| `demo_crash_hang_debug` | A histogram that faults and a grid-wide reduction that hangs, captured and found | any |
| `demo_sass_editor` | Reorder the additions in a compiled row sum, then go back with History | `sm_100` |
| `demo_cuda_sass_trace` | A cross-entropy loss that returns `inf`, found with a CUDA trace and a SASS trace | any |
| `demo_warp_timeline` | Where each warp of a decode attention kernel waits, such as between a load and its use | any |
| `demo_raw_sass` | A hand-written 128-bit instruction word and the warnings it gets. Build only. | `sm_120` |
| `demo_pipes_perf` | Exponentials moved between `MUFU.EX2` and the FMA pipes, timed for each split | any |
| `demo_plans_timing` | Launch plans and timing for a memory-bound RMSNorm. Opens first on Turing. | any |
| `demo_tensor_core_profiling` | A tensor core tile against scalar multiply-adds, with profiling | `sm_80` |
| `demo_tma_ring_timeline` | Tile transfers overlapping the math of the previous tile, in a warp timeline | `sm_90` |
| `demo_triton_dsl` | A Triton kernel's imported binary, for inspection | `sm_103a`, `sm_120a` |

**New kernel** offers many more, and fresh copies of these. Which ones you see depends
on the [installation target](modal.md#which-examples-will-i-see).

## See two roundings become one

Open [demo_saxpy_fma](../studio/kernelscope/demos/starting/saxpy_fma/saxpy_fma.cu). Its
`FMUL` rounds the product before the `FADD` sees it, while the reference uses `fmaf` and
rounds once. Run it and look at the largest difference in `y`. A comparison can pass
within its tolerance even when some elements differ.

Now delete those two rows, uncomment the `FFMA`, and build and run again with the same
[inputs and tolerances](../studio/kernelscope/demos/starting/saxpy_fma/saxpy.toml). In one
L4 run the largest absolute difference was about 4.77 × 10⁻⁷ with two instructions. After
the change, all 65,536 outputs matched the reference exactly. Your inputs may give a
different maximum.

The rows end in `.FTZ` because builds use fast math, which flushes denormal inputs to
zero. The reference is compiled with the same flags, so both treat denormals alike.

## Read a scoreboard

In [demo_scoreboards](../studio/kernelscope/demos/starting/scoreboards/scoreboards.cu)
two independent loads are in flight together. The kernel stores an intermediate product
in `scaled`, then adds the second input and writes `out`. Here is what each control word
asks for.

| Instruction | Control word | What to look for |
| --- | --- | --- |
| First load | `{S4 W0 R- B-}` | Scoreboard 0 tracks when the first result is ready. |
| Second load | `{S4 W1 R- B-}` | Scoreboard 1 tracks the second result separately. |
| Multiply | `{S8 W- R- B0}` | Only the first result is needed here. |
| Store | `{S4 Y W- R2 B-}` | Scoreboard 2 tracks the store's read of `V_tmp`. The warp can yield. |
| Add | `{S6 W- R- B1,2}` | Waits for the second result, and for the store to finish reading `V_tmp` before overwriting it. |
| Move | `{S4 W- R- B-}` | Returns the sum to CUDA. |

`S4` asks for four cycles before the warp issues its next instruction, though a
scoreboard wait can take longer. The final build can add waits for code outside the
block. From Hopper on, the multiply also waits on a scoreboard for the compiler's load of
`scale` (`B4` on `sm_90a`, `B5` on Blackwell), and **Logs** says so. **Warp timeline**
shows the timing.

Then try these edits, starting from the original each time.

1. Replace the stall and the optional `Y` with `S-` on every row, so the store becomes
   `{S- W- R2 B-}`. The scheduler now picks the stalls and yields.
2. Keep only the stall and optional `Y`, so the store becomes `{S4 Y}`. The scheduler now
   picks the scoreboards.
3. Delete every control word and compare the waits and issue times.

On our `sm_89` build, the first edit changed five instruction encodings while the
instruction text stayed identical, so look at the control words in the diff. The
[CLI](clients.md#4-inspect-the-same-project-as-the-browser) lists these changes in
`summary.encoding_only`.

## Follow a register through the block

Open [demo_registers](../studio/kernelscope/demos/starting/registers/registers.cu). The
first two multiplies write `E0` and `O0`. Look up their physical registers, and you
should find one even and one odd. The four parts of `Q0` sit in consecutive registers
starting at a multiple of four. `$k.reuse` asks the hardware to keep the first
multiply's input for the next row, and `!k` marks its last use.

Rename `E0` and `O0` to `V0` and `V1` throughout the block, which lets the allocator
pick the banks, and compare the register map and reuse flags.

To see what a different schedule does, create
[Compare scheduling presets](../studio/kernelscope/demos/inline_sass/demo15_conservative.cu).
Its conservative preset can produce exactly the same bytes as the default and still be
labelled unverified, because the verifier also checks which scheduling method produced
them. On Blackwell you can also
[ask the optimizer for a different order](optimization.md#inspect-an-optimizer-proposal).

## Compare two ways to divide

Create **Division precision** in New kernel, or open its
[source](../studio/kernelscope/demos/starting/complex_math/complex_math.cu). Replace
`__fdividef(b[i], d[i])` with `__fdiv_rn(b[i], d[i])` and rebuild. The explicit
intrinsic matters, because fast math can compile a plain `b[i] / d[i]` to the same
instructions as `__fdividef`.

With NVRTC from CUDA 13.5 for `sm_89`, the kernel grew from 21 to 109 instructions. Look
for the new branches. Which ones run depends on the inputs, so time it with a benchmark
rather than judging by the count.

## Find the same instruction in another kernel

Open [Corpus Search](corpus.md) in the ISA Viewer and search for `FFMA` on `sm_89`. Under
**Filters & display**, set **Source directory pattern** to `demos`. Open `sgemm_tiled`,
turn on the PTX pane and hover over a multiply-add to see its CUDA, PTX and SASS lines
together. Switch architectures to see what the compiler did differently. Choosing
**All SMs** instead of **Selected SM** searches all 33,751 compiled kernels across seven
architectures.

## Change the shape without changing the kernel

The [weighted_sum plan](../studio/kernelscope/demos/starting/scoreboards/weighted_sum.toml)
describes the launch, buffers and tolerances of `demo_scoreboards` in TOML. Its `tail`
shape has 515 elements and 128 threads per block, which makes five blocks with just
three active threads in the last one. Switch to `stream` for 1,048,576 elements, of which
only the first 1,024 of each output are read back. The sweep tries 64, 128 and 256
threads per block, and each one is a separate measurement, so run a single shape first.
[Launch plans](LAUNCH_PLAN.md) explains the format, and `demo_plans_timing` has a
[scalar](../studio/kernelscope/demos/tutorial/plans_timing/rmsnorm.toml) and a
[vector](../studio/kernelscope/demos/tutorial/plans_timing/rmsnorm_vec4.toml) plan for
the same workload.

## Inspect an exact instruction word on Blackwell

Create **Raw instruction words** from the tutorials in New kernel, building for
`sm_120a`. In [its source](../studio/kernelscope/demos/tutorial/raw_sass/raw_sass.cu),
find the `P2R` that packs the clipping flags. Its `.word` line gives all 128 bits,
`arch(sm_120a)` ties the word to one architecture, `sched(exact)` leaves the stalls to
you, and `clobber(R40, P0-P6)` reserves registers the allocator must keep free.

**Build these versions, but don't run them.** Even the original word leaves the schedule
unverified. Change one stall at a time and read the warnings in the **Logs** tab, then
try the missing-clobber and `force` exercises in the source. A correct result on one set
of inputs doesn't prove that an unverified schedule is safe. For a verified schedule, go
back to [Read a scoreboard](#read-a-scoreboard).

## Start with a fresh copy

In **New kernel**, open **Starters, short examples and tutorials**, pick one, give it a
new name and press **Create**. The IDE builds it with its launch plans, so you can get a
clean copy at any time, even after changing GPU or updating. The last column is the
template name KernelScope uses.

| Starter | What to look for | Template |
| --- | --- | --- |
| Multiply-add rounding | One fused instruction against two rounded operations | `starter_saxpy_fma` |
| Manual scoreboards | A register that is still being read | `starter_scoreboards` |
| Register banks | An aligned group of four registers | `starter_registers` |
| Loop trace | Different trip counts within one warp | `starter_loopy` |
| Tiled matrix product | Which source lines feed each multiply-add | `starter_gemm` |
| Division precision | The cost of replacing `__fdividef` | `starter_complex_math` |

The first three use inline SASS and need at least `sm_80`, so an L4 runs all six. The
[terminal examples](clients.md#4-inspect-the-same-project-as-the-browser) do the same
from KernelScope.

## Choose the next experiment

These longer lessons are under **Tutorials** in New kernel, each with all of its launch
plans. New kernel also has fresh copies of the `demo_` lessons in a new workspace.

| Tutorial | Try this | Oldest GPU |
| --- | --- | --- |
| [Raw instruction words](../studio/kernelscope/demos/tutorial/raw_sass/raw_sass.cu) | [Read the warnings](#inspect-an-exact-instruction-word-on-blackwell) for a hand-written 128-bit word. Build only. | `sm_120` |
| [Scheduling](../studio/kernelscope/demos/tutorial/scheduling/scheduling.cu) | Find the `NOP`s between dependent `HMMA`s and win the cycles back with ordering and presets. | `sm_90` |
| [References and diffs](../studio/kernelscope/demos/tutorial/ref_twins_diffs/ref_twins_diffs.cu) | Compare a tanh GELU with the exact erf GELU, then diff two versions. | `sm_80` |
| [Row softmax](../studio/kernelscope/demos/tutorial/softmax_rows/softmax_rows.cu) | Find the two fused operations that refine one reciprocal per row. | `sm_80` |
| [Shared-memory banks](../studio/kernelscope/demos/tutorial/transpose_banks/transpose_banks.cu) | Time both transposes with **Perf**. On an RTX PRO 6000 the conflicted one took 11.1 µs and the padded one 5.1 µs. Then try a row stride of 34 floats. How many banks does a column read use? | any |
| [Pipes inside the SM](../studio/kernelscope/demos/tutorial/pipes/pipes.cu) | Move exponentials between `MUFU.EX2` and a polynomial on the FMA pipes, then time each split. | any |
| [Tensor cores](../studio/kernelscope/demos/tutorial/mma_tile/mma_tile.cu) | Compare the scalar and tensor core paths, and check the instruction counts with profiling on. | `sm_80` |
| [TMA ring](../studio/kernelscope/demos/tutorial/tma_ring/tma_ring.cu) | Find where a tile transfer overlaps the math on the previous tile. | `sm_90` |
| [Find a bug](../studio/kernelscope/demos/tutorial/bug_hunt/bug_hunt.cu) | Find the warp behind an illegal address 16 GiB past a histogram, then the wait a hung warp never left. Every pane opens on a recording, so no step needs a GPU. | any |
| [Crashes and hangs](../studio/kernelscope/demos/tutorial/crash_hang_debug/crash_hang_debug.cu) | Capture the fault on a padding id and the hang in a grid-wide reduction. | any |
| [Llama 3.2 1B decode in SASS](../studio/kernelscope/demos/starting/llama1b_b200_sass/llama1b_b200_sass.cu) | A whole decode step in one `__sass__` block, with synthetic weights. Create **Llama 3.2 1B decode in CUDA** too, pin it with **ref**, and compare them on a B200. | `sm_100a`, `sm_103a` |

## Take a course

Two longer courses ship as CUDA Explorer projects, listed under **Lessons** in the project
picker once they are installed.

* The [lessons](../studio/kernelscope/demos/lessons/README.md) teach CUDA Explorer one feature
  at a time, in ten parts: launch plans and runs, reading SASS, the CUDA and SASS traces, the
  warp timeline, inline SASS up to whole GELU and RMSNorm kernels, a lab of measurements only
  SASS can make, SASS editing, output accuracy, and projects.
* The [case studies](../studio/kernelscope/demos/case_studies/README.md) put a baseline kernel
  and a faster one side by side, and measure why one wins: bandwidth and latency, instruction
  cost, register banks, atomics, tails, bulk copies and clusters, number formats and the
  tensor cores.

Each lesson keeps the tool replies it walks through in its `captures/` folder, recorded on
the GPU its header names, so you can read it without a GPU. The published images leave the
courses out. On your own Linux machine, start with `uv run local.py --cpu --courses` (or
`--gpu`), which builds both projects once before the studio starts and keeps them, and any
edits to them, on later starts. The installer can also install, check or re-record one
lesson against a running studio; its README explains how.

The [DRAM bandwidth gallery](../studio/kernelscope/demos/dram_bandwidth/README.md) holds tuned
read, write, copy, scale and triad kernels, with B200 and B300 readers that place their
buffers on one side of the chip. Its `install.py --base URL` adds them to a running studio
through its HTTP interface (by default `http://127.0.0.1:8321`).

## Create a short example

Short examples each teach one inline SASS feature. Find them under **Short examples** in
the same New kernel menu, and create one as you would a starter. In the offline editor
they're under **Examples**, each source next to its `.toml` plan.

| Example | What to check |
| --- | --- |
| [Bind an expression to a name](../studio/kernelscope/demos/inline_sass/demo1_alias.cu) | Compare `out0` with what was added to `out1`. |
| [Store through a pointer](../studio/kernelscope/demos/inline_sass/demo2_desc_auto.cu) | On Blackwell, find the descriptor chosen for `STG.E`. |
| [Allocate singles, pairs and quads](../studio/kernelscope/demos/inline_sass/demo3_vregs.cu) | Look up the starting register of each group. |
| [Unroll a block four times](../studio/kernelscope/demos/inline_sass/demo4_unroll.cu) | Replace `#pragma unroll` with `#pragma unroll 1`. Which instructions remain? |
| [Pass a value between blocks](../studio/kernelscope/demos/inline_sass/demo5_multiblock.cu) | Compare the automatic stall with the one you set. |
| [Mix fixed and virtual registers](../studio/kernelscope/demos/inline_sass/demo6_kitchen_sink.cu) | Find `R42`, then find the register allocated for `V0`. |
| [Compare against a CUDA reference](../studio/kernelscope/demos/inline_sass/demo7_else.cu) | Change the last multiply to an addition and run the comparison again. |
| [Follow a branch and two loops](../studio/kernelscope/demos/inline_sass/demo8_branch.cu) | Try the `skip`, `once` and `twice` [shapes](../studio/kernelscope/demos/inline_sass/demo8_branch.toml). Which loop does each change? |
| [Release registers at their last read](../studio/kernelscope/demos/inline_sass/demo9_release.cu) | Does a scratch value get the released register? |
| [Guard an instruction with a predicate](../studio/kernelscope/demos/inline_sass/demo10_pred.cu) | For each of the four input pairs, predict which arithmetic instruction runs. |
| [Bind two 128-bit values](../studio/kernelscope/demos/inline_sass/demo11_width.cu) | Trace the stores to adjacent vectors. |
| [Share a descriptor between a load and a store](../studio/kernelscope/demos/inline_sass/demo12_desc_zero.cu) | Find the wait for the loaded value. |
| [Set and wait on a scoreboard](../studio/kernelscope/demos/inline_sass/demo13_sched.cu) | **Logs** names the wait the build added for the compiler's load. It goes on the load itself on Hopper and Blackwell, and on the first `FMUL` on Ampere and Ada. Then remove the four control words and compare the schedule. |
| [Trade division accuracy for speed](../studio/kernelscope/demos/inline_sass/demo14_fast_div.cu) | Compare `5 / 3` in lane 0 with the CUDA reference. Remove both `FFMA` rows and run again, and the exact comparison should now fail in lanes 0 and 7. |
| [Compare scheduling presets](../studio/kernelscope/demos/inline_sass/demo15_conservative.cu) | Remove `sched(conservative)` and its comma in both blocks. Did any stalls change? Check the verification label too. |
| [Find a deliberate arithmetic error](../studio/kernelscope/demos/inline_sass/demo16_trace.cu) | The first comparison should **fail**. Trace the second block in lane 0 and lane 1. |
| [Trace two CUDA implementations](../studio/kernelscope/demos/inline_sass/demo17_trace_diff.cu) | Trace lane 0, where the product almost cancels 32. Compare `f` in block 1 before the final sum hides the rounding difference. Block 2 should agree. |
| [Time plain CUDA with `__clk__`](../studio/kernelscope/demos/inline_sass/demo18_clk.cu) | Compare the two counts in `ticks`, then switch to `__frcp_rn`. How many cycles does the IEEE reciprocal add? On an RTX PRO 6000 the counts went from 21 and 130 to 21 and 493. The `__frcp_rn` build is labelled unverified, and **Logs** says why. Needs `sm_90`. |

## Larger projects

[studio/kernelscope/examples](../studio/kernelscope/examples/README.md) holds bigger worked projects that a Linux
studio can install with one command each: llm.c's GPT-2 training kernels and microbenchmarks with a launch plan for
every kernel, nanochat's block kernels, and four FP8 and FP4 decode kernels. Two smaller ones show a two-die GPU's
near and far memory sides and a grouped GEMV.
