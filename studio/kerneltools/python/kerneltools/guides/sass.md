# Writing ultrafast SASS

This topic is for making a kernel's hot loop as fast as possible by writing or editing its SASS
here, on B200 (sm_100a), B300 (sm_103a) and RTX PRO 6000 (sm_120a): the workflow,
the SM's performance model, and the tricks and traps measured on these GPUs. The syntax lives
elsewhere: help {topic: "inline_sass"} for __sass__ blocks, help {topic: "vsass"} for text edits
with virtual registers, and help {topic: "loop"} for every tool step in detail. "SMSP" below means
one of the four scheduler partitions of an SM. A number given for one GPU is unknown on the others
unless the line names them.

The calls below are KernelScope's. On KernelBox alone: run_cubin with kernel_source builds/runs
CUDA (return_compiled gives SASS), run_cubin_batch times reference vs yours in one dispatch,
sass_analyze lists SASS and spans, sass_lookup gives an opcode's pipe/rate/stall, sass_textedit
{cubin_b64, kernel, ...} edits a cubin (spans: ctrl: true, ctrl_mode: "pins"; kbox_help('sass_edit')),
sass_reschedule refills control words, and profile_cubin is NCU. __sass__ blocks, ktime and the
help topics named here are KernelScope's.

## 0. The short version

- **KernelScope (`__sass__` + `else` twin):** Write **one coherent whole-scope `__sass__` block** (owning addressing, scoreboards, loop, compute, and stores) paired with a CUDA `else` twin. Use `help {topic: "inline_sass" | "vsass" | "sass_atlas"}`, `sass_check` (`all_exact` & `all_safe`), `sass_range {patch_id, opcodes: true}`, `sass_textedit {dump_only: true, columns: ["live", "bif"]}`, `sass_diagnose`, `sass_pipe`, `sass_banks`. Verify via `run {compare: true, ref: "stated", repeat: 5}` (plain `compare: true` without `ref` refuses on inline-SASS builds), then race on one board with `bench_pair`.
- **Standalone KernelBox (cubin editing):** Use `kbox_help('sass')`, `kbox_help('ab')`, `sass_analyze`, `sass_lookup`, cubin `sass_textedit`, and `run_cubin_batch` (with a reference item) on one board.

### VRs, layout & high-leverage Blackwell ops
- In `__sass__`, use named VRs (`V_*`, `EV_*`/`OV_*`, `D_*`, `Q_*`, `X_*`, `UV_*`, `UD_*`, `VP_*`, `UVP_*`), `!x` last-use release, and **`out(r)`** for pure results (avoids dead init ops). Blackwell exposes **`UR0..UR79`** `[E0339]` (never spills; exhaustion reports `uniform_pressure` — alias disjoint `UV_*` across roles). Reuse `V_tmp0..V_tmp4`, zero whole tuples before loops, and place cold helpers + one bottom `teardown_entry` (`0` live-in VRs) after hot loops.
- **`CREDUX` (`sm_100a`/`sm_103a`, absent on `sm_120a`):** Runs on per-SMSP ALU instead of shared-ADU `REDUX` (see `sass_atlas {chapter: "08_shuffle_warp_special"}` for measured `CREDUX.MIN` rates `[E0428, E0433]`). Use `CREDUX.{MIN,MAX,MINABS,MAXABS}[.{S32,F32}][.NAN] URd, Rs` (implicit u32 when untyped) for warp softmax max, FP8/FP4 block absmax (`MAXABS.F32`), and top-k/max values (pair with compare/ballot or packed key for argmax lane index).
- **Control & sync:** `BRA.U !UP0, target` (operand 0 pred), bare `ELECT PT, URd, PT` (1 slot vs +34 cy PTX runtime-mask `[E0428]`), `SEL Rd, Rd, imm, !VP` (4 cy vs 13 cy `@VP MOV`), `WARPSYNC.ALL` before `BAR.SYNC`/`SHFL`/`VOTE` after divergent `@VP BRA`, `NANOSLEEP` reachable strictly via uniform `BRA.U` (else `reconverge`), `FENCE.VIEW.ASYNC.T` after queued `STTM`, and `SYNCS.EXCH.64` (not `STS.64`) for mbarrier init `[E0582, E0591, E0596]`.

### Scoreboards, `.reuse`, banks & spacing floors
- **Multi-`LDG` bursts:** Put any required reaching drain wait on **load #1** (`llama1b_b200_sass.cu:766,1452`) and keep loads `#2+` `B-` (no extra NOP). Pin auxiliary `REDG`/`STS` in streaming warps to `W0`/`R0` + `B0`.
- **`.reuse` & banks:** Keep `!Y` (stalls `1..11`) on `.reuse` producers (`.reuse` with bit 109 clear is unresolved) and clear `.reuse` before overwriting (writes never invalidate `.reuse` `[E0521, E0532]`). Bank conflicts cost cycles only when bank reads bind (`cy/op = max(pipe floor, stall, busiest bank reads)` `[E0529, E0531]`).
- **Stores & `BAR.SYNC`:** Keep `R*`-arming `STG` at **`S2`** (`S4+` corrupted under queue saturation `[E0081]`; apply `S2` conservatively to `STS`/`STTM` too), wait `B*` before overwriting sources. Hand-written `BAR.SYNC*` before `LDS`/`STS` needs **`S >= 6` (bit clear) / `S >= 5` (bit set)** `[R0055, E0634, E0638, E0639, E0653]`.
- **Check every path:** Read each input, output, predicate and live temporary across the span (a register name can stand for the first register of a wider operand), and check each wait mask against the barriers on every incoming path.
- **Outputs before timing:** Compare outputs on tail tiles, the smallest valid launch and the real size. If fewer instructions cost more time, check spills, registers per thread and occupancy.
- **Keep auto-scheduling on!** Manual `{S<n>}` below silicon floors silently corrupts or faults (often masked by `compute-sanitizer`): ALU/FMA `4/5 cy` `[E0558]`, `IMAD.WIDE.U32 → LSU 5 cy` `[R0033]`, `R2UR → UTCQMMA/UTCOMMA.4X B-desc hi 7 cy` `[E0640]`, `UIADD3/R2UR → vec mem UR 8/12 cy` `[E0573, E0634]`, `ISETP → @P 13 cy` `[R0005]`, `HMMA` self-acc `15 cy` `[R0008]`, `W`-wait `XU` & B300/GB202 `FP64` `[E0338, E0594]`; never `S0` (`33–75 cy` `[R0010]`).<!-- Sources: uarch-wiki E0081, E0338, E0339, E0428, E0433, E0521, E0529, E0531, E0532, E0534, E0558, E0573, E0582, E0591, E0594, E0596, E0634, E0638, E0639, E0640, E0653, R0005, R0008, R0010, R0033, R0055; agent-wiki/playbook/02, 04. -->

## 1. The workflow

1. Put a plain CUDA reference kernel and yours in one source file with matching signatures.
   bench_pair times both in one dispatch on one board. That, and run {compare: true} for a patch
   against its original, are the only fair comparisons. Or use `__ref__ { ref } else { new }`:
   each build pins the reference branch, and ref_compare / sass_diff compare them (help {topic: "inline_sass"}).
2. Build with propose_version {name, source, gpu_type}. Pass gpu_type on the build and on every
   GPU call: a cubin runs only on the arch it was built for. Builds use --use_fast_math by default,
   so float ops come out as their FTZ forms; nvcc_flags: ["--no-fast-math"] builds IEEE code. A small
   source change can go as propose_version {name, edits: [{old, new}]}, each old matching exactly
   once, instead of the whole source.
3. Write a TOML launch plan with plan {name, function, source}. help {topic: "plans"} and
   help {topic: "fills"} give the keys. randn takes mean and std. No fill draws uniform floats in a
   range, so scale rand in the kernel.
4. Save the same plan for both functions (plan {name, function: "mine", copy_from: "ref"}). Run
   the reference, run {name, function: "ref", gpu_type}, then yours with
   run {name, function: "mine", gpu_type, same_as: "<the reference's run_id>"}, which passes only
   when every output is bit-identical. outcome.state must read pass or identical before any timing
   counts.
5. Check and time both in one dispatch: bench_pair {name, a: {function: "ref"}, b: {function:
   "mine"}, bench: true, outputs: "same", gpu_type}. outputs: "same" checks b's outputs against
   a's within the plan's atol and rtol (top-level plan keys, default 1e-5), so set them when your
   summation order differs from the reference's. timing.call says FASTER, PARITY, SLOWER or
   INCONCLUSIVE. Use rounds: 8 for differences near 1 %.
6. Read the SASS: sass_textedit {name, function, dump_only: true, ctrl: {spans: true}}
   dumps editable text with spans. sass_range {name, function, opcodes: true} counts
   opcodes, sass_pipe models the SM Latency Model on CPU (format: "tsv" for atomic
   columns + save_tsv/tsv_path spillover, blocks: "sass", block_line/src_lines,
   perspectives: true across L1/L2/DRAM and 1/4/8 warps, loop_iters), sass_banks lists
   bank conflicts, and sass_deps {name, function, idx} shows deps. Pair CPU sass_pipe
   with GPU ktime (Warp Timeline) when real IO/sync/barrier waits matter. Use
   inline_sass_words {name, action: "pin", mode: "stalls_only"} (or pin_words on
   inline_sass) to pin stalls while keeping scheduler barriers.
7. Find where the warps wait: ktime {name, function, quick: true, summary_only: true, gpu_type}.
   On a kernel with thousands of rows run ktime {check: true} first (no GPU). On Blackwell at the register
   cap use capture_mode: "direct".
8. Write the SASS. Either put a __sass__ block in the source (propose_version patches the blocks
   itself and its reply carries inline_sass_patch with the patch_id), or edit the compiled kernel
   with sass_textedit: dump (base: true), edit the whole text, then {text, base_sha256, check_only:
   true}, then the same without check_only to apply. A text edit ignores the spans you write unless the request
   says ctrl: {mode: "pins"} (changed spans pin their rows) or ctrl: {mode: "manual"} (every row as
   written); the default mode, auto, schedules every changed row and counts the spans it ignored in
   spans_ignored. Leave control words to the scheduler (section 5).
9. Check and time the patch: run {name, function, patch_id, compare: true, bench: true, gpu_type}
   runs the patch against the original in 4 ABBA rounds in one dispatch (a __sass__ block needs
   ref: "ref"), and timing.compare.call gives the verdict. Keep a change only when the outputs pass
   and the call is FASTER, and confirm a small FASTER once more before you build on it.
10. Rebuilding an artifact replaces its build, and its SASS patches go with it (a later run of an
    old patch_id refuses unknown_patch). Before you rebuild, note what you need, or put each variant
    in its own function of the same source, so bench_pair can time them together.
11. Debug values with sass_trace {name, function, warps: {first: 0, count: 1}, range: [lo, hi]}
    (every register write of those rows) or, for a __sass__ block with an else twin,
    trace {name, function, scope: "block"}.

Around a __sass__ block, keep the CUDA simple: a branch into the block's region (a ternary or an
early return the compiler turns into a jump) refuses REFUSED_MATCH, "a region must have exactly one
entry", so compute such values without branches.

Text-edit rules that refuse when broken: every inserted row starts with [NEW]; a row that sets a
scoreboard (a load, LDC, S2R) cannot be deleted; a row a branch
targets must stay, and a branch you add must target an existing row (a new label refuses); and a
row must be a form the assembler knows, written as nvdisasm prints it. When a row does not
assemble, copy the form ptxas emits for the same operation from a dump (a move by IMAD.MOV.U32 or
MOV, a shift by IMAD.SHL.U32 or SHF, an add of a constant by IADD3 R1, PT, PT, R1, -0x1, RZ).

Which path: a __sass__ block when you want specific instructions in one region and the compiler
for the rest (registers bind to CUDA variables, and the else twin is a ready reference).
sass_textedit when you change compiler code in place, or the kernel has no CUDA source (an imported
Triton or CuTe DSL cubin). kbox_reschedule {name, function, region, max_threads} renames registers
and list-schedules a straight-line region of 8 or more rows, and answers applied:
false when its model finds no gain, so it is a cheap first try on an allocation-bound body. It
clears every .reuse flag in its region.

Costs with an idle GPU: build ~7 s, run 2.5 s, inline SASS apply 3.5 s, text edit 2-9 s, ktime
11-20 s on a few hundred rows (first call builds an instrumented cubin, up to 100 s). Never resend
a running call: one request per kernel runs at a time, so copies queue.

## 2. Know the ceiling before you write SASS
<!-- src: uarch-wiki/start-here.md, uarch-wiki/chips.md, agent-wiki/playbook/01 -->

A DRAM-bound kernel gains nothing from better arithmetic
SASS, so compare your time with the bytes it must move before you edit instructions.
run {bench: true, sol: {bytes, flops}} reports the achieved GB/s and TFLOP/s against the roof in
timing.sol, and status {full: true} lists each GPU's peaks.

| per SM per cycle unless noted | B200 | B300 | RTX PRO 6000 |
|---|---|---|---|
| SMs | 148 | 148 | 188 |
| warp slots, CTA slots per SM | 64, 32 | 64, 32 | 48, 24 |
| shared memory per SM | 228 KB | 228 KB | about 100 KB |
| FFMA | 128 FMA | 128 FMA | about 128 FMA |
| HMMA f16/bf16 (warp MMA) | 1024 MAC | 1024 MAC | 512 MAC |
| tcgen05 dense bf16, fp8, fp4 | 4096, 8192, 16384 MAC | same, fp4 24576 at K=96 | none |
| DRAM read, whole chip | 7.3 TB/s | 7.2 TB/s | 1.54 TB/s |
| SM clock under load | 1.84-1.97 GHz | 1.90-2.03 GHz | 2.25-2.33 GHz in short launches, 2.43 sustained |

A FLOP-per-byte check: RTX PRO 6000 does about 57 T FFMA/s against 1.54 TB/s, so a kernel needs
about 40 FFMA per DRAM byte before arithmetic becomes the limit. Size grids in whole waves of
SMs x resident CTAs per SM: a grid one CTA past a full wave takes a whole extra wave. For a
memory-bound kernel, add a function that does only its loads, in the same pattern, and bench_pair it
against yours: once your kernel matches it, more SASS work cannot help.

## 3. How the SM issues instructions
<!-- src: uarch-wiki/pipes-and-rates.md, uarch-wiki/issue-and-stalls.md -->

- Each SMSP issues at most one warp-instruction per cycle, in order within a warp. There is no dual
  issue. Two pipes that accept alternating instructions let a mix run faster than one pipe allows.
- A pipe accepts a fixed rate per SMSP, and a mixed stream costs max(1, f_P / rate_P) cycles per
  instruction over the pipes P it uses, where f_P is the share of instructions on pipe P.

| pipe: example ops | rate per SMSP (instructions per cycle) |
|---|---|
| fma: FFMA, FADD, FMUL | 1 |
| fma packed: HFMA2, HADD2, HMUL2, FFMA2, HFMA2.BF16 | 1/2 |
| fmaheavy: IMAD, IMAD.SHL, VIADD | 1/2 |
| IMAD.WIDE, IMAD.HI | about 1/4 |
| alu: IADD3, LOP3, SHF, LEA, PRMT, SEL, ISETP, F2FP, I2FP | 1/2 |
| RTX PRO 6000 also at 1: MOV, FMNMX, VIADD, uniform ops | 1 |
| uniform (B200, B300): UIADD3, ULOP3, UMOV | 1/2 |
| xu: MUFU, POPC, FLO, BREV, I2F/F2I/F2F on 32 bits or less | 1/8 (B300 MUFU.EX2: 1/4) |
| fp64: DADD, DMUL, DFMA | B200 1/2; B300 and RTX PRO 6000 about 1/64 when all four SMSPs issue (one unit per SM) |
| HMMA.16816 | B200, B300 1/8; RTX PRO 6000 1/16 |

- So FFMA with an IADD3 every second instruction still issues once per cycle, but integer work
  costs half the FFMA rate. Read the pipe from the opcode: ptxas turns adds into VIADD or IMAD to
  move them onto the FMA side, and the hardware never re-steers.
- The FMA pipe has two halves. Scalar FFMA, FADD and FMUL use either half. IMAD uses only the heavy
  half, so IMAD beside FFMA is free. Packed ops (HFMA2, FFMA2) use both halves, so an ALU op (LOP3,
  IADD3, F2FP) in the gap beside a packed op is free, but packed and scalar FP mixed 1:1 run slower
  than either alone. Packed FP gives the same MACs per cycle as FFMA and only saves issue slots.
- Convert with F2FP and I2FP (ALU, 2 cycles each, result ready in 4-5 cycles), not F2F, F2I or I2F
  (XU, 8 cycles each, result needs a scoreboard). Split bf16x2 with LOP3 (high half, mask
  0xffff0000), SHF.L.U32 by 16 or PRMT (low half), which are ALU ops.
- A taken branch costs about 10.5 cycles, even to the next instruction. A predicated-off
  instruction costs a full slot. BSSY/BSYNC around a body costs about 15 cycles on B200 and B300 and
  20 on RTX PRO 6000. bar.sync costs 12 + 2 cycles per participating warp, so a named barrier over
  fewer warps is cheaper.
- Keep hot code in the instruction cache. On B200 and B300 a warm loop runs at 1 cycle per instruction
  for bodies of 512 B to 16 KB, but a body above about 5-6 KB pays a flat 19 cycles a lap; the warm
  cache holds about 24 KiB on B200 (shared by the two SMs of a TPC) and under 32 KiB on B300. On
  RTX PRO 6000 keep an executed loop under about 4,160 B. On B200 and B300 the first execution of any
  code runs at 2.4-3 cycles per instruction while it is fetched, so never time one-shot code.

## 4. Dependencies and latency
<!-- src: uarch-wiki/issue-and-stalls.md, uarch-wiki/known-wrong.md -->

Results come back in two ways, and the scheduler handles both if you let it (section 5). What you
control is the order of instructions and how many independent chains are in flight.

- Fixed-latency results (ALU and FMA pipes) are not interlocked. A consumer needs 4 cycles after
  its producer on the same side (FMA to FMA, ALU to ALU) and 5 across sides. Too early reads the old
  value, or garbage at exactly 4 across sides, with no fault. A scoreboard does nothing for these.
  On sm_120a the default preset spaces a result read by SEL, FSEL, MOV, FMNMX, VIADD, ISETP, FSETP
  or VOTE at 5.
- Variable-latency results (memory, XU, shuffles, B300 and RTX PRO 6000 fp64) must be waited on
  through the producer's write scoreboard. No fixed spacing is safe for XU results once other XU
  work or other warps exist.
- A predicate written by ISETP or FSETP needs 13 cycles before an @P guard or @P BRA reads it.
  Reading the predicate as data (SEL, FSEL) needs only 4-5, which is how ptxas often avoids the
  wait. On sm_120a an ISETP that reads an FFMA result needs 24 cycles under every preset, while
  FSETP needs 5: compare floats with FSETP.
- HMMA on B200 and B300 does not interlock its accumulator: an HMMA reading the previous one's
  result needs 15 cycles. RTX PRO 6000 interlocks the F32 chain, so SASS correct there can be wrong
  on B200. On RTX PRO 6000 the default presets still space a same-accumulator chain 29 cycles apart,
  so give each warp two or more accumulators, or run two warps per SMSP.
- fp64 on B200 is spaced by stall counts (8 cycles; its scoreboard does not protect), but on B300
  and RTX PRO 6000 every fp64 consumer waits on the write scoreboard, and every fp64 op whose
  destination is written again needs a write scoreboard, or a late result overwrites the newer
  value.

| producer to consumer, typical cycles | B200, B300 | RTX PRO 6000 |
|---|---|---|
| IMAD.WIDE.U32 high word | 5 | 5 |
| S2R (thread and block ids) | about 22 | about 26 |
| LDS 32-bit / 128-bit, no conflict | 23 / 32 | 28 / 40 |
| LDG that hits L1 | about 32 | about 36 |
| L2 hit | 275-306 | about 347 |
| DRAM | 780-840 | about 815 |
| MUFU, solo warp | about 16-18 | about 16 |
| SHFL | 24 | 29 |

How much independent work you need: issue rate x latency. FFMA has latency 4 and rate 1 per SMSP,
so 4 independent FFMAs in flight per warp keep one SMSP busy from a single warp. MUFU needs 2-3
independent operations per SMSP. HMMA on B200 and B300 needs 2 independent accumulator chains per
warp (one chain runs at 15 cycles per HMMA instead of 8), and RTX PRO 6000 needs 2 warps per SMSP.
More warps hide memory latency, but they do not add issue slots: warps on one SMSP share its one
instruction per cycle and its register read ports.

## 5. Control bits and the scheduler
<!-- src: the scheduler presets (help {topic: "inline_sass"}), uarch-wiki/issue-and-stalls.md -->

Every instruction carries a control word: a stall count (0-15, cycles before this warp may issue
again), a yield bit, a write scoreboard and a read scoreboard it sets (SB0-SB5, six in all), a mask of
scoreboards it waits on, and reuse flags per source operand. In text a span reads
{S5 Y W- R- B4}: stall 5, may yield, sets no write or read scoreboard, waits on SB4. Reuse flags are
the operands' .reuse suffixes.

Leave control words to the scheduler: it fills rows you add or change without a span, spacing
every dependency and assigning scoreboards. Each
edit's reply says which preset ran (sched.preset, sched.source) and whether the result is verified.

| preset | what it does | cost against NVIDIA's own code | when to use it |
|---|---|---|---|
| nvidia_mimicry (default) | NVIDIA's spacing for every pair, raised wherever silicon was measured to need more; never below NVIDIA | runtime within 0.5-1.6 % | by default |
| conservative | never tighter than NVIDIA's tightest observed spacing, plus a margin, and slower fp64 pacing | runtime +0.9-2.4 % | you suspect timing behind a wrong result, or want a safe reference build |
| conservative_edits | fills as conservative; a refused fill marks each finding "compiled" (rows bit for bit as before the edit; not proof the pair is safe) or "yours". A refused sass_textedit of the server's own compile retries keeping ptxas's spacing on untouched pairs (sched.accepted, never verified) | as conservative | editing compiled code |
| exact | the bare predicted spacing; your spans ship as written; labelled unverified. It still keeps the measured minimum for each fixed-latency pair, NVIDIA's minimum spacing on sm_120a, and every scoreboard rule | about what ptxas would do | hand-pinned microbenchmarks that must run as written |
| hardware | Silicon measurements can allow closer spacing than NVIDIA uses. The output carries the below_contract label. | about 1 % fewer issue cycles and at most 0.2 % runtime on ordinary code | squeezing a hot loop where ptxas pads (store data, load addresses), then validating hard |
| nvidia_mimicry+rows | the default, except a few listed pairs at the spacing silicon needs: on sm_120a the F32/S32 same-accumulator MMA chain (1 cycle instead of 29), and six pairs on sm_103a; labelled below_contract | nothing on code without those pairs | a single-accumulator MMA chain on sm_120a |

A block, a text edit or an insert can ask for hardware or nvidia_mimicry+rows.
Hardware needs sm_120a for those edits. A whole-kernel reschedule also takes hardware
on sm_120a, sm_100a and sm_103a. Its label covers the whole schedule.
A request mode or a server default refuses both lowerings. inline_sass {mode} takes nvidia_mimicry,
conservative, conservative_edits or exact for the whole build.
A build that went below NVIDIA's spacing carries the label below_contract (the web UI
calls it aggressive): faster, but it can be wrong in rare cases. For a block, sched.hardware and
unverified_schedule list the reads it lowered. A passing run never clears that label, so ship the
default preset.

What the scheduler does:
- It never reorders your rows. A __sass__ block runs in the order you wrote, so interleave
  independent chains yourself: 16 conversions followed by 16 adds run 5.5 % slower than ptxas's
  interleaved order (or use kbox_reschedule).
- It fills every field of an unpinned row: stall, yield, scoreboards and waits. A pinned stall is
  never changed, but its wait mask can gain a wait the hardware needs (pin_notes says so).
- When a dependency needs more than one stall can hold (15), it adds NOP rows where it owns the
  window. After a pinned region write the padding yourself, or better, put independent work there.
- It keeps your .reuse flags but never adds any, and a row it leaves with Y loses them.
- When a text edit cannot be scheduled around your rows alone, the scheduler re-solves the whole
  kernel and can rewrite control words on rows you did not touch (ctrl_words_rewritten counts them),
  so an A/B then measures more than your edit.

Rules when you write spans yourself (in a text edit, spans count only with ctrl: {mode: "pins"} or
"manual"):
- S is required. Never use stall 0: it costs 33-34 cycles per row, and hundreds with a load
  outstanding. Stalls 0 and 12-15 need Y, and Y drops the row's reuse flags, so do not pad with
  stalls above 11.
- Rows without Y issue back to back. With Y one warp issues at most once every 2 cycles, so dense
  FP32 runs at half rate if every row yields. In a long stream of stall-1 and stall-2 rows, put a Y
  at least every 40 cycles, or other warps on the SMSP starve. Keep Y out of the 4 rows before a
  BAR.SYNC, and never put Y on a row with .reuse.
- A row that sets a scoreboard needs at least 2 cycles (a stall of 2, or a row between) before a row
  that waits on it, or the wait binds to the previous use.
- Give each load in flight its own scoreboard when you pipeline LDG: global loads complete out of
  order, so a counted DEPBAR.LE covers no particular load. LDS and LDGDEPBAR groups retire in order,
  so a counted DEPBAR works for them. Give DEPBAR.LE a stall of 4 before reading what it released.
- Stores, TMA operations and mbarrier.init read some source registers long after they issue (up to
  hundreds of cycles for TMA under load). Overwrite those registers only after waiting on the read
  scoreboard the instruction set.
- When two variable-latency producers write one register, wait on the first one's scoreboard before
  the second issues, because the later one can land first.
- A UMOV that reads a uniform ALU result needs 6 cycles. The default presets give it more, but exact
  and hardware can emit 4, so pin 6 or more there. In a loop tail a UISETP that reads a UIADD3
  result needs 4 cycles, or the loop silently runs an extra lap. On RTX PRO 6000, long stall rows with
  Y in a hand-written loop tail can hang the SM: write loop exits the way ptxas does.
- On sm_120a keep the @!PT LDS RZ, [RZ] rows ptxas puts before an LDGSTS. Never replace them with
  NOPs: a shared store that reaches an LDGSTS without them refuses in every mode.
- A span below the floor refuses under nvidia_mimicry and conservative; the refusal names the pair,
  the register and the stall to write.

## 6. Registers
<!-- src: uarch-wiki/pipes-and-rates.md (banks and .reuse) -->

- The register file has two banks, chosen by register parity (R0, R2, ... even; R1, R3, ... odd).
  Each distinct source register beyond the first in the same bank costs one extra issue cycle. An
  FFMA with three distinct register sources always has two in one bank, so it runs at 2 cycles
  without help, and 3 if all three share a bank.
- Ways out: a .reuse flag on a source the next instruction reads again in the same operand slot, a
  register repeated across slots (read once), an immediate operand, or a stall of 3 or more (the
  conflict then hides under the stall). More warps do not hide conflicts, because the warps on an
  SMSP share its register read ports. Without reuse, three same-bank reads per FFMA cost 36 % in a
  register-blocked tile; banks are worth their last 7-8 % only once the loop is unrolled.
- The reuse cache keeps one value per operand slot (A, B, C) and bank, per SMSP. The instruction that
  reads the register first carries the flag, and a later instruction that reads the same register in
  the same slot skips the read, however much time passes. An unflagged read of that slot and bank, a
  row with Y, or any branch clears the entry. Writes do not: never flag a register that is written
  before its next read in that slot, including by the flagged instruction itself. Two warps running
  the same code on one SMSP evict each other's entries, so flagged code then runs exactly as fast as
  unflagged code: reuse pays at one warp per SMSP, or when the warps' code uses opposite banks.
- A good allocation for an FFMA tile: keep the operand you broadcast (the A element across a row of
  outputs) in slot A with .reuse on every instruction that reads it next, and give the
  accumulators and the other operand opposite parities. sass_banks and the text edit's vsass reply
  (bank.conflict_rows) list rows that still conflict. E0/O0 (old spellings EV0, OV0) get an
  even/odd register.

- A kernel that declares N registers may use R0 to R(N-3); R(N-2) and R(N-1) fault. Uniform
  registers stop at UR79. The register count sets occupancy (65536 registers per SM on B200 and
  B300). Fewer warps are fine for dense compute with enough ILP (section 4); memory-latency-bound
  code wants more warps or more loads in flight per warp.
- A 64-bit or wider operand needs an aligned group (D0, Q0 in vsass); an HMMA A or C quad must start
  at a register number divisible by 4; MOV.64 needs an even destination on sm_120a.

## 7. Memory
<!-- src: uarch-wiki/memory-hierarchy.md, uarch-wiki/tma.md, uarch-wiki/ordering-and-atomics.md -->

- Bytes in flight decide DRAM speed. A 16-byte streaming loop needs about 32 warps per SM with 4
  independent loads each for 98 % of B200's DRAM rate, and 8 warps reach only 52 %. Count the loads
  between waits in the SASS, because ptxas regroups them. Unroll so each warp issues several wide
  loads before the first use.
- Use the widest load: 128-bit (LDG.E.128) where alignment allows, 256-bit on B200 and B300 for
  DRAM streams. Each load should need one address instruction or fewer: a base register plus
  immediate offsets. Three address instructions per load cut B200's L2 read rate almost in half.
- Shared memory: 32 banks of 4 bytes. One warp gets at most 64 B per cycle, and two warps on
  different SMSPs reach the SM's 128 B per cycle. Pad rows whose pitch is a multiple of 128 bytes
  (a 48-byte pitch is conflict-free for LDSM): a 128-byte pitch makes LDSM.x4 8x slower in
  throughput and 3x in latency.
- .cg and .cv loads bypass L1 and cost a full L2 round trip (about 305 cycles) even on a line just
  read. Use plain loads for data you reuse.
- Fences: .cta scope costs 6-14 cycles, .gpu 265-298 plus a refill of the whole L1, .sys thousands on
  B200 and B300 (about 870 on RTX PRO 6000), so use the narrowest scope. Use RED, not ATOM, when you
  discard the old value (about 16 against 530 cycles at issue).
- Async copies: LDGSTS (cp.async) and TMA rings of 4-5 stages hold bytes in flight without registers.
  One mbarrier per stage with a phase bit, waited on with a try_wait loop. TMA reaches 125-127 B per
  cycle per SM on B200 and B300 only when each box row is a whole number of 128-byte lines aligned in
  global memory, the shared start matches the global start modulo 32 B, and at most about 24 copies
  are queued per SM. On RTX PRO 6000 TMA tops out at 32 B per cycle per SM, and multicast or a copy
  into a peer CTA costs a driver call of about 250k cycles: avoid both there.
- Pass tensor maps as __grid_constant__ parameters (first use costs 43 cycles instead of hundreds),
  and set expect_tx to the bytes actually moved, or the wait hangs.
- Stores: each SM writes to L2 at 32 B per cycle at most (shared by each SM pair on RTX PRO 6000), and
  STG and TMA stores share that limit.

## 8. Tensor cores
<!-- src: uarch-wiki/tensor-cores.md, uarch-wiki/tcgen05-isa.md -->

- B200 and B300: use tcgen05 (UTCMMA with accumulators in TMEM): 4x the warp-MMA rate for bf16, and
  fp8 and fp4 give exactly 2x and 4x that at the same cycles. Issue a burst of MMAs and the commit
  under one elect.sync (9.6 against 18 cycles per MMA with one election per MMA). A commit counts one
  mbarrier arrival per executing lane, so commit from one lane, and it retires all earlier tcgen05
  work. Scoreboards do not order tcgen05: LDTM does not wait for MMAs in flight, so wait on the
  commit's mbarrier first, and never read a live mbarrier with a plain shared load. Illegal shapes
  and descriptors fault at run time, never at compile time.
- RTX PRO 6000 has no tcgen05. Its warp-level MMAs (HMMA, QMMA, OMMA) issue once per SMSP every 16
  cycles with two warps per SMSP: 512 MAC/SM/cycle for f16 and bf16, 1024 for fp8, 2048 for
  block-scaled fp4.
- Always use HMMA.16816: HMMA.1688 costs the same 8 cycles for half the work. Zero an accumulator
  with C = RZ.

## 9. Measuring

- Quote brief.time_us (median per launch) with brief.cv_frac, and the device in the same brief.
  Separate runs can land on different boards, so compare only inside one dispatch: bench_pair, or
  run {compare: true}. Medians quantize: read the interval, and repeat a close call.
- Check every output before you trust a time. A too-short stall gives a fast, wrong kernel without
  a fault, and ptxas can fold or delete work, so count the opcode you expect with sass_range
  {opcodes: true}.
- ktime stamps the clock around waits, barriers, loops, marks and __sass__ blocks, and its lens names
  the rows warps wait on. Its cycle counts are one warp's lifetime, never the kernel's time: compare
  versions with bench times. __mark__("name"); on its own line times a stage.
- To time a few rows, add cycles(t) to a block's header, __sass__(in(a), out(x), cycles(t)) { ... }:
  t gets the cycles from its first row's issue to its last's (4 dependent FFMAs count 12 on sm_120a).
  print_cycles("text") prints "text <count>" after the block with printf (sm_90a or newer).
  __clk__("text", x) { CUDA } counts plain CUDA computing x the same way, and __clk__(out[i], x)
  { CUDA } stores the count instead. One warp counts cleanest. Hand-written rows can pay a cycle for each register-bank conflict that ptxas avoids
  with .reuse.
- profile is Nsight Compute where the deployment has it. A buffer over 8 MiB that is not all zeros
  needs a saved plan whose fill is a seed pattern: profile {plan: "<plan_name>"}. For profile_source's
  per-instruction stall reasons ask for profile: "detailed" (or "full"), or list "SourceCounters" in
  sections; the default "metrics" keeps no per-instruction page. NCU's clocks differ from bench
  (locked to base where it can lock them) and it flushes the caches between passes, so quote
  report.clock.ghz, take times from bench, and use NCU for counters and ratios.
- Compute TFLOP/s from a clock measured in the same run (the brief's power line gives the SM clock),
  not from a catalog: short launches on RTX PRO 6000 run below its sustained clock.

## 10. Tricks that measurably help
<!-- src: the pages above, and the SASS Atlas recipes for the RTX PRO 6000 wins -->

| trick | gain |
|---|---|
| 4+ independent FFMA chains per warp, rows without Y | FFMA from 2 to 1 cycle per instruction for one warp |
| Sources of different parity, or .reuse on the repeated operand | 3-source FFMA from 3 to 2 to 1 cycle |
| 2+ independent HMMA accumulators (B200, B300) | 15 to 8 cycles per HMMA |
| F2FP and I2FP instead of F2F, F2I, I2F | 4x the rate, result in 4-5 cycles instead of a scoreboard wait |
| One address instruction per load (base plus immediate offsets) | L2 read rate from 46 to 81 B/cycle per SM (B200) |
| Pad or swizzle shared rows away from 128-byte multiples | LDSM.x4 latency 85 to 29 cycles |
| Integer warp minimum with redux.sync.min (CREDUX on B200, B300) | 2.5x shorter latency than redux add |
| One elect.sync per burst of tcgen05 MMAs plus commit | 18 to 9.6 cycles per MMA |
| Phase-bit mbarrier rings instead of re-initialising barriers | about 100 of 490 cycles per tile |
| Unroll hot loops; a SASS loop that keeps ptxas's trip count can lose | saves 10+ cycles a taken branch |
| FSETP, not ISETP, on a float result (sm_120a) | 5 instead of 24 cycles |
| Two accumulators or two warps per SMSP on an MMA chain (sm_120a) | the 16-cycle pipe rate instead of 29 |

Wins over ptxas on RTX PRO 6000 with byte-equal outputs, and when they hold:
- A single-accumulator MMA chain with its loop inside one __sass__ block under
  sched(nvidia_mimicry+rows): 1.79x at one warp per SMSP, no gain at two.
- MXFP4 dequantisation with the scale folded into F2FP, hand-scheduled and unrolled twice: 1.20x over
  the best ptxas build at two to four warps per SMSP, no gain at one.
- A bank-aware 8x8 FFMA tile with .reuse: 1.07-1.08x over the best ptxas build, but only with 4
  laps per loop trip (256 FFMAs). With one lap per trip the loop overhead hides the gain, and the
  same order without .reuse runs at 0.64x.
- A win counts only against the best build ptxas can make: compileiq_start tunes ptxas's controls on
  the GPU first, where the deployment offers it.

What does not help: .reuse on an instruction without a bank conflict, packed FP for MAC rate, more
warps on a bank-conflicted stream or on HMMA (B200, B300), a scoreboard wait on a fixed-latency
producer, and FTZ for speed (operand values never change timing).

## 11. Traps

- A too-short stall gives wrong values with no fault, and more warps never protect it.
  Only the encoded stall or a scoreboard wait does. If an edit makes outputs wrong, rebuild with the
  default preset and remove your spans first.
- An encoding that disassembles can still fault (error 715) on one GPU and not another. Only a run on
  the target GPU proves an edit.
- Control words do not port between GPUs: fp64 spacing differs between B200 and the other two, and
  HMMA SASS correct on RTX PRO 6000 can be wrong on B200 and B300 (section 4).
- A store whose read-scoreboard arming row has a stall of 4 or more, under heavy store traffic, has
  stored another register's value. Keep that stall at 2 and pad with other instructions.
- Write every source operand exactly as nvdisasm prints it (FFMA R1, R2, R3, RZ): a short form
  refuses.
- A kernel shorter than a few microseconds is bound by launch overhead and the timer step, so time
  at a size where the GPU is the limit.

## 12. When a tool says no

A refusal comes back as {ok: false, code, error, hint}: branch on code and follow the hint.
- inline SASS: code is the stage (REFUSED_MATCH, REFUSED_BIND, REFUSED_SCHED and others) and
  detail.code is the cause. REFUSED_SCHED on your span: raise that span's S, or drop the span.
  REFUSED_SCHED on the compiler's rows next to your block: inline_sass {name, function, expect,
  sb_scope: "program"}, then "program+stalls", which also re-stalls compiler rows. REFUSED_REF: a
  request needs the else twin a block lacks.
  scratch_read_before_write: write a scratch register on every path before you read it, the first
  loop iteration included.
- text edit: stale (a stage) means dump again (base_sha256 moved); hazard lists the pair and the span
  field to fix (S1 a variable-latency result read without a wait, S4 a source overwritten before its read
  scoreboard, S7 a wait less than 2 cycles after the set, RAW, WAR and WAW a fixed-latency pair too
  close); sched_refused means the scheduler found no schedule for the text.
- ktime: ktime_no_budget means no free register for its stamps: use capture_mode: "direct" on
  Blackwell, a warps filter, or capture_mode: "probe", which may refuse __trace__ calls and __sass__ blocks.
- runs: pending: true means no GPU took it yet (run_result {id, wait_s} waits);
  plan_signature_mismatch means the plan's parameters differ from the kernel's.
