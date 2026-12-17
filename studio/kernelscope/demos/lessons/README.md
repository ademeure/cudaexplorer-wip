# CUDA Explorer lessons

A course in CUDA Explorer's own features, as one CUDA Explorer project
("CUDA Explorer lessons", project id `lessons`, under the picker heading
"Lessons"). It covers launch plans and runs, reading the SASS, the CUDA
trace and the SASS trace, every Warp Timeline (ktime) mode, inline SASS from
a first one-instruction block to whole GELU and RMSNorm kernels, a lab of
measurements only SASS can make, editing SASS, outputs and accuracy, and
projects and imports. Each lesson is one file built around small, real
kernels (a scale-and-shift, a GELU, a row norm, a gather, a streaming sum),
so every feature has a reason to be there.

Each file reads top to bottom, one section at a time:

1. **The header** gives the title, the GPU and the plans, a few sentences on
   what the lesson teaches, and the numbered list of its sections.
2. **Shared code** comes next when there is any: the include of
   [`common/lessons.cuh`](common/lessons.cuh) and the helpers that more than
   one section uses.
3. **The sections** follow in story order, each under its own banner. A
   section opens with what this step adds and what to look for, then holds
   its kernel or kernels, then says what the tools show about them: the
   calls (MCP and web UI), the captured replies that matter, and how to read
   them. Later sections build on earlier ones, so a lesson climbs from the
   simplest use of a feature to the harder ones. When a lesson compares (a
   CUDA kernel and its inline SASS version, before and after, buggy and
   fixed), each version is its own kernel, in the section that tells its
   part of the story.
4. **Try it** is the last section: edits to make, and what the tools should
   say about each one.

[`05_inline_sass/01_first_blocks/first_blocks.cu`](05_inline_sass/01_first_blocks/first_blocks.cu)
is the model to copy.

Each lesson ships its tool outputs in `captures/`. These are the replies of
the calls the sections walk through, recorded on the GPU the header names,
and `captures/index.json` lists every call, the GPU and the day. You can
read them without a GPU, or run the same steps yourself.

GPUs: the L4 (sm_89) wherever a feature works there, which includes most
of the SASS lab (part 06). The L4's global loads and stores read a memory
descriptor that their text never prints, and inline SASS encodes it with
`desc[AUTO]` (lesson 05-07). The RTX PRO 6000 (sm_120a) hosts part 05's
block features, part 07's whole kernels and whatever else the L4 lacks,
and the H100 (sm_90a) and the B300 (sm_103a) appear only where a lesson
compares arches. Longer kernels about the hardware itself are the
[case studies](../case_studies/README.md), and the recorded tour of every
pane is the [tutorials](../tutorial/) (`demos/tutorial`).

## Where to start

The parts build on each other. Part 01 runs a kernel and checks its answer,
02 reads its SASS, 03 and 04 look inside a run (every value, every register
write, and where the time goes), 05 writes SASS into a CUDA kernel, 06 uses
that to measure the machine itself, 07 writes whole kernels in SASS, 08 edits
compiled SASS, 09 judges outputs, and 10 brings code in from elsewhere. New
to all of it? This path takes an afternoon and touches every idea once,
starting from the gentlest step:

| Step | Lesson | What you get from it |
|---|---|---|
| 1 | [`01-01`](01_running/01_launch_plans/launch_plans.cu) | a launch plan: the sizes, the inputs and the answer a run must give |
| 2 | [`02-01`](02_reading_sass/01_provenance_and_registers/provenance_and_registers.cu) | which line of CUDA made which SASS row, and what it costs in registers |
| 3 | [`03-01`](03_traces/01_values_and_loops/values_and_loops.cu) | the value of every sub-expression for one warp |
| 4 | [`04-01`](04_warp_timeline/01_waits_and_reports/waits_and_reports.cu) | where each warp of a real kernel waits, and on what |
| 5 | [`05-01`](05_inline_sass/01_first_blocks/first_blocks.cu) | your first `__sass__` blocks: one FFMA, then a sigmoid that needs registers |
| 6 | [`06-01`](06_sass_lab/01_latency/latency.cu) | what one instruction costs on the L4, and how many warps it takes to hide it |
| 7 | [`06-04`](06_sass_lab/04_loads/loads.cu) | six ways to load a float, and the bandwidth each one gets |
| 8 | [`07-01`](07_inline_sass_kernels/01_gelu_and_rmsnorm/gelu_and_rmsnorm.cu) | whole GELU and RMSNorm kernels in SASS, checked against CUDA |

The SASS lab (part 06) is where you see what SASS buys you that CUDA cannot.
You choose exactly the rows between two reads of the clock, the register
numbers, the reuse flags, the pipe a copy runs on and how many loads are in
flight, which ptxas otherwise chooses for you, and the clock says what each
choice was worth. Its lessons go one step at a time: one warp's latency and
how many warps hide it (06-01), each unit's rate and the pipes (06-02),
register banks (06-03), memory (06-04), and then the tensor cores (06-05).

## Taking a lesson

1. **Open it.** In CUDA Explorer, open the project "CUDA Explorer lessons" (the
   project picker, under the heading "Lessons"). Each lesson is a target
   named by its id (`05-01_first_blocks`), and its file opens in the source
   pane. If the project is not installed yet, see below.
2. **Read the header**, which says what the lesson teaches and lists its
   sections.
3. **Read one section at a time.** Each section explains its kernel, then
   names the pane or the MCP call that shows the next thing and the capture
   that holds its reply. Pass the lesson's `gpu_type` on every GPU call,
   because a kernel runs only on the arch it was built for.
4. **Try it.** Each lesson ends with changes to make, and what the tools
   should then show.

The course builds every lesson with nvcc's IEEE defaults
(`--no-fast-math`), but a kernel you make yourself in CUDA Explorer builds
with fast math unless you say otherwise. Fast math changes the opcodes,
the digests and some traced values, so to reproduce a capture from a copy
of a lesson's kernel, pass `nvcc_flags: ["--no-fast-math"]` when you build
it.

## The lessons

Generated from `lessons.json` and each `lesson.json` (`python3 install.py
--readme`; `extra-tests/kernelscope/test_lessons.py` checks it is current). To choose a
lesson, read its title and the "Also shows" column. The "CUDA Explorer"
column is an index of every tool, key and refusal the lesson walks
through, for finding where a feature is taught.

For lesson 09-01, set **Keep previous H5** to 2 runs or more, in Settings or the run's save popover,
before you start. Its comparisons read a run two runs back, and by default each kernel keeps only the
previous run's .h5. Lessons whose steps read whole outputs name their own `saved` count in their plans,
so they need no change to **Saved outputs**.

<!-- lessons:begin -->
### 01. Plans and runs

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`01-01`](01_running/01_launch_plans/launch_plans.cu) Launch plans: the inputs, the launch and the answer a run is judged by | L4 (sm_89) | TOML launch plan (<function>.toml), [dims] and dims expressions, fills (seq, const, zero, randn, ...), [expected] with atol/rtol, outputs and readback, plan_generate {comments}, run {dry_run}, request input overrides, plan_broken refusals at the save, named plans (<function>@<plan>.toml) and plan: "<name>", plan_eval and launch_preview (launch_from), launch_plan's hash8, and project_run {dry_run}: the project's copy, pre-GPU refusals: block over 1024, smem over 233472, an unknown parameter, dims on a plan launch, quantized fills (e4m3_randn + scales, e4m3_uniform, ue8m0), dtype retyping a pointer, and pair layout checks, plan_name and copy_from, h5_stats on a run's output, plan_convert to python, plan_header and plan_trust | one block per row, the row staged in dynamic shared memory, 1024 threads per block, at most, FP8 E4M3 and ue8m0 block scales |
| [`01-02`](01_running/02_shapes_and_timing/shapes_and_timing.cu) One plan at many sizes, then is it faster: shapes, sweeps, bench and the ledger | L4 (sm_89) | [shapes.<name>] and default_shape, shape on run and ktime, shape_not_found refusal, [sweep] product and draw, max_points, sweep {name, function} and sweep_get paging, one [expected] for every point, run {bench} (median, cv, iters) and bench options (benchtime, warmup, l2_start), sol: {bytes} (timing.sol), vs_previous, same_as as the check of a timed run, across kernels, bench_ledger {vs}: two kernels' runs, bench_pair: two kernels in one dispatch (ABBA, outputs same), ref_set + project_build {files} + ref_compare (one function, as a bench_pair), bench_ledger text form | launch-bound vs bandwidth-bound sizes, shared-memory tree vs warp-shuffle reduction |
| [`01-03`](01_running/03_same_answer/same_answer.cu) Is it the same answer? Digests, same_as, compares and h5_diff | L4 (sm_89) | whole-buffer digests, run {same_as} and same_as_outputs, not_comparable inputs, outcome without [expected], same_as across two kernels of one file, ref_set + compare: identical vs within_tol, sass_range opcode counts, h5_diff of two runs' .h5 (atol/rtol, worst, ULP), plan shapes (check, big) and readback, bench + sol (timing.sol), bench_ledger {vs}: PARITY, unchecked | float atomicAdd order is not deterministic, shared-memory privatized histogram, tanh.approx.f32 (MUFU.TANH), erff as a polynomial (FSEL, FFMA, MUFU.EX2), 128-bit read-only loads (LDG.E.128.CONSTANT), memory-bound roofline: extra math is free |
| [`01-04`](01_running/04_sanitizers/sanitizers.cu) Bugs a passing run hides: memcheck, initcheck and racecheck | L4 (sm_89) | run {sanitize: {tool: "memcheck"}} on a run that passes, sanitizer_found: memcheck's finding leads a failing reply, sanitizer.faults: access, space, thread, block, address, sass context, source.line, run {sanitize: {tool: "initcheck"}}: a read of memory nobody wrote, status clean: what each tool can and cannot see (device heap, shared memory, plan buffers), run {sanitize: {tool: "racecheck"}}: hazards mapped to SASS rows and source lines, same_as digests: identical buggy output, and is it deterministic?, plan shapes with their own [expected], sass_provenance rows: STS/LDS vs ST.E/LD.E, and the hoisted load, several versions in one file: buggy, fixed, rewritten | device heap (malloc and free in a kernel), global vs shared memory accesses (ST.E/LD.E vs STS/LDS), a stencil's halo, \_\_syncthreads (BAR.SYNC) and warp shuffle (SHFL.DOWN), independent thread scheduling (Volta and newer) |

### 02. Reading the SASS

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`02-01`](02_reading_sass/01_provenance_and_registers/provenance_and_registers.cu) What the build costs in registers, and which source made each SASS row | L4 (sm_89) | build reply kernels[]: registers, reg_cap, stack_bytes, local_mem: arrays vs spills, dyn, top lines, live_peak and live_top, math: the fast-math default, A/B/C kernels in one file + run {bench, same_as}, the splitter and its identity proof, sass_provenance by part and by line, sass_provenance opcodes, key, rows, plain -lineinfo view, inline chains into a shared header, sass_range footer sums, live and bytes-in-flight columns, register map (artifact_slice register_map) | local memory: per-thread, cached like global memory, register caps from \_\_launch_bounds\_\_, warp shuffle (SHFL.BFLY), the exact reciprocal's slow-path subroutine (\_\_frcp_rn) |
| [`02-02`](02_reading_sass/02_why_rows_wait/why_rows_wait.cu) Why does this row wait? Control words, the latency pane, pipelines and banks | RTX-PRO-6000 (sm_120a) | control words: stall, yield, scoreboards set and waited on, sass_deps: setters, readers, scoreboard waits, in-order queues, latency pane: the class table and its provenance, sass_pipe mem_cycles: the global load at L1, L2, DRAM and almost free, sass_pipe format tsv: each row's issue cycle, why and setter as columns, model vs measurement: ktime quick, l2_start, sass_pipe: the one-warp pipeline walk (t, unit, why, stall, bank), sass_pipe mem_cycles and warps, sass_pipes: each form's pipe, sass_banks: bank reads and reuse hits, sass_range bank cycles and bank_stall_hides | scoreboards on variable-latency loads, constant loads (LDC) on sm_120a, FMA heavy and lite pipes, register-file banks (two, by parity) and the reuse cache (.reuse) |
| [`02-03`](02_reading_sass/03_builds_and_proofs/builds_and_proofs.cu) What an edit changed, which build this is, and whether to trust the decoding | L4 (sm_89) | sass_diff {a, b, function}: version ids and names as sides, normalized diff: registers and labels by first use, hunks: equal (renamed), insert, replace, delete, resources and vs_previous (b minus a), same_version refusal, project_build {files}: a version posted as edits of the lesson's file, defines_list: the build's own set, and any set described without a build, per define: uses, makes_active, makes_excluded, source_preprocessed: excluded_lines, project_artifact refusal: a project target takes no -D, compile_advisor: nvcc phases and the ctadvisor report, crossval_rw and crossval_asm: verdicts, skips and advisory rows, a failed proof read to the bit (diff_bits), one target built for two arches, register pane: the verify buttons | \_\_restrict\_\_ and read-only loads (LDG.E.CONSTANT), 128-bit loads (LDG.E.128.CONSTANT), nvcc phases: front end (cicc), ptxas, the global-memory descriptor, hidden in sm_8x text, predicated loads (@!P0 LDG), the exact divide's slow-path subroutine (\_\_fdiv_rn) |

### 03. CUDA trace and SASS trace

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`03-01`](03_traces/01_values_and_loops/values_and_loops.cu) Every value of every sub-expression, from one line to a loop | L4 (sm_89) | CUDA trace (trace) of one warp, parts: the splitter's sub-expressions, and the build's identity proof, trace_get as a matrix, as JSON and lane by lane, trace_get filters: lanes, lines, parts, iter, trace_get paging: offset and limit, trace_list and its flags, sass_provenance by part id, a loop in a trace: one row per iteration, device_iter_cap and the partial summary, \_\_trace_diff\_\_ blocks and \_\_trace\_\_ points, the block trace (trace scope block): iters, truncated, first_diff, trace_get side: sass or ref | softplus turns linear above a threshold, and log1pf keeps the digits log(1 + e) loses, the online softmax: a running max and a sum rescaled when the max grows, \_\_expf (fast) against expf (accurate): one ulp apart |
| [`03-02`](03_traces/02_diffs_and_nans/diffs_and_nans.cu) Where two versions part, and where a NaN is born | L4 (sm_89) | trace_explain against a reference trace, trace_diff: per-thread divergence, stored as tdiff@1, two kernels of one file paired part by part, changed parts, the first divergence, one-sided records, trace_list kind all, nan_inf: the first NaN or Inf and its part, trace_explain alone: every NaN and Inf part, the ! marks in trace_get, [expected] verdicts: nan and inf counts, named plans (@drifted) and plan shapes, A/B kernels in one file, bench with sol, sass_provenance of one part, by opcode | f32 range: expf overflows above 88.72, IEEE inf and NaN rules, MUFU.EX2 and its range reduction, warp shuffle reductions (SHFL.BFLY) |
| [`03-03`](03_traces/03_sass_trace/sass_trace.cu) Every register write of a warp, and the last ones before a fault | L4 (sm_89) | SASS trace (sass_trace): warps {first, count} and {cta, warp}, sass_trace_get as hex, auto, i32, f32 and bf16x2, filters: opcode, dest, rows, lanes, collapse_uniform, format table and rows, offset and limit, the identity and numeric gates, and the register cost, a faulting run's refusal (REFUSED_RUN, CUDA error 700), capture_mode crash: stopped warps, last row, suspects, run sanitize: memcheck mapped to the SASS row and source line, sanitize initcheck: clean on a faulting run, A/B kernels in one file: the faulting kernel and its fix, plan shapes for sanitizer runs | bf16 to f32 is a 16-bit shift (PRMT), an f32 pair to bf16x2 is one F2FP.BF16.F32.PACK_AB, unsigned index arithmetic wraps at 2^32 (IMAD.WIDE.U32), an overrun into a neighbouring buffer does not fault |

### 04. Warp timeline

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`04-01`](04_warp_timeline/01_waits_and_reports/waits_and_reports.cu) Where each warp waits, and how to ask a capture questions | L4 (sm_89) | ktime, the default (detailed) capture, points: entry, exit, sb_wait, bar, region, waits named by producer row, summary_only and quick, latency: exposed, total, total-global, points: classes, kinds, opcodes, force, skip, sass_provenance, ktime_report: sections, by, buckets, top, ktime_report by_sm, ktime_report warp_table and warp_cols, ktime_query: .schema and SQL (median, pctl), $from run_id, loop points under loops last (n/c) | scoreboards (SASS wait masks), BAR.SYNC and the slowest warp, LDG and LDS latency, hidden and exposed, warp shuffle reduction (SHFL.BFLY), CTA waves per SM |
| [`04-02`](04_warp_timeline/02_capture_modes/capture_modes.cu) What a capture costs, which mode to pick, and did the change help | L4 (sm_89) | ktime {check: true}, blockers and the read-back budget, plan_only, ktime capture_mode lifetime, lifetime against detailed: what each costs, ktime_report by_sm and occupancy accounting (tail), ktime_query waves view, warps filter: ctas, warp_in_cta, early/late, timebase, ktime capture_mode probe, probe {events, warps_per_cta, ctas}, \_\_mark\_\_ in a loop, ktime_query: stamps.fire, mark_ticks, mark_steps, project_build {files}: an edit as a new version, register_mode lower-occupancy, ktime by version_id, ktime_diff (comparable, paired points, kernel cycles), run bench timing.prev | one 1024-thread block per SM (sm_89: 1536 threads an SM), the last wave (tail), %globaltimer (1024 ns tick on the L4), a bandwidth-bound row reduction: every tile waits in the DRAM queue, 128-bit loads (LDG.E.128), loads in flight per warp (unrolling) |
| [`04-03`](04_warp_timeline/03_loops_and_marks/loops_and_marks.cu) Loops and stages on the Timeline: loop modes, __mark__ and dependency edges | RTX-PRO-6000 (sm_120a) | ktime loops: last (with its loop box), immediate, ring, ring_bytes and register_mode, log_overflow (refused outside direct), ktime {check: true} and plan_only, ktime_query: stamps, loop_totals, warnings, \_\_mark\_\_ stage marks and their rules, ktime_marks (where each mark landed), points.marks, dependency edges (>edge, <edge), ktime warps filter (ctas), ktime_report: marks, dependency edges, critical chain, ktime_query views: mark_ticks, mark_intervals, mark_steps, edge_iters, consumer_slack, critical_chain | a data-dependent trip count (CSR rows), dependent gather loads (x[col[j]]), warp specialization: a producer warp and consumer warps, named barriers (bar.sync / bar.arrive) |
| [`04-04`](04_warp_timeline/04_hard_kernels/hard_kernels.cu) Hard kernels to time: one at its register cap, and one that never finishes | RTX-PRO-6000 (sm_120a) | ktime capture_mode direct, ktime {check: true}: registers, record size, log K, quick and its unmeasured points, loops immediate (direct's firing log), log_overflow ring / cap, warps.cta_ranges, points.classes, ktime_query on the firing log (stamps, mark = log), ktime capture_mode hang (deadlock / livelock verdict, hang_groups), CUDA trace hang verdict, trace_get, trace_explain, plan shapes and timeout, run same_as digests, cooperative launches in the plan | \_\_launch_bounds\_\_ and the register cap, a register-blocked SGEMM (8 x 8 accumulators per thread), block residency: a 1024-thread block per SM, a grid barrier needs every block resident, cooperative launch and grid.sync() |

### 05. Inline SASS

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`05-01`](05_inline_sass/01_first_blocks/first_blocks.cu) Your first __sass__ blocks, from one FFMA to a block that needs registers | RTX-PRO-6000 (sm_120a) | \_\_sass\_\_ in/out binders, marker loop, register binding, inline_sass dry run, control spans, A/B kernels in one file + run {same_as}, block trace, scratch registers V_f, V_k, V_f2, V_c01, V_c23 and V_c45, pool_source: entry, released@N, grown, !x last-use release, on_pressure auto / strict / grow, register count growth (regcount before/after), live-register column | budget law: at a count of N, R0..R(N-3) are usable, exp2 on the FMA pipe: polynomial plus exponent bits |
| [`05-02`](05_inline_sass/02_memory_and_branches/memory_and_branches.cu) Memory and branches in a block, from 128-bit loads to a loop that exits | RTX-PRO-6000 (sm_120a) | in_64 pointers and $p.64 addresses, LDG.E.128 / STG.E.128 into Q groups, desc[AUTO]: materialized vs reused (desc_ur, desc_materialized), alias binders in(v = x[i]), out(o = y[i]), inout(w = h[i]), widths _64 / _128 and $v.x..w, scratch predicates VP_keep and UVP_bit, guarded rows (@VP_off, @!VP_keep) and rows that set predicates, block-local labels: forward branch and back-edge loop, BRA.U on a uniform predicate, R2UR into a uniform scratch register, EXIT in a block (the automatic fence), control-flow refusals: unreachable row, label outside the block, block trace refuses an EXIT block, A/B kernels in one file + run {same_as} | the memory descriptor: a uniform register pair every global load and store names (sm_90 and newer), LDG.E.128.CONSTANT: nvcc's read-only load for a const \_\_restrict\_\_ pointer, uniform datapath: UR registers and UP predicates, one value per warp, an EXIT ends the thread: later stores never run |
| [`05-03`](05_inline_sass/03_instances_and_block_trace/instances_and_block_trace.cu) Instances and the block trace, from an unrolled block to the firing that went wrong | RTX-PRO-6000 (sm_120a) | block instances (#pragma unroll): the instances list, per-instance registers and branch distances, two blocks in one kernel: block 0's inout feeds block 1's in, source line -> one row per instance, A/B/C kernels in one file + run {same_as, bench}: identical, differ, \_\_sass\_\_ block inside a loop (inout binders), block trace: trace {scope: "block"}, blocks: [i] and iters: N (firings per point), complete vs partial captures, \_\_trace\_\_ points outside a block, point_values and first_diff, trace_get on either side, reference: false, marks: false | #pragma unroll: the compiler copies the loop body, the block included, a block is a fixed point in ptxas's schedule: issue the loads before it, guard rows instead of branching on per-lane data, MUFU.EX2, FMNMX (min/max chosen by a predicate operand) |
| [`05-04`](05_inline_sass/04_timing_a_block/timing_a_block.cu) Timing a block with .mark, .begin/.end and __mark__ | RTX-PRO-6000 (sm_120a) | \_\_mark\_\_ in CUDA, .mark and .begin/.end in a \_\_sass\_\_ body, ktime_marks: list, add, remove (pane marks), why a mark is not placed (the marker build, patch 0), ktime {points: {marks: true | [names]}}, summary.marks and mark_intervals, a bracket's cycles, ktime_report's marks section, sass_deps | LDG.E.128 and its scoreboard, a load's latency lands on its first reader |
| [`05-05`](05_inline_sass/05_scheduling_and_force/scheduling_and_force.cu) Who writes the control words: scheduling modes, pinned spans, raw words and force | RTX-PRO-6000 (sm_120a) | inline_sass mode: nvidia_mimicry (the default), exact, conservative, spans echo (spans: true), mode_diff, pinned control spans and the wait-mask exception (pin_notes), A/B kernels in one file + run {same_as}, run compare of two patches (ref: a version, patch_id), sb_scope, floor refusal with explain and fix, sched(...) block option (block override), one scheduling mode per patch, raw registers (R40) and register-count growth, .word raw instruction words: arch(...), sched(exact), a span on every text row, the raw_words marker and its floor audit, plan [expected] judging a microbenchmark, force: request key, block option, dry-run preview, the forced marker (refused_mode, shipped_mode), raw_register_not_free, project_build {files}: edited copies of this file, then the file as written, verify: inline | MUFU.RSQ (variable latency, scoreboard), fixed-latency FMUL/FFMA spacing, dependent FADD issue spacing on sm_120a (no interlock below the floor), CS2R SR_CLOCKLO, the 128-bit instruction word and its control bits |
| [`05-06`](05_inline_sass/06_atlas_and_playground/atlas_and_playground.cu) Spell SASS the way the assembler reads it, then ask the hardware: the ISA atlas and the playground | RTX-PRO-6000 (sm_120a) | inline_sass dry run: atlas (exact, reordered, close, guess; use, differs), immediates in any spelling, A/B kernels in one file + run {same_as}, refusal anatomy {ok, stage, code, error, detail}, REFUSED_BIND codes: vsass, assemble, write_to_in, scratch_read_before_write, width_mismatch, build-time syntax refusal, REFUSED_PATCH (spelling read back differently), project_build {files}: an edited copy of this file, then the file as written, kernel_new {template: sass_playground} (+ New, Alt+N), dry run, inline_sass {function} dry run: one kernel's block, unpatched_functions, template_unavailable refusal, the playground's binders and result slots, run: Execution > Overview values, a named plan: new inputs without a rebuild, block trace and its verdict (trace_list) | bf16 round-to-nearest-even by integer add, FMNMX min/max by predicate, and with NaN, SHF, LOP3.LUT, IADD3 forms, MUFU.RCP / MUFU.RSQ on 0, -0, inf, NaN and denormals, F2I rounding and saturation, the canonical NaN 0x7fffffff |
| [`05-07`](05_inline_sass/07_calls_and_arches/calls_and_arches.cu) Inline SASS beside a CALL and a jump table, on the L4, and across four arches | RTX-PRO-6000 (sm_120a) | a \_\_sass\_\_ block in a function with a CALL.REL.NOINC subroutine, a \_\_sass\_\_ block in a function with a BRX jump table, the edit re-bakes the CALL's return address; BRX words and tables unchanged, schedule_verdict unverified: changed outside nvidia_mimicry's fill, REFUSED_SCHED on ptxas's rows with explain (headline, cause, fix), sb_scope program+stalls, sass_trace refusal (sasstrace_sched_verify), global loads and stores in a \_\_sass\_\_ block on sm_89 (LDG, STG; plain or desc[AUTO]), inline_sass dry run: desc_ur, desc_materialized (the function's pair or the block's own load), sched.hidden_desc_words, hidden_desc_min_gap; mode_diff unsupported, refusals on sm_89: sched_mode, descriptor_not_dominating, hidden_desc_ur, sass_textedit {read_only: true}: a refused build's listing, block trace on sm_89: the traced kernel built alone, one project target built for sm_89, sm_90a, sm_103a and sm_120a (project_build {gpu_type}), register binding and scheduler-filled control spans per arch, sched.raised (a compiler row raised before the block), sass_deps on a block row, A/B kernels in one file + run {same_as} on each GPU, project_build {files}: edited copies of this file, then the file as written | IEEE f32 divide: FCHK and the slow-path subroutine (CALL.REL.NOINC ... RET.REL.NODEC), switch lowering: LDC from c[0x2] + BRX (vector) or BRXU (uniform), sm_89's hidden global-memory descriptor (ULDC.64 UR4, c[0x0][0x118]; no desc[...] in the text), where ptxas loads the descriptor, and why a block needs that load before it, int8 to f32 with the 2^23 magic number (LOP3, PRMT, FADD), against I2F.S8, MUFU.RCP + one Newton step (FFMA), scoreboards: variable-latency results and load read barriers |

### 06. SASS lab: what only SASS can do

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`06-01`](06_sass_lab/01_latency/latency.cu) Latency: what one instruction costs on the L4, and how many warps hide it | L4 (sm_89) | a CS2R clock harness in a \_\_sass\_\_ block, with ten out binders, scratch names reused across a block's sections (V_x, D_t0, D_t1), \_\_sass\_\_ loops: a label, BRA and a scratch counter, EV and OV scratch: an even or an odd register, control words in the SASS dump: stalls versus scoreboards (W, B), run {detail: full, readback: all} of a small output, plan [expected] on a counter of wrong threads, h5_stats of a run's output, plan [sweep] over warps per SM, sweep {bench} | the latency of FFMA, IMAD, IADD3, HFMA2, MUFU, SHFL, LDS and DFMA on sm_89, fixed-latency rows are not interlocked; variable-latency results are scoreboarded, four schedulers an SM, one instruction a cycle each, latency hiding by Little's law: occupancy versus independent work (ILP), fp64 on an L-series or GeForce-class GPU |
| [`06-02`](06_sass_lab/02_throughput_and_pipes/throughput_and_pipes.cu) Throughput and pipes: how many of each instruction the L4 starts a cycle | L4 (sm_89) | five \_\_sass\_\_ blocks in one kernel, \_\_syncthreads() between them, in(s): a shared array's address through a binder, QV and DV scratch as 128- and 64-bit results, stalls and scoreboards in the SASS dump: a unit's spacing, six scoreboards a warp, sass_pipes: each form's pipe, with its provenance (measured or assumed), control words in the SASS dump: S2 on one pipe, S1 across two, run {detail: full, readback: all} of a small output, h5_stats of a run's output, plan [sweep] over warps per SM: a measurement of an assumed table row | issue intervals on sm_89: FFMA, MUFU.EX2, LDS, LDS.128 and DFMA, one row a cycle per scheduler; one shared memory per SM, shared memory: 128 B a cycle, of which a 4-byte LDS gets half, Little's law per unit: rows in flight = latency / issue interval, the ALU and FMA pipes of a scheduler, and IMAD.MOV.U32 as a copy on the FMA pipe |
| [`06-03`](06_sass_lab/03_register_banks/register_banks.cu) Register banks and .reuse: the same sixteen FFMAs at 3, 2 and 1 cycles each | RTX-PRO-6000 (sm_120a) | EV and OV scratch: choosing a register's bank, .reuse flags in a \_\_sass\_\_ row, sass_banks: register-file reads per bank and reuse hits, sass_pipe: the one-warp pipeline walk and its bank column, A/B/C kernels in one file, a CS2R clock harness, h5_stats of a run's output, plan [sweep] over warps per SM | two register banks by register parity, one read a cycle each, the operand reuse cache: one entry per source slot, why SASS GEMMs set .reuse |
| [`06-04`](06_sass_lab/04_loads/loads.cu) Six ways to load a float, and the bandwidth each one gets on the L4 | L4 (sm_89) | global loads in a \_\_sass\_\_ block on sm_89: desc[AUTO] and the hidden descriptor, LDG forms: .E, .64, .128, .CONSTANT, and offsets in the address, scratch groups (DV, QV) as 64- and 128-bit load destinations, scoreboards in the SASS dump: what each FADD waits on, six kernels in one file sharing a CUDA prologue, plan [sweep] over warps per SM, sweep {bench}, run {bench, sol} against the DRAM roof | Little's law for memory: bandwidth = bytes in flight / latency, coalesced warp-contiguous streaming, the read-only path (.CONSTANT), the L4's 300 GB/s DRAM |
| [`06-05`](06_sass_lab/05_tensor_cores/tensor_cores.cu) The L4's tensor cores: one HMMA's latency, and four formats' rates | L4 (sm_89) | HMMA, QMMA and IMMA rows in a \_\_sass\_\_ block: register groups as tiles (QV, DV), .ROW and .COL, CS2R SRZ: zeroing a pair of a scratch group, a NOP the scheduler adds: a wait longer than a stall field holds, plan [expected] on a counter of wrong threads, plan [sweep] over warps per SM, sweep {bench}, run {detail: full, readback: all} of a small output | HMMA and QMMA on sm_89 are fixed latency (the stall is the wait); IMMA is scoreboarded, the latency of a dependent HMMA.16816.F32, fp16, fp8 and int8 tensor rates on the L4, measured against the datasheet, the L4's tensor peak from first principles: operations a cycle x SMs x clock, Little's law for tensor cores: independent accumulator tiles a warp |

### 07. Whole kernels in inline SASS

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`07-01`](07_inline_sass_kernels/01_gelu_and_rmsnorm/gelu_and_rmsnorm.cu) Whole kernels in inline SASS, from an elementwise GELU to an RMSNorm row | RTX-PRO-6000 (sm_120a) | a whole kernel in one \_\_sass\_\_ block, in_64 pointer binders and an out_128 binder, scratch groups DV and QV, and register growth (pool_source), on_pressure strict refusal, desc[AUTO] materialized, block-local loops (labels, back edges), scratch held across loops, an out binder read inside the block, BAR.SYNC in a block (explicit span, pinned), control spans and scoreboard waits (sass_deps), A/B kernels in one file + run {same_as}, bench_pair: two kernels in one dispatch on one board, outputs "same", block trace with \_\_trace\_\_, marker_twin_not_runnable refusal, ktime on the patched kernel and on A, run {bench, sol: {bytes}}: timing.sol, a bench's share of the DRAM roof | 128-bit loads and stores (LDG.E.128, STG.E.128), MUFU.TANH and MUFU.RSQ, warp butterfly (SHFL.BFLY), shared memory (STS, LDS) and BAR.SYNC, memory-bound kernels: hand-written SASS can only tie |

### 08. Editing SASS

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`08-01`](08_editing_sass/01_edits_and_versions/edits_and_versions.cu) Edit a kernel two ways: its machine code as a patch, its source as versions | RTX-PRO-6000 (sm_120a) | sass_textedit dump (ctrl spans, base_sha256), check_only: the scheduler of record's verdict, the hazard gate's refusal (ctrl mode manual), ctrl modes auto, pins and manual, apply: a patch id, run {patch_id, compare}, plan shapes in a compare, History diff (sass lens), patches, patch_history undo and redo, edits as builds: project_build {files} (write_back, vs_previous, undo), versions and version ids, run timing.prev, run {compare, ref: a version}, exp_tree, undo_list, bookmark, state, run {version_id}, checkout refused for a request with no principal (person_only), and the way back by text, run {bench, sol: {bytes}}: timing.sol, the share of the DRAM roof (in a compare, of the side under test) | L2 eviction hint .EF (evict first) on LDG and STG, control words: stall, yield, scoreboards, 128-bit vector loads (LDG.E.128) |

### 09. Outputs and accuracy

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`09-01`](09_outputs_accuracy/01_buffers_and_accuracy/buffers_and_accuracy.cu) A run's buffers as HDF5, and how far an output is from the right answer | L4 (sm_89) | the run .h5 (h5_path): x as its param name, out_y for an output, head readback: a glimpse first, full buffers paged home on open, run {capture: "both"}: inputs kept whole, h5_meta (datasets, attrs, fetch: false), h5_stats (numel, NaN and zero counts, mean, histogram), h5_slice (offset and count window, [rows, cols] row view), h5_diff of two kernels' runs (allclose, worst [row, col], exact), h5_diff ulp: numscope's ULP layer (max, p99, histogram), h5_accuracy: error heat map and worst-point scatter, h5_list scoped to an artifact, not_found refusal lists the datasets, numscope_diff refusals: one file with out_ and ref_ pairs, or bundles, project_build of an edited file: a version to compare against, run {compare: true, ref: <a version>}: out_y and ref_y in one .h5, numscope_diff {diff_h5}: bits correct, within N ULPs, bias, diagnosis, HTML report, plan readback = { y = ... }: the whole output in the .h5 | expf overflows f32 above 88.72, the log-sum-exp (max-subtracted) softmax, f32 rounding grows along a running total, Kahan (compensated) summation |
| [`09-02`](09_outputs_accuracy/02_compare_values/compare_values.cu) A/B values of two versions, side by side: compare and comparison_get | L4 (sm_89) | compare {a, b}: SASS rows aligned across two versions (match tiers exact, anchored), why versions, not two kernels: compare pairs functions by name, structural-only compare (trace_a and trace_b: none), values per aligned row, projected from each version's CUDA trace, summary.first_divergence (lane, values, source line), comparison_get: pages, changed_only, format json (the row metric), series, comparability and caveats, contrast: run {compare, ref: a version} and trace_diff, project_build {files}: the edit as a new version, ids passed with $from | FMNMX: f32 min/max with an immediate, symmetric int8 quantization ([-127, 127]) |

### 10. Projects and imports

| Lesson | GPU | CUDA Explorer | Also shows |
|---|---|---|---|
| [`10-01`](10_projects_imports/01_projects_and_programs/projects_and_programs.cu) Kernels in several files, and launch chains: projects and program plans | L4 (sm_89) | the course as a project: a target that includes the shared header, project_build: a target's artifact, the proof across files, project_entries, plan {project, target}, project_run, sass_provenance by line across files, project_trace and trace_get, project document (lineinfo-split/project@2): project_save, write-back of posted files (write_back), conflict refusal, sass_diff: two projects, the same machine code, project_delete (dry run, expect_doc_sha256), program plan: [buffers], [[steps]] target::function, [expected] sha256, project_run {program, dry_run: "submit"}: one KernelBox item, shared buffers, project_run {program}: the end state judged byte for byte, timing.chain, program_no_readback refusal, one step alone: plan {project, program, step} and inputs_note, a step's time and a step swapped: programs that differ by one step | warp shuffle (SHFL.BFLY), 128-bit loads and stores (LDG.E.128, STG.E.128), the simplest deterministic grid-wide sum is two launches, because blocks of an ordinary launch cannot wait for each other, integer-valued floats add exactly in any order while every sum fits in 24 significant bits |
<!-- lessons:end -->

## Install, check, record

```bash
python3 install.py --list
# install every lesson: one project, one target per lesson (build, patch, plans)
python3 install.py --mcp "$KERNELSCOPE_MCP_URL"        # token from $KERNELSCOPE_MCP_TOKEN
python3 install.py --base http://127.0.0.1:8321        # ... or a serve's HTTP API
# one lesson's steps: the build-side ones only, or all of them on its GPU
python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 06-01 --check --no-gpu
python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 06-01 --check
# ... and write their replies into captures/
python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 06-01 06-02 --record
# re-record some steps' captures and keep the rest (list the build steps they need too)
python3 install.py --base http://127.0.0.1:8321 --only 05-07 --record --steps switch_build,switch_refused
# a staging copy holding only some lessons (another project id)
python3 install.py --mcp "$KERNELSCOPE_MCP_URL" --only 06-01 --project my_staging --check
```

Installing saves the project (the shared files and every lesson's file, one
target each), then per lesson builds its target for its arch, patches its
`__sass__` blocks (`inline_sass`, verified before the reply) and saves its
plans on the target and the project. When every `__sass__` block of a lesson
has an `else` body, the lesson states a reference twin (`<name>__ref`), which
a compare builds when it asks for it; no build or install pins it. The twin
has no plans of its own: it launches with its kernel's. A lesson that checks a
SASS kernel holds the CUDA kernel it must match in the same file, and holds
B's run to A's with `run {same_as}`. `--check` and `--record` run the
lessons grouped by GPU type, so one warm GPU container serves them back to
back.

A lesson's `steps` are tool calls in order (an MCP tool name; over HTTP the
op of the same name). `name` defaults to the lesson's target artifact;
`"$project"`, `"$target"` and `"$artifact"` stand for the project id, the
target id and the artifact name. A step may `expect` things of its reply (a
JSON pointer `at` and one of `equals`, `in`, `min`, `max`), may take an
earlier step's value as an argument (`{"$from": "<step id>", "at":
"/run_id"}`), and may `capture` the reply (`{"text": "/ptr"}` keeps one text
field, `{"keep": [...]}` some pointers, `{}` all of it). `--record` writes the
captures after scrubbing them: timings and the execution block go, URLs,
host paths and GPU board ids are redacted. The checks are robust (opcode
counts, verdicts, wide bounds; never a tight timing). Exit status 1 names
every lesson that failed.

Re-record or capture a tutorial, lesson or case study only while someone is
editing that piece, never as a pre-warm, because none of it is final. A source edit that makes a recording
stale lands with the recording marked unverified. A smoke never runs, times or
ktimes a course kernel in a store people see; it uses its own scratch kernel.

## Layout

```
lessons.json                 the project (id, name, picker heading), shared files, parts in order
common/lessons.cuh           helpers the lessons share
05_inline_sass/              a part: NN_<part>
  01_first_blocks/           a lesson: NN_<slug>; its id and target are 05-01_first_blocks
    first_blocks.cu          // LESSON 05-01: <title>.
                             // GPU: <gpu> (<arch>). Plans: <function>.toml, ...
                             // a few sentences on what it teaches
                             // Sections:
                             //   1. ...   (one item per section, Try it last)
                             <shared code: the include, helpers two sections use>
                             // =====================================
                             // 1. <section title>
                             // =====================================
                             // what this step adds and what to look for
                             <the section's kernels>
                             // what the tools show, with the captures that show it
                             ... one banner per section ...
                             // N. Try it  (comments only, the end of the file)
    <function>.toml          one launch plan per kernel function (docs/LAUNCH_PLAN.md);
                             a named plan is <function>@<plan>.toml
    lesson.json              {schema: "kscope-lesson@2", title, gpu_type, arch,
                              kernelscope: [...], hardware: [...], steps: [...]}
    captures/                the recorded replies of the steps that capture, and index.json
```

`extra-tests/kernelscope/test_lessons.py` holds every lesson to this shape: the numbering, the
header with its list of sections, one banner per listed section with Try it
last, every kernel inside a section, an explanation in every section, a plan
per kernel binding exactly its parameters, a GPU that matches the arch,
steps whose tools and keys exist and no reference twin, and captures that
match the steps and hold no URL, host path or board id.

## Writing a lesson

The comments are the lesson, so write them the way you would explain the
kernel to a colleague sitting next to you.

- Use whole sentences with normal grammar, and keep the small words
  ("the", "a", "because", "so") that make a sentence flow.
- Put the point first and the reason after it. Join ideas with words like
  "because", "so" and "but", not with chains of colons, semicolons, arrows
  and slashes.
- Explain each term the first time it appears (a binder, a scoreboard, a
  marker loop), and point to the lesson that owns a concept instead of
  explaining it twice.
- Put each explanation next to the code it is about. What a section's
  kernel does goes above it, and what the tools say about it goes right
  after it.
- Be exact about names, numbers and units, and say which capture a number
  comes from (`captures/09_sigmoid_bind.json`). Quote a captured reply only
  when the reader needs its exact text, and say in prose what it means.
- Refer to code by its text, not by its source line number, because line
  numbers move whenever a comment changes. SASS row indices and addresses
  are fine, since they depend only on the code.
- Never quote a splitter temporary by its numbered name (`t16`). The
  splitter picks its temp prefix from every word of the file, comments
  included, so quoting one renames the temps on the next build.
- Use lists for things that really are lists (pool sources, edits to try)
  and prose for reasoning. Keep lines within about 80 columns, in ASCII.
- Compared kernels share one file, and a build or a whole-file patch acts
  on every kernel in it. When a traced block is written directly in the
  requested kernel, the block trace patches only that kernel (lesson 05-07).
  A block in a device helper can make the trace patch other kernels in the
  file too. A whole-file patch refuses when its blocks ask for
  different scheduling modes (lesson 05-05), and a read of a capture can
  list a kernel that did not run, with no values (lesson 05-03). When a reply
  does this, say which kernel it names and why, in the section where it
  happens.

## Adding a lesson

Copy a lesson of the same kind into the next free number of its part, or add
a section to the lesson whose story it continues. Keep the code short and
the use case real, and put compared versions in the same file. Record before
you write the explanation, because a lesson states only what its captures
show. Capture files are named `NN_<step id>.<txt|json>`, NN counting the
captured steps from 01, so a lesson with sections prefixes its step ids by
section (`ffma_bind`, `sigmoid_bind`) to keep them unique. Regenerate the
table (`python3 install.py --readme`) and run `install.py --only <id>
--record` on the GPU.
