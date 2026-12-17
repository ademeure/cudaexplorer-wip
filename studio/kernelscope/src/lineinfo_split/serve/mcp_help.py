"""The KernelScope MCP ``help`` tool: what ``initialize.instructions`` has no
room for (Claude Code keeps only ~2 048 characters of them).

Topics are static text from this module and the op table, except
``tutorials``, which reads the shipped tutorial registry and this serve's installs
(serve/tutorial_help.py), ``deployment``, which reads the operator's notes
and the GPU boundary registry, and ``tools``, which reads the tool catalog. An MCP-only agent needs no repo paths or shell,
and every tool a topic names exists (tests/test_mcp_help.py).
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple
from kerneltools import guides as _guides
from rsi_core import mcp as _mcp
from rsi_core.arches import ur_max_index as _ur_max

from .. import plan_slow

TOPICS: Dict[str, str] = {
    "start": "start here: the shortest path to a measured speedup, the tool that answers each "
             "question, and when to write inline SASS",
    # the shared agent guides (kerneltools.guides), each with its own one-line summary
    **_guides.GUIDES,
    "keys": "what each request key means; with tool: \"<name>\", every key of that tool",
    "sass_atlas": "SASS mnemonics for the installed architectures (chapters 00_index..10_inline_sass_idioms, plus startup)",
    "results": "reply size (max_bytes, outlines, get_page), detail levels, the brief a GPU verb "
               "leads with, and a kernel's earlier results",
    "lenses": "each pane (lens) of the web UI and the tool that reads it",
    "inline_sass": "__sass__ blocks: the steps, binders, operands, spans, refusals, the else twin, "
                   "examples",
    "inline_sass_reference": "every word a __sass__ block takes (binders, widths, options, presets, operands, "
                             "register classes, span fields, directives, control flow), one per line, with "
                             "example kernels that build",
    "inline_sass_refusals": "every refusal code a __sass__ block's build can give, by the stage that refuses, "
                            "with what it means and its fix",
    "vsass": "virtual registers in sass_textedit text (V0, D0, Q0, UV0, VP0): the steps, .vreg, "
             ".set, .repeat, an example",
    "loop": "the optimization loop step by step, pairing with a person, refusals and traps, costs",
    "speed": "what makes a call slow without changing the kernel (fills a CPU draws, a run per point, building "
             "every kernel of a file), the fast form of each, and the slow_plan refusal",
    "plans": "the TOML launch plan: the steps, its keys, [shapes] points, [sweep], an example",
    "defines": "a plan written in the .cu file (/* #plan */ blocks), [defines] and [sass_defines], #NAME in a "
               "__sass__ row, and a sweep over a SASS define against a reference point, with an example",
    "fills": "every buffer fill of a launch plan or a program's [buffers], and its keys",
    "climb": "a judged hill climb on a repo task: the tasks, the arch a GPU builds them for (B200 too), "
             "init, try, the reads and what a try refuses",
    "sides": "a B200/B300's two die sides: placing buffers ([places]), the sm_side map, proving locality, "
             "the two-side demo",
    "code_cold": "a kernel's code cold at a level inside the timed launch (near L2, far L2, DRAM): the prologue "
                 "to paste, the plan, the probe and the reply's code_cold",
    "plan_keys": "every launch plan key: its values, default, a one-line example and the plan check's answer to "
                 "a wrong value, with minimal plans to copy",
    "tools": "the tools the default menu leaves out, one line each, and how to list every tool",
    "deployment": "what this server's operator says about it, and the GPU boundaries a call can name, "
                  "with the operator's note on each",
    "tutorials": "the starter gallery and installed examples; name: "
                 "\"<tutorial>\" answers one whole",
    "ktime": "which capture answers which question: the capture modes, loops, points, reading a run, and "
             "what a reply says it left out",
}

KEYS = """\
Keys shared by many tools mean one thing everywhere, so their docs are written once, in shared_keys below. name is the artifact (a built kernel), function the kernel symbol, patch_id a recorded SASS patch (0 = the original, which on an inline SASS build is its marker twin and never runs) and id a project id. grid, block, shmem/smem, args, input, gpu_type, timeout and cooperative override the artifact's launch plan, which overrides its stored launch (plan: false skips the plan, stored_launch: false the stored launch). The plan's timeout bounds one launch of a run, so only run and the tools that run through it (pair, sweep, ref_compare, project_run) take it. A profile, a ktime, a sass_trace and a trace take their timeout from their own request or default. dims sizes only a launch with no plan, and with a plan it refuses (dims_needs_plan), so pick a [shapes.<name>] point with shape instead. Every tool that runs an op lists boundary (which KernelBox server) in its schema, and it also takes three keys that tools/list leaves out: lock_wait (seconds to wait while another request on the same kernel runs, since one request per kernel runs at a time), req_id and cancel_id (cancel {cancel_id} stops every request carrying it). Every other tool takes boundary too, refuses a name no boundary has, and otherwise ignores it, so passing it on every call is safe. help {topic: "keys", tool: "<name>"} documents every key of one tool."""

RESULTS = """\
Client limits. Claude Code keeps only about the first 2,048 characters of a server's instructions (so the rest is here, in help) and cuts one tool reply at about 25 k tokens. The default max_bytes of 64 KiB is about 22 k tokens, so page a bigger reply rather than raising max_bytes past that cut.
Reply size. Every tool takes max_bytes (default 65536). Its range is 8192..4194304; a value outside is clamped to it. 0 is the exception: the whole reply, up to 4 MiB. A bigger reply comes back as an outline with page.handle, small fields verbatim and big values as {"$page": {path, head?, next_offset?, ...}} stubs (an op's own page then reads op_page). get_page {handle, path, offset, limit} fetches a part under its own max_bytes, and with keys: true only an object's keys (a stub names its first 40 and n_keys).
Detail. Every tool takes detail; run, run_result, ktime, ktime_get, profile, sass_trace, sass_trace_get, bench_pair, sweep, sweep_get, power_get, propose_version and sass_textedit cut their reply by it, and every other tool sends its one reply whole at every level:
- "standard" (the default) sends ok, stage, warning and brief, then the whole reply compacted, with every key and scalar kept at every depth. A list past 8 items keeps 8 and a $more marker (path, offset), and a string past 300 chars (1200 for a note) keeps its head and says where the rest is. In known bulk zones (outputs, each side, execution, timing, the run record, captured documents) a run of more than 8 raw values or samples is left out. omitted (keys: pointer -> wire bytes, and a handle) names what was left out, and get_page {handle, path} reads it without running again. A reply of at most 6 KB comes whole, and so does a tool's own answer (ktime's summary and points, a trace's page, a sweep's rows, a listing's runs and failed, the item of run {dry_run: "submit"}, timings when timings: true). A compare adds side_times (each side's median_us, cv, worker_s, seed_s), except an ABBA compare, which keeps them in timing.compare.sides and leaves out its per-round rows. propose_version keeps every kernel's row (up to 64) and every warning and note. A sass_textedit check keeps 8 of its per-row results and a page handle; a dump or apply comes whole.
- "brief" sends ok, stage, warning, brief, the lead keys and omitted (propose_version's brief: true is the same).
- "full" sends the whole reply, outlined past max_bytes. max_bytes: 0 without detail means "full".
A dry run, a pending run, a failed run and a refusal come whole, and nothing is cut when the whole reply cannot be held.
The brief. A success of run, ktime, ktime_get, profile, sass_trace or sass_trace_get starts with brief: its verdict, times and medians (units in the key names), warp coverage, lost records, run_id and a next step. A run's and a profile's brief add the GPU (device, gpu_uuid: 8 hex), worker_s (billed GPU-seconds) and queue_wait_s (seconds the batch waited in KernelBox's queue behind other jobs before it was admitted) and placement_s (submit to placed, which is that wait plus the placement after admission), and a run's its launch (grid, block, smem, from), plan (name, hash8) and output_head (the first values of up to 2 outputs). A build with preprocessor defines adds defines (the -D set that ran) and defines_from (request, launch_spec, plan or default: a plan's [defines] sit under the request's or the record's set), and a compare of two builds whose sets differ adds defines_sides (original, patched). A timed compare adds side_times_us (original, patched: each median_us and min_us, the minimum over every round; a side with a dithered round has no min_us), and a bench_pair brief's a and b each carry min_us. A build serves nvcc's compile of the source (except the other kernels of a full build scoped with split.verify_kernels); "off" builds no split, only the source as written with its statement-level line map, "quick" serves that same compile with its rows placed by one compile of the split and proves nothing, and a full build served unsplit says split_differs. A version built "off" before that, and every run, compare, bench_pair or ref_compare that times its cubin (or a SASS patch on it), carries split_unproven (why; a measurement also names its sides): that cubin is the unproven line-split rewrite, so rebuild it for anything you time or cite. A run on a launch nobody set (no plan, no stored launch, no grid or block sent) leads with warning and carries default_launch (why, fix). ktime's kernel_cycles_median is one warp's lifetime, not the kernel's time, so compare versions with run {bench: true}.
Big integers. An integer past 2**53 - 1 (a u64 %globaltimer, an i64 near -2**63) comes as its exact decimal string, listed in a top-level big_ints block (at: the JSON pointers of those strings). Read them as integers (an echo of one, such as expect_updated_ns, may be the string). h5_stats over integer data gives an exact min, max and absmax, and lists approximate: [mean, std, histogram].
Earlier results. runs {name, function, kinds: ["sassrun", "pair", "ktime", "sasstrace", "profile"], rows_limit: 20, format: "json"} lists a kernel's stored results of every version in rows, a list for each kind, newest first by when each ran. rows_limit (1 to 1000) is how many of each kind; without it the reply has only newest. The reply carries newest too, the run the page draws for each kind (a run measured from a look left out, a Warp timeline's timed launch swapped for its plain run), which can differ from that kind's first row. A row says when it ran (created_at), the version it measured (measured_version_id, else version_id), the GPU (gpu) and its headline (verdict), and read is the call that reads it whole: call read's op with its other keys. runs {run_id} also gives the row's build hash, routing label and board. The rows leave out the kernel, which filters names once, and the function too when you send it. CUDA traces are listed by trace_list {name, function, format: "json"}, whose rows carry read too. 20 results of each kind usually come back whole. A compare's buffer table under newest, or long verdicts and names, can push the reply past max_bytes: it then comes as an outline in which each kind's rows may be a stub naming its path. get_page {handle, path} reads those rows, each with its read, and when its answer carries next_offset, the same call with offset set to it reads the rest.
Cheap reads. ktime {summary_only: true}. ktime_get {name, list_only: true}. ktime_get pages warps by warps_page (warp_format: "columns-v1" implied, limit 0: header only), and a whole ktime or ktime_get document over 100 MB comes without warps, beside a warps_withheld refusal (bytes, warps, points, limit, why, alternative). sass_trace_get filters by dest, opcode and rows. status lists recent failures first (full: true adds the static tables). status and runs cut a failed run's words, and ktime_get {run_id: "rf_…"} reads its failure_id or run_id whole (error, hint, detail, phase).
Buffers. A compare reply ships only the first values of each buffer whose whole read-back window its .h5 would hold but for Saved outputs (read_back is what run.compare judged); readback: "all" ships the whole window. h5_slice and h5_diff read the .h5, which keeps of each output only what Saved outputs allows (below). h5_stats answers min, max, mean and histograms on the server, and h5_slice a window. For local analysis, call h5_meta {path: <the run reply's h5_path>} first: it fetches each buffer the run stored only a head of, and full_fetch_failed or full_fetch_deferred names one still short. Then GET /api/h5_raw?path=<that h5_path>&run_id=<its run_id> on the host that serves /mcp (on the hosted studio /lineinfo/api/h5_raw), with the same Authorization: Bearer token as /mcp, streams the .h5 (up to 256 MiB) for h5py. It holds what the run read back of each input, and of each output the first values Saved outputs (saved_outputs, 256 by default) or the plan's saved key allows, which the out_<name> dataset's saved attribute names; readback_truncated names a buffer cut short. The verdict and the values a run or compare reply ships never depend on Saved outputs. What a reply says of the .h5 does: a run reply's values_cut, an h5 tool's answer, since it reads the file (h5_stats, h5_slice, h5_diff, h5_accuracy and numscope_diff add saved_outputs where Saved outputs or the plan's saved key cut a dataset they read, h5_slice only where its window reaches past what the file saved or the read is refused), and the saved that h5_meta lists for a dataset, with saved_note and saved_by where the cap cut it.
Where a run's .h5 lives. A stored run's .h5 is a payload item of that run in the serve's data dir, and the reply's h5_path (items/payload/<run_id>.h5.<hash>/<file_id>.h5, where the file id is the run id except on side a of a bench_pair, which has its own) is the item's reference, not a file on disk. The file sits in a publication folder beside it (items/payload/<that id>@<nonce>/) that only the serve's own user can read, and an upgrade may republish it in a new folder, so a shell that opens h5_path gets "No such file" while the .h5 is there. Pass h5_path as path to h5_meta, h5_slice or h5_stats, and as path_a or path_b to h5_diff or h5_accuracy, which find the run's live file from its reference, or stream it from /api/h5_raw as above. A held phase-A run's h5_path is a scratch file under the workdir (<name>/runs/<file_id>.h5) until its build's verify stores the run, and a pending apply's stays one, because a pending apply is never stored. An h5 tool's item_gone means the .h5 itself is gone: it lasts while it is its kernel's newest run or one of the previous runs Keep previous H5 keeps (keep_previous_h5, 1 by default, never more than this server keeps), unless a saved plan names its run id."""

LENSES = """\
Each pane (lens) of the KernelScope web UI has a tool. The UI's # counts from 1, every tool's idx from 0 (row #18 is idx 17, and hi is exclusive). sass_textedit's [0x<pc>] rows and ktime_marks' at take, and profile_source reports, the hex address the UI shows with instruction numbers off.
- SASS rows: sass_textedit {name, function, dump_only: true} (rows: [lo, hi] returns only those rows as text, by idx, and its window line names their [0x<pc>]; columns: ["live", "bif"] adds a TSV by [0x<pc>] of occupied registers, as NVIDIA's -plr counts them, and of global-load bytes in flight per warp). In bif, 512? is an estimate and a bare ? is unknown, so read neither as an exact count.
- Source to SASS: sass_provenance {name, function, rows: false} for the groups, then {key} (one exact group key) or {rows: [lo, hi]}. opcodes: true counts each line's rows by mnemonic.
- Registers, flow, latency, PTX: artifact_slice {name, function, fields, rows}.
- SM Latency Model & timeline (no GPU): sass_pipe {name, function} (format "tsv" for scriptable atomic columns idx..sass, optional save_tsv/tsv_path spillover (a public or personal serve refuses tsv_path), summary_tsv under perspectives: true, blocks: "sass", block_line / src_lines + loop_iters: 1..8; or text rows: [lo, hi]). Pipe column: sass_pipes. Register-file banks: sass_banks {name, function}, listed with ?profile=all (shared-memory conflicts are profile's smem_bank_conflicts). Pair CPU sass_pipe with GPU ktime (Warp Timeline) when real IO/sync/barrier waits matter.
- Single-call static bottleneck digest & pre-compile syntax check: sass_diagnose {name, function}, sass_check {lines, arch}.
- Footer range: sass_range {name, function, rows}. Dependencies and scoreboard focus: sass_deps {name, function, idx}.
- NCU per instruction: profile_source (the 50 hottest as TSV; top, min_share, reason). A stored profile: profile_get {name, run_id}.
- A timed run's power and clocks: power_get {run_id, part: "intervals"} or part: "series", for a Compare's or pair's side and round too.
- Warp timeline: ktime_get {name, list_only: true} (stored runs), ktime_query {run_id, sql}, ktime_marks.
- History: runs {name, kind} (stored runs and failed attempts), exp_tree {name, compact: true, max_nodes}, bench_ledger (per-GPU baseline, best, verdict), bench_pair (two kernels in one dispatch).
- Verdict: run's outcome.state. Faster or not: timing.compare.call or timing.prev.call.
- SOL: status {full: true} has the peaks, and run {bench: true, sol: {bytes, flops, peak}} scores against them (gbps: <your roof's GB/s> scores the bytes, and timing.sol.roof names the roof used).
- Reference: ref_set pins one, and ref_compare {name, function} is the vs-ref strip.
- Buffers: h5_list, h5_stats, h5_slice, h5_diff. A run .h5 stores an input as its parameter name and an output as out_<parameter name> (the bare name reads the output too).
- Proofs: crossval_rw, crossval_asm (hermetic, listed with ?profile=all). SASS diff: sass_diff (with the registers and LDL/STL that moved).
- Spills, local arrays, live-register peaks, instruction and opcode counts: the build reply's kernels[].reg_cap, local_mem, live_peak, insns, opcodes, vs_previous.
- The ISA atlas's reading of each __sass__ row (hover, hints, Use <head>): inline_sass {name, function, dry_run: true}'s atlas.
- Waveform: trace_get (trace_list lists). A/B values: compare {a, b} (text rows), paged by comparison_get. IR ladder: import_ir.
- Serve state: status, cancel {name}, settings (read only, listed with ?profile=all), get_version, list_kernels, and while you pair, page_settings {name} (listed with ?profile=all, and help {topic: "loop"} says how)."""

INLINE_SASS = """\
Inline SASS: real SASS lines inside a CUDA kernel. The tool finds the register holding each CUDA variable you name, assembles your lines with it, patches them into the cubin and proves the bytes against nvdisasm, or refuses.
1. Write a __sass__ block in the source, as in the example below (or start from kernel_new {name: "k", template: "sass_playground", gpu_type: "B200"}, a ready block with labelled result slots, sm_90a and newer).
2. Build: propose_version {name: "k", source: "<the .cu text>", gpu_type: "B200"}.
3. Bind without writing: inline_sass {name: "k", function: "k", dry_run: true} returns the ISA atlas's reading of each row, with the head to write when a spelling differs.
4. Patch: propose_version patched the blocks already (its inline_sass_patch; ok false with build_ok true means the build stands but its blocks did not patch, and a block that compiled out, such as one in an #if that is off, leaves a plain build). inline_sass {name: "k", function: "k", expect} patches them again and records a patch, on the working state expect names: send the working that the last write's reply (or state {name: "k"}) returns, as it is, and a state that moved refuses expect_mismatch.
5. Run: run {name: "k", function: "k", patch_id: 1}, with the patch_id the patch's reply names.
Example:
extern "C" __global__ void k(const float* y, const float* s, float* out) {
  const unsigned i = threadIdx.x;
  float a = y[i], b = s[i], x;
  float* p = out + i;
  __sass__(in(a), in(b), in_64(p), out(x)) {
    FMUL $x, $a, $b
    STG.E desc[AUTO][$p.64], $x
  } else {
    x = a * b;
    *p = x;
  }
}
Binders: __sass__( binder, binder, ... ) { sass lines }, where a binder is role width? (name), role (name = expr) or role width? _array (N, name).
- in(x) reads x, which the block must not write. in(x = expr) declares x from any expression.
- out(x): the block writes every unit of x and reads nothing in. out(x = lvalue) declares x and writes it back after. Use out, not inout, for a pure result, because inout makes CUDA read x first, so x needs a value (r = 0.0f) and that zero-init stays in the kernel (an extra HFMA2 or MOV).
- inout(x) reads x and may write it. inout(x = array[i]) reads the slot once and writes it back.
- in_64(p) binds a kernel pointer, a 64-bit pair written $p.64 in an address. The widths _32, _64, _128, _2x32, _4x32 and _2x128 are static_asserts, without one the width comes from sizeof, and a binding under 32 bits refuses.
- out_128_array(4, c) binds the C++ array float4 c[4]: it is the array binder out_128(c[4]) with its count first, for any role and width. A row writes $c[0] to $c[3], and the compile refuses unless c has exactly 4 elements. It never binds separate variables c0 to c3.
- cycles(t): t (32-bit, unsigned) gets the cycles from the issue of the body's first row to that of its last, from clock reads the tool adds (the body never names t). One ALU row counts 0, and each dependent FFMA adds its latency (4 on sm_120a). print_cycles("text") prints "text <count>" with printf after the block in every thread that runs it, so one warp gives the cleanest count (sm_90a or newer).
- sched(<preset>) and fence are options in the binder list (below).
Operands
- $x is the bound register, bare only where the operand is exactly its width (a 64-bit binder in DADD, never FADD). $x.0 to $x.7 or $x.x, .y, .z, .w are 32-bit parts only, $x.d0 to .d3 (or .dx to .dw) 64-bit parts, $w.q0 and .q1 the 128-bit parts of a 256-bit binder, and .lo and .hi the bottom and top halves of its width. force takes the bits starting at that register, with a note, while they stay in the binder. !x is the same register at its last use (it then joins the scratch pool).
- Scratch registers (scratch_syntax 2): V0 is one register, D0 its own aligned pair (.x .y), Q0 its own quad (.x .y .z .w) and X0 an octet (.0 to .7). D1 and Q1 are the next groups, never members. A bare group goes only into an operand of its own width (D0 in DADD, Q0 in LDG.E.128), and takes the same parts as a binder (D0.x, Q0.d1, X0.q0, Q0.lo). UV0, UD0, UQ0 and UX0 are uniform, and VP0 and UVP0 predicates. Each file is its own pool: uniform names take only the uniform registers free at their rows, an input's after its last use (UR0 to UR<UR_MAX_100> on sm_100a and sm_103a, UR0 to UR<UR_MAX> elsewhere), which the compile's register cap does not limit and which never grow or spill, only R names (V, E, O, D, Q and X) can grow the register count, and each VP or UVP name takes its own one of P0 to P6 or UP0 to UP6 for the whole block. A name used inside the block's loop is held for the whole loop, so 8 descriptor pairs kept across a loop take 16 uniform registers there and fit only where that many are free (a dry pool's refusal counts them); otherwise reuse one UD name and rewrite it just before each instruction that reads it. A member suffix on V0, or past the group's size (D0.z, Q0.4), refuses (scratch_unit_access). Under scratch_syntax 1 the numbers count 32-bit members (old Qk is Q(k/4), a member Q0.y), so Q4 and D2 parse in both and mean different groups.
- A scratch name may stand where its number does, as in D_address, V-tmp, Qe4m3 and VPdone: the class, then a lowercase letter, _ or -, then letters, digits, _ and -. So VP0 stays predicate 0 and QNAN an immediate. One name is one register wherever it is written (Qe4m3.y is its second member), and D_x and Q_x are two registers, as D1 and Q1 are. A - followed by a digit ends a name, so [D_addr-0x10] is D_addr minus 0x10 (write _ to put a digit after a separator). !Dsize stays the last use of binder Dsize, !VPx negates VPx, and #Dsize stays a define.
- Raw R42, UR9 or P3 only where free. desc[AUTO] is the function's global-memory descriptor, and [$addr.64+0x8] an address.
- Immediates: any spelling of the same value assembles (0xffc0ffee, -0x3f0012, 4290773998 and -4128786 are one 32-bit value). A float where the operand is a float (1.5, 1.5f, -0.0, 1e-3, inf, nan) is rounded to the instruction's width. A value that does not fit, or a float for an integer operand, refuses and names the spelling to write.
- Labels are lowercase-initial names ending in ':', and a branch to one is `@VP0 BRA spin`. Both are bound for you:
extern "C" __global__ void k(const unsigned* flag, unsigned* out) {
  unsigned v;
  __sass__(in_64(flag), out(v)) {
  spin:
    LDG.E.STRONG.GPU $v, desc[AUTO][$flag.64]
    ISETP.EQ.U32.AND VP0, PT, $v, 0xffc0ffee, PT
    @VP0 BRA spin
  }
  out[threadIdx.x] = v;
}
Spans pin a line's control bits: {S<0-15> [Y] W<0-5|-> R<0-5|-> B<list|->}, at the line's start or before ';'. S is required (a stall count, or S- with no Y for the scheduler's, below), stalls 0 and 12-15 need Y, and S0 is legal on NOP only. Lines without a span are scheduled for you. Writing stall+yield only ({S4} or {S13 Y}, omitting W/R/B) pins exact stall and yield while letting the scheduler allocate barriers and waits, except in a block holding a raw .word, whose written rows ship as written ({S4} there pins W/R/B as -). Pin stalls only leaves such a block, and a span that already writes W, R or B, as written. The mirror, S- with W/R/B ({S- W2 R- B1}), pins only the scoreboards and lets the scheduler choose the stall and yield; a raw-word block refuses it. inline_sass_words {name, action: "pin", mode: "stalls_only"|"scoreboards_only"} pins shipped control words back into __sass__ blocks (pins multi-instance lines whose pinned fields agree; pass single_instance_only: true to skip blocks instantiated != 1 times), or pass pin_words: "stalls_only"|"scoreboards_only"|"single_instance"|true directly to inline_sass. Inspect block latency on CPU via sass_pipe {name, function, blocks: "sass"} (or block_line + perspectives: true + loop_iters), paired with GPU ktime for real IO/sync/barrier waits.
Rules: control flow stays inside the block (BRA to its own label, EXIT ends the thread). No calls, RET, BSSY/BSYNC, MEMBAR or writes to R1, and BAR.SYNC with a constant id only. Arches: sm_120a, sm_90a, sm_103a and sm_100a, plus sm_89 and sm_80. On those two, LDG, STG, ATOMG and LDGSTS rows (plain as nvdisasm prints them, or with desc[AUTO]) read the function's hidden descriptor pair, no row may name or write that pair, and LD/ST/ATOM/RED/CCTL and sched(exact) refuse. Elsewhere in the function, a leaf unguarded CALL.REL.NOINC with a proven return pc and a BRX jump table with a compiler target list do not block the match, but other CALLs, unproven tables and JMX/JMXU refuse.
When it refuses
- A refusal names its code (REFUSED_SYNTAX, REFUSED_BIND, REFUSED_SCHED, ...) and the fix. For a scheduling floor shortfall on your span, raise its S (one stall holds at most S15). A REFUSED_SCHED leads with its first pair and that pair's cause (error) and fix (hint), explain.deps lists every pair, and detail.error holds the scheduler's own words.
- REFUSED_MATCH marker_base_not_uniform names a row with a placeholder offset on an ordinary register that the tool cannot prove holds 0 there (it proves 0 only where ptxas sets that register to 0 on every path to the row, and no row between may write it): either the compiler holds a block's placeholder address in it, as it may for a block in a loop it keeps (a grid-stride loop, for example), or the row is the kernel's own access of 32 bits or wider at that offset, and the tool cannot tell which. Move the block out of the loop, or put the whole loop inside the block. A rebuild cannot help, and neither can #pragma unroll on a loop whose trip count is unknown. A byte or half-word access never refuses.
- On ptxas's own rows, a NOP first in a block helps only when the block starts between the pair's two rows. sb_scope "block" keeps the compiler's stalls but may raise one (and cannot vouch them across a CALL/RET), and "program+stalls" re-stalls them (sched.raised and sched.lowered list the rows moved).
- inline_sass {name, function, expect, force: true} builds past these codes only, each with a stated fallback, and marks the result unverified (unverified_schedule lists what was skipped): <FORCEABLE>. Every other refusal stands. force also builds a floor-only refusal in exact, but exact is not served below sm_90, so there explain.unforceable says force cannot apply.
Scheduling presets (help {topic: "sass"} says when to use each): sched(nvidia_mimicry), the default (NVIDIA's spacing, never tighter), sched(conservative), sched(conservative_edits) (the mixed mode: it schedules as conservative, sets aside the findings on ptxas's own spacing in a kernel still as ptxas compiled it, and labels each finding of a refused fill yours or compiled), and sched(exact) (no floor layer, unverified). Two explicit presets can go below NVIDIA's spacing and carry the below_contract label. They are sched(nvidia_mimicry+rows) and sched(hardware). An inline hardware block needs sm_120a. For a whole kernel, kbox_reschedule accepts hardware on sm_120a, sm_100a and sm_103a. sched.aggressive (sass_textedit: sched_aggressive) lists per kernel the pairs spaced tighter than NVIDIA would, in issue cycles. Every block of one build names the same preset or none. A block's sched(...) beats the request's mode, then the serve's settings sched_default, then KG_SCHED_DEFAULT, then nvidia_mimicry, and the reply's sched.preset and sched.source say what ran and why.
Reference twins
- A __sass__ block's else { ... } body is plain CUDA you claim is equivalent. When every block in the file has one, the file with each block replaced by its else is this source's reference, the twin <name>__ref. No build builds or pins it. It is built when you compare against it: ref: "stated" in run, ref_compare or sweep, ref_compare with nothing pinned, or inline_sass_ref {name}, and every ref_set reply names it (stated) once it is built. ref_set {name, version: "stated"} builds it and pins it as ref:<name>, and a pin stays as you left it across rebuilds until you pin another or ref_set {name, clear: true} unpins. A file with __ref__ blocks states its __ref__ build instead (ref_blocks in the reply) and has no else twin; take the __ref__ blocks out to get one. So trace {name, function, scope: "block"} traces each block against it (point_values: each binder, both sides), run {name, function, compare: true, ref: "stated"} A/Bs the two, and ref_compare {name, function, gpu_type} checks and times the pair. The reference is part of its kernel: list_kernels leaves it out, deleting the kernel deletes it, and a build by its name refuses (part_of_kernel).
- Denormals: a block's else body compiles with the kernel's flags, so under fast math (the default) its FP32 arithmetic uses the .FTZ forms. A row of a block with an else that writes FADD, FMUL, FFMA, FMNMX, FSETP or FSET (or FFMA2, FMNMX3, UFFMA and the like) without .FTZ keeps denormals, so the patch can differ from that CUDA on denormal inputs, and the build's warnings name it. Add .FTZ to it. The note always names the switch that decided the flush and where it was set, and for a plain default build (no math switch in your nvcc_flags or the serve's NVCC flags) it also offers adding "--no-fast-math" to your nvcc_flags.
- __ref__ { reference code } else { new code } is one source for two kernels. The kernel builds the else branches, and the first branches are this source's reference, built as for else bodies when you compare against it, so ref_compare {name, function, gpu_type} checks and times the pair. A block becomes its branch's text as #if/#else would (its names stay visible after it), no line moves, the else is required (it may be empty), nesting refuses, and __sass__ blocks work in either branch.
Timing plain CUDA
- __clk__("text", x, y) { CUDA } times the body between two clock reads the tool adds and prints "text <count>" after the closing brace, one lane per warp (sm_90a or newer). The text's printf conversions print the names after it ("i=%d", i). __clk__ { CUDA } prints the count alone, and __clk__(out[i], x) { CUDA } writes it to out[i] and prints nothing. Name the values the body works on, because ptxas may compute an unnamed one after the second read, and the build then refuses (bracket_crossed). In a loop, use the store form. A block in a loop the build keeps may refuse (marker_base_not_uniform, when ptxas holds the block's address in a register the tool cannot prove holds 0); then move the block out of the loop, or put the whole loop inside the block (only a loop with a constant trip count can unroll, with #pragma unroll).
- ktime {name, function, capture_mode: "probe"} times a source with no __sass__ blocks without the SASS verifier, and builds the blocks a source keeps through inline SASS and its checks. It may refuse __trace__ calls and __sass__ blocks (help {topic: "loop"}).
Every word a block takes, exactly, with what each means: help {topic: "inline_sass_reference"}. Every refusal code with its fix: help {topic: "inline_sass_refusals"}."""

VSASS = """\
Virtual registers (vsass): in sass_textedit text, name a register by its class and the server picks a free physical one.
1. sass_textedit {name: "k", function: "k", dump_only: true, base: true} returns the edit base's text and its base_sha256 (without base, a dump with a patch active returns that patch, read only).
2. Add or change rows with virtual names, for example before EXIT:
.vreg acc V
[NEW] MOV acc, 0x3f800000 ;
[NEW] FADD acc, acc, R4 ;
3. sass_textedit {name: "k", function: "k", text: "<rows>", base_sha256: "<the dump's>"} applies it, and the scheduler of record sets the control words of new and changed rows. A [NEW] branch may land on a label the text defines (a `name:` line before an existing or a [NEW] row, then [NEW] @P6 BRA name ;), so a chain of new branches is one edit; each keeps its target as rows move. vsass: {dry_run: true} returns the allocated text and the report and writes nothing.
Classes: V0 (any R), E0 and O0 (an even or odd R), D0 (an aligned pair: D0, D0.y), Q0 (an aligned quad: Q0, .y, .z, .w), X0 (an aligned octet: .0 to .7). UV0, UD0, UQ0 and UX0 are the same in the uniform UR file, and VP0 and UVP0 are predicates (7 per file, never grown). Each token is its own group, so D0 and D1 are two pairs. A wide operand starts at a group of its width (LDG.E.64 D1, desc[UR4][D0.64]; LDG.E.128 Q0, ...), and a V never takes a 64-bit operand.
Names: .vreg acc V (a fresh V), .vreg lo, hi = D2 (D2 and D2.y), .vreg q0, q1, q2, q3 Q (one fresh quad). A name starts lowercase, and a declared name must be used.
Variables: .set i = 0. R{i*2}, UR{i}, P{i}, V{i} and VP{i} take an integer expression (register numbers only, never an immediate). Braces at a row's end, such as { a = (a + 1) % 4; b++ }, run after it. .repeat 4 as i ... .endrepeat emits its body 4 times.
Choosing registers: each name gets one physical register for the whole kernel, first one the kernel never names, then one whose live ranges never meet the name's (precise), else the call refuses. vsass: {on_pressure: "grow"} raises the register count instead, "rename" moves an existing register and lists the rows it changed (renamed_rows), and "fail" refuses naming the shortfall. precise: false skips the live-range step. In the text, .pressure grow and .precise off do the same.
The reply's vsass key maps each name as written to its register (Q1.y -> R13). Refusals are {ok: false, stage: "vsass", error, vsass_line}, and the error names the row and what to change."""

# The one page an agent reads first (instructions line "Start:"). A week of agent study
# transcripts is why each line is here: agents built with a local nvcc and read SASS with nvdisasm
# 4,128 times, reached ktime in 8 of 338 sessions and inline SASS in 2.
START = """\
The shortest path to a measured speedup (k, kfn and B200 stand for your kernel, function and GPU type).
On a B200 or B300, read help {topic: "b200"} before you optimize: when an edit beats ptxas, the timing rules and refusals, and the measured limits.
1. Build here. propose_version {name: "k", source: "<the .cu text>", gpu_type: "B200"} compiles on the server; its reply has each function's registers, spills, instruction count and most frequent opcodes. The SASS reads below use the serve's build: sass_range, sass_pipe and sass_deps read its active SASS patch when one is applied (patch_id: 0 is the original), and sass_provenance the build as compiled. So a local nvcc, nvdisasm or cuobjdump is never needed, and they cannot read __sass__ blocks.
2. Set the launch. plan {name: "k", function: "kfn", comments: true} shows the plan to fill in; save it with plan {name: "k", function: "kfn", source: "<toml>"} (help {topic: "plans"}).
3. Measure. run {name: "k", function: "kfn", bench: true} checks and times it. To A/B a new version, pin the old one with ref_set {name: "k", version: "v_..."}, then run {name: "k", function: "kfn", bench: true, compare: true, ref: "ref"} checks every output against it and times both in one dispatch.
4. Ask the tool that answers your question.
- Where do the cycles go? ktime {name: "k", function: "kfn", check: true} says on the CPU whether ktime fits this kernel and what it costs; then ktime {name: "k", function: "kfn", quick: true, summary_only: true}, and ktime_report {run_id} digests it.
- What SASS did my source become, and did my change land? sass_range {name: "k", function: "kfn", opcodes: true} counts every opcode; sass_provenance {name: "k", function: "kfn", by: "line"} maps each row to its source line; sass_diff {a, b} compares two builds.
- Which pipe or dependency bounds a loop or __sass__ block? sass_diagnose {name, function} summarizes occupancy, pipe mix, loops, bank conflicts, and sm_120a bottlenecks; sass_pipe {name: "k", function: "kfn", blocks: "sass"} (or block_line + loop_iters + perspectives: true) runs the SM Latency Model on CPU (L1/L2/DRAM, 1/4/8 warps), sass_deps {name, function, idx} explains one row, and pair with GPU ktime (Warp Timeline) when real IO/sync/barrier waits matter.
- Will drafted __sass__ rows assemble? sass_check {lines, arch} verifies mnemonics, modifiers, and operand forms before building.
- Memory throughput and stall reasons? profile {name: "k", function: "kfn"} runs Nsight Compute, and profile_source reads its hottest rows.
- What values does a row compute? sass_trace (each SASS write) or trace (each CUDA expression).
- Which size, launch shape or SASS define is fastest? Write a [sweep] in the plan and run sweep {name: "k", function: "kfn"} (help {topic: "plans"}). A C++ #define is one build per value, which a sweep never varies.
5. Write inline SASS when the SASS shows what CUDA C cannot steer: an instruction form ptxas will not pick (a wider load, a fused op, a modifier), an extra conversion or instruction in a hot loop, or a schedule or register reuse you can see is wrong. Put a __sass__ block in the .cu with its CUDA else twin (help {topic: "inline_sass"}). The build patches the block and verifies its bytes. The else twin is this source's reference, built when you compare against it and never pinned unless you pin it (ref_set {name: "k", version: "stated"}); a pin you made (step 3) stays across rebuilds. So ref_compare {name: "k", function: "kfn", gpu_type: "B200"} is the A/B against the pin, or against the twin when nothing is pinned (ref: "stated" names the twin either way, expected: false skips the plan's checks): keep the patch when its outputs.state is pass or identical and its perf.call is FASTER. sass_textedit edits a whole function as text when a block is not enough. Read help {topic: "sass"} first for the SM's model and the scheduler.
6. After run {..., compare: true}, keep a change only when outcome.state is pass or identical and timing.compare.call is FASTER.
Cheap replies: detail: "brief" on the builds and GPU verbs, max_bytes to cap a reply, get_page for the rest. A key a tool's inputSchema lacks is refused (unknown_key), except detail, which every tool takes. Read execution.gpu_type in status and pass the same gpu_type on every build and GPU call. A client that loads tools on demand can load the loop's in one search: propose_version, plan, run, run_result, ktime, sass_range, sass_provenance, get_page."""

LOOP = """\
The loop over MCP, one request per step (k, chain_latency and B200 stand for your kernel, function and GPU type).
1. Find or make a kernel. list_kernels {} lists the kernels here, and kernel_new {name: "k", template: "latency", gpu_type: "B200"} makes a runnable one with a plan (templates: <TEMPLATES>).
2. Build. propose_version {name: "k", source: "<the .cu text>", gpu_type: "B200"}. For a small fix send edits: [{old, new}] instead of source (each old matches the current text once, and base_version edits an older version). A build from files takes edits: [{file, old, new}], each applied to that file's text in the tree the base was posted with, and the files no edit names are built as posted. Pass the same gpu_type on every GPU call, because a cubin runs only on its own arch.
3. Set the launch. plan {name: "k", function: "chain_latency", source: "<toml>"} saves the grid, block, arguments by parameter name, fills and expected outputs (help {topic: "plans"}; every key: help {topic: "plan_keys"}). plan {name, function, comments: true} shows the plan explained, or a default when none is saved (plan_generate {name, function, write: true} saves it). Then every verb needs only {name, function}.
4. Run and check. run {name: "k", function: "chain_latency", bench: true}. Read outcome.state first, because only pass and identical are good. Every reply leads with digests (each output's whole-buffer sha256, over all of the buffer's count elements in the parameter's own element type: a literal list in a plan ships as that type, and a readback window shorter than the buffer leaves its tail out of the reply's values, never out of the digest). A digest is null for a buffer read back only in part: the default readback_storage "auto" does that once a run's buffers total 1 MiB, and "full" hashes every buffer (the reply's readback_storage says which ran). Before paying for a GPU, run {name: "k", function: "chain_latency", dry_run: true, static_audit: true} reads the cubin on the CPU and lists its registers, LDL/STL rows by line, jump tables (BRX, JMX), CALLs, MEMBAR.ALL.GPU, CCTL.IVALL and highest uniform register; static_audit: true on a real run adds the same block as advice.
5. Find the cycles. ktime {name: "k", function: "chain_latency", quick: true, summary_only: true} returns the summary and the per-point table from one shard, with no overhead control. On a kernel of thousands of rows, call ktime {name: "k", function: "chain_latency", quick: true, check: true} first: it runs on the CPU and lists every blocker at once. profile {name, function} is Nsight Compute where the deployment has it, and profile_source reads it per row.
6. Read values. sass_trace {name: "k", function: "chain_latency", warps: {first: 0, count: 1}} records every destination write, and trace {name: "k", function: "chain_latency"} every source sub-expression per lane. trace records warp 0 unless warps names a set: warps: {blocks: [0, 17], in_block: [0, 3]} is warps 0 and 3 of blocks 0 and 17.
7. Edit the SASS (read help {topic: "sass"} first). Either write __sass__ blocks in the source and build, which patches them (help {topic: "inline_sass"}; inline_sass {name: "k", function: "chain_latency", expect} patches again, with expect the working of the last write's reply or of state {name: "k"}). Or call sass_textedit {name: "k", function: "chain_latency", dump_only: true, base: true, ctrl: {spans: true}} (without base, a dump with a patch active shows that patch, read only), edit the rows (virtual registers: help {topic: "vsass"}), check them with sass_textedit {name, function, text, base_sha256, check_only: true} (base_sha256 from the dump), then send it without check_only. Each edit is a patch with a patch_id.
8. Keep it or not. run {name: "k", function: "chain_latency", patch_id: 1, compare: true, bench: true} times the patch against the original in 4 ABBA rounds in one dispatch. Keep it only when outcome.state is pass and timing.compare.call is FASTER. On one of the repo's climb tasks, climb {name, action: "init", task: "examples/climb/saxpy"} then climb {name, action: "try"} after each build checks every version on hidden inputs and keeps only a faster one (help {topic: "climb"}).

Pairing with a person. Read kscope-state.json first, including human_diff, then read the files. Copy its base token into your request. If the person edited after that look, the request comes back refused with their diff and nothing is applied or run. Read human_diff and the files, redo your change on the current code, and send it with a new id and the latest state’s base token. Read human_diff in the folder's kscope-state.json first and treat their edits as intent to follow or extend. For a file that not_on_disk names, read its current Source text, unsaved and unbuilt edits included, in sources in the folder's kscope-extra.json, and use its line numbers. Read the newest state before editing, copy its base token into your request, and read again after a request because the person can edit while it runs. Tell them which change you extended and where.
While their KernelScope page shows the kernel with your folder attached as its agent folder, page_settings {name: "k"} (listed with ?profile=all) returns the page's settings (each row's id, value, options and help, and age_s says how old). To change one, write a request with a new id to the folder's go file, for example: {"id": "9", "set": {"ktime.capture.capture_mode": "hang"}}. requests["9"].set in kscope-state.json then lists what was applied and what was refused, with why. The server's settings, plan rows (save the plan instead) and pair.agent, pair.allow and watch.conflict stay the person's. It refuses no_page when no such page showed the kernel in the last 30 minutes.

When something goes wrong
- A call not done within wait_s (default 45 s, max 900) returns pending: true and an id. run_result {id, wait_s: 45} returns the reply as soon as the run is done, the same on every call, or the pending reply again after 45 s, so call it again rather than polling; run_status {id, wait_s} waits the same way and says where the run is (state persisting means the serve is storing the reply). A waiting read holds no serve slot, and past 50 s the reply notes that most MCP clients cut a call at about 60 s. A slow GPU or a busy queue never loses the run.
- A timeout is no verdict on the kernel, and nothing may have run. Read status and runs before you retry, and never resend a slow call that is still running.
- The service may be briefly unavailable after a restart or redeploy. Wait for status to respond before retrying. A call that the restart cut before it answered loses its reply or gets killed_by_restart as its answer, and it may have finished all the same, so look before you send it again: read runs {name} for a run, sweep_list {name} for a sweep, trace_list {name, function} for a trace, state {name} for a build, or plan {name, function} for a plan save, and send it again only if its result is not there. A run that had answered pending keeps its id, so ask run_result {id, wait_s: 45} again after the restart. It returns the reply as usual; or run_reply_gone, which means the run ended and runs {name} holds it; or killed_by_restart with done: true, which means that run did not finish, so run it again. Page handles do not survive a restart, but stored results do (runs, sweep_get, profile_get, ktime_get).
- One request per kernel runs at a time: lock_wait waits behind it, status shows what runs and failed, and cancel {name} stops yours. Use /mcp for agent calls.
- subject_moved: another client built the kernel since your last reply. You get it, instead of a measurement of their code, by passing expect_version: <measured_version_id from your last reply> to run, ktime, profile or sass_trace.
- stale_build: the kernel's build no longer matches its saved source, settings or GPU (freshness.reasons says which). run, ktime, profile, sass_trace and trace build it first as propose_version {name} would, then measure, and say so in built_first (build: false refuses instead); any other tool refuses, so build it again before you measure. edit_does_not_compile: the saved source is an edit whose build failed, so there is nothing to run. Build a source that compiles, or, on a tutorial copy, send the reply's restore to rebuild (it builds the tutorial's original and keeps your text as a draft).
- plan_signature_mismatch: a plan binds arguments by position, and the kernel's parameter count, kinds or order changed. Names that alone differ still run, listed in plan_args_renamed.
- A withheld bench time means a buffer the kernel writes differently every launch (timestamps) differs. List it in the plan's probes = ["buf"] and it comes back unverified. A buffer only the first launch writes (weights or a cache the kernel generates once) is withheld the same way and is a probe too. A probe must be a written output: a pointer to const the kernel writes (a counter) can be one, and is then an output. get_page /benchmark/verify names the output that failed.
- A bench checks one launch from the start state, not the timed launches. Before every timed sample KernelBox puts back the seed of each seeded buffer the first launch wrote and, because a KernelScope run never clears its outputs, leaves zero-filled ones as the launch before left them, so a kernel whose state spans launches (a ticket, a control word) runs its timed launches on another state, and the check still passes. Keep that state in zero-filled buffers the kernel resets itself, and check each launch in-kernel. bench = { verify_last_launch = true } also checks the outputs the last timed launch left (a seeded output shows a launch that skipped its work, a zero-filled one does not), and readback_last_launch = true (not with compare) saves that launch's outputs to the .h5 instead of the first launch's, which a freshly loaded module ran (cold code and TLB). Neither goes with a phased run (Power, or bench.phased), which times its launches back to back and reads none of them: a run its phased_timing choice or the plan's phases made phased leaves them out and says so in bench_note, and a bench that names both itself is refused.
- A bench time holds the launch's own overhead (1.3 to 2.3 us on a B200) and the event tick. To time the kernel alone, have each CTA write %globaltimer at entry and at exit into an unsigned long long* buffer (4 words per CTA at 4 * its linear block index: entry, exit, %smid, unused) and name it in bench = { span = "stamps" }: bench.span is then the earliest entry to the last exit, with each CTA's SM, and bench_pair calls the pair on it too (timing.span).
- bench = { pre = "warm_entry" } launches another function of the same build, taking the kernel's first parameters, before every timed launch and outside the timing, so the kernel is timed from the state it leaves (a warm entry, a prefetch hook, the component before it); bench.pre_steps in the reply says it ran.
- A python plan runs only for the local human (the serve's own machine, no token), so over MCP write TOML.
- At the register cap (a persistent megakernel at 128 registers) most ktime waits find no register home, and ktime {check: true} and the reply's warning say so. Use capture_mode "direct" there (below).
- Traps. ptxas can fold or delete code, so count the opcode (sass_range {name, function, opcodes: true}). nvdisasm-clean is not hardware-legal, and only a run proves an edit. Medians quantize and some kernels are bimodal, so read compare's interval. A GPU type may hand out mixed SKUs, so read each result's device name. A hand-written timer stamp that consumes a loaded value waits for the load (ktime and probe stamps read only the clock). A pass/fail sweep over a race is confounded by timing, so a build that "fixes" it may only move it: check the synchronization against the PTX ISA's own examples (for mbarrier, a CTA barrier between inval and re-init). A cooperative launch (cooperative: true, cg::this_grid().sync()) works with run, ktime, trace and profile. %globaltimer ticks every 32 ns on H100 and Blackwell (1024 ns on A100 and L4), so it orders events across SMs only that finely.

Builds
- Builds use --use_fast_math (the reply's math says so). nvcc_flags: ["--no-fast-math"] builds IEEE once, and kernel_new {name, template, nvcc_flags: ["--no-fast-math"]} makes it the kernel's default.
- propose_version with no source rebuilds the kernel's own text, for a kernel built from files the whole tree its version was posted with (source_from says which, and a batch-pipeline kernel is edited as <name>_live), and edited_from names what edits built on. To rebuild with other settings only, send them with no source, edits or files, such as propose_version {name, defines: {"BLOCK": "128"}}. defines replaces the recorded set as a whole, so send every define the build needs. That rebuild builds the latest version's text, and refuses, writing nothing, when the saved file is not that text, such as a newer edit or a failed build's (unbuilt_work); then send source instead.
- Unrolling: // kernelscope: unroll=none_all on the line above a function (or on its signature) sets that function's own loops, so a __device__ helper needs its own comment (the build notes name one it misses). The modes are none_all and none_soft (#pragma unroll 1, overriding or respecting a loop's own pragma), full_all and full_soft (a bare #pragma unroll) and auto. launch_spec build.unroll overrides the comments, unroll_source lists those read, and a bad one fails the build with its line.

Plans
- plan {name, function: "k2", copy_from: "k1"} copies k1's plan, and a source with only what differs (grid = [1024, 1, 1]) goes over the copy.
- plan {name, function: "k1", plan_name: "timing", copy_from: "k1", source} saves a second plan, k1@timing.toml (fast = "mix" fills to time, say, beside a checking main plan). plan: "timing" picks it on run, profile, ktime, sass_trace and trace, and plan: {project, target, name} picks a project target's.
- Shapes, sweeps and #define variants: help {topic: "plans"}. The reply's launch_plan (name, hash8, shape) names what ran.
- A chain of kernels (a project's main.cu): plan {project, program, source: "<toml>"} with [buffers] and [[steps]] (kernel = "target::function", grid, block, args by name, a buffer as { buf = "name" }). project_run {id, program} runs it as one item and reports each buffer's end digest. bench: true times it, compare: true checks it against the pinned refs, and both run baseline and current in 4 ABBA rounds in one dispatch. plan {project} lists the programs.

Checking outputs
- To check a new kernel, build one you trust (an fp64 version, a plain loop, another kernel) and put its version id in the plan: ref = "v_…", with ref_launch = { grid, block, shmem } when it needs another launch (help {topic: "plan_keys", name: "check"}). Then run {name, function, compare: true} runs both on the same inputs in one dispatch and judges every output element within atol and rtol, and the reply's reference says ref_from: "plan". By hand the same compare is run {name, function, compare: true, ref: "v_…", ref_launch: {grid: [64, 1, 1]}}, and a run's own ref beats the plan's. input_checks: {seeds: 2, nonfinite: 1} also judges the compare on fresh random inputs and on a set with NaN and Inf. A run without compare never runs the reference, a compare with patch_id keeps the original as its reference, and with a patch on the stack patch_id: 0 judges the original against the plan's ref (on an inline SASS build, whose original is its marker twin, a compare with no patch_id judges the active apply against it). bench_pair {name, a: {function, version_id: "v_…"}, b: {function}, bench: true, outputs: "same"} times two builds of one kernel and checks b's outputs against a's.
- [expected] takes literal values or an .h5 file. A run's .h5 lasts while Keep previous H5 keeps its run (keep_previous_h5, 1 previous run by default, never more than this server keeps) unless a saved plan names it, and it keeps of each output only the first values Saved outputs or the plan's saved key allows (below). Pass expected: false on run or ref_compare to skip checking [expected]. With none, run {name, function, same_as: "<run_id you trust>"} passes or fails against that run's digests (same inputs only, and same_as_outputs: [names] compares only those). A computed reference is a second kernel whose run you trust, judged by same_as or by h5_diff on the two runs' buffers.
- A run's .h5 keeps of each output only the first values Saved outputs (saved_outputs, 256 by default) or the plan's saved key allows, and never more than the run read back. readback: "all" reads back up to <READBACK_ELEMS> elements a buffer and <READBACK_BUDGET> per result (readback_truncated says why one kept less), so only a buffer that fits, saved at saved_outputs: true or under a plan saved count that covers it, can be an [expected] file, and a timing-only plan should keep readback small. A bigger buffer is checked whole on the GPU: same_as: <a trusted run_id> compares each whole buffer's sha256 digest (once a run's buffers total 1 MiB the default "auto" hashes only a single run's outputs up to 64 MiB, so a trusted run that must cover every buffer needs readback_storage: "full"; the reply's readback_storage says which a run used, and same_as "auto" holds a run to the newest earlier run with the same inputs, an unchecked one, so it says same or changed, never pass or fail), and compare: true judges every element against the original or a pinned ref (input_checks adds input sets; a packed output has neither). With a KernelBox server too, run {name, function, dry_run: "submit"} gives each kernel's run_cubin item for one submit_cubin_batch; in that export, max_bytes: 0 includes the cubin, cubins: "ref" ships staged refs instead, and get_version {include: ["cubin_ref"]} stages one version's.
- sanitize: true maps faults to SASS rows. version_id: "v_…" (run, ktime, profile, sass_trace, trace) measures a saved state's frozen build and writes nothing (measured_from: "look"); trace compiles its frozen source as its build did, for its own arch, so it refuses a SASS edit, which no source compile makes.

Timing
- A bench run's timing.prev.call compares it with the previous run on the same GPU and launch. compare: true gives timing.compare.call (FASTER, PARITY, SLOWER or INCONCLUSIVE), with both sides' times in timing.compare.sides, and ref: "ref" compares with the pinned reference instead of the original.
- bench_ledger keeps each GPU's baseline and best, and bench_ledger {name, vs: [run_a, run_b]} judges two bench runs by the same rule (another grid or block gets a caveat, and other sizes, L2 policy or GPU get no call).
- Separate runs can land on separate boards, so time two kernels with bench_pair {name, a: {function, shape}, b: {function, shape}, bench: true}: one dispatch in ABBA rounds, and b's call against a in timing.call (null or INCONCLUSIVE with timing.why_code when a gate holds it). outputs: "same" also checks b's outputs against a's, vouch: {shape: "check"} checks each side's own cubin untimed in the same dispatch (timing.vouch_caveat says where), and bench_ledger {name, pair: run_id} reads the call back.
- A timed run's times are phase-dithered, so they resolve below the timer's tick of about 2 us. Where the dither cannot apply (phased timing, chained launches, a sanitizer run, a launch on several GPUs) timing.on_the_tick says why, and timing.prev makes no call between a dithered time and one on the tick.
- ref_set pins a reference, and ref_compare {name, function, gpu_type} checks and times the build against it in one dispatch, or against this source's reference (its else bodies or __ref__ blocks) when nothing is pinned (pass ref: "stated" or "v_…" to compare without moving the pin; clear: true unpins). With no gpu_type and no serve default it picks, as the page does, a GPU from the cached GPU catalog that loads both the reference's arch and the current build's (gpu_from says so). When the catalog is not cached yet it cannot pick one, so pass gpu_type. ref_set {name, version: "current:<other kernel>", function: "<its symbol or name>"} pins one function of another kernel as the reference: a compare runs it in place of this kernel's function, its parameters bound to this one's by name, and a later pin or a clear drops the function.

ktime in depth
help {topic: "ktime"} says which capture answers which question.
- ktime {check: true} answers in seconds: each blocker's row idx, pc, C++ file and line, the jump tables (BRX) and calls, the register ceiling the block allows (facts.registers.headroom), the readback budget and the outputs' share of it, whether probe mode runs here, and suggest.request, a ktime request to copy. check: "full" adds the free registers at every site (the register wall), ptxas's own schedule and the planner's shard and build-time estimate, which take about a minute on a 17K-row kernel; for capture_mode "direct" it gives the record's bytes and the firing log's K with and without the warps filter.
- A wait in a loop keeps only its last iteration under loops: "last" (the default), so its share is null, because one iteration's wait is no fraction of the warp's whole time. "N% of warp life is in loop iterations this capture did not record" is the time warps spent in such loops; loops: "immediate" can keep more firings, and in "detailed" "ring" keeps every firing of a ring point until its ring wraps (help {topic: "ktime"} says how many).
- ktime_report {run_id} digests a stored run (format: "json" for JSON), warp_table: true (or "slowest:8,sm:3") adds warps as TSV, and by_sm: true one row per SM. group_by ("warp_in_cta", "sm", "die", "cluster_rank" or "mark") adds, for the top points by total wait, each group's n, mean, p50, p90 and p99 of the waits in cycles and in us at the run's SM clock; "die" needs the chip's measured sm_side map, "cluster_rank" the launch's cluster dims, and "mark" gives each mark's steps to the next mark instead. ktime_query {run_id, sql} answers anything else in SQL over every warp, point and kept firing (sql: ".schema" lists the tables).
- run_id of ktime_get, ktime_report, ktime_query and ktime_diff takes a run id (rn_…), "latest" beside name for its newest run, or the run's stored document file (….ktime.json). A timed base launch's run id is not a ktime run, and the refusal names the ktime run to pass.
- ktime_diff {run_a, run_b} compares two stored runs (run_id and ref_run_id are the same keys; with no run_b, B is the newest earlier comparable run; run_b "latest" needs no name and is the newest other capture of side A's kernel, which may be newer than A). normalize: "clock" adds each side's us at its own measured SM clock and the delta in us, and "total" each point's share of its own run's kernel cycles. Each side carries its clock_ghz, and clocks more than 2% apart are listed in differs.
- Marks time a kernel's stages. Write __mark__("name"); as its own statement, on its own line, in a braced block, before the statement it times (it compiles to nothing). Only else, do or braces may come before it on that line, because the line table has no columns (`if (c) { __mark__("a"); ... }` on one line is refused). A mark before an inlined call times the callee's first row, and of two marks on one row only one is placed (the reply says which). Then send ktime {name, function, points: {marks: true, kinds: ["entry", "exit"]}}. ktime_marks {name, function} lists each mark's row or why it has none, and ktime_query's views mark_ticks and mark_intervals give per-stage times.
- A tagged mark name makes a dependency edge: "qkv done >qkv" produces qkv, and "attn enter <qkv" needs it. ktime_report then adds ## dependency edges (each consumer's slack, what its warp was busy in, the critical chain), and ktime_query the views edge_iters and consumer_slack.
- Guard per-iteration marks with nested range tests, not an equality chain:
  if (step < 28) { if (step < 24) {
    __mark__("qkv");
    qkv();
  } else {
    __mark__("o");
    o();
  } }
  nvcc folds 4 or more equality tests on one value into a jump table (BRX). ktime times a jump table (BRX), and SASS trace traces one, from the compiler's own list of its targets; each refuses only when that list is missing or unreadable. To avoid a jump table, use at most 3 cases per nesting level, a __constant__ table lookup, selects instead of a ternary chain, or a bitmask test (if (mask >> i & 1)) in an unrolled loop.
- capture_mode "detailed" (the default) keeps stamps in registers and stores once at the end, the cheapest choice wherever it fits.
- capture_mode "direct" stores each stamp as it is taken, from a register dead around its point, so it needs no free register and times a kernel at its register cap in one shard (it builds for sm_100a, sm_103a and sm_120a). A quick capture whose waits found no room in its one shard needs only quick dropped. With loops: "immediate" each warp keeps a firing log of K entries, shared by every point it logs (a pre and post stamp, a wait or a bracket takes two entries a firing, and three with the producer stamp that latency "total" or "total-global" adds). log_overflow "ring" (the default) keeps the last K entries, "cap" the first K - 1 and the latest. The record holds every warp, so a big grid can overflow the read-back budget (ktime_no_budget) or leave K short. warps.cta_ranges or warp_ranges (up to 4 inclusive ranges of linear CTA ids or global warp indices), or one warps.ctas range, shrink the record and raise the firing log's K. Membership does not change what a captured warp records. The warps outside run the compiler's own code (a dual copy) by default, else store into a spread discard area, so the overhead can differ with and without a filter. max_warps, warp_in_cta and tail_ctas refuse in direct mode.
- capture_mode "probe" times per iteration a loop whose firings the SASS-level capture cannot keep (loops "last", the default, keeps only the last one, and "immediate" or "ring" can refuse, with ktime_no_budget, ktime_loop_immediate_budget or ktime_ring_budget, or leave a point at "last" with a note), or a kernel it cannot rewrite. One such kernel lets part of a warp leave at an EXIT while the rest goes on, and has lanes that reach that EXIT past every place ktime can count them (ktime_exit_block names the row they come from, for example a branch that is itself a branch target, a guarded branch to a guarded EXIT with no vector predicate free to join the two guards, a BRA.DIV or a call's return). ktime {name, function, capture_mode: "probe"} recompiles your source with each __mark__ in the kernel body, or in a __device__ function it calls, as a real event store, runs it beside the original cubin and returns every firing (ktime_query: stamps.fire, mark_ticks; the probe object (events, warps_per_cta, ctas) chooses what is recorded). It is a perturbed build, labelled so, and its overhead is measured against the original. It needs a KernelBox with run_cubin_probe_outputs (the facts.probe of ktime {check: true} says).
- A ktime past wait_s answers pending (run_status {id} names its phase and shard). Its budget is KernelBox's dispatch deadline plus 120 s (900 s on Modal), or total_timeout when that asks for more, up to KSCOPE_KTIME_TIMEOUT_MAX_S (1800 s by default), and reply.deadline says what it got. A deadline refusal names the phase it stopped in, and the same request again reuses the plan and every shard already built. duration_shard: false skips the overhead control (one build less, overhead modelled), and quick: true implies it unless duration_shard: true.
- profile 'full_no_pm' collects what 'full' does except PM sampling (PmSampling and the UTCMMA timelines), which samples over the kernel's whole run and makes a long kernel's report large; it keeps the ordinary counters and SourceCounters. Name sections beside it to add more. When the worker stops an unnamed full_no_pm at its own limit, the serve profiles the launch again at once as 'hardware' (full_no_pm without the 8 sections NCU fills by instrumenting the SASS) under half that limit, a second billed call, and returns that with hardware_part naming both; never on a public serve, after a person-tier cut, or when the request named sections or metrics. Once stored, that profile holds later presses of the same cubin, function, launch, arguments, input, launch count and GPU type: an unnamed full_no_pm with no 'timeout' profiles 'hardware' alone under the whole limit, with source.code instrumented_part_remembered, until a profile holding every instrumented section finishes (a 'timeout' tries the full set again; mode 'full' counts too). A cut under a 'timeout' shorter than the default does not count. An unnamed full_no_pm of a SASS-patched kernel, or of a saved state derived from another cubin, whose SASS names one of UP2 to UP5, which NCU's predicated-on count clears, goes out as 'hardware' at once under the whole limit, on a public serve too, with hardware_part.skipped and the reason on the source line.
- A profile's timeout (1..240 s; 60 s for 'metrics' and 180 s for a section set when unset) bounds NCU's whole run on the KernelBox worker, every replay pass included, so the GPU queue and a container's placement come on top of it. A public serve, whose GPU its visitors share, holds a whole profile call to the 'profile' limit of KSCOPE_PUBLIC_GPU_CALL_MAX_S (20 s by default, as KernelBox's gpu_task_timeout_s, which it sends with every GPU call of every press, each kind to its own limit), gives NCU's passes 5 s less, and starts no second part. A person on a shared machine's KernelBox gets less, whatever the timeout asks: one GPU call, a profile or a run, holds the GPU at most KBOX_MCP_PERSON_GPU_CALL_MAX_S (60 s by default), and one launch's watchdog is at most KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S (10 s). Each result names the limit that held it (person_limit), and the failure of one cut there says so. Like a ktime's and a sass_trace's timeout, it never comes from the plan, whose timeout bounds one launch of a run. wait_s only decides when the reply turns pending, and the profile runs on. While a profile_cubin call is out, run_status says how long ago the serve handed it over, and the serve knows nothing more until KernelBox answers.

Values and patches
- sass_trace_get pages a trace (dest, opcode and rows filter it, and as: "f32" decodes). trace's reply has the hang verdict and the first NaN or Inf. trace_get {id} reads it, trace_diff {a, b} compares two, trace_explain {id} says why, and trace {name, function, scope: "block"} traces __sass__ blocks against their else twin.
- patches lists the patches and patch_history moves between them. sass_diff {a, b} shows what changed, where a and b are an artifact name (its current build), a version_id "v_<24 hex>" or a patch "patch:<name>:p<n>" such as "patch:k:p1".

The KernelBox server. KernelScope runs every kernel through a KernelBox MCP server, whose own tools also cover what this server has no tool for: gpu_catalog (the GPU types and their arches), gpu_queue (the shared queue), sass_lookup, sass_analyze and sass_resize. On a kernel this server holds, edit with its own sass_textedit and kbox_reschedule (the same rescheduler as KernelBox's sass_reschedule), so the edit becomes a patch here, and cancel your GPU runs with this server's gpu_queue_cancel.

The first ktime call per version builds an instrumented cubin. For a large kernel, set plan_only to true first and read work.measurement_shards. Each shard needs a separate build."""

def _templates() -> str:
    from .kernel_templates import TEMPLATES
    return ", ".join(TEMPLATES)


def _readback_limits():
    from ..abi import READBACK_ELEMS, readback_budget_text
    return f"{READBACK_ELEMS:,}", readback_budget_text()


LOOP = LOOP.replace("<TEMPLATES>", _templates())
LOOP = LOOP.replace("<READBACK_ELEMS>", _readback_limits()[0]).replace(
    "<READBACK_BUDGET>", _readback_limits()[1])

# help {topic: "speed"}: the plan choices that make a call slow, and the fast form of each
# (docs/SLOW_PLANS.md is the long form; plan_slow.py is the check that refuses the first one).
SPEED = """\
On an idle GPU a run costs about 2.5 s and a build about 7 s, most of it fixed, so work that fits in one call belongs in one call. Four plan choices make a call slow without changing the kernel.
- Fills a CPU draws. From 1 MiB up the GPU makes zero, constant, bits filling a whole number of 32-bit words, a wrapped seq or linspace whose period is at most 1 MiB and shorter than the buffer, and a randn or randbytes tile, and a route the worker cannot serve falls back to its CPU, which makes the same bytes. The serve builds ones, rand, perm, randint and offsets and ships them as data, as it does a pack group (a task's plan-args bridge leaves them to the worker as recipes); the KernelBox worker draws every other fill on its CPU while it holds the GPU, so a billed container waits for the draw. A quantized fill draws in full unless it says fast = true, and the full draw is its slowest form. fast = true draws the start of the buffer in full, as one tile, and fills the rest of the buffer with rotated copies of it, so the bytes change and the values repeat with the tile. The tile is 64 KiB, but a code/scale pair draws whole chunks of rows (a block-row of an e4m3 fill and 64 rows of the others), as many as bring the codes to 64 KiB, and its scale half draws the scales of those rows; give both halves fast = true and the same pair. Outside a [task] plan, randn, rand and randbytes draw the mix fill, at memory speed, when fast is absent or true and the fill carries no digest. A [task] plan draws them in full with no fast, as the 64 KiB tile with fast = true (rand refuses a tile) and as the mix fill only with fast = "mix". When the values do not matter, a u8 buffer can take fill = "randbytes" with fast = "mix".
- The plan check refuses a fill that a CPU takes 2 s or more to draw in its form, at the higher of the rate a job measured and the rate the docs gave, when another form is at least twice as fast at the job's rates. It refuses <SLOW_SIZES>, each size rounded up to a whole MiB, or a tenth of a GiB from 1 GiB. The serve holds a rand it builds to 64 Mi elements, below its size, so only a rand the worker draws from a recipe meets it. A quantized fill drawn in full is refused only where fast = true is at least twice as fast, so a fill of very wide rows, whose tile is big, is refused from a larger size, which its sentence names. No other fill, element type or tile size is refused. Each slow buffer gets two sentences: who draws it, how fast and from which size, then the faster form. Once a fill refuses the plan, neither it nor any fill the check reads after it is drawn or hashed, so the draw-time checks of a later buffer (such as a quantized layout, randn's std and mean, a carried digest, or the build of a fill KernelScope makes) wait until the slow buffers are fixed or allowed. Set allow_slow = true in the plan, or in a program, which turns this refusal into a warning: the same sentences come back as notes, and the plan's other checks still run. A [task] plan is only warned, and a fill that carries a digest is left alone. A run answers plan_unevaluated, whose error holds the sentences and whose eval.code is slow_plan, a save answers plan_broken, and in a sweep a refused point is a refused row, whose error is cut at 400 characters, while the other points run. A run of any shape evaluates the plan's default shape first, so a slow default refuses every shape. An evaluation saved before this check is used as it stands until the plan is evaluated again, as an edit makes it.
- One timed run per point. run {name, function, bench: true} times one point, while sweep {name, function, gpu_type, bench: true} times every point of the plan's [shapes] or [sweep] in one call (with compare: true it times even without bench); plan names another of the kernel's plans and points: [...] picks some. A sweep takes a run's patch_id, compare, ref, bench, gpu_type and repeat, but no version_id or phased_timing, and it takes its reference from its request alone, so a plan's ref and ref_launch do not reach it. On a public serve a sweep must go out as one GPU dispatch: at most 16 points, or 8 with a compare, and a point joins the others' dispatch only while their inputs fit and their readback stays within 32 MiB. A private serve splits a bigger sweep into several dispatches of the one call.
- Building kernels a run never launches. A build compiles every __global__ in its file, so put the kernel under experiment in a file of its own. propose_version {split: {verify_kernels: ["<symbol>"]}} checks only that kernel's split, but still compiles them all.
help {topic: "fills"} lists every fill and its keys."""
SPEED = SPEED.replace("<SLOW_SIZES>", ", ".join(
    f"{name} ({elem}) {'in full' if form == 'full' else 'as its tile'} from {size}"
    for name, elem, form, size in plan_slow.refused_sizes()))

# help {topic: "ktime"} (item 4): which capture answers which question. LOOP's "ktime in depth"
# points here. It is in _LONG, so help {} lists it and an agent that times nothing does not read it.
KTIME = """\
One capture and one query answer most timing questions. Send ktime {name, function, check: true} first: on the CPU, with no build and no GPU, it lists the plan's blockers at once (a key value that is wrong on its own is refused first), and for capture_mode "direct" the record's bytes and the firing log's K.

Capture modes (capture_mode):
- "detailed" (the default) keeps stamps in free registers and stores them at each EXIT, and inside the loop too under loops "immediate" or "ring". It measures latency "total" or "total-global" from the producer's own stamp, and it is the only mode that does so by default.
- "direct" stores each stamp as it is taken, from a register dead around its point, so it times a kernel at its register cap in one shard, on sm_100a, sm_103a and sm_120a. It measures the exposed wait unless the request names latency "total" or "total-global". Then it also measures a wait's total where the plan can hold the wait's producer stamp in a free register to its post store, which needs a producer that is an unguarded row of the wait's own basic block, and selection.latency lists every other wait that latency asks for, with the reason. It adds a note when it changes loops other than "last" or "immediate" to "last", latency to "exposed" (so a direct capture that leaves latency at its default, "total-global", always gets that note) or a wait_shape other than "auto" or "bracket" to "bracket", and builds its one shard without a note.
- "lifetime" records each warp's start and end only, and replaces loops, points, quick, max_shards, homes, timebase, settle_ns, persistent, ring_bytes, log_overflow, log_k, store_width, store_cache and exit_yield with its own without a note (a bad loops, homes, timebase, ring_bytes, store_width, store_cache or exit_yield value still refuses, and so do log_overflow "cap" and a numeric log_k).
- "counters" (sm_100a, sm_103a and sm_120a) builds the lifetime record and adds, per warp, a sum and a count at each counted point: each bracket in points.marks, each SASS block and each mbar_wait (points.kinds; with none, mbar_wait only when the request names no bracket or SASS block). Each pass of a point adds its (post - pre) SM clock cycles to the sum and 1 to the count, kept in shared memory and stored once at exit, and the run's document gives counters.points (sum, count, mean = sum / count, in cycles and in µs at each warp's SM clock), per_sm and per warp. These are sums and counts per point, never waits or a timeline, and each figure includes the point's own_cycles, the static straight-line cost of ktime's rows (a span around a loop of counted points reads high). A point the request reaches but that is not counted (a lone mark, another kind, a bracket D2.3 cannot time) is in counters.not_counted with a code and the reason. Where a planned point cannot be counted it refuses by name, with detail.reason counters_no_dead_register, counters_no_scoreboard or counters_smem (or counters_no_uniform_register, counters_start_skipped, counters_last_pass_only, counters_no_post_slot), and ktime {check: "full"} lists each such point as a blocker (check: true runs no planner, so it names only a wrong arch). It promises no overhead bound: on one B200 kernel it cost about 69 cycles per counted firing, so that kernel's 220-cycle steps ran +18 % longer (counters.cost says so).
- "hang" stores every stamp as it is taken, in one launch under a watchdog, so a kernel that never ends still leaves each warp's last stamp, and the reply says where each warp was last seen, with "at or after" where it may be past a wait. It times the exposed wait and keeps each loop point's last firing whatever latency and loops say, and its reply does not mention them. run {..., hang_snapshot: true} runs the same capture from a run's own keys and answers with a compact hang_snapshot: each warp's last stamp with its SASS row and source line, the wait it never left, its lane masks and its state. It holds no barrier state and no register values, and it is not a core dump. The kernel runs instrumented, so a hang that depends on timing may not reproduce, and its outputs are not judged.
- "probe" recompiles your source with each __mark__ as an event store and runs it beside the original cubin. A planner key it cannot take (points, loops, latency, warps, quick and the rest) is refused, by name or by the key's own check, unless it is null, false or 0 where that key allows it, so leave them out; it ignores a valid schedule.

Loops (loops):
- "last" (the default) keeps a loop point's last firing. In "detailed" and "direct" each loop that is a captured point's own innermost loop (other than for its own spin wait) also records its start clock and iteration count, and the loop_clock_off warning names such a loop that records neither. "direct" counts more loops than "detailed" on a kernel with few free registers, loops tested at their top included.
- "immediate" keeps more. In "detailed" each loop point that gets a ring keeps its last 16 firings in each warp and the rest keep "last" with a warning (when none gets one, it refuses with ktime_loop_immediate_budget); it refuses beside warps, and on sm_75, sm_80 and sm_89. On an arch with no USTGR (sm_90a and sm_120a) a ring stores each firing with STG, which adds 4 rows a firing (5 for a pair of stamps) and a wait for the store, so its timings are not comparable with sm_100a's. In "direct", when the log fits (else log_why says why and loop points keep "last", and a log_k that does not fit refuses with ktime_no_budget), each warp keeps one firing log of K entries, shared by every logged point, where a point with a pre and a post stamp takes two entries a firing (three with a producer stamp) and a single-stamp point one (log_k, a power of two from 16 to 4096; log_overflow "ring" keeps the last K entries, and "cap" the first K - 1 and the latest), and warps.cta_ranges or warp_ranges change the K sized for you, often up, though the filter's discard area can leave it lower (ktime {check: true} gives K with and without the filter), while log_k fixes K.
- "ring", in "detailed", stores every firing of each ring point into a shared-memory ring of ring_bytes per warp (sm_90a, sm_100a, sm_103a and sm_120a; ktime may shrink it to keep the launch's resident CTAs per SM), or directly into global memory when ring_storage is "global" (zero shared memory, zero exit copy, up to 1 MiB per warp, refuses counted warps). With ring_scope "all", non-loop timed points enter the ring too, including loop-free kernels. A point the ring cannot take keeps "last".
- "early", in "detailed", keeps early batches in order and clamps at the last slot, overwriting it with the newest batch once full (supported on both shared-memory and global rings, and with ring_scope "all").

Points (points): kinds, classes and opcodes filter the waits, force keeps a point whatever the filters say, and skip never plans one. opcodes takes up to 32 case-sensitive globs on a producer's printed opcode, and a pattern that matches nothing warns rather than refuses. opcode_rule decides which producers a wait is matched on. "own", the default, takes an mbarrier wait's arrives on its barrier, or all of its producers when none was found, and, on each scoreboard a scoreboard or BAR wait waits on, the producers proven to arm that scoreboard, or all of that scoreboard's producers when none is; "any" takes all of a wait's producers.

Reading a run: summary_only: true returns the lens and the per-point table, with no document. A wait's row there that carries cycle figures gives n, med, p95 and max, and, for a capture stored with them, p99, mean and sd (a "hang" capture's rows count the warps that fired instead). p99 is element (n * 99) // 100 of the sorted samples, so with 100 samples or fewer it is the largest, and sd divides by n. ktime_query {run_id, sql} answers anything else in SQL over every warp, point and kept firing (one SELECT or WITH statement; 50 rows by default and 2000 at most; median(x), pctl(x, q) and us(cycles); sql: ".schema" lists the tables).

What a reply left out, it names. In "direct" a point with no window (no register dead around its stamps, or no free scoreboard) is left out by name. In "detailed" and "direct" a waiter on one row that is a branch target (a spin loop's try row aside, which keeps both stamps) keeps one stamp, its post stamp, or its pre stamp when the waiter is control flow, and is not dropped for it: its stamps.wait is NULL, points.pair is 0, and the point's note says why."""


def _fills_text() -> str:
    """help {topic: "fills"}: one line per fill from plan_eval.fill_reference,
    so it cannot drift from what the evaluator accepts."""
    from ..plan_eval import _QUANT_FILLS, fill_reference
    rows = fill_reference()
    head = [
        'A buffer argument is a fill table in the plan\'s [args], such as x = { fill = "randn", n = "n" }. '
        'n is a count or a dims expression ("ceil_div(N, 2)"), or give shape = [rows, cols] instead. '
        "The element type is the pointer parameter's (float* is f32, unsigned* and uint4* are u32), "
        'and dtype = "float16" (or float32, bfloat16, int8, uint8, ...) retypes the buffer, n then '
        "counting its elements (fp16 data behind a uint4* pointer). Give a fill only the keys its "
        "line lists. seed (default 1) picks a random stream, and salt (an int) another stream of the "
        "same seed. randn, rand and randbytes draw the fast mix fill by default (memory speed, no "
        "period), and fast = false the full draw (slow on big buffers). In a plan with a [task] "
        "table, a fill with no fast draws in full and fast = true is the 64 KiB tile (rand refuses a "
        'tile), so only fast = "mix" draws the mix fill. On a quantized fill fast = true draws one tile and '
        "repeats it, rotated.",
        "Each fill, what it writes, and the keys it takes beside fill and n:"]
    lines = []
    quant = [r for r in rows if r["fill"] in _QUANT_FILLS]
    for r in rows:
        if r["fill"] in _QUANT_FILLS:
            continue
        keys = ", ".join(r["keys"]) or "none"
        lines.append(f"{r['fill']}: {r['what']}. Keys: {keys}.")
    if quant:
        keys = sorted({k for r in quant for k in r["keys"]})
        lines.append(", ".join(r["fill"] for r in quant) + f": {quant[0]['what']}. "
                     f"Keys, by format: {', '.join(keys)} (fast on all but the "
                     "u4_awq three).")
    from rsi_core.arches import L2_SIDE_ARCHES
    tail = [
        # what the measured fills need, and the way round (the sm_side refusal points here)
        "Measured fills, written on the GPU at run time: sm_side (u8, 256 B, each SM's die side by "
        "%smid) needs a B200/B300 with the CUDA 13.4 locality API, else refuses (no_locality_api, "
        "or one_side on one die); sm_supplemental (u8, 256 B, 1 per supplemental SM) needs "
        'locality_sreg (help {topic: "sides"}). page_side (u8, a '
        'byte per 2 MiB page of the buffer its buffer = "<name>" names) and side_hash (u32, n = 1) '
        f"need two L2 sides ({', '.join(L2_SIDE_ARCHES)}) and work on any driver, so on an H100 or "
        "an older driver they give an address's side; an SM's own side there needs an L2 latency "
        "probe.",
        "No fill draws uniform [lo, hi) floats, and rand is uniform [0, 1) only. Scale in the kernel "
        "(x * (hi - lo) + lo), or use randn's mean and std, or randint for "
        "integers in [lo, hi].",
        "A program's [buffers] takes fill tables only, and a step binds one as "
        '{ buf = "<name>" }. A kernel plan\'s [args] also takes an h5 dataset '
        '({ h5 = "<path>", dataset = "<name>" }), a list of numbers (the data itself) '
        'or "float32;n=4096" (a zeroed buffer).',
        # where agents meet the h5 binding, so that they choose a recipe where one makes the bytes
        "An h5 input is slow: the serve reads the file and sends its bytes to the GPU's worker. A recipe, "
        "such as randn, zero or a quantized fill, is made on the worker, but rand and ones, like perm and "
        "randint and a pack group, are built on the serve and sent as h5 is. So use h5 only for a captured "
        "case or a real checkpoint, and recipes for random weights, scales and activations."]
    return "\n".join(head + lines + tail)


FILLS = _fills_text()

CLIMB = """\
climb keeps a kernel only when it is still right and faster. Its judge checks each try against the task's numpy reference on hidden inputs it draws fresh, then times it against the incumbent in interleaved rounds on every shape, and journals every try. You bring the ideas.
- Tasks. init takes one of the repo's tasks: examples/climb/<task> (saxpy, mma_chain) or bench/sm120/<task> (rope_neox, transpose_bf16, softmax_vocab and more). A task name it does not know is refused with the whole list. This release ships none of these tasks, so init refuses until the checkout has one: a folder there with a task.toml.
- Any GPU. Each task was written and measured on sm_120a (RTX PRO 6000, RTX 5070), but init builds it for the arch of the GPU it runs on (gpu_type, else the serve's default GPU, as propose_version picks it), so send boundary and gpu_type on init and on every try: gpu_type: "B200", on a boundary that has one (help {topic: "deployment"} names them), builds for sm_100a, and a grid = "num_sms" launch gets the B200's 148 SMs. The tuning notes in a task's README and its baseline numbers are still sm_120a's.
- Start. climb {name, action: "init", task: "bench/sm120/rope_neox", boundary, gpu_type} checks and times the baseline and makes it kernel name's version with the task's plan, so run, ktime and compare work on it at once. get_version {name} reads the baseline source, and plan {name, function, comments: true} the shapes and fills.
- Each idea. propose_version {name, source, gpu_type}, then climb {name, action: "try", note, boundary, gpu_type} judges the current version (or version_id). A line // climb-launch: grid = cdiv(n, 1024); block = 256 in the source sets that try's own launch, which comes back as launches, and next is the ktime call with it. Only accepted: true moved the incumbent.
- sm_89 pin. On an arch whose GPUs differ in SM count (sm_89: the L4 has 58 SMs, the L40S 142), init pins the climb to the GPU it names, and every try and load runs on that GPU only. A pinned climb's ktime call in next names the boundary whose catalog was checked. It names the climb's GPU too, unless the request named no GPU, no default GPU is saved, and a call naming no GPU runs on the climb's GPU with the SM count it is frozen for, because a standard token may name only the GPU types opened to it. kbox climb's own calls leave the name out whenever the boundary's default GPU runs the climb's GPU with that count, because the boundary runs its default for a call that names none. ktime picks a GPU itself, so this call keeps the name where ktime would pick another GPU of the arch, such as an L4 climb on a Modal boundary that opens only the L40S. A load whose boundary serves the GPU with another SM count than the climb is frozen for, or with none, is refused (gpu_count_mismatch), in words that state both and with no hint. A try or load with its own launch gets no ktime call when this serve has no GPU catalog cached for the boundary, when the boundary has no name, or (a try, already judged) when the boundary serves the GPU with another count or none: next is then only the pointer to log and show, and next_withheld says why.
- Reads. climb {name, action: "status" | "log" | "best"}, and "show" with candidate: <try id>. Each returns versions, the version of each try, and sends nothing to a GPU.
- Refusals. arch_mismatch: a try on a GPU (or a version built for an arch) other than the one init chose; send init's gpu_type, or init a climb of another name on the other GPU. not_rebuildable: a SASS edit, an inline-SASS or unroll build, __sass__ blocks or an #include of a file beside the source, since climb builds the source itself. unsafe_flags: an nvcc flag past the safe policy. gpu_count_mismatch: the boundary serves the GPU with another SM count than the catalog gives it (a local L40S serves the L4 label with 142 SMs), or, for a pinned climb, than the climb is frozen for. gpu_count_unknown: an init that names no GPU, on a boundary that serves its default GPU with an SM count no catalog GPU of the arch has. Those two state the counts and have no hint. climb_error carries kbox climb's own words, and its hint, when it has one, maps a kbox climb flag to this tool's key or says the GPU is the serve's saved default. The hints of no_climb and unknown_task name an init call, arch_mismatch's names the propose_version or the gpu_type to send, unsafe_flags' says to propose the version without those flags, and not_rebuildable's says what climb can build, except on a try that has no CUDA source, which has no hint. climb_unavailable has a hint only when a private operation's refusal gives one. climb_path, climb_files, no_incumbent, bad_request, outside_read_root and unknown_version have no hint.
- Cost. init and each try check every shape on hidden inputs and then time interleaved rounds, so each takes tens of seconds to minutes and several GPU jobs. On a boundary that keeps no store, an output the judge compares element by element is fetched in 8 MiB slices, one launch each: init of rope_neox (outputs up to 160 MB) took about 3 minutes and 23 jobs there, so start with a task of small outputs, such as examples/climb/mma_chain or bench/sm120/kbh05_topk_bitonic."""

SIDES = """\
A B200 or B300 has two die sides, each with its own DRAM and L2, and the side a buffer lives on changes how fast an SM reads it. What a side-aware kernel needs:
- Read status first: its locality block (status {full: true} has it whole) is what the KernelBox server's driver says per GPU: domains (the sides), sms_per_domain (the SMs each side is guaranteed: 70 on a 148-SM B200), domain_sms (each side's SMs as [exec] splits them: guaranteed, and with_supplemental for supplemental = true, 76 and 72 on a B200 server), any_sms (side = "any": both sides' guaranteed SMs, 140) and locality_sreg, whether the locality registers read true values there (driver API 13050, CUDA 13.5, or later, two domains, sm_100 or later). On Modal it says state "remote", because Modal's driver is not read from here.
- Only on a GPU whose status locality.gpus[i].locality_sreg is true, a kernel reads its CTA's side with asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(d)); and whether its SM is a supplemental one (past the guaranteed count) with %%locality_domain_supplemental_sm the same way. The side is the same for every CTA of a cluster; the supplemental flag is per CTA. Both are PTX ISA 9.5 for sm_100 and later and need ptxas 13.5, the CUDA 13.5 toolkit: a 13.4 build fails loudly with "requires PTX ISA 9.5".
- Trap 1: size a persistent grid from the plan's num_sms (grid = "num_sms"), never from %nsmid or the device's SM count. Inside a green context that runs a kernel on one side's SMs, both still say the whole chip (148), so the grid overfills it and its spin barriers never finish; NVIDIA's cuSOLVER hung this way (CUDA 13.5 release notes).
- Trap 2: below driver API 13.5 (13050), for example under a cuda-compat-13-4 library (on Modal the image's library decides it), the registers read 0 for every CTA, silently, and KernelBox does not refuse a run that reads them, so check status before you rely on them. Never read "every CTA saw 0" as "everything ran on side 0"; where the registers do not work, use the sm_side map below instead.
- Put a buffer on one side with the plan's top-level [places] table, keyed by parameter name: [places] a0 = "side0", a1 = "side1" ("any" and "stripe" also exist; every key: help {topic: "plan_keys", name: "args"}). A placed buffer rounds up to the 2 MiB allocation granularity, and a stripe to at least two 16 MiB chunks, so place big buffers. A placement the GPU cannot make physical refuses the run rather than run unplaced, and the run's execution.mlop echoes each buffer's side (placed) and placed_backend "locality".
- Run a launch on one side's SMs with the plan's [exec] table: side = 0 or 1 (a green context, 70 SMs per side on a B200), side = "any" for both sides' guaranteed SMs at once (exactly 70 + 70), sm_count = N for only N of them (a per-side scaling curve) and coschedule = N for how many SMs the split keeps together for clusters (help {topic: "plan_keys", name: "exec"}). grid = "num_sms" sizes to the SMs the split granted, so coschedule without sm_count, where the split derives the count, refuses it (set sm_count), and the run refuses a result that does not echo the count it sized from.
- Learn an SM's side from an sm_side fill: [args] sm_side = { fill = "sm_side" }, a u8 buffer of always 256 bytes. Index it by %smid (in SASS, S2R Rx, SR_VIRTUALSMID): bit 7 is the side, bits 0-6 the SM's rank within its side, and 0xFF marks an id no SM has. The map is measured per chip and cached by its UUID, because one SKU splits its SMs anywhere from 70/78 to 78/70, so never hard-code it. Where locality_sreg is true KernelBox reads it exactly from the registers, and elsewhere a latency race measures it. help {topic: "fills"} says what it needs from the GPU and driver.
- Learn which SMs are supplemental from an sm_supplemental fill: [args] supp = { fill = "sm_supplemental" }, also u8 and 256 bytes by %smid: 1 for a supplemental SM, 0 for a guaranteed one, 0xFF for an id no SM has. On a B200 server the sides have 76 and 72 SMs against 70 guaranteed, so 6 and 2 are supplemental. A persistent megakernel that balances work by side gives those SMs smaller or stealable shares, so each side finishes together. It is read from %locality_domain_supplemental_sm, so it exists only where locality_sreg is true and refuses elsewhere; it is cached per chip beside the sm_side map.
- A fill lives only in a plan, because run's args cannot carry one, so save the plan first (plan {name, function, source}). sweep measures the map once per sweep and turns a row that ran on another chip into an error row.
- A persistent kernel with one CTA per SM (grid = "num_sms", and enough shared memory per CTA that only one fits) reads its side and rank from the map, and a rank filter (rank < K) gives both sides the same number of working SMs.
- In a latency-bound kernel, after cooperative_groups::this_grid().sync(), call __syncwarp() before a long loop: the barrier polls on thread 0 only, so when it spins warp 0 can leave diverged and run the loop as two serialized halves (1.9x slower for a one-SM-per-side stream on a B200). A ticket barrier on a one-block-per-SM grid avoids it too. In a DRAM-bound loop it measured slightly slower.
- Prove the locality, not just the speed. Have each CTA write an audit word (its %smid, its map entry and the side of the buffer it read) to an output, then check one CTA per SM and that every working CTA read its own side. Then profile {metrics: ["lts__t_sectors_srcunit_ltcfabric.sum", "dram__bytes_read.sum"]}: the first counts the L2 sectors that crossed between the sides, which in a near run is only small shared data such as the map and any grid-wide counter, and in a far run is the whole stream. The second, against the bytes the kernel should read, checks coverage.
- page_side and side_hash fills give the side of any address of a buffer that is not placed (help {topic: "fills"}).
- Under [exec] a cluster kernel runs only where the cluster fits the side's SMs: the worker asks the driver first, refuses one that fits nowhere (exec_side_cluster), and the run's execution says how many clusters fit at once (exec_side.clusters, max_active_clusters).
- A cluster always runs on one side, so a 16-block cluster may not fit everywhere on a 70-SM side: preferred_cluster = [16, 1, 1] beside cluster = [8, 1, 1] asks for 16-block clusters where they fit and 8-block ones elsewhere (sm_100+), and cluster_policy and portable_cluster_size set the rest. run, ktime and the traces carry these plan keys, and profile refuses them, except portable_cluster_size = "allow_non_portable", which a compile-time cluster above 8 CTAs gets anyway (help {topic: "plan_keys"}).
- smem_carveout = 100 (or "max_shared"; 0 or "max_l1" for the most L1, 1 to 99 a percentage, -1 the driver's choice) prefers a shared-memory and L1 split on every launch of a run, apart from smem, which sizes a block's shared memory. It is a preference the driver may override: profile carries it, and NCU's launch__shared_mem_config_size shows the split the launch got (help {topic: "plan_keys"}).
- l2_window = { param = "w" } with l2_persist_bytes keeps a buffer's lines in an L2 set-aside across a run's launches, and the worker resets both after the run. run, ktime and the traces carry them, and MIG refuses the set-aside.
- L2 hints act per L2 slice, not per side. createpolicy, the .L2::evict_first and .L2::evict_last load and store qualifiers, prefetch.L2, cuda::annotated_ptr with cuda::access_property, and l2_window all change how long a line stays in the L2 slice that owns its address, never which side that slice is on. So a line of far memory still crosses the die fabric on every miss, and a hint cannot make a far buffer near: place the buffer instead.
- help {topic: "deployment"} carries what the operator says about each boundary, such as whether its placement is real.
- profile {name, function, preset: "sides"} collects those fabric counters for you, beside the default ones, with lts__t_sectors.sum, DRAM bytes and the green context launch facts. Its sides block gives fabric_share (fabric over all L2 sectors) and far_fraction (fabric over the other L2 sectors, about the share of the kernel's own sectors that came from the other side). A far sector is counted at both sides' L2 slices, so a wholly far read shows fabric_share near 0.5, not 1: on a B200 server a near read gave 0.0024 and 0.0024, and a far one 0.484 and 0.94 (not exactly 1). Only reads were measured, not writes or atomics. A sides profile has its own metric set, so profile_diff compares it only with another sides profile. L2, fabric and DRAM counters are whole-device, so under a green context they also count any other work on the GPU.
- ktime splits its warps by side once this GPU's map is cached (a run of a plan with an sm_side fill caches it): summary.sides gives each side's warps, SMs and start, end and median end cycles, and names the side that finished last and by how much.
"""

# help {topic: "plans"}: the TOML plan with [shapes] and [sweep]; tests/test_plan_sweep.py
# saves and sweeps PLAN_EXAMPLE verbatim, so the example cannot rot
PLAN_EXAMPLE = """\
grid = "ceil_div(n, 256)"   # a string is a dims expression
block = 256
outputs = ["out"]

[dims]
n = 4096                    # base sizes ([shapes] change them)

[args]                      # by parameter name
x = { fill = "randn", n = "n" }
y = { fill = "randn", n = "n" }
out = { fill = "zero", n = "n" }
a = 2.0
n = "n"

[shapes.small]              # a named point: the dims it changes
n = 1024

[shapes.big]
n = 65536

[sweep]
points = ["small", "big"]
product = { n = [3000, 70000] }   # adds generated points n3000, n70000
max_points = 64
"""

PLANS = """\
A launch plan is TOML, one per kernel function.
1. plan {name: "k", function: "saxpy", comments: true} shows the saved plan explained, or a generated default.
2. Write the TOML, as in the example below.
3. plan {name: "k", function: "saxpy", source: "<toml>"} saves it. A save that does not evaluate is refused (code plan_broken) and the previous plan stays, unless allow_broken: true.
4. Every verb now needs only {name, function}.
Example, for a saxpy(x, y, out, a, n) kernel:
<EXAMPLE>
Every key, with its values, default, example and the plan check's answer to a wrong value: help {topic: "plan_keys"}.
Keys. At the top: grid, block (an int, a list of up to 3 ints, or one dims expression string such as "(ceil_div(n, 256), 1, 1)"; a list of expressions refuses), smem, outputs, atol/rtol, bench. [dims] names the sizes. [args] gives each kernel parameter by name: a number, a dims expression, or a fill table (help {topic: "fills"}). [expected] gives reference outputs. For work space a compare should not judge, outputs = [...] makes every other buffer an input, and tol = { act = { atol = 1e30 } } (or more) or readback = { act = 0 } leaves act "not judged" (never a fail, never a pass).
Shapes. Each [shapes.<name>] table is a named point that sets dims, launch keys or its own args (a dim is an int or a dims expression, and a fill's std a literal). shape: "<name>" on any verb runs that point, and fills, counts, grid and expected follow it. With [shapes], a verb with no shape runs the first one.
Sweeps. sweep {name, function} runs the [sweep] points in ONE dispatch, a verdict per point plus an aggregate. points: [...] runs a subset, by the same names (shape names, or generated names such as B2-S264), and sweep_get pages the rows. The [sweep] keys: points (shape names in order, such as points = ["small", "big"] for [shapes] tables small and big, never a table of dims, since a size such as n = 1024 goes in a [shapes] table; absent, every [shapes] table), product (a table of dim -> list of ints >= 0, one point per combination, named from its values, such as n3000 or B2-S264), draw (held-out sizes, such as draw = { seed = "s1", n = { range = [17, 8191], count = 4 } }, deterministic, odd unless prime = true) and max_points (default 64, at most 256, and more refuses before anything runs). A swept dim may not be named like a launch key (grid, block, smem, args, target). gpu_held_ms measures dispatch wall time after KernelBox admission and includes Modal placement. queue_ms measures KernelBox admission waits and elapsed_ms the whole call. batch_timing sums all items including timing references. container_ms and boot_ms exclude idle. gpu_active_ms includes launch latency. sol is the run's sol object (bytes, flops, peak, gbps), where bytes and flops may be a dims expression ("12*n"), and gives each timed row its bytes and gbps, plus roof_pct when a roof is known (sol's gbps, else the GPU's catalog peak). A point whose bytes and flops are both 0 gets none of them.
Past sweeps. Each artifact keeps its newest 200 sweeps, all its kernels together: a sweep that takes it past 200 removes the oldest (its reply says pruned, or prune_error when that failed), and an artifact that held more before the cap keeps them all (sweep_list says over_cap and count). sweep_list {name, function?} lists them newest first, without rows, a page at a time (before: the reply's next). sweep_get {name, sweep_id, reference: {sweep_id, function?, point?}} judges every row against a row of another stored sweep, such as the one from before a rebuild, with no GPU run: each vs_ref has same_dispatch: false, and its why names both builds when they differ.
compare: true adds each point's speedup and their geomean against a reference build: with patch_id the unpatched original, else ref: "ref" (the pinned one) or ref: "v_..." (an earlier version), and it refuses when the reference is the build being timed. Each point is judged by comparing both sides' outputs, as a compare run is, and by the plan's [expected] when it has one (else the row says judged_by: "pair"). A point gets a speedup only when it passes, and the aggregate a score only when every point passes with both sides timed.
Several GPUs. multi_gpu = true with gpu_count = N (2 to 8) launches on N GPUs, and only GPU 0 is checked and timed. h5_every_gpu = true (it needs a fixed gpu_count) also saves every buffer as each GPU held it in the run's .h5, as <buffer>_0 to <buffer>_<N-1> beside GPU 0's unchanged datasets: inputs before the launch, outputs after it, each copy up to a buffer's read_back or 65,536 elements. A run whose copies pass the readback budget refuses, and the reply's per_gpu_h5 says what they added. Only run saves them.
Versions. A plan belongs to a function, not to a version, so a plan saved for a new version (a new tile size, a new grid) is in force for every version of it, older ones too. A run, ktime, profile or sass_trace by version_id, and a compare's ref, launch under the plan in force, and when the version was made under a plan that launched it otherwise, launch_plan_mismatch says so and names its own launch as its plan wrote it (made_under.launch), which fits only the problem that plan set. Work from here on a version brings its own plan back. A launch that changes with the code goes on the run, on a bench_pair side (a: {function, version_id, grid, block}), in ref_launch (on the compare or in the plan) or in a [shapes] point.
A #define (TILE) that C++ reads is a build, not a launch point: make one kernel per value with kernel_new {name, copy_from, defines: {TILE: 32}} (the original's current text with these defines added) and sweep each, or hand-build one KernelBox batch from each one's run {dry_run: "submit"} item. A value that only a __sass__ row reads is a [sass_defines] entry, which a sweep varies with no compile, and a plan can live in the .cu file itself: help {topic: "defines"}.""".replace(
    "<EXAMPLE>", PLAN_EXAMPLE.rstrip("\n"))


# help {topic: "defines"}: tests/test_mcp_help_defines.py builds DEFINES_EXAMPLE, patches its block and
# reads its sweep's points, so the example cannot rot
DEFINES_EXAMPLE = """\
/*
#plan
grid = "ceil_div(n, 256)"
block = 256
outputs = ["y"]

[dims]
n = 4096

[args]
x = { fill = "randn", n = "n" }
y = { fill = "zero", n = "n" }
n = "n"

[sass_defines]
SCALE = 2                          # read only by the __sass__ row, as #SCALE

[sweep]
product = { SCALE = [1, 2, 4] }    # points SCALE1, SCALE2 and SCALE4, from one build
*/
__global__ void scale(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = x[i], u;
    __sass__(in(v), out(u)) {
      FMUL $u, $v, #SCALE
    } else {
      u = v * 2.0f;
    }
    y[i] = u;
  }
}
"""

DEFINES = """\
A plan can live in the .cu file, a define can be read by inline SASS alone, and a sweep can vary such a define with no compile.
1. Write the plan in a block comment whose first line is #plan, above the kernel, as in the example below. It is TOML with the keys of a saved plan (help {topic: "plans"}).
2. Build: propose_version {name: "k", source: "<the .cu text>", gpu_type: "L4"}. The build reads the blocks before nvcc, and it patches the __sass__ rows with each kernel's own values (its inline_sass_patch).
3. Check: plan_eval {name: "k", function: "scale"} evaluates the plan, its sweep points and their defines, with no GPU.
4. Sweep: sweep {name: "k", function: "scale", reference: {point: "SCALE2"}, gpu_type: "L4"} runs every point in one dispatch, each judged and timed against SCALE2.
Example, one kernel whose FMUL multiplies by #SCALE:
<EXAMPLE>
Where a block applies. A block applies to every __global__ function defined below it in its file, up to the next #plan block. A kernel above the first block has none. A block in a header the build includes with quotes applies to that header's kernels.
Blocks stack. A kernel's own block sits on the blocks above it in the file, and takes from them only [defines], [sass_defines], description, notes, trace, capture and save_h5. Every launch key ([dims], [args], [shapes], [sweep], grid, block and the rest) and every check ([expected], rtol, atol) belongs to the block that sets it, so each kernel's block holds its own launch. An empty /* #plan */ block ends the stack. The build reply's infile_plan_inherited note names each key a kernel took from a block above, and each one it left out, with that block's line.
Merge order, lowest first: the in-file blocks, then a saved plan (plan {name, function, source}), then the request's own keys. A table merges key by key, and any other value is replaced whole. defines_list (listed with ?profile=all) gives each define's value and source.
The two define tables.
- [defines] reaches nvcc as -DNAME=value, once for the whole file, so every kernel's plan must agree on each name (two values refuse plan_defines_conflict). A sweep never varies one (sweep_cpp_define).
- [sass_defines] never reaches nvcc. Only a __sass__ row reads it, as #NAME, each kernel with its own value. Its value must be a number C++ and the assembler read alike: a decimal integer with no leading zero, a hex integer, or a plain decimal float. A name that C++ code also reads refuses sass_define_used_in_cpp, and one named like a launch key refuses sass_define_reserved. A Python plan can set neither table (plan_defines_python).
#NAME in a __sass__ row stands for one immediate, written as text before the row assembles: IADD3 $j, $i, #STRIDE, RZ or LDG.E $v, desc[AUTO][$p.64+#OFF] (an address takes an integer). A bare STRIDE is never substituted. Refusals: sass_define_unknown (no such define in the kernel's plan), sass_define_not_number (a [defines] value such as 010) and sass_define_position (where no immediate stands, or in a control span, a directive or a barrier row).
A define sweep. A [sweep] product or draw key that names a [sass_defines] entry makes points that set it, named from the value (SCALE1, SCALE2, SCALE4). Each point is a patch of the one build with its own value and its own checks, nvcc runs once, and all points go in one dispatch. A sweep over a SASS define needs the build's inline SASS patch in force, which propose_version made. For a value C++ must see, write one kernel per value that calls shared code with the value as a template argument, each under its own #plan block, and sweep the kernels together: sweep {name, functions: ["k4", "k8"], reference: {function: "k4"}}.
The reference. reference: {function?, point?} names the row every other row is compared with. It runs first, in the same dispatch, and each row's vs_ref gives speedup and outputs: same, differ or not_compared (compared only when both rows' inputs are the same). In the example SCALE1 and SCALE4 rightly differ from SCALE2. sweep_get {name, sweep_id} pages the rows.""".replace(
    "<EXAMPLE>", DEFINES_EXAMPLE.rstrip("\n"))


def _forceable() -> str:
    from ..inline_sass.force import FORCEABLE
    return ", ".join(FORCEABLE)


INLINE_SASS = INLINE_SASS.replace("<FORCEABLE>", _forceable()).replace(
    "<UR_MAX_100>", str(_ur_max("sm_100a"))).replace("<UR_MAX>", str(_ur_max("sm_90a")))

_DEPLOYMENT_NONE = "This server has no deployment notes (KSCOPE_MCP_NOTES is unset)."

_TEXT = {"start": START, "keys": KEYS, "results": RESULTS, "lenses": LENSES,
         "inline_sass": INLINE_SASS, "vsass": VSASS, "loop": LOOP, "speed": SPEED, "plans": PLANS,
         "defines": DEFINES, "fills": FILLS, "climb": CLIMB, "sides": SIDES, "ktime": KTIME}
_DATA = ("deployment", "tutorials", "tools")
# the shared agent guides (kerneltools.guides): too long for help {} with no topic, which names them
_GUIDES = tuple(_guides.GUIDES)
#: the guide a build for each arch offers before an agent optimizes it (served when installed),
#: and its words, written out whole so the doc-pointer check reads the topic they name
ARCH_GUIDES = {"sm_100a": "b200", "sm_103a": "b200", "sm_120a": "sm120"}
_GUIDE_WORDS = {
    "b200": 'before you optimize for this GPU, read help {topic: "b200"} and help {topic: "sm100a"}',
    "sm120": 'before you optimize for this GPU, read help {topic: "sm120"}',
}
# Topics help {} lists beside the guides instead of embedding them: the generated long references, code_cold
# among them, and ktime, which only an agent that times a kernel needs. ktime is in _TEXT too, which answers it,
# so the checks of every _TEXT topic read it.
_LONG = ("plan_keys", "inline_sass_reference", "inline_sass_refusals", "sass_atlas", "code_cold", "ktime")
assert set(_TEXT) | set(_DATA) | set(_GUIDES) | set(_LONG) == set(TOPICS)


# A host with a big registry still gets a short reply: names past this many are only counted.
_BOUNDARIES_NAMED = 24
# and a boundary's public_note is cut past this many characters
_PUBLIC_NOTE_MAX = 1000


def boundary_text() -> str:
    """The GPU boundaries a call can name in its ``boundary`` key, and the one a call that names
    none goes to; nothing when the serve runs offline or has no registry. llama1b-mk feedback
    item 2: nothing an agent read first named them. Only names, postures and each boundary's
    public_note are shown: its labels and notes are free text that may hold a URL with a token in
    it, and its errors quote the bad values, while help answers every client. public_note is the
    one field an operator writes for every agent to read, such as whether a boundary's
    places are real. status {full: true} shows the rest, its URLs redacted."""
    if _mcp.offline_reason() is not None:
        return ""
    try:
        reg = _mcp.boundaries()
    except Exception:  # noqa: BLE001 - a malformed registry must not break help
        reg = {"error": True}
    if reg.get("error"):
        # rsi_core._mcp_boundaries._active_spec reads the registry first, so every GPU call fails with it.
        return ("The GPU boundary registry could not be read, so every GPU call is refused "
                "until it is fixed; status {full: true} shows why.")
    names = [f"{b['name']} ({b['posture']})" if b.get("posture") else b["name"]
             for b in reg.get("boundaries") or []]
    if not names:
        return ""
    more = len(names) - _BOUNDARIES_NAMED
    listed = ", ".join(names[:_BOUNDARIES_NAMED]) + (f" and {more} more" if more > 0 else "")
    current, selected = reg.get("current"), _mcp.selected_boundary()
    if selected is not None and selected not in {b["name"] for b in reg["boundaries"]}:
        # A serve keeps a default that the registry dropped, so that its runs refuse
        # (serve/server.py); the name itself is not shown, since an export can be any text.
        goes_to = ("A call that names none is refused, because the boundary this serve was told "
                   "to use is not in the registry.")
    elif current and _mcp.boundary_chosen_by() is None:
        # nothing chose it, so a billed one refuses (rsi_core.mcp.refuse_unchosen_billed); whether it bills is
        # its GPU server's to say, which help does not ask (help said "goes to modal", and the run refused)
        goes_to = (f"A call that names none goes to {current} only when its GPU backend is local: a billed one "
                   f"(Modal, a cloud GPU) refuses until the call names it, as boundary: \"{current}\" (a run "
                   "relayed to your own GPU is not refused).")
    elif current:
        goes_to = f"A call that names none goes to {current}."
    elif _mcp.boundary_chosen_by() is None:
        goes_to = ("A call that names none goes to the serve's own KernelBox endpoint, if it has one, only "
                   "when its GPU backend is local: a billed one refuses until the call names a boundary (a run "
                   "relayed to your own GPU is not refused).")
    else:
        goes_to = ("A call that names none goes to the serve's own KernelBox endpoint, if it has "
                   "one.")
    notes = "".join(f"\n{b['name']}: {_cut(b['public_note'].strip())}"
                    for b in reg["boundaries"][:_BOUNDARIES_NAMED] if (b.get("public_note") or "").strip())
    return (f"GPU boundaries a call can name in its boundary key: {listed}. {goes_to} "
            "status {full: true} shows each one's label and note." + notes)


def _cut(note: str) -> str:
    return note if len(note) <= _PUBLIC_NOTE_MAX else note[:_PUBLIC_NOTE_MAX].rstrip() + " ..."


def deployment_text() -> str:
    from .mcp_binding import _deployment_notes
    return "\n\n".join(t for t in (_deployment_notes() or _DEPLOYMENT_NONE, boundary_text()) if t)


# the start page on a cpu-only server (KG_CPU_ONLY), whose GPU tools refuse
START_CPU_ONLY = ("This server is cpu-only: the build, the SASS reads, sass_pipe, inline SASS and "
                  "sass_textedit work here, and so does ktime {check: true}; every call that needs a "
                  "GPU (run, ktime past its check, profile, the traces, sweep, ref_compare) refuses "
                  "with code cpu_only.\n")


def _text(topic: str) -> str:
    if topic == "start":
        from rsi_core import serve_mode as _serve_mode
        return (START_CPU_ONLY + START) if _serve_mode.cpu_only() else START
    if topic in _TEXT:
        return _TEXT[topic]
    # the inline SASS reference answers in two topics, because with its refusal codes it passed one reply's
    # 64 KiB
    if topic == "inline_sass_reference":
        from ..inline_sass import reference
        return reference.words_text()
    if topic == "inline_sass_refusals":
        from ..inline_sass import reference
        return reference.refusals_text()
    if topic in _GUIDES:
        return _guides.text(topic)
    if topic == "plan_keys":
        from .plan_keys import overview
        return overview()
    if topic == "sass_atlas":
        return _guides.sass_atlas_chapter(None)
    if topic == "code_cold":
        return code_cold_text()
    if topic == "tutorials":
        from .tutorial_help import BRIEF
        return BRIEF
    if topic == "tools":
        return tools_text()
    return deployment_text()


CODE_COLD = """\
A kernel's code cold at a level, set up inside the timed launch. A component of a persistent kernel starts with its code wherever the code before it left it: in L2 near its SMs, in L2 only as the other die left it, or in no cache. A pre-phase (the plan's bench.pre) cannot set that up, because a GPU shared by time slices runs other work between two launches, and every launch loads the first 64 KB of its kernel's code into each GPC's instruction cache. So the kernel sets the state up itself, first thing, with the prologue at the end of this topic, and the run times what comes after it with a span (help {topic: "plan_keys", name: "bench"}).
- Paste the prologue above the kernel unchanged. Its __sass__ block (one LEPC row, which reads the code's address) must be in the file KernelScope builds, so the kernel follows the rules of help {topic: "inline_sass"}: extern "C", and no CALL.
- Call it first, from every thread of every CTA, and take the span's entry stamp after it:
  extern "C" __global__ void k(unsigned long long* cold, unsigned long long cold_words, const unsigned char* flush, unsigned long long flush_bytes, unsigned long long code_bytes, int level, unsigned long long* stamps, ...) { ks_code_cold(cold, cold_words, flush, flush_bytes, code_bytes, level); __syncwarp(); const unsigned long long entry = now_ns(); ... }
  The __syncwarp() matters: the prologue's grid syncs poll on thread 0 and can leave warp 0 diverged, and a diverged warp runs the code after it in two halves, the second from a warm cache. The prologue ends with one, so the code after the call starts converged; one of its own at the start of the timed code costs nothing and keeps that true if the kernel puts code in between.
- The plan, for one CTA per SM:
  grid = "num_sms"
  cooperative = true            # the prologue's grid syncs trap in a launch that is not cooperative
  bench = { span = "stamps" }   # the event times include the prologue; the span starts after it
  probes = ["cold"]             # the record changes every launch, and the reply reads it
  readback = { flush = 0 }
  [args]
  cold = { fill = "zero", n = 512 }          # 16 words, and 2 for each CTA
  cold_words = 512
  flush = { fill = "zero", n = 536870912 }   # two L2 sizes or more
  flush_bytes = 536870912
  code_bytes = 51264    # yours, from your build: the code from the LEPC row to the end of the function
  level = 1             # 0 off, 1 near_l2, 2 far_l2, 3 dram
  code_bytes comes from the build's SASS (sass_range {name, function}): the function's last row's offset plus 16, minus the LEPC row's offset. Less leaves the rest of the kernel as it was, and less than 14 KB is flagged probe_outside, since the probe itself ends 12 to 13 KB after the LEPC row; more reads past the function, and past the end of the module's code it faults.
- What each step does, at every level but off: an evictor runs 192 KB of other code on every SM (KS_CC_EVICT_PARTS x 16 KB, split over the CTA's warps), so the instruction caches hold other code; every thread reads its share of flush_bytes of flush, so L2 holds the flush's lines; then the code is warmed. near_l2 loads each 32-byte sector from every CTA (ld.global.cg), so each die that runs the code loaded it itself: an RTX PRO 6000 fills only the sector a load misses, and one load per 128-byte line left its code at the DRAM rate. far_l2 bulk-prefetches it (cp.async.bulk.prefetch.L2, or prefetch.global.L2 per sector before sm_90), which a B200 then reads at the far rate from either die, and waits 4 us by %globaltimer for the prefetches to land. dram warms nothing. A grid sync (cooperative_groups) ends each step, then the probe: thread 0 of every CTA runs 9 KB of code inside the prepared range for the first time and times its last 8 KB (one thread, because a fetch costs a warp what it costs one thread, and a diverged warp would run it twice). The first KB is not timed, because a branch landing prefetches about 1 KB, which also means the first KB after any branch is never cold.
- The reply's code_cold (in a compare, each side's): level (as the kernel ran it), reached (the level most CTAs' probes found the code at), states ({level: CTAs}), by_domain (the same per locality domain, on sm_100 or later with CUDA 13.5 or later), cycles_per_kb (min, median and max over the CTAs), as_asked, preempted (CTAs switched out during the probe: their wall time ran past their cycles, because %clock64 stands still while another context runs; they are left out), phases_us (evict, flush, warm and probe, as CTA 0 saw them), flags (record_short, no_code_bytes, no_flush, probe_outside, ctas_unprobed, and ctas_share_sms when the launch did not run one CTA per SM, which the rates assume, since a CTA can then find code its SM's other CTA fetched; any flag makes as_asked false), code (the address and bytes prepared) and rates (the table it was read with and where its numbers come from). The level names come from rates measured on an RTX PRO 6000 with this probe (icache 73, l2 255, dram 720 cycles per KB) and on a B200 by one warp (l1i 64, l15 160, near_l2 368, far_l2 626, and dram 895 with all SMs fetching); no B200 has run this probe yet. On another GPU reached is null and cycles_per_kb stands alone. A one-die GPU has no far side, so near_l2 and far_l2 both read as l2 there.
- What it costs and what it changes: every launch reads flush_bytes (512 MiB took about 445 us on an RTX PRO 6000) and runs the evictor (about 6 us) before the code after the call starts. The flush evicts the kernel's data from L2 too, so its data starts in DRAM at every level but off. The record read is the launch the run returns. Only run, and its compare, read the record into code_cold; a sweep and bench_pair do not yet.
- A build with it took about 45 s (inline SASS on sm_100a, sm_103a and sm_120a), most of it the inline SASS apply over the evictor's 12,288 rows.

The prologue:
"""


def code_cold_text() -> str:
    """help {topic: "code_cold"}: how to time code cold at a level, and the prologue itself."""
    from .. import code_cold
    return CODE_COLD + code_cold.header_text()


def tools_text() -> str:
    """help {topic: "tools"}: each tool a client can see that the default menu leaves out."""
    from .mcp_binding import RETIRED, SASS_MENU, default_menu, listed_tools, tool_catalog
    shown = listed_tools(tool_catalog())
    menu = default_menu()
    rest = [t for t in shown if t["name"] not in menu]
    return (f"The default menu (/mcp with no profile) lists {len(shown) - len(rest)} of all {len(shown)} tools: the "
            "optimization loop, a read for each pane of the web page, and every tool that is the only path to its "
            f"answer. `/mcp?profile=sass` exposes the focused {len(SASS_MENU)}-tool Inline SASS menu (cutting schema "
            "token overhead). Every tool stays callable by name on any connection, but a client such as Claude Code "
            "calls only the tools its menu listed, so to use omitted tools (including non-SASS utilities and any tool "
            "outside `DEFAULT_MENU` or `SASS_MENU`), connect to /mcp?profile=all, which lists every tool. "
            f"The {len(rest)} tools the default menu leaves out:\n"
            + "\n".join(f"- {t['name']}: {t['description']}" for t in rest)
            + "\nRetired tools, which no menu lists and a call refuses: "
            + "; ".join(f"{name}: {instead}" for name, instead in RETIRED.items()) + ".")


def arch_guide(arch) -> dict:
    """``{"guide": ...}`` naming the agent guide to read before optimizing a build for ``arch``
    (ARCH_GUIDES), or nothing when the arch has none or this install lacks it."""
    from rsi_core.arches import canonical_arch
    # a build's arch as sent (sm_100, sm_100f) names the same GPU as its canonical sm_100a
    name = ARCH_GUIDES.get(canonical_arch(arch, alias=True))
    if name not in _GUIDES:
        return {}
    return {"guide": _GUIDE_WORDS[name]}


def all_text() -> str:
    return "\n\n".join(_text(t) for t in TOPICS)


def _refuse(code: str, error: str, hint: str, **detail) -> Tuple[int, dict]:
    from .validate import refuse
    return refuse(400, "request", code, error, hint=hint,
                  detail=detail or None)


def _tool_keys(tool: str) -> Tuple[int, dict]:
    """One tool's documented keys: an op's catalog entry, a named adapter's
    schema, or the op an adapter dispatches."""
    from . import _OPS, op_schemas
    from .mcp_binding import _NAMED, RETIRED, tool_catalog
    names = sorted(t["name"] for t in tool_catalog())
    if tool in RETIRED:
        return _refuse("unknown_tool", f"help: {tool!r} was retired from MCP", RETIRED[tool], known=names)
    if tool not in names:
        near = op_schemas.close_matches(tool, names)
        return _refuse("unknown_tool", f"help: no tool {tool!r}",
                       ("did you mean " + ", ".join(near) + "? " if near else "")
                       + 'help {topic: "tools"} names the tools this menu leaves out', known=names)
    spec = _NAMED.get(tool)
    out = {"ok": True, "topic": "keys", "tool": tool}
    op = spec.get("op") if spec else tool
    if spec is not None and op is None:
        out["summary"] = spec["description"]
        out["request"] = {k: {kk: vv for kk, vv in p.items() if kk != "description"}
                          | ({"doc": p["description"]} if p.get("description") else {})
                          for k, p in spec["inputSchema"].get("properties", {}).items()}
        return 200, out
    entry = op_schemas.catalog({op: _OPS[op]})[0]
    from .mcp_binding import MCP_DEFAULTS
    for key, value in MCP_DEFAULTS.get(op, {}).items():
        # what this binding sends for an omitted key (the HTTP default is the web UI's), as tools/list shows
        entry["request"][key] = dict(entry["request"][key], default=value)
    if op != tool:
        out["op"] = op
    out.update({k: entry[k] for k in ("summary", "request", "reply", "next") if k in entry})
    out["also"] = ("every tool takes max_bytes and detail; a tool whose reply has one form sends it whole at "
                   "every detail (help {topic: \"results\"})")
    return 200, out


def help_reply(args: dict, handler=None) -> Tuple[int, dict]:
    """``help {topic?, tool?, name?}``: no topic lists topics and every text; a
    topic gives its text (keys: shared docs, or every key of ``tool``;
    tutorials: the registry and this serve's installs via ``handler``, or one by ``name``)."""
    topic, tool, name = args.get("topic"), args.get("tool"), args.get("name")
    if name is not None:
        if not isinstance(name, str) or not name:
            return _refuse("bad_request", "'name' must be a tutorial name",
                           'help {topic: "tutorials", name: "demo_inline_sass"}')
        if topic not in ("tutorials", "plan_keys", "sass_atlas"):
            return _refuse("bad_request", f"'name' goes with topic tutorials, plan_keys or sass_atlas, not {topic!r}",
                           f'help {{topic: "tutorials", name: "{name}"}}')
    if topic is not None and not isinstance(topic, str):
        return _refuse("bad_request", "'topic' must be a string",
                       "one of " + ", ".join(TOPICS))
    if tool is not None and (not isinstance(tool, str) or not tool):
        return _refuse("bad_request", "'tool' must be a tool name",
                       "help {topic: \"keys\", tool: \"run\"}")
    if tool is not None:
        if topic not in (None, "keys"):
            return _refuse("bad_request", f"'tool' goes with topic keys, not {topic!r}",
                           f"help {{topic: \"keys\", tool: \"{tool}\"}}")
        return _tool_keys(tool)
    if topic is None:
        return 200, {"ok": True, "topics": dict(TOPICS),
                     "next": "help {topic: \"<topic>\"} answers one topic",
                     "text": {t: _text(t) for t in TOPICS if t not in _GUIDES + _LONG},
                     "guides": list(_GUIDES + _LONG)}
    if topic not in TOPICS:
        return _refuse("unknown_topic", f"help: no topic {topic!r}",
                       "one of " + ", ".join(TOPICS), topics=list(TOPICS))
    if topic == "inline_sass_reference" and handler is not None:
        import json
        from . import handler_api
        from ..inline_sass import reference
        try:
            body = handler_api.inline_sass_reference_json(handler.server)
        except OSError:
            return handler_api.inline_sass_reference_unavailable()
        return 200, {"ok": True, "topic": topic, "text": reference.words_text(json.loads(body))}
    if topic == "tutorials":
        from .tutorial_help import tutorials_reply
        return tutorials_reply(handler, name)
    if topic == "sass_atlas" and name is not None:
        try:
            text = _guides.sass_atlas_startup_card() if name == "startup" else _guides.sass_atlas_chapter(name)
        except KeyError as exc:
            names = ["startup"] + [s for s, _, _ in _guides.sass_atlas_chapters()]
            return _refuse("unknown_chapter", str(exc),
                           'pass one of: ' + ", ".join(names), chapters=names)
        return 200, {"ok": True, "topic": topic, "name": name, "text": text}
    if topic == "plan_keys" and name is not None:
        from . import plan_keys
        text = plan_keys.section_text(name)
        if text is None:
            # a key rather than a section: name the section that holds it
            holder = next((k["section"] for k in plan_keys.reference()["keys"]
                           if name in (k["id"], k["title"])), None)
            return _refuse("unknown_section", f"help: plan_keys has no section {name!r}"
                           + (f"; {name!r} is a key of section {holder!r}" if holder else ""),
                           "one of " + ", ".join(plan_keys.section_names()), sections=plan_keys.section_names())
        return 200, {"ok": True, "topic": topic, "name": name, "text": text}
    out = {"ok": True, "topic": topic, "text": _text(topic)}
    if topic == "keys":
        from .op_schemas import SHARED_KEY_DOCS
        out["shared_keys"] = dict(SHARED_KEY_DOCS)
    return 200, out

