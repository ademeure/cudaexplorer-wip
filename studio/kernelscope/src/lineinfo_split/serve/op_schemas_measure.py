"""Request schemas of the build, run, measure and SASS-view ops (serve/op_schemas.py)."""
from __future__ import annotations

from typing import Dict

from ..ktime import (epilogue as _kt_epi, model as _kt_model, regcount as _kt_regcount,
                     reghome as _kt_reghome, gpu_state as _kt_gpu_state,
                     schedule as _kt_schedule)
from ..ktime.timebase import TIMEBASE_MODES as _KT_TIMEBASES
from .blocktrace_ops import SCOPES as _BLOCKTRACE_SCOPES
from .profile_diff import PROFILE_MODES
from .op_schema_keys import (LAUNCH_KEYS, _FAST_FUNCTION, _FAST_SECTIONS, _FUNCTION_FILTER, _GPU_RUN_KEYS,
                             _INLINE_SLICE,
                             _KTIME_LOG_K_NOTE, _KTIME_WARPS_NOTE, _LOOK_KEY, _EXPECT_KEY,
                             _NAME, _NAME_OR_RUN, _NVCC_FLAGS_DOC,
                             _PLAN_FORMAT, _PLAN_NAME,
                             _PLAN_SUBJECT, _RUN_EXTRA, _RUN_FOLLOWS, _RUN_ID,
                             _SASS_PAGE_KEYS, _SUBJECT, _VERIFY, _k, _s)


# ktime's ``schedule`` values (ktime/schedule.py), beyond the one-line doc tools/list carries.
_KTIME_SCHEDULE_NOTE = (
    "ktime puts its clock rows between your kernel's rows, and the scheduler must prove that "
    "every pair of rows still keeps its order. \"proven\": only ktime's own rows change, and a "
    "pair the scheduler cannot prove refuses the build. \"repair\" (the default): the same while "
    "every pair proves, so such a kernel builds to the same bytes; when a pair does not, ktime "
    "frees that pair's own rows of your kernel (their stall, barriers and waits), builds again, "
    "and labels the run as measured on a changed kernel, with every changed row. \"reschedule\": "
    "the scheduler may re-solve your kernel's control words (barrier-realloc, then full-refill); "
    "the run is proven and labelled as repair's is, with its tier. \"force\": as proven, but a "
    "pair of the compiler's own rows that cannot be proven no longer refuses; the run is labelled "
    "unverified and its outputs are compared with the unpatched kernel's. A pair that touches a "
    "row ktime inserted still refuses.")

# run's ``hang_snapshot`` beyond its one-line doc (serve/hang_snapshot.py)
HANG_SNAPSHOT_NOTE = (
    "true: run the kernel once as ktime's hang capture (capture_mode \"hang\"), under the run's "
    "timeout as its watchdog (default 5 s), and say where each warp stopped. Reply "
    "hang_snapshot {verdict (deadlock, livelock, deadlock+livelock, hang, fault, empty, "
    "completed), headline, states, warps [{warps, count, state (stuck, spinning, in flight, "
    "exited, never started), last {pc, row, sass, line}, waiting_in, lanes {launched, left, "
    "left_through}}], run_id}; ktime_get {run_id} opens the whole capture. A hang is ok false "
    "with code kernel_hang, a fault is ok false with code kernel_fault (where each warp was when "
    "the kernel faulted), and a launch that finished is ok true with verdict completed and no "
    "warps. The block holds each warp's position and lane masks, no barrier state and no "
    "register values, and is not a core dump. The kernel runs instrumented (more registers, a "
    "store at every stamp), so a hang that depends on timing may not reproduce, and outputs are "
    "not judged. Needs a KernelBox with run_cubin_salvage, and a kernel built for sm_90a or a "
    "Blackwell arch (sm_80 to sm_89 refuse, code ktime_arch). Refused with bench, compare, "
    "sanitize, repeat and other judged-run keys; with dry_run: true it says what would run.")

MEASURE_SCHEMAS: Dict[str, dict] = {
    "recompile": {
        "summary": "compile CUDA into an artifact (split, SASS map)",
        "request": {
            "source": _k("string", "the .cu text; a tree with local #include files "
                                   "goes in files instead, with main"),
            "files": _k("object", "{relpath: text}, at most 64, with main: the "
                                  "whole tree"),
            "main": _k("string", "with files: the main .cu"),
            "include_dirs": _k("array", "with files: -I dirs", items="string"),
            "project_root": _k("string", "with source: an include dir inside the server workdir"),
            "name": _k("string", "the artifact to (re)build", required=True),
            "expect_version": _k("string|null", "shown version, or null; both need an existing kernel, so omit it for a first build"),
            "arch": _k("string", "target arch"),
            "gpu_type": _k("string", "build for this GPU's arch"),
            "nvcc_flags": _k("array", _NVCC_FLAGS_DOC, items="string"),
            "defines": _k("object", "{NAME: value} preprocessor defines "
                                    "(use this, not -D in nvcc_flags)"),
            "split": _k("object", "{mode: files|fast, files, builtin_reads, "
                                  "verify_kernels}"),
            "lineinfo_mode": _k("string", "how inlined frames map to lines",
                                enum=["project-first", "deepest"],
                                default="project-first"),
            "lineinfo_files": _k("array", "relpaths whose frames win",
                                 items="string"),
            "verify": _VERIFY,
            "inline_artifact": _k("boolean", "return the artifact",
                                  default=False),
            "phased": _k("boolean", "reply after the compile",
                         default=False),
            "need_ptx": _k("boolean", "phased: false skips -ptx",
                           default=True),
            "early_run": _k("object", "phased: a run body to run on the early build"),
            "run_follows": _RUN_FOLLOWS,
            "preempt": _k("boolean", "stop the running proof",
                          default=False),
            "fast_function": _FAST_FUNCTION,
            "fast_sections": _FAST_SECTIONS,
            "inline_slice": _INLINE_SLICE,
        },
        "reply": "ok, artifact (name), arch, verified, notes, version_id, kernels "
                 "(registers, reg_cap, local_mem: LDL/STL and their top source "
                 "lines), vs_previous (what moved since the version it replaced)",
        "next": "POST /api/plan {name, source: <toml>} to set the launch, then a verb",
    },
    "plan": {
        "summary": "read or write the kernel's launch plan",
        "request": {
            **_PLAN_SUBJECT,
            # not required: a program plan names no one function
            "function": _s("string"),
            "program": _s("string"),
            "source": _k("string", "plan text to save"),
            "update": _k("object", "sets multi_gpu, gpu_count, h5_every_gpu, args, places, bench in source or saved plan; null drops one"),
            "format": _PLAN_FORMAT,
            "comments": _k("boolean", "annotated or terse default",
                           default=False),
            "copy_from": _k("string", "start from \"<fn>\"'s or \"<artifact>:<fn>\"'s "
                                      "plan; source goes over it"),
            "allow_broken": _k("boolean", "save it even if it does not evaluate",
                               default=False),
            **_PLAN_NAME,
        },
        "reply": "ok, source, format, resolved (the evaluated launch), summary, saved, "
                 "copied_from, plans",
    },
    "launch_preview": {
        "summary": "what a verb would launch, and from where",
        "request": {"name": _NAME, "function": _SUBJECT["function"],
                    "verb": _k("string", "the op to preview",
                               enum=["build", "run", "trace", "profile", "ktime",
                                     "sass_trace"], default="run"),
                    **{k: v for k, v in LAUNCH_KEYS.items() if k != "timeout"},
                    "smem": _k("integer", "alias of shmem (the two must agree)"),
                    "dims": _RUN_EXTRA["dims"],
                    "cooperative": _RUN_EXTRA["cooperative"]},
        "reply": "ok, launch, launch_from",
    },
    "readback_preview": {
        "summary": "what the next run saves in its .h5, and whether it fits",
        # the run's own keys, as sassrun takes them
        "request": {**_SUBJECT, **{k: v for k, v in LAUNCH_KEYS.items() if k != "timeout"},
                    **{k: _RUN_EXTRA[k] for k in ("dims", "compare", "ref", "readback",
                                                  "readback_elements", "readback_storage",
                                                  "capture")},
                    "version_id": _LOOK_KEY,
                    "expected": _s("boolean"),
                    "own_gpu": _k("boolean", "runs go to Your Modal GPU")},
        "reply": "ok, buffers [{param, name, side, count, kept, saved, bytes}], bytes, "
                 "leg_bytes, budget, sides, gpus, over {bytes, budget, sides, gpus, fit}, "
                 "refusal, options {outputs, inputs, storage: [{pick, saved, bytes, refused: code}]}, "
                 "picks, alloc_bytes, auto_whole_bytes",
    },
    "sassrun": {
        "summary": "run the kernel: outputs, verdict, bench, A/B",
        "request": {**_SUBJECT, **LAUNCH_KEYS, **_RUN_EXTRA,
                    "timeout": _k("number", "per-launch seconds, 0.05..60 (default 5)"),
                    "input_checks": _s("object"),
                    "sanitize": _k("boolean|string|object", "compute-sanitizer: true or a tool"),
                    "repeat": _k("boolean|integer",
                                 "determinism check: true (2) or N runs from one start state; "
                                 "same bits or outcome fail",
                                 note="N is 2..1000, the first run included. Every buffer the run "
                                      "judges (its outputs, never a probe) must keep its first "
                                      "run's bits on every later run, compared in 32-bit words, "
                                      "unsorted; else outcome fail, \"not deterministic\". Reply "
                                      "repeat {runs, stable, judged, unstable {name: {runs, "
                                      "words}}, first_unstable_run}. With compare only the run "
                                      "under test repeats. Not with sanitize."),
                    "phase_a": _k("boolean", "the pending phase-A build",
                                  default=False),
                    "early_run_token": _k("string", "collect the early run"),
                    "version_id": _LOOK_KEY,
                    "expect_version": _EXPECT_KEY,
                    "dry_run": _k("boolean|string", "resolve only; run nothing",
                                  default=False),
                    "static_audit": _k("boolean", "CPU cubin check before any GPU: regs, "
                                                  "LDL/STL, BRX/JMX, CALL, MEMBAR.ALL.GPU, max UR",
                                       default=False,
                                       note="Advice, never a refusal; with dry_run: true no GPU at "
                                            "all (dry_run \"submit\" refuses it). Reply static_audit "
                                            "{arch, sha256, registers, reg_cap?, functions, "
                                            "function_count, instructions, local_memory {ldl, stl, ldl_bytes, "
                                            "stl_bytes, dyn, lines, rows}, jump_tables, calls (+ "
                                            "unfollowed), membar_all_gpu, cctl_ivall (each {count, "
                                            "rows [{at, addr, sass}]}), max_ur (a lower bound, "
                                            "max_ur_note), ur_limit, elapsed_ms} "
                                            "or {error}, never a clean audit it did not do."),
                    "sol": _k("object", "with bench: {bytes, flops, peak, gbps}: SOL % "
                                        "in timing.sol"),
                    # no longer than main's line: the default tools/list menu sits at its 96 KiB ceiling
                    "same_as": _k("string", "\"auto\" or a run_id"),
                    "same_as_outputs": _s("array"),
                    "expected": _s("boolean", default=True),
                    "ref_launch": _k("object", "with compare: side 0's own {grid, "
                                     "block, shmem}"),
                    "cubins": _s("string"),
                    "placement_wait_s": _s("number"),
                    "wait_s": _k("number", "seconds, 0..900; then {pending, id}. Over "
                                           "~60 s a client drops the reply: run_status"
                                           " finds it"),
                    "hang_snapshot": _k("boolean", "where each warp hangs", note=HANG_SNAPSHOT_NOTE)},
        "reply": "ok, digests, same_as, readback_storage {asked, default, used, buffer_bytes, "
                 "side0_used?, note?}, run_id, outcome {state, n, differ, worst, sampled}, outputs, "
                 "expected_verdict, timing {time, median_us, compare {call, "
                 "delta_pct, noise_pct, clocks, thermal, clock_caveat, thermal_caveat}, prev "
                 "{call, delta_pct, noise_pct}}, launch, "
                 "launch_from, timings, probes?, static_audit?, hang_snapshot?",
    },
    "bench_pair": {
        "summary": "two kernels of one artifact in ONE dispatch on one GPU, ABBA rounds: "
                   "b's call vs a (another artifact's kernel: add its function to this "
                   "source first)",
        "request": {"name": _NAME,
                    "a": _k("object", "the baseline: {function, shape, plan, patch_id, ...}",
                            required=True,
                            note="a side takes function and run's launch keys (patch_id, "
                                 "version_id, plan, shape, dims, args, input, grid, block, "
                                 "shmem, cooperative, stored_launch); name, gpu_type, "
                                 "timeout and bench are the pair's"),
                    "b": _k("object", "the candidate; delta_pct < 0: b faster", required=True),
                    "bench": _k("boolean|object", "one timing for both (default: the plans')"),
                    "phased_timing": _s("string|object"),
                    "rounds": _k("integer", "even, 2..16, all in one dispatch: past its limits the "
                                 "pair refuses and names rounds_fit", default=4),
                    "download_files": _RUN_EXTRA["download_files"],
                    "outputs": _k("string", "same: b's outputs vs a's too",
                                  enum=["each", "same"], default="each"),
                    # WORK_DIFFERS_OPT_IN (serve/pair_verdict.py)
                    "work": _k("string", "differs: a call despite other work",
                               enum=["same", "differs"], default="same"),
                    # PAIR_VOUCH (serve/pair_verdict.py)
                    "vouch": _k("object", "launch keys (or {a, b}) that check each side's own "
                                          "cubin, untimed, in the dispatch",
                                note="one object vouches for both sides; {a}, {b} or {a, b} "
                                     "vouches per side (outputs \"same\" needs both); it "
                                     "takes plan, shape, dims, args, input, grid, block, "
                                     "shmem and cooperative, and keeps the side's block and "
                                     "cooperative unless it sets them"),
                    "gpu_type": _s("string"), "timeout": _s("number"),
                    "placement_wait_s": _s("number"), "wait_s": _s("number")},
        "reply": "ok, run_id, gpu {device, gpu_uuid, same_gpu}, a and b {function, "
                 "launch, outcome, median_us, cv, iters}, outputs {mode, state}, timing "
                 "{call, delta_pct, noise_pct, why_code, why, caveat, clocks, thermal, "
                 "clock_caveat, thermal_caveat, vouched, vouch_caveat}, vouch {mode, a, b, "
                 "same}, text",      # PAIR_VOUCH: vouch*
        "next": "bench_ledger {name, pair: run_id} reads the stored call back",
    },
    "gpu_queue_cancel": {
        "summary": "cancel one of your own runs on the shared GPU's queue",
        "request": {"id": _k("integer", "a gpu_queue row's id with cancellable: true",
                             required=True)},
        "reply": "ok, id, cancelled, state_was, freed; else code unknown_id, not_yours, "
                 "not_cancellable, not_stoppable or cancel_not_offered",
    },
    "run_status": {
        "summary": "where a pending run, profile or ktime is",
        "request": {"id": _k("string", "the id a pending run answered (required unless name is given)"),
                    "name": _k("string", "with no id: list your runs of this kernel whose reply "
                                         "is still to be read"),
                    "wait_s": _k("number", "with an id: seconds (0..900, default 0) to wait for the run to end")},
        "reply": "with name and no id: ok, name, runs [{id, op, done, state, function?, "
                 "cancel_id?, patch_id?, bench?, compare?, ref?, note?, ...}]; else ok, id, done, state (preparing, dispatched once a profile's one "
                 "profile_cubin call is handed to the KernelBox client, or KernelBox's batch "
                 "status such as queued "
                 "or running, then persisting while the serve stores the reply, and "
                 "finished, failed or cancelled only once done is true; \"waiting for a place: the GPU "
                 "line for all people is full (N runs)\" while KernelBox refuses its call for that line "
                 "being full, which the serve sends again for at most 5 minutes), elapsed_s, "
                 "progress?, queue?, line_wait? (that wait: runs, waited_s), gpu_wait? (on Modal "
                 "with no GPU yet: gpu_type, since, waited_s, slow past 10 s), placement_note? (slow: "
                 "what such a wait can mean and when KernelBox ends it), queue_position? and queue_note? "
                 "(Modal's backlog, which can count cancelled calls), history?, hint; "
                 "after a serve restart, from the run's stored record: state "
                 "(failed with code killed_by_restart, error and restart {at, cause} "
                 "for a run in flight then), stored",
    },
    "run_result": {
        "summary": "a pending run's (profile's, ktime's) reply, once done",
        "request": {"id": _k("string", "the id a pending run answered",
                             required=True),
                    "wait_s": _k("number", "seconds (0..900, default 0) to wait for the run to end; "
                                           "call again, not run_status")},
        "reply": "the run's own reply, or the pending reply while it runs (after wait_s); wait_note? "
                 "when still pending past 50 s, when the serve holds its most waiting reads, or when "
                 "a release restarts the serve (the id still answers after it)",
    },
    "trace": {
        "summary": "what each CUDA sub-expression computed, lane by lane: a value trace of one warp "
                   "(hangs, NaN, divergence)",
        "request": {"name": _NAME,
                    "kernel": _k("string", "the kernel (default: all); name one for speed"),
                    "function": _k("string", "alias of kernel"),
                    "arch": _k("string", "target arch (agrees with gpu_type)"),
                    "warp": _k("integer", "the warp to record, -1 = all", default=0),
                    "warps": _k("object|string", "a set, not with warp: {blocks: [0, 17] | smids: [0, 1], "
                                                 "in_block: [0, 3]} or \"blocks=0 in_block=0\""),
                    "device_iter_cap": _k("integer", "first-K firings kept"),
                    "runner": _k("string", "the execution backend", default="auto"),
                    "smem": _s("integer"),
                    "dims": _s("object"),
                    "cooperative": _s("boolean", default=False),
                    "scope": _k("string", "parts or __sass__ blocks",
                                enum=list(_BLOCKTRACE_SCOPES), default="parts",
                                note="a function of more rows than /api/status long_function_rows traces "
                                     "only scope block with lines, or with ops false, else needs_section"),
                    "l2_start": _GPU_RUN_KEYS["l2_start"],
                    "blocks": _k("array", "scope block: block ids",
                                 items="integer"),
                    "marks": _k("boolean", "scope block: keep __trace__",
                                default=True),
                    "ops": _k("boolean", "scope block: every CUDA operation too",
                              default=True),
                    "lines": _k("array", "scope block: [first, last] lines of ops",
                                items="integer"),
                    "plan_only": _k("boolean", "scope block: size it, run nothing",
                                    default=False),
                    "iters": _k("integer", "scope block: firings per point",
                                default=1),
                    "reference": _k("boolean", "scope block: run the else twin",
                                    default=True),
                    "sb_scope": _k("string", "scope block: rescheduled words",
                                   enum=["block", "program", "program+stalls"]),
                    "version_id": _LOOK_KEY,
                    **LAUNCH_KEYS},
        "reply": "ok, kernel, file, records; a refusal of one kernel carries kernels_done, the "
                 "kernels traced and stored before it",
    },
    "profile": {
        "summary": "Nsight Compute profile of the kernel: throughputs and stall reasons "
                   "(profile_source reads its hottest SASS rows)",
        "request": {**_SUBJECT, **LAUNCH_KEYS,
                    "timeout": _k("number", "NCU's own run on the worker, 1..240 s; the "
                                            "serve waits longer (help loop)"),
                    "wait_s": _k("number", "seconds until the reply turns pending; the "
                                           "profile runs on"),
                    "dims": _RUN_EXTRA["dims"],
                    "cooperative": _k("boolean", "a cooperative launch (grid.sync); default: the plan's"),
                    "profile": _k("string", "metrics or a section set",
                                  enum=list(PROFILE_MODES), default="metrics"),
                    "sections": _k("array|string", "NCU sections",
                                   items="string"),
                    "metrics": _k("array", "raw ncu metrics (max 64)", items="string"),
                    "preset": _k("string", "sides: add the L2 fabric and DRAM counters",
                                 enum=["sides"]),
                    "source": _k("boolean", "the per-instruction stall page"),
                    "report": _k("boolean", "return the .ncu-rep",
                                 default=False),
                    "report_sink": _k("string", "how the report travels",
                                      enum=["inline", "volume"]),
                    "report_max_bytes": _k("integer", "the report size cap"),
                    "download_files": _RUN_EXTRA["download_files"],
                    # the tools/list size pin holds it to its old length; help/profile says the rest
                    "clock_control": _k("string", "unset: base, or none if refused",
                                        enum=["base", "boost", "none"]),
                    "measure_clock": _k("boolean", "measure report.clock.ghz",
                                        default=False),
                    "cache_control": _k("string", "NCU cache: all flushes before "
                                        "each pass (default); none keeps it",
                                        enum=["all", "none"]),
                    "launch_count": _k("integer", "launches in the NCU item, 1..1024",
                                       default=1),
                    "setup": _k("array", "must be empty"),
                    "version_id": _LOOK_KEY,
                    "expect_version": _EXPECT_KEY,
                    "phase_a": _k("boolean", "the pending phase-A build",
                                  default=False)},
        "reply": "ok, run_id, profile, metrics, source (the page's summary); profile_record.clock "
                 "is the NCU clock frame that ran. With clock_control unset NCU locks the SM clock at "
                 "base unless the host refused the lock (then the frame is none and says why); "
                 "clock_note says when base ran, as durations then read longer and per-second "
                 "rates lower than at the running clock. Per-cycle figures compare only within "
                 "one frame; clock_control \"none\" runs at the GPU's own clock, and "
                 "measure_clock: true measures the GHz. preset \"sides\" adds sides: fabric_sectors, "
                 "l2_sectors, fabric_share, far_fraction, DRAM bytes and the green context launch "
                 "facts (also in profile_record), with notes on reading them; it collects its own "
                 "metric set, so profile_diff compares it only with another sides profile. "
                 "ncu_version names the NCU that took it (null from an older KernelBox), and "
                 "profile_diff's ncu_version_note says when two profiles' versions differ",
        "next": "POST /api/profile_source {name, run_id} for the per-instruction page; "
                "profile_get {name, run_id} reads the record back",
    },
    "profile_source": {
        "summary": "a stored profile's per-instruction page",
        "request": {"name": _NAME,
                    "function": _k("string", "the kernel (or run_id)"),
                    "run_id": _k("string", "one stored profile (rn_…)"),
                    "sass_sha256": _k("string", "this SASS's newest page"),
                    "top": _k("integer", "N hottest rows; 0: all"),
                    "min_share": _k("number", "min share of samples"),
                    "reason": _k("string", "rank by this stall reason"),
                    "with_text": _k("boolean", "SASS text per row"),
                    "format": _k("string", "text: TSV; page: the page",
                                 enum=["json", "text", "page"], default="json")},
        "reply": "ok, run_id, selected_by, page {rows, totals, sass_identity}; "
                 "with a filter or text: rows or text, rows_cut, more",
    },
    "source_preprocessed": {
        "summary": "the source after the C preprocessor ran (which #if branches survived)",
        "request": {"name": _NAME,
                    "defines": _k("object", "{NAME: value} defines to build with "
                                            "(default: the artifact's own)")},
        "reply": "ok, name, arch, source (preprocessed, rides max_bytes; on a person's serve each run of "
                 "an owner-only header's text, the toolkit's by default, is one line naming the file), "
                 "excluded_lines (dead #if branches as [start,end]), defines, defines_from",
    },
    "defines_list": {
        "summary": "the resolved preprocessor defines: each one's source uses and the #if regions it makes active/excluded",
        "request": {"name": _NAME,
                    "defines": _k("object", "{NAME: value} define set to describe "
                                            "(default: the artifact's own)")},
        "reply": "ok, name, arch, defines_from, defines [{name, value, source, "
                 "uses [{line, text}], makes_active [{line, directive, body_lines}], "
                 "makes_excluded [...]}] (rides max_bytes)",
    },
    "profile_get": {
        "summary": "a stored profile's record",
        "request": {"name": _NAME,
                    "run_id": _k("string", "the profile (default: the newest)"),
                    "function": _FUNCTION_FILTER,
                    "patch_id": _SUBJECT["patch_id"]},
        "reply": "ok, run_id, seeded?, ncu_version, profile, ncu_summary, report, source, record",
    },
    "power_get": {
        "summary": "a timed run's phased interval table or raw power series",
        "request": {"run_id": _k("string", "the run (its reply's power_get handle names it)",
                                 required=True),
                    "name": _k("string", "the artifact, checked against the run's"),
                    "side": _k("string", "a Compare's or a pair's side",
                               enum=["original", "patched", "a", "b"]),
                    "round": _k("integer", "the ABBA round, 0..15", default=0),
                    "part": _k("string", "the interval table or the raw series",
                               enum=["intervals", "series"], default="intervals"),
                    "columns": _k("array", "the interval table's columns to keep",
                                  items="string"),
                    "rows": _k("array", "[first, end) of the interval table's rows",
                               items="integer")},
        "reply": "ok, run_id, part, side?, round, settings, columns, column_meta, rows, "
                 "rows_total, row_range | kind, body",
    },
    "ktime": {
        "summary": "where the cycles go: measured per-warp waits at each SASS row (ktime@1); "
                   "check: true first says on the CPU if it fits and its cost; stages: "
                   "__mark__ (help loop)",
        "request": {**_SUBJECT, **LAUNCH_KEYS, **_GPU_RUN_KEYS,
                    "placement_wait_s": _s("number"),
                    "plan_only": _k("boolean", "plan only: no build, no GPU",
                                    default=False),
                    "check": _s("boolean|string", default=False),
                    "version_id": _LOOK_KEY,
                    "expect_version": _EXPECT_KEY,
                    "dry_run": _k("boolean", "alias of plan_only"),
                    "loops": _k("string", "how a loop point is stored",
                                enum=list(_kt_model.LOOP_MODES)),
                    "points": _k("object", "{force, skip, kinds, classes, opcodes, opcode_rule, "
                                           "anchors, sass_blocks, marks, sections}",
                                 note="a function of more rows than /api/status long_function_rows "
                                      "needs sections of at most that many rows together, or kinds [] "
                                      "without anchors.loop_exits (no waits), else needs_section"),
                    "warps": _k("object", "a FILTER {ctas, smids, early, late, max_warps, "
                                          "warp_in_cta, warp_ranges, cta_ranges, ...}; help keys",
                                note=_KTIME_WARPS_NOTE),
                    "quick": _k("boolean", "one shard only, and no overhead control "
                                           "(duration_shard)", default=False),
                    "warp_format": _s("string", enum=["json", "columns-v1"]),
                    "warps_page": _s("object"),
                    "latency": _k("string", "exposed, total, or total-global wait",
                                  default=_kt_model.LATENCY_DEFAULT,
                                  enum=_kt_model.LATENCY_MODES),
                    "timebase": _k("string", "a global time base",
                                   default="on", enum=_KT_TIMEBASES),
                    "gpu_state": _k("string", "idle or load the GPU before each "
                                              "timed launch",
                                    default=_kt_gpu_state.DEFAULT_MODE,
                                    enum=list(_kt_gpu_state.MODES)),
                    "gpu_state_ms": _k("integer", f"ms of gpu_state, {_kt_gpu_state.MIN_MS}.."
                                                  f"{_kt_gpu_state.MAX_MS} (default "
                                                  f"{_kt_gpu_state.DEFAULT_MS})"),
                    "homes": _k("string", "where stamps live",
                                default=_kt_reghome.HOMES_AUTO,
                                enum=_kt_reghome.HOMES_MODES),
                    "wait_shape": _k("string", "how a wait is bracketed",
                                     default="auto", enum=_kt_model.WAIT_SHAPES),
                    "exit_yield": _k("string", "exit block yield policy",
                                     default=_kt_epi.EXIT_YIELD_DEFAULT,
                                     enum=_kt_epi.EXIT_YIELD_MODES),
                    # D22 counters: the byte budget's words; mcp_help.py says what its figures are
                    "capture_mode": _k("string", "lifetime: entry/exit; counters: sums/counts; direct: no free register; probe: the __mark__s",
                                       default="detailed", enum=_kt_model.CAPTURE_MODES,
                                       note="a request that names no mode and chooses no points "
                                            "stamps a kernel's mbarrier waits alone, where it has "
                                            "any, as detailed with loops ring; one that names "
                                            "every kind of point runs as direct where detailed "
                                            "would time fewer than half; capture_fallback says "
                                            "which: help {topic: \"keys\", tool: \"ktime\"}. "
                                            "detailed times the SASS waits; hang stores each "
                                            "stamp as it is taken. counters gives sums and "
                                            "counts per point, never waits or a timeline: per "
                                            "warp, the sum and the count of (post - pre) SM "
                                            "clock cycles at each bracket, SASS block and "
                                            "mbar_wait (help topic ktime, D22)"),
                    "register_mode": _k("string", "register growth limit; same-waves keeps "
                                        "the grid's number of waves on the GPU's SMs",
                                        default=_kt_regcount.REGISTER_MODE_DEFAULT,
                                        enum=_kt_regcount.REGISTER_MODES),
                    "max_registers": _k("integer", "a register ceiling"),
                    "max_shards": _k("integer", "most shard builds, 1..32", default=8),
                    "ur_capture": _k("string", "CS2UR home",
                                     default="auto", enum=_kt_model.UR_CAPTURE_MODES),
                    "store_width": _k("string", "exit-block store width",
                                      default="auto", enum=_kt_model.STORE_WIDTHS),
                    "store_cache": _k("string", "exit-block store cache policy",
                                      default="normal", enum=_kt_model.STORE_CACHES),
                    "ring_bytes": _k("integer", "loops=ring|early: bytes per warp (64..131072 smem, 64..1048576 global)"),
                    "ring_storage": _k("string", "loops=ring|early: smem (default) or global memory ring",
                                       default=_kt_model.RING_STORAGE_DEFAULT,
                                       enum=list(_kt_model.RING_STORAGES)),
                    "ring_scope": _k("string", "loops=ring|early: loops (default) or all (includes non-loop points)",
                                     default=_kt_model.RING_SCOPE_DEFAULT,
                                     enum=list(_kt_model.RING_SCOPES)),
                    "log_overflow": _k("string", "direct+loops immediate: ring keeps the last K "
                                       "entries, cap the first K - 1 and the latest",
                                       default="ring", enum=["ring", "cap"]),
                    "log_k": _k("integer", "direct+loops immediate: the firing log's K, "
                                "16..4096, a power of two (default: the budget's)",
                                note=_KTIME_LOG_K_NOTE),
                    "spill": _k("boolean", "direct: spill live registers to stack "
                                "slots (STL/LDL) where too few are dead"),
                    "dual_copy": _k("string", "direct+warps; the serve builds the single "
                                    "copy, the dual copy is CLI-only", default="auto",
                                    enum=list(_kt_model.DUAL_COPY_MODES)),
                    "schedule": _k("string", "what of your kernel ktime may change to prove its "
                                   "build; a changed or unverified run is labelled",
                                   default=_kt_schedule.DEFAULT,
                                   enum=list(_kt_schedule.VALUES), note=_KTIME_SCHEDULE_NOTE),
                    "probe": _k("object", "capture_mode probe records the __mark__s: {events, warps_per_cta, ctas}; refuses points, persistent"),
                    "settle_ns": _k("integer", "ns of NANOSLEEP before the exit stores "
                                               "(detailed, direct)"),
                    "persistent": _k("boolean", "a persistent kernel: settle_ns 1 ms, in "
                                                "detailed mode only",
                                     default=False),
                    "summary_only": _s("boolean", default=False),
                    "total_timeout": _k("number", "whole-request seconds, up to "
                                        "KSCOPE_KTIME_TIMEOUT_MAX_S (1800); reply.deadline"),
                    "duration_shard": _k("boolean", "build the overhead control (one more "
                                         "full build); default true, false with quick"),
                    "time": _k("boolean|object", "also time the uninstrumented kernel "
                                                 "(base_run): true = the plan's bench, or "
                                                 "bench keys"),
                    "wait_s": _k("number", "seconds, 0..900; then {pending, id} for "
                                           "run_status / run_result")},
        "reply": "ok, run_id, ktime (the document) or ktime_wire, summary, build_memo, "
                 "shard_patches, ktime_file, cubin_sha256, measured_version_id, deadline "
                 "{effective_s, asked_s, max_s, why?}; summary_only: summary + points (+ "
                 "opcode_dropped when points.opcode_rule \"own\" left waits out), no ktime; "
                 "a whole document over 100 MB: ktime without warps + warps_withheld "
                 "{bytes, warps, points, limit, why, alternative}; "
                 "time: base_run {run_id (runs {run_id}), benchmark, timing}; "
                 "check: true or \"full\": blockers [{class, code, severity, rows [{idx, pc, "
                 "text, file, line, source (your line, or said to be the split source's), "
                 "line_table? (the cubin's)}], why, fix}] (severity refuses, may_refuse, "
                 "unknown or warns), suggest {request (a ktime request to copy, or null), "
                 "checked, why}, facts "
                 "(registers with headroom {declared, ceiling, grow, free_R_to_exit, "
                 "free_R_at_site}, smem, probe, control_flow, readback {budget_bytes, "
                 "outputs_alone, record, dispatch (both together, as the run reads them), "
                 "largest_output}; capture_mode direct: record_bytes and log_k, "
                 "each for all_warps and requested_warps, with fit: a warps range that "
                 "fits), estimate (shards, build_wall_s), cut, summary; "
                 "past wait_s: {pending, id}. On a GPU with a cached sm_side map (B200, B300), "
                 "summary.sides has a row per die side (warps, sms, lifetime_cycles, start, end "
                 "and median end cycles) and last_side, last_by_cycles, last_by_pct; without one, "
                 "summary.sides_why says why",
        "next": "POST /api/ktime_report {run_id} for the agent digest; POST /api/ktime_get "
                "{run_id, warps_page} pages a stored run",
    },
    "ktime_marks": {
        "summary": "Timeline marks (__mark__, __sass__ .mark/.begin/.end, SASS-pane "
                   "marks), each resolved or with its reason; ops edit pane marks",
        "request": {**_SUBJECT,
                    "patch_id": _k("integer", "the listing's patch (0: original; "
                                              "absent: what a capture times)"),
                    "op": _k("string", "list reads; the others write a SASS-pane mark",
                             default="list",
                             enum=["list", "add", "rename", "remove", "move", "confirm"]),
                    "mark": _k("object", "add {kind, name?, at|first+last}; rename {id, "
                                         "name}; remove/confirm {id}; move {id, at|first+last}"),
                    "cubin_sha256": _k("string", "your rows' cubin; another refuses "
                                                 "(stale_listing)"),
                    "sass_sha256": _k("string", "your rows' [addr, ic] digest; other code "
                                                "refuses"),
                    "prewarm": _k("boolean", "list: start a ktime worker now")},
        "reply": "ok, schema (ktime_marks@1), name, function, patch_id, listing "
                 "{cubin_sha256, sass_sha256, patch_id, generation}, marks [{id, name, kind "
                 "(mark | bracket), source (sass | cuda | block), status, at | first + last, "
                 "row(s), text, was?, why?, note?, candidates?, confirmable?, origin?, "
                 "instance?, span_why?}], counts {total, timed, <status>}; a write adds op, "
                 "id, notes?",
        "next": "POST /api/ktime {name, function, patch_id, points: {marks: true}} times "
                "every mark that resolves and answers the rest with their reason; "
                "{marks: {except: [names]}} times every mark but those",
    },
    "ktime_get": {
        "summary": "a stored ktime run, paged; or a failed run's record (rf_…), whole",
        "request": {"run_id": _k("string", "a stored run (rn_…) or a failed one (rf_…)"),
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "patch_id": _SUBJECT["patch_id"],
                    "list_only": _k("boolean", "the run list only", default=False),
                    "warp_format": _s("string", enum=["json", "columns-v1"]),
                    "warps_page": _s("object"),
                    "summary_only": _s("boolean", default=False)},
        "reply": "ok, run_id, ktime, summary, runs; summary_only: summary + points (+ "
                 "opcode_dropped when points.opcode_rule \"own\" left waits out), no ktime; "
                 "a whole document over 100 MB: ktime without warps + warps_withheld "
                 "{bytes, warps, points, limit, why, alternative} (warps_page pages them); "
                 "rf_…: failed_run {stage, code, error, hint, detail, phase} whole",
    },
    "ktime_diff": {
        "summary": "a stored ktime run vs an earlier one, per point",
        "request": {"run_id": _RUN_ID, "run_a": _s("string"),
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "ref_run_id": _k("string", "side B (default: the previous comparable)"),
                    "run_b": _s("string"),
                    "vs": _k("string", "side B rule", enum=["previous"]),
                    "normalize": _s("string")},
        "reply": "ok, a, b, comparable, differs, kernel_cycles, points, previous",
    },
    "ktime_report": {
        "summary": "an agent's digest of a stored ktime run",
        "request": {"run_id": _RUN_ID,
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "patch_id": _SUBJECT["patch_id"],
                    "buckets": _k("integer", "time buckets, 1..200", default=24),
                    "top": _k("integer", "wait series shown, 1..16", default=4),
                    "by": _k("string", "series per class or point",
                             default="class", enum=["class", "point"]),
                    "exit_block": _k("boolean", "count the exit block as alive",
                                     default=False),
                    "cap_warps": _k("integer", "warps per SM capacity"),
                    "bytes": _k("integer", "DRAM bytes one launch moves (speed)"),
                    "roof_gbs": _k("number", "DRAM roof GB/s (default: catalog)"),
                    "warp_table": _k("boolean|string", "warps as TSV: true or slowest:N,"
                                     "median:N,fastest:N,sample:N,latest:N,sm:K,cta:A-B,all,"
                                     "all@OFFSET,ids"),
                    "warp_cols": _k("string", "cells: gap since the last point, at from entry, "
                                    "or wait", enum=["gap", "at", "wait"]),
                    "warp_points": _k("array|string", "point ids or all", items="integer"),
                    "warp_long": _k("boolean", "add a row per kept loop firing"),
                    "by_sm": _k("boolean", "rows per SM: busy, last exit, slowest warp"),
                    "sm": _k("integer", "one SM's curves, not the per-SM average"),
                    "load_window": _k("number", "load returns' rolling cycles (default: bucket)"),
                    "load_warp": _k("integer", "load returns of one warp"),
                    "load_timing": _k("string", "load returns: all launches aligned, or the "
                                      "reference one", default="aligned",
                                      enum=["aligned", "reference"]),
                    "format": _k("string", "text, json or both",
                                 default="both", enum=["both", "text", "json"]),
                    "group_by": _s("string")},
        "reply": "ok, run_id, name, function, gpu_type (routing label), execution.gpu "
                 "(the board that ran), text, report (warp_table/by_sm: ktime_warps@1); "
                 "groups (group_by); "
                 "a failed run's id (rf_…): ktime_get's reply, its failed_run record whole",
    },
    "ktime_query": {
        "summary": "read-only SQL over a stored ktime run: every warp, point and firing",
        "request": {"run_id": _RUN_ID,
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "patch_id": _SUBJECT["patch_id"],
                    "sql": _k("string", "one SELECT; \".schema\" lists tables and columns",
                              required=True),
                    "limit": _k("integer", "rows shown, 1..2000; page with LIMIT/OFFSET",
                                default=50),
                    "timeout_s": _k("number", "time limit, s (max 30)", default=10)},
        "reply": "ok, run_id, text (TSV), rows, more, built?",
    },
    "sass_trace": {
        "summary": "what each SASS row wrote: every destination write of a warp range, on the GPU",
        "request": {**_SUBJECT, **LAUNCH_KEYS, **_GPU_RUN_KEYS,
                    "version_id": _LOOK_KEY,
                    "expect_version": _EXPECT_KEY,
                    # no concrete default: absent is every warp of block 0 up to 8,
                    # in whole warpgroups for a warpgroup-MMA kernel (docs/SASS_TRACE.md §9)
                    "warps": _k("object|string", "the warps traced: {first, count}, {cta, warp, count?} or "
                                                 "a set; absent: block 0's, up to 8"),
                    "capture_mode": _k("string", "crash: read even if it faults",
                                       enum=["checked", "crash"], default="checked"),
                    "fence": _k("string", "a fence after each row",
                                enum=["none", "gpu", "sys"], default="none"),
                    "ring_bytes": _k("integer", "ring bytes per warp"),
                    "range": _k("array", "[lo, hi): original rows",
                                items="integer",
                                note="a function of more rows than /api/status long_function_rows needs a "
                                     "range, ranges or sass_blocks of at most that many rows, else needs_section"),
                    "ranges": _k("array", "several [lo, hi) original row ranges, instead of range",
                                 items="array",
                                 note="only rows inside one of them are recorded; with sass_blocks, the rows "
                                      "both name"),
                    "lanes": _k("array", "lanes on the first page",
                                items="integer"),
                    "limit": _k("integer", "records on the first page", default=1024),
                    **_SASS_PAGE_KEYS,
                    "profile": _k("string", "how records are stored",
                                  enum=["auto", "vector", "ustgr", "dead"], default="auto"),
                    "reads": _k("string", "registers read, recorded before each row",
                                enum=["memory", "all", "none"], default="memory"),
                    "address_map": _k("boolean", "every warp, no records: the bytes each buffer had read "
                                                 "and written, as ranges (§3e)", default=False),
                    "address_log": _k("boolean", "memory rows' address registers only, whole blocks by "
                                                 "default: each execution's address (§3f)", default=False),
                    # no concrete default: checked keeps the first records, crash the newest (§2)
                    "keep": _k("string", "a full ring keeps the first or newest records",
                               enum=["first", "newest"]),
                    "sass_blocks": _k("boolean|array", "rows of the __sass__ blocks only: true or block ids",
                                      items="integer"),
                    "plan_only": _k("boolean", "plan only: no build, no GPU",
                                    default=False),
                    "dry_run": _k("boolean", "alias of plan_only")},
        "reply": "ok, run_id, sasstrace (the document: rows, traces, summary, build_memo, "
                 "sasstrace_file, records_file), page (the first page; matched when "
                 "filtered), text (a text format's records), runs, cubin_sha256, "
                 "measured_version_id",
        "next": "POST /api/sass_trace_get {run_id, warp, lanes, offset, limit, format: "
                "\"rows\", dest, op, rows, as} pages every warp",
    },
    "sass_trace_get": {
        "summary": "one page of a stored SASS trace",
        "request": {"run_id": _k("string", "a stored run (rn_…)"),
                    "name": _NAME_OR_RUN, "function": _FUNCTION_FILTER,
                    "patch_id": _SUBJECT["patch_id"],
                    "warp": _k("integer", "global warp (default: the first)"),
                    "lanes": _k("array", "lanes 0..31 (default all)", items="integer"),
                    "offset": _k("integer", "first record", default=0),
                    "limit": _k("integer", "records per page", default=1024),
                    **_SASS_PAGE_KEYS,
                    "list_only": _k("boolean", "the run list only", default=False),
                    "export": _k("string", "the whole capture as CSV instead of a page: an address "
                                           "log's addresses or an address map's ranges",
                                 enum=["addresses", "map"])},
        "reply": "ok, run_id, page ({warp, lanes, offset, count, total, written, lost, "
                 "matched?, records}), text (a text format), sasstrace and runs on the "
                 "first page; with export: csv (and lines, past_cap for addresses)",
    },
    "sass_banks": {
        "summary": "register file banks, not shared memory: a SASS listing's read conflicts "
                   "(shared memory: profile, smem_bank_conflicts)",
        "request": {
            "name": _s("string"),
            "function": _s("string"),
            "patch_id": _s("integer"),
            "arch": _k("string", "posted: the listing's arch"),
            "ic": _s("array", items="string"),
            "rw": _s("array"),
            "regs": _s("array", items="string"),
            "blocks": _k("array", "posted: flow.blocks"),
            "edges": _s("array"),
            "format": _k("string", "text: a line a row", enum=["json", "text"], default="json"),
            "rows": _k("array", "text: [lo, hi) idx window", items="integer"),
            "suggest": _k("boolean", "return safe .reuse, Y-drop, and parity-flip suggestions", default=False),
        },
        "reply": "ok, schema (kernelscope/sass_banks@1), arch, law {arch, silicon, status, "
                 "rule, ...}, law_arch, bank_mode (marginal: the model times the reads), n, banks, "
                 "and one flat array per field (columnar): "
                 "kind (0 nothing, 1 modelled, 2 outside, 3 unknown), why (index into reasons), "
                 "flags (1 guarded, 2 the law's estimate, 4 a form the law did not measure, "
                 "stalling), reads (2*banks per row: with "
                 "reuse, without), at + ops ([reg, port, flags] per read), conf, stall, "
                 "free, wait (2 per row: with, without), gap; reasons, hazards, totals "
                 "{stall, row_sum, time, rows, hazards, unsettled}, listing_sha256, "
                 "elapsed_ms; by name: name, patch_id, listing; format text: text, window",
    },
    "sass_pipe": {
        "summary": "which pipe or dependency bounds the SASS, on CPU using the SM Latency Model. "
                   "Send {name, function} for text or use format tsv",
        "request": {
            "name": _s("string"),
            "function": _s("string"),
            "patch_id": _s("integer"),
            "generation": _k("string", "by name: the build the page shows, else stale_listing"),
            "format": _k("string", "default text by name, json posted; tsv: atomic columns; rows: an object a row",
                         enum=["json", "text", "rows", "tsv"]),
            "rows": _k("array", "[lo, hi) idx window for text, rows or tsv", items="integer"),
            "section": _k("array", "by name: [lo, hi) idx, whole blocks; a long function needs one",
                          items="integer"),
            "arch": _k("string", "posted: the listing's arch"),
            "ic": _s("array", items="string"),
            "sass": _k("array", "posted: row texts, by flow idx"),
            "rw": _s("array"),
            "regs": _s("array", items="string"),
            "blocks": _k("array|string", "posted: flow.blocks, or \"sass\" by name for the first copy of each __sass__ block"),
            "edges": _s("array"),
            "block_line": _s("integer"),
            "instance": _s("integer", default=0),
            "src_lines": _s("array", items="integer"),
            "loop_iters": _s("integer", default=1),
            "perspectives": _s("boolean|array"),
            "save_tsv": _s("boolean", default=False),
            "tsv_path": _s("string"),
            "mem_cycles": _k("integer", "32-bit load cycles 1..20000; default L1-hit"),
            "warps": _k("integer", "warps per SMSP 1..16, >1 sm_120a only", default=1),
            "bank_stall_hides": _k("boolean", "true: a stall hides bank reads (one warp)",
                                   default=False),
            "switch": _k("array", "rows a traced diverged warp switches group after", items="integer"),
            "guard_off": _k("array", "rows a traced path runs guard-off", items="integer"),
            "guard_on": _k("array", "rows a traced path runs guard-on", items="integer"),
            "head": _k("integer", "the pane's bank column, first rows, 1..4096"),
        },
        "reply": "ok, schema (kernelscope/sass_pipe@1), arch, calibration (measured | "
                 "uncalibrated), silicon, warning, units [{id, label, kind, status, "
                 "source, note, ...}], forward, issue, predicate, banks, n, and one flat "
                 "array per field (columnar): t (issue cycle, -1 no row), u (unit index), "
                 "busy, bst, half, lat, latx, rrel, dom, src, pg, pgn, stall, y, wb, rb, wait, reuse, "
                 "bind, flags, conf, opc (index into opcodes), pp (index into pipes: the "
                 "row's catalog pipe {pipe, label, subpipe, provenance}); regs, wr + wat, rd + rat "
                 "(registers written / read per row); blocks; bank (the bank model's "
                 "reads, at, ops, conf, stall, kind, law) with bank_mode and "
                 "bank_law_arch; the bank column (be, bo, bce, bco, cfc, ...); "
                 "mem_cycles (the value used), mem_default (the arch's default: value, status, source) and "
                 "mem_source (default | request); occ (a fixed row's entry cycles, a box each); with warps > 1: warps, "
                 "own / share / wall (the multi-warp walk's per-row inputs) and mw {model (v2), warps, "
                 "span (the block's time), window {min, median, max}, t, delay, validation}; "
                 "per read of a fixed result rdc / rdcs / rdcn (NVIDIA's contract, its pool in "
                 "contract_sources, its reads), "
                 "rdcp / rdcpn (NVIDIA's smallest at the operand), rdcx (why a spacing is not "
                 "exact) with contract {available, reason, floors, min_reads}; flags 65536 / 131072 = below "
                 "the contract / below our silicon; with switch: csw, flag 262144; 524288 guard off; "
                 "with head: head true, n, of, the bank column, opc, regs, rd + rat only; "
                 "listing_sha256, elapsed_ms; by name: name, function, patch_id, "
                 "listing, tail_hidden, stale_warning; format text: text (a header, the legend, "
                 "then a line a row: [idx] t unit/pipe why(setter) stall bank flags sass); rows: "
                 "rows [{idx, t, unit, why, setter, stall, yield, bank, hit, flags, op, "
                 "sass}]; both: window, note (warps > 1) and the header fields; refusal codes: "
                 "bad_request, unknown_key, needs_section (a listing of more than /api/status "
                 "long_function_rows rows, a head too: send a section), "
                 "timing_unavailable, model_error; by name also the "
                 "listing's (unknown_artifact, unknown_function, no_flow, ...)",
    },
    "sass_pipes": {
        # each form's pipe, with its provenance (tools/list is at its byte budget)
        "summary": "each SASS form's pipe from the pipe catalog",
        "request": {
            "arch": _k("string", "the listing's arch", required=True),
            # ops (mnemonics with their modifiers), or name (an artifact: every form
            # of all its functions, after ops)
            "ops": _k("array", "forms (LDG.E.128), 1..4096", items="string"),
            "name": _s("string"),
        },
        "reply": "ok, schema (kernelscope/sass_pipes@1), arch, catalog (the arch has a pipe "
                 "catalog), ops (the forms answered, in order: the posted ops, then the "
                 "artifact's), pipes (per op: {pipe, label, subpipe, provenance {basis, "
                 "from_arch, method, assumed, text}, units {units, mode, steer, law, from_arch} where the "
                 "timing law covers the arch, or for a control form where a law rule places it} or null: no pipe data; a whole row, guard "
                 "and operands, reads as its form), unit_labels, warning (why a pipe is "
                 "null: no catalog for the arch, or the forms it names none for), truncated (with "
                 "name: more than 4096 forms), elapsed_ms",
    },
    "sass_sb_queues": {
        "summary": "each SASS form's in-order scoreboard queues (scheduler of record)",
        "request": {
            "arch": _k("string", "the listing's arch", required=True),
            "ops": _k("array", "forms (MUFU.RCP), 1..4096", items="string", required=True),
        },
        "reply": "ok, schema (kernelscope/sass_sb_queues@1), arch, source, ops, w (per op: "
                 "the write-completion queue token or null), r (the operand-read queue token "
                 "or null), elapsed_ms",
    },
    "sass_pane": {
        "summary": "the SASS pane's analyses of a listing: B in flight, range shares, SB focus",
        "request": {
            "arch": _k("string", "the listing's arch"),
            "insns": _k("array", "rows in order: {idx, sass, ic} or {label}; or send name", items="object"),
            "flow": _k("object", "ctrl, blocks, edges, calls, sb_deps, cfg_notes, flags; or send name"),
            "name": _k("string", "read the stored listing instead of posting it"),
            "function": _k("string", "with name: the kernel"),
            "patch_id": _k("integer", "with name: 0 the base cubin, absent the shown one"),
            "generation": _k("string", "with name: the build the page shows, else stale_listing"),
            "focus": _k("object", "{kind: wait|set, at, sbs}"),
        },
        "reply": "ok, schema (kernelscope/sass_pane@1); without focus: n, memory (per row: null for a "
                 "label, else {bytes, perThread, scoreboards, estimate, face}), range (per row: null "
                 "for a label, else [stall or null, depbar, global, other, orphan]); with focus: focus "
                 "{setters, inorder, guarded, noQueue, notes, steps} or {waits, notes, steps}, "
                 "queues_absent (why the in-order queues are not known); elapsed_ms",
    },
    "sass_range": {
        "summary": "count the build's SASS with no GPU or nvdisasm: insns, stall, SB waits, bank "
                   "cy over rows [lo, hi) or all of it, and opcodes: true counts each opcode",
        "request": {
            "name": _s("string", required=True),
            "function": _s("string", required=True),
            "patch_id": _s("integer"),
            "rows": _k("array", "[lo, hi]: instruction idx, hi exclusive; absent: every listed row",
                       items="integer"),
            "clamp": _k("boolean", "clamp out-of-range rows to the valid idx window instead of refusing",
                        default=False),
            "format": _k("string", "json: no text", enum=["text", "json"], default="text"),
            "bank_stall_hides": _k("boolean", "the bank column's stall-hides mode", default=False),
            "opcodes": _k("boolean", "count the rows by mnemonic too", default=False),
            "controls": _k("boolean", "each row's control word: stall, yield, scoreboards set and waited on",
                           default=False),
        },
        "reply": "ok, name, function, arch, patch_id, listing, rows, insns, labels, stall (the "
                 "control words' stall, summed: a floor), no_ctrl, waits {global, other, orphan}, "
                 "depbar, bank {cycles, rows, unknown} or bank_absent, opcodes "
                 "{mnemonic: rows} (most first; with opcodes), controls [{idx, pc, sass, span, stall, "
                 "yield, wbar, rbar, wait}] (with controls; span null on a row with no control word), "
                 "text (format text)",
    },
    "sass_deps": {
        "summary": "one SASS row's register and scoreboard dependencies (setters, readers, waits)",
        "request": {
            "name": _s("string", required=True),
            "function": _s("string", required=True),
            "patch_id": _s("integer"),
            "idx": _k("integer", "the row, 0-based (the UI's # is idx + 1)", required=True),
            "reg": _k("string", "only this register (R4, P0, UR6)"),
            "format": _k("string", "json: no text", enum=["text", "json"], default="text"),
        },
        "reply": "ok, name, function, arch, patch_id, listing, idx, sass, addr, reg, ctrl, reads "
                 "[{reg, from [{idx, xcall}], entry_live?}], writes [{reg, to [{idx, xcall}]}], depbar "
                 "{sb, count, count_reg, listed, guarded, known}, waits [{sb, depbar_count?, setters [{idx, "
                 "how}] (null for a DEPBAR wait short of a full drain: candidates), inorder [{idx, by, queue}], guarded, no_queue, notes}] (null: no "
                 "control word), sets [{sb, how, waits, notes}], ctrl_absent, deps_absent, "
                 "queues_absent, dataflow, text (format text)",
    },
    "sass_provenance": {
        "summary": "the build's SASS mapped to source lines (no nvcc -lineinfo or nvdisasm "
                   "needed): each row's source stack and k/N rank",
        "request": {
            "name": _NAME,
            "function": _k("string", "the kernel"),
            "by": _k("string", "group by part or line",
                     enum=["part", "line"], default="part"),
            "plain": _k("boolean", "plain -lineinfo listing", default=False),
            "tail": _k("boolean", "keep the trailing trap/NOPs", default=False),
            "key": _k("string", "only this group (groups[].key; l:<path>:<line>: <path> is the "
                                "project path in a project build)"),
            "format": _k("string", "text adds a reading; lines: one line per row, each stack once",
                         enum=["json", "text", "lines"], default="json"),
            "top": _k("integer", "format text: groups listed", default=20),
            "rows": _k("boolean|array", "false: groups only; [lo, hi]: idx window", items="integer"),
            "opcodes": _k("boolean", "per group, its own rows by mnemonic, not the rows", default=False),
            "match": _k("string", "only rows whose SASS holds one of these words: HMMA|UTCHMMA, ^LDG"),
            "own": _k("string", "only rows attributed to this group key, not those that merely inline it"),
        },
        "reply": "ok, schema, function, by, plain, tail, key, groups_total (with key), window (with rows), groups_only (rows false), "
                 "instructions, tail_hidden, indexed, truncated, rows [{i, idx, addr, sass, "
                 "primary_key, stack [{depth, file, line, path, shown, part, key, "
                 "rank, of, text, subexpr}]}], groups [{key, kind, path, file, "
                 "line, part, text, subexpr, n, direct, idx}] (idx: its rows' idx, one each, not a sass_range window; "
                 "rows false: spans, idx [lo, hi) runs that are, for idx; no kind, part, or path equal to file; opcodes: the groups owning "
                 "a kept row, opcodes {mnemonic: own rows} for spans), no_lineinfo, unindexed (opcodes; truncated), "
                 "text (format text), filtered {match, own, kept, of} (match or own), lines, stacks "
                 "[{id, frames, text}], groups_total (format lines)",
        "next": "POST /api/sass_provenance {name, rows: false} lists the groups alone; "
                "{name, key: <a groups[].key>} or {rows: [lo, hi]} their instructions",
    },
    "library_source": {
        "summary": "the text of one library header (CUB, Thrust, CUTLASS, the toolkit's) the kernel's build read",
        "request": {
            "name": _NAME,
            "path": _k("string", "a header as a frame or library_symbol names it, such as "
                                 "cub/block/block_scan.cuh", required=True),
        },
        "reply": "ok, name, path, root (the library it is under: cccl, toolkit, host or a shipped "
                 "library's name), bytes, sha256, source (the header's text); a header the build did "
                 "not read (or, past its cited ones, read under the host root) is "
                 "not_a_library_source, one changed on disk since the build is library_source_changed, and a workspace with library headers turned off is "
                 "library_depth_off",
        "next": "artifact_slice {name}'s library_files_index lists the headers a build read, with "
                "the rows whose inlining chain passes through each",
    },
    "library_symbol": {
        "summary": "which library headers the kernel's build on screen read declare a name, for Go to Definition",
        "request": {
            "name": _NAME,
            "symbol": _k("string", "one C or C++ name, such as BlockReduce", required=True),
            "class": _k("string", "the class a qualifier names, as BlockReduce for BR::TempStorage"),
        },
        "reply": "ok, name, symbol, known (false when the build recorded no list of the headers it "
                 "read: an older build, or one with the build memo off), headers (at most 8, best "
                 "first: {path, root, sha256}; never a header under the host root), hidden (null, or "
                 "the sentence saying why a header that declares it cannot be shown to this reader); "
                 "a workspace with library headers turned off is library_depth_off",
        "next": "library_source {name, path} gives a header's text; the page's own scan of it finds "
                "the line",
    },
}
