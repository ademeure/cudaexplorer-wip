# The edit loop: where a person's and an agent's wait goes

This note explains where KernelScope's CPU side spends the time between an action in the studio (an edit, a
Build, a new kernel, a list of kernels) and its result, and which designs in the serve exist because of those
measurements. The GPU side, KernelBox's run path and Modal's containers, appears here only as the one number the
serve sees. Paths under `serve/`, `inline_sass/` and `ktime/` are in `studio/kernelscope/src/lineinfo_split/`,
paths under `webui/` in `studio/kernelscope/`, paths under `sassedit/` in
`studio/kerneltools/python/kerneltools/`, and paths under `stall/` in `sass-isa/tools/stall/`.

Words used below. A **memo hit** is a build whose inputs were built before, so the serve replays the stored
result. The **reference twin** (`<kernel>__ref`) is the source with each `__sass__` block replaced by its `else`
body, which every build of a kernel with blocks also makes. A build answers in two steps: **phase A** replies with
real machine code as soon as it compiles, and the **upgrade** (phase B) proves that the split build is
byte-identical and saves the version. The **oracle gate** lists a patched cubin with `nvdisasm` to check its
bytes. Each kernel's ops run in a **kernel worker**, a process forked from the serve's warm **zygote**.

## 1. How to measure it

`studio/kernelscope/scripts/bench_edit_to_result.py` drives the real page in headless Chromium and splits each
sample by the timing fields the serve writes into its replies (`timings.rollup`, `timings.host`,
`phase_a_stages`, and an inline SASS patch's `timings_ms` and `serve_ms`). "Loop end" below is the page's own
`kscope:loop` event. Unless a section says otherwise, the numbers come from a scratch serve over a copy of a
busy store (435 kernels, 32 GB of data, a 317 MB `store.sqlite`) on a 128-thread x86-64 Linux box under heavy
load from other work (a one-minute load of 78 to 123), and the large-kernel numbers from a 24-thread AMD Ryzen 9
5900X Linux box at a load of 13 to 50. Each cell is a median of 3 to 10 samples. Absolute times move with the
load, so read them as sizes and compare only the before and after of one section.

Four traps cost real time when these numbers were taken.

- **A sampling profiler inside the process leans.** A profiler that runs as a thread and reads
  `sys._current_frames()` sees the profiled thread only when it lets go of the GIL, in a call such as `os.stat` or
  at CPython's 5 ms switch interval. Its shares lean toward code that makes many such calls. Before acting on
  one, time the suspect function with `time.perf_counter` and `time.thread_time` on its own thread, or use an
  out-of-process sampler such as py-spy (which in turn slows in-process work more than forked children).
- **A spike that moves between spans is someone else's work.** A span measures wall time, so a concurrent task
  holding the GIL inflates whichever span is open. A once-per-restart spike of 6 to 8 s that showed as `parse`
  one time and as instrument the next was a background prewarm loading the scheduler. When one cost lands in a
  different span each time, look for same-process work started near a fixed trigger, and gate it on a quiet
  worker.
- **Two serves in an A/B must be alike.** Restart both so the processes have the same age (an hour-older serve
  ran one phase at 110 ms against 30 ms on the same code), reset each kernel with `POST /api/recompile`, and check
  `counters.nvdisasm_runs` per edit. Use edit values neither serve has seen, because a store that already holds
  the bytes answers the oracle gate itself. Across two Python builds, give each interpreter its own
  `PYTHONPYCACHEPREFIX`: 3.12.3 and 3.12.13 share `cpython-312` `.pyc` files, the native walks' guards then refuse
  both libraries, and a 12 to 18 % gap read as 1.8x.
- **A harness must live where a kernel worker lives.** A worker resides in the kernel's products directory
  (`product_cache.owner_directory`, `<kernel>/.products`), and its memos last from patch to patch only there. A
  harness in the kernel's own directory kept every memo for one patch, and its absolute times were too high.

## 2. An inline SASS edit on a small kernel

Only the text inside a `__sass__` block changes. Edit to loop end took **2,500 ms** (2,310 to 3,015), measured
with the idle delay at 1 s. The default is now 0.2 s, its minimum (`edit.idleSeconds` in `webui/settings_schema.js`;
section 12).

| stage | ms | where |
|---|---|---|
| the page's idle delay before it builds | 1,015 | `webui/liveedit.js` |
| build request, a memo hit (the marked build is unchanged) | 140 | of which `persist` 41 |
| inline SASS patch request | 700 | `serve/inline_sass_ops.py` |
| ... assembling and scheduling the patched kernel | 355 to 380 | `sassedit/redump.py` |
| ... the oracle gate's `nvdisasm`, only when the patched bytes are new | 400 to 470 more | `sassedit/apply.py` |
| ... `verdict`, `mode_diff`, `version_snapshot` | 60, 55, 40 | |
| page work between the patch reply and the next request | 300 to 500 | not split |
| follow-up reads (`runs`, `latency_recompute`, `ref_set`, `bench_ledger`) | 150 | serial, after the patch |
| an armed run (`sassrun`), sent after the patch reply | 180 | `rollup.mcp` 58, `h5` 55, `gpu` 27, `verdict` 27 |

A person's edit is new bytes nearly every time, so their patch request is about 1,100 to 1,200 ms. Section 13
explains how a later patch now runs the snapshot's liveness pass beside the gate's, and why the gate never skips
its pass. The bench
swaps between two lines, so from its third sample on its bytes were already in `nvdisasm`'s listing store.

The oracle gate runs on its own thread while the redump and the partner mode's report-only fill run
(`sassedit.while-gate`), so `oracle-gate-join` shows only what is left of it. The apply's timings also split the
gate's thread (`oracle-gate` and `oracle-gate.<step>`, `sassedit/apply.py`), so a long join tells busy
`nvdisasm` slots or a pass another call started first from a slow listing. That listing cannot be warmed through
the `nvdisasm` fork server, because `nvdisasm` reads the whole cubin in its first milliseconds and does all its
work after that ([core/native/nvdisasm_forkserver/README.md](../../core/native/nvdisasm_forkserver/README.md),
"Why a whole-cubin listing cannot be warmed here").

**Why the page still waits for the gate.** The serve can answer before the gate (`verify: "deferred"`, the
default without a run in `serve/inline_sass_ops.py`), but the page sends `verify: "inline"`, or `"parallel"`
during an op (`webui/liveinline.js`). A deferred patch's reply carries no version id, so it gets no undo step and
no History event, and a person's work history matters more than about 300 ms. Freezing the version only after
its check is not a small reorder either, because the panes' rows come from the version snapshot's analysis and a
rebuild in between would join the patched bytes to the new build's artifact.

## 3. A CUDA edit and the precompiled header

| | with a `__sass__` block | without |
|---|---|---|
| edit to loop end | 4,320 ms | 2,900 ms |
| build request (phase A) | 1,570 | 1,550 |
| ... libclang `parse` | 1,030 | 1,020 |
| ... `nvcc` (cicc 400, preprocess 130 to 160, ptxas 40), overlapped with the parse | 590 to 640 | |
| upgrade request | 240 | 150 |
| inline SASS patch (as above, plus 160 to 200 queued behind the upgrade) | 870 | none |

The parse itself takes 35 to 55 ms. In 17 of 20 builds it took 820 to 1,250 ms because the toolkit's precompiled
header was rebuilt inside the build: the header directory keeps the 8 most recently used files
(`LINEINFO_SPLIT_PCH_KEEP`, `clang_setup.py`), and other processes of the same account sharing it evicted all 8
within 90 seconds. So a long-lived serve should get its own directory with `LINEINFO_SPLIT_PCH_DIR`. With 32
CUDA edits a side, the shared directory gave 12 parses of 660 to 890 ms and a private one none (29 to 45 ms); the
build request's median went from 528 to 438 ms without a block and from 928 to 563 ms with one.

`nvcc` itself, about 600 ms of a CUDA build, stays `nvcc` for every byte a build keeps. A kernel whose source
includes only toolkit headers gets its first rows sooner from NVRTC, as a preview that nvcc's view checks
(section 12).

## 4. A large kernel whose block is written on one line

An 884-row sm_103a kernel with one `__sass__` block rebuilt in full on every edit inside the block, with 4 to 16
`nvcc` runs, for two reasons that the code now handles.

- **The reference twin changed with the SASS text.** The twin kept the `else` body at its columns, and a block
  written on one line holds its SASS text before the `else` on that line, so every SASS edit moved the `else`
  body and rebuilt the twin (4 to 8 `nvcc` runs, 4 to 14 s). Now a head line that holds the block's own text is
  cut to one space (`inline_sass/rewrite.py:_blank_head`), so the twin keeps its lines and a SASS edit leaves it
  unchanged. The usual `} else {` line keeps its columns, so no shipped source's twin changed.
- **The parse never reused its cached unit.** The parse cache keeps a unit only while the names in the source's
  directory stay the same, and the serve writes several there at every build: each patch's
  `<kernel>.p<N>.cubin`, `build_memo_deps/`, the `.nvcc_out_*` scratch directory and the `proofroot-*` link. The
  fingerprint now leaves those out (`clang_setup.py:_serve_name`, `_SCRATCH_RE`), each name taken from its
  writer's constant where one exists. It still walks `build_memo_deps/` and leaves out only the memo's own
  records there, so a header a preamble probes there with `__has_include` still counts.

With both, an MCP `propose_version` of an edit inside the block went from 8,110 to 3,741 ms at a light load, with
0 `nvcc` runs where it had 4 to 11, and the page's twin pin beside the patch from 4,423 ms (4 `nvcc`) to 631 ms
(none). For a CUDA edit of the same kernel the parse went from about 1,000 ms every time to 368 ms after the
first, and phase A from 4,385 to 2,851 ms. Every version was proven byte-identical to `nvcc`'s own compile on
both sides.

One cause is left as it was. A build whose split search left statements whole publishes the coarse split and
starts a background refine (`serve/split_refine.py`); the next build stops it and compiles, so an edit inside a
block made before the split is exact still costs phase A and B in full. A replay of that edit was tried and taken
back, because an edit made while the refine ran stopped it for good and the twin never proved its finer split.

## 5. Scheduling a large kernel's patch

On the same kernel, with new bytes, a warm patch took about 4.7 s, and assembling and scheduling was most of it.
The scheduler walked the whole kernel again and again: one patch fills the pending rows three times (the
additive attempt, the accept rule's seamed fill and the reference attempt), each fill runs `predict_kernel` and
gate walks over every row, and the junction settle walks the kernel twice more. Per patch, `verify_kernel` ran 8
times and `predict_kernel` 11 to 13 times, some with exactly the inputs of an earlier call, and the floor chain
answered about 24,700 lookups. Four designs cut that, each byte-identical (the cubin's sha256, the schedule
verdict and the schedule report were compared on every patch).

**Memos for the share scope.** `verify_kernel`'s floor answers are kept for the whole share scope rather than one
walk (`stall/verify_schedule.py:_scope_floors`, keyed by the chain's map revisions, the silicon rules and the
timing law), and `hazard_surface` keeps a kernel's `verify_kernel` records so the same words walk once
(`sass_sched/surface.py:_verify_records`). The junction settle went from 822 to 263 ms and the patch from 5,980
to 5,035 ms. `verify_kernel` itself is untouched, because the stallwalk crate's `REF_SHA` stamps its syntax tree
and any edit turns the native walk off until the crate is stamped again.

**Forked fills.** From 600 rows (`sassedit/sched.py:ACCEPT_BESIDE_MIN_ROWS`,
`inline_sass/mode_diff.py:BESIDE_MIN_ROWS`) the seamed fill, the reference attempt (`sched._FillBeside`) and the
mode diff's partner fill (`mode_diff.BesideFills`) run in forked children beside the additive attempt; other
speculative fills fork from 2,000 rows (`SPEC_MIN_ROWS`), and `KBOX_SCHED_SPECULATE=0` forks none. A child's
answer is taken only for the very same call under the same verifier identity (the scheduler's code, its silicon
rules and its bundle), and nothing forks while that identity cannot be read or while another thread holds one of
the engine's or scheduler's locks (`sched._fork_locks`, `sass_sched.fork_locks`), so a child never stalls on one.
On a 728-row kernel the patch went from about 4,000 to 3,400 to 3,600 ms and the mode diff from 313 to 57 ms. The
op's thread did less than half the work, but it waits for the seamed child for most of what it saved, because on
a loaded box the children compete for cores and pay copy-on-write faults.

**The floor memo.** Each later patch's two forked fills asked the floor chain about 12,000 times each, the same
queries with the same answers as the previous patch, and a child's memos died with it.
`stall/floor_memo.py` keeps those answers in the kernel worker, at most 65,536 of them (`MEMO_MAX`). It is on only
inside `sass_sched.share_scope(identity=...)`, which kerneltools opens for each kernel of an apply. An answer is
kept under the block's verifier identity, the chain, the revisions of the floor maps, the knobs and what each
engine call reads again (the silicon rules, the environment, the timing law's digest and the WAW law's inputs,
which `stall_laws.pinned_law_inputs` reads once per engine call). A child hands back the answers it computed, and
the parent keeps them only under a prefix it made itself. While an `rsi_core.identity` reading is open the memo
neither keeps nor serves, because a kept answer cannot note the files its computation read.
`SASS_SCHED_SHARE_CHECK=1` computes every kept answer again, and a test that patches the chain's code between
two blocks calls `floor_memo.clear()` first. Measured with an earlier form of the memo, the seamed child went
from 1,775 to 1,321 ms and the patch from 3,468 to 3,037 ms; from the third patch neither child computed a single
floor. KernelScope forks the mode diff's reference child at the patch's level, outside every kernel's block, so
that child has no floor memo.

**Warming the first patch's settle.** The first patch after a worker's warm-up spent about 0.65 s more in the
junction settle than later ones, asking the timing law about the kernel's own instruction forms. The worker's
warm-up (`serve/inline_sass_warm.py:_warm_steps`) has a third step, `settle`, which asks the settle's engine calls
(`sched.warm_settle`) on the kernels of the current build that a patch changes. It decodes only kernels of at most
1,000 rows (`WARM_SETTLE_MAX_ROWS`), stops after 10,000 decoded rows (`WARM_SETTLE_DECODE_ROWS`) and walks at most
2,000 (`WARM_SETTLE_ROWS`), and it asks the worker's quiet gate before each engine call, because each holds the
scheduler's posture lock through its walk. The first settle went from about 910 to 310 ms; the step itself takes
about 0.8 to 0.9 s off the patch's path.

## 6. The first patch in a fresh kernel worker

A kernel worker is forked from the warm zygote, so it inherits the scheduler engine and the bundle's deep check
(a fork's check took 2.2 ms against 3,500 ms cold, and `load_sched_engine` 4.8 ms against 9.3 s to build it).
What a fork cannot inherit is the engine's `sass serve` assembler child, because `sass_client` drops a process's
servers at every fork. A fork's first assemble batch starts its own child, 717 to 863 ms for sm_103a, and the child
holds about 313 MiB.

So a worker whose kernel holds `__sass__` blocks starts that child at once, on a thread of its own
(`inline_sass_warm.start_assembler`, called from `serve/op_worker.py:_prewarm_phases`), but only while the engine
is already resident and the box is not busy. `bind` in the first patch went from 554 to 9 ms. The price is memory:
a worker whose first op is a build carries the 313 MiB child at its compile peak, and a worker whose ops never
patch holds it until it gives its idle engines back after 5 idle minutes (`op_worker._ENGINE_IDLE_S`,
`park_idle_engines`). A worker is reaped after 15 idle minutes (`KSCOPE_WORKER_IDLE_REAP_S`).

A fresh fork's first patch still takes about 4.5 s more than a warm one, mostly in assembling and scheduling and
in the op outside the engine's own timings. Which of that is per process, and so could move into the zygote, has
not been profiled.

## 7. A new kernel from a template

`kernel_new` does everything before it replies, because the person must be able to see and edit the kernel when
it opens: the build (phase A and B), the template's launch plan, and for a template with a block the inline SASS
patch with the oracle gate inline, so failed bytes never become a version. Two designs cut its wait.

- **The patch's cold loads run beside the build.** For a source with `__sass__` text, `kernel_new` runs the
  warm-up's engine and editor steps on a thread from before the build to the end of the op
  (`inline_sass_warm.warm_beside`). The thread stops before its next step once the op is done and is joined before
  the kernel's family hold is released, so it never outlives the op; it leaves out the `settle` step, which would
  read the new build beside the op's own first patch. Before, `bind` waited 400 to 1,250 ms on the assembler
  child's first table build. For `sass_playground` the patch went from 1,825 to 931 ms, while the build got about
  200 ms slower, mostly in `disasm`, whose parse shares the interpreter with the warm-up.
- **The dialog awaits only the index.** It opens the kernel through the kernel's index row, whose `live` flag says
  whether the editor writes to the kernel or to a `_live` copy (`webui/liveedit.js`), and the whole kernel list
  only repaints the picker behind the open (`refreshAfterCreate`). For about 1 s after the open the new kernel has
  no picker row. The dialog went from 3.6 to 1.9 s for `warp_sum` and from 5.4 to 3.5 s for `sass_playground`.

The served artifact, every cubin in the kernel's directory, the source and both plan files had the same sha256
with the code before and after.

## 8. The kernel list

`GET /api/subjects` (the picker's list, 2.5 to 3 MB) and MCP `list_kernels` took 2.4 to 4.1 s per call on the busy
store, and 7 to 8 s in the 20 s after a restart. A profile showed the same GPU catalog file parsed 5,649 times per
call and 2,099 artifact paths resolved one at a time. Four designs followed, each giving the same answer for the
same store state.

- Artifact paths of scratch rows and of every project's targets resolve in one bulk read per answer.
- A project target's plan peek uses the evaluation `plan_lookup.locate` has just read.
- A scratch row's function names, their count and its source's line count come from its version descriptor,
  which `versions.version_descriptor` writes from the same artifact by the same rules. The list reads the
  artifact only when the descriptor cannot say them all (an import, a lineage another writer set, or a
  descriptor not of the shape `version_descriptor` writes), at most 0.25 s of such reads per call
  (`serve/subjects.py:_SUBJ_FN_BUDGET_S`) and only for artifacts up to 8 MiB (`_SUBJ_FN_MAX_BYTES`). Before, a cold
  listing took about 98 calls to fill every row's functions. One row's names may add at most 16 KiB of JSON
  (`FN_NAMES_MAX_BYTES`); a longer list says `functions_cut` with its true `n_functions`.
- After a build the page reads only the rows that build can change (`GET /api/subjects?file=`, 1 to 2 KB, 340 to
  570 ms beside a patch) instead of the whole list (7.9 to 8.7 s beside the next edit's requests).

The first three took an answer from about 970 to 610 to 650 ms at the same load. What is left is mostly path
resolution (about 200 ms, three realpaths and three decodes of the version row per row) and plan peeks (about
150 ms).

## 9. The serve's memory and CPU

These keep more people's work on one box and cut a few first-op waits. Each was measured on a scratch serve over
the copy of the busy store, with the code before and after run back to back.

| change | before | after |
|---|---|---|
| a build keeps the split cubin's `nvdisasm` listing in the kernel's store | first cold patch after a build 3,493 ms, its decode 593 ms | 2,515 ms, decode 56 ms |
| `GET /api/status` drops a block the page never read | 125.4 ms and 209 KB per read | 24.2 ms and 21.6 KB |
| one read-only parse of each schema per process | worker private memory 213 to 238 MiB, `kernel-prefetch` 383 to 588 ms | 121 MiB, 2 to 11 ms |
| shared system headers enter a process-wide steady memo | `collect:reuse` 56 to 67 ms of one core per rebuild | 4 ms |
| the zygote also warms another arch's inline SASS engine (`KSCOPE_ZYGOTE_EXTRA_ARCHS`) | that arch's first inline SASS op 4,476 ms and 935 MiB private | 2,146 ms and 325 MiB, with 720 MiB more in the zygote |
| clang translation units leave their reference cycles when a build ends | a `warp_sum` worker 495 MiB after 25 rebuilds | 282 MiB, one live unit |
| the page's probes during an op read narrow endpoints (`/api/gpu_queue` and the worker list), not the whole status | 20.6 ms of serve CPU per round | 2.7 ms |

`KSCOPE_ZYGOTE_EXTRA_ARCHS` is empty by default (`serve/zygote.py:extra_archs`), and a personal serve ignores it,
because each extra arch costs the zygote about 720 MiB. It pays off only where many workers run inline SASS on an
arch other than the serve's own.

## 10. A GPU run's own serve time

A run on a B300 spent 3,904 ms in the serve's `h5` stage after the GPU's reply, for a 15 KB `.h5` file.

- **The `.h5` rule read every plan file.** The rule that keeps each kernel's two newest runs' files
  (`serve/run_h5.py`) spares any run a saved plan names, and it read every plan file of every kernel to find them:
  28,570 files and 316 MB on a large workspace, 1,112 ms with a warm page cache and seconds with a cold one. Each
  process now remembers a file's run ids under its stat signature, and the memo is saved in the workdir
  (`.h5-plan-names/memo.json`) because a run's worker is spawned rather than forked and would otherwise start
  empty. A new process's first call went from about 4,200 to about 300 ms. A save takes 98 to 150 ms, so it waits
  until 200 plan files were read since the last one (`_SAVE_AFTER_READS`), and the saved memo holds only for the
  code that made it (`code_identity`).
- **The rule runs after the reply.** A kernel worker runs the prune right after it sends the run's reply
  (`prunes_after_reply`), and the stage is split into `h5:prune` and `h5:attach` so a slow `h5` says which part was
  slow. A run written on a helper thread (an early run, or a patch's pending run) still prunes inside the write.
- **The page reads a pending run's result at once.** It sends `wait_s: 2` with `api/run_result`
  (`webui/sassedit_press.js`), and the serve holds the read until the run ends or 2 s pass, where the page used
  to wait 250 ms to 2 s between reads.

On a kernel without a block the run starts as soon as the build's first cubin exists (`serve/early_run.py`), so
the result can be painted before the loop ends.

## 11. Smaller rows

| action | ms | note |
|---|---|---|
| Build pressed with nothing changed, with a block | 1,185 | the patch is applied again in full (708) |
| Build pressed with nothing changed, without | 426 | |
| `propose_version`, same source | 56 | the build memo |
| `source_preprocessed` | 380 to 4,420 | grows with the artifact (71 KB to 53 MB) |
| `GET /data/<kernel>.json` | 6 to 111 | 71 KB to 53 MB |
| `state`, `patches`, `runs`, `undo_list`, `exp_tree`, `ref_set` | 2 to 12 each | |
| `sass_textedit`, the dump the page reads after each build | 50 to 78 | |
| first page load, cold browser cache | 1,720 | DOMContentLoaded 850 |

A page load used to make 219 requests. The shell now names its own files in packs, immutable under their token,
whose scripts its content security policy names by hash (`serve/shellpack.py`), so a cold load asks for about 17
files and a warm one for none.

Not measured yet: the armed `ktime`, `trace`, `sass_trace` and `profile` steps (the bench does not arm them the
way the page's control does), the per-function reads such as `get_version` and `sass_pane`, and the page's own
work after a patch reply.

## 12. Phase A's CPUs and the split's listing

In split-first mode (the default) a CUDA edit's first reply waits for the parts view that phase B publishes: the
split search, the split compile and the split's `-gi -hex` listing, one after another, while the original compiles
beside them. Three designs keep that chain short.

**The run-entries prewarm waits for the view; the dependency scans do not.** A phased build's memo scan
(`nvcc -M`), the record's device-pass scan (`nvcc -E -cubin`) and the run-entries prewarm (an in-process libclang
parse) used to start with the request. On Modal's 2-CPU container they took about 715 ms of CPU beside the split
search and the compiles. This change first held all three until phase A's view was out, but a scan that starts
after the compile cannot vouch for what the compile read: a header the compile read and that is removed before the
scan reaches it (an `__has_include` that later fails, a deleted shadowing file) is missing from the scan's rows,
every check after the scan looks only at the files it names, and the memo then maps the cubin to an input set
without that header, so a later build reuses it. Neither scan can prove after the fact what the compile saw: nvcc's
own `-MD` list would add a host preprocessor pass to the compile (it runs a second `gcc -E -M` after the device
pass), an NVRTC compile writes no list at all, and no fingerprint of the include search taken beforehand covers
`..` and absolute includes. So both scans start with the request again, beside the compile, which keeps that
window as short as it was before (`buildmemo.AsyncDepScan`, `buildmemo.BesideScan`,
`extra-tests/kernelscope/test_beside_scans.py`), and the pending marker of a split-first build again usually has the
beside record. Only the prewarm waits: `recompile_phased.start_held_prewarm` starts it when phase A's view is out
or the start ends any other way, and not at all for a build that was stopped or superseded. It is a cache keyed by
what it read itself, so a later read cannot make it answer for other bytes. `KSCOPE_BESIDE_AFTER_A=0` starts the
prewarm with the build. That switch restores only this hold: the superseded-at-once answer and the early `-gi -hex`
pass of a likely twin's original below have no switch, so a run with it is not a run of the old code. In a sealed
image (`KBOX_IDENTITY_WATCH=sealed`) `buildmemo.impl_digest` also reads the package's ~700 `.py` files once per
process instead of on every build.

**A likely twin's original is listed while the split compiles.** When the split's code is the original's (twins,
`nvtools.declare_twins`), one twin's listings render from the other's `-gi -hex` listing. The warm-up of a likely
twin (`verify_equiv._warm_original_side`, guessed by `nvtools.may_have_twin`) used to run only the original's
liveness pass during the split compile, and the split's `-gi -hex` listing ran cold after it. Now it runs the
original's `-gi -hex` pass beside the liveness pass, marked in flight (`nvtools.warm_original_listing`), and the
split's listing waits for it and renders from it (`_rendered_from_original`), so no listing follows the split
compile. A failed pass or a refused rendering leaves the split to run its own pass, as before, and
`twin_listing.render_listing` first checks that its rules reproduce the listing it renders from.

The rendering is not a proof from the bytes: its line-info rows and debug dumps follow printing rules learned from
`nvdisasm`'s output. So `nvdisasm`'s own `-gi -hex` pass of the rendered cubin runs and is compared with the
rendering (`nvtools_disasm._twin_rendering`): as the rendering is made where the serve may use more than two CPUs,
and once the first view is out where it may use two or fewer, so that it never slows that view. Only the first view,
which the page shows as pending, reads the rendering before that check (`provisional_twin_listings`), and nothing it
reads then is kept: neither the listing nor the rows parsed from it, which the parsed-listing cache leaves out and
hands to no other reader (`_watch_unchecked`). The final artifact waits for the check (`settle_twin_listings` in
`pipeline.build_artifact`), and so does every later reader. Each check is a fresh run of `nvdisasm`
(`bounded_pass(fresh=True)`): no producer answers it and nothing the door holds does, because the door files a
producer's stall-only listing under the same key as a run's. Every check a build starts carries the build's stop
(`toolbox.op_cancel`), a stopped op starts none, and the build's end stops and joins the checks it started
(`owned_twin_checks`), so none runs on after it, and a check that fails in any way, an unforeseen error included,
ends as a failed check. A pass that differs replaces the rendering, which reaches the page through the upgrade's
changed panes, and is reported in the build's notes and the serve's log; a pass that fails leaves the rendering
unread, and the reader runs its own. The door's store gets `nvdisasm`'s own listing, never the rendering, and its
whole-listing key is versioned `L2` (`rsi_core.nvdisasm.store.LISTING_KEY_VERSION`), because earlier releases
filed unchecked renderings under `L1`, so every listing an older release stored is made again once after the update.
The pass counts call a twin listing read before its check "rendered" and one read after it "checked". So a twin
build runs three `nvdisasm` passes again, one of them beside or after the view, and the final artifact parses the
split's listing again instead of taking the first view's parse
(`extra-tests/kernelscope/test_twin_rendering_checked.py`).
`studio/kernelscope/scripts/twin_render_sweep.py` compares the rendered text with `nvdisasm`'s own over real split
builds of the shipped sources. A build whose split is not a twin still lists the split cold after its compile.

**A superseded build answers at once.** When a newer edit's stamp stopped a split-first build's phase B before its
view, phase A used to compile and list the stale source as written, holding the kernel's worker and the CPUs for
another 0.3 to 0.6 s. It now answers `superseded` at once, and closing its entry kills what is left by process
group and retires its scans. A phase B that runs after its reply was already killed within 50 ms of the stamp,
because its compiles and listings poll the stamp. With a second edit sent 200 ms after the first (the 432-row
kernel below, 4 cores, 10 bursts a side, posted straight to `/api/recompile`), the first edit used to answer its
stale phase A after 881 ms (783 to 1,037) and the second after 1,439 ms (1,288 to 1,903); now the first answers
`superseded` after 335 ms (282 to 342) and the second after 790 ms (616 to 908).

The tables below were measured while the gate still held both dependency scans as well as the prewarm; what
starting the scans with the request again costs is measured after them.

Measured on a shared x86-64 Linux workstation (a one-minute load of 6 to 12 from other work) with a page probe
(`bench_edit_paint.py`, which times the keystroke to the painted SASS row) and its 432-row
`bench_edit_paint_mid.cu`, through a local serve pinned to 4 or 2 cores, 12 samples a side, all between 05:50 and
06:10 UTC. Each cell is a median, with the 25th to 75th percentile after it, in ms.

| serve | keystroke to paint | request to paint | phase A span | `parts_view:disasm` |
|---|---|---|---|---|
| 4 cores, before | 1,562 (1,505 to 1,741) | 1,051 (991 to 1,226) | 840 (752 to 984) | 290 |
| 4 cores, after | 1,367 (1,331 to 1,422) | 853 (816 to 910) | 632 (591 to 709) | 4 |
| 4 cores, after, `KSCOPE_BESIDE_AFTER_A=0` | 1,321 (1,250 to 1,401) | 809 (738 to 891) | 608 (555 to 685) | 4 |
| 2 cores, before | 1,734 (1,628 to 2,017) | 1,223 (1,117 to 1,481) | 978 (891 to 1,180) | 348 |
| 2 cores, after | 1,313 (1,234 to 1,552) | 804 (724 to 1,042) | 598 (576 to 822) | 3 |
| 2 cores, after, `KSCOPE_BESIDE_AFTER_A=0` | 1,449 (1,322 to 1,699) | 940 (813 to 1,181) | 742 (588 to 878) | 4 |

A 131-line `mid.cu` that includes `cuda_bf16.h` is a twin too. Its edits,
posted straight to `/api/recompile` on 4 cores at 06:23 UTC, 12 a side, answered phase A after 1,363 ms (1,108 to
1,989) before and 951 ms (870 to 1,256) after, with `parts_view:disasm` going from 304 to 10 ms.

A second, independent check repeated the server side between 06:33 and 06:45 UTC on the workstation (load 3.5 to 9), with a
fresh serve before the change and with it, each edit posted to `/api/recompile` and its
upgrade to `/api/recompile_upgrade` as the page does, 12 edits a side, the after side run both before and after the
base so drift shows. Each cell is a median, with the 25th to 75th percentile after it, in ms. Every edit on both
sides saved a verified version.

| serve, kernel | phase A answer, before | phase A answer, after | save (upgrade), before | save, after |
|---|---|---|---|---|
| 4 cores, 432-row kernel | 662 (646 to 682) | 550 (544 to 557), then 540 (528 to 547) | 92 (89 to 102) | 92, then 80 |
| 4 cores, `mid.cu` | 1,120 (1,106 to 1,130) | 832 (817 to 846), then 824 (816 to 845) | 194 (124 to 201) | 126, then 133 |
| 2 cores, 432-row kernel | 858 (793 to 967) | 786 (640 to 999) | 74 (67 to 132) | 116 (108 to 159) |
| 2 cores, `mid.cu` | 1,542 (1,375 to 1,781) | 1,158 (1,067 to 1,443) | 160 (145 to 213) | 176 (161 to 209) |

A burst (a second edit 200 ms after the first, 8 a side, 432-row kernel) answered the first edit in 811 ms with its
stale phase A before and in 293 ms as superseded after, and the second edit in 1,350 ms before and 636 ms after
(4 cores; 1,540 against 931 ms on 2 cores). On 2 cores the save lands about 40 ms later, because it now waits for
the scans that the gate held.

The 432-row kernel is a twin, so the split's listing left the path on every edit (`parts_view:disasm` went from about
300 ms to 4 ms), which is most of the 4-core gain. The gate adds nothing measurable with 4 free cores and about
140 ms of phase A with 2, as a replay predicted; Modal's container reserves 2 CPUs.

`twin_render_sweep.py` over the 104 `.cu` files under `studio/kernelscope/demos` and `examples` (CUDA 13.5.37 nvcc,
split as the serve splits) found 32 twin pairs on sm_89, 36 on sm_100a and 36 on sm_120a, and the rendered split
listing equalled `nvdisasm`'s own byte for byte in every one. 10, 15 and 13 pairs were not twins, and the rest did
not compile as plain sources (the 18 `inline_sass` demos need the inline SASS rewrite, others target another arch).
The sm_100a and sm_120a listings came from CUDA 13.4.92's `nvdisasm`, because the 13.5.37 copy on that box
answered "Cannot decode architecture" for them. `may_have_twin` missed no twin and guessed 20 non-twins as likely
twins; those now list the original's `-gi -hex` early too, which their view reads anyway. The independent check
ran the sweep again for sm_100a and sm_120a with the 13.5.37 `nvdisasm` itself, which decodes those cubins when
the script runs in the project's environment (`uv run --with libclang==18.1.1 --with pyelftools`), over
`studio/kernelscope/demos` and `studio/kernelscope/examples` (llmc included, with its host code): all 112 twin pairs
(56 per arch) rendered byte for byte, 48 pairs were not twins and 110 did not compile as plain sources.
`may_have_twin` guessed 12 non-twins as likely twins and missed 2 twins, which then list cold as before. A build that is not a
twin, about a quarter of these pairs, still lists its split cold after the split compile; the composed listing of
a faster listing would be the next step for those, and was not measured here.

**What the fixes cost.** Starting the dependency scans with the request again and checking each twin
rendering with `nvdisasm`'s own pass (both above) were measured on the workstation between 08:16 and 08:22 UTC (a one-minute
load of 4 to 6 from other work), with CUDA 13.5.37 and no NVRTC, through two local serves pinned with `taskset`
(a user unit's `AllowedCPUs` is ignored there, because the user manager has no cpuset controller): the tree before
the change and the tree with it. Each edit of `bench_edit_paint_mid.cu` changed one constant, was posted
to `/api/recompile` with `phased` and its upgrade to `/api/recompile_upgrade` at once, as the page does, 12 edits a
side after two warm-up builds, the sides run in the order after, before, after, before. Each cell is a median, with
the 25th to 75th percentile after it, in ms, from the client on the same box. Every edit saved a verified version.

| serve | first view, before | first view, after | save (upgrade), before | save, after |
|---|---|---|---|---|
| 4 cores | 550 (529 to 592), then 592 (586 to 607) | 562 (550 to 665), then 538 (512 to 549) | 73 (66 to 94), then 87 (75 to 101) | 218 (208 to 229), then 205 (198 to 210) |
| 2 cores | 613 (597 to 709), then 615 (598 to 670) | 652 (645 to 659), then 744 (661 to 877) | 89 (81 to 105), then 87 (79 to 102) | 311 (272 to 329), then 343 (296 to 384) |

On 4 cores the first view costs nothing measurable, and the save waits about 130 ms longer, for the check's pass of
the split, which starts as the split's listing is rendered. On 2 cores the first view costs 40 to 130 ms, the scans'
CPU beside phase A that the gate had saved, and the save about 230 ms, because there the check starts only once the
view is out. Before the check started at the rendering on 4 cores, it cost the save about 195 ms there too.
`twin_render_sweep.py` ran again with the check over `studio/kernelscope/demos` and `studio/kernelscope/examples`
with CUDA 13.5.37: 53 twin pairs on sm_89 and 56 each on sm_100a and sm_120a rendered byte for byte, none differed
or was refused, 67 pairs were not twins and 173 sources did not compile as plain sources.

## 13. A later patch that changes an instruction

A later inline SASS patch usually changes one instruction's operands, which leaves the cubin's length alone. Such
bytes are an **instruction variant** of the cubin before them. Their `-gi -hex` listing can be rendered from the
earlier cubin's listing and one word-mode call on the warm `nvdisasm` fork server (`sassedit/ctrl_delta.py`,
`render_variant`): the frame is unchanged, only `.text` words differ, no changed word is named by a relocation or
by `.nv.info`, none is PC-relative or has stall 0, and word mode reads every old and new word as legal. Each changed
row then takes the text word mode printed for it, placed where `nvdisasm`'s formatter put the old word's text, and
both new hex halves. A row that could move the hex column refuses the rendering, and so does a row whose old text
word mode prints differently from the listing.

**The oracle gate's verdict is always `nvdisasm`'s own pass over the whole cubin.** The first version of this
change let the gate accept a variant by its words and checked the rendering in a background pass, joined before the
reply. That was unsound: the history's `"passed"`, the verification store,
KernelBox's verdict store and the version were all written before that pass ended, a refusal or an outage of the pass
then left contradictory or permanent records, an evicted check read as passed, a stall-only variant could inherit an
unchecked rendering, and the table of checks crossed owners and `nvdisasm` binaries. KernelBox records its verdict
right after the gate thread joins (`sassedit/apply.py`, `_record_output`), so no later join can keep the time
the rendering saved. The gate (`nvtools.lists_clean`) therefore runs the pass and answers by it. A pass that refuses
the bytes, or reaches no verdict, answers False, so the gate's own `-g -hex` pass judges them in line: a rejection
quotes `nvdisasm`, and an outage or an allocation failure is `GateNotRun`, which records nothing for an inline apply
and INTERRUPTED for a deferred one. Nothing of a rendering is kept, shown, saved or run.

What the gate guarantees, exactly. Inside KernelScope's apply (`edit_cli.gate_listing`), bytes are accepted only by a
listing of the whole cubin: the door's `-gi -hex` pass, else the gate's own `-g -hex` run. After the first pass
refused or could not run, the own pass is a fresh `nvdisasm` run (`cache=False`), with no word-mode acceptance, no
rendering and no listing the door already holds, which may be one a producer made for a stall-only variant. So a
whole pass that failed is never overridden in the same gate call (`edit_cli._own_pass`, `by_words`; the release
before this change let `ctrl_delta.accepts` accept an instruction variant by its words there). That fresh run files
no listing: no later step of the patch reads a `-g -hex` listing (the snapshot reads `-gi -hex` and liveness), so a
later reader of one runs it once, and it happens only when the first pass failed. Two older rules still hold. The door
answers the `-gi -hex` and liveness passes of bytes that differ from accepted bytes only in scheduling bits with its
stall-only rendering, which no whole pass checks (`nvtools_disasm._ctrl_maker`). And KernelBox's own
gate, with no caller's listing, accepts an instruction variant by its word readings. The `verify: "deferred"` and
`"parallel"` modes still save or dispatch before their gate ends.

`KSCOPE_VARIANT_LISTING=1` renders each variant beside the gate's pass and counts how the two compared under
`counters.nvdisasm["-gi -hex"]` (`render-agreed`, `render-differed`, `render-refused`), with a line on stderr when
they differ, and warms the word decoder for the next variant. It is off by default, and it also gates
`lists_clean`'s own keep of the listed bytes for KernelBox's stall-only renderings (a gate handed bytes keeps them
itself, as on main). A serve started by `local.py` drops `KSCOPE_` variables, so set it in the serve's own
environment.

What kept the speed is the snapshot's liveness pass. It now starts beside the gate on every box with two `nvdisasm`
slots (`serve/edit._warm_with_room`; it waited for four, a rule from when it warmed more than one pass), so the gate's
pass and the liveness pass run at once instead of one after the other. A Modal container and a person's serve under a
small memory cap have two slots.

Measured on the workstation (x86-64, CUDA 13.5.37, a serve started by `local.py --cpu` pinned to 4 cores under a 6 GiB cap,
which gives it 2 `nvdisasm` slots, one-minute load 3 to 5). The kernel is `bench_edit_paint_mid.cu` with a
three-instruction `__sass__` block in its signature loop whose `IADD3` immediate changes every sample. Each sample
is a build, then `inline_sass` with `verify: "inline"`, as the page sends them. Each cell is the median server time
(`elapsed_ms`) of 12 later patches after two warm-up patches, with the range. The first three columns ran one after
another from 08:04 to 08:15 UTC; the last two ran back to back from 08:13 to 08:15 UTC (load 4.7 to 4.9):

| arch | unsound rendering (before the fix) | gate waits, liveness after the apply | gate waits, liveness beside the gate (the fix) | unsound, again | the fix, again |
|---|---|---|---|---|---|
| sm_120a | 786 ms (727 to 892) | 1,051 ms (986 to 1,097) | 803 ms (754 to 847) with the comparison on | 778 ms (692 to 957) | 782 ms (749 to 931) |
| sm_100a | 628 ms (596 to 666) | 869 ms (805 to 1,048) | | 652 ms (595 to 789) | 687 ms (650 to 750) |

Every patch on every side was verified (`schedule_verdict` state `verified`), and every later patch of the unsound
side rendered.

The split of a sm_120a patch says why. The scheduler's fill (about 200 ms) runs before the gate, and the gate's pass
takes about 230 ms. The unsound version's gate joined in 9 ms, but its snapshot then waited for the background
check (262 ms), so only the verdict, the persist and the history (about 65 ms) ran beside the check. Waiting in the
gate costs those 65 ms, and starting the liveness pass beside the gate wins back the liveness pass the unsound
version had already overlapped.

Two smaller fixes came with it. A serve's kernel worker imports `rsi_core` through the `sass-isa/tools/rsi_core`
symlink, and `rsi_core.nvdisasm` looked for its fork server beside that link, where there is none, so every
word-mode call in a worker ran `nvdisasm` cold. It now uses the package's real path. And a gate handed a path
rather than bytes (one with no memfd) kept no bytes for their variants, so `lists_clean` keeps the bytes it listed
itself, now only with `KSCOPE_VARIANT_LISTING=1`.

The measurements below were taken on the first, unsound version, so their "after" columns are not what the
code does now; the table above is.

Measured on the workstation (x86-64, sm_120a, the page probe's 432-row mid kernel with a seven-row `__sass__` block,
the serve pinned to 4 cores, a one-minute load of 8 to 19 from other work). Each row is the median of 12 later
patches after two warm-up patches, sent as the page sends them (a build that is a memo hit, then `inline_sass`
with `verify: "inline"`), each with new bytes, with the range from min to max. The two rounds ran back to back
within three minutes, before and after in turn, so the first round's higher load hit both sides.

| round | patch request before | after | oracle gate join before, after | liveness pass in the snapshot |
|---|---|---|---|---|
| 1 (load 15 to 19) | 2,131 ms (1,455 to 3,482) | 741 ms (711 to 1,532) | 450, 8 | 346, 164 |
| 2 (load 8 to 11) | 1,267 ms (1,251 to 1,370) | 669 ms (656 to 786) | 224, 6 | 225, 155 |

A longer run sent the same 152 edits to both sides (load 9 to 10): 1,373 ms before (1,263 to 2,036) and 755 ms
after (708 to 1,081), medians of 150. Every one of the 152 patches gave the same cubin sha256, the same
`schedule_verdict` and the same `sched` report on both sides, and 151 of the 151 later patches rendered.

On sm_100a, the same kernel and setup (load 7 to 9): 1,147 ms before (1,112 to 1,246) and 608 ms after (593 to
893), medians of 11, all 11 rendered. On sm_89 this kernel's block was not found in the compiled program on
either side, so sm_89 has the sweep's evidence only.

Waiting for the check before the reply cost nothing measurable, because the check now starts when the gate
renders. On the workstation again (serve pinned to 4 cores, a seven-row `__sass__` block of three instructions inside the
mid kernel's signature loop, `IADD3`'s immediate changed per sample, a build then `inline_sass` with
`verify: "inline"`, medians of 12 after two warm-up patches, the same edits on both sides, 06:41 to 06:47 UTC,
load 5 to 10):

| sm_120a | base (before the change) | check in the background after the reply | check joined before the reply |
|---|---|---|---|
| round 1 | 1,261 ms (1,151 to 1,476) | 629 ms (181 to 1,057) | |
| round 2 | 1,320 ms (1,217 to 1,882) | 659 ms (601 to 803) | |
| round 3 | 1,211 ms (1,151 to 1,501) | | 648 ms (605 to 723) |
| round 4 | 1,227 ms (1,140 to 1,420) | | 614 ms (591 to 714) |

On sm_100a, medians of 11: 936 ms (900 to 1,054) before and 507 ms (492 to 661) with the check joined. Every patch
gave the same `schedule_verdict` line on both sides, and 35 of 35 later patches with the check joined rendered.

With each serve pinned to 2 cores instead (sm_120a, medians of 10, 06:53 to 06:54 UTC, load 4 to 6), a later patch
took 1,266 ms (1,154 to 1,602) and 1,156 ms (1,140 to 1,197) before, and 618 ms (585 to 641) and 613 ms (589 to
639) with the check joined, every one rendered. The serve's 8 GiB memory cap gives it 2 `nvdisasm` slots, as on
Modal, but gVisor and the 2-CPU Modal container were not measured.

A serve's cubins hold its work folder's path, so a byte comparison needs both serves at one path: run that way, one
after the other, 74 edits (42 on sm_120a, 32 on sm_100a, 06:48 to 06:52 UTC) gave the same cubin sha256 and the
same `schedule_verdict` before and after the change, and 70 of the 70 later patches rendered. This block does not assemble
on sm_89 (its `IADD3` takes no predicate operands), so sm_89 has the sweep's evidence only.

An earlier run split the saving (load 8 to 12): finding the fork server alone took a patch from 1,739 to 1,024 ms
(the `.nv.info` table gate's word reads from 187 to 9 ms, the bind's from 205 to 14), and the rendering then
took it to 763 ms. Starting the liveness pass once the gate has rendered (`nvtools_disasm._warm_liveness`, since
removed; `serve/edit._warm_with_room` now starts it beside the gate) took the rest. What is left of a 660 ms patch is the fill (about
210 ms), the liveness pass the snapshot still waits for (155 ms), the snapshot's analysis (about 55 ms), and
about 100 ms of persist and history.

A py-spy profile from outside the serve (py-spy started the serve, so it could sample the kernel worker under
`ptrace_scope` 1; `--subprocesses --idle`, 200 Hz, 13 warm patches of the same kernel) names these next cuts,
per patch, none of them made yet:

- `reuse_cache.schema_ports` parses the arch's decode schema with `json.load` on every patch (about 32 ms),
  although it keeps the parsed ports per session, so the session it runs under is not the one that kept them.
- The fill's floor asks (`floor_memo.answer` through `floor_queries.raw` and `dep`, about 84 ms of thread
  time). An unmerged experiment keeps a repair walk's floor answers for
  the next walk in the share scope, measured on a 1,645-row kernel; it is not ported.
- The liveness pass the snapshot waits for (155 ms), which nothing renders for a changed instruction.

Byte identity: `studio/kerneltools/scripts/perf_patch/variant_sweep.py` makes chained random edits of the
shipped demos and examples (53 to 58 cubins per arch built with CUDA 13.5.37), half of them also moving a
neighbour's stall as the fill does, and compares each rendering with `nvdisasm`'s own listing and verdict.
`extra-tests/kerneltools/test_variant_listing.py` checks the placement, forces the check to disagree both ways,
and compares renderings with `nvdisasm` on sm_89, sm_100a and sm_120a.

Over two seeds per arch, 2,767 edits rendered 1,530 times (sm_89 531 of 943, sm_100a 504 of 920, sm_120a 495
of 904), and every rendering matched `nvdisasm` byte for byte; no rendered bytes were refused by the whole pass.
An earlier width rule let one sm_89 rendering through whose predicated row moved the hex column, which
`ctrl_delta._width` now counts (a predicate counts twice).

How often a real edit renders: an edit that inserts or removes an instruction changes the length and runs the
whole pass as before, and so does an edit of a branch, a named word or a word with stall 0. Of the sweep's random
edits, per arch and seed of about 450, these fell back: PC-relative 38 to 58, stall 0 41 to 49, named 14 to 23,
the width rule 42 to 58, and bytes the whole pass refused 37 to 47. The value edits of the timing runs above
rendered 23 of 24 times. Edits from the shipped courses' and users' histories were not replayed.

## 14. From the last keystroke to the build, and from the reply to the paint

A CUDA edit spent two waits in the page that the serve's own spans never showed: the idle delay before the
automatic build (about 0.5 s), and one more round trip after the build's reply, for the SASS pane's columns,
before the listing drew (about 236 ms on Modal, measured by the page). Two changes cut them, measured with
`studio/kernelscope/scripts/bench_edit_paint.py` on `bench_edit_paint_mid.cu` (a 432-line source, 277 SASS rows on
sm_120a), each sample putting a fresh constant into one multiply and timing it to the moment that immediate is
painted in `#sass`. The serves ran on the workstation, each pinned to 4 cores under an 8 GB cap, the base serve at the
commit before the change and the new one beside it, benched back to back in five minutes at a one-minute load of
3 to 6.

| sample | base | new |
|---|---|---|
| CUDA edit, keystroke to painted rows (12 samples a side) | 1,301 ms (1,231 to 2,021) | 924 ms (890 to 950) |
| ... the build request sent after the edit | 510 ms | 208 ms |
| ... the build's reply to the painted rows | 91 ms | 49 ms |
| the same edit with the idle delay set back to 0.5 s (12 samples) | 1,301 ms | 1,226 ms (1,176 to 1,262) |
| an edit 300 ms after another one (10 samples a side) | 1,207 ms (1,180 to 1,265) | 932 ms (874 to 980) |

Each cell is a median with the range in brackets. An earlier pair of runs at a load of about 10 agreed: 1,364
against 931 ms for the edit and 1,241 against 998 ms for the burst. On Modal the columns save the whole round
trip, about 200 ms, and the idle delay the same 300 ms. Neither was measured there, because this change was not
deployed.

**The idle delay is 0.2 s.** `edit.idleSeconds` defaults to its minimum, 0.2 s (`webui/settings_schema.js`), and a
person who stored their own delay keeps it. A delay set back to exactly 0.5 s is the exception: the settings store
dropped a value equal to the old default when it was set, so that person now gets 0.2 s too. A build that fires
after 0.2 s often fires mid-word, which brings two rules.

- An error in the text an automatic build built, the compiler's or a `__sass__` block's (a failure with
  diagnostics, from the build or from the inline patch after it, `liveinline.js`), shows only once the editor has
  been idle for 0.5 s (`livebuild.js` `holdsAutoFailure`, `AUTO_QUIET_MS`), and never for text the person has typed
  past while auto will build the new text. An edit undone during that wait starts the 0.5 s again. The panes keep
  the last good build, as any failed build leaves them.
- A newer edit cancels a stale automatic build as before (`liveedit.js` `cancelStaleAuto`): always where the
  cancel keeps the worker, which is a phased build with no early run outside a project, and otherwise only for a
  build that last took 2.5 s or more (`STALE_MIN_MS`). Cancelling those short builds too was tried and taken back,
  because the cancel then kills the worker: a project build loses its write-back's answer, so the next build
  posts against the old file and the project refuses it as a conflict, and an early run on the GPU takes the one
  cancel the page sends while the upgrade saves its version.
- So the 0.2 s default holds only where a newer edit can cancel the build it fires. After an automatic build of the
  same document that started a GPU operation (an early run, the default on Modal with the run step armed, or phase
  A's own run or profile), ran in a project, or fell back to an unphased retry, the default delay is 0.5 s again
  (`liveedit.js` `autoDelayMs`, `S.DOC.autoKeepsWorker`). Without that, each pause of 0.2 s in
  a typing burst started a build that no edit cancelled (when its last full build took under 2.5 s), which saved
  the half-typed text as a version and ran it on the GPU. This follows from the code and was not measured, because
  no GPU serve was at hand: a CPU serve never arms an early run, and a page made to believe it has a GPU waits for
  one. A delay the person set is kept either way. The first automatic build of a document goes at 0.2 s, because
  nothing is known yet about its cancel.

In the page check below, on a serve without a GPU, seven edits 300 ms apart saved exactly one version, the last
one's, and a source that failed to compile between two keystrokes showed no error and kept the listing on screen.
Left broken, its error showed 516 to 557 ms after the edit, and a half-typed instruction in a `__sass__` block
behaves the same. Before the `__sass__` rule its error showed 437 ms after the edit, inside the 0.5 s of quiet.

**The build's reply carries the SASS pane's columns.** The pane draws a listing once, with its columns
([LOADING.md](../../studio/kernelscope/docs/LOADING.md)), so after a build's reply the page asked `sass_pane`,
`sass_pipe` for the bank column's head, and `profile_source` for the ncu column, and drew the rows when they
answered. A phased `/api/recompile` now sends `columns`: the function the pane will draw, whether its bytes
column wants `sass_pane`, the extras of its bank request (`head`, `mem_cycles`, `bank_stall_hides`, from
`sassbank.js` `askNext`), and whether its ncu column wants `profile_source`. `serve/dispatch.py` takes the key off
the body before the op runs, so neither the op nor its MCP tool sees it, and after a 200 reply
`serve/reply_columns.py` answers those reads in the serve process, where the page's own reads of a posted listing
run. It reads the rows of the reply's view as the pane reads them (`listing_src.of_rows`, which cuts the tail
`sass_tail.py` hides) and posts them as the pane posts them (`listing_src.pane_body`, `post_body`). The ncu
column's request names the rows by the digest `ncusource.js` `identityOf` writes, which the serve writes the same
way.

The page keeps each answer under the key of the request it would send itself (`app_sass.js` `takeSassSeed`,
`SassPane.seed`, `SassBank.seed`, `NcuSource.seed`), and only for that view's function drawn under
`storedListing`'s rule (the split rows as they arrived, with the tail hidden), and only while the columns would ask
what the build's request said (`sassColumnsAsk` then and now: a setting turned or the arch switched in between
takes nothing). An answer of the wrong shape, one under another pipe law, and any answer for a CUDA-only arch are
not kept, and the column asks as before. The `profile_source` answer is used only when the ncu column is on and the
page's own digest of the rows equals the one the serve answered for. Only a phased build from the page carries the
key: MCP's `propose_version` and an unphased build leave it on the body, where the op refuses it.
The bank column's whole answer still goes out after the head, as before, and the paint never waits for it.
`phase_a_stages.columns_ms` says what the answers added to the reply: 15 to 18 ms for this kernel on the workstation, against
a round trip of about 45 ms there and about 200 ms on Modal. `KSCOPE_REPLY_COLUMNS=0` turns it off. A build with
`__sass__` blocks gets no columns (`inline_sass_blocks` above 0): the page draws the inline patch's rows for it
and asks their columns itself, so answers for phase A's marker rows would only delay the reply.

The patch reply and a visitor's guest build do not carry columns yet. A patch's rows come from
`latency_recompute`, another round trip after the patch reply, so that reply would have to carry those rows too.
A guest build's column reads pass the door's visitor read budget, which answers in the build reply would bypass.

**The reads after a build.** On the local serve each edit still sends about 28 requests after its reply. Three go out
twice, and none of them is on the paint path. `plan` is read for phase A's view and again for the verified view,
because `launchpane.js` `setSubject` reads it whenever the artifact on screen changes. `patches` is read in two
bursts about 20 ms apart, and `panes_base.js` `fetchPatches` shares one read only within a burst, by design never
as a cache. `ktime_marks` goes out from `sassmarks.js` with the listing's digest and from `launchpane.js`
`refreshMarks` without it, so those are two different reads. The second `sass_pipe` the public site sends is the
bank column's whole answer after its head; for a signed-in person's build the head now comes in the reply, so one is left.

**Checking it.** `studio/kernelscope/scripts/check_edit_loop_page.py --base <serve> --shots <dir>` drives the page
in headless Chromium against a running serve: the idle default, no column read before the paint, each seeded
answer equal to the answer the page's own request gets when sent again, the mid-word failure and the typing burst
above, the same for a `__sass__` block, and the default delay after a build that keeps its worker. With `--arch sm_89 --arch sm_100a --arch sm_120a` it also builds each single-file demo and example for each
arch, by rewriting the build request's arch, and compares every seeded answer with a fresh one.
`extra-tests/kernelscope/test_reply_columns.py` holds the serve's side to the pane's requests, the ncu digest to
`identityOf` (run in node), and the switch.

The sweep over the 73 single-file demos and examples, each built twice so that the second build's reply carries
its function's columns, compared 128 listings: 39 on sm_89, 45 on sm_100a and 44 on sm_120a. Every answer the
reply brought, `sass_pane`, the bank `sass_pipe` and `profile_source`, equalled the page's own request for the same
rows. Of the other 91 builds, 14 failed for their arch (sm_100a-only code built for sm_89, mostly), 3 carried no
columns for the function on screen, and 74 were kernels with `__sass__` or `__clk__` blocks, which draw the patch's
rows rather than the reply's marker rows: their columns are asked for those rows, and the page reads none of the
reply's, so the sweep counts them apart. The sweep forces each
build's arch by rewriting its request, so its columns no longer match what the page asked for and the page keeps
none of them; the page check above is where the kept answers are read.

NVRTC's preview of the split (`lineinfo_split/nvrtc_preview.py`) marks its own view and draws
its own badge in the SASS pane's header (`body.artifact-preview`). Its columns need nothing more: a seed binds to
the view object it came with, so a preview's columns serve its rows, and an nvcc view that replaces them is a new
view whose columns the page asks for.

## 15. NVRTC's preview of a CUDA edit

**The preview is off by default.** A serve shows it only when it runs with `KSCOPE_NVRTC_PREVIEW=on` (or `1`,
`yes`, `true`; `nvrtc_path.PREVIEW_ENV`), and `local.py` passes that setting through (`scripts/dedicated.py`).
Off, a build makes no `Preview`: it starts no NVRTC compile, lists no NVRTC cubin and takes no nvdisasm slot for
one, because `preview_refusal` reads the switch before anything else. It was on by default until 17 December
2026, when an end-to-end run of the merged tree on the workstation showed that it no longer paid. That run used headless
Chromium, 68 edits on 2 and 4 cores, including the toolkit-headers kernel `mid.cu`; its 2-core rows are
12 edits a side. In them:

- the preview never reached the screen, because the build-path speed-up (section 12) now sends `nvcc`'s
  own first view out before NVRTC's;
- the preview's own listing held one of the box's two nvdisasm slots, so on 2 cores `nvcc`'s listing waited a
  median 346 ms for a slot with the preview on, against 3 ms with it off (`timings.rollup["nvdisasm:slot_wait"]`
  in the build's replies);
- the first rows came at a median 1,552 ms with the preview on against 1,370 ms with it off, though the ranges
  overlap.

A Modal container has 2 CPUs, so on by default it most likely costs time there. Turning it on can still pay on a
machine with more nvdisasm slots than it has busy cores, so the preview's listing waits for nobody, or for a kernel
whose `nvcc` front end is much slower than these, so NVRTC's rows land well before `nvcc`'s first view. It still
works when on: the page checks below saw it shown, confirmed and replaced on small test kernels.

The rest of this section, and its two tables, predate the build-path speed-up and describe the preview as it was
measured then, against the build path of that time.

On a kernel whose source includes toolkit headers (`cuda_bf16.h`, `cooperative_groups.h`, `cuda/std/...`), most
of an `nvcc` compile is the header parse, and the split-first build (phase A replies with phase B's parts view)
waits for the split's `nvcc` compile and then for that view. The preview (`nvrtc_preview.py`, and "the preview"
in `nvrtc_path.py`) compiles the build's first split tree with the warm NVRTC beside `nvcc`'s compiles and shows
its rows first. These are the numbers from the workstation, pinned to 4 cores at a load of 5 to 10, with the 130-line
`mid.cu` (its `<stdint.h>` swapped for a typedef and `INFINITY` for `__int_as_float(0x7f800000)`, so
only toolkit headers remain), measured with the page probe's `bench_edit_paint.py` (the keystroke is at 0 ms and the
page's 0.5 s idle delay is included). Each side has 10 samples, taken in alternating runs of 5 against two serves of
the same code, one with `KSCOPE_NVRTC_PREVIEW=off`. Cells are medians with the interquartile range.

| | preview off | preview on |
|---|---|---|
| first rows on screen | 2,024 ms (1,881 to 2,160) | 1,409 ms (1,296 to 1,520) |
| nvcc's rows confirmed on screen | 2,024 ms (1,881 to 2,160) | 1,894 ms (1,775 to 1,961) |
| loop end (the verified version saved) | 2,022 ms (1,967 to 2,226) | 2,124 ms (1,957 to 2,151) |
| phase A in the serve | 1,138 ms (1,086 to 1,301) | 753 ms (673 to 883) |

An independent re-measurement on the workstation at 06:41 to 06:53 UTC (load 4.5 to 9.8, the same two-serve alternation, 10
samples a side) timed the rows in the page's own data rather than in the visible pane, because `mid.cu`'s changed
row can sit off screen. It confirms the first rows but not an earlier confirmation by `nvcc`:

| | 4 cores, preview off | 4 cores, preview on | 2 cores, preview off | 2 cores, preview on |
|---|---|---|---|---|
| first rows on screen | 1,839 ms (1,707 to 1,998) | 1,390 ms (1,279 to 1,492) | 1,887 ms (1,772 to 1,950) | 1,505 ms (1,470 to 1,593) |
| nvcc's rows confirmed | 1,820 ms (1,682 to 1,926) | 1,842 ms (1,752 to 1,986) | 1,876 ms (1,763 to 1,939) | 1,966 ms (1,947 to 2,048) |
| loop end | 2,037 ms (1,843 to 2,132) | 2,005 ms (1,911 to 2,135) | 2,065 ms (1,904 to 2,134) | 2,120 ms (2,097 to 2,188) |
| phase A in the serve | 1,109 ms (1,036 to 1,185) | 664 ms (616 to 740) | 1,205 ms (1,106 to 1,237) | 886 ms (846 to 968) |

So the preview brings the first rows about 450 ms sooner on 4 cores and 380 ms sooner on 2, while `nvcc`'s
confirmed rows come at the same time on 4 cores and about 90 ms later on 2, and the loop end 0 to 55 ms later. The
2-core runs pinned running serves with `taskset`, so their pools were still sized for 4 cores. The page probe's 432-row
kernel, which takes no preview, gave 1,302 ms (1,271 to 1,343) for its first rows with the preview's code and
1,269 ms (1,227 to 1,348) with the switch off, which is noise.

The NVRTC compile itself took 81 to 111 ms against 250 to 300 ms for `nvcc`. Most of the saving comes from the
lighter view rather than the compile: the preview's view is the rows alone, so it skips the liveness pass and the
latency model, which cost 250 to 400 ms each on this box. The page probe's 432-row kernel includes `<cstdint>`, which
is not a toolkit header, so it takes no preview: 1,450 ms against 1,421 ms for its first rows, which is noise.

How it stays as trustworthy as before:

- **What it compiles.** It compiles the split, not the original, because only the split's line table places each
  row on its sub-expression. NVRTC is given the split's bytes under the proof link's spelling of the main file, so
  its line table names the file that `nvcc`'s does. The toolkit's include directories are `<top>/include` and its
  `cccl`, written without `..`: on a kernel without Landlock (Modal's gVisor) the NVRTC child jails itself in a
  chroot that copies that folder and refuses a path with `..` in it. Only the toolkit-header frames, which the check
  leaves out, name these directories.
- **Which kernels.** A source may include toolkit headers by `<...>` alone, each one found under those directories
  and not beside the source, and the source may have no host code (`nvrtc_path.preview_plan`). The kernel's compiler
  must be the default, auto, on the pinned release, and auto must not already build the source with NVRTC (a source
  that includes nothing). A `__sass__` kernel's split uses `__typeof__`, so it is refused. There is no preview in
  slice mode, in the quick, off and manual verify modes, or on a guest's build.
- **What the page shows.** The view is marked `preview` and `partial`, and it leaves out the original's listing,
  the PTX, the liveness flow and the latency. The build banner says "preview" instead of "compiled", and the SASS
  and split panes carry a chip. The view is published only after the original's `nvcc` compile has landed, because
  a phase-A run reads that cubin and the pending marker hashes it.
- **The check.** When `nvcc`'s whole view of the same tree is ready, `Preview.check` compares the two: the bytes of
  every `.text.<function>` section, the files, the parts, and each function's register map, attribution and rows.
  NVRTC's line table names no frame inside a toolkit header (`cuda_bf16.hpp`, `sm_30_intrinsics.hpp`,
  `device_atomic_functions.hpp`), while `nvcc`'s names them as inline frames. On the mid kernel, 207 of 1,180 rows
  differed only in that way, and every row's own line and part were the same. So rows are compared by their own
  line and part and by the project frames of their inline chain. A chain that holds only the row itself counts as
  no chain. `nvcc`'s view carries the answer as `preview_check`. When it says `same`, the page joins `nvcc`'s rows
  in place, with the same text and lines plus the header frames (`webui/app.js` `adoptWhole`). Otherwise the page
  loads `nvcc`'s view whole, and the kernel's `.nvrtc_preview_off` records why, so the kernel shows no preview again
  until the toolkit release changes. An NVRTC compile error is remembered the same way, but only once `nvcc`'s view
  of the same split tree shows that `nvcc` compiled it: a typo that neither compiler takes is the person's, and the
  next edit still gets a preview. A preview that lands after `nvcc`'s view is not shown.
- **What never comes from NVRTC.** The saved version, the cubin a run reads, both sides of the proof and the build
  memo's key all come from `nvcc` exactly as before. No version records the preview.
- **What the page may show as final.** Each view the serve publishes carries its own `view_id`, and the upgrade's
  `panes_unchanged` names the view it compared with the verified artifact (`panes_unchanged_view`), which is always
  `nvcc`'s whole view and never a preview. The page joins that verdict in place (`webui/app.js` `adoptVerdict`)
  only while the panes show exactly that view, and otherwise loads the verified artifact whole. A build that
  published a preview sends no `panes_unchanged` at all, and its panes whole, because a page that predates the view
  id (a tab left open across a deploy; a fresh load gets the new scripts, whose `?v=` follows the serve's code)
  adopted the verdict over whatever parts view it held. Only the compared view fills panes the reply left out
  (`withHeldPanes`), and an artifact the page reads itself, rather than one the reply carries, joins in place only
  when it names the reply's `cubin_sha256`, since another tab's build may have replaced the file. Before this, a page
  whose build watch and poll both failed kept the preview on screen, the poll's end (`partialEnded`) cleared its
  `partial`, and the upgrade's verdict, which was about `nvcc`'s view, took the preview's rows as verified (reproduced in the page on the
  workstation).
- **The mark.** Rows of a preview always wear its chip: "nvcc checking" while the build runs, "not checked by
  nvcc" once the build ended without `nvcc`'s view, and "from the last build" while the editor is dirty (the
  chip's content is `!important`, because the dirty, building and broken rules hid it while a person typed). The
  proof's "verified" badge waits until `nvcc`'s view has replaced the preview. While `nvcc`'s unverified view loads,
  the SASS pane may hold the preview's rows for up to a second as its columns are asked, marked "replacing"
  (`app_sass.js` `holdSass`); under a verified artifact they are hidden at once instead, and so is any held listing
  whose instructions or encodings differ from the verified rows, also when the verdict joins in place during the
  hold, a slice's verdict too (`heldBesideVerdict`). An artifact whose inline SASS is not applied yet is the
  exception: the pre-patch veil keeps the previous build's patched listing on screen, dimmed and marked, until the
  patch lands or fails, so an edit of a `__sass__` block never blanks the pane. A confirmed preview takes
  `nvcc`'s rows whole and rebuilds the library header list from `nvcc`'s view, whose line table names the toolkit
  headers NVRTC's does not.
- **NVRTC's cubin.** `split.preview.<id>.cubin` is removed when the preview is checked, dropped or replaced by a
  later split trial, and in any case when the build ends (`Preview.close`, from `pipeline.build_artifact`). The
  cloud's persistence classifier never saves one (`studio/cloud/persist.py` `PREVIEW_CUBIN`).
- **The jail.** The warm NVRTC child now reads its request before it jails itself. A request that says
  `trusted_includes`, which only the preview sends, may read the directories of its own `-I` options, and nothing
  else. Every other request still reads no file at all.

A run in a real page forced the disagreement, with a probe kept outside the repository: a kernel that compiles another constant under `#ifdef
__CUDACC_RTC__` showed the preview at 1,418 ms. `nvcc`'s view replaced it at 1,897 ms, with "NVRTC's code bytes
differ from nvcc's", and the next two edits showed no preview. `extra-tests/kernelscope/test_nvrtc_preview.py`
covers eligibility, confirmation, replacement on other code bytes, another source line or project frame, a later
split trial, a late preview, a failed NVRTC compile, the switches, the cubin's removal and the view ids, without
CUDA. `extra-tests/kernelscope/webui_js/nvrtc_preview_page.js` runs the page's adoption, mark and hold functions in
node, and `studio/kernelscope/scripts/check_nvrtc_preview_page.py` drives a real page against a serve: an edit
`nvcc` agrees with, a kernel it disagrees with, and the failed watch and poll, checking the mark on every
frame.

A sweep compared NVRTC with plain `nvcc` on the shipped sources: every `.cu` under `studio/kernelscope/demos`,
`studio/kernelscope/lessons` and `examples`, on sm_89, sm_100a and sm_120a, with `-lineinfo -O3 --use_fast_math`.
It compiled each source as written rather than its split tree. Of the 312 (file, arch) pairs, 123 include a file
that is not a toolkit header, so they take no preview. Another 112 do not compile with plain `nvcc`, because they
need the serve's rewrite of `__sass__` and `__mark__`. That leaves 77 pairs that both compilers built. The code
bytes were the same in all 77, and so was each instruction's innermost line in the source itself in 74 of them.
The three that differed are `case_studies/03_the_grid/01_tails/tails.cu` on all three arches, and the check would
replace that kernel's preview once and then turn it off. NVRTC failed on none.
The cubin a build saves still comes from `nvcc`: a build of the same text on the two serves above saved cubins
with the same `.text` sections. Only the debug sections differed, and they name each serve's own work directory
and proof link.

Not built yet: the pre-forked NVRTC child (about 42 ms on Modal and 10 ms on Linux), and
a cached header prefix for the split compile of sources NVRTC cannot take. Nor has the preview been
measured on Modal, where 2 CPUs share the preview's listing with `nvcc`'s compiles. Measure that before trusting
the gain there.

## 16. The trip to a Modal studio

Every request from the page to a studio on Modal costs a fixed toll before the serve sees it, and an edit pays it
once for each request that must wait for the one before it: twice for a CUDA edit (the build, then the SASS pane's
columns) and three times for a SASS edit (the marked build, the patch, the columns). The serve's own time for a
cheap request is under a millisecond, so the toll is all transport. These numbers come from a laptop and
from the workstation, both in Europe, against a test deployment and a throwaway app of the same endpoint type
(December 2026; medians of 12 to 15 requests on one kept-alive connection unless a row says otherwise).
`studio/cloud/trip_probe.py <studio address>` measures a deployment's toll again in a few seconds and needs no
sign-in. Its first GET wakes a stopped studio (7 s on the test deployment), so the probe reports that one apart from the median.

**Where the toll goes.** A request to `*.us-east.modal.run` enters Modal in Virginia, because the web functions
set no `routing_region` (`app.py` `ROUTING_REGION`). Modal turns it into a function call (each reply carries a
`modal-function-call-id` header), and Modal's runtime inside the container hands it to the front door through an
ASGI-to-HTTP relay (`web_server_proxy` in Modal's `_runtime/asgi.py`). The door then proxies it to the serve.

| part of one request | ms | how it was measured |
|---|---|---|
| network round trip, Europe to the us-east ingress | 86 to 90 | TCP connect from a laptop and from the workstation |
| network round trip, Europe to the eu-west ingress | 17 to 26 | the same |
| Modal's ingress, function call and relay | 30 to 60 | a GET of a tiny server behind `@modal.web_server`, minus the round trip |
| the door and its proxy to the serve | about 0 | the test deployment: the door's own `/_kg/login?signed-in` 204, a proxied `api/gpu_queue` 200 (handler 0.8) |
| the container placed away from the ingress | 30 to 70 for a small reply, more for a large one | the test deployment, deployed with no region, below |

The test deployment was deployed with `--region ''`, so Modal may place its container anywhere while requests still enter in
us-east. Within 25 minutes it restarted twice, and the same door GET cost 198 to 204 ms with the container in
eu-west (Azure; laptop and workstation, n = 12 each), 130 ms in us-east (Azure; laptop, n = 12) and 157 to 172 ms in
us-west (Azure; workstation and laptop, n = 15 each); at 06:16 UTC it woke in us-central (GCP) and cost 139 to 150 ms
(laptop and workstation, n = 15 each). The 147 to 299 ms per request that earlier probes reported came from
that placement and from shared load; a studio deployed with the default `--region us-east` pays about 120 to
147 ms from Europe. The owner console's
status now shows a Placement row with the container's region and cloud, and a note when it is not where requests
enter (`_app_control.placement`).

**What does not matter.** HTTP/1.1 and HTTP/2 cost the same (204 and 200 ms on the test deployment). The ingress closes a
connection after 300 s of quiet: Chromium's HTTP/2 connection and Python's HTTP/1.1 one were both kept after 290 s,
the HTTP/1.1 one was closed after 300 s, and after 330 s Chromium opened a new one, which cost that request 171 ms
of TCP and TLS from the workstation and 13 ms of DNS. The page's kernel-open say (`webui/app_load.js` `sayKernelOpen`) goes
every 5 minutes for 2 hours after the last use, and at once at the first use after that, so the say, not an edit,
nearly always pays for a new connection, and nothing needs to change for it. Modal advertises HTTP/3, but Chromium stayed on its HTTP/2 connection with QUIC
allowed, and with QUIC forced its first request failed (`ERR_QUIC_PROTOCOL_ERROR`, from the workstation), so a page falls back
to HTTP/2 and HTTP/3 plays no part here. A 90 KB reply arrives in the same round trip as a 20-byte one, even
after a quiet spell (124 ms against 120 ms), and a 44 KB gzipped file from the test deployment took 214 ms like any other
request, so the size of a build reply (about 85 KB gzipped) costs only its transfer time. The door already turns
Nagle off, and it relays an `application/x-ndjson` reply piece by piece (`_frontdoor_proxy.py` `_proxy_stream`).

**Other endpoint types and regions,** measured with the same tiny server in each (from the laptop; the workstation agreed within
a few ms). The network round trip was 86 to 90 ms to us-east and 21 to 26 ms to eu-west.

| endpoint | small GET | 90 KB reply after 1.5 s quiet | WebSocket echo |
|---|---|---|---|
| `@modal.web_server`, us-east (today's type) | 120 to 147 | 124 | 126 |
| `@modal.asgi_app`, us-east | 117 | | |
| `@modal.asgi_app`, container in eu-west, requests entering in us-east | 195 | | |
| `@modal.web_server`, routed and placed in eu-west | 58 to 64 | 66 | 48 |
| `@app.server` (`*.modal.direct`), us-east | 92 to 94 | 277 | 93 |
| `@app.server`, routed and placed in eu-west | 42 to 54 | 94 | 54 |
| `modal.forward` tunnel to a plain HTTP/1.1 server, container in us-east | 87 | 95 | |
| `modal.forward` tunnel, container in eu-west | 22 | 24 | |

Modal's ingress itself is quick: its own 404 for an unknown function came back in 97 ms, 7 ms over the round trip.
The 30 ms or so that `web_server` and `asgi_app` add is the function call into the container, and `asgi_app`
saves nothing over `web_server`, whose relay is an ASGI app. A Modal Server's proxy adds only about 4 ms, but a
reply larger than one TCP window after a quiet spell pays two more round trips (277 ms against 99 ms at once),
which looks like TCP slow start after idle on its path, so it would lose on the build reply what it gains on small
requests; it also answers 503 "no upstreams available" during a cold start instead of holding the request. A
WebSocket through `web_server` saves at most 20 ms per message over a request. A tunnel costs nothing beyond the
round trip, even for a large reply after a quiet spell, and Modal's relays put its entry near the container: from
the laptop, 22 ms to a container in eu-west.

**An edit's two requests, end to end.** The same plain HTTP/1.1 server, reached through `@modal.web_server` (as the
studio is) and through a tunnel to the same port, timed a CUDA edit's transport: a POST of 4 KB answered with
85 KB, then a GET answered with 20 KB, one after the other, after 1.5 s of quiet. The four arms took turns within
the same 90 seconds, 12 edits each (medians, quartiles in brackets):

| transport | from the laptop | from the workstation |
|---|---|---|
| `web_server`, container in us-east (a default studio today) | 249 (245 to 255) | 236 (227 to 243) |
| tunnel, container in us-east | 177 (175 to 179) | 169 (168 to 169) |
| `web_server`, container in eu-west, requests entering in us-east (the test deployment's first placement) | 505 (497 to 512) | 495 (481 to 501) |
| tunnel, container in eu-west | 51 (50 to 52) | 32 (31 to 33) |

An independent check repeated this with a fresh throwaway app 13 minutes later (06:19 to 06:24 UTC, 12 edits per
arm, arms interleaved, medians with quartiles) and added the arm that option 3 below relies on:

| transport | small GET, laptop | edit, laptop | small GET, workstation | edit, workstation |
|---|---|---|---|---|
| `web_server`, container in us-east | 127 (123 to 131) | 278 (272 to 284) | 120 (119 to 124) | 261 (256 to 281) |
| `web_server`, container in eu-west, requests entering in us-east | 193 (192 to 195) | 552 (549 to 557) | 195 (191 to 206) | 552 (547 to 624) |
| `web_server`, routed and placed in eu-west | 62 (61 to 64) | 155 (152 to 157) | 61 (60 to 63) | 151 (146 to 165) |
| tunnel, container in us-east | 89 (88 to 90) | 183 (181 to 185) | 80 (80 to 81) | 162 (162 to 163) |
| tunnel, container in eu-west | 26 (25 to 28) | 59 (57 to 60) | 21 (21 to 22) | 43 (43 to 43) |

So a container away from the ingress costs about 70 ms more on a small request but about 270 ms more on an edit's
two requests, because the 85 KB build reply crosses the ocean between the ingress and the container in several
round trips. That makes an unpinned studio worse for the edit loop than the small-GET rows above suggest.

**What would remove the toll,** in order of what it saves per edit:

1. A tunnel to the door, with the container near its owner: 22 ms per request from Europe, against 130 to 200 ms
   today. An emulated CUDA edit's transport fell from 249 ms to 51 ms, and from 505 ms with the container in
   eu-west behind today's ingress; a SASS edit has one request more. The container would open
   `modal.forward(PORT)` once it starts (after a memory snapshot's restore, since a snapshot cannot hold a live
   tunnel). The door at the stable address would send a signed-in person on to the tunnel's
   host with a one-time code, which the same door, listening on the same port, trades for a session cookie on that
   host, so the page keeps its relative URLs. The door already makes and spends such codes for the owner's sign-in
   links (`deploy.py open`, `_spend_code` in `_frontdoor_auth.py`), and its origin check compares a request's
   Origin with its own Host (`_foreign_origin`), so a page served from the tunnel's host passes it as it is. When
   the container goes away the page's requests fail, and it goes back to the stable address. Agents keep the
   stable address. Open questions: the tunnel's host changes at every container start; traffic through a tunnel
   carries no client address, so the door's per-network rules (sign-up challenges, visitors' builds) would see one
   network, and visitors and guests should stay on the stable address; Modal documents no price or limits for
   tunnels; and KernelBox's GPU calls and the Volume's commits from a container in Europe have not been measured.
2. One streamed reply per edit. Modal's ingress passes a streamed reply through as it comes: lines written 300 ms
   apart reached the laptop each about 115 ms after it was written (n = 6), and the door relays NDJSON already. If the
   build's reply carried the phase A view, then the SASS pane's columns, then the upgrade's verdict as lines of one
   reply, as `webui/kboxlink.js` already reads the own-GPU stream, a CUDA edit would pay the toll once instead of
   twice, and the upgrade would need no request of its own. A SASS edit's patch could ride the same way behind its
   marked build. Each request removed saves the whole toll, 120 to 147 ms on a us-east studio from Europe, so this
   also helps behind a tunnel, by less.
3. Without a tunnel, a studio routed and placed near its owner: from Europe, 58 to 64 ms per request in eu-west
   instead of 120 to 147 in us-east, and 151 to 155 ms for an emulated CUDA edit instead of 261 to 278. Modal sets
   a function's routing region only at its first deploy, so this needs a new app with a new address
   (`*.eu-west.modal.run`), and a pinned region costs 1.15 to 1.75 times on the Starter plan.
4. Never an unpinned studio for anyone who measures or works in it: 30 to 70 ms more per small request, depending
   on where Modal placed it, and about 270 ms more per CUDA edit with the container in eu-west.

The throwaway apps behind these numbers ran in a Modal environment of their own, which was deleted
afterwards. To measure again, deploy a tiny HTTP/1.1 server behind each endpoint type and point
`trip_probe.py --path` at it.
