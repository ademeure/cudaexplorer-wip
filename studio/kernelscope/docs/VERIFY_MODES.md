# What each verify mode builds

A build (`propose_version`, `/api/recompile`) takes `verify`: `"full"` (the default), `"quick"`,
`"manual"` or `"off"` (`serve/op_schema_keys.py:VERIFY_MODES`, the one list every check reads). The
mode does not only decide when a proof runs. It also decides which cubin the tools
time, trace and run, so pick it with that in mind.

## The line-split build

To map each SASS instruction to one sub-expression of the source, CUDA Explorer rewrites the source
before it compiles it. `splitter.py` puts each sub-expression of a compute line on a line of its own,
through named temporaries, and the tools load the resulting `split.cubin`. nvcc is free to compile
that rewrite differently from the source as written, and it sometimes does: other register
allocation, other instruction order, and on large kernels thousands of different SASS lines.

## The modes

| mode | what the timed cubin is | what proves it |
|---|---|---|
| `"full"` | the line-split build when it compiles to exactly the machine code of the source as written, else the source as written (each target that changed the code is unsplit, down to the verbatim tree) | `verify.py:split_tree_verified` compiles `orig.cubin` beside the split tree and compares them before the build lands, so `verified` is true and the cubin is nvcc's compile of the posted source |
| `"manual"` | the same as `"full"` | the same proof, parked until it is collected; a phased build collects it before any run. Behind the personal front that collect compiles only once the front has let it through as a build of the kernel (`recompile_phased.proof_refusal`) |
| `"quick"` | the source as written, compiled as `"off"` compiles it; one compile of the all-split tree beside it only places the rows | nothing to prove: its SASS is nvcc's compile of the posted file, and the split compile is never run, timed or shown (`verify._split_tree_verified` with `quick`, then `pipeline_rows.quick_rows`) |
| `"off"` | the source as written, compiled once where it stands with the original's flags, with nvcc's own statement-level line map, except that, where the compile takes the two steps of [INLINE_PTX_LINEINFO.md](INLINE_PTX_LINEINFO.md) (not NVRTC under a math switch such as the default `--use_fast_math`), each inline PTX instruction has the line its template line is written on; no split is built | nothing to prove: it is nvcc's compile of the posted file, so its includes and `__FILE__` resolve as yours do (`verify._split_tree_verified` with `verbatim`, from `serve/recompile.py:_build`) |

So a build serves nvcc's compile of what you posted, except that a `"full"` build scoped with
`split.verify_kernels` leaves the other kernels of its file as the unproven split. `"off"` gives up
the map of each sub-expression to build in about the time of one compile, and `"quick"` keeps as much
of that map as one split compile gives (next sections). The two that prove nothing, `"off"` and
`"quick"`, are `serve/op_schema_keys.py:NO_PROOF_MODES`, which the serve's route reads.

The build record's `verify_mode` (`serve/look_measure.py:build_mode`) names the proof the cubin
stands on, not the mode that was asked for, so a new `"off"` build is recorded `"full"`, because its
cubin is nvcc's compile, while its reply still says `verify_mode: "off"`. Its artifact and its
record also say `verbatim: true`: it was built with verify `"off"`, as the source as written, with no
split map. `get_version` shows `version.build.verbatim`, and `artifact.verbatim` with
`include: ["artifact"]`. A SASS patch's artifact keeps its build's `verbatim`, but the patch's own
record has no build block, so read the record of the build it stands on. An
`"off"` build from before the field existed has neither key, and its artifact's
`equivalence.note` begins `verify "off"`. Its next build gets a new version, because the field
changes the artifact's bytes. The server reads both forms through `versions.is_verbatim`, and the
page through its twin `Waveform.isVerbatim` (webui/waveform.js), for the proof badge, the Split
Source note, the trace mode rule, the setting's follow, the variant banner and the "statement lines"
chips. Those chips read the version catalog, which keeps only each version's build record, and an old
build's record says nothing of its mode, so they do not mark one.

A `"full"` or `"manual"` proof whose split tree is the source's own bytes in every file, because
nothing of the source's own splits (a kernel that is all library code, say), takes the first compile
as the split build: no second compile and no identity proof run. Its artifact says
`same_tree: true`, its note says that no identity proof ran, and the fast gate's verdict window
(`serve/phased.py`) gains no verdict from it.

A `"manual"` build's phase A compiles the source as written into `phase_a.orig.cubin`, and a side
build beside it shows the split view, badged "unverified", without a proof. The side build parses
and emits its split tree without waiting, but compiles nothing, its PTX included, until phase A has
recorded its compile of the original or has ended. A cancel of the side build, or a newer edit of
the kernel with `KSCOPE_SUPERSEDE` on, ends that wait and stops it. Then it copies
`phase_a.orig.cubin` as its `orig.cubin` when that cubin passes the checks the proof's adoption
makes, and otherwise compiles its own original, for example when phase A's compile failed or an
input has changed since. Its split compiles through the build's proof link with the proof's own
arguments (`verify.LinkedSplit`) only when phase A recorded its compile and the proof could take
that compile: the side build took phase A's original, nvcc reads no options file and no nvcc
environment flags, the tree is the first one it tries, and that tree is not the source's own bytes.
Otherwise, or when that compile fails, it compiles through the plain path. It chooses its first tree
as the proof chooses its first trial, so when the proof would first try the memory tree, which keeps
whole both the statements remembered whole from the last build and the new or changed statements of
a rewrite class, a side build that read the same memory compiles that tree first too.

The collect (Verify, or a run that needs the proof) takes the side build's split compile instead of
compiling that tree again when all of these hold: the side build kept a linked compile that
succeeded, the proof adopted phase A's original, no options file and no nvcc environment flags are in
play, the proof's first trial is that tree with those arguments, and the split's cubin and PTX are
still the bytes the side build wrote. It then compares that split with the original as any proof
does. Otherwise the proof compiles the split itself, unless that tree is the source's own
bytes and no memory chose it (above). A collect that comes while the side build is inside its linked
split compile lets that compile end, since its proof may take it. That compile runs only where the
proof could take it, as above, though an input that changes after the side build read it still makes
the proof compile its own. No clock of the collect's own bounds that wait. Only the collect request's deadline does,
and it stops the worker the collect runs in. A person's cancel of the collect stops the side build,
and so its compile, and ends the wait, and with `KSCOPE_SUPERSEDE` on a newer edit of the kernel ends
it too. The collect then answers cancelled once the builds below have stopped. When the side build
does not stop within a person's cancel's grace, that cancel stops the worker instead, as it does for
any build, and an agent's cancel always stops the worker. A side build anywhere else is cancelled at
once. Once the wait has ended, the collect cancels every running build of the kernel and waits for
each for up to the build cancel wait (`KSCOPE_BUILD_CANCEL_WAIT_S`, 120 s), and when one has not
stopped by then, it answers `build_busy` and asks for a retry, also after a newer edit ended the
wait. The collect publishes no view of its own, since its answer is the verified artifact.

Older CUDA Explorer releases built `"off"` as the unproven split, without compiling `orig.cubin`. On a
large megakernel such a build differed from a local nvcc compile in thousands of SASS lines, which is
why `"off"` now serves nvcc's compile of the source as written.

## What a verbatim build runs, and what it skips

A verbatim build (`"off"`) still parses the source with libclang and emits it with every statement
whole, because each statement's one tracking part is what links a SASS row to its statement and what
the CUDA trace joins its values to. Everything that serves only the split is skipped
(`verify._split_tree_verified` returns before it):

- the split compile, the identity proof and its witness compiles, the split search and the background
  refine;
- the split memory (`verify._compiler_identity`, `_salvage_keys`, `_load_salvage_cache`,
  `_sibling_salvage_cache`, `_save_salvage_cache`), the statement signatures (`_statement_sigs`) and
  the transform bank (`splitter.seed_xf_cache`, `harvest_xf_reuse`);
- a second listing of the cubin. `split.cubin` is a byte copy of `orig.cubin`, so
  `pipeline.build_artifact` lists `split.cubin` once and takes both sides' rows from it. Over 1 MiB
  (`nvtools._DERIVE_MAX_CUBIN_BYTES`) nothing derives one listing from another, so this saves a whole
  `nvdisasm -gi` run on a megakernel.

Nothing that serves only finer lines runs after the reply either. `serve/split_refine.py:start_refine`
starts no refine for a verbatim build, a phased request's one compile has ended before its reply (next
section), and the build's `__ref` twin is verbatim too.

## What a quick build runs, and what it skips

Quick Split Mode (`"quick"`) does a single iteration of the sub-expression split and
uses as much of it as the SASS allows, with nvcc's own lines for the rest and no extra CPU passes. It
takes the verbatim route above with one difference in `verify._split_tree_verified`: the tree it
emits is the all-split tree (every statement split, none kept whole), and that tree is compiled once
under `shadow/`, beside the compile of the source as written, into a fresh `.attr.*.cubin` in the
build's folder. No caller can pass that name as phase A's cubin, and an earlier build's goes first.
`orig.cubin` is the build's cubin and `split.cubin` its byte copy, so every run, timing, trace, ktime and profile reads
nvcc's compile. The `attr` cubin is read only for its line table. A split that does not compile, or
whose listing nvdisasm cannot make within its bounds, leaves no `attr_cubin`, so every row of the
build is plain, and the note quotes the split's first error or nvdisasm's. Nothing retries. The split's own thread also lists the `attr` cubin and reads its line table's paths
with the check a full build's `_checked_split` makes (`_line_table_misreads`): a claimed file whose
code came from the original rather than its split copy, as through an absolute `#include`, is named
in `attr_misread` and in a note, and none of its rows is placed, because its lines there are not split
numbering.

`pipeline.build_artifact` lists `split.cubin` once for both sides, as for `"off"`, and lists
the `attr` cubin beside it. Then `pipeline_rows.quick_rows` builds each function's rows from the
original's listing:

- A function whose instructions and encodings are the same in both listings, row for row, takes
  every split row's file, line and inline chain, exactly as a proven split's rows are attributed.
- In a function whose code changed, `difflib` aligns the two listings by instruction text (opcode and
  operands; `pipeline_rows.aligned_rows`). Equal listings pair row for row, and difflib keeps its
  default, which leaves a text repeated over 1 % of a long listing out of its search, so an unrolled loop
  does not make the cost grow with the square of its repeats. An aligned row keeps its split row's place
  only when every frame of its inline chain maps
  back (`build_line_src`) to the original row's own frame, the call sites of a row inlined from a
  library header included, so the split can refine nvcc's line but never contradict it.
- Every other row is plain: nvcc's file, line and inline chain, moved into split numbering (the first
  split line of that original line), so it links to its statement and to no sub-expression. Its JSON
  row says `plain: true` and has no `part`, and it binds no sub-expression's registers in the
  register map.

The PTX is the original compile's, as for `"off"`, with its lines moved into split numbering the same
way. The artifact says `quick: true`, `split_search` is `{"state": "quick", "whole": 0, "targets": n}`,
and each function has `quick: {rows, split, plain, identical}`. `verified` and
`equivalence.identical` are true when the source compiled, as for `"off"`: they say the cubin is
nvcc's compile of the posted source, never that a split was proven. One note counts the split and
plain rows of the whole build. The skipped work is the verbatim list above, except that a quick build
does seed and bank the transform bank, which makes its emit cheaper and costs nothing.

So a quick build's cubin numbers its lines as the source is written, while its artifact's files,
parts and rows number the split. `pipeline_rows.cubin_lines_are_nvccs` says so for a quick artifact
and for every version derived from it, which keeps its `quick`, and each reader that joins a cubin's
own line table to an artifact asks it first. A derived version (a SASS text edit, an inline-SASS
apply, a CompileIQ or resched snapshot, all through `serve/edit.py:_snapshot_cubin_variant`) moves
each row of its cubin onto its statement line in split numbering, aligns its rows with its edit
base's by instruction text as `quick_rows` does, gives each aligned row its base row's place back,
so an inserted, deleted or moved row moves no other row's place, and marks every other row plain,
with the function's counts made again. The edit base is the version the bytes were edited from: the
inline-SASS apply a text edit of a kernel with `__sass__` blocks edits, the version a reschedule
stacks on, and the build for every other edit, a CompileIQ winner and an apply included. Each version
keeps its own cubin's nvcc rows as its `orig_insns`, as the build does, so plain mode shows its own
cubin and each hop is judged against the table of the cubin it was edited from. A text edit or a
reschedule keeps its edit base's line table by address (the text editor does, so a row it inserts or
deletes moves every later row onto its neighbour's line), so where a function's table is the edit
base's at every address, each aligned row keeps its base place. A cubin with a table of its own (a
CompileIQ version is a fresh ptxas compile, and an inline-SASS apply's line map keeps each instruction
on its own line) keeps an aligned row's place only where its table puts the row where the edit base's
table puts the same instruction, on every inline frame, so the split may refine nvcc's line but never
contradict it. A version saved before its `orig_insns` were its own lists its build's instead, which
do not list its rows, so a version edited from it keeps every aligned row's place.
ktime's in-block runs and marks (`serve/ktime_blocks.py:line_join_at`), its producer
lines (`provenance.line_resolver`, in plain lineinfo) and the inline-SASS line translation
(`serve/inline_sass_ops.py:split_line_translation_of`) read each line of the cubin as the user's own.

On two tutorial kernels, measured on a Linux build host with the serve's own op (a warm
process's second build, an edit that compiles to the same code, its `__ref` twin included; user plus
system CPU of the process and its compilers from `os.times()`, one sample each), quick used about a
quarter less CPU than full and about 40 % more than off:

| kernel | off | quick | full |
|---|---|---|---|
| softmax_rows, sm_89 (the split compiles to the same code) | 4.86 s | 6.64 s | 9.04 s |
| mma_tile, sm_90a (the split changes the code; 140 of 216 rows placed) | 4.20 s | 6.21 s | 8.36 s |

`pipeline.quick_split(src_path, cubin, ptx=None, **kw)` is the same build on top of a phase A that
already compiled the source (`build_artifact_unsplit` with `out_cubin`): it serves that cubin where it
stands, its build folder's own `orig.cubin` included, and its PTX, and runs only the parse, the split compile, its listing and the alignment. It keeps nothing
outside its workdir under `rsi_core.serve_mode.request_scope(True)`, and within phase A's
`serve_mode.batch_memo()` the listing and dataflow of the same cubin come from the batch's memos. With
`original_ready`, it starts beside a phase A that is still compiling: the parse and the split's compile
run at once, and the cubin is read once `original_ready()` returns, as a visitor's compile-only build
does ([VISITOR_PREVIEW.md](VISITOR_PREVIEW.md) "Quick split"). In a guest build's worker its parse and emit run in a
child forked for the build, which answers the emitted tree as plain JSON (`verify._tree_in_child`).

### A page's verbatim build paints before it saves

The page sends `phased: true` with every build, so with Split mode off or quick its builds are phased
`"off"` or `"quick"` builds, and everything in this section holds for both. Such a build replies as soon as its verbatim artifact is assembled,
before anything is saved, with the reply the page already takes for a default phased build:
`stage: "phase_a"`, `phase: "parts"`, the view inline (`fast_view`, or `fast_slice`) and in
`data/<name>.fast.json`, its `upgrade_token`, and the pending marker that makes server-state ops answer
409 `upgrade_pending` until the collect. The page's collect (`/api/recompile_upgrade`, or
`project_build_upgrade`) then saves that artifact and answers with the version, as a default build's
collect does, and a save that fails answers there (`version_not_saved`, say). So the setting saves wall
time as well as CPU: the save, 0.26 to 3.5 s on a busy server, no longer comes before the first paint.

It is the default phased build's machinery with a phase B that has nothing to prove
(`serve/recompile_phased.py`, `_PhasedStart._start_phase_b`): phase B is the verbatim compile, and
`pipeline.PhasedBuild.phase_b` hands its finished artifact over as the view, as split-first hands over
its parts view. The view's `verify_state` is the mode (`"off"` or `"quick"`), it is `verbatim: true`
or `quick: true`, and the collect tells no proof verdict on `build_watch`. The compile also gives the phase-A cubin that a pending run runs and an
armed early run starts on, as a default build's first compile of the original does. A verbatim build's
stage counters say `verbatim: true` (and a quick build's `quick: true` beside it), so the build
profile's table names its `verify` span "compile the source as written (no split, no proof)" (a quick
build's "compile the source and its split once, compare the SASS (no proof)"), its collect's `phase_b` span "collect the finished build
(nothing to prove)", and its collect's other stages and critical path in words of saving, never of a
proof (`webui/stagebar.js` `VERBATIM_WORDS`, `VERBATIM_BUCKET`).

A default page build that a busy box sheds (`recompile._shed_if_busy`) becomes an `"off"` build before it
starts, so it takes this route too. Its reply and its view carry `shed`, the box's reason, from the start,
as its saved artifact does, so the proof badge says why from the first paint.

The page says what such a build does (`webui/livebuild.js`, `webui/app_load.js`): while the collect saves,
the status line ticks "saving" under a "compiled" badge whose tip says the version is being saved, and the
proof badge is the build's own ("as written"), never "verifying…" or the last
build's ✓. A collect that answers `version_not_saved` is shown as that error. It is not retried, because
the retry would name the token the collect spent and be refused as `fallback_unverified`.

- A stop before the reply answers `stage: "cancelled"` with nothing published.
- A newer edit admitted while it compiles stops it, and the build answers `stage: "cancelled"`,
  `reason: "superseded"`, with nothing published. Nothing compiles the stale source again.
- A compile error answers at once, from that one compile, as `stage: "compile"`.
- A newer build after the reply takes over from the parked one, whose collect then answers
  `upgrade_lost`.
- A person's cancel during the collect, or a newer page build's preempt of a kernel's collect, finds a
  build past its commit point (its phase B has ended), so the save finishes and answers and the worker is
  kept. That holds for a project target's collect too, and from the collect's start to its end: while it
  waits for the build lock, while it saves, and through its tails, a project target's stamp included
  (`op_worker._collect_named`, `phased.jobs_of`, [CONCURRENCY.md](CONCURRENCY.md) "Same-kernel preemption"). An
  agent's cancel kills the worker, as it does for any build.
- An armed early run of such a build ran the phase-A cubin, which is the compile its collect saves, so the
  collect keeps it. A save that fails voids it and names it in the reply's `voided_actions`, because the
  kernel keeps its previous build (`recompile_persist._voided_actions`).
- A proven memo hit replays the saved version, with no view and no collect, as for any mode.

A synchronous `"off"` request (an agent's, MCP `propose_version`, anything without `phased`) still
answers once, with the saved version.

Its artifact's `split_search` is `{"state": "verbatim", "whole": n, "targets": n}`: all n statements
are whole and nothing is left to search. A verbatim build from before this said `"exact"` with
`whole: 0`. Its readers (`serve/look_measure.py:split_differs`, `serve/split_refine.py:replay_blocked`
and `start_refine`, the build brief in `serve/recompile_persist.py`, and the page's `splitrefine.js`)
act only on `"refining"` and `"searching"`, so none of them refines a verbatim build or blocks its
memo replay.

## Builds made from a stored build keep its mode

A build the serve makes from a stored one asks for that build's mode, never the serve's default, so
the mode someone built in is never silently swapped. A build that must match the stored one (a twin,
a state put back) asks for the mode it was built in, `serve/look_measure.py:verify_of`: `"off"` for a
verbatim build, `"quick"` for a quick one, else `"full"`. The build record of a quick build says
`quick: true` (`serve/buildmemo.py:build_block`), so `stored_verify` and `kept_verify` answer
`"quick"` from the record alone. A new build of a kernel's or project target's stored text that names
no mode asks for the mode its current build was asked for, `look_measure.kept_verify`, which reads
the build record (`stored_verify`). That is the same, except that a build a busy box shed
(`serve/recompile.py:_shed_if_busy`) asks again for the mode it was asked for, which its record keeps
as `shed_from` (`"full"` for a record from before it did),
and a kernel with no build that says takes the serve's default.

| build | where | the mode it asks for |
|---|---|---|
| the `__ref` twin, when something asks for this source's reference (`ref: "stated"`, `ref_set {_stated: true}` or `{version: "stated"}`, `inline_sass_ref`) | `serve/inline_sass_ref.py:_build_twin` | the one its kernel was built in |
| a checkout, an undo or redo, or a reset to a state, that rebuilds or puts back a state | `serve/checkout_ops.py:_frozen_body`; a project target's in `serve/reset_ops.py:_reset_project` | the one the state was built in |
| a reset that builds a tutorial's shipped original again | `serve/reset_ops.py`, `kept_verify` | the one the kernel's current build was asked for |
| `rebuild` with no `verify` | `serve/rebuild_ops.py:_source_body` | the one each item's current build was asked for |
| a project target's build with no `verify`: a stale target that `project_build {id}` builds, one by hand, a program's or `project_run`'s automatic one, and `rebuild`'s | `serve/project2.py:_build_target_once` | the one the target's current build was asked for |
| a plan edit's build, a climb try's build, `propose_version` with no source | `serve/sweep_plan_edit.py`, `serve/climb_ops.py:_version`, `serve/mcp_versions.py:_tool_propose_version` | the one the kernel's current build was asked for |
| `propose_version` with `edits` and no `verify` | `serve/mcp_versions.py:_tool_propose_version` | the one the version the edits apply to was asked for (`base_version`, else the current one) |
| `kernel_new` with `copy_from` and no `verify` | `serve/catalog_ops.py` | the one the copied kernel's current build was asked for |

`kernel_new` and `rebuild` take `verify` (any of `VERIFY_MODES`), as `propose_version` and
`project_build` do. A `rebuild` that names one builds every item in it, and a `__ref` twin item whose
kernel was built in the other mode rebuilds its kernel. A twin follows its kernel's split, so for it a
proof scoped to some kernels is the split, and the twin is built and pinned without a new kernel build
(`serve/rebuild_ops.py:_has_mode`). A `project_build` without `target` that names
`verify` rebuilds only the targets whose last build has the other mode, or whose record does not say
(`serve/project2.py:_other_mode`, read from the build record by `look_measure.stored_verify`), besides
the stale ones it always builds. A target already built in the asked mode stays as it is. A proof
scoped to some kernels (`verify_kernels`, `stored_verify` `"scoped"`) counts as the other mode for a
`"full"` request, because it left the other kernels unproven.

A Work from here or an undo between two states of a project target with the same source and different
modes builds the state's mode again (`serve/reset_ops.py:_reset_project`). Two states with the same
source and the same mode differ only in nvcc flags, defines or GPU, which a project build does not
bring back, so that refusal (`same_source`) names the mode both share.

Which builds are verbatim has one rule, `versions.is_verbatim`: the artifact's `verbatim`,
or, on an artifact from before that field, an equivalence note that begins `verify "off"`. The readers
of a build record (`built_verbatim`, `stored_verify`, `kept_verify`) follow it without the artifact
where the record says: `serve/buildmemo.py:build_block` writes `verbatim` either way and, for a
verbatim build, `shed` (and `shed_from` beside a true one), so every build of a stored version
reads no artifact for its mode (a megakernel's is hundreds of MB). A record that does not say (`verbatim: true` alone, or
nothing, from older code) leaves it to the
build's artifact, read once per version in a process (`look_measure._artifact_mode`), and a build
from before verbatim builds began (`look_measure.VERBATIM_BEGAN`) is never one.

The index row says `verbatim` either way too (`serve/recompile_persist.py:_index_entry`), and the
picker shows no proof tick for a verbatim build (`webui/app_nav.js`). A row written before that
field, by a build since verbatim builds began, that shows the tick and split nothing reads
`verbatim` from its build's record when the catalog lists it (`catalog_heads.picker_rows`), so an
upgrade alone fixes it. A catalog render reads no artifact, so a build whose record does not say
keeps its row until it is built again.

The page names the person's Split mode on every build it starts (`webui/liveedit.js:splitModeBody`),
a build of a target or kernel already built (a project build, a rebuild, a copy) included, so a page
build never keeps a mode that an agent or an earlier setting left. The Project pane's Run and CUDA
trace of a target that is not built name the same mode (`project_run` and `project_trace` take
`verify`), because their request builds the target first (`serve/project2.py:admit_project_target`),
which otherwise takes the serve's default.

A server `compare` of a verbatim side and a split side says so: its reply's `mixed_modes` is
`{a, b, note}`, each side's mode and what it means, and the stored comparison keeps the note
(`comparison_get`'s notes). Their parts match by statement at best, because the split side has one
part per sub-expression.

## How the replies say it

A `"full"` build whose split search ends with no split proven to match (in machine code, or in the
line table) serves the source unsplit too, and its reply and brief say so in `split_differs`
(`serve/look_measure.py:split_differs`). It mentions a background refine only when the build
planned one, and says "may", because the refine can still refuse to start.

A version built `"off"` by an older release is still the unproven split. These replies over its cubin say so in a
`split_unproven` key, `{why}` on a build and `{sides, why}` on a measurement, whose `why` is
`serve/look_measure.py:SPLIT_UNPROVEN`. `ktime`, `profile`, `sweep` and the traces do not say it
yet.

- the build reply (`serve/recompile_persist.py`) and its brief;
- a run, and a run compare (`sides` names `run`, or `original` and `patched`), in the reply, its
  `timing` block, its brief and its run record, and in a failed run's reply;
- a `bench_pair` (`sides` names `a` or `b`), in the reply, its `timing`, its brief and its run row,
  and in a `pair_item_failed` reply;
- `ref_compare`'s reply (`sides` names `ref` or `cur`), timed or not, failed or not, and its summary
  line;
- a `project_build` row and an `inline_sass_ref` twin's reply.

A `"full"` build scoped with `split.verify_kernels` (project_build: `verify_kernels`) proves only
those kernels, so the TU's other kernels are the unproven split. The CUDA Explorer page scopes every
build of a TU with two or more functions to the function on screen, unless its "verify all"
setting is on. Such a build's record says `verify_mode: "scoped"`, never `"full"`, but no reply
warns on it yet, because a reply does not yet read which function it ran, and the scoped one is
proven.

## The page's setting

The CUDA Explorer page's "Split mode" (Settings › Edit loop › Build, `edit.splitMode`, default
`"full"`) is each person's own, kept in their browser, and every build the page starts sends it as
`verify`, so it works the same on a person's serve, a shared serve and a public one, and one person's
choice never changes another's. A quick or off build goes without a function scope, an early run or
phase A's keys. The serve's own `server.verifyMode` stays the mode of builds that name none, an
agent's. Switching the setting rebuilds the kernel on screen, and the proof badge ("quick split" or
"as written"), the Split Source pane, the SASS rows and History say which mode a view was built in.
SETTINGS.md "Split mode" lists each route and what it sends. It replaced the bool
`edit.splitLines` ("Split lines into sub-expressions"), whose stored off is read as `"off"`.

A side is read from the build version the working artifact was aliased to before the dispatch, or
the version it named (`serve/look_measure.py:split_unproven`). A derived version, such as an inline
SASS apply or a text edit, is read through its lineage to the build it stands on, so a SASS patch
over an `"off"` build says it too. The build record's `verify_mode` says the mode (`serve/look_measure.py:build_mode`),
and a build record saved before it said one is read from its stored artifact. A version with no
build record anywhere up its lineage (a frozen carry-over) says nothing. A phase-A run dispatches phase
A's unsplit compile, which is nvcc's, so it says nothing. A side whose build cannot be read says
nothing, so the key's absence is not a proof.
