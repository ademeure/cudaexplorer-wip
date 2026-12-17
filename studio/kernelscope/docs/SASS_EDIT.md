# Editing SASS in CUDA Explorer

CUDA Explorer edits SASS through four tools that share one patch history:

* the whole-function text editor (`POST /api/sass_textedit`), which every Apply runs through the
  scheduler of record and the nvdisasm oracle;
* its live per-row check (`POST /api/sass_lint`), which writes nothing;
* the order and register optimizer (`POST /api/kbox_reschedule`);
* inline SASS, the `__sass__` blocks in the source ([INLINE_SASS.md](INLINE_SASS.md)).

Every Apply lands as one node of a branch-preserving patch history. History nodes of older kinds
(`sasspatch` single-instruction patches and `length_edit` NOP edits) stay readable, but nothing makes new
ones.

## The editor in the SASS pane

The SASS pane's **edit** toggle swaps the listing for a Monaco editor (`webui/sasseditor.js`). With
`diff` on, which is the default, the immutable edit base is on the left and the editable whole-function
draft on the right. With `diff` off the draft stands alone. **Apply** performs one transaction: it
assembles the draft, lets the scheduler of record fill the control words, checks the result with the
nvdisasm oracle, saves a fresh immutable `sass-textedit` history node and activates it. The listing then
follows the active cubin. Apply is the button, Ctrl/⌘+Enter, or the idle auto-apply (below), and every
path is the same transaction. Nothing else changes the binary.

There are no per-row pencils and no double-click edits, so there is one visible authoring buffer and one
history model. Switching to an artifact this serve cannot edit (not live, no cubin, no text editor) ends
edit mode and brings the listing back.

### The patch history on the serve

* `POST /api/recompile` persists the split cubin, the binary whose SASS the panes show, at
  `<workdir>/<name>/<name>.cubin`, and echoes it as `"cubin"`. Editing targets exactly this file. A
  recompile invalidates the patch stack (`"patches_invalidated"`), because those patches were proven
  against the old cubin. The files stay on disk, but the records are dropped, so stale ids can no longer
  be addressed.
* `GET /api/patches?name=N` is read-only. It reports whether the cubin is present (the UI's gate for
  editing), the active ancestry, all records, `solver_available`, `run_available`, and `history`
  (`can_undo`, `undo_to`, `can_redo`, `redo_children`, and the parent-to-children map of the user's
  edits). Its `sass_blocks` (`{patch_id, owed}`) names the `__sass__` blocks a Timeline capture of the
  active patch owes each kernel. `owed` is `{}` when no inline SASS apply is in the active chain. The
  history mutation replies carry the same field for the new active patch.
* `POST /api/patch_history` switches the active immutable cubin without rewriting it. `{name, op: "undo"}`
  activates the parent. `{name, op: "redo", child?: N}` activates a direct child among `redo_children`,
  and the child may be left out only when it is unique. `{name, op: "activate", patch_id: N|0}` selects
  any retained branch, and also takes `via: "undo"|"redo"` (the state bar's arrows, which move the undo
  cursor without pushing a step) and `expect` (the working state the page shows, so that another state
  refuses with 409 `expect_mismatch`). Activation rebuilds and validates the ancestry, path confinement,
  file presence and the recorded SHA-256 before it atomically persists the new active view. An ambiguous
  or unavailable redo is a structured 409, never a guessed branch.

`patches.json` is written with a same-directory temporary file, fsync and `os.replace`. A present but
corrupt `patches.json` is a hard `patch-history` refusal, never read as an empty history. Node allocation
skips orphaned `.pN.cubin` files left by a crash, so older bytes are never overwritten.

A text-edit Apply is relative to the edit base, not to the active patch. Each passing Apply is attached to
the base node (node 0, or an inline SASS build's apply, as "The edit base" explains), copies its working
output to a fresh immutable `pN` cubin, records its edit and scheduling summary, and activates it.
Applying again therefore creates sibling alternatives rather than composing the buffer twice, and undo or
redo changes the active view without rewriting the editor buffer or destroying either branch.

An Apply that builds its base's bytes again, although its counts (`added`, `changed`, `deleted`,
`ctrl_changed`, `reordered_rows`) name a change, is refused with `code: "same_as_base"`. It saves no
patch, dispatches no run and does not move the active patch. This happens, for example, when a text's
only edits are spans that ctrl mode `auto` ignored, pinned spans whose waits the fill put back, or spans
spelled differently from the dump's for the same word. A text whose counts are all 0, such as the base's
own dump, still applies as the base again. The editor's apply line shows this refusal's counts and its
`hint`, says that no patch was saved, and, when the page's next Undo is an instant one to the refusal's
base (`base_patch_id`), offers **Go back to the base**, which takes that Undo. The Undo is bound to the
state the refusal left, so work that moved the working copy in between makes it refuse rather than undo
that work. A `kbox_reschedule` whose bytes are its base's answers `applied: false`, as its other no-ops do.

### The edit base: the compile, or an inline SASS build's apply

An inline SASS build's node 0 is the marker twin ([INLINE_SASS.md](INLINE_SASS.md)). Its `__sass__` blocks
are placeholder loops until the inline SASS apply patches them in, and the twin itself faults the GPU. So
the base of a whole-function edit is resolved from the active chain (`serve/edit_base.py`):

| Active chain | Base | Edit |
|---|---|---|
| holds an inline SASS apply (the apply, or an edit of it) | that apply's node | its child |
| no apply, and the build has no blocks (an ordinary kernel) | node 0, the compile | node 0's child |
| no apply, and the build has blocks (the twin, or an edit built on it) | none | refused with 409, `stage: "edit-base"`, `code: "inline_sass_twin"`, naming the apply to activate |

"Holds an apply" is one walk down `based_on` (`serve/ktime_blocks.py` `apply_beneath`). The edits, the run
gate, and ktime's block capture all use it.

The dump names its base with `base_patch_id` (0 for the compile), `base_kind` (`compile` or
`inline-sass`) and `inline_sass_blocks`, beside `active_patch` when the listing shows a later node. A plain
dump (`dump_only: true`) returns what is active. While a patch above the edit base is active, it returns
that patch's rows, read-only and without `base_sha256`, because an agent that dumps to check its own edit
must see the edit. `shown_patch_id` with `shown_kind: "active"` then names the patch whose rows it shows.
`base: true` returns the edit base and its `base_sha256` whatever is active, and the editor and Replace
SASS ask for it, because their buffers are base-relative. Every dump's `state` names the bytes it read in
one line: the node, the first 12 hex digits of the cubin's sha256, and whether it is the editable base or
read-only.

`rows: [lo, hi]` returns only those rows of the same text (0-based row indices as `sass_pipe` counts them,
with `hi` exclusive), with `ctrl.spans` and `columns` cut to the same rows, and a `window` line naming the
rows, the total, and their first and last `[0x<pc>]`. A window is read-only, because an apply needs the
whole function, and a bad window refuses with 400 `bad_rows`.

The apply record and reply carry `base_patch_id`. A body-only rebuild records a newer inline SASS apply
without a recompile, so a draft of the older apply is refused with 409 `stale`, naming the new base. Under
the history lock, an apply relative to an apply also checks that node's recorded sha
(`expect_parent_sha`) and that the active chain still holds it (`expect_in_active_chain`). Every consumer of
the op takes the same base: check, dry run, `vsass`, and the bulk dialog's Replace SASS (`import_format`).

The editor shows the base as the first slot of its status line (`base p6 · inline SASS`), and an Apply
reads `PASS · active p7 on p6`. A history move that changes the base makes the editor ask the serve again,
and the old draft stays with its base, because drafts are keyed by base sha. On the twin the editor drops
the draft from the screen and shows the refusal, with its instruction (the reply's `fix`) first.

The neighbouring tools follow the same rule. The order and register optimizer builds on the active leaf,
so on an apply it keeps the blocks, and on a twin leaf it refuses the same way. CompileIQ tunes ptxas on
the build's PTX, which for an inline SASS build is the twin's, so it refuses inline SASS builds
(`inline_sass_build`). The run gate (run, profile, ktime, SASS trace) refuses a patch built on the twin
(`marker_twin_not_runnable`). Patch 0 of an inline SASS build never runs either: a run of it runs the
active inline SASS apply, and waits for it while it is still landing.

### One function of a linked kernel

A persistent megakernel links its components, each a `__noinline__` device function, from LTO-IR. When
ptxas compiles the whole program at once (`nvcc -dlto -dlink -cubin`, or one translation unit built with
`-cubin`), every component stays inside its kernel's `.text` section as the local symbol
`$<kernel>$<symbol>`, called by `CALL.REL`. Such a kernel can hold hundreds of thousands of rows, so an
edit of one component works on that function's rows alone. `sass_textedit`'s `function` may name such a
component by its symbol, by the symbol without the `$<kernel>$` prefix, or by its source name.

* `dump_only: true` returns only the rows the function covers, and `rows` counts from the function's first
  row. The reply's `scope` is `{kernel, function, symbol, layout: "whole-program", rows: [first, past the
  last], offset, bytes}`. With `check_only: true` its `check` checks the whole function's rows, not the
  whole kernel.
* An apply takes the function's rows as the dump gave them, edited, and changes them in place
  (`kerneltools.sassedit.linked_edit`). The reply's `scope` adds `placement: "in_place"`, `range` (the
  function's bytes in the kernel's text) and `changed_outside: []`. Every byte of the kernel's `.text`
  outside the function's rows is the input's, except for the reuse bits of a stale `.reuse` flag, which
  the edit clears there and in any section one launch may run with the kernel.
  `scope.reuse_cleared_outside` lists each such word, and `sched.reuse_cleared` names each flag with its
  function and row. `check_only` with the same text runs the apply and the judgements its write makes
  (the register budget, the suspension rule and the oracle gate), keeps nothing, and names the rule that
  refused in `code`.
* A check of one function holds what an apply of the same kernel holds, for about as long: the kernel's
  lanes (its own and its family root's), its family's shared lease, one parallel-operation slot and the
  shared side of the op gate, under the SASS-edit time tier. So every edit and run of that kernel, and
  usually of its `__ref` twin, waits behind it ([CONCURRENCY.md](CONCURRENCY.md)).
* From the command line: `kbox sass text-edit CUBIN --function SYMBOL --dump-only --text-out f.hsass`,
  then `kbox sass text-edit CUBIN --function SYMBOL --from-file f.hsass -o OUT.cubin`.
* A name that two copies share (one component in each kernel that calls it) refuses
  `ambiguous_function`, naming both symbols. A template component whose demangled name carries a return
  type resolves only by its symbol.
* A kernel, or a device function with a section of its own (a partial link's layout), is edited whole, as
  before, with no `scope`.
* `vsass`, `import_format`, `sched_force` and `force_words` do not combine with one function yet, and
  refuse `function_in_kernel`. So does a check whose register allocation needs a register count the
  kernel does not declare.

What an in-place edit may change. The function keeps its size and its control flow, and each rule refuses
by name (`FunctionEditRefused.code`):

* A row may change its text and its control span, but a changed row may write only what the row it
  replaces wrote (`new_write`), because in a whole-program link a caller may keep a value in any register
  its callee never writes.
* A row may move only within its straight-line run, between two control rows or branch targets
  (`left_its_run`). Two rows that share a register, or that are both not pure register rows (memory
  accesses, barriers, clock reads), keep their order (`dependent_reorder`).
* No row is added or deleted (`size_change`). A control row keeps its text and its place
  (`control_changed`, `control_moved`): a branch, a call, a return, a convergence barrier, a collective, an
  LEPC, a USETMAXREG or a DEPBAR. So does a baked return address (a MOV of a literal that names a row of
  the function). A stack row (`LDL`, `STL`) keeps its text (`stack_row`), and a row that a relocation
  patches at load neither moves nor changes (`relocated_row`).
* The rows that issue fewer cycles after the function's entry or a return point, or before a CALL or a
  RET, than the scheduler of record's largest fixed-latency floor may only wait longer
  (`boundary_window`), because a fixed-latency pair may tie them to code outside the function. The floor is
  `sched.largest_fixed_floor`, and tables it cannot read refuse `window_short`.
* A changed row may not write R1 or a register that may still hold a return address where it runs, and
  may not replace a row that wrote one (`return_address`). The holders are walked back from each RET
  through every copy, guard, spill and reload, and from each CALL through what its callee reads at its
  entry.
* Every CALL and RET must wait for every scoreboard the rows before it may leave open
  (`open_scoreboard`).
* The kernel's `.nv.info` tables must still hold (`nvinfo`). Where the view cannot prove where control
  goes, it refuses rather than guess: an indirect branch, a JMP, a RET that is not through a register, a
  jump table, a branch or convergence target outside the function, or a conditional RET. Calls the view
  cannot follow refuse `callee_transfer`, and a register carrying a return pc that is set other than by
  moving a value on refuses `computed_return`.

How it is checked. The edited rows go through dehumanize-text against the whole kernel's dump, so labels
and origins read as in a whole-kernel edit. The scheduler of record fills the changed rows and checks the
result on the function's rows alone, reading each CALL as a NOP and each RET as an EXIT with the row's own
control word (`linked_edit._view_words`). A finding is forgiven only where the input row had the same
dependency, as short or shorter, and a check that did not finish refuses. As in a whole-kernel edit, the
fill may raise stalls and add waits on rows the edit did not touch, and the reply lists them in
`ctrl_rewritten_rows`. Under `USETMAXREG` a changed row may name any register that the function's own input
rows name (KernelBox's [SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md)).

The code is in `kerneltools.sassedit.linked` (the resolver), `kerneltools.sassedit.linked_edit` (the
in-place apply) and `serve/textedit.py` `_function_scope`.

## Is the edited schedule verified? (the verdict)

Every apply reply (`verdict`) and every run (`schedule_verdict`) says whether the edited cubin's schedule
is **verified**: the cubin is this machine's own nvcc output, or the default scheduler (nvidia_mimicry)
filled every row the edit changed, starting from a verified cubin, and every check passed. **Unverified**
means nobody proved the timing safe, although the bytes may still be fine. The reply says `why` in plain
words and gives a `next` step: run the cubin on a GPU and compare its outputs with the original's (`run`
with `compare: true`). For a verified verdict, edit a cubin compiled on the same machine and let the
scheduler fill the new rows (no control span). A cubin uploaded to a remote server reads unverified there,
unless that server compiled the same bytes.

An imported cubin (Triton, CuTe DSL, cuTile, or anything `kscope_capture` pushes) is verified when this
server's ptxas rebuilds its PTX, under the options its build note records, to the same cubin apart from
its debug info, build note and string tables ([IMPORT_BINARY.md](IMPORT_BINARY.md)). The import then reads
like a native build, and so do its checked edits. When it does not, the import's reason shows on the
page, in the `import_binary` reply, and in an edit's `verdict.import_why`.

`header` (`verified | below_contract | unverified; sha256=...; ...`, also sent as the
`X-KernelScope-Verdict` HTTP header) is the machine-readable form, `line` is one short line, and `why` and
`next` are present only when the state is not `verified`. An inline SASS apply whose check still runs in
the background (`verify: "deferred"`, the default) also says `pending: true`. KernelBox's MCP `sass_resize`
gives the same `why` and `next` for the same edit, because both read KernelBox's verdict store
(`kerneltools.sassedit` `cubin_verdict` and `verdict_explain`). The builds the scheduler did not vouch for
carry one marker, described in [design/UNVERIFIED_SCHEDULE.md](design/UNVERIFIED_SCHEDULE.md).

## Running a patch

`POST /api/sassrun {name, function, patch_id?, compare?, ref?, grid?, block?, shmem?, input?, args?,
dry_run?, ...}` runs the original (`patch_id` 0 or absent) or a patched cubin, always through the
KernelBox MCP boundary (`serve/run/execute.py` `_sassrun_backend`, runner `kernelbox-mcp`). There is no
local backend, so an unconfigured boundary refuses and says what to fix. Launch shapes, arguments and the
deterministic input fills (`input.pattern` is one of `zero`, `lis`, `linspace`, `seq`, `randn` or
`constant`) are resolved as the launch plan describes ([LAUNCH_PLAN.md](LAUNCH_PLAN.md)), every bound is
validated fail-closed with a structured 400, and `dry_run: true` stops after the full resolution and
returns the effective spec without touching the GPU. `compare: true` runs the original and the selected
patch in one record and diffs them on the serve, and `ref: "ref"` or `ref: "stated"` replaces the original
side with the pinned reference.

Every reply carries a `run` record (schema `lineinfo-split/sassrun@1`) with the effective launch, the
fully resolved inputs, `stack_version` (the patch that actually ran), `stack_top`, and the sha256 of every
cubin it executed. A compare's `run.cubins` holds both `{original, patched}` hashes and cross-checks the
patched hash against the patch record stamped at patch time. A mismatch sets `matches_stack: false` and a
top-level `stale_warning`, so a verdict is never shown as if the stack were unchanged. Patch-history
entries carry `sha256` (the exact bytes persisted for that patch) and `kind` (`sass-textedit`,
`kbox-reschedule`, `inline-sass`, or an older kind).

In the page, a run of an active node takes its mode from the `compare` switch beside Run on the Execution
pane's Overview, which is off by default and kept per kernel: vs original (one dispatch, both cubins,
per-buffer and per-lane differences), vs reference (`{compare: true, ref: "ref"}`), or none, where the
active version runs alone. `SassEdit.compareMode(bag)` reads the pick, and `webui/launchrules.js`
`compareOf` falls back when the kernel cannot do a choice (vs reference to vs original, then to none). On
an inline SASS build the original is the marker twin, so there is no vs original. With a pinned reference
the run compares against it, and without one the patch runs alone. Perf and power keep timing the patch
alone. An apply with a run attached reports `run.code: "pending_run_timeout"` after 150 seconds of waiting
and stops before it sends a GPU probe or run.

## The editor's history controls

The SASS pane has no undo or redo of its own. The state bar's **↶** and **↷** move between states (a SASS
step is an instant `patch_history activate` with `via`), and branches live in History
([EXPERIMENT_TREE.md](EXPERIMENT_TREE.md)). The history chip names the active path and the retained
branches off it (`SASS p1·p3 +5 branches`). A path of more than four patches keeps its first patch and the
two newest, and one `…` stands for the rest, so the active patch and the branch count always show whole.
A new Apply after an undo creates a sibling and never discards the former redo branch.

Every history move activates SHA-verified bytes, and then `AppLive.refreshActiveSass` installs the exact
current-function SASS, flow and latency. The history status line keeps a fixed height and ellipsizes long
verdicts (the full text stays in the tooltip), so a longer message never moves the first SASS block.
**×** dismisses a result, refusal or warning. Dismissing an Apply refusal also withdraws its Apply anyway
button, and closing a forced patch's warning leaves its UNVERIFIED label in place.

## Opening the editor

Opening the editor is fast because the dump it needs avoids the queues of the page load:

* **The shared dump lane.** A plain dump (`dump_only: true`, and nothing that checks, dry-runs, imports or
  runs) runs on whichever it can take first of one serve-wide lane, `@sassdump`, and its kernel's own lane,
  the shared one preferred (`serve/textedit.py`). A dump writes nothing, snapshots its base, and stamps
  the exact bytes it read, and every apply checks that stamp again on the kernel's lane, so nothing is
  lost. The shared worker warms the dump path for the serve's arch at serve start and stays warm across
  kernels. `KSCOPE_SASSDUMP_PREWARM=0` (or `KERNELSCOPE_NO_PREWARM=1`) skips that warm-up, and then the
  first editor open after a restart, and the first inline SASS patch, pay the cold path. Checks, dry runs
  and applies always run on the kernel's own lane.
* **Cancel.** `/api/cancel {"name": k}` reaches k's dump on the shared lane. The dump gets a grace period
  to end on its own, and past that the shared worker is recycled (the dump answers `cancelled`) and a
  fresh one starts warm. Another kernel's dump is never stopped by k's cancel.
* **The edit warm-up.** After a dump on the shared lane, the dispatcher warms the kernel's own lane for
  the check and apply that follow (`LiveServer.kick_edit_warm`, `_op_sass_edit_warm`): the schema for the
  base's SM, the provenance report, the assembler and its oracle, and the scheduler. It runs once per
  worker, only when it finds the lane free, gives up after 30 s of a lane busy with real work, and writes
  and gates nothing.
* **The prefetch.** A live kernel on screen, with the SASS pane shown and the editor closed, has its dump
  fetched ahead of the other panes' requests, with the header `X-KScope-Prefetch: 1`, which only keeps
  the dispatcher from the edit warm-up. An open installs the prefetched answer at once, or waits at most
  1.5 s for one still on its way. It then asks the serve once more in the background. If the base moved
  and the draft is untouched, the editor loads the new base with a status note. If the user has already
  typed, the draft stays, the line says that the base moved and Apply will refuse, and **reload on the new
  base** loads it with the typed draft copied to the clipboard.
* **One dump per open.** An open whose dump is already on its way waits for that one.
* **Read-only intents skip the history snapshot.** A dump, a check or a `vsass` dry run never creates a
  version, so the dispatcher skips the history read and the source mirror for them.

## Control spans: stalls, yield and scoreboards in the text

The dump can carry every row's scheduling word as a readable control span between the origin token and
the instruction:

```
[0xd0] {S5 Y W2 R- B0,3} FFMA R5, R4, R3, R2 ;
[0x80] {!S1 W- R- B-}    IMAD.WIDE R2, R4, R5, c[0x0][0x168] ;
[NEW]  {S1 W- R- B-}     NOP ;
```

| Token | Meaning |
|---|---|
| `S<n>` | stall count, 0 to 15 cycles before the next issue |
| `Y` | the warp may yield here, which is raw bit 109 equal to 0. The raw bit is an active-low "keep issuing", so this is the polarity `sassflow.decode_ctrl`, the control gutter, `kbox sass disasm` and MCP `sass_analyze` all print. No `Y` means keep issuing. Stall 0 and stalls 12 to 15 need `Y`, because the other value has no encoding there. |
| `W<0-5>` / `W-` | the write scoreboard this row sets, or none |
| `R<0-5>` / `R-` | the read scoreboard this row sets, or none |
| `B<i,j,..>` / `B-` | the scoreboards this row waits on |
| `!` (leading) | pin this row in `pins` mode |

Fields may be left out, and an omitted field keeps the origin row's compiler value. A pinned `[NEW]` row
must spell `S`, `W`, `R` and `B`. Reuse bits are not in the span, because the compiler word and the
assembler keep them. Out-of-range values (`S99`, `W6`, `B7`) are named refusals, never a silent wrap.

An unedited span dump reconciles to byte-identical words in every mode: the parser strips the span,
compares the SASS text, and a span equal to the compiler word is not a change. Span edits count as
`ctrl_changed`, so a span-only edit is not `identical`.

### Modes

`ctrl.mode` on the request, which is the editor's `ctrl` select:

* `auto` (the default): spans are ignored, and changed or new rows are scheduled by the scheduler. Edited
  spans are counted (`spans_ignored`), and the status line says so.
* `pins`: a row whose span differs from the dump's, or carries `!`, is pinned. Its span is its control
  word, and the scheduler solves the other changed or new rows around it. A `[NEW]` row with a span is
  pinned too.
* `manual`: every row is pinned as written, and no scheduling runs, but the nvdisasm oracle gate still
  does. You own the schedule: the hazard gate refuses a pin that leaves a dependency short or uncovered
  (findings the input kernel already had do not refuse, and the check lists them in `warnings`), and the
  apply attaches the scheduler's floor check as an advisory (`sched_verify`). A changed row without a span
  keeps the compiler's control word here.

**Deleting a row**, by leaving it out of the text. Nothing compensates for the deleted row on a neighbour
whose span the text gives, in any mode. The rows before and after it ship their spans exactly as written,
pinned even under `auto`, and the hazard gate judges the stall counts and scoreboard waits across the
seam, naming the fix when a dependency comes out short or uncovered. A neighbour the text leaves without a
span gets generated control instead: under `auto` and `pins` the deleted row's stall folds into the row
before it and its waits into the row after it (`control_absorb` in the reply), so a user who wants that
leaves the span off. `manual` generates nothing. Deleting a row that sets a scoreboard refuses in every
mode.

### The check

The **check** button sends `POST /api/sass_textedit {…, text, base_sha256, check_only: true, ctrl: {mode}}`
(CLI `kbox sass text-edit --check`). It takes the text's control words as written (spans pin, unchanged
rows without a span keep the compiler word, and changed or `[NEW]` rows without one are `unset`), and then
asks the scheduler of record what it disagrees with: its floor check, its pin audit (encoding
infeasibilities and waits it would add), and a from-scratch schedule whose values are shown as
`scheduler`. Above 4,000 rows the from-scratch solve is left out, because it costs about as much as the
rest of the check and no verdict reads it, and `check.scheduler_skipped` says so. Nothing is written, and
the same `base_sha256` gate applies. The reply looks like this:

```
{ok, verdict: refuse|ok|unavailable, code?, error?, detail?, as_written?, fix?,
 warnings?, unverified?, op: "check", ctrl_mode, base_sha256, n_before, n_after, ctrl_changed, …,
 check: {ok, engine: "sass_sched", arch, n,
   rows: [{idx, addr, origin, text,
           yours:     {S, Y, W, R, B},
           scheduler: {S, Y, W, R, B} | null,
           verdict: ok | short | over | illegal | unset,
           why: ["raw IMAD.WIDE->LDG.E on R2: spacing 3 < floor 5 (short by 2)", …]}],
   infeasibilities: [...], hazards: [...], barriers: [...],
   summary: {ok, short, over, illegal, unset, cycles_yours, cycles_scheduler, barrier_advisories, verdict},
   scheduler_skipped?,
   gate: {verdict: refuse|ok|unavailable, fix, hazards, pending, input, warnings, as_written?},
   ldgsts_guard?, elapsed_ms}}
```

The top level says whether the text would apply. `verdict` is the apply's hazard gate, `check.gate.verdict`,
the same one `kbox sass text-edit --check` prints first: `refuse`, `ok` or `unavailable`. The rows and
`summary` judge every span as written, while the gate counts only what the apply of this text in this
`ctrl.mode` refuses. A finding on a row the apply's scheduler fills is `gate.pending`, and one the input
kernel already carries is `gate.input`, and neither refuses. Under `auto` the apply ignores edited spans,
so a span that is short as written answers `ok: true` with `as_written: "refuse"` and its `fix`.

`refuse` makes the reply `ok: false` with `code: "hazard"`, an `error` that opens with
`refused: <first finding and its fix>`, and `detail: {fix, hazards, infeasibilities, ldgsts_guard?, rows}`.
A check that could not run is `ok: false` with `code: "check_unavailable"`. An `ok` lists the gate's
warnings in `warnings`: findings the gate could not verify against the input (then `unverified: true`
outside `auto`, and the editor's status is not green), and findings the input kernel already carries.
For a text that changes the kernel, the second kind is one line with the count and the first of them,
with the whole list in `input_findings`. A check whose gate says `ok` also runs the apply it answers for
and drops the bytes (`check.fill`), so it refuses what the apply refuses, and a check costs about as long
as an apply.

The check's rows, and the rows of an apply's advisory floor check, can carry `input_pair` when kerneltools
proved that the kernel before the edit has the same finding and that every row from its producer to its
consumer is that kernel's own row, in its own order, with its whole word, and is straight-line code. The
editor's list folds those rows into one line with their count. No gate reads the mark.

Row verdicts: `short` means a dependency needs more spacing than the row's stall gives (authoritative),
`illegal` means the pinned word cannot be encoded, `over` means the row stalls longer than the scheduler
would (advisory, and never given above 4,000 rows), and `unset` marks a row the scheduler fills. Stalls
are authoritative, and so are the scoreboard records the apply's gate counts. The other barrier lines are
advisory: they ride in `barriers` and in a row's `why` prefixed `advisory:`, and never change a verdict.
`dump_only` with `check_only` answers how the compiled schedule compares to the scheduler, on the dump's
own words. The editor paints the report as row decorations (red for short or illegal, amber for over, blue
for unset) and a compact list under the editor, and clicking a row jumps to it. Any edit clears the
report.

An apply that the scheduler of record or the hazard gate refuses answers `code: "sched_refused"`, and runs
the check on the same text to fill `verdict` and `detail.hazards`. Such a reply also carries `forceable`,
which is true only when kerneltools' hazard gate (`edit_gate`) refused it and would write every one of its
findings under `sched_force`. It is false or absent for every other refusal, and the page reads an absent
`forceable` as false. On sm_120 an edit that lets a shared-memory store reach an LDGSTS with no
`@!PT LDS RZ, [RZ]` row between them refuses in every mode, and a check marks that LDGSTS row `short`
(KernelBox's [SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md)).

### Server fields

The request takes `ctrl: {spans: bool, mode: auto|pins|manual}` (`spans` for a dump, `mode` for an apply
or check) and `check_only: bool`, both validated fail-closed. The capabilities `sass_textedit_ctrl` and
`sass_textedit_check` in `textedit_caps()` gate the editor's select and button. A dump reply adds
`ctrl_spans`. An apply reply adds `ctrl_mode`, `pinned_rows`, `spans_ignored`, `ctrl_changed`, and, for
`pins` and `manual`, `sched_verify` (the check without the from-scratch solve). The check judges the words
by the floors of the preset the apply was asked to run. When a row is flagged, `sched_verify` adds `preset`
and `compiled_findings`, and each flagged row says:

* `whose` it is: `"compiled"` (or `"imported"` for an imported kernel) only when the edit base has the same
  finding on the same source row, and every row from its producer to it is a row of the edit base in its
  own order with the base's whole word, in straight-line code. Otherwise it is `"yours"`, which is always
  the case for an inline SASS apply's base. `compiled_findings` counts the rows that are not `"yours"`, and
  the page's floor line counts those apart ("the compiled kernel's own: 18 short rows, unedited from
  producer to consumer").
* `placed_by`, who wrote its control word: `"compiler"`, `"import"` or `"inline SASS build"` for the edit
  base's own word, `"you"` for a pin that shipped as written, and `"scheduler"` for any other word.

**The other presets.** After an apply whose reply holds a finding, a client may send
`{name, function, sched_presets: true, cubin_sha256}` with the apply reply's `function` and `cubin_sha256`,
and no other key. It checks the bytes that apply made under every product preset's floors (kerneltools
`preset_floor_checks`) and replies `{ok, op: "sched_presets", cubin_sha256, rows: [{idx, presets,
short_why}], presets_unchecked: {preset: why}, presets_ms}`. It writes nothing, runs on the kernel's own
worker, and loads each preset's engine there once (about 15 s each when cold). A `cubin_sha256` that no
saved patch or compile of the kernel has refuses `unknown_patch`, and a function inside a linked kernel
refuses `function_in_kernel`.

**When controls change.** A check shows which pins the scheduler would change without writing a cubin, and
the apply and the patch history report what it wrote. If the scheduler adds a wait to a pin, both replies
include `pinned_rows_changed` with the zero-based draft `row`, the requested `written` span and the
resulting `shipped` span, and `shipped_row` when a scheduler NOP moved the instruction. The status line
shows the first difference, and its hover lists all of them.

### Trying exact words

A check can offer **Apply exact words once** when it refuses a draft or would ignore or change its controls
(`force_words_available: true` in a check or a refused apply). The button sends only the draft and its
original base, with manual controls, and drops any automatic run or timing request. Changing the draft
withdraws the offer, and neither auto-apply nor the next Apply repeats it.

Agents can set `force_words: true` on a whole-kernel `sass_textedit` apply without waiting for a refusal.
Keep the dump's `base_sha256`, row origins, labels and register count, and leave out `run`, `sched`,
`sched_force`, pins and previews. For example, change a span to `{S12 Y W6}` to try the reserved write slot
6. The scheduler runs no fill. A row can also supply all 128 bits as `RAW=0x` followed by 32 hex digits,
most significant first, instead of a span and instruction (KernelBox's
[SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md#try-a-disputed-encoding)).

The reply lists `forced_rows` and carries `verified: false`, `sched_forced: true` and
`unverified_schedule`. The history and later runs keep the warning even when the checks found nothing. A
trial can hang or give wrong results. An ordinary edit that later reproduces a saved trial byte for byte
reuses that patch, and the reply and any attached run keep its schedule warning.

If nvdisasm cannot read the result, KernelScope cannot activate it. The reply then has
`code: "force_words_oracle"` and a `trial_command`. Download `trial.hsass` from the editor and run that
command beside the matching `base.cubin`. The file includes the base hash, so KernelBox can detect a stale
draft. This saves an unverified cubin locally and leaves KernelScope's history alone.

### Forcing an apply

`sched_force: true` on an apply writes the hazard gate's floor and scoreboard findings anyway (kerneltools
`edit_gate.SCHED_FORCE`), each on a `HAZARD (written anyway, sched_force)` line in `hazard_warnings`, and
only from a check that ran whole. It covers nothing else: an encoding or LDGSTS finding, a walk cut at its
visit cap, a scoreboard record of a place the walk could not follow, a check that could not run, the
nvdisasm oracle and every structural refusal still refuse. It is per apply and never stored, and it refuses
with `dump_only`, `check_only` or a function inside a linked kernel. A `sched_force` apply runs relaxed,
as a forced inline SASS build does, so nothing written inside it is recorded verified, even when it wrote
no finding.

When it wrote a finding, the reply says `sched_forced: true` and `verified: false`, the verdict store
records the bytes with the `allow_hazard` kind so every lookup of them reads unverified, and the history
record carries `sched_forced` and `unverified_schedule` (kind `sched_forced`, with the HAZARD lines under
`findings`), with a title ending `, UNVERIFIED schedule (...)`. The version's lineage and the run that
rides the apply carry the mark too, and a later run of the patch copies `unverified_schedule` from its
record. A forced edit that makes bytes the kernel already holds refuses `sched_force_held` and saves no
patch, so that state's verdict stands. If, after the write, the verdict store reads the forced bytes
verified, or its record lacks the `allow_hazard` kind, the apply refuses `sched_force_unrecorded` and
activates nothing.

### The KernelBox side

`sass_edit_cli.dump_kernel_text(cubin, kernel=, ctrl=True)` and `textedit_cubin(cubin, text, kernel=,
ctrl_mode="auto"|"pins"|"manual", check_only=False, allow_hazard=None)` return `(bytes, info)` or
`(None, info)` with `info["check"]`. The editor's apply passes `allow_hazard=False`, as `kbox sass
text-edit` does, so a fully pinned edit ships as written under the hazard gate. The CLI flags are
`text-edit --ctrl` (span dump), `--ctrl-mode` and `--check`. KernelBox's
[SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md) describes the hazard gate and the LDGSTS guard.

## The live per-row check (`POST /api/sass_lint`)

The editor's idle checker (`serve/sasslint.py`) answers "does this row assemble?" for the rows the user
just changed, and writes nothing: no cubin, no history node, no scheduler run. A green lint is necessary
but never sufficient, because only Apply reconciles the whole function, schedules it and checks it with
the oracle.

The request is `{name, function?, lines: [{n, text}], base_sha256?}`, and the reply is
`{ok, arch, n_lines, n_bad, base_sha256, results: [{n, ok, canonical} | {n, ok: false, error, col,
reasons?}]}`. Results keep the sent order and echo each row's own `n`. `function` is context only, since
the check is per row.

Each `text` is one editor row as it is held. The server strips the chrome (an `/*0040*/` address, a gutter
number, a `[0xPC]` or `[NEW]` origin token, the `-hex` word comment, a `// note`, a trailing `;`) and then
splits off a leading control span. Everything left is the instruction, and all of them go to the sass-isa
assembler in one `assemble_batch`, never a subprocess per row.

The lint checks the control word's grammar and the encoder's field ranges: stall 0 to 15, `Y`, W and R 0
to 5 or `-`, and B scoreboards 0 to 5. Every span the dump itself can produce is legal, so an unedited
compiler row never lints red. It calls `inline_sass.syntax.span_control(span, block_rules=False)`, which
drops the one rule that belongs to a hand-written `__sass__` block rather than to the encoding (that a row
must spell `S`), so a partial span such as `{W2}` is accepted. The encoding rule stays on: stall 0 and
stalls 12 to 15 need `Y`.

There are four answers per row: `ok` with `canonical` (the assembler's own rendering, without the trailing
`;`), `ok` with `kind` set to `blank`, `comment` or `label` (nothing to assemble), `ok` with
`placeholder: true` and no `canonical`, or `ok: false` with the assembler's words on one line plus `col`,
the 0-based offset of the offending part in the row as sent.

A branch, call or relocated operand carries no address context, so the assembler's parser refuses it in
both spellings the panes use: nvdisasm's `` BRA `(.L_x_1) `` and `32@lo((fn))`, and the editable dump's bare
labels such as `BRA L_0150`, `BSSY B0, L_0040` and `RET.REL.NODEC R6 L_0010`. The lint substitutes the
target `0x0`, checks everything else about the row, and answers `ok` with `placeholder: true` and no
`canonical`, because the canonical would show the placeholder and not the row the user wrote. Only a
branch row's target operand is replaced, and only when it is not already a number. The two row patterns
mirror `kerneltools.sass_workflow` `PCREL_RE` and `RET_REL_LABEL_RE` without importing them, so a dump
spelling that changed there would surface here as a refusal, never as a wrong verdict.

The arch is read from the artifact's own cubin ELF header and resolved to an installed schema by
`sasspatch.schema_for_target`, so neither a per-request `gpu_type` nor the serve default can change which
arch is checked. `base_sha256` is advisory: a mismatch with the dump's edit base sets `stale: true` and the
check still answers. The lint fails closed with HTTP 200, `{ok: false, error}` and no `results` when there
is no cubin, no schema for the cubin's arch, or no loadable assembler, so a verdict that could not be
computed never reads as a pass. `/api/patches` carries `sass_lint_available` and `sass_lint_unavailable_why`
for the UI gate. The lint is hermetic (`--no-allow-run` keeps it), takes the artifact lane like any other
op, so a request may queue behind an Apply (send `lock_wait` to fail fast), and stays out of the stage
ledger (`stage_ledger._SKIP_OPS`), so an idle pause never evicts build rows. A warm 50-row batch takes
about 15 ms, and the first call in a worker pays the schema load and the assembler's start.

## The edit strip, auto-apply and the editor's buttons

The edit strip under the view strip is created by `sasseditor.js`. It holds, in order:

* the **Stall & Scoreboard Scheduling** select, which shows the serve's `sched_default`, saves on change
  ([SETTINGS.md](SETTINGS.md)), applies nothing by itself, and makes an Apply wait for its save;
* `diff` (`sme.diff`, on by default);
* `show control` (`sme.showCtrl`, on by default), which makes the dump carry spans. Turning it off reloads
  the plain dump, and each keeps its own draft and undo stack;
* the `ctrl` select (`sme.ctrlMode`) and **check**;
* `lint after N s` (`sme.lint`, `sme.lintSecs`, on and 1 s by default);
* `auto-apply after N s` (`sme.autoApply`, `sme.autoSecs`, on and 2 s by default);
* `after Apply` (`sme.afterApply`): stop, run, time, profile or ktime. A value trace is not offered,
  because it instruments the stored source, not the applied rows;
* Apply and reset draft.

The strip wraps rather than scrolls, so in a half-width pane Apply and reset draft move to a second line
instead of out of sight.

**Lint in the editor.** When the draft sits unchanged for the lint delay, the rows whose text has no cached
verdict go to `POST /api/sass_lint` with `lock_wait: 0`, and a 409 behind an Apply retries on the next
second. Results are cached by row text. A row still spelled like the original compile's dump is never sent,
because it came out of the cubin and assembles by construction. Errors become Monaco markers (a squiggle, a
gutter mark, and a hover with the assembler's words) and a count in the status line, such as
`lint: 2 rows do not assemble`. The fail-closed reply reads `lint unavailable: <why>`, which is a status
fact, never a marker. Auto-apply waits while any checked row is in error or a check is pending for the
current text, and the lint's completion asks again, so a clean draft applies without a second idle wait.
Apply by hand still runs, because the serve is the authority.

**Auto-apply.** When the draft sits unchanged for N seconds, differs from the original and from the last
applied text, the pane is open and the editor is editable, the editor calls `apply({auto: true})`, the same
single transaction. A refusal (an assembler error, `S99`, a stale base) reaches the status line as
`Auto-apply refused: … · no patch saved; edit to retry`, and the timer does not fire again until the draft
changes. With the toggle off there is no timed change at all.

**After apply.** After a clean apply, by hand or by the timer, the chosen verb fires the way the source
strip's After build does (`livearmed.js` `fireArmed`). `run` and `time` ride the apply body's pending-run
seam when the serve advertises it, and `profile` and `ktime` call `SassEdit.runProfile` and
`SassEdit.runKtime` with `LaunchPanel.paramsOf(verb)`. A verb the Execution pane blocks is a sentence on the
status line, never a silent skip. The editor's line numbers follow the listing's `sass.instructionNumbers`
choice, integers from 1 or hex addresses, and count rows the way the listing does.

**An apply's findings and the other presets.** A `pins` or `manual` apply's floor check lists its flagged
rows under the status line, each naming who wrote its control word ("pinned by you", "placed by the
scheduler", "placed by the compiler") and whether the kernel before the edit has the same finding. The
PASS line names the preset the check ran under. A serve that names that preset also offers
`check other presets (about a minute)` under the list, which is the only control that sends the
other-presets ask. Its answer says, for each preset the strip's select offers other than the one that ran
(NVIDIA mimicry and conservative, never exact, which has no floor layer), how many rows it flags too, that
it flags none, or that it could not be checked and why (`sassdraft.js` `presetHint`). The button and its
answer belong to the applied patch, so the next applied patch, another function or kernel, or a history
move to another patch clears them. An Apply pressed while the ask runs is sent at once and waits on the
kernel's lane up to the serve's `lock_wait`. If it comes back busy behind the ask, the status line says
that nothing was written, the draft stays, and to press Apply again once the check has answered
(`busyBehindPresets`, `presetsBusyLine`).

**The SASS editor's Apply anyway.** When an Apply comes back `sched_refused` with `forceable: true`, one
button shows under the status line, `Apply anyway: write the findings, marked unverified`, with the note
`The kernel may then compute wrong values.` One press sends the refused request once more, unchanged, with
`sched_force: true`. The request names no preset, so the serve runs the one it stores, and the button's tip
says that the findings written are those the hazard gate finds under the stored preset. Nothing stores the
press: an edit, any Apply and the next status line remove the button, and no later Apply sends
`sched_force`. Auto-apply never sends it, though its refusal offers the button for a person to press. Any
change of the stored preset that the page sees puts one sentence in the button's place:
`Apply anyway withdrawn: the saved preset changed, so press Apply to check the draft again.` A press that
can no longer be sent (the draft changed, the saved preset changed, the editor shows another draft, or the
kernel cannot be edited here now) sends nothing and says why (`Apply anyway not sent: ...`). A press the
serve sends back busy draws the button again.

A forced patch's status line leads with a red `UNVERIFIED` label in place of `PASS`, and under it the
unverified-schedule banner (`outputpane_insass.js` `insassUnverifiedHtml`) lists the HAZARD lines
`sched_force` wrote. The banner lasts while that patch is the active one of the draft the editor shows.
The page learns that the active patch is forced from the apply's reply and from the serve's history record
of the patch (`sasseditor.js` `forcedOf`, `followForced`). A reload keeps the state only while its read of
`GET /api/patches` names that patch active with the bytes its apply wrote. The next applied patch, another
kernel, a history move to another patch, or the editor's own read of the patches (`refreshCaps`) naming
another active patch ends it, and a history move back to the forced patch gives the label and banner back.

## The order and register optimizer (`POST /api/kbox_reschedule`)

The optimizer works on the original kernel or on an existing patch. `kerneltools.sassedit.reschedule` uses
measured latency tables to plan instruction order, and the scheduler of record fills the control words.
KernelBox's [SASS_EDITING.md](../../kernelbox/docs/SASS_EDITING.md) has measured examples.

Open **SASS › ⋯ › Active cubin › optimize order/regs…**. **Stall & Scoreboard Scheduling** chooses each
instruction's stall count and scoreboard waits in its control word. Each preset has a summary and an
explanation on hover, and the saved default comes from [SETTINGS.md](SETTINGS.md). Choose **hardware** and
leave **Rows** empty to space rows closer than NVIDIA does where silicon measurements allow it, on sm_120a,
sm_100a and sm_103a. The result then warns that the schedule is below NVIDIA's spacing, and the reply and
the verdict store mark the output `below_contract`, so compare its results with the original on a GPU.
Partial ranges and `nvidia_mimicry+rows` still refuse on a reschedule.

The page sends `{name, function?, features?, sched?, region?, force, max_threads?}`. The edit's `sched`
overrides the saved default. **Rows** accepts the left column's numbers or hex addresses, both ends
included, and the request uses zero-based instruction indices. **Force** starts off and applies to the next
request only. Shift+click runs with the current options, and a dot marks changes from the defaults.

On a private serve, `reorder` and `rename` both default to true. Reorder searches for an order that reduces
waits, and rename assigns free registers to remove the dependencies that limit that search. By default the
optimizer plans the kernel's straight-line runs. **Max threads per block** limits renaming to
`65536 // max_threads` registers per thread, and leaving it empty keeps the kernel's warps per SM.

A public serve offers only scheduling, Rows and Force. The page sends every feature switch as false and
leaves out `max_threads`, and empty Rows leaves out `region`. With both switches off and no region, the
serve refills the whole function's control words in the active cubin, keeping row order and registers.
`serve/page_surface.py` rejects `inline_sass_optimize` with HTTP 403 `public_serve`, and rejects
`kbox_reschedule` when any effective switch is on (including by default), when the request contains
`max_threads`, or when it names a preset in `PUBLIC_REFUSED_SCHED`. The page greys those presets, read from
`/api/status` `arch_support.kbox_reschedule.public_refused_sched`, so the one set decides both. The set is
empty, so public serves offer every preset. A `hardware` refill costs roughly twice the CPU time of a
default one.

The result is a patch-history node on the active leaf, so it composes with text edits. `/api/sassrun
{name, patch_id}` compares it with any retained state, and `/api/patch_history` switches among branches.
The tool keeps KernelBox's contract end to end:

* **Inline SASS.** On an inline SASS build the active leaf must descend from the inline SASS apply, and the
  twin, or an edit built on it, refuses with `inline_sass_twin`.
* **An honest no-op.** Without a predicted gain or Force, the optimizer returns `applied: false` with a
  reason and saves nothing. If the existing control words fail verification, an in-place refill saves the
  repair even when it is predicted to be slower.
* **The decode-back gate.** Before anything is saved, every patched slot must disassemble again to the
  planned text, or the reply is a structured `decode-back` refusal with no stack entry.
* Running again on a stack top that is already renamed (`no free registers`) degrades to reorder only and
  says so (`degraded_to_reorder_only`), so the button is safe to press repeatedly.
* The reply's `next` field spells out the mandatory hardware verdict: run patched against base through
  `/api/sassrun` and require identical output buffers. A static plan is never trusted on its own.

The result banner shows the applied counts, makespan and register count, or the reason for a fallback,
no-op or refusal, and marks a forced request.

**Arches.** The reschedule needs measured latency tables, so it serves `sm_100a`, `sm_103a` and `sm_120a`
only (`kerneltools.sassedit.KNOWN_ARCHES`). On other arches the op refuses with
`code: "arch_unsupported"`, the arch, `supported_arches`, and the tools that do work there
(`sass_textedit`, and `inline_sass` from sm_90). `GET /api/status` `arch_support` lists the reschedule's
arches, and the default `/mcp` status and the op's own summary name them too, so an agent sees them before
trying.

## Cross-checking the assembler against ptxas (`crossval-asm`)

A round trip through nvdisasm proves that the encoder is self-consistent under nvdisasm, but never checks
it against an independent second source. `src/lineinfo_split/crossval_asm.py` (CLI
`lineinfo-split crossval-asm <cubin>`) does that, with ptxas's own bytes as the oracle. It is to the
assembler what `crossval` and `crossval_rw` are to traced values and the dependency graph.

For every instruction of a compiled cubin it assembles the instruction again from its own
`nvdisasm -g -hex` text with the sass-isa assembler, which never sees ptxas's bytes, and compares the
result's non-control bits (`word & ~control_mask`, with the mask read from the loaded schema's control-code
fields) against ptxas's original 128-bit word. A byte disagreement is a mismatch, a serious finding that
fails the run.

Every instruction is either compared bit for bit or skipped with a stated reason:
`assembler-declined-encode` (the assembler's own refusal, such as a branch or label operand with no
address context, with its reasons recorded verbatim) or `no-encoding-parsed`. Declining to encode is a
skip, never a mismatch. Whole-cubin refusals are structured: `environment` (no sass-isa or nvdisasm, found
by a real probe that loads a schema), `not-a-cubin`, and `no-schema` (for example an sm_89 cubin when the
checkout has no matching schema, so the run refuses loudly rather than reporting a misleading zero). The
mismatch count comes from the full tally, so the `--max-report` cap on `mismatches[]` never hides a nonzero
count.

In the web UI the check is a **verify assembler vs ptxas** button in the SASS pane's independent-oracle
confidence panel (`webui/crossval.js`), backed by `POST /api/crossval_asm` (`serve/crossval_ops.py`
`_op_crossval_asm`). It only disassembles the artifact's persisted cubin, with no GPU and no posted code,
so it stays reachable under `--no-allow-run`, and its verdict carries `cubin_sha256`. A real byte
disagreement (`n_mismatch > 0`) renders red, and an environment or schema refusal renders as a calm "can't
verify here", never as if a mismatch was found.

## Links to the SASS ISA Viewer

The in-tree [sass-isa](../../../sass-isa/) project also ships a viewer, an instruction and encoding-schema
reference. Its instruction view accepts an architecture, opcode and exact instruction word:
`<base>#arch:<sm>/<OPCODE>/ic:<32-hex-digits>`.

The page finds the viewer in this order (`webui/isa_links.js`): the SASS setting **SASS ISA Viewer base URL**
(`links.isaBase`, stored as `lps:sass_isa_base`, where `off` turns links, the atlas pane and the hover card
off), the `/isa/` sibling of the page on a gateway, a URL the serve advertises on `/api/status` as
`isa_viewer_url` (set with `KSCOPE_ISA_VIEWER_URL`, which must be an absolute http or https URL), and
finally a viewer the page finds answering at `http://127.0.0.1:8765/`. A row links only when its SM and
exact 128-bit encoding are known.

Click a base mnemonic to highlight every instruction with that opcode. Clicking that same token again opens
the ISA Atlas pane on that row ([SASS_VIEWER.md](SASS_VIEWER.md), "The ISA Atlas pane"), where **Apply to
row** writes the instruction you compose there into this editor's draft. Ctrl/⌘-click or middle-click opens
the exact encoding in the SASS ISA Viewer in a new tab. Selection works without a configured viewer.

The instruction hover (`webui/sassinspect.js`) batches up to 64 exact encodings per request to the viewer's
decoder and shows the measured pipeline and latencies when the viewer has evidence for that exact form. An
unmeasured form, withheld evidence and an unavailable viewer are told apart in the hover text, and missing
evidence is never filled from older catalog classifications.

Select a line with inline frames and click the stack button in the SASS footer to open the source stack
([SASS_PROVENANCE.md](SASS_PROVENANCE.md)).
