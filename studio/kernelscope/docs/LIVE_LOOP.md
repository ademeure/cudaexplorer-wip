# The live edit loop (`lineinfo-split serve`)

The live loop is what the CUDA Explorer page runs on: you edit CUDA, the serve recompiles it, and every
pane (SASS, PTX, the split source, the register map, value traces) refreshes from that one build. This
page describes the serve's edit-loop API, the two-phase recompile that paints the panes before the
identity proof finishes, the error and security contracts, and the UI rules that keep the page
consistent while builds overlap. How ops share the serve is in [CONCURRENCY.md](CONCURRENCY.md), and what
each step of the loop costs is in [COMPILE_LATENCY.md](COMPILE_LATENCY.md).

Execution does not happen here. Every run and trace goes through the KernelBox MCP boundary
([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md)), so the serve compiles, transforms and records, and KernelBox
launches.

## 1. The server

```bash
PYTHONPATH=src ../.venv/bin/python -m lineinfo_split.cli serve                  # 127.0.0.1:8321 (loopback default)
PYTHONPATH=src ../.venv/bin/python -m lineinfo_split.cli serve --host 0.0.0.0   # a wide bind, which makes it a public serve
PYTHONPATH=src ../.venv/bin/python -m lineinfo_split.cli serve --port 8322 --arch sm_100a
```

One process serves the page's files from `webui/` and the JSON API the page calls. `lineinfo-split serve
--help` lists the flags, among them `--host`, `--port`, `--webui`, `--data`, `--workdir`,
`--allow-run`/`--no-allow-run`, `--op-timeout`, `--gpu-type`, `--watch-root` and `--arch`.

### API surface

This table is the edit-loop subset. The complete list is `GET /api/ops` (every op with its request
schema) and `GET /api/status` `op_names`, and the MCP `tools/list` ships the same schemas.

| Endpoint | Method | Body | Effect |
|---|---|---|---|
| `/api/status` | GET | none | the environment and the recent op log |
| `/api/recompile` | POST | `{source, name, arch?}` or `{files: {relpath: content}, main?, name, arch?}` | write the source (or the whole file set) under `--workdir`, run the SASS-preserving split pipeline, and refresh `webui/data/<name>.json` and `index.json` |
| `/api/recompile_upgrade` | POST | `{name, upgrade_token}` | collect phase B of a phased recompile (below); the reply is an ordinary recompile reply plus `phase: "verified"` |
| `/api/trace` | POST | `{name, kernel?, grid?, block?, shmem?, args?, input?, dims?, stored_launch?, timeout?, arch?, gpu_type?}` | run the value trace of a recompiled name on the KernelBox boundary (`"runner": "kernelbox-mcp"`) and refresh `<kernel>.trace.json` and `tindex.json`; an unconfigured boundary fails closed with `stage: "mcp-config"` |
| `/api/patches` | GET | `?name=N` | the patch history: cubin presence, the active ancestry, every retained node, undo, redo and children capabilities, and the `__sass__` blocks a Timeline capture owes each kernel |
| `/api/patches` | GET | `?name=N&patch=P&sha=S` | only patch P's `mode_diff`, or `404 unknown_patch`, or `409 patch_replaced` when P no longer holds the bytes S |
| `/api/patch_history` | POST | `{name, op: "undo"}`, `{name, op: "redo", child?}` or `{name, op: "activate", patch_id, via?, expect?}` | activate a retained, SHA-verified cubin; an ambiguous redo is a `409` |
| `/api/sass_textedit` | POST | `{name, function, dump_only: true, base: true}` or `{name, function, text, base_sha256}` | dump or apply a whole-function SASS buffer relative to the edit base; an apply that passes the oracle becomes a new history node and is activated |
| `/api/sass_lint` | POST | `{name, function?, lines: [{n, text}], base_sha256?}` | assemble each changed editor row and answer per row; it writes nothing |
| `/api/sassrun` | POST | `{name, function, patch_id?, grid?, block?, shmem?, input?, args?, compare?, dry_run?, gpu_type?, timeout?}` | run the original or a patched cubin on the KernelBox boundary; `compare` runs both sides in one dispatch, and `dry_run` returns the resolved launch without running |
| `/api/watch` | GET, POST | GET `?since=N&wait=S`; POST `{action, path?, name?, id?}` | the serve-side file watch ([FILE_WATCH.md](FILE_WATCH.md)), off until `--watch-root` or `KSCOPE_WATCH_ROOTS` names roots |
| `/api/build_watch` | GET | `?name=N&token=T&have=SEQ&wait=S` | the push of a phased build's news (below) |
| anything else | GET | none | a static file from `webui/` |

A successful `/api/recompile` reply looks like this (the multi-file form also echoes `files` and
`main`):

```json
{"ok": true, "artifact": "stencil_live.json", "name": "stencil_live",
 "arch": "sm_89", "elapsed_ms": 1888, "verified": true, "identical": true,
 "parse_mode": "cuda", "stmts_transformed": 3, "notes": ["..."],
 "source_path": "work/serve/stencil_live/stencil_live.cu"}
```

`/api/status` reports the version, the toolchain (where `nvcc` is, its release, whether it is
available), the resolved parse mode, the GPU, `allow_run`, `busy` and the last operations. The
install's folders and KernelBox addresses go only to the owner and admins
(`serve/status.py:for_person`).

## 2. The two-phase recompile

The page sends every recompile as `POST /api/recompile {"phased": true, ...}`
(`webui/livebuild.js:predictPhased` always answers phased, and the synchronous form is only the error
fallback). The serve splits that build into two replies (`serve/phased.py`,
`serve/recompile_phased.py`, `pipeline.PhasedBuild`). Callers that omit `phased` get one reply with the
verified artifact.

- **Phase A** (`pipeline.build_artifact_unsplit`) compiles the source exactly as written: one `nvcc
  -cubin`, one `nvcc -ptx` when a pane shows PTX, one `nvcc -M` and one disassembly wave. Its SASS and
  PTX are real, so the panes paint at once. It has no parts, `verified: false`, `phase: "unsplit"` and
  `upgrade_pending: true`, and it is written to `<data_dir>/<name>.fast.json`.
- **Phase B** is the split, the sub-expression line info and the split-versus-unsplit identity proof.
  It is never skipped, because it is the product. It starts before phase A on a background thread in the
  op worker, so the two cost about `max(A, B)` rather than `A + B`. `POST /api/recompile_upgrade` collects
  it; it does not start it.

A phased build with verification `off` or `quick` has nothing to prove, so it has no phase A. Its phase B
is the one verbatim compile, the reply carries that build's view, and the collect only saves it.
[VERIFY_MODES.md](VERIFY_MODES.md) covers the verification modes.

### Phase B adopts phase A's compiled original

Phase A records a sha256 of the main source and of every path `nvcc -M` named, read at compile time and
checked again after it (`pipeline.UnsplitOriginal`). Phase B reads them all again at the point where it
would compile the original. If every hash and the flag vector match, it adopts phase A's cubin instead of
compiling it again. Any mismatch, unreadable file or failed scan means it compiles its own. Either way
the artifact carries one note (`pipeline.ADOPT_NOTE_PREFIX`) naming the decision and its reason. The
identity is by content on purpose: a stat-based identity (path, size, mtime) is defeated by a header
rewritten in place with its mtime restored.

### Compile errors take the shortest path

Inside phase A's wave the compile is joined first, so a failure abandons the sibling passes (the PTX
compile of the same broken source, the dependency scan, the input hashes) instead of waiting for them.
The error reply does not wait for phase B either: `phased.close_entry_async` cancels it without joining.
The rule of one build per name still holds. Within the process the job stays registered until it really
stops, and `phased.stop_name` joins it before a later build touches the tree. Across processes the build
flock is released only once the cancelled build has stopped. Phase A's `nvcc -ptx` writes through a
request-unique temporary file, so a late abandoned pass cannot overwrite a later request's output.

### `need_ptx`: PTX only when a pane shows it

`need_ptx: false` tells phase A that nothing displays PTX, so it skips `nvcc -ptx`. Phase B always
compiles PTX, so the skip defers the pane rather than losing it. The page sends the live pane state
(`livebuild.js:ptxPaneVisible`), and every unclear case on either side reads as "shown": only an explicit
`false` skips the compile. In the artifact `ptx_source: null` means no PTX compile ran, and `""` means one
ran and produced nothing. Only phase A's fast view can carry the null, and it is never saved as the
artifact of record. `want_ptx` is a phase-A-only keyword, so the two phases still describe the same
build. The skip saves CPU and a process more than wall time, because on an idle host the cubin compile,
which runs beside it, is the longer of the two.

### The dependency scan

The build memo's key hashes the posted sources and the translation unit's headers, which needs an `nvcc
-M` scan. Two things keep that scan off the critical path:

- **A guaranteed miss does not wait.** Source bytes that match no recorded entry cannot hit, and
  `buildmemo.sources_fingerprint` proves that at once. On a proven miss the scan runs in the background
  (`AsyncDepScan`), and `recompile_prepare.finalize_memo` finishes the key when the build is persisted.
  The phased pipeline joins the same scan, so there is still one `nvcc -M` per request. A byte-identical
  repost still hits, and a dependency written while the scan runs turns the memo off with a reason.
- **The scan is cached across edits** (`depscache.py`). The key carries the main source's
  preprocessor-relevant text (`depscache.preprocessor_digest`: every logical line with a `#`, a trigraph
  or `_Pragma` outside comments and strings), the path, arch, optimisation level, the whole flag vector
  and the identity of the `nvcc` binary, so a body edit leaves it unchanged. Every hit re-reads the
  sha256 of every file the earlier scan named, a fingerprint of the names in every non-system search
  folder, and where each spelled path resolves. `CPATH` and its relatives, `NVCC_PREPEND_FLAGS` or
  `NVCC_APPEND_FLAGS`, an unreadable input, or text the digest cannot account for all mean no cache.
  This closure is the input set of the adoption proof above, so every rule fails toward scanning again.
  `KSCOPE_DEPS_CACHE` sets the entry count, and `0` turns the cache off.

### The build push and the inline artifact

A phase-A reply that carries `build_watch: 1` tells the page that this serve pushes the build's news, so
the page holds one `GET /api/build_watch` open instead of polling `<name>.fast.json`. The worker
announces the whole parts view the moment `_write_fast_view` writes it, and the proof's verdict the
moment the upgrade has collected phase B, before it saves (`serve/build_watch.py`). The announcement
travels up the worker's progress pipe, `op_runner._note_progress` posts it on a board keyed by name and
token, and that wakes the held request. A view answer is the file's own bytes, with headers
`X-KS-Event: view` and `X-KS-Seq`; a verdict is `{event: "verdict", seq, verified, identical,
verify_scope}`; otherwise the answer is `ended`, `gone`, `timeout` or `busy`. The page shows "verified"
from the verdict while the save goes on, but the upgrade reply is still the result of record. The poll
stays as the fallback.

A request with `inline_artifact: true` gets the files it would otherwise fetch as reply fields:
`artifact_json` and `index` on the synchronous or upgrade reply, `fast_view` on the phase-A reply. The
files on disk stay the source of truth, and the page falls back to fetching each field it did not get.

### What the serve guarantees around a parked build

- **Phase A is never the artifact.** It is never `<name>.json`, never in `index.json`, never a version
  snapshot. `recompile_persist.persist_artifact` refuses any artifact with `phase == "unsplit"`.
- **Downstream ops refuse while an upgrade is outstanding.** In that window `<name>.json`, the cubin and
  the patch stack describe the previous build while the panes show the new machine code, so patch, run,
  trace, crossval, compare and project ops get `409 {stage: "upgrade_pending"}`. They are refused, not
  queued, and the check runs again once the op holds its lane. `phased._pending_subjects` reads the real
  subject of each schema, including the `a`/`b` selectors of compare and diff
  (`phased.artifact_of_token`) and project `{id, target}`. A failure to inspect is itself a refusal.
- **The pending flag is a file** (`<workdir>/<name>/.upgrade_pending.json`), because the worker that holds
  the parked build can be recycled or killed at any time, and a marker that outlives its worker fails
  closed. A lost parked build answers `stage: "upgrade_lost"` with `fallback: "recompile"`, and the page
  posts again without `phased`. A token whose build another collect already committed answers 200 with
  `already_landed: true`.
- **One build per name.** A new recompile stops the running phase B (`phased.stop_name`, cancel then
  join) before it touches disk. A build that will not stop within `KSCOPE_BUILD_CANCEL_WAIT_S` is refused
  with `409 {stage: "build_busy", retry: true}`. Cancellation is checkpointed through the build and
  raises `proof_link.BuildCancelled`, so the worst case is one `nvcc`'s wait.
- **A parked build never commits over another process's build.** Two serves can share a workdir. Before
  collecting, the upgrade re-reads phase A's content record (`phased.tree_matches_phase_a`) and checks
  its token against the on-disk marker. If the tree moved, it refuses with `upgrade_lost`.
- **Every other failure of the fast path falls back** to the ordinary synchronous build inside the same
  request, so a recompile never fails because the accelerator was unavailable.

The machine code shown in phase A does not change when the upgrade lands, because phase B proves split
and unsplit identical. What gets finer is the line-info granularity, from nvcc's statements to
sub-expressions, and the part links.

Every phase-A reply carries `phase_a_stages`, the pipeline's own stage breakdown plus the op's
`prepare_ms`, `fast_write_ms` and `op_total_ms`. The upgrade reply carries `eager` and `upgrade_wait_ms`
(0 means the build had already finished when the page asked).

| Variable | Default | What it does |
|---|---|---|
| `KSCOPE_EAGER_PHASE_B` | on | `0` starts phase B only when the upgrade asks |
| `KSCOPE_ADOPT_WAIT_S` | 900 | how long a phase B that started first waits for phase A's cubin before compiling its own |
| `KSCOPE_UPGRADE_WAIT_S` | 3600 | the ceiling on the collector's wait; the real bound is the op timeout |
| `KSCOPE_BUILD_CANCEL_WAIT_S` | 120 | how long a new recompile waits for the running build to stop before refusing |

### The page's half

`livebuild.js:deliverPhaseA` renders phase A and then asks for the upgrade with no user action.
`app_load.js:loadKernel(file, inlineData)` renders the fast bytes under the identity the verified artifact
will take, so phase B's reload is a refresh, not a kernel switch. Three details carry weight:

- the phase-A branch runs before the recompile's "the user switched away" and "the text is stale" exits,
  because either would otherwise keep the phase-A payload as the finished build and never send the
  upgrade;
- the outcome is keyed to the file phase A was painted under, not the file on screen, because the user
  can switch kernels during phase B;
- `loadKernel` skips restoring the active SASS patch for a partial artifact, because the patch stack still
  describes the previous build until phase B resets it.

While phase B runs, the `#equiv` badge reads "verifying" and never a tick, and `body.artifact-partial`
marks the panes whose content will get finer.

## 3. Multi-file recompile (`files` map)

`POST /api/recompile {files: {"main.cu": "...", "kernels.cuh": "..."}, main?, name, arch?}` compiles a
self-contained file set. The serve writes it under `--workdir/<name>/tree/` and uses that tree as the
project root. Violations are a structured 400 with `stage: "request"`:

- `files` is a non-empty object of relative path to content, at most 64 files, inside the 8 MB body cap.
  Absolute paths, drive letters, backslashes, NUL, and `..`, `.` or empty components are refused.
- `main` names the entry file. Omitted, it is inferred only when exactly one `.cu` file was posted.
- `source` and `project_root` cannot be combined with `files`.
- The staging tree is cleared on every `files` post, so the compile is a pure function of the posted set
  and a header dropped from the post fails the compile instead of being found as a stale copy.

The Source pane uses this form for multi-file artifacts: one tab per project file, and the whole set
posted on recompile.

## 4. The unified Source pane

The page has one Source pane, a Monaco editor vendored under `webui/vendor/monaco` (no CDN, no build
step), which is both the source viewer and the live editor. `webui/srcview.js` (`SrcView`) is the editor
core, and `webui/liveedit.js` (`LiveEdit`) is the edit lifecycle.

- **Pristine.** Character-precise part decorations are live, and hovering a sub-expression drives every
  cross-pane join (SASS, split, PTX, bindings, waveform). Until the serve answers `/api/status` the pane
  is read-only.
- **Dirty.** The first real change clears the part decorations, because mappings are claims about the
  exact text. Every other pane gets a "from the last build" chip. Per-tab dots mark files with unposted
  edits.
- **Recompile.** Ctrl or Cmd+Enter, or the recompile button, posts `/api/recompile`. An opt-in "after N s
  idle" row (off by default, delay 0.2 s, at least 0.2 s) builds automatically after the last edit
  (`liveedit.js:armAuto`), and while it is on, the armed step (`run`, `time`, or `perf`, which runs time,
  the Warp timeline and NCU in order) fires after every clean build (`livebuild.js:armedNow`,
  `livearmed.js:runQueue`). Each build and its steps end in one `kscope:loop` event. A build that fires
  mid-word shows its compile error only once the editor has been idle for 0.5 s, and never for text the
  person has typed past (`livebuild.js:holdsAutoFailure`;
  [EDIT_LOOP.md](../../../docs/perf/EDIT_LOOP.md) section 12).
- **Success.** The index and the artifact reload, and decorations rebuild. The verdict is that split and
  unsplit are identical for the edited source, never a comparison with the pre-edit kernel.
- **Failure.** Busy, disabled, timeout and compile errors keep their structured states, and `nvcc`
  diagnostics also become Monaco markers. The face names the file by its own name, not the serve's
  scratch path (`livestatus.js` `shortPaths` and `scratchPaths`).

Unsaved edits and undo stacks survive kernel switches, because models are kept per artifact.

Three switches in the Source pane's header change what the pane paints:

- **SASS heat** tints each sub-expression by how many instructions it produced
  ([SASS_HEAT.md](SASS_HEAT.md)). Span twins, a condition's value part and its `if` wrapper with the
  same source span, are one hover target and pool their counts (`sameSpanParts`).
- **No unroll** is a build option stored in the launch and build record (`build.unroll1`). While it is
  on, every compile of the kernel applies `unroll.force_unroll` (mode `none_all`, and
  `force_unroll_files` for a multi-file artifact) behind the scenes. The transform keeps the line count,
  and `serve/unroll_view.unroll1_restore_view` maps offsets back and restores the user's text before any
  client sees the artifact, so the pragmas never appear in the editable source.
- **Plain lineinfo** shows the original compile's own `-lineinfo` instead of the sub-expression split
  (`app_source.js:plainOverlay`). It is offered only on a verified artifact, because that proof is what
  makes the row-for-row pairing honest.

## 5. Kernel-scoped verify and salvage

On a translation unit with many kernels, the whole-unit identity proof is slow, and a divergence in any
kernel drags the build through salvage. A request can scope the proof with `split: {verify_kernels:
[SYMBOL, ...]}`: only those kernels' instruction text, encodings and per-kernel ELF sections are compared,
and the control compile that proves the unit-global sections is skipped. A scoped `verified: true` is a
weaker claim, so the artifact records `verify_scope` (`"all"` or the symbol list), the note says which
kernels are unverified, and the editor's tick says "this function". A scoped symbol that matches nothing
fails the verdict. The page sends the kernel it shows by default on multi-kernel sources, and the
"Verify all functions" checkbox in the compiler tab restores the whole-unit proof. The CLI form is
`lineinfo-split verify --kernel SYM` (repeatable).

When the all-split tree diverges, the build proves the tree that keeps every statement of a rewrite class
whole beside one wave of fast trials (`split_search.py`), so a verified split appears after at most two
serial compiles. A background refine (`verify_salvage.refine_split`, started by `serve/split_refine.py`
after the build publishes) then narrows the set of statements kept whole, and its group search
(`verify_salvage._group_rescue`) tries prefixes of a failing group so interacting statements do not
block the rest. Three caches make repeated salvage cheap: the transform cache within one build
(`xf_cache`), the remembered whole set carried across an edit by aligning statement signatures
(`stmt_sigs`, `split_search.remap_aligned`), and the per-statement transforms carried to the next build
for content-identical statements (`harvest_xf_reuse`). Every published tree is still fully proved.

A new edit's recompile cancels a running phase B: `nvtools.compile_cubin(cancel=...)` kills the whole
`nvcc` process group, and verify checks for a cancel after each compile pair, the disassembly wave and
each batch of fast trials. Every host `nvcc` runs with `--time`, and the stage ledger folds that into
`nvcc:preproc`, `nvcc:cicc` and `nvcc:ptxas` rows. `POST /api/compile_advisor`
(`serve/compile_advisor.py`) runs one extra compile of the stored source with
`--fdevice-time-trace` and `--time`, then `ctadvisor`, and the Source pane's "compile time" button shows
the result and can open the trace in Perfetto.

## 6. Value traces

A value trace launches its kernel the same way a run does. `/api/trace` reads and writes the per-kernel
launch store that `/api/sassrun` keeps (keys `grid`, `block`, `shmem`, `args`, `input`, `dims`). Explicit
request keys win, `stored_launch: false` bypasses the store for reading and writing, and a write merges
over the existing entry. One key names a kernel whichever spelling wrote it (`launch_spec_key`). A trace
does not inherit `input`, because the fill decides the trace's input identity, and it does not store a
`shmem` above `/api/sassrun`'s 48 KiB cap.

With nothing stored, the tracer builds the launch from the signature: grid 1x1x1, block 32x1x1, integer
scalars set to the thread count, and buffers of `max(4096, threads)` elements. That suits element-wise
kernels and faults others, so a kernel that subscripts with `threadIdx.y` or `threadIdx.z` and declares a
2-D static `__shared__` tile is refused under a defaulted 1-D block (`stage: "request"`,
`kernels_needing_block`), as is an `extern __shared__` kernel launched with `shmem` 0. Both checks read
only the kernel's own text (`run.kernel_region`), so a declaration in a helper or behind a macro can be
missed. When a launch faults anyway, the reply carries the effective launch and a hint naming the knobs.
Per-kernel overrides (`args`, `input`, `dims`) on a whole multi-kernel file are refused, and an empty
`{}` override counts as absent.

A `tindex.json` row names its kernel twice: `kernel` is what the op was asked to trace, and `symbol` is
the exact cubin symbol the tracer stamped. The viewer keys functions by cubin symbol, so
`app_traces.js:traceMatchTier` trusts `symbol` first, then a symbol-less row whose `kernel` equals the
function, and last a demangled base name, accepted only when no other function claims the row
(`rowFunc`), because template instantiations share a base name. A row that names another artifact is
never painted on the artifact on screen; it is offered as a link instead. The cross-version diff
(`/api/compare`) attaches traces by version alone.

A trace record's `iter` is the lane's own firing count for that sub-expression, so divergent loop exits
show as one instance with a "N waves" chip instead of invented iterations. Older stored traces are
normalized on load by one rule in two copies (`trace.normalize_lane_iters` and
`Waveform.normalizeLaneIters`), and `lane_iters: true` marks a normalized trace.

A hung trace comes back as a partial trace through KernelBox's salvage: the server reads the probe
buffer while the kernel still runs, then kills the worker and reads it once more. The reply has `status`
1, `deadlock` true, the frontier where every thread stopped, and `hang.verdict` `livelock` when the probe
still changed between reads or `deadlock` when it did not ([HANG_DEBUGGING.md](HANG_DEBUGGING.md)).

## 7. Contracts

### Errors are structured, never a stack trace

Every failure is JSON `{ok: false, stage, code, error}` under its status code. Common stages are
`request` (400, 413, 415), `disabled` (403, `--no-allow-run`), `busy` (409), `compile`, `pipeline`,
`trace`, `internal` and `timeout` (504). A compile failure is HTTP 200 with `ok: false`, because the API
call worked and the compiler rejected the source; `stderr` carries the compiler output, with each named
line shown as the person posted it (`requote.py`). The traceback of an unexpected exception stays in the
op log (`/api/status`).

### Timeouts and the kill path

Ops run in per-kernel lanes with hard timeouts ([CONCURRENCY.md](CONCURRENCY.md), and
[KBOX_BOUNDARY.md](KBOX_BOUNDARY.md) for the exec ops). On expiry the worker is killed, and two
resources that leave the worker's control are handled on that path:

- **The PTX compile runs in its own process group**, so a build can cancel the whole compiler tree. That
  also means killing the worker's group does not reach it. The PTX job writes its group id into its
  private `kscope-ptx-<pid>-<uuid>` folder at spawn, and after the worker is down the serve finds those
  records for that worker only (`ptxjob.ptx_orphan_records`) and signals a group only when something
  alive both names that folder and is in that session, because a group id is a small recycled number.
  The 504 carries `killed_ptx_groups` and `kill_incomplete`, which means a compile of this workdir may
  still be running and the serve could not prove otherwise.
- **The source tree is keyed by name, not by build.** `items/buildlock.build_lock(workdir, name)` is a
  blocking `flock` held across the materialize, the build, the persist and the memo record, so two serves
  on one workdir cannot interleave. It is best effort (a filesystem without `flock` degrades) and says so
  in `build_lock` on the reply. A phased build is parked across two ops with the lock released between
  them, which is why the upgrade re-checks its token and the tree's content before it commits.

### Security

- `/api/recompile` runs `nvcc` on whatever is posted, and a trace runs that code on the GPU. Every
  compile of posted code gets an allowlisted environment (`core/rsi_core/proc.py:tool_env`). Posted
  source is refused before any tool reads it when it holds an `#embed`, a computed `#include`, or an
  `#include` of an absolute or tree-escaping path (`include_guard.py`).
- A public serve, one that binds beyond loopback or is started with `KSCOPE_PUBLIC=1`, runs the tools its
  ops start under the Landlock and seccomp sandbox (`toolbox.py`) and refuses to start when the host
  cannot provide it. A loopback serve that is not told it is public leaves the sandbox off unless
  `KSCOPE_TOOL_SANDBOX=1` is set, and says so at start. CUDA Explorer's own programs, such as the `sass`
  engine and `cuda-edit`, run outside the sandbox.
- The default bind is `127.0.0.1`. On a host you do not fully trust, keep it, or add `--no-allow-run`,
  which makes the compile and run verbs answer 403 `disabled`.
- The serve writes only under `--workdir` (default `work/serve/`) and the data folder. It clears
  `<workdir>/<name>/tree/` before each `files` post, after checking it for planted symlinks, and writes
  each file through a symlink-free walk and an `O_NOFOLLOW` open. `name` is capped at 128 characters and
  reduced to `[A-Za-z0-9_-]`. `index.json` and `tindex.json` are merged, not overwritten.
- API POSTs need `Content-Type: application/json`, and the serve sends no CORS headers. Browsers then
  preflight and block cross-origin JSON posts, so a web page open in the operator's browser cannot post
  code to `localhost:8321`. Do not add CORS.

## 8. UI load discipline

### Reselect is a no-op

The kernel picker's change handler skips a file that is already the newest requested load
(`loadTarget`, unless the last load failed). Without that, reselecting the artifact the page loaded at
boot queued a second `loadKernel`, whose late continuation replaced an open editor draft. Forced reloads
after a recompile go through `AppLive.reloadKernel` and are unaffected.

`sassedit.js:refreshPatches` rebuilds the pane only when the fetched patch payload changed, and it takes
a monotonic generation token (`PGEN`). Each refresh claims a new generation and installs its response
only while it is still the newest, and every local history change (apply, undo, redo, activate,
`setKernel`) bumps the generation, so a late `/api/patches` response cannot bring back an older stack.
The serve answers requests on separate threads, so responses can arrive out of order.
