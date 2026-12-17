# The experiment tree

History is kept as a branch-preserving tree. Each node carries bench data, a profile summary and a
correctness verdict, and you can go back to any node. The tree has two constraints: the browser must not
leak memory however long the page stays open, and the durable copy of history is the server's store, not
the browser.

- Server: `src/lineinfo_split/serve/exptree.py` (`POST /api/exp_tree`, hermetic).
- Client: `webui/history.js` (the global `HistoryPane`), the **history** pane in the bottom dock, hidden by
  default. Its selector folds the experiments, runs and journal projections into one pane; `experiments`
  lists every kernel with the one on screen lit, and "only <kernel>" narrows it.
- Store: one `event` item per event in the item store, shown by the view `<data_dir>/xindex.json`
  (`lineinfo-split/xindex@1`, the newest 2,000). Each actor's position per artifact is that artifact's
  `actors` head.

This page covers the tree, going back (checkout, undo, bookmarks), version names and retention. The
module map for history is in [AGENT_REFERENCE.md](AGENT_REFERENCE.md), "serve guide".

## 1. A node is an event, not a version

The version catalog is content-addressed, and is right to be: `versions.py` derives a version id by hashing
the artifact's `hashes`, so two identical rebuilds are one version. History does not work that way. Going
back to an old node and rebuilding the same text is a distinct experiment that happens to land on the same
bytes, and if history collapsed the two, branching off an old node would be impossible to represent.

So the store records experiment events that reference a version id, and several events may reference one
version. Making the version catalog branch instead was rejected, because compare, capture, the ref pin and
memo replay all depend on "the same bytes are the same version".

## 2. The parent edge: source lineage

A cubin-derived version (an edit or a reschedule) has `lineage.parent_id`, but a source recompile gets a
fresh content-addressed id with no parent. The tree's edges therefore come from recording, for each new
event, the version the user was working from when the op was issued. Two places record it, for two
lifetimes:

| Where | What it records | Lifetime |
|---|---|---|
| the event's `parent_event_id` and `parent_version_id` | the parent of this experiment, which differs every time an old node is rebuilt | the event log (the newest 2,000) |
| the version descriptor's `origin.parent_version_id` | where these bytes were first reached from | the immutable catalog, for good |

`serve/recompile_persist.py:origin_block` writes `origin` just before `snapshot_version`, which moves the
`<name>.json` alias. `origin` never takes part in the version id (the base id hashes `hashes` alone, and a
derived id hashes the base id and the lineage), and on deduplication the first writer's block is kept, which
is why the per-event parent lives elsewhere.

### Where the parent comes from, in order

The dispatcher calls `exptree.pre_op_base` while it still holds the op's lock and before the op runs, then
`exptree.record_from_op` afterwards. Both are advisory at the tail, so a failure there never fails the op,
while the event item's publish fails closed.

1. **`head`**: the requesting actor's own head for the artifact (`items/actor_refs.py`), the node that this
   principal last created or explicitly checked out. Another principal's ops never move it. This is the only
   source that survives clicking back to an old node.
2. **`alias`**: the pre-op `<name>.json` version. It is right in the linear case and labelled, so the UI can
   say that the edge was inferred rather than told.
3. **Nothing**: the node is a root. A parent is never invented.

The head advances only when the op advanced the artifact. A focus build (`pinned: false`) writes none of
`<name>.json`, `<name>.cubin`, the index row, the `current:<name>` alias or the patch stack, so the user is
still standing on the pinned node. Moving the head onto the focus build would make the next full recompile
a child of a build outside the pinned line, a wrong parent, which is worse than an absent one. The focus node
is still recorded, hanging off wherever it was made from.

### Selecting a node is a declared branch point, not a restore

`exp_tree {name, select}` moves the head. It does not restore the artifact, source, cubin or patch stack;
making an earlier state the working copy is **Work from here** (section 4.1), a separate verb. So after
selecting an old node, the state the next op consumes may still be the newer one. A head set this way is
reported as `parent_source: "checkout"`, a declared branch point drawn with its own `declared` chip, and is
upgraded to a plain `"head"` only when the pre-op `<name>.json` alias really is that node's version. The
reply says `restores_state: false` in words.

### A recorded edge is never re-derived

If an event recorded `parent_event_id` and that node is outside the response (filtered out, or aged off the
log), the edge reports `"missing"`. It is never re-pointed at the newest event that references the parent
version, because with identical rebuilds that is a different experiment. `roots` lists only nodes that
assert no ancestor, and a node whose parent is real but unreachable is listed under `orphans`.

## 3. Versions with no event

Nothing is written back into an existing catalog. At query time the forest is the union of every recorded
event and one synthesized node per catalog version that no event references. A synthesized node's parent is
only what its own descriptor asserts (`origin.parent_version_id`, `lineage.parent_id` or the older
`lineage.base_version_id`), and a version that asserts none is a root. That is why the UI draws a forest.

| `parent_inferred` | Meaning |
|---|---|
| `null` | the op recorded this edge itself |
| `"version"` | attached to the newest event at or before this node that referenced the parent version |
| `"descriptor"` | attached to a synthesized node through the descriptor's own claim |
| `"missing"` | the parent is real but outside this response, which is not a root |
| `"cycle-broken"` | an edge was cut so that a walk terminates (reachable only from a hand-edited or imported log) |

Nodes sort by `(t, seq, id)` (`exptree._sortkey`, mirrored by `byT` in `history.js`). `t` is whole seconds
and a memo hit takes about 28 ms, so several recompiles inside one second are ordinary, and an event id is
random, so `seq`, an insertion counter assigned under the lock that appends the event, keeps them in order.
Synthesized version nodes carry `seq: 0` and sort by `created_at` within their second.

## 4. Going back

There is no server-wide restore. The way back for one target is to look at a state, then **Work from here**,
which moves the target's heads to an older version. The event log is a record of what happened, never state
that going back rewinds.

### 4.1 Work from here: `checkout`

`POST /api/checkout {name, version_id, expect}` (`serve/checkout_ops.py`) makes an earlier state of a
single-file target the working copy; a project or multi-file target is refused by name. `expect` is the
working state the caller shows (`{version, patch_version}`), and any other state refuses 409
`expect_mismatch`, naming who last moved the target and when. When another actor made the target's newest
event after the caller's own last one, an MCP refusal on the target carries `working_changed {actor,
created_at, op, version_id, note}` (`serve/mcp_binding.py:_working_changed`), so an agent learns from the
refusal itself that a person rebuilt its kernel. Only a `human:*` principal moves a person's working copy,
and an anonymous caller is refused `person_only`.

How a checkout runs:

1. It writes a marker `<workdir>/<name>/.checkout/<id>/` naming the previous working state, with a copy of
   `patches.json`.
2. It builds the state's base from its frozen source under the target's build lock, which it holds for the
   whole op and takes without blocking (a build elsewhere refuses `build_busy`). It posts the state's arch,
   nvcc flags, recorded defines and lineinfo mode, and never touches plans, `launch_spec.json` or ktime
   marks. The result is checked against the base version's cubin sha256. A base already on disk is not
   rebuilt (`rebuilt: false`).
3. A SASS-patch state's record and ancestry are re-adopted from the live `patches.json`, or else from the
   `patch.json` its version item kept, a missing `.pN.cubin` is restored from the version item's frozen
   cubin once its hash matches, and the patch is activated and checked.
4. The marker goes, and the reply's `version_id` makes the dispatcher record a `checkout` event on the
   person's head.

**Work from its source.** When the state's source no longer rebuilds to its machine code (another nvcc
release, other build settings, or a memo miss with other bytes), the checkout does not refuse: the rebuild is
the new working state. The reply says so with `exact: false, rebuilt_from_source: true, from_state,
differs: {n, by_function}, toolchain: {then, now}` and one line, such as "Rebuilt from this state's source;
machine code differs from the original build (toolchain changed): N instructions differ in <function>; the
original stays viewable in look mode." Inline SASS re-applies by itself, while a text edit, reschedule or
CompileIQ patch is not re-applied, and the line says so. No old verification moves to new bytes. The one
refusal of a state itself is a missing source (`no_source`).

**Undo** sends `via: "undo"`: the previous state comes back from its frozen bytes, never from a rebuild that
could drift, with its SASS patch re-adopted.

**A failure after the marker rolls back.** The previous base is put back from its frozen version (its source
written, its artifact and cubin republished as a memo hit would be), then the saved `patches.json`, then the
previous patch is activated and checked. The reply is 409 with `nothing_changed: true` and "Nothing changed:
<reason>". If the rollback itself fails, the marker stays and the dispatcher refuses builds, applies, runs
and checkouts of the target with 409 `checkout_incomplete`, also across a restart, until
`POST /api/checkout_repair {name, id}` runs the rollback again.

**A patch that a rebuild retired.** A build retires the patch records of the build it replaces but never
reuses a patch id, and the version each patch made keeps its alias `patch:<name>:p<id>`. A run, ktime or SASS
read that names such an id refuses `unknown_patch` with `retired {patch_id, version_id}` and a hint naming
`run {version_id}` and `checkout {name, version_id}` (`serve/patches.py:unknown_patch_refusal`).

**An agent's own copy** (`serve/agent_copy.py`). An `agent:<id>` principal's checkout lands on
`<name>--agent-<id>`, one reused copy per agent per target, and never touches `<name>`. Ownership is a marker,
never the name: the serve writes `<workdir>/<copy>/agent_copy.json {schema, owner, copy_of}` first when it
makes the copy. A new target may not take a `--agent-` name (`reserved_name`), and a copy name that exists
without this agent's marker refuses 409 `copy_name_taken`. Once an agent has a copy of a target, its write
ops on the target refuse 409 `use_your_copy` naming the copy, before any side effect, while reads and
previews pass. A first copy takes the target's TOML launch plans, its reference pin and that pin's acceptance
predicate (`checkout_ops._carry_into_copy`). History draws a copy under the person's target, folded into one
row, and the picker leaves copies out unless one is on screen. A person brings an agent's work back with
Work from here on the copy's state, from the person's own target; it comes back as its source, because a
cubin embeds the absolute path of its source file, so a SASS edit made on the copy is not re-applied.

**An agent's own target.** A target an agent made itself carries `<workdir>/<name>/agent_own.json` (written
by `agent_copy.note_made` under the build lock). That agent's checkout and reset of it land in place. Any
other principal's write to the target drops the claim, after which the agent gets a copy as for any person's
target. Reads and previews leave the claim.

**Each state keeps its launch plan.** A plan file is keyed by target, function and plan name, so one plan
serves every version of a function. A scratch kernel's `<workdir>/<name>/plan_versions.json`
(`serve/plan_versions.py`) therefore records, per plan, a row for each save and for each new state an op
leaves, with the plan's text (up to 16 KiB) and its launch (`grid`, `block`, `shmem`, `cluster`, `dims`).
Work from here and reset bring a state's plan back where its launch differs from the plan in force
(`plans_back`). A run, ktime, profile, SASS trace or CUDA trace of a state under a plan whose launch differs
from the one it was made under replies with `launch_plan_mismatch` and the keys that differ, run lists mark
such a run `plan_differs`, and History shows an "other plan" mark. A request that names its own launch is
judged by that launch, and a sweep, which runs named shapes, does not check.

### 4.2 Undo and redo: `undo_list`

`serve/undo_list.py` keeps one list per (person, target) in the target's `positions` head (kind `undo`):
`{entries: [{state, label, t, patch_id?, was?}], cursor, tips}`, at most 100 entries. The dispatcher writes
it around every op that can move a working copy (the `exptree.TREE_OPS`, `patch_history` and
`compileiq_apply`), for the request's own principal.

- A **step** (an op of yours that changed the state) pushes the new state, cutting the entries after the
  cursor (the newest 10 cut states stay as `tips`). The reply carries `undo: {pushed, cursor, cut?}`. The
  first step on an empty list also records where you started, and an op that left the state as it was
  pushes nothing. A state picked by name (`checkout` without `via`, `reset`, or activating a patch from the
  list) is always a step of its own.
- An **arrow** pushes nothing: `checkout {via: "undo"|"redo"}` and `patch_history {op: "activate", via,
  expect}` move the cursor to the nearest entry holding the state they asked for. An arrow is exact or
  refused: `checkout {via}` answers 409 `not_exact` when the state's frozen bytes cannot be put back. A
  project target has no frozen bytes, so its arrow builds the state's files (`serve/reset_ops.py`).
- The state recorded is the one the op's own reply names, never a re-read of the working copy afterwards.
  The page saves the SASS editor's unapplied text as a draft of the state it leaves, and offers it again on
  arrival.

### 4.3 History for an agent: `state` and `diff`

`serve/history_ops.py` gives an agent what the History pane shows, in two hermetic reads. `state {name, at?,
limit?}` lists the target's states newest first, each with its label, kind, time, parent, whether it is the
working state, and its run counts, plus who last moved the target and the caller's undo position. `diff`
compares two states.

### 4.4 Bookmarks

A person stars a state with ☆/★, on the state bar or on a state row of History, and may name it. Bookmarks
appear as a group in the B chip's menu, where a click compares with that state. A target can also carry
shared bookmarks under the actor `system:shared` (`marks.SHARED_ACTOR`), which everyone sees after their
own and only code writes. Bookmarked states are protected from retention (section 4.7).

### 4.5 Version names

A version id (`v_` and 24 hex digits) reads on the page as its shortest prefix that is unique among every
version id the page knows, and never fewer than 4 hex digits after `v_`, which is git's short-hash rule. The
scope is the whole version view, because the server resolves a bare id with no project context.
`webui/vname.js` (`KVName`) computes the names, and every agent-facing reply and stored record keeps the full
id.

### 4.6 Merging build-only entries

`serve/history_merge.py` folds a plain source build (`recompile`, `recompile_upgrade`, `project_build`,
`project_build_upgrade`) of a known principal into the newest build-only entry when it lands within N
minutes of that entry's first build, instead of adding an entry per build. N is the setting
`history_merge_builds_min` (default 2, 0 for never), with the operator override `KSCOPE_HISTORY_MERGE_MIN`.
The window is fixed from the entry's first build.

### 4.7 Version retention

`src/lineinfo_split/retention.py` (its op is `serve/retention.py`) is the only code besides
`artifact_delete` that deletes version bytes. Per target it keeps everything younger than `keep_all_hours`,
then at most one state per tier window (`thin`, by default one a day: a protected state, else the newest
measured one, else the newest), then deletes the oldest unprotected states past the target, project and
global caps (count and GiB). An unprotected version that stays past the keep-all window is kept slim: its
source, build settings and cubin stay, and Work from here builds its artifact again. Protected versions never
go: working states and live patch trees, every bookmark, the reference pin, what live runs, stored results,
evidence, traces, comparisons, bench ledgers and drafts name, each person's undo list near its cursor, the
lineage bases of all of those, and tutorial priors.

### 4.8 Bytes a kernel already holds save no version

Every patch maker (the SASS text edit, an inline SASS apply, a KernelBox reschedule and CompileIQ) records
its cubin through `serve/patches.py:_record_prebuilt_patch`, which asks `_state_with_bytes` whether the
kernel already holds those exact bytes. So undo and redo in the SASS editor, whose idle apply sends each text
back, do not add a version at every press. In order:

1. The compile's own bytes are patch 0, the build's own version.
2. A retained patch's bytes are that patch again, which is activated without touching its record, id or
   version.
3. Bytes that only a version still holds, because a build emptied the patch history since, become a new
   patch whose record names that version, under its own `patch:<name>:p<id>` alias, provided the version is
   this kernel's own and stands on today's build.

## 5. Where each payload comes from

| Payload | Source | Join key |
|---|---|---|
| bench | `<workdir>/<name>/bench_ledger.json` (`serve/ledger_ops.py`), the ledger that `sassrun` writes | `cubin_sha256` |
| profile summary | `rindex.json` rows of kind `"profile"` (`serve/profile_ops.py`), field `ncu_summary`, limited to the worker's `METRIC_SUMMARY_MAP` names | `cubin_sha256` |
| correctness verdict | `rindex.json` rows of kind `"sassrun"` in compare mode, field `acceptance`, written by `serve/run/` from `acceptance.evaluate` ([ACCEPTANCE.md](ACCEPTANCE.md)) | `cubin_sha256` |

No measurement is ever taken again here; the tree only reads.

## 6. The API

`POST /api/exp_tree` is hermetic, so it is available under `--no-allow-run`. With `select` it moves only the
requesting actor's own head.

```
{}                          -> every artifact's forest
{name}                      -> one artifact's forest
{name, select: "<node id>"} -> select that node (the next experiment on
                               that artifact branches from it) + the forest
{limit}                     -> newest-N events (default 400, max 2000)
```

`limit` bounds events. Synthesized version nodes are bounded separately (`MAX_SYNTHETIC`, 500), because
they are the forest's oldest roots and a busy event log must not hide them, and `counts.truncated_events` and
`counts.truncated_versions` report each. Each node carries `version_id`, `label`, `created_at` and `t`,
`parent`, `parent_inferred`, `arch`, `focus` and the three payloads inline. `heads` names the node the
requesting actor stands on per artifact, `refs` lists every actor's positions, `actor` echoes the resolved
principal, and `roots` lists the forest's roots. `select` on an unknown id is a 404, so a stale id never
reads as "you moved".

Server-side bounds: `MAX_EVENTS` (2,000 stored, newest kept), `MAX_LIMIT` (2,000 per response),
`MAX_RINDEX_SCAN` (4,000 newest run rows), `MAX_LEDGERS` (24 artifacts), `MAX_SYNTHETIC` (500),
`MAX_JSON_BYTES` (64 MB per catalog), `MAX_LEDGER_BYTES` (8 MB per ledger) and `MAX_LEDGER_TOTAL_BYTES`
(48 MB per request). Every read goes through `_read_json`, which opens with `O_NOFOLLOW`, applies its
ceiling to the open descriptor (`fstat` and a bounded read, not a size check beforehand) and refuses a
non-regular file. Artifact names that reach a path join come from data on disk, so `_safe_artifact_dir`
validates them against the write-side alphabet and requires the directory to resolve inside the work dir.
Refused names are reported in `notes.unsafe_names`.

## 7. The browser's memory bounds

| Bound | Value | Mechanism |
|---|---|---|
| records in JavaScript | `MAX_NODES` 1500 | `mergeNodes` sheds the oldest on every merge |
| DOM rows | `MAX_ROWS` 300 `<tr>` in total | `layout()` slices the newest N before any HTML is built, and expanded detail rows count against the same budget |
| expanded rows | `MAX_OPEN` 20, first in first out | each one is a second `<tr>` and a JSON dump |
| per-record size | a fixed key set | `normalizeNode` clamps strings and allows only listed numeric keys, so the server cannot put an unbounded blob in memory |
| long-lived listeners | 3, constant | delegated listeners on containers that outlive every row; the pane's chrome is built once at mount, and `render()` replaces only the table |
| expanded-id set | at most the rows on screen | pruned to the visible ids on every paint |

## 8. Persistence

The store is the durable copy. It records every event, so history survives a reload, a server restart and a
change of browser with nothing kept in the browser. The pane holds only what the last `/api/exp_tree` answer
gave it, bounded as in section 7. There is no export or import; to back history up, back up the data dir's
store.

## 9. Known limits

- An event is recorded only for ops that create or advance a version (`exptree.TREE_OPS`: recompiles, `kernel_new`, `import_binary`, checkouts and resets, SASS text edits,
  inline SASS applies, reschedules and project builds). A trace, run or
  profile measures an existing version and is a node's payload, never a new node.
- The head is kept on the server per (actor, artifact). Two browsers signed in as the same principal share
  it, so a second tab of yours can still move your branch point. A different principal, such as an agent on
  its MCP token, moves only its own head.
- A node whose version has fallen out of the catalog is flagged `version_missing` and cannot be checked out.
