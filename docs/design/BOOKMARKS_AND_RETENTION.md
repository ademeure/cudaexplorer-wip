# Bookmarks, reset and version retention in KernelScope

Status: built. Paths below are in `studio/kernelscope/src/lineinfo_split/` unless they say otherwise.

A person can put any kernel back to a bookmarked state in one action (`reset`), a tutorial example included, instead
of digging through History. Versions do not pile up without bound, because a background pass (version retention)
keeps recent work whole, thins older bursts to one version a day, caps the rest by count and bytes, and keeps what
stays slim. Anything a person or an agent marked, measured or stands on is never removed.

The code is `marks.py` (the shared bookmark list layer), `serve/bookmarks.py` (the `bookmark` op and the stars a reset
leaves), `serve/reset_ops.py` (the `reset` op), `retention.py` (the policy, the plan, the deletion and slimming
passes and the log), `serve/retention.py` (the `retention` op), `serve/server.py:_retention_loop` (the background
run) and `studio/kernelscope/webui/retention.js` (the settings group).

## 1. What a version is

A version is an immutable, content-addressed snapshot `v_<24 hex>`, stored as a `version` item of one kernel
(`versions.py`, and [ITEM_STORE.md](ITEM_STORE.md) for items in general). Its descriptor names its resources, chiefly
the artifact (the source, the SASS rows, the line maps and the analyses, which is the large part) and the cubin.
Every reader finds those files through `versions.resource_path`. Building identical bytes again gives the same id, so
going back to an old state adds a History step, not a new version.

A version item is one kernel's instance of a content id. So each instance is judged by its own kernel's policy and
protected by what names it, and one kernel's policy never removes another kernel's instance (`retention.py:_resolver`).

## 2. Bookmarks

A bookmark is a star on one state of one target, with an optional label of at most 80 characters (`marks.MAX_LABEL`).
It is kept per person and target in the target's `positions` head, at most 100 per person and target
(`marks.MAX_MARKS`), and it goes with the target when the target is removed. The page reads bookmarks with
`undo_list`, an agent with `state`, and `bookmark {name, state, label?, remove?, rename?}` sets or removes one.

Shared bookmarks sit under the actor `system:shared` (`marks.SHARED_ACTOR`). Every person sees them beside their own,
marked `shared: true`, and only code writes them, so a person cannot remove or rename one. A tutorial's `original` is
the one shared bookmark today, marked `protected: true`.

Every bookmark protects its state from retention, whether it is a person's, an agent's or a shared one, and it keeps
that state's runs and traces as a pinned run's are kept (`items/run_items.py:protected_run_ids`). The cap of 100 per
target bounds how much this can pin.

## 3. Reset to a bookmark

`reset {name, to, expect?, file?}` makes a bookmarked state the working copy of a kernel in one call. `to` is
`"original"`, a bookmark's label (the person's own or a shared one, matched exactly, and two marks with that label
refuse as `ambiguous_bookmark` and list both), or a state id, of which `v_` and its first four or more hex digits are
enough.

A reset never destroys anything, for three reasons:

- It is a new History step on top of what was there, and the dispatcher pushes an undo step, so the undo arrow goes
  straight back. Because the catalog is content-addressed, landing on the same bytes reuses the state's id, so the
  reset state is provably the bookmarked one.
- Before it moves, the state being left is starred for the person as `before reset MM-DD`
  (`bookmarks.star_before_reset`), with the time of day added when that label is taken (`marks._free_label`). No star
  is added when someone already starred that state or a shared bookmark holds it. When the person's list is full, the
  oldest `before reset` star makes room. When all 100 are stars the person set, none of them goes, and the reply says
  the state left is not bookmarked. So hand-edited text stays one click away, and retention never takes it.
- A failure rolls back and changes nothing.

### Single-file kernels

For a single-file kernel (every scratch kernel and every tutorial), a reset is `checkout` ("Work from here") with the
target resolved from the bookmark. The frozen bytes come back exactly, or the source is rebuilt and the reply says
what differs, and a SASS-patch state's patch is adopted again. A person's reset moves their working copy, while an
agent's lands on its own copy, as every agent checkout does (`serve/agent_copy.py:landing`).

### Project targets

A version of a project target (`<project>__<target>`) holds the text of every file its build read
(`artifact.files[].orig_source`). Resetting it writes the files that differ back into the project document through
`project_build`'s write-back and builds the target (`reset_ops.py:_reset_project`). Files the bookmarked build did not
read stay as they are. A shared header it read comes back too, so another target that reads it builds against the
bookmarked text next time. `reset {name, to, file}` puts back one file the same way and leaves the rest.

Text the document holds that no build of this target holds, such as a saved edit that never built, is first saved as
a draft on the state the person stands on, and the reply names it. A build that refuses or raises after the
write-back puts the old text back through the same write-back. If the project cannot be read back after a raise, the
reply says the reset may have stopped part way (`rollback_error`) and the draft stays.

A project reset refuses in these cases, each with its own code:

| Case | Code | Why |
|---|---|---|
| The bookmarked build read a file the project no longer has | `project_file_gone` | a reset never brings back a deleted file |
| The state is a SASS-patch state | `project_patch_state` | a reset puts back source; pick the source build it was made on |
| The target stands on a SASS patch | `project_patch_active` | the build would drop the patch with no way back |
| The caller is an agent | `project_person_only` | the project's files have no agent copy |
| `file` names a file the state's build did not read | `not_in_state` | |

Work from here on a project target (`checkout {name, version_id, expect}`, and the undo and redo arrows) runs the
same write-back and build with the same refusals, as `_reset_project(mode="checkout")`. It is a checkout, not a
reset, so it needs `expect`, stars nothing, and names the files it wrote in `project_write`.

### The tutorial "original"

- At install and upgrade, the tutorial offer marks the state it left as the shared, protected bookmark `original`
  (`tutorial.py:mark_original`, which calls `marks.set_original`). For a tutorial with inline SASS that is the patched
  working state. The `__ref` twin gets its own.
- On upgrade, the new build takes `original`, and the previous one is relabelled `shipped until MM-DD` and stays
  shared, so the older text is still one click away.
- A tutorial installed before marks existed has none. `reset {to: "original"}` then finds the newest held state built
  from the current shipped source (its `source_sha256` matches the bundle's, `reset_ops.py:_shipped_state`), marks it
  and uses it. If no such state exists, the reset builds the shipped tutorial again as a new step and marks the
  result. Only a person's reset of their own target does that rebuild, and other callers get `original_needs_person`.
- A tutorial is its source plus its launch plans, so a reset to `original` also puts back the shipped plans, build
  settings and reference twin where they differ (`reset_ops.py:_restore_shipped`). One that cannot be put back is a
  warning in the reply. Other resets leave plans alone, as checkout does.
- The offer upgrades only an unedited tutorial (`tutorial_bundle.py:upgrade_check`). After a reset to original the
  source is the shipped text again, so the next release's upgrade applies. The offer's own `restore`
  (`tutorial.py:restore`, which puts back the version an upgrade replaced) is the reverse direction and never moves a
  bookmark.

### Where to find it

| Surface | Action |
|---|---|
| Web page | the state bar's "Bookmarks · reset to" rows (`webui/statebar.js:resetRows`): one per bookmark, yours and the shared ones, an "original" row on a tutorial, and a "reset file" row for one file of a project target |
| MCP | `reset {name, to}`, and `state` and `undo_list` list the shared bookmarks |
| CLI | `lineinfo-split reset NAME --to original\|LABEL\|v_... [--file PATH] [--url URL]`, which posts to a running serve |

## 4. Retention

### What goes and what stays

A version that goes is removed whole (`items.remove`), and a `thinned` item of its kernel records its log row (id,
target, project, label, created time, bytes, reason, the run and who ran it) and the version's descriptor
(`retention.py:_remove_logged`). So History counts the kernel's thinned states without listing them
(`serve/history_ops.py`, the `thinned` count of the `state` op), and checking out a thinned state refuses with code
`thinned`, saying when and why (`serve/checkout_ops.py:_missing`). Building the same bytes again publishes the
version again.

Each target's protected set never goes (`retention.py:protection`):

1. what the heads name: the working state, every alias a version goes by, and the reference pin (`ref_config`);
2. every bookmark, whoever set it;
3. each person's undo list near its cursor, which is the cursor's entry, the 10 before it (`UNDO_NEAR`), every entry
   after it, and the tips a branch cut kept;
4. the tutorial prior the offer recorded;
5. what the kernels' own files name: their patch trees (`patches.json`), bench ledgers (`bench_ledger.json`) and
   drafts;
6. what captures (traces) and comparisons name;
7. the versions of a run whose results are still stored, or that carries evidence such as an acceptance or a review;
8. every version of a kernel that a queued or running run job holds, because a pending run's record names its target
   and not always the version it measures;
9. the lineage bases of all of the above, transitively, because putting a derived state back rebuilds its base
   first;
10. everything younger than the keep-all window, which no cap takes either.

### How the plan decides

`retention.plan` is the dry run. For each target, oldest first:

1. Everything younger than `keep_all_hours` stays.
2. Thinning by age: each tier says "older than A, keep at most one per B". In each window a protected state already
   satisfies the tier. Otherwise the newest measured state (one a run measured) stays, and otherwise the newest state.
3. Caps per target, per project (the sum of its targets) and for the whole server, by count and by bytes. Past a cap,
   the oldest unprotected kept versions go until it fits. Protected, recent and base versions never go, so when they
   alone exceed a cap the report says by how much (`over_cap`).
4. Every unprotected version past the keep-all window that stays is kept slim, if it qualifies (section 4.4).

### Deleting safely while the serve runs

`retention.apply` deletes what a plan names in batches of 200 versions (`BATCH`). A batch takes the families of its
kernels exclusively without waiting (`items.family.exclusive(..., wait_s=0)`), so no writer of those kernels runs
beside it, and a kernel in use is skipped as "its kernel is busy" for the next pass. Each batch is judged once
(`_judge`), logs what it removes as `thinned` items, and removes those versions in one store transaction. That
transaction's final check (`_unchanged`, `_files_unchanged`) reads the heads and the protecting files again, so
anything that came to protect a state since the judgment, such as another kernel's star, pin, run or derived state,
makes the batch take its log back and be judged again, at most three times. Unrelated writes never fail the check.

A derived state goes in the same batch as its base or an earlier one (`_children_first`), so a star that lands on it
between batches keeps it, and the batch that holds its base then keeps the base too. The stored mode is read again
before each batch, so switching retention out of `on` stops a pass already under way.

The page's Run now confirms the dry run's count and sends it as `at_most`. The serve plans again and deletes nothing
if the new plan would delete more (`over_confirmed`).

### Slim versions

A slim version keeps its cubin and its seed and drops its artifact (`versions.slim`). The seed is the artifact's
source and the build settings Work from here reads to build it again (`versions.SEED_KEYS`: arch, nvcc flags,
line-info mode, verify mode, inline SASS and so on), stored gzip-encoded with its sha256 in the descriptor's `slim`
record. The artifact is the listing and its analyses, which a build of the seed makes again, and it is the larger part
of a version.

The cubin stays because it is the one part a build cannot promise to make again: a toolchain change, another compiler
choice or other kernel settings can make other machine code. So a slim version is re-computable in full only while
the toolchain, the kernel's settings and KernelScope's own listing code are those that built it. After such a change,
Work from here builds today's listing as a new version and says whether the machine code is the same as the old
cubin, and the old version stays slim.

Only a plain build of one source qualifies (`versions.slimmable`): a source build with no parent, its cubin and
artifact held, no patch, no tree, no focus, no files read beside its source, no include directories, and the default
split settings (`versions.DEFAULT_SPLIT`), because Work from here's rebuild sends only those. The plan also keeps
whole a project target's version, a base another kept state is built on, and anything protected. Slimming itself
raises `versions.KeepsWhole` when the artifact shows it must stay whole: unproven, more than one source, a
forced-unroll rewrite, line-info files or verified kernels chosen, or an artifact that decodes past 16 MiB
(`SLIM_PARSE_MAX`, because slimming parses it on the serve's retention thread). Such a version is remembered for the
life of the process and not tried again (`_SLIM_SKIP`).

Reading a slim version's artifact refuses with code `slim` and the words of `versions.slim_error`, from the artifact
route, comparisons, reference pins and look-mode measures alike. Its source, cubin and plans still answer. Work from
here builds it from the seed, and when the build makes the artifact's bytes again the same version comes back whole,
with its id and times. Undo and redo refuse a slim state (`not_exact`), because an arrow is exact or refused.

A pass slims the oldest first, 20 versions at a time (`SLIM_BATCH`) under their kernels' families, with the final
check inside each swap's transaction. A batch starts no new attempt once it has held its families for 2 s
(`SLIM_HOLD_S`), and a pass starts no new batch once it has run 20 s (`SLIM_BUDGET_S`), so a person never waits long
on a held kernel and a store's first pass over its old versions spreads over several hourly passes. The result counts
`slimmed` versions and bytes, and `waiting` for those left whole because their kernel was busy or time ran out,
which the next pass plans again.

### Defaults, and why

| Setting | Default | Reason |
|---|---|---|
| `mode` | `on` | `on` deletes what the plan names, `preview` reports and deletes nothing, `off` does nothing. A stored `preview` stays in force across releases |
| `keep_all_hours` | 72 | covers a working session and the next two days |
| `thin` | `72h:1d` | one version a day past the keep-all window. The tier starts where the window ends, because a tier inside it never applies |
| `target.max_versions`, `target.max_gib` | 300, 2 | a backstop for a runaway loop |
| `project.max_versions`, `project.max_gib` | 1500, 6 | |
| `global.max_versions`, `global.max_gib` | 5000, 8 | |
| `interval_minutes` | 60 | how often the serve runs retention in the background |

The same `retention` setting also holds the personal workspace limits (`personal`) and the workspace rules
(`rules`), which [PERSONAL_RETENTION.md](PERSONAL_RETENTION.md) and [WORKSPACE_RULES.md](WORKSPACE_RULES.md)
describe.

## 5. Configuration

One model in the serve's `settings.json`, under `retention`, with global values and then per-project and per-target
overrides that replace only the keys they name (`retention.DEFAULTS`, `PROJECT_KEYS`, `TARGET_KEYS`):

```json
"retention": {
  "mode": "on",
  "keep_all_hours": 72,
  "thin": [{"after_hours": 72, "every_minutes": 1440}],
  "target": {"max_versions": 300, "max_gib": 2},
  "project": {"max_versions": 1500, "max_gib": 6},
  "global": {"max_versions": 5000, "max_gib": 8},
  "interval_minutes": 60,
  "projects": {"case_studies": {"keep_all_hours": 168}},
  "targets": {"saxpy_live": {"target": {"max_versions": 50}}}
}
```

A change names only the keys it changes (`retention.merged`). A key set to null goes back to its default, a cap scope
merges per cap (where null means no cap), and an override names a project or target whose object replaces the stored
one (null drops it). A bad value refuses with the key named.

Three surfaces read and change it:

- The settings dialog's History section has a Retention group: the mode, the keep-all window, the tiers (written as
  `72h:1d`, with commas between several), the three pairs of caps, overrides as JSON, Preview and Run now buttons, and
  the log.
- The `retention` op (MCP and HTTP) reads the policy in effect (for one `project` or `target` too), gives the dry run
  (`dry_run: true`, with `ids: true` listing every version) and reads the log (`log: true`).
- `kernelscope store retention --data D --workdir W [--set KEY=VALUE ...] [--apply]` works without a serve and is a
  dry run unless `--apply` is given.

The dry run answers how many versions and bytes would go, by reason (such as `thin 72h/1d` or `cap target`), the 20
heaviest targets, the protected counts by reason, the versions that would be kept slim, and any cap that protected
states alone exceed.

Over MCP the policy never changes and a deleting run never starts (`serve/retention.py:MCP_REFUSAL`), and a deleting
run refuses any caller that is not a person (`person_only`). MCP is the agents' channel, and on a serve with no
gateway an MCP client on loopback reads as the local person, so the actor string alone cannot keep an agent from
deleting. The serve's one writer of the policy, `serve/server.py:update_settings`, writes it only for a caller that
says the write is a person's, and refuses any other write before anything is written. The one other write is a kernel
delete's removal of the deleted kernels' own `targets` overrides (`serve/kernel_delete.py:_drop_overrides`).

## 6. Known gaps

- Submitting a run takes no catalog lock. A deleting batch looks at the live run jobs again in its final check, so
  only a run of an old state queued in the last moments of a batch can find its files gone, and it then refuses with
  `thinned` rather than measuring.
- The final check of a slim swap reads the drafts, bench ledgers and patch trees that changed since the judgment, but
  a writer of another kernel's file can still land between that check and the commit.
