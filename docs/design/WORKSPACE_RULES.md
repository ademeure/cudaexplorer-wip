# Workspace rules: what can be made again goes when a kernel is idle

Status: built and on by default. Paths under `serve/`, `launch/` and `lineinfo_split/` are in
`studio/kernelscope/src/lineinfo_split/` (the package itself for `lineinfo_split/`), and paths under `webui/` in
`studio/kernelscope/`.

Most of a busy workspace's bytes are files that KernelScope can make again: build leftovers, memo caches and the
inputs a plan draws. The workspace rules treat those as temporary. Once a kernel has been idle for a while (2 hours by
default) its caches, build leftovers and plan inputs go, while its sources, notes, builds and GPU results stay. Two
more rules act on kernels that are still active: a cap on their caches and a floor of free disk space. The rules apply
to any workspace, whether a serve's own shared workspace or a person's workspace under `--retention personal`.

The code is `serve/space_rules.py`, whose module docstring is the short form of this note. The settings are
`retention.rules` in `lineinfo_split/retention.py` (`DEFAULTS`, `RULE_BOUNDS`, `RULE_CHOICES`). The page shows the
rules in the workspace storage popover (`webui/wsdata.js:autoHtml`). Version retention, which thins old builds, is a
separate mechanism described in [BOOKMARKS_AND_RETENTION.md](BOOKMARKS_AND_RETENTION.md), and a person's workspace
size and lifetime rules are in [PERSONAL_RETENTION.md](PERSONAL_RETENTION.md).

## 1. When a kernel is idle

A kernel's last activity is the newest of three times:

- the newest item the store holds for it of the kinds in `space_rules.ACTIVITY_KINDS`: a build, run, capture,
  comparison, event, failed run, run note or build note;
- the newest write of its own files: sources, plans, notes, runs and evaluations;
- the last time a page said it shows the kernel (`space_rules.note_open`).

A write of a cache or a build file never counts, because background work writes those. A reference twin's
(`<kernel>__ref`) items count for its kernel, because a twin's runs use its kernel's plans, and a page showing a kernel
counts for its twin too.

### The open-tab signal

A page says which kernel it shows with `GET /api/kernel_open?file=<name>.json` (`webui/app_load.js:sayKernelOpen`,
answered by `serve/handler_api.py:_kernel_open_get`). It says so when it loads a kernel, when its tab is shown again
and every 5 minutes (`KERNEL_OPEN_MS`). The serve keeps the says in memory, where its passes run. So a kernel open in a
tab someone uses never falls idle, and it goes idle 2 hours after its last tab closes.

The signal ages with use, not with presence, because a forgotten tab should not pin a kernel's files forever. A tab
nobody has used for 2 hours (`KERNEL_OPEN_FOR_MS`) stops saying until it is used again, and then says at once. Use is
a key, a trusted click or tap (which includes a screen reader's activation), the wheel, a run of pointer moves in the
focused window, or a load of another kernel or a show of the tab while it is in sight. The page ignores what can
happen with nobody there:

- keys that keep-awake tools press by default (F13 to F24, the lock keys, Shift alone, volume and media keys) and
  held-down keys, though Control, Alt or Meta alone counts, because a screen reader's commands reach the page as those;
- a single pointer move, which the system makes when a window above the page closes (a move counts only within
  1 second of another, `KERNEL_MOVE_RUN_MS`), and the window's focus alone;
- scrolls, a build's artifact arriving, a reload of the kernel, and a load of another function or version of it;
- a show more than a day after the last input or load in the tab (`KERNEL_SHOW_AFTER_USE_MS`), because the system can
  show and focus a forgotten tab by itself.

So a forgotten tab keeps its kernel from idling for at most about 4 hours past its last use (2 hours of says plus the
rules' 2 hours), and for at most about 28 hours whatever the system does. A page cannot tell a person from a tool set
to press some other key or jiggle the mouse, so such a tool keeps the tab in use. Some use also goes unseen: a tab the
browser froze or discarded says nothing until shown again, and work inside the ISA atlas or H5Web frames stays in the
frame. In those cases the kernel can go idle, and the page makes again what went.

The serve notes only a kernel its own workspace holds, and a page reaches only its own person's serve, so one person's
page never keeps another person's kernel. On a shared serve any page keeps the kernel it shows. On a people front a
say moves neither of a person's clocks (`serve/people.py:SAYS`), so an open tab never keeps a person's serve running
or their workspace from expiring. A say counts only on the serve that answered it, so where two serves share one work
directory, only one of them should run the rules in mode `on`. After a serve starts again, open pages say again before
the first pass, which comes 10 minutes after the start (`serve/server.py:_RETENTION_FIRST_S`).

## 2. The rules

| Rule | Setting and default | What goes | What makes it again |
|---|---|---|---|
| caches | `cache_idle_days`, 2 hours | every file `space.recreatable` calls a cache except the build memo (`space_rules.KEPT_CACHES`), every file of the memo directories in `space_rules.RULE_MEMOS`, and the attempt memo and pristine cache a serve keeps in `<workdir>/.serve-memos/<kernel>/` (`space.serve_memo_files`) | each memo's own miss path (section 4) |
| build leftovers | `build_idle_days`, 2 hours | `space.BUILD_FILES` of a kernel `space.rebuildable` allows, never while a phased build waits for its upgrade | the next build, which writes each file before it reads it |
| plan inputs | `input_idle_days`, 2 hours | a TOML plan's shape-point evaluations, a plan's own `inputs.h5` under today's fill rules, and the data a conversion of a Python plan saved with a record (section 3); only in the kernel's own `plans/`, never an imported kernel's | evaluating the plan again; a Run of a plan whose own `inputs.h5` went evaluates it first (`serve/plan_wire.py:_own_inputs_gone`) |
| saved data with no record | `unrecorded_data`, `age_and_floor` | every other `*.data.h5` right in the kernel's `plans/` or its project target's plan folder (section 3.2) | nothing |
| cap | `active_cache_gib`, 4 GiB | the caches of kernels not yet idle, longest idle first, once they hold more than the cap | as for caches |
| floor | `free_floor_gib`, 20 GiB (shared), 0 (personal) | the plan inputs, and saved data with no record unless `unrecorded_data` is `never`, of kernels not yet idle, longest idle first, while the disk would hold less free space than the floor | as for plan inputs |

The cap and the floor never take from a kernel a page showed in the last 15 minutes (`space_rules.SHOWN_NOW_NS`), and
the floor never takes from a kernel a run job holds. A cap of 0 takes every active kernel's caches at each pass, and a
floor of 0 turns the floor off.

The floor reads `shutil.disk_usage(<work dir>)` (`space_rules._free_bytes`) and counts what the pass removes anyway
before it takes more. No answer carries the free space itself, because on a people front or a public serve it would
tell any signed-in person the box's free space. Each workspace's pass counts only its own removals, so several
workspaces on one disk that all act on the floor could each take the whole shortfall from their own kernels. That is
why the `personal` class has a floor of 0 by default: a person's workspace very likely shares its disk with the shared
workspace, and it is bounded by its own size rule (`retention.personal.max_mib`, 1024 MiB by default). A second shared
workspace on the same disk should store a floor of 0 too.

### Classes, modes and settings

There is one set of settings per workspace class, each with its own mode. The class `shared` is a serve's own
workspace. The class `personal` is a person's workspace under `--retention personal`; a person's serve gets the root's
rules in the settings snapshot it starts with (`serve/personal_backend.py:settings_snapshot`) and runs the `personal`
class. Switching one class's mode never switches the other's. Durations are in days, from 1/24 (an hour) to 366, the
two GiB settings run from 0 to 100,000, and `unrecorded_data` is `age_and_floor`, `floor_only` or `never`.

Each class's mode is `on` by default, so a pass removes what it plans. `preview` plans and reports but removes nothing,
with one exception: while `plan_inputs` is `on` (its default), a pass in `preview` still removes each TOML plan's own
`inputs.h5` of a kernel idle `input_idle_days` (`space_rules.acts`), because the next Run draws those again. Even in
mode `on` a plan's own `inputs.h5` goes only by age, never by the floor alone. `off` skips the pass. A stored mode wins
over the default and outlives every release, so a box stays in preview by storing `preview` for both classes and for
version retention's `retention.mode`, either through `POST /api/settings` or with
`kernelscope store retention --data <data dir> --workdir <work dir> --set rules.shared.mode=preview ...`.

A settings file or `retention` value that cannot be read as a policy puts version retention and both classes, with
their `plan_inputs`, in `preview` (`retention.py:_in_preview`), so a box whose stored `preview` cannot be read never
runs the rules on. No mode stops a person's 1024 MiB size rule, whose first step removes the same caches and build
leftovers (see [PERSONAL_RETENTION.md](PERSONAL_RETENTION.md)).

Every change to the rules is a person's call. `serve/server.py:update_settings` writes the retention policy only for a
caller that says the write is a person's (the settings route for a request that did not come over `/mcp`, and the
root's push to a person's serve), so no MCP route can turn the rules on. `POST /api/settings` pushes the root's
settings to every running personal serve, which takes them at its next request. A CLI change only writes the file, and
a running people front keeps the policy it read at its start (`serve/people.py:policy_changed`, which a save through
Settings calls), so personal serves take a CLI change at the front's next start.

The serve runs a pass every `interval_minutes` (60 by default) from `serve/server.py:_retention_loop`, the first one
10 minutes after it starts and never during a release's drain. A pass stops between two kernels once its class is no
longer `on` or a drain begins.

## 3. Plan inputs and saved data

### 3.1 What counts as a plan input

A plan input goes only when evaluating the plan again draws the same bytes:

- a TOML plan's shape-point evaluations, both files of each point, under today's fill rules;
- a plan's own `inputs.h5`, when its evaluation does not read it, or when it reads it and no other h5 file
  (`space_rules._reads_own_only`); the latter goes only after a record of its bytes is written
  (`serve/plan_inputs_proof.py`), so a Run that evaluates the plan again can refuse (cause `inputs_changed`) if the
  same plan text drew other bytes;
- a conversion's saved data `<stem>.<sha256>.data.h5` right in the kernel's `plans/`, while its record holds
  (`space_rules._saved_data`, `_made_by_prev`).

A conversion of a Python plan writes, in the head of its TOML plan, a line naming the data file and the sha256 of the
evaluated Python text, sealed together with the version of the check that wrote it (`launch/roots.py:maker_line`,
`_MAKER_CHECK`). The file has a record only while that sealed line is in the TOML plan or its earlier text, and
`<stem>.py.prev` beside it is a regular file with that sha256. So converting the Python plan again makes the same
file, with these limits, which the rules cannot see from the plan's texts. A plan that draws at random with no fixed
seed, or calls a library that has changed since (numpy or the standard library, which the workspace does not hold),
draws other bytes and so a file of another name. A changed kernel signature can change the draw too. A later save may
put another text in `.py.prev`, after which only the plan history may still hold the maker's text. And making the file
again evaluates the Python plan, which needs the same trust grant as any Python evaluation. A conversion writes the line only when the evaluation's result depends on the plan text alone
(`serve/plan_ops.py:_text_alone_draws`): the text imports only numpy and plain computation modules
(`_MAKER_IMPORTS`), names nothing that runs code or reads a file by name, binds nothing through the plan language's
`h5` key, and loaded no module from beside the plan (`modules_beside` in the resolved plan, written by
`plan_eval.py`). It also needs the resolved plan and inputs file to be the ones this worker process's last evaluation
put in place (`serve/plan_files.py:_own_inputs`), so after a serve restart a plan must be evaluated again before a
conversion records a maker. The evaluator writes into a private stage folder (`.planstage/`, `plan_files._make_stage`)
that the serve renames into place (`plan_files._put_in_place`), so a launch never sees a new resolved plan beside an
old inputs file. The check reads the forms a person writes without meaning to hide anything; a text built to hide a
file read is not seen.

These stay whatever the rules:

- an evaluation of a Python plan, because evaluating it again needs a trust grant;
- an evaluation under older fill rules, because drawing it again gives other bytes;
- a plan's own `inputs.h5` when its resolved plan names any other h5 file too, or when its bytes cannot be read whole
  for the record;
- a shape point with no resolved plan beside its inputs file;
- every evaluation of an imported kernel, and every file of a project target's plan tree but the saved data of
  section 3.2, because another kernel's run may launch under it;
- any inputs file another text binds (section 3.3).

### 3.2 Saved data with no record (`unrecorded_data`)

A saved data file is a `*.data.h5` right in a plan's folder. Every one that is not a conversion's file with a holding
record records nothing of how it was made: an older conversion's plain `<stem>.data.h5`
(`serve/plan_render.py:_freeze_data`), or one a person or their code wrote. Nothing makes such a file again, but it is
still temporary by default, knowing that what was saved by hand is lost when it goes. The setting says how:

| Value | Saved data with no record goes |
|---|---|
| `age_and_floor` (the default) | with the kernel's plan inputs, after `input_idle_days` idle, and under the floor while the kernel is active |
| `floor_only` | only under the floor, longest idle first, idle kernels included |
| `never` | never; the rules do not plan it |

It is judged right in the kernel's own `plans/` and right in its project target's plan folder
`<data_dir>/projects/<pid>.plans/<tid>/`, whose builds are the kernel `names.artifact_name(pid, tid)`
(`space_rules._target_dirs`). A write of a file right in that target folder is activity for this part alone, so a
person editing a project target's plan keeps its data. The pinned copies under `plans/.inputs/`, a project's older
flat `<tid>__<stem>` files and every file of an imported kernel always stay. So does a file with a twin of its name
right in a root (the data directory, the work directory or a `KSCOPE_H5_ROOTS` entry), because once it went a run
would silently read the twin (`space_rules._root_twin`).

Another text that binds the file keeps it (section 3.3). A Python plan that may build the name keeps it too: one that
spells an end of the name (`stem + ".data.h5"`) keeps every such file whose name ends so, and one with a line holding
both `%` and `.data.h5`, which may be a printf format, keeps every one in its scope. This errs toward keeping. A name a
plan computes without spelling any end of it keeps nothing, so the file can expire and the plan's run then says it may
have been removed. In a project's plan tree, a spelling `<tid>/<name>` names that target's file alone, so one target's
plan never keeps another target's file of the same name.

A run that asks for a missing saved data file in a plan folder reads that the rules may have removed it and whether
anything makes it again (`launch/roots.py:gone_words`), and a missing `.data.h5` found under the roots carries a hint
(`launch/roots.py:SAVED_DATA_LIFETIME`). A person keeps a file by renaming it so its name no longer ends in `.data.h5`,
for example `fn.keep.h5`, and pointing the plan at the new name; the storage popover says so. Activity is a file's
mtime, so a file restored with its old time (`cp -p`, `rsync -a`) may go again at the next pass.

### 3.3 What "another text binds" means

A pass reads every text of every plan scope: each kernel's plan tree, launch spec, plan history and bench ledger, the
plan headers, and each project's documents and plan trees (`space_rules._Texts`). A bare name names the file beside
the text's plan, while a path, a header or a project text names every file of that name. Each `.h5` path also names
the file it resolves to through links, from the text's directory and from each root a launch reads under
(`launch/roots.py`), and every H5 binding a JSON or TOML text declares counts whatever the file is named
(`launch/roots.py:h5_bindings`). A templated name names every file it can become (`space_rules._template_matches`).
A file's own texts (its TOML plan, that plan's earlier text and evaluations, and the kernel's launch spec, plan history
and bench ledger, `space_rules._own_texts`) do not keep it.

Where the rules cannot judge what a text binds, no plan input goes while the text is there: a text larger than the
16 MiB the rules read (`space._MAX_READ`), one too deeply nested, one that would not open, a template that more than
4096 paths fit (`_TEMPLATE_MAX`), or a template over a directory that cannot be listed or lies outside every root. If
any Python plan, retired Python plan or Python row of a plan history has code that reads files (`space._READS_FILES`)
or mentions `inputs.h5`, no plan input of that scope goes either. Paths resolve under the read jail
(`toolbox.visible_path`), and `KSCOPE_H5_ROOTS` counts only in a shared workspace, as for a launch.

The texts are read once per serve and again only when they change, each opened down from the work directory or the
projects directory with no link followed. Right before a kernel's plan inputs go, every text is checked again, so a
binding saved since the plan counts.

## 4. Why each cache is made again

- **The product memo** (`.products/prodmemo`). Its code maps are `rsi_core.identity` CodeMaps, and an entry whose map is
  gone only misses.
- **The precompiled headers** (`.products/clang-pch`). `clang_setup._keyed_pch` builds a missing PCH and drops a memo
  entry whose file is gone.
- **The disassembly store** (`.products/nvdisasm`). `rsi_core.nvdisasm` opens a missing store anew.
- **The launch memo** (`.products/.launchmemo`). It is `disk_memo.py`, a disk tier under in-process memos, so a miss
  computes the answer again.
- **The product cache's own entries and the ktime, attempt and SASS-trace memos** (`space.OWNED_MEMOS`). These are what
  `space.free` already deletes.
- **The build memo stays.** `build_memo.json` and its digest sidecar `.deps_digests.json` are a few KB, and without
  them the next build of an unchanged state runs nvcc again, which takes minutes for the largest kernels. Its
  include-scan records in `build_memo_deps/` still go, because a build without them scans its includes again and then
  finds its memo entry.

The other memo directories of `.products` (inline bundles, sass-pipe, tool scratch, dump-replay and the workflow pool)
stay until someone shows that a miss makes them again in the same way.

## 5. What never goes

- sources, plan texts, patches, notes and history;
- GPU results: runs, their `.h5` files, captures and comparisons;
- builds (version items), and a kernel's current cubin, PTX or artifact;
- the schedule verdicts;
- the shadow include tree, where a header of the person's own may sit;
- the files listed as staying in sections 3.1 and 3.2.

## 6. Nothing in use goes

A pass first plans with no lock, then removes each kernel's files under these holds, each taken without waiting:

- the kernel's family, held exclusively (`items/family.py`), which every request on the kernel holds;
- the kernel's build lock, for its build leftovers (`items/buildlock.py`);
- the plan's evaluation lock, for that plan's inputs and saved data (`serve/plan_files.py:eval_lock`). Readers take it
  shared (`serve/plan_ops.py:_shared_eval_lock`), and a shape point is evaluated under its plan's lock.

Under the hold the pass judges the kernel again. Its last activity must still be the one the plan saw, and no queued or
running run job may hold it (the `run_jobs` head). A page's say takes no hold, so the pass checks for one before each
file or shape point it removes and stops there. Each file must still be the regular file the plan judged, with the same
inode, size and mtime (and ctime, for saved data). A shape point's resolved plan goes before its inputs file, and when
the resolved plan stays its inputs file stays too, so a point is never left looking fresh with its file gone. What a
request was using stays, counted as in use, and a later pass takes it.

Only regular files below the kernel's own work directory, or right in its project target's plan folder, are judged.
Each is removed through its own directory's descriptor, every directory opened from the work directory or the
projects directory down with no link followed (`nofollow.unlink_beneath`), so a rule never reaches another workspace
even if a directory is swapped for a link after the pass judged it. A plan's evaluation lock is opened the same way
(`nofollow.open_beneath`). Each file is first moved within its directory to a fresh `.unlink-beneath.` name carrying
48 random bits and checked again there, so a file another process put in its place is never the one removed; a moved
file that is not the judged one goes back to its name by a hard link.

One reader takes none of these holds. The H5 explorer (`serve/h5_ops.py`) opens a file by its path more than once per
request, so a removal between its opens fails that request. Every rule that removes `.h5` files shares this, the size
rule and the run-file prune included.

## 7. What people see

- **The storage popover** (`webui/wsdata.js:autoHtml`). Under the breakdown, "Removed automatically" shows what the next
  pass removes and when, and what falls due over the next 7 days (`space_rules.AHEAD_DAYS`) if the kernels stay idle,
  leaving out a kernel a page showed in the last 15 minutes. It also shows how long each rule waits, what the cap and
  the floor take, and what is never removed. In `preview` it says nothing is removed until the rules are switched on,
  except what `plan_inputs` removes; in `off` it says the rules are off. A note says when a saved data file expires and
  how to keep one, worded for the stored `unrecorded_data`.
- **The op `workspace_rules`.** It runs a dry run now, whatever the mode, and lists the kernels with the most due
  first, so a person can read what a pass would remove before switching the rules on.
- **Status.** The `retention.rules` block of `GET /api/status` carries the mode and the last pass's totals
  (`serve/status.py`, `space_rules.summary`).
