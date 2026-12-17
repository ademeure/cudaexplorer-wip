# The kernel catalog: new, archive, categories, delete



Everything the picker lists is the CATALOG: the projects (each project's
loadable targets) and `scratch` (every artifact no project claims), which the page names "default project" wherever a
person reads it (`webui/subject.js` `projectName`), while its id, its links and the serve's API keep
`scratch`. This
document is the contract for how a kernel enters the catalog (**New
kernel**), how it leaves the lists without being lost (**Archive**), how
projects are filed (**categories**) and how things go for good
(**Delete**). The code: `serve/catalog_ops.py`, `serve/kernel_templates.py`,
`webui/catalog.js`, `webui/picker.js`, `webui/catalog.css`.

## What you see

The kernel search is the first segment of the header's crumb: the magnifier
and the project's name in one box, `[⌕ llm.c-attn] › attn_fwd › …`, or
`[⌕ Search]` while no kernel is open (`webui/breadcrumb.js` draws it, and
`webui/picker.js` opens its panel, the picker; its tip reads "Select projects & search kernels"). The panel's top row
holds the search box and the **newest first** and **file contents** toggles. The header's **+ new kernel** is the one
door to a new kernel, so the panel has none. The picker has no button that rebuilds many kernels at
once: each
stale kernel wears its badge ("outdated" or "edited"), and the open kernel's
notice line under the header has its own **Rebuild**. Where the row is short
of room, the search box narrows, down to 20ch, rather than the row taking a
second line, which only a narrow window still brings. The top row is the same in every view. The box reads
"filter by name", or "filter by name, search file contents" while content
search is on. Where the box has
narrowed far enough, the longer one is cut. The pressed **file
contents** toggle beside it still shows that content search is on. Below it
the rows come in one of two views, and the panel keeps one width in both
and while typing: long names ellipsize and tutorial titles wrap. A phone
has no picker: its kernel select is the native one.

**Grouped**, the default, lists one row per group, top to bottom, each
folded:

0. **Tutorials**, only when the serve baked the tutorial kernels
   ([TUTORIAL_KERNELS.md](TUTORIAL_KERNELS.md); the block is described in
   [TUTORIAL_BUNDLES.md](TUTORIAL_BUNDLES.md), "In the picker"): the kernels whose `/api/subjects` scratch row
   carries `tutorial: {order, of, title}`, first of all, ordered 1-2-3 and
   each labelled `Tutorial n of N - title` (the kernel's own name rides as the
   muted note beside it). A serve that sends none has no such group; a row
   with an invalid block stays in scratch.
1. **Projects under category headings.** A project's `category` is free
   text ("llm.c", "DeepSeek-V4"). Named categories sort A-Z (numeric
   aware); projects without one come last under *Other projects*. With no
   category anywhere there are no headings at all, just projects by name.
   Inside a project, targets that carry a `group` (the lessons' and case
   studies' chapters) are listed under a small heading per group, in the
   project's own target order, and a search for a group's name finds its
   targets.
2. **scratch**, the kernels no project claims, by label. An index variant
   (a row with `variant` and `base`) rides under its base kernel as a child
   row (`└ <variant> variant`) and is counted apart, "N kernels · M
   variants", so the count names every row; with no base listed it stays a
   peer, so nothing is hidden. A kernel's reference twin (`<kernel>__ref`)
   is part of its kernel and is not listed at all (app_nav.js
   `listedKernels`); one whose kernel is gone stays a plain row.
3. **Archive (N)**, folded. It holds archived projects and archived
   scratch kernels. It unfolds on a click, while a search is typed, and on
   its own when it holds the kernel on screen, so that kernel is never
   behind it: the archived group that holds it unfolds too and cannot fold.
   While a search or the kernel on screen holds it open, its chevron is
   hidden and a click on it does nothing.

Only a group row that has rows to show starts with a chevron, which points
right while the row is folded and down while it is open, so a project with
nothing built has none. The chevrons of every group row and of the Archive
row share one column at the list's left edge, under a category heading or
not, so the names line up beside them. The chevron (or → on the row)
unfolds the row in place to its rows, and a second press (or ←) folds it
again. The folds hold for the page session. A click on
a project's row opens that project, the `scratch` row opens scratch, and
the Tutorials row only unfolds. A click anywhere else on a group row, such
as its count, is a click on its name, and a kernel row's columns open its
kernel the same way. The group that holds the kernel on screen carries the
accent bar, folded or not, and while a typed query hides that kernel's row:
its project, or the group whose rows hold it, which for an unclaimed
variant of a project's target is that project. A group row keeps its
count and its `⋯`. A typed name unfolds
every group that matches to the rows and functions that match, and each
group's chevron slot then stays in place but empty, so no name shifts.

**Newest first** (the toggle; the viewer's setting `picker.newest`,
Settings › Layout, "Newest first in the kernel list") lists every target
and scratch kernel the grouped view holds, in one list, newest change
first (below). Each row has its group's name (a project's, `scratch` or
`Tutorials`) in a column of its own beside its name, and its age right of
that. Project rows and category headings are not rows here. Archived rows
never mix into the list: they stay behind the folded Archive row at the
bottom, sorted the same way. Typing filters this list as it filters the
grouped one, and the probe and smoke kernels follow **show hidden** in both.
In both views a paint draws at most 400 kernel and function rows
(`MAX_PICK_ROWS`), and the kernel on screen even past them. A group or list
it cuts ends with a note of how many rows it left out, set in as far as its
rows, and every group row and the Archive row after it are still drawn.
The kernel on screen, when it comes past them, follows a note of the rows
cut before it, so it never reads as part of the last row drawn.

Every project row and scratch kernel row carries a `⋯` menu (hover or focus
shows it; Tab reaches it; Shift+F10 or the context-menu key opens it from
a row): *Category…*, *Archive* / *Restore*, *Delete…*, and a scratch
kernel's has *Share public link…* before *Delete…*, a 7-day public link to
its latest build (`webui/share.js`), on a serve
whose status says it makes links (`share_links`). A project target
row has no menu: a project's kernels are archived or deleted with the
project. A project with nothing built keeps its row (marked *nothing
built*), because its `⋯` is the only place to file, archive or delete it
from the picker. The header row has **+ new kernel** (below).

The search matches names only by default. The **file contents** toggle in
the top row, after **newest first**, turns content
search on: the panel then keeps a **Contents** section below the name rows
from its first paint, which says it waits for 3 or more characters, and
then lists the kernels whose source files hold the query, with their
matching lines ([KERNEL_TEXT_SEARCH.md](KERNEL_TEXT_SEARCH.md)). The name
rows above it never move when its answer comes. While it is off, the page
sends no `kernel_text_search` request and the section takes no room. The
choice is the viewer's setting `picker.contents` (Settings › Layout,
"Search file contents"), so it holds over a reload and in every tab of that
browser. A visitor's preview has no serve to search with, so it shows
neither the toggle nor that setting's row in Settings. The agent route
`list_kernels {contains}` is unchanged.

The keyboard: the search box has the focus when the panel opens, and typing
filters. ↓ and ↑ walk the rows (group rows, the Archive row, kernel rows,
function rows and Contents lines), wrapping, and Home and End jump; from a
toggle they walk them as from the box. → and ← fold as above, and ← on a row
inside a group goes to its group row. Enter opens the focused row, and Enter
in the box opens the first kernel, target, function or Contents line (else
the first group row). A letter typed on a row or a toggle goes on into the
box; Space and Enter still press a toggle. Escape closes the innermost
thing open (a `⋯` menu or the category form, then the panel) and puts the
focus back on the search button. Tab walks the box, the toggles, then the rows.

The focus never falls out of the open picker. A menu action (or a
repaint after one) puts it back on the row the action came from, found
again by its coordinates in the new paint, or on the project's `⋯` for a
project menu. If that row is gone (archived behind the folded Archive row,
or deleted), the focus rests on the list, from which the arrow keys go on
as from the search box. A control a repaint hides hands the focus to the nearest shown control
before it that is not a toggle, which is the search box. So the
arrow keys and Escape keep working for a keyboard user. Focus the user
moved out of the panel, into a dialog or the editor, is left where it is.

The breadcrumb's target menu lists a project's targets under their groups,
as the picker does. The breadcrumb and the native `<select>` (the phone
picker) read the same flags: archived projects and kernels leave their lists (unless on screen),
and the native select files them under one `Archive` group at the end and
prefixes a project group with its category (`llm.c · llmc-train`), because
an optgroup cannot nest.

## Order and dates

The grouped view lists by name: categories, projects and scratch kernels
A-Z (numeric aware), each project's targets in the project's own order and
the tutorials in reading order. The **newest first** view lists by the
last change (*modified*, below), newest on top, across every project,
the tutorials and scratch at once. A variant row stays under its base. A row
with no date goes after every dated one, in name order; a tutorial's label
starts with its place, so tutorials with no date keep their reading order
among them. There is no order by the first version and no date order
inside a project: the setting `picker.sort` that offered them is retired,
and a value a browser still holds is dropped at load (settings.js
`retireIds`), never mapped onto the toggle.

In the newest first view each row shows its age ("5 min", "3 h", "12 d",
"4 mo", "2 y") right of its group's name, and a row with no date shows none.
The grouped view shows no ages. A row's title (its hover) always gives both
exact dates.

The dates come from the kernel's versions (`items/history_keys.py`
`kernel_times`, added to `/api/subjects` rows by `serve/subjects.py`
`_date_rows`), never from a file time or a picker row, because a store
migration can rewrite every publication time (and a batch filing can restamp a
project document's `updated_ns`). A version's time is
its descriptor's `created_at`, which the build stamped, because a pack
import (a workspace restore) restamps the item's own `created_ns` too.
*Created* is the first version's time. A version retention removed still
counts, because its `thinned` log item keeps its descriptor. *Modified* is
the newest version whose content the kernel never had before, where the
content is what a person or an agent wrote: the source hash and `-O` level
for a version compiled from source (a plain build, a variant, inline SASS)
and the cubin hash for one edited below the source (a SASS text edit or
patch, a length edit, an import). So a recompile, a toolchain upgrade's
rebuild, a build for another GPU, a base rebuilt after a SASS edit, a
checkout or a run moves neither date. A version made by a copy (a
carry-over, or an instance whose id holds a dot) or one whose parent
retention took (its content may have come with that parent) is dated by
something other than the edit, so it dates nothing: a kernel
that starts with one has no creation date, and one whose newest content
came with one has no modification date until a later dated change. A
project's dates are the oldest creation and the newest change of its built
targets, and it shows no creation while one target's is unknown.

A date may be older than the last change, but never newer, and two edits
stay unseen for that reason. An edit to a file other than the main one (a
header) changes only the cubin, which also changes with the build
directory, the compiler's patch release and the GPU, so a new cubin cannot
tell an edit from a rebuild. A return to content the kernel had before
reuses the old version and publishes nothing. The event log cannot date
that return either, because an event's parent is not what the op replaced
(a merged build keeps the older parent), so reading it dated plain
rebuilds. Either miss leaves the modified date older than the last change,
never newer. MCP `list_kernels` carries the same
`created_ns` and `modified_ns` and takes `sort`.

## New kernel

**+ new kernel** on the header row, right of the breadcrumb's version and left of
the green tick (**Alt+N**, ⌥N on a Mac), opens the template
gallery. Its words show in full and give way to the + alone only when the header lacks room
([CHROME.md](CHROME.md)). The palette (*New kernel…*, and one *New kernel:
<template>* entry per template, which opens the gallery on that card) opens
the same gallery; an empty picker names the header's **+ new kernel**. The button appears once `/api/status` lists templates,
so a page whose status read failed never shows it.

The gallery is a **name** field above a grid of **cards**:

* The dialog opens on **Empty kernel**. When a source is open, **Copy of**
  sits immediately to its right with a subtle accent border. Latency
  Microbenchmark follows, then Inline SASS Playground, SASS Microbenchmark and
  Multi-File Project.
  The serve supplies the template cards (`GET /api/status`
  `ui.kernel_templates`: id, label, one line, `plan`, `needs`, `min_sm`
  and a few lines of code; the dialog keeps no copy and never gets the
  whole text). A copy takes the source as the
  editor holds it (unsaved edits included), its build settings and its
  TOML launch plans. A share link on screen is copied as its source alone,
  the shared link's source, since no kernel here holds its settings (its
  strip's Add to scratch opens this card).
* **A click on a card selects it; Create makes it** and opens it. The
  name field always names the selected card: its free suggestion
  (`sass_playground`, or `latency_2` when `latency` is taken; `new_kernel`
  for the empty kernel; `<kernel>_copy` for a copy) until you type one,
  and a click selects the card, so the field shows what Create will make.
  Pointing at a card only previews it below the cards: its code glimpse
  (the template's function is named after the name in the field, not
  `new_kernel`), what it ships (*own plan*, *inline SASS*) and the name it
  would get. It never rewrites the field, so Enter can never make one card
  under the name shown for another. A name you typed is never replaced.
* The keyboard: the name field has the focus; Tab moves to the cards
  (one tab stop), where the arrows, Home and End move and the focus
  selects. Enter on a card creates it; Enter in the name field creates the
  selected card.
* A card this serve cannot build is grey and says why. Both SASS examples
  need the inline-SASS engine (`inline_sass` in `/api/status`). The header's
  build target must meet the card's `min_sm`. The Playground uses Blackwell
  SASS (sm_100+). The SASS Microbenchmark works from the engine's sm_80
  floor and needs no global descriptor or device printing (INLINE_SASS.md §22–23).
  When the GPU is what greys a card, one line
  under the cards says so ("This example's SASS is written for Blackwell
  (sm_100+). Inline SASS itself works from sm_80."), so the card itself keeps saying what it is and wears its
  floor as a chip (`sm_100+`), the reason on its hover (polish 10-17: the
  card and the line said it twice). **Switch to B200**
  sets the default GPU (the header selector's own write; the oldest open
  GPU that fits when B200 is not open, no button when none is, none under
  compile only or when the missing inline-SASS engine is the reason) and
  selects the card. The dialog is locked while the write runs, a refusal
  is said in words, and a GPU catalog that lands late repaints the line.
  The default GPU is never changed unasked. `pickDefault` prefers Empty
  kernel, then a buildable plain CUDA template, then the first buildable
  example. It skips Copy.
* The name: 1-64 characters, letters, digits, `-` and `_`, starting and
  ending with a letter or digit; `__` is reserved (derived artifacts:
  `<kernel>__ref`, variants, project targets) and so is a trailing
  `index` (catalog files). The dialog checks it live against the catalog
  ("taken", or "taken by an archived kernel", which points at Restore);
  the serve is the authority (`catalog_ops.NEW_NAME_RE`, and a
  test runs `webui/catalog.js`'s copy against it).

A create builds the kernel (the normal recompile path) as a permanent
scratch kernel for the header's GPU (the footer says which), then does
what the template ships (below) and opens it. The dialog counts the
seconds ("Building sass_playground (then patching its __sass__ block,
saving its plan)… 12 s"). Closing the dialog does not cancel the build;
the result then arrives as a toast with an *Open* action. A refusal shows
the serve's words in the dialog (for a compile error, the first compiler
lines).

### The templates

The five templates live in `serve/kernel_templates.py`. Copy takes its source
from the editor. The GPU results below were measured on a B300.

| Template | What to look for | Plan | GPU result |
|---|---|---|---|
| Empty kernel | one `__global__` function writes its thread's slot | generated | zeros |
| Latency Microbenchmark | `clock64()` around 64 dependent FFMAs per iteration, cycles per op in `cyc_per_op[0]` | included | 4.11 cycles/op |
| Inline SASS Playground | array slots, float bit patterns, global and shared loads, block timing | included | not run on a GPU yet |
| SASS Microbenchmark | MUFU.EX2 and MUFU.RSQ with one chain and four independent chains | included | not run on a GPU yet |
| Multi-File Project | four kernels in `a.cu` and `b.cu` call `helpers.cuh`'s two inlined helpers and one `__noinline__` one, so the SASS footer's stack shows each inlined row's frames and the noinline call is a `CALL`. The build compiles one translation unit, so `a.cu` is main and includes `b.cu`, and the header has an include guard | included, three files (`main` + `files`) | not run on a GPU yet |

New accounts, including temporary ones, get three of these templates as
[starting kernels](TUTORIAL_BUNDLES.md#starting-kernels-for-a-new-person).
The release bake calls `kernel_new` just as the dialog does. It creates
`base_sass` from Inline SASS Playground (`sm_100` or newer),
`base_microbenchmark` from SASS Microbenchmark (`sm_80` or newer) and
`base_multifile` from Multi-File Project. The first page still opens
`demo_saxpy_fma`.

### What a template ships

* **Its plan** (`plan: true`): a TOML launch plan
  ([LAUNCH_PLAN.md](LAUNCH_PLAN.md)) for its entry function, saved with
  the kernel (`<work>/<name>/plans/<function>.toml`) and evaluated through
  the plan op at creation. Run, Trace and Profile then work with no edits,
  and the values it reads are pre-loaded. An `[expected]` table is checked
  on every run (the Overview says pass or fail). A template that ships no
  plan gets the generated default saved the same way (the one
  `plan {name, function}` shows, without comments, and the reply's
  `plan_saved.generated` is true), so its first run launches that plan
  rather than the run's built-in grid `[1, 1, 1]`.
* **Its `__sass__` blocks** (`needs: ["inline_sass"]`): patched at
  creation through the inline-SASS op with the oracle check inline, so the
  first run runs the SASS the source shows, not the marker code.
* **Its files** (`files`, the catalog row's names, main first): a
  multi-file template is built as posted `files` + `main` are, and the
  dialog's glimpse is cut from its main file.

The plan goes first (it reads only the signature, which the marker build
shares), then the patch. Both fail closed:

* A build target below the template's `min_sm` refuses **before** the
  build: `template_unavailable` (409, `detail {min_sm, arch}`). The target
  is the build's own (an explicit `arch`, else the selected GPU's, else
  the serve's); a dry run with no GPU selected checks only an explicit
  `arch`, because resolving the default device would probe the boundary.
* A serve that cannot patch refuses before the build too:
  `template_unavailable`. It checks the engine package, then the
  whole patch chain (cuda-edit, the assembler,
  nvdisasm, the schedule bundle), and says which one is missing.
* A shipped or generated plan that does not resolve refuses with `template_plan`
  (stage `plan`, `detail.eval_stage` from the evaluator). A patch refusal
  passes the engine's code and words on (stage `inline-sass`); for a
  scheduling refusal those are the first pair, its cause and the fix
  (`inline_sass` `error` and `hint`). Either
  way the kernel just built is deleted (artifact, catalog row, work dir),
  `created` is false and the name stays free. A kernel never runs under a
  generated plan its template did not mean, or runs the marker code
  instead of its SASS.
* That rollback is all or nothing. When the delete refuses (it does, for
  example, while the run catalog cannot be read), the kernel stays whole
  and listed: `created: true`, and `rollback {done: false, error, left}`
  with `left` read back from disk. The error says what is still there, and
  the gallery lists it so it can be deleted once the cause is fixed.

The reply adds `plan_saved {function, format, path}` and
`inline_sass_patch {patch_id, cubin_sha256, verification, elapsed_ms, timings_ms}`; `start.plan`
names the plan's function (a dry run says so too).

`copy_from` goes with the copy's own text (`source`, or `files` +
`main`): its plans were written for that text. With no text at all it
builds the original's current version's text (one file; a multi-file
build or a version without text refuses `source_required`), so
`kernel_new {name, copy_from, defines: {TILE: 32}}` clones a kernel under
new defines. With a template it refuses before
anything is built; the copied plans would otherwise replace the plan the
template just saved.

A posted source with `__sass__` blocks (a **Copy of** an inline-SASS
kernel, or an agent's source) is patched at creation the same way, so it
runs as-is too. There the source is the user's, maybe mid-edit, so a
refusal keeps the kernel: `inline_sass_patch {ok: false, code, error}` and
a warning, which the gallery shows in its toast. A copy posts the text the
editor shows; the work dir's `.cu` is the marker build, with no
`__sass__` left in it.

### The Inline SASS playground

One warp runs the example. Each lane binds two ten-element arrays with
`inout(f[10] = f + 10 * lane)` and `inout(u[10] = u + 10 * lane)`.
A row uses a literal index. For instance, `$u[4]` writes back to
`u[10*lane + 4]`. Execution > Overview starts with lane 0 and H5 has every
lane. Unwritten slots keep their initial zeros. Edit `fv` and `iv` in the
plan to change these inputs without rebuilding.

| Binders | Values |
|---|---|
| `$a` `$b` | 1.5, -2.25 |
| `$zero` `$nzero` `$inf` `$qnan` `$den` | 0, -0, +inf, a quiet NaN, the smallest denormal |
| `$big` | 16777217 (2^24 + 1: not a float) |
| `$imax` `$imin` `$beef` `$m1` `$three` | 0x7fffffff, 0x80000000, 0xdeadbeef, 0xffffffff, 3 |
| `$lane` | the lane id |
| `$g.64` | a global address: `mem[i] = i` (64 words) |
| `$s` | a shared address: `sm[i] = 0x5000 + i` |

Compare `f[4]` with `u[4]`. Both receive the reciprocal square root of
negative zero. One shows negative infinity and the other its bits,
`0xff800000`. Add `MUFU.RCP $f[9], $b` before the final MOV, build
(Ctrl/Cmd+Enter) and run to read the reciprocal of −2.25. The two clock
reads around the block give `ticks`, the cycles between first and last issue.
See [Inline SASS §§2, 23 and 26](INLINE_SASS.md).

### The SASS Microbenchmark

Find four pairs of `CS2R.32` reads in SASS. For latency, `cycles` measures
five issues on one register, giving four dependent gaps. For reciprocal
throughput, explicit reads of `SR_CLOCKLO` surround nine issues rotating
over four registers. Subtract the two pinned two-cycle stalls and divide
by eight gaps. Both counts include delays from other warps.

The default plan launches 256 blocks of 256 threads. Each thread writes four
floats in `cycles_per_op`, first EX2 and RSQ latency, then EX2 and RSQ cycles
per operation with independent chains. Smaller values mean faster issue.
Compare with one block of 32 threads to see how contention affects the result.
See [Inline SASS §§3, 5 and 23](INLINE_SASS.md).

### Why a dedicated op, not a `create_only` flag on recompile

`/api/recompile` is the edit loop's hot path and rebuilds existing names
by design. `kernel_new` owns what only creation needs: the stricter name
rule, the templates with the plans and patches they ship (so an MCP
agent creates the same kernels the dialog does), the create-only check
repeated under the build lock (two creates of one name cannot both win),
the build record and plan copy for "copy of", explicit empty tags, and
cleanup of a half-made work dir when the first build fails (or the kernel
itself, when a template's plan or patch refuses). It then calls the same
locked recompile.

## Archive

Archiving never touches a kernel's files: it is a flag the catalog reads.
Restore is one click (the confirming toast carries *Undo*).

* **Scratch kernels**: `POST /api/kernel_meta {name | names, archived}`.
* **Projects**: `POST /api/project_meta {id, archived}`. A project's
  targets move with it; they are not archived one by one
  (`kernel_meta` refuses a project-owned kernel: `project_owned`).

## Stale demos

The tracked demos (`demos/inline_sass/*.cu`) reach a serve's catalog only
through `studio/kernelscope/scripts/install_demos.py`, and a release does not
rerun it. So `GET /api/subjects` marks every scratch
row named like a tracked demo of the running code
(`serve/demo_state.py`):

* `demo {tracked, status, basis, reason?, fix?}`: `status` is `current`,
  `stale` or `unknown`; `basis` says what was compared, the row's
  `source_sha256` (`hash`, recorded by every single-file recompile) or, for an older row, the artifact's `orig_source`
  (`source`); `fix` is the installer command for the row's arch.
* `stale: true` on a stale row. A row with no hash and no readable
  `orig_source` is `unknown`, never stale.

A stale demo shows `stale — rebuild` beside its picker row (the hover
says why and gives the command), at the end of its native-select option
and first in its crumb line; opening one raises a notice chip saying the
same. The serve never rebuilds anything on its own: the operator reruns
the installer.

## Categories

`POST /api/project_meta {id, category}`; `""` clears it. At most 64
characters on one line. The `⋯` menu's *Category…* suggests the
categories already in use.

## Delete

Delete is permanent and fail closed; the dialogs say so and offer
*Archive instead*.

* **Scratch kernel**: the kernel on screen refuses in the browser (the
  serve cannot know what a tab shows). Otherwise the serve's dry-run plan
  (`artifact_delete {name, dry_run: true}`) is shown as the list of files
  that go, then the delete runs. The serve refuses project-owned kernels
  and kernels whose runs carry evidence, by name.
  The plan carries a `fingerprint`: a hash of the artifact file's identity
  (inode, size, nanosecond mtime) or of its absence. The delete sends it
  back as `expect_fingerprint` and the serve compares it under the name's
  build lock, the lock every build and `kernel_new` take, so a kernel that
  was rebuilt, or deleted and made again under the same name, while the
  dialog sat open refuses (409 `artifact_changed`, nothing deleted). The
  lock is held until the last file goes, so nothing can rebuild the
  kernel mid-delete. It is a stat, not a content hash: one read of a 24 MB
  artifact per plan is too slow for the bulk check below, and any write
  moves the mtime. The ctime is left out because `cp -al` data copies
  share inodes, and linking a copy bumps the ctime of all of them.
* **Project**: refused in the browser while one of its kernels is on
  screen. `project_delete {id, dry_run: true}` names the document and its
  build index (what goes) and the built kernels and plan folder (what
  stays), with `doc_sha256`, the sha256 of the document's bytes. The
  delete sends it back as `expect_doc_sha256` and the serve compares it
  under the project's lock, so a project another tab or serve rewrote
  while the dialog sat open refuses (409 `project_changed`, nothing
  deleted) instead of going unseen. The byte hash, not `updated_ns`, is
  the guard because legacy documents have no `updated_ns`, and a guard
  that is sometimes missing is a delete that sometimes goes unchecked.
  The web UI always sends it (the picker's dialog and the Project pane's
  *delete project* button both dry-run first) and refuses to delete when
  a plan carries none. An API or MCP caller may still delete without a
  guard, as before; `expect_updated_ns` is also accepted.
  The dialog can also delete the built kernels: each one is its own
  fail-closed `artifact_delete`, guarded by the `fingerprint` the project
  plan names for it (`targets[].fingerprint`), and a refusal keeps that
  kernel in scratch and is reported by name. The plan never offers a name the
  serve would read differently (an index entry `../victim` is flagged
  `bad_name`, not listed), and `artifact_delete` refuses any name its
  sanitizer would rewrite, so a delete can only hit the kernel it names.
* **Bulk probe/smoke** (the picker footer): a dry run per kernel BEFORE
  the confirm (a toast counts them), then one confirm naming the kernels
  that can go and the ones the serve refuses, then one guarded delete per
  name. The kernel on screen is skipped, and a kernel rebuilt or made
  again after the check stays.

Every web UI delete path sends its guard (`expect_fingerprint` or
`expect_doc_sha256`), and it refuses to delete when a plan carries none.
API and MCP callers may still delete without one, as before; the MCP
tools describe both guards.

## The server side

| op | runs | writes |
|---|---|---|
| `kernel_new {name, template \| source \| files+main, copy_from?, arch?, gpu_type?, nvcc_flags?, defines?, verify?, dry_run?}` | the artifact lane (it compiles) | a new artifact, its work dir, its catalog row; a template's plan file and inline-SASS patch |
| `kernel_meta {name \| names, archived?, tags?}` | the serve process | the kernel's `meta` head |
| `project_meta {id, category?, archived?}` | the serve process | the project document, through `project_save` |
| `project_delete {id, dry_run?, expect_doc_sha256?, expect_updated_ns?}` | the project lane | the document and its index |
| `artifact_delete {name, dry_run?, expect_fingerprint?}` | the serve process, holding the kernel's family exclusively (`items/family.py`) | the kernel's files and catalog rows |

All five are in `serve/op_schemas.py`, so `GET /api/ops` and the MCP tool
list carry them. Refusals use the standard envelope; the codes a client
acts on: `bad_name`, `name_taken` (409, never an overwrite),
`bad_template`, `template_unavailable` (409), `template_plan`,
`unknown_artifact`, `project_owned`, `unknown_project`,
`catalog_unreadable` (409), `project_changed` (409), `artifact_changed`
(409).

`kernel_new {dry_run: true}` applies the build's own request rules first
(the posted file map, `arch` / `gpu_type`, `nvcc_flags` under the serve's
policy, `defines` and `verify`), so a dry run that says `free` describes a
request the build accepts. `verify` is the build's verify mode, as
`propose_version` takes it ([VERIFY_MODES.md](VERIFY_MODES.md)). A name with a tag word (`lanesmoke1`) refuses while the store is
unreadable, because the empty-tags row that keeps it visible could not be
written; if that write fails after a build anyway, the reply carries
`warnings`. `kernel_meta` re-checks each kernel under the store lock, so a
kernel deleted meanwhile gets no row back.

The two meta ops run in the serve process (`_SERVE_PROCESS_OPS`): each is
a small JSON read-modify-write under its own lock, so an archive click
never waits for a lane worker to spawn.

### The metadata store

Each kernel's row is its `meta` head in the item store (`catalog_heads.py`), and
`<data>/kernel_meta.json` (`lineinfo-split/kernel-meta@1`) is the view rendered from those heads:

```json
{"schema": "lineinfo-split/kernel-meta@1",
 "kernels": {"<artifact name>": {"archived": true, "archived_ns": 0,
                                  "tags": ["probe"]}}}
```

* A short metadata transaction serializes the writers.
* A head that cannot be read refuses every write (`catalog_unreadable`, because the flags it holds must not
  be silently dropped), and its rows read as empty, so the catalog still lists everything.
* `artifact_delete` drops the deleted kernel's row, so a new kernel under that name starts clean.

### Tags

The picker hides kernels tagged `probe` or `smoke` (the footer chip shows
them). The serve owns the tags: a row with a `tags` key is explicit, even
when empty; otherwise the **name default** applies: `probe` or `smoke` at
the end of a word (`lanesmoke1`, `cancelsmoke`, `probe_occupancy` are
tagged; `smokestack`, `probeable` are not). It is the only name rule in
the product; the web UI has none. A one-time migration at serve start
(`migrations.name_tags`) records the name default as explicit tags for
the kernels that exist then. `kernel_new` writes an explicit empty list:
a name somebody typed is never hidden by what it contains.

### Project fields

`category` (string) and `archived` (`true`, or absent) are fields of the
project document. The project@2 validator (`project2_store.validate_project2`)
and the v1 validator hold them to one rule (`catalog_ops.category_error`:
one line, at most 64 characters, blank clears); `revision_of` leaves
them out, so filing or archiving a project never makes a target stale.
A target's optional `group` (1 to 64 printable characters, no leading or
trailing space) is the heading the picker and the breadcrumb list it under;
`revision_of` leaves it out too. The lessons installer
(`demos/lessons/install.py`) sets it to the lesson's part title.
`project_meta` changes them through `_op_project_save` with the
document's `updated_ns` as the `expect_updated_ns` guard (it re-reads and
retries when the document moved), so the save lock, the mirror into the
store and the Project pane's conflict rule all apply. A dialog or
source-pane save round-trips them like any other field.

### What the payloads carry

`/api/subjects`, sparsely (absent means no): a project row carries
`category` and `archived: true`, and its target rows their `group`; a scratch row carries its effective
`tags` and `archived: true`. The `/api/projects` listing carries the two
project fields too.

### After a build: one kernel's rows, not the whole list

`GET /api/subjects?file=<name>.json` answers only the rows a build of that kernel can change, each built by the
same code as the whole list (`serve/subjects.py` `_family_rows`), with `file` echoed. They are the kernel's own
scratch row and its reference twin's, and for a project target its whole project row with every target's scratch
row, because a target's build writes the project document, which moves the revision that every target's freshness
reads. After each build from the Source pane (`livebuild.js`, and a pressed proof in `livearmed.js`) the page puts
those rows in place of the ones it holds (`app_nav.js` `loadSubjectRows`), in a shallow copy, so the list is still
one payload replaced whole. The page reads the whole list instead for a kernel its list does not name yet, for an
answer that lacks a row or project it holds, and for every other change: page load, a new kernel, a delete, an
archive, a rename, a copy, an import, a GPU change, a rebuild from the picker or the notice, the Project pane's
builds, an agent's change and the pair folder. When another project claims an artifact of the kernel's project, the
whole list gives that row the freshness of the last claimant it lists, so the read refuses (409 `shared_artifact`)
and the page reads the whole list; a busy ownership read answers every project row. Each reply carries when the
page asked for it, so a reply that lands late never takes back a row a later read answered, and an older whole list
that fails never empties a list holding a later row. The whole list took 2.4 to 4 s and 2.5 MB on a serve with
435 kernels. The rows read builds only its family's rows, but it still reads every picker head, every metadata
head, the version dates, the project listing and the copy markers of the whole store, so that part of it grows with
the store (on a five-kernel store, 10 SQL reads against the whole list's 30). 

### A cold serve: "loading", never an empty list

`POST /api/projects` and `POST /api/bench_ledger` run in the serve process
too (`_SERVE_PROCESS_OPS`), because on a worker each would wait for a worker
to spawn, and a cold serve's first page once waited 7 to 13 s for its project
list and about 9 s for its stored timing. The bench ledger read rechecks the phase-B gate once it
holds the server gate, like a lane op.

The page asks with the opt-in flag and says what is true while the scan runs: `loadSubjects` (app_nav.js) reads `/api/subjects?loading_ok=1` again after `retry_ms` until it has the list, the Project pane (project.js) shows "loading projects…" and asks again, and the Timing card (timingpane.js) shows "loading timings…" while the stored-timing loader (sassedit.js `loadStoredTiming`)  has its ledger question out.

At start, `serve()` scans the catalog on a background thread
(`serve/subjects.py:Subjects.start_catalog_warm`: the project listing memo, the
`/api/subjects` rows). Until that first pass ends, a read that opts in
(`POST /api/projects {loading_ok: true}`, `GET /api/subjects?loading_ok=1`)
waits up to 0.5 s for it, then answers

```json
{"ok": true, "stage": "loading", "loading": true, "retry_ms": 500,
 "schema": "lineinfo-split/projects@1", "note": "..."}
```

(`lineinfo-split/subjects@1` for subjects) with **no** `projects`,
`scratch` or `count` key: an empty list would read as "no projects" or "no
kernels", which is false. The page shows a neutral "loading projects…" and
asks again after `retry_ms`. A read of the whole list that does not opt in
(an older page, a script) waits for the pass and answers the list, as before.
The MCP `list_kernels` tool reads the list directly and never waits.
A pass that fails still ends the state; a serve that never started a warm-up
(tests, embedded servers) never waits.

The first pass can take longer (34 s was measured on a large serve after a
restart) than the 25 s after which `bootnote.js` reloads a page that has not
booted. So
the boot does not wait for it. A rows read (`GET /api/subjects?file=`) never
waits for the pass and answers that kernel's rows from the code a warm serve
runs (a cold memo's read budget may leave a row's function names or doc for a
later read, as on any cold read). A root serve's log gives its time
(`[serve] a kernel's rows answered during the catalog warm-up in N s`). The
subjects "loading" answer also names `start_kernel`, the shared example kernel
of the code's own manifest (`demos/starting/starting_kernels.toml`), never
anything a store holds, and names none while a new person's starting kernels
are still being built, so that page waits for the whole list. With a
kernel in the link, a saved pick, or, on a first visit, that start kernel, the
page boots on the kernel's rows (`app_nav.js` `bootSubjects`), and the whole
list takes their place when the pass ends. A share link boots on no rows at
all, because its kernel comes from the share store (`GET api/share`), so the
boot reads no rows of any kernel. `loadSubjects` keeps asking while the answer
is "loading", however long the pass takes, every 15 s after the first five
minutes, so the boot's rows stand while those asks keep answering. A
read that fails still empties the subjects until a later list lands. 

## Reorganizing a catalog in bulk

A reorganization is a script over these ops: read `/api/subjects`, then
`project_meta` for categories and archives, `kernel_meta {names,
archived: true}` for kernels, and `artifact_delete` (dry run first) only
where a delete is truly meant. Dry run by default; every action computed
against the current state, so a second run does nothing.

## The GPU choice, the live fork and the deep links

A link that names no kernel here gets a neutral note, a legacy `#kernel=` link
included
("This link names "x", which is not here (it may have been deleted or
expired), so you see "y" instead."). A target that exists but has no build
yet says "is not built yet" instead, and a page whose kernel list failed to
load shows no note, because it cannot judge the link.

* **GPU menus list the open GPUs.** The header selector and the per-run
  selects offer the GPUs the boundary reports `selectable` (its
  `KBOX_MCP_OPEN_GPU_TYPES`); a closed one (A10G on a FAST install) is not
  listed, except the default already chosen. A catalog that marks nothing
  open keeps its whole list (`boundary.js` `listedGpus`).
* **A build of a batch kernel forks to `<name>_live`** and the breadcrumb
  follows. A toast says so once per fork (`liveedit.js` `noteFork`): the
  original is unchanged and later builds go to the `_live` twin. It fires
  when the view moves (phase A), so `verify.mode` manual announces it too.
* **Deep links.** `#kernel=name`, a bare `#name` (also `#name.json`, and
  `#kernel-name` when no kernel is called that) and `#p=&t=` open the
  kernel; the URL is then rewritten to `#p=&t=`. A bare word that matches
  no kernel is ignored (it may be any anchor). A `#p=/#t=` that names no
  target shows a neutral, dismissible note, not the red warning chip.
  `k=` names a function. A page that opens with `k=` as the link's only
  coordinate opens the kernel of that file or kernel name, if there is one,
  so `#k=saxpy` opens the kernel saxpy. Otherwise the value is a function of
  the kernel the page opens, which shows the "function is not here" note
  when it lacks it. An edit of the address to a lone `k=` changes nothing
  (`app_state.js` `subjectFromHash`).
