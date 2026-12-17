# Pair loop: a person and a local agent on one live kernel

A local agent edits a kernel's source and its inline SASS in a folder on the person's computer, while CUDA Explorer,
open beside it in the browser, shows the live kernel. The agent asks for builds and runs by writing one JSON request
to the folder's `go` file, and reads every answer back from `kscope-state.json` in the same folder. The person sees
each build and result as it lands, can change the code too, and points at lines for the agent. No MCP is needed,
though where the serve offers MCP the agent can use its tools as well. The design record is
[design/PAIR_LOOP_DESIGN.md](design/PAIR_LOOP_DESIGN.md).

## The agent's guide

The page writes a complete guide for the agent into the folder, `kscope-guide.md`, at every pick, so it always
matches the CUDA Explorer that answers the folder. It is `webui/pairguide.md` with the kernel's facts filled in (its
name, function, sources, launch plans and GPU, and this CUDA Explorer's address), and it covers what the person sees,
the whole protocol below with every state, refusal and result, inline SASS in depth, the method for making a kernel
faster and proving it correct, where to find more in a CUDA Explorer checkout, and a prompt that starts a session.
Beside it the page writes, at every pick, this server's inline SASS reference (`kscope-sass-reference.txt`), its SASS
atlas cheat sheet (`kscope-sass-atlas.md`) and the agent's request helper, `kgo.py` (from `webui/kgo.py`). Only when
the folder has none, it also writes an `AGENTS.md` (which Codex reads by itself), and a `CLAUDE.md` and a `GEMINI.md`
of `@AGENTS.md` and `@kscope-guide.md` (which Claude Code and Gemini read by themselves), so an agent started in the
folder finds its instructions with no prompt at all. The person's own files of those names are never replaced. To
start a session, open a terminal in the folder, start a coding agent such as Claude Code or Codex, and paste the
prompt from the guide's "Start a session".

## For agents

1. Wait until `kscope-state.json` exists (in an agent workspace, until it says `"ready": true`).
2. Read the state first, then the files. Edit the files in the folder. Then write one request to `go`, with an id you never used before, by writing a
   temporary file and renaming it over `go`.
3. Wait until `requests["<id>"].state` in `kscope-state.json` is `done`, `refused`, `cancelled`, `stopped` or
   `superseded`, then read the answer. Write the next request only after the state names the last one, because the
   page reads `go` every 50 ms and a request written over before it was read never runs. The helper `kgo.py`, which
   the page writes into the folder, does steps 2 and 3 and sends nothing while the last request it sent is unfinished.

Read `human_diff` first and treat the person's edits as intent to follow or extend. Then read the files.
Copy that state's `base` token into your request. If the person edited after that look, the whole request is
refused and nothing is applied or run. Read `human_diff` and the files, redo your change on the current code,
and send it with a new id and the latest state's `base`. The page writes the person's typing to the files, so they
hold it, unsaved and unbuilt edits included, once a publication has named it in `sources` (the page never writes a
text to a file before that, so a reload can tell its own write from yours). A file that `not_on_disk` names is the
exception: read its current
text in `sources` in `kscope-extra.json`, and use its line numbers. Read the state again after each request because
the person can edit while it runs.
Tell them what you extended, for example “Applied your change on line 42 to the else branch as well”.

Include `base` in each request below. One request may mix the keys. `cancel` and `focus` take effect when the page
reads the request, and the rest runs in this order: `add`, then `set`, then `plan`, then a build if the source changed,
then `want`'s kinds, then `get`'s fetches.

**Build:**

```json
{"id": "b1", "want": ["build"]}
```

`latest.build` says `ok` (or `why` not) and the registers per function. A request after a source edit builds first,
asked or not, and a request that changes no source runs on the current build.

**Set the launch, then time it.** Write the launch plan to `launch.toml`. To start from the plan the page has now,
send `{"id": "p0", "get": ["plan"]}`, which writes it to `kscope-results/p0.plan.json`: its `source` is the plan as
TOML, explained line by line. Set the real problem size, grid, block and inputs, and delete each `PLACEHOLDER` mark,
because a plan that still has one refuses to time. Then:

```json
{"id": "t1", "plan": "launch.toml", "want": ["time"]}
```

`plan` saves the file as the kernel's launch plan before anything runs, and `requests["t1"].plan` says
`{ok, why, file}`. Editing `launch.toml` without sending `plan` changes nothing. `want: ["time"]` times the kernel
whatever the plan's `bench` key says. `latest.time.median_us` is the time, and once an earlier time of the same
launch exists, `vs_baseline` is the change from the first one. `latest.time.verdict` is the serve's own call on the
change, which takes the noise into account (`FASTER`, `SLOWER`, `PARITY` or `INCONCLUSIVE`), and `outputs` says
whether the time's outputs were checked.
In an agent workspace every GPU kind refuses until a plan is saved. Elsewhere, with no plan, a time runs the built-in
launch of 1 block of 32 threads and `latest.time.warning` says so.

**Time the code against an earlier version of it, in one GPU dispatch.** A verdict against the previous run needs
that run on the same board, which a cloud GPU often does not give, and a second time of the same code is judged
against its own first time. Name the version to beat instead, the part of a state's `base` before the colon:

```json
{"id": "t2", "want": ["time"], "against": "v_3d7e9a1b2c3d"}
```

The page times that version's saved state and the saved state of the build on screen in one dispatch, in
alternating ABBA rounds on one board, as the Timing tab's **Time against…** does, and the person sees the pair's
card. Both sides are saved states, so a build of the same kernel in another tab never becomes the side that is timed.
The code now's outputs are judged against that version's outputs by name, with the code now's tolerances, so the
call needs no `[expected]` outputs in the plan, and each side is also checked against the plan's `[expected]` when
it has some. `latest.time` then holds the code now's time, `outputs` is the pair's own reading, the worst of those checks, and `outputs_against` names the version.
Its `verdict` is the pair's call: `{call, delta_pct, noise_pct, against: "v_3d7e9a1b2c3d", rounds, against_us}`,
where a negative `delta_pct` is faster and `against_us` is the earlier version's median. When the outputs failed,
`ok` is false and `why` says which: the code now's outputs differ from the version's (with the worst output), or a
side failed the plan's expected outputs, which two versions that agree on the same wrong values do.

A version means the first build the page showed it with, since it paired the folder, the code it started with
included. For an inline SASS kernel that is its patched build, never the marker build on screen while the patch is
applied. So after a rebuild of the same source with other compiler settings (a register limit, say), the version you
noted before is that first build, timed against the build on screen. A time is refused, with the reason in
`requests[id].refused`, when:

- the page never saw the version built since it paired the folder;
- both sides are the same build, because nothing was rebuilt since the version was noted;
- the build on screen has no saved state, because the page's catalog named none 10 s after the build (the time waits
  that long for it, and `version_ids` in `kscope-extra.json` names the build once it has one; when it already names
  the code now, the build on screen is another one, such as in look mode or with other compiler settings, so the
  refusal says asking again does not help), or its inline SASS patch has not landed.

When the serve itself turns the pair down, the time is done and `latest.time` says so, with `ok` false, `why` the
cause and `code` the serve's refusal code. The usual cause is a kernel signature change, `const` added to a pointer
included: the two kernels then take other arguments, so they cannot run on one set of buffers. `why` says so and to
build a version of the old code with the same signature change and time against that, followed by the serve's own
words, and `buffers` names the buffers when the serve does.

`against` without `time` refuses the request. `get: ["time"]` then writes the stored pair (`bench_ledger {pair}`), and so does a `{"kind": "time", "id": ...}`
fetch of an older pair, because its stored run says it is one.

**Edit the SASS.** Write a `__sass__` block in the source, then build and time it:

```cuda
float v = x[i];
__sass__(inout(v)) {
    FADD $v, $v, 1
}
y[i] = v;
```

```json
{"id": "s1", "want": ["build", "time"]}
```

A block names the CUDA variables it reads and writes (`in`, `out`, `inout`) and uses them as `$name`. The build
patches its lines into the cubin, or `latest.build.why` says why it refused, with the refusal's `code` (such as
`write_to_in` or `sched`) and, when the serve has one, the fix as `hint`. The CUDA Explorer MCP tool
`help {topic: "inline_sass"}` holds the whole syntax (scratch registers, control spans, scheduling).

**Check that the outputs are right:**

```json
{"id": "r1", "want": ["check"]}
```

A check is the page's plain Run, untimed, so its outputs are compared as a Run of the person's would compare them
(`studio/kernelscope/webui/launchrules.js:compareOf`). The person's **compare** selector (`#lxCompareSel`, saved per
kernel in `ks:compare@2`) decides. The [default](COMPARISONS.md) is `off` except for tutorials and marked
starting kernels with a source reference. Those start on `"stated"`. `"ref"` (shown as `ref · source ref`,
`ref · <id>` or `ref (nothing pinned)`) compares against what a person or an agent pinned (`ref:<name>`), `"stated"`
(`source ref (else)`) compares against the source's `else`/`__ref__` twin (`ref: "stated"`), `"original"` compares
against the unpatched original beside a SASS patch (refused inline when original is the marker twin), `"stateB"`
(`state B · <id>`) compares against state B, and `"none"` (`off`) runs alone. There is no silent fallback: a choice the
check cannot use now is refused in the words the page shows in `#lxCmpWarn`. The plan's `[expected]` outputs are checked as well unless the person unchecked the
**expected** box (`#lxExpected`, persisted in `ks:expected@1`, setting `expected: false` on the dispatch), and they alone
judge a solo run that still checks expected. `latest.check.ok` is true only when the outputs passed, `against` says what they were compared with, and
`why` says what went wrong, including when it was the expected outputs that failed. A check that compared nothing
stays `ok: false`, and `say` and its history file call it unchecked, not failed. A check is allowed whenever `time`
is, and `get: ["check"]` writes the stored run with `comparison`, each output's comparison from the run's reply in
the serve's own names. A compare's row (`against` is `reference` or `original`) has `identical`, `within_tol`,
`n_diff`, `n_bad` (beyond the tolerance), `max_abs_diff`, `max_rel_diff`, `first_diff_index`, `atol`, `rtol` and up to
three `first_diffs` (`{idx, out, ref, abs, rel}`, where `out` is the code's value), with `values` around the first
difference. A row judged by the plan's `[expected]` (`against: "expected"`) has that check's `pass`, `exact`,
`n_diff`, `n_bad`, `max_abs`, `max_rel` and `first_diffs`. The comparison comes from the run's stored record, so it
survives a reload. A check that compared nothing, or a run stored before records kept it, comes back as
`comparison: null` with `comparison_why` saying so. A stored block trace's SASS side has the same kind of `comparison`
from `trace_get`: what `latest.cuda_trace.diff` sums up, each point's values on both sides (`points`), and both sides'
trace ids (`sides`).

**Read the SASS that nvcc made:**

```json
{"id": "a1", "want": ["build"], "get": ["sass", {"kind": "sass", "args": {"src": "kernel.cu:40-52"}}]}
```

`kscope-results/a1.sass.json` holds the function on screen's listing for the code now, as `text`: one instruction
per line with its address, its control bits as a `__sass__` control span (`{S4 Y W0 R- B1}`, as the SASS pane's
copy writes it) and, after `//`, the source line it maps to. A word that sets the reserved scoreboard 6, which no
span can hold, has no span. `args` keeps part of it: `from` and `to` (addresses) or `src` (a line or lines). A fetch of
code that is not built yet refuses, so build in the same request.

**See where the cycles go (the Warp timeline), and fetch the whole result:**

```json
{"id": "k1", "want": ["ktime"], "get": ["ktime"]}
```

`latest.ktime.top_waits` names the biggest waits by the instruction waited on (`at` is `file:line`, plus `sass` and
`pc`). `requests["k1"].files.ktime` names the whole result's file in `kscope-results/`.

**Change a setting.** Here the Warp timeline's capture mode changes, and the timeline runs with it:

```json
{"id": "c1", "set": {"ktime.capture.capture_mode": "lifetime"}, "want": ["ktime"]}
```

`requests["c1"].set` is `{applied: {id: value}, refused: {id: why}}`. `settings` in `kscope-extra.json` holds every
setting's value by id, and `{"id": "g1", "get": ["settings"]}` writes the whole table (the [Settings](#settings) section).

**Add a file.** Write the new file into the folder, then name it in `add`, with the edit that uses it:

```json
{"id": "f1", "add": ["include/util.h"], "want": ["build"]}
```

The page reads each named file when it reads `go`, and before the rest of the request runs it adds them all to the
kernel in one save, with its own session (`pairloop.js` `addFiles`, whose only fork is that save). A target of a project
gets them in its project document as the person's Files & targets dialog adds a file (`webui/projectdialog.js` `mutate`:
`project_load`, then `project_save` with `expect_updated_ns`, then `kscope:project-built`), and the document's
`extra.agent_files` lists, sorted, the files `add` made, which nothing on screen shows. A kernel of its own (made by
New, `kernel_new` or a `recompile`) has no project document, since its files are its build's, so the save is one build
through the page's own route with its files and the new ones (`livebuild.js` `opts.add`, a `recompile` with `files` and
`main`, a one-file kernel's source going by its own main path). Such a kernel carries no tag of what `add` made: its
artifact and its build record hold the compiler's output and settings, and neither has a place for it. Either way each
file opens as a source tab, the folder's `kscope-project.json` names it, the watch reads it, and `sources` holds it, so
from then on the agent changes it in place like any other file. The person sees a toast, "Agent added ...".
`requests["f1"].add` is `{added: [file], refused: {file: why}}`.

The add's build of a kernel of its own follows one rule: the serve saves it whatever the page then does, so the page
holds what the store holds. The build is unphased, so nothing of it shows before the serve verified and saved it. The
page loads the saved build whenever it still shows the kernel, even when the person typed while it built (the typing
never cancels it), and the person's text stays their newer edit on top of it (`liveedit.js` `setKernel`, below). The
files that build read are then added, and since such a kernel is the files its build reads, there is no check before
the build: a file the build did not read (no file includes it, or its `#include` is under `#if`) is refused after it,
and only that case can add some files and refuse others. The build is the request's build, judged on the files it holds,
so a plain add sends one build. A compiler setting in the same request (a setting whose spec says `build`) lands after
the add and builds once more, and its refusal, such as a busy serve's, is the request's build's and leaves the add. When
the person typed during the add's build, the request's build and kinds are refused as taken over by a newer edit, as any
request's are. When the serve saved the build but the page did not load it (the page left the kernel, or the load
failed), the files are refused with `ADD_WHY.unloaded`, which says they are the kernel's once the page shows them. A
kernel made from a file elsewhere on the serve (its main path absolute or above its folder, which `filewatch.js`
`savePaths` cuts to a folder name) refuses the add before any build, because a build of it with files would rename the
person's file.

`add` only makes files: it never writes over, renames or deletes one. It adds all its files or none. Names are compared
in any case, because a folder on macOS or Windows holds `Go` and `go` as one file. A name refuses when the project
already has it, when it is no relative path inside the folder (`webui/pairfolder.js` `relOk`), when its first part is
one of the names `webui/pairloop.js` `RESERVED` keeps (the pair's own files, `PAIR_NAMES`: `go`, `kgo.py`,
`kscope-project.json`, `kscope-workspace.json`, `kscope-state.json`, `kscope-extra.json`, `kscope-history`,
`kscope-results`, `kscope-guide.md`, `kscope-sass-reference.txt` and `kscope-sass-atlas.md`, and the agent guides an agent workspace keeps out
of its sources, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` and `AGENT.md`), when it is a launch plan (a `.toml` file, or a plan the
manifest names) or `__proto__`, and when the file cannot be read or is over 1 MiB, which is the serve's cap on one
project file. A project's save refuses in the serve's own words and code (its caps of 1 MiB a file, 4 MiB a project and
128 files, its path rules, a path of at most 64 parts, 255 bytes a part and 1,024 bytes among them, its include guard),
and when the document moved between the load and the save, with words that say to send the request again. A kernel
of its own refuses when its build fails, is not verified or does not start,
and the refusal gives the build's own words in parentheses, the compiler's first error (as `pairloop_logic.js` `whyOf`
shortens it, the serve's scratch root dropped from the file's path) for a compile that failed, which `refused.build`
repeats (`serve/validate.py` `_materialize_files` refuses 128 files, the same path rule and the include guard). Either
way `added` is empty, each name says why, the request ends `refused`, and its `set`, `plan`, build, kinds and fetches do
not run. Its `cancel` and `focus` have taken effect already, because the page applies them when it reads `go`. The
agent's edits to the kernel's other files are not part of the request, so they have landed in the editor already: the
agent puts them back, or fixes the add and sends the request again. A request on a base from before the person's latest
edit is refused whole, as any request is, and adds nothing. A failed build of a kernel of its own stores no build, so
the kernel's version and tabs never hold the files, but the serve keeps that attempt's text as the kernel's saved text
until its next build, as it does for every failed build, which the rebuild operation would build. Kernels that
cannot build (an import, a reference twin, a saved state on screen) cannot take `add` either, and say so in the build's
words.

The arrival of an added file's tab with the text the add saved is the agent's change, whenever the tab arrives and
whatever else changes in the same look (`pairloop.js` `refresh` judges each such file on its own), so `human_diff` never
shows it. An agent workspace's binding names the file too. A rename in the Files & targets dialog moves the file's tag,
and a removal drops it. The first build that includes a project file a header names for the first time gives the kernel
a new file set, which LiveEdit takes for a newer edit, so when a build ends stale, a file joined its file set,
and the code is still the code it built, the page builds again, three builds at most. The add's own build of a kernel of
its own keeps its document instead, so it is never built again. When a kernel comes back in another shape than its
document last showed (one file as files, files as one, or a file more), each file new to the shape starts from the
build's text, whatever model an earlier shape left under its key, and the main file, when its key changed, carries the
person's unsaved edit: its text in the old shape when that differs from what the build was sent (the build's own
artifact, an undo back to an older text included) or from the old base (any other load, such as opening the kernel
again after leaving it while the add built).

**Point the person at a line:** `{"focus": "kernel.cu:87"}` or `{"focus": "sass:0x02f0"}`, with no id needed. The
page scrolls there and marks the line purple for a few seconds.

**Cancel:** `{"cancel": ["t1"]}`. What has not been sent to the GPU is cancelled, and what is running finishes.


## The protocol (kscope-pair@2)

### The request

| key | meaning |
|---|---|
| `id` | any string, echoed in `requests`. A request runs once per id, so a reload or a second read changes nothing. A request with `want`, `add`, `set`, `plan` or `get` needs one, and `focus` or `cancel` alone does not |
| `add` | new files the agent wrote in the folder, by their paths there (`["include/util.h"]`), added to the kernel before anything else runs (to its project, or by a build of a kernel of its own). It only makes files, and adds all or none ([Add a file](#for-agents)) |
| `want` | `build`, `time`, `check` (an untimed run whose outputs are compared), `ktime` (the Warp timeline), `ncu`, `sass_trace`, `cuda_trace`. A build is always allowed, `check` whenever `time` is, and the others only when the person allows them. `time` runs first and the others in the order asked |
| `set` | `{setting id: value}`, applied first |
| `plan` | a `.toml` file in the folder (`"launch.toml"`), saved as the launch plan before the kinds run. A broken plan, a missing file or the person's unsaved edits in the Launch pane refuse the request's kinds |
| `get` | results to fetch whole into `kscope-results/`, after the kinds: `plan`, `plan_keys` (every launch plan key with its values, default, example and the plan check's answer to a wrong value, from `GET /api/plan_keys?format=json`), `settings`, `selection`, `sass` (the listing on screen of the code now, as text; `args` `from` and `to` or `src` keep part of it), `results` (the kernel's earlier results of every kind and version, through `runs {name, kinds, rows_limit}` and `trace_list`, each row with `get`, the entry that fetches it whole, and `entry`, the page's words for it from `resultentry.js` in the person's local time; `args` take only `function` and `limit`), `time`, `check`, `ktime`, `ncu`, `sass_trace`, `cuda_trace` (the current code's), or `{"kind": "ktime", "id": "<an id from kscope-history>", "args": {...}}` for an older one |
| `against` | a version of this kernel's code (`v_` and 12 hex digits, the part of a state's `base` before the colon; the whole `base` works too), with `time` in `want`: the time is one dispatch of that version's first build against the build on screen, the code now's outputs are judged against the version's, and its verdict is that pair's call. Without `time` in `want`, or in another form, the request is refused |
| `mode` | `fast` (time rides the build, the default) or `cheap` (the fewest GPU dispatches, so time and the Warp timeline share one, and a kind that already has a result for this code is not run again, except `check` and a time `against` a version) |
| `base` | the state’s `base` token you read before the files. Unseen edits or an unknown or expired base refuse the whole request. Without `base`, the page compares with your last accepted view |
| `focus` | a source line or a SASS address to show the person |
| `cancel` | request ids to cancel |

A request that builds, runs or saves a plan first needs the serve's status, which a page that is still loading may not
have yet. It waits up to 10 s for it, with `why` saying so, and is otherwise refused with the reason in `refused`
(its settings and fetches still go). A request then starts once the page's own work has ended (a build, a run). A
request still waiting when a newer one with newer code arrives is `superseded`, so one build runs, for the newest
code. A request of fetches or settings alone builds nothing.

### The state

The page publishes its picture as two files. `kscope-state.json` holds what you read every time, and each of its
small keys that is null or empty unless you must act on it now. `kscope-extra.json` holds the rest
([below](#the-extra-file)). Both carry the same `base` and `seq`, and the page writes the extra file first, so a
state never sits beside an older extra file.

| key in `kscope-state.json` | what it holds |
|---|---|
| `schema`, `seq`, `kernel` | `kscope-pair@2`; the publication's number, which grows with each one; the kernel the page shows |
| `alive_at` | the time of the page's last write, which it makes at least every 15 s while it holds the folder. A write that only refreshes it keeps `seq` and `base` and touches no other file, so a quiet page never ages out the agent's base. A browser runs a hidden tab's timers about once a minute, so an `alive_at` more than about 90 s old means the page is hidden, stuck or closed |
| `requests["<id>"]` | `state`; `done` (the kinds that ran; a build shows in `latest.build` instead), `pending`, `refused` (`{kind: why}`; `build` when a build it asked for did not start or failed), `cancelled`; `plan`, `set`, `files` (each fetch's file), `not_fetched` (`{kind: why}`); `results` (`{kind: result}`: what each kind of this request got, kept when `latest` drops it for newer code, in short: its run's `id`, `version`, `ok`, `median_us` or the check's `word`, and for a build `unverified` and the number of `warnings`; the history file written when it landed holds it whole). The newest 20 are kept |
| `latest.<kind>` | the newest result of `build`, `time`, `check`, `ktime`, `ncu`, `sass_trace` or `cuda_trace` for the code now: `ok` or `why`, a few numbers, its `id`, and `by` (`agent` or `human`). GPU results carry `device`, the compact catalog label when its board ran and otherwise the actual board name, or `gpu_type`, the routing label, when no device identity was reported |
| `edited_by`, `human_diff` | `human` when the person has pending changes since your last look. Read their unified diff first and treat it as intent to follow or extend. Its new-side lines match the current text; Undo removes reverted changes |
| `not_on_disk` | files whose current text could not be written to disk. Read those files' text in `sources` in `kscope-extra.json`; a request landing one while typing is unsynced is refused |
| `base_warning` | an unavailable `base`; read the pending diff and current text before continuing |
| `human_focus` | what the person points at: `kernel.cu:87` (their cursor) or `sass:0x02f0` (a pinned SASS row) |
| `human_selection` | the SASS lines the person selected for you ([below](#the-persons-sass-selection)), or null |
| `say` | the results for the current code as one sentence to speak to the person |
| `ready` | in an agent workspace only: true once the page watches `go` and every source file, so you can start |
| `go_error`, `go_error_id` | why the last `go` was not a request (not JSON, `want` without an `id`, or an `id` older than the newest 20 requests sent again), and that go's `id`, or null when it had none |
| `base` | a unique token for this state publication. Copy it into the request’s `base`, even when the code is unchanged |

These fields of `latest` are the ones to branch on. Each comes from the serve's own reply, so it means what the serve
means by it.

| field | what it holds |
|---|---|
| `latest.check.ok`, `why` | true when the outputs passed every check that ran (`outputs` is `pass` or `identical`). Otherwise `why` says what went wrong: the run failed, the outputs do not match, they were not all judged, or nothing was there to compare them with |
| `latest.check.outputs` | the serve's reading of the outputs: `pass`, `identical`, `fail`, `differ`, `unverified`, `unknown`, `incomplete`, `ran` (nothing judged them), `none`, or `error` (the run failed) |
| `latest.check.word` | for a comparison, the serve's word for it (`run_outcome.py:compare_word`), which tells the passes apart: `identical`, `identical in a sample`, `within tolerance` or `passed`, and `different` or `failed` |
| `latest.check.against` | `reference` (the pinned reference ran beside the kernel), `original` (the original ran beside a SASS patch), `expected` (only the plan's `[expected]` outputs judged them), or null |
| `latest.check.compared`, `differ`, `worst`, `note` | how many buffers were compared, how many differ, the first wrong one as `{name, abs}`, and the serve's note |
| `latest.time.verdict` | `{call, delta_pct, noise_pct, against}`: the serve's call (`FASTER`, `SLOWER`, `PARITY`, `INCONCLUSIVE`, or null), the change and the noise in percent with one decimal (a negative change is faster), and `against`, which is `previous` (the previous correct run of this kernel at this launch on this GPU) or, for a patched run, `original` or `reference` in the same dispatch. With no call or `INCONCLUSIVE`, `why` says why. `against_us` is the other side's median (the previous run's, or side 0's), `against_run` the previous run's id, `against_request` the id of this folder's request that made that run (null when none of the newest 20 did), and `unchecked: true` says a side had nothing to check its outputs against, so a `FASTER` is of an unchecked result |
| `latest.time.verdict` of a time `against` a version | the pair's call: `{call, delta_pct, noise_pct, against: "<the version>", rounds, against_us}`, with `why` and `why_code` when it made none and `unchecked` as above. `latest.time.via` is `pair`, the time itself is the code now's, `outputs` is the judgement of the code now's outputs against the version's, and `outputs_against` names that version |
| `latest.time.outputs` | the serve's reading of the timed run's outputs, as in `latest.check.outputs`, when the reply has one |
| `latest.build.code`, `hint` | for an inline SASS patch the serve refused, its refusal code (the specific one, such as `write_to_in`, else the stage's, such as `REFUSED_BIND`) and the fix when the serve gives one. A compiler error has neither |
| `latest.build.warnings`, `unverified` | for an inline SASS patch that landed, the engine's warnings as short strings, and `true` when its schedule was forced past what the scheduler could verify. Each is there only when the patch reply has it |
| `latest.cuda_trace.verdict` | the block trace's one verdict (`trace.py:trace_verdict`): `equal`, `differs` or `not_compared`. `not_compared` is neither a pass nor a failure, so `ok` is null and `why` says what went uncompared (a block with no `else`, lines an edit moved, different inputs) |
| `latest.cuda_trace.diff` | for a block trace (`__sass__` blocks with an `else`), how the SASS side compared with the CUDA side: `identical` (true, false, or null when no reference ran), `complete` (false when a capture kept only part, with `partial` saying why), `inputs_differ` when the two ran on other inputs, the diverged and compared thread counts, and `first`, the first difference: the `__sass__` `block`, `at` (`file:line`), the `point`, the `thread_block`, `thread` and `lane`, and the two values as `sass` and `cuda`. `complete` is null when the serve did not say. `ok` and `diff` are the function on screen's (none when it has no block trace of its own), and `other_kernels_differ` names any other block kernel whose sides differ. `get: ["cuda_trace"]` adds the capture's whole comparison from the stored trace as `comparison`, or `comparison: null` with `comparison_why` when its record holds none |

### The extra file

Open `kscope-extra.json` only when you need one of its keys: the text of a file that `not_on_disk` names, which
kinds the person allows, or the settings' values. Check that its `base` is the state's `base`. If not, the page is
between its two writes, so read both again.

| key in `kscope-extra.json` | what it holds |
|---|---|
| `schema`, `seq`, `base`, `kernel` | `kscope-pair-extra@1`, and the `seq`, `base` and `kernel` of the state it was published with |
| `sources` | every file's current Source text by folder path, whether saved or built. This is authoritative when file write-back is waiting or conflicted |
| `settings` | every setting's value by id |
| `allowed`, `mode` | the kinds the person lets you run (the others refuse with `not allowed`) and the default mode |
| `version` | the code's content id, a hash of every source file. It remains the same when the same text returns |
| `since_agent` | the code's version at your last request |
| `conflicts` | the person's edits that could not be written back, one line per file. Each such file is also in the state's `not_on_disk` |
| `baselines` | the first time of each launch this session, which `latest.time.vs_baseline` compares with |
| `history`, `previous` | the newest file in `kscope-history/` and the one before |
| `workspace`, `built`, `launch` | in an agent workspace, the folder's binding, whether a build has run, and `launch` (`{configured, function, compare_against, expected}`, read from the bag the next Run would send: `compare_against` is `"ref"`, `"stated"`, `"original"` or `"stateB"` while that Run can use the chosen target, and null while it would run alone, with compare off or a target it cannot use now, which the Run refuses; `expected` is false only when `#lxExpected` is unticked over a plan with `[expected]`) |
| `version_ids`, `human_base`, `go_read`, `agent_seq`, `written_back` | the page's own, for a reload ([Reloads](#reloads)): the serve's saved state of each code version it saw built, while the person has edits you have not seen the text they are measured from, the id of the last `go` the page read, which a reload counts as read, the seq of the first publication after the agent's last change, so a base of the code now from it on stays good, and, for each file, a hash and the modification time of the folder text the page last wrote back or read |

`kscope-history/` holds one file per new result, named by time, version, who and headline, so an older result stays
readable after the state has moved on. Each holds the picture as it was then, the keys of both files in one document
(`kscope-pair@1`), without `sources`, `version_ids` or `human_base`. A fetched file over 64 KB is an outline whose stubs name the page files that
hold each cut part: `{"$page": file}` or `{"$pages": [first, last], "files": "<base>.p<N>.json"}`.

### Settings

Every setting the page lets the person change is a row of one table, and the agent reads and changes nearly all of
them: views, filters, the SASS pane's columns, the compiler card, the Warp timeline capture options
(`ktime.capture.<key>`, for the kernel on screen), NCU sections and the rest. `get: ["settings"]` writes each row's
section, label, type, value, default, options, bounds and help. Where the serve offers MCP, the tool
`page_settings {name}` returns the same table, which the page reports while the folder is attached: at once when it
changes, and every 5 minutes, from a hidden tab too. The serve keeps a table 30 minutes after its last report. On a
people front the 5-minute report is the page's own poll, which moves no clock and never starts a stopped serve, so
the person's serve still stops 15 minutes after their last request, and the serve that starts again later holds no
table. The page sends it again at once when it sees the serve came back (its activity poll, in a visible tab), and
as a plain write at the person's next press. An agent whose call started the serve while the tab was hidden gets
`no_page` until the next 5-minute report, so for at most 5 minutes. Otherwise the tool answers `no_page` only when no
page has had the folder attached for 30 minutes. A report that fails goes again 2, 4, 8, 16 and 32 seconds later, or
after the answer's `Retry-After`, so a release's drain does not lose a changed table.
Perf and power controls are `plan.bench.*` rows in plan units (`bench.benchtime` is in seconds). Change them by
editing `launch.toml` and sending `plan`, so the settings and the saved launch stay together.

A value of the wrong kind or shape is refused, and a select's refusal names its options. These rows stay the person's
and refuse too: the server's settings, the person's controls over the agent (`pair.agent`, `pair.allow`,
`watch.conflict`), what runs on the GPU by itself (`edit.autoRecompile`, `edit.then`, `perf.steps`, `sme.afterApply`),
GPU time limits and
spending choices, and a launch plan row (`plan.*`), which changes by editing the plan file and sending `plan`. A
compiler setting is saved before the request's kinds run, and they run on a build with it. So is "Split mode":
`{"id": "s1", "set": {"edit.splitMode": "off"}, "want": ["time"]}` times a build of the source as written, with
statement lines and no split or proof, and the person's own builds follow it until it is set back
([SETTINGS.md](SETTINGS.md) "Split mode"). The page shows each change
at once, says "Agent set ..." in a toast, flashes the control purple, and marks the row in the settings dialog until
the person changes it. [SETTINGS.md](SETTINGS.md) "Pane rows and the agent's table" says how a row joins the table.

### The person's SASS selection

The person selects SASS lines in the SASS pane (a click, Shift+click for a range, Ctrl+click or Cmd+click for more
ranges) and the state hands them to you:

```json
"human_selection": {"function": "saxpy", "lines": 3, "ranges": [
  {"from": "0x0070", "to": "0x0090", "lines": [
    {"pc": "0x0070", "sass": "LDG.E R2, desc[UR4][R2.64] ;", "src": "saxpy.cu:3"}, ...]}],
  "gone": [{"pc": "0x00a0", "sass": "FMUL R5, R2, 2 ;", "src": "saxpy.cu:4"}]}
```

A rebuild keeps each selected line that the new listing still has, wherever it moved. A selected line that the
rebuild changed or removed moves to `gone`, with its old address and text. Past 256 lines the rest are counted in
`lines_omitted`, and `{"id": "l1", "get": ["selection"]}` writes them all.

### The folder

| file | written by | what |
|---|---|---|
| `go` | the agent | one request |
| `kscope-state.json` | the page, on every change | the state above |
| `kscope-extra.json` | the page, on every change, just before the state | [the extra file](#the-extra-file): the sources, the settings and the rest |
| `kscope-history/` | the page | one file per new result, keeping the newest `pair.history` (50) |
| `kscope-results/` | the page | `get`'s fetches and plan saves, per request |
| `launch.toml`, `launch.<function>.toml` | the page when it makes the folder, then the agent | the launch plans: the function on screen's, which a request's `plan` names, and each other function's |
| `kscope-project.json` | the page | the manifest: the kernel, its project, sources, plans, build record and state, so a later pick opens it or makes it again |
| `kscope-guide.md`, `kscope-sass-reference.txt`, `kscope-sass-atlas.md`, `kgo.py` | the page, at every pick | [the agent's guide](#the-agents-guide), the inline SASS reference, the SASS atlas cheat sheet and the agent's request helper |
| `AGENTS.md`, `CLAUDE.md`, `GEMINI.md` | the page, when the folder has none | point Codex, Claude Code and Gemini at the guide |
| `kscope-workspace.json` | the page, in an agent workspace | the workspace's binding (deployment, project, entry, source paths) |

The person's typing goes back to its watched file before the page publishes a version. If a watched change is
waiting for go or the disk changed again, `not_on_disk` names that file. Read its current text in `sources` in
`kscope-extra.json`.
A JSON request is checked against the whole project before files land or any action runs. When the agent missed
the person's latest edits, `requests[id].state` is `refused`. Its `why` tells the agent to read `human_diff` and
the files, redo the change, and send it with the latest state’s `base` token. The page restores the person's current
text only while disk still holds the exact stale text it read. It never releases a refused change later.
The conflict setting applies to plain watched files and text triggers, which have no request answer channel.

The Agent controls reserve a row for “Your edits for the agent: N lines”. It counts changed lines on the new side,
plus deletions that nothing replaced. Click it to open Diff’s “Your edits for the agent” view.
The Diff history selector also keeps Versions, Runs and Agent changes available. A reserved line reports a returned change.
Each document keeps its agent view and pending edits in this page's memory when you switch kernels. The page keeps
every state and result-history base for up to an hour within a 16 MiB source budget per document, and a base after
the agent's last change for as long as the code is still its code, across a reload too; unchanged
publications share their source snapshot and count once, so cursor movement and request progress do not evict bases.
An older code snapshot can expire to stay within that budget. A bare content hash (the state's `version`) is not a base,
because it names no publication, so a go sending one is refused. No comparison or snapshots go to browser storage or to the server.
The chosen local agent folder holds the source and replies shared with the agent.

### Reloads

A reload loses the page's memory, but not the session's place, because the place is kept in the serve's records and in
the folder. When the same folder is picked again the page reads back what its last publication wrote:

- `version_ids` in `kscope-extra.json` names each saved state, so a time `against` an earlier version still pins the
  first build the page saw of it. The state itself lives in the serve, and a state the serve has since deleted refuses
  in the serve's words.
- `human_base` and `since_agent` say what the person's edits are measured from, so `human_diff` still shows an edit the
  agent has not seen, and "Your edits for the agent" still counts it. The folder's text lands again after the editor
  opens on the store's text, and that landing is nobody's edit, because it is the code the last publication showed.
  While such an edit is held, the person's text goes back into each source's editor as soon as the pair is attached,
  whichever row watches the file (a folder file or a serve watch kept from before the reload). A folder text
  that differs from it (the agent's change, written while the page was away, on its older view) does not land, and
  waits for its `go` as it would without a reload, so a `go` from before the edit is refused and nothing is lost. A folder text that is the page's own, its last write-back or the agent's view it read, by text and
  modification time (`written_back`), is no change of the agent's: it waits for nothing, and the person's text is
  written over it. A new pair of the
  same folder after Stop, or a switch away and back, keeps typing the agent has not seen in the same way. A `go` read while such a
  file's editor is not ready yet waits until the person's text is back in it, for up to 5 seconds, so its answer
  covers that file. A refusal sent after that still covers it: the folder's text is written back over when the editor
  comes. With no
  such edit, the
  folder's text is the agent's change, and the code on screen is the agent's view, as for a folder picked for the
  first time.
- A check's comparison is in its stored run (`table`, from `serve/run/records.py`), and a block trace's is in its SASS
  side's stored trace, so a `get` of either answers as it did before the reload.
- A request unfinished when the page went ends `stopped`, and its `results` keep the kinds that landed. Its
  `refused` says, for each kind left, `the page reloaded before this request finished, so it may or may not have
  started a run`, because the page learns a run's id only from the run's reply, which the reload lost. The
  page writes nothing as it goes, since a browser drops a write at unload: an `alive_at` that stops moving says so.

A base survives a reload when it names the code of the last publication from `agent_seq` on (no change of the
agent's came after it), or the code the agent's view is at, and its requests behave as they did before. An older
base, whose text was only in the page's memory, refuses with `base_warning` and the current `base`, and `human_diff`
still shows what the person changed since the agent's view. An extra file written before `agent_seq` existed keeps
only the newest base, for an hour after the reload, and those published after it.

## Setting it up

Open the kernel, press **watch** in the Source pane's header (in the header's **⋯** drawer when the pane is narrow),
and under **Agent** press **Pair in a folder…**, or type "agent" in the command palette (Ctrl/⌘+K) and choose **Pair
with an agent in a folder…**, which opens the same popover and starts the same pick. Pick an empty folder (the picker's New Folder button makes one) and
press **Allow** when the browser asks to let the site edit files there. That one pick does everything: the page
writes the kernel's project into the folder (every source file, the saved launch plans, `kscope-project.json` and
the agent's guide), makes it the agent folder, and starts watching it. Then start your agent in that folder
([the agent's guide](#the-agents-guide)).

**Stop** beside the folder's name stops pairing. The folder keeps the whole project, your last typing included, so
nothing is lost. If your typing in a file could not be written there (a newer change of the agent's to it waits for
its go, say), Stop asks first.

To resume, press **Pair in a folder…** again and pick the same folder, from any kernel. The page opens the folder's
kernel and function and pairs there. If this CUDA Explorer does not have that kernel (another computer, say), the page makes it from
the folder first, with its sources, launch plans and build settings. If the folder's files differ from the kernel's
text in CUDA Explorer, the folder's text arrives as an edit, and Ctrl/⌘Z brings the other text back.

A folder that already holds files with other text under the kernel's file names asks first: **Overwrite** writes the
kernel's text, **Load the folder's** keeps the folder's (it arrives as an edit), and **Cancel** writes nothing.

Watching a folder needs Chrome, Edge or Arc, and the page must stay open. After a browser restart the popover may ask
to **Re-allow** the folder. The Agent row turns requests on or off and chooses the kinds the agent may run (every kind
by default, and a person's choice stays). **New, then Agent workspace…** makes a new kernel for an agent from a name
and a GPU;
where the serve offers MCP, the `agent_workspace` tool makes or reads the same project, but the folder still needs the
browser's permission once.

## Where it lives

`webui/pairloop.js` is the protocol, and `webui/pairloop_logic.js` its pure logic, which runs in node too.
`webui/pairfolder.js` holds the folder's own files: its manifests, Pair in a folder, the agent workspace and Stop.
`webui/filewatch.js` attaches the folder and holds the trigger, write-back and the popover. A time `against` a
version goes through `webui/benchpair.js` `timeAgainstState`, and the SASS listing through `pairloop_logic.js`
`sassListing`. `webui/settings.js` is the settings table (`agentTable`, `agentSet`), `webui/sasspick.js` the SASS
selection, `serve/page_settings.py` what the MCP tool `page_settings` reads, and `serve/workspace_ops.py` the
`agent_workspace` op. Every request a go makes is the page's own `/api` request, with the page's session, limits and GPU choice, so a go can ask for nothing
the page could not.
