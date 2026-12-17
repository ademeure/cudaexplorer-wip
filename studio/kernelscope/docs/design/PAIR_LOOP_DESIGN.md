# Pair loop: the protocol's finer rules

This page holds the finer rules of the pair protocol (`kscope-pair@2`) and the reasons behind them, for whoever
changes `webui/pairloop.js` or `webui/filewatch.js`. An agent reads [PAIR_LOOP.md](../PAIR_LOOP.md) instead.

The pair loop serves one situation: a person talks to an agent in a terminal on the same computer, with CUDA
Explorer open beside it, and both work on one kernel with as little ceremony as possible. The person talks to the
agent directly, with no notes to the agent in the UI, and a code edit of the person's is itself a message, which the
agent sees as a diff.

## The protocol

**Setting it up.** The person, once per kernel (Chromium): watch → Agent →
`Pair in a folder…`, the folder the agent works in. The page creates an empty
`go` there and makes it the trigger ([the first version](#the-first-version-a-trigger-and-a-result-file)), watches the files named like the
kernel's tabs (a one-file kernel whose tab has another name: the folder's
one `.cu`), and from then on writes the state and the history there and the
person's edits back to the watched files. One readwrite permission covers
it all; after a reload the watch's `Re-allow` asks again. While the folder
is attached its `go` is the document's go trigger: a serve `go` the
document also watches is paused until the folder goes ([FILE_WATCH.md](../FILE_WATCH.md)
"The trigger file"). Auto-build may
stay off: an agent's request builds when it has to. When the kernel's files
exist only on the serve, `Save to a folder…` under "On this computer" first
writes them into that folder and watches them ([FILE_WATCH.md](../FILE_WATCH.md)
"Save to a folder"), and the agent folder picked there keeps those rows.

**The folder.**

| file | who writes | what |
|---|---|---|
| `go` | the agent | one JSON object, a request (below); any other text is the [first version's](#the-first-version-a-trigger-and-a-result-file) trigger text, unchanged |
| `kscope-state.json` | the page, whole, on every change | what an agent reads every time: the requests, the newest result of each kind, who edited and the person's diff, focus and selection, and each key the agent must act on at once (`go_error`, `base_warning`, `not_on_disk`, `ready`) |
| `kscope-extra.json` | the page, whole, on every change, just before the state | the rest of the picture: the sources, the settings, the allowed kinds and mode, the code's version, the baselines, the history names and the agent workspace's keys |
| `kscope-history/` | the page, one file per new result | the same picture as it was when a build or a result landed; a ring of `pair.history` files (default 50); the oldest goes first; files the page did not write are never touched |
| `kscope-results/` | the page, for a request's `plan` and `get` | whole results: `<id>.<kind>.json`, `<id>.plan-save.json` (the server's answer to the plan save) and an outline's pages `<id>.<kind>.p<N>.json`, each at most 64 KiB; the files of the requests the state keeps (the newest 20), deleted with the request by the `pages` it lists; files the page did not write are never touched |
| `launch.toml` | the agent | the launch plan a request's `plan` names (any `.toml` path in the folder) |

When the folder is picked (or the page reloads), the page reads `kscope-state.json` back before it reads anything
else in the folder, so an answered id never runs again, and a `go` written meanwhile is answered once the file is
read. A `kscope-pair@2` state takes its baselines from `kscope-extra.json` when that file has the state's `base` and
`seq`, and none otherwise. A `kscope-pair@1` state, written before the split, holds them itself. The page reads `go` when it polls (every 50 ms), so a `go` written over before the page read it is never
seen: write the next one once `requests` names the last. A
`kscope-state.json` that is there but cannot be read back (cut short, say, or holding a value the page cannot
parse) refuses the folder's requests: the page answers none of them and leaves the file as it is, and the watch
popover says why. The watched files still sync both ways. Fix or delete the file, then pick the folder again.

**The request** (`go`): `{"id": "7", "want": ["time", "ktime"], "mode":
"fast", "base": "v_3d7e…:12", "focus": "kernel.cu:87", "cancel": ["6"]}`.

| key | meaning |
|---|---|
| `id` | any string, echoed in `requests`. A request runs once per id: the same `go` read again (a reload, a second save) changes nothing, so a request written while the page was away runs when it comes back. A `want` with no `id` runs nothing and sets `go_error`; a `go` of only `focus` or `cancel` needs none |
| `want` | `build`, `time`, `ktime` (the Warp timeline), `ncu`, `sass_trace`, `cuda_trace`; the watch's words work too (`timeline`, `profile`, `trace`). A build happens anyway when the source changed since the last build; a request with no source change runs on the current build ("time came back, now the timeline"), unless the newest build the page sent was of other code (one the person undid, or one that failed), when it builds first |
| `mode` | `fast` or `cheap`; absent: the person's `pair.mode`. Another word refuses the request |
| `base` | the state's `base` the agent last saw (`<version>:<seq>`, a publication of that version; a bare `version` is refused): the person's changes after it are its news (`human_diff`), when the page still knows that version; else from the request on |
| `focus` | a source line (`kernel.cu:87`) or a SASS address (`sass:0x2f0`): the page shows it, a jump, a flash and a purple bar at its left for about six seconds (hover the line: "The agent points here"; a SASS row redrawn sooner loses its bar), so the person sees what the agent means. A go may hold only `focus` |
| `cancel` | request ids: the kinds they have not sent are cancelled; one already sent (on the GPU, or riding a build that was sent) finishes and lands |
| `plan` | a `.toml` file in the folder by its relative path (`"launch.toml"`): read when the page reads `go`, and saved as the kernel's launch plan through the Launch pane, which shows it, before the request's kinds run (an edited or unbuilt kernel builds first). A broken plan, a missing file or the person's unsaved edits in the Launch pane refuse the request's kinds. `requests[id].plan` is `{ok, why, file}` |
| `set` | `{id: value}`: settings to change before anything but `add` ("Settings" above); `requests[id].set` is `{applied, refused}`. A go of settings alone builds nothing |
| `add` | new files in the folder by their relative paths, read when the page reads `go`, and added first. A target of a project gets them in one `project_load` and `project_save` guarded by `expect_updated_ns` (as `projectdialog.js` `mutate` does), with `kscope:project-built` after it, and its document's `extra.agent_files` tags them. A kernel of its own gets them in one unphased build of its files and the new ones (`livebuild.js` `opts.add`), which the serve saves whatever the page does next, so the page loads it whenever it still shows the kernel, the person's typing kept as their newer edit (`liveedit.js` `setKernel`); it holds only the files it reads, is the request's build (a compiler setting of the request builds again after it), and has no tag. Either way the manifest (or workspace binding) then names them and the folder is attached again, so the watch reads them. All or nothing: a name the kernel has, one outside the folder, one of the pair's own or a plan, a refused save, a document that moved meanwhile, a build that failed, or a kernel made from a file elsewhere adds none and refuses the rest of the request; a file a passing build did not read is refused beside the files it did read. `requests[id].add` is `{added, refused}` |
| `against` | a version of the code (`v_` and 12 hex digits, a `base` before its colon), with `time` in `want`: the time is one `bench_pair` dispatch of that version's saved state (a) against the saved state of the build on screen (b), with `outputs: "same"`, through `benchpair.js` `timeAgainstState`, and `latest.time.verdict` is the pair's call. Both sides are pinned, because b as the kernel's working copy would time another client's build of it, and "same" judges b's outputs against a's, so the call needs no `[expected]`. The page maps each code version to the first saved state it showed that version built with (`AppLive.shownVersion`), so a rebuild with other compiler settings never moves an earlier version. The folder's `kscope-extra.json` keeps that map (`version_ids`), so a reload reads it back. A version it never showed built, a pair of one build with itself, and a build on screen with no saved state yet refuse the time by name |
| `get` | results to fetch whole, after the request's kinds: `plan` (the saved plan, explained), `settings` (the settings table), `sass` (the SASS listing on screen of the code now as text, from `SassPick.listing`), `time`, `ktime`, `ncu`, `sass_trace`, `cuda_trace` (the current code's newest), or `{"kind", "id", "args"}` for a result by its id (from `kscope-history/`) with the read's own keys, such as a SASS trace's `warp` or `offset`. Each is the read the page itself makes (`runs`, `ktime_get`, `profile_get`, `sass_trace_get` with 64 rows by default, `trace_get`, `plan`) and names the page's own kernel; an explicit `id` reads that result wherever it is in the session (a CUDA trace's id names its own kernel). A fetch needs no allowing and costs no GPU, and a request of fetches alone builds nothing. `requests[id].files` names each file, `pages` how many page files each one has (an outline's stubs say which, with `{"$page": file, "pointer", "bytes"}` for one value and `{"$pages": [first, last], "files": "<base>.p<N>.json", "pointer", "items"|"chars"|"keys", "bytes"}` for an array, a string or an object's keys cut into pages; a page holds `{pointer, value}` or `{pointer, from, to, items|text|keys}` and may hold stubs of its own), `not_fetched` says why one was not (a refused read is written too, and named there with the server's words), and `latest.<kind>.file` names the newest whole copy of the current code's result. A time that rode the build is fetched once the build's verify stores it (a minute at most) |

What it runs: each wanted kind the person allows (the watch popover's
Agent row: `requests` on/off and the kinds, by default every kind,
`pair.agent` and `pair.allow`); another kind is refused `not
allowed`, every kind while requests are off (`agent requests are off`: its
file edits still land under the page's own Auto-build rule), and a word
that is no kind `unknown kind`. A build is always allowed. Requests queue:
one runs at a time, after any build or run of the person's.

**fast and cheap.** Both build once when the source changed and run each
kind on that build, in the order time first, then the rest as asked; each
result is published the moment it lands.

- `fast`: time rides the build's own request (`early_run`, serve/early_run.py:
  the serve launches the cubin the moment it compiles, before the proof),
  the rest run right after it; a failure does not stop the rest. A time
  that comes back after its build's own views landed is still that build's
  and lands; one whose code a newer build replaced first is dropped and
  runs once more on its own. The request reads its own build's record by
  the build's dispatch number, never the first record to arrive.
- `cheap`: a kind whose result the current code already has is reused (no
  dispatch); time and the Warp timeline share one dispatch (below); the
  rest run one at a time after the proven build, back to back on one warm
  GPU container, and the first that fails or is skipped stops the rest.

What shares a dispatch: time and the Warp timeline, in cheap mode.
The timeline goes first with `ktime {time: true}` (serve/ktime_timed.py):
its one `run_cubin_batch` ends with one timed launch of the base cubin (with the
bench a time step would send: the plan's table, the person's L2 mode), and
the reply's `base_run {run_id, ok, benchmark, timing}` answers time
(`latest.time.via` is `ktime`; it is stored as a timed run, so `runs
{run_id}` fetches it and the Timing tab reads its ledger row). It rides only
on an empty patch stack (with a stack, time compares the original with the
patch, which the timeline does not run) and when the plan has no expected
values (the timed launch checks none); otherwise, or when the launch did
not fit the dispatch, time runs on its own. NCU stays its own
`profile_cubin` dispatch, because sharing one with the others would need KernelBox to take run and profile items
in one batch. Fast keeps time on its own, because it rides the build's request, which is sooner. The serve runs one
op per kernel at a time (its artifact lane, [CONCURRENCY.md](../CONCURRENCY.md)), so "the rest prepared in parallel"
is the rest queued right behind time.

**The picture**, as each history file holds it (`kscope-pair@1`). The page writes it as two files that both carry
its `base` and `seq`, because the state an agent reads every time should not carry what it almost never
needs. `kscope-state.json` (`kscope-pair@2`) holds the keys `webui/pairloop.js:STATE_KEYS` names, and
`kscope-extra.json` (`kscope-pair-extra@1`) holds the keys `EXTRA_KEYS` names. `pairFiles` splits the picture, and
the page writes the extra file first, so a state never sits beside an older extra file. `conflicts` is in the extra
file because each file it names is also in the state's `not_on_disk`, which says what the agent must do.

```json
{"schema": "kscope-pair@1", "seq": 42, "at": "2026-10-14T17:45:12.000Z", "kernel": "softmax_live",
 "version": "v_3d7e9a1b2c3d", "edited_by": "human", "since_agent": "v_3c1a00000000",
 "human_diff": "--- a/kernel.cu\n+++ b/kernel.cu\n@@ -85,7 +85,7 @@ …", "conflicts": null,
 "allowed": ["time", "ktime"], "mode": "fast",
 "requests": {"7": {"state": "running", "mode": "fast", "done": ["time"], "pending": ["ktime"],
                    "refused": {"ncu": "not allowed"}, "cancelled": []}},
 "latest": {"build": {"version": "v_3d7e9a1b2c3d", "ok": true, "registers": {"k": 40}, "by": "agent"},
            "time": {"version": "v_3d7e9a1b2c3d", "id": "rn_…", "ok": true, "median_us": 412.3,
                     "vs_baseline": "-3.1%", "baseline_us": 425.5,
                     "launch": {"grid": [1024, 1, 1], "block": [256, 1, 1], "shmem": 0, "counts": [262144, 1024],
                                "count_names": ["x", "out"], "scalars": [262144]}, "by": "agent"},
            "ktime": {"version": "v_3d7e9a1b2c3d", "id": "…", "ok": true, "headline": "…",
                      "top_waits": [{"at": "kernel.cu:87", "sass": "LDG.E.128 …", "pc": "0x02f0", "share": 0.21}],
                      "by": "agent"},
            "ncu": null, "sass_trace": null, "cuda_trace": null},
 "say": "412 microseconds, down 3.1 percent from the first time. The top wait is LDG at line 87 of kernel dot C U, 21 percent.",
 "baselines": [{"launch": {"grid": [1024, 1, 1], "block": [256, 1, 1], "shmem": 0, "counts": [262144, 1024],
                           "count_names": ["x", "out"], "scalars": [262144]},
                "basis": {"function": "k", "mode": "single", "l2": "memset_read", "unverified": false,
                          "gpu": {"uuid": "GPU-…", "name": "NVIDIA B200", "type": "B200"}}, "median_us": 425.5}],
 "human_focus": "kernel.cu:87",
 "history": "kscope-history/20261014T174512Z_v3d7e_agent-r7_ktime-top-LDG-21pct.json",
 "previous": "kscope-history/20261014T174511Z_v3d7e_agent-r7_time-412.3us.json", "go_error": null}
```

- `version`: the code's id, a hash of every source file's text (not the
  serve's `version_id`, which exists only after a build). The page keeps the
  newest result of each kind, so typing back to a version brings back each of
  its results that no newer version replaced. `latest` holds a kind only for the
  current version, whoever ran it (the agent's request, the person's press,
  the page's own `then`); `by` says who, and `measured_version_id` names the
  saved state it measured. A result is the agent's only when it carries the
  request id the step gave `LiveEdit.queue.run` (`pairloop.js` `answers`), and
  the step's answer is the `kscope:loop` record that carries that id back, never
  another chain that ends meanwhile (`step`). While the agent's request is out,
  a person's result that names a saved state other than the one on screen is of
  older code, so the page drops it. A result is short: ok (or `why`),
  a few numbers, and the `id` (fetch calls in "For agents"; `runs {run_id}`
  answers the stored run and its timing rows). A time that rode the build
  (phase A, ahead of the proof) has its id at once: the serve holds the run
  under it and stores it when the build's verify lands, usually within
  seconds (serve/phase_a_runs.py). Until then `runs {run_id}` refuses 409
  `phase_a_run_verifying`, so ask again shortly, and a run whose verify
  failed or was superseded is never stored (404 `phase_a_run_not_stored`,
  with the reason). `id` is null for a result the serve did not store,
  such as a phase-A profile; ask again with no source change for a stored one.
- `launch` (time): what ran, keyed as the serve's bench ledger keys a workload (serve/timing_verdict.py
  `launch_key`): `grid`, `block`, `shmem`, the buffer `counts` (with `count_names` when every buffer has its own
  name), the `scalars` in parameter order, the inputs as `work` (the reply's `work_key`: each buffer's element type
  and starting fill, each scalar's value), and `launches_per_sample` when not 1. `vs_baseline` compares only with
  the first time of the same work in this session (`baseline_us`): the same launch, function, single run or
  compare, L2 policy, schedule and GPU, as the ledger's `timing_block` picks a previous run. After the session's
  first time, a time of work that `baselines` (below) does not hold carries `new_launch: true` and no comparison,
  because a time at n=32 says nothing about one at n=16M. A time on an unverified schedule is compared
  with nothing and is no baseline, as the ledger's `row_counts` rules. Two launches are the same as the ledger's `launch_differs`
  decides: buffers pair by name when every buffer has its own name, the inputs must be proven alike (a reply without
  a `work_key` is compared with nothing and is no baseline), and a launch with a whole number past 2^53 anywhere
  (a u64 the page cannot hold exactly; the serve spells one in a `work_key` as `["int", digits]`) is compared with
  nothing. `vs_original` (with a patch stack) compares the original and
  the patch in one dispatch, and `vs_ref` the current build and a reference (the reply names it in `reference`). A
  reference compare whose reference ran at its own launch (`ref_launch`) gets `ref_launch_differs` (the keys the
  serve's `timing.compare.launch_differs` names) instead, and a compare with the original `original_launch_differs`.
- `baselines`: the first time of each work this session, `[{launch, basis, median_us}]` for the newest 50, where
  `basis` is the function, mode, L2 policy, schedule and GPU, or null before any. The page reads it back when the
  folder is picked again (a reload), so the comparisons carry on.
- `warning` (time and the other GPU kinds, failed results too): set when nothing sized the launch. That is the
  built-in default (grid [1,1,1], block [32,1,1]) when no plan, stored launch or request set it, or the sizes
  `kernel_new` made up while the plan is still its generated text. A result of either is of a guess (a time is
  often only launch overhead, and a fault is often the guessed sizes), so save the launch with the KernelScope MCP
  `plan` tool (`plan {name, function, source: "<toml>"}`, and `plan {name, function, comments: true}` shows one to
  edit), then ask again. `go` has no launch key: the plan is the launch. The page's red "default launch" banner
  says the same to the person, and `say` says it once.
- `top_waits`: the Warp timeline's biggest waits, each named by the instruction waited on (`at`, `sass`,
  `pc`), not the one that waited. For a join (one wait on several loads) that is the first load. `share` is
  its part of the wait time when the timeline measured one, and `cycles` its median wait when measured.
  `at` is `file:line` in the file the serve names for that line. An instruction inlined from a CUDA header
  (`__shfl_down_sync` from `sm_30_intrinsics.hpp`) is named at the line of yours that calls it, and
  `inlined_from` gives the header's `file:line`. With no line of yours that calls it, `at` names the header.
  An older ktime capture that names no file has no `inlined_from`, so such a row's `at` is still the header's
  line under your file's name.
- `edited_by`: `human` when the person changed the code since `since_agent`
  (the version at the agent's last request, or its `base`), `agent` when
  only the files did, else null. With `human`, `human_diff` holds the
  person's changes only: one unified diff per stretch of their typing
  (three lines of context, capped at 32 KB); the agent's own edits between
  them are left out.
- `requests` keeps the newest 20 (the page remembers more ids, so an older
  one still never runs twice), and `kscope-results/` keeps their files. They are the folder's: a folder that serves
  two kernels in turn keeps them across both. `state`: `queued`, `running`, `done`,
  `refused` (nothing could run: every kind refused or skipped), `cancelled`,
  `stopped` (the page left or reloaded before it ran), `superseded` (it was still
  waiting when a newer request came with newer code, which `by` names; its kinds are
  in `cancelled` and `why` says so: a request that builds newer code supersedes ones still waiting on older code,
  so one build runs for the newest edit; a request of fetches alone supersedes nothing). `done` lists the
  kinds that ran (ok or not; `latest` says how), `refused` the ones that
  did not and why. A time with no number (a withheld or failed verify) is
  `ok: false` with the reason, never reused.
- `conflicts`: the person's edits that could not be written back (below).
- `go_error`: a `go` that looked like JSON and was not, or a `want` with no `id`.
- `say`: the current code's results as one sentence or two for an agent that talks to the person through
  text to speech: words where a voice would stumble on symbols ("microseconds", "percent", a decimal address),
  three significant digits, time first, then the timeline's top wait, then the other kinds that landed. A time on
  a guessed launch says so ("4.1 microseconds, on the built-in default launch of 1 block of 32 threads, so set a
  launch plan first"), and the first time at a new launch says that instead of a comparison. A failed
  build says so alone. null while nothing landed for this code. The agent may speak it as it is or say its own words.
- `human_focus`: what the person points at: their cursor in the source (a
  click or a key) or a pinned SASS row.
- `history` and `previous`: the newest history file and the one before.

**History names** read at a glance and sort by time:
`20261014T174512Z_v3d7e_agent-r7_time-412.3us.json`: when (UTC, to the
second), the version's first four hex digits, who (`agent-r<id>` or
`human`), the kind and its headline (`time-<median>us`, `build-ok`,
`build-FAILED`, `ktime-top-LDG-21pct`, `ncu-ok`, …). So a person's edit
right after an agent's run never loses the run: the state moves on, the
history file stays.

**Write-back.** While the agent folder is set, the person's typing in a
watched tab goes back to its file within about a second (at most one write
a second), only while the disk still holds what the page last read, looked
at again right before the new text is swapped in. A file the agent changed
meanwhile (or a change waiting for `go`) is a conflict: nothing is written,
the state and the popover say so, and the watch's conflict rule settles it
when the agent's change lands (`watch.conflict`). By default the disk wins:
the agent's text replaces the editor's as one undo step, so Ctrl/⌘Z swaps
the person's whole text back, and that undo is the person's edit, written
back over the agent's change and reported in `human_diff`. With "keep my
typing" the editor keeps the person's text and the agent's change stays on
disk. The person's text is then never written over it, and `conflicts` says
so until the two sides agree again. The kept change lands, as one undo step,
when the person turns the rule off or undoes their typing back to the text
the page last read (each poll offers it again), and the line also goes when
the agent writes the person's text or goes back to the page's last read. A
newer agent change waiting for `go` replaces the kept one. A file outside the folder is read
only. The files stay the one source of truth.

**Marks.** The busy line marks the agent's work with an `agent` chip, the
verb button's face reads `agent · time…`, and `LaunchPanel.busyInfo()`
carries `actor: "agent"`.

**Where it lives.** `webui/pairloop.js` (the protocol) and `webui/pairloop_logic.js` (its pure logic, which
runs in node), `webui/filewatch.js` (the folder, the trigger, write-back,
the popover's Agent row), `livearmed.js` `queueNow(steps)` (an agent's own
list on the cubin on screen), the `kscope:result` event every engine sends
when a result lands (`sassedit.js` `announceResult`, `livearmed.js`
`runTrace`), `srcview.js` `onCursor` and `flashLine`. go's `plan` and `get` and the result files are `pairloop.js` `saveStep`, `fetchAll` and `logic.pageResult`, and
the plan goes through `launchpane.js` `planForAgent`. A server can turn `/mcp` off (`KSCOPE_MCP=0`), so the page is the only way in. Every request a go
makes is the page's own `/api` request, with the page's session and its rate limits, and a public serve takes only the
page's own ops and keys (`serve/page_surface.py`), so a go can ask nothing the page could not.

## Other ways an agent gets results

### The first version: a trigger and a result file

Before the JSON protocol, the pair loop was a trigger file and a result file, and both still work. An agent edits
several files and is done only after the last one, so building on every save would build half-edited states and,
with LiveEdit's stale-build cancel (`liveedit.js` `cancelStaleAuto`), cancel builds that were about to land. A watched row marked as the trigger says "now":
the other rows' changes wait, and a change of the trigger applies them all and builds (`filewatch.js` `fire`,
`logic.drain` with `force`). The trigger's text may name the steps to run after the build (`time ktime`), and
`perf.steps` with `edit.then = perf` runs time, the Warp timeline and NCU in order.

The browser then writes a result file the agent watches (Results, then **Write to a file…** in the watch popover),
`kernelscope-loop@1`, after every build and its steps:

```json
{"schema": "kernelscope-loop@1", "seq": 3, "at": "<write time>",
 "kernel": "complex_math", "trigger": {"file": "go", "text": "time ktime"},
 "built": true,
 "build": {"ok": true, "verified": true, "stage": null, "error": null, "stderr": "",
           "kernels": [{"function": "k", "registers": 40, "local_bytes": 0, "stack_bytes": 0}]},
 "steps": [{"step": "time", "ok": true, "line": "ran the original cubin · 12.3 µs median",
            "median_us": 12.3, "run_id": "rn_…"},
           {"step": "ktime", "ok": true, "line": "ktime: …"}],
 "stopped": null, "status": "✓ … (the source pane's status line)"}
```

`seq` grows with every write in one page session. A build with `__sass__` blocks is done when its patch lands (a
refused patch makes `build.ok` false, with `build.patch` saying so). A record belongs to the kernel and the build it
was opened for, and a trigger is answered only by a build that started after it. When the page leaves the kernel,
the file gets one last record, `built: false` with `why: "the page left …"`, which also answers a waiting trigger.

Every loop of the kernel is written, not only triggered ones (a person's build or run, a step fired by a GPU switch),
and those carry `trigger: null` and move `seq` too, so a changed `seq` is not an answer. The agent puts a nonce in
its trigger text (`time ktime #n42`; the step list reads only step words) and waits for a record whose
`trigger.text` holds it.

### b2: an agent that calls the serve itself

An agent can also call the same serve over MCP or HTTP, which needs the serve's address and credentials. The page
follows that agent's work: it asks `GET /api/activity` (`serve/activity.py`) about once a second for the serve's
per-person record of the work agents run and the newest version and run ids per kernel, and
`webui/agentactivity.js` shows the running work in the busy chip, a dot for a newer version, and a new run's stored
results.
