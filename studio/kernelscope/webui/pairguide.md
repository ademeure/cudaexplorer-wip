# Pairing with CUDA Explorer: the agent's guide

You are pairing with a person on a CUDA kernel. This folder holds the kernel's project, and CUDA Explorer, open in the
person's browser, builds your changes and can run them when it has a GPU. You ask it for builds, timings,
profiles and traces by writing one JSON request to the file `go`, and it answers in `kscope-state.json`. You need no
MCP connection or GPU on the agent's machine. The browser must stay connected to the studio.

CUDA Explorer wrote this guide for this project, and writes it again each time the person pairs the folder, so it
matches the CUDA Explorer that answers you.

| | |
|---|---|
| kernel | {{kernel}} |
| function on screen | {{function}} |
| source files | {{files}} |
| launch plans | {{plans}} |
| GPU | {{gpu}} |
| CUDA Explorer | {{kscope}} |

Contents: [1 Start here](#1-start-here) · [2 The protocol](#2-the-protocol) · [3 Inline SASS](#3-inline-sass) ·
[4 The method](#4-the-method) · [5 Where to find more](#5-where-to-find-more) ·
[6 Start a session](#6-start-a-session)

## 1. Start here

### 1.1 What CUDA Explorer is

CUDA Explorer compiles CUDA with `nvcc`, shows every SASS instruction (the GPU's machine code, one level below PTX)
beside the source line it came from, and, with KernelBox, runs it on a dedicated or Modal GPU. It measures in
three ways: a time (a benchmark median in microseconds), the Warp timeline (`ktime`: CUDA Explorer rebuilds the kernel
with clock reads at its waits and reports where each warp waited, for how long and on which instruction) and an NCU
profile. It traces values in two ways: the SASS trace (every register each instruction writes, for every lane of a
few warps) and the CUDA trace (the value of every sub-expression of the source). And it lets you write SASS by hand
inside the CUDA source, in `__sass__` blocks, which it schedules, checks and patches into the compiled cubin.

### 1.2 What the person sees while you work

The person has CUDA Explorer open beside their terminal, with this kernel on screen:

- **Your edits arrive in their Source pane** as soon as you send a request, like any edit, and they can undo them.
  Their own typing goes the other way: it is written back to the files here, and it reaches you as `human_diff`.
- **Every build and result lands in the same panes as their own**: the SASS pane beside the source, and the
  Execution pane's tabs (Timing, Warp timeline, NCU profile, SASS trace, CUDA trace). While your request runs, the
  pane's busy line wears an **agent** chip.
- **The Agent row** in their watch popover names this folder and shows `running <id>` or `written <time>`. Beside it
  they choose `fast` or `cheap`, switch your requests on or off, and light the kinds you may run. A button,
  **Your edits for the agent: N lines**, opens their changes since your last look in the Diff pane, and the Diff
  pane's **Agent changes** steps through every change you sent.
- **A setting you change** shows a toast, "Agent set ...", and the control flashes. **A file you add**
  ([2.11](#211-add-a-file)) opens as a source tab, with a toast, "Agent added ...".
- **A `focus` you send** scrolls their editor or SASS pane to the line and flashes it purple, without moving their
  cursor. Their cursor line and any SASS row they pin come back to you as `human_focus`, and SASS lines they select
  for you as `human_selection`.
- They do not see `say`, and they do not see your reasoning. Tell them what you are doing in your terminal, which
  they are reading, in plain words: what you measured, what you changed, why, and what the numbers say.

### 1.3 The first five minutes

1. Run `python3 kgo.py`, the helper CUDA Explorer writes into this folder at every pick
   ([2.2](#22-a-helper-that-sends-one-request-and-waits)). It prints the state, short, and notes its `base` for your
   next request. If `edited_by` is `"human"`, read `human_diff` first.
2. Read the source files and `launch.toml`, the launch plan of the function on screen. A plan sets the grid, the
   block, the inputs and the expected outputs. Without one, CUDA Explorer runs 1 block of 32 threads and says so.
   `python3 kgo.py '{"get": ["plan"]}'` writes the saved plan with every line explained, and needs no GPU. If the
   plan is a placeholder, write the real problem size into `launch.toml` and send it with `"plan": "launch.toml"`
   before you trust any time ([2.9](#29-the-launch-plan-launchtoml)).
3. Every GPU action is allowed until the person switches it off, and on Modal each one costs money. Check
   `allowed` in `kscope-extra.json`, and request only what the task needs.
   With a CPU-only server, or before a GPU run is authorized, send
   `python3 kgo.py '{"want": ["build"]}'`. Compare the generated SASS and report what remains unmeasured.
   When you have permission to run on a GPU, time the code as it is with `python3 kgo.py '{"want": ["time"]}'`. Note `latest.time.median_us`, `device`, any
   `warning`, and `latest.time.version`: that is the original's version, which you will time your changes against.
   When the time is refused `needs a GPU`, this server has no GPU to run it on
   ([2.6](#26-refusals-and-what-to-do-next)): send `{"want": ["build"]}` instead, before your first edit, so the page
   has a build of the original to time against if a GPU comes. Note `latest.build.version`, and edit only once
   `version_ids` in `kscope-extra.json` names it, because the page records a build a moment after it ends.
4. Explain the kernel and your first experiment. Report timing only if measured. Then
   follow [the method](#4-the-method).

### 1.4 The rules you must never break

1. Read the state before you edit, and send its `base` with the request that follows the edit (`kgo.py` does both).
   If the person changed the code after that read, the request is refused and nothing is applied or run.
2. Give every request an `id` you never used before, and write `go` whole by writing a temporary file and renaming
   it over `go`.
3. Write the next request only after `requests["<id>"].state` is `done`, `refused`, `cancelled`, `stopped` or
   `superseded`. The page reads `go` every 50 ms, and a request written over before it was read never runs. `kgo.py`
   keeps this rule for you: it sends nothing while the last request it sent is unfinished.
4. Never write `kscope-state.json`, `kscope-extra.json`, `kscope-project.json`, `kscope-workspace.json` or anything
   under `kscope-results/` or `kscope-history/`. They are CUDA Explorer's.
5. When `edited_by` is `"human"`, read `human_diff` before anything else. It is the person talking to you.
6. Never call a change faster or correct until CUDA Explorer's own numbers say so ([4](#4-the-method)).

## 2. The protocol

### 2.1 One exchange

Edit the files in the folder, then write a request to `go`. This example assumes `time` is allowed. For a CPU build use `"want": ["build"]`.

```json
{"id": "t3", "want": ["build", "time"], "base": "v_3d7e9a1b2c3d:41"}
```

The page reads `go` within 50 ms while its tab is visible. A hidden tab reads it about once a second, and after a
few minutes hidden the browser may hold it back for up to a minute, so ask the person to keep the page's tab
visible when answers come slowly. It first checks that the person has not edited since the state whose `base` you
sent. Then it lands your saved files in its editor, builds if the code changed, runs the kinds you asked for on the
GPU, and rewrites `kscope-state.json` after every step. Read the state again (twice a second is plenty) until
`requests["t3"].state` is final, then read `latest`:

```json
{
  "schema": "kscope-pair@2", "seq": 44, "kernel": "saxpy_live", "base": "v_9a01c2d3e4f5:44",
  "edited_by": "agent", "human_diff": null, "human_focus": "saxpy.cu:3", "human_selection": null,
  "requests": {"t3": {"state": "done", "mode": "fast", "done": ["time"], "pending": [], "refused": {},
                      "cancelled": []}},
  "latest": {
    "build": {"version": "v_9a01c2d3e4f5", "ok": true, "registers": {"saxpy": 12}, "by": "agent"},
    "time": {"version": "v_9a01c2d3e4f5", "id": "r_20261029_8c1f", "ok": true, "median_us": 41.2,
             "vs_baseline": "-18.4%", "baseline_us": 50.5, "launch": {"grid": [4096, 1, 1], "block": [256, 1, 1]},
             "device": "RTX PRO 6000", "by": "agent"},
    "ktime": null, "ncu": null, "sass_trace": null, "cuda_trace": null},
  "say": "41.2 microseconds, down 18.4 percent from the first time.",
  "go_error": null, "go_error_id": null, "base_warning": null, "not_on_disk": []
}
```

The base changes on every publication of the state, even when the code did not change, though not when the page
only refreshes `alive_at`. Send the base of the state you last read, which `kgo.py` notes for you: one you read before
the person typed is refused, which is the point. A base stays good while the code is still its code and you have not
changed it since, across a reload too. Otherwise it lasts up to an hour after the page published it (less when the
sources are many megabytes), and a reload ends it unless it was the newest.

### 2.2 A helper that sends one request and waits

CUDA Explorer writes `kgo.py` into this folder at every pick, beside this guide, so it matches the page that answers
you. Use it for every request:

| command | what it does |
|---|---|
| `python3 kgo.py` | shows the state, short, and notes its `base` for your next request |
| `python3 kgo.py '{"want": ["build"]}'` | fills in a new `id` and the noted `base`, writes `go` atomically, waits up to 100 s for the final state, and shows the answer, noting the new base. An `id` you give must be new, and 1 to 64 of the letters A-Z and a-z, the digits and `.`, `_`, `:` and `-` |
| `python3 kgo.py --wait <id>` | waits on for a request sent earlier |
| `--full` | shows every field. Without it, empty fields and each launch's input fills are left out |

It sends nothing while the last request it sent is unfinished, and says which one and how to wait for it or cancel
it. A request of only `cancel` goes at once. Allow at least 100 seconds for the helper to wait for the reply. It
exits with 0 when the request ended `done`, 1 when it sent nothing, 2 for a bad argument, 3 when the wait ran out,
with why the request is still unanswered ([2.6](#26-refusals-and-what-to-do-next), at its end), and 4 when the
request ended another way. When a request it sent with its noted base, and with no setting, plan or file list,
built the same code as the state you last looked at, it adds a note: any edit you made since is not in that build,
so check that your edit was saved before you trust the answer as your change's (a rebuild on purpose needs no
check). The file says the rest.

### 2.3 The request

`go` holds one JSON object. Keys other than these are ignored.

| key | what it does |
|---|---|
| `id` | Any string, at most 64 characters. Each id runs once, so a reread changes nothing. Use a new one every time. A request with `want` needs one. A request with only `get`, `set` or `plan` and no id is ignored without an error |
| `base` | The `base` of the state you read before editing. If the person edited after it, or it is unknown or expired, the whole request is refused and nothing lands ([2.6](#26-refusals-and-what-to-do-next)) |
| `want` | The kinds to run, in a list ([2.4](#24-the-kinds)). `build` builds even when nothing changed. Any request after a source edit builds first, asked or not |
| `get` | Results to write whole into `kscope-results/`, after everything else: `plan`, `plan_keys`, `isa` (`api/isa_skim` with optional `args` such as `{"op": "FFMA", "arch": "sm_120a"}`), `sass_atlas` (`api/sass_atlas.md`, optional `args` such as `{"chapter": "10_inline_sass_idioms"}`), `sass_diagnose` (single-call floor/pipe/bank hotspot digest), `sass_banks` (register-bank conflict & safe `.reuse` hints), `sass_check` (synchronous Rust check for candidate SASS `lines`), `settings`, `selection`, `sass` (the SASS of the function on screen, for the current build), `results` (the kernel's earlier results of every kind and version, [2.8](#28-what-each-result-holds)) or a kind's result for the current code, at most 32. `{"kind": "ktime", "id": "<an id from kscope-history or results>", "args": {...}}` reads an older result, and `args` can page it (for a SASS trace: `{"offset": 64, "limit": 64}`) |
| `plan` | A `.toml` file in the folder, usually `"launch.toml"`. Its text is saved as the launch plan of the function on screen, whatever the file is called, before any kind runs. It is then the plan the person's Launch pane shows and every later run uses, until you send another |
| `set` | `{setting id: value}`, at most 64, applied first ([2.10](#210-settings)) |
| `add` | New files you wrote in this folder, by their paths here, like `["include/util.h"]`. Before anything else runs they become files of the kernel, and from then on you change them in place like the others. `add` only makes files, and it adds all of them or none ([2.11](#211-add-a-file)). A request with `add` needs an id |
| `against` | A version (`v_` and 12 hex digits: the first part of a `base`, or a result's `version`) that this page showed built. With `time` in `want`, the time runs the first build of that version and the build on screen in one GPU dispatch, in alternating rounds, and judges the code now's outputs against that version's, so it needs no `[expected]`. Both must have the same kernel signature, because the pair runs them on one set of buffers: a pointer made `const` counts as a change ([4.4](#44-prove-it-time-it-and-decide)). `latest.time.verdict` is their call |
| `mode` | `"cheap"` reuses current results and stops after a failure. `"fast"` requests fresh measurements and may overlap timing with the build. Omit to use the saved mode, initially `"fast"`. |
| `focus` | `"kernel.cu:42"` scrolls the person's editor to that line and flashes it purple; `"sass:0x02f0"` does the same for a SASS row. It needs no id, and with one it gets a `requests` entry that is `done`, whose `focus` is `{"to": "sass:0x02f0", "shown": true}`, or `"shown": false` when it is not on their screen now (a line or row the code they see does not have, a closed or covered pane, a folded block, or their CUDA Explorer tab not in front): then say it in words |
| `cancel` | A list of request ids. What has not reached the GPU is cancelled, and what is on the GPU finishes and still lands |

The parts run in this order: `cancel` and `focus`, then `add`, then `set`, then `plan` (which builds first when the code
changed), then a build if the code changed or you asked for one, then the kinds in `want` (time first), then the
fetches in `get`. A request still waiting when a newer
request with newer code arrives is `superseded`, so only the newest code builds.

Kind words are forgiving: `timing`, `timeline`, `warp_timeline`, `profile`, `sasstrace`, `cudatrace` and `trace` mean
`time`, `ktime`, `ktime`, `ncu`, `sass_trace`, `cuda_trace` and `cuda_trace`.

### 2.4 The kinds

| kind | what runs | `latest.<kind>` holds |
|---|---|--- |
| `build` | `nvcc`, then the SASS listing, the inline SASS patch and the source-to-SASS map | `ok`, and `registers` per function; or `ok: false` with `why`, and `file`, `line`, `diagnostics` and `stderr` for a compiler error |
| `time` | the kernel at the plan's launch, benchmarked | `median_us`, `vs_baseline`, `verdict`, `outputs`, `launch`, `device` ([2.8](#28-what-each-result-holds)) |
| `ktime` | the Warp timeline: the kernel rebuilt with clock reads at its waits | `headline` and `top_waits`: where warps waited, on which instruction, how long |
| `check` | the kernel once, untimed, at the plan's launch, with its outputs judged against the reference, the original or the plan's `[expected]` | `outputs`, `against`, `differ`, `worst` ([3.6](#36-comparing-outputs-and-the-verdicts)) |
| `ncu` | an Nsight Compute profile | `headline` |
| `sass_trace` | every register each SASS instruction wrote, all 32 lanes, for a few warps | `headline` |
| `cuda_trace` | the value of every sub-expression of the source, per lane, for one warp; with `__sass__` blocks that each have an `else`, the block trace: each block's values against its `else` | `headline`, and for the block trace `diff`: whether the two sides agreed and where they first differ ([3.4](#34-the-else-branch)) |

The first build or GPU startup can outlast the helper's 100-second wait. Use `python3 kgo.py --wait ID` with its printed ID to continue.

While **requests** is on, a build needs no additional permission. On a GPU server every GPU action
starts allowed, and the user can switch individual actions off under **watch** in **Agent**. On Modal
each GPU action is a paid job.
`time` enables timing and `check`. The other choices are `ktime`, `cuda_trace`, `sass_trace` and `ncu`.
Read `allowed` and `mode` in `kscope-extra.json` before requesting GPU work. A CPU-only studio offers
builds and inspection, with no GPU actions. If an action is refused, report it as unmeasured.
Vera Rubin (`sm_107a`) supports only CUDA compilation and disassembly in this distribution.

### 2.5 Request states

`requests["<id>"]` in `kscope-state.json` keeps the newest 20 requests.

| state | meaning | what to do |
|---|---|---|
| `queued` | planned, waiting for its turn | wait |
| `running` | building or running; `now` says what runs and since when, and `pending` lists the kinds not landed yet | wait |
| `done` | it ran; `done` lists the kinds that landed (a build shows in `latest.build` instead), and `refused` may still name some | read `latest` |
| `refused` | nothing ran; `refused` says why per kind, or `why` for the whole request | read the reason and [2.6](#26-refusals-and-what-to-do-next) |
| `cancelled` | a `cancel` named it; `cancelled` lists the kinds that did not run | nothing |
| `superseded` | a newer request with newer code came first; `by` names it | read that request instead |
| `stopped` | the page left the kernel or reloaded before it finished; `refused` says so per kind | send it again with a new id |

Each request also holds `mode`, and when they apply `plan` (`{ok, why, file}` of the plan save), `set` (`{applied,
refused}`), `add` (`{added, refused}`), `files` (each fetch's path, by kind), `not_fetched` (why a fetch was not
written, by kind), `pages`, `results`, and while it runs `now`: `{kind, since}`, what runs (`build` while a build runs,
a time riding it included, else the kind) and when it began, an ISO time. An inline SASS build on a busy server can take
minutes, and `now` tells it from a page that stopped. Read result paths from `files`, never build them yourself.
`results` holds, by kind, what each kind of this request got, a build's included: `id` (the run, to fetch it whole with
`get`), `version`, `ok`, and `median_us` or the check's `word` where the kind has one, and for a build `unverified` and
the number of `warnings`. It stays when the person changes the code and `latest` drops the result. The history file
written when the result landed holds it whole, with every field of [2.8](#28-what-each-result-holds).

### 2.6 Refusals and what to do next

| where | text | what to do |
|---|---|---|
| `why` | `The person changed the code after the version you based this on, so nothing was applied or run, and the files now hold the person's text: a change you made to them since then is gone. ...` | Read `human_diff` (and the extra file's `sources` if `not_on_disk` names a file), redo your change on the current code, and send it with a new id and the `base` the text names |
| `why` | `The person changed the code after the version you based this on, so nothing was applied or run. Your files were not changed. ...` | The request brought no file change of yours (only `get`, `want`, `plan` or `set`): read `human_diff` and send it again with a new id and the `base` the text names |
| `why` | `The base you sent is unknown or expired (a base lasts up to an hour after its publication, or for as long as the code is still its code and you have not changed it since), so nothing was applied or run, and the files now hold the page's text: ...` | Read the state and the files again, redo your change, and send it with a new id and the `base` the text names |
| `why` | `go is not valid JSON`, `mode must be ...`, `plan names a .toml file ...`, `set is one object ...`, `add is a list of file paths ...`, `get asks for at most 32 ...`, `each get is a kind ...` | fix the request and send it with a new id |
| `go_error` | `a request with "want" needs an "id" ...` (or `"add"`), `the id <id> was used by a request older than the newest 20 ...`, or one of the texts above for a request with no new id; `go_error_id` names the go it answers | add a new id |
| `add.refused[file]` | the reasons in [2.11](#211-add-a-file) | fix what it names; nothing of the request ran |
| `refused[kind]` | `not allowed: the person lets you run it by lighting its chip in the Agent row ...` | ask the person to turn that kind on in the Agent row |
| `refused[kind]` | `agent requests are off` | the person switched requests off; ask them |
| `refused.build` or `refused[kind]` | `the build failed` | read `latest.build.why`, `file`, `line` and `diagnostics`, fix the source, send again |
| `refused[kind]` | `a newer edit took over the build`, `the build did not start ...`, `the page started a build, a run or a SASS Apply while this request read its plan ...`, `it did not run`, `the page left the kernel`, `the page reloaded before this request finished ...` | read the new state, then send again with a new id |
| `refused[kind]` | `the serve has not answered /api/status ...`, `the page could not read the serve's status ...` | the page lost its server; send again, and if it repeats, ask the person to reload the page |
| `refused[kind]` | `the launch plan was not saved: ...` | read `requests[id].plan.why` and `kscope-results/<id>.plan-save.json`, fix `launch.toml`, send it again with `plan` |
| `refused[kind]` | `Save the launch plan edits before an agent request` | the person has unsaved edits in their Launch pane; ask them to save or discard them |
| `refused[kind]` | `Save the launch plan before measuring ...`, `The launch plan names no grid or block ...`, `The launch plan still marks a value PLACEHOLDER ...` | (agent workspace) write the real plan to `launch.toml` and send it with `plan` |
| `refused[kind]` | `a setting did not land: <ids>` | read `requests[id].set.refused` |
| `refused[kind]` | `... needs a GPU — none is connected to this server ...` | only the person can connect one (Overview's "how to connect a GPU"): tell them, and work compile-only meanwhile, with builds, the SASS listing and `get plan`, which need none |
| `refused[kind]` | `... needs a GPU — this server runs no GPU work` | this server never runs GPU work, by design: tell the person, and work compile-only, with builds, the SASS listing and `get plan` |
| `refused[kind]` | `... needs a GPU — <another reason>` | the server's own words say why it has no GPU now: tell the person, and work compile-only meanwhile |
| `refused.time` | `... is not a version of this kernel's code that the page saw ...` | name a version from a `base` you were shown since the folder was paired |
| `refused.time` | `the page has no saved state of ...` | the page showed that code but no build of it that it can time, as with the kernel on screen when the folder was paired, which may have been built before the pair: put that code back in the files and send `{"want": ["build"]}`; once `version_ids` in `kscope-extra.json` names that version, put your change back and send the time against it again |
| `refused.time` | `both sides are the same build ...` | `against` names the code on screen: name the version you are improving on |
| `refused.time` | `the build on screen has no saved state the pair can pin: the page's catalog named none in 10 s ...` | when it says to, send the time again once `kscope-extra.json`'s `version_ids` names the code now's version; when `version_ids` already names it, the build on screen is another one, so ask the person |
| `refused.time` | `the build on screen is an inline SASS build whose patch has not landed ...` | send the time again once `latest.build` says the patch landed; a refused patch shows there |
| `latest.time.why` | `<version> and the code now have different kernel signatures ...` (with `code` and `buffers`) | nothing ran: make the signature change in a version of its own and time against that ([4.4](#44-prove-it-time-it-and-decide)) |
| `latest.time.why` | `the code now's outputs differ from <version>'s ...`, `... fail the plan's expected outputs ...` | the time ran but is not a pass: the two versions compute different values, or both fail `[expected]`. Fix the change, or check it another way ([3.6](#36-comparing-outputs-and-the-verdicts)) |
| `refused[kind]` | `skipped: <kind> did not pass (cheap stops at the first failure)` | read that kind's `latest` entry |
| `latest.cuda_trace.why` | `the __sass__ block's values differ from its else reference` | a block computes something other than its `else`: see [3.7](#37-proving-a-block-correct) |
| `latest.cuda_trace.why` (with `ok: null`) | `not compared: this block has no reference ...`, `not compared: 352 of 400 paired, all equal, ...` | nothing proves the block yet: give every block an `else`, or trace again after a build whose lines match ([3.7](#37-proving-a-block-correct)) |
| `latest.<kind>.why` | `outputs rejected` | the outputs failed the plan's `[expected]` check: the code is wrong, or the expected values are |
| `refused[kind]` | `unknown kind: ...` | use one of `build`, `check`, `time`, `ktime`, `ncu`, `sass_trace`, `cuda_trace` |
| `not_fetched[kind]` | `no <kind> result for this code: ask for it in want first` | add the kind to `want` in the same request |
| `not_fetched[kind]` | `the serve did not store this <kind> result ...` | ask for the kind again |
| `requests[id].plan.why` | the plan check's error, `<file> could not be read`, `the person has unsaved launch plan edits ...` | fix the file or ask the person |

Other reasons come straight from the server or the GPU run and say what failed in their own words. A reason about a
stale result (`the kernel changed while it ran`) is retried once by itself.

While the page holds the folder it writes the state at least every 15 s, so `alive_at`, the time of its last write,
tells you whether it is still there while a request stays `queued` or `running`. A browser runs a hidden tab's timers
about once a minute, so only an `alive_at` more than about 90 s old means the page is hidden, stuck or closed: ask the
person to show it. A reload reads the folder back by itself, or once the person presses Re-allow, and a request that
was unfinished then ends `stopped`. A recent `alive_at` means the page is busy, perhaps waiting for a busy GPU.
`kgo.py` says which when its wait runs out.

### 2.7 The two state files

CUDA Explorer writes two files after every change, and both carry the same `base` and `seq`, so you can tell they come
from one write. It writes `kscope-extra.json` first and `kscope-state.json` second.

**`kscope-state.json`** is what you read every time:

| key | what it holds |
|---|---|
| `schema` | `"kscope-pair@2"` |
| `seq` | grows on every publication; a write that only refreshes `alive_at` keeps it |
| `kernel` | the kernel's name in CUDA Explorer |
| `base` | the token to copy into your next request; it changes on every publication |
| `alive_at` | the time of the page's last write. While the page holds the folder it writes at least every 15 s, and a write that only refreshes this keeps `base` and `seq` ([2.6](#26-refusals-and-what-to-do-next), at its end) |
| `edited_by` | `"human"` when the person changed the code since your last accepted look, `"agent"` when only you did, or null |
| `human_diff` | when `edited_by` is `"human"`: a unified diff of the person's changes. Its new side matches the code now. Treat it as their intent and follow or extend it |
| `human_focus` | what the person points at: `kernel.cu:87` (their cursor) or `sass:0x02f0` (a SASS row they pinned) |
| `human_selection` | SASS lines the person selected for you, or null: `{function, lines, ranges: [{from, to, lines: [{pc, sass, src}]}], gone, lines_omitted}`. `gone` holds lines a rebuild changed or removed. Past 256 lines, `get ["selection"]` writes them all |
| `requests` | the newest 20 requests and their answers ([2.5](#25-request-states)) |
| `latest` | `build`, `check`, `time`, `ktime`, `ncu`, `sass_trace` and `cuda_trace`, each the newest result for the code as it is now, or null ([2.8](#28-what-each-result-holds)) |
| `say` | the results for the current code as one sentence, for you to pass on to the person if you like. The page does not show it |
| `go_error` | why the last `go` was not a request, or null |
| `go_error_id` | the `id` of the `go` that `go_error` answers, or null when it had none |
| `base_warning` | set when the `base` you sent was unknown or expired, or null |
| `not_on_disk` | the files whose current text in CUDA Explorer is not on disk yet (the person's typing not written back). Usually empty. For a file named here, read its text from `sources` in `kscope-extra.json`, not from disk |
| `ready` | only in an agent workspace: `true` once every file is watched; wait for it before the first request |

**`kscope-extra.json`** holds everything else, and you normally never read it. Open it only when:

- `not_on_disk` names a file: `sources` holds every file's current text, by the folder's name for it;
- you need the settings' values: `settings` (by id), or `get ["settings"]` for the whole table with options and help;
- a kind was refused `not allowed` and you want the list: `allowed`;
- you are in an agent workspace and need `workspace` (its binding), `built` or `launch`
  (`{configured, function, compare_against, expected}`, where `compare_against` is what the next Run compares
  against, or null when it runs alone).

Its other keys are `schema` (`"kscope-pair-extra@1"`), `seq`, `base` and `kernel` (those of its state), `version` (a
hash of the code: the same text gives the same version), `since_agent` (your last accepted look), `conflicts` (the
person's edits that could not be written back, one line per file), `mode` (the person's default mode), `baselines`
(the first time of each launch, which `vs_baseline` compares with), `history` and `previous` (the newest two files in
`kscope-history/`). `version_ids`, `human_base`, `go_read`, `agent_seq` and `written_back` are the page's own, which it
reads back when it reloads, so a reload keeps your place: the versions you can time against, the person's edits you have
not seen, your last `base`, the last request it read, which does not run again, the first publication after your last
change, and which folder texts are its own write-backs rather than your changes.

### 2.8 What each result holds

Every `latest.<kind>` has `version` (the code it is of), `ok`, `why` when `ok` is false, and `by` (`"agent"` when your
request asked for it, `"human"` when the person ran it). A GPU result also has `id` (to fetch it whole, or null),
`measured_version_id` when the server named the saved state it measured (the `v_` id that `expect_version` takes),
`device` (the board it ran on) or `gpu_type`, and `warning` when it ran on a guessed launch: a `default launch: ...`
warning means no plan set the grid and block, so it ran 1 block of 32 threads, and `made-up sizes: ...` means the plan
still has the sizes CUDA Explorer invented. Never compare times taken on a warning. `latest` follows the code, not the
plan: after a time of a temporary plan, `latest.time` and `say` show that time until the next one, even once
`launch.toml` is back. A request's own results stay in its `results` ([2.5](#25-request-states)) when `latest` moves
on.

`latest.time`:

| field | meaning |
|---|---|
| `median_us` | the benchmark's median, in microseconds |
| `vs_baseline`, `baseline_us` | the change from the first time of the same launch on the same GPU, like `"-18.4%"` (negative is faster), and that first time. A raw percentage, with no noise call |
| `new_launch` | `true` when no earlier time had this launch, so there was nothing to compare with |
| `verdict` | CUDA Explorer's call on this time: `{call, delta_pct, noise_pct, against, against_us, why}`, with `rounds` for a time in one dispatch, `against_run` for one against `previous`, and, for a time `against` a version, `why_code` beside `why`. `against` says what it was compared with: the version you named in `against`, or `original`, timed beside a SASS patch in one dispatch, or `previous`, the newest earlier correct time at this launch on the same board, whatever code and whoever's it was: `against_request` names the request of yours that made it, or is null when none of your newest 20 did (the person's run, another client's, or an older one). `call` is `FASTER`, `SLOWER` or `PARITY`, or null or `INCONCLUSIVE` with `why` (nothing earlier on that board, another launch, wrong outputs). `delta_pct` is the change in percent, negative is faster, and `noise_pct` the band it had to clear. `unchecked: true` means nothing checked the outputs, so the call says nothing about correctness |
| `outputs`, `outputs_against` | how the server judged this run's outputs, in the words of `latest.check.outputs` ([3.6](#36-comparing-outputs-and-the-verdicts)): `identical` or `pass`, `ran` (nothing to check them against, so a time of unchecked outputs), or another word that is not a pass. For a time `against` a version, `outputs_against` names it: the outputs were judged against that version's and by the plan's `[expected]`, so two versions that agree on wrong values still fail |
| `vs_original`, `original_launch_differs` | when the page timed a SASS patch against its original in one dispatch |
| `vs_ref`, `ref_launch_differs` | when the page timed the current build beside a reference in one dispatch (the pinned reference, the source's reference or state B), the change against it, like `vs_original`; `ref_launch_differs` instead, naming what differs, when the reference ran at a launch of its own, so the two times are not compared |
| `launch` | the launch that ran: `grid`, `block`, `shmem`, `counts` (each buffer's element count), `scalars`, `work` (the inputs' types and fills) |
| `code`, `buffers` | for a time against a version that the server turned down: its refusal code, and the buffers it names |
| `via` | `"pair"` for a time against a version in one dispatch, `"ktime"` when the time came from the Warp timeline's own base run (cheap mode) |

`latest.ktime` has `headline` and `top_waits`, up to three: each has `at` (`file:line` of the instruction waited on,
the producer, so for a load the load's line), `sass` (its text), `pc`, `share` (the fraction of all wait time, 0.21
meaning 21 %), `cycles` (the median wait) and `inlined_from` for a header line. `latest.build` has `registers`
(`{function: count}`), and `warnings` and `unverified` when the inline SASS patch has them; a failed build has `why`,
`file`, `line`, `diagnostics` and `stderr`, and a refused patch `code` and `hint` too
([3.8](#38-common-refusals-and-their-fixes)). The other kinds have `headline`.

Fetch a result whole with `get`. It lands in `kscope-results/<id>.<kind>.json`, and `requests[id].files` names the
path. A result over 64 KB is an outline: its big values are moved to page files and replaced by stubs,
`{"$page": "<path>", "pointer": "/a/b"}` for one value or `{"$pages": [first, last], "files":
"kscope-results/<id>.<kind>.p<N>.json", "pointer": "/rows"}` for an array, a string or an object cut in parts. A page
file holds `{pointer, value}` or `{pointer, from, to, items | text | keys}`. Read the outline first, then only the
pages you need.

`kscope-history/` keeps one file per new result (the newest 50), named like
`20261029T174512Z_v3d7e_agent-rt3_time-41.2us.json`: time, version, who, kind and headline. Each holds the state as it
was then, so an older result stays readable after the code moved on, and its `latest.<kind>.id` fetches it whole with
`{"kind": ..., "id": ...}`.

`get ["results"]` lists the kernel's stored results of every version the server still keeps, the person's and other
clients' included: timings, Warp timelines, SASS traces, NCU profiles and CUDA traces, the newest 20 of each kind
by when they ran. It reads only what is stored, so it runs nothing on the GPU and needs no chip. The file holds
`results`, a list for each kind (`sassrun` and `pair` are timings, `profile` is NCU and `trace` is CUDA traces), and
each row has its `run_id` (a CUDA trace's `id`), `created_at`, the version it measured in `measured_version_id` or
`version_id`, `gpu` where the server knows it, `verdict` (its headline) where it has one, and two fields the page adds.
`entry` is how the person's page words that result, in the person's local time, so you can name it to them the way
they see it. `get` is the entry that fetches it whole, like `{"kind": "ktime", "id": "rn_..."}`: put it in the `get` of
your next request. A row whose kind keeps no readable document here, such as a profile with no parsed record, has a
`time` fetch, which writes the run's stored row. A block trace's two sides are two rows, told apart by `side`.
`{"kind": "results", "args": {"function": "<the function>", "limit": 50}}` keeps one function's results and up to 50
of each kind.

### 2.9 The launch plan: launch.toml

The plan says how to launch the kernel: grid, block, shared memory, each parameter's input or value, the outputs to
read back and check, and the benchmark. `launch.toml` is the plan of the function on screen, and
`launch.<function>.toml` each other function's. Editing the file changes nothing until you send it:

```sh
python3 kgo.py '{"plan": "launch.toml", "want": ["time"]}'
```

The request's `plan` says `{ok: true, file}`, or `{ok: false, why, file}` with the plan check's answer in the file.
`{"get": ["plan"]}` writes the saved plan to `kscope-results/<id>.plan.json`, whose `source` is the plan as TOML with
every line explained, and `{"get": ["plan_keys"]}` writes every key a plan takes, with its values, default, an example
and the check's answer to a wrong value, plus whole example plans.

A good timing plan for an elementwise kernel:

```toml
# y = a * x + b over 16M floats: 64 MiB read and 64 MiB written
grid = "cdiv(n, 256)"
block = 256
bench = { benchtime = 0.5, warmup = 20 }

[dims]
n = 16777216

[args]
x = { fill = "randn", n = "n", seed = 1 }
y = { fill = "zero", n = "n" }
a = 2.0
b = 0.5
n = "n"
```

Use the real problem size, because a kernel that runs for a few microseconds measures launch overhead, not your
code. `readback` (by default the whole buffer, within the run's budget) sets how many leading elements of each buffer
come back, and a check compares only those ([3.6](#36-comparing-outputs-and-the-verdicts)). The budget is 8,388,608
elements per buffer and 8 MiB per result across both sides of a compare, so a 32 MiB output is cut to a window.
Never set `readback = 0` for an output, because the Warp timeline checks its instrumented runs against the plain run
only on buffers read back. `[expected]` takes reference values, `{ h5 = "file", dataset = "name" }` or a short list of
numbers, so it suits a small known answer rather than a big output.
`gpu_type = "RTX-PRO-6000"` pins the GPU, and the next build then targets that GPU's arch.

### 2.10 Settings

Nearly every control in the page is a setting with an id, and `set` changes it:

```sh
python3 kgo.py '{"set": {"ktime.capture.capture_mode": "lifetime"}, "want": ["ktime"]}'
```

The request's `set` says `{applied: {id: value}, refused: {id: why}}`. `{"get": ["settings"]}` writes the
whole table (each row's id, section, label, type, value, default, options, bounds and help). The person sees a toast,
"Agent set ...", and the control flashes, so set back what you changed when you are done. Some rows stay the
person's and refuse: what runs on the GPU by itself (`edit.autoRecompile`, `edit.then`, `perf.steps`,
`sme.afterApply`), their controls over you (`pair.agent`, `pair.allow`), GPU time limits, the server's own settings,
and the plan's rows, which change only through `launch.toml`. Settings you will want:

| id | what it does |
|---|---|
| `launch.readback.outputs` | how many leading elements of each output come back and are compared: `plan` (the default: the plan's own `readback` where it sets one, else the first 65,536), `0`, `10`, `4096`, `65536`, `25%` or `100%`. The plan's `[expected]` checks use whole buffers whatever this says |
| `ktime.capture.capture_mode` | `detailed` (the default), `direct` (one build that times every wait: for a big kernel where detailed leaves waits out), `lifetime` (one record a warp: occupancy and tails) or `hang` (for a kernel that never ends) |
| `ktime.capture.quick` | one shard only: a fast first look |
| `ktime.capture.warps` | which warps to capture, as a JSON string: `"{\"ctas\": [0, 1], \"max_warps\": 8}"` |
| `sasstrace.first`, `sasstrace.count`, `sasstrace.cta`, `sasstrace.range` | which warps (1 to 64) and which SASS rows the SASS trace records |
| `output.traceWarp` | the warp the CUDA trace records, as text: `"0"`, or `"all"` |
| `output.traceScope` | `block` (every `__sass__` block against its `else`, the default) or `block:N` for one block |
| `edit.inlineSassSbScope` | how far the scheduler may reach outside a block: `block`, `program` or `program+stalls` ([3.3](#33-scheduling-what-you-write-and-what-the-checker-enforces)) |
| `launch.profileMode` | the NCU profile's depth (`full_no_pm` by default) |

### 2.11 Add a file

Write the new file into this folder first, then name it in `add`, in the same request as the edit that uses it:

```json
{"id": "f1", "base": "v_3d7e9a1b2c3d:41", "add": ["include/util.h"], "want": ["build"]}
```

The page reads each file when it reads `go`, and before the rest of the request runs it adds them all to the kernel in
one save. A target of a project gets them as the person's Files & targets dialog would add them. A kernel of its own
(made by **New**, `kernel_new` or a build) has no project: it is the files its build reads, so include each file you
add from its code in the same request, and the page builds it with them. That one build is their save and the
request's build: they are added when it passes, and a compiler setting in the same request's `set` lands after the add
and builds once more. When the person types while it builds, the files are still added and their typing stays their
newer edit, so the request's build and kinds say `a newer edit took over the build`: read the state and send those
again. A build that fails leaves its text as the kernel's saved text on the serve, as any failed build does, so fix
the code and send again, or put your edit back and build. Each file opens as a source tab and `kscope-project.json`
names it. From then on it is one of the kernel's files: change it in place and send a request, as for any other, and
never name it in `add` again. `requests["f1"].add` is the answer:

```json
"add": {"added": ["include/util.h"], "refused": {}}
```

`add` only makes files: it never writes over, renames or deletes one. It adds all of its files or none. When a name,
the save or the build that saves them is refused, `added` is empty, `refused` says why for each name, and the request
ends `refused`. Its `cancel` and `focus` have taken effect already, because the page applies them when it reads `go`,
but nothing else of it runs: its kinds, its `set`, its `plan` and its fetches each say `the request's add was refused,
so this part of it did not run: requests[id].add says why`, and so does a build you asked for, unless the add's own
build failed, whose words it then gives. Your edits to the kernel's other files are not part of the request, so they
have landed in the editor already, as every edit you write in this folder does: put them back, or fix the add and send
the request again with a new id. A request whose `base` you read before the person's latest edit is refused whole, as
any request is ([2.6](#26-refusals-and-what-to-do-next)), and adds nothing.

| `add.refused[file]` | what to do |
|---|---|
| `already a file of the project: add only makes new files, so edit this one in place in the folder` | edit that file, and send the request without it in `add`. A name that differs from a project file only in case is that file, because a folder on macOS or Windows holds the two as one |
| `not a relative path inside the agent folder (no leading /, no \, and no empty, . or .. part)` | name the file by its path in this folder, with `/` between its parts |
| `a name CUDA Explorer keeps, in any case, for the pair's own files and an agent's guides, so no source may take it` | choose another name. These names are kept in any case, as a file's name or as the first folder of its path: `AGENT.md`, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `go`, `kgo.py`, `kscope-extra.json`, `kscope-guide.md`, `kscope-history`, `kscope-project.json`, `kscope-results`, `kscope-sass-atlas.md`, `kscope-sass-reference.txt`, `kscope-state.json` and `kscope-workspace.json` |
| `a launch plan: send it with plan` | a `.toml` file, or a plan that `kscope-project.json` names, is a launch plan, which `plan` sends |
| `__proto__ cannot name a file here` | choose another name |
| `not added, because add adds all its files or none, and another of them was refused` | fix the names refused for a reason of their own, then send the request again with a new id |
| `<file> is not in the agent folder`, `<file> could not be read: ...` | write the file before you send the request |
| `<file> is <n> bytes, over the 1 MiB (1048576 bytes) the page reads of a folder file, which is also the serve's cap on one project file` | make the file smaller, or split it into files of at most 1 MiB each |
| `no file the build read includes it, and a kernel that is not a target of a project is the files its build reads: include it from the kernel's code in the same request` | a kernel of its own only: its build passed without reading the file, so write the `#include` that uses it and send the request again with a new id. When the build read some of the files, those are `added` and only the others are refused this way |
| `the build that adds the files to this kernel did not pass, so none was added; its words follow. Fix the code in the folder and send the request again with a new id (...)` | a kernel of its own only, whose add is a build: the parenthesis gives the build's own words, the compiler's first error for a compile that failed (`the build failed: inc/util.h(3): error: ...`), and `refused.build` gives them too when the request asked for a build. The server's refusals come the same way: more than 128 files, a path of more than 64 parts or 1,024 bytes or with a part over 255 bytes, a path part with a character other than a letter, a digit, `.`, `_` or `-`, or an `#include` that reaches outside the kernel's tree |
| `the serve saved the build that adds the files to this kernel, but the page did not load it, so it does not show them yet. Once it does (ask the person to reopen the kernel or reload the page) they are the kernel's files: read the state, and never name them in add again` | a kernel of its own only: the person left the kernel while it built, or the page failed to load the build. Do as it says; the files are the kernel's, so another `add` of them is refused as files it has |
| `this kernel's source is a file outside any folder of its own, and a build of it with new files would rename that file: put the code in it instead, or ask the person to make the kernel a target of a project (...)` | a kernel of its own only, made from a file elsewhere on the server (the parenthesis gives its path, absolute or above its folder): put the code in that file, or ask the person |
| `the project document changed while the page added the files, so none was added: send the request again with a new id` | send it again with a new id |
| `the page could not read the project ...`, `the serve did not answer the project save` | send it again; if it repeats, the page has lost its server |
| the server's own words, with its code in parentheses when it has one | the server refused the save: a file over 1 MiB, a project over 4 MiB or of more than 128 files, a path of more than 64 parts or 1,024 bytes or with a part over 255 bytes, a path part with a character other than a letter, a digit, `.`, `_` or `-`, or an `#include` that reaches outside the project's tree (`include_escapes`). Fix what it names and send again |
| `agent requests are off` | the person switched your requests off; ask them |

## 3. Inline SASS

### 3.1 What a block is

A `__sass__` block is a few SASS instructions written inside the CUDA source, at the place they should run. NVCC
compiles the file with placeholder code where each block stands, and CUDA Explorer then finds that code in the cubin,
binds the block's named values to the registers the compiler chose, lets the scheduler set every control bit you did
not pin, checks the result with the assembler and disassembler, and patches the block in. The rest of the kernel stays
exactly as NVCC made it. A build that cannot do this safely refuses and says why, and never guesses.

```cuda
extern "C" __global__ void scale(const float* x, float* y, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i], r;
    __sass__(in(a), in(s), out(r)) {
        FMUL $r, $a, $s
    } else {
        r = a * s;
    }
    y[i] = r;
}
```

`kscope-sass-reference.txt` in this folder is the full reference from the engine's own tables: every binder, option,
operand form, span field and refusal code, with examples that build. Where available, `kscope-sass-atlas.md` covers
the target architecture, instructions, scoreboard rules and measured hardware idioms. You can
query any chapter or op on demand via `{"id": "k1", "get": [{"kind": "isa", "args": {"op": "FFMA"}}]}`, or
`{"id": "k2", "get": [{"kind": "sass_atlas", "args": {"chapter": "idioms"}}]}`. CUDA Explorer writes both at pick.

### 3.2 Syntax

`__sass__( item, ... ) { rows } else { CUDA }`, in a `.cu` file, in an `extern "C"` kernel or a device function
inlined into one.

- **Binders** name the CUDA values the block uses. `in(x)` reads `x` and must not write it. `out(x)` must write every
  32-bit part of `x` on every path through the block. `inout(x)` reads and may write. `in(x = expr)`, `out(x =
  lvalue)` and `inout(x = lvalue)` declare `x` on the spot. Use `out` rather than `inout` for a pure result, because
  `inout` makes CUDA compute `x` first. A binder is 4, 8, 16 or 32 bytes (pack smaller values), never a predicate.
  A width suffix checks the size at compile time: `in_64(p)` for a pointer, `out_128(v)` for a `float4`, and
  `_32`, `_2x32`, `_4x32`, `_2x128`.
- **Operands**: `$x` is the register bound to `x`, `$x.x` to `$x.w` (or `$x.0` to `$x.7`) its 32-bit parts, `$p.64`
  a 64-bit binder as an address, `[$p.64+0x10]` with an offset. `desc[AUTO]` is the kernel's global memory
  descriptor for a load or store: `LDG.E.128 Q0, desc[AUTO][$p.64]`. `!x` marks the last use of `x`, so its register
  can be reused. Physical registers (`R12`, `UR4`, `P0`, `RZ`, `PT`) are used as written, and only when free. Never
  write `R1`, an `in` binder, `RZ` or `URZ`.
- **Scratch registers** need no declaration: `V0`, `V1`, ... are single registers, `D0` an aligned pair, `Q0` a quad,
  `X0` an octet, `UV0`, `UD0`, ... the uniform file, `VP0` and `UVP0` predicates. Members are `Q0.x` to `Q0.w`. One
  scratch name is one register (or one group) for the whole block, and CUDA Explorer picks free ones, growing the
  register count if it must. A name may stand where the number does: `D_address`, `V-tmp` and `Qe4m3` (the class,
  then a lowercase letter, `_` or `-`, then letters, digits, `_` and `-`). A `-` before a digit ends the name, so
  `[D_addr-0x10]` keeps its offset; write `_` to put a digit after a separator.
- **Rows**: one instruction a row, written exactly as `nvdisasm` prints it, with every source operand (`FFMA $r, $a,
  $b, RZ`, not `FFMA $r, $a, $b`). A trailing `;` is allowed. `//` and `/* */` comments work. A guard is `@P0`,
  `@!P0` or `@VP0`. Copy the forms NVCC chose from `{"get": ["sass"]}`: builds use `--use_fast_math`, so NVCC writes
  `FMUL.FTZ` and `FADD.FTZ`, and a plain `FMUL` in your block differs from it on denormal inputs.
- **Labels and branches**: `loop:` on its own row, then `BRA`, `BRA.U`, `BRA.DIV` to a label of the same block, and
  a plain `EXIT`. `BAR.SYNC 0` (a constant id) is allowed. Calls, returns, indirect jumps, `BSSY`/`BSYNC` and
  `MEMBAR` are refused: keep those in CUDA, and use the `fence` option instead of a membar.
- **Options** go in the binder list: `sched(preset)` (below), `fence` (keeps NVCC's memory work from moving across the
  block), `cycles(t)` (counts the block's cycles into `t`), `force` (builds past the forceable checks and marks the
  build unverified: use it only when the person agrees).
- **Directives**: `.mark name` (a Warp timeline mark), `.begin name` and `.end name` (a span timed as one), and `.word
  0x<32 hex digits>` (a raw instruction word, which needs `arch(...)` and `sched(exact)`).

Two more examples that build. A quad loaded in one instruction and read by member:

```cuda
extern "C" __global__ void sum4(const float4* src, float* out) {
    int i = threadIdx.x;
    const float4* p = src + i;
    float r;
    __sass__(in_64(p), out(r)) {
        LDG.E.128 Q0, desc[AUTO][$p.64]
        FADD V0, Q0.x, Q0.y
        FADD V1, Q0.z, Q0.w
        FADD $r, V0, V1
    } else {
        float4 v = *p;
        r = (v.x + v.y) + (v.z + v.w);
    }
    out[i] = r;
}
```

A row the scheduler places and two rows whose control bits are pinned:

```cuda
    __sass__(inout(v), in(c)) {
        FFMA $v, $v, $c, $c
        {S4 Y} FFMA $v, $v, $c, $c
        FADD $v, $v, $c {S5 W- R- B-}
    }
```

### 3.3 Scheduling: what you write and what the checker enforces

Every SASS instruction carries control bits: a stall count (`S`, 0 to 15 cycles before the next instruction issues),
a yield flag (`Y`), a write scoreboard (`W`, 0 to 5) that a variable-latency result (a load, a `MUFU`, a shared memory
access) releases when it lands, a read scoreboard (`R`) released once its sources are read, and a wait mask (`B`, a
list of scoreboards to wait on before issuing). Fixed-latency results (`FFMA`, `IADD3`) are covered by stalls alone;
variable-latency ones must be covered by a scoreboard and a wait.

- **A row without a span is scheduled for you**, which is what you want almost always. The scheduler of record sets
  its stall, yield, scoreboards and waits, using the preset: `nvidia_mimicry` (the default: NVIDIA's own spacing,
  raised where measured floors need more), `conservative` (never tighter than NVCC was seen to emit), `exact` (what
  ptxas would emit, no floor layer; a pinned stall below the floor ships and marks the build unverified). `hardware`
  and `nvidia_mimicry+rows` go below NVIDIA's contract and are never verified. Name the preset in every block or in
  none, because every block of a build must use the same one.
- **A span pins a row**: `{S4 Y W2 R- B0,1}`, at the start of the row or at its end. `S` is required in every span.
  Stall 0 is only for `NOP`, and stall 0 or 12 to 15 needs `Y`. Omitted `W`, `R` and `B` mean none.
- **What is refused** (`sched`): a pinned stall shorter than the dependent instruction needs (`FFMA`'s result needs 4
  cycles: `{S1} FFMA` followed by a reader refuses, and the message says which stall to raise), and any
  variable-latency dependency that the shipped control bits leave uncovered, in every preset. A pinned load needs its
  own `W`, and its pinned reader needs that scoreboard in `B`; better, leave loads unpinned. The scheduler may add a
  wait to a pinned row's `B` and says so in `latest.build.warnings`, but never changes a pinned stall.
- Settings you may change for the patch: `edit.inlineSassSbScope` (`block`, the default, `program` or
  `program+stalls`: how far the scheduler may reach outside the block; when the checker refuses NVCC's own rows next to
  your block, `program+stalls` lets it fix them), `edit.inlineSassOnPressure` (`auto`, `strict`, `grow`: whether
  scratch may raise the register count) and `edit.inlineSassPredLiveOut` (`warn`, `refuse`).

Control bits do not carry over between GPUs: a schedule correct on one arch can be wrong on another, and only a run
on the target GPU proves an edit. Builds use `--use_fast_math` by default.

### 3.4 The else branch

The `else { ... }` after a block is plain CUDA that you claim computes the same values. It is three things at once:

1. **The meaning**, for the person reading the source: what the block does, in CUDA.
2. **The fallback**: with every block of the file given an `else`, the file with each block replaced by its `else`
   is **this source's reference**, the kernel's **reference twin**. It is built when something asks for it: the
   compare target `source ref (else)`, the SASS pane's **vs plain CUDA**, the block trace, "Compare vs ref" with
   nothing pinned, or your `ref: "stated"`. A build never builds it and never pins it, so it moves no pin.
3. **The correctness check**: `{"want": ["cuda_trace"]}` on a kernel whose blocks all have an `else` runs the block
   trace: the SASS build and the reference twin on the same GPU with the same inputs, recording each block's binders
   per thread, and comparing them bit for bit. `latest.cuda_trace.diff` says whether the two sides were `identical`,
   whether the comparison was `complete` (a capture cut short compares only part, and `partial` says why), how many
   threads were compared and diverged, and `first`, the first difference: the `block`, `at` (its line), the thread,
   the lane, and the two values as `sass` and `cuda`. `verdict` is one of `equal`, `differs` or `not_compared`. It is
   `ok: false` with `why: "the __sass__ block's values differ from its else reference"` when any block differs. When
   nothing was compared, because the block has no reference, the two sides ran on different inputs, no value paired,
   or only some values paired (lines that moved), it is `ok: null` with `verdict: "not_compared"` and `why` saying
   which: that is neither a pass nor a failure, so never count it as a passed check. `ok: true` with
   `verdict: "equal"` can still rest on a partial capture: read `diff.complete`. `"get": ["cuda_trace"]` adds the
   whole comparison.

It is all or nothing: if one block of the file has no `else`, no twin is built. The block trace needs the else twin,
so it compares nothing while a `__ref__` block is in the file: prove a SASS block in a file whose reference is its
else twin, and wrap the file in `__ref__` only for a CUDA rewrite. Write the `else` with the same rounding as your
SASS (`__fmul_rn`, `__fmaf_rn`, `__fadd_rn`) when you want bit-identical agreement, because NVCC may fuse a plain
`a * b + c` into one `FFMA`. The reference build keeps the `else` body alone, so a name that the binder list declares
(`in(v = x[i])`) does not exist there: write the `else` in the kernel's own variables (`y[i] = a * x[i] + y[i]`).

### 3.5 References: `__ref__` twins and pinned references

A **reference** is the version of the kernel a check compares against. A kernel gets one in three ways:

- **The else twin**, as above, for a file whose `__sass__` blocks all have an `else`, built when something asks for
  it.
- **A `__ref__` block**: `__ref__ { old code } else { new code }`, anywhere in the source. The kernel builds the
  `else` side, and the first side is this source's reference, built when something asks for it, as the else twin is.
  Use it to keep the original CUDA as the reference while you rewrite it, for example the scalar loop as the reference
  of your vectorized one. The `else` is required (it may be empty), and nesting is refused.
- **A pin**, which only a person or an agent makes: in the `ref` popover (including older versions, another
  kernel or project, and **Pin source's ref**, which pins this source's reference), History (a state of the kernel
  on screen), Look mode, or `ref_set`. It stays as they left it, and no build moves it. An earlier build of the else
  twin pinned this way is a pin like any other: `source ref (else)` stays a choice beside it. **Unpin** leaves no
  reference pinned.

### 3.6 Comparing outputs and the verdicts

`{"want": ["check"]}` runs the kernel once, untimed, at the plan's launch, and judges its outputs, exactly as the
person's **Run** button does. The person's **compare** selector in the Execution pane decides what runs beside it. Its
options read `off`, the pin (`ref · source ref` while the pin is this source's reference, `ref · <id>` for another
pin, `ref (nothing pinned)` with none), `source ref (else)` with its build state (`not built yet`, `building`, `did not
build`, or nothing once built), `original` and `state B · <id>`. The default is `off` except for tutorials and
starting kernels marked for comparison, which start on `source ref (else)` when available.
Only the person changes it, so ask them when you need the comparison (`launch` in `kscope-extra.json` reports
`compare_against`, null when the next Run runs alone, and `expected`). When a target is chosen, both **Run** and
**Perf** run it beside the current build with no silent fallback: a target that cannot be used now refuses the Run
in the words the page shows, and a Perf against a saved build refuses a plan with `bench.pre`. The plan's
`[expected]` outputs are checked as well unless the person unchecked **expected** (`launch.expected: false`). A Run
the person presses lands in
`latest.check` as well, with `by: "human"`. `latest.check` holds:

| field | meaning |
|---|---|
| `ok` | `true` only when `outputs` is `identical` or `pass`; otherwise `false`, with `why` saying what failed or that nothing was compared |
| `outputs` | `identical` (every compared output equal bit for bit), `pass` (within the tolerances, or a passed acceptance check), `fail`, `differ`, `unverified` (part of an output was not compared), `ran` (nothing to compare against: the run proves nothing), `unknown`, `incomplete`, `none` or `error` |
| `word` | the serve's word for a comparison, which tells the passes apart: `identical` (bit for bit), `identical in a sample` (only a window was compared), `within tolerance`, or `passed`, and `different` or `failed` |
| `against` | `reference`, `original`, `expected` (only the plan's `[expected]`), or null |
| `compared`, `differ` | how many outputs were compared, and how many differ |
| `worst` | the first output that differs: `{name, abs}` (its largest absolute difference) |
| `note` | the first reason, when there is one |
| `id`, `device` | the run, and the board it ran on |

The comparison uses the plan's `atol` and `rtol` (both `1e-5` by default) or `[tol]` per output, and non-finite values
agree only with themselves. A pinned acceptance rule, which the person can set, wins over the tolerances.
`{"get": ["check"]}` writes each output's `comparison` in the server's own words. A row compared against the other
side has `name`, `param` (the argument's index), `identical`, `within_tol`, `n_diff` and `n_bad` (elements that
differ, and that differ beyond the tolerance), `max_abs_diff`, `max_rel_diff`, `first_diff_index`, `first_diffs`,
`values` (a few elements of both sides there), and `compared`, `read_back` and `count` with, for a whole compare on
the GPU, `whole_by` and `judged_elements` (below). A row judged by `[expected]` alone has `pass`, `exact`, `n_diff`,
`n_bad`, `max_abs`, `max_rel` and `first_diffs`. These come from the run's stored record, so they survive a reload. A
check that compared nothing, or a run stored before records kept them, has `comparison: null` and says why in
`comparison_why`.

**What a check covers.** Each row of the comparison says how much of its buffer was judged, in `compared`. `full`
means every element: either the whole buffer was read back, or the GPU server compared it whole with the other side's
on the GPU (`whole_by: "kernelbox"`, with `judged_elements` the buffer's count), whatever `read_back` says.
`digest+window` means the elements read back were compared and both sides' digests of the whole buffer decide the
rest: equal digests prove it identical, and digests that differ past the window fail the check as `unverified`.
`window` means only the elements read back were compared and the rest not at all: `word` then says `identical in a
sample`, or the check is `unverified` where the whole buffer had to be judged. Only then read back more, or check
again at a smaller size whose output fits, besides the real size.

A check against a reference also runs further input sets in the same dispatch: by default the plan's own inputs, 3
fresh random seeds and one set with a few NaN and Inf values, 5 in all, and it passes only when every set does
(`note` says how many passed). It runs the plan's inputs alone when they are captured, when the plan fixes
`[expected]` outputs, or when a buffer is packed. Non-finite values agree only with themselves.

**The verdict on speed** is separate from the verdict on outputs, and a fast run with wrong outputs is just wrong.
`latest.time.verdict` is described in [2.8](#28-what-each-result-holds), and [4.4](#44-prove-it-time-it-and-decide)
says how to get one you can decide on.

### 3.7 Proving a block correct

1. Give every block an `else` that rounds the way the SASS does, so the file builds a reference twin.
2. Send `{"want": ["build", "check", "cuda_trace"]}`. `latest.check.outputs` must be `identical` or `pass` against
   `reference`, `latest.cuda_trace.verdict` must be `equal`, and `latest.cuda_trace.diff` must say `complete`.
3. Check at the real problem size, read back enough of it ([3.6](#36-comparing-outputs-and-the-verdicts)), and with
   inputs that reach the edge cases (`randn` with a large `std`, or values near zero for a division).
4. Only then time it ([4.4](#44-prove-it-time-it-and-decide)).

For a CUDA rewrite with no SASS, wrap the old code and the new code in one `__ref__ { old } else { new }` block,
then `check` as above.

### 3.8 Common refusals and their fixes

A refused build comes back as `latest.build.ok: false` with `why` (a sentence that names the file, the line and the
fix), `code` (the refusal code), `hint` when the server has one, and `diagnostics` (one per located line). Look the
code up in `kscope-sass-reference.txt`.

| code | what it means | fix |
|---|---|---|
| `syntax`, `span` | a malformed binder, option, row or span | the message names the token; a span is `{S<0-15> [Y] W.. R.. B..}` |
| `assemble` | a row does not assemble, usually a source operand left out or an immediate that does not fit | write the row exactly as nvdisasm prints it, every operand included |
| `write_to_in`, `write_to_rz` | the block writes an `in` binder or `RZ` | bind it `inout`, or write a scratch register |
| `missing_out_write`, `read_before_write` | an `out` is not written on every path, or is read before it is written | write it unguarded before the paths split |
| `scratch_read_before_write` | a scratch register is read before it is written on some path | write it first |
| `width_mismatch` | a binder's size differs from its suffix, or is under 32 bits | fix the suffix or the type |
| `group_misaligned`, `group_too_narrow`, `register_file_mismatch`, `scratch_unit_access` | a wide operand starts on the wrong member, a group is too narrow, the wrong register file (`D0` for a uniform load: use `UD0`), or a member past the group | use the class and member the message names |
| `scratch_pool_dry`, `uniform_pressure` | no free register (or aligned group) at that row; the error names the file (R, UR, P or UP), the name, the counts and the routes that help | fewer names of that file live at once (one name reused inside a loop; fewer VP or UVP names for a predicate file, which never grows), the names the error lists written in the class it names (bind's allocator placed the block that way first), `on_pressure` `auto` where the error names growth, or the block moved |
| `use_after_release`, `release_live_out` | a row reads a register after its `!` last use, or `!` releases a value the code after the block still reads | move or drop the `!` |
| `raw_register_not_free`, `read_illegal`, `write_illegal` | a physical register the block does not own, often the hidden half of a wide operand | use a binder or a full-width scratch group |
| `sched` | pinned rows closer than the GPU allows, or a wait that cannot be placed | raise the stall the message names, or drop the spans |
| `sched_mode` | blocks use different presets, or the preset is not served on this arch | one preset in every block, or none |
| `control_flow`, `label`, `barrier`, `membar` | a call, return, indirect jump, convergence barrier, bad label, unsupported barrier or a membar | keep that part in CUDA; branch only to this block's labels; use `fence` |
| `foreign_row_in_region`, `live_out_def_in_region`, `multi_entry_region`, `two_blocks_one_loop` | NVCC moved its own work into the block's place, or merged blocks | bind the value as `out` or `inout`, add `fence`, or separate the blocks with a data dependence. When the row named reads a kernel parameter (`c[0x0][0x160]`) that the block already binds with `in`, ptxas reloaded the parameter inside the block's place: do the work that reads it in CUDA before the block (a bounds check as `if (i >= n) return;` above the block, not a guarded `EXIT` inside it), and keep such a block out of a loop |
| `marker_base_not_uniform` | the named row has a placeholder offset on an ordinary register that the tool cannot prove holds 0 there: either the compiler holds a block's placeholder address in it, as it may for a block in a loop it keeps, or the row is the kernel's own access at that offset, and the tool cannot tell which | move the block out of the loop, or put the whole loop inside the block |
| `marker_outside_region`, `guarded_marker` | NVCC moved, rotated or predicated the block's placeholder code | move the block after the branch, under a plain if, or out of the condition |
| `no_descriptor`, `descriptor_ambiguous` | `desc[AUTO]` found no descriptor, or more than one | load through a pointer elsewhere in the function, or drop a cache hint |
| `compile` | the CUDA around the block did not compile | fix the quoted NVCC error |
| `ref` | a reference build needs an `else` on every block | add the missing `else` |
| `unavailable` | the server lacks its assembler, scheduler data or compiler | tell the person; nothing you write fixes it |

## 4. The method

Make one change at a time, measure it, and keep it only when it is both correct and faster. Each step below names the
request that does it.

### 4.1 Measure first

1. **Time the kernel as it is**, at the real problem size: `{"want": ["time"]}`. Note `median_us` and `device`.
2. **Know the ceiling.** Work out the bytes the kernel must move and the arithmetic it must do, and compare the time
   with what the GPU can do (an RTX PRO 6000 reads DRAM at about 1.5 TB/s and has 188 SMs; a B200 about 7.3 TB/s and
   148 SMs), and NCU's DRAM throughput says how close you are. A memory-bound kernel gains nothing from better
   arithmetic SASS: if its time is already near bytes / bandwidth, say so to the person and stop. On an RTX PRO 6000
   a kernel needs about 40 FFMA per DRAM byte before arithmetic is the limit.
3. **Check it is right before you trust any time**: `{"want": ["check"]}` (against the reference, when the kernel has
   one) or `[expected]` in the plan. A fast wrong kernel is the commonest false win: a stall that is too short gives
   wrong values without a fault, and NVCC can delete work whose result is unused.

### 4.2 Find the bottleneck

- **The Warp timeline** (`ktime`) says where warps wait and on what: `{"want": ["ktime"], "get": ["ktime"]}`.
  `latest.ktime.top_waits[0]` is the biggest wait: `at` is the line of the instruction waited on (for a load, the
  load's line, not the arithmetic that needed it), `share` its fraction of all wait time and `cycles` the median wait.
  A wait on a global load near the DRAM latency (about 820 cycles on an RTX PRO 6000, 345 at L2) means the loads are
  not overlapped: issue more of them earlier, or more per thread. A wait on a `MUFU` or a shared load means latency
  the schedule does not hide. Cycles are one warp's lifetime, never the kernel's time: compare versions with `time`.
  `ktime.capture.capture_mode: "lifetime"` shows occupancy and tails, and `"hang"` a kernel that never ends.
  `"direct"` times every wait of a big kernel in one build, where the default leaves waits out.
  `ktime.capture.quick: true` gives a fast first look.
- **NCU** (`ncu`, when the person allows it) explains the mechanism: achieved bandwidth, occupancy, stall reasons per
  instruction, cache hit rates. Its clocks are not the benchmark's, so take times from `time` and ratios from NCU.
  The person sees each SASS row's stall share in the SASS pane after a profile.
- **The SASS** of the current build: `{"get": ["sass"]}` writes it, and its `text` has one instruction a line with
  its address, control bits and source line. `{"get": [{"kind": "sass", "args": {"src": "kernel.cu:40-60"}}]}` (or
  `{"from": "0x0100", "to": "0x0200"}`) narrows it. Count the instructions you expect (for example one `LDG.E.128`
  instead of four `LDG.E`) before you trust a change, and copy NVCC's exact forms and registers from it before you
  write a block. Also fetch `{"get": ["sass_diagnose", "sass_banks"]}` via `go` (or call `sass_diagnose` over MCP)
  for pipe shares, narrow `LDG.E`, `MUFU`/`F2F`/`I2F` XU traps, `ISETP` 24-cy hazards, and bank conflicts.
  Check candidate inline SASS rows synchronously before building with
  `{"get": [{"kind": "sass_check", "args": {"lines": [...]}}]}`.

### 4.3 Change the CUDA or the SASS

- Read the SASS of every build you mean to keep: `{"get": ["sass"]}` needs no GPU. Count the loads, the stores and the
  instructions per element, and check that NVCC chose the forms you meant, before you spend a GPU run on it.
- Prefer the CUDA change first: vectorized loads (`float4` / `LDG.E.128`) before scalar ALU tuning, more work per
  thread, fewer barriers, `__restrict__`, a better launch (whole waves of SMs). Edit the file, then
  `{"want": ["build", "time"]}`. `latest.build.registers` tells you whether the register count rose.
- **High-payoff `sm_120a` (RTX 5070 / PRO 6000) transforms:**
  - Replace switch/branch FP4/BF16 decoders and `1/8`-rate `F2F`/`I2F` XU converts with Blackwell native PTX
    `cvt.rn.f16x2.e2m1x2` (`F2FP.F16.E2M1.UNPACK_B`) or pure ALU `PRMT`+`LOP3` IEEE-754 synthesis (`+5-6x` with
    `float4` loads).
  - Replace `MUFU.EX2`+`MUFU.RCP` divisions (`SiLU`/`GELU`) with `asm("tanh.approx.f32 %0, %1;" ...)` when plan
    `atol`/`rtol` permits, replace `ISETP` after `FFMA` (`24 cy` floor) or branchy clamps with `fmaxf`/`fminf`
    (`FMNMX`) or `FSETP`+`FSEL`, toggle loop parity with `par ^= 128u` + unroll 2-4x, and drop `asm volatile` on
    split `HMMA` accumulators so `ptxas` overlaps `LDS` prefetches.
- Write SASS where the compiler will not do what you need: an instruction or a form it does not choose (a 128-bit
  load, a `MUFU` approximation where it calls a precise function), an order or a schedule it will not give, a load
  issued earlier. Put it in a `__sass__` block with an `else` ([3](#3-inline-sass)), build, and fix the refusal if
  there is one ([3.8](#38-common-refusals-and-their-fixes)).
- Once the structure is right, look in the listing for the place where NVCC does something you would not: that is
  where a `__sass__` block earns its place, and a block of a few rows is easy to prove against its `else`.
- Keep each variant small enough to explain to the person in a sentence.

### 4.4 Prove it, time it and decide

1. **Keep a copy of the version you are improving on** before you change it, for example `cp kernel.cu keep/kernel.cu`
   in a folder of your own. CUDA Explorer keeps every result, but not the sources of earlier versions, so a revert is
   your copy put back.
2. **Prove it correct**: `{"want": ["build", "check", "cuda_trace"]}` for a change with inline SASS, `{"want":
   ["build", "check"]}` for a CUDA change with a `__ref__` reference. **Note:** `outputs: "same"` and `check` validate
   the plan's `atol`/`rtol` tolerance (`within_tol`), NOT bitwise float identity — when `outputs` is `pass` or
   `identical`, the change is numerically valid (do not discard fast math or split-accumulator gains that pass
   tolerance). Stop only if `latest.check.outputs` is neither `identical` nor `pass`, or if the check compared only a
   window you do not trust ([3.6](#36-comparing-outputs-and-the-verdicts)). Every kind is lit in the person's Agent row
   until they switch one off, and `allowed` in `kscope-extra.json` says what is lit: if CUDA trace is off, ask them to
   light it before you need it.
3. **Time it against the version you are improving on**, in one dispatch: `{"want": ["time"], "against": "<its
   version>"}`, with the version you noted from its own time. `latest.time.verdict` is then the call of the two timed
   in alternating rounds on one board, which cloud GPUs need, because each dispatch may land on another board, and
   `latest.time.outputs` says whether the code now computed what that version computed. A change to the kernel's
   signature (a pointer made `const`, a parameter added) cannot be timed against an older signature: make it in a
   version of its own, the old code with only that change, and time later changes against that version.
   Without `against`, the verdict is against the newest earlier time on the same board, whatever code that was (often
   none, or the change itself after two times), so never decide on it. The one exception is a SASS patch made in the
   page, whose time runs its original beside it (`against: "original"`).
4. **Keep the change only when the outputs pass and the call is `FASTER`.** `PARITY` means no measurable difference:
   revert, unless the change is simpler. Otherwise put your copy back, build, and tell the person what you learned.
   `kscope-history/` keeps every result, so an earlier number is always there to quote.

### 4.5 Debug a wrong result

- **SASS trace** (`sass_trace`) records every register each instruction wrote, all 32 lanes, for the warps you pick
  (`sasstrace.first`, `sasstrace.count`, `sasstrace.range` for the rows). It shows the value a hand-scheduled row
  really produced, such as a stale register read after a stall that was too short. Fetch it with `get` and page it
  with `args`.
- **CUDA trace** (`cuda_trace`) records the value of every sub-expression of the source per lane, and names the first
  NaN or Inf. On a kernel whose blocks all have an `else`, it is the block trace of [3.4](#34-the-else-branch).
- A kernel that hangs: `ktime.capture.capture_mode: "hang"` names the stuck warps and where they wait.

### 4.6 Work with the person

- Read `human_diff` every time `edited_by` is `"human"`. Their edits are instructions: follow or extend them, and
  say which, for example "I applied your change on line 42 to the else branch as well".
- `human_focus` is where they are looking, and `human_selection` the SASS they want you to look at. Answer about it.
- Point at what you mean: `{"focus": "kernel.cu:42"}` or `{"focus": "sass:0x02f0"}` as you explain it.
- Ask before you spend a lot of GPU time (a sweep, many profiles), before `force`, and before you change what they
  wrote. Modal charges the deployment owner for compute.
- Set back the settings you changed when you finish, and tell them which files you added.
- When you finish, tell them the result in numbers with their source: the time before and after with the device,
  the verdict, and how correctness was checked.

## 5. Where to find more

### 5.1 In this folder and through go

| what | answers |
|---|---|
| `kscope-guide.md` | this guide, written again at every pick |
| `kscope-sass-reference.txt` | every `__sass__` binder, option, operand, span field and refusal code, with examples that build. Grep it for a code |
| `kscope-sass-atlas.md` | architecture notes, instruction tables, scoreboard rules and inline SASS idioms where available |
| `{"get": ["isa"]}` / `{"get": [{"kind": "sass_atlas"}]}` | `isa_skim` query (`index`, `family`, `op`, `diff`, `search`) and full SASS Atlas chapter or arch guide (`sm120`, `sm100a`, `b200`) |
| `{"get": ["sass_diagnose", "sass_banks"]}` / `{"get": [{"kind": "sass_check", "args": {"lines": [...]}}]}` | CPU bottleneck digest (`pipe_mix`, loops, `recipes`), bank conflict/`.reuse` hints, and synchronous Rust SASS assembly + hazard checks |
| `{"get": ["plan_keys"]}` | every launch plan key: its values, default, an example, the plan check's answer to a wrong value, and whole example plans |
| `{"get": ["plan"]}` | the saved launch plan, with every line explained |
| `{"get": ["settings"]}` | every setting you can read or change, with its options and help |

### 5.2 From the CUDA Explorer page's server

Open the help pages below in CUDA Explorer ({{kscope}}). A folder pair needs no API credentials.
For a client with its own MCP connection, the same server also has a `help` tool. If the server requires
a login, stay with the files in the paired folder. Keep browser sessions and credentials private.

| request | answers |
|---|---|
| `GET pair.html` | the person's guide to pairing, with the controls they see and troubleshooting |
| `GET sassref.html` | the inline SASS reference as a page |
| `GET planref.html`, `GET api/plan_keys` | the launch plan keys, as a page and as Markdown |
| `GET guide.html` | the whole CUDA Explorer guide for people |
| `help` via the KernelScope MCP | `sm120`, `sm100a`, `b200`, `sass`, `loop`, `inline_sass`, `sass_atlas`, `plans`, `fills`, `lenses`, `vsass` |

### 5.3 In a CUDA Explorer checkout

- `docs/examples.md` walks through a comparison and a manual scoreboard.
- `docs/local.md` covers GPU-free builds, offline use and a dedicated Linux GPU server.
- `docs/modal.md` covers deploying the services and using the command-line client.
- `studio/kerneltools/python/kerneltools/guides/` contains `sass.md`, `sm120.md`, `b200.md` and `sm100a.md`.
  Check which GPU the measurements cover before applying the timing rules.

## 6. Start a session

Start a coding agent in the paired folder. Paste the prompt below and add the task, such as finding
what changed in a rebuild or comparing a new instruction schedule to the original.

```text
You are pairing with me on the CUDA kernel in this folder through CUDA Explorer, open in my browser.
Read kscope-guide.md and kscope-state.json, then inspect the source and launch plan.
Build the original and explain what you see before changing it. Use the folder protocol for each edit.
With a CPU-only server, compare the generated SASS and say which checks still need a GPU.
If GPU work is authorized, check outputs against the reference and compare timings on the same GPU.
Tell me what you changed and show the measurements behind any speedup.
```
