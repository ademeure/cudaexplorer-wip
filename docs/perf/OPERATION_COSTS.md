# What each KernelScope operation costs

This note says what the common operations on a simple kernel cost a person in wall time and the serve in CPU and
memory, where that time goes, and which parts of the design follow from it. A new kernel is the most expensive thing
a person does often, at about 2 to 7 s of wall and 3 to 9 s of the serve's CPU. A build after an edit takes about 2 s,
half a second of which is the editor's own idle delay, and most other page actions answer in well under half a
second.

The figures come from two harnesses in `studio/kernelscope/scripts/` ([README](../../studio/kernelscope/scripts/README.md)):
`op_costs.py` times operations over a scratch serve's API, and `page_costs.py`, which `op_costs.py` loads for a round
with `"page": true`, drives the serve's real page in a headless Chromium. Neither touches a live serve. Unless a
section says otherwise, they ran on a shared 24-thread x86-64 Linux box whose one-minute load was between 5 and 36
during the samples, against a `--cpu-only` serve for `sm_120a`. Because the box was shared, a wall figure is the
figure for that box at that minute, and CPU figures compare better between runs. Most rows are the median of three
fresh serves, and some are single samples, which the text says.

## How each number is taken

`op_costs.py`'s docstring is the full account. In short:

- **Wall** is what the person waits. For an API row it is the request as the client sees it. For a page row it
  runs from the trigger (the click, the keypress or the edit) until two animation frames after the action's own
  checks of its painted result pass, read by the page's `performance.now()`.
- **Server CPU** is the user plus system time of the cgroup the harness runs in (`cpu.stat` `usage_usec`), less
  the harness's own and the browser's. The cgroup holds the serve, its op workers, the zygote and every tool
  child they start. There are two figures, to the reply and to idle (under 100 ms of CPU per second for 5 s). The
  second adds the work a reply leaves behind, such as phase B's upgrade of a build. A figure of a few tens of
  milliseconds is within the harness's error, because the browser's CPU is read in 10 ms clock ticks and any
  background work of the serve during the action counts in full.
- **Memory** is the cgroup's `memory.peak` since the operation began (reset through an open descriptor, Linux
  6.12 and later), and its `memory.current` before and after. Once idle, each serve process also gets its `Pss`
  and its private memory (`smaps_rollup`'s Private_Clean plus Private_Dirty). A forked worker's RSS counts the
  pages it shares with the zygote, so private memory is the figure for what a worker holds alone, and the serve
  tree's Pss adds up to what the tree holds.
- **Stages** are the reply's own `timings.rollup`. They overlap, so they do not add up to the wall.
- **Load.** Every record carries the box's load average and CPU and IO pressure.

**Not warm** is the first such operation after a release: a fresh serve, a newly forked worker, empty
in-memory memos, and disk caches whose entries keyed on the code's identity all miss. The scheduler bundle's
fast-load cache is baked before the serve starts, as a release bakes it (`sass-isa/tools/stall/bake_fastload.py`).
**Warm** is the same operation again in a serve that has already done it, with new bytes wherever a person would
bring new bytes (an edit puts a fresh constant into the code), so a memo hit is counted only where a person would
get one.

## A new kernel

A new kernel, made with `kernel_new` from one of its templates (`serve/kernel_templates.py`) or from a starting
kernel's source posted under a new name, costs this:

| New kernel | Wall ms | Server CPU ms | Worker private MiB |
|---|---|---|---|
| `saxpy_fma` starting kernel, the serve's first create, 35 s after the serve answered (3 serves) | 5,425 (4,537 to 6,237) | 8,668 (7,233 to 9,533) | 188 |
| The same source, the serve's second and third creates (3 serves) | 5,178 to 6,476 | 6,543 to 7,237 | 177 to 189 |
| `warp_sum` template, warm (3 serves) | 2,173 (1,941 to 2,258) | 2,900 (2,758 to 3,496) | 106 to 107 |
| `saxpy` template, warm (3 serves) | 1,787 (1,669 to 1,988) | 2,716 (2,386 to 2,794) | 101 to 110 |
| `sass_playground` template, which has `__sass__` blocks (3 serves) | 4,840 (4,800 to 5,444) | 6,271 (6,266 to 7,664) | 200 to 216 |
| "+ New" in the page, from `warp_sum` (3 serves) | 3,066 (2,673 to 4,666) | 4,178 (3,735 to 5,843) | |

Its time goes to four large stages, each of which runs in the new kernel's worker. `nvdisasm:run` is time
inside the other three, so they are not added up. On the `saxpy_fma` create they took about 2.4 s for verify,
2.4 s for nvdisasm:run, 1.8 s for inline_sass and 1.5 s for disasm (medians over three serves).

- **verify** proves that the split's SASS is byte for byte the original's. It compiles the split cubin, compiles
  or adopts the original (`proof_link.py:compile_linked_pair`), disassembles both and compares text, encodings
  and sections (`verify.py`).
- **nvdisasm:run** is the wall of every nvdisasm the op starts: phase A's listings, verify's wave, phase B's
  listings, liveness, and inline SASS's decode and oracle gate (`core/rsi_core/nvdisasm/admission.py`).
- **inline_sass** rewrites the `__sass__` blocks into markers before the build, and after it matches the markers,
  binds, assembles, schedules and applies the patch with cuda-edit, then waits for the nvdisasm oracle gate
  (`serve/recompile_prepare.py`, `serve/inline_sass_ops.py`). To hide part of it, `serve/inline_sass_warm.py:warm_beside`
  loads the new kernel's inline SASS engine and editor on a thread while the build compiles.
- **disasm** lists each cubin for the view, the proof and the liveness tables (`pipeline.py`, `verify.py`).

### Why a copy of a starting kernel reuses nothing

A copy of a starting kernel that the same box has built a hundred times still pays all four stages in full. Every
memo a build reads is the new kernel's own and is keyed on the cubin's bytes or the kernel's name. The nvdisasm
listing store, the build memo, the inline SASS bundle cache and the gate's verdicts live in the kernel's work
folder, and the inline SASS match cache lives in its worker's memory (`inline_sass/driver.py:_MATCH_CACHE`). The
published cubin embeds the path of the build's proof link, whose name is derived from the kernel's own work folder
(`proof_link.py:mint_proof_link`), so two copies of one source never produce the same bytes. Starting-kernel
installs read no shared cache on purpose (`starting_kernels.py`).

Two changes together would let a copy reuse earlier work, and neither is built. The first is a published cubin
that embeds no per-kernel path. The second is a box-wide store keyed on those bytes and on the build's inputs
without the kernel's name. With both, every nvdisasm listing of a copy would be a store hit, and phase A's compile
could come from a box-wide build memo. Binding and patching the `__sass__` blocks would still run unless finished
patches were stored too. Verify's compiles and comparison would still run unless a verdict were reused from
another kernel's build of the same inputs, and that would bend the rule that every split is verified by its own
build. A kernel a person wrote gains nothing from either change, because its bytes are new.

### The nvdisasm fork server

`rsi_core.nvdisasm` sends nvdisasm's word calls (raw instruction words for one arch) through the fork server in
`core/native/nvdisasm_forkserver/` ([README](../../core/native/nvdisasm_forkserver/README.md)) whenever it is built
and no older than its source, and `NVDISASM_WARM=0` turns it off. A whole cubin's listing still starts an nvdisasm of
its own. On the `saxpy_fma` creates the fork server saved about 1.6 s of the serve's CPU on the first create and 2.3
to 2.9 s on the next two, and nvdisasm:run fell from about 4.2 to 4.5 s to 1.8 to 2.7 s. These are differences
between the medians of two runs under unequal load, so part of the gap may be load.

A serve keeps the fork server's processes after its last call. Its wrapper sets `NVFS_PREFORK=8` and
`NVFS_IDLE_EXIT_S=600` (`core/rsi_core/nvdisasm/daemon.py`), so each daemon and the workers it forks ahead stay
until 600 s pass without a request. That is why about 18 nvdisasm processes remain in a serve's cgroup for a while
after the serve exits.

## The zygote's engines and the worker budget

A new kernel's worker is forked from the serve's zygote, and it shares every inline SASS engine the zygote
has warmed. The zygote warms the serve's own arch, plus, for the owner's serve, each arch that
`KSCOPE_ZYGOTE_EXTRA_ARCHS` names (`serve/zygote.py:extra_archs`). A person's zygote warms its own arch alone. A
worker whose kernel targets an arch the zygote did not warm loads its own engine.

That difference was measured with one code on one box, creating `saxpy_fma` for `sm_120a` on three serve shapes.
With `sm_120a` warmed in the zygote, the worker held about 190 to 200 MiB private and the create took about 4.2 to
4.7 s of wall and 6.1 to 6.7 s of CPU. With `sm_120a` not warmed (the zygote warmed `sm_103a` and `sm_100a`), the
worker held about 1,700 MiB private and the create took 3.0 to 3.9 s more wall and 4.4 to 4.6 s more CPU. Each
engine the zygote warms costs about 6 s more before the zygote is warm, and about 1.5 GiB more in the zygote (about
1,980, 3,330 and 4,905 MiB of RSS with one, two and three engines).

The zygote counts against the workers' byte budget (`serve/worker_memory.py`). Under a cgroup limit that
budget is (limit - 8 GiB) / 8, at least 1 GiB, and on a person's capped serve it is the person's cap / 3, unless
`KSCOPE_WORKER_MEM_BUDGET_GB` sets it. So a serve with several engines warmed in a small cgroup can be over its
budget with no worker alive, and each reap then retires every idle worker except three kinds:

- a worker that still owes background work (`_owes_background_work`);
- a worker that parks a phased build (`_parks_build`);
- the one inline SASS worker a person used last, which the reap keeps past the budget for up to 600 s after that
  use while the cgroup has room (`serve/worker_memory.py:_HOLD_S`), because a cold worker cost an inline SASS patch about
  1.7 s of scheduler load.

Otherwise an idle worker is retired after 900 s on the owner's serve and 300 s on a person's, and after 10 s while
the people front says memory is pressed. The zygote itself goes after 7,200 s idle (`KSCOPE_ZYGOTE_IDLE_S`). For
the harness runs, `KSCOPE_WORKER_MEM_BUDGET_GB=6` kept a scratch serve in a 12 to 16 GiB cgroup from falling to the
1 GiB floor, under the zygote's own size, which would have retired every idle worker at each reap.

## Serve start

A scratch serve answered `/api/status` 2 to 11 s after it started, and on the busiest runs up to 58 s, so a start
varies widely on a shared box. Most of its start-up work is two warm-ups that run after it answers. The zygote's
warm-up took 7 to 13 s with one engine. The pipe catalogs' warm-up (`serve/pipe_ops.py:prewarm_pipes`, started by
`serve/startup.py`) took 5.8 to 12 s, because it warms every catalog arch and every timing-law model whatever the
serve's own arch. It is also the one large load behind the serve process's own memory, which grew from about
430 MiB of RSS just after it answered to about 1,850 MiB before any operation. A person's serve on a people front
does not run that start-up, so the pipe catalogs' warm-up happens once per box in the front, and a person's serve
loads a catalog on its first ask.

## Page actions

Medians of three fresh serves, with the range. Each serve had three kernels, from the `sass_playground`, `warp_sum`
and `saxpy` templates.

| Action | Wall ms | Server CPU ms | Largest requests, medians (ms) |
|---|---|---|---|
| A CUDA edit and its build | 1,925 to 3,842 (range only) | 2,444 to 3,301 | recompile 1,015 to 1,821, recompile_upgrade 265 to 1,396 |
| The first page load, cold | 1,872 (1,753 to 3,407) | 1,348 | launch_spec 674, sass_textedit 229 |
| A plan edit | 1,162 to 1,444 | about 40 | the 1 s save debounce, then plan 117 to 400 |
| Redo | 1,052 (613 to 3,229) | 255 | checkout 391, sass_textedit 259 |
| The page reloaded, warm | 997 (879 to 1,181) | 105 | sass_textedit 150 |
| Undo | 717 (641 to 2,623) | 258 | checkout 467, sass_textedit 133 |
| Kernel search by contents, cold | 643 (456 to 832) | 81 | the 300 ms debounce, then kernel_text_search 295 |
| Build pressed with nothing changed | 332 to 395 | 129 to 208 | recompile 185 to 193 |
| Open another kernel, cold | 358 (298 to 417) | 853 | launch_spec 602, which answers after the paint |
| Kernel search by contents, warm | 350 (342 to 354) | 13 | the 300 ms debounce, then kernel_text_search 4 |
| Open another kernel, warm | 266 to 334 | 148 to 169 | sass_textedit about 200 |
| Delete a kernel: confirm | 236 (216 to 1,375) | 176 | kernel_delete 165 |
| `kernel_delete` over the API (9 deletes) | 215 (173 to 429) | 156 | |
| The picker opened | 29 to 33 | under the error | |
| Kernel search by name | 29 (27 to 32) | 17 | |
| `GET api/status`, `GET api/subjects` | 14, 7 | 37, 11 | |

Several of these walls are set by the page's own timers rather than by the serve:

- **An edit's build waits 0.2 s before it starts.** The automatic build fires once the editor has been idle for
  `edit.idleSeconds` (`webui/settings_schema.js`), which defaults to 0.2 s, its minimum (0.5 s until December
  2026, when every measured build sent its first request 512 to 530 ms after the edit; see
  [EDIT_LOOP.md](EDIT_LOOP.md) section 12). Pressing Build with nothing changed
  sends its request at once, so it costs about 0.3 s in all.
- **A plan edit waits 1 s.** The plan editor saves 1 s after the last change (`webui/launchpane.js:scheduleSave`),
  and the serve's CPU for the save is under the harness's error.
- **A contents search waits 300 ms** for a pause in typing (`webui/textsearch.js`, `PAUSE_MS`). The first search
  also starts the serve's searcher process (`textsearch.py`, one per serve), which runs at idle CPU and IO
  priority and backs off when it waits for a CPU or the disk, so a cold search's request took 295 to 812 ms on a
  busy box. A repeat within 120 s (`IDLE_EXIT_S`), while the searcher lives, answered in 4 ms.

Several requests answer after the action's paint and so add nothing to its wall, such as `launch_spec` on opening
another kernel and `sass_textedit` after an edit's build.

## Memory

With three kernels made and the page's edits and history done, a scratch serve tree held about 5.4 GiB of Pss and
3.4 GiB private. A new kernel's worker, forked from the zygote, held 100 to 230 MiB private once idle and 590 to
1,140 MiB of Pss. When the workers exit, the pages they shared with the zygote count as the zygote's alone, so the
tree's private figure rises even as its Pss falls. A headless browser with the page open held about 830 MiB of RSS
across its processes, which is in none of these figures.

### Each person on a people front

On a people front, the warmed engine is paid once per box. The front makes one public warm parent with the
front's arch alone, a fresh interpreter rather than a fork of the owner's serve, and forks each person's serve from
it, so the engine and memos are shared copy-on-write by every person's serve and worker. A person's worker is
forked from that parent too. A person's start waits up to 60 s for a public template that is still warming before it
falls back to a cold one (`serve/people.py`, `WARM_WAIT_S`), and a serve started from the cold template loads its
own engine in each worker.

Each person's cgroup gets `memory.max` of a quarter of the memory the serve may use, at most 8 GiB on a public
front, with no swap, and all people together get three quarters (`serve/person_cgroups.py`), unless
`KSCOPE_PERSON_MEM_MAX` or `KSCOPE_PEOPLE_MEM_MAX` says otherwise.

Measured on a CPU-only people front with two persons and an 8 GiB cap each, read once idle after each person's
starting install, one new kernel and one build: each person held about 1.9 GiB of Pss (1,771 and 2,078 MiB) and
about 1.0 GiB alone (918 and 1,217 MiB private). Most of a person's private memory was in their `sass` processes, of
about 254 MiB each, and the gap between the two persons was one pair of those that had exited for the person who had
been idle longer. Their cgroups peaked at 3,567 and 3,900 MiB. The front's own six processes, the warm parent and
the owner's zygote among them, held 3,827 MiB of Pss. These are single samples, without a GPU run.

## A quick ktime's shard build

A quick ktime builds its instrumented shards in a `kerneltools.sass_workflow` batch. The reply's counters
`resident_batches` and `process_batches` (`ktime/driver/workflow.py`) say whether the batch ran on helpers forked
for the op or in a fresh process. Split into its steps on the smoke's one-line kernel for `sm_120a`, in two fresh
processes each running two quick ktimes:

| Batch step (ms) | A process's first ktime | Its second ktime, on new bytes |
|---|---|---|
| dump | 1,172 to 2,042 | 44 to 75 |
| edit | 2,575 to 4,879 | 36 to 44 |
| apply-project | 43,419 to 68,505 when it built the scheduler's fast-load tables, 4,126 to 8,302 when it found them | 676 to 843 |
| The whole batch | 9,374 to 74,811 | 789 to 1,002 |

The cold apply-project is why the scheduler bundle's fast-load cache is baked before a serve starts rather than
filled by the first schedules. The warm batch, about 0.8 to 1.0 s, is what a person's warm helper pays. A warm
apply-project's own phases (`--timings`) were about 140 ms for the scheduler's fill, 270 ms for the exact audit of
the fill, 130 to 170 ms waiting for the oracle gate's thread (`oracle-gate-join`), 20 ms for the workflow lock and
under 150 ms for everything else. The gate's thread spent nearly all its time waiting on an nvdisasm call for the
same bytes that another thread had already started (`nvdisasm:same_input_wait`). That other call is
`sassedit/gate_prewarm.py`, which predicts the applied bytes when the fill ends and starts the gate's nvdisasm call
on them beside the audit, so the remaining wait has no cut left in it.
