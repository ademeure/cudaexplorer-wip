# The Execution pane

One pane holds the verbs, the launch plan and every result of the iterate loop. Its title is **Execution**, and
its pane id is `output`, which saved layouts, settings and every `Panes` caller use. It sits in the bottom zone and
is visible by default.

Code: `webui/outputpane.js` owns the tabs, the verdict line and the results, with its parts in the other
`outputpane_*.js` files. `webui/launchpane.js` draws the verbs on Overview and the plan editor on Plan, and
`webui/execpane.css` styles both. On the server, runs go through `serve/run/`, the run file is written by
`serve/run_h5.py`, and `h5x.py` reads it.

During a rebuild, the Overview and its verdict keep the previous results until the build, the patched panes and
the new run's H5 facts are all complete. Intermediate stored-index reads and early run replies update the result
model without drawing a partial result. Switching the kernel, function or history view releases that hold for the
selection. A compile failure uses the launch note's reserved space, so it leaves the options and the retained
results in place.

## Tabs

The pane header holds the tabs and a direct **H5** shortcut. The verdict has a line of its own right under the
header (`#opHeadline`), so a long result or error never crowds the tabs, and the line never changes height when one
lands. Each result tab starts with its own action at its top left: a `.op-sect-verb` button whose label says what it
captures (*Capture warp timeline*, *Capture CUDA trace*, *Capture SASS trace*). The three capture tabs share one
button, `#opLaunchNow`, which `selectTab` moves to the start of the tab's first row. Timing and NCU profile start
with their own rows, the sweep's bar starts with Run sweep, the Plan tab's line with its save-and-run, and the
Compiler tab's cards with their own actions.

Display labels are separate from the stable API keys that `OutputPane.selectTab()` takes (the server's
`_UI_CAPS["tabs"]`, with a fallback in `uicaps.js`).

| Tab | API key | Content | Opens automatically |
|---|---|---|---|
| Overview | `overview` | The verbs and their options, then the result summary and buffer previews | on load, and after a run by default |
| Plan | `launch` | The launch plan: whose plan, what it resolves to, the editor | no |
| Compiler | `compiler` | Compiler settings (fast math, max registers, extra flags, resolved flags) and CompileIQ | no |
| Sweep | `sweep` | The plan's sweep points, run in one request and compared with another build ([PLAN_SWEEPS.md](PLAN_SWEEPS.md)) | no |
| Timing | `timing` | Benchmark measurements and comparison with earlier runs | no |
| Warp timeline | `ktime` | Measured per-warp waits and the capture settings | after a timeline capture |
| CUDA trace | `waveform` | Captured values, the waveform and the warp selection | after a CUDA trace |
| SASS trace | `sasstrace` | Every destination write of every SASS row of a warp range, per lane ([SASS_TRACE.md](SASS_TRACE.md)) | after a SASS trace |
| NCU profile | `profile` | Nsight Compute metrics and the profile comparison | after a profile |
| Console | `stdout` | Kernel stdout. It is muted when empty, and its body says what lands there | no |
| Logs | `details` | Errors, build timing, provenance and raw responses. It is muted when empty | after an error |

While only a stored run is on screen (a recording or an earlier session's run), an empty Console or Logs says that
a stored run keeps no printf output or logs, and to run again to see them.

`selectTab("values")` remains an alias for Overview, `selectTab("plan")` one for Plan, and `selectTab("h5")` opens
the H5 pane. Overview and Plan never spill into the narrow-pane `⋯` menu (`chrome.js`).

**Tab after run** (Settings, `output.afterRun`) picks the tab shown after a run. Its choices are Target results (the
default), Overview, H5 Explorer, Timing, CUDA trace, NCU profile, Console, Logs and Stay here. Target results opens
Overview for Run, Timing for a timed run, and the matching section for each capture. Choices that need data fall
back to Overview when the data is not there. A result tab's own button (**Perf** or **Power** on Timing, **Run NCU
profile**, the capture buttons) keeps its tab, so the result lands where it was asked for. A run's `.h5` never
downloads by itself: "after run → H5 Explorer" opens it in the H5 pane instead.

## The verdict line

The verdict line is one line under the tabs. Examples:

- run: `ran · 2 buffers · median 3.86 µs · NVIDIA L4 · 1481 ms`
- compare: `PASS vs original · 1 buffer · median 9.00 µs (−10.0 %)`
- compare fail: `FAIL: y max|Δ| 96`
- run with a plan expected: `PASS vs expected` / `FAIL vs expected · y 0.5`
- CUDA trace: `CUDA trace ✓ · 1 kernel · 512 records · 640 ms`
- SASS trace: `SASS trace ✓` (a stopped one adds `CRASH` or `HANG`); the counts are in the tab's summary line and
  the Overview card, so the verdict line gives them only in its hover
- a press that ended before it sent anything: `no ktime needs a GPU — the server has no execution boundary
  configured`

Chips in the line jump to the tab they name.

Before any press the line is the **resting headline**. It is blank on a serve with no kernel (the Overview then says
"Open or create a kernel to run it."), `showing recorded results — run to measure here` while a recorded timing,
trace, Warp timeline or profile is on screen, `no GPU here — showing recorded results` when nothing can run, and
otherwise `no result yet`, which waits for the subject's stored runs to answer.

**The run's outcome** (`reply.outcome`, `serve/run_outcome.py`) is the verdict line's word: `pass` or `fail`,
`identical` or `differ`, `unknown` (a pass that judged nothing), `unverified` (a compare whose only failure is the
part of a buffer past its compared window, with no element beyond the tolerance in the window), `incomplete`, `none`
(every capture off) or `ran`. The page renders the field, and only `pass` and `identical` are good.

### The busy line

While an operation runs, the line is a spinner, and a spinner is always followed by a sentence: a result, an error,
or, for a press that sent nothing, "no <verb>" and the reason. A launch-pane press goes through one exit
(`launchrun.js`): every refusal after the press went busy passes its reason on, and a `finally` catches every path
that did not, exceptions included. It gives the busy token back and replaces the press's spinner. That covers a
blocked press, a source edit while a build runs, a kernel switch while the plan saves and a pane another operation
took. An engine that painted no verdict (it threw, or dropped its result because the kernel changed while it ran)
leaves the line saying why, for example "no ktime the kernel changed while it ran; its result is not shown".

The busy line also says how long the press has been out and what the server is doing:
`⟳ running p1 + timing it on the GPU… · 12 s [dispatching: …] cancel`. The clock belongs to the press, so a new press
restarts it. Once a second has gone, the page asks `GET /api/lanes` and `GET /api/gpu_queue` every second and shows
the server's own words from the pending row of the press's operation (its `stage`: "queued behind trace on X",
"dispatching: …", "reading back: …", "recording the result"). The KernelBox GPU queue adds "waiting for a GPU slot"
only when the queue entry can be nobody else's. While KernelBox reports a slow `gpu_wait` (10 s or more, which means
Modal has none of that GPU free), the line ends in one chip after `cancel`: an hourglass, the GPU and the seconds.
Its "run on…" pick (`LaunchPanel.runOn`) cancels the press, makes another GPU type the default and presses the verb
again. The page's busy chip in the pane bar (`busy.js`) carries the same operation, clock, stop and GPU-wait chip.
No answer, or no row, means no stage chip, because nothing is inferred. While a timed run is out, Timing says
"Measuring kernel time…" over the last run's numbers.

## The Overview tab

**The top strip** (`#exTop`, mounted by `launchpane.js`) stays put while the results scroll under it (`#ovBody`, painted
by `outputpane.js`), so a result never repaints the controls under the pointer.

1. **The verb bar**: run, perf, power, Warp timeline, CUDA trace, SASS trace, NCU profile and build (build only,
   nothing runs), as one segmented control, then the everything button. The verb that Ctrl/⌘-Enter presses is
   emphasised. The groups have one planned arrangement per pane width and never wrap inside a group
   (`execpane.css`). The row accepts one operation at a time: a press keeps every run-row button disabled until its
   build and capture finish, and the cancel link stays available while a request or a queued capture can still be
   stopped. Inline-SASS Run and Time carry the launch on the patch request when the serve supports it.

   With no GPU, a line under the verbs (`#exGpu`, `launchpaint.js`) says why they are grey, which verbs need one and
   that build works. The server's `configured_why` and hint are folded under "how to connect a GPU". The words fit
   the reader (`execution.audience`, `audience.py`): a checkout gets the env variables, the command and
   [GPU_BACKENDS.md](GPU_BACKENDS.md), and a studio installed with the install cell gets plain words. A source whose
   last build failed to compile takes the line first, with nvcc's first error and "show line N", and the GPU verbs
   refuse with "needs a source that compiles". A result tab's own grey action adds a short "no GPU on this server —
   see Overview".
2. **The run controls**: the plan line and the compare target select (`#lxCompareSel`, [COMPARISONS.md](COMPARISONS.md)),
   kept per kernel in `ks:compare@2`. Tutorials and marked starting kernels start on the source's reference when
   there is one, and the default otherwise is `off`. The options are `off`, the pinned reference (`ref`), the
   source's reference (`stated`), `original` beside a SASS patch, and `state B · <id>`. `#lxExpected` (**expected**,
   `ks:expected@1`) shows when the plan declares `[expected]`. There is no silent fallback: while the chosen target
   cannot be used, `#lxCmpWarn` says "Cannot compare (…): why" with **Run alone** and **Turn off**, and a Run or Perf
   refuses with those words. **Run alone** repeats that press without a compare. Both Run and Perf follow
   `#lxCompareSel`, and **Power** runs a solo phased capture. The CUDA trace tab carries **vs else** (`#edTraceRef`)
   to skip the `else` side (`reference: false`). Each select's tooltip is its setting's own help
   (`KSettings.spec(id).help`). The NCU profile mode and its `.ncu-rep` box belong to the NCU profile tab.
3. **The status row** starts with the plan line, `plan ›` and what the next launch resolves to (grid, block,
   buffers). Its hover names the active compare target and whether `[expected]` checks apply. Every choice runs
   through `/api/sassrun`, so each Run writes its `.h5` ("The run .h5" below). Verdict headings
   (`outputpane_render.js:outcomeHead`) name the exact side and short version id (`source ref v_...`,
   `ref fn (v_...)`, `v_...` or `original`) and append `(expected skipped)` when `expected: false`. The launch note
   shares this row's cell with the plan line: while it says something, or a compile error stands, it takes the cell
   and the plan line steps aside, with the full text in its hover.
4. **The verb note**: a refusal or "building first" answer to the last press.

A plan that is still the generated default names what it passes on its line, such as `default plan (not saved yet):
x f32[4096], y f32[4096], n = 4096`. The serve sends `generated_args` beside the generated text for this, so the read
evaluates nothing. An imported DSL kernel ([IMPORT_BINARY.md](IMPORT_BINARY.md)) hides the build verb, and every other
verb refuses in words until it has a plan.

**The results** are cards, in order:

- the result (PASS, FAIL, ran or identical), then one line per output buffer: `identical`,
  `within tol · n differ · max |Δ| … (rel …)`, `beyond tol · n beyond tol`, or `✓/✗ expected`. Inputs are not
  listed. On a single run each output's line also carries its first 8 values (`= 7.0, 8.0, 9.0, …`);
- Timing: the median, the change against the other side or the previous run, the CV in the Timing tab's steadiness
  colour, and the timed-run count;
- Console (the first 3 lines, only when something was printed);
- Logs: GPU, ms, run id, and `plan evaluated first` when the run evaluated a missing or stale launch plan first;
- NCU profile (duration, SM, DRAM, occupancy) when a profile exists;
- a Warp timeline, CUDA trace or SASS trace card when that capture is present, loading or stale.

A card that opens a tab leads with that tab's name, so a card and its tab never name a result two ways. Empty
analyses add no placeholder cards. A failed run is one red card, titled Logs and then the failure's red badge.

### Buffer values

- One card per buffer that differs or is a plain read-back, **outputs first, then inputs**. A compare puts the two
  sides next to each other in the columns `idx | ref | out | Δ abs | Δ rel`. The idx cell carries the row-major
  coordinates when the buffer has a declared shape (`12 (0,12)`).
- Identical buffers of a compare are one small chip each in an `identical:` row, not a card.
- The first **10** values show, which is the server's glimpse (`abi.HEAD_ELEMS`, `KSCOPE_HEAD_ELEMS`). There is no
  "all values" expander, because the run's `.h5` has every value it saved.
- Per differing buffer: `n/N differ · m beyond tol · max |Δ| · max rel`, the effective tolerance (`tol atol … rtol …`
  with a `plan` link; the tolerance is the plan's `atol`/`rtol` or its per-buffer `tol`), and a `first diffs` table
  of the first 3 differences, from the server's `first_diffs` when the reply carries them.
- `expected_verdict` renders when the reply carries it. Absent means no claim.

A compare judges every element of each judged output on the GPU server where it can ([INPUT_CHECKS.md](INPUT_CHECKS.md)
"The verdict"). Where it cannot (a packed member, an older KernelBox) and no whole-buffer digest vouches for the
rest, a buffer compared only on its readback window reads unverified, never pass, and a difference inside the window
still fails. A plan expected check compares whole buffers too.

### The save line

The save line (`#ovSave`, `outputpane_insass.js`) is the Overview's foot. It says what the next run's `.h5` will
hold, and its chip opens three picks: **Outputs**, **Inputs** and **Whole buffers**. Outputs and Inputs choose
the readback elements separately: `plan` (the plan's readback, else the first 65,536 values of each buffer,
`abi.READBACK_ELEMS`), `off`, `10`, `4096`, `65536`, `25%` or `100%`. Each choice applies per buffer after the
plan's overrides; percentages round up and fixed counts stop at the buffer size. Inout buffers use the output
choice. The request carries `readback_elements: {inputs, outputs}`. The defaults are Inputs `first 10`, Outputs
`first 65,536` and Whole buffers `Off` (`launch.readback.*` in the settings schema). A pick is kept in the browser,
and while any pick differs from its default, `↺ back to the defaults` at the line's end puts all three back.

Everything the line says comes from the serve's answer to `POST /api/readback_preview`
(`serve/readback_preview.py`, `serve/run/readback.py`), which runs the run's own readback steps on a dry copy of the
request, so the page keeps no copy of the serve's rules and cannot promise what the run won't do. The answer names
each buffer's count, what comes back with the run and what the `.h5` keeps, the file's size, the run's result leg
against the result-leg budget (64 MiB, or 8 MiB behind Modal's web front; both sides of a compare and every GPU's
copies count), what the run cuts to fit, and the same for every choice of the three picks. `h5store.js` only words
that answer. The page asks again, 60 ms after the last change, only when the request body, the build it names or the
plan's content differs from its last ask, and it retries once 2 s later when a reply never comes. A page that makes no
runs (a cpu-only server, or no serve behind it) asks nothing and shows no line. While the plan or an inline-SASS
build's reference pin is still being read, the chip keeps its place unseen.

The chip leads with the size, for example `Next run saves 768 KiB: first 65,536 of each buffer`, or
`Next run saves 268 KiB: outputs first 1,000–2,000, inputs first 65,536` when the sides differ. A buffer that comes
back as a 10-value glimpse while the GPU server stages it whole gets the rest in its file right after the run, when
this server's fetch thread copies it in (`serve/h5_fetch.py`, which copies only each kernel's two newest runs), and
the line says so. With Your Modal GPU on, an open fetches a staged rest from the serve's KernelBox only, so the line
promises only what comes back. A run is never refused for its readback size: past the limit the serve cuts what it
brings back ([HEAD_READBACK.md](HEAD_READBACK.md)), and a cut run shows a `readback cut` badge whose hover is the
reply's `readback_cut` sentence. A compare whose outputs are set to nothing cannot start, and the line says so. The
readback limits and refusals are owned by [RUN_CAPS.md](RUN_CAPS.md) and [HEAD_READBACK.md](HEAD_READBACK.md).

### What the run's H5 holds

The toolbar names the run's file (`H5 rn_… of <kernel>`), then its size in KiB, left of **Load into H5 Explorer**
(fetches the whole file into the page and opens it in the H5 pane) and **⇩ Download .h5** (saves it as
`<target>__<kernel>__<run id>.h5`). Both fetch the run's full buffers from the GPU server first, so the size counts
them, and it is marked `≈` while any part is estimated. Then comes `numscope`. When the file's read answers 404, the
serve no longer has the file: the size reads "file deleted", both buttons are disabled, and their hover says that
Keep previous H5 sets how many earlier runs' files are kept (`h5store.js` `GONE`).

Under the toolbar, one line a buffer says what the run's H5 holds: `full (local)`, `stored (summary only) N of M`,
`full (remote)` (a head run's buffer whose full copy still waits on the GPU server) or `not stored`. The file is the
truth: the marks come from `h5_meta`'s `count` and `read_back` where the file can be read. The size comes from the
file's own read (`h5_meta {fetch: false}`). Last, the retention line (`h5store.js retentionText`) states the rule
that applies, such as "Each new run deletes its kernel's older .h5 files, except the previous run's".

## The Timing tab

`webui/timingpane.js` reads, top to bottom:

- the section bar: **Perf** and **Power**, **Time against…** and the L2 preparation for the next run. Time against…
  (`benchpair.js`, [SAME_BOARD_COMPARE.md](SAME_BOARD_COMPARE.md)) times the kernel on screen against another kernel
  of the file, or against itself at a saved state, in one GPU dispatch (`bench_pair`);
- **Kernel time**: the median, big; the change from the previous run of the same kernel, mode and L2 policy on the
  same GPU; how steady the runs were (the CV: steady to 2 %, some noise to 5 %, noisy past it); a box plot of every
  timed run and every number in a grid. A compare puts both sides on one axis and says who won by how much;
- **Bench ledger**: a fold with this kernel's newest server timings and a small graph of the runs with matching GPU
  and cache conditions. It lists the newest `timing.ledgerCount` rows (20 by default, up to 200) of the 400 newest
  entries the page reads. Each single timed run has a **show** action that puts that row on the Kernel time card
  from the ledger already read: no operation runs and no ledger row is written, so the next run is compared with the
  same runs as before;
- **Speed of light** (below);
- the **Power & clocks** card, which leads the tab after a Power press and is the last row after a Perf press.

The tab names the GPU once on its face. Browser-side history is in memory and in localStorage (`op:hist`).

### When a change is real

A change is real only beyond the noise, and the server says which in `reply.timing` (`serve/timing_verdict.py`). The
agent reads the same field.

- **The two sides of one compare** (one dispatch, one GPU) are judged by KernelBox's paired verdict
  (`kerneltools.ab_verdict.paired_verdict`) over 4 ABBA rounds timed in that one dispatch (A B, B A, A B, B A, where A
  is side 0). Round 0 is the two full sides, and timing-only copies (no readback, nothing judged) time rounds 1 to 3.
  The mean of the per-round differences is judged against the larger of its t95 interval and the per-iteration ci95,
  never under the board's timer step, so a first- or second-order drift cancels. `timing.compare` reports `rounds`,
  `order` and `round_delta_pct`, and `sides` holds both sides' timing rows. Only complete pairs are judged: round 0
  must have times and passing outputs, the pairs kept are the largest set with as many A-first as B-first rounds
  (`rounds_dropped` names the rest), and with one order left there is no call (`order_unbalanced`). When the sides
  run two cubins, each round loads both anew in its own run order, because where the driver loads a module can make
  a kernel up to 0.5 % slower whatever its code. A round whose benchmark KernelBox withheld, whose verify failed or
  whose item failed to execute (`rounds_failed`) leaves no call: such a run publishes no time anywhere, and the Timing
  tab says "Timing withheld" with the reason (`timing.timing_withheld`). Two chips in one dispatch withhold the times
  the same way (`same_gpu: false`), because times from two boards are not comparable. A server whose item cap or
  budget cannot take the rounds runs the two sides once (`bench_rounds.left_out` says why).
  `timing.compare.call` is FASTER, PARITY, SLOWER or INCONCLUSIVE.
- **This run against the previous one** (`timing.prev`, the bench ledger's previous run of the same kernel, mode and
  L2 policy on this GPU): three standard errors of the difference of the two medians (1.2533·σ/√n per median, σ = CV
  × the mean), never under 2 %, because clocks and heat drift. A previous run with another launch (grid, block,
  shared memory, buffer sizes, scalars) gets no call.
- **Any two bench runs of the artifact** (`bench_ledger {name, vs: [a, b]}`): b against a on the across-runs rule,
  with no call across GPUs, buffer sizes, scalars, inputs, launches per sample, L2 policies, timing modes or a wrong
  result. A launch-shape difference alone still gets a call, with `caveat` and `launch_differs` naming it. Across
  boards the `why` names both, and `same_board` says how to time both in one dispatch.

A change inside the noise is shown uncoloured with ≈, and the Overview card and the reference strip colour by the
same field.

### Speed of light

Speed of light (SOL) is visible by default. Automatic ceilings come from `status.peaks.rows`, matched to the
**recorded execution GPU**, including exact device aliases. A requested GPU never supplies a stored measurement's
ceilings. Published bandwidth, FP32 and dense BF16 Tensor peaks are distinct, and a missing published compute peak
may use the exact board's qualified peak at its recorded maximum clock, labelled as derived. The default **90 %
achievable** share is configurable and is an assumption, not a measured roof.

Three compact rows take the DRAM bytes, FP32 FLOPs and BF16 Tensor FLOPs, with decimal units and total or per-thread
counts. An FMA counts as two FLOPs. Per-thread counts multiply by the recorded grid and block dimensions, and
missing or symbolic launch dimensions refuse per-thread conversion. Workload counts are saved per kernel, launch
shape, ordered buffer counts and scalar values. Ceiling overrides are saved per physical GPU model. Partition
execution refuses whole-GPU ceilings, and custom partition ceilings use the recorded partition. When the execution
scope was not recorded, the card says "no GPU ceilings" with the reason, and its workload rows fold under
"workload". The calculation, with an optional fixed overhead (default zero), is:

- adjusted time = measured median − fixed overhead
- resource ideal = workload / (GPU ceiling × achievable share)
- ideal time = largest stated resource ideal
- SOL % = 100 × ideal time / adjusted time
- achieved rate = that resource's workload / adjusted time

When the result has mean power, the card also reports W per TB/s and W per TFLOP/s. Values above 100 % are shown
without clamping, with a note, so an inconsistent ideal is visible. The older explicit work/peak and ideal-time
setups remain available through the method selector. The NCU profile card's **Use for Timing's speed of light**
writes what the profile measured into the workload of the run the Timing tab shows (`TimingPane.setSolWork`).
The button refuses a profile of another function, grid, block or shared memory, or of more than one launch, because
the workload is kept per launch and NCU sums its counters over every launch it profiled.

Without a press, the speed of light also takes a count nobody entered from the profile on the page, but only when
the profile is provably of the timed launch (`TimingPane.profileWorkFor`, `sameArgs`, `l2Frame`):

- the same kernel, function and SASS patch, and the same build, which means cubin bytes that both sides hash alike
  (one version id is not one build, because a plan's defines or flags rebuild under it);
- the same GPU, named by both sides. Two boards of one model count alike, because the same launch does the same work
  against the same L2;
- the same grid, block, cluster, shared memory, cooperative launch and carveout, on one whole GPU with no launch
  attributes, as a profile always runs;
- every argument the same, with its data: each buffer's element type and size, each scalar's type and exact value
  (-0 and 0 differ), and the two resolved inputs compared whole (the run reply's `run.input.resolved` against the
  profile record's `compare_key.input.resolved`, which carry each fill's pattern, seed, salt, value and draw);
- one launch, as the profile's record says;
- flushed caches (NCU's `cache_control all`) against a clean scrubbed start. NCU's other frame leaves the caches as
  its previous replay pass did, so it proves no warm start.

Whatever either side leaves unknown counts as different, because a figure from another launch's counts would read as
measured. So a profile gives nothing to a Bench ledger row (its scrub is not recorded), a warm start, a dirty scrub
(`full-dirty`), a chain of launches per sample, steps run before each launch, a run on one domain's SMs, on several
GPUs or with the plan's launch attributes, a chosen input set, a measured table (`page_side`, `side_hash`, `sm_side`,
`sm_supplemental`), a packed buffer, an integer scalar the worker sets at launch (`gpu_id`, `num_gpu`, which both
records hold as 0, so a profile's integer 0 counts only where its own `params` show it unbound), raw parameter bytes,
a tensor map, or an integer past what a page number holds exactly, in a scalar or a fill. A recorded demo's GPU is the
one its recording names, so a demo recorded on a B300 gives nothing to a run on another GPU. A Compare run, whose
median is its patched side, and a stored side of a Compare or a pair take no profile either. One difference no record
shows: NCU replays every pass from the launch's inputs, while a timed sample of a plan whose first step does not clear
its outputs (and that asks for no `refresh_inputs`) starts from what the launch before left, so a kernel whose traffic
depends on that gets its first launch's counts.

When the count is taken, it comes before the one read of each buffer that DRAM falls back to. The headline then says
"DRAM as its NCU profile counted it", the note names the profile, its cache frame and any tensor work it counted that
has no ceiling here, an empty box shows the profile's count as its placeholder, and the line for the run before draws
no share. A stored profile that lands later repaints the Timing tab once no box on it has the focus.

### Phased timing and power

**Perf** always sends the short benchmark and asks for summary power. **Power** always uses repeated warm-cache
launches and records the raw sensors; its settings select the plan's warm-up and duration, or Custom, and the server
supplies the custom phase bounds. A timed run with power shows the serve's power summary on its card (mean and max
power, energy, the SM clock before and after, throttle reasons, the busy share). A number the serve could not give
is a dash whose hover says why. A phased time per launch ran back to back with the L2 carried over, so its history is
its own subject and is never set beside a full-clean time.

The **Power & clocks** card opens by itself for a requested power capture, and other captures use the saved choice
(`timing.powerCard`). Opening it fetches the run's interval table and raw series through `power_get` and draws power,
time per launch, SM and memory clocks, temperature and throttle as lanes over the shaded phases. A reading that did
not change since an earlier time is drawn held, not fresh. A compare's card draws both sides, A over B, with a round
picker. Raw sensor readings remain available when timing is withheld, labelled as diagnostics.

## The NCU profile tab

The tab's action row holds **Run NCU profile**, the profile mode select (`launch.profileMode`, `full_no_pm` by
default: the full set without PM sampling), a **clocks** select (`timing.ncuClock`), a **caches** select
(`timing.ncuCache`, `all` by default; only `none` goes on the wire, as `cache_control`, because the worker flushes
unless told not to) and **next profile keeps .ncu-rep** (`launch.profileReport`, on by default). A line under them
says what the chosen set collects. A deployment that takes no profile (`Boundary.profileUnavailable`) greys them and
says why once. Full and section captures export every collected metric, and the card shows per-pipeline statistics
and a searchable raw metric table. Metrics mode keeps its cheaper, selected counter set.

**When NCU cannot finish the default within its limit**, the serve profiles the same launch again at once as
`hardware`, which is `full_no_pm` without the sections NCU fills by instrumenting the SASS
(`profile_diff.INSTRUMENTED_SECTIONS`), under half the limit, so a kernel that never ends costs one and a half
limits. The card shows that profile, and its "Per instruction" line says which sections are missing and why. The
reply names both parts in `hardware_part`. Only the worker's own watchdog starts this: a request that named its own
sections or metrics, a cut by KernelBox's person-tier limit and every profile on a public serve get their refusal,
which names `hardware`. The serve then remembers the cut (`profile_ops._remembered_cut`): the next default press of
the same cubin, function, workload and GPU type profiles `hardware` alone, and the card's **Try the full profile**
sends `full_no_pm` with the limit as the press's `timeout`. A stored profile that holds every instrumented section,
or one in mode `full`, ends the memory, and a public serve never remembers. A public serve holds every profile to the
'profile' limit of `KSCOPE_PUBLIC_GPU_CALL_MAX_S` ([RUN_CAPS.md](RUN_CAPS.md)), and any press that limit stopped is
drawn as the note "Stopped at this server's GPU limit", never as a failure.

The card's title line carries a chip for the frame (`caches flushed`, `caches warm`, `N launches`) beside the clock
chip, whose hover says why ncu's time is not Timing's. A kept report is the card's one primary button, **Download
.ncu-rep** with its size, at the right end of the title line, followed by a quiet **auto-download** box. Both save the
plain `.ncu-rep` that Nsight Compute opens, unpacked from the `.ncu-repz` the store keeps. In API and MCP replies,
`report.download` returns exactly the recorded file name, byte count and SHA256, while the page uses
`report.plain_download` (`format=plain`, `profile_reports.plain_report`), which refuses a stream that does not unpack
whole. A card with no report says "no .ncu-rep" instead. Stored reports (`<data_dir>/ncu_reports`) keep the newest 40
within 1 GiB, oldest first, except that a bookmarked, reviewed or verdict-bearing run keeps its report
(`serve/profile_reports.py:prune_reports`). In one person's backend under personal retention, the person's size limit
is the one rule.

### Auto-download .ncu-rep

**Auto-download .ncu-rep** (`launch.profileAutoDownload`, off by default, kept in the browser) saves a new profile's
`.ncu-rep` as soon as the reply names it, without a click. `webui/dlready.js` (`window.DlReady`) owns it: each report
downloads at most once, keyed by its download route, and a stored result from history never downloads. A mark after
the box says "saving…", "✓ saved" or "✗ failed", with the file name and any reason in its tip. While the option is on,
a profile asks for its raw report even when **next profile keeps .ncu-rep** is off, and that box shows ticked and
greyed.

### Compare choices

Both the NCU profile and Warp timeline tabs have a compare choice on their action line (`#opProfVsMode`,
`#ktVsMode`), shown while the tab holds a result. They start **off**, and the choice is kept in localStorage
`kscope.vsMode@2`. The A-vs-B line under the result is drawn only while a comparison shows. With a B on the state bar
the profile offers no choice, because B decides it.

## Stored and recorded results

### Recorded captures (tutorial kernels)

A recorded demo's catalog rows were recorded once on a real GPU and ship with the release
([TUTORIAL_BUNDLES.md](TUTORIAL_BUNDLES.md)), each with a `seeded` block. Every pane that draws one says so with one
small chip from `webui/seededchip.js` (`SeededChip.html(seeded)`): `recorded on B300`, `recorded on B300 (sm_103a)`
when the nearest recording of another arch was seeded, or `recorded on B300 (different build)` when this host's build
has other SASS than the recorded one (`build_match: false`). A stored row with no `seeded` block gets
`stored · <date>` (`SeededChip.provHtml`).

One strip says it once per kernel (`webui/seededbanner.js`, id `ksSeededNote`), at the end of the pane bar on a
desktop and as one line under the header on a phone: "These results are recordings from B300. Build to run them on
your GPU." The words depend on who reads them (a signed-in person, a guest on the preview page), and a recording of
another arch than this host builds gets the stronger warning face. Its ✕ hides it for that kernel
(localStorage `ks:seeded-banner@1`).

The run timing has one stored reader, `SassEdit.loadStoredTiming`, which asks `/api/bench_ledger` once per build on
screen and draws the newest timed entry of that build and function, seeded or not, never a reference twin's row
(`OutputPane.showStoredTiming`). Only a timed run of yours on that kernel replaces it (`TimingPane.storedShown`, the
one superseding rule).

### Stored captures on arrival

A kernel whose captures are on disk opens with them, not with empty tabs: every recorded demo, any kernel run in an
earlier session, and any kernel after a page reload. `outputpane_traces.js` `arriveStored` runs on each new subject
(artifact and function):

1. One `runs {name, function, kinds, format: "json"}` ask gives the newest stored row of each kind (sassrun, ktime,
   sasstrace, profile). The serve skips refused tries and runs measured from a look. Only the readers of the kinds
   found are asked, so a kernel with no profile never gets a 404.
2. The newest run row is the **last run** card on Overview and the first chip of the verdict line. A sassrun also
   keeps the buffer table the Overview drew of it: the serve stores the part of the reply the table reads
   (`serve/run/records.py`, at most 10 head values per buffer and one launch's 16 buffers) as the run's `table`
   payload, and the arrival listing carries it, so the card draws it with the live reply's own rows. An opened row
   reads past the head from the run's `.h5` while the serve still has it.
3. On arrival it reads the cheap ones: the newest profile (`profile_get`), and the Warp timeline and SASS trace run
   lists of this function. The CUDA trace comes from the trace catalog.
4. The big documents are read on the way into their tab: the newest Warp timeline of this function and the newest
   SASS trace. A stored capture never moves the tab.

The verdict line, while nothing of yours is on it, summarises the stored captures with the chip once and one chip
per kind. A capture of your own replaces the stored one of its kind everywhere, and a new subject drops what was read
for the last one. A result of another kernel never shows on this one: the verdict line keeps it aside until that
kernel is back. A run's or profile's line wears the "earlier build" mark while its build says so, read again at
every paint.

### Look mode: the results of an earlier state

In look mode (an earlier version on screen read-only, `#s=<v_…>`; [WEBUI_MAP.md](WEBUI_MAP.md) "The subject") the tabs
show only results that measured that state. The working copy's result slots go aside on the way in and come back on
the way out. `arriveStored` asks `runs {name, function, kinds, version_id, rows_limit: 50}`: the serve keeps the runs
whose `measured_version_id` is the version or whose `cubin_sha256` is its frozen cubin (**exact**), or that name the
version on the base stack with no build field that disagrees (**probable**), labels each (`state_match`) and counts
the others (`unmatched`). The Overview leads with one row per kind: its run id, time and match, or "not measured at
v_…" with **Measure v_…**. The pickers list only matching runs. Stored timing and the value traces are the working
copy's and are not shown in a look. A fresh result that lands during a look (a press made before it) is held
unpainted and replayed when the working copy is back. The SASS pane's ncu column asks only for the looked state's
profile, and says "ncu: not measured here" when there is none.

**Measure this state** (`lookmeasure.js`, `serve/look_measure.py`) runs, times, traces or profiles the looked state's
own frozen build (`version_id` on `sassrun`, `ktime`, `trace`, `sass_trace` or `profile`). The CUDA trace compiles
the state's frozen source as its build did, for the state's own arch, and refuses by name a state whose build it
cannot repeat (`serve/run/trace.py`). A SASS edit changes no source, so the CUDA trace of a state made by one refuses
and names the state it was made from. The reply records `measured_version_id` and `measured_from: "look"`, and every
surface that shows it wears `measured from look · v_…`. Such a run never joins the working copy's timing: the browser
history, the stored timing reader, `timing.prev` and the ledger's baseline and best all skip it. A measure evaluates
no launch plan, so a stale evaluation refuses `plan_pending`.

### Another client's build: expect_version

A GPU request runs the cubin the serve holds under the artifact's name, and another tab or an agent may have built
that name since this page did. So the page's run, timing, Warp timeline, SASS trace and profile requests name the
state on screen as `expect_version` (`sassedit.js`), sent only while its frozen cubin is the one the page shows. The
serve (`serve/expect_version.py`) hashes the exact bytes it would dispatch (for ktime, sass_trace and profile, the
subject's own cubin before instrumentation) and refuses `subject_moved` before any GPU work when they are not that
state's frozen cubin. The page paints the refusal as "another build" with a **Build my code, then run** button,
which builds the code on screen and fires the refused verb again. The page never rebuilds on its own, because two
pages would then keep overwriting each other's build.

A Build names the kernel it opened with the same key set to null, so a build from a tab left open on a kernel that
another tab deleted refuses `kernel_gone` instead of making the kernel again. The Source strip then offers **Recreate
it**.

### A refusal's hint

The serve sends one `hint` with a refusal, to MCP agents and to the page alike, and many hints are written for agents.
The page translates only what it knows: when a refusal's `detail.reason` or `code` has an entry in `PAGE_HINTS`
(`boundary_catalog.js`) and its hint reads as written for agents, the page shows that entry's plain sentence and puts
the hint itself, word for word, in a closed "Details for scripts and agents" box. Every other hint shows as it is, so
no fix is ever hidden.

### The working state: results follow it

The same per-state machinery follows the working copy too. The page announces the working state on screen
(`kscope:working`) once the patch stack is read, and it moves on Work from here, Undo, a build that makes a new
version, or a patch activated. The pane keeps the results that measured that state, drops the rest, and reads only
that state's stored runs. With none of its own, a tutorial recording of another build stays visible as "last run",
labelled by its chip, and a run of another state of yours never stands in. With nothing at all, the verdict line says
"no result yet", and the Overview says in one line that the results of other states are in History.

A value trace shows its values only on the build it ran on (`app_traces.js`). On any other build the tab head and the
Overview card say "other build · values hidden" and offer **Switch to that build**, which asks in place and then looks
at that build. While the build on screen is not known, a trace says "state unknown · values hidden". On the first load
the stored-results paint waits (at most 4 s) until the working state is known, so no run of another state flashes
first. A result counts as this state's by what it measured (`measured_version_id`, else its cubin against the state's).

### Earlier results of other versions

A result of another version is never shown as the working state's, but it is not hidden either. The Warp timeline,
SASS trace and NCU profile tabs' **Stored runs** pickers list the function's stored results of every version, newest
first, at most 50: the working version's own under "This version" and the rest under "Other versions". The arrival
listing carries them through `runs {kinds, version_id, history: [...]}`. Each entry says when, another version's short
name, the GPU unless every listed run used the same one, and the headline in the words of `resultentry.js`. A row made
under a SASS patch that is not applied now reads "v_6c88 · p1". A result of another version opens only when it is
picked, and then wears one "other build" chip, and a **Go to v_xxxx** button beside the picker opens that version as a
look. A picked result lights no rows in the SASS and Source panes, and a picked profile never feeds the SASS pane's ncu
column.

The Timing tab has no picker: its Bench ledger rows are the list, and a row of another build names its version. The
CUDA trace tab's Stored runs picker (`app_traces.js`) lists the function's value traces of every build in the trace
catalog (which keeps 50 per kernel function). A picked trace of another build is drawn in the tab alone, linked to no
part of the build on screen, with a "not linked to this source" chip.

### Compare with a state B

With a B picked on the state bar's chip (`statepair.js`, `window.KPair`), the NCU profile, Timing, Warp timeline and
CUDA trace tabs replace "vs previous" with B's run at that state: the newest run there that passes the tab's rule
against A. Δ is always A − B, and a new B clears every badge at once.

- **NCU profile**: B is the newest profile at B (exact before probable), and the two are diffed with
  `profile_diff {name, run_id, ref_run_id}`, or the block says "not run at <B>" or why B's profile is not comparable.
- **Timing**: `bench_ledger {name, vs: [B's run, A's run]}` judges the two medians on the across-runs rule. Another
  GPU, launch, L2 policy or mode is refused in the ledger's own words. A "different GPUs" refusal offers **Time both
  in one dispatch** (`benchpair.js`).
- **Warp timeline**: `ktime_diff {run_id: A, ref_run_id: B's capture}` fills the point table, and Side by side draws
  B's capture in a second timeline.
- **CUDA trace**: B's trace is the newest `trace_list` row of this kernel at B whose inputs are A's, and
  `trace_diff {a, b, store: false}` gives the verdict and the first divergence.
- **Badges**: each tab button carries its headline after its name (`Timing −17%`, `Warp timeline −38%`,
  `CUDA trace differs`; `≠` refused, `—` not run), coloured as Timing's verdicts.

Unticking the chip's "compare", or Esc on it, clears B and puts every tab back on "vs previous". In look mode with
nothing picked, B is the working copy.

## The Plan tab

`#launchBody`, owned by `launchpane.js` ([LAUNCH_PLAN.md](LAUNCH_PLAN.md)). Top to bottom:

1. One line: whose plan (the artifact and the demangled function, with the exact symbol as its tooltip), what it
   resolves to, and one chip naming the verb Ctrl/⌘-Enter presses (`▷ run Ctrl⏎`), which saves the plan and
   launches.
2. The plan's own notes and the note of the last verb press.
3. The editor, its status line and its footer (format, reset to default, evaluate, header, compiler flags,
   CompileIQ).

**No plan.** When the kernel has no plan file and the server could not generate a default, Plan hides the editor and
says what to do in one line. The server's refusal code picks the line: `no_cubin` (an artifact never built) or
`needs_build` (a project target whose build is stale) shows "No plan yet — this kernel needs a build first." with a
**build** button. Any other failure reads as a state ("No launch plan yet — it is generated when you run.") with
**try again**, and the server's own words under **why**. Only a failed read of the plan stays an error.

## The Warp timeline tab

The tab with the id `ktime` draws the measured timeline of a `kernelscope/ktime@1` artifact. The widget is
`webui/ktimeline.js`, fetch-free and pane-free like `waveform.js`, and this pane owns the data and the cross-pane
wiring. Its dev page is `webui/ktime_demo.html`, which the serve serves at `/ktime_demo.html` with the demo capture
`webui/ktime_demo.json`.

The widget is classic scripts, one global each, so the dev page needs no build step. Load order: the pure model
(`ktmodel.js`, `ktlayout.js`, `ktsummary.js`), then the parts: `kttips.js` (tips), `ktquery.js` (reads of the capture
on screen), `ktpanel.js` (strip, card, warnings, legend), `ktanswer.js` (the answer for one band, mark or flag),
`ktdetail.js` (the detail line), `ktwire.js` (zoom, cross-pane links, input), `ktselect.js` (pin and lights),
`ktactivity.js` (the activity graph) and `ktcanvas.js` (drawing). Last comes `ktimeline.js`, whose `create()` makes
each part from the parts made before it. A part's interface throws on a name it does not have.

Top to bottom:

1. **The summary strip**: one headline sentence, chips (provenance, median warp span, fired coverage, the waits
   measured, overhead ratio, shard count and anchor drift, the exit block, outputs-match-base) and the top waits as
   a bar per point, coloured by the producer's latency class. In detailed captures the in-body ratio compares the
   median warp span from entry to the exit stamp with the control median for warps that took the same exit, and
   neither ratio measures total runtime against the original kernel. Clicking a bar pins that point. The card under
   the strip, "where the time went", holds the marks, the top waits, the blocks, one "not timed" row and one "loops"
   row.
2. **The activity graph** (`ktactivity.js`), drawn only when the timeline is docked in the pane. Its **Graph options**
   group additional SM scopes, waits and loads (one "stalled on" checkbox per wait type the capture holds), and scale
   and size, whose note names the hardware capacity the capture gives. **hide graph** removes it, and an **Activity
   graph** button brings it back.
3. **Controls**: origin, row order and warp display limit, then **View options** (row filters, SASS linking and
   export), **Timeline only** and **full window**. Timeline only keeps the bar, the rows and their legend and leaves
   out the card, the chips, the warnings and the graph. Full window makes the widget one layer over the browser
   window; Escape or "exit full window" leaves it, and the keyboard stays inside it meanwhile.
4. **The canvas**: one SVG per SM group, each with its own origin, because `SR_CLOCKLO` is per-SM and free-running.
   Every SVG draws with one cycle-to-pixel map (`ktcanvas.js` `frame`), so x is the same offset from a row's origin
   on every SM and a gap folds only where no drawn warp on any SM has a stamp. Rows are warps. A wait renders as a
   band from its pre stamp to its post stamp, a single capture as a diamond, and a point that never fired renders
   hollow to the right of a dashed rule, because it has no cycle. A loop point carries `↺`.
5. **The detail line**: the timeline help, and the answer for a band or flag focused from the keyboard. The hover
   card beside the pointer holds the whole answer. The line is sticky at the foot of the scroller and reserves the
   height of this capture's tallest answer, so it never grows or shrinks under the pointer, and it never takes more
   than a third of the scroller.

**Capture modes.** A hang capture (`capture_mode: "hang"`) whose kernel never finished leads with its verdict on every
surface, such as "DEADLOCK+LIVELOCK 7 warps stuck in bar #20 · 1 warp spinning at sb_wait #16"
(`Ktimeline.hangLead`). Warp lifetimes (`capture_mode: "lifetime"`) disable instruction-wait sorting, SASS statistics
and the stall and load graphs, and the grey controls say why. **Direct** (`capture_mode: "direct"`) is the capture for
a kernel too big for Detailed waits: one build that stores each stamp to memory as it is taken, so it times every
wait. In it the ring rows, the shards cap and the wait shape are grey, and a keep that needs a ring rides as
`loops: "immediate"`. A detailed capture whose ring cannot be planned becomes a direct one by itself and says so in
one chip.

**The capture form** (`#ktCapture`, `launchktime.js`) is one fold, **Capture settings** (`#lxKtOptions`), whose summary
line names every choice. Open, it shows the mode buttons (Detailed waits, Direct, Warp lifetimes, Hang), then the
everyday rows (Waits with the ⚑ marks, Coverage, Warps with its SM and CTA filters, Sections, Latency, In loops, Ring
and Registers), and an **Advanced** fold (`#lxKtMore`) for the rest. The fold is open while the kernel has no capture
and no stored run, and closed once it has one. **All options** (`#ktAllOptions`) opens every option fold of the tab
in one press, and a second press gives each back to how it starts. The page does not offer exit yield, global timer
or exit store width, so the serve's defaults run, and the request keys stay for the CLI, the Python verb and the MCP
`ktime` tool. **Keep in loops** offers "last iteration" and "early + recent (ring)". The older `stats` and `totals`
modes are refused with `ktime_loop_mode_removed`, a saved choice of them runs as "last iteration", and captures
stored in those modes still load and draw.

**Loop boxes.** In last-iteration mode the engine also writes, for each loop that holds a captured point, the clock
just before the warp's last entry into the loop (`loops[].start`) and the iterations that entry ran
(`loops[].count`). Each warp row then draws a box (`.kt-loopbox`) from that start clock to the earliest stamp of the
loop's last-iteration measurements, so the box holds the iterations before the last one. Its label reads, for
example, "first 15 of 16 iterations · 8556 cy · 4.28 µs". Hovering the box lights that warp's last-iteration marks
and bands and dims the rest, and draws a bracket labelled "last iteration · Y cy". The model computes the boxes
(`KtModel.loopBoxesOf`) and the canvas draws them. The boxes are always drawn. One line above the warp rows
(`.kt-loopwhy`) says what this view draws: how many warps show a box, why boxes in the capture are hidden in this
view (with a button that lifts the cause), or, when the capture draws no box anywhere, why not
(`KtModel.loopBoxWhy`). The card's "loops" row gives each loop's iteration count and cycles, and the register note
says which registers hold the loop clock.

**Pins and links.** Pinning a point marks the point's SASS row (`#sass .row[data-i]`) in amber and lights that row's
CUDA source as a click on the row does (`lightRowSource` in `outputpane_ktime.js`). The pin is the page's pin
([SOURCE_IDE.md](SOURCE_IDE.md) "Jump"). In a pinned tip and in the detail line, the SASS rows that "where" and "on
what" name are buttons that scroll the SASS pane to that row; a button works only while the SASS pane shows its row.

**Marks, brackets and SASS blocks.** A mark is one clock read before a SASS row. Each warp that reached it gets a 1 px
tick across its row with a small flag, drawn above every band, and a mark that fires more than once gets a tick for
each firing the iteration view keeps. One flag lane over the first SM axis puts a flag at each mark's median arrival.
A bracket is a band with a solid outline, and a SASS block keeps its dashed outline; both paint behind the waits. A
mark's tip says where it sits, when this warp reached it, the gap since the previous and until the next mark on this
warp, and the median over the warps. A mark stamped in another shard (a separate launch) carries that shard's merge
residual as `±N` wherever it meets a mark of another launch. The card gets a MARKS section above the waits. The
Perfetto export makes a mark an instant (category `mark`) and a bracket or block an X event (category `bracket` or
`sass_block`).

**Keys.** N and P step the pin through the waits, largest first, and Shift+N and Shift+P step through the marks,
brackets and blocks in the order a warp reaches them. While a pinned tip is open, ← and → step it to the pinned warp's
previous or next item; with no tip open they pan, as A and D always do. Pinned tips float through `KChrome.float`
([CHROME.md](CHROME.md)). Escape closes one thing per press: the pinned tips first, then full window, the
timeline-only view and the warp focus.

The Execution header leads with two chips after the `ktime` badge: the largest timed span and the first → last mark
span. The Overview's Warp timeline card has a short face, one bold number and one small line, such as "48.1% waiting"
over "STS #28 on LDG.E.CONSTANT #14", and everything else is in its hover and the tab.

**Joins with the SASS pane.**

- Hovering a SASS row lights the waits it carries, every span that contains it and the marks stamped before it.
- `window.Ktimeline.marksAt(pc)` returns the marks and brackets of the capture on screen at an original-kernel
  address, as `[{name, kind, med, timed, why}]`. It returns `[]` when that capture has none there, and `null` when no
  capture with marks is on screen or the capture was measured on another listing than the one shown.
- The pane fires `kscope:ktime-shown` on `document` each time that answer can change, and the source editor's mark
  lines read `marksAt` again on it.
- `Ktimeline.fmtCy(v)` writes every cycle count of a mark or span ("5123", "12.3k", "1.23M").
- `document.dispatchEvent(new CustomEvent("kscope:ktime-mark-focus", {detail: {name, pc}}))` pins that mark or
  bracket, by name, else by pc.

## The CUDA trace tab

The tab with the id `waveform` holds the value waveform. Its head carries `trace warps` (`#edWarp`, an index or `all`,
persisted as `op:warp`), `loop iterations` (`#edIters`, setting `output.traceIters`, shown only for a kernel with
`__sass__` or `__trace_diff__` blocks and sent as the block trace's `iters` when above 1;
[INLINE_SASS.md](INLINE_SASS.md)) and the *Capture CUDA trace* button, set apart by a rule from the view controls
(warp, threads, ref and actual rows, and for a block trace's diff the `diff · your SASS · else` switch). A function
with no CUDA trace of its own offers **Stored traces of other functions**, a select of every other capture in the
trace catalog.

- **Fit.** The row header gives back width first, but never below the width its longest label needs, and stops at 60 %
  of the grid. What still does not fit scrolls, with a fade and a chevron on each side that has more lanes. The grid
  is a focusable region: the arrows scroll, and Home and End go to the first and last lane.
- **Stale.** A stored trace that does not join this build's split, or that is another build's, shows no values and
  says so with one chip in the tab head (`#waveSeeded`, `⚠ stale · values hidden` or `⚠ other build · values
  hidden`), with the reason and "Capture CUDA trace again" in its hover.
- **Same source, finer split.** A trace whose `source` is the artifact's `orig_source` but whose sub-expressions do
  not match `parts[]` one to one is not stale, because the tracer splits every statement while the verified split
  keeps a statement whole when splitting it would change the SASS. It joins by main file, line, column, operator,
  role and text (`Waveform.traceJoinSameSource`), and the note says when finer rows show unlinked.

## Stale results

A tab whose result is another build's than the run on screen says so the same way on every tab: an amber dot on the
tab (`.op-tab-stale`, with the reason in the tab's hover), an amber edge down its panel (`.op-stale-edge`) and one chip
at the top of the tab (`⚠ <face>`). `staleOf(tab)` reads each tab's own fact: the CUDA trace's stale reason, the Warp
timeline's stale mark (a failed run), the SASS trace's (a capture whose recorded bytes differ from the listing on
screen), the NCU profile's (a stored profile of an older build or of another kernel), a stored result whose run index
row is another build's, and a run or profile that measured an earlier build's code or ran without the SASS patch now on
screen. The other matches of a stored result use the same spot: **probable** is an amber ring, a state **not known
yet** a grey ring, and **exact** needs no mark. Each says what it means in the tab's hover.

## The API (window.OutputPane)

- `showRun(payload, ctx)`: a `/api/sassrun` reply, with `ctx = {fn, phaseA, topId, pending, invalidated, reason}`.
- `showTrace(trace, tdiff, partMap, opts)` and `showTraceResult(p)`: a `/api/trace` reply.
- `showKtime(payload, ctx)`: an `/api/ktime` reply, or a bare `kernelscope/ktime@1` artifact, with `ctx = {fn,
  name}`. A reply with no artifact in it is a refusal: the code lands on the verdict line and the engine's words on
  the Logs tab. `ktimeOf(payload)` is the pure unwrap and `ktimeVerdictLine(payload, ctx)` the pure line.
- `showProfile(payload, ctx)`: a `/api/profile` reply.
- `showStoredTiming(entry, ctx)`: a stored bench-ledger entry (or null) for the subject on screen.
- `showError(payload)`, `showBusy(text)` and `markStale(reason)`. `showBusy` returns a token, and
  `clearBusy(html, token)` replaces that spinner, and only it, with `html`. `busyToken()` is the token of the spinner
  on the line now.
- `showInlineSass(payload, ctx)`: an `/api/inline_sass` reply ([INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md)).
  `ctx = {compile}` carries the build ledger that made the cubin, `{name, artifact, timings, elapsed_ms}`. The Logs
  tab then shows two timing ledgers, `compile` (the build's stage bar) and `inline SASS` (the patch's stage table),
  with no total over them, and then the report card: one row per matched instance, the scheduling line and the
  warnings. Every details paint goes through one renderer (`keptCardsHtml`), so neither ledger clears the other, and
  only the Source footer prints the action's one duration.
- `selectTab(name)`, `capture(fn)` (the per-buffer readback caps), `current()`, `tab()`, `afterRun()`,
  `setAfterRun(v)`, `AFTER_CHOICES`, `traceWarp()`, `traceIters()` and `openOptions(tab, opts)`.

## The run .h5

Every successful `/api/sassrun` writes `<workdir>/<name>/runs/<run_id>.h5`. The reply carries `h5_path` (relative to
the workdir). If the write fails, the reply carries `h5_note` and the run still succeeds.

The layout is flat, one dataset per buffer, and the file attribute `convention` says `kscope-run@2`.

- `<param>`: an input buffer, as read back after the run.
- `out_<param>`: an output buffer the cubin wrote.
- `ref_<param>`: the other side of a compare (side 0: the original, the pinned reference, the source's reference or
  state B). It is absent for a run alone. Its attribute `expected_from` names that side.
- `expected_<param>`: the plan's expected array, when the request carried one. Its attribute `expected_from` is
  `plan`, and `role` is `expected`.
- `diff_abs_<param>`: `|out − ref|` in a compare, `|out − expected|` in a run alone. Float32, or float64 when either
  side is float64.
- `diff_rel_<param>`: the same difference over `max(|ref|, 1e-30)`, as float32.

Readers still accept older files: `h5x` maps the old `got_` prefix to the role `out`, and a file that has no
`expected_` dataset and ran no compare keeps the plan's expected array in `ref_<param>`.

The non-finite rule for the diffs is `NaN` when both sides are NaN, `0` when both are the same infinity, and `inf` for
every other non-finite disagreement. `out_` and `ref_` hold the same number of elements (the shorter of the two), so
`h5_diff` and `accuracy_detail` over the pair never refuse. A buffer the plan declared 2-D or 3-D (`shape`) is stored
with that shape when the readback covers the whole buffer, and a partial readback is stored flat with a `shape`
attribute naming the full shape.

Every dataset is bounded by the readback. The attributes `param`, `role`, `count` (the buffer's full element count)
and `read_back` (what is stored) say what was cut. File attributes: `convention`, `producer`, `run_id`, `artifact`,
`mode`, `written_at`, `written_ns`, `got_side`, `ref_side` and `tol`, a JSON map `{output name: {atol, rtol}}` of the
tolerance the verdict used. How many values of each output the file keeps is Saved outputs, and how many earlier runs'
files a kernel keeps is Keep previous H5 ([SETTINGS.md](SETTINGS.md)). Only the `.h5` goes, never its run.

## The H5 pane

`h5view.js`, pane id `h5`. Top to bottom:

1. **The card** says what is open, in words. A colour-coded badge comes first: **latest run** (green), or **not the
   latest** or **another kernel** (amber, with the reason and a button that opens the right run). Then
   `Run rn_… of <kernel> · target <target> · GPU … · mode · patch`. The card's one primary action is **⇩ Download
   .h5**, with the file's size on its left. The download names the run to the serve (`/api/h5_raw?…&run_id=`), which
   refuses 409 `run_changed` when the bytes are another run's. Buffers whose full bytes were not fetched are named on
   the card ("glimpse only for …"). The save popover shows Keep previous H5 and Saved outputs, which Settings owns.
   "Latest" is the run's own time (`written_ns`, stamped by `write_run_h5`), never the file's mtime, because opening a
   run pages its buffers home and rewrites the file. A new run of the kernel on screen (`kscope:run-h5`, dispatched by
   `OutputPane.showRun`) opens its `.h5` in the shown pane where the reader was: the same dataset, tab, window, grid
   shape, scroll and H5Web view. The new file is read first and painted in one step, and H5Web draws it in a second
   frame that replaces the first once it is drawn. A file the reader opened for itself stays open, and the card says a
   newer run exists. A state move never closes the open file, and a move to a state that has its own run file opens
   that state's newest run file in place.
2. **The buffers**: each output buffer on one line with its `out`, `ref`, `diff abs` and `diff rel` side by side, and
   the inputs on one more line. A buffer opens on its `diff abs` when the file holds one over all of its values, else
   on its `out`. The Diff tab opens on `ref_<b>` against `out_<b>`.
3. **The runs list** (left) leads with the runs of the kernel at the state on screen (`runs {version_id}`, exact or
   probable). Its header says `at working v_…` or `at looked v_…`, and each row names its state, size and kernel when
   that is not the list's kernel. Everything else sits in one closed **show all · N …** fold. A scoped `h5_list` names
   each run file (`run: {run_id, artifact, function, gpu_type, mode, patch_id, written_at, written_ns, …}`,
   `h5x.run_summary`), and every entry is confined to an allowed root before it is opened. The retention line closes
   the list.
4. **The view** (right): H5Web, Slice, Stats and Diff. **Expand Viewer** hides the file browser and the metadata and
   maximises the pane, and **Restore Browser** or Escape undoes it. The slice opens on 64 grid rows.

Diff opens a run's reference as A and its output as B, using the buffer's recorded `tol` and the run's rule
`|B−A| <= atol + rtol*|A|`. A manually typed tolerance or a different pair keeps the manual diff convention, whose
relative tolerance scales by B. The `h5_diff` op takes `reference: "a"` or `"b"` (default `"b"`) to choose that
denominator, and the reply names the chosen `reference`.

### Types H5Web cannot draw

A run stores an `f16` buffer as float16 and a `bf16` buffer as float32, widened exactly on readback, with the dataset
attribute `elem` naming the kernel's type. H5Web draws no 16-bit float, no float of another width and no compound with
a float16 field, and it shows opaque and bitfield data only as decimal bytes.

So the page asks `/api/h5_raw?…&display=1` for H5Web's bytes, which answers a display copy
(`h5display.py:display_copy`). In the copy every float16 and bfloat16 dataset is float32, which holds it exactly; a
bitfield is the unsigned integers of its width; and an op dump's encoded tensor (`stored_as`) shows what the shared
decoder reads. Each element of a type nothing can draw (opaque, a float of another width or layout, an integer wider
than 64 bits) becomes its bytes in hex, and so does a compound or array with any such member. Each changed dataset
keeps its name and attributes and gains `shown_as`, which names what the file stores. Only a plain file gets a copy:
a file with an object reference, a dimension scale, a committed datatype or a hard-linked object, or one whose copy
would pass the route's 256 MiB cap, goes to H5Web as stored. Every request without `display=1` (the download, an
agent's h5py) gets the stored bytes, so the run's compare and `h5_diff` read what the run wrote.

Every reader (the display copy, `h5_meta`, Slice, Stats, Diff, `h5_accuracy`, `h5_case_compare` and
`numscope_diff`) reads a dataset through one resolver, `h5x.py:held`, so all of them give it the same dtype name and
values. The name comes from the op-dump decoder for a `stored_as` dataset, else from `torch_dtype`, else from a run
file's `elem`, else from the stored HDF5 type. Diff's and `numscope_diff`'s ULP grids follow that name. For a float
with no grid of its own, such as float8_e5m2, Diff gives the absolute and relative errors with `ulp_unavailable`, and
`numscope_diff` refuses. `h5_meta` gives each dataset the explorer shows other than as stored a `display: {as, dtype}`
entry, and the header names it with a chip such as **as float32** or **raw bytes**.

## The numscope button

The Overview's `numscope` button posts `{diff_h5: <h5_path>}` to `/api/numscope_diff`. `numscope_ops` reads the flat
`out_*` and `ref_*` pairs (and the older `got_*` and `expected_*`). The summary renders in Overview with a link to the
HTML report under `data/reports/`.

## Keyboard

The Execution pane's tabs, the H5 pane and the Source pane work without a pointer. Help › Keyboard shortcuts lists the
keys under "Execution pane".

**The Tab model.** Tab and Shift+Tab go in reading order: the pane header, the tab strip (one stop), the window
buttons, the verdict line's chips, the verb bar, then the open tab's controls from top to bottom, and on to the next
pane. A list with one entry per record is one stop:

- the tab strip: ← and → open the previous or next tab, Home and End the first or last;
- the Warp timeline's warp rows: ↑ and ↓ and Home and End move the stop, and Enter focuses a warp (Esc releases it).
  With the canvas focused, W and S zoom, A and D pan, 0 resets, F fits the selection, N and P step through pins, ← and
  → step the open pinned tip, and C copies the pinned tip;
- the SASS trace records: the table is one stop; ↑ and ↓ and Home and End move onto a record, Enter or Space pins
  it, and F follows its register;
- the CUDA trace grid is one scrolling region.

**Escape.** Inside an open fold (a `<details>`), Escape closes the fold and puts the focus on its summary. Escape also
closes a pinned tip and leaves the timeline's full window. With nothing open, it unpins the highlight, as it does
everywhere.

**The focus is never dropped.** Enter on an Overview card opens its tab and puts the focus on that tab's button. When
a Stored runs list, a stored capture or an H5 file lands while a control of the pane has the focus, the repaint gives
the focus back to the same control, else to the pane's first control (`guardFocus`). Tab in a writable Monaco editor
always indents, and the palette's "Leave the editor" leaves it; a read-only view has nothing to indent, so Tab moves
on from it.
