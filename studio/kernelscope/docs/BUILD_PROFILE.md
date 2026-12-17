# The build profile table — edit → results, on the browser's clock

`webui/buildprofile.js` (`window.BuildProfile`, the DISPATCH CLOCK —
docs/DISPATCH_CLOCK.md) records one dispatch as the browser saw it: every
`api/` and `data/` request (headers wait, body wait, `JSON.parse`, sizes, the
server's own stage block when the reply carries one, the `Server-Timing` and
`X-Gw-*` headers), every measured render, the Resource Timing and Long Task
entries in that window, and the follow-up legs after the build (the armed
GPU run, the inline-SASS patch, the pane refreshes) until they settle.  It
is the number behind the status strip's face, the dispatch's milestones
(`compiled 566 ms · verified 661 ms · settled 1.2 s`),
and its `details` fold, and what `download timing JSON` exports
(`kernelscope/build-profile@2`).  Nothing in it is an estimate: a server
number is nested evidence, never subtracted from the wall as "wire".

LiveEdit uses this clock directly for compiler requests and render spans.
Queue evidence comes from the clock's per-request server blocks across every
phase. A historical clock id selects only its own retained dispatch.
Independent picker rebuilds and their catalog/project refreshes use the normal
request and cancellation transport without joining another capture. Resource
Timing is page-wide transport evidence; it does not advance a dispatch clock.
The owned fetch and pane paints determine that clock's request and render waits.

## The build panel (stagebar.js `buildHtml`)

A build's `details` open on one line that answers where its time went, for example
`edit → saved 1960 ms = prepare 135 ms + front end 491 ms + compile 736 ms + save 343 ms + browser 255 ms`.
The end label is where the build's result stands: `saved` once the proof's verdict came ahead of the save
(`livebuild.js` verdictIn), `verified` for a two-step build without it, `panes` for a one-step build and
`error` for a failed one. A build with `__sass__` blocks shows its panes only once its inline SASS patch has
landed, so its line runs to the patched panes, with the patch request as its own part (`patch`), and its hover
says so. Until then the strip shows the patch's running seconds, and no line. The line prints whole milliseconds, so its parts add up to its total as printed, and
every number in the fold counts from the same zero: the click for a Run press that built first, else the
build's start (`livestatus.js` buildStartAt). The line is the summary of a
closed `<details>`; the tables are behind it. A failed build shows the same panel, already open, in the same
popover (`livestatus.js` renderOpError), because the strip itself is one clipped 28 px line. Any other failed op
(a trace, a run) keeps its one-line stage chip on the strip.

`StageBar.cpModel(profile, {start_ms, dispatch_ms, end_ms, paint_ms, failed, end_label, timings})` is pure. It
cuts the dispatch, from the clock's start to the result, into buckets, so that each instant goes to what the
critical path was doing. The line counts from the clock's start, as the face's milestones do, so a Run press that
built first counts from the click:

| Stretch of the dispatch | Bucket |
|---|---|
| from the click to the build's own start (the `build dispatch` mark, or `dispatch_ms`), cut at the press's `plan read` and `plan save` marks | before the build |
| before the build request leaves | prepare |
| inside a request's window, from its start: the host blocks before the worker (accept, admit, queue, history) | prepare (build), wait for proof (upgrade) |
| then the worker's `timings.path` (stages.py `critical_path`) | prepare, split → front end, compile and disasm → compile, proof → wait for proof, save → save, reply → compile (or save once the op saved) |
| then the host blocks after the worker, and the reply's encoding (`ks_handler_ms` past `server_ms`) | like the reply |
| inside the inline SASS patch request's window (`/api/inline_sass`), the server's whole account of it | patch |
| the rest of the request's window (the wire) | browser |
| after each reply, until the next request or the result | browser |

The upgrade leaves before the first view's paint, so its window counts only from that paint (`paint_ms`) to its
reply: its own segments where they fall, and the proof before them. A save that finished while the browser was
still painting is not on the critical path and drops out.

Some replies carry less, and the model says so rather than guess:

* A reply with no path (a reused build, several targets in one request) falls back to its bar: the spans that get
  the build ready count as prepare, parse, collect and split as front end, `phase_b` as wait for proof, persist as
  save, and the rest as compile. Its history tail and reply encoding count as save, or for a failed request (a
  build or a proof request) as the stage it ended on.
* A stopped op (`timings.partial`: it was killed or ran out of time) recorded its stages up to its last
  checkpoint. The host's hand-off block is its tail after that stage, in the bucket of that stage. Past the
  server's own time the window is the wire; only when the reply gave no `server_ms` is the rest of the window the
  stop too. A `server_ms` that BuildProfile summed from the checkpoint's totals is marked `server_ms_inferred`,
  and counts as none. The line carries a `stopped early` flag and the request's table says what that means.
* A request whose reply carried no timings is one wait for the server (compile for a build, wait for proof for a
  proof request): its `server_ms` when the reply gave one, with the wire after it, else its whole window. A reply
  whose worker kept no stages (the serve's stage timings off) carries only the host's blocks, so its hand-off
  block is the worker's whole time and reads as the same wait, with the history tail after it in that bucket.
* The payload's own `timings` belong to the last request of their kind. When that request recorded none (a
  superseded dispatch's request, an error reply recorded off the clock), they go on it, whatever the other
  requests carry; with no request on the clock, they start at the build's start. Timings that do not say their
  kind (the host's blocks alone) go on the last request, whose URL does.

Buckets and their pieces are whole milliseconds that sum exactly to the total (largest remainders round up).
Every number in the panel says what it is; how it was derived lives here, not in the panel's words.

Behind the line, closed by default:

* where the time went: each bucket and the pieces it holds, on the dispatch's clock;
* each request's server stages (`stageTableHtml`), under a header whose total, in whole ms, is the table's own
  (the op and the blocks around it): the span tree in plain words (`StageBar.LABELS`, one entry per span name the serve emits; the
  raw name is each row's hover), nested spans under their parent and a helper thread's root tagged `in parallel`,
  with where each ran on the op's own clock. A row takes its stage's figures from the rollup, which keeps the
  precision each span loses to whole ms. Rows under 1 ms are left out, and the time no span covers shows only
  from 20 ms, as `untimed`. The blocks around the worker follow; a queue that waited for one of the serve's
  parallel-op slots (`host.queue_capacity_ms`) is its own row. An untimed host rest under 20 ms rides the hand-off
  row where the host timed one, and is its own row ("the server, untimed") where it did not, so the rows add up
  to the host's total;
* `more`: the request timeline below, the milestones, resource timing and long tasks. A build reply's
  `elapsed_ms` is named by its request: the first view on a build request whose proof came on its own request,
  the proof on that proof request, and the compile and the proof on a one-step build.

The clock's `verified` milestone means a proof that passed: a proof request's reply that is `ok`, with
`verified: true` and `identical` not `false` (buildprofile.js `provedOk`, livestatus.js `doneMark`). An error,
a wait or a proof that found the SASS differs is never `verified`, and a verdict pushed ahead of a save that then
failed is taken off the clock again (`BuildProfile.unmark`).

## The request timeline (stagebar.js `requestsHtml`, under "more")

Layout rules, because in the first version every column after the timeline
overflowed and the numbers sat outside the box:

* one fixed-layout table at the strip's full width (`.stgb-ptab` with a
  `<colgroup>`: name 22 %, timeline 46 %, three number columns and KiB at
  8 % each); the fold body drops its 70ch cap while it carries the table
  (`.stgb-body-wide`); a narrower strip scrolls the table sideways instead
  of overflowing it;
* the row name is the bare op (`recompile`, not `POST /api/recompile
  (pending at finish)`); the method and every flag (`primary`, `pending`,
  `body?`, `error`, an HTTP status ≥ 400) are short tags whose meaning is
  the tooltip;
* four numbers — start, wall, headers wait, KiB — as right-aligned tabular
  figures that never wrap; the headers / body / parse split of a request
  is the wall cell's tooltip; a missing value shows `—`;
* a `clock` column (2026-09-20): the wall-clock instant the row started,
  `HH:MM:SS.mmm` local time, its end in the tooltip; the first row is the
  trigger (what pressed or fired the build, and when); rows whose end
  changed a result pane are highlighted and tagged `→ ui <host>` —
  docs/DISPATCH_CLOCK.md "The absolute clock";
* requests after the build's end (the profile's `build_ms`, else the
  clock's `painted_ms`) draw green behind an orange mark at the build's
  end, and the title says "Edit → results timeline" instead of "Build
  timeline";
* below the table, one folded block per request that carried transport
  timings (the serve's encoding, a gateway's legs), and one for the
  browser's Resource Timing.

The node harness `tests/js_stagebar_logic.mjs` pins the layout, the
names and the bucket tiling; `tests/js_buildprofile_logic.mjs` pins the
clock; `extra-tests/kernelscope/test_stagebar_ui.py` reads a failed build's panel in a
browser.

## Measuring a loop end to end

`tests/e2e/edit_loop_e2e.py BASE NAME SOURCE.cu PLAN.toml [iters]` drives a
real browser against a disposable serve: seeds the kernel, sets the plan,
arms `run`, then edits the source and clicks build, and prints per
iteration the request timeline, the server stage rollup of every op, the
profile totals and a screenshot of the opened status strip.  Numbers from
it, and what they led to, live in COMPILE_LATENCY.md;
`tests/e2e/latency_e2e.py` is the campaign's own multi-verb driver.
