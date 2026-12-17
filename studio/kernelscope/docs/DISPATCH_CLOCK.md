# The dispatch clock

One clock per press. It starts when the person clicks a verb. It ends when
the result pane has painted and the follow-up legs have gone quiet. The
number a person reads on a chip is that whole span. Server figures are
evidence under it. Nothing subtracts them to invent a "wire" row.

Code: `webui/buildprofile.js` (the clock), `webui/stagebar.js`
(`e2eModel` / `e2eHtml`, the bar), `webui/launchpane.js` (`launch()`, the
owner), `webui/outputpane.js` (`clockChip`, the chip).

## Who owns the clock

- `launch()` in `launchpane.js` calls `BuildProfile.dispatch({verb, at})`
  at the click. It calls `painted()` when the mode's pane has drawn. This
  is the owner for every verb button: the bar on Overview, Plan's
  Ctrl/⌘-Enter chip and a result tab's own button.
- `liveedit.js` calls `BuildProfile.start(t0)` at a recompile and
  `finish()` when the build returns. Inside a launch-owned dispatch these
  are milestones. Alone (Ctrl/Cmd-Enter in the Source pane) they open a
  source-owned dispatch. The compiler has no separate round-trip ledger;
  its requests, render spans and queued server blocks belong to this clock.
  A manual verification click opens a `verify` dispatch; its proof reply and
  artifact refresh finish that clock, including when a frozen view is selected.
  A newer measurement keeps its own clock when that proof arrives.
  Manual phase-A parts readers stop when their operation selection or attempt
  ends, so their next request cannot join a later measurement clock.
- An armed fire after a build (`launch(verb, {fromChain: true})`) joins
  the build's clock. The build-first hop before a run passes the caller's
  clock (`opts.clock`) and does not paint it (`opts.clockNested`).
- A new click supersedes an unsettled dispatch. The old one freezes with
  `superseded: true`.

## What counts as activity

Every request that goes through `BuildProfile.fetch` (`Panes.httpPost`
wraps it), Resource Timing entries under `/api/` and `/data/`, render spans
(`begin`), long tasks, and child or text changes under the result hosts
(`#outputPane`, `#edStatus`, `#sass`, `#waveGrid`, `#ktProgress`,
`#lxResult`). `GET api/status` polls do not count. The clock's own writes
(elements with `data-e2e-clock`) do not count.

## When it settles

After `painted()`, when no instrumented request is in flight, no render
span is open, no inline-SASS patch window is open
(`kscope:inline-sass-patching` start/end), and nothing has happened for
`QUIET_MS` (400 ms). The end is the LAST ACTIVITY, not the end of the
quiet window.

A completed result paints as soon as its panes and file facts are ready. The
run row releases in that task after its own build and capture have ended;
neither waits for the profiler's quiet window. Each release waits only for
the accepted result's paint and file facts on its own clock, so a newer build
on the same file cannot retain an older run's hold. Source-mapping completion
publishes pending results before their press releases. The result also keeps the clock and
After run choice captured when its engine started.

A request, span or patch window that is open is a real wait, however long.
A dispatch with nothing open that still never goes quiet (DOM chatter)
closes after `SETTLE_CAP_MS` (60 s, counted from the moment nothing was
open). A request that never returns closes at `HARD_CAP_MS` (15 min). Both
set `timed_out: true`; the chip's title and the bar's flag say `cap`.

## Milestones

Replies mark the legs they close: `compiled` (a phase-A recompile),
`built` (a single pass), `verified` (a proof request whose proof passed: `ok`,
`verified: true`, `identical` not `false`), `patched` (inline SASS; the patch
window's end replaces it with the pane-adopted time). The launch pane marks
`plan read`, `plan save`, `painted`. A verdict pushed ahead of the save marks
`verified` when it arrives, and a save that then fails takes the mark off
again (`BuildProfile.unmark`). Otherwise `renderRecompiled` replaces
`verified` with the time the verified panes were on screen, and a proof that
found the SASS differs marks `built`, never `verified`. The settle mark is
`panes` for a build and `settled` for every other verb.

## The absolute clock

Every dispatch also records the wall-clock instant it was triggered
(`start_epoch_ms`, `performance.timeOrigin` + the monotonic start) and what
triggered it (`trigger`: `build button`, `Ctrl/⌘-Enter`, `auto build (idle)`,
`auto build (setting changed)`, `button`, `armed after build`). The launch
pane passes the word at `dispatch({trigger})`; a source-owned build names its
own at `start(at, {trigger})`. The details fold prints, beside every relative
`at`, the `HH:MM:SS.mmm` (local time) the row started — the trigger first —
so a build can be read across the browser, the serve journal and the kbox
journal on one clock.

The clock also logs WHICH result host changed WHEN (`ui_changes`: one row per
host and moment, mutations under 16 ms apart coalesced; the clock's own
chips never count). A request or render whose end is followed by such a
change within 400 ms, before the next request ends, is the stage that
changed the page: its row is highlighted and tagged `→ ui <host>` with the
instant. Segments count the changes inside them. Milestones carry their
instant too. `fmtWall` is the one formatter (`BuildProfile.fmtWall`,
`StageBar.fmtWall`).

## The chips

`BuildProfile.clockHtml(id, kind)` is the one renderer.

- `total`: `1.9 s (server 0.9 s · gpu leg 15 ms)`. `server` is
  `payload.server_ms`, or the worker total plus the host blocks when the
  server does not send one. `gpu leg` is `payload.elapsed_ms`.
- `milestones`: `compiled 2.3 s · verified 3.3 s · patched 14.3 s · panes 16.1 s`.

The total chip reserves blank space while follow-ups settle, including after
the result paints. Completed result chips declare `{pending: false}` because
their outer result chip reserves that space, so the clock's inner span stays
empty. A verdict rebuilt during pane adoption preserves that declaration.
At settle it shows the whole span once, and the number gets
`data-e2e-num="1"`. The clock rewrites its chips in place; it never
replaces the element, so the write is not a DOM change on the parent.

Without a clock (an old page, a node harness, a stored run reloaded) the
chip is the server's `elapsed_ms`, as before.

## The bar

`StageBar.e2eModel(BuildProfile.e2e(id))` tiles click → painted with
consecutive phases of the one clock: `gate`, `server wait`, `download`,
`parse`, `reply → painted`, `follow-ups`. They tile by construction. Time
inside `gate`, `reply → painted` and `follow-ups` that no request or span
covers is hatched, and from 20 ms listed as `untimed`. The host blocks, the
worker stages and the remote figures of the primary leg are nested rows, and
the milestones sit behind a `more` toggle. A build's own
panel is the critical-path line of [BUILD_PROFILE.md](BUILD_PROFILE.md).

## Checks

- `tests/js_buildprofile_logic.mjs`, `tests/js_stagebar_logic.mjs`,
  `extra-tests/kernelscope/test_buildprofile_ui.py` (the absolute clock, the trigger row and
  the UI-change highlights are pinned in the two node harnesses).
- `tests/e2e/latency_e2e.py` reads the painted chip and checks it against
  its own click → settled (within 10%, or 150 ms) and checks that the bar
  tiles. It ignores the clock's own writes and the Monaco editor chrome.
