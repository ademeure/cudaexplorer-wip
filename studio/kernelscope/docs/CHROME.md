# The page chrome

The chrome is everything around the panes' content: the top header, the
pane bar, the pane frames, the SASS pane's footer (source
summary and register view), the source footer's build states, the
Execution pane's tab strip and its verb bar. Three files own it (the verb
bar's own rules are in `webui/execpane.css`, next to the Overview layout):

| File | What |
|---|---|
| `webui/icons.js` | `window.KIcons`, the one icon set |
| `webui/chrome.js` | `window.KChrome`: the header popovers, floating boxes, the help menu, the inline build loop, the Execution tab overflow, the footer's details popover |
| `webui/chrome.css` | the styling of every chrome surface, both themes |
| `webui/selecthold.js` | `window.KHold`: a painter holds its repaint while a `<select>` list in its area is open |

`boundary.js` (GPU chip), `refcompare.js` (reference chip), `panes.js`
(pane bar, frames) and `toolbar.js` (a pane header's row and the drawer behind its ⋯ button,
[TOOLBAR.md](TOOLBAR.md)) keep their behaviour; the chrome gives them one
look.

## Principles

- **One door per thing.** Settings: the header gear (`#ksSettingsBtn`;
  Ctrl/⌘+, is the keyboard door; a pane's own gear opens its section). A
  pane's layout menu: its grip (by key, Enter on the grip opens it with the
  focus on its first item, ↑ ↓ move, Escape gives the focus back). Pinning a reference: the header's reference
  chip. The GPU: the header's GPU chip. A second button for the same thing
  is a bug.
- **A chip shows state; its popover holds the controls.** The face is short
  (a dot, a name); the selects, lists and explanations live one click away.
- **Nothing moves under the pointer.** The desktop header is one line that
  never wraps. Chips have stable hosts; a popover
  floats (`position: fixed`) and never grows the header or a pane. From 701
  to 1260 px one line has no room for every control, so the header is two
  rows at a fixed break (`header::after`): the work (brand to status) on the
  first, the session (GPU to settings) on the second. The 1260 px breakpoint
  is times the UI scale (and a chrome size above 100 %), as every stylesheet
  breakpoint is ([SETTINGS.md](SETTINGS.md) "One scale"). This depends only on the window and size preferences, so late
  badges cannot change the row count. The breadcrumb and a
  slice badge ellipsize in the first row, so it never wraps again. A trace's
  hang chip (`#dlbadge`, `#llbadge`) opens the second row, after the steps
  and compare controls, whenever that row has room for it at its 6ch floor
  (chrome.js measures the header's height with it there, class
  `ks-hang-row2`), so the first row is the same with or without the chip.
  On the second row the chip has no 26ch cap: it grows up to its own words,
  so they show whole where the row has room, and no wider. Where
  the second row is full (a narrow window whose GPU chip names its GPU)
  it stays beside the crumb, which takes the room first.
  chrome.js measures again when the header resizes or any text inside it
  changes, so a GPU chip whose name gets shorter lets the hang chip move down.
  The kernel search, the crumb's first segment, gives way
  first when the crumb is short of room, as the project segment always has: its
  project name ellipsizes and its magnifier stays. On one line the
  lower-priority words yield before a crumb name or B's face is cut, so the
  a 1512 px laptop reads `default project › defines › row_inv_rms` and
  `B working` whole while comparing: up to 1800 px side by side reads A|B; the palette door keeps its keycaps up to
  1600 px, and the ticked compare box keeps its tick there. The brand's name "CUDA Explorer", the Tooltips pill's
  name and "+ new kernel" show in full at every desktop width, and give way only while a crumb name
  would still be cut, in five steps (`header[data-tight]`, set by chrome.js `fitRow`): 1 the GPU chip's where word (a
  compile-only chip's name), 2 also the Tooltips pill's state word, 3 also "new kernel" beside its +, 4 also the
  pill's name, 5 also the brand's name, the last to go. The two-row header starts at step 2, since its GPU chip is on
  the second row. A phone keeps its own words: the pill reads "Tips", and under 440 px the brand is its mark alone.
  The setting Diff on write is not a header control:
  it is the first item of the compare chip's menu (`menuHtml` in statepair.js), because a header tick was too
  prominent for it.
  Compact headers use smaller gaps and separator margins, and below 900 px the brand and Tips
  use less padding, so the complete proof slot leaves every control reachable at larger text sizes.
  From 1920 px, the proof badge shows the word `identical` beside the check mark.
  Titles and labels stay.
  A serve whose status names no
  execution block (`GPU unavailable`) still shows the `#edHint` row when the
  status probe answers, moving the editor down one hint row, once, while the
  page loads, and nothing moves after the load in that state.
  Reserving the row for everyone would cost every GPU user a blank line, so it is
  not reserved. A plain missing GPU shows no row (the chip
  says it).
- **Tokens only.** Colours come from `theme.css` tokens and `color-mix`
  tints, and no hex. Form
  controls use `--control-font-size` ([SETTINGS.md](SETTINGS.md)).
- **State is a dot or a thin rail in the token colour**, never a filled
  slab: ok/warn/bad dots on the GPU chip, the build status, the reference
  verdict; a 2 px accent rail on each pane frame.

- **Icons say what they are.** Header controls keep an accessible name at every width.
- **A hit area is 24 px.** Header, pane-bar, source-header and source
  status-bar controls can be hit over 24 px on both axes, by padding, a
  24 px label around a checkbox, or a transparent `::after` (the status bar's
  reaches 8 px up, into the editor). The drawing never grows. The source
  header's capsules (`#edLoop`, `#srcHeatCtl`) draw their outline as a ring
  (`box-shadow`), not a border, so their parts fill the whole 24 px.
- **Chrome text has a floor.** A scaled chrome font size is
  `max(min(Npx, var(--chrome-floor, 10px)), calc(Npx * var(--chrome-scale, 1)))`:
  it never drops under 10 px (`--chrome-floor`, theme.css), or under its own
  design size when that is smaller, and is never raised above its design
  size. Only a chrome scale under 100 % changes: the compact preset, which
  `auto` picks under 1400 px wide, read 9.45-9.9 px before. The floor bounds
  the chrome scale knob, never the UI scale: settings.js sets
  `--chrome-floor` to 10 px times `ui.scale`, and the box scale scales the
  `Npx` cap, so 50 % is half of every chrome size ([SETTINGS.md](SETTINGS.md) "One scale").
  Every chrome size in the stylesheets is written in that form, and a new one
  must be too.
- **Saved layouts read as words.** The built-in layout is "Source + SASS"
  ("Source + SASS + PTX" is retired; older profiles keep the names they
  stored); a chip is a solid pill with a layout icon, and its title says
  which panes it opens on top and which below ("Top: Source and SASS.
  Bottom: closed."). A built-in fits the window it is restored in
  ([LAYOUT_DEFAULTS.md](LAYOUT_DEFAULTS.md) "Built-in layouts and pane floors").
- **The GPU popover** wraps its status line and shows the queue only while the
  viewer has a job in it (an idle serve read "1 running · 1 waiting" to
  someone who had started nothing); a pending warm answer reads "checking…".
  Its keep-warm choice (`#bndKeepWarm`) is Settings › Server's Keep GPU warm,
  one row under the GPU it applies to, its idle cost per minute on hover; the
  warm row reads warm, cold, or "no free L4 yet" (a run waits and no container
  is up) at a glance ([SETTINGS.md](SETTINGS.md) "GPU keep-warm"), and the cost line names the
  window as the choice does ("5 min"). Where the serve lets the viewer read the window but not change it (a
  signed-up person on a shared serve), the row shows the window and its cost line as text (`#bndKeepWarmFixed`), and
  the warm row's "pool N" mark is a word, not a button. With Your Modal GPU on, the same rows are the person's own
  KernelBox's (see "Runs on" below).
- **Stop** (`#bndWarmStop`, boundary.js `warmRowHtml`) stops the chosen pool's warm containers now, because a warm
  Modal worker bills every second it is up. It shows at the right of the warm row only while the row reads warm,
  warming or "no free L4 yet", never on the box's own GPU ("always warm") or a single-use pool. On the Included GPU
  it is offered by `GET /api/gpu_warm`'s `stop` block (`{offered, force, why}`; an older serve sends none and its
  row has no Stop) and sends `POST /api/gpu_warm_stop {force}`; under Your Modal GPU it is the person's own
  KernelBox's `stop_warm` action (kboxlink.js `gpuStopWarm`), and an install whose status lists no `stop_warm` draws
  Stop disabled with "Your KernelBox needs an update to stop a warm GPU." under it. A not-offered stop is drawn
  disabled with its `why` on its hover and under it. A press sends a plain stop. A pool with runs on it or waiting
  for it refuses that (`pool_busy`): where the viewer may cut them (the owner, `force: true`, or the person on their
  own GPU) one confirm in the row asks "Stop it and cut 2 runs?" ("2 of your runs" on Your Modal GPU) with Stop, in
  the danger tone, and Cancel, which ignore a press for 500 ms as the workspace free's do; its Stop sends the stop
  again with force. Anyone else reads why, in the page's words: "You can stop the Included GPU only while nothing
  runs or waits on it." The confirm's N can count warm-ups that are not runs.
  While the stop is out, and after it until the stop settles, the state reads "stopping…" with
  its clock and Stop takes no press; the pool is read at once and then every 3 s meanwhile. A stop settles when a
  status read shows no container, or 30 s after it (a warm container was gone about 8 s after a stop in the one real
  measurement). A stop another tab or person asked reads the same from the pool's `stop_at`, which is only the time
  of the last stop and is echoed for minutes, so once that stop has settled the same `stop_at` never reads
  "stopping…" again, and a container a later run warms is offered Stop. A stop whose reply lists runs it could not
  stop (`not_stopped`) leaves the pool up for them, so it never reads "stopping…": its note says so, in the warning
  tone. After a stop the line under the row says the reply's `note` whole, which never promises that nothing starts
  later (Modal may still boot a container for an input it held, which runs nothing and exits within seconds). The
  note, a refusal and the confirm share that line, which keeps three lines' room from the first frame, enough for
  KernelBox's one-sentence note at the popover's width, and Stop keeps its place, unseen, while the pool is cold, so
  nothing in the popover moves when any of them comes or goes. All of it is forgotten when the popover closes. Stop keeps the focus across
  the 3 s redraws (`writeLive`), and so does the confirm's Cancel, which takes it when the confirm opens.
- **The build loop** reads aloud where there is room: "auto ◯ 0.5 s build
  only" (`.ed-loop-cap`, 1800 px and up); the capsule's title and
  aria-label say it always. An automatic build goes exactly the idle delay
  after the last edit, on any GPU and whatever step follows it, and the
  delay is at least 0.2 s: the setting refuses less and `liveedit.js`
  `autoDelayMs` raises a lower value to 0.2 s. The minimum used to be 0.5 s
  and the default 1 s, and that delay was 1,015 ms of a measured 2,500 ms
  inline SASS edit.

The scale: 24 px controls, 26 px header chips, 6 px control radius, 10 px
popover radius, chrome text `calc(11..12px * var(--chrome-scale))`.
`chrome.css` defines a few derived tokens (`--ch-hover`, `--ch-line`,
`--ch-soft`, `--ch-pop-line`, `--ch-shadow`), redefined for the light theme.

## Icons: `KIcons`

```js
KIcons.svg("gear")                // '<svg class="ki ki-gear" …>' (16 px)
KIcons.svg("close", {size: 12})   // any size; {cls, stroke} too
KIcons.el("pin")                  // an SVGElement
KIcons.names()                    // every name
```

24-unit stroke icons in `currentColor` (most are Lucide's drawings; the
license is in `icons.js`). They are `aria-hidden`: the button carries the
accessible name. For a face another module rewrites with `textContent` (the
launch verbs), `icons.js` also defines one CSS variable per
icon, `--ki-<name>`, a mask image: `::before { background: currentColor;
mask: var(--ki-play) center / contain no-repeat }`.

Add an icon by adding one entry to `P` in `icons.js`; do not inline SVG
paths elsewhere.

## Popovers: `KChrome.pop`

```js
const p = KChrome.pop(button, popEl, {align: "end" | "start", focus: "#first", onOpen, onClose});
p.open(); p.close(); p.toggle(); p.isOpen(); p.place();
KChrome.closeAll();
```

A click on the button toggles. A press outside, or Esc, closes and returns
focus to the button. A Tab from inside that takes the focus out of the
popover and its button closes it too, so it never stays open behind the
focus, but a dialog that takes the focus (the palette) leaves it open. One
open at a time. The popover is placed under its
button by `Panes.placePop`, so no header or pane clips it, and re-placed on
resize. Opened from the keyboard, it focuses its first control (or
`focus`). `aria-expanded`/`aria-controls` are kept on the button. Menus
(`.ks-menu`, `role="menu"`) get arrow/Home/End keys from
`KChrome.menuKeys(menu)`. A menu that sits at the page's end rather than
beside its button passes that button and a close function too,
`KChrome.menuKeys(menu, button, close)`. When a repaint can replace the
button while the menu is open, `button` is a function that returns the
button on the page now, so the focus never goes to a detached node. Both
header menus (steps and compare) pass one. Then Tab past its last control
goes on to the first control after the button, Shift+Tab past its first
goes back to the button, and the menu closes, so the keyboard never falls
to `<body>`. The popover's markup is `.ks-pop` (plus
`.ks-menu` for a list of `.ks-mi` rows).

## Open lists hold repaints: `KHold`

```js
if (window.KHold && KHold.defer(root /* or [root, ...] */, "key", paint)) return;
```

A repaint that replaces, re-fills, disables or re-values a `<select>` while
its list is open closes the list and drops the pick: every browser closes
it when the element goes, Chrome when it is disabled, Chrome on macOS (a
native menu) on any change to its options, so to the person the drop-down
just closes without changing the option. A painter that runs on a timer, a probe or an event asks `KHold.defer` first:
with an open list inside `root` (`:open`; a browser without it counts a
focused select pressed or keyed until a pick, Escape, Enter, Tab or a
pointer move over the page) it keeps the newest paint per key and runs it
once the list closes. The painters that ask: the GPU popover (`boundary.js renderCtl`, a
probe landing), the CompileIQ card (`compileiq.js` paint and its recent
campaigns list), the launch panel (`launchpaint.js` paint: the Warp
timeline form, on every status event, build and probe) and the Overview's
save line (`outputpane_insass.js paintH5Save`, whose options name what the
plan resolves to). A paint the user's own pick causes runs after the list
closed, so it is never held.

## Dialogs: focus and Tab (`chrome.js`)

Every modal `<dialog>` on the page gets two behaviours from one wrapper of
`showModal`, so no dialog repeats them: Tab and Shift+Tab wrap inside it
(code editors inside a dialog and a nested modal keep their own Tab), and on
close focus returns to whatever held it when the dialog opened, unless the
close put focus somewhere on purpose. The Help menu's rows close the menu
with focus on the `?` button first, so a dialog they open has a real opener.
A dialog opened with nothing focused (the first-run Welcome, Ctrl+K from
`<body>`) has no opener: focus stays on `<body>` and the next Tab starts at
the top, where the first stop is the skip link `#ksSkip` ("Skip to the
panes"; a button, because a `#hash` link would reach the page's own hash
routing). It focuses `main#ksMain`.

## Floating boxes: `KChrome.float`

```js
const f = KChrome.float(el, {handle, grip, setting, start: (size) => ({left, top}),
                             margin: 8, minVisible: 160, maxHeight, onMove});
f.place(); f.fit(); f.keepAt(ctrl, y0); f.moveTo(left, top); f.reset(); f.pos(); f.stored(); f.destroy();
KChrome.copyText(text, button);
```

A box the user moves: the SASS pane's source stack
([SASS_PROVENANCE.md](SASS_PROVENANCE.md)); the Timeline's pinned tips can
adopt it. `el` is `position: fixed`.

- **Handle.** The bar (`handle`) drags the box (`cursor: move`). Buttons,
  links and fields on it are not handles. Pointer events with capture, so
  mouse, touch and pen all work and a release outside the window still ends
  the drag. A press that moves less than 3 px is a click, not a move.
- **Grip.** A focusable element on the bar (`tabindex=0`, `role=button`,
  an aria-label that names its keys): the arrow keys move the box 16 px,
  Shift+arrows 64 px, and Home puts it back at its start spot. A
  double-click on the bar is Home too. The keys never reach the box's own
  key handler.
- **Always fully on screen.** `left` stays in `[m, innerWidth − m − width]`
  and `top` in `[m, innerHeight − m − minVisible]`; the height is capped at
  `innerHeight − m − top` and longer content scrolls inside. The same clamp
  runs during a drag, on every placement and on a window resize, so a box
  can never be dragged out of reach. `width` is the box's own, measured at
  the left margin: a `width: auto` box shrinks to fit what is left right of
  its left edge, and measured where it stands at the right edge it would
  stay squeezed. A box wider than the window less both margins needs a
  `max-width`.
- **A resize keeps the spot.** The box stays where it was put (by the user,
  `place()`, `moveTo` or `keepAt`), clamped to the smaller window, and goes
  back there when the window grows. Only Home, a double-click, `reset()` or
  a new `place()` go back to the start spot.
- **Remembered.** With `setting` (a hidden `json` KSettings record, such as
  `sass.stackPos`), the end of a drag or a grip move writes `{left, top}` and
  `place()` starts there. Only the user's own moves write it: `moveTo`,
  `keepAt`, the clamps and resizes never do. Home, a double-click and a
  settings reset forget it; a reset while the box is open moves it at once.
  A window too small for the spot clamps the box without writing it.
- **Start spot.** `start(size)` answers where the box goes when nothing is
  stored; it is asked with the box's natural size.
- **The anchor rule, `keepAt(ctrl, y0)`.** After the content changed, it
  puts `ctrl` back at screen `y0`, so the control a pointer just pressed
  stays under the pointer. Something added above the control moves the box
  up (at the top margin, the inner scroll takes the rest); something above
  it that went away first gives back inner scroll, then moves the box down.
  It returns the drift in px (+ = lower), non-zero only when box and scroll
  are both at a limit, and never leaves the control under a sticky handle
  or past the bottom edge.
- **`onMove(how, pos)`** runs after a move the user made: `drag`, `keys` or
  `reset`.
- **Copy.** `KChrome.copyText(text, button)` writes the clipboard (a hidden
  textarea when the page may not use it) and says `copied` or `failed` on the
  button for 1.4 s. The button keeps its width (`.ss-copy` reserves the
  longer word) and its focus.

Styles: `.kf-float`, `.kf-handle` (`cursor: move`, no text selection,
`touch-action: pinch-zoom`, so one finger drags it and two still zoom the
page), `.kf-grip`, `.kf-drag` while dragging, and
`.kf-copied` / `.kf-copyfail` on a copy button (`chrome.css`).

## The header

Left: the brand, then the **Tooltips switch** (`#ksTipsBtn`, first after the
brand; its face shows the mode, and a click opens the Tooltips box `#ksTipsBox` under it with every
tooltip setting, [SETTINGS.md](SETTINGS.md) "Tooltips on/off"), then the
subject. Its first segment is the kernel search (`#ksPickBtn`, the
magnifier and the project's name in one box, or "Search" with no kernel
open; picker.js opens its panel, [CATALOG.md](CATALOG.md)), then the breadcrumb's
other segments (`breadcrumb.js`, muted segment
labels and `›` separators; below 1500 px the labels drop, the separators
stay; a segment with no list behind it is inert and drawn muted, and the
version segment reads its menu's current row, the working state that the
steps menu marks too (`AppLive.workingState`) or the version looked at, and
follows it when the working state settles (`kscope:working`, or the serve's
answer to which state is working). Its one form is that short name
(`v_2b4f`), because it names the state on screen as the steps menu, History
and B do, where a count says only how many exist. Until the serve has said
which state is working it shows a dash at first and the name it last showed
for the same file and the same view (the working copy, or the saved version
looked at) after that, never a count for a moment and never the other view's
name. A read that fails is asked again (`TRUE_WORKING_TRIES`, every 3 s), and
until the last try the answer counts as still on its way; when the last try fails the crumb paints again. A new
working state starts over with all its tries, and a read it made stale is ignored, so its failure cannot end the
newer read's wait. With no current row once that is
known it reads an asserted version, else `N saved`, a dash only when there
is none), the steps nav and the compare controls (statebar.js, statepair.js), each one capsule in the chips' look,
the compare's tick drawn rather than the browser's checkbox, **+ new kernel**
(`#ksNewBtn`, catalog.js, [CATALOG.md](CATALOG.md); right of the version, left of the
green tick), and the proof badge `#equiv`. The badge's face is one short word, and its tip,
after its own sentence, holds the build's facts whatever the verdict: the build line and what it means, the split
search's trial compiles and the background search's state, and the attribution (`renderProofTip` in app_sass.js).
The badge takes the focus, so the tip shows
from the keyboard too. A kernel, target or project picked in search, a breadcrumb menu, the native kernel and
function selects or the command palette scrolls Source to that kernel's `__global__` declaration once it paints
([SOURCE_IDE.md](SOURCE_IDE.md) "Jump to a kernel's declaration"); a version pick does not. A click anywhere on a breadcrumb menu's
row picks it as a click on its name does, its face and info words included, because the whole row lights under the
pointer; only a row's own button, a version's [preview], keeps its own action. Search is the crumb's own first segment
(`#ksPickBtn`): the magnifier and the project's name in one box, which opens the kernel search ([CATALOG.md](CATALOG.md)). The
right cluster holds the **UI scale** once (`#hdrSize`, uisize.js: `− 100% +`,
no word, so its face is the same at every width and value; the group label
and titles say "UI scale"), pinned to the top-right corner out of
the flex flow (the header keeps its measured width and a 4 px gap free on the right), outside
the UI scale, so − and + never move under the pointer,
even when a step crosses the two-row break. Its reset ↺ shows only away from 100 %, outside the
box on its left, so the box hugs − 100% + with no blank slot after +. Right,
the session, from the GPU chip on (its `margin-left: auto`, or the reference
chip's while the GPU chip is empty and hidden, before its first status read answers or after it failed):

| Item | Id | Opens |
|---|---|---|
| GPU chip | `#bndChip` in `#bndChipHost` | `#bndPop`: probe verdict + re-probe (`#bndReprobe`), Runs on (`#bndRunsOn`, one choice per line: "Included GPU" `#bndRunsServer` (the GPU the serve's owner provides; its name is kboxlink.js `INCLUDED_GPU`, which every page text that names it reads), "Your Modal GPU" `#bndRunsOwn` only where the serve relays, and "Compile only" `#bndRunsCompile`, which shows the arch list `#bndCoArch` in place of the GPU list; a refused choice says why in `#bndRunsNote`), where (`#bndWhere`, hidden under Your Modal GPU) and default GPU (`#gpuDefault`, or the one GPU as text, `#gpuOnly`) selectors, the keep-warm choice (`#bndKeepWarm`), the shared GPU's queue, warm or cold, the operator hint (folded under one "why" line, because it names env vars and setup steps), "Server settings…"; under those controls, one info line (`#bndPopSass`, "SASS sm_89 · next build sm_100a"; below them so it never moves the control that showed it) only while the SASS on screen is for another arch than the next build (`Boundary.nextBuild`) |
| workspace data | `#wsChip` in `#wsHost`; behind the door it folds into the account box | `#wsPop`: how long the work is kept, what counts toward the limit and what goes first when it is full (a person's), or that the shared workspace is kept until deleted, the Keep previous H5 rule, and the data by kind (`#wsPopRows`). The account box's Breakdown opens it under the account button |
| reference chip | `#refChip` | `#refPop`: what is pinned (and the function, when another kernel's is), pin this version, compare vs ref, unpin, the last compare's verdict, and "Pin another kernel" (`#refOther`: project, target and kernel function selects, opening on the kernel on screen's own project and target, and Pin) |
| account (behind the door only) | `#ksAcctBtn` in `#ksAcct`: the person icon and the name signed in here (signout.js), the icon alone on a phone | `#ksAcctPop` (account.js): who is signed in; the storage with Breakdown; setting a username and password (keeping a temporary account, the owner's change of theirs); a person's invites; Reset my data; Delete my account and Log out, which open the Log out dialog (signout.js); and a link to the door's account page, whose own requests the box sends |
| command palette key | `#ksCmdkBtn` | `KCmdk.open()`; shown only when `window.KCmdk` exists (cmdk.js) |
| help | `#ksHelpBtn` (a bold `?` in a ring, `.hdr-q`; the "what's new" dot sits off the glyph's corner) | `#ksHelpMenu`: Guide, Compare versions, Command palette (with KCmdk), Keyboard shortcuts, Editor commands (F1). The "Basic help tips" switch is in the Tooltips box. **Owner console** (`#ksHelpConsole`, `/_kg/console` under the door's root, new tab) shows only to the deployment's owner: see "The owner-console link" below |
| settings | `#ksSettingsBtn` | the settings dialog |

The GPU chip's face is a state dot (ok/warn/bad/off), the GPU runs go to
and where they go ("B300 · cloud"); after a failed first status read it is dormant.
A local boundary's GPU shows under the driver's name for the board, because the
catalog label is only the row its arch matched (an RTX 5070 is the RTX-PRO-6000
row). The catalog carries that name in the board's rows, as `facts.device_name`
or, on the row it makes for a board it lacks, `display_name`. Every place the page
names a GPU (the chip and its hover, the popover, Settings, the New dialog, the
SASS chip's hover, a run select, the arch offer) reads it through boundary.js
`gpuName`, and requests still send and store the label. A local server whose GPU
probe failed (`local_probe_error`) shows "no GPU found" rather than a catalog guess.
When one GPU is all a run can go to and builds resolve to it (boundary.js
`onlyGpu`, which reads the same pick as `buildGpu`), the chip adds its arch
("RTX 5070 · sm_120a"; a local backend names no where on the face, because the board's
name already says it, and its hover says "backend: local (server GPU)") and the popover shows the name, arch and any
Modal price as text (`#gpuOnly`) in place of `#gpuDefault`.
**Runs on** (`#bndRunsOn`, boundary.js `paintRunsOn`) sits under the verdict and above the rows it changes, so
choosing never moves the button that was clicked. Its two buttons are as wide as their words, with
`aria-pressed` on the chosen one, and it shows only where the status has `serve_mode.own_gpu`. A switch forgets
the old boundary as a where switch does. With Your Modal GPU on, the face reads "RTX-PRO-6000 · yours", the
verdict is the person's KernelBox's (an error row from kboxlink.js `errorRow` under it, with its buttons), the
GPU list is their KernelBox's catalog (on a pinned serve, only the types that load its build), and `#bndWhere`
stays hidden. The popover keeps the server path's rows, drawn by the same functions from the person's own
KernelBox (kboxlink.js `gpuState`, from its signed `/page/v1/gpu` route): keep-warm (`#bndKeepWarm`) for the
chosen GPU's pool, with the same choices and cost line priced from their catalog ("default (5 s)" is their
KernelBox's own deploy window), where a refused change says why in room the line keeps for it; the warm row, which
says "unknown" for a pool the last status left out and also names their other pools still up ("· H100: keep-warm
10 min"); one spend line ("0.25 of 5 USD today") with **Limit and disconnect…**; and the queue last, always shown
because every row is theirs, so a row says "run" and never whose, each with Cancel, and "checking…" until it is read
again after the popover opens. While the popover is open they are asked at the server path's pace, the queue every
3 s and the rest every 20 s, never while the last read of the same kind is still out, and the block is rewritten
only when it changed, so focus stays. A KernelBox from before the route shows the warm row, the queue and the
window it reports read-only, and keep-warm says "Your KernelBox needs an update to change this." beside the head's
update button. **Limit and disconnect…** opens the connected state, which also sets the daily limit (a number field
with **Set**, up to the ceiling the install script set, which a line under the limit names, `#kbxCeilLine`; past it, a link at the end of the refusal to the script with a
higher limit), and **Stop everything and disconnect** there first stops everything on that KernelBox, then says
only what the stop's reply says it did, and keeps the link while a keep-warm stayed on. After a reload
the chip says "probing…" until the stored link is read, then paints its final face once. Choosing Your Modal GPU
in a browser that isn't connected opens the setup dialog (`#kbxDlg`, kboxlink.js), whose three steps each keep
room for their check and their error line. While Your Modal GPU is on, a GPU op the serve doesn't relay (a
reference compare, CompileIQ) is refused in the page (kssession.js `gpuWork`) with **Use the Included GPU**,
never sent to the Included GPU. On the Included GPU, a linked browser sends its KernelBox nothing.
A where switch (`#bndWhere`, the settings dialog, another session) drops
everything the old boundary said at once (boundary.js `forgetBoundary`):
the chip and the popover read "probing <name>…", the GPU list holds only
the saved default marked "asking the server…", and the queue and warm rows
are asked again. A queue or warm reply names its `boundary`; one about
another boundary shows as not known, so "warm" never shows the old server's
answer.
The workspace data item (`wsdata.js`) says how much data the workspace holds. A
person's reads its usage in GiB against the limit ("0.4 of 1 GiB", "<0.1 of 1
GiB" under 0.05, whole numbers from 10 GiB, the limit at its real value such as
"10.5 GiB", and "300 of 512 MiB" for a limit under one GiB); the shared
workspace (the owner's, or a serve with no people) and a person's with no limit
read only the size ("149 MiB", "12.3 GiB"). The exact MiB is in the popover. It
reads GET /api/status `workspace`, decides person or shared from its `policy`
alone, writes its own words (never the block's `line` or `age_s`), and shows
nothing where the block or its `usage_bytes` key is missing. A full
workspace's face takes the bad colour, and its popover says so first.
Its face is words only, with no chevron, so it takes as little of the crumb's
room as it can. It sits right of the GPU chip, so a GPU face that changes width moves nothing,
and it shares one grid cell with a hidden copy of the widest face its limit
can show (`.ws-room`), so a moving usage never changes its width. The item is
drawn once without holding the page: the serve stamps the shell with
`<html data-kg-workspace>` ("personal:1024", "personal:" for no limit,
"shared:gg" for a shared workspace whose size has two whole GiB digits, or
"shared" before its first walk), and the item's slot is reserved, unseen, from
the first paint at that room. A shared workspace keeps only the widest face of
its size's magnitude ("000 MiB", "0.0 GiB", "00.0 GiB", "000.0 GiB" or
"000.0 TiB"), so its room hugs its face. The slot never narrows while the page
is open, and widens only when the size grows a magnitude. While `usage_bytes` is null (the serve's first walk of the
workspace has not ended), and until the status answers, the slot stays unseen,
and the number lands in it without a move. A shell with no stamp (an older
serve) reserves nothing. The item re-reads the status in one loop, one read at
a time: every two minutes, and while the usage is unknown after 10, 20, 40 s
and so on, never while the tab is hidden and not at all with no item. The
item asks the op `workspace_usage` when the pointer or the focus reaches it,
and its popover asks again on an open more than 10 s after the last answer
(15 s at most, forgotten when it closes). The popover draws the five parts
(builds, GPU results, plan inputs, sources and notes, caches), each with
what it is in a few words, its size and how much of it the free below would
free, then the total and the largest kernels and projects. Every row is
drawn with its labels while the answer is on its way, and the number of
owner rows comes from the last answer, so filling them moves nothing; a
serve that does not offer the op shows the popover without the rows. Under
the rows, "Removed automatically" shows the workspace rules' last pass
(the answer's `rules` block): per part,
caches, build leftovers and plan inputs, what the next pass removes and at
what time, what falls due over the next 7 days, the days each rule waits,
what is never removed and, in report-only mode, that nothing is removed until
the rules are switched on, but for the plan inputs a Run draws again while
`plan_inputs` is on, or why the serve forced report-only mode. After a pass in mode on, the next pass's column
shows what is still due, and a note what the pass removed; in mode off it says
the rules are off; before the first pass it shows nothing. Under
that one control frees old data: "Free data older than [7] days", a
small number field this viewer's browser remembers, and a button whose words
are what it would free ("Free 4.3 GiB", off at "Nothing to free"). The size
comes from a dry run of the op `workspace_free` (`{older_than_days: N,
dry_run: true}`) asked when the pointer reaches the item, when the popover
opens and a moment after N changes, and the "Can free" column shows that dry
run's bytes per part. Until N's own dry run lands the button keeps the last
words it had and is off. The button keeps the room of its widest words
("Free 000.0 GiB", "Nothing to free") from the first frame, laid out with no
height under its face as `.ws-room` keeps the item's, and the days field is
4ch wide with its number centred. A press turns the row into one confirmation
in the page, "Delete 4.3 GiB? [Delete] [Cancel]", short so it fits a 701 px
window, never a browser dialog ("Delete 4.3 GiB in 3 workspaces?" when the
owner's free covers several). Delete, in the theme's danger tone, and Cancel,
which hugs its word, ignore a press for 500 ms, so the second click of a double
click neither deletes nor cancels. While it is up the status line under the
row says "Older than 7 days. This cannot be undone." Delete runs the free, that
line says what it freed ("Freed 4.1 GiB from 6,631 runs, 771 traces and
caches. 1.2 GiB in use stayed.", naming only what went, with comparisons and
failed runs counted as runs), and the breakdown the op measured after is drawn
in place. The free takes a plan input only through the optional seed line
below, ticked by default, so the "Plan inputs" row's "Can free" is blank while that line is
unticked. The line wraps in two lines' room kept from the first frame and shows
whole, an error included, so a longer line moves only what is under it. While a
dry run's answer says a free runs in the serve (`free_running`), the line says
"A free of old data is running. These sizes are what is left so far. Open this
again after it ends to see what is left.", and the button reads "Freeing", off,
with a title saying to open the popover again after it ends. Under it, one line per kind (`#wsFreeKinds`,
from the answer's `kinds` and `kept`, serve/space.py:KINDS and KEPT_WHY) says
what the dry run would take or the free took ("Old versions  frees 2.0 GiB",
"keeps 1.0 GiB a head names, 3 MiB the only copy of a source"), largest reason
first. The two optional lines are boxes to tick: "Run .h5 files only a bench
ledger names", ticked by default, and "Plan inputs a Run draws again from their
seeds in seconds", also ticked by default (`LINES` in `serve/space.py`), each with the
bytes it takes when ticked, and under a ticked one what keeps its bytes anyway
("keeps 7 MiB a plan's code reads files"). A tick asks the dry run again, and the request
names the lines that are on (`lines`). Under them one plain sentence says what
goes and what stays: "This deletes runs, timings, traces and NCU reports, old
versions nothing keeps, CUDA build leftovers, caches and folders no kernel
claims, which the next build or run makes again or nothing names. Imported
kernels (Triton, uploaded cubins) keep their PTX and SASS, because nothing here
can rebuild them. Sources and plans stay, and so do a kernel's notes, saved
data and plan inputs (unless their box is ticked), as a folder no kernel claims
does unless it holds only build leftovers and caches, and the versions and runs a head, a
verdict, a bookmark or a plan keeps, as the lines above say." The Builds row
reads "SASS maps, cubins and CUDA build leftovers". It names both sides of the
build rule: a CUDA kernel's build leftovers go because the serve compiles it
again, and an imported kernel keeps its PTX and SASS because nothing here can
make them again. At the root of personal workspaces the owner's free reaches
the workspace of every person whose serve is running too: "Can free" shows the root's own bytes beside its
sizes, the button the total across workspaces, the question names every
workspace it reaches ("Delete 9.1 GiB in 4 workspaces?", with a line under it
for those whose size the dry run could not measure, and one saying how many
workspaces were not running, so their old data stays), and the summary says in
how many ("Freed 9.1 GiB in 4 workspaces from ...") and how many did not answer
or were not reached. The row is made
once and filled in place, so nothing moves.
The reference chip is hidden until a subject loads; its face lights once a
reference is pinned, its pin pulses while a compare runs (the compare's clock
is in the compare strip and the Execution pane), and the last verdict colours
the pin, so the chip never changes width. The GPU chip is as wide as its
words and carries no clock, because the popover's title has the probe's clock.
A probe that cannot wear its answer's face reads "probing…" and a kept face
keeps its words, both with a pulsing dot. A re-probe of a connected GPU
changes nothing on the chip. The proof badge is as
wide as its words too, and the room for its widest face ("verifying…" and its
clock) is kept on its right by a hidden copy of that badge (`app_load.js`
`EQ_ROOM`). In the narrow two-row header (up to 900 px at 100 %) the first row
belongs to the crumb's names, so that room keeps the old 16ch budget and a
wider face is cut in it. On the two-row header's session row a boundary's name
is cut after 6ch (the hover names it whole). Every progress clock's reading
starts right after its words (`busy.css`), so the room kept for a longer
reading is space after it. The busy chip's clock keeps no such room, because
the chip is the bar's last item, so a longer reading moves only its "+N".
The palette key reads
"Ctrl K" ("⌘ K" on a Mac).

Visual order is set in `chrome.css` (`order`), so modules may append their
item anywhere inside `<header>`.

## What's new

`whatsnew.js` (`window.KWhatsNew`) keeps this release's list: one row per
new feature, a sentence, and **Show me**, which closes the list and opens
the feature itself (the palette, the heat colours, a pane's drawer, the watch
popover, New kernel, the compiler tab, the kernel search, the `?` menu, the
settings). The help menu's **What's new** row opens it, and so does the
palette. Until it has been opened once for the release
(`localStorage["ks:whatsnew:seen"]`), the help button and that row wear an
accent dot; nothing opens by itself. A feature the page lacks (a static
host has no catalog) keeps its row with a disabled button. A new release
edits `RELEASE` and `ITEMS` in the module; a second release on the same day
bumps the `SEEN` suffix instead, so the dot comes back.

## About

`aboutbox.js` (`window.KAbout`) says exactly which build is running. The help
menu's **About CUDA Explorer** row opens a small dialog, and so does the palette
(`help:about`). Its heading and the owner's own text above the facts are the
`# About` of `webui/first_words.md` ([FIRST_WORDS.md](FIRST_WORDS.md)). It shows
the status op's `build` block
(`lineinfo_split/build_info.py`, schema `lineinfo-split/build@1`), which MCP
`status {full: true}` also returns, so an agent sees the same facts. The slim
`status` keeps its 3 KB budget with a short form: whether the build is
stamped, the short commit, release, host and deploy time, a count of
malformed stamps, kerneltools only when it is not this build's own copy (or
not found), and the KernelBox server once a probe has named it. The dialog
shows:

- the commit, short, linked to the repo when the deploy named it, with the
  full sha on hover;
- the release name, when the release runner gave one;
- when the build was made and when this deploy went live, in UTC, with the
  age on hover;
- the host the serve runs on (for example Modal);
- kerneltools' version, and whether it is this build's own copy;
- the GPU boundary's KernelBox server, as its last probe named itself (never
  fetched for the dialog).

The page and the serve compute none of these, and nothing reads git at
runtime: a release tree or an image may have no `.git`, and a checkout's HEAD
can move under a running serve. The deploy sets them as environment
variables, read on every status call:

| Variable | Meaning | Set by |
|---|---|---|
| `KSCOPE_RELEASE_SHA` | the 40-hex commit the serve's code was built from | the build: the build box's `release-deploy.sh`, the Modal studio image |
| `KSCOPE_RELEASE_NAME` | the release's name, such as `H` (`[A-Za-z0-9._-]{1,32}`) | the deploy, from the release runner's `RELEASE_NAME` |
| `KSCOPE_BUILT_AT` | when the build was made, `YYYY-MM-DDTHH:MM:SSZ` | the build |
| `KSCOPE_REPO_URL` | the repo's https page, for the commit link | the build, when its remote is a plain https or GitHub URL |
| `KSCOPE_DEPLOYED_AT` | when this deploy went live, `YYYY-MM-DDTHH:MM:SSZ` | the deploy itself, at the switch, never the build |
| `KSCOPE_DEPLOY_HOST` | `modal` or the box's host name | the deploy |

With no `KSCOPE_RELEASE_SHA` the dialog says once, in plain words, that the
build is not stamped, and the note's hover names the variable (the block's `why_env`). A variable that is
set but malformed is named under the facts and never shown, so the dialog
cannot pass off a wrong value. **Copy** puts the facts on the clipboard as
plain lines, for a bug report.

## SASS footer and register view

The SASS pane ends in a sticky footer (`#sassFoot`). The listing reserves
its height (`--sfh` on `#sassPane`, kept by a ResizeObserver in
sassflow.js), so the last row scrolls clear of it. It holds:

- `#sassFootSrc` (app.js): the SASS count of the hovered or selected row,
  sub-expression or line, `7 line · 5 op` (its line first, then its
  sub-expression; one figure, `12 SASS`, when both are the same rows), then
  the source stack button (`#sfStack`, with the row's stack depth) that
  opens the source stack box (a floating box, above). The counts and the
  box are defined in [SASS_PROVENANCE.md](SASS_PROVENANCE.md). A pin icon
  shows while a selection freezes it; its slot is always reserved.

  The column has one width per function: `--sf-w` on `#sassFoot` is the
  widest face the function can make, in characters, set when the listing
  renders and never on a hover, so the register view beside it never
  moves. The column is that many `ch` plus 64 px for the pin and the
  button, clamped to 17-32 ch. A face that still does not fit (the 32 ch
  cap, or a width a test forces) first drops its `+M` parts
  (`.sf-tight`), except the `+M` beside a 0, which is all a call site
  has; CSS ellipsizes what remains. The tooltip always has every number.
- The register view (`#livebar`, sassflow.js) when `sass.regViewPos` is
  `footer`, the default. `top` moves the same element into `#regTop`, a
  full-width strip under the header that is hidden while it holds nothing.
  In the footer it scrolls sideways when narrower than its chips, with its
  controls pinned at its right edge; a footer too narrow for its title,
  its controls and room for the live count and a few chips (18ch, so a
  hover never moves the footer), or for the `regs` button, beside the
  provenance column gives them a line of their own (`.sf-wrap`,
  sassflow.js). A 473 px SASS pane then shows a row's chips whole rather
  than a sliver of them under the controls. A short pane (`sp-short-pane`,
  under 520 px tall) keeps no room for the chips, so the view stays beside
  the provenance column while its title and controls fit and the line goes
  to the listing's rows. That holds with the SM
  pipeline view open too, where both lines stick to the footer's bottom
  edge and the view's drawing takes the height that is left.
- `#lvShow` (`regs`), shown only while the register view is hidden. It is
  the way back wherever the view sits.
- `#sassFootRange` (sassrange.js), the range readout: with one row selected
  and another hovered, what the rows from the upper one to the lower one
  (both included) add up to, `#11 → #17 · 7 insns · 16 stall cy · SB
  waits 0 global load · 1 other`. Stall cycles are the control word's
  stall field (the ctrl column's `S`), summed; the tooltip says so, gives
  the issue-to-issue part (the last row's own stall comes after it) and
  says the field is a floor. SB waits are the wait-mask bits (`w`), each
  classed by the rows that armed its scoreboard (`flow.sb_deps`, program
  order): a global load is LDG, LD, LDGSTS or TMA (ktime/classes.py
  `global-load`); a wait no earlier row armed counts as other. With a bank
  answer on screen the tooltip adds the bank column's stall over the
  range. It lies over the register view's first line, right of
  `#sassFootSrc`, so nothing in the footer moves; it stays while the
  pointer is on the footer and goes when the pointer leaves the pane or
  the selection goes. The serve says each row's share (POST /api/sass_pane,
  `sassrange.py` `row_facts`, asked once per listing) and the page only
  adds them up, so a hover asks nothing. A listing over the serve's request
  limit reads `#11 → #17 · not summed:` and the reason.

The footer grows to at most 45% of the pane (the `all` grid can be large).
It hides while the SASS text editor is open.

The selected row (a row pin; a pinned register token selects the token)
carries the same source stack button at its right end (`.row-stack`,
app_lines.js `placeRowStack`): sticky, so a pane scrolled sideways keeps it in
view. No other row has one, nor a row with no lineinfo. Its depth digit is
CSS content, so a text selection over the rows copies no digit. It never
changes the row's height: it is at most the row's line box tall and its
negative block margins keep it out of the row's size, so a click that
selects a row moves nothing below it, at any text size or line height.

**`sass-row-hover`.** One read-only signal for anything that follows the
hovered and the selected SASS row (the range readout; the SM Latency Model (1 Warp)
panel). On `document`, `CustomEvent("sass-row-hover", {detail: {row,
listing, selected}})`: `row` is the hovered instruction row's index into
`AppLive.sassRows()` (= `#sass .row[data-i]`), null off the rows or on a
label; `listing` is `"<kernel>/<function>#<n>"`, where `n` counts row-array
rebuilds (another function, a patch, a peek, the tail or plain-lineinfo
toggle); `selected` is the selected row's index (a pinned row or the row of
a pinned register token), or null. It fires only when one of the three
changes, once with `row: null` when a new listing renders, and keeps firing
while a selection freezes the pane's own hover highlights.

## Pane bar and frames

The pane bar holds the layout presets (dashed chips) and one pill per pane,
each with the pane's identity dot (`--pane-accent`), filled when the pane
is shown. The Workspace summary opens the layout menu.

The pills have an order of their own, which says nothing about where a pane is drawn: Execution,
Source, SASS, Diff, Editor, then every other pane as the lanes order them (`panes.js` `LIST_FIRST`, `pillOrdered`).
It is the default only. A pill dropped on the list saves the person's own order, which replaces it, and with
"Reorder tabs independently" off (`layout.pillCustom`) the pills follow the lanes. Nothing but a dropped pill saves
an order: switching the setting on again brings back the default, or the order the person dropped before, and a saved
order that names no pane of the page leaves the default in place. The command palette's pane rows read in the pills'
order (`Panes.paneList`).

A pane that is offered but cannot work yet marks its pill: `Panes.setPillNote(id, reason)`
draws it dashed and muted, makes the reason its hover text (an info tip, shown
with basic help tips off) and puts "needs setup" in its accessible name; `""`
clears it. The ISA Atlas pill uses it
while no SASS ISA Viewer base URL resolves (setting, gateway sibling, advertised
URL) and clears itself on `kscope:isa-base`. The pane still opens and explains.

**Advanced** lists Bindings, Split Source, SM Latency Timeline and History,
followed by a Project section that opens the Project pane. These panes use
`advanced: true`. A closed advanced pane has no tab. Its menu item
does what a tab click does (show/hide, move the maximise, or on a phone
switch the one pane shown). An open or maximised one gets its tab back, so it
can be found and closed where it is. The menu's face is "Advanced" alone;
its label carries the open count. Visibility, order and saved layouts are unchanged. The menu is a
`menu` of `menuitemcheckbox` rows: opening it focuses the first, the arrows
and Home/End move, Escape closes it back onto its summary.

While anything runs, the pane bar's room after its controls holds the busy
chip (`busy.js`, WEBUI_MAP.md "The busy indicator"): the stop ring, the op
and its seconds in `--busy`, the GPU-wait chip after them; a 3 px bar sweeps
along the window's top edge. A zero flex basis keeps the bar on one row and
the pills in place. The recordings and stale-values notes give up their spot
while the chip shows.
A narrow window's scrolling bar gives it only the room its pills leave (none:
the top bar and the tab title still say it); an open "run on…" list holds the
chip's repaints (`KHold`).

A pane frame's header: the grip (drag to move; click for the layout menu —
the one menu door, the old `⋮` summary is hidden), the title, then one of
two things. A pane with a toolbar (Source, SASS) has its row of controls and,
at the right end, one ⋯ button that opens the drawer, whose last button opens
the pane's settings section ([TOOLBAR.md](TOOLBAR.md)). Any other pane that
owns a settings section has a gear after its title. Then maximize/restore and
close as icon buttons with aria-labels. A 2 px rail in the pane's accent
tops the frame.

## The build loop

The source header's `#edLoop` is one inline capsule with no popup, which reads "toggle, after [N] s, [mode]": the auto-build
switch `#edAuto` (no word beside it: its title and aria-label say it), the
idle seconds `[N] s` (`#edAutoN`, dimmed while auto is off), then the step
after every clean automatic build, which runs only while auto is on
(`liveedit.js armedNow`): with auto off a build runs nothing
after it, and a press of a GPU verb still builds and runs that verb. A build
the person starts (Build, Ctrl/⌘+Enter) runs the step too only while the
select's last row, **also on manual builds** (`edit.thenManual`), is on, and still only while auto is on, so auto off runs nothing
after any build. An automatic build is one an idle timer, the file watch, the
pair loop or a build input's change starts (`fromAuto`, which
`livebuild.js buildOwned` records as the build's `auto`). `LiveEdit.armedMode(auto)` answers which step follows: the
launch tab and the import dialog ask for a Build press's (`false`), and the Overview, which keeps the last run on
screen while the build in flight has a run coming, asks for that build's own (no argument). The agent can set neither
`edit.then` nor `edit.thenManual`, because what runs on the GPU is the person's choice. A switch to another GPU of the same arch builds
nothing and re-fires the step there, as an automatic trigger whatever started the last build
(`liveinline.js fireSassInput`, which hands `fireArmed` its `auto`). The defaults are
auto off, 0.5 s, run, and also on manual builds off. On a shared GPU (`boundary.js sharedGpu`:
the probe says the KernelBox is storeless with a local GPU, as one KernelBox
shared by every person on a box is) the select offers only build only, rerun last,
run and time, a saved heavier step runs as run, rerun last repeats only a run or
a time, and no CUDA trace chains after an automatic build
(`#edAutoRun`: build only; a separator; rerun last, run, time, Warp
timeline, CUDA trace, SASS trace and NCU profile; a separator (`#edAutoAllSep`,
hidden on a shared GPU with everything); everything; a separator; and the
toggle `also on manual builds`, which wears ✓ while it is on. The toggle is no
step: a pick of it flips `edit.thenManual` and puts the step back, through a
`change` listener that runs before `KSettings.bind`'s and stops it, so the
step setting never stores it. A key on the closed select (an arrow, Home, End, a
letter) picks a row at once, so a key that lands on the toggle only puts the step
back: the keys move through the steps, and the toggle flips by a pick in the open
list or by its Settings row.
Multi-perf is not a step: a multi-perf step saved by an older version runs as run, and nothing on the page starts
the chain.
The separators are `<hr>` elements inside the select, which the
keyboard skips. `liveedit.js` binds them to
`edit.autoRecompile`, `edit.idleSeconds` and `edit.then`, and paints the toggle from `edit.thenManual`, so they persist
like every setting; `chrome.js loopFace` paints the capsule's on state and
its title, which says the whole loop in a sentence.

**rerun last** repeats the last GPU action a person started from the
Execution pane on a kernel (run, time, warp timeline, CUDA trace, SASS trace,
NCU profile): `LaunchPanel.lastGpu()` holds its verb, the bag it carried
(its options) and its kernel, announced as `kscope:last-gpu`. A press counts
once it is accepted — it dispatched, or a build-first chain took it — so a
refused press (plan not saved, a missing prerequisite, cancelled) never does,
and a build-first press counts before its build (an armed rerun at
compile-done then fires that press, once). Automatic fires never count: they
call the engines, not `LaunchPanel.launch`. On the press's own kernel the
rerun carries its bag; on another kernel the verb runs with that kernel's
current options and the select's title says so. The record is this page's
only (a reload starts with none); Project-pane rows and the compute-sanitizer
rerun are not recorded (a rerun runs the document on screen, and a
sanitized rerun is a debugging step, not a loop step). Until a person starts
one, `rerun last` is disabled (its title says why) and arms nothing.

It is compact (the step select is as wide as the chosen step, the seconds
field 3.4ch, and no "auto" caption below 1800 px: the title says the loop in
a sentence). Its toolbar priority (65) is above unroll (60) and below heat
(80) and Build (100).

Chromium measurements at 100 % UI and chrome scale, after loading at
1920×1000 and resizing to 1600×950, give a 785.25 px Source pane. Build is
57.12 px, the "build only" loop 180.58 px, unroll with "auto" 110.47 px,
heat 79.50 px and jump 86.86 px, with 6 px gaps between items. All five
stay in the core. Build retains 11 px side padding and jump 6 px. Heat's
label and outer frame add no gutter beside the palette button, saving
7 px; the earlier budget omitted jump and overstated the available room.
Watch spills first. At 1440×900 the loop stays without opening the drawer;
lower-priority controls spill as the current pane widths
require. At 1920 the watch chip fits too. A fresh profile uses the widths
in [LAYOUT_DEFAULTS.md](LAYOUT_DEFAULTS.md), so its Source pane can be
narrower than one resized from 1920. A wider step (e.g. "Warp timeline")
needs more room. A header too short for the capsule spills it whole into
the drawer.

The Build button's dirty mark is a dot on its corner, so the label reserves
no slot for it.

## Empty serve and no GPU

Two honest states of a fresh install.

**No kernel.** The catalog holds none. `KSubject.none()` (`subject.js`) is
the one answer: app_nav.js `showKernelWelcome` sets it, a published subject
clears it, `body.ks-nokernel` carries it for CSS and `kscope:nokernel`
tells the panes to repaint. The editor under the card is a blank scratch
document that builds nothing, so: Build and every launch verb are disabled
with the title "open or create a kernel first" (`launchpane.js`
`blockedFor`, `liveedit.js` `paintButtons`); a key or the palette that still
presses one gets `No kernel open` once (the Plan note), never "Build failed"
(a project target is exempt: the Project pane's Build is how the first kernel
appears, `blockedFor`);
the footer reads "No kernel open · New, or Open projects"; the Execution
Overview is one line ("Open or create a kernel to run it.") and its verdict
line is blank; the H5 readback row and the plan line wait; the empty Monaco
is hidden under the card; the SASS and SM Latency Timeline panes say
what fills them (CSS `::before`, `chrome.css` ux-empty-serve block), and
the SM Latency Model, though on, draws no box (`sasspipe.js`
`noKernel`), since it has nothing to model; the
crumb is one muted "no kernel open" (its segments stay in the DOM, hidden);
the palette suggests New kernel, Open projects and Guide.

**No GPU.** A serve with no KernelBox boundary is a fact, not a fault: a
recorded catalog (the tutorial bundle) is fully readable. The chip is the
neutral `bnd-none` ("no GPU", hollow dot; its hover says what still works
and that a click says why, and the popover's fold carries the reason and the
operator hint verbatim), the Source pane adds no notice row
of its own (the chip says it), and the Execution headline over recorded data reads
"no GPU here — showing recorded results" (`outputpane.js` `restingHtml`),
never "no result yet". A page whose `/api/status` read failed says the same. An
unreachable boundary stays the amber `bnd-warn`.
A tab with a recorded timing or stored Warp timeline captures is not dimmed
or called "no results yet" in the tab bar and the palette.

## Source footer

`#srcFoot` reads left to right: the build state, then the editor's status
bar. A badge-less state leads with a dot in its token colour (muted when
ready, pulsing `--busy` while building); a verdict with its own badge
(edited, compile error, ✓) needs no dot, and a tick behind a badge (phase
B, an inline-SASS patch) shows its spinner instead. The verdict is one ellipsized
line; its actions — `details` and compile time analysis (a timer icon
here) — sit beside it and never shrink (`chrome.js` moves them out of the
repainted head, each toggle with its fold). `details` opens the build's
evidence (stage bar, meta line) as a popover **above** the footer, so it
never pushes the editor; a press outside or Esc folds it. The editor's
status bar never clips mid-word: a footer under 560 px puts the bar on its
own row, which drops what does not fit from its end, and a phone's drops its
zoom and F1 buttons (the keys still work, and the header's size control
scales a phone's page). A status note (`srcide.js` `note`: what a fold verb
did, a command's refusal) is longer than the outline slot it speaks in, and a
narrow footer drops that slot, so the note floats just over the footer's right
end for its 2.5 s, whole and wrapped inside the pane, at every width
(`srcpane.css`), so a fold verb whose answer a narrow pane would hide never
reads as one that did not work.

## Execution pane

(Pane id `output`, the former output pane.) Tabs that do
not fit the strip spill into a `⋯ N` menu at its end (`#opTabMore`,
`#opTabMenu`): the H5 shortcut first, then tabs with no result yet, then
the rest, last first. If the strip still does not fit, the pane's title
hides to give it room, then Plan spills, then Overview. The selected tab and
`⋯` never spill. Empty tabs are muted but legible. The strip re-fits when the
pane resizes, when the tabs repaint and when a font or chrome-scale
setting changes; a tab chosen from the menu takes the focus. A re-fit
keeps the keyboard where it was: on `⋯`, or on the same menu row when a
result lands while the menu is open.

The verbs at the top of Overview (run, time, warp timeline, CUDA trace,
SASS trace, NCU profile, build) are one segmented control, each with its icon;
the verb Ctrl/⌘-Enter presses is the primary (accent): the last one
pressed, or run after a build. With no GPU here (none connected, or a
cpu-only server) every verb that runs is grey, so it is build, the one that
works, also while a plan edit holds build back for a moment; an imported kernel, which never builds here, and a visitor's
preview on a GPU box, which greys no verb, keep run. Checkbox options are toggle chips. Narrow
panes drop the verb icons first. Plan names that verb in one chip with its
key ([OUTPUT_PANE.md](OUTPUT_PANE.md)).

A run, SASS trace or ktime refused because the cubin cannot load on the GPU
(the preflight, [KBOX_BOUNDARY.md](KBOX_BOUNDARY.md) §4) shows a `wrong arch` badge, one
line, and **Rebuild for <arch>, then <verb>**; when the plan (or the kernel's
saved launch) pinned the GPU the line names it and **Open the plan** (**Open
its saved launch**) selects the Plan tab.

## Notes for browser tests

A check of the editor's line light waits for a frame: Monaco draws decorations
in the next animation frame, so a read straight after a click can come before
it. A test that resizes the window waits for the resize event: `innerWidth`
changes at once, the event and every float's re-clamp come with the next
frame, and a read in between measures the box squeezed where the old size left
it. A test that sets a chrome-hosted control opens its popover first.

## The owner-console link

A Modal deployment's owner has a console (the front door's `/_kg/console`:
GPU choice, warm time, tokens). Two plain links lead there, in the Help menu
(`#ksHelpConsole`) and at the foot of Settings (`#kssConsole`); both carry
`data-owner-only` and stay hidden until `webui/ownerlink.js` learns from
`GET /api/status` that `viewer.owner === true`. The serve resolves that from
the front door's signed actor (`resolve_actor` == `human:owner`); the field is
one bool, never the actor string or a token. An agent session, a local serve
(`human:local`), a forged header and an older serve without the field all see
no link. The href is the door's root and then `/_kg/console`, not under the
door's `/lineinfo` mount (the shim rewrites `fetch` and XHR, not anchors). The
root is the page's origin and its path before its last `/lineinfo/`
(`ownerlink.js:doorRoot`, which the owner's invite uses too), so the path part
is empty on a door with nothing in front and `/<prefix>/lineinfo` behind the
gateway's door mode, and a path that starts with `//` never names another host. The link opens a
new tab and the UI never calls `/_kg/api/*`. A gateway user who is
literally named `owner` would also see it: the link then 404s, harmlessly.
