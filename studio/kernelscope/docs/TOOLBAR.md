# Pane headers: a row of controls and a drawer behind ⋯

Each pane header has a single row of controls and a drawer behind the ⋯
button at its right edge. Hover to peek at the drawer or click to keep it
open. `webui/toolbar.js` (`window.KToolbar`) handles the layout and
`webui/toolbar.css` styles the controls.

## The row

The Source and SASS rows have four groups separated by thin lines.

1. Source starts with Build, Share, the SM picker, the build loop, watch and unroll. SASS
   starts with edit and patch history.
2. The view controls include SASS heat in Source and diff and SM Latency Model
   in SASS. While diff is on, eligible kernels also show **vs plain CUDA** beside it.
   Each pane has one fold menu. SASS shows it only in blocks view.
3. Jump controls how the pane links to the other pane.
4. Copy has a caret for export and import. Revert follows it in Source and
   find follows it in SASS.

The Source reference icon and the SASS build chip sit at the right end of
their respective rows, before ⋯ and the window buttons. The SASS reference
link always lives in the drawer. **Optimize order/regs…** also lives there
at every width, under **Active cubin**. It works on the same cubin as Run
and NCU profile. Its dialog holds Force and the other
[optimizer options](SASS_EDIT.md).

On public serves, use the dialog for **Stall & Scoreboard Scheduling**,
Rows and Force. The Project strip's Reschedule shortcut is disabled there
because it always requests a whole-kernel reorder.

- **One settings door per pane.** ⋯ opens the drawer, and the drawer's
  last button (`All Source settings…`, `All SASS settings…`) opens the Settings
  dialog at the pane's section. In the SASS drawer the button ends the last
  group's line (it is the Size group's last control), so it never takes a line
  of its own. In the Source drawer it is a plain button at the right end of the
  first line (see "Where things live now").
  `Ctrl+,` opens the dialog directly. There is no separate gear after the
  pane's title, because a gear and the drawer would be two doors to one thing.
- **Words go before controls, and the read-only chip before both**. An item with a short face (`data-tb-short`) takes it as one
  step of the spill order, at the priority the attribute gives. The SASS
  build chip drops its build time (step 10) and then moves into the drawer
  (20), followed by SM Latency Model (30), find (35) and the rest by
  priority. The steps undo in reverse as the pane widens. In the drawer the
  build chip shows its time again. An item keeps its short face (the class `tb-short`) while it is
  in the drawer, so it comes back short first, and a short face stays short
  while an item that leaves after it is still out.
- **An icon needs a tooltip and a name.** Copy, the caret beside it, revert,
  find and the fold menu use icons. Each button has a `title`, an
  `aria-label`, a place in the Tab order and a 24 px hit area. The left half
  of a split button is 25 px wide because the caret covers its last pixel.
  `srcide.js` adds the Source fold button before the first layout, so the
  editor's arrival leaves the row in place. In the row an
  icon's tip is its name, so it shows with basic help tips off too
  (`helptips.js` `bareIcon`). The ⋯ button's name and tooltip are "Source pane
  settings" or "SASS pane settings", with ", N more controls" while its badge
  shows a number. The tooltip shows only while the drawer is shut, because
  hovering ⋯ opens the drawer and a tip would cover its right end. The
  auto-build switch has no word beside it under 1800 px, so its name is
  "Auto-build, on" or "Auto-build, off", and its tooltip says the same and is
  no help tip (`chrome.js` `loopFace`).
- **An icon answers a press on itself.** Copy and revert turn into a tick, or
  a cross when nothing was done, for 1.4 s, and their tooltip says the word
  ("copied", "failed", "no edits", "reverted"). `KToolbar.said(btn, word, ok,
  restTitle)` does this, and the button's width never changes. `restTitle` is
  a function, read when the word goes.
- **A toggle's tooltip ends with its state.** "Now on." or "Now off." is added
  to the help tip of a checkbox or an `aria-pressed` button in these two
  headers and drawers (`helptips.js` `stateOf`). A control whose face already
  says its state in words (the jump button, the build loop) writes its own.
- **Copy is one split button.** The copy icon copies with the options the
  export and import dialog used last, and its tooltip names them ("Copy (last
  options: this file)"). The caret beside it opens the dialog ("bulk"). The
  copy button always shows, and no setting hides it.
- **A column's switch is in the columns menu.** The SASS drawer's "show pipe"
  and "B in flight" checkboxes were second switches for two columns of the
  listing. They went, and the columns menu on the column strip is the one
  place (the same keys: `sass.pipeline`, `sass.memoryFlight`).
- **The build loop stays whole.** Its idle seconds stay inside the capsule,
  which reads as one toggle: "after [N]s [mode]".

## Markup

```html
<h2><span class="pane-title">source</span>
  <span class="tb-core">
    <span class="tb-grp">
      <button data-tb-id="build" data-tb-prio="100">Build</button>
      <button data-tb-id="share" data-tb-prio="98" data-tb-fixed>Share</button>
      <label data-tb-id="unroll" data-tb-prio="30">unroll <select>…</select></label>
    </span>
    <span class="tb-grp">
      <span class="tb-split" data-tb-id="copy" data-tb-prio="55">
        <button class="tb-icon" data-word="copy" aria-label="Copy the source">(icon)</button>
        <button class="tb-caret" data-word="bulk" aria-label="Export or import the source">(caret)</button>
      </span>
    </span>
  </span>
</h2>
<div class="tb-drawer">
  <div class="tb-group" data-tb-group="highlight" data-tb-label="Highlight">
    <label data-tb-id="levels"><input type="checkbox"> all levels</label>
  </div>
</div>
```

- An **item** is any element with `data-tb-id`, in the core or in a drawer
  group. Items may nest inside wrappers (`#edCtl` in the source header); the
  outermost `data-tb-id` is the unit that moves.
- A **group of the row** is a `.tb-grp` directly inside the core. `toolbar.js`
  gives `tb-div` to each group after the first that shows anything, and the
  CSS draws the line in the gap before it. The line takes no room of its own,
  so a group that fills or empties moves nothing. A group with nothing in it
  (its slots unfilled, or its controls hidden or in the drawer) takes no gap.
- `.tb-icon` marks an icon button. A `.tb-split` joins an icon and its
  `.tb-caret`. The drawer shows each icon's `data-word` beside it.
- `data-tb-prio` (default 50) orders what stays: when the header is too
  narrow, the lowest-priority core item moves into the drawer's first group
  (`More`), and it moves back, highest priority first, as soon as it fits.
  Every move is measured, never computed from a width table. An item of the
  header itself can leave too. The Source reference link and SASS build chip
  each have a `data-tb-id`. A control marked `data-tb-fixed` always stays in
  the header. If the fixed controls, title, ⋯ and window buttons still need
  more room, the header gets `tb-wrap` and wraps onto a second line.
  `toolbar.js` writes the header's height to the pane's `--tb-head-h`, so a
  strip that sticks under it (the SASS view strip) and the pinned drawer
  stick under every line. It writes the pinned drawer's height to
  `--tb-drawer-h` (0 while the drawer is closed or peeking), so the strip
  sticks under the drawer too.
- Among movable items, a spilled item never outranks one left in the
  core, except a filler (`data-tb-fill`) that took room the spilled item is
  too wide for. A module may change an item's `data-tb-prio` at run time and call
  `relayout()`; a spilled item that now outranks core items trades places
  with them, lowest first (if it cannot fit even then, nothing moves). The
  watch chip does this: 45 idle, 70 while it watches, so an active watch
  stays in view. The SASS history slot does too: 60 with no patch history, 85
  with one, so undo and redo stay in view and diff (80) spills first.
- A group's `data-tb-label` becomes its heading, or in a two-line drawer (the
  Source drawer) its tooltip and name, with `data-tb-tip`'s words after it. A group with no visible item
  hides itself; an empty slot (one a module fills later, like the SASS
  drawer's Active cubin tools) is no item.
- Items move as DOM nodes. Their ids, listeners and settings bindings come
  along, and each returns to its own parent. A module that fills a slot
  (`Panes.ensureEl(id, …)`) finds the static slot in index.html and must not
  re-parent it.
- `KToolbar.attach(pane, { key, title, settings })`: `settings` is the
  Settings section behind the drawer's last button. `panes.js` mounts no gear
  of its own in a header that has a `.tb-core`.

The priorities, highest first (the first to move into the drawer is last):

| Pane | Priorities |
|---|---|
| Source | Build 100 · SM picker 99 · Share 98 · SASS heat 80 · build loop 65 · copy 55 · jump 50 · fold 48 · watch 45 (70 while it watches) · reference 40 · revert 35 · unroll 30 |
| SASS | edit 95 · jump 81 · diff 80 · history 60 (85 with a history) · copy 55 · fold 48 · find 35 · SM Latency Model 30 · build chip 20 (short face at 10) |

Share stays in the header at every width, directly right of Build whenever
Build shows; on a very narrow pane Build goes to the drawer
first. It shares a group with Build and `#edCtl` but stays outside both,
because a kernel that cannot be built hides them, so read-only kernels can still
be shared. It reserves its width until the status arrives. Its
background and border use the theme's blue with a slightly stronger tint on
hover. The text keeps the normal foreground colour.

### The fold menu

`KChrome.foldMenu` gives both panes a single button with the `unfoldAll`
icon. The menu opens below the button with the gap between **Fold** on the
left and **Unfold** on the right centred on the button. The menu stays at
least 8 px from either side of the viewport. A tall menu scrolls. If there
is too little space below for a heading and a row, it opens above the
button. The same menu follows the button into the drawer.

Source offers the seven [fold commands](SOURCE_IDE.md#folding) from the
command palette. SASS offers **Collapse every block** on the left and
**Expand every block** on the right. Up and Down move within a column.
Left and Right move to the matching row of the other column or its last
row if it is shorter. A choice or Escape closes the menu and returns focus
to the button. A press outside also closes the menu.

## Behaviour

| Action | Result |
|---|---|
| hover ⋯ | the drawer **peeks**: a fixed overlay under the header (above it when the header is near the window's bottom edge); hovering never flips anything |
| move into the peek | it stays; leaving it closes it after 220 ms |
| click ⋯ or the peek | the drawer **pins**: in flow under the header, wrapping as needed. The press pins it on pointerdown and lands on the control under it: a checkbox flips, a select opens its list, because a first press that only pinned would change nothing |
| click ⋯ again, or Esc | closes |
| Enter on ⋯, or the palette's `All … header options` | pins it with the focus on its first control. While it is open, Tab follows the screen: ⋯, the drawer's controls, Maximise, Close, then the pane's content, and Shift+Tab walks that back, though the drawer comes after the whole header in the page. The window buttons keep it open; Esc on them closes it and returns to ⋯ |
| a press outside it (the listing, the row, another pane), or the focus leaving it | closes. A press closes it half a second after it ends (another press puts it off), so the press lands where the pointer was: closed at the press, the drawer moved the listing up under the pointer, and the release, a double-click's second press, a tap's click or a context menu landed rows lower (a click on a SASS row selected nothing). Coming back before then (Tab into it, Ctrl+F into the find bar) keeps it. A press on a select closes it at once: its list takes the release |
| set something in it: a checkbox, a select, a number, a toggle button, a stepper | the control acts and the drawer stays open, so several settings (the source drawer's `all levels` and `tints at rest`, say) can be set in a row |
| press copy or revert where a narrow pane moved it into the drawer | it acts and the drawer stays open |
| use a button that acts in the pane or choose a fold from the drawer | The drawer stays open and the button keeps focus so another action can follow. |
| press a button that opens something else: bulk, `All sizes…`, `All … settings…`, run, NCU profile | it opens its dialog, pane or Execution tab and the drawer closes; the focus goes to the dialog, else back to ⋯ |

A pinned drawer is never open at rest. Every page load starts with it
closed; the pin is not stored, and the key older pages wrote
(`ks:tb:pinned:<key>`) is removed at load, because a stored pin reopened
the drawer over the SASS listing on narrow windows. Only a button that opens
something else closes it; a control used inside it does not.

One rule tells them apart, whatever module built the control: the drawer
stays while a press's effect stays in its pane. Right after the press, it
closes if the press changed which panes, maximised pane or Execution tab the
page shows (run and NCU profile arm the launch on Execution's Overview), or
took the focus out of the drawer (bulk's
dialog, Settings). It compares what the page showed at the press with what it
shows after, so a result that announces the tab already on screen does not
close it. A control that owns the popover it
opened (`aria-haspopup` or `aria-expanded`: the heat palette, the watch
popover) or sits under `data-tb-keep` keeps it open. An open drawer never
leaves the focus on `<body>` or on a control that can no longer take it: when
the control that held it repaints itself, goes away, or turns disabled or
hidden (A+ at its limit, the size reset at the default), the focus goes to its
new self, else to ⋯, so Esc still closes it. Once a press outside has
started the drawer's close, nothing moves the focus back into it. A setting
that moves the focus out closes it as any focus leaving does: edit (into the
SASS editor), pipe from the keyboard (into its panel), find while editing. The
command palette's `All … header options` pins the drawer with the focus on its
first control, so Tab walks it and Esc closes it again. A press inside a
popover or dialog (`[role=dialog]`, `[role=menu]`, `.ks-pop`, ...) is not
outside, nor is one under `data-tb-keep`: a surface that works beside the
open drawer, the SASS pane's find bar and its magnifier (sasssearch.js). Find
opens under the pinned drawer and both stay.

The small number on ⋯'s corner counts the row's controls that a narrow header
has moved into the drawer, so a control that left the row is known to be there.
A header with room for all of them shows ⋯ alone. (A badge that counted
everything in the drawer would tell a person nothing they could act on, and a
badge beside the dots would change the header's width after a layout.) The button's `aria-label` and tooltip say the same number
in words. `KToolbar.reveal(el)` pins the drawer that holds `el` (a
command that targets a drawer control uses it).

Layout runs on resize and on changes inside the header, never on its own
moves: the observer drops the records a layout causes, or each trial move
of an item that cannot come back would schedule the next layout, every
frame. An item that holds focus is never moved, in either direction (a
select would close; a popover's Esc would lose its way back to its button).
A narrowing header spills the next lowest item instead, and the layout
tries again when the focus leaves.

## Look

`toolbar.css` gives every header and drawer one control language, whatever
module built the control: 24 px buttons with a 6 px radius, 24 px square icon
buttons, toggle chips for checkbox labels (the box becomes a dot that fills
when on), compact selects at the control font size ([SETTINGS.md](SETTINGS.md)
"Controls never shrink"), and one primary action per pane (`#edGo.ed-go`, the
Source pane's Build). Build keeps 11 px side padding, jump keeps 6 px, and
ordinary buttons keep 9 px in the core and drawer. The heat capsule shares the
palette button's inner gutter, so its label adds no right padding and its
outer frame adds none. The row's controls stand 5 px apart (`--tb-gap`, with
3 px more between two groups) and the drawer's 6 px. The copy split button's
caret is 24 px wide for its hit area. The measured Source budget is in
[CHROME.md](CHROME.md) under "The build loop".

## Where things live now

| Pane | Row | Drawer |
|---|---|---|
| Source | Build · Share · SM picker (a signed-in person's GPU or another SM, with CUDA beside it) · build loop (auto, idle seconds, step) · watch · unroll │ SASS heat (with its palette button) · fold menu │ jump │ copy with its caret (bulk) · revert | `All Source settings…` at the right end of line 1 · Highlight (mode, all levels) · Size (A− 13 px A+, All sizes…), with no headings |
| SASS | edit · history │ diff · SM Latency Model · fold menu (blocks view) │ jump │ copy with its caret (bulk) · find · build chip | Help (Inline SASS reference) · Active cubin (optimize order/regs…, run, NCU profile, cubin and PTX downloads) · Size (SASS text) · `All SASS settings…` |

The SASS pane's column strip under the header keeps the column labels, pipe
stats and the columns menu, which also switches the pipe and B in flight
columns.

The Source drawer has no visible group headings. Each group's name and
tooltip describe its controls. The settings button ends the first line
beside any controls that left the header. When all controls fit in the
header, the button shares a line with Highlight and Size. The compiler,
tints at rest and part tooltips are in Settings › Source pane.

The Size group is `uisize.js`'s: the pane's
`text A− 13 px A+ ↺` is its own `*.fontDelta`; the UI scale (`ui.scale`,
Alt = − 0, ⌃ on macOS) is the header's one `− 100% + ↺`, once rather than in each pane; `All sizes…` opens
Settings › Appearance › Pane text ([SETTINGS.md](SETTINGS.md) "The UI scale
and the pane text sizes").

Each pane has its own [jump setting](SOURCE_IDE.md#jump), `nav.jumpSource`
or `nav.jumpSass`. A click steps through hover, select and no jump.

The Source reference link has priority 40, below watch and jump. It can
fill a gap when the next control is too wide. It stays in the header if
moving it would still leave the header wrapped, and outranks unused editing
controls on a serve with no kernel. In the drawer it shows its name beside
the icon. Copy and find can fill gaps in the SASS row.

The SASS drawer starts its permanent groups with Help. Its **Inline SASS
reference** link shows the question mark and the text in the theme's blue
on a faint tint. It never counts towards the ⋯ badge.

The Highlight group includes `all levels`, which is on by default. The
forced-unroll selector (`#edUnrollSrc`) appears only where builds are available.

The build loop is one inline capsule (`#edLoop`, [CHROME.md](CHROME.md)):
`#edAuto`, `#edAutoN` and `#edAutoRun` (its steps, then everything, then the
"also on manual builds" toggle) in the header, no popover. It ranks
65, above unroll, so it takes no extra click, and spills whole
when the header runs short. Pinning a reference moved to the header's reference chip; the SASS
header keeps the diff toggle.

The Source pane's build status moved from its own row to the pane footer,
left of the editor status bar; `details` opens the build's evidence as a
popover above the footer ([CHROME.md](CHROME.md)).
