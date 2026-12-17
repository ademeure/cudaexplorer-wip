# The first-run layout

A browser that has chosen nothing yet opens CUDA Explorer on a layout picked
for its window: which panes, how wide they are, how tall the Execution dock
is, and how big the text is. A browser that has chosen anything keeps its
choice, always. One pure function, one flag.

Owner: `webui/layoutdefault.js` (`window.KLayout`). Its readers are
`panes.js` (panes, widths, dock) and `settings.js` (text size).

## The function

`KLayout.layoutFor(width, height, dpr)` returns

| Field | Meaning |
|---|---|
| `tier` | `compact`, `standard` or `wide` |
| `visible` | the pane ids shown, out of the panes this module decides (`KLayout.MANAGED`: `orig`, `sass`, `lat`, `output`, `atlas`) |
| `weights` | their column weights |
| `orders` | positions for a fresh or reset workspace; saved profiles keep their previous positions |
| `dockRatio` | the bottom dock's share of the room under the header and the pane bar, one third (one half in a visitor's preview, so the recorded results show without scrolling) |
| `zones` | Source and SASS in `main`, Execution and ISA Atlas in `bottom` |
| `preset`, `sizes`, `codeFontSize` | the text-size preset `auto` resolves to, its five knobs, and the editor font in px |
| `scale` | the UI scale `auto` starts at (`ui.scale`'s default while the preset is `auto`): 100, or 85 from 3000 px wide |

`width` and `height` are CSS px (`innerWidth` / `innerHeight`). `dpr` changes
no answer: the CSS width already carries the OS scaling (a 4K screen at 2x is
a 1920 px window), browsers expose no PPI, and no dpr rule can tell a 27" 4K
screen from a 57" one at the same dpr. It is a parameter only so that a caller
passes the whole viewport. Unreadable
input (0, NaN, undefined) gives the standard tier. The result is a fresh
object each call.

## The tiers

Every fresh profile and workspace reset opens Source and SASS side by side
above Execution and ISA Atlas, each pair at half the width.
The top row keeps two thirds of the workspace and the bottom dock one third. A visitor's preview (`data-kg-preview="1"` without `data-kg-line`) opens with the dock at one half instead.
The dock reserves that share before any result or instruction is selected.

The SM Pipeline Model is closed by default (`sass.pipeView`). The SASS header's
SM Latency Model button, or its ⋯ drawer when the header is narrow, opens it, and the
choice is kept. Its Auto layout starts at the smallest compact height that holds the diagram. An
empty model takes only its message height until the first drawing. After that,
loading and empty states keep the drawing's height through rebuilds. In the
default layout the SASS half draws the model without its RESULTS box from a
1440 px window and whole from about 1700 px (the readable floor of the
pipeline view). A narrower SASS pane, such as a 1366 px window's half, uses the facts
view, with an in-page maximise action for the drawing. The grip can resize
either view. A saved model height and visibility setting still win.

The text preset continues to follow the viewport at load:

| Tier | When | Text preset |
|---|---|---|
| compact | width below 1400 px, or height below 700 px | `compact`, with 12 px code |
| standard | width from 1400 to 2199 px | `default`, with 13 px code |
| wide | width from 2200 to 2999 px | `default`, with 13 px code |
| wide | width from 3000 px | `compact` at 85 % UI scale |

A window 700 px wide or less keeps the default text at 70 % UI scale, and the
phone's single-pane navigation, because at 100 % a first visit on a phone was
far too large. A scale the person sets is stored and wins. Device
pixel ratio does not change these choices.

The text knobs never go below 12 px (the `compact` preset); on a 3000 px+
window the 85 % scale draws them at 10.2 px. The editors, the SASS table and
the chrome follow the preset's five knobs (`ui.fontSize`, `ui.codeFontSize`,
`ui.chromeScale`, `ui.lineHeight`, `ui.density`) and the UI scale.

## When it applies

**Panes, widths and the dock** (`panes.js`, `FRESH_LAYOUT`). Read once at
page load, before any pane registers: the layout is fresh when the profile
holds no saved pane visibility, weights, order or dock ratio (storage keys
`lps2:<path>:panes|weights|order|dockratio`). Then every pane `KLayout`
decides starts from the window's layout and **nothing is written**, so the
next load works it out again for that window. A layout change saves all
registered panes' visibility, weights, order and zones, plus the dock ratio,
so reloading keeps exactly what was shown. Profiles saved before the Atlas
became part of the default keep it hidden and retain the earlier 38 % dock
when no dock height was saved. Only fresh profiles and resets get the new
defaults. An old automatic `zones.atlas='main'` record without a saved Atlas
order is discarded only when the Atlas was not explicitly opened. A visible
Atlas keeps its saved lane even without an order. Existing profiles
without a saved order keep the Atlas's earlier position, 1.5, while fresh
and reset workspaces put it after Execution.
A user's layout is never reshuffled because the window changed. Saved named
layouts are separate: see "Built-in layouts and pane floors" below.

**Text size** (`settings.js`, `autoSizesAtLoad`). Where `layoutdefault.js` is
loaded and on, the schema default of `ui.sizePreset` is `auto` (elsewhere
`default`), so a fresh profile has nothing in Modified at a standard window.
`auto` resolves through `KLayout.layoutFor(...).preset` and is **applied at
every load while the preset stays `auto`**, so the text follows the window.
The knobs it sets, and its scale, are **never stored** (an `autosize` write is
memory only, and choosing `auto` clears any stored knob), so a stored size is
always the user's. Its scale is `ui.scale`'s default while the preset is
`auto`: a stored scale (one the user stepped to, 100 % included) wins, and
Alt 0 (⌃ 0 on macOS) goes back to auto's.
A hand edit of any knob turns the preset into `custom` and stores all five
knobs as they were on screen; that ends `auto`. Choosing `default` is stored
(it differs from the schema default `auto`), so it is remembered. An old
profile that stored a knob but no preset chose its sizes: it becomes `custom`
at load and keeps them. `KSettings` builds its `PRESETS` from
`KLayout.SIZE_PRESETS`, so there is one table, and keeps an equal fallback
copy. A page that did not load `layoutdefault.js` would keep the old
width-only `auto` choice and the `default` default, but every page loads it.

An existing profile that stored nothing (every size and pane at its default)
is indistinguishable from a new one and gets the new defaults: the same is
true of any default change.

## The empty dock

The dock uses the window's `dockRatio` from the first paint, including when
no result has been recorded. Builds, runs, timings, traces, tab switches and
results never change its height. Any strip between the header and the
panes takes its height from the work lane only, so the dock keeps its
pixels (`dockRoom` in `webui/panes.js`). Such strips are the notices (the
line saying an edited tutorial copy differs from its original, among
others), the state bar, the copy and variant banners
and the register view when it sits at the top. The work lane gives way only
down to its minimum height, so in a window shorter than about 330 px the
dock gives way too. A strip that shows from the first paint also makes the
dock its share of that strip taller than it would be without it. Only a person's sash gesture
or a layout reset or saved layout changes the dock share.

The Execution pane reserves its verdict line and the Overview's status row
(the plan line, the launch note and the run-mode chips) from page load. Progress, elapsed times, chips and cancel links use those slots, so
starting or finishing work does not move the source, SASS or result area.
Elapsed times stay blank for the first second and then appear in a fixed
width beside the current milestone.

## Reset

- **Reset workspace** (the first button of the pane bar's Workspace menu,
  under its title, in the accent colour, so a new user who lost the layout
  finds the way back; the command palette finds it as "default workspace"): panes,
  widths and dock go to the layout for the *current* window, and the saved
  keys are cleared, so the profile is fresh again.
- Double-click a column sash: widths to this window's weights. Double-click
  the row sash: the dock to this window's ratio. On an otherwise untouched
  profile neither is recorded (a recorded value would make the profile the
  user's own at the next load); on a profile that has saved something they are.
- Text size: Settings > Appearance > Size preset > `auto` (or the row's reset
  for the schema default `default`).

## The flag

`window.KS_LAYOUT_CLASSIC = true` before the scripts load, or `?layout=classic`
in the URL, turns the whole feature off: the old defaults everywhere
(`source + SASS + Execution`, dock 0.38, width-only `auto`, `default` text).
It does not turn off the pane floors or the built-in layouts' window rule
(below): those are fixes, not first-run defaults. Taking the feature out for
good is deleting the `layoutdefault.js` script tag in `index.html`, which
drops those two with it (panes.js then keeps the old floors and the static
seeds); move them first.

## Tests and the first-run layout

A fresh browser profile shows Source and SASS above Execution and Atlas. A
browser test that wants a fixed layout saves it before load (`localStorage`
key `lps2:/index.html:panes`) or sets `window.KS_LAYOUT_CLASSIC = true` in an
init script.

## Built-in layouts and pane floors

These two answers are not first-run only: `panes.js` reads them always.

**Pane floors** (`KLayout.paneMin(id)`, read by `registerPane`): the source
pane never draws under 480 px (about 60 columns of 13 px code beside its
gutter) and the SASS pane under 420 px (its gutter columns and about 20
characters of instruction), while the lane has room for the floors of every
pane it shows. A pane **shown** in the work lane where it does not fit beside
the panes already there, each at its floor (the SASS pane's `minBeside` floor
of 560 px beside the ISA Atlas included), opens in the bottom dock instead,
stored like a docking the user did, and its tab drags it back. Without this
rule, opening the atlas left the source pane 70 to 140 px wide. The atlas fits the lane from about 1474 px wide.
Where a window is too narrow for the floors of the panes it already shows (a
resize, a phone's one maximised pane), every floor shrinks by the same share:
no lane runs past the window. Without it, the atlas was 420 px wide on a
390 px phone.

**Built-in saved layouts** ("Source + SASS", `KLayout.builtinLayout(id)`)
are seeded once like any saved layout, but each restore works the panes out
for the window it is restored in, and it opens exactly the panes its name
says. "Source + SASS" opens Source beside SASS and no bottom dock. A renamed
one stays the built-in, so it gets the current panes at its next restore; one
replaced with the current workspace is the user's own. A plain copy that an
older version seeded, when built-ins had no ids, becomes the built-in at load
while it still holds exactly what the seed stored: Source, SASS and Execution, each at
its registered dock, place and width, the dock at 0.38 and no pane maximised.
A copy the user moved a pane in, resized or replaced differs and stays theirs.

A saved layout's chip says what it opens, the top part and the bottom part
apart, in the panes' order: "Top: Source and SASS. Bottom: closed." Every
saved layout's chip says it the same way (`panes.js layoutOpens`), except one
saved with a pane maximised, which opens that pane alone: "Opens Source
maximised." A pane that registers later, such as an import's IR Ladder, joins
the tips when it registers.

"Source + SASS + PTX" is **retired**, and the PTX pane stays a pill. app.js
keeps its definition as
`retired: true, fallback: "source+sass"` so old profiles can be read: at load
a saved copy of it (the built-in, or an old copy without an id that is still
exactly the seed: its name, `+ptx+issue` included, and those five
panes as the seed stored them, by the same check as above) becomes "Source +
SASS", or goes when the list already holds that
name; a copy the user changed or replaced stays theirs
(`panes.js installDefaultLayouts`).
