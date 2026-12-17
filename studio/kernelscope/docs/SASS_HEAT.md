# SASS heat: line totals in the lane, sub-expression tints, one palette

`SASS heat` (the Source pane's header toggle, setting `src.heat`, on by
default) colours the source by how many SASS instructions each piece
produced in the selected kernel. It has two layers, and one setting, `src.heatPalette`, decides how
both look.

## The two layers

**Line totals, in the left lane.** Each line that has SASS gets one cell in
a narrow lane at the far left of the editor, left of the line numbers. The
cell is filled with the heat colour and shows the line's count (`7`, `49`,
`312`; `2k` from 1000 up). The lane exists only while heat is on and the
palette's `line totals` layer is on. Off, the lane is gone and the code
moves back left.

- Hover a cell to light all the rows it counts. A line with a key lights
  its matches in SASS, Split Source and the IR ladder (`applyLineHl`).
  With all levels on, `SrcLevels.augment` adds inlined rows. For a line
  without a key, `SrcLevels.hoverLine` lights rows by stack level.
  The count in the editor status bar gives the caret line’s breakdown
  without covering the code.
- Click a cell: it pins, like clicking any source anchor. Esc or a click
  elsewhere releases it.
- The cell is the one way to light the whole line. The line's text off
  every sub-expression the hover lights (its indentation, a keyword, a
  brace, a part with no SASS of its own under `sass-only`) joins nothing on
  hover or click while the lane shows a number for that line, with or
  without `all levels` (`app_source.js:wholeLineByGutterOnly`); the number
  does what the text did. The text still joins where the lane shows the
  line no number (the lane is off, or the line has none, like an imported
  Python line that owns IR lines but no SASS), under the `plain` hover mode
  (it hovers lines, by choice), and in a `__sass__` block from header to
  close (one instruction a line, the header owning the binder's loads). A
  third exception, beside the `plain` mode and the `__sass__` block, is a
  build that was not split (`app_source.js:unsplitBuild`): it shows
  statement lines and has no sub-expression on any line, so the line is
  all there is to hover and its text joins it. A visitor's Build of a
  kernel with a `__sass__` block is such a build. A build with any
  sub-expression keeps the rule on every line, and so does an imported
  file, whose number also lights the IR ladder. So no join is lost.
- The keyboard route: the status bar under the editor shows the caret
  line's count (`#srcStatHeat`, "6 SASS", its tooltip the cell's words,
  `HeatPalette.gutterTitle`, with a capped levels index noted), and a
  click on it pins that line's rows. It shows only while the lane has a
  cell on the caret line, and it follows every repaint of the lane
  (`SrcView.gutterAt`, the `kscope:heatlane` event).
- The lane also works in library tabs. It counts the rows that tab's lines
  own.

**Sub-expression heat, inline.** Every sub-expression that produced SASS
gets a tint on its own characters. The smallest part wins, so a nested
sub-expression shows its own count, not its parent's. Span twins (a
condition's value part and its `if` part, same source span) pool their
counts. With `part tooltips` on, the hover popup gives the exact count.

There is no whole-line tint any more. The line total lives in the lane.

**Stacking.** The at-rest tints (`src.partColors`, "keep sub-expression
tints painted at rest") sit under heat: a part with heat shows its heat
colour, and only a part without heat shows the neutral tint. The hover
roles (the lit part, its readers and writers, the pinned anchor, the level
grades) draw over both.

## What a count means

A **sub-expression's** count is the SASS rows the split assigns to that
part, plus its span twins' rows.

A **line's** count is every row whose own attribution is this line: its
part's line, or its `file:line` key, through the same frame resolver the
source-stack dialog uses (`sourceFrame` in `app.js`). That includes rows
attributed to the whole statement, which no sub-expression owns. So a line
total can be larger than the sum of the tints on that line.

Both layers count the rows the SASS pane lists: the dead branch trap and
NOP padding at the end of a kernel are not counted (docs/SETTINGS.md, "The
dead padding at the end of each kernel"). In the `plain` lineinfo mode the
rows are the original compile's, attributed by its own lineinfo. That mode
has no parts, so only the lane shows.

With `all levels` on (`src.allLevels`, the default since 2026-09-28; the
switch is in the source header's ⋯ drawer, docs/LINEINFO_ATTRIBUTION.md), the
line total also counts the rows that reach the line through inlining: a row
counts once on every distinct line of its inline stack. A call site's line
then carries the instructions of the function inlined there. The tooltip
splits the total: `direct` rows are attributed to the line itself; `via
inlining` rows name it at another level of their stack. The index behind
this holds at most 200k entries per function (`SrcLevels.CAP`). Past that,
a row still counts on its own line, as with `all levels` off; only its
inlined frames are dropped. The status bar count’s tooltip says so, and
while the levels are on a note above the editor (`#srcLevelsCap`) names how
many rows fell past the cap.

## The palette (`src.heatPalette`)

One value, category `Source pane`, type `heatpalette`:

| Field | Meaning | Range |
|---|---|---|
| `preset` | `traffic`, `viridis`, `warm`, `blues`, `gray`, or `custom` | |
| `scale` | `absolute`: thresholds are instruction counts. `relative`: thresholds are a percent of the hottest | |
| `buckets` | `[{min, pct, color}]`: where each colour starts (`min` for absolute, `pct` for relative) and its colour | 2 to 8 buckets |
| `opacity` | strength of the inline tint, in percent | 5 to 90 |
| `gutterOpacity` | strength of the lane's cells, in percent | 10 to 100 |
| `inline`, `gutter` | which layers show | at least one |

The rules `HeatPalette.normalize` enforces:

- Thresholds keep their row order and strictly rise (counts by 1, relative
  percentages by 0.1, the last at most 100 %). Editing one pushes the
  rows below it up; colours stay with their rows. A count below the first
  threshold gets no colour (the lane cell still shows the number, muted).
- Relative means relative to the hottest item **of that layer** in the
  selected function: the hottest line total for the lane (all files), the
  hottest sub-expression for the inline tints. A count at or above `pct` %
  of it lands in that bucket.
- Colder buckets draw lighter (0.67 to 1 times the strength), so a hot
  bucket always outweighs a cold one, whatever the colours.
- Garbage becomes the default. Both layers off becomes both on: heat that is
  on must show something.
- A preset stores its canonical colours, so two equal presets compare equal
  (KSettings compares values as JSON).

**The default** is the heat the page always had: traffic light,
`green 1 · yellow 2–3 · orange 4–7 · red 8+`, the old colours, strengths
within 2 points of the old tints. `tests/js_heatpalette_logic.mjs` pins it,
count by count, against the old rule.

**Presets are theme-aware.** Each has a dark ramp (every dark-tone theme: dark,
high contrast, dusk, ember) and a light ramp (light and paper); `heatpalette.js`
picks by the theme's tone (`KSettings.effectiveTone()`). The sequential ones (viridis, warm, blues,
grayscale) run from the background toward full contrast, so the hottest
bucket is always the strongest mark: on the light theme the ramp runs the
other way. Warm is inferno on dark and a yellow-orange-red ramp on light.
N buckets sample the ramp evenly in OKLab, so a 4-bucket traffic light gets
its four stops exactly. **Custom** is exactly the colours picked, on every
theme.

**The light theme draws heat its own way** (`heatpalette.js` `looks`). Dark's
translucent fills glow on the dark page, but on white they were pastels of
one lightness, so red read like orange and yellow like green. On light each
level is a clean wash of its own hue whose strength rises with the level, from
0.45 to 1 times the opacity setting, so a cold part is a visible pale wash and
the hottest the strongest. No wash is darker than luminance 0.78: a wash that
would be is lowered until it is not, so every light syntax ink (luminance 0.13
or less, `settings.js` `RULES.light`) keeps 4.5:1 on it. The floor holds on any
custom page down to luminance 0.84, where the washes grow faint and differ
mostly by hue; on a darker custom page it falls to 0.93 times the page's own,
so a little wash remains. There the inks' contrast is the page's own choice,
and a wash costs them up to about 7 % of it. An underline in the bucket's
colour was tried and dropped, because under C text it read as an underscore or
an error squiggle. Only the hottest bucket's lane cell is solid, with the more
readable ink for its digits; a fill of middling strength reads under 4.5:1 with
either ink, so at a low gutter opacity the cell is firmed up until one reads
4.6:1 (a custom colour that no strength brings there keeps the strength that
reads best). A colder cell is a pale fill with its own colour, darkened toward the
ink as far as it takes to read 4.6:1, as its digits (a pale preset such as
grayscale needs nearly the whole ink); on a custom page too dark for the dark
ink to reach that, the digits take the more readable of the light and dark
inks. Dark and high contrast are unchanged.
Editing any colour turns the palette custom, keeping the other colours as the
current theme shows them.

**The words follow the palette.** The heat toggle's tooltip and the
`src.heat` help text describe the live palette in plain colour names
(`HeatPalette.describe`), custom colours included.

## Two editors, one value

- **Header.** The palette button sits in the heat capsule (`#srcHeatCtl`),
  right of the `SASS heat` toggle. Its face is a strip of the live colours,
  dimmed while heat is off. It opens a popover (`#hpPop`, placed by
  `Panes.placePop`): preset, scale, one row per bucket (a lane-cell preview
  with a count, a code sample under the inline tint, the threshold, the
  range, remove), `+ color`, a note with this function's hottest line and
  sub-expression, the two strength sliders, the two layer chips, and `Reset
  to default`. `in Settings` opens the dialog at the same row.
- **Settings dialog.** Source pane → `SASS heat colors`: the same editor,
  mounted by `HeatPalette.mountEditor(host, {row})`, with the row's reset
  (`↺`) and changed dot. `settingsdialog.js` only hands it the row.

Both write `KSettings.set`; the effects run in `KSettings.on`
(docs/SETTINGS.md, "the one rule"). An edit in one editor shows in the
other at once. Sliders and colour drags commit once per animation frame.
Editors update in place, so a control under the pointer or the caret is
never replaced.

**Keyboard.** Enter or Space on the palette button opens the popover with
focus on the first control; a mouse click focuses the popover itself. Tab
walks the controls, the arrow keys switch the scale, Esc closes and returns
focus to the button. A click outside closes it too.

## How it paints

- `webui/heatpalette.js` generates the CSS at run time into two `<style>`
  elements. `#ksHeatPalette` holds `.monaco-editor .mn-heatN` (inline) and
  `.monaco-editor .cgmr.mn-hgN` (lane fill plus the ink colour with the
  better WCAG contrast over the blended fill). `#ksHeatLabels` holds one
  `::before{content:"N"}` rule per distinct count face; it only grows. The
  CSS files stay free of colour literals (`extra-tests/kernelscope/test_settings_ui.py`).
- A change of colours, strengths or theme rewrites the style only. The
  decorations repaint only when `HeatPalette.structureKey` changes:
  thresholds, scale, layers.
- `app_source.js paintHeatLane` builds the lane from `SrcLevels.totals(path)` and
  hands it to `SrcView.setGutterDecos`. `SrcView.setGutter(on)` shows or
  hides the lane. An edited, not yet rebuilt editor shows no counts (they
  belong to the last build) but keeps the lane's width, so the text never
  shifts sideways while you type or build (`extra-tests/kernelscope/test_cls_ui.py`).
- The lane is Monaco's **glyph margin**, left position. Why: it is the far
  left column; Monaco gives it its own mouse target
  (`GUTTER_GLYPH_MARGIN`), so hover and click never
  collide with the text or the folding chevrons. The line-decorations lane
  was rejected: the folding chevrons share it. The cell's number is sized
  with container units, so it fits the cell at any code font size.

## Code map

| File | Owns |
|---|---|
| `webui/heatpalette.js` | the value, presets, bucket mapping, words, generated CSS, the editor, the header button and popover |
| `webui/heatpalette.css` | the capsule, the lane cells, the popover and editor layout (tokens only) |
| `webui/srclevels.js` | line totals (`totals`, `maxTotal`, `capped`) and the lane's hover and pin (`hoverLine` / `pinHit` with `gutter`) |
| `webui/srcview.js` | the glyph-margin lane (`setGutter`, `setGutterDecos`) and the `gutter` zone on hover and mousedown |
| `webui/app.js` | `paintHeatLane`, the inline heat in `paintSrcParts`, the repaint wiring in `wireSrcHeat` |
| `webui/settings.js` | the `src.heatPalette` spec and the `heatpalette` type |

## Tests

- `node tests/js_heatpalette_logic.mjs`: the pure half (normal form, the
  default against the old rule, clamps, presets, relative math, words,
  colour names, count faces, ink).
- `extra-tests/kernelscope/test_heatpalette_ui.py`: the lane (counts, faces, hover, pin,
  width given back, no whole-line tint anywhere), tints under heat, the
  popover and the dialog editing one value, layers and theme.
- `extra-tests/kernelscope/test_srclevels_ui.py`: lane counts with and without `all levels`.
- `extra-tests/kernelscope/test_line_gutter_ui.py`: the line's text joins nothing and its
  number joins the whole line, with no popup; the text joins again with the
  lane off. `extra-tests/kernelscope/test_import_ui.py` checks the number lights an imported
  Python line's IR ladder rows.
- `tests/test_live_ui.py::test_sass_heat_mode_tints_by_instruction_count`:
  the inline tints on a real artifact.

## Known limits

- With the default absolute thresholds, most line totals in a real kernel
  are 8 or more, so the lane is mostly red. The default keeps the old look
  on purpose. The relative scale spreads the lane over the function's own
  range.
- With the lane off, the line's text is the only way to light a whole line,
  so it does, and the behaviour depends on the lane's setting.
