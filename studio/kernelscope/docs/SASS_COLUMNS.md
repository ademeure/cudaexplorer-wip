# SASS pane columns: one registry, one header

Every cell left of the SASS text is a **column**: the instruction number,
the control bits, the live-register count, the bytes in flight, the measured
wait, the pipeline, the stall (S/Y), and any column a module adds (register
banks, ncu stalls and executed counts). `webui/sasscols.js` (`window.SassCols`) is the registry; the row
renderer (`sassflow.js rowHtml`) draws the cells of the columns that are on
and have data, in the reader's order, and a thin sticky **header line** above the
listing names them, aligned with the cells.

A new column plugs in with `SassCols.register`. Nobody edits `rowHtml` to
add a cell. The reader can put the columns in any order (the columns menu's
grips); `order` is the default.

## What the reader sees

- **The header** (`#sassColHead`, sticky under the pane title and any strip
  that sticks above it). `sasscols.js` measures that offset again whenever
  the title or a strip above changes size (a note arriving that wraps the
  view strip onto another row), so the strip never covers it. One short label per drawn column, placed over the
  cells by measuring a painted row, so a column's own CSS, the fonts and the
  blocks view's card inset line up without a width table. Labels align with
  the cells' content box: a number column's label ends where its values end
  (not at its padding or divider line), a text column's starts where its
  text starts. A label wider than its column may spill over empty
  neighbouring space, never over another label's text, nor past the middle
  of the label before it (where a pointer aims for that label), nor into the
  room after that label's text where its `×` goes. One that still does not
  fit takes its `short` form (`B in flight` → `bytes` whenever the bytes
  column fits short counts), and only then ends in an ellipsis (full name in
  the tip).
- **The columns fit the listing**.
  `sassflow.js` `fitColumns` sets the widths on `#sass` before the rows
  paint, so nothing moves while you read: `#` is as wide as the listing's
  biggest number or address (`--sc-num-ch`), the ctrl column drops a
  sub-cell that no row uses (classes `sc-no-wb`, `sc-no-rb`, `sc-no-q`) and
  narrows its wait cell to the widest wait (`--sc-cgq`), and the bytes
  column is as wide as its biggest count but never narrower than its short
  label, 4 characters (`--sc-mem-ch`), counting an estimate's trailing `?`. The pipe column
  fits its longest name when the answer lands (`panes_sass.js`
  `fitPipeColumn`, `--sc-pipe-ch`). Diff mode keeps every ctrl sub-cell,
  because a reference row may use one the listing does not. The bytes
  column is offered only when some row has bytes in flight or a `?`.
- **One gap between columns.** Every column ends one `--sc-gap` (1ch of the
  row's font, a registered length so a smaller-font column keeps the same
  gap in pixels) before the next column's first mark. No column draws a rule
  of its own, because `sass.colLines` draws them all.
- **Hover a label**: its one-line tooltip, the column's cells tinted in the
  rows, and a small `×` beside the label that hides the column (an overlay:
  nothing moves). The label's box (often its whole column) is its hover
  target, so the `×` sits outside it, flush against it (no blank header
  space to cross on the way), and never over any label's text or the end
  group; it prefers the side where the text meets the box edge. A label
  packed between two others' text gets no `×`: the columns menu and the
  header's right click still hide it.
- **A column with sub-fields** (`parts`; today ctrl and S/Y) shows a
  **key** instead of a tooltip, 200 ms after the pointer lands on its label
  or at once when the label takes keyboard focus: one line per sub-field in
  the cell's order, each starting where that sub-field sits in the rows,
  with a sample in the cell's colours — ctrl: `↑2` write barrier, `↓1` read
  barrier, `w03` wait (`w2` one scoreboard, `¬2` all but 2); S/Y: `13` stall, `Y` yield. Escape or leaving the
  header closes it. It is help, so it follows the help-tips setting
  (`ui.helpTips`).
- **The S/Y column**, just left of the SASS text (right of `lat`, or of `pipe`
  while `lat` is off, in the default order), is the control word's stall and yield. The count comes first, alone and right-aligned in 2
  characters: ` 7` = 7 cycles before the warp's next instruction may issue
  (no `S`). Then the yield sits in a 1-character place of its own, at the
  same x on every row: `Y` when the warp yields, blank when not. The count
  and the Y wear the cell's stall tier (≤1 green, 2–5 blue, 6+ orange), the
  same colour; the fixed place is what makes a Y stand out. The cell is
  3.4 characters wide (2 + 0.4 gap + 1), as wide as the old `S13` / `Y4`
  cell. Its tooltip, a row tip shown while `ui.rowTips` is on (SETTINGS.md
  "Help tips"), spells the word out ("stall: 4 cycles before this
  warp's next instruction may issue; Y: the warp yields"). Its label,
  `S/Y`, reads in the cell's order and is no wider than its values. In
  diff-vs-ref mode a cell whose stall or yield differs from the reference
  row's is underlined dotted, whatever the ctrl column shows, and its
  tooltip adds the reference's word. `ctrlwait.js` `stallCellHtml` is the
  one spelling: the listing and the SASS edit mode's repaired rows
  (`sassedit.js`) both draw it, and a repaired row's diff mark is judged on
  its repaired word.
- **Click a label** when it has a second face: `#` swaps instruction numbers
  and hex addresses (`sass.instructionNumbers`); a column registered with
  `expanded: true` toggles its details. Such labels are underlined dotted.
- **`+name` chips** at the header's end: the columns you turned off that are
  normally on (the default of the state behind them: the ctrl gutter's diff
  mode switch is off by default, so no chip there) and have data here. One
  click shows the column again.
- **`columns ⌄`** at the end (or a right click anywhere on the header): every
  registered column with a checkbox — hidden ones stay listed, columns with
  no data here say why — a column's own switch (`#` | `hex`, compact |
  details), and a link to Settings › SASS pane › Layers. The button is the
  line's one control, so it reads a step brighter and bigger than the
  column names, with a faint rim.
- **Reorder** in the same menu: it lists the columns in their current order,
  left to right from the top, each with a grip. Drag a grip up or down (the
  row follows the pointer; the drop saves), or focus a grip and press ↑ / ↓
  to move that column one place. The listing, the header and the `+name`
  chips follow at once. `Default order` (in the menu's foot, shown only
  while the order is not the default) puts every column back.
- **A narrow pane.** The gutter columns keep their widths, so
  in a pane under about 720 px the opcode and operands were cut at the card's
  edge with no scrollbar. A column that sets `narrowAt` (px) steps aside while
  the pane (`#sassPane`) is narrower than that: `bank`, `B in flight` and `ncu`
  do, at 720 (the table is `NARROW_AT` in `sasscols.js`; a module's own
  `narrowAt` wins). Nothing the reader chose changes: the stored setting stays
  on, the column shows as hidden the same way as a column the reader turned off
  (a `+name` chip, an unticked box in the menu whose note says the pane is
  narrow), and the listing redraws when the pane crosses the width (a divider
  drag redraws only when the set of hidden columns changes). Asking for it back
  (the chip or the box) keeps it back at any width: that choice is remembered
  per browser (`localStorage` `ks.sass.colForce`), and hiding the column on
  purpose clears it. One threshold covers all three, and
  `wait`, `live`, `ctrl`, `pipe` and `S/Y` stay because they are the reason to
  open the pane. Reversible: remove an id from `NARROW_AT`.

The header shows for every flow listing (list and blocks views, diff mode);
it hides in the SASS edit mode and for artifacts without flow data.

## Pipe stats and folding every block

`pipe stats` sits on the header line's right end, left of `columns`
(`SassCols.tools()` is the slot). Folding is in the pane's title:

- **`pipe stats ⌄`** (`sassstats.js`, `window.SassStats`; shown when the
  serve answers pipes). Its panel sits under the header line, above the
  listing at its left, and is closed on a fresh browser, as the SM Latency Model
  is:
  the function's instruction count, blocks (those of the rows
  on screen: the hidden dead padding at the end counts none) and pipes, one
  stacked bar (a segment per pipe),
  and a row per pipe: its swatch, name, count, share, a bar
  against the biggest pipe, and its opcodes (`FFMA 98 · FMUL 12 · +2`; the
  hover lists the full forms). Until all rows have answers, the panel shows
  “Loading pipe stats…” with an elapsed clock in its reserved space.
  Physical counts split flexible instructions evenly between their pipes and
  count dual instructions once on each pipe. While it is open the button is blue. The
  button closes it, and so does the `✕` at the panel head's right end; the
  choice is kept (`sass.pipeStats`). The panel is not sticky (a scroll takes
  it away and leaves the header). Opened, it never moves the listing on its
  own. It shows whenever
  the serve answers pipes (`/api/status` `sass_pipe.pipes`, known before a
  listing paints), it paints in the same task as a new listing, and it keeps
  one height while its rows fill in: about a third of the pane (less the
  footer while the SM Latency Model docks there), at most 262 px, so a
  short pane keeps rows to read. A kernel with more pipes than fit
  scrolls inside the panel.
- **Per physical pipe** (`physical pipes` in the panel head, on by default,
  `sass.pipeStatsPhysical`, on every arch). Every pipe column name has one
  physical pipe, and several names may share one: `alu` is the ALU,
  `fma-heavy` FMA heavy, `tma` the TMA, and so on (`sassstats.js`
  `byName`). Flexible FMA instructions count half on FMA heavy and half on FMA lite.
  On sm_120a, ALU-lite forms likewise count half on ALU and half on FMA heavy.
  A row whose pipe counts flexible instructions half names that part of its list “half this pipe”, and then the rest
  “always this pipe”; a row with no flexible instructions lists its instructions without a section name.
  A dual instruction occupies both pipes and counts once in each pipe's list of
  instructions that always take it; `fma-dual` therefore appears on both FMA heavy and FMA lite. Physical
  shares can sum above 100% because of dual instructions.

  FMA heavy, FMA lite, ALU and Uniform appear first, under “Fixed latency”.
  A divider separates “Other pipes” below them. The remaining rows are ordered by
  count, as are all rows with physical pipes off. On sm_70, sm_72, sm_75 and sm_80
  FMA does not switch and remains one FMA pipe. Control instructions retain the
  unit supplied by the serve, so BRA is CBU and UMOV is Uniform. NOP and barriers
  occupy an issue slot without a physical pipe. The panel reserves its height and
  waits for the catalog before drawing its rows.
- **A block header's pipe mix.** In the blocks view, a slow hover on the
  header of a block of more than 8 instructions (on the tip layer's clock
  and speed gate, `KTooltips.latch` and `ui.tipIntent`, as every hover
  card: a quick pass shows nothing) shows a small card: the block's bar and
  each pipe's count. A merged region's card also says which blocks it joins,
  and the header's own tip says it only when no card will open (no pipe
  data, or a block of 8 or fewer), so one popup shows, never two or none. An
  edge chip or `↺ loop` in the header shows its own tip instead of either. Off with the tooltips
  switch; a scroll, Escape, a press or a new listing closes it (or the
  pending one).
- **Every row's pipe is the `pipe` column's**: its pipe catalog entry
  (`Panes.pipeOfRow`), the name the SM Latency Model (1 Warp) shows, or that entry's
  physical pipe. A row the catalog has not answered
  yet counts as pending and a form it has nothing for as `no pipe data`,
  both named under the bar, never folded into a pipe. This is a count of the
  listing, not static analysis or a simulation: the SM Latency Model's walk
  is where steering meets contention.
- **Fold every block** is available in blocks view. The header's [fold menu](TOOLBAR.md#the-fold-menu)
  collapses or expands every card. `sassblocks.js` saves the state for each kernel and function.
- **`columns` always shows, as the whole word**, so a reader always knows where to change the columns, at every pane width and page scale
  while the header is there. It never becomes an icon, is never cut, and stays
  while another function's listing is on its way and while every block is
  folded. The one exception, the open SM Latency Model panel in a very short
  pane, is under "Short of room" below. The group it ends sticks to the pane's right edge by CSS alone
  (`sasscols.css .sc-end`). When an instruction too long for the list view
  scrolls the pane sideways, the header line is as wide as the rows, so its
  labels move with their cells and the group stays in view.
- **Short of room** (`sasscols.js placeEnd`; a wide wait view narrows the
  code column) everything else gives way, in this order: the tools drop their
  words, the tools leave the line, the `+name` chips leave it (the columns menu
  lists those columns too), and the label of a column right of the text is cut.
  When even that does not fit beside the labels (a narrow pane), the end
  group takes a second line under them (`.sc-wrap`), whole where it fits
  there; on a pane narrower still (two panes side by side in a 430 px
  window) it sheds the same way on its own line. The group sticks to the
  pane's visible right edge, so when something wider than the rows (a view
  strip of many ktime shards) scrolls the pane sideways, a label right of the
  text gets the room the scroll leaves beside it (the rows themselves never
  scroll the comments into view: their cells shrink to fit); whether the group
  takes a second line is judged unscrolled, so a sideways scroll never moves
  the listing down. With no such label, what the group sheds is judged
  unscrolled too, so it fits right of the code at any scroll. A scroll moves
  the group and those labels without painting the header again, unless it
  gives back the room of a label the group had removed. The button stops
  growing with the SASS text at 14px, where its word still fits the narrowest
  pane (120px). In a pane short enough for the footer to reach the line, the
  line stacks above it (`.sc-over-foot`), so the footer's top goes under
  `columns`; elsewhere it stays under the footer and the pane divider's grip.
  The one exception is a footer holding the open SM Latency Model panel: the
  panel's grip and close button, which give the room back, stay on top and
  cover the line where they meet (`sasscols.css`), and
  dragging the grip down or closing the panel brings `columns` back.

## The wait column (median by default)

A `ktime` capture that matches the listing fills the `wait` column (on by
default, `sass.ktimeGutter`). Each measured row reads one number, its
**median** wait in cycles, with nothing beside it, because the
three-slot `min avg max` face was hard to read.

- **The number** is the Warp timeline's `SASS cells` statistic (the view
  bar's select, remembered as `kt.stat`: one state): `median` (the default), `avg`, `max`, or `both` (the median, and
  the Timeline ranks by the max). The cell's bar, its heat and its bold
  face at half the longest wait follow it, but a cell that prints 0 (a
  wait under half a cycle) keeps its bar and is never bright or bold.
  A long wait is marked in its cell only, never on the whole row, because
  row highlights are kept for other things. The strip
  in the Timeline tab keeps the report's median ranking under `avg` and
  `median`.
- **Hover a cell**: a card on the title layer's clock and switch (a quick
  pass shows nothing; a plain cell's card is a row tip, shown while
  `ui.rowTips` is on, and a cell whose card holds a doubt, a number that
  reads 0 only because of the threshold, a loop or sample scope, another
  shard's number, a wait moved off the row or a whole wait loop's number,
  always shows it; the threshold behind a `%0` share or a least of `0` in
  the `zero` and `range` views is the same for every cell, so the column's
  header help says it once) with every statistic in two columns, `median · mean`,
  `min · max`, `no wait · warps` (the share of measurements at ~0 and the
  sample count; `firings` under a warp focus), then what it waited on, its
  share of the median warp, the bar against the biggest wait, the loop and
  sample scope, where it was measured, its shard, and "click to pin". The
  cell's plain `title` holds the same lines (sassflow.js `ktCard`); a click
  still pins the point's copyable details.
- **Wider views** (`sass.waitsView`; Settings › SASS pane › Layers): the
  number alone (`one`, the default), with the share that did not wait after
  it (`zero`: `580 30%`), or between the min and the max (`range`: the
  least and the most smaller and muted either side, `0` in the left slot
  when the least is ~0; under `max` the right slot stays blank). Once
  any row has a spread (two or more measurements that differ) every cell of
  a wide view takes its slots, so the numbers stay in their columns
  (tabular figures), and the header names the slots (`min med max`,
  `med %0`, `min avg max`). A click on the column's label flips the number
  alone ↔ min and max.
- **The columns menu's wait row** offers the useful pairs of statistic and
  view in one switch: `med`, `med %0`, `min med max`, `avg`, `max`. A pair
  the Timeline's select made (say `avg` with min and max, or `both`) lights
  none of them and still shows.
- **Waits only.** A SASS block's or a bracket's number is the span's
  cycles, not a wait at its first row, so no cell shows one (the ⚑
  column, the card and the timeline carry spans). A span that starts on a
  wait's row rides beside that wait on one pc and reads the wait plus its own rows; the cell there
  is the wait's. Hovering the row still lights both bands.
- **~0 is no wait.** A measurement of at most **2 cycles**
  (`Ktimeline.ZERO_CY`) is no wait: the card's `no wait` and the `%0` slot
  count them, and in `min med max` the left slot reads `0` (their share is
  in the card and `med %0`, never a second number under `min`). A row where
  every measurement is ~0 shows a quiet `0` and no bar.

Why 2 cycles: ktime subtracts its own clock-read constant from every wait.
On real B300 captures (thousands of samples at points with nothing pending) a point that
waits on nothing measures 0 or 2 cycles, 3 rarely, and the smallest real
dependent wait starts near 4. So 0–2 is the calibration floor, not a wait.

## The lat column (the SM Latency Model's one-warp cycles)

The `lat` column, off by default, shows where latency goes according to the SM Latency Model
([PIPELINE_VIEW.md](PIPELINE_VIEW.md), "The model"). `lat` (`webui/sasslat.js`, `sass.col.lat`, order 92) stands directly left of `S/Y`,
with `pipe` left of it, so no column may take an order between 92 and 95. It shows on each row
the cycles from this instruction's issue to the next one's in the model's walk of one
warp, under the SM Latency Model's settings of the moment (global-load cycles, stall hides). The gaps add up to the walk's
total, so the big numbers are where the warp's time goes. The row's own cycle is in the cell's hover, and in the
second mode below.

- **Which row holds a gap.** A gap sits on the row it
  starts at, beside the stall count that covers it, so the two are equal where that stall is all that holds the next
  instruction. A long wait therefore stands on the row before the instruction that waits. The page defines the value once, in
  `SassPipeModel.issueGaps`.
  - The walk reads the listing top to bottom, so a block's last row runs to the first row of the block listed below
    it, and a branch target is nothing special: the row above it counts to it as if the code fell through. A branch, or
    an EXIT in the middle, has the gap to the row listed below it, never to its target.
  - The walk's first row has a gap like any other, and it issues at cycle 0. The last row that runs, the final EXIT, has
    no next instruction, so its cell is blank and its hover says why.
  - The `sass_pipe` tool's TSV prints the same number as `dt` ([LATENCY_MODEL.md](LATENCY_MODEL.md), "Scriptable inspection"). The TSV's
    `lat` is another number, the row's result latency.
  - The SM Latency Model draws the same gap as a bar that ends at the waiting row's issue, labelled with what held it.
    That bar lies on a time axis, so it stays on the row that waited.
  - The measured `wait` column still shows a wait on the instruction that waited, one row below the modeled gap that
    holds it.

- **Total so far** (off by default, the hidden setting `sass.latSum`). A click on the label, or
  "total so far" in the columns menu's lat row, shows on each row the cycles from the walk's start to its issue: the
  gaps of the rows above it added up, which is the row's issue cycle in the walk. The label reads `Σ lat`, and a click
  goes back. The walk reads straight down as if no branch were taken, so across a branch the total counts the rows a taken
  branch would skip, and after a loop's back edge it holds one trip through the body; the key's head says so. The colours
  still mark the rows whose next instruction waited, and since a total carries every doubt above it, each row from the first
  `≥` or `~` on shows its mark.
- **Looks.** Muted where only this row held the next one, by its own issue gap (the next row's `bind` is the gap or the
  start: its stall count, or an issue rule on top of it such as IMAD.WIDE's hold, a raw-yield-0 cycle or 64-bit
  issue slots), amber where the next row waited for something else (a scoreboard, a unit, a register bank or a control-flow
  instruction's own cost), bold on a tint where that wait is a tenth or more of the walk's last issue cycle. `≥` or
  `~` stands before the number on the first row whose gap ends at a cycle that is a lower bound or an estimate. Every later
  row carries the same doubt, which its hover says, so the mark is drawn once, where the doubt enters. The cell is
  as wide as the answer's widest number and mark (`--sc-lat-ch`).
- **Hover a cell**: the gap, the row's issue cycle and the next row, what held that next row in the model's own words
  (`SassPipeModel.whyOf`, the SM Latency Model's ISSUE card) or this row's stall and issue rule, the lower-bound and
  estimate reasons (`tWords`), and one line saying it is one warp's walk with one fixed global-load latency, a
  model, not a measurement. A trailing row that never runs is blank and says so.
- **Hover the label**: a key, shown on the help-tips setting like the other keys. Its head says what the number is
  and that it is only really useful for latency-bound code. Its lines say what it is not, each
  true of `pipemodel.py`: one warp's instructions alone, so no other warp competes for issue, pipes or memory or
  runs during a wait to hide it; one fixed latency per global load for its width (the key names the value in
  force), so no caches, misses, coalescing, bandwidth or contention; the register banks under the stall-hides
  setting in force (off, the default, a read drains only on the warp's issue cycles, as if other warps took its
  stalls), or, for an answer with no bank data, that the walk charged no bank cycles and why; the listing read top to bottom as if no branch were taken, so a loop body counts once; a model, not a
  measurement; misleading for code bound by throughput or bandwidth across many warps, because it times only this
  warp's own use of each pipe. An arch without a measured timing law adds a line saying so.
- **Cost.** Off, the column asks nothing and draws nothing. On, it reads the one answer the SM Latency Model and the
  bank column share (`SassPipe.peek` / `demand`, keyed on the listing and the settings), so it asks the serve only
  when neither has asked already, and it never holds the listing's draw: its cells are blank until the answer
  lands. A new global-load value or stall-hides setting asks the new answer and redraws the rows.
- **Fail closed.** A refused answer (a function longer than `/api/status` `long_function_rows`, a lost reply)
  shows `?` with the reason, as the bank column does.

## The comments column (your comments in inline SASS)

The `comments` column, off by default, shows the comments written inside inline SASS blocks
(`__sass__(...) { ... }`, [INLINE_SASS.md](INLINE_SASS.md)) beside the SASS they describe. `comments` (`webui/sasscomments.js`,
`sass.col.comments`, order 200) is the one column right of the SASS text (`side: "end"`). The columns menu and the
settings dialog's Layers group switch it, and so does the `×` beside its header label.

- **Its header label.**
  While the column is drawn, the header line reads `comments` right of the text, with the hover, the tinted cells and
  the hide `×` of every other label. Each block's comments start at their own place and most rows have none, so the
  label is not measured on a painted row: it starts where the leftmost comments of the listing start (`labelCh`), and
  stays there as blocks scroll by. The header's end group gives way to it ("Short of room" above): the words of
  `pipe stats`, the tool and the `+name` chips go first. With only `columns` left, the label is cut at its edge. A
  label that would keep under 24 px is left out, and the group then gets back what it had shed for it. Hiding the
  column with the `×` is undone in the columns menu, which lists it whenever the listing has comments. It is off by
  default, so no `+comments` chip offers it.

- **Where a comment goes.** The comments come from the user's own text (`FILES[].orig_source`) inside the block
  spans the serve stamped (`DATA.inline_sass.spans`); a row's line is its `src_line`. A body line is one instruction,
  so each of its rows is one instance of the block (an unrolled loop, an inlined call), and a comment on a block line
  that has SASS sits on each of that line's rows. A comment on a line with no SASS (a comment of its own, a label, a
  directive, the text after the opening brace or before the closing one) produces no instruction, so it gets an inert
  row with an empty SASS cell, in source order just before each row of the next block line that has SASS, or just
  after each row of the block's last such line when none follows. A `/* */` over several lines gives each line its
  own part, and a quoted string (a binder's C++, a `.mark "name"`) is never read as one.
- **When the scheduler reorders rows.** A comment-only row rides with the instruction it sits before (or after), so
  it moves with that instruction and stays beside it, but it may then no longer sit between the same neighbours as
  in the source. A comment on a SASS line stays on its row wherever that row goes.
- **Limits.** SASS written on a brace line belongs to no body line, as everywhere else in the page
  (`inlineSassSpanHas`) and in the marks tool, so a comment there gets a row of its own, and a block whose only SASS
  is on its brace lines shows nothing. A comment in a branch that an `#if` drops still shows, as a row of its own,
  since every comment in the block is shown. Two loaded files with the same base name show nothing, since whose text
  a row's line is in would be a guess (`basenameAmbiguous`).
- **Looks.** Muted italic. A block's comments start three characters after its own widest instruction (a `cm-b<k>`
  width rule per block, for instructions of at most 64 characters; a wider row's comment starts three characters after
  that row's own text), so a register token's padding never moves one. The comment is cut with an
  ellipsis where the row is too narrow, and in the blocks view the instruction still ends in its ellipsis at the
  card's edge. The hover holds the whole comment, its file and line, and for a
  comment-only row where it sits and why.
- **Absent when empty.** A listing with no commented inline SASS draws no column and lists none in the menu
  (`hideEmpty`). A block whose SASS is in another function's listing adds nothing there.
- **Cost.** Off, nothing is drawn, and the comments are read only when the columns menu opens, to decide whether to
  list the column. Reading them is one pass over the rows and one over each block's lines, once per listing; every
  row then looks itself up.
- **The inert rows.** A column hangs them through `around(rows, i)`. `sassflow.js` puts them in the list view's
  render items and `sassblocks.js` in its cards (and in each card's reserved height). An inert row has no `data-i`,
  so hover, selection and links never reach it; its left cells are the neighbouring row's own, hidden
  (`.sc-inert-cells`), so its empty text starts where that row's does.

## The ctrl column's wait cell

The wait cell is at most 4 characters (`webui/ctrlwait.js`, one pure module
that `sassflow.js` `ctrlCellHtml` and `sassedit.js` `ctrlCellFromFields` both
call), so the ctrl column is
at most 10.1 characters wide (2.8 + 2.8 + 4.5), and narrower when
no row of the listing needs a sub-cell or a 4-character wait:

| waits on | cell | why |
|---|---|---|
| nothing | blank | |
| one scoreboard (the typical case) | `w2` | its number, because a bare `w` would hide which one |
| two or three | `w03`, `w025` | the numbers |
| four (all but two) | `¬25` | the two left out: the numbers would be 5 characters |
| all but one (very rare) | `¬2` | the one left out |
| all six | `wALL` | |

The cell's `title`, a row tip shown while `ui.rowTips` is on, spells every scoreboard ("waits for scoreboards 0
and 3", "waits for every scoreboard except 2 (0, 1, 3, 4 and 5)"), and its
`data-sb` carries them, so nothing is lost: read them from `data-sb`, never
from the text. A malformed list (a repeat, a number outside 0-5) is spelled
raw so it looks wrong. Change the spelling in `ctrlwait.js` only, and the
column width (`.cgq` in `sassflow.css`) with it.

## Scoreboard focus (the ctrl column's chips)

The ctrl column's scoreboard sub-cells are click targets (`webui/sbfocus.js`,
`sbfocus.css`; `ctrlCellHtml` gives each one `data-sb`, its scoreboards,
and `data-sbt`, its role: `wait`, `wb`, `rb`). The serve walks the focus
(`src/lineinfo_split/sbfocus.py`, asked per click through `POST /api/sass_pane`
with `focus: {kind, at, sbs}`; `webui/sasspane.js`), and the page marks its
answer: the clicked chip at once, the rest when the walk lands, with a
visible wait meanwhile. Every walk follows the flow's
control-flow graph (`flow.blocks` / `edges`, the sass_sched cfg rules), never
the listing's order: a loop's back edge is followed, a row a branch jumps
over is not.

- **Click a wait chip** (in `w2` or `w03` the digit under the pointer picks
  that scoreboard, the `w` the whole mask; the digits of `¬25` and `¬2` are
  the scoreboards left out, so a click there picks the whole mask): the row lights amber, and the rows
  that set that scoreboard on a path reaching this wait with no other wait
  on it in between light violet (their `↑k` / `↓k` marked). A row that
  waits on the scoreboard and sets it again is a setter: its set follows its
  own wait.
- **Indirect, from the scheduler of record only.** A wait on an
  **unguarded** setter's write barrier also proves that every row of the
  setter's in-order **write-completion queue** issued before it on a path
  has written its result (the XU, FP64, LDS, LDSM, SHFL, LDTM queues,
  arch-gated; an XU op with a 64-bit operand has a queue of its own); a wait
  on any barrier of an unguarded setter proves the same of its
  **operand-read queue** (MIO, TMEM). These rows light a lighter, dashed
  violet. A queue row lights when SOME path from it through the setter to
  the wait passes no wait on its barriers; a path that does stops there
  (every older row of the queue is done too, on that path). It is one walk
  back from the wait per scoreboard, whose state per path is the
  scoreboards waited since and whether it has passed a setter (and whose
  queue it follows): linear in rows, however many setters or arms join.
  Which forms share a queue is `sass_sched.barriers` `cover_token` /
  `read_cover_token`, which the serve reads for the walk (`serve/sbqueue_ops.py`,
  also an op of its own for agents: `POST /api/sass_sb_queues {arch, ops: [form,
  ...]}` answers `kernelscope/sass_sb_queues@1 {ops, w: [token or null], r:
  [token or null]}`). It refuses an arch outside the sass-isa fleet
  (`rsi_core.arches`) and one the scheduler bundle carries no tables for
  (`ArtifactBundle.supported_arches`): the cover model's gates default every
  arch they do not name, so such an arch would get another arch's answer. The
  focus then lights the setters only, and its `queues_absent` names why. Each
  click asks the serve again.
- **Click a set chip** (`↑4`, `↓4`): the waits that retire it on some path
  light amber.
- **Never guessed.** What the graph cannot say is not lit, and the legend
  names it: an incomplete graph (an unresolved or indirect branch: the
  paths it misses are not followed), a CALL on the way (its body is not in
  the graph; the path stops there), a row without control bits (the path
  stops), no graph at all (nothing is traced), no answer about the queues,
  a guarded setter or one on no in-order queue (only the setter lights).
- **The legend**, an overlay at the pane's top right under
  the header, never left of where the code starts (the chips stay in view);
  it follows the pane's splitters and docking (a ResizeObserver) and hides
  while the pane is off screen: the rows as `#n` links (a click scrolls to
  the row), the queues by name (`XU results`, `MIO reads`), and what the
  walk could not follow.
- **Clear**: the same chip again, the legend's `×`, or Escape. The click
  never pins the row. A re-render or a scroll keeps the focus
  (`RowWin.onPaint`); another listing drops it.


## Registering a column

```js
SassCols.register({
  id: "bank",            // [a-z][a-z0-9-]*, unique
  label: "bank",         // header text, short
  title: "Expected register-bank conflict stall, with·without reuse",  // one sentence
  order: 40,             // left → right, see the table below
  defaultOn: true,
  available(flow, opts) { return !!flow && Array.isArray(flow.bank); },
  cell(ctx) {            // ONE span; must render on every row, blank or not
    const v = ctx.idx != null ? ctx.flow.bank[ctx.idx] : null;
    return `<span class="sc-cell sc-bank">${v == null ? "" : v}</span>`;
  },
  expanded: true,        // optional: the label toggles ctx.expanded
});
```

Register at load time from your own module (loaded after `sasscols.js` and
before `app.js`), and ship the width in your own CSS file:

```css
#sass .sc-bank { flex: none; width: calc(3ch + 8px); margin-right: var(--sc-gap); }
#sass .sc-bank.sc-blank { }        /* the blank cell of an inert diff row */
```

**Every row draws every column's cell**, blank or not, at a fixed width, so
the SASS text stays aligned. A cell whose value is zero should be quiet (blank,
or a muted dot), so the rows that matter stand out; keep `?` for
unknown.

### Fields

| field | | meaning |
|---|---|---|
| `id`, `label`, `title`, `order`, `defaultOn` | required (defaults: `label` = id, `order` 100, `defaultOn` true) | as above |
| `cell(ctx)` | required | the row's cell HTML |
| `available(flow, opts, base)` | optional | this listing has data; false = no cell, no label, and the menu says why. A throw counts as false (fail closed, logged once) |
| `why(flow, opts, base)` | optional | the menu's note when `available` is false (default "no data for this listing") |
| `note` | optional | the menu's short description (default: `title`) |
| `hint` | optional | the column setting's hint, which the settings dialog's search matches but does not draw (default: `title` cut to 90 chars) |
| `header(ctx)` | optional | custom label HTML, laid out over the column's full width (`ctx` = `{col, expanded, flow, opts}`); with a `flip`, mark the word the click changes `.sc-flipword` (the wait column's centre) |
| `expanded` | optional | `true`: the label toggles a wide mode; `ctx.expanded` tells the cell; state = hidden KSettings `sass.col.<id>.expanded` |
| `options` | optional | `{get(), set(v), list: [[value, label, hover?], …]}`: a small switch in the menu row; a choice's `hover` says what it shows |
| `flip` | optional | `{get(), set(on), label(on), title(on)}`: the label click flips a face (the `#` column) |
| `align` | optional | header label alignment: `"right"` (default, numbers), `"left"`, `"center"` |
| `short` | optional | a shorter label for when the full one does not fit (the tooltip keeps the full name) |
| `parts` | optional | the cell's sub-fields, in order: `[{sel, sample, cls, name, text}]` (`sel` inside the cell, `cls` the sample's classes); the label then opens a key instead of a tooltip |
| `keyTitle` | optional | the key's muted first line |
| `sel` | optional | the cell's selector inside a row (default `.sc-<id>`); the header measures it |
| `rowClass(ctx)` | optional | extra classes on the row (e.g. the comments column's `cm-row`) |
| `refCell(ctx)` | optional | the cell of an inert removed-reference row (diff mode); default a blank `<span class="sc-cell sc-<id> sc-blank">` |
| `blank()` | optional | override that blank cell |
| `setting` | optional | the visibility state when it is not `sass.col.<id>`: a KSettings id, a function returning one, or `{id, on(v), to(on, v)}` for a select |
| `fixed` | optional | always on; the menu shows a disabled, checked box |
| `menu: false` | optional | not listed in the menu (the diff mark) |
| `side: "end"` | optional | the cell sits right of the SASS text (in `ctx.endHtml`, which `rowHtml` puts after the text), with no line between columns, no grip in the menu and no place in `sass.colOrder` (it is always last, as drawn), and a header label only with `labelCh`: the comments column |
| `labelCh(flow, opts)` | optional | for a `side: "end"` column: where its header label starts, in characters of the rows' text past the text's start, or null for no label. Its cells are not measured, because they may start at another place in each block and most rows may have none. Set `align: "left"` with it |
| `hideEmpty` | optional | `true`: while `available` is false the menu lists no row for the column at all |
| `around(rows, i)` | optional | the column's inert rows beside row `i`, `{before: [item], after: [item]}` or null; each draws as a row with no `data-i` whose cell is `inertCell(item)`, with the classes `sc-inert` and `inertClass(item)` |

### `ctx`, per row

`{ins, i, idx, flow, opts, layers, M, SD, dm, writes, expanded, rowCls}`

- `ins` the row record (`split_insns[i]`), `i` its array index (label rows
  count), `idx` its flow index (`flow.ctrl[idx]`, `flow.live_counts[idx]`;
  null on a label).
- `flow` the function's `sassflow@1` object, `opts` the render options
  (`opts.insns` = the listing rows), `layers` = `SassFlow.layers()` of this
  render, `M` = `SassFlow.buildIndexMaps(insns, flow)`.
- `SD`, `dm`: the diff-vs-ref module and this row's mark (null outside diff
  mode); `writes`: the registers this row writes.

A removed reference row's `ctx` is `{ref: true, row, ctrl, ordinal, kind, e,
refMark, layers}`.

### The order is one KSettings text

`sass.colOrder` (hidden, SASS section) holds the menu's column ids left to
right, comma-separated; `""` is the default: every column by its `order`.
`Default order` and a settings reset write `""`, and saving the default
order writes `""` too, so a stale list never pins the columns. A column the
list does not name (a module registered after the order was saved) goes
right after the column before it in the default order (first when none).
The diff mark (not in the menu) never moves. A change re-renders the
listing. When `lat` moved beside `S/Y`, an order a browser had
saved before was changed the same way, once (`settings_migrate.js`
`migrateLatBesideStall`): `lat` goes directly left of `S/Y`, and `pipe`
moves only if it stood right of `S/Y`. A later drag stays.

### Lines between the columns (optional)

`sass.colLines` (bool, **off** by default; SASS pane › Listing, "Lines
between the SASS columns") draws a thin 1px line between every two drawn
columns and before the SASS text, in any order and with any columns
hidden. It is one background image per instruction row (`#sass.sc-lines`,
`sassflow.css`), whose stops `sasscols.js` (`sepXs`) puts in the middle of each
gap between two cells' content boxes, measured on the row the header
measures: no border and no margin, so no column moves and no row grows.
A highlighted row keeps its lines (the image is `!important`), and the
bytes column's own divider gives way to the line beside it. The colour
is the `--sc-sep` token (`#5a6472` dark, `#b4bcc6` light, from `studio/kernelscope/scripts/gen_theme.py`).

### Visibility is one KSettings key per column

A registered column's visibility is `sass.col.<id>` (bool, default
`defaultOn`), defined at registration through `KSettings.define` in the SASS
pane section, group Layers: the settings dialog, search, export/import and
reset treat it like any other setting. The header's `×`, the `+name` chip,
the menu checkbox and the dialog row all write that one key. A change
re-renders the listing.

The built-in columns keep the layer settings they always had, so their
older controls (the ⋯ drawer's `show pipe` and `B in flight`, the dialog's
Layers rows) are the same state:

| id | label | order | state | notes |
|---|---|---|---|---|
| `diff` | Δ | 5 | diff mode | the diff mark; not in the menu |
| `mark` | ⚑ | 7 | `sass.col.mark` | `sassmarks.js`: Timeline marks and brackets; a click on a cell opens its menu and never pins the row ([INLINE_SASS.md](INLINE_SASS.md) §17) |
| `num` | `#` / `addr` | 10 | always on | click: number ↔ hex (`sass.instructionNumbers`) |
| `ctrl` | ctrl | 20 | `sass.ctrlGutter` (`sass.diffCtrl` in diff mode) | hover: the key of its three sub-fields (barriers, waits); click a scoreboard chip: the scoreboard focus (above) |
| `live` | live | 30 | `sass.liveDisplay` ∈ {total, both} | off by default |
| `bank` | banks | 40 | `sass.col.bank` | `sassbank.js`: `<n>+<m>` (even+odd, `2+1`) register-bank reads per fixed-latency row, coloured by class, from the pipeline model ([PIPELINE_VIEW.md](PIPELINE_VIEW.md) "The bank column") |
| `memory` | B in flight (`bytes` when crowded) | 50 | `sass.memoryFlight` | global-load bytes per warp still on their way after the row; `512?` is an estimate (it assumes the warp took the branches above the same way and every lane loaded, that a join holds the fullest of each scoreboard's ways in, that a nonzero `DEPBAR` leaves the newest loads (loads on one scoreboard complete in issue order), that a callee's own loads and waits are not counted at its return site, and that a subroutine's entry holds what was in flight at its calls), zero is an empty cell, and a bare `?` means this instruction or one above has no control bits ([SASS_TRANSFER.md](SASS_TRANSFER.md)). The serve counts it (`sassmemory.py`, POST /api/sass_pane once per listing) and the pane holds its first draw for the answer; a listing over the serve's request limit shows `?` in every row, with the reason |
| `wait` | wait (`avg`, `max`; `min med max`, `med %0` in the wider views) | 60 | `sass.ktimeGutter` | shows when a ktime capture matches the listing; the number is `kt.stat` (median by default), the face `sass.waitsView`; label click: the number alone ↔ min and max |
| `ncu` | ncu | 65 | `sass.col.ncu` | shows when a profile's per-row page is of this listing ([NCU_SOURCE.md](NCU_SOURCE.md)) |
| `exec` | exec (`exec/warp`, `exec/launch`, `exec %`, `threads`) | 66 | `sass.col.exec` | off by default; `ncusource.js`: how many times the instruction ran, from the same page as `ncu`; the menu's switch (`sass.exec.mode`) picks in all, per warp, per launch, the share of the kernel or the threads that were active ([NCU_SOURCE.md](NCU_SOURCE.md) "The exec column") |
| `pipe` | pipe | 90 | `sass.pipeline` = text (names grey; `sass.pipeColours`: in their pipes' colours) | always drawn, CSS hides it until a pipeline is known |
| `lat` | lat | 92 | `sass.col.lat` | off by default; `sasslat.js`: cycles from a row's issue to the next one's in the SM Latency Model's one-warp walk ("The lat column" above) |
| `stall` | S/Y | 95 | `sass.col.stall` | ` 7` stall, ` 7 Y` stall + yield (the Y in its own 1-character place); on in diff mode too (the reference row's stall on removed rows). A saved custom order without it puts it right after `lat`, its default neighbour |
| `comments` | comments | 200 | `sass.col.comments` | off by default; `sasscomments.js`: right of the SASS text, the comments written inside inline SASS blocks, absent without any ("The comments column" above) |

The columns menu's pipe, bytes, ctrl and S/Y rows each switch their column between muted grey and colour, as the
`#` row switches `#` and hex: `sass.pipeColours` (grey by default), `sass.memoryBlue`, `sass.ctrlColours` and
`sass.stallColours` (in colour by default). Each sets a class on the page's body (`pipe-colours`, `memory-grey`,
`ctrl-grey`, `stall-grey`) that the stylesheets read. A hideable column's header offers its hide × on hover, beside its
label; between close neighbours the × may sit against the label, its clear rim over the label's edge.

In diff-vs-ref mode `live`, `memory` and `wait` are off (the reference side
was never measured); a registered column decides for itself in
`available` (`SassDiff.enabled()`), and draws `refCell` / a blank on the
removed reference rows.

A column that is off costs nothing until it is turned on: the page neither asks the serve for its answer nor holds the
listing's draw for it. The bytes column's answer (`POST /api/sass_pane`) is asked only while it
draws (`sasspane.js wanted`): turning it on, or widening the pane past its step-aside width, asks with the redraw
(`app_sass.js holdSass`). The footer's range readout asks for the same answer when it first shows the sums it carries
(`sassrange.js`), and that answer redraws nothing while the column is off. The pipe answers (`POST /api/sass_pipes`)
are asked only while the pipe column or the pipe stats panel shows (`panes_sass.js pipesWanted`); turning either on
asks for the rows drawn then, patched rows too, and a block's hover card asks as it opens (`askShownPipes`). With the bytes
column off, a lost answer's retry asks again only for the listing the readout asked for. The ncu and exec columns' profile (`POST /api/profile_source`) is asked only
while one of them draws (`ncusource.js wanted`): the columns header's question whether a column turned off has data
reads only an answer in hand, and the columns menu asks as it opens. The bank and lat columns ask only while on
(`SassCols.isOn`). A column stepped aside for a narrow pane counts as off: the header's "+column" offer for it shows
once its answer is in hand, and widening the pane asks.

## API

```js
SassCols.register(def)            // add or replace a column
SassCols.get(id), columns()       // one column, all of them in order
SassCols.isOn(id), setOn(id, on)  // the visibility state
SassCols.isExpanded(id), setExpanded(id, on)
SassCols.plan({flow, opts, layers, SD})   // the columns one render draws
SassCols.cellsHtml(ctx, cols)     // one row's cells (THE rowHtml hook)
SassCols.refCellsHtml(ctx, cols)  // an inert reference row's cells
SassCols.blank(id)                // one blank cell
SassCols.onChange(cb)             // cb(id) on any column/visibility change
SassCols.setPlan(cols, base)      // the header names these (sassflow.js)
SassCols.refresh(), openMenu(), closeMenu(), shown()
SassCols.order()                  // every column id in the reader's order
SassCols.setOrder(ids), moveCol(id, delta), customOrder()   // sass.colOrder
```

A page without `sasscols.js` (the node and DOM test harnesses that load
`sassflow.js` alone) still draws the built-in columns, from the same
definitions in `sassflow.js`, with no header.

## Testing a column

A column's test should build a listing in the real page and check the header against the cells: one label
per drawn column over its cell (a number label ending where the values end), the `short` form, the key of
any sub-fields lined up with them, the `×` and the `+name` chip round trip, the menu, reordering (a grip
drag, the arrow keys, `Default order`), and the column's cell and its re-render.
