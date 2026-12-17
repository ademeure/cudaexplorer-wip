# The SASS pane's pipeline view

## First look

The SM Latency Model (1 Warp) is closed by default, and while it is closed nothing is asked. **SM Latency Model** in
the SASS header (or its ⋯ drawer when the header is narrow) opens it, and the choice is kept (KSettings
`sass.pipeView`), so a person who chose it sees it open by itself on later loads where the serve has a pipeline
model (`/api/status` `sass_pipe.available`). On a serve without one a stored choice leaves it closed and nothing is
asked until a person opens it, and then it says why it cannot answer. The header's button closes
and opens it, and so do the palette's SM Latency Model entry and the settings page's switch, which show whether the
view is open rather than the stored choice. Only a person's own open shows it on a serve without a model: a
reset, Reset all, an import or another tab's change restores the stored choice and nothing more. Open, it asks
for each listing at once while its SASS pane is on screen (a hidden pane, or another pane maximised, asks when it
shows again), because it draws the listing's first instruction before any row is chosen; the bank
column asks the same answer under the same key, so the two share one ask.

The view draws the anchored row: the row last hovered, selected or tabbed to, in the listing it was chosen in. A
paint, a resize, an answer or a setting never clears it. Only another row replaces it, and only another listing
(a new kernel or a rebuild) drops it. Moving the pointer off the rows keeps it, and it is kept while the view is
closed, so a row chosen before `/api/status` answers is the row the view shows when it opens. Answers are filed
under the request they answer, keyed by the law `/api/status` names (read with the view off too, so the bank
column's answer and the view's share a key), and are never moved to another key. The law of the newest request's
answer only moves forward, so a late answer under an older law never moves it back, and an answer kept under
another law is asked again. Each new answer for the listing puts the cycle back on the anchor. Hover a row or press play. The panel follows the row's
modeled issue cycle. While the model computes (seconds on a large kernel) the panel shows a
spinner and "Loading SM Latency Model…", with elapsed time from the first frame (the count stays under reduced motion,
which stops the spinner); a refusal is a red box with the server's code, words and hint. Arrow keys step; Shift + arrow jumps to the next issue; Space plays; Home
returns to the hovered row; L holds or follows the row. `×` closes it.

**Auto view** shows the full diagram only when the pane is both wide enough for it (full never scrolls
sideways) and the box is tall enough for it. Everywhere else it is compact: the default box is compact's
height, so a fresh view is compact, and a box dragged taller than the full diagram turns full where the pane
is wide enough. **Compact** uses the
same original diagram with slightly smaller section widths, boxes and large labels. The
smallest text stays the same size. Compact omits the predicate file and reuse-cache display;
coming up, issue, register reads, collector fill, fixed-pipe stages, XU, in-flight rows,
writeback, all six scoreboards and the clickable issue timeline remain (RESULTS, with writeback and the
scoreboards, only where the pane is wide enough, below). Choose **Full diagram**
to restore the predicate file and reuse cache. The drawing never scrolls sideways: a pane narrower than the
layout gets it scaled down to fit, down to the readable floor below. A phone is the one exception (below).
Changing the view keeps the selected cycle and reuses the same model reply. Unknown values,
bounds, estimates and correctness warnings retain their original labels and tooltips.

Global-load cycles and **stall hides** stay directly available in both layouts. These settings
change the model, so they request a fresh answer. **Keys ▾** opens the visual legend.
Drag the visible top grip to resize either layout vertically. With the grip focused, ↑/↓
changes height by 20 px; Home resets it. Short boxes scroll through the complete scene.
An explicit resize can use the space normally reserved for listing rows. Where the pane cannot fit the ordinary
header, a compact header keeps its calibration, cycle, row and controls visible, and the scene scrolls in the
remaining space. Growing the pane or reducing its text size restores the ordinary header.

## What it draws

An optional panel just above the SASS pane footer. It draws one warp's
instructions moving through an SM sub-partition (SMSP) at the issue cycle
of the hovered SASS row. It shows:

- coming up (the box titled COMING UP, which is not really a
  model of the front end): the next rows still ahead of issue, and the point
  where the guard predicate is sampled;
- issue: the hovered row, and what set its issue cycle;
- the operand collector: register-file reads by port and bank, bank
  conflicts, the reuse cache (the entries the bank model is certain of before
  the row's reads, `bank.held`);
- the four fixed-latency pipes (FMA heavy, FMA lite, ALU, uniform), a column per
  cycle after issue from +0 (the issue cycle, with a 2-cycle row's half-warp
  pair) to the two forwarding columns, `+4 (fwd)` and `+5 (cross-pipe)`;
- the XU (MUFU) dispatch and flight;
- the fp64 unit, the warp-MMA unit and the variable-latency units in
  flight;
- results landing, the predicate file and the scoreboards.

It is off by default. The SASS header's **SM Latency Model** toggle turns it on and off, and the choice is kept
(KSettings `sass.pipeView`, stored in the `ks:settings@1` blob only while it differs from the default); it outlasts the jump button when the header narrows. While it is off the view asks
nothing. While it is on, the model is asked once per listing, in the background after the
listing paints. Turned on from the keyboard (Enter or Space on the toggle), the focus moves into
the panel, which comes after every row of the listing in the tab order; a pointer click leaves the
focus where it was. Until a row is hovered, selected or focused, the panel shows the listing's first instruction
that issues, at its issue cycle, as if it were selected, so Space plays from there. The SASS
pane's own selection and scroll stay as they are. A wait or a refusal is said in words. Each message wraps to the panel's own
width, and the drawing's
`aria-label` carries it. The SASS pane's `bank` column (on by default, "The bank
column" below) asks the same op for its listing whether the view is on or not;
the two share one answer.

An agent asks the same model without a pane: the MCP tool (or `POST /api/sass_pipe`)
`sass_pipe {name, function}` answers one text line a row ("By name, as text" under
`POST /api/sass_pipe` below).

## Stepping and playback

The header's cycle stepper is one joined group: `◀ cycle`, play / pause,
`cycle ▶`. `◀ cycle` / `cycle ▶` (and ← / → while the panel has focus) move one cycle; with Shift,
to the previous / next issue. The current cycle stands left of the row in its own large box
(`.sp-cyc`), so it reads at a glance: the number alone, "cycle 54", never a mark. Its hover says what it is (approximate: the model's cycle for one warp alone, not a
silicon measurement), why it may be off (a lower bound, an estimate) and the global loads' number
with its source. The arch and its calibration live in the title's hover ("SM Latency Model (1 Warp)"), never
as architecture labels in the box. The confidence badge says Modeled, Lower bound, Estimated
or Not calibrated; its hover explains why. `stall hides` shows a checkbox and the word `on` / `off`. `⌂` (Home) returns to the hovered row's issue cycle; `follow` /
`held` (L) says whether hovering the listing moves the view.

Play (Space while the panel has focus) advances the cycle on its own, one cycle a tick, 3 cycles
a second by default (slower than the first 9). While it plays the two step
buttons turn into `− slower` / `faster +` (and - / + on the keyboard): 1, 2, 3, 5, 8, 12 or 20
cycles a second, kept in the hidden setting `sass.pipe.playRate`; the play button shows the speed
(`3/s`); at either end the button dims (`aria-disabled`). Paused, they step a cycle again. Where
only waiting happens it moves faster. `activity(m)` in `sasspipe.js` reads
the cycles where the picture changes from the reply alone, as merged spans:

- each row's coming up and issue, `t - D` to `t` (`D`: how far ahead COMING UP looks);
- each row's unit held, `t` to `t + busy` (the XU's dispatch fills a segment a cycle);
- a fixed-latency row (`F_FIXED`) marching through the execute columns, `t` to the cycle its chip
  leaves them: the cross-pipe column (`+5` on sm_120a), or `latx + 1` for a row that crosses later
  (UIADD3, R2UR), or its last offset (`lat`, `rrel`, `busy`, `pgrd`, `pdat`, `br`, `bw`) if later,
  plus `occ - 1` (its last entry cycle leaves that much after its first: "Entry cycles" below);
- any other row (a global load, the XU, a class-table row) only where a result lands or a
  barrier frees: `t` plus each of those offsets;
- each scoreboard release (`sbIntervals`) and each collector fill span.

Between two spans no row issues or waits in COMING UP, no fixed-latency row is drawn in (or
leaves) the execute columns, and nothing lands: only variable-latency rows are in flight and
scoreboards pending.
There a tick crosses about a quarter of what is left of the stretch (at least 2 cycles), never
past 3 cycles before the next span, then goes one cycle a tick again: the 270-cycle wait of the
test listing (three LDGs at 300, the L2 preset) takes 19 ticks, about 2 s, instead of 30 s. The play
button shows a two-triangle mark while a tick crosses more than 2 cycles of a wait.

Each stepper button names its keys (`aria-keyshortcuts`: the arrows paused, `-` / `=` playing,
Space, Home, L). Esc in the panel (the global-load box too, its menu shut) pauses a playback and
does nothing else; paused, Esc goes on to the page (it restores the workspace, as everywhere). An
open source stack takes an Esc first (app.js closes it), so the next Esc pauses. A message with
more lines than the drawing is tall makes the drawing taller; it scrolls inside its box.

Playback stops on its button, Space or Esc, on any step (a button, an arrow key, Home, a click on the
issue strip), on a newly selected row (a click on a row), on another listing or a changed setting
(the global-load box, stall hides), when the view is turned off or closed, and at the end of the
listing (the last cycle where anything changes). Play from the end starts again at the first
issue. Slower / faster change the speed and keep it playing.

A hover never stops, restarts or moves it (play keeps going when the mouse
moves). The pointer moving over the
listing's rows (following or held), over the drawing or the header's controls, or out of the
panel leaves the playback and the view's row as they are: `onRowHover` / `onMouseOver` only note
the hovered row while it plays, and `onPanelEnter` keeps the playing cycle. A pin released
under a still pointer is no selection either.

## Layout: every control in reach

The header prioritizes cycle, row and model confidence, followed by playback, Home, follow/hold,
layout choice, global-load cycles, stall hides and Keys. Controls wrap inside the panel; hidden placeholder
labels do not reserve space. The close button stays in its own corner.

Auto chooses compact when the available width, adjusted for the chrome size setting, is less
than the full diagram's section widths and gaps, or when the box is shorter than the full drawing's
260 units, or when nobody has resized the box. A box at the boundary stays put: compact
turns full only one header line and 8 px (`SWITCH_HYST`) past full's need, because full's header can wrap to one
more line than compact's and a box exactly at the boundary once switched layouts forever. Both modes use the same SVG renderer and
`scene(T)` data. It preserves every pending scoreboard and the full issue constraint; tooltips retain
sources and uncertainty. Manual Full keeps the complete diagram, scaled to the pane's width, or the facts view
where that would be under the readable floor. A phone scrolls the diagram instead (see the paragraph on a phone
further down this section). The layout choice is saved in `kscope.sasspipe.layout`.

The readable floor: the drawing scales down for a narrow pane only while its smallest
reading text stays 7 px on screen (`TEXT_MIN_PX`). That text is 8 user units (`TEXT_MIN_UNITS`: the info marks,
the scoreboard digits, a narrow card's opcode); the 7 and 7.5-unit badges are glyphs. A text size the person chose
below that (`chromeScale` under 0.875) is theirs, so the floor never passes it. In a pane too narrow for the whole
layout at that floor, the drawing leaves out RESULTS, its rightmost box (writeback, the predicates and the
scoreboards), and draws the rest. In a pane too narrow even for that, the facts view takes the
drawing's place at the top of the box, which takes its height: the anchored
row's caption as the drawing's hover gives it (the row and its text, its issue cycle and pipe), wrapped, then
"widen the SASS pane for the drawing" on a line of its own, so the words never cover or split the row's facts. The
caption holds one height for the whole model: that of its tallest caption at this width and font, up to two lines,
measured from its few longest captions before the first one shows (`sasspipe_panel.js holdFactsHeight`). The
anchored row follows the pointer even while a pin holds, so a caption that took its own height moved the footer and
the listing above it on a hover. The hold stops at two lines, which keeps the facts view within four lines,
so a caption of three lines or more, in a very narrow pane, still takes its own height. Where
the SASS pane is not maximised, those words are a button that clicks the pane's own maximise and leaves the focus on
the button that restores it. A maximised pane can get no wider, so there the facts show alone. The view stays open, and the drawing comes back once the pane is wide enough. At the
default scale the whole compact drawing needs 816 px inside the model (932 units at a scale of 0.875), so a SASS
pane under about 848 px wide drops RESULTS, and the drawing without it needs 683 px (780 units), so a pane under
about 716 px wide shows the facts view. A two-pixel dead band keeps each step steady while the splitter crosses its
threshold.

A phone (the one-pane layout, a window of 700 px or less) has no wider pane to give, and there the facts line "shows
extremely little". So a phone keeps the whole drawing, RESULTS included, at the readable floor, and
where that is wider than the pane the drawing's box scrolls sideways, the one place it does (`sasspipe_panel.js
onPhone`). It opens with ISSUE just clear of the box's faded left edge, where the anchored row is at its issue cycle,
with COLLECTOR and EXECUTE after it and COMING UP one swipe back (`openOnIssue`). The part a person swiped to holds
from row to row and from cycle to cycle, and through the view being turned off and on. A drawing that comes back
after a message opens on ISSUE again. At a phone's 70 % text the compact drawing is 652 px wide, so a 412 px screen
shows ISSUE, COLLECTOR and about 60 % of EXECUTE first, and one swipe shows EXECUTE and RESULTS whole. No phone
shows the facts view.
Lane labels use a fixed column and shorten to fit; their full names remain in tooltips. Compact uses smaller gaps
and narrower coming-up and issue sections while keeping the text size and execute lanes. The default workspace gives
SASS half the window, so from a 1440 px window the model draws without RESULTS, and from about 1700 px whole.

Until the user resizes it, the drawing's box is its drawing's height at the drawing's scale (the text size's, or
less in a narrow pane): 260 units in Full, and `COMPACT_H` units in Compact and Auto. The drawing's height comes
from its box (the saved or default height, less what the footer cannot give), never the saved height alone, so a
layout chosen for the box is drawn whole in it. COMPACT_H is the shortest compact drawing that holds everything:
no element reaches the issue timeline's top and the timeline shows whole. It is 197 units, measured in
Chromium on the default view at 1440 px and 900 px wide over several rows and cycles of
a recorded sm_120a answer: the collector's lowest line sets it, and an answer without
a bank law, whose reason takes two lines, needs one unit more than the recorded answer. The grip permits
110–640 px, or down to the default box where that is shorter (the grip's ↓ never makes a small box taller), and a dragged height is kept in `kscope.sasspipe.height` and read at every opening; Home goes
back to the default. Before an instruction is chosen, the box takes only the wrapped message's height;
loading and refusal messages also fit their text instead of reserving an empty diagram.

While the view is open, the listing keeps only its stuck top lines, the first block's header and three
rows (`LIST_ROWS`), and the footer may take the rest of the pane. The three rows are their real extent, from the
first row on screen to the bottom of the third, so a block header and the gap between blocks count, and a folded
block counts nothing; with no row on screen the footer keeps its CSS cap. A windowed listing (over 600 rows)
scrolled down asks its row window (`RowWin.of(#sass).rendered()`) and counts its stuck lines instead. So in a short
window (1280x720 at the default scale) the compact drawing shows whole. Where even three rows and the
compact drawing do not fit (1280x560), the rows stay and the box scrolls its drawing, the timeline in reach
at the end of that scroll. The box always keeps a 40 px strip of drawing (`FIT_MIN`), and in a pane too short
for three rows beside the panel's header, its controls and that strip (a phone, or a 500 px window), the
listing gives up rows so every SM Latency Model control stays in view. The footer's provenance and register controls remain below it.
Where the header and the footer's other lines leave the box no room at all, the box is 0 px and inert. When it
would hold the drawing (a pane wide enough to draw, but very short), the line "drawing hidden, pane too short" stands
in its place until the pane gives the box room again (`sasspipe.js fitFoot`). The room is judged without that
line, and the footer's cap grows by it while it shows, so it never keeps the drawing from room it would have. A pane
too narrow for a readable drawing shows the facts view instead, and a message (a model's, or the idle words before a
row is chosen) shows at any width; neither is a drawing, so the note does not show for them. A model's message gets
its whole height in the footer before the listing's rows, as the facts view's button does, which in a very short pane
can cost the listing every row; where even the pane is shorter than the footer's lines, the footer scrolls to it. The
idle words ask for a row hover, so they never take the listing's rows and can get no room. The note leaves the
header's sizing to its own rule (`fitChrome`, which tightens the header in a short pane), so the header is the same
with the note or without it.
In a short pane (under 520 px tall) the facts view's words are plain words, not a control, so the facts give up their
height before the rows do: the box shows the facts' whole lines that fit, or none. A docked SASS pane at 1280x620 with
Diff beside it keeps three rows that way. Both layouts
have an explicit viewport height, so small drags and drags that stay in Compact visibly resize the box.

The most recently issued instruction has a purple mark by default, including
cycles between issues. It is independent of hover marks and never changes
the selected cycle. Estimated and second-lane chips keep their dashed outlines under either mark.
Settings exposes `sass.pipe.highlightLastIssued`, so the
settings dialog and the pair-loop agent can turn it off. The top grip also
resizes a narrow facts view; mouse, touch and arrow keys start from the
height actually shown. Releasing a clipped grip keeps the current instruction;
following resumes on the next pointer move, press or row focus.

## Jump to the highlighted instruction

Hovering anything in the drawing that names a row (a chip, the issue card, an operand, a result:
its `data-idx`) marks that row in the listing (`sp-lit`, in the row's unit colour). With KSettings
`sass.pipe.jumpOnHighlight` (SASS pane › Hover, on by default) it also scrolls
the listing to the row: `Panes.rowFor` paints its band (or fills its block card), and
`Panes.scrollIntoBand` lands it in the middle half of what the listing shows above the footer
that holds the panel (the band ends above a footer sticky at the scrollport's foot, for every
follow-scroll into the SASS pane); a row already there does not move the listing. A row in a
collapsed block card lands its card, which stays folded; a row past the blocks view's row cap
(`Panes.INSN_CAP`, 5,000 rows) is not drawn, so nothing moves. Where the footer leaves the listing no room, a
windowed listing paints the scrollport's own band back after `rowFor` painted the far row's.
Nothing is selected, pinned or hovered, so the view keeps its cycle and its base row, and the
chip's tip stays open. A windowed listing repaints rows as it scrolls; the mark follows the row
(`RowWin.onPaint`). Off, the row is marked only where it already is.

## Where the numbers come from

Nothing is drawn that has no measured source. Every number carries a status:

| status | meaning | mark |
|---|---|---|
| CONFIRMED | silicon, repeated rounds | none |
| measured | silicon, one round | none |
| nvidia | NVIDIA's own words (a minimum, not a latency) | `≥` |
| inferred | derived from measured numbers by a stated rule; its ⓘ states the rule | `≤` |
| estimate | `latency.py`'s class table (its provenance string is shown) | `~` |

A pipe the catalog assumes (not verified on the arch) carries `*`; an issue cycle after a wait
nobody measured is `≥`. The legend's `≥ ≤ ~ ⓘ` key says all of this in its hover (`MARKS_WORDS`).

Sources, in order:

1. sass-isa's timing law, `sass-isa/timing/law.json` (`sass-isa/timing_law@1`), through its resolver
   `sass-isa/timing/resolve.py`. It is the ONE per-arch timing source: the ISA
   atlas reads it too, and the bank
   model takes its issue floors from it, as `kbox sass lookup` / `analyze` / `cost` take their
   rates and latencies. The SASS footer's stall numbers are the encoded stall
   fields and read no table. The timing law describes the issue rules, the
   forwarding domains and latencies, the units, the scoreboard release times, the predicate
   latencies and the register banks. Each section has `_prov` (status; source with GPU, record,
   method and date; note), and the resolver returns every number as a field object with its unit
   and provenance. Keys match by root and modifiers in order; for a convert (F2F, F2I, I2F,
   FRND, ...) the key's type modifiers must be exactly the mnemonic's, so F2F.F64.F32's value
   never stands in for F2F.F64.F64. Keys equally specific that disagree (LDG.64 and LDG.NA for
   LDG.E.64.NA) give a known unknown if one is, else the larger value, inferred. A release, read
   release or one-warp rate (and its peak) timed without an operation or data-type modifier the
   form has (ENL2.256, CAS, CAST.SPIN, F64) is unknown; without a width (LDCU.64 on LDCU) or a
   cache-policy modifier (STRONG, NA, EF, EU, ...) it is the key's value, inferred. Keys carry the
   memory-ordering modifiers their cells ran with (the o_lsu atomics: `ATOMG.ADD.STRONG.GPU`); a
   form in another scope (`ATOMG.E.ADD.STRONG.SYS`) finds that key with the policy modifiers set
   aside and takes its value, inferred; a bare root (the atlas's family row) takes it at its
   status. An atomic's key names its operation and data type too (ATOM / ATOMG / ATOMS / RED*):
   `ATOMG.ADD` holds for ADD only, not MAX or ADD.F16x2; the root's op-less key
   (`ATOMG.STRONG.GPU`) is drawn for an operation no cell timed, the largest 32-bit cell, inferred. A
   unit's class law gives (the forwarding law, the predicate law, the uniform RAW, the XU
   releases) holds only as well as the form's pipe: a pipe from the catalog (inherited from
   another arch, or not measured) gives it as a bound (inferred), and the note says so. A
   class pipe-map rule (U*) that lists `measured_forms` (pipe) / `rate_forms` (rate; default the
   same list), and `units.uniform`'s `raw_producers` (`to_uniform` / `to_vector` / `to_far`),
   give their values as bounds for the forms and producers they do not list (an empty list:
   none). Either may be a `{form: status}` map: a listed form holds the value at most at its own
   evidence (the most specific matching form counts; equally specific ones give the weaker). With
   `"_exact": true` the map names the spellings the records timed, exactly: `raw_producers` do
   (UIADD3 is not UIADD3.64 or UIADD3.X). sm_120a's uniform producers are CONFIRMED only where a
   noise-shape round holds them (UIADD3; UFFMA for `to_far`), the rest measured; CS2UR's pipe is
   measured (NCU and solo only). The predicate law read through `pred_result` (the walk's mixed
   R / P writers) is capped at the form's pipe status like every class law. A fixed override may name a destination kind (`"dest": "UR"`):
   it holds only when the text's first destination is that kind (VOTEU's UR result is 1; its UP
   result and the bare root keep the uniform-predicate law), and the walk's memo keys that root
   on its text. An override's known-unknown far value (`latf` without a value: VOTEU's UR,
   sm_103a UMOV) makes a far read unknown in the walk; nothing stands in for it. A far consumer the law names needs no unit of its own (sm_100a: USTGR reads a UR
   address 8 after UIADD3). A rule may name a unit the view has no lane for (sm_103a
   UTMA* / UBLK* on `tma`): the op is labelled, not drawn on a lane. A rule's
   `raw_bound_forms` take the unit's class latencies as a bound (sm_100a FFMA2 / FADD2 / FMUL2:
   a two-register result, outside the one-write class ruling); `bubble_operand: "imm"` applies
   the bubble to an immediate source only and leaves a UR / RZ / c[] source untimed (QMUL4).
2. The law's measured sub-pipe map (`pipe_map`; measured on sm_120a):
   per class of forms, the sub-pipes it takes (one of several for a steered op, all of them for a
   "both" op), for how many cycles, and its issue slots. A form it does not name falls back to the
   pipe catalog `sass-isa/schemas/<arch>/pipes.json`: busy = 4 / peak (1 / peak for the per-SM
   fp64 unit). A catalog entry whose `status` is not a measurement on this arch (for example
   inherited from sm_103a) is flagged and drawn dashed.
3. The bank model (`bankmodel.py`, `bank_law.json`, [BANK_MODEL.md](BANK_MODEL.md)): operand reads by port and
   bank, reuse hits, conflict cycles. Every SM arch follows one law, sm_103a's (`bank_law.json`
   `shared`, the same on every SM arch), the collector's
   timing included, so the bank model times the reads (`bank_mode` `marginal`) and the walk
   places them by the law's `prefetch1` rule: by default on the warp's own issue slots
   (`pipewalk.py:_Walk._slot_hold`), with `bank_stall_hides` in one warp's own time
   (`pipewalk.py:_Prefetch`), below. sm_120a is
   no exception (its timing law's own two-collector queue was retired,
   [BANK_MODEL.md](BANK_MODEL.md)). On an arch with no timing law at all
   (sm_75, sm_80, sm_86) the rows `latency.py`'s class table calls fixed-latency are the
   ones that read the banks (`F_FIXED_CLASS`) and take the bank model's conflict cycles, and the
   walk's stall-1 gap at bit 109 = 0 is the bank law's floor (2 cycles). sm_86 has no pipe catalog, so none of its rows reads the
   banks yet. The view shows only the numbers: where a rule was measured is said in
   the law file and these docs, never in the UI or the replies.
4. `latency.py`'s calibrated class table, for the variable-latency ops the law does not name. These
   are flagged as estimates.

Calibrated arches: sm_120a (RTX PRO 6000, the sm120 campaign), sm_100a (B200) and sm_103a (B300).
Any other arch is answered from the catalog and the class table, with a warning that it is not
calibrated.

## The model (`pipemodel.py`)

The model walks the listing in order, one warp alone. Branches are not followed. A row issues at
the latest of:

- the previous row's issue plus its gap: its stall, or the arch's gap for a stall-1 row with raw
  yield 0 (sm_120a: 2), or its issue slots (a 64-bit integer op: 2); an IMAD.WIDE holds the next
  row until its stall + 2, that is `stall` cycles after its second half-row (the pipe rule's
  `stall_extra`, one law on every arch in the timing law:
  sm_120a measured it at stall 1-7 for every operand form, IMAD.WIDE.U32.X
  included, the B200 and B300 bank cells at stall 3-8 on IMAD.WIDE.U32 with three register sources,
  and sm_89 and sm_90a take it inferred. Timing the next row on every pipe after one IMAD.WIDE.U32
  with an immediate B and an RZ addend, at stall 1-4 on an RTX PRO 6000 and at stall 1-3 on a B300,
  every row issues at stall + 2, except that a row on FMA heavy after an IMAD.WIDE at stall 1 waits until 4,
  because IMAD.WIDE keeps FMA heavy busy for 4 cycles (its cadence); the model reads all 132
  windows, the IMAD control's included; there is
  no hold on an arch with no timing law (sm_75, sm_80, sm_86),
  on a row whose guard is off (`@!PT`, the request's `guard_off`: it holds nothing)
  or at stall 0; the bank model splits every IMAD.WIDE row, though, so on those rows its own time
  still holds the next row, the default mode charges whatever the two half-rows' reads wait on
  the warp's issue slots, and the one-warp walk holds nothing, a known limit ([BANK_MODEL.md](BANK_MODEL.md)); a
  CS2R right after an IMAD.WIDE at stall 1 delays the rows after it exactly as a MOV there does
  (66 cycles each in one measured cell), but a closing clock
  read right after an IMAD.WIDE at stall 1 (the e2e harness's, at stall 15 and raw yield 0) reads 2
  cycles less than the model's issue times give it, as if sampled at the IMAD.WIDE's issue + 1
  (`u_end` 7 cycles against the model's 9, `n09` 43 against 45); the next clock read and every later
  row pay the hold, and a clock read right after a stall-1 row that waited on its operand reads
  reports that wait less ([BANK_MODEL.md](BANK_MODEL.md) "What a clock read reports"), so a timed window should
  not end right after a held row at stall 1); a control-flow row's own cost (`control`, for the spellings timed:
  WARPSYNC R 39, WARPSYNC.ALL 1, and 16 for each BSYNC spelling `control.bsync.forms` lists
  (sm_120a: BSYNC, BSYNC.RECONVERGENT, BSYNC.RELIABLE); a row of `control.bssy_interval.holds`
  (the BSSY spellings of its `forms`, and the BSYNCs) issues at least 4 after the previous BSSY of
  a listed spelling, on any barrier, so BSSY then BSYNC is 4 + 16 = 20; bind 5; only unguarded
  BSSY / BSYNC on a barrier register were timed, so a guarded one, BSYNC P, B, a spelling the law
  does not list, WARPSYNC.COLLECTIVE and an immediate mask get no control cost); with the
  bank model's timing (`marginal`: every SM arch), by default (several warps), plus the cycles
  the row's reads wait under the bank model's `prefetch1` rule on the warp's own issue slots
  (`pipewalk.py:_Walk._slot_hold`): each row the bank model times sits one slot after the previous one (its
  issue slots, or 1 + the hold above for an IMAD.WIDE, whose second half-row reads in the hold),
  because a stall, a raw-yield-0 cycle or a wait is other warps' time and drains nothing, while
  rows issued back to back keep their early read. The wait adds to the row's issue from the
  previous row (and so to its `own`, the multi-warp walk's input), before its barrier and unit
  waits, which can absorb it. It goes to the `conf` of the row whose reads held it, except
  that a wait for an IMAD.WIDE high pass belongs to the waiting row. At stall 1
  and raw yield 1, with no dependency or unit wait, this is the one-warp walk's time (at raw
  yield 0 the second cycle is other warps' time, so an FFMA streamed at stall 1 and raw
  yield 0 reads 4 a row by default and 3 for one warp); an RTX PRO 6000 times
  alternating FADD pairs at 1 cycle a row at 1 to 10 warps per SMSP, and a
  stall-2 or stall-3 conflict on top of the stall under load. A bank reply with no `prefetch` items (a request's own `bank`) charges the bank
  model's conflict cycles instead (an IMAD.WIDE the hold applies to: those beyond its first 2);
  with `bank_stall_hides` (one warp alone) the row instead issues at the first cycle, from its other
  waits on, at which its reads fit by the bank model's own `prefetch1` rule
  (`pipewalk.py:_Prefetch`), so where only the banks bind, the walk's time is the bank model's
  (after an IMAD.WIDE the hold applies to, both give the next row its stall + 2, or the row's own
  gap from its issue if that is longer; after one it does not apply to, above, only the bank
  model does);
- on sm_120a too, because one bank and reuse law holds on every SM with no per-arch overrides.
  sm_120a's timing law once carried a queue of two operand collectors of its own
  (`banks.conflict_scope`); that entry is gone, and `pipewalk.py` keeps the queue and the `parity`
  bank mode only as code no op reaches;
- the release of every scoreboard it waits on (write barrier: issue + the unit's release time;
  read barrier: issue + read release, or the write release as an upper bound, flagged; a
  fixed-latency row frees its barriers at issue + the law's `bar_release`: IMAD / HFMA2 3,
  IMAD.WIDE 5, else issue + 1, which the cells bound by 2). `bw` / `br` give the offsets the walk
  used. A DEPBAR is read by the one shared parser (`rsi_core.sass_text.depbar_form`): the
  barriers it drains (`DEPBAR.LE SBk, 0`, and every index of a bare `DEPBAR {..}`) wait like
  wait bits. A nonzero or register count, a list beside a .LE count, a guard that may skip the
  DEPBAR and a spelling the parser does not read are not counted, so each makes the row's t a
  lower bound (`F_WAIT_UNKNOWN`). Two cases stay exact: a guarded DEPBAR whose guard the request
  names in `guard_on` runs, so it drains what the unguarded row would, and an index the row's own
  wait bit already drains needs no count. A wait bit issued too early to see its barrier (below)
  drains nothing, so it covers no count, and the row stays a flagged lower bound. A release nothing measured is never invented: the row
  is flagged, a row waiting on it is flagged and keeps its own gap, and every later t is a lower
  bound (`F_LOWER`). A t set by a class-table estimate is an estimate, and so is every later t
  (`F_T_EST`). A wait issued less than `issue.wait_visible_after` cycles (sm_120a: 2) after its
  barrier's setter does not see that setter's barrier (measured for an LDG's write barrier, so
  applied to that, not to its read barrier or a DEPBAR.LE wait, even one whose control word
  also waits on that barrier; ptxas never emits it): the row is flagged `F_WAIT_UNSEEN` and waits only for the earlier
  release. Visibility is decided at the row's final issue cycle, so a row the unit or another wait
  holds past the window sees the barrier. A wait drains its barrier: an earlier setter's unknown
  release does not follow to a later setter's wait. A fixed row whose reads the bank model cannot
  settle (`btip.unknown`) is charged nothing it does not know: its `conf` is a padded 0, not a
  cost, so every later t is a lower bound (`F_LOWER`; the row's own t is not, its reads hold only
  later rows). A serve reply with no bank data at all (`bank` null) is bounded the same way from
  the first fixed row that reads a register (`pipemodel.bound_unbanked`, applied by the op; a
  direct `analyze` caller that does not model banks keeps its flags);
- the cycle its sub-pipe can take another warp-instruction. A steered op takes the first sub-pipe
  of its rule's `steer` order that is free when the row would issue (sm_120a, lane steer: FFMA /
  FADD / FMUL `fma` then `fmaheavy`; class B `fmaheavy` (alulite) then `alu`), else the one that
  frees soonest; a rule with no order takes the one that frees soonest. Not by register parity
 . A "both" op waits for all of them. A per-SM unit the lanes timed for one
  warp alone (sm_120a's MIO slot, the ADU: LDS 2, LDG 4, STS 4, STG 6, S2UR 3, MATCH 4, ...) is
  held for that form's one-warp interval (`warp_cadence`); its peak is the per-SM share
  (`cadence`). A form with a cache-policy modifier the timed key lacks (LDG.E.STRONG.GPU on LDG's
  interval) gets the interval as inferred.

`bind` records which term won. Branches are not followed: a branch is walked as not taken (its
stall, as measured), and `ctk` gives what it costs when taken (sm_120a: the target issues at
max(stall, 10); CALL 10, RET 39; a BREAK holds the next row 19 at stall 1, 16 at stall 5: "Guards that
are off, and taken BREAKs" below).

### Group switches (`switch`)

A divergent warp runs its lane groups one after the other: a group that reaches its BSYNC waits
there, and the warp switches to the other group. The walk cannot know whether a branch diverges
(that is the data's), so it never guesses: a switch costs something only where the request says
one happens. `switch` lists the rows after which the warp switches group, for a listing that is a
path the warp followed (a trace, or an interpreter such as a warp
simulator). Such a row carries flag 262144 (`F_SWITCH`), and:

- after an unguarded BSYNC of a spelling `control.bsync.forms` lists, the other group's next row
  issues `control.bsync` + `control.bra_taken` after it (sm_120a: 16 + 10 = 26; `csw`, bind 5 on
  the next row): the BSYNC, then a redirect like a taken branch. Checked against the law's
  `control.divergent_if` cells (status measured, one warp), walked as the paths the warp runs:
  if-then divergent 46 against 46.5 (45.0 in nvcc's layout), if-else divergent 56 against 58.5.
  Without the switch the walk gives 36 and 46. The if-else's converged twin also walks 2 low (28
  against 30), so that residual is not the switch's;
- after any other row (an EXIT, a guarded BSYNC, BSYNC P, B, an untimed spelling, or an arch whose
  law has no control section) nobody measured the switch: the walk adds nothing, `csw` is -1, and
  every later t is a lower bound (`F_LOWER`, reason `switch_unmeasured`).

`reason_notes.group_switch` gives the cost's words and sources. A request without `switch` gets
no `csw` and no switch cost anywhere: its reply is byte for byte what it was. The SASS pane posts
the static listing and never sends `switch`. On measured whole-kernel cells the switch brings the predicted cost of 39
data-dependent splits from 15.9% to 8.6% short of the measurement.

### Guards that are off, and taken BREAKs (`guard_off`, `guard_on`)

A guarded row whose guard is off for every active lane issues and holds its unit but does not run: on sm_120a it frees its barriers early
(write / read release, cycles after issue, two rounds):

| form (register sources) | running | guard off |
|---|---:|---:|
| DMUL, DADD / DFMA | 49 / 16, 55 / 20 | 39 / 9 |
| F2F.F64.F32, F2F.F32.F64 | 43 / 10, 43 / 12 | 39 / 9 |
| MUFU.EX2, MUFU.RCP | 18 / 12 | 16 / 10 |
| LDG.E (warm L1), LDG.E.STRONG.SYS | mem_cycles (36; 307-350) / 11 | 27 / 9 |
| LDS, S2R | 28 / 9, 28 | 27 / 9, 27 |
| LDC.64 | 26 | 26 |

`@!PT` and a runtime predicate that is off (P set false by an ISETP) read the same in every cell.
The walk never guesses a guard's value, so a row is off only when it is known: every `@!PT` row
(the static case), and the rows the request's `guard_off` names (a list of row indices of guarded
rows, for a listing that is a path the warp followed: a trace, or an interpreter such as
a warp simulator). Such a row carries flag 524288 (`F_GUARD_OFF`) and frees
its barriers at the law's `units.<u>.guard_off` value (`bw`, `br`, `lat`, `rrel`; an off global load
touches no memory, so not `mem_cycles`). It writes no register: a later reader's producer is the
register's previous writer. Only the forms the cells timed, with the sources they had (register
operands, a load's register address, S2R SR_TID.X): another form (LDC, LDG.E.64, MUFU.RSQ, ...) or
source kind (an immediate, RZ, UR, c[], another special register) has no guard-off value: its
release is unknown (`bw` / `br` / `lat` / `rrel` -1, flag 128, every later t a lower bound, reason
`guard_off_unmeasured`), no early or running value stands in. The convert rule (`units.fp64.after_release`)
keeps the pairs o_guardoff timed with a guard off: an off F2F.F64.F32 behind a running DADD releases
no sooner than the DADD's release + 17 (`units.fp64.guard_off.after_release.off_convert`), a running
one behind an off DMUL no sooner than the DMUL's off release + 20 (`off_producer`); another pair
(both off, another producer) adds nothing and bounds every later t.

A BREAK every active lane takes holds the warp's next row `control.break_hold` cycles after its
issue, keyed by its stall: sm_120a 19 at stall 1, 16 at stall 5 (nvcc's), BREAK and
BREAK.RELIABLE (two measurement rounds). The cost is the BREAK row's own: it is there
whether its barrier's BSYNC comes next (BSSY, BREAK, BSYNC 36, c1 / cJ2's cell: the pair's 20 +
`control.break_taken` 16) or not (a BSYNC on another barrier: 35.8 at stall 1, 33.1 at stall 5; a
taken BRA to it 46.7; nvcc's loop exit `@!P0 BREAK.RELIABLE B2` [5], `@!P0 BRA` [5], then a BSYNC on
B1: 44.5). Putting 16 on the BREAK row's own gap instead would walk the first shape at 34, and
reading the 16 as coming after the barrier's BSYNC would give the other-barrier shapes 20 and 28.
The walk applies the hold where the BREAK is known taken: unguarded, or a row the
request's `guard_on` names; a guard that is off (`@!PT`, `guard_off`) or unknown (a static listing)
walks it at its stall (cJ2's not-taken BREAK: 20), and `ctk` says what it costs taken. At a stall no
cell timed the hold is not known: nothing added, every later t a lower bound (`break_unmeasured`).

`guard_off` and `guard_on` name guarded rows only (not `@PT`; `guard_on` not `@!PT`), never the same
row; an empty list is no fact. The SASS pane posts the static listing and sends neither.

Fixed-latency results: `lat` is the cycle offset at which a consumer in the same forwarding domain
can issue, and `latx` the offset for the other domain (sm_120a: 4 and 5). For a warp MMA they are
row-half 0 and row-half 1 (the law's `raw_d0` / `raw_d1`: 20 and 28). For a predicate result they
are its data read, and `pgrd` its guard read (sm_120a 5 / 13; 6 / 14 after a 64-bit compare). The
stage boxes of a fixed pipe are the cycles after issue (below). The physical stage boundaries are
not measured, so the view says so.

### The execute columns

Each fixed pipe's lane has one column per cycle after issue, from `+0` to the law's cross-pipe
cycle. The law's forwarding section names two of them; the header takes the
numbers from the reply's `forward`, never from the view:

- `+<forward.same> (fwd)` (sm_120a, sm_100a, sm_103a: `+4 (fwd)`): the same-domain forward. A
  result is usable by a consumer in its own forwarding domain from this cycle (a row's `lat`).
- `+<forward.cross> (cross-pipe)` (`+5 (cross-pipe)`): the result reaches a consumer on the other
  pipe (a row's `latx`). It is the last column.

Both carry a green border; there is no arrow between them. A row's chip stands in the column of
its own cycle after issue, through the column before the cross-pipe one. It stays in the cross-pipe
column from that column's cycle until its own `latx` (5; UIADD3 into a vector op 6, R2UR 10,
marked `+N` past the column's cycle); a row whose `latx` is earlier leaves before it. A two-unit
row (HFMA2, IADD.64) is drawn on both lanes there too. Two rows in the column at once (an R2UR
waiting there until +10 while the IADD3s behind it cross at +5; two UIADD3 a cycle apart on
sm_120a's uniform lane) stand side by side, each half as wide, the older on the right, so neither
leaves the drawing while it waits. With more than two, the one crossing
now (else the oldest) and the newest are drawn, the newest marked `+N`, and each chip's hover names
the others. Its own `lat`
lights a chip's border and its own `latx` greens its bar, so a row whose value differs from the
class value (UMOV 1, ISETP's predicate 5) reads its own. An arch without a forwarding law
(sm_89 and the rest) keeps the six columns `+0` to `+5` and names none. There a row of a fixed-latency
class of latency.py's table (`latency.FIXED_CLASSES`: alu, fma, fp16; IADD3, FFMA, HADD2) carries flag
1048576 (`F_FIXED_CLASS`) and goes through its lane's columns like a law's fixed row: one box (busy
unknown), its result usable at `~+lat` (the table's estimate), no cross-pipe value, so it leaves before
the last column. The walk is unchanged: the flag is the only difference in the reply.

### The half-warp pair (`half`)

A warp-instruction issues the bottom half of the warp (lanes 0-15) and then the top half (lanes
16-31) on consecutive cycles (NVIDIA's documented mechanism). What the lanes measured is the
2-cycle unit occupancy, not the lane order. The model marks a row `half` = 1 when the timing law's
`resolve(arch, mnemonic, text)["busy"]` is 2 in `cy/op/SMSP` from a pipe-map rule and every unit
the row holds is on the allowlist `pipemodel.HALF_UNITS`: the lane-parallel per-SMSP
units alu, fma, fmaheavy, and fp64 where its busy is per SMSP (sm_100a DFMA). Never uniform, the
XU, tensor, a per-SM unit or the CBU, whatever busy a law gives them. `bst` is that busy's status. The view then draws the row as a pair
of chips that go through the stages side by side, lanes 16-31 one stage behind: on the issue cycle `+0` holds lanes `0-15`; a cycle on, `+0` holds `16-31` and `+1`
holds `0-15`; a cycle later `+1` and `+2`; and so on until they leave (0-15 into the cross-pipe
column, then 16-31). Each chip's bar is split in two, the lit half naming its lanes, and its
readiness is its own stage's (16-31 reaches `+lat` a cycle after 0-15). The hover says "half-warp
0-15, then 16-31 (NVIDIA's documented mechanism; we measured the 2-cycle unit occupancy, not the
lane order)". A per-SMSP 2-cycle row on another unit (sm_100a's fp64 DFMA) is drawn in the in-flight
list with two bars, 0-15 below and 16-31 above a cycle behind, both moving every cycle.

The data is the law's, never a pipe name:

- sm_120a: busy 2 on alu / fma / fmaheavy (IADD3, LOP3, SHF; FFMA / FADD / FMUL steered; IMAD;
  HFMA2 / HADD2 / HMUL2 "both"; IADD / SEL / FSEL steered class B; IADD.64 / SEL.64 / MOV.64
  "both"): a pair. Uniform is busy 1, IMAD.WIDE / IMAD.HI 4, XU 8, tensor 16, fp64 per SM 16 / 19,
  the LSU / ADU per SM: no pair.
- sm_100a / sm_103a: alu / fma 2, FFMA2 / FADD2 / FMUL2 "both" 2, sm_100a's fp64 2 per SMSP: a
  pair. IMAD.WIDE 4, tensor 8, XU 8, sm_103a's fp64 per SM: no pair. The uniform U* rule is 2 per
  SMSP, but the uniform datapath computes one value per warp and has no lanes: no pair (its 2
  cycles stay the lane's busy gate).
- sm_90a (H100 law, step 0): alu / fma / fmaheavy 2 (IADD3, LOP3, SHF, SEL, MOV; FFMA / FADD /
  FMUL; IMAD; HFMA2 / HMUL2 "both") and fp64 2 per SMSP (DADD / DMUL / DFMA / DSETP): a pair.
  IMAD.WIDE / IMAD.HI 4, XU 8 (FCHK 9): no pair. A form the pipe map has no rule for (HADD2, I2F, the
  uniform U*) has busy unknown.
- sm_89 (L4): IADD3, LOP3 and SHF occupy the integer unit for 2 cycles. Their
  pairwise mixtures retain that rate, while alternating any of them with IMAD
  reaches one instruction per cycle. The unit label is inferred; the rates are
  measured. The FFMA and IMAD rules retain their own unit and busy data.
- sm_80, sm_75: no law, so busy is unknown and nothing is split, even
  where the pipe catalog could give a rate.
- Any other busy value keeps today's drawing (the lane's busy gate, the XU's dispatch segments);
  it is never called a half-warp. A fixed row whose busy is unknown says so in its hover.
- A reply whose `half` marks a row whose `busy` is not 2, or whose `bst` names no status, fails
  closed, in words.

### Entry cycles (`occ`): a box per cycle a row holds its lane

IMAD.WIDE filled one box where it holds its unit 4 cycles. The model gives
`occ`, the cycles a row enters its lane over: the law's `busy` itself when the half-warp rules
above hold (a pipe-map rule, `cy/op/SMSP`, every unit on `HALF_UNITS`) and `busy` >= 2, else 0.
`half` is `occ` 2. The view draws cycle p of `occ` (p from 0) in stage `+k-p`, the way it draws
lanes 16-31 a stage behind 0-15, each box named `p+1/occ` and its hover saying what was measured:
the `occ`-cycle occupancy with its status, not what each cycle carries (which lanes, which half
of the 64-bit result: nobody measured that). A box reaches the cross-pipe column in its own cycle.
Several entry cycles of one row in that column at once (a late cross) are one box named by their
range (`1-2/4`). No pane table: the number is the resolver's `busy`.

The multi-cycle audit of the law (`resolve(arch, form)["busy"]`):

| arch | forms | unit, busy | status | drawn |
|---|---|---|---|---|
| sm_120a | IMAD.WIDE / .U32, IMAD.HI | fmaheavy 4 / SMSP | CONFIRMED | 4 boxes (`occ` 4; before: 1) |
| sm_100a | IMAD.WIDE, IMAD.HI | fmaheavy 4 / SMSP | measured | 4 boxes (before: 1) |
| sm_103a | IMAD.WIDE, IMAD.HI | fmaheavy 4 / SMSP | measured ("3.7-4 cycles, undecided") | 4 boxes (before: 1) |
| all three | alu / fma / fmaheavy 2-cycle forms; sm_100a fp64 2 / SMSP | 2 / SMSP | CONFIRMED (some measured / inferred) | the half-warp pair (2 boxes) |
| sm_100a / sm_103a | uniform U* | uniform 2 / SMSP | inferred | 1 box + the lane's busy gate: the uniform datapath has no lanes |
| all three | XU (MUFU, I2F, F2F, POPC, ...) | xu 4-10 | CONFIRMED / measured | the XU's dispatch segments, a box per busy cycle (unchanged) |
| all three | HMMA / IMMA / QMMA / OMMA | tensor 8 / 16 / 65 per SMSP | CONFIRMED (IMMA sm_103a inferred) | in flight: a box per held cycle under the bar |
| sm_120a, sm_103a | DFMA 16, DADD / DMUL / DSETP 19, 64-bit converts 16, DMMA 146 | fp64 per SM | CONFIRMED / measured | in flight: a box per held cycle; DMMA one span |
| sm_120a | LSU forms 2-19, ADU 2-4, LDCU 4 | per SM (one warp) / misc | CONFIRMED (some inferred) | in flight: a box per held cycle |
| sm_90a | alu / fma / fmaheavy 2-cycle forms, fp64 (DADD / DMUL / DFMA / DSETP) 2 / SMSP | 2 / SMSP | measured (H100 rates and NCU) | the half-warp pair (2 boxes) |
| sm_90a | IMAD.WIDE, IMAD.HI | fmaheavy 4 / SMSP | measured | 4 boxes |
| sm_90a | XU (POPC, MUFU; FCHK 9) | xu 8 / SMSP | measured / inferred | the XU's dispatch segments |
| sm_89 | every form | law without a pipe map: busy unknown | - | 1 box; the hover says busy unknown |
| sm_80, sm_75 | every form | no law: busy unknown | - | 1 box; the hover says busy unknown |

In flight (tensor, fp64, the LSU, the ADU, ...) a row with a known `busy` draws the cycles it holds
its unit under its bar, on the bar's time scale: a box per held cycle, lit from its own cycle (the
chip's `data-busy`, `data-bboxes`), or one span where a box would be narrower than 3 px or the
hold is over 32 cycles (`BUSY_BOXES_MAX`; DMMA's 146), its hover saying so. The row stays in the
list while it holds its unit, past its barrier (REDG.F64 holds the LSU 19 cycles, its read barrier
clears at 16: `held` from +16), and a row with no barrier (a guard-off row) for its held cycles. A reply whose `occ` is
not 0 or the row's `busy` (2 or more), or disagrees with `half`, fails closed, in words.

Operand readiness (`rdy`, one per register read) is when that read's value is ready, by its last
writer in listing order and by the consumer. It is the safe value: the first cycle the consumer is
sure of the new value over every measured shape (the scheduler's sense, not the idle best case).

- A fixed result reaches its own domain at `lat` and another fixed pipe at `latx`. An XU consumer
  takes `forward.to_xu` (sm_120a 4; 3 at one warp). A UR result reaches a uniform op at `lat`, a
  vector fixed pipe at `latx`, and a consumer on no fixed pipe at the law's far value (8; R2UR 12).
- A predicate is read as a guard at `predicate.guard` (the `guard_readers` VOTE, BRA / EXIT's P
  operand, DSETP's chain predicate, VOTEU and LDGSTS's predicate operand read their source the same
  way, as measured after the producers and forms `guard_reader_measured` lists; any other producer
  or form is drawn, reason `guard_reader_unmeasured`; the rule is `resolve.guard_read`, which the ISA Atlas
  reads too) and as data by pair
  (`data_producer_pairs`, then `data_pairs` by consumer), else at `predicate.data` as a bound. A
  producer pair holds for 32-bit producers; a 64-bit producer takes the consumer's 64-bit column.
  `_item_status` gives a pair, producer or guard reader its own status where it is not the
  section's (measured without a noise-shape round: measured; ISETP -> IMAD.X is 5 under FFMA load,
  so IMAD.X's 5 is a bound for other producers). When a guard reader's guard is also its operand
  (`@P0 LDGSTS ..., P0`), the read mark carries the operand's value and status and the guard
  columns the guard's.
- Bounds the law cannot give per pair are marked inferred: a class-B end (`forward.class_b_bound`,
  5; silicon 4 or 5 by steering), a 64-bit end (`forward.wide_bound`, 6; per register half), an
  IMAD.WIDE end, and a consumer on a variable-latency unit.
- A variable result is ready at its write release (the consumer waits on the barrier).
- A uniform predicate (UP) is read per `upredicate`: as an `@UP` guard, as BRA.U's operand, by a
  UISETP / UPLOP3 chain, or as data (USEL, UFSEL, UIADD3.X, PLOP3); VOTEU has its own row. A
  consumer or producer the section was not measured with takes the value as a bound.

### Per-pair tables

Before any of the bounds above, an edge the law's pair tables name takes the table's value and
status (`resolve.pair_readiness`; sm_120a):

| table | key | what |
|---|---|---|
| `forward.lsu_pairs` | `P\|C\|slot[\|uN]` | a fixed result read by a memory op: `address` (the low word inside the memory bracket), `address_hi` (the odd register of a 64-bit address), `data` (a store's / atomic's / SHFL's value; `\|u1`, `\|u3` the 2nd / 4th register of a .64 / .128 value), `lane` (SHFL's lane). The high word of a 64-bit UR offset reads its own `address_ur_hi` entry where the lane measured it (UIADD3 / ULOP3 / UMOV / R2UR into LDG / LDG.128), else its low word's `address` value, inferred (drawn, not a bound: a vector address's high word reads earlier than its low word, 4 against 1-2); a descriptor UR has no entry |
| `forward.half_pairs` | `P\|C\|hN` | a 64-bit or IMAD.WIDE end, per register half |
| `forward.class_b_pairs` | `P\|C` | a class-B end, 32-bit |
| `forward.to_dmma` | `per_source` A0 ... C3 | a fixed result read by DMMA, by source register (A0 3, the others 1; IADD3 / MOV / IMAD.MOV.U32 producers) |
| `units.tensor.raw_in` | A0, A_rest, B, B3, C0, C_rest, E, SA, SB | a fixed result read by a warp MMA (HMMA / IMMA / QMMA / OMMA), by source: A0 6 (the class cross 5 would be early), the other A 1, B 2 (a sparse B's fourth register 3), C 2, sparse metadata E 7, block scales SA 7 / SB 4. Slot 3 is E on a .SP form and SA on a .SF form, slot 4 SB. Each source's `producers` hold its status (A_rest, a flip of 1, is measured); another fixed producer takes the larger of the value and its own cross latency as a bound, a 64-bit / WIDE one 7; a register or MMA form no vector timed (`registers`) takes its operand's largest value, inferred. sm_100a and sm_103a name each register of HMMA.16816.F32 instead (A0 / A1 4, A2 / A3 6, B0 / B1 5, C0 / C1 7, C2 / C3 2, and the BF16 form's A0 4; G5 Batch C): `form_match` `exact` times only the spellings `registers` names, `producer_class` `vector` gives another ordinary 32-bit ALU or FMA producer the register's value at status measured, and a register inside two source ranges answers every range it falls in |

Key parts are the root plus the modifiers the table's `_key` lists (the census sig key of
`analyze_deps.sig_key`; lsu_pairs keeps IMAD.IADD apart from IMAD and keys its consumer by width).
The model works out the read register's positions from the two texts and the register marks
(`resolve.operand_roles`, the positions `sass_rw.operand_roles` gives, which the lanes keyed by):

- the consumer position of a read is `<ctx><slot>h<off>`: ctx `D` a datapath operand, `A` inside
  a memory bracket, slot counted from 0 after the destinations, off the unit of that operand (a
  register the text does not name, R25 of `IADD.64 R26, R24, R36`, is unit 1 of the nearest lower
  named register);
- the half N of a `half_pairs` key is the producer's: the unit of its destination when the
  producer is 64-bit (a 64 / U64 / S64 / WIDE modifier) or the register is its destination's high
  half; else the consumer operand's unit (`half_key`);
- a `half_pairs` / `class_b_pairs` entry holds only for the consumer positions in its `roles`
  (each with its own value in `by_role`), and a read at several positions (R24 as A and C) needs
  every one named: the value is the largest, the status the weakest. A position no table names
  keeps the bounds. An lsu `data` entry holds for the value operand right after the address (a
  CAS's second operand is not it); a UR `address` entry for a UR offset beside a register base
  (`[R38+UR12]`), not a bare `[UR12]`;
- an entry lists the `spellings` that were timed; another spelling of its key (IMAD.SHL.U32 on the
  plain IMAD's entry, IMAD.MOV.U32; LDG.E.NA on an LDG.E entry) takes the value as a bound
  (inferred), and its `pkeys` entry says so. Rounding, compare, signedness and `.E` modifiers do
  not count;
- tables that disagree on a position, or an entry at the value that is itself a bound, give the
  value as a bound (`pair_inferred`).

Each entry carries its measurement's status, source, rounds and controls. CONFIRMED needs two
rounds, a positive and a negative control, and a noise-shape round over its vectors whose largest
flip is the value; a flip of 1 has no shorter spacing, so no negative control: measured. Two
measurements that disagree on an edge give the larger value, inferred (reason `pair_inferred`).
`half_pairs` / `class_b_pairs` hold the half-warp measurement's final table under the same gate; a
half-warp value below the latency measurement's flip for the same census key is raised to it,
inferred.
The high word of a 64-bit global address is measured by reading an in-bounds high word
(`address_hi`: 4, IADD.64 5).

Every CONFIRMED RAW-flip value on sm_120a (outside the pair tables, which check their own
verdict files) names the noise-shape rows that hold it in its section's `_noise` (half_nz rows,
the robust measurement's hammer shapes), and a check reads each row and confirms the value covers
its noise flip and is the rows' largest flip on any shape. A value no noise round
holds is measured.

The readiness values were checked against the sm_120a latency measurements (the largest flip per
pair, 878 pairs): a measured readiness equals the flip, an inferred one is never below it, and each
bound is the flip of at least one pair it covers. A value from a pair table equals the largest flip
over the spellings its entry covers.

Unit rates were measured with one warp on every SMSP, all issuing, and for the per-SM MIO and ADU
units with one warp's intervals (above). A lone warp on the fp64 unit or LDCU's load
port can go faster; the walk does not model that.

A row at stall 0 (stall 0 always carries the yield bit) holds the next row `issue.gap_stall0`
cycles: `first` (60 on sm_120a), `next` (34) when it follows another stall-0 row (measured: a
window of N such rows is 1 + 60 + 34 (N - 1), NOP and IADD3 alike). The epilogue after an
unguarded EXIT (its BRA to itself and the NOP padding) is never issued and pays nothing. An arch
without the field keeps 1. The run of such NOP / BRA rows that closes the listing carries flag 8192
(`F_UNREACHABLE`, reason note `unreachable`): the walk still places it one cycle a row, but it never
runs. An edge from a block the entry reaches makes a row a branch target instead (the trap's edge
to itself does not); a run earlier in the listing is not flagged (a CALL target has no flow edge),
nor is anything in a listing with an indirect branch (BRX, JMX). An unconditional BRA here is
unguarded (or `@PT`), not `.DIV`, and has no predicate operand other than PT / UPT.

The walk runs every guarded row as if its guard were on: it cannot know the predicate's value.
A guarded-off load releases its barriers almost at once (sm_120a: `@!P0
LDG.E.STRONG.SYS` with P0 true releases its write barrier 26 cycles after issue and its read
barrier 8, against 311-373 and 11 when it runs), so a listing whose guarded loads are off on the
data runs far faster than the walk (one measured listing: 184 cycles against 505, and 480 with the guard on).

The guard predicate is sampled `predicate.sample_before_issue` cycles before issue (sm_120a: 9,
inferred as the 13-cycle guard RAW minus the 4-cycle ALU result). COMING UP therefore shows
the rows that issue within that many cycles.

## `POST /api/sass_pipe`

Request (like `sass_banks`, plus the texts):

```json
{"arch": "sm_120a", "function": "k", "ic": ["<hex>", null, ...], "sass": ["LDC R1, c[0x0][0x37c]", null, ...],
 "rw": [...], "regs": [...], "blocks": [...], "edges": [...], "mem_cycles": 36, "warps": 1,
 "bank_stall_hides": false}
```

`ic`, `sass` and `rw` are indexed by flow idx (`AppLive.sassRow(i).idx`). `mem_cycles` (the 32-bit baseline; optional,
an integer 1..20000, default the arch's measured L1 hit) gives a 32-bit global load's completion.
An LDG adds its measured width excess over that baseline (below). `warps` (optional,
an integer 1..16, default 1; above 1 only on sm_120a) is the warps per SMSP the SM runs ("Several warps" below).
`bank_stall_hides` (optional, true / false, default false): true lets a stall hide earlier bank reads
(one warp alone); false, nothing hides a bank conflict ("The bank column" below). The view's header
holds it: the `stall hides` toggle (the hidden setting `sass.pipe.bankStallHides`, per viewer); the
request carries the key only when it is on. `switch` (optional, a list of row indices of encoded
rows): the rows after which a divergent warp switches to its other lane group ("Group switches"
above); omit it for a static listing. `guard_off` / `guard_on` (optional, lists of row indices of
guarded rows): the rows whose guard is off / on for every active lane on a path the warp followed
("Guards that are off, and taken BREAKs" above); omit them for a static listing. `head` (optional,
an integer 1..4096, one warp only): answer the bank column of the first `head` rows alone ("First
rows first" under "The bank column" below).

**Long listings.** A listing of more than 32,768 rows, a long function (`serve/long_function.py`
`LONG_FUNCTION_ROWS`, which `/api/status` reports as `long_function_rows`), is refused with
`needs_section`, a head as well as the whole answer, and a `rows` window as well. The reason is cost: the
serve loads and walks every row, at about 0.5 ms a row on a busy box, and the json answer takes about 500
bytes a row. A 190,152-row composed kernel took 94 s to walk cold, answered 94.8 MB, and then took the page
16 s to draw. On such a listing the view models the SASS pane selection (`webui/sasssection.js`): it asks
by name for the selection's `section`, widened to whole blocks, so the one row that a plain click pins
models that row's block. With no selection, or one whose blocks reach more than 32,768 rows, it asks
nothing and reads "Model unavailable" with the serve's own words. The bank column reads the whole function,
so it reads `?` there.

A long function is modelled one section at a time. By name, `section: [lo, hi]` (flow idx, `hi` exclusive)
names whole blocks, from a block's `first` row to after a block's `last`, of at most 32,768 rows, and a
section that cuts a block is refused with the whole blocks around it. The serve walks only those rows: their
blocks are numbered from 0, the edges among them are kept, and the edges into or out of the section are
dropped, so the walk enters it with nothing in flight and ends at its last row. The answer's `section`
gives `{lo, hi, blocks, edges_dropped}`. The json columns count from `lo`, while `rows` and the text and
rows forms use the function's flow idx. `switch`, `guard_off` and `guard_on` name rows of the whole
function, so they are refused beside `section`. A posted listing takes no `section`: post the section's
rows, with the blocks and edges among them, instead.

**Kept answers.** The serve keeps each answer under what it was computed from: the posted listing,
the request's settings, the bytes of every data file the model reads (the timing law's directory;
the schema directories of the arch, of the arch its pipe catalog is filed under, of its port-map
arch and of its identical-law donor; the silicon latency results and calibration; the contract's
floor files; the bank and L1-hit tables, sass-isa's `tools/*.json` and kerneltools' data tables)
and the model's code (every Python file of `lineinfo_split`, of `rsi_core`, of the timing law's
package and of sass-isa's `tools/`). Six whole answers and six heads stay in memory, and the
most recently used 256 MB of answers stay in the work dir (`<workdir>/<kernel>/.products/sass-pipe/`, which the serve's workers
share, swept back to that at most once an hour by `rsi_core.identity.sweep`), so after a restart, or on a worker, a listing that was modelled before is answered without
running the model again (`serve/pipe_memo.py`). A refusal is never kept, and neither is an answer
whose bank model or contract lookup failed while its files were there (a read that failed may read
next time); one whose port map or floor files are not there is the data's own answer and is kept.
Nothing is kept when the code or a data file changed while the model ran. A process whose code
files changed after it started, or whose code directories are not the ones it loaded from, reads
and keeps nothing on disk, and one whose data files changed after it started keeps nothing new,
because the code or the model's own caches may not match the files. A call with no work dir (the
op called as a function) keeps nothing on disk.
The serve starts the head answer while it hands an artifact, build view or patched listing to the page,
then computes the whole answer. A bounded queue keeps the newest requests, and the head size follows
what the page last asked for. Concurrent requests for the same model answer share one computation;
the background request and the page use the same content keys and the same model. The background
request sends the page's Default Estimate as `mem_cycles` (`pipe_ops.py` `PAGE_MEM_CYCLES`, 500, the
same number as `sasspipe.js` `MEM_DEFAULT`), so a viewer who never chose a global-load latency finds
the answer ready.
Speculative reads stop at 8 MiB per artifact and 16,384 rows per function. A larger artifact's
selected slice can still be primed without parsing the whole file again.
Within a process, the model's lookups by form (resolve, catalog pipe, pair readiness, operand
roles, contract pairs) are shared by the calls of one arch and data (`pipewalk.Memos`, two
contexts of about 45 MB at most), so a new listing of the same kernel, after a build, reuses
most of them. A lookup that failed is not shared, and a call whose data files changed while the
model ran drops its context. A known limit: a data file edited and restored within one model run
(about 2 s on the megakernel) leaves no trace a stamp can see, so that run's lookups stay shared.
- `KSCOPE_PIPE_MEMO=0` — keep no `sass_pipe` answers on disk (`<workdir>/<kernel>/.products/sass-pipe/`, the most recently used 256 MB; on by default)
- `KSCOPE_SPAWNED_AFTER_NS` — set by a serve on the Python child it starts (`pipe_memo.stamp_child`), never by hand: a wall-clock time in ns before the child started, which the child takes as its start when a person's read jail hides its own `/proc/self/stat`, so it can still name its code

### By name, as text (the agent's form)

An agent has no pane to post a listing from. `{name, function}` (an artifact of the data dir and
one of its functions; `patch_id` 0 for the original cubin, N for a retained patch, absent for the
one the pane shows) reads the listing the SASS pane shows (`serve/listing_src.py`) and answers,
by default, as text:

```text
sass_pipe collide collide_kernel sm_120a: 96 rows, calibration measured, mem_cycles 36 (default: sm_120a L1 hit, CONFIRMED), warps 1; rows idx 0..7
legend: [idx] is 0-based (the UI's # is idx + 1). t: issue cycle of ...
cols: [idx] t unit/pipe why(setter) stall bank flags sass
tail: the 16 rows of the dead trap and NOP pad at the end are hidden, as the SASS pane hides them
[0] 0 adu start 1 0 -  LDC R1, c[0x0][0x37c]
[1] 1 lsu gap(0) 1 0 -  S2R R0, SR_TID.X
[7] 29 alu sb0(1) 4y 0 -  SHF.L.U32 R0, R0, 0x2, RZ
```

- `format` (default `text` by name, `json` for a posted listing): `text` is the lines above,
  `rows` one object a row (`{idx, t, unit, why, setter, stall, yield, bank, hit, flags,
  op, sass}`, the same facts), `json` the pane's columnar reply below. A posted listing may ask
  for `text` or `rows` too.
- `rows` (text and rows only): `[lo, hi]`, flow idx, 0-based, `hi` exclusive (the UI's `#` is
  idx + 1); a window past the end is clipped, one that starts past it refused. `head` is the
  pane's json prefix and is refused with these forms.
- The header line names the listing, the arch, its calibration, the `mem_cycles` used (with
  the arch's default and its status when the request gave none) and `warps`; then the legend,
  which explains every mark a line can carry (`pipe_text.LEGEND`), and the columns. A line per fact follows when it holds:
  `stale:` (a patch's rows may be stale, `stale_warning`), `tail:` (the hidden trap and NOP
  pad, `tail_hidden`), `bank:` (why there is no bank
  data), `warning:` (an arch without a law: the archs that have one and, for `sm_120`, the
  `sm_120a` it most likely meant), `warps N per SMSP (model v2, median-validated, p90 open at 6-8 warps per SMSP; ...):` (several warps:
  the model and its label, the held-out |error| at that occupancy when set N had it, the block's
  span and the warps' windows from `mw`; the rows' `t` stay the one-warp walk), `unit?:` (the forms in the
  window with no known unit: a misspelt or unknown opcode, or an arch with no pipe catalog), and
  `no instruction rows` for an empty window.
- A row line is `[idx] t unit/pipe why(setter) stall bank flags sass` (`serve/pipe_text.py`'s
  docstring has each column).
- The text and rows replies keep the json reply's header fields (`ok`, `schema`, `arch`, `n`,
  `calibration`, `silicon`, `warning`, `mem_cycles`, `mem_default`, `mem_source`, `warps`,
  `bank_law_arch`, `bank_absent`, `listing_sha256`, `function`, `name`,
  `patch_id`, `listing`, `tail_hidden`, `stale_warning`, `elapsed_ms`), plus `window` (the rows
  answered, null for all) and, with `warps` > 1, `note`.

Reply (`format` json), `kernelscope/sass_pipe@1`, is columnar: one array per field, each of length `n`, indexed by
flow idx.

| field | meaning |
|---|---|
| `t` | issue cycle (-1: no instruction at this idx) |
| `u` | unit index into `units` (-1: unknown) |
| `u2` | the second unit of an op that holds two sub-pipes (-1) |
| `sub` | index into `subpipes` (e.g. `alulite`: a class-B op on the FMA-heavy datapath), -1 |
| `rule` | index into `pipe_map.rules` (-1: the catalog decided) |
| `cls` | index into `classes` for a class-table estimate; `class_provenance[name]` is its source |
| `cstat` | index into `cstats`: the catalog status of a row the map does not name |
| `busy` | cycles the unit stays busy per warp-instruction (0: unknown) |
| `bst` | the status of `busy` (index into `statuses`; -1: busy unknown) |
| `half` | 1: the half-warp pair, the law's busy 2 in cy/op/SMSP on the vector lanes ("The half-warp pair"); else 0 |
| `occ` | the cycles the row enters its lane over, a box each: the law's busy on those lanes (IMAD.WIDE 4; the pair 2); 0: one box ("Entry cycles") |
| `lat` / `latx` | fixed: same-domain / cross-domain use offset; MMA: row-half 0 / 1; variable: write-barrier release (-1: none or unknown) |
| `rrel` | read-barrier release offset (-1) |
| `dom` | 0 none, 1 ALU, 2 FMA, 3 uniform |
| `src` | 0 none, 1 the law, 2 the class table (estimate), 3 the catalog only, 4 the request's `mem_cycles` (a global load; `reason_notes.mem_cycles`) |
| `pg` / `pgn` | guard predicate (index into `regs`, -1 none) and negation |
| `stall`, `y`, `wb`, `rb`, `wait`, `reuse` | the control word (y = raw yield bit: 1 keeps issuing) |
| `bind` | what set the issue cycle: 0 start, 1 the previous gap, 2 a barrier, 3 the unit busy, 4 a bank conflict, 5 a control-flow row's own cost (the previous row's, or a BSSY's interval) |
| `flags` | 1 instruction, 2 estimate, 4 stall 0, 8 unknown unit, 16 class B (steered), 32 fixed latency, 64 catalog entry inherited from another arch, 128 its barrier release is not measured, 256 waits on a barrier whose release is not measured, 512 read release bounded by the write release, 1024 t is a lower bound (an earlier wait's release, an earlier group switch's cost, or an earlier fixed row's bank reads are not known), 2048 t rests on a class-table estimate, 4096 a wait issued too soon after its barrier's setter (not honoured), 8192 never executed (epilogue padding after an unguarded EXIT / unconditional BRA); 16384 is retired (the removed memory-level model's) and never reused; 32768 the unit is the pipe catalog's (the law's pipe map names no rule for the form); 65536 a read of a fixed-latency result below NVIDIA's contract, 131072 below our silicon's observed value (both: "Contract vs observed"); 262144 the request says the warp switches lane group after this row ("Group switches"); 524288 the row's guard is off for every active lane (`@!PT` or the request's `guard_off`): it frees its barriers at the law's guard-off values ("Guards that are off"); 1048576 a fixed-latency pipe by latency.py's class table only, no law naming the form (`F_FIXED_CLASS`: the view draws it through its lane, "The execute columns") |
| `conf` | bank-conflict cycles: what the row's register reads cost (a padded 0 on a row the bank model cannot settle and on every row of a listing with no bank data: read it through `bcy`, which says unknown there). By default: the cycles later rows (or the row itself) waited for them on the warp's own issue slots (`prefetch1` with each row one slot after the previous), added to those rows' issue before their barrier and unit waits, so a later barrier or unit wait can absorb them and leave the window as it was: by default `conf` is what the reads asked for, not the window's bank cost (an S2R, then two three-even FFMAs, the second waiting on the S2R's barrier: the first FFMA reads conf 2 by default and 0 for one warp, with the same t in both); with `bank_stall_hides` (one warp's `prefetch1` reads), the cycles they cost the window, i.e. what later rows waited for them less what a stall, barrier or unit would have held those rows anyway, so the conf of a window's rows sums to its bank cost, the row whose reads held a row being the one with the latest read in a bank that alone kept it from issuing a cycle earlier |
| `bcy` | the bank-conflict cycles each row is known to cost (`pipecells.bank_cells`): `conf` where it is known, null where it is not (a padded 0 included). The page reads this column, never `conf` itself |
| `bhold` / `bwait` | null: only the retired collector queue filled them, which no op reaches. Under it: the row whose reads held this row (-1 none) and the cycles it waited for them at that point (0 when a stall, barrier or unit would have held it anyway; by default, `bank_stall_hides` false, the queue's wait itself, which nothing absorbs); a later refund can leave the holder's `conf` below its rows' `bwait` |
| `opc` | index into `opcodes` |
| `wr` + `wat` | registers written: `wr[wat[i]:wat[i+1]]`, indices into `regs` |
| `rd` + `rat` | registers read, likewise |
| `rdy` / `rdw` / `rds` | per read (aligned with `rd`): the cycle its value is ready, its writer's idx, and the status of the value (index into `statuses`); -1 when no row of the listing writes it or nothing is known |
| `rdn` | per read: why a readiness is a bound (index into `reasons`; `reason_notes[name]` is the law's note), -1 |
| `rdc` / `rdcs` / `rdcn` | per read of a fixed-latency result: NVIDIA's contract for the pair (the one that flags; -1: no NVIDIA sample), its pool (index into `contract_sources`; `none` = no NVIDIA sample, `thin ...` = too few reads to flag) and the NVIDIA reads behind it ("Contract vs observed") |
| `rdcp` / `rdcpn` | per such read: NVIDIA's smallest spacing at the read's operand position and its windows (information, never a flag; -1) |
| `rdcx` | per such read: why its spacing is not exact, bits: 1 a row after the producer waits on a release nobody measured or takes a unit held for an unmeasured time, or a row from the producer on has bank reads whose cycles are not charged (unknown, or no bank data), 2 a row after it hangs on a class-table estimate, 4 a row from the producer on always leaves the straight line; 0 exact. Every contract column is -1 for any other read (no writer in the listing, a variable-latency producer, a row that never runs or has no cycle) |
| `rdp` | per read: the pair-table entry that gave its readiness (index into `pkeys`, e.g. `lsu_pairs:IADD3\|LDG\|address`; several joined by ` + ` for a read at several positions), -1; `pair_prov[key]` is its status, source, note and roles |
| `grdy` / `gwr` / `gst` / `gdn` | the same for the row's guard predicate |
| `bw` / `br` | the offset at which the row frees the write / read barrier it sets, as the walk used it (-1: none, or not measured) |
| `wus` | for a row that waits on a barrier whose release is not measured: that barrier's setter (-1) |
| `uus` | for a row whose unit was last taken for a time nobody measured (no measured rate, a c[] bubble): that row (-1); its t and every later t are lower bounds |
| `ctk` | a branch row (BRA, CALL, RET, BREAK): the cycles from its issue until the next row issues when it is taken (`control`; a BREAK: `control.break_hold` at its stall), -1 |
| `csw` | only with the request's `switch`: a row it names that is a timed BSYNC, the cycles from its issue until the other group's next row (`control.bsync` + `control.bra_taken`); -1 otherwise, also for a switch nobody measured ("Group switches") |
| `lst` / `xst` | status of `lat` / `latx` (index into `statuses`) |
| `lf` / `fst` | a fixed result's latency to the consumers the law's `far` names, and its status |
| `pdat` / `pgrd` | a predicate result's data / guard read offset, also for a mixed writer's predicate (IADD3's carry-out; resolve.pred_result) (-1) |
| `pst` | status of `pdat` (sm_100a's data read is NVIDIA's minimum, `nvidia`) |
| `ust` | status of the row's unit (`assumed`: the catalog's pipe, not verified on this arch) |
| `pp` | index into `pipes`: the row's pipe as the pipe catalog names it (-1: no catalog entry names one, the view says "no pipe data") |

Also returned:

- `units`: `[{id, label, kind, status, source, note, ...}]`, in lane order: fmaheavy, fma, alu,
  uniform, xu, fp64, tensor, lsu, adu, cbu, tex, misc, tma;
- `pipes`: `[{pipe, label, subpipe, provenance}]`, the catalog pipes the rows index by `pp` (see
  "Every row's pipe" below);
- the law sections `forward`, `issue`, `predicate`, `upredicate`, `banks`, `release`,
  `fixed_overrides` and `pipe_map` (status, source, note; `statuses` / `notes` for a value whose own
  status differs from its section's, such as the inferred stage count), plus `domains_note`; the
  pair tables are not copied: `forward.pair_tables` gives each one's status, note and size, and
  `pkeys` / `pair_prov` the entries the reply used;
- `control`: the law's control section (branch and sync costs, the divergent if-then / if-else
  cells), flattened like the others;
- `calibration` (`measured` / `uncalibrated`), `silicon` and `warning` (null with a law; for an
  arch the law does not name: what the walk reads in its place, the archs with a law, read from
  the law, and an arch one suffix away from one of them, `sm_120` -> `sm_120a`, by name);
- `blocks` (`[first, last, loop_header]`);
- `bank`: the bank model's `reads`, `at`, `ops` (`[reg, port, flags]` per read), `hset` (per read, the
  row whose flag set the entry it hit, -1 for none), `held_at` / `held` (per row, the reuse entries
  the model is certain of before the row's reads, as ids into `entries`), `entries` (`[port, reg,
  set row, rewritten at]` per entry, -1 when nothing rewrote the register), `kind`, `flags`,
  `hazards` (its stale-reuse reads) and `law`, plus its `conf`, `stall` and `free` when the bank model
  times the reads (`bank_mode` `marginal`: every SM arch). `bank_absent` says why there is no bank data (null with it; `bank_why` is the bank
  column's reason table, below). See [BANK_MODEL.md](BANK_MODEL.md) for the per-read flags.

- `mem_cycles`: the value the walk used (the request's, else the arch's default); `mem_source`
  `request` or `default`; `mem_default`: the arch's default, `{arch, value, unit, status, source,
  note, also, form, from, table}` (below), in every reply.
- `contract`: `{available, reason, floors, min_reads}`: whether NVIDIA's contract could be read
  for the arch (`reason` when not: then every contract column is -1), the floors' identity (file
  names, md5s) and the reads a contract needs to flag; plus `contract_sources`, the pool names
  `rdcs` indexes (`thin ` + a pool: too few reads, never a flag; `none`: no NVIDIA sample).
- with `warps` > 1 only (a request without the key, or with 1, gets the one-warp reply byte for
  byte): `warps`; `own`, `share`, `wall` (per row: the cycles the row needs after its warp's previous
  row, the SM's cycles per op on a per-SM unit, the full wait mask: the multi-warp walk's inputs); and
  `mw`: `{model: "v2", warps, span, window: {min, median, max}, t, delay, validation: {label, blind:
  {set, W, v2, v1}, set, W, v2, v1, harness, old_harness: {N: {v2_blind, v2, v1}, P: {v2, v1}}, note}}`,
  below (`blind`: set P, blind for this model; both sets measured with the harness's lap fence,
  `old_harness` the numbers before it).

#### Refusals

Every refusal is the serve's envelope, `{ok: false, stage, code, error, hint, detail}`: `error`
says what was wrong and why, naming the key and its allowed values and showing the value sent
in its JSON spelling (`got null`, `got "36"`); `hint` says what to send next. An agent branches
on `code`:

| code | http | when | next |
|---|---|---|---|
| `bad_request` | 400 | a key's value is malformed: no `arch` on a posted listing, an empty `ic`, an encoded row without its text, `mem_cycles` not an integer 1..20000, `warps` not an integer 1..16, above 1 on an arch outside `MW_ARCHES` (sm_120a), or above the multi-warp work bound (4 SMSPs x warps x warps x rows <= `MW_MAX_WORK`, 250 000; the words give the most warps the listing allows), `format` not json / text / rows, `rows` with json, `head` with text, a listing the bank model rejects, a `switch` / `guard_off` / `guard_on` naming rows that cannot carry it | the hint for that key (the `mem_cycles` hint names the arch's default, the `arch` hint where the archs with a law are listed) |
| `unknown_key` | 400 | a key the op does not read, with the closest known key; the removed `mem_level`, with words naming `mem_cycles` | `detail.allowed` |
| `unknown_artifact`, `unknown_function`, `no_flow`, `no_arch`, ... | 404 / 409 | by name: the listing cannot be read (`serve/listing_src.py`); `unknown_function` names the artifact's functions | the hint |
| `timing_unavailable` | 200 | the serve's sass-isa checkout has no timing law | point `SASS_ISA_ROOT` at a current checkout, restart the serve |
| `model_error` | 200 | the model failed on a valid request (stage `model`; never a traceback) | report it with the listing; the same request reproduces it |

An arch with no law is answered, never refused: `calibration` `uncalibrated` and a `warning`
(above). `sass_pipes` refuses a missing `arch` and a missing or empty `ops` without `name`
(`bad_request`, with a hint), an unknown `name` (`unknown_artifact`) and an artifact it cannot
parse (`bad_artifact`); an arch with no pipe catalog is answered with `catalog: false` and null
pipes.

### Contract vs observed

Every read of a fixed-latency result (the producer's `flags` has 32) carries NVIDIA's numbers
beside ours:

- **Contract** (`rdc`, the one that flags): the STRONG value, the smallest spacing NVIDIA's own
  words give the producer into the consumer's root at any operand position, else into any
  consumer, from the first such pool with at least `contract.min_reads` (30) NVIDIA reads; its
  pool (`rdcs`) and reads (`rdcn`) ride along (`sass-isa/timing/contract.py`, `contract.pair`
  without `pos`; NVIDIA's words only, never a silicon rule or a cap). The pools reach over
  spellings and positions because the exact pair alone is too sparse: nvcc emits SEL.64 ->
  SHF.L.U32 at 5 where the corpus's reads of that exact pair never go below 7. A value no pool
  gave 30 reads is `thin <pool>`: shown, never a flag. The model passes the read's register kind
  (R, UR, `P.G` for an @guard, `P.D` for a predicate operand, `UP.G` / `UP.D`); a read of both
  kinds takes the larger. NVIDIA never read the producer: no contract (`rdcs` names `none`),
  never a flag. A class value of the law (`raw_same`, `pred_data`) is never used per edge.
- **At this operand** (`rdcp` / `rdcpn`, information only): NVIDIA's smallest spacing with the
  read at this position (the producer's destination unit, `d0h1` for IMAD.WIDE's high half, and
  the consumer's operand role, `D0h0`, `A0h1`, `G-1h0` for a guard; `d-1h0` / `?-1h0` where the
  text does not place it), from the narrowest pool with 30 reads (the exact pair there, its
  spellings there, the pair or its spellings at any position, the producer into the consumer's
  root), and its reads; the view marks it thin under 30. It never flags; the words say when a
  spacing is below it.
- **Observed**: our silicon's value, the read's `rdy` (the readiness the view already draws).

The spacing is `t[consumer] - t[producer]`: the walk's issue distance, the stall sum plus what the
walk adds (a stall-1 raw-yield-0 cost, a bank hold, a wait). NVIDIA's numbers are stall sums, so
where the walk adds cycles an encoded spacing below NVIDIA's can go unflagged. Two row flags:

- 65536 `F_BELOW_CONTRACT`: the spacing is below the contract. The view says "below NVIDIA's
  contract: tighter than NVIDIA ever emits; relies on silicon observation".
- 131072 `F_BELOW_OBSERVED`: the spacing is below the observed readiness, and that readiness is a
  silicon observation (status CONFIRMED or measured, `pipemodel.OBSERVED_STATUSES`). The view says
  "below our silicon's observed value: a stale read is expected". An inferred bound (`wide_bound`,
  `class_b_bound`, an unmeasured consumer) is not an observation: it is drawn with its mark and
  never flagged. On nvcc's own code every read below our readiness sat on such a bound.

The flags and the contract columns are the one-warp walk's: the listing's own spacing, one warp
alone, the tightest case. `warps` > 1 adds the multi-warp walk (`mw`) beside them and changes
neither: other warps only delay a warp's rows (`mw.delay`), so a flagged read is the listing's
own, whatever else runs on the SMSP.

A spacing that is not exact (`rdcx` not 0: an unmeasured or estimated release after the producer,
or a row between that always leaves the straight line, so the consumer is not reached from the
producer by falling through) sets neither flag, and the words say why. A failing contract lookup
drops the contract columns and flags (`contract.available` false with the reason), never the
reply. The view marks a flagged row with a pill on the issue card ("below NVIDIA", "stale read"),
an outlined tick on the strip, and each read's words (spacing, contract with its tier and windows,
NVIDIA's smallest at the operand, observed) in the row's and the operand's hover.

The negative control is nvcc itself: every test kernel built fresh for sm_120a has zero
`F_BELOW_CONTRACT`. The contract is NVIDIA's evidence, not a safety proof, and a silicon flip is a
lower bound on the spacing a pair needs, never a safe value.

### Collector fill

On a bank conflict the operand collector reads a register on an earlier cycle and holds it for the
cycle its row needs it. The COLLECTOR section draws it from the bank column's
per-read fields ("The bank column" below: `cfc` / `cfn` / `cfs`, aligned with `rd`), per register
the row reads (`rd` in `rat[i]..rat[i+1]` with `cfs` > 0): a line per register, a box per cycle
from `cfc` to `cfn`, yellow on the cycles before `cfn` (collected early and waiting) and red at
`cfn`; a reuse hit (`cfs` 2) has only its `cfn` cell, outlined green; `cfs` 3 (a reuse value on a
yield row, read anyway, which only a `value_only` law gives) is drawn like a file read and its hover says the reuse value came too. The
box of the current cycle is outlined. The view derives no cycle: a reply without the fields (no
bank data) draws no fill, and a malformed one (a `cfs` outside 0-3, a file read needed before it
is collected, a field of the wrong length) fails the reply closed, in words.

At cycle T the section shows every row whose fill spans T (its earliest `cfc` to its latest
`cfn`), the row issuing at T first, as many lines as the panel's height holds; the last line then
says `+N more` (its hover names them). A span too long for a box per cycle draws its held cycles as
one yellow bar and a tick at the current cycle. The legend's `fill` key shows when a row has a fill.

### Global load latency (`mem_cycles`)

`mem_cycles` is the completion latency of a 32-bit global load (LDG, LD;
`pipemodel.GLOBAL_LOADS`). Its default is the arch's measured L1 hit. Wider LDG forms
add their measured width excess from the same timing law: release(width) minus
release(32 bits). The knob changes the scalar baseline; it does not erase the width
cost. An architecture with no measured width row keeps its baseline. A100 has measured
LDG releases only; its fixed-pipe and multi-warp behavior remain unmeasured.

The law's native `LDG.ENL2.256` release is measured too. The one-warp draw, multi-warp
walk and ktime prediction consume the same per-row release. The issue replay carries
its width excess in the artifact's `load_width_deltas` and applies it in both Python
and the browser, including cache-level what-ifs. The calibration snapshot freezes these
width values and includes them in its cache fingerprint. Native 256-bit LDG counts
1,024 bytes per coalesced warp in the multi-warp footprint and byte-port model.
No scheduler or NVIDIA dependency
spacing is lowered. These are warm L1 measurements; they do not supply a measured
256-bit L2 or DRAM release.

Such a row has `src` 4 and the `mem_cycles` reason note. Its LSU occupancy and read
release stay the law's values. LDC, ULDC, LDCU, LDS, LDSM, LDL, LDGSTS and atomics
keep their existing timing.

The view's header holds the number: a box labelled "global load" (cycles) and a preset menu, L1 hit
40, L2 hit 300, Default Estimate 500, DRAM optimistic 700, DRAM pessimistic 1200 (`MEM_PRESETS` at the top of
`sasspipe.js`). A preset only writes its number into the box; the serve sees the number, never a
preset's name. The page always sends `mem_cycles`: the viewer's own value (the hidden setting
`sass.pipe.memCycles`, kept per viewer), else the Default Estimate, 500. A viewer who never chose,
emptied the box or picked the Default Estimate has nothing stored, follows the default and sees it muted.
A stored number stays theirs, 500 included: leaving the box untouched never changes what is stored.
The serve's own default below is what an API or MCP call without
`mem_cycles` gets; the page no longer shows it. The header's cycle box repeats the answer's number in
one line of its hover.

#### The default: the measured L1 hit per arch

`pipemodel.mem_default(arch)` reads one table, `src/lineinfo_split/mem_l1_hit.json`
(`kernelscope/mem_l1_hit@1`), with the source per arch in the data: the L1-hit release (issue to
the write barrier's release, one warp, idle GPU, SM cycles) of a plain 32-bit `LDG.E`. An arch
with a timing law reads the law's own LDG release (`resolve(arch, "LDG.E")["release"]`: value,
status and source; the table holds no copy). Status: CONFIRMED / measured (our silicon, read
directly), inferred (our silicon, with a stated correction or a bound). An arch with no
measurement of ours carries no number (`unmeasured`, with why), never a guessed L1 value. It takes the model's own default, latency.py's `memory_global` class (350, an L2-hit
assumption), as status estimated (`from: "model"`), and its note says "no measured L1 latency for
<arch>: using 350, the model's default". An arch the table does not name gets its `default` row
(unmeasured).

| arch | cy | status | how it was measured |
|---|---|---|---|
| sm_120a | 36 | CONFIRMED | the law: a scoreboard clock cell, one warp, 3 rounds |
| sm_103a | 31 | inferred (law) | a barrier-serialized same-address chain's slope, which bounds the release from above |
| sm_100a | 31 | inferred (law) | as sm_103a, and a clock cell (an LDG.E to an L1-primed line between two clock reads) reads 35 - 4 = 31 |
| sm_90a | 31 | inferred (law) | the same clock cell on an H200: 35 - 4 = 31 |
| sm_89 | 32 | inferred (law) | the same clock cell on an L4, minus 4 |
| sm_80 | 31 | inferred | the same clock cell on an A100, minus 4 |
| sm_75 | 350 | estimated (model) | no measurement: the model's default (latency.py `memory_global`) |

The clock cell reads 40 on sm_120a, where the release is 36 (CONFIRMED), so 4 cycles are the cell's own clock reads.
That 4 is measured on sm_120a only, so the other arches' values are inferred; on sm_103a the cell's 35 - 4 = 31
agrees with the exact chain slope, and the cell's stall counts alone (3 cycles) bound each inferred value from above
by one more cycle. sm_75 has no measurement (the model's default), and sm_80, sm_89, sm_90a, sm_100a
and sm_103a have no direct issue-to-release cell. The wider forms differ (sm_120a: `.64` 40, `.128` 48), but the box
is one number for every global load. The `L1 hit` preset stays 40, because it is a menu value, not the default.

The basis: sm_120a, one warp, idle GPU, a sequential dependent chase: L1 36, L2 348-365, DRAM
870-1010 cycles (sass-isa's `load_level` data and resolver keep them). An earlier reuse model
(affine address value numbering: first touch at L2, proven re-reads at L1) was removed.

The memo (6 replies and 200 MB at most, counted from the objects each holds; an answer past 200 MB is not kept) is keyed by every input: the
pipe law, the catalog, the bank law, the schema, latency.py's class table, NVIDIA's contract
floors, the listing, `mem_cycles`, `warps`, `bank_stall_hides`, `switch`, `guard_off` and `guard_on`.

### Several warps (`warps`)

The walk above is one warp alone. `warps` = p > 1 (sm_120a only, `MW_ARCHES`) says the SM runs p
warps on each of its four SMSPs: one CTA of 4 p warps (warp g on SMSP g % 4) that leave one barrier
and each run the listing's rows in order. It is a number the user sets, never inferred from the
kernel. The reply's `mw` is model v2 (`pipemw.multiwarp_sm`, `mw.model` "v2"), which walks the
whole SM: all four SMSPs and the units they share. Each warp keeps the walk's own cost of every row:
`own` (its gap, bank reads and control cycles after its previous row; by default the bank reads'
wait on the warp's issue slots, with `bank_stall_hides` none) and its barriers and their releases.
The walk's own bank port below takes the larger of a row's `own` and the cycle its bank is free, so a
row's bank cost counts once: one warp per SMSP reads the default walk's time (63 cycles in one
measured cell, against one warp's 48), and where the port binds both modes read alike. What the
warps share, and the silicon each step rests on (an RTX PRO 6000, sm_120a):

- **the issue port of each SMSP**, one row per cycle, greedy then youngest: the warp that issued
  last keeps the port while its last row had raw yield 1 and it is ready (two clock reads back to
  back read 1 cycle at every occupancy), else the youngest ready warp takes it (sm_120a: FFMA warps
  finish in pairs by descending warp id; Huerta et al. 2025 saw the same on Ampere);
- **barrier-exit skew**: the warps leave in groups of four (one per SMSP), youngest group first,
  group k of G = p starting round((G - 1 - k) / (G - 1) x (`skew_a` + `skew_b` x 4 p)) cycles late.
  It depends on the harness's BAR.SYNC stall: 3 + 0.1 x 4 p fits a stall of 6 (3 / 5 / 6 cycles at
  8 / 16 / 32 warps), and a stall-5 form left 10 / 16 / 24;
- **a per-SMSP unit** (law scope SMSP): each sub-pipe takes one op per `busy` cycles; a steered op
  takes its sub-pipe by the law's `steer` order, as the walk (`steer_pick`, lane steer);
- **a per-SM unit** (law scope SM: fp64, the LSU, the ADU): one server for the SM, first come first
  served, `share` cycles an op (1 / the law's peak), behind a per-SMSP stage that takes one op per
  `busy`;
- **per-SMSP queues** in front of the queued units: XU, fp64 and ADU 3 ops each (`q_xu`, `q_fp64`,
  `q_adu`); the LSU's by kind, 6 for global loads that hit L1 (`q_lsu_g`), 1 for shared memory
  (`q_lsu_s`), 1 for ops through the byte port (`q_port`). An op issues while its queue has room. An
  LSU op leaves its queue when its SMSP's stage takes it (an op through the byte port: when the port
takes it) and has no other gate at issue; on the other
  queued units a warp still holds the unit its own `busy` (fp64's per-warp hold: set L's post-hoc fix);
- **the SM's L1-miss byte port**, 32 B a cycle (`port_bw`; on an RTX PRO 6000 an L2 stream from one SM reads
  31.9 B/cy, and STG.128 16.0 cycles per warp-op at 2..32 warps). A load that skips L1 (STRONG.GPU /
  SYS, NA, CG, CV, MMIO, VOLATILE, LDGSTS) takes bytes / 32 cycles of it and releases `l2_lat` (365)
  after the port takes it. A global store or reduction takes max(bytes / `st_bw` 32, `st_min` 8);
  a store to a line an earlier store of the listing wrote (same base, same 128 B line of its
  offset) merges with it and pays no minimum (`st_merge`). A store waits only for a free entry of
  the 16-entry store buffer (`sbuf_n`), which it holds until the port has sent it. Such an op keeps
  its LSU queue slot until the port takes it, so a backed-up port stalls issue;
- **the L1 footprint**: when the CTA's L1-hit loads (each distinct address once, every warp its own
  lines, as the harness lays them out) exceed the 80 KB of L1 beside 48 KB of shared memory
  (`l1_bytes` 81920), they miss and take the byte port (set M m1_plain_n8: port bound at 24 / 32 warps);
- **the register banks of each SMSP**: two banks, one read per bank per cycle, shared by the SMSP's
  warps. A row reads its after-reuse counts (the bank column's `be` / `bo`) when its own warp issued
  the SMSP's previous row, else its before-reuse counts (`be0` / `bo0`: another warp in between
  evicts the reuse cache), and issues once both banks it reads are free.

`mw.span` is the block's time on the SM: from the first warp's first row to the last row of the last
warp. `mw.window` is the fastest, median and slowest warp's own window (its first row's issue to its
last row's), which omits the cycles a warp waited before its first row. `mw.t` is, for the warp that
finishes last (a tie: the one that waited longest), each row's issue cycle from that common start
(-1: no row, or never executed); `mw.delay` the cycles each of its rows waited beyond its own gap and
barriers (for the port, a unit, a queue, the byte port, the store buffer or the banks, its own earlier
ops included). `mw.validation` carries the held-out check below and its label. At p = 1 (four warps,
one per SMSP) v2 reproduces the one-warp walk row for row on a listing whose units are all per-SMSP;
a per-SM unit or the byte port is shared by the four warps, so there the fourth SMSP's op starts
later (an LDG releases 3 x 2 = 6 cycles after the walk's, a DADD 3 x 19 = 57: by design).


**How well it predicts.** The reply carries its validation as `mw.validation`. The several-warps walk was fitted
on measured cells and then checked blind on held-out straight-line blocks, among them 60 blocks from real kernels
(CUTLASS, ThunderKittens, flash-attn, vLLM, cuDNN and more), against spans measured on sm_120a with a fenced timing
harness. Its median block-span error is about 2 to 6% from 2 to 8 warps per SMSP, while its 90th percentile stays
at about 10 to 20%, above a 15% target at 6 and 8 warps per SMSP. The tail is mostly blocks that the one-warp walk
already misses alone, and memory blocks. The model merges same-line stores (`st_merge`), which was fitted on the
misses of one held-out set, so that set no longer counts as blind for it.


Not modelled: loops and whole kernels (one straight-line block, rows in order, branches not
followed); a guarded L1-skipping op (the walk cannot tell whether it runs: a leader-lane REDG runs, a
guarded STRONG.SYS load in set L did not; it always takes the port); what the one-warp walk misses
alone (MATCH.ANY / REDUX.OR: n27 reads 386 at one warp against 46; an LDG.E.EF that misses L1, n20
400 against 95); ADU-heavy blocks at 8 warps per SMSP (LDC / LDC.64 / S2UR read 35% fast on one fit set,
yet an LDC probe on sm_120a shows no wide-LDC penalty); the bank port over-charges a dependent FFMA chain
at 1-2 warps per SMSP (+22..33%); memory latency under load beyond the byte port; divergence;
more than 8 warps per SMSP (checked up to one CTA of 32 warps; `warps` takes 1..16).

Only the archs in `MW_ARCHES` (sm_120a) take `warps` > 1: every other arch refuses it (`bad_request`)
until its own multi-warp constants are measured, because the walk would run on sm_120a's port,
queues, skew and steering, and a unit with no law rate would never contend. The work bound is
4 SMSPs x warps x warps x rows <= `MW_MAX_WORK` (250 000): at 16 warps per SMSP 244 rows, about
3 s for a store-heavy listing (the slowest kind) and about 1 s for a mixed one; 200 rows at 8 warps
per SMSP take 0.1 s (FFMA) to 0.7 s (all stores) of the walk. A warp whose earliest issue
lies ahead is not re-examined until it could issue (every shared state only moves later), which
keeps the issue order of a full re-examination.


### Every row's pipe

A row's pipe has ONE source, the arch's pipe catalog `sass-isa/schemas/<arch>/pipes.json` (generated
by `tools/pipe_catalog_build.py`), looked up through the resolver's own catalog lookup
(`resolve.catalog` / `catalog_entry`: the longest dotted key whose modifiers the form carries, else
its root). `pipemodel.catalog_pipe(arch, form)` gives `{pipe, label, subpipe, provenance}`:

- `pipe`: the entry's `pipe` without its `pipe_` prefix (`lsu`, `cbu`, ...);
- `label`: what the view writes, the pipe, except an sm_120a ALU op steered per instruction
  between the ALU sub-pipe and the FMA-heavy datapath's alulite sub-pipe (`subpipe` `alu-steered`;
  NCU reads alu + aluheavy + fmaheavy), which reads `alu-lite` (the pipe stats still accept the older
  spelling `alu(lite)`);
  the page writes the catalog's FMA sub-pipe labels short (`panes_sass.js` `pipeLabel`, the one display
  mapping; the data keeps the catalog's strings): `fma(heavy|lite)` reads `fma`, `fma(heavy)`
  `fma-heavy`, and `fma(heavy+lite)` `fma-dual`, in its own colour;
- `provenance` `{basis, from_arch, method, evidence, assumed, text}`: the entry's
  `pipe_provenance` (basis `measured`, `no-issue`, `undecided`, `inherited` or `unverified`;
  `assumed` unless measured). An entry without the field (an older catalog) gets only what its
  fields state: `pipe_evidence` measured = this arch's NCU census agrees; `status`
  `inherited-<arch>` = copied from that arch; anything else = the catalog's assignment, not
  verified here. For a form the catalog has no entry for, the resolver's own `pipe_provenance`
  on its `pipe` field gives the pipeline's entry its provenance; a catalog entry keeps its own,
  so the pipeline marks a name as the pane does.

Two surfaces read it:

- the SASS pane's `pipe` column: `POST /api/sass_pipes` `{arch, ops: [form, ...]}` and/or
  `{arch, name}` (an artifact of the data dir: every form of every function of it) answers
  `kernelscope/sass_pipes@1` `{arch, catalog, ops, pipes: [entry or null per op]}`. Where the
  timing law covers the arch, each entry also carries `units` (the law's units, `mode` and
  measured `steer` order for the form: `pipemodel.physical_unit`) and the reply `unit_labels`;
  a form NCU gives no pipe (`control`) carries the units a law rule gives it on another arch,
  with `from_arch`, on every arch. The pipe stats panel groups by them (SASS_COLUMNS.md "Pipe stats and folding every block"). The page
  asks ONCE per listing: by name when it starts to fetch an artifact, so the answer is in before
  the artifact's parse and first paint; then only the forms that answer missed (a patched
  listing's rows are asked before they install). It asks only when `/api/status`
  `sass_pipe.pipes` names the schema and keeps no pipe table of its own. A refusal in words shows
  "no pipe data", with its code in the hover, and is final; a lost ask is retried after 1, 4 and 15 s, then the cells
  say "no pipe data" (the hover names the reason) and the page stops asking (an idle tab never polls). The serve
  loads the resolver and every arch's catalog at start (`pipe_ops.prewarm_pipes`), so the first
  ask is answered warm. A cell shows the pipe's name and nothing of where it came from: an
  assumed or inherited pipe reads like a measured one, with no mark. The name is the resolver's
  `pipe_label.shown` when it has one (`pipemodel._with_shown_name`, which also takes the pipe and
  the provenance from a law that overrides the label), else the entry's `pipe_label`, else its
  unit. A form NCU attributed to NO pipe (the catalog's `pipe_control`; `pipemodel.ncu_no_pipe` is
  the one predicate, and the reply entry carries `ncu_no_pipe: true`) reads `control`, measured on
  this arch or inherited from a sibling's no-issue record, with no mark on the name, and its hover reads "pipe control: no execution pipe of its own"; when the
  resolver shows another name, the cell reads that name like any other pipe. An entry whose pipe
  is empty reads "no pipe", with the hover "no execution pipe". A label confirmed by a ruling
  (pipes.json `pipe_provenance.confirmed`:
  sm_100a = sm_103a except FP64, sm_120a S2R = sm_103a's) is not assumed. Its
  `pipe_provenance.text` says "confirmed by ruling" with the ruling's date, which the ISA viewer's
  pipe chip shows in its hover. The cell's hover (`webui/panes_sass.js` `pipeTip`, a row tip, so
  it shows while `ui.rowTips` is on) names the pipe, with an FMA sub-pipe in words, and never the
  catalog's provenance text. A cell reads "no pipe data" for a form with no entry, an entry with no
  pipe, or a refused ask; that cell's hover is not a row tip, and for a refusal it gives the
  refusal's code and, when there are any, its words. A form no arch measured keeps its old label.
  The viewer's NCU evidence stays the opcode's hover detail;
- the SM Latency Model: ONE name per row, the pane's. `pp` gives each row its
  catalog entry, whose `label` is the resolver's `pipe_label.shown`; the issue card, the
  in-flight list and the row hover write it with the pane's own mapping (`panes_sass.js`
  `pipeLabel`), with no mark for an assumed provenance, so a row
  reads exactly what its pipe column cell reads (UTMALDG `tma` in both; it read `tensor` in the
  pane and `TMA` in the card). One refinement: a row of the FMA family the law put on one
  sub-pipe says which one this issue took, in the pane's words (`fma-heavy`, `fma-lite`, both:
  `fma-dual`); the pane writes the class (`fma` for FFMA). A steered class-B ALU op (sm_120a's `alu-lite`: ISETP,
  MOV, SEL, IADD, ...) keeps the pane's name on both lanes; its hover says which sub-pipe this
  issue took: the FMA-heavy datapath's lite ALU (the law's first choice), or the ALU when that was
  busy (it said "steered to the FMA side" on the ALU lane too). A row with no catalog entry reads
  "no pipe data" in both, even where the law draws it on a lane (sm_103a UCGABAR.ARV on
  uniform; the hover names the lane); only a reply with no `pp` at all (no catalog) writes the
  law's unit. The lane a row is drawn on stays the walk's unit (the
  timing law's pipe map, else the catalog); where it is not the name's pipe (sm_120a BRA
  `control` on the CBU lane, LDCU on misc, UMOV / VOTEU on uniform: the law draws them there,
  `units_status` inferred, while NCU counts no pipe) the hover says "drawn on the ... lane".
  The pane and the pipeline show one name for every key of every catalog. A row with no result and no barrier (BRA, EXIT, BSSY, ...) is drawn in the
  in-flight list at its issue cycle with its unit's tag, so every row shows a pipe; the legend
  adds ADU, CBU, TMA (and fp64, MMA, TEX, misc) when a row of the listing uses them.

### The bank column (`pipebank.py`)

With bank data (`bank` not null) the reply adds one bank column per row,
drawn as `<n>+<m>`, even + odd (`2+1`: two even-bank reads, one odd): the register-file reads this row needs per bank parity after the reuse cache. Both counts
always show, a 0 included (`2+0`), so the cell never changes shape. Nothing else is a display form.

**Which rows.** Only a fixed-latency row (resolve's `fixed`, flag 32; on an arch with no timing law,
a row latency.py's class table calls fixed-latency, flag 1048576). A variable-latency row (MUFU,
SHFL, LDG, LDS, STG, LDC, S2R, ...) reads its operands through another path: all its bank fields are
-1 / null, its reads get no fill, and it holds no operand collector in the walk.
An arch with no pipe catalog (sm_86, the reply's `catalog: false`) has no class table row for its compute
instructions, so none is fixed-latency and every bank field is -1. The SASS pane then leaves the column out once
the whole answer is in, and the columns menu says "no bank column: sm_86 has no pipe catalog", which fits on one
line of the menu at its usual width; a narrower menu (a phone's) wraps it (`webui/sassbank.js`).

**Counts.** One read per register (a register named twice or three times is read once; the
bank model takes a three-slot register's read a cycle late, reads.distinct `triple_late`); a reuse
hit is no read, on a raw-yield-0 row too (the reuse law's `served`: the yield drops the cache after the row's own reads). IMAD.WIDE's cell shows only its first half-row: A, B and both C registers, after reuse.
Duplicate 32-bit sources share a read, while C.hi has a separate wide-operand transaction even
when it aliases A or B. Its later half-row re-reads A and B at t + 2 with no early cycle or reuse
service, including two reads when A = B, and reads no C. These re-reads appear separately in
its hover and in the bank reply's operand list. They colour the following row when that row
waits for them; the waiting row's hover names the earlier row and register. The common
`IMAD.WIDE R2, R11, 0x4, R2` therefore shows an uncoloured `1+2`, with its later R11 re-read
listed separately. The [IMAD.WIDE section of REGISTER_BANKS.md](REGISTER_BANKS.md#imadwide) explains the selected rule and
its limits. The same split applies to .U32 and .X, while IMAD.HI remains unsplit.

`be` and `bo` retain the total transactions for timing consumers. `bfe` and `bfo` are the
first-half counts displayed in the bank column and collector panel. For an ordinary row
these pairs are equal. Both multi-warp models keep t + 1 and t + 2 with the wide warp; cycles
left idle by its stall or its later unit wait stay available to other warps.

**Colour class per count cell** (`bank_classes`, rising concern; the row's `bcl` is the max):

| class | when |
|---|---|
| `none` | at most one read of the bank per read cycle, reuse removed none |
| `green_subtle` | reuse removed the bank's reads but there was no conflict (1 -> 0) |
| `green_subtle_guaranteed` | the same, and every hit that removed a read is guaranteed (below) |
| `green_dark` | reuse brings a conflict back to one read per cycle (> 1 -> <= 1) |
| `green_dark_guaranteed` | the same, guaranteed |
| `green_bank_free` | The committed operand placement fits without this bank delaying collection, and the source values are ready at those read cycles. |
| `yellow` | Entry history, readiness, issue timing or the read form does not support a proof. |
| `very_red` | The modeled visibility window cannot fit the reads, but a legal placement exists with visibility relaxed. |
| `red` | Maximum red: even with visibility relaxed and earlier reads rearranged, entry releases and bank capacity cannot meet the original consumer time. |

The shared collection engine retains one entry per operand position and bank.
Demand visibility and operand consumption are separate times. Encoded stalls
advance visibility differently from RF collection delays. The timing walk and
collector drawing use the same committed placements, including reads several
instructions earlier.

The strongest red requires a feasibility certificate with more required reads
than available bank cycles. Its tooltip names the source demands and entry
releases. Very red requires both a failed finite-window check and a successful
relaxed placement. A separate four-instruction counterfactual says whether that
larger window would suffice; it is not a claim about hardware depth. These proofs
hold for the modeled straight-line history, with earlier consumers fixed at
their modeled times. An exhausted proof budget is unknown.

A green or very-red witness also checks source readiness. A fixed-latency RAW
hazard stays a correctness diagnostic; the model does not invent a hardware
stall to make underscheduled code correct. Unknown paths, waits, truncated
history and other warps using intervening RF cycles can prevent a guarantee.
Special reads retain their existing timing rules and carry a named limitation.
The compatibility display can still prove a one-cycle early read; failure of
that older check is yellow, never maximum red.

A hit is **guaranteed** when the warp cannot be descheduled between the entry's setter (the row whose
flagged read last set it: `bankmodel.analyze(..., hit_rows=True)`'s `hset`) and this row: every row
from the setter up to this one is fixed-latency with stall 1, no yield bit, no wait mask (this row
included) and is not a control row (BAR, UCGABAR, BSSY / BSYNC, WARPSYNC, DEPBAR, branches, EXIT,
...), and the walk issues them back to back (t + 1 each). Else a deschedule can lose the entry
(another warp's reads evict it): `g_stall`, `g_yield`, `g_wait`, `g_control`, `g_variable` (a
variable-latency row between can stall on its unit or queue), `g_gap`, `g_no_encoding`,
`g_t_uncertain`.

**Fields** (only with bank data; a reply without is byte for byte what it was):

| field | meaning |
|---|---|
| `be` / `bo` | reads per bank after reuse: even / odd (-1: nothing to show) |
| `be0` / `bo0` | the same before reuse |
| `bce` / `bco` | the colour class of the E / O cell, index into `bank_classes` (-1) |
| `bwe` / `bwo` | why the cell has its class, index into `bank_why` (-1: nothing to say) |
| `bcl` | the row's class: the max of the two (-1) |
| `bpv` | the previous row the stall-1 rule looked at (-1: none, or a region start) |
| `bru` | reuse guaranteed: 1 every hit that removed a read is, 0 one is not, -1 no such hit |
| `btip` | `collection` contains the timing trace and per-bank feasibility results for positioned reads, or the compatibility rule's named limitation. For IMAD.WIDE, `first_reads` lists the first pass's file reads, `first_before` gives its counts before reuse, and `rereads` lists the later A/B reads. A waiting row's `blocked_by_second` names each earlier second-pass read as {row, reg, bank}, including across rows that read no registers. Also `cycle1` (other forms' second-cycle reads), `reuse` [{reg, port, set (the setter row), guaranteed, why, row (the row that breaks it, -1)}], `pf` [{bank, reg, at, ok, why, row}] and `unknown` (the bank model's reason). The value is null when there are no extra facts. |
| `btx` | the tooltip's short line, key numbers first, or null |
| `cfc` / `cfn` / `cfs` | aligned with `rd` (one per register read): the cycle the register is read into a collector, the cycle the row needs it, and the source (0 none: not a GPR file operand, or no bank data; 1 a file read; 2 a reuse hit, no read: `cfc` -1; 3 a reuse value on a yield row, read anyway, which only a law with `reuse.yield_row_hits` `value_only` gives, and the shipped law has `served`) |
| `bank_classes` | [{id, colour, case, words}] |
| `bank_why` | [{id, words}] |
| `bank_notes` | {column, imad_wide, timing, fill}: the deeper explanations |
| `bank_stall_hides` | the mode the walk used |

`cfn` is the cycle the row's pass takes its operands, after its last first-pass file read.
IMAD.WIDE takes both C.lo and C.hi in that first pass. Its separate A/B re-reads begin at issue
+2 and can delay a later row, which receives the bank cost. A register read earlier waits in
its collector.


**How bank reads enter t.** A variable-latency row holds no collector, so rows after an LDG, LDS or STG that waited
for its reads issue earlier. By default a stall does not hide a conflict, and a row's reads run by `prefetch1` on the
warp's own issue slots (`pipewalk.py:_Walk._slot_hold`), so at stall 1 and raw yield 1 the default reads what one
warp reads. A row's wait on the issue slots is part of its `own`, so one warp on one SMSP still replays the default
walk, and the multi-warp reply keeps the bank cost the default charges.

With `bank_stall_hides: true`, where the bank model times the reads, the walk no longer adds each row's one-warp
marginal stall to its gap, because those stalls overlap and a stream of conflicting rows would pay for each conflict
twice. Each row issues where its reads fit by `prefetch1`, a variable-latency row too, and an IMAD.WIDE's second
half holds the next row from its own issue as the bank model's items do. A row's `conf` is charged against the walk
without banks, so a wait that a later stall, barrier or unit absorbs costs nothing.

The timing law's IMAD.WIDE `stall_extra` (the next row at stall + 2) applies on every arch in the law (sm_89 and
sm_90a take it inferred). An IMAD.WIDE row holds its next row to stall + 2: 2 more cycles at stall 3 or more, and at
stall 1 or 2 when the next row is not on the FMA-heavy unit. In the default mode a row the hold applies to pays the
larger of its gap and its stall + 2, plus its conflict cycles beyond 2. The bank model's second half-row takes the
next row's gap from the row's own issue, so at stall 1 and raw yield 0 the next row of a held IMAD.WIDE comes at 3
in both models and both modes.


**Drawing it** (the UI spec, `webui/sasspipe.js` with `sasspipe_model.js` and `sasspipe_draw.js`):

- the SASS pane's bank cell shows exactly `<n>+<m>` from `be` / `bo` (its header, `banks`, has a key
  that reads the form: 2+1 is two even-bank reads and one odd), and the collector box the two counts alone under its `even` and
  `odd` heads; nothing when both are -1. The even count takes the colour of `bce`, the odd one of
  `bco`: yellow, green subtle (a faint
  tint), green subtle guaranteed (the same, a little brighter), dark green, dark green guaranteed (a
  little brighter), green bank free (a teal green, apart from the reuse greens), yellow, very red, maximum red; `none`
  is uncoloured. Legend: the `bank_classes` rows in that order.
- the hover shows `btx` first, then the registers read per bank (`rd` with `cfs` 1 or 3; `cycle1`
  from `btip`), from `btip` each reuse hit with its setter row and whether it is guaranteed (else the row and reason
  that can lose it), the previous row the rule looked at (`bpv`, link it), and each `pf` entry:
  `collection` names the actual RF read cycles, operand positions and prior entry consumers.
  Its per-bank facts include visibility checks and the maximum-red certificate. A legacy `pf`
  entry names the previous-cycle check and its limitation. Then `bank_why[bwe / bwo].words`, `bank_classes[..].words` and `bank_notes`.
- the collector fill, per register the row reads (`rd` in `rat[i]..rat[i+1]` with `cfs` > 0): a bar
  from `cfc` to `cfn`, yellow on the cycles before `cfn` (collected early and waiting), red at `cfn`;
  a reuse hit (`cfs` 2) has no bar before `cfn`, only its `cfn` cell, marked as a hit; `cfs` 3 is a
  file read (draw it like 1) with a note that the reuse value came too.
- retire the old per-bank read counts from `bank.reads` (the bank model's own, which count the B300's
  IMAD.WIDE re-reads and variable-latency rows' reads) and the "hidden by stall N" words: the class
  says whether anything hides a conflict.

As built: the SASS pane's `bank` column (`webui/sassbank.js`) draws this reply, not
`/api/sass_banks`: it asks through the SM Latency Model (`SassPipe.demand`), so the column and the view
share ONE answer per listing, with the view's global-load and `stall hides` settings, whether the
view is on or not. The column is offered for an arch with a timing law (`/api/status`
`sass_pipe.laws`); a reply without bank data leaves its cells blank and its key says why
(`bank_absent`). A refusal is `?` on every row, but in a visitor's preview the preview's own refusal
(`preview_sign_in`, which the door gives the model's read of a build of the visitor's own) leaves
the cells blank too, and the key says that the banks are not part of the preview. Its hover and the
collector's are one function (`SassPipe.bankTip`); its key lists
`bank_classes` in order. A fixed row the bank model cannot settle (`btip.unknown`, `be` / `bo` -1)
reads `?` with its reason; a row with no bank column is blank and the collector draws no file reads
for it. With bank data the reply must carry the whole column, and a reuse hit (`cfs` 2) must have
`cfc` -1: anything else fails closed. The old column's with·without stall numbers and prefetch dots (the bank
model's own, `/api/sass_banks`, which still answers) are retired from the pane; its stale-reuse
hazards stay, in the hover (`bank.hazards`), which a cell with a hazard, a reuse hit that is not guaranteed, a row the
model cannot settle or an early read not proven for want of knowledge (`SassPipeModel.bankDoubt`) always shows (the other bank cells' hovers are row tips, shown while `ui.rowTips` is on); the footer's range readout sums the rows' `bcy`
instead.

**Unknown is `?`, never 0.** One rule says which rows' bank cycles are known:
`lineinfo_split/pipecells.py` `bank_cycles` (None: no bank data, a row the bank model cannot settle, or
no number). The serve owns it: every reply carries its answer per row as `bcy`, which the page reads
as it comes. The view's issue card shows
`bank ?` (dashed) with the reason, a bank bind on such a row reads `? cy`, and a later row's
lower bound names it; the footer's range sums (and the agent's `sass_range`) count those rows
apart, never as 0, and call the sum `≥`; kbox's `sass_pipe` text prints `?` on the same rows.
`btx` names rows by flow idx (`row 46`) where
the pane numbers them from 1 (`#47`).

**First rows first (`head`).** A request with `head: k` answers the bank
column of rows 0..k-1 alone: `head: true`, `n` the rows it answers (min(k, the listing's)), `of` the
listing's rows, the fields above for those rows, `opc` / `opcodes`, `regs`, `rd` / `rat` for their
reads, and `bank` as `{hazards, law}` with the hazards that name one of them. Every value is the one
the whole reply gives that row (only table indexes, `opc` and `rd` into their own tables, may
differ): the walk stops at row k; what a row reads from later rows comes from passes over the whole
listing (the closing unreachable run: `pipemodel.tail_start`; an indirect transfer anywhere; every
register the listing writes: `written_regs`); and the bank model runs to a cut it proves far enough
(`bankmodel.analyze(..., head=k)`'s `head_cut`): no reuse entry set by a head row is still live at the
cut (a later stale read would name it in a hazard) and, where the walk uses the bank model's own
timing (every SM arch), no marginal-cost walk of a head row ran off the cut. The first cut is k +
the model's walk bound + 1; a failed check doubles it, up to the end of the straight-line region
(a region's reads and walks never look past its end). Checked on 62 real listings (every request
setting, 2058 heads, 0 values differ).

The column asks, for a listing it has no whole answer for, the head first (the rows the pane shows,
at least 100, in hundreds), draws those rows the moment it lands, then asks the whole answer, which
replaces it; the rows past the head wait. No setting turns the head off (its setting,
`sass.bank.headFirst`, is on). A head's refusal is never a `?` (the whole answer decides). A long
function asks nothing ("Long listings" under `POST /api/sass_pipe`). A hidden
column asks nothing, whatever changes; showing it asks. The page keeps six whole answers and at most
60,000 rows across them (the newest always stays), and six heads apart from them.


## Known limits

- The pair tables cover the positions that were measured, and other positions keep the bounds. The high word of a
  64-bit address has no value probe.
- One warp by default. `warps` adds the shared issue ports, units, queues, byte port and register banks of the
  whole SM ("Several warps"), but not the latency shifts under load, and branches are not followed. A divergent
  group switch is costed only where the request gives it (`switch`), and a switch after an EXIT is not measured. A
  runtime guard is off, or a guarded BREAK taken, only where the request says so (`guard_off`, `guard_on`).
- An off row holds its unit as it would running. Measurements say that is not quite so for fp64 and MUFU, but no
  single hold fits both fp64 shapes, so the walk keeps the running one.
- A fixed op's barrier: IMAD / HFMA2 3 and IMAD.WIDE 5 are measured, while the ALU, FFMA and uniform cells can
  only bound theirs by 2, and the walk draws issue + 1.
- B200 and B300 have no latency measurement set like sm_120a's, so their readiness is not replayed against flips.
- The bank column: IMAD.WIDE's read-cycle split is inferred (the RAW flips give the consume cycles, not the read
  cycles), and `bank_stall_hides` false over-predicts the one-warp cells with stalls by design. Special read forms
  keep the earlier timing rule and get no operand-placement proof. A failed check is yellow unless a feasibility
  certificate establishes maximum red.
