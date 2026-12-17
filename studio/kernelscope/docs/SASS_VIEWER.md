# The SASS viewer

The SASS pane shows the split cubin's SASS with exact control-flow, control-bit, dataflow and
live-register layers on top of the line-part attribution. This page describes the data those layers read
(`src/lineinfo_split/sassflow.py`) and the pane's views and tools. The gutter columns have their own page,
[SASS_COLUMNS.md](SASS_COLUMNS.md), and editing has [SASS_EDIT.md](SASS_EDIT.md).

The CFG edge rules, the control-bit recipe and the `-plr` oracle strategy were adopted from the sass-isa
project (MIT, by Kuter Dinel), with attribution comments in the code, and re-implemented here. Two rules
hold throughout:

- **The SASS text is untouched.** `nvtools.disasm()` keeps its default output byte for byte, and the
  hex-encoding pass is opt-in (`encodings=True`).
- **No silent heuristics.** Every layer is either toolchain-emitted and bit-exact (control bits, `-plr`
  marks), computed by exact rules over exact inputs (CFG, reaching definitions over the oracle's
  read/write sets), or explicitly labelled as program-order or scope-limited (scoreboard edges, chains
  across calls). Anything that cannot be parsed fails closed, with structured evidence in the artifact.

## 1. The data layer (`sassflow.py`)

The flow is computed when the artifact is built, per function, for the split cubin (the SASS the pane
shows). An artifact without `flow` still works, and the pane then degrades to a plain listing.

### 1.1 Inputs: two nvdisasm passes

**Pass A**, `nvdisasm -g -hex <cubin>`, gives the `//## File` markers and each instruction's hex pair.
`nvtools.disasm(cubin, include_labels=..., encodings=True)` parses each row pair into
`Insn.ic = lo | (hi << 64)` (`None` for labels and rows missing the high word, which degrade and are
counted). The trailing `/* 0xLO */` comment is stripped before the usual normalization, so `Insn.sass` is
byte-identical to the non-hex mode.

**Pass B**, `nvdisasm -c -plr -lrm narrow <cubin>`, is the liveness oracle: a column table with the
marks `^` (write), `v` (read), `x` (both) and `:` (live through), in groups GPR, PRED, UGPR and UPRED, a
per-row live count per group, and one table per `.text.<fn>` section. `sassflow.parse_plr` reads it, and
rows join pass A by address. Any anomaly (an unknown mark, a header mismatch, an address in one pass but
not the other) fails closed for that function: `flow = null` and a structured note in `artifact.notes`.

`-plr` is shipped as an exact display passthrough. Nothing tries to replicate nvdisasm's range or display
heuristics, and our own computed liveness exists only as a cross-check.

### 1.2 Control bits

The control word sits at fixed offsets in the 128-bit word, the same from Volta to Blackwell:

```
stall [105,4]  yield_raw [109,1] (active-low: 1 = keep issuing)
wbar  [110,3]  rbar [113,3]      (7 = none)
wait  [116,6]  reuse [122,4]
```

The flow stores the decoded meaning: `y = 1` means the warp yields, which is `1 - yield_raw`. The bits are
decoded by position, so no schema is needed. There is no separate dispatch field on Volta and later, where
issue behaviour is stall, yield and reuse.

### 1.3 Basic blocks and the CFG

The rules mirror sass-isa's `sass_sched/cfg.py`:

- **Boundary roots**, which end a block: `BRA BRX BRXU JMP JMX JMXU CALL CALLU RET EXIT KILL WARPSYNC
  BSYNC BREAK`.
- **Leaders**: instruction 0, the instruction after every boundary root, every resolved in-function
  target of a boundary or BSSY instruction (the label `` `(.L_x_N) `` preferred, else a trailing hex
  address), and every BSSY convergence point.
- **Taken edges only for `BRA` and `JMP`**, plus a CALL's target with kind `call`. The trailing literals of
  RET and WARPSYNC are return offsets and lane masks and are never followed. An unresolvable BRA or JMP
  target gets no taken edge and is counted in `bra_unresolved`.
- **Predication**: an `@P0` or `@!P0` prefix, or a uniform-predicate first operand (`BRA.U !UP0, …`). A
  guarded direct branch keeps the not-taken fall-through (`brft`), and so does an unguarded branch with
  `.DIV`.
- **Indirect branches** (`BRX`, `BRXU`, `JMX`, `JMXU`) get no taken edge (counted in `term_indirect`) and
  fall through only when guarded.
- **`EXIT`, `RET` and `KILL`** have no successor, and their guarded forms fall through.
- **`WARPSYNC`** is a block boundary with a fall-through only (kind `sync`).
- **BSSY is not control flow.** It never splits a block or gets an edge. It pairs per B register with the
  later `BSYNC B<n>`, and BSYNC gets a fall-through and a paired edge (kind `bsync`) to the convergence
  point. BREAK falls through only, because it leaves the barrier's wait set and never transfers control.
- **Afterwards** the blocks are put in reverse postorder, every retreating edge is relabelled `back` (its
  target is a loop header), and unreachable blocks are kept. The edge kinds are
  `ft, brft, br, bsync, sync, call, back`.

All flow outputs index rows by the per-function instruction index, `split_insns[].idx`, with label
records excluded.

### 1.4 Dataflow

- **Per-instruction read and write sets are the `-plr` oracle's marks**, which are per 32-bit register
  and width-exact (`LDG.128`, `IMAD.WIDE`, 64-bit addressing and guard-predicate reads are all covered).
- **RAW def-use is reaching definitions over the CFG** with those sets. A predicated write is a may-def
  and does not kill, and an unpredicated write kills. `CALL` is opaque: it defines nothing, but every
  chain that crosses one is flagged in `raw_deps_xcall`. Uses with no reaching definition and no
  entry-liveness are reported in `validation.uses_without_def`, never dropped.
- **Scoreboard edges** (a producer sets write or read barrier k, and a later instruction waits on k) come
  from a program-order scan in which a wait retires every outstanding producer on that index, and the
  schema labels them as program-order.

### 1.5 The artifact schema

Per function, next to `split_insns` and `register_map`:

```jsonc
"flow": {
  "schema": "lineinfo-split/sassflow@1",
  "sources": {"ctrl": "...", "live": "...", "raw_deps": "...", "sb_deps": "..."},
  "blocks": [ {"id":0, "first":0, "last":17, "label":null|".L_x_1", "loop_header":false} ],
  "edges":  [ [from_block, to_block, "kind"] ],   // ft|brft|br|bsync|sync|call|back
  "calls":  [ [insn_idx, callee_block|null] ],   // every row read as a call; null = an absolute, register or outside target
  "cfg_notes": {"bra_unresolved":0, "term_indirect":0, "missing_ic":0},

  "ctrl": [ [stall,y,wb,rb,wait,reuse] | null ],  // per insn idx; null = the row has no encoding
  "regs": ["R0","R1", …, "UR4","P0","UP0"],       // the register universe; position = regbit
  "live": { "R4": [[0,17],[40,102]], … },         // the oracle's live intervals per register
  "live_counts": [n, …],                          // per insn, from the oracle's count column
  "rw":   [ [[regbit,mark], …], … ],              // per insn; mark 0=W(^) 1=R(v) 2=RW(x)
  "raw_deps": [ [use_idx, def_idx, regbit], … ],
  "raw_deps_xcall": [i, …],                       // indices into raw_deps that cross a CALL
  "sb_deps":  [ [prod_idx, cons_idx, bar], … ],
  "validation": { "plr_rows_joined": N, "uses_without_def": [...], … }
}
```

The client reconstructs liveness by this contract: a register is live before instruction i when an
interval covers i and its mark at i is none, R or RW, and live after i when an interval covers i and its
mark is none, RW or W. A register with an R or RW mark at i that is not live after i dies there (a last
use). A big function may drop its `live` intervals (keeping `live_counts` and `rw`) with a structured
note, never a silent truncation. A `ktime` capture that matches the listing stamps `flow.ktime_wait` onto
the flow.

## 2. The pane

Both views, list and blocks, render rows through the same renderer (`webui/sassflow.js` `rowHtml`), with
the same `data-part` and `data-i` attributes, so source links, binding and register highlights and file
switching work the same in both.

### 2.1 The view strip (`webui/sassviewstrip.js`)

One row under the pane header picks which listing the pane shows. It wraps rather than scrolls in a
narrow pane, sticks under the header's real height, and hides itself when it offers no choice. It has two
groups:

- **binary** (`#sassBinaryProv`, painted by `app.js` `paintSassViewStrip`): `original | active pN` once a
  patch is active. On an inline SASS build the same two options read `pre-patch | patched pN` (or
  `patching…` or `not patched` before a patch lands). The pre-patch option is the original view, one flag
  (`AppLive.setPrePatchSassView`), mirrored on `#sassPane[data-prepatch-view]` and announced as
  `kernelscope:prepatch-view`.
- **ktime** (`#ktSassView`, painted by `outputpane_ktime.js` `paintKtimeViewSwitch`):
  `baseline | shard 0 | shard 1 …` when a ktime capture kept shard cubins. A shard is a read-only peek, so
  the binary group dims while one is on screen.

The patch kind, the cubin sha and what is exact ride the hover title of the selected option. When the exact
analysis of the active cubin fails, the pane falls back to the original rows: the strip selects
`original`, disables `active pN`, and shows a red note (`active analysis unavailable: original rows
shown`) whose title carries the serve's words.

### 2.2 The build chip (`webui/sassarch.js`)

`#sassArch`, at the header's right end before `⋯`, says which arch the SASS on screen was compiled for and
when it was built: `sm_89 · 14:32` today, `10-12 14:32` this year, and a date before that (`fmt.js`
`fmtWhenShort`). The time is the newest build of the version whose rows are on screen. With no version (an
unverified phase-A view, a ktime shard peek, a copy without history) the chip shows the arch alone and the
hover says why. The hover holds the rest: the full time, the nvcc release, the ptxas level, the nvcc flags
and the version id.

The chip is tinted in the info colour while the next build targets another arch (`Boundary.nextBuild`),
and the hover then names the arch it was compiled for, the GPU and the arch the next build targets. Unbuilt
source edits show as an amber ⚠ in the separator's place and a dashed rim, with "source edited since this
build · Build to refresh" in the hover, which is the SASS pane's one stale signal.

The chip's version is also what the ⋯ drawer's Active cubin group downloads (`#sassDlCubin`, `#sassDlPtx`).
**download cubin** saves that version's bytes from `GET /api/version/<id>/cubin`, which proves them again
before it sends them, so it saves the SASS-edited cubin while an applied edit's rows show. **download PTX**
saves the PTX of the build under the rows. A file is named for the kernel, the arch and the cubin's first 8
hex digits, with `sassedit` before them for an edit's bytes (`saxpy-sm_90a-1a2b3c4d.cubin`). Rows that no
saved version holds (a ktime shard's, or the rows the inline SASS veil holds while a patch applies) offer
nothing, and both buttons say why.

### 2.3 The list view

- **The control gutter** (`ctrl`): `↑2 · ↓1 · w013`, the write barrier, read barrier and wait mask. Every
  row renders the same column skeleton, so the SASS text stays aligned. The stall and yield are their own
  column, S/Y, just left of the SASS text. Reuse stays in the operand text (`.reuse`). Rows with
  `ctrl == null` show a `○` badge ("no encodings for this row").
- **The measured wait gutter** (`sass.ktimeGutter`, on by default) shows the cycles the row's warps spent
  blocked before it issued, from `flow.ktime_wait` ([SASS_COLUMNS.md](SASS_COLUMNS.md), "The wait
  column"). A blank cell means no capture point sits on that row, which is not the same as a zero-cycle
  wait, and the tooltip says so. Waits attach only when the displayed function's complete instruction and
  control encodings match the capture, so recompiling hides mismatched waits at once. The layer is off in
  diff-vs-ref mode, because the reference side was never timed.
- **Register liveness** (`sass.liveDisplay`: neither, row totals, register view (the default) or both). The
  row-total gutter is a count per row from `live_counts`. The **register view** (`#livebar`) describes one
  instruction, the hovered row or the pinned selection, and sits in the SASS footer or under the header
  (`sass.regViewPos`, [CHROME.md](CHROME.md)). Its colours are the same in every list: green `+R4` written
  here, pink `±R3` read and written here, blue `R5` read here and still live after, and red `R6×` read here
  for the last time. Its `used | live | all` switch (`sass.regView`) shows the registers the instruction
  reads or writes, every register live after it, or every register the function ever holds, with live and
  ever counts per register class (`R 12/40 · UR 2/6 · P 1/2`).
- **A register token** cycles through three states on click (`sassflow.js` `tokenCycle`): the register's
  lifetime, then its ordinary register selection, then clear. A chip click in the register view pins the
  register like a SASS row. A chip hover paints its live interval and, with `sass.liveChipRoles` on, its
  roles over the whole function: the writers, the readers, and `✕` where it dies (`diesAt`, the same
  predicate the view's own `×` uses). Wide operands (`R4.64`, a `.128` load) carry their implicit words,
  so `STG.128 R8` reads R8 to R11 (`panes_sass.js` `registerRolesHtml`).
- **Block boundaries**: a thin rule and a `B<n>` chip at each block start, and a `↺` badge on loop headers.
  What is drawn merges consecutive blocks joined by a lone `ft` edge where the first has exactly one
  successor and the second exactly one predecessor, such as the block split after a guarded `@P0 EXIT`.
  A merged region is chipped `B0–B1`. Both views use the one rule (`SassFlow.displayGroups`), and
  `flow.blocks` itself is never rewritten.

### 2.4 The dependency hover

Hovering or selecting an instruction highlights only its direct register connections: blue for the input
occurrences and the writes that supply them, green for its output occurrences and the reads they supply.
Every instruction downstream through one or more def-use edges gets a thin right-edge marker. These marks
use `raw_deps`, so they follow branches and loops, and artifacts without flow use a linear approximation.

Selecting a register token follows the value at that occurrence. In `FFMA R8, R8, R9, R10`, the destination
R8 selects the new definition and its readers, and the source R8 selects the incoming definitions and the
other readers of those values. `sass.regDataflow` controls this layer.

Instruction numbers start at 1 and count only SASS instructions. `sass.instructionNumbers` is on by
default, and turning it off shows hex addresses. The source stack box (select a row, then the stack button
in the SASS footer) is described in [SASS_PROVENANCE.md](SASS_PROVENANCE.md).

### 2.5 The blocks view (`sassblocks.js`)

The blocks view is the default (`sass.view` = `blocks`), and `list` is one pick away in Settings › SASS
pane › Listing.

- **Layout**: a vertical stack of block cards in address order. A card header holds `B<n>`, its label, a
  `↺ loop` badge, the instruction count, predecessor chips (`⟵B2`) and successor chips (`→B5`, coloured by
  edge kind, a click scrolls to the target). The card body holds the same rows as the list view. Cards
  collapse, with the state kept per kernel and function, and the header's fold menu collapses or expands
  every card at once (`SassFlow.foldBlocks`). A slow hover on the header of a card of more than 8
  instructions shows its pipe mix ([SASS_COLUMNS.md](SASS_COLUMNS.md)).
- **Edges**: a fall-through to the next card is a small ↓ chip. Every other forward edge is drawn in a
  right rail from the source card's bottom to the target card's top, with greedy lane assignment and an
  arrowhead coloured by kind. Back edges (loops) are drawn in a left rail, pointing up. Past about eight
  lanes, overflow edges degrade to chips, counted, with the targets in the tooltip.
- Hovering an edge or chip highlights both endpoint cards, and every list-view layer works inside cards.

### 2.6 Diff against the reference (`sassdiff.js`)

A `diff vs ref` checkbox in the pane header keeps every current row, with all its hover, pin and edit
affordances, and shows how it differs from the kernel's pinned reference version (the header's 📌 ref,
`refcompare.js`, `/api/ref_set`).

Each current row gets a mark cell and a tint by the finest level at which it still equals its reference
partner:

| Mark | Kind | Meaning |
|---|---|---|
| (none) | same / relabel | identical text and encoding (relabel: only branch-label numbers moved, with the control word equal) |
| `·` grey | ctrl | only the encoding differs: the control word, or bits the text does not show |
| `≈` yellow | regs | only register numbers differ (`R4 → R7`), with the changed tokens underlined |
| `+` green | add | not in the reference |
| `−` red | del | a reference row that is gone, drawn inert in place |
| `↕` blue | moved | a deleted and added pair with the same register-collapsed text |

So a pure reallocation reads yellow, and a real change reads red and green. The header summary counts each
kind (`≈3 +2 −1 ↕1`, `2 rescheduled`, `1 re-encoded`, `2 labels`) or says `identical`, which means the
encodings are equal. A side with no control word for a row compares that row by text alone, and the summary
then says `control words unknown` instead of `identical`.

`SassDiff.model(refRows, curRows, ctrl)` is pure and works in two steps over a small normalizer ladder.
First it aligns both sides at their most permissive view (branch-label identity ignored, `.reuse`
stripped, registers collapsed to their class) with a linear-space Myers LCS, so an inserted block that
renumbers every later label cannot knock the rest of the function out of alignment. Then it classifies each
pair, finest first: `same`, `relabel`, `ctrl`, `regs`. A pair equal at no level, such as a real branch
retarget, renders as a removed reference row and an added current row. Adding a normalization is one
`NORMALIZERS` entry and one `LEVELS` row.

The diff is text only by default. A diff-mode `ctrl` switch (off by default) draws the control gutter on
both the current rows and the removed reference rows, and marks a text-equal row whose control word
differs with a dotted cell.

With no reference pinned, ticking the box opens a dialog (`#sdPinAsk`): **Pin source reference** (the
default when the source states one, through `RefCompare.pinStated`), **Pin current version**, or **Pick
another version**. For an inline SASS kernel whose `__sass__` blocks all have an `else` body, **vs plain
CUDA** diffs the rows against the build of its source with each block replaced by its `else`, built on
demand ([INLINE_SASS.md](INLINE_SASS.md)). An imported DSL kernel's rebuild banner offers **SASS diff vs
previous**, the same mode against the artifact the reload replaced (`SassDiff.useReference`). The mode is
held in memory, so a reload starts plain.

### 2.7 Follow-scroll: the comfort band

Every pane that follows a highlight uses one rule (`Panes.scrollIntoBand`, and `SrcView.revealBand` in the
Monaco editor). The middle 50% of the pane is the comfort band. A target already inside it does not scroll
the pane at all, so moving between neighbouring rows never twitches it. Otherwise the whole cluster of lit
rows is placed: a cluster that fits is centred, and a taller one puts its first row on the band's top edge.
The lit set is read from the paint itself (`.lp-hi`, `.ll-hi`).

### 2.8 No part layer

A row with no part is dimmed (`.lp-untracked`), because it is the exception. In phase A of a two-phase
recompile, in plain-lineinfo mode and in a kernel where nothing was splittable, every row is that
exception, so `app_sass.js` `renderSass` marks `#sass.lp-nopartlayer` and the rows keep full opacity.
Nothing else changes, because the gutters and blocks are about the machine code, not the split.

### 2.9 The padding at the end of every kernel (`sasstail.js`)

ptxas closes every function with two things nobody wrote and nothing runs:

```
        EXIT
.L_x_0:
        BRA `(.L_x_0)      // the trap a runaway warp falls into
        NOP                // the pad to the function's alignment
        NOP                // … 1 to 30 more of these
.L_x_1:
```

That is 6 to 40 rows at the bottom of every listing, so the UI hides them. Settings › SASS pane › "Show the
dead padding at the end of each kernel" (`sass.showTail`, off by default) puts them back.

**The rule.** `webui/sasstail.js` walks up from the last row: the closing label, a run of bare `NOP` rows,
then a `BRA` whose target is the label directly above it. Above all that must sit an unguarded control
transfer that never falls through (`EXIT`, `RET`, `BRA`, `JMP` and the like). Any other shape and the rule
hides nothing.

**The proof.** The shape alone is not enough, because a user's own `while (1);` compiles to the same
one-instruction self-loop. So when a `flow` comes with the rows, the rule also proves the region is dead:
no edge may enter it, and no basic block may straddle the cut. A user's loop has a real `br` edge coming
in, so it stays on screen and only ptxas's trap below it goes.

**Why it is safe.** It is display only: it returns a shorter view of the render input and never rewrites
an artifact, calls the serve, or reaches the SASS editor or the crossval panel. And it cuts a suffix only,
so every visible row keeps both its array position and its flow `idx`, and nothing is renumbered.

`app.js` (the row array and counts), `sassflow.js` (display groups), `latency.js` (the block selector) and
`sassdiff.js` (the reference side gets the same cut) consume it. `F.attribution`, the per-function coverage
chip, describes the compiled function and is left alone. The provenance document makes the same cut through
`src/lineinfo_split/sass_tail.py`, a Python twin of the rule ([SASS_PROVENANCE.md](SASS_PROVENANCE.md),
"The dead tail").

### 2.10 Block labels from inline SASS (`sasslabels.js`)

nvdisasm names every branch target `.L_x_<n>`. A label such as `loop:` written inside a `__sass__` block
([INLINE_SASS.md](INLINE_SASS.md)) never reaches the cubin, so the page reads the name from the author's
own text (`FILES[].orig_source` between the spans the serve stamped, and each row's `src_line`).

- A named label row reads `loop:` and then nvdisasm's name, muted (`.L_x_3:`), and the pane's search finds
  either (`sassflow.js` `labelText`). In the blocks view the card header reads `B3 loop .L_x_3`.
- The author's own branches tie a label to its block: a row whose source line reads `BRA loop` and whose
  SASS goes to `.L_x_3` puts `loop` at `.L_x_3`. Every such branch to the block must say the same name, and
  a label that no branch reaches names nothing. The label must also stand on the block's first body line
  that has SASS, alone.
- On any version but the apply of a build's `__sass__` blocks (a SASS text edit, a reschedule, the
  original listing before the apply), every label keeps nvdisasm's name, because those keep the line table
  by address and a moved row can leave others on a neighbour's line.
- Ambiguous cases keep nvdisasm's name alone: two labels on one instruction, a label on the body's last
  row, a block with a row that has no line, and a file whose base name two loaded files share.
- The SASS text itself, the copy formats, the diff and both SASS editors keep nvdisasm's names, which is
  why a named row shows both. The serve's tools name a block by its number (`block_id` in the `sass_pipe`
  TSV).

### 2.11 The ISA Atlas pane (`atlaspane.js`)

The SASS ISA Viewer's atlas explains one instruction: every modifier, operand and form nvdisasm prints for a
mnemonic, how often the corpus shows each, and which bits encode it. The ISA Atlas pane shows that page
inside CUDA Explorer, next to the code, and writes what you pick there back into the SASS editor's draft or
the source.

**Opening it.**

- With nothing opened, the pane shows the atlas's instruction page for the kernel's SM, every instruction
  as one tile. A tile opens that instruction, and the header's viewer link opens the same page in the
  viewer app in a new tab (`IsaLinks.viewerHref`). A hidden pane loads no viewer page.
- Click an opcode in the SASS pane to select it. An open, unpinned Atlas reads it at once, and a second
  click on the same opcode opens a closed Atlas. Clicking an inline SASS line in Source selects it in an
  open, unpinned Atlas.
- Ctrl/⌘-click or middle-click an opcode to open its exact encoding in the viewer's Encoding lab in a new
  tab.
- The listing is one Tab stop. Inside it ↑ and ↓ move between opcodes, Home and End go to the first and
  last row, and Enter or Space act like a click (`panes_sass.js` `opcodeKeys`).
- `Alt+I` opens the selected SASS row, or in the source editor the inline SASS row under the cursor. The
  palette (Ctrl+K) has "ISA Atlas: open the selected SASS row" and "ISA atlas: open the inline SASS line at
  the cursor", and the source editor's hover card and Ctrl+. quick fix offer "Open in ISA Atlas"
  ([SOURCE_IDE.md](SOURCE_IDE.md)).

A fresh workspace puts the Atlas beside Execution in the bottom dock ([LAYOUT_DEFAULTS.md](LAYOUT_DEFAULTS.md)).

**What it shows.** The header names the row (`row 12`, or its address) or the line (`line 44`), its text,
and a chip for how the atlas read it: `reordered`, `close`, `guess`, `op only` or `not on this SM`. An exact
reading shows no chip. `viewer ↗` opens the same page in a new tab, and `lab ↗` the exact encoding. The
frame is the viewer's own page, so everything there works as it does in the viewer. The bar shows `was` and
`now`, the line as written and the line the atlas composes from your picks.

**Follow and pin.** With `atlas.follow` on, Source inline-line selections and SASS opcode clicks update an
open Atlas. The header pin holds the instruction. Unapplied picks hold the instruction and show
`unsaved changes`, and a click that would open another instruction then turns that notice red. With
`atlas.follow` off the header shows a Follow button.

**The actions.** Reset to line, Apply to line and Apply to row live in the host pane's header and stay
visible while the Atlas scrolls.

- For a SASS row, `now` is linted (`POST /api/sass_lint`, 400 ms after the last pick). The lint is advice,
  and the editor's Apply stays the gate.
- **Apply to row** (`SassEditor.editRow`) opens edit mode on the function and writes the new instruction
  into the draft row with the same origin (`[0xb0]`), keeping its span, `;` and comment, as one undoable
  edit. It refuses, and leaves the draft alone, for another kernel, function or build, or for a row the
  draft no longer has.
- **Open line N** joins Apply to row on a row the inline SASS build emitted from a `__sass__` block. Apply
  to row edits only this build, because the next build from source brings the block's line back, so Open
  line N opens that source line and carries your picks over.
- **Apply to line** (an inline SASS line, `SrcView.replaceSassLine`) swaps the instruction in place,
  keeping indentation, span, `;` and comment, as one edit and one undo. A line that changed since the pane
  opened it is never overwritten.
- **Copy** puts the new line on the clipboard. The atlas's own "Copy as inline SASS" writes whole `__sass__`
  blocks.
- A disabled action says why in its tip.

**The atlas's verdict on its line.** The viewer says whether the line it composed assembles (`ready` and
`check`, sass-isa's [ISA_ATLAS.md](../../../sass-isa/docs/ISA_ATLAS.md), "The composed line"). Apply is on
when the line changed and `ready` is not false, and Copy is always on. The bar shows "checking…" while the
verdict is pending, the placeholders of an unfinished line, "refused by the assembler", "does not assemble",
"not checked", and the operands the line drops. A verdict that has not landed after 8 s holds nothing back:
Apply comes on, and the lint and the build decide.

**Where the viewer is.** The order is described in [SASS_EDIT.md](SASS_EDIT.md), "Links to the SASS ISA
Viewer". On a loopback page the pane also looks for a viewer at `http://127.0.0.1:8765/`
(`PanesSass.lookForIsaViewer`). With none, the pane says so and links to the setting.

**Who may frame the atlas.** The viewer's atlas page names the pages that may frame it (`frame-ancestors`):
its own origin, a loopback page, the viewer's tailnet name, and names that `KSCOPE_ALLOWED_HOSTS` lists in
the environment the viewer is started with, for example
`KSCOPE_ALLOWED_HOSTS=box.lan python3 viewer/serve.py` from `sass-isa/` ([SERVER.md](../../../sass-isa/viewer/docs/SERVER.md)). Without that, the browser refuses the frame and the pane falls
back as below. This page's own policy (`serve/csp.py`) frames only this serve and the viewer it advertises,
so a viewer at another origin is reported as "blocked by this page's security policy".

**The protocol.** The frame is `atlas.html?embed=1&host=<origin>&theme=…` and speaks
`sass-isa/atlas-embed@1` ([ISA_ATLAS.md](../../../sass-isa/docs/ISA_ATLAS.md)). CUDA Explorer posts `open`,
`reset`, `theme`, `ui` (the UI scale) and `prefs` (`atlas.allPaths`), and the atlas answers `ready`,
`resolved`, `state`, `error`, `ui-key` and `prefs`. Both sides post to an explicit origin, never `*`. A
message counts only when it comes from the frame's own window and the viewer's origin, and its fields are
rendered as text only. Each `open` carries an `id` that the atlas echoes, so a reply counts only when it
names the current open. A frame that has not said `ready` within 5 s is reported as still loading, with
Try again, and the pane checks whether the viewer answers at all, is busy, or is an older viewer without
the embedded atlas.

**One reading per line.** `AtlasPane.resolve` is the page's one cached `GET /api/atlas_resolve`, keyed by
viewer, SM, context, `ic` and text. Only `sass-isa/atlas-resolve@1` is read, and an answer in another
format is a refusal in words. SASS rows send their instruction word, so their bytes pick the form.

Settings (SASS pane › ISA Atlas): `atlas.follow`, `atlas.regs` (how the atlas's copy bar writes
registers) and `atlas.allPaths` (Show All Paths, off by default). The source editor's `src.atlasHints`
switches the hints.

**Editing from the source.** On an inline SASS source line, register fields accept virtual registers,
numbered or named (`V0`, `V_ax`, `VP_keep`), and the block's bindings and last-use marks. Untouched operands
keep their spelling, and compiled SASS rows keep physical fields. Atlas picks remain drafts until Apply to
line writes them to Source, and nothing else (opening, following, typing in Source, a refresh) writes
Source.
