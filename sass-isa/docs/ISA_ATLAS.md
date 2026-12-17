# The ISA atlas

The atlas is how the viewer's Instruction Atlas page reads one SASS mnemonic: every
modifier it takes and how they combine, the PTX that becomes it, its operand
forms, the registers it reads and writes, and its 128 bits. It replaces the
per-variant tables as the default reading; those remain one click away as the
Encoding lab.

Three doors share one engine:

| door | what | where |
|---|---|---|
| engine + CLI | `tools/isa_atlas.py` builds one document per mnemonic (`sass-isa/atlas-op@1`) and a fleet index (`sass-isa/atlas-index@1`) | `isa_atlas.py --arch sm_103a --op IMAD [--json]`, `--index` |
| HTTP | `GET /api/atlas?op=IMAD[&arch=]`, `GET /api/atlas_index[?arch=]`, `GET /api/atlas_bridge[?arch=]` (each head's PTX links, opcodes only) | `viewer/server/atlas.py` |
| browser | `mountAtlas(host, opts)` draws a document | `viewer/atlas.js`, `atlas.css`; standalone page `atlas.html` |
| resolver | `resolve()` reads one SASS line, as written, to its closest target (`sass-isa/atlas-resolve@1`); see [Reading a line](#reading-a-line) | `isa_atlas.py --arch sm_103a --resolve 'IMAD.U32.WIDE R2, R3, 0x10, R4' [--context inline] [--ic <hex>]`, `GET /api/atlas_resolve?text=…[&arch=&context=&ic=]` |
| batch | `resolve_lines()`: many lines, one compact verdict each (`sass-isa/atlas-lines@1`: `verdict`, `head`, `use`, `differs`), one arch kept loaded; KernelScope's `inline_sass` dry run reads it | `isa_atlas.resolve_lines(arch, lines, context="inline")` |
| embed | the compact page another app frames, over `postMessage` (`sass-isa/atlas-embed@1`); see [The embed](#the-embed) | `atlas.html?embed=1&host=<origin>[&theme=light]`, `viewer/atlas_embed.js` |
| copy | a target as a KernelScope `__sass__` line or block; see [Copy as inline SASS](#copy-as-inline-sass) | `viewer/inline_copy.js` (`InlineCopy`, UMD, pure) |
| timing | every value of the timing law, its status and history: the Timing law page the header's timing chip links to; see [TIMING_LAW_PAGE.md](TIMING_LAW_PAGE.md) | `GET /api/timing_law`, `viewer/timing_law.js` |
| encoding | the reader's own operands, guard and bits, and the card's 128-bit word; see [Full encoding control](#full-encoding-control) | `viewer/atlas.js` (`startEdit`, `wordNow`, `flipBit`) |

## What a document claims, and on what authority

- **Axes are presentation.** The printed modifier chain is aligned into
  columns so that one column holds mutually exclusive alternatives at one
  print position (IMAD: Alias · Result part · Integer type · Carry). A column
  never decides a fact.
- **A seen combination is a fact.** It is a head nvdisasm printed for real
  corpus rows (`corpus_attest.head_combos`, with row counts per form). Reading
  a seen combination's values left to right gives back exactly what nvdisasm
  printed; `test_isa_atlas.py` holds every mnemonic to that.
- **A declared combination is a hypothesis.** It is a product of one
  variant's modifier carriers (`modcombo.carriers`). The page draws it faintly
  and labels it; `POST /api/modcombo_synth {vk, mods, oracle: true}` settles
  one ("ask nvdisasm"). A variant whose product exceeds `DECLARED_CAP` is
  counted but not listed (`declared.complete: false`). Which carrier printed
  which token is not in the text (F2FP's To and From, IMMA's A and B types
  share one vocabulary), so each form's carriers are put in print order from
  its own seen heads (a token only one carrier holds says where that carrier
  printed), else its `modifier_order`, else the same fields (by bits) in the
  mnemonic's other forms, else the order the mnemonic prints the tokens only
  one of the two carriers holds. Two carriers printed on both sides of each
  other stay unordered, and so do carriers whose evidence runs in a cycle
  (no order is inferred through one). Carriers nothing orders take a
  canonical order (the lower bit first) that only breaks ties after column
  fit, so mirror picks (IMMA A=S8,B=U8 and A=U8,B=S8) keep two layouts and
  an A × B grid stays symmetric. A pick is placed as the seen head it
  spells, when its order is known and it spells one; else as the best
  increasing run of columns for its printed sequence (a column that only
  holds the token's class scores lower); else, when exactly one seen head
  holds its tokens in an order the known constraints allow, as that head;
  else by an exact search (`_settle`): each carrier value in printed order,
  then the fewest known orders broken, the fewest tokens outside the
  columns that hold them, the most corpus rows. Reading a listed pick's
  columns left to right spells it in print order wherever the columns allow
  it. A pick that fits nowhere is counted (`declared_unplaced`), not listed:
  it prints two values of one axis (HMNMX2's `.NAN` and `.XORSIGN`). A form
  lists the value pairs such picks put together that none of its placed
  combinations does (`declared_loose`, `[axis, value, axis, value]`, each
  printed token on a column that holds it, nothing on a column that holds
  none of its tokens). A seen head is listed once, as seen; `decl_forms`
  names the forms whose listed product declares its values, since a form may
  declare a head the corpus printed only with another form. So any group of
  forms reads back its whole declared set.
- **Operand roles and widths** come from `sass_rw.classify`, the dependency
  model the scheduler and regflow use, with its evidence tier per form. A
  register entry `{kind, w, r}` COUNTS registers: `w` written, `r` read.
  sass_rw reads syntax, so each operand is classified as the form's sample
  spells it (`[R4]` for a surface address, `R2.F32x2.HI_LO` for a pair
  source, `[R2.U32+UR4]`), at registers of its own so a width run belongs to
  one operand; operands the sample omits (a `PT` carry-out) are matched in
  order and spelled from their kind. A form with no sample that fits is
  flagged `rw.spelled: false` and the page calls its reading a guess; a
  sample with one printed operand per operand still has to fit each kind
  (ALD's `???3` does not); a predicate of the other bank fits, below its
  own, because the print is the oracle (`BRA.U` prints `UP0` where the
  schema says `P`). An operand modifier can change the width
  (FFMA2's B reads a pair as `.F32x2.HI_LO`, one register as `.F32`; LDG's
  address `.64` or `.U32`): each choice is spelled into the sample and read
  again, and the choices that read differently are listed per operand
  (`by_mod`). Each operand modifier also lists every clean choice with the
  bits it writes (`choices[].writes`: windows and a value spread low bits
  first, as `modcombo._write`), the choice the sample prints (`sampled`),
  and `punct` for the four the decoder prints as punctuation (`-`, `|x|`,
  `~`, `!`). Operands that share a schema index (LEA's carry-out `P` and
  its `R` source are both operand 1) each get their own copy, and a
  modifier goes to the operand that can print it: `!` on a predicate,
  anything else on a non-predicate, unconditional operands first. Some
  operand choices write bits an instruction carrier also writes (I2F's byte
  or half select shares bits 84-85 with the source type: `.H1` needs a
  16-bit source; F2FP's `.H1` sets bit 74, `E3M2`): `joint` lists, per
  instruction carrier, its choices' printed tokens and for each operand
  choice the instruction choices that agree with it on every bit both write
  (a carrier past `JOINT_CAP` choices is `too_many`). `pairs` lists, per
  other operand carrier, the printing choices that write a shared bit
  differently and so cannot coexist (IADD's `-x` and `~x` both set bit 72
  and differ at bit 74). Both compare every bit a choice writes, not only
  its carrier's field. A predicate is one bit, never a run. `PR`/`UPR` (P2R, R2P, UP2UR, UR2UP) is
  the predicate file, counted as the predicates the mask selects through
  `analyze_deps.bank_move_rw`, the bank model regflow and the scheduler use;
  the page shows it with a mask that selects all seven (`rw.bank`).
- **PTX links come in two tiers, never merged.** `oracle`: ptxas lowerings of
  small PTX tests, each head attributed to the statement exact lineinfo names
  for it (usually the test's target, sometimes a setup line; an unattributed
  head or a directive is no lowering). `corpus`: lineinfo co-attribution in the
  corpus, with `share` = P(ptx | head), `reverse` = P(head | ptx) and
  `strength` = their geometric mean. Co-attribution is noisy: a source line
  holds many instructions. A head lists every link its evidence holds: each
  oracle lowering (the oracle keeps up to 16 verified forms per head), and
  the corpus links the correlation artifact records for it (its 20 most
  frequent PTX, `build_ptx_correlation_from_cubins.py`), `CORPUS_LINK_CAP`
  at most, with `corpus_n` counting them all.
- **The control word** (bits 105-127) is split where the scheduler of
  record packs it (`sass_sched/api.py`, shifts from bit 64): stall 105-108,
  yield 109 (raw 0 prints `Y`; raw 1 cannot be encoded with stall 0 or
  12-15), write scoreboard 110-112, read scoreboard 113-115, wait mask
  116-121, operand reuse 122-125 (the decoder prints `.reuse` only with raw
  yield 1). Each form carries `sched`, what `sass_sched.barrier_rules.barrier_policy`
  gives its most common head before any plan: a write scoreboard (`write`,
  a completion `token`), and a read scoreboard `always`, only for a later
  overwrite (`war`), or none; `sched_by_combo` gives the facts of each of its
  seen heads that differ (MEMBAR has a read scoreboard with `.CTA` only). The older schema format's `control_code`
  table labels bits 110 and 113 the other way round; the atlas does not
  read it. On the page, the Encoding card's control-word legend
  (`controlLegend`) is collapsed by default to one line of sub-field names,
  each carrying its bits and facts as a tooltip and lighting its bits on
  hover. Opened, it lists a row per sub-field with what it means. Whether
  it is open is remembered per viewer (`atlas.ctl.open`), on the page and
  in the embed alike.
- **The glossary** (`tools/isa_atlas_glossary.json`) is documentation: token
  meanings, token classes, operand-kind labels, opcode formulas and axis names
  (`opcodes[m].axis_labels`, e.g. F2FP `format#1` = To). It shapes labels and
  column grouping only. The engine infers no ISA fact from it, and the page
  infers none from the schema tables.

## How the columns are found

1. Sequences: every seen head (weighted by rows) and every declared carrier
   value. Precedence evidence: token pairs as printed, the decoder's own
   `modifier_order` (weak), declared compound values (weak).
2. Classes: glossary class, unioned across single-token alternatives of one
   carrier, except when those alternatives print together or at different
   positions (IMAD's X and XOR share bits 74/76, but U32 prints between them).
3. Alignment (`align_into`): a small dynamic program per sequence, heaviest
   first: same token scores 10, same class 5, a new column costs 3, and ties go
   to the gap that breaks the least precedence evidence. A declared compound
   value is laid out in the order the corpus prints where it only ever
   prints one (the older sm_103a tree declares IMAD `X.WIDE`; nvdisasm prints
   `WIDE.U32.X`); a pair printed both ways keeps its spelling (IDP's
   `4A.S8.U8` and `4A.U8.S8`).
4. `merge_columns` folds exclusive, order-compatible columns of one class.
5. Labels: `axis_labels` from the glossary, else the class label, numbered
   when a class repeats (IMMA `A type`/`B type` are named; others read
   `Format 1`, `Format 2`).

## The page

Top to bottom, each panel linked to the others by hover. A highlight (the
page dimmed around what is under the pointer) and its tooltip outlive the
pointer by a short grace (`HOVER_GRACE_MS`, 140 ms): moving quickly from one
mark to the next replaces the highlight directly and never flashes the page
undimmed between them. Every card can go full screen (⤢ in its header): the
card moves over the whole viewport and redraws at that size; Esc, ✕ or a
click on the dimmed margin puts it back. Full screen is transient: it is never in the hash, and any whole-page
render (another op, Back) ends it.

- **Header**: mnemonic, name (the glossary's summary is its hover) and
  formula; the timing: the pipe and its rate, and the latency chip,
  "Latency: 4 cy" (then `· 5 cy across domains`, `· predicate 5 cy`, an
  MMA's first rows, a scoreboard's release). A global load (LDG, LD) reads
  its result by the level that serves it, `timing.levels` from the law's
  `resolve.load_level`: "Latency: L1 36 cy · L2 348 cy · DRAM 929 cy" on
  sm_120a (one number would hide a 25x spread); a form that never hits L1
  (.STRONG.GPU) starts at L2. Any other result that comes through the
  memory hierarchy (local, constant, generic, texture and surface memory,
  atomics: the engine's `_MEM_LEVELED`) reads at the one level its own law
  record names (`release.level`, engine 18: LDL "L1 34 cy", ATOMG "L2 425
  cy"), and a record that names none (LDC's) shows no latency; an on-chip
  result reads plain (LDS "28 cy"), with no "(scoreboard)". Every number has its unit, and
  a hover names the GPU, date, method and record it was measured on; the
  law's free-text notes and rules never reach a hover, since they can cite
  a bound or a drawn number. The pipe label's status sits beside the label
  ("tensor pipe (inherited from another arch) · 8 cy/op/SMSP"), so a
  measured rate stands alone. Only a number silicon
  measured on this arch shows (status `CONFIRMED` or `measured`), or, for
  an instruction unchanged against a donor arch (timing/identical.json:
  sm_100a takes sm_103a's values), one the donor measured (`donor_status`,
  engine 20), dimmed and said: "identical to sm_103a, instruction
  unchanged". An
  inferred, inherited, assumed or NVIDIA figure shows nothing, in a chip or
  a hover, and with no latency measured there is no latency chip at all, no
  "not measured" and no "?" (`timingParts`,
  `js_atlas_timing.mjs`). Two numbers never show for that reason
  alone: an operand rule's other rate (DFMA's or a 64-bit convert's bubble
  with an immediate source), which the law resolves for a spelled line past
  the form's own evidence (sm_103a F2F.F64's 19 cy reads "measured" but is
  drawn from I2F.F64.RP), and, with no law, the catalog's peak unless the
  resolver's own gate passes it (`peak_evidence` measured or confirmed, not
  the seed hypothesis). The pipe's name is a label, not a number: it
  shows with its status, dimmed and saying so when it is copied from another
  arch. "all values" (on the latency chip, else the pipe's) opens the
  viewer's Timing law page on the arch, filtered to the opcode: every value
  of the law with its status, evidence and history
  ([TIMING_LAW_PAGE.md](TIMING_LAW_PAGE.md)). Every instruction, the way
  out to the instruction map (`m`), leads the title at the top left, as it
  leads the embed's section bar; its icon stands alone (its name and hover
  keep the words) only where its words would push the title to another
  line (`fitTitle`). The SM strip (present, rows, and whether the current
  combination was printed on that SM) sits beside the title. Jump to… and
  the Encoding lab end the timing's line, right-aligned ("on the same horizontal line as alu/latency"); where that line wraps the
  two stay on the pipe's line and the latency takes the next (`fitStats`), so
  they never cost the header a row of their own. The Encoding lab is filled
  with blue, `--a-lab`, white on it, in either theme (so it stands out; an earlier red was too loud). What the
  cards below count (forms, seen and declared combinations) is theirs, not
  the header's, and every card shows: the depth switch (Glance · Explore ·
  Everything) is gone (2026-09-30).
- **The reset** ("a way to reset to the selected row's
  encoding easily"; it was "clear choices", a chip among the sentence's):
  one button, "↺ Reset to row" in a host's frame opened on a SASS row
  ("Reset to line" for a source line, or a line typed into Jump to…;
  "↺ Reset" with no line). While the read banner's row shows, it sits
  there right after the tier, the two wrapping as one (a verdict that
  joins the row follows them), disabled while the page is the line as
  read. Otherwise (no banner, or an embed's banner stepping aside for a
  choice that leaves the line as written, so nothing on the page moves)
  it sits in the page's top line, the embed's section bar (its right end)
  or the viewer's title row, while there is something to reset (a flipped
  bit, and the pins of a route opened by a link, count). A reset from the
  keyboard leaves the focus on the sentence's first control. On the line's own reading it drops every
  choice of the reader's (`clearAll`: modifier pins, form, operand kinds
  and modifiers, the PTX focus, typed operands, the guard, flipped bits);
  off it (another mnemonic, a line read while the reader was elsewhere)
  it opens the line again (`resetRead`), as the banner's head does. Esc
  still drops the choices. "Nothing matches these choices" keeps a
  "↺ Reset" of its own.
- **The sentence**: the current combination as a SASS line. One row above
  it says whether nvdisasm printed it (`seen · N rows`; the hover says why
  this combination shows, most common or selected, and its share of the
  op's rows) or not (`hypothesis`, with "ask nvdisasm"), the form, the
  exact PTX lowerings (up to three, else the strongest shared-line link),
  and at its end the toggle of
  [Copy as inline SASS](#copy-as-inline-sass). Each modifier is
  labelled with its axis, and its hover says what it means; an empty axis
  shows as a dashed slot. Clicking a
  token lists the axis's values (rows, meaning, hypothesis mark; a value
  your other pins do not print with is dimmed and picking it lets them go,
  or, with the Modifiers card's Show All Paths on, cannot be picked and
  names the pin to remove); clicking an
  operand or the guard edits it in place (see
  [Full encoding control](#full-encoding-control)), and clicking an
  operand's name under it lists the kinds its slot takes. Below the line, each operand's own
  modifiers are chips: a toggle for a flag (`−x`, `|x|`, `~x`, `!p`,
  `.reuse`), a menu for a group (FFMA2's `.F32x2.HI_LO` / `.LO_HI` /
  `.F32`). The default is what the operand's text prints (the sample's
  sign, `|abs|` and `!` are the instance's and start off). A choice respells
  the operand, changes its registers where the classifier reads it
  differently (`by_mod`), sets its bits in the encoding strip, and rides the
  hash. A value the current head rules out (`joint`) is disabled and names
  the tokens it goes with; when the text's own value is ruled out, the
  default is the first value that fits. A choice the reader made that a new
  head rules out waits: the default prints, the chip says so, and the choice
  returns when the head allows it again. Picking the value a chip already
  shows records no choice (it stays out of the hash), so when a later choice's
  bits move that chip it says "set by the bits your other choices write", not
  that a choice waits; a link can carry such a value, and then it waits.
  Picking a value clears the other
  operand modifiers' printing values it cannot coexist with (`pairs`), so
  `-x` and `~x` act as a pair. nvdisasm's answer shows below them once
  one is asked.
- **Modifiers**: Flow (an alluvial diagram, a ribbon per combination), Grid
  (any two axes against each other; F2FP's To × From is its conversion
  table), List. The flow by default, the list where the flow would be one
  column (an op with one modifier axis: a bar of values with no numbers,
  where the list gives each head its rows; `flowViewNow`); the reader's
  pick wins for the page. A node stacks its ribbons as they sat in the
  column before (`flowStack`: a sweep; the first column by the columns
  after it in turn), so two ribbons trade places only where their nodes do:
  whatever the node order, every pair crosses as few times as that order
  lets it (it used to sort by the neighbour columns' ranks, then by rows,
  and a neighbour column of one node, F32 or NTZ, handed the stacking to
  rows: straight data crossed). Each column's node order has as few ribbon
  crossings as a cheap search finds (`flowOrder`): two starts, heaviest
  first with "none" last on a tie only and with "none" held last (the order
  drawn before, so no flow crosses more than it did), barycentric sweeps on
  merged node pairs and on the drawn stack, then swaps of neighbouring nodes
  while one removes a crossing (within a work budget), keeping the best
  order seen. Crossings are counted as drawn, weighted by what the sizing
  draws (`stackCrossings` over ribbons merged by their values, `flowLanes`;
  for a flow of more than 40,000 ribbon-columns, between merged node pairs,
  `flowCrossings`). The order is computed over every combination whatever
  the pins, so a pin morphs the flow without moving its nodes. Measured
  against the drawing on sm_120a and sm_103a (215 ops each, three sizings),
  no flow crosses more than before, every flow that some order draws
  straight draws straight, and the weighted crossings fall by 30 to 53%
  per sizing (the flow "crosses streams" when the data
  is straight). Pins that leave one combination (a read line
  pins every axis) would draw one block: the combinations one pin away are
  drawn too, faint (`onePinAway`), so each axis shows the values it can
  switch to, and a click on one pins it. An axis no drawn ribbon prints on
  (all "none") and nobody pinned (with Show All Paths: pinned to a value) is no column; the legend counts them
  ("+9 axes nothing here prints": TEX). The flow takes the whole width of
  its card. The last column's head stands over
  its own bar, right-aligned to it, so right of the last column the flow
  keeps room only for that column's value labels. Where the gap between the
  last two columns cannot hold both their heads at their widest (every value
  counted, the colour-by dot and the mark), and for a lone column, the last
  head stands right of its bar as before, and the room there is the wider of
  its labels and its head. Either way the room is never more than the fixed
  124 px (86 px in a flow under 560 px) it kept before, and a flow narrower
  than 260 px, where the drawing scales down while the heads keep their size, keeps that fixed room as it did.
  How to use the flow is the card
  title's hover, not a row. A second switch says what is drawn and how thick, remembered
  per browser (`atlas.sizing`; `h` steps through it). The switches (view,
  sizing, scale) sit on the card's title line, right of the counts ("4 axes ·
  24 of 24 combos · 11 seen") and a little apart from ⤢, when the title, the
  whole counts and the switches fit on it; else on a line of their own under
  it, right-aligned under ⤢, wrapping further where they must
  (`fitFlowHead` measures; in KernelScope's pane, 420 px or wider, view and
  sizing share that one line, and by frequency the scale takes one more). It is
  decided per page, sizing, operand kinds, PTX pin and width, sized for the
  widest text each count prints up to its bound (`countsText(true)`,
  `widestN`: fmtN(9999) is "10.0k", fmtN(20000) "20k", fmtN(999999) "1000k";
  a stand-in with every digit and the point as "0"), so a modifier pin
  never moves the line and the flow under the pointer:
  - **all encodings** (the default): every combination the forms in view can
    encode, seen or declared, one unit each, so a value's bar is as tall as
    the combinations through it. Declared ribbons are faint. A seen head that
    a form in view declares but only forms out of view printed (`decl_forms`)
    is, for the forms in view, a hypothesis: drawn faint, counted as declared,
    and the sentence offers "ask nvdisasm". A form that declares more than
    `DECLARED_CAP` combinations is counted, not listed, so its declared ones
    are missing: the count reads `N+` and the legend says some forms declare
    too many to draw. A set past `DECLARED_DOC_CAP` is not listed at all, and
    the mode is off.
  - **corpus only**: the seen combinations, one unit each.
  - **by frequency**: the seen combinations, each as thick as its corpus rows
    in view, on a log or linear scale (`atlas.scale`; the log · linear switch
    shows only here; linear lets rare paths vanish).

  The Grid counts combinations in the two unit modes and corpus rows by
  frequency; by frequency the List draws a bar per row; the axis zoom's bars
  are each value's bar in the flow with its own axis free (the other pins,
  the forms and the PTX filter hold). Changing the mode morphs the flow (every
  combination keeps a ribbon, flat when the mode does not draw it). The
  header says **orthogonal** (fully orthogonal encodings, as its hover says) when every pick of one value per
  axis is an encoding, seen or declared, of the forms in view (at least two
  axes with two values or more). Pins on modifiers and the PTX filter do not
  change it; operand kinds narrow the forms. It is said only when that set is
  known whole: every form in view listed its declared product (none past
  `DECLARED_CAP`), the document lists them (`declared.listed`), and each
  declared pick of those forms fits the columns (an unplaced pick prints two
  values of one axis, so the claim would not cover it). Each axis that is
  orthogonal says so after its count in the flow, "2
  values (⊥)", its hover and aria label "orthogonal: every value of Carry
  goes with every combination of the other axes" (`axisOrtho`: the set is
  the product of the axis's values and the other axes' combinations), on the
  same terms (the same set, known whole). Every axis keeps its mark also
  when all of them are and the header's word says so ("the orthogonal symbol should still be at the end of every
  modifier's name in the diagram like for part-orthogonal instructions");
  none has one when none is. A column's name is never cut: it wraps
  onto a second line, and a word wider than its column (or a third line)
  closes its letter spacing, then steps its font down to 8 px; where a
  squeezed column's name still does not fit (a dozen axes in a narrow pane),
  every squeezed name stands on its side, as the grid's column names do, and
  only past that does a word break (`fitFlowHeads`); the row of names grows to the
  tallest, and ⤢ sits at the count's end. Counts the title line cannot hold
  (the embed's pane) take a second line. Hovering a value's
  bar greys the labels, and only the labels, of the values on other axes that
  no encoding of the forms in view prints with it and the other pins, seen or
  declared: a click would hide them. A pair only unplaced picks hold
  (`declared_loose`) counts as printed together. When the set is not known
  whole, nothing greys. The labels of the values on the lit paths, the
  hovered value's (or a hovered ribbon's, or whatever else lights paths),
  read in white, the light theme's strongest text colour (`litValues`),
  except a value Show All Paths greys as one the pins rule out; a hovered
  ribbon greys nothing. Blank space between the paths, and a path the pins
  rule out, keep the last value or path lit with its tip, so the diagram
  does not flicker; leaving the diagram clears it. Clicking a value keeps only its
  paths (a pin); the flow morphs, and an axis the pins freeze narrows. The
  pins show as chips on a line above the flow, each with its ×, the operand
  kinds and the PTX pin too; **Remove All** removes every modifier pin at
  once, down to none: over a read line too, whose route pins every axis
  (going back to the line is what ↺ Reset does). The operand kinds
  and the PTX pin are no modifiers and keep their own × (dropping a
  KernelScope row's operand kind would move its form and turn its operand
  into a placeholder), and operand modifiers keep their chips in the
  sentence (`removeAll`). **Show All
  Paths**, the line's first control, keeps every combination in view drawn
  whatever is pinned, as the flow draws with nothing pinned (the same node
  order and columns, so the drawing and its crossings are the unpinned
  one's, as measured on the 215 sm_120a flows in all three sizings with a
  read line's pins): the
  pinned paths at full strength, the rest dimmed ("dimmed = not with your
  pins"), and the grid, the list and the axis zoom likewise (a grid cell
  is a pair of values, like a ribbon a path: it can be picked only when one
  of its combinations keeps every pin, and its hover names the pins it
  misses, `cellWhy`). A value the
  pins rule out (no path in view holds it and every pin of another axis:
  `openValues`; a hypothesis the sizing hides is judged among the declared
  ones, since picking it draws all encodings) stays drawn, greyed, and
  cannot be picked from any control, the flow, grid, list and zoom or the
  sentence's menus (a token's, the embed's `+`), and `pin()` itself refuses
  it (`pinRuled`): its hover names the pins that rule it out (`pinBlockers`:
  each pin it never prints with, else the ones whose removal alone would
  open it) and a click does nothing until they go. A pin on the value's own axis is no obstacle (picking the
  value replaces it). Operand kinds and the PTX pin still narrow what is in
  view: they choose forms and heads, not paths. Its hover lights every path
  through the value and greys only the values no encoding prints with it.
  Off by default on the viewer's page, remembered per browser
  (`atlas.allPaths`); off in the embed too until its host says otherwise
  (`prefs`, below; KernelScope's `atlas.allPaths`, off by default: ). The line shows whenever
  there are paths to draw, so the toggle is there before the first pin and
  a first pin does not push the flow down. Axis
  zoom lists one axis's values with meanings, forms, PTX and SMs. An op the
  corpus never printed and whose declared set is too large to list opens in
  compose mode: pick values per axis, then ask nvdisasm. Full screen gives the
  flow the card's whole height and lists every combination.
- **PTX bridge**: PTX on the left, the heads in view on the right; exact
  lowerings or source-line co-occurrence. The two columns work alike.
  Hovering a node (or giving it keyboard focus) lights it, its links and
  the nodes at their other ends, and dims the rest: a PTX lights the heads
  it becomes, a head lights the PTX that become it (`bridgeHot`; a link
  lights only itself and its two ends). Clicking a PTX node filters the
  page to the heads it becomes (a pin). Clicking a head is the mirror
  (`focusHead`): the head becomes the current combination, and the bridge
  keeps it, its PTX and the other heads those PTX become (`bridgeFocus`);
  the rest of the page stays as it was. The bridge has one focus at a time:
  a PTX click lets go of a focused head and a head click lets go of a PTX
  pin, so a reader can walk the tree node by node. The way back out is the
  same for both: click the node again, the chip beside the graph (it names
  the focus, "compiles from mul.wide.u32" or "compiles to IMAD.WIDE.U32"),
  Esc, or the reset. A head focus also ends when its head stops
  being the selected combination (a ribbon clicked, a pin changed). A
  focused node of either column has a white, glowing bar; the current head
  is bold. The graph is one tab stop: the arrow keys move within a column,
  left and right cross along a link (`bridgeStep`), and Enter or Space act
  like a click while the keyboard stays on the node. The focus rides the
  hash: `p:<ptx>` for a pinned PTX (`p:~<ptx>` when it is pinned by shared
  lines) or `h:<modifiers>` for a focused head (`h:` alone = the plain
  head). A ↗ beside each PTX and head the page names (the sentence's PTX
  chips, the filter bar's PTX pin, the bridge's focus chip, the current
  head's list) opens PTX ↔ SASS focused on it (`opts.crossHref`; a plain
  click goes through `opts.follow`, one history entry). The longer column is evenly spaced and each node
  of the shorter one sits beside the nodes it links to, PTX in the order of
  their heads, so links run level. On the page it is compact: the nine most
  common heads with a link, and twelve PTX that keep every one of them linked
  (weak corpus links left out); with a head focused, its twelve strongest
  PTX (its weak links too) and nine heads, the focused one always among
  them. A line says how
  much more there is, with "see all". Full screen draws every head in view
  and every PTX (with a head focused, all of its PTX and every head they
  become), with a filter over both, the current head's whole list beside
  the graph, and the heads that have no link listed below it (not while a
  head is focused). The current head's list opens in full in place ("show
  all"); every "more" on the page is a button.
- **Operands**: slot × kind grid over every form (cells shaded by rows; a
  click pins a kind), then the forms (identical-looking schema variants share
  one row; the rarer ones open with "show all").
- **Registers**: reads on the left, the instruction in the middle, writes on
  the right, from a drawing width of `DF_SIDES_MIN` (300 px, a card of about
  335 px; the viewer's panel is wider at 1280–1920 px and 100–125% zoom);
  only a narrower card stacks reads above and writes below. One cell per register (32 bits,
  or one predicate), wrapped into balanced rows; optional operands dashed,
  the classifier tier below. Each operand is two short lines, its name and
  kind, then its cells, register file and width, each measured and cut with
  an ellipsis to fit its side (the tooltip keeps all of it); the sides get
  the width their operands need and the unit the rest, its head broken at
  its dots and its formula at its spaces. When an operand modifier changes an
  operand's width, the label gives the range (`32–64-bit`), a wider choice's
  extra registers are outlined, and the tooltip names each choice.
- **Encoding, In the corpus, provenance**: the 128-bit encoding strip (fields coloured by role,
  modifier fields by axis colour), corpus example lines (In the corpus, in
  the line's own white, ending in "More lines like these HEAD →", every
  corpus line that prints the head, when the host gives a `corpusHref`),
  and provenance (Where this comes from: folded
  until its header is clicked, the reader's choice remembered in
  `atlas.evidence` where storage allows).
  The Encoding card's header carries "⚡ ask nvdisasm" beside the form and
  opcode, and "❐ Copy bits" (see [Full encoding control](#full-encoding-control)),
  for any combination, seen or declared: it builds an encoding of
  the form printing the combination's tokens and asks nvdisasm (`POST
  /api/modcombo_synth`, oracle on), busy while it asks. A head that prints
  no modifier asks for the bare head (`mods` empty): the builder quiets every
  carrier of a seed word, skips a word that still prints a head modifier,
  and counts nvdisasm's answer only if it prints the bare head too. Answers are kept per question (SM,
  form, tokens; `askKey`): the current question's answer shows under the
  Encoding header and in the sentence, survives redraws, and comes back
  when the reader returns to that combination; a failed request is asked
  again on the next click. The sentence keeps its own "ask nvdisasm" for a
  hypothesis, beside its pill (a folded Encoding card in the embed shows none).
  Every bit the current choice fixes carries a mark (● 1, ○ 0) and says why
  on hover: the opcode, reserved values, and each operand modifier as chosen
  (the bits every encoding of the value that fits the head sets alike; the
  reader's choices win a bit two modifiers share). The scoreboards the
  scheduler never gives the current combination (7 = none) are marked apart
  (◌): a default, not an encoding fact. A control-word table under the strip
  names each sub-field, its bits, what it does, and the combination's
  scheduler facts; with a chosen `.reuse`, yield is 1 and the stall 1-11.
  That the facts come from the scheduler of record (`tools/stall/sass_sched`)
  is a tooltip on the table's heading and on the scoreboard facts, not a
  line of text. Under the strip, the card's concrete word and where it
  comes from take the old witness line's place; the word's 1 bits show as a
  short bar at the foot of each cell, under the marks, and a click flips one.

**All instructions** (`showMap`) is one tile per mnemonic, by category, shaded
by corpus rows; the tile says what a tooltip would, so it has none. The search
dims the instructions it misses; **Matches only** (on by default, remembered
per browser when storage allows) hides them and empty categories, and each
category then counts what it shows. Enter opens the first hit.

## Inside the viewer

`index.html` mounts the atlas in the Instruction Atlas page's detail panel
(`#atlasHost`). `localStorage.detailMode` chooses the atlas (default) or the
Encoding lab (the per-variant panel, rendered only when opened); the choice
is also kept for the session, so a page whose storage is blocked still
switches. An `ic:` link with no `f:`, and anything that loads bits into the
editor, opens its own opcode in the lab. With no opcode selected, Browse shows the
instruction map (All instructions) in either mode, and an op-less Browse hash
(Back from an opcode) returns to it. A plain click on the Instruction Atlas tab
while the atlas shows an instruction opens the map (a Back-point), and while
the lab shows, the atlas; from another view it returns to the last
instruction, in the atlas. The Encoding Lab tab opens the lab as the atlas's
own button does. Atlas
state rides the hash next to the viewer's own parts: `m:x1=WIDE,x2=U32`
(pins, axis id = value), `o:B=I` (operand kinds) and `o:B:<modifier>=<choice>`
(operand modifiers, `''` = none), `f:<vk>` (a chosen form), the PTX
bridge's focus, `p:<ptx>` or `h:<modifiers>`, and `hyp:1` (hypotheses on: a
head only the schema declares can be picked; a resolved line's route to one
carries it). PTX ↔ SASS links here with the focus
(`#arch:<sm>/<OP>/h:<mods>/view:browse` for a head,
`#arch:<sm>/<OP>/p:<ptx>/view:browse` for a PTX instruction; `view:browse`,
since an op link from another view opens the drawer's lab). A link's focus
is read against the document (`bridgeRoute`): a seen head becomes the
current combination, focused in the bridge (selected only, when it has no
PTX link); a declared one is pinned on every axis, a hypothesis, where the
document lists its declared set; a PTX is pinned in the mode that links it,
the exact lowerings first (`~` asks for shared lines). What the document
does not hold is left out, and the link opens the plain page. PTX ↔ SASS
asks the document (and `bridgeRoute`) before it links: it pins a PTX only
where this bridge lists it, else links a head the PTX goes to that the
document can show, so its links land as labelled. "Jump to…" takes a
mnemonic or a whole line: a line is read by the resolver and opens its
target with the read banner (see [Reading a line](#reading-a-line)). In the embed the read line
is the host's, and a typed line only moves the atlas (see
[The embed](#the-embed)).
Code past a probe's first unguarded EXIT names no statement: ptxas puts an
out-of-line slow path (or a trap) there, and lineinfo credits it to the last
line, the kernel's `ret`. The bridge (`_oracle_source`, engine 7) and PTX ↔
SASS (`oraclePairs`) both drop it. Before engine 7 the bridge paired heads
such as I2F.U16, IMAD.MOV.U32 and I2F.U64.RP with `ret`: 29 probe records on
sm_90a through sm_120a, four of them on sm_103a.
While the lab shows, `m:` and `o:` stay in the hash (a route the atlas has
not shown yet included), so a reload there returns to the same atlas; `f:`
does not, since the lab owns `v:`. While the atlas shows, a word the other
parts do not give back (an operand or the guard edited, a bit flipped, the
lab's bits) rides as `ic:` beside the `f:` it belongs to, once it is read, and a reload lands
it ("from the address"). A reader who last chose the lab gets it there instead,
on the same bits; one who has chosen no view gets the atlas. Every hash carries the lab's `v:`; a link
whose `v:` is not the opcode's default variant opens the atlas on that form.
A route belongs to its opcode and SM, and never lands on another. The atlas
lives on Browse: an opcode or variant opened from another view (ISA Search,
X-ray, ...) opens in place, in the drawer, which shows the Encoding lab. The
atlas's keys (`/`, `m`, `h`, Esc) act only while it is on screen; `h` steps
the Modifiers card through all encodings, corpus only and by frequency.

Corpus Search links both ways ([viewer/docs/PAGES.md](../viewer/docs/PAGES.md#corpus-search),
"Corpus Search"). The host's `corpusHref(arch, head)` gives the In the
corpus card its link: a Corpus Search `q:` link for exactly that head,
`(^| )HEAD( |$)`. The other way, a result line's ◆ opens its head here
with `view:browse` and the `m:` pins that make it the current combination:
the values the head prints, and an empty axis pinned only while another
combination those pins keep has more rows (`atlasPinsForHead`, app.js, the
same order as `derive`: seen first, most rows first, document order on a
tie).

**The atlas and the lab show one instruction.** The page holds it once
(`state.insn`: SM, opcode, variant and 128-bit word), and the view on screen
writes it: the atlas its Encoding card's word (`pageWord`), the lab its bits.
The one out of sight writes nothing over the other's bits. A way back to the
atlas (its own button or the Instruction Atlas tab) lands the
lab's bits on it (`landWord`, the flip's own path: see
[Full encoding control](#full-encoding-control)), the lab's own first bits
too, so the two never show different operands for one form. The card then
says "from the Encoding lab" with the line they print and an undo. Bits that
decode to nothing here, or to a line the atlas cannot open, stay in the card
with the reason, over the sentence from before, on the variant the lab had
them on. Bits of another instruction open that instruction, in place of this
one in the history. The newest bits land, and a pick the reader makes before
they land drops them.

A line with no word is one that is refused (by the assembler, or by the atlas
where a UR runs past the last one the silicon has), or one neither the
assembler nor the builder can encode (the Encoding card then shows the form's
witness). The lab opens on its own bits, or on bits built for the line's
head, and says: "The atlas's line has no word, because the assembler refuses
it (reason). These are the Encoding lab's own starting bits." The reason is
the Encoding card's. Until the reader changes one, those bits never land and
ride no address, and the line stays as it was typed: the lab's own are not
the page's instruction (`atlasWordless`), and built ones are `untouched`. A
lab that is open on its own bits while the atlas's word is still being built
takes that word when it arrives, and so does one on an older word of the
atlas's when the line's own repair changes it (`atlasSelectionChanged`). In
the embed the lab is a new tab, opened on the same word.

The atlas's "Encoding lab" button hands the lab its selection,
`labSelection()`: `{arch, op, vk, head, mods, decl, opWrites}`, where `vk` is
the current form, `mods` the current combination's tokens in print order and
`opWrites` operand-modifier encodings `[[[start, len], ...], value]`, the
value spread LSB-first across the windows like `modcombo._write`: every
choosable operand modifier's current value, except one no single encoding
owns. It carries the word on screen as `ic` (32 hex digits), `wait` while
that word is being built, and `built`, the text the builder printed for a
word of its own. The lab opens on exactly those bits, building nothing, and
the drawer does the same. For a line with no such word and
modifiers, the viewer asks `POST /api/modcombo_synth {arch, vk, mods,
oracle: false}` for a word (`POST /api/witness` gives the variant's own word
when only operand modifiers are chosen), lays the writes on it
(`applyIcWrites`; a word whose raw yield becomes 1 with stall 0 or 12-15 gets stall 1, which the decoder needs) and opens the lab on that variant with those bits pinned,
as an `ic:` link would; the address bar gets the `ic:`. The lab's decode shows
what the bits print, so the hand-over checks itself. The builder starts from
the served tree's certified witness of the variant, then its own seed
ladder: some variants route only with a field no carrier writes (sm_103a
LDGMC_19A5 needs STRONG.SYS at bits 78/80, which the schema spells as a
zero-width group), so a word built from the ladder alone routes nowhere
and the lab used to say `routes-elsewhere`. The builder's support index and
the router cost about 10 s the first time on a busy box, close to the 15 s
budget: once an arch's first atlas document is out, its schema joins a queue
that one background thread drains, one schema at a time and outside the
heavy slots (`viewer/server/atlas.py` `_warm_lab`: warm-ups that held slots
made a fourth SM's document time out right after a restart), so the
hand-over finds them ready. The queue holds (arch, schema id), not the
schema: one evicted or replaced while it waits is skipped, never pinned in
the builder's and the router's caches. The builder only sets
the carriers the asked tokens need: a carrier whose group declares no silent
value keeps the seed word's value (LDG_197E prints `.EF` and
`.CONSTANT.PRIVATE` for the atlas's `LDG.E.ENL2.LTC256B.256`: its groups at
bits 84 and 77 list no value that prints nothing), and the lab's bar names
such extra tokens, the operand-modifier values the head rules out (`opDropped`), and a moved stall. When the builder
fails on a seen combination (on sm_103a 66 of 2,360 seen head/form pairs: the
word routes elsewhere or prints other tokens), the lab takes the first corpus
line whose head is exactly the asked one and whose bits, with the writes
laid on them, route back to the form (`/api/search` for the plain head, 20
lines a kernel, then `/api/decode_batch`; app.js `corpusWord`) and says so.
The corpus text is nvdisasm's, so it decides the head even where our decoder
prints another (the lab shows both). Otherwise a failed build says so there and opens the variant's own
bits. A reply the reader has moved on from (another opcode, SM or view, a
new atlas selection, a newer click, any navigation meanwhile) is dropped.
With no word, no modifiers and no writes the lab opens on the form with
its own bits. Every hand-over redraws the lab, so bits an earlier one built
never linger, and a form chosen in the atlas redraws a lab drawn earlier on
another form. A folded SYNTH twin (`synthAlias`) opens the lab on its
survivor.

### Tooltips on/off

One switch hides every tooltip. `viewer/tipswitch.js`
(`window.VTipSwitch`) puts a green **Tooltips on** / red **Tooltips off**
pill at the top of each standalone page (`index.html`'s header, top right;
`atlas.html`'s top strip; `arch_diff.html`'s header) and keeps the choice in
this browser (`localStorage["sass-isa:tooltips"]`, `"0"` = off; every viewer
tab follows at once through the storage event; storage that throws leaves
tips on). Off, `viewer/tooltips.js` opens no title tip, no tip card (the
atlas's hover card and every other `KTooltips.latch` that is a `tip`, which
a latch is by default unless it passes `{ warms: false }` or
`{ tip: false }`), and parks every title up the hovered chain and every SVG
`<title>` child (the dataflow operands' full text) while hovered, so the
browser's own bubble stays shut too. Highlights still light; anything a
click opens still opens. The embed has no pill: its host's switch governs it
(`prefs.tooltips`, below), and the stored choice only stands in until the
host says. KernelScope's switch has a third state, "?" first (`"ask"`), which the embed follows too: a hover that
would open a tip cold shows a small "?", and moving onto it opens the tip. Pinned by `test_viewer_tooltips_switch_ui.py` and
`js_tooltips_latch.mjs`.

## Reading a line

`resolve(inp, text, context=, ic=)` reads one SASS line as someone wrote it
and answers `sass-isa/atlas-resolve@1`: the closest atlas target (`op`,
`head`, `combo`, `form`, the pins and operand kinds that pick them), the
`route` that opens it, what differs from nvdisasm's spelling (`differs`),
what was read through (`info`) and how sure (`confidence`). The line is a
row nvdisasm printed (`context: "listing"`) or a KernelScope `__sass__` body
line (`"inline"`: `$binders`, scratch `V0`/`VP0`, `desc[AUTO]` read as the
registers they stand for). It never refuses a line it can partly read: the
wrong modifier order, a misspelt or foreign modifier, a missing required
token, extra or missing operands all land on the nearest target and say
what they changed.

| confidence | meaning |
|---|---|
| `exact` | nvdisasm prints this head with operands of these shapes (whether it assembles is the assembler's call) |
| `reordered` | the same modifiers, printed in another order |
| `close` | a synonym, a PTX name (ptxas's lowering, from the oracle links), a misspelt modifier, a required token added, one this op does not take left out, or an operand that fits its slot only loosely (`loose`: the other predicate bank, a register bracketed where the print is bare, a value of another shape in a free-text slot) |
| `guess` | more than a spelling fix: operands missing or extra, a tie, a mnemonic typo, or a hypothesis |
| `op` | the mnemonic only |
| `none` | no instruction of this SM is close; the route opens the SM's map |

The search scores each candidate mnemonic's seen and declared combinations
jointly with each of their forms; operands meet slots by dynamic
programming on how well each fits the slot's kind (nvdisasm's `???` fits
any slot loosely). The form's own print is the oracle: an operand shaped
like its sample's operand in that slot (`_rs_shape`: register files,
prefixes, immediates and words, values and an address's offset aside)
fits fully, so BMOV's `B0`, TEX's `ARRAY_1D`, ATOM's `[R4.64+UR3+0x5]` for
`desc[UR][RI]` and a `???` where the sample prints one are exact. Any other
loose fit is a difference (`loose`, naming what the form's corpus sample
prints there), and so is a register or an immediate whose shape is not
the print's though its kind takes it (`[R3]` where the form prints `R2`,
`0x10ULL`); the answer is then `close` at best. `target.slots[].fit` is 2
(fits), 1 (loosely) or 0 (does not fit, `operand`). A token a head prints
on no axis (`???0`, a value nvdisasm cannot name) is matched where it is
written and never pinned.
With `ic` the row's bytes decide the form (`form_from: "bytes"`); without,
the operand shapes do. `alternatives[]` lists the next targets, each with
its own `route`. A declared combination no row prints is a hypothesis,
and its route carries `hyp:1`. Routes are spelled one way on both sides:
`encodeURIComponent`, keeping `= : + @ $` (`_rs_quote`, atlas.js
`buildRoute`).

`GET /api/atlas_resolve?text=&arch=&context=listing|inline&ic=<32 hex>`
checks the request before any arch work: `bad_text` (not one line of
1-512 characters), `bad_context`, `bad_ic` and an unknown SM answer
`{ok: false, stage: "resolve", code, error}`. It reads the same document
cache as `/api/atlas`; each cold document takes one heavy slot, and a busy
slot is 503. The CLI is `isa_atlas.py --arch sm_103a --resolve '<line>'
[--context inline] [--ic <hex>]`.

## The embed

`atlas.html?embed=1&host=<origin>[&theme=dark|light]` is the compact page
another app frames (KernelScope's atlas pane, a narrow frame): a compact
header (the title, then the timing's line, which Jump to… and Encoding
lab ↗ end; in KernelScope's 420 px pane they stay beside the pipe, the jump
box narrower and the lab "lab ↗" as the pane's own header says it, and the
latency takes the next line), the sentence (an empty axis is a "+" in its colour, its
name the hover, so a head with many does not push its operands down), then
every card in one column, in
this order: Modifiers, Registers, Encoding, Operands, PTX bridge, In the
corpus (`EMBED_CARDS`). The instruction page (`#arch:<sm>`, every
instruction as a tile) is KernelScope's default with nothing opened; in the
embed its header is the title in one line and the search, without the
viewer's introduction paragraph, so the tiles start near the top. Its SM
row ends with **Open ISA Viewer ↗**, a link to the
viewer app itself on the SM the map shows (`…/isa/#arch:<sm>`, the
address KernelScope's `IsaLinks.viewerHref` builds), in a new tab; the
viewer's own page has none. There is no provenance card (the viewer's own page
keeps it). Each card is open until the reader folds it: its
title is a toggle (`aria-expanded`), and so is a click on its header's bare
space (the header's controls stay controls). A fold is a move of the
reader's, like the provenance fold's. The folded cards are remembered per
viewer as a JSON list in `atlas.embed.folded` where storage allows; a page
with blocked storage still folds, for that page. A sticky section bar at the
frame's top jumps to the top or to any card (a folded card opens when its
chip is pressed; a jump puts the card just under the bar and is no move).
Every instruction leads it, left of Top: the way out of
the page, a squared ▦ button rather than a section's pill, never lit.
It lights the card under it as the reader scrolls (`sectionAt`), and the
last card at the page's end, where the cards below the one under the bar
are all on screen; a page drawn while its frame is hidden (KernelScope's
pane until it shows) is lit once it shows; the chip pressed stays lit through its own scroll (a
scroll that stops for 180 ms ends like `scrollend`, where a browser has
none). `destroy()` removes the embed's window listeners. A folded card draws
nothing until it opens. A section bar rather than tabs: the page stays one
scroll with every card expanded. Its chips are one word each (Top,
Modifiers, Registers, Encoding, Operands, PTX, Corpus; the title names the
card) and fit one row from about 400 px (KernelScope's pane is 420 px):
where the row has no room for Every instruction's words, its icon stands
alone (its name and hover keep the words) and the chips close up
(`fitSecBar`, measured, since fonts differ from host to host). Narrower
still, they wrap to a second row, so every chip always shows.

When "compiles to it" would draw nothing for the heads in view (or the
focused head) and "shares source lines" would draw something, the embed's
PTX bridge opens on shared lines at once, with the empty mode's sentence
above them: "No single PTX instruction lowers to LDCU.64 in the ptxas
oracle." (or "these heads" when several are in view), then what the lines
are (`ptxFallback`). It is decided each time the card draws, at that
card's threshold: full screen draws shared-line links down to 0, the
compact card from 0.02, so a head whose links are all weaker falls back in
full screen only. It stops as soon as the reader picks a mode. A PTX
pinned there is pinned by shared lines (`~` in the route) while the pin
lasts (`ptxPinMode`), which is no choice of mode: unpinned, the note is back,
and the next instruction decides afresh. In full screen a
card's fold title is out of the tab order (`aria-disabled`). The viewer's own
page keeps the exact mode and its "Try “shares source lines”".

Links out of the frame (the Encoding lab, a ↗ to PTX ↔ SASS) open a new
tab. `viewer/atlas_embed.js` speaks `sass-isa/atlas-embed@1`
with `host` only: a message counts only from `window.parent` with
`event.origin` equal to `host`, and every reply is posted to `host` by
name, never `*`. Without a valid http(s) `host`, or a parent frame, the
bridge stays off. Which pages may frame the page at all is the server's to say,
not the URL's: the page's policy lets the viewer's own origin and pages on the
names the viewer answers (`127.0.0.1`, `localhost`, its full tailnet name, and
`KSCOPE_ALLOWED_HOSTS`, at any port; no policy can name `[::1]`) frame it, and a browser
refuses any other framer; behind the studio's door, which serves KernelScope
and the viewer on one origin, the policy says `'self'` alone
([../viewer/docs/SERVER.md](../viewer/docs/SERVER.md), "Requests"). Where the
browser names the parent's origin (`location.ancestorOrigins`, Chromium and
Safari), a `host` that is not the parent also leaves the bridge off.

The viewer's own SASS Checker panel hosts the page's atlas the same way, with
no frame and no messages: it calls the hooks `atlas_embed.js` wraps
(`openLine`, `onEmbedState`, `onEmbedEdit`, `setHostActs`, `onEmbedAct`) and
offers Apply to line as a host act ([../viewer/docs/PAGES.md](../viewer/docs/PAGES.md#sass-checker)).
It opens its lines with `offline: true`, so the page checks that line's
compositions with `POST /api/assemble {offline: true}`, which never runs
nvdisasm (`asmBody`); a line read any other way is checked as before.

A busy host status keeps its ellipsis and carries `startedAt` from the host’s
`performance.now()` and the host’s `performance.timeOrigin`. The frame translates
that pair into its own performance timeline and renders the shared wait clock.
Repainting the same status keeps the start. A status without timing from an older
host starts its clock when the frame first renders it.

| direction | message |
|---|---|
| host → embed | `{type: "open", v: 1, id?, arch, text, context, ic?, theme?, regs?, origin?}`: read a line (`origin` is `{kind: "row", fn, base_sha256, addr}` or `{kind: "line", file, line}`, shown in the banner) |
| host → embed | `{type: "route", v: 1, route}` (an alternative), `{type: "reset", v: 1, id?}` (back to the resolved target; with an id, every state once it has taken effect carries `reset: <id>` until the next open or reset, and none before: `reset-id`), `{type: "theme", v: 1, theme}` |
| host → embed | `{type: "ui", v: 1, scale, keys?}`: the host's UI scale (1 = 100%, 0.5 to 2); the page zooms to it. `keys` is `"kscope"` (default) or `"browser"`: with `"browser"` (the host's keys off) the frame sends no `ui-key` |
| host → embed | `{type: "prefs", v: 1, allPaths?, tooltips?, tipFadeS?, tipOpenMs?, tipWarmMs?, tipSlowPxS?, tipRestMs?}`: settings the host keeps for the page, after `ready` and on every change; `allPaths` (boolean) is the Modifiers card's Show All Paths (off until a host says otherwise); `tooltips` (this way only) is the host's Tooltips switch, `"ask"`, `"on"` or `"off"` (a boolean from an older host: true is on), which the page follows in place of its own stored choice and never writes back ("Tooltips on/off"); `tipFadeS` (a number, this way only) is how many seconds a fading tip or a "?" waits before it fades (KernelScope's `ui.tipFadeS`, `KTooltips.setFade`), and a page without it keeps 1.5 s; `tipOpenMs`, `tipWarmMs`, `tipSlowPxS` and `tipRestMs` (numbers, this way only) are how soon a tip opens (KernelScope's `ui.tipOpenMs`, `ui.tipWarmMs`, `ui.tipSlowPxS` in px a second and `ui.tipRestMs`, `KTooltips.setTiming`), and a field a host leaves out keeps its value (200 ms, 300 ms, 300 px/s and 80 ms at first) |
| embed → host | `{type: "ui-key", v: 1, dir: 1 \| -1 \| 0}`: the host's UI scale keys pressed in the frame, Alt = − 0 (Control on macOS), once the host has sent anything (a cross-origin frame's keys never reach the host). The browser's zoom keys, Ctrl/⌘ + − 0, are never taken (KernelScope, 2026-10-19) |
| embed → host | `{type: "prefs", v: 1, allPaths}`: the reader flipped Show All Paths; the host keeps it (additive: a host that does not know the message ignores it, and the page keeps its default) |
| host → embed | `{type: "acts", v: 1, acts: [{act, label, on, title?, primary?}], status: [{text, kind?, title?, startedAt?, timeOrigin?}]}` (`acts`): the host's own buttons and words for the line on screen (KernelScope: Apply to row or Apply to line, Copy, Reopen, Open line N; its lint, what Apply did), drawn right after the page's reset on the read banner's row, the words at the banner's foot ("move 'Apply to row' and 'Copy' next to 'Reset to row' at the top"); sent whenever they change, an empty list for none; a disabled one's `title` says why. With no banner they stay away unless the host has words or a live action other than Copy: then a row of their own under the section bar. A host act `reset` shows only while the page has no reset of its own. Buttons sent while one is pressed wait until its click lands; the words are rewritten only when they change; with no read slot (a page loading, or one that failed to load) the row takes the page's top. A squeezed column keeps "⊥" (no count) |
| embed → host | `{type: "act", v: 1, act, open?, text?, ok?}` (`acts`): a host button pressed, after an operand field open in the sentence is set (as `sync` sets it; `open: true` when one stays open with a value the page refuses, and the host acts on nothing). `copy` is the page's own: it writes the line on screen (the line as read while that is unchanged) to the clipboard, the press's activation being in the frame, and sends `text` and `ok` |
| embed → host | `{type: "ready", v: 1, features: ["reset-id", "sync", "acts", "escape", "edit", "input"]}` (what the page can do beyond v1; a host re-reads it on every ready, a frame reload included); `{type: "resolved", v: 1, id?, resolve}` (the atlas-resolve@1 answer); `{type: "error", v: 1, id?, error}` |
| embed → host | `{type: "input", v: 1}` (`input`): the reader pressed a pointer or a key inside the frame, at most once every 100 ms and once the host has sent anything. A host hears no event inside a frame, so this is how it counts the reader's next interaction (KernelScope turns its red "cannot change instruction" notice back) |
| embed → host | `{type: "editing", v: 1, on}` (`sync`): an operand field opened in the sentence, or closed (sent after the state its setting sends); `{type: "synced", v: 1, id?, open}`: the answer to `sync`, after the state of the field it set; `open` is true while a field stays open with a value the page refuses |
| host → embed | `{type: "sync", v: 1, id?}` (`sync`): set an open operand field as a click elsewhere would, then answer `synced`. A host sends it before it acts on the line (Apply, Copy) while `editing` is on: the reader typed into the frame and clicked the host, and the state the field's setting sends can still be on its way when the host's click runs |
| host → embed | `{type: "escape", v: 1}` (`escape`): the reader pressed Escape while the host page had the focus (they clicked outside the frame, leaving a refused operand field open). Sent while `editing` is on; the page ends that field as its own Escape does, and nothing else of Escape's chain runs (popovers, full screen, clearing the picks): the key was the host's |
| embed → host | `{type: "state", v: 1, id?, arch, op, head, form, route, seen, hyp, line, changed, dropped, filled, placeholders, check, ready, inline, regs, notes, edited?, word?}` after every change; `inline` is InlineCopy's answer, `{line, block, notes}` or `{refused, code}`; `edited` and `word`: see below; `check` and `ready` are the viewer's verdict on `line` ("The composed line", below) |
| embed → host | `{type: "edit", v: 1, id?, source, delta, composition, ...state}` (`edit`): one completed instruction edit, with the state at that moment and the current open's id. Operand, register, binding, guard and modifier choices send it once. Reads, normalization, checks, refreshes, Reset and settings send no edit event. A host may apply this event to Source; a `state` message carries no such intent. |

`id` (additive to v1) is the host's own name for an open, a string of 1
to 128 characters. The open's `resolved` or `error`, and every `state`
until the next open, carry it back unchanged; an open without one is
answered without one. A host needs it because a reply to an earlier open
can still be on its way when the host opens another line: two SASS rows
that print the same text with different encodings read to different
forms, and text, SM and context alone cannot tell their answers apart.

An `open` may also carry `source`, the exact Source line including its indentation
and comments. Every explicit instruction pick sends an `edit` with the displayed
line's `id` and that `source` text, captured when the pick was made. A host applies
it only if the same line is open and its Source text still matches exactly.
Navigation and reads drop pending picks; ordinary `state` messages never apply edits.

After an auto apply, the host sends `accept` with the new `id`, `source`, composed
`text`, optional `inline` context, `previous: {id, source}`, and the `composition`
carried by the edit. The page accepts only that previous base and the echoed
composition just written. It updates the base in place and replaces only the
read banner, preserving any open operand field. A newer pick still waiting in
the frame is emitted again against the accepted base.

KernelScope currently disables automatic writes. Its hidden implementation applies only when the original composition exactly matches the
Source instruction, with no filled or dropped operands. Reordering, spelling
changes and spacing differences leave the edit as a draft with Apply to line and
the before and after text, even while auto apply is on. Each pick sends one edit message with its state. The delta names the changed fields and their
old and new values, with token spans in the base text. The host splices those tokens into Source,
then resolves that candidate and compares every head, guard, form and operand with the base
reading plus the delta. A different reading leaves Source untouched and offers Apply to line
with the before and after text. The composed line is never the auto-apply replacement.
Sizing and PTX filters change only the drawing. A selected head hidden by a filter stays selected
and is labelled as hidden; unpinning restores its view. Choosing a head and clearing its focus
are separate actions.

`edited` and `word` are additive to v1 too (full encoding control).
`edited` is true once the reader typed an operand or the guard, or flipped
a bit, on the target on screen; a new `open` drops what they did, and
`line` already carries it. `word` is the Encoding card's 128 bits,
`{ic, from, error?}` or `null`: `ic` is 32 hex digits, bit 127 first (the
spelling `open` takes), and `from` is `assembled` (the line on screen,
every operand concrete), `builder` (built for the combination; its
operands are the builder's), `witness` (the form's certified word) or
`bits` (the reader flipped bits: `line` follows what they print, `error`
says why they print nothing). The embed builds a word while its
Encoding card is drawn, and that card is open by default. A word the
page already holds (words are cached across opens) comes in the first
`state`; otherwise the open costs one assemble on the viewer and the
word comes in a later `state`, so a host waits for `word`, never for a
second message. A reader who folds the card stops it. While a
new line's word is being built, `word` is `null`; the state that follows
when it lands carries it.

Every `open` answers `resolved` (or `error`), then a `state` once its
target is on screen, even an unchanged one. The page sends no state while
a line is being read; a newer `open` silences an older one. If the reader
goes to another page while the line is read (Every instruction, a link,
Back; a pick or Escape on the same page does not count), the line lands
as the read line but is not opened: the `state` after `resolved`
describes the page as it stands, with `changed: true` and `line: null`,
and Reset (the banner's, or the host's `reset`) opens it. A `reset` while
a line is being read does nothing: the line opens its own target. The page's own first
route (the SM map, once `/api/atlas_index` names the SM) yields to any
route that came while that index loaded, so a slow index never covers an
early `open`'s target. `regs` rides the open
and is not stored as the reader's choice. `state.line` is the host's line
composed onto the head and form on screen (its operands carried by slot;
`filled` names the slots given a sentinel or a placeholder, `dropped` the
written operands no slot took), and `null` when no read line applies (the
map, another op, a failed read). The read banner is one row: the line, the head it
reads as (a click opens it again) and the tier, whose hover says whether
the head was seen, how the form was chosen (bytes or operand shapes) and
the row or line the host read it from.
The composed line and its verdict follow on a row of their own, except
when the line is the one read, unchanged, with nothing to say beside its
verdict: then the verdict joins the read row. In an embed, an exact
reading that differs in nothing and stands unchanged (it assembles, or is
being checked, or only the host's build can judge it) shows no banner at
all: the host's own header names the line already; a verdict against it
brings the banner back. A choice that leaves the line as written leaves it
aside too (the reset then sits in the section bar), so the page never
jumps under the reader's click. See "The composed line" below for what
`placeholders`, `check` and `ready` say. `changed` says the reader moved off the
resolved head or form; `notes` names register widths that changed, and
only where both readings are certain. A line typed into "Jump to…" is an
exploration and never becomes the host's line: it is read for its target
only. On the host line's mnemonic its head opens with the host line's
operand kinds and form, so the sentence, the copy and `state.line` keep the
host's operands (binders included) and only the head moves; on another
mnemonic `state.line` is `null`. `reset` (or the banner's target) returns
to the host's reading. A typed line that reads as nothing says so in the
banner and the atlas stays. Anything newer overtakes a jump still being
read: an `open` (from the moment it arrives), a newer jump, any move of the
reader's (a mnemonic, `reset`, a new page, a pick of a form, a modifier, an
operand kind, a combination or the PTX bridge's focus, a zoom, Escape, the
Encoding lab): the jump then opens nothing. The viewer's own page treats a typed line the same
way. Behind the studio's door the viewer and
KernelScope share one origin (the page's `frame-ancestors 'self'` allows the
frame); on a dev box Chromium refuses to let a public origin frame a
loopback one, so the host must be loopback too, as the page's policy asks.

## The composed line

When an inline line is incomplete, `/api/atlas_resolve` supplies
`target.defaults` for the missing operands of its chosen head and form.
`tools/isa_atlas_defaults.py:fill_defaults` prefers zero register bases and
immediates, preserves address syntax and required operand modifiers, and
checks each candidate with the served assembler. A head that needs another
value keeps that checked value. Written operands stay verbatim, including
binders. The response arrives before the sentence draws, so Apply to line
can act immediately. `filled[].default` identifies these additions. A
failure supplies `target.defaults_error` and leaves the fields unfinished.
`target.defaults_error_kind` distinguishes an assembler refusal from an oracle
outage or unchecked result, and from a missing sample or form mismatch. The
page names the actual problem and never labels an outage as an assembler refusal.
Changing the head or form uses the composition rules below.

The rule: the atlas never shows a line that looks finished but means
something other than what the reader wrote.

`composeLine` (atlas.js) carries the read line's operands by slot onto the
head and form on screen. A written operand that still fits its slot's kind
stays (less a `.reuse` the form cannot mark there). One that no longer fits
is the reader's to replace: it becomes a placeholder (inline too, never a
binder or scratch of its own), never a sentinel or a corpus value in its
place. A slot nobody wrote gets a sentinel only where it keeps the
reader's meaning: a slot the line only writes to (by the head's own
register reading, which may differ from the form's: IADD3.X reads the
Pd2 IADD3 writes), where the form's print, or every row of the head's own
at this form, shows `PT` or `RZ` (an output the reader never had is
discarded). A slot read from would be given a value (`PT` is true, `RZ`
zero: ISETP.OR's predicate as PT reads "or true", ATOMS.EXCH's B as RZ
exchanges zero), so it is the reader's, with that sentinel as the hint
when the head's own rows or the form's print show one. Every other
slot is the reader's to fill and holds an explicit
placeholder, `<B>`, never a value that looks real: the form's own print was
used before, and it could respell the head (`IMAD R2, R2, 0x1, R7` is
printed as `IMAD.IADD`, `0x0` as `IMAD.MOV`), so a line that looked
finished built nothing. Inline, a register slot gets a fresh binder (`$c`,
"declare c") and a predicate or uniform register scratch (`VP0`, `UV0`);
scratch the line reads, scratch in a slot the reader wrote, and a binder
nobody declared count as unfinished too. `filled[]` lists each slot given
something: `placeholder: true` where the reader must act (`replaced`: what
they wrote there; `example`: a corpus row's value, and the hint names a
neighbour head it came from), `sentinel: true`, `respelled: true` (a
`.reuse` read off), `head: true` (a sentinel a repair put in).

The page then asks its viewer's assembler (`POST /api/assemble`) about each
listing line (an inline line has binders; KernelScope's build judges it).
Picking a head can leave the reader's own operands where its spelling
forbids them (IMAD.IADD needs B = `0x1`, IMAD.MOV A and B = `RZ`, `.X`
reads a carry-in predicate), so a line that fails is tried again with
repairs (`repairLines`). A repair never changes what the reader wrote. It
may put a sentinel a corpus row prints into a slot the atlas filled, leave
out an optional operand the reader wrote (listed in `dropped`), or hand a
slot to the reader as a placeholder: the line is asked about with a value
there (the head's own corpus rows at this form, or those of the heads one
modifier away, or the form's own register), and the placeholder's hint
gives that value and why the reader's did not stand ("0x1 makes nvdisasm
print .IADD; IMAD needs another value, e.g. 0x80"). The first repair that
assembles is written in; so is a slot the reader wrote where every corpus
row of the head, of any form, prints one sentinel (IMAD.MOV.U32's A is
RZ): handed back with that as the hint, never put over their value. A
line an elision guard refuses tries only the repairs that put an operand
in. A line that assembles is read back in the assembler's own spelling
(its canonical `sass`): an operand it put in where the line has none, in a
slot the head reads, is a value nobody chose (IADD.X R0, R5, R3 comes back
with its carry-in, `, PT`; LEA.HI with C = RZ), so that slot is handed
back too, with the assembler's value as the hint; one only written to
changes nothing, and the banner shows the assembler's spelling
(`check.canonical`). The echo is read against the composition's own slot
assignment, not the line's text read again: when the text leaves a slot
out and the assembler takes the operands after it one slot early (F2FP's
MERGE_C `R6, RZ, R2` read back as `R6, RZ, R2, RZ`), the slot it put in is
handed back even where only written, so the text holds every slot; a line
it reads otherwise with nothing to hand back, or with an operand the form
on screen has no slot for, does not stand as composed (`fails`, with the
assembler's spelling). Values and addresses the line wrote are not
compared: the assembler returns only a word whose decode is the request,
so another spelling there (`0.5` for `0.500000`, `+0x4` for `+4`) is the
same value; registers and predicates are, by the register alone
(`R3.F32` against `R4.F32`, `-|R3|.H0_H0`, `PR`), through the assembler's
own aliases (its parser reads `P7` as `PT` and `UP7` as `UPT`, so
IADD3.X's `P7` carry-in coming back `PT` is the same register). A sign or
suffix spelled otherwise on the same register is not a shift (HADD2's
`R3.cNEG` comes back `-R3`; a default suffix may be left out): the
assembler never returns bytes whose decode differs from the request (its
canonical-decode gate, oracle verification on or off), and what that gate
lets through is an elided operand, after which the operands may land a
slot away, the shift the echo reads. An operand of the reader's that the line
leaves out (the chosen head, or form, has no slot for it) is said wherever
the line shows: the banner's "left out: B = R2 (this form has no B)", the
sentence's token (the reader's text, struck through) and `check.dropped`. An unfinished line is asked about with a
value in each placeholder (a corpus row's, else the form's own register,
else a plain value), so the page can say whether filling it in builds. The
verdict shows under the read banner and rides the embed state as `check:
{verdict, why?, class?, repaired?, fillable?, filledIn?, pending?}`:

| verdict | meaning |
|---|---|
| `pending` | the viewer is checking the line; the verdict follows in a later state |
| `assembles` | the viewer's assembler builds it as it stands (`repaired`: after a repair that touched no slot the reader wrote) |
| `unfinished` | it holds a placeholder (`placeholders` names the slots); `fillable` says whether filling them in builds (the banner then adds "assembles once filled in"), `filledIn` what the filled-in line meets otherwise (`refused`, `fails`); `pending: true` while that is being asked |
| `refused` | a guard of the assembler's own refuses it (an elided operand or word, a reserved field, a known-illegal encoding, an oracle mismatch: `class`), shown as the assembler's refusal in its words, never as the atlas failing |
| `fails` | nothing builds it as written, and no repair does |
| `unchecked` | nobody judged it: an inline line, a check cut off by its `CHECK_TIMEOUT_MS` budget, or an answer that names no kind (an arch the viewer cannot load, a text it will not take) |

Any verdict can carry `dropped: [{slot, text, why}]`: operands the reader
wrote that the line leaves out.
An unfinished line always sends `ready: false`, including when a defaults check
could not run. Its check keeps the actual reason, and KernelScope disables
Apply to line until the missing operands are filled and accepted.

`ready` is `true` for `assembles`, `false` for `unfinished`, `refused` and
`fails` (a host must not treat such a line as a finished one: Apply,
Apply to line), and `null` for `pending` and `unchecked` on a complete line, and when there is
no line (nobody judged it here, so the host's own check, a lint or its
build, decides). A state goes out at once, with `pending`, and again with
the verdict; the whole check, requests in flight included, has
`CHECK_TIMEOUT_MS` (6 s). A newer pick, a newer line or another page
(`show()`, even while its document loads) drops an older answer and cuts
its requests off. A repair that lands redraws only what shows the line
(the banner, the sentence and its copy bar, the Operands and Encoding
cards), keeping focus on the same slot and the scroll, and never under the
reader's hand: after a field being typed in closes, or a pointer held down
comes up, on the next frame. A bit flip waits for the check ("checking the
line…"); a flip standing on a line that a repair then changes stands on
the repaired line, with its undo. `/api/assemble` answers a
failure with the exception's `class` and a `kind`: `refused` for the
assembler's guards (its AssembleError subclasses), `fails` for a plain
AssembleError or a malformed control word, `unchecked` for an oracle or
legality outage or a control value nobody vouched for.
The state's field types are listed at the head of `viewer/atlas_embed.js`
(`fillable` is a boolean, `filledIn` is `"refused"` or `"fails"`,
`filled[].head` is `true` when present).
`tools/atlas_compose_sweep.py` proves it: every pick the page offers,
applied to every corpus example of every SM, assembled in process; a line
that is silent (finished-looking, not assembling) or rewritten (ready, but
meaning other than the reader wrote: one of their slots holds something
else, or a slot read from holds a value nobody chose) fails it; a line
that builds without an operand the reader wrote is counted as dropped.
`--rw-check` also asks sass_rw, apart from the document's register
reading, whether a sentinel the atlas put in is read; `--unsafe-repairs`
and `--viewer <the atlas before the fix>` are its positive controls.

- `ATLAS_SWEEP_ECHO_DUMP=1` — atlas_compose_sweep: print each assembler-echo verdict to stderr (debugging).

## Copy as inline SASS

`viewer/inline_copy.js` (`InlineCopy`, UMD, pure) turns a target into a
KernelScope `__sass__` line or block: `format(doc, pick, {regs, style,
control})` answers `{ok, line, block, text, binders, notes}` or `{ok:
false, refused, code}`. Registers become binders named after their slot (`$d`,
`$a`; in a row, one register is one binder; `in`, `out`, `inout` and the
width suffix come from the register reading), scratch (`V0`, `D0` for a
pair, `Q0` for three or four registers, `X0` for five to eight; scratch
syntax v2: each group is its own index, so the next pair is `D1` and the
next quad `Q1`, and an operand that starts inside a group names that
member, `D0.y`, `Q0.z`, `X0.4`), or stay as written. With binders or
scratch, predicates and uniform registers become scratch (`VP0`, `UV0`) and
`desc[URn]` becomes `desc[AUTO]`; a sentinel (`PT`, `RZ`) always stays.

A refusal says why in words (`refused`) and by `code`. It refuses what the
`__sass__` grammar refuses, with the grammar's code: control flow other
than `BRA` to a label of the block (`control_flow`), `MEMBAR` (`membar`),
`BAR` other than `BAR.SYNC` with a constant barrier (`barrier`), a guard
that is not a predicate (`syntax`). Other codes are the copy's own, lines
the grammar would take but that would be wrong: `unfit_form`, a form whose
own print does not fit its slots (more printed operands than slots, as
sm_100a's F2FP PACK_AB_MERGE_C `R1, R2, R3, UR4` on three, or one no slot's
kind takes), where nobody can say which operand fills which slot; and
`too_wide`, an operand wider than inline SASS binds, named with its width:
past 256 bits (8 registers) for a binder (LDTM.x16 writes 512, Hopper's
GMMA accumulators more) or past 256 bits for scratch (`X`, `UX`).
Operands that share registers are one group; one that would start on a
member not aligned to its width is `group_misaligned`, and a row reading
that is a guess, unknown or for another line is `unknown_operand_width`.
"As written" keeps the registers and copies both widths. `no_target`: no form
to copy. The control span (`{S.. Y W.. R.. B..}`, KernelScope's `ctrlSpan`)
is added only where the grammar allows it.

An LDGSTS copies with ptxas's guard before it (`LDGSTS_GUARD`): a comment
saying why and three `{S1 W- R- B-} @!PT LDS RZ, [RZ]` rows. Without them
an earlier STS to the same shared address can land over the copy on
sm_120a; KernelScope's build keeps them and adds none of its own
(KernelScope INLINE_SASS.md §21). Its `line` is then five lines.

The atlas shows it under the sentence, folded until "Show Inline SASS"
(the first pill of the row above the line, left of "seen · N rows" and the
same size; it shows the panel, whose own Copy button copies, as ruled on
2026-10-10) opens it: it stays open for
the page's life (not stored), follows every pick, and holds the read line's
own operands when there is one. Opened, it also copies the raw bits: the
Encoding card's word (`wordNow`, built while the section is open as a drawn
Encoding card builds it) as a `.word 0x<32 hex>` row, bit 127 first
(the raw-word spelling KernelScope's inline SASS reads, and the one Copy
bits takes), and as a block `__sass__(arch(sm_…)) { .word 0x… }`, since a raw
row's bits mean nothing on another SM. Bits not assembled from the line say
whose they are: built for the head (the builder's operands, not the
line's), the form's certified witness, or the reader's flipped word. The
toggle is a move of the reader's, as the copy's spelling is. The Encoding lab's
"❐ Show Inline SASS" formats nvdisasm's text of the lab's bits (it refuses when
nvdisasm rejects them, and says when our decode differs). KernelScope
loads the same file through a symlink (`studio/kernelscope/webui/inline_copy.js`).

## Full encoding control

The reader controls the whole instruction from the page, in place: the
operands and the guard in the sentence, the modifiers through their axes
and chips as before, and every bit in the Encoding card. Nothing adds a
row of controls; a field opens where the token is, and one button sits in
the card's header.

**Operands and the guard.** An operand is edited in its parts, never as
free text (free text took `SR_CTAID.Q` and
`r7.reuse.reuse`, and "fixed" the second into `R7.reuse`). A click on an
operand (or Enter or F2 on it) puts its parts in its place (`editParts`),
each a field of the form's own from the document's operand (engine 19:
`bits`, `values`, `signed`, `subs`): a register's number, a number box that
↑ ↓ step (no spinner buttons), bounded by its field (R0 to R254 in 8 bits; a predicate's index
is three bits, P0 to P6) and, for an operand of several registers (the
register reading's count: a 64-bit operand is a pair), aligned and below
the zero register (a pair starts even and by R252, three or four registers
at a multiple of 4 and by R248; UR alike), and a UR by the registers
silicon has (the document's `ur_silicon`, engine 23, read from the
assembler's measured limit `sass_assemble._UR_SILICON_MAX`: an 8-bit UR
field encodes UR80 to UR254, which fault when the kernel runs, so they are
refused, a group by its last register; the refusal says where the limit
was measured, and on an arch that was not, that it was
measured on sm_100a, sm_103a and sm_120a: `urSays`), beside a button for the zero register, the
field's all-ones value (RZ, URZ, PT, UPT, as the decoder spells it), which
keeps the number it replaced: on and off again gives it back, also after
the field closes and opens again on that operand, and across a type change
(R7, RZ, then UR: URZ off gives UR7; `zeroMemo`, per page, operand and
register part, whatever the file, by bank where the form has several, for the
page's life); a
value from the schema's table (S2R's special registers, a name nvdisasm
cannot print left out, and nothing picked where the operand's text is none
of them, over the names the slot's kind takes; a list's ↑ ↓ only step it,
and a pick with the
pointer or Enter sets it, also after a ↓ that changed nothing (macOS opens
the menu on ↓); a letter names the zero register only as the
decoder spells it, so RT or PZ is no register); an immediate, a whole number (0x10, 16, -0x8)
within its field's width and sign (where the schema does not say whether
it is signed, only 0 to half the field, which both readings print alike); a float immediate, a plain number that
is a value of its field's format exactly (`floatFormat`, `floatFits`: 32
bits an f32, or an f64's high half where the schema says so, engine 21's
`double_hi`; 16 bits an f16, a bf16 where the head prints BF16): past the
range it would be INF ("B: 1e38 is past an f16's range (±65504)"), between
two values the assembler would round it ("0.1 is no f16 value: the nearest
are 0.0999755859375 and 0.10003662109375"), and both are refused; the typed
decimal is read before JS rounds it, so one past a double's range is past
the format's, and a nonzero one too small for a double (1e-400, which JS
reads as 0) is refused rather than set as 0, and one with more digits than
a double holds is judged as typed (`spellsExactly`: the value itself, or the
value rounded to the digits typed, as nvdisasm prints one; FRND.F16's
1.0000000000000001 is no f16 value, though JS reads it as 1). The
text around them stays as it is: a sign, `|abs|`, `.reuse`, a width, an
address's brackets (the chips own an operand's modifiers). In an address
each register and offset is its own field (`desc[UR4][R2.64+-0x40]`: UR4,
R2 and -0x40). An offset the schema scales takes multiples of its scale
(`imm_scale`: -0x40 in a field scaled by 32 is -2, and 0x30 is refused;
one whose sign the schema leaves out is signed, as the decoder prints it,
except an operand of its own under 16 bits); a register the schema counts
from a base takes numbers from there (`value_offset`: where the field's 0
prints as UR1, an 8-bit field encodes UR1 to UR254 or URZ and a 6-bit one
UR1 to UR62 or URZ, and the editor stops sooner where silicon has fewer
URs, as for any UR);
and a register field whose all-ones value has no name (`???255`) has no zero
register to press. A register pair in a field with no zero register (`R2.64`
in a 64-bit address) stays text, and a pair counted from a base starts at
the first multiple of its alignment from there (`UR2, UR4, … UR78`). Where
two operands print a register from one window, counted from different
offsets (`lockstep`: UGETNEXTWORKID_13CA's `[UR2], [UR3]`, SYNCS_13B2's UR n
and UR n+2, LDGSTS_1DAE's UR n and the UR n+1 of its desc form, the tmem and
idesc URs of the UTC*MMA forms), setting one
sets the other to match, so the line stays one the assembler writes. The
hint says so ("A moves with it"), and a value the other cannot take is
refused with why ("B: UR8 would set A to UR7, because they share a field,
and UR7 cannot start a 64-bit UR operand …"). Where either is a pair with no
zero register, the other is a placeholder, or the other's address may have
left its URZ out (`[0x2], URZ`), that register stays text, and a set that
reaches it is refused. An operand with nothing else to set shows "B shares
its field with A: flip its bits in the Encoding card". A register number
that would put the other at all ones is refused with that sentence too
(UR62 in sm_90a's 6-bit window, which makes desc's UR n+1 print as URZ),
because the assembler refuses the line the decoder prints there. An inline
line is set as typed, because KernelScope's build judges it. Any other
scale, offset or table stays text (`fixed`). A
table that leaves the all-ones value unnamed only under a condition
(`value_table_when`) keeps the zero register: QSPC_19AA's R on sm_100a
and sm_103a prints all ones as `???255` while bit 90 is set (one
of the two encodings of `.E`) and as RZ otherwise, and the assembler writes
RZ only where it prints as RZ.
nvdisasm prints no zero offset, so a
form with one offset field and none printed has it there, at 0, before the
last bracket (`[R2.U32+UR2]`, `[R4]`); at 0 it prints nothing. An address
may leave out a register at RZ or URZ too (`[UR16+0x80]` of LDL_1983, which
has an R field). Where the page's word holds all ones in a register field and the text
prints fewer registers than the form has, the field asks for that word's
text with those fields at 0 (`leftOutText`, `/api/decode_batch`:
`[R0+UR16+0x80]`), and opens over it: the left-out register has its box
where it prints, at RZ, with the suffix the decoder puts there. Set, it is
the operand's text as any other part; left at RZ, the text leaves it out
again (`spellParts`). A field counted from a base has no register 0 to
put back, so it opens no box, and a text that prints a value with no name
(`???255`) opens none at all. The field opens at once over the printed parts, and
again over the rest when the answer comes, with
the focus where it was, unless the reader has begun. A `__sass__`
line that KernelScope opened, a page with no word, and a word that prints
the operand otherwise (but for a zero register or offset that either spells) keep
the printed parts. Enter or a click elsewhere (the focus
leaving the field, the frame's too in an embed) sets them once each checks
(`checkPart`, `commitParts`). A click elsewhere sets them at its press,
before any click handler runs, and the page is drawn once the click has
landed (`redrawPending`): the field stays where it stood until then, so
the element pressed is still there, a click on another operand sets this
one and opens that one, a chip of the operand's own applies to the value
just typed, and Copy and Copy bits read the line at their click (Copy bits
says "building the bits…" while a changed line's word is not built yet). A
pick that redraws the page sets an open field first (`flushEdit`). A field
nobody changed closes as it was, a blank or unknown one (`?`, `<C>`) too,
and blocks nothing. A value that does not
fit is refused with why under the field, which stays open until it fits or
Esc; a redraw meanwhile opens it again on the new sentence with what was
typed and why (`reopenEdit`: the values where the operand kept its kind,
the refusal, which quotes them, either way) (`A: R300 is past its 8-bit field (R0 to R254, or RZ)`, `R255 is RZ to
the assembler: press RZ`); nothing is clamped, rounded or respelled. Esc
leaves the operand as it was; in an embed whose host holds the focus, a
click back in the field first. The hint under the field explains it, and
a register the text leaves out has its own hover; the token's hover is off while it is open. What names no field (a binder, a scratch register, an inline
placeholder, a value outside the table that has a modifier or whose table has
no name the slot can hold, a text holding more registers of
a kind than the form has fields, a field the atlas document marks `fixed`) is not
edited: the click says why, and the Encoding card's bits remain. A slot
holding a placeholder starts from the form's own spelling with every value
empty, the reader's to pick. Where the slot takes more than one kind across
the instruction's forms (`slotKinds`, in a fixed order: R, UR, P, UP, imm,
fimm, then the rest by name; named by engine 24's `kind_short`), a list in
the field, where a lone register's bank is (else first), changes its type.
A pick (or ↑ ↓ and Enter) moves to a form with that kind there and opens
the field again there; ↑ ↓ and a click elsewhere move it without opening
it again, so the click's own target keeps the focus. The move stays on the
head on screen (`retype`: the kind is pinned as the Operands card pins one,
the head kept; in "all encodings" the forms that only declare the head
count too, and the head there is a hypothesis, as anywhere else: IMAD.U32's
B to UR). Every kind pick (this list, the slot popover, the Operands card)
is decided by drawing it (`kindTrial`): the candidate state goes through
the same `derive` the page draws with (the modifier pins, the other kind
pins, the PTX pin and its mode, the sizing, Show All Paths), and the page
is put back. A pick that leaves no combination in view whose form holds
the kind there is refused, naming what stands in the way, in this order:
a modifier pin Show All Paths holds (a popover or card pick; without it the
modifier pins give way, as before), another kind ("B: IMAD has no form with
UR there beside C = UR: it stands in the way"), the PTX pin ("B: IMAD.U32
has no form with UR there beside the PTX pin cvt.f32.bf16": the form that
declares B = UR on IMAD.U32 is no head that PTX becomes), a sizing that
leaves the declared forms out ("the “corpus only” sizing (only a declared
form has it)"). Those that each alone let it land are all named ("either
stands"); else the fewest from the front that do together ("they stand");
else the head's own modifiers ("B: IMAD.IADD.U32 has no form with R there:
.IADD stands in the way"). It never silently changes the head, its width or
meaning (LDG.E.U8.CONSTANT's A to [R] does not become LDG.E). It keeps
the register number where the new kind's field holds it (`carryReg`: R6
to UR6, RZ to URZ; R100 stays behind, past the URs silicon has, and so
does anything bound for an immediate or an address). With a read line, a
slot that carries nothing is the reader's to fill (a placeholder: the
line's old operand is never read loosely as the new kind, so the line
does not pass for finished). It lists only the kinds the document's forms
have, so it never reaches a form that does not exist. In the slot popover
and the Operands card a refused kind is greyed, its tip is the refusal, and
a click on it pins nothing. (`kindPinWhy` states the forms-only answer; the
tests hold `kindTrial` to it wherever the forms are all there is.) A type
pick is a move
like a Modifiers pick: Esc in the field that opens again does not undo it,
and Reset takes it back, as it takes back any pick. The guard is a list (`guardChoices`): none,
`@P0` to `@P6`, `@!P0` to `@!PT` (never runs), in the form's guard file
(`guard`, engine 24: P, or UP for a uniform instruction's), and an inline
line's scratch guard kept as it is; a pick sets it, and so does a click
elsewhere after ↑ ↓ (`@PT` is always true, so it is no guard). Picking what already shows
records nothing. Native selects read at the atlas's body text + 2 px.

An edit is per slot, and the guard's is apart (`edits`, `guardEdit`). It
stands under the operand-modifier choices: with a read line, `composed()`
lays the edits on the host's line (`layerEdits`: an edited slot takes the
typed text, a slot the line left out is added, the guard replaced) before
`hostChosen` respells it, so `composeLine` keeps its host contract
(`{context, guard, written, slots}`) and carries a typed operand like a
written one. Without a read line the sentence shows the typed text
(`editText`; one the current form's slot does not take waits, and says
so), and the copy takes it through InlineCopy's `pick.edited` and
`pick.guard` (a typed optional operand is printed). The modifier values a
typed operand prints become the chips' choices (`splitEdit`): `-R5.reuse`
turns on −x and `.reuse`, and a chip turned back off takes the modifier out
again. So the sentence, the copy bar, the host's line (`state.line`) and
the word all follow an edit. The reset (and Esc) and any new page (a
host `open`, another instruction, a route) drop the edits; they do not
ride the hash but as the word (`ic:`, on the viewer's page).

**The word.** The Encoding card holds a concrete 128-bit word for the line
on screen (`wordNow`), from the first of: the line assembled
(`POST /api/assemble`) when every operand is concrete (no binder, scratch
register, placeholder, `desc[AUTO]` or `???`, `concreteLine`) and the
assembler routes it to the form on screen; else the builder's word for the
current combination (`POST /api/modcombo_synth`, oracle off, as "ask
nvdisasm" builds one) with the operand-modifier writes laid on it as the
lab lays them (`layWrites`: `applyIcWrites`, then a legal stall); else the
form's certified witness with the same writes. A line that is refused has
no word at all, neither its own bytes nor another word in their place, and
Copy bits (the card's and the copy's) is disabled: a guard of the
assembler's own, the assembler's `ur_range` advisory (a UR past the
registers silicon has), or a UR group whose last register is past them
(`urOverrun`: the advisory reads a group's first register only, so
UIMAD.WIDE.U32.X's `UR79` pair, UR79 and UR80, reads as encodable there;
the page's check refuses it too, class `UrRange`). With no read line the line
is the sentence as the copy takes it (the print's sentinels, an optional
operand only when typed), so on the viewer's page the word is almost
always assembled; a KernelScope line with binders gets the builder's word.
A studio's preview keeps the builder for people who sign in: its door
refuses a visitor with the code `preview_sign_in`, so there the card says
that the word is "not part of the preview" (or shows the form's certified
witness, where the viewer serves one), never the refusal's status, and the
atlas asks the builder no more on that page.
The card names the source under the strip ("assembled from the line",
"built for IADD3.X", "the form's certified witness"). Words are cached per
source (arch, form, line, modifiers, writes), and only a drawn card asks
for one.

**Flipping a bit.** A click on a bit flips it in the word and decodes the
new word beside the old (`POST /api/decode_batch`, our decoder). If it
decodes, both are read with their bytes (`/api/atlas_resolve?ic=`, the
bytes choose the form, as a read line with bytes is read) and the atlas
follows the new one (`landFlip`): its head and form, and the operands and
guard it prints differently take its text (`slotsDiff`); with no read line
every operand does, so the sentence is what the bits print. With a read
line the rest stay as the host wrote them (binders included), so the
host's line follows only where the bits moved it; a flip that changes the
mnemonic carries the read line to the new one. On the same instruction
the flip lands in place and the Modifiers card keeps its view; on another
it navigates and lands there. The flipped word stands while nothing else
changes (`flip.key`, `baseKey`), ringed bits mark where it differs from
the word the flips started from, and the card prints what it decodes to,
or "prints the same" (a control bit). If the new word decodes to nothing,
the card says so ("no instruction of sm_103a has these bits") and the
atlas stays; "flip it back" (or a click on the bit again) returns. The
last flip undoes ("↶ undo": every pick, the edits and the word from
before it). Bits flipped in the control word ride the copy as its span
(`{S3 Y W- R- B-}`, InlineCopy's `control`), where the grammar allows one.

**The lab's word.** Bits set elsewhere (the Encoding lab, an address's
`ic:`) land the same way (`landWord`): decoded beside the word on screen, or
alone where there is none yet, then read and followed, with the same undo.
A word the page already shows lands nothing; one still being built is
waited for first, since it may turn out to be the same. Bits no reader set
(`untouched`) leave a line that has no word as it is. A word that decodes to
nothing keeps the variant it was set on, and the card names no field of
another one. Where the atlas has no combination with the head that a word
prints, the sentence shows the nearest one, as after a flip.

**Copy bits.** "❐ Copy bits" in the card's header copies the word as
`0x` and 32 lowercase hex digits, bit 127 first: what the lab's hex box
shows and its ⧉ copies, and what `parseHexBlob` reads, fail-closed, as
one big-endian number (a 32-digit `0x` literal is never taken for
nvdisasm's lo||hi pair), so Decode, X-ray and the lab's hex box
all take it as it is. It says "✓ Copied" like the copy bar, and is
disabled, saying why, until there is a word.

## Operands the print leaves out

nvdisasm leaves an optional operand out in one of two ways, and the schema
says which (the operand's `emit_when`, a conjunction of clauses, and
`emit`). Engine 24 gives each optional operand `hidden` (`_operand_hidden`),
from the schema alone:

- **By value** (`{by: "value", value, code}`): its own field decides. A
  carry-out printed only when it is not PT (`self != 7`: IMAD.WIDE.U32's and
  LEA's Pd, LOP3's P) holds PT exactly when it is not printed. Presence is
  read as the decoder reads it (`decoder.rs` `operand_renders`): with
  `emit_when`, that list is the whole rule and `emit` is not read (sm_89's
  IADD3.X prints its Ps for all 16 codes though the schema also says
  `nonsentinel`); without it, `emit: nonsentinel` is the field all ones (PT,
  RZ; `!PT` for a 4-bit predicate, whose bit 3 is its `!`) and `nonzero` is
  0. A code the schema's table does not name (LDG's 4-bit predicate, code 0)
  has `value: null`.
- **By modifier** (`{by: "modifier", when, value}`): a modifier decides.
  IMAD's, UIMAD's, IADD3's and LEA's carry-ins print only with `.X`,
  ISETP's second source only with `.EX`. Without it nvdisasm prints the
  same line whatever the field holds, so the print says nothing of it;
  `value` is what the assembler writes there, the schema's `absent_fill`
  (IMAD: 15 in bits 87-90, `!PT`), null where the schema has none (ISETP's
  Ps2, LEA.HI's Ps). Each clause of `when` reads the field of one
  instruction carrier: `print` lists the tokens whose choice satisfies it,
  `hide` those whose choice does not, `bare` whether its choice with no
  token does. Where its own value leaves it out as well, `self` holds that
  rule, and it decides under a head whose modifier prints the operand:
  B2R's Pd prints only with `.RESULT`, and then only when it is not PT.
- Anything else (another operand's field, several carriers, a forced
  print) is `by: "other"`, with the fill's value where there is one.

A clause on the operand's field with its cNOT bit packed as bit 3 (HFMA2's
Pd `[87,3]+[90,1] != 7`, BRA's `[87,4] != 7`) reads the operand's own
value, as the decoder spells a 4-bit predicate (7 = PT; 15 = !PT prints).
The fill is read as the assembler reads it (`fill.rs`): the first entry
whose `when` holds on the finished word is written, and none that holds
writes none. An unconditional one is `value`. One that depends on the word
is `fills` (`[{value, when}]` in that order, each clause as `when`'s, null
where no one carrier holds its field), with `value` null. The page takes
the first entry the head's tokens satisfy (`fillOf`): HFMA2's Pd holds P0
without `.RELU` and PT with it. Where no entry holds, or a clause cannot be
settled from the head, the page shows `?`.

The page (`hiddenOf`, with the head's tokens) shows an operand the line
leaves out greyed, as what its field holds (`!PT`, `PT`, `!UPT`), or `?`
where the schema does not say. It never shows a register it made up (it
showed `P1`). No guard is a guard field at PT, so the sentence shows
`@PT`; a uniform instruction's is `@UPT`, since the form's `guard` (engine
24) names the guard's register file, and the guard list offers that file.
In the editor, the value the field holds is a no-op: nothing is recorded
and the operand stays out. By value, another value prints it (LEA's Pd =
P0). By modifier, another value is refused, and the refusal names the
modifier: "Ps: UIMAD prints Ps only with .X, and holds !UPT without it:
pick .X (Carry) to set it". It never becomes a "left out: Ps = UPT" line.
The copy's note lists these operands: "not printed: Ps = !PT (printed only
with .X)".

Evidence (sm_120a, nvdisasm, 2026-09-30). Each line was built by
`sass_assemble`, the operand's field swept over every value (its 3-bit
index, and its NOT bit where it has one), and every word read back through
`nvdisasm_cache.decode_ics_batch`:

| operand | line (the word at the assembler's value) | bits | nvdisasm, over the sweep | assembler |
|---|---|---|---|---|
| IMAD Ps, no .X | `IMAD R2, R4, R6, R8` (`0x000fc200078e02080000000604027224`) | 87-90 | the same line for all 16 | 15 = !PT |
| IMAD.X Ps | `IMAD.X R2, R4, R6, R8, P0` | 87-90 | each value, `P0` to `!PT` | |
| UIMAD Ps, no .X | `UIMAD UR2, UR4, UR6, UR8` (`0x000fc2000f8e020800000006040272a4`) | 87-90 | the same line for all 16 | 15 = !UPT |
| IADD3 Ps, Ps2, no .X | `IADD3 R2, PT, PT, R4, R6, R8` (`0x000fc20007ffe0080000000604027210`) | 87-90, 77-80 | the same line for all 16 | 15, 15 |
| LEA Ps, UIADD3 Ps, no .X | `LEA R2, R4, R6, 0x2`, `UIADD3 UR2, UPT, UPT, UR4, UR6, UR8` | 87-90 | the same line for all 16 | 15 |
| ISETP Ps2, no .EX | `ISETP.GE.AND P0, PT, R4, R6, PT` (`0x000fc20003f06270000000060400720c`) | 68-71 | the same line for all 16 | 7 = PT, no fill in the schema |
| IMAD.WIDE.U32 Pd, LEA Pd, LOP3 P, UIADD3 Pd | `IMAD.WIDE.U32 R2, R4, R6, R8` (`0x000fc200078e00080000000604027225`) | 81-83 | printed for 0-6 (`P0`…), left out at 7 only | 7 = PT |
| IADD3 Pd, Pd2 | `IADD3 R2, PT, PT, R4, R6, R8` | 81-83, 84-86 | printed for all 8, `PT` too | 7 |
| guard | `IMAD …`, `UIMAD …` | 12-15 | `@P0` … `@!PT`; none printed at 7 only | 7 = PT |

| B2R Pd, .RESULT (sm_120a) | `B2R.RESULT R1, P0` (`0x000fc20000004000000000000001731c`) | 81-83 | printed for 0-6, `B2R.RESULT R1` at 7 = PT | |
| B2R Pd, no .RESULT | `B2R R1, 0x0` | 81-83 | the same line for all 8 | |
| MOV's third operand (sm_120a) | `MOV R1, UR2, 0x0` (`0x000fc200080000000000000200017c02`) | 72-75 | printed for 0-14, `MOV R1, UR2` at 15; with .64, left out for all 16 | |
| CCTL's immediate (sm_100a) | `CCTL.RML2 [R1+0x2], 0x1`, bits 87-90 = 11 | 73-75 | printed for 1-7, left out at 0; with 87-90 = 1, left out for all 8 | |
| IADD3.X Ps (sm_89, a 4-bit field) | `IADD3.X R1, P2, P3, R4, c[0x5][0x18], R6, P0, !PT` | 87-90 | printed for all 16, `PT` and `!PT` too; none without .X | |
| HFMA2 Pd, no .RELU (sm_120a, sm_100a, sm_89) | `HFMA2 R1, R2, R3, R4`, as assembled (`0x000fc200000000040000000302017231`) | 87-90 | the word holds 0 = P0 (the conditional fill); Pd not printed | 0 = P0 |
| HFMA2.RELU Pd | `HFMA2.RELU R1, R2, R3, R4` (`0x000fc200038080040000000302017231`) | 87-90 | the word holds 7 = PT; Pd not printed | 7 = PT |
| BRA.DIV's predicate (sm_89, sm_120a) | `BRA.DIV P0, …` | 87-90 | printed for 0-6 and 8-15 (`!PT` too), left out at 7 only | |
| FMNMX.IS_A P (sm_90a, `emit: nonzero` beside its `emit_when`) | `FMNMX.IS_A R1, P0, R3, R4, P5` (`0x000fc200028000020000000403017209`) | 66-68 | printed for all 8, `P0` too; none without .IS_A | |

ptxas writes the same (nvcc -arch=sm_120a, a test kernel): 15 in bits
87-90 of every IMAD, IMAD.WIDE and IADD without .X, and 7 in ISETP's 68-71.
ISETP's Ps2 still shows `?`: the schema has no fill for it, and the page
does not infer one.

## Serving and caching

`viewer/server/atlas.py` resolves every input through the family that owns
it, so the atlas never reads evidence another endpoint would refuse: the
attestation and legality (fail-closed on staleness), witnesses, per-arch
assets, the arch's `rw_synth`. One `Inputs` per arch is cached, keyed by the
schema sha and each input's identity; documents are cached per (arch, schema
sha, mnemonic). A cold sm_103a load is about 3 s; a document builds in
milliseconds to a few seconds (F2I's joint tables are the slowest). A cold
build takes one heavy slot; one arch builds its inputs once at a time, and
no lock is held across a build that another arch's request needs.

## Checks

- `test_isa_atlas.py`: alignment, attribution, operand spelling and
  register counting units; on the committed sm_103a schema with register
  readings, every mnemonic builds, every seen path spells its head, and named
  facts hold (IMAD's four axes, F2FP To before From, no directive among the
  oracle links, no predicate run, SUST writes nothing, FFMA2's pair sources
  read two registers and one as `.F32`, R2P/P2R move all seven predicates,
  F2FP 1598's declared picks land on the heads the corpus printed, IMAD's
  plain head lists all 16 of its oracle lowerings and every corpus link the
  artifact records), the corpus link cap and its count, operand modifier
  choices carry their bits and `.reuse` sets raw yield 1, I2F's half and
  byte selects fit only 16- and 8-bit sources, every operand clash is two
  printing choices that write a shared bit differently, the control
  sub-fields sit at `sass_sched.api`'s shifts, and the scheduler facts hold
  for FFMA, LDG, STG and MEMBAR's heads. The facts are found by what they
  are, not by variant key, so they hold on a rebuilt tree; a pin on one
  form of the committed tree (CCTL 831/832, F2FP 1598) skips, saying so,
  where the tree lacks it. Each listed form reads back its declared set from
  the listing and the seen heads' `decl_forms`, and every `declared_loose`
  pair is one no placed combination of its form holds (`LoosePairs` checks
  `_loose_pairs` exactly on built columns and picks).
  `ISA_ATLAS_TEST_SCHEMAS=<schema root>` runs them
  against another tree. `SharedBits` checks `joint` and `pairs` on carriers
  built in the test.
- `test_api_atlas.py`: routes, errors, cache reuse, gated sibling
  attestations, a cold build holding no lock another request needs;
  `/api/atlas_resolve`'s refusals and its answer (`AtlasResolveContract`).
- `test_isa_atlas.py` `Resolve`: the design's twenty lines (found by
  slot kind, never by variant key), and every seen head on each SM of the
  tree, spelled with its busiest form's sample, reads back `exact`, and
  with its head's tokens reversed `reordered`; an exact answer has every
  slot fitting fully. A form whose own sample prints more operands than it
  has slots cannot give an exact line: every such form, not only a head's
  busiest, is counted as `unfit`, at most 1 % of the SM's forms. A loose
  operand is named and never exact (UP0 in ISETP's Pd, a bracketed
  register where the print is bare, a register in DEPBAR's scoreboard
  slot); one shaped like the form's own print (`???`, an address printed
  without its descriptor prefix, with or without an offset) is exact.
- `js_inline_copy.mjs`: copy as inline SASS on synthetic documents
  (binders, scratch and its group names, as written, refusals and their
  codes, forms whose print does not fit their slots, operands wider than a
  binder, scratch or a uniform register, spans, a line's host operands,
  operands and a guard the reader typed with no host line).
  `js_atlas_embed.mjs`: the embed bridge on a fake frame (who is
  heard, what is answered, in which order, under which request id, and
  `prefs` both ways).
- `js_atlas_logic.mjs` (run by `test_isa_atlas.py` when node is
  installed): the renderer's pure helpers (the longest count text up to a
  bound (`widestN`), register naming, widths and width
  ranges, operand spelling with modifiers and its round trip, bit writes,
  shared PTX prefixes, number formats, the hover grace with a fake clock,
  the bridge's filter, pick, order and row alignment, what a highlight
  lights from either side, a head's focus and its caps, the bridge's
  arrow keys, how a link's focus lands (`bridgeRoute`), text fitting, what the reset goes back to and
  how (`resetBase`, `resetToBase`), the Modifiers card's ribbon widths and node
  order per mode and its crossings as drawn (none into and out of a
  value, straight data, a forced crossing), the default view and one pin
  away, Remove All's reach (modifier pins only), the orthogonality test, what a hovered value can print
  with and the values its lit paths hold, Show All Paths' open values and
  the pins that rule one out, `pin()` refusing one (off, the older pin
  giving way) and a hidden hypothesis judged among the declared ones, and
  where the setting is kept, remembered choices, full encoding control's pieces: a word and its
  hex both ways, the lab's writes and a legal stall, what assembles as it
  stands, an operand's parts (register fields and their groups, the
  silicon UR limit, a value table, an address, immediates and their
  signedness, a float's format) and the guard's list, each refusal with
  its control, the copy's toggle and raw bits, edits layered on a host's
  line through `composeLine`, what a flip changed, a typed operand's
  modifiers, and on a stub page the edits in the line, the copy and the
  word's source, a flipped word held until anything changes), and "Jump to…" in the embed on a stub page
  (the host's line stays, its operand kinds and form ride the jump on its
  own mnemonic, `reset` goes back, errors, an open, a newer jump or any
  move overtaking a slow one, every pick and a new page overtaking it in
  the embed and on the viewer's page, with the control that it lands when
  nothing moved, the standalone page's jump still reads, a card's fold in
  the embed among the moves), the embed's card order, stored folds and the
  section under the bar, and when its PTX bridge opens on shared lines by
  itself (`ptxFallback`, on a stub: a head in view that lowers, nothing on
  shared lines either, the reader's mode, a pin, the viewer's own page).
- `js_atlas_shell_logic.mjs` (also run by `test_isa_atlas.py`): the viewer around it, on the real
  `app.js` functions: the lab hand-over (request shape, `applyIcWrites`
  against `modcombo._write` vectors, extra tokens, stale replies dropped,
  failures fall back), the detail mode under blocked storage, the atlas's
  hash parts (the bridge's `p:`/`h:` too), the Instruction Atlas tab, and the lab's section order,
  and the atlas's own word (`ic`) opening the lab as it is.
- `test_viewer_playground_ui.py`, `test_viewer_f2fp_ui.py`
  (Playwright, fixture data): the Encoding lab in a browser; their fixtures
  choose the lab, since the atlas is the default page.
- `test_atlas_embed_ui.py` (Playwright, one recorded document:
  `fixtures/atlas_embed_sm_120a_LDCU.json`): the embed's page in a browser,
  every card in one column in its order and open, no provenance, folds from
  the title and the header (not its controls) remembered across a reload
  and working with blocked storage, the section bar's jumps and its lit
  chip, the PTX bridge on LDCU.64 opening on shared lines with the sentence
  and a PTX pinned there, full screen deciding the fallback at its own
  threshold, no window listener left after `destroy()`, every chip of the
  bar showing at 420 and 560 px and the last one lit at the page's end,
  Every instruction leading the bar (its words at 720 px, its icon alone at
  420, a click and `m` opening the map; the viewer's own page, where it
  leads the title, the control), Top lit on a page drawn while hidden once it
  shows, the reset (in a host's frame on a row: none for the row as read,
  "Reset to row" right after the tier after a pick, wrapping with it, a
  click from the keyboard and Esc back to the row with the host told
  `changed: false` and the focus on the sentence; a PTX pin that leaves
  the line moving nothing, the reset in the bar; a flip that decodes to
  nothing showing it; with no line, in the section bar's one row at
  420 px and the viewer's title row; a typed line's "Reset to line",
  disabled until a pick), Jump to… and the lab on the timing's line (at 900 px one line with
  the pipe and the latency; at 420 beside the pipe, the latency below; the
  viewer's page at 1440 one line, the SM strip beside the title), the
  viewer's title keeping Every instruction's words unless they cost it a
  line, a
  pin on shared lines ending with its instruction, folded cards drawing
  nothing until they open, Remove All taking every modifier pin and leaving
  the operand kind's chip (one chip's × the control), and the Modifiers card's switches on its title
  line where they fit and under it, right-aligned, where they do not (1920 px,
  1100 px and the 433 and 420 px pane, by frequency and in full screen), and the same
  with a pin or without across the widths where it splits, no counts
  clipped when an operand kind changes what they reach, and a
  hovered value or ribbon showing the values on its paths in white (dark)
  or the strongest text (light), greying the value's strangers only, and
  Show All Paths on the viewer's page (off by default and remembered, every
  path drawn, a ruled-out value's hover and dead click, an allowed one
  pinning, the sentence's menu greying a ruled-out value and keeping the
  pins on its click, a grid cell off the pins likewise, with the page's off
  as the control) and in the embed
  (on, its host's to keep, its hover's tip in the
  atlas's colours though the tip lives outside `.atlas`); the viewer's own
  page is the control each time.

Bump `ENGINE_VERSION` in `isa_atlas.py` when what a document says changes.

## Engine versions

A document's `engine` says which of these it follows.

| engine | date | what changed |
|---|---|---|
| 13 | 2026-09-29 | Engine 12, and: a warp MMA carries `timing.mma_in` from `resolve.mma_in` (the issue distance from a fixed-latency producer to each source register, as the law's own walk gives it: HMMA.16816.F32 A0 6 cy CONFIRMED, A1–A2 6 inferred, A3 1 measured), shown in its result's hover. |
| 25 | 2026-11-23 | Engine 24, and: an operand or sub-operand that was `fixed` for a scale, an offset or a register table now carries how the editor types it (`_field_edit`): `scale` (an immediate's `imm_scale`), `base` (a register's `value_offset`, the register its 0 prints as) and `nozero` (a register field whose all-ones value the table leaves unnamed, `???255`, under no condition). A register table that names each value as it prints anyway (in a field with no offset), and the all-ones value only under `value_table_when`, gives no key. Any other scale, offset or table stays `fixed`, and so does a scaled or offset operand that has its own table, or whose window another operand reads otherwise (HFMA2_0A31's two scaled immediates on sm_80 and sm_89). A register field that another operand prints from the same window, counted from another offset, carries `lockstep` (`op`, that operand's index, and `delta`, its offset less this one's), and the editor sets both or says why it cannot, except on an inline line, which it sets as typed. A `lockstep` register that prints only under one bit of the word (LDGSTS_1DAE's desc bank from sm_90a on, which its direct form leaves out) carries that bit and its value in `when`. A scaled immediate whose sign the schema leaves out carries `signed` as the decoder prints it, and an optional operand's hidden register value is spelled with its field's offset. |
| 24 | 2026-09-30 | Engine 23, and: an optional operand carries `hidden` (`_operand_hidden`: left out by its own value, by a modifier's tokens (with `self` where its own value leaves it out too), or by another field, with the value its field holds then, from the schema's `emit_when`, `emit` and `absent_fill`, read as the decoder reads presence and the assembler its fills (`fills` where the fill depends on the word); see [Operands the print leaves out](#operands-the-print-leaves-out)) and `kind_short` (the glossary's short kind name); a form carries `guard`, its guard's register file (P, or UP for a uniform instruction's). |
| 23 | 2026-09-30 | Engine 22, and: a document carries `ur_silicon` ({max, measured_on}: the uniform registers silicon has, from the assembler's measured `_UR_SILICON_MAX`), so the page's editor bounds a UR by it; `/api/assemble` passes the assembler's `ur_range` advisory through, and the page reads it as a refusal ("refused", class `UrRange`), as `atlas_compose_sweep` does. |
| 22 | 2026-09-30 | Engine 21, and: `donor_status` reaches every field an unchanged instruction took from its donor, at any depth (`_with_donor`: a predicate result, a control row), from the same structure built for the donor arch; the page tags a nested one too. |
| 21 | 2026-09-30 | Engine 20, and: a float immediate carries `double_hi` (the schema's `fi_double_hi_when` read against the form's opcode: DADD's is an f64's high 32 bits; a clause on another field is not told, and the operand is `fixed`), so the page checks a typed float against its field's format. |
| 20 | 2026-09-30 | Engine 19, and: an instruction unchanged against a donor arch (the resolver's `identical`, timing/identical.json) carries, on each field the donor gave, `donor_status`: the donor's own status for it. The page shows such a number only where the donor measured it (tagged "identical to sm_103a, instruction unchanged"), and nothing where the donor drew it or the status is missing. |
| 19 | 2026-09-30 | Engine 18, and: an operand carries what the page's editor sets, from the schema operand (`_operand_edit`): `values` (a value table, `[code, name]`), `signed` (an immediate's `imm_signed`, null where unsaid), `subs` (a composite's sub-operands, kind, bits and signed, one per field) and `fixed` (a scaled or offset value, left to the Encoding card's bits). |
| 18 | 2026-09-30 | Engine 17, and: a result from the memory hierarchy with no load-level table (the engine's `_MEM_LEVELED` roots: LDL, LDC, ATOMG, RED, TEX, ...) carries `release.level`, the one level its own law record names ("L1 hit", "an L2 round trip"; the release section's shared note is no entry's record), or `null` where it names none, and the page shows no latency then. |
| 17 | 2026-09-30 | Engine 16, and: the catalog entry (`pipe`) carries `peak_evidence` and `evidence_detail`, so the page's no-law fallback shows the catalog's peak only under the resolver's own gate (`_catalog_prov`: measured on this arch, `peak_evidence` measured or confirmed, not the seed hypothesis). |
| 16 | 2026-09-30 | Engine 15, and: a global load (the law's `LOAD_ROOTS`, LDG and LD) carries `timing.levels`, its result's release by the level that serves it (`resolve.load_level`: L1 is the form's release, an L1 hit; L2 and DRAM the load-level tables; an L1-bypassing form asked at L1 is L2's, `reason: l1_bypass`), so the header reads "Latency: L1 36 cy · L2 348 cy · DRAM 929 cy" rather than an L1 hit's 36 alone. |
| 15 | 2026-09-30 | Engine 14, and: the pipe chip shows the pipe catalog's `pipe_label` (`timing.pipe_label`, the resolver passing pipes.json through; `pipe.pipe_label` with no law): the parent pipe and the sub-pipes one instruction holds, `fma(heavy+lite)` for HFMA2 / HADD2 / HMUL2 / FFMA2, `fma(heavy|lite)` for FFMA, `fma(heavy)` for IMAD (the field KernelScope's pipe column reads). It used to show the resolver's `pipe`, the law rule's first unit, which read `fmaheavy` for HFMA2 and FFMA alike. The hover adds the sub-pipe evidence and the law's `units` + `mode` (the SM pipeline model's occupancy). Where the law routes the form to another pipe than the catalog's (`pipe_label.law_agrees` false), the chip shows the resolver's `pipe_label.shown`: the law's unit where it is measured and the label is not (`law_overrides`: sm_100a's 64-bit conversions xu over an undecided fp64, UMOV uniform over an inherited control), else the label (BRA / LDCU's NCU-measured control over the law's inferred cbu / misc; sm_103a UTMA* / UBLK* tensor, both measured, the law tma). Either way a tag (`timing law: cbu`, `pipe catalog: fp64`) and the hover name the other source and say they disagree. Since 2026-10-01 the chip writes the fma labels as KernelScope's pipe column does (`fma`, `fma-heavy`, `fma-lite`, `fma-dual`; display only, the hover keeps the catalog's label). |
| 14 | 2026-09-30 | Engine 13, and: the pipe chip's hover says where the pipe label comes from, in pipes.json's own words (`pipe_provenance.text`: measured on this arch, or ASSUMED from another arch, or verified on no arch), from the resolver's `pipe` field or, with no law, the catalog entry, which now carries `pipe_provenance`. The resolver's new status `assumed` reads "assumed, verified on no arch". |
| 12 | 2026-09-29 | Engine 11, and: a guard reader (the law's `predicate.guard_readers`: VOTE, BRA / EXIT's P operand, DSETP's chain predicate, VOTEU, LDGSTS's predicate operand) carries `timing.pred_read`: its predicate source is read at the guard distance (sm_120a 13 cy, `value64` 14 after a 64-bit producer), not the data read's `data` 5; Every value and status is `resolve.guard_read`'s (the rule KernelScope's pipeline view calls), asked for each predicate producer the law names: `by_producer` lists them (value, status, `reason` when drawn), the field gives the best 32-bit one and `value64` / `status64` the best 64-bit one, so a form nobody ran is `inferred` (LDGSTS.E.BYPASS: the value drawn). BRA.U (a head with a form that reads a uniform predicate operand) keeps its `pred_read` (its P operand) and carries `up_read` (the law's `upredicate.bra` 8 cy, `voteu` 2 after VOTEU), said in the guard read's hover since some of its rows have no UP. Other UP consumers (USEL, UIADD3.X, UISETP's chain source, PLOP3) show no UP read: a form's rw marks do not say which rows read a live UP. The hover names the producers it was measured after and those it is drawn after. The root's own `timing.pred_read` is inferred for LDGSTS (only some forms were run). The header shows "predicate operand 13 cy after its producer (guard)" |
| 11 | 2026-09-29 | Engine 10, and: a seen head whose forms write a uniform predicate on a fixed-latency op carries `upred_result` (`data`, `chain`, `bra`, `guard` from `resolve.upred_result`: UISETP's UP read as data 4 cy, as a guard 10); a control-flow root (BRA, WARPSYNC, BSSY, BSYNC, BREAK, CALL, RET) carries `timing.control` (the law's control rows: BRA taken 10 cy, not taken its own stall); `timing.bar_release` (a fixed op that also sets a scoreboard: when it frees it). |
| 10 | 2026-09-28 | Engine 9, and: a seen head whose forms write a predicate on a fixed-latency op carries `timing_heads[head].pred_result` (`pred_data`, `pred_guard` from `resolve.pred_result`: IADD3's carry-out 5 cy, 6 for a 64-bit head); `timing.fixed` says the result has no scoreboard. |
| 9 | 2026-09-28 | A document carries its timing (`timing`) from the one per-arch timing law, `sass-isa/timing/resolve.py`: pipe, cadence (cy/op/SMSP), peak (inst/SM/cy) and RAW latency within and across forwarding domains (cy), each with its status and source; a number nobody measured has none. The page shows no latency from `pipe.latency_cy`, which is ptxas's minimum spacing (IADD3 showed "3 cy"; silicon says 4, 5 across domains). `timing` is null in a tree without the law. |
| 8 | 2026-09-26 | Engine 7, and: an operand the schema elides (`emit: nonsentinel`, `nonzero`) with no field condition is `cond`, printed only when used, like a field condition: 39 schema operands (35 variants) on sm_103a and 299 (242) on sm_75 in `sass-isa/schemas` at the time. `atlas-resolve@1` answers carry the engine too. |
| 7 | 2026-09-26 | The bridge stops at a probe's first unguarded EXIT (`_oracle_source`), as PTX ↔ SASS's `oraclePairs` does, and counts a statement's instructions in the body only: 29 probe records on sm_90a through sm_120a (four on sm_103a) no longer pair a head with the kernel's `ret`. |
| 6 | 2026-09-26 | A seen head lists the forms that declare it (`decl_forms`); value pairs only unplaced picks hold are listed (`declared_loose`). |
| 5 | 2026-09-25 | A head's PTX links are every link its evidence holds; operand modifiers are choosable (`choices[].writes`, `sampled`, `joint`, `pairs`) and the control word says what it knows (two changes, each bumped 4 to 5). |
| 4 | 2026-09-25 | A broken carrier order counts once, not once per token pair. |
| 3 | 2026-09-25 | Declared picks keep print order; modifier-dependent widths (`by_mod`); fitting samples. |
| 2 | 2026-09-25 | Operands are classified as the sample spells them; a predicate is one bit. |
| 1 | 2026-09-25 | One document per SASS mnemonic. |

Two changes bumped 6 to 7 at once. The EXIT cut went live as 7, and the
`cond` change, which answered 7 only on development servers, became 8.

### Inline register context and automatic source edits

An embedded `open` may carry `inline: {used, bindings}` for a Source line.
`used` lists register and binding tokens in the block. `bindings` holds each name
and its known width in 32-bit registers, or a null width when the binder omits it.
This context enables virtual register fields only for an inline Source origin.
Compiled rows keep their physical register controls. Untouched tokens keep their
original spelling, and choices put used registers before fitting fresh classes.

The host may add `autoApply: {on, enabled, acting}` to `acts`. KernelScope keeps
`on` and `enabled` false, ignores stored true values and exposes no checkbox.
Only Apply to line writes Source. The dormant protocol supports automatic edits
for an inline Source line. `acting` is true when the current exact line uses automatic
edits, false for declined lines and unapplied drafts, or null while its original
reading is unknown. The frame swaps Reset for Undo when `acting` is true. While
it is null, the fixed reset slot stays blank and the host sends no Undo action.
`undo` returns as an ordinary host act; `auto-apply` is not offered or accepted.
The host owns the Source model and its undo stack.
