# Viewer pages reference

What each page beyond the Instruction Atlas page does, the contracts it keeps and the tests that pin
it. The Instruction Atlas page (the atlas and the Encoding Lab) has its own doc, [../../docs/ISA_ATLAS.md](../../docs/ISA_ATLAS.md);
navigation and the Encoding lab are in [FRONTEND.md](FRONTEND.md). Grep this file by page.
Paths: page code is in `viewer/`, and `tools/` means `sass-isa/tools/`. A test named without a folder
is one of the viewer's tests (`.mjs` ones run under `node`).

## Corpus Search

Server: `server/search.py:api_search` (ranked and paged in Rust by the packed helper, else ripgrep).
Page: `app/corpus.js` (form, patterns, highlights), `app/results.js` (cards, examples, facets,
landing), `app/kernel.js` (the visualizer).

`GET /api/search` parameters:

- `q` a regex over every corpus SASS instruction; `q2` a next-instruction regex (a pair search);
  `arch` the Selected SM scope (omitted only for the explicit All SMs scope, which fans out over
  the per-arch indexes and returns a per-arch tally).
- `file=`, `dir=`: regexes over the cubin file name and its source directory. They need `arch`;
  the server turns them into a kernel-id allow-list the helper applies before totals. An empty
  `q` with a name filter is a name-only listing (`name_only: true`, biggest kernels first, no
  example lines). `/api/corpus_names?arch=` feeds their autocomplete.
- Examples are `[addr, text, ic]`; `ctrl=0` skips control-word recovery (the page's "control
  words" toggle). `context=1..3` adds N neighbours on each side: rows become
  `[addr, text, ic, is_match]`, touching windows merge.
- PTX, source, dependency and stall filters; answers are TTL-memoized (`cached: true`).

Page rules:

- A kernel is its SM and its id: caches, expanded cards and element ids key on both (`kernelKey`,
  `kernelBodyId`; cards carry `data-kid` and `data-arch`), and a kernel loads on its own SM.
- A line shows guard, head and operands in columns aligned per card (`exampleColumns`). Matches
  are found on the whole line (`searchMatchRanges`) with the query compiled as a JS `RegExp` with
  the `u` flag; a pattern JS cannot compile, or would read differently from Rust (`\A`, `\z`,
  `\pL`), stays unmarked rather than marked wrong. The visualizer's `highlightMatch` does the same.
- The control word is a small cell (`ctrlCellHtml`): stall count and meter, `y` for yield,
  `↑n`/`↓n` for the scoreboards set, six dots for the ones waited on; `ctrlCellTip` reads it out.
- The steering strip (`renderCorpusFacets`): Instructions (mnemonics the pattern can match,
  `opsFacetRows`), heads of one mnemonic (`headFacetRows`, from `/api/atlas`; their bars are shares
  of the atlas's corpus rows, never counts of this search), Sources (`cubinSource`) and SMs (only
  when results span SMs).
- Chips narrow the search: a mnemonic chip writes `mnemonicPattern` (`(^| )OP(\.| |$)`), a head
  chip `exactHeadPattern` (`(^| )HEAD( |$)`). Both stay on the index's literal-prefilter fast
  path: `\b` is about ten times slower, and the prefilter refuses any `(?`, so ⌕ ("search same
  SASS") writes each register as `\w+(\.reuse)?`.
- Hover links a chip to the lines or cards it names (`paintCorpusHot`, 140 ms grace). Card
  actions: ⤢ full screen, ↗ Instruction (`routeIcToInstruction`: the line's bits through
  `/api/decode` to their instruction page; an unroutable word opens X-ray), ◆ the head on the
  Instruction Atlas with its combination picked (`atlasPinsForHead`). Any navigation cancels an
  action still waiting; the later action wins.
- Keys (search view, not while typing or with the drawer, full screen or More open): `/`, `j`/`k`,
  Enter or Space, `f`, `i`, `a`.
- The address (`corpusSearchHashParts`, `buildSearchHash`): `q:`, `q2:`, `qd:`, `qf:`,
  `scope:all`, `qo:` (page offset; paging replaces the entry). Applying a search hash sets every
  part, and a missing part is empty: a `q:`-only link (the atlas's In the corpus card,
  `corpusHref`) runs a plain search. There is no `q2:` without `q:`. Every new pattern is a
  Back-point; the entry ⌕ pushes is filled in, not stacked (`corpusPersistHash`,
  `fillHashEntry`). A `q:` from a link, Back or Forward runs; a search hash without `q:` is the
  page before a search (`applySearchHashQuery`). With the drawer open over results, its address
  keeps the search (`searchUnderDrawerParts`).
- Before a search the page lists the heads the SM prints most (`landingHeads`), each one click
  from its exact-head search. On phones the strip is one swipeable line per row and lines drop the
  control cell.
- On a shared studio a search whose index is starting again after an idle stop (SERVER.md,
  "Memory") answers `starting` at once. The status line shows the server's sentence as plain text
  (`searchRefusalHtml`), the old results stay faded, and the same request goes again
  (`searchStartingRetryMs`: every second for the first 20 asks, then a second more each time, at
  most 5 s) until the answer comes or a newer search takes over.
- The visualizer decodes control words client-side from each row's `ic` (see
  [SERVER.md](SERVER.md), "Kernel disassembly"). Its `lineinfo` and `srccode` layers (file:line
  badges, inline source) toggle; `srctext` is the per-kernel source data, not a layer.

Tests: `js_corpus_search_logic.mjs`, `js_corpus_starting_logic.mjs`,
`js_navlink_logic.mjs` (search parts), `test_viewer_corpus_absent.py`.

## PTX ↔ SASS

`ptxmap.js` (with `ptxmap.css`) draws the page; `app/ptx.js:renderPtxCrossRef` is the glue (data,
SM choices, callbacks, hash). Data: the arch's `schemas/<arch>/ptx_correlation.json`, loaded by
`ensurePtxCorr` from the URL `/api/archs` advertises (no `/api` route serves it).

- Two tiers, never merged. Corpus lineinfo counts (`ptx_to_sass` / `sass_to_ptx`: the 20 most
  frequent counterparts of each instruction, NOP left out) and the ptxas oracle's probes read
  through their exact lineinfo: every (statement, instruction) pair a probe names is a lowering
  (`oraclePairs`), direct when the statement became one instruction. Code past the first
  unguarded EXIT is out of line (a slow path) and lowers nothing.
- Keys are the artifact's own spellings (its producer refuses an operand list glued to an opcode), so
  the page folds nothing.
- PTX is listed by family, SASS by mnemonic; hover lights the other column, a click focuses a row
  (its lowerings, the SMs whose probes name it via `/api/ptx_presence`, corpus examples, atlas
  links). The SM filter hides corpus-only entries, with a count, because corpus counts are pooled
  across SMs. A query opens groups while a 360-row budget lasts.
- Address: `view:ptx/ptx:<instruction>` or `view:ptx/sass:<head>` (a Back-point), then `pq:<filter>`
  (replaced); absent parts clear on a `view:ptx` hash; a focus the artifact lacks is named and
  dropped.
- Links into the atlas: a head opens `#arch:<sm>/<OP>/h:<mods>/view:browse`; a PTX instruction
  opens each opcode it lowers to, pinned to it (`p:<ptx>`) where the atlas's bridge can filter to
  it, else on a head it reaches, else plain. The atlas's own `bridgeRoute` decides
  (`ptxAtlasDoc`, `ptxAtlasRoute`); until its document lands `atlasLanding` reads the same answer per
  head from `GET /api/atlas_bridge` (`ptxAtlasBridge`, `tools/isa_atlas_forms.py:ptx_bridge`). `~` marks a
  corpus co-attribution, never called a lowering. The atlas links back (`crossHref`).

Tests: `js_ptxmap_logic.mjs`, `js_ptx_presence_logic.mjs`, `js_navlink_logic.mjs`.

## Explain encoding (X-ray) and `/api/explain`

`GET /api/explain?ic=<32 hex>&arch=<sm>[&oracle=1]` (`server/explain.py` over
`viewer/explain_core.py`) is the routing debugger for one 128-bit word (the editor's big-endian
spelling):

- It returns the winner with its rank components and `decided_by` (the first component that
  separates it from the next qualifier; alias ties flagged `tie_is_alias`), per-bit ownership of
  all 128 bits (opcode, predicate, operand, operand_flag, modifier, reserved, control), and every
  variant sharing the word's opcode-window value: qualifiers, and eliminated candidates with the
  resolver's reason (an opcode part, a `route_when` value set, a `routing_disqualify` clause).
- `explain_core.py` mirrors `tools/variant_resolve.py` (itself in lockstep with regen-rs
  `resolver.rs`) to say why a candidate lost. Each answer is cross-checked against the resident
  Rust engine and the mirror; a disagreement, a check that could not run, or a per-candidate
  `mirror_mismatch` raises a visible badge, never absorbed.
- An unroutable word is not an error (`ok: true, matched: false`, eliminations say why); bad hex
  or an unknown arch is `ok: false`. `oracle=1` adds forced decodes of every candidate,
  nvdisasm's reading and `oracle.agrees_with` (normalized by `oracle.S.norm_sass`).
- Without a server: `python3 tools/explain_ic.py ARCH IC --oracle`.

The view (`#arch:<a>/view:xray/ic:<hex>`, `app/xray.js`) composes the ordinary bit editor through
its `_onDecodeSettle` hook and adds the routing table, an ownership legend and a pinned-original
flip comparison: a flip that changes the winner remounts the editor on it, and a flip into
unroutable space keeps the old grid under a warning band. `view:xray` without `ic:` is the empty
state. Input accepts NSight `0x` pairs (fail closed), 32 hex (big-endian) and order-less blobs
(server picks; `js_xray_order_logic.mjs`). Entry points: a toolbar button on every bit editor,
and the ✚ on a visualizer row with bytes (`.ks-xray-btn`) for an encoding the SM cannot route; a routable
one opens in the Encoding Lab over Corpus Search, as a line's ↗ does.
Tests: `test_api_explain.py` (includes an engine parity test that skips loudly without the
binary), `js_xray_input_logic.mjs`, `js_xray_decide_tone_logic.mjs`.

## Modifier combinations

"Which variants can print E + 128 + STRONG + SYS together, and what does one look like?" The
engine and its full support contract are `tools/modcombo.py`'s module docstring: read it before
touching this. Its carrier walk mirrors `regen-rs/crates/core/src/decoder.rs`.

- `GET /api/modcombo` (`mods` split on `,` and `.`; `arch`, `mnemonic`, `vk`, `limit`, `offset`,
  `confirm=0`) is pure in-process schema work and never shells nvdisasm (a typed query must not
  fork a disassembler per keystroke; `oracle=1` there is ignored with an `oracle_note`).
- `POST /api/modcombo_synth {arch?, vk, mods, oracle?}` (4 KB, heavy) builds one example word,
  routes it back and, with `oracle`, disassembles it. Verdicts are cached; operational failures
  are not.
- Both stamp `schema_sha256`: schema generations disagree on variant keys, so no cache, deep link
  or fixture may hardcode a key across a generation.
- The support search runs client-side over the loaded schema (`app/modcombo.js`:
  `modcomboQuery`, `modcomboSolve`), so it also works in a static export. Doors: the Combo band in
  ISA Search (beside the Forms band), the Modifier Combination group on the instruction page (fed
  by ＋ on each modifier-catalog row, `.ml-combo-add`), and the variant-scoped tray with
  synthesize + verify. The tray deep-links as `mc:E.128.STRONG.SYS`.
- Honesty rules: a zero explains itself (the carriers, the values, the largest supported
  sub-combinations); support is a hypothesis until routed (`schema-only`, `routed`,
  `routes-elsewhere`, `unencodable`; a misroute reports `routed_to`); two oracle verdicts are never
  merged (`oracle` judges the whole line, `combo` whether the requested modifiers printed).
- `.reuse` is not a `flags` entry: it rides `operand.reuse_bit`, gated by the variant's
  `reuse_gate_bit`, which is a control bit (sm_103a bit 109, the yield bit); a yielding word with
  stall 0 is an illegal control encoding, so `_ctrl_repair` writes the smallest legal stall, only
  when a chosen carrier writes inside the control window.
- Clean only (default on, `localStorage.modcomboCleanOnly`) is a filter, not a semantics change: no
  carrier value with a placeholder token (`isPlaceholderToken`: `???`, `INVALID`, `UNKNOWN`)
  supplies a token, and the head line says which mode produced the count.
- Every synthesized card is copyable and links "→ set these bits in the editor" (a real
  `#OP/v:KEY/ic:HEX` link through `loadIcIntoBitEditor`).
- Parity: `js_modcombo_logic.mjs` replays `modcombo_parity_sm_103a.json`
  (producer `tools/modcombo.py parity-fixture`; `SEMANTICS_VERSION` 2) row for row. Regenerate
  the fixture when `SEMANTICS_VERSION` moves; never hand-edit it. Server:
  `test_api_modcombo.py`.

## ISA Search

Client-side: `app/isa.js:buildIsaIndex` over the loaded schema (memoized per arch) answers three
groups: opcodes (with `descriptions.json`), printed modifier tokens (dotted compounds split,
placeholders excluded) and variant keys. `/api/isa_search` exists but the tab does not call it.
Token evidence reuses the modifier-usage marks; attest pills on token rows are always labelled
"carrying variant" (variant attestation never proves one token). Terms AND together; a term may
name a carrier opcode only after another term hit the token ("imad wide"). Filters: attest
(all, any attested SM, this SM; fails closed per arch), corpus-used only, category. The query
rides as `iq:`. The Combo band sits below. Tests: `js_isa_search_logic.mjs`.

## Compare ISA Versions (`arch_diff.html`)

Framed by the Compare ISA Versions view, or opened alone. Its logic is inline in the HTML.

- Boot: each arch's `/schemas/<arch>/schema.diff.json` (`tools/arch_diff_projection.py`: identity
  and modifier vocabulary, one key per distinct value string), built lazily by the server from the
  schema it decodes with; a 404 falls back to the full schema. `deriveArch` caps witness sources
  per (opcode, token) at `MAX_WITNESS_SOURCES` (256). One key per string is a display dedup, not a
  legality claim.
- Default selection `DEFAULT_ARCH_PREFS` (sm_100a, sm_103a, sm_120a; the legacy SMs are the slow
  ones to derive). `initialArchSelection(params, schemaArchs, stored)`: `?sel=` (even empty), then
  legacy `?a=&b=`, then the stored choice (`localStorage['archdiff.sel.v1']`), then the default.
  Only a real toggle writes the store; an untouched default keeps `?sel=` out of the URL. Status
  words are phases (`load`, `read`, `derive`), with a frame yielded before each `deriveArch`.
- Only real differences show by default. Variant identity is mnemonic plus opcode id (12-bit
  opcode | bit 91 << 12, the `MNEM_HHHH` key convention); schema keys beyond that are
  representation (`×N` muted). Modifier values split into atoms on every arch
  (`addVariantModifierTokens`); whole dotted spellings go to their own table (`vocabChains`) and
  reserved ones to `vocabRsv`; `opcodeEntriesEqual` compares atoms only. Combinations get a status
  from the schemas (`has`, `absent-op`, `tok`) or from the oracle artifact (`covered`, `no`,
  `unverified`; [EVIDENCE.md](EVIDENCE.md), "Cross-arch verdicts"); an unverified row is shown,
  never hidden. Forms partitioned differently by two arches ask the artifact (`formStatuses`:
  "form ≠" or "form ?"). Vocabulary rows are per (instruction, token).
- `has`, `absent-op` and `tok` are schema facts (opcode ids, atoms, whole spellings); whether a
  combination's atoms can co-occur is never inferred in the page from the schema's tables: the
  oracle artifact decides. The remaining F2FP rows are a known schema inconsistency.

Tests: `js_arch_diff_logic.mjs`, `js_arch_diff_vocab_logic.mjs`,
`js_arch_diff_projection.mjs` (pass a served schema path to check a real one),
`test_arch_diff_projection.py`, `test_witness_source_expansion.py`.

## SASS Checker

A panel on the Instruction Atlas page where a reader types or pastes SASS lines and checks them with our own
assembler only. Nothing on its path runs nvdisasm, ptxas or another NVIDIA tool, so the local viewer, which
ships none, behaves as the public one does. Page: `app/asmpanel.js`. Server: `server/decode.py:api_assemble_lines`.

- The SASS Checker is the viewer's encoder. Decode, in the More menu, points to it with a button that
  opens it, and the lab's ⇄ Assemble SASS adds the lab's decode as its last line (`openSassChecker`), so the
  atlas follows that line.
- The header's **SASS Checker** button opens it; it is closed until a reader opens it. Right or Bottom docks it
  beside or below the page (a phone always has it below). A drag on the dock's inner edge resizes it (or,
  with that edge focused, the arrow keys), and a double click there (or Home) gives back the default size; each dock keeps its own size, clamped so the page keeps
  room. The text, the dock, its sizes and whether it is open stay per viewer (`viewer.sassLines.*` in
  localStorage).
- `POST /api/assemble_lines {arch, lines, place?, cubin?}` answers each line with `{blank: true}` (nothing but
  comments, spaces, byte order marks and `;`, which is also the hex half of a two-line nvdisasm row), `{ok: true, vk, sass,
  ic_hex, branch?, at?}` or `{ok: false, error, kind}`, up to `cut` `{at, code, error}`. Each line is the answer
  `/api/assemble` would give (`_assembled`) over `assemble(offline=True)`, so a line whose bits only nvdisasm
  could vouch for (an unexercised window, an unvouched control value, a form no corpus row shows) comes back as
  `kind: "unchecked"` and never as bytes, even with `SASS_ASSEMBLE_ORACLE_VERIFY=0` set. A comment never spans
  another, so telling a blank line costs linear time (a pattern that could span them backtracked exponentially
  on `"/**/" * 30`).
- A branch reads its target from its own address: a `branch_target` operand whose word selects the next
  instruction's bias, by the decoder's own rule (`sass_assemble_text.reads_own_address`), as `BRA`, `BSSY`,
  `CALL.REL` and `RET.REL` do and `CALL.ABS`, `RET.ABS` and `BRX` do not. The assembler reads every line as if
  it sat at address 0, so such a row says `branch: true` and its word is the one at address 0. With `place:
  true` (and always with `cubin: true`) each line is assembled at 16 bytes past the line before it, a blank
  line taking none, and a branch at `pc` is assembled with its target less `pc`
  (`sass_assemble_text.move_pcrel_target`). So `/*0030*/ BRA 0x40` gets the word `BRA 0x10` gets at 0,
  nvdisasm reads the cubin's branches landing where their lines say, and the row's `at` is that address and
  its `sass` the typed line's readback. A target may be hex or decimal. A form that writes no target
  (`WARPSYNC.ALL`) is the same word anywhere. The bytes start at 0x0, so a branch whose `/*address*/` comment
  names another address (a fragment pasted from the middle of a listing) is refused at its address rather than
  moved silently, and so is a branch with more than one bare number, whose error says how many. An address
  comment has four or more hex digits, as nvdisasm writes it, so `/*abc*/` is a note. A cubin holding `BRX` or
  `BRXU` is refused (`cubin_refused`), because nvdisasm cannot read an indirect branch without the table of its
  targets, which the minimal cubin cannot carry; the `.bin` holds the same words.
- The caps keep one person from stalling a public viewer: 256 lines (`cut.code: "lines"`), 512 characters a
  line (that line is `kind: "cap"`), a 1.5 MB body (413; room for every request the other caps allow, at
  JSON's 12 bytes a character, a character past U+FFFF escaped as two `\uXXXX`), and 2 s of assembling (`cut.code: "budget"`; the first line the assembler reads
  always runs, so every request gains; the 2 s start once it is read, so an engine still loading its schema
  cuts no other line; and the time is read again once the lock is the request's, since
  another page may have held it long). A repeated line is answered once. The assembler lock is taken a line
  at a time, and it is a `FifoLock` (`server/app.py`), which serves its waiters in the order they asked, so an
  `/api/assemble` asked meanwhile waits for the line in hand only (CPython's own lock let the releasing thread
  take it straight back: a `NOP` waited 12.4 s behind three F2FP lines). One such request runs at a time,
  loading a cold SM inside it too: another waits 3 s, then hears 503 `code: "busy"`. Every answer carries the
  caps as `limits`, and the panel names a cap it hits. The F2FP advice a refused F2FP line carries
  (`tools/f2fp/layers.py:nearest_legal`) matched each of up to 24,576 aliases, 3.2 s for
  `F2FP.EF.E4M3.BF16.SYS.S16.SHL.RS.F16.SAT R1, R2, R4, R6` on sm_103a. It now matches only the aliases that
  can rank, and at most 256 of them (`NEAREST_MATCH_MAX`): 0.2 s for that line with the same advice, and 0.5 s
  for a crafted 454-character head that ties with thousands of aliases (5.6 s before the cap).
- The panel asks 350 ms after the last keystroke, and 1 s after it on a shared viewer (`VIEWER_SHARED`, which
  `/api/archs` sends as `shared`), so a reader typing costs a public server fewer checks. The atlas
  follows the cursor's line after 400 ms, and after the same 1 s on a shared viewer, because its `openLine` asks
  the server too. Until `/api/archs` has answered, the panel waits as a shared viewer does. It keeps one request
  in flight, and an edit made while one is out waits out the rest of its idle once the answer lands. A switch
  of SM asks at once. It sends the first 256 lines, each cut one character past 512, counting code points as
  the server does. The server refuses such a line whole, so a cut never reaches the assembler (a cut by UTF-16
  units once left a shorter instruction that it took). So a pasted listing never meets the size cap, and the panel marks the lines past the cap itself. A
  line this SM has answered goes as "", so a request carries only new lines, each at its own position
  (`slRequestLines`, `slMergeRows`). The answers stay per line and SM; making room drops the oldest ones the
  text no longer has (`slTrim`), and an `unchecked` answer for any reason but "only nvdisasm could vouch" is
  shown, not kept (`slKeep`). After a budget cut it goes on 1 s later while the last reply added an answer (a
  text of passing failures would ask forever); after busy it asks up to five more times, counted afresh at
  each edit.
- Marks: ✓ assembles, ✕ refused, ? only nvdisasm could vouch for it, · not checked yet or past a cap. The
  assembler's words for the cursor's line show under the text, and every mark's hover has them too; a
  branch's word says it is the one at address 0.
- The atlas link is the one KernelScope's atlas pane has, without the frame. The cursor's line goes to the
  page's own atlas through the host half that `atlas_embed.js` wraps: `openLine` with `base {id, text}` and
  `offline: true` (the atlas then checks that line's compositions with `/api/assemble` offline, so neither half
  runs nvdisasm and both give one verdict), `onEmbedState` and `onEmbedEdit`, `setHostActs` and `onEmbedAct`
  ([../../docs/ISA_ATLAS.md](../../docs/ISA_ATLAS.md#the-embed)). Moving the cursor brings the Instruction Atlas in
  atlas mode on screen for this visit, leaving the reader's saved choice of the lab alone
  (`detail.js:showAtlasForPanel`). The atlas's **Apply to line N** is lit once its line
  differs from the panel's (by the atlas's own `sameLine`, comments aside) and the atlas does not call it
  unfinished. It writes the line in place, keeping the indentation, a closing `;` and a `//` comment and
  dropping nvdisasm's `/*address*/` and `/* hex */`, then reads the new line. It writes as an edit of the
  reader's (`insertText`), so Undo takes it back. A line edited in the panel after the atlas opened it is never
  overwritten; the panel asks for the cursor on it again. The atlas hides its **ask nvdisasm** button on a
  line read offline. A line the panel opened keeps its offline checks, and that button stays hidden, after the
  panel closes, until the atlas reads another line.
- Out, once every line assembles: **Copy hex** (one 32-digit word a line, as `ic:` links spell it), **.bin**
  (16 bytes a word, low byte first, as a cubin's `.text` holds them) and **cubin**. Each press asks for the
  whole text placed (`place: true`), so a branch's word is the one for its address; the copy hands the
  clipboard a promise (`ClipboardItem`), so the press still counts when the reply lands. The cubin (built by
  `tools/stall/synthelf.py:wrap_ics`) is an ELF header, a symbol table and one `.text.sass_lines`. nvdisasm reads
  the cubin; cuobjdump refuses it for want of `.nv.compat`, and no GPU loads it, since it has no `.nv.info`,
  register count or parameters. Its e_flags are `synthelf.FALLBACK_EFLAGS`, the values nvcc writes for six SMs, which
  name the SM without its `a`; another SM gets a reason instead. The control words are the assembler's
  defaults (stall 1, no barriers), so the bytes are not scheduled code.

Tests: `test_viewer_sass_lines.py`, `test_assemble_offline.py`, `js_sass_lines_logic.mjs`.

## Timing law

`timing_law.js` (with `timing_law.css`) draws `GET /api/timing_law` (`server/timing_law.py`): every
value of `sass-isa/timing/law.json`, flattened by `timing/table.py`, with its history and the
corpus coverage figure. View `view:timing` under More; filters ride as `tla:`, `top:`, `tst:`,
`tcl:`. The atlas's timing chip links here (`timingHref`). Columns, statuses and rebuilding:
[../../docs/TIMING_LAW_PAGE.md](../../docs/TIMING_LAW_PAGE.md). Tests: `js_timing_law.mjs`,
`test_api_timing_law.py`.

## Other pages

- About & evidence (`view:coverage`, `app/xray.js:renderCoverage`): separates corpus audit from
  compiler probe outcomes; a missing artifact never renders as zero coverage.
- cuTile (`view:cutile`, `app/cutile.js`): Python, TileIR and SASS side by side per kernel, from
  `tileir_correlation.json.gz`; hash parts `ctm:`, `ctk:`, `cta:`, `ctl:`, `cto:`.
- Value waveform (`value_waveform.html`): `POST /api/value_diff` compares a baseline and an edited
  output buffer; the readout is a data cursor, not a tooltip.
- There is no kernel editor here: the SASS Checker checks lines and gives their bytes, and KernelScope's text
  edit (`studio/kernelscope`) is the surface that edits a kernel's SASS. The visualizer and X-ray are read-only; `POST /api/upload` has no UI caller.
