# Viewer frontend reference

The page: `index.html`, `app.js` + `app/*.js`, the atlas (`atlas.js` + `atlas/*.js`), and the
smaller pages. Start with [../README.md](../README.md); this file is reference, so grep it by topic.
Paths: page files are in `viewer/`, and `tools/` means `sass-isa/tools/`. A test named without a
folder is one of the viewer's tests (`.mjs` ones run under `node`).

## Modules

- `app.js` exports `mountViewer(hostDocument)`, which owns one viewer lifetime and returns
  `{state, ready, close}`; importing it mounts on `document`. A host closes the mounted viewer
  before replacing its document. Nothing imports `app.js` back (`tools/export_static_viewer.py`
  refuses that; it bundles the same module graph and needs Node with embedded Acorn).
- `app/*.js`, one area each; the first line of each file says what it owns:

| Module | Owns |
|---|---|
| `core.js` | `state`, the page lifetime, guarded `localStorage` (`lsGet`/`lsSet`), per-arch caches and asset loaders (`loadArchAux`, `loadCov`, `loadRw`, `loadSampleable`, `loadWitnessDefaults`), `archCapability`, `viewAvailable` |
| `nav.js` | the hash in and out (`applyHash`, `currentNavHash`, `build*Hash`), `switchView`, the sidebar, the instruction drawer, correlation loading (the PTX table lean, and a PTX key's examples when one is opened: `ensurePtxExamples`), `postJson` / `memoJson`, `fetchPackedSchema` |
| `schema_pack.js` | `unpackSchema`: a schema packed for the wire back into the plain document |
| `arch.js` | the arch manifest, switcher and banner, schema indexing, the sidebar list, the search box, `tabClickAction` |
| `detail.js` | the instruction detail: atlas or Encoding lab (`detailMode`, `renderDetail`, `openLabFrom`), the variant header and tables |
| `bitedit.js`, `fields.js` | the Encoding lab's bit editor (bands, field rows, live decode); the combo picker, witnesses, branch-target law, bit regions |
| `decode.js` | decoded lines, token diffs, cross-SM decodes (`crossSmVerdict`), the Decode view's hex decoder, the bit map view |
| `modifiers.js`, `modcombo.js` | modifier factoring, variant matrix, modifier landscape; the modifier-combination solver, tray and panel |
| `evidence.js` | attestation and suppressed-axis badges, the F2FP layer model |
| `isa.js` | ISA Search: the opcode and token index, ranking, results |
| `corpus.js`, `results.js` | Corpus Search: scope, patterns, highlights, the form; result rows, examples, facets, landing |
| `kernel.js` | the SASS visualizer: CFG, dependencies, control words, virtualized panes |
| `ptx.js` | PTX ↔ SASS glue, probe examples, pair and triple examples (fetched when a pointer rests on what opens them, [SERVER.md](SERVER.md#requests)), presence, timing-law glue, the full-screen visualizer |
| `cutile.js` | the cuTile page (Python, TileIR and SASS side by side) |
| `xray.js` | the About & evidence tab (`renderCoverage`) and the X-ray view |

- The atlas: `atlas.js` (`mountAtlas`, the `Atlas` class) plus helper modules
  (`atlas/base.js`, `route.js` (the `#arch:` route grammar), `graph.js`, `modsolve.js`,
  `fields.js`, `compose.js`, `timing.js`) and method groups (`atlas/state.js`, `head.js`,
  `edit.js`, `read.js`, `flow.js`, `views.js`) whose methods `atlas.js` joins onto
  `Atlas.prototype`. `atlas.html` mounts the same renderer alone; `atlas_embed.js` is the
  `?embed=1` side of `sass-isa/atlas-embed@1`. Contract: [../../docs/ISA_ATLAS.md](../../docs/ISA_ATLAS.md).
- Plain modules: `lifecycle.mjs` (`Lifetime`: the listeners, fetches, timers and disposers of one
  mount; `guard(fn)` runs `fn` only while the mount is alive; `attempt(channel)` aborts the
  previous attempt on that channel), `hex.mjs` (`parseHexBlob`, decoder request bodies,
  `decoderRequests`), `ctrlword.mjs` (`decodeCtrlBlock`). Classic scripts loaded by
  `index.html`: `mount.js` first (also in `atlas.html`: behind a proxy that serves the viewer under a
  mount, it sends the page's absolute fetches there, because the page's policy runs no fetch shim a proxy
  adds: a proxy's script runs only when the proxy names its hash in the policy, as the studio's door does for
  its visitor retry script; [SERVER.md](SERVER.md), "Requests"), then `tooltips.js`, `tipswitch.js`,
  `vreg_names.js`, `inline_copy.js`. A page's inline scripts run because the server names each by its hash in the page's
  policy, so a new inline event handler (`onclick="..."`) would not run: attach handlers from a script.
- Separate pages: `ptxmap.js` (PTX ↔ SASS), `timing_law.js` (Timing law), `arch_diff.html`
  (Compare ISA Versions; its logic is inline, framed same-origin by the Compare ISA Versions view and talking to it
  by `postMessage`), `value_waveform.html`.

## Boot

1. `index.html` starts the `/api/archs` request right after `mount.js` loads, before any other script;
   `app.js` adopts it
   (`earlyArchs`). On a link to one instruction (`#arch:sm_X/OP`, beside it at most `v:` and
   `view:browse`, and no saved Encoding lab view) it also starts the atlas's first `/api/atlas`
   request, which needs no schema. The atlas's first document request takes it and adopts the
   answer only for that exact URL (`earlyDoc`); a refused or failed one is asked for again.
2. `schema.json?pack=1` (the primary's; 45 s timeout, 3 tries) is the only blocking payload: the schema
   with its value tables as runs, about a tenth of the plain file's bytes over the wire
   (`nav.js:fetchPackedSchema`, [SERVER.md](SERVER.md#requests)). `index.html` starts this request with the
   page as well, and the boot adopts its answer (`nav.js:fetchBootSchema`), asking anew only if it failed. `schema_pack.js:unpackSchema` gives back the
   plain document, except that a table is expanded when it is first read, since the boot reads none.
   The page indexes the schema and renders Browse.
3. The manifest and evidence hydrate in the background (`hydrateBootEvidence`). A manifest that
   names another primary than the schema is a boot error ("reload this viewer"); a missing
   manifest polls again and never caches an absent capability.
4. Navigation listeners register, then the initial hash applies. A bare load opens on the arch
   KernelScope last showed when it runs on the same origin (`localStorage['kg.kernelscope.arch']`);
   any fragment wins.
5. A boot failure shows a banner with Retry, never a blank page.

## Views

| `view:` | Tab | Code |
|---|---|---|
| `browse` | Instruction Atlas, and Encoding Lab for the lab on the same page | `detail.js`, `atlas.js` |
| `bits` | the bit map (opened from an instruction) | `decode.js:renderBitmapView` |
| `isa` | ISA Search | `isa.js` |
| `search` | Corpus Search | `corpus.js`, `results.js` |
| `ptx` | PTX ↔ SASS | `ptx.js`, `ptxmap.js` |
| `disasm` | Decode (More) | `decode.js` |
| `archdiff` | Compare ISA Versions | `nav.js:initArchDiffPane`, `arch_diff.html` |
| `xray` | Explain encoding (More) | `xray.js` |
| `cutile` | cuTile (More) | `cutile.js` |
| `timing` | Timing law (More) | `ptx.js` glue, `timing_law.js` |
| `coverage` | About & evidence (More) | `xray.js:renderCoverage` |

A plain click on Instruction Atlas while the atlas shows an instruction opens All instructions (the
atlas's map), and while the lab shows, the atlas; from another view it returns to the last instruction,
in the atlas. Encoding Lab opens the lab as the atlas's own button does, on its combination, or, with
no instruction, makes the lab the reader's choice, so the one picked next opens in it (`tabClickAction`,
`openLabTab`, `markTabs`). Unavailable views are disabled per arch (`viewAvailable`), never filled from another SM.

## The address

The hash is `/`-separated parts, e.g. `#arch:sm_103a/IMAD/v:IMAD_0824/view:browse`.
`applyHash` (`app/nav.js`) parses it; `currentNavHash` rebuilds it from `state` on every write.

| Part | Meaning |
|---|---|
| `arch:<sm>` | the arch; a switch is async, so `applyHash` captures the fragment, switches, restores it and runs again |
| `<OP>`, `v:<key>` | the opcode (a bare part) and the variant |
| `view:<name>` | the view |
| `ic:<32 hex>` | the instruction's bits, for the Encoding lab, or for the atlas beside an `f:`; X-ray's word on `view:xray` |
| `m:`, `o:`, `f:`, `p:`, `h:`, `hyp:1` | atlas state: pinned modifiers, operand kinds, form, PTX pin, head modifiers, hypotheses on |
| `vf:`, `mu:1`, `mc:<A.B.C>` | variant attest filter, hide corpus-unused modifiers, modifier-combination tray |
| `iq:` | ISA Search query |
| `q:`, `q2:`, `qd:`, `qf:`, `scope:all`, `qo:` | Corpus Search: pattern, next-instruction pattern, directory and filename filters, All SMs, page offset |
| `ptx:<instr>`, `sass:<head>`, `pq:` | PTX ↔ SASS focus and filter |
| `tla:`, `top:`, `tst:`, `tcl:` | Timing law filter |
| `sms:`, `adtab:` | Compare ISA Versions selection and tab |
| `ctm:`, `ctk:`, `cta:`, `ctl:`, `cto:` | cuTile mode, kernel, arch, line, ops arch |
| `oracle:1`, `hex:` | X-ray oracle run; a pasted blob |

Rules (pinned by `js_navlink_logic.mjs`, `js_hash_safety_logic.mjs`):

- A part `currentNavHash` does not write is lost at the next write, the boot's `replaceNav`
  included. A new part goes in `applyHash` and `currentNavHash` both.
- Major navigations push a history entry (`pushNav`); fine edits replace it (`replaceNav`).
  `pushState` fires no `hashchange`, so `popstate` is the only foreign navigation.
- `applyHash` decodes the whole hash before splitting on `/`, so a value's `/` and `%` are
  encoded twice (`searchHashPart` writes `%252F`, `searchQueryFromHash` reads it back).
- The opcode rides only where it shows: inline on Browse and the bit map, in the drawer only
  while the drawer is open (`closeOpDrawer` drops it). Otherwise Back, Forward or a reload would
  open a drawer nobody opened.
- The instruction's bits ride as `ic:` (`state.insn`, "The Instruction Atlas page" below) while the lab shows them,
  unless no reader set them (`labHashIc`), and while the atlas shows bits its other parts do not
  give back, beside the `f:` they belong to (`atlasHashParts`); bits the atlas has still to land ride
  too. So an `ic:` without an `f:`, as in an address copied from the lab, always opens the lab. One
  beside an `f:`, as in an address copied from the atlas, opens the view the reader last chose, on the
  same bits, and the atlas for a reader who has chosen none. The drawer's "Open instruction page" is
  the second kind unless the reader set the bits in the lab, so that link, copied, can open the atlas;
  it is the one address the lab's own first bits ride in.
  `persistIcToHash` writes `currentNavHash`, and over X-ray only
  the page's instruction, because X-ray owns the hash there: it keeps `ic:` for its word, one a hash
  asked for included until its explain lands (`xrayState.asked`). Bits edited in the drawer over X-ray
  do not reach the address (a known, accepted limit).
- An op link names no `view:`; `applyHash` completes the address at once. ISA Search's query
  rides from `state.isaQuery` on its own page.
- On a view's own hash, the absence of that view's parts clears them (`view:ptx`, `view:timing`,
  a search hash without `q:` is the page before a search).
- Nav links are real `<a href>` anchors that pin `arch:`; a plain click is one `pushState` and one
  `applyHash` (`followNavHash`), a middle click opens a new tab from the href.
- An old `pipe:` part (retired pipe catalog) is stripped from the address.

## The Instruction Atlas page: the atlas and the Encoding Lab

- Both instruction lists group from one module, `app/groups.js`: the list on the left (`app/arch.js`
  `listGroups`) and the atlas's instruction map in the middle (`atlas/views.js` `renderMap`, which KernelScope's
  atlas pane frames too). **NVIDIA category** is NVIDIA's own (`nvidiaCategory`): the heading an opcode has in
  NVIDIA's "Blackwell and Rubin Instruction Set" table, else in its arch family's table, else our best fit.
  `categories/nvidia_tables.tsv` keeps the tables as taken from NVIDIA's page, with its date, and
  `categories/best_fit.tsv` our guesses with a reason each; `categories/gen_categories.sh` generates
  `app/nvidia_categories.js` from both. **HW pipeline** groups by each opcode's pipe, as the atlas's timing row
  names it, from `GET /api/pipe_classes?arch=` (the timing resolver over the live law, `server/timing_law.py`),
  asked once per arch for both lists and only when one picks it, with a 12 s limit; without an answer a list says
  why in a few words and keeps NVIDIA's categories. Each settled ask fires `pipesArrived`, so every list on HW
  pipeline draws again whichever list asked (a retry from either one included). The pipes go A–Z with the unclassed
  last.
- The left list's **Group by** also offers **Alphabetical**, its default, kept in `viewer.sidebarAlpha` and
  `viewer.groupBy` (the keys the old A–Z switch and Group by wrote, so a saved choice still holds). The map offers
  NVIDIA category, its default, and HW pipeline, kept in `atlas.mapGroup`; inside a group its tiles go by corpus
  rows. The atlas index's own `category` field is no longer drawn.
- The Instruction Atlas page reads an opcode through the atlas (`GET /api/atlas`); the per-variant
  panel is the Encoding lab. One switch picks (`localStorage.detailMode`); an `ic:` link without an `f:` lands
  in the lab. The atlas shows on Browse only (`atlasShown()`); the drawer other views open is the
  lab. `renderDetail` renders the lab only while shown (`#detailPanel.dataset.labStale` marks a
  skipped render).
- **One instruction** (`state.insn`: `{arch, op, vk, hex}`, 32 hex digits). Both views show it, and the
  one on screen writes it (`setInsn`): the atlas its Encoding card's word whenever that word or a pick
  changes (`atlasSelectionChanged`), the lab its bits at every mount and edit (`labInsn`). `by` names
  who set bits the atlas did not (the lab, an address); `seed` marks the variant's own, which never
  pin; `untouched` marks bits no reader set, which ride no address. The lab mounts on the record when
  the variant is the same (`labPin`), a lab drawn out of sight is drawn again (`syncDetailMode`), and
  the atlas lands it when it shows again (`landWord`, [../../docs/ISA_ATLAS.md](../../docs/ISA_ATLAS.md)
  "Inside the viewer"). A variant picked in the lab's table, and a link, start a new one.
- The atlas's Encoding lab button (`openLabFrom`) opens the lab on the word the atlas shows, and waits
  for one still being built. Only a line the atlas has no word of its own for is built again
  (`POST /api/modcombo_synth`).
- One word spelling everywhere: `0x` + 32 hex digits, bit 127 first. That is what `parseHexBlob`
  reads as one number and what `ic:` carries.

## The Encoding lab

- Section order: Decode, Layout, Edit fields; then Encoding variants, Modifiers, Modifier
  combinations (collapsed until a modifier is added); the F2FP layer model under Decode where
  layer data exists; Advanced (merged-key aliases, encoding details) last. The section jumps
  follow the same order.
- Each bit, field or variant change sends `/api/decode` and `/api/disasm` together at `high`
  fetch priority and shows a match/diff pill; heavy panels (`witness`, `cross_decode`, attest,
  F2FP, measured) go at `low`. The decoded rows' tooltip shows both round trips.
- The cross-SM panel sends one `POST /api/cross_decode` per settled decode: the same 128 bits on
  every other SM, our decode and nvdisasm per arch. The client memo keeps error-free answers only.
  A sibling that agrees with nvdisasm on its own arch but decodes to a different instruction
  than the browsed SM gets the yellow `match-alt` verdict (`crossSmVerdict`,
  `js_cross_sm_logic.mjs`).
- `ctrlword.mjs:decodeCtrlBlock` reads the control word (bits 105-121) from the schema's
  `control_code.fields` windows. The schema labels bits 110-112 `r-bar` and 113-115 `w-bar`, the
  opposite of their meaning; the readout keeps the labels on purpose. For barrier semantics trust
  `tools/roundtrip.py` and `tools/ctrl_layout.py`.
- Seeding (`bitedit.js:buildEditorSeed`), in order: bits pinned in the address; else the selected
  arch's certified default witness (`fields.js:certifiedWitnessIc`, from `/api/witness_defaults`);
  else that arch's corpus `sample_ic` from `samples.json` (`bitSampleKey` keeps a transplanted
  donor's sample out); else 0 while, async, `POST /api/witness` finds an encoding the live decoder
  routes to exactly that variant (certified default, corpus or `samples.json` word, assembled
  sample, the variant's base word, or a bounded search). There is no in-browser witness
  constructor. A seed is adopted only while the bits are untouched. Never seed from
  `sample_disasm` text: a stale string assembles to a sibling variant.
- Paste a blob: `parseHexBlob` parses it client-side and each 128-bit chunk decodes through
  `/api/decode`. A format that names its byte order (bare or `0x` 32 hex = the editor's own
  display; 16-hex `0x` pairs = NSight lo||hi) carries `impliedOrder` and is sent with `order`
  (fail closed). Only order-less formats (byte rows, long blobs) send `auto_order: true`; the
  server tries NSight, big-endian and memory-order little-endian and returns `used_order`, the
  control string and alternatives. `/api/attest?hex=` takes the same kind of explicit
  `order=ic|be|nsight|le`; the bit editor always sends `order=ic`, because the old
  cuobjdump-first guess attested a byte-swapped variant (`test_api_attest.py`).
- Pickers: a plain `<select>` only for a simple table of at most 40 rows (`COMBO_MIN_OPTIONS`).
  A bigger or compound table gets the combo (type to filter, a ▾ list built in chunks of 400)
  and a facet strip (`comboBuildFacets`; `comboFacetApply` picks a real row, the exact partner or
  else the closest legal value marked ≈). Reserved rows (`???`, `INVALID`, `UNKNOWN`) hide behind
  a toggle with honest counts. Factored giant tables (`factored_groups.json`) show their axes as
  pickers in the same strip. One binder, `pickerReg`, keyed `start:len[:axN]`. Nothing here
  changes the schema. Tests: `js_bit_editor_combo_logic.mjs`,
  `js_bit_editor_facets_logic.mjs`.
- Operand labels read `[index] kind`: the index is a signature position, not the register now
  encoded.
- Modifier evidence: each modifier value carries a corpus-usage mark (● used here, ◐ used only by
  opcode siblings, ○ unused everywhere; `opcodeModifierUsage`). The catalog's hide-unused toggle
  (`mu:1`) and the variant matrix's attest filter (`vf:`: all, real on ≥1 attested SM, real on
  this SM; `variantAttestPass`, failing closed when the browsed arch has no artifact) deep-link.
  Routing and structural flag warnings (`/api/flag_compat`) are never hidden.
  Tests: `js_attest_usage_logic.mjs`.
- Arch switches re-land on the same opcode (the name is the cross-arch join key) and the same
  variant shape when it exists there.

## The drawer and phone layout

- An instruction link outside Browse and the bit map opens `#opDrawer` over the current view by
  reparenting the one `#detailPanel` into `#opDrawerBody` (never cloned: its ids must stay unique).
  `switchView` closes the drawer on every view change. The policy is pure: `opLinkTarget(view)`
  and `listOverView(view)` (`js_op_drawer_logic.mjs`).
- The header ☰ is the instruction list on every view, there only to navigate.
  On Browse it shows or hides the list's column; over any other view `openListOver` moves the one
  `.sidebar` into `<main>` (`body.list-over`) and a click in it opens that instruction's page, the
  atlas or the Encoding lab, never the drawer. `switchView` puts the list back.
- Phone (≤ 700 px): Browse is one column, the opcode list a slide-over (`body.m-sidebar-open`),
  the tabs scroll in one row, the drawer is full width, `.detail` pans sideways. Escape closes the
  drawer after local popups had their turn.

## Requests and late answers

- `postJson` / `memoJson` (`app/nav.js`) fetch through a `Lifetime` with a priority and a
  timeout; closing the mount aborts them, and a callback wrapped in `guard` never runs after.
- A cache keeps a 404 as "absent" but never a failed request. `memoJson`, `fetchJsonOrAbsent`
  and `cacheUnlessFailed` (`app/nav.js`) drop the entry after a 503 (the viewer at its memory
  limit), another 5xx, a timeout or a dropped connection, so the next use asks again
  (`test_viewer_failed_fetch_ui.py`).
- Assembler and pasted-hex results belong to their input generation and arch-switch generation:
  editing, clearing or switching arch invalidates pending results, and results name the arch
  that produced them (`test_viewer_playground_ui.py` drives the shipped page against held
  fixtures, no native build).
- The schema renders before optional evidence; late evidence keeps the editor's sections attached
  so focus, drafts and decode ownership survive. After the corpus warms, early witness misses
  refresh; a certified default may replace only an untouched zero seed.
- `localStorage` keys in use: `detailMode`, `modcomboCleanOnly`, `archdiff.sel.v1`,
  `kg.kernelscope.arch`, plus per-page preferences. Every access is wrapped: storage can throw.

## Tooltips

`tooltips.js` (`window.KTooltips`) turns every `title=` into one styled tip: 200 ms open delay, then
300 ms warm (the next hover opens at once), and a sweep faster than 200 ms opens nothing. A tip
or card waits while the mouse moves faster than 0.3 px/ms (`SLOW_PX_MS`), warm or not, and opens once
it slows or rests 80 ms; `KTooltips.setIntent(false)` gives the old timing back. While
hovered, `title` moves to `data-kstip`, and so does every title above it (each keeps an empty title, which stops the
browser's fallback to the nearest one beside ours); an owner's change to any of them meanwhile is kept. An SVG `<title>` child becomes its
element's `title` on the first hover, so it shows as our tip. Keyboard focus opens a tip only when the reader walked to it.
A plain tip never takes the pointer and closes the moment the pointer leaves its target; a card (a
control on it, or more text than its box shows: `data-card`) takes it, so the reader can cross onto
it, select its text and press its controls; leaving it, Escape or a press outside closes it.
A card a `decorate` hook marks `data-through` takes the pointer only on its controls, and it opens only once
the pointer has rested 200 ms on its target, even on a warm page, so a pointer passing over the target opens none.
Beside an open card the next card opens after a shorter 80 ms rest (`NEIGHBOUR_MS`), so a sweep past the neighbours opens none.
`KTooltips.setMode("off")` mutes every tip (`setMode` takes `"on"`, `"ask"` or `"off"`, or `true` for on and
`false` for off); `tipswitch.js` keeps the reader's choice and draws the header pill. In `"ask"`, which KernelScope
uses and a framed atlas takes from its host, a hover that would open a tip cold shows a small "?" instead, and moving
onto it opens the tip; the viewer's own pages stay `"on"`.
A tip inside a box marked `data-tip-beside` opens beside the box, or above or below it when neither side has room.
Every tip, and every card a page places with `KTooltips.fit`, lies inside the window: a box larger than the window
is capped to it and scrolls. The value-waveform readout is a data cursor and stays instant. KernelScope serves the same
file (`studio/kernelscope/webui/tooltips.js` is a symlink to it), which is why its names are KernelScope's. Tests here: `js_tooltips_latch.mjs`, `test_viewer_tooltips_switch_ui.py`.

## Testing the page

- `js_*.mjs` are self-checking Node scripts (exit non-zero on the first failure). They run the
  real code: `_extract_app_fn.mjs` (`readViewerSource`: a script plus its `x/*.js` modules in name
  order; `makeExtractors`) cuts a top-level `function name(...) {...}` or a one-line
  `const name = ...;` out of the source. It finds the first `{` after the name and counts braces,
  so a `= {}` default parameter or a multi-statement arrow function truncates the copy silently.
  Write a function a test extracts in the plain form.
- Browser tests (`*_ui.py`) use Playwright Chromium through a `browser` fixture
  (`_viewer_browser.py`: `opened_page(browser, viewport, lab=...)`, desktop and phone viewports).
- To look at a change by hand, run a scratch viewer on a free port (`uv run local.py --viewer
  --viewer-port <port>`), never on a port someone else's viewer uses.
