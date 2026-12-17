# Viewer evidence reference

How the viewer decides what evidence it may show: the axes, the `/api/archs` manifest, per-arch
assets and their producers, and the rules each surface keeps. Start with
[../README.md](../README.md); grep this file by topic. Paths: `server/` is `viewer/server/`, and
`tools/` means `sass-isa/tools/`. A test named without a folder is one of the viewer's tests.
The rules are strict because a confident wrong answer about an instruction costs a reader more
than a missing one.

## The axes

| Axis | Question | Artifact (`schemas/<arch>/`) | Server |
|---|---|---|---|
| schema | what do the bits mean? | `schema.json` (nvdisasm-derived) | `app.py`, `decode.py` |
| proof | does the engine decode and round-trip the whole corpus? | `proof.json` (the shipped schemas carry none) | `evidence.py:_arch_proof` |
| attestation | did a real compiler emit this variant? | `corpus_attest.json` | `evidence.py:_attest` |
| coverage | how many corpus rows route here? | `coverage_by_variant.json`, rollup `coverage.json` | `evidence.py` |
| witnesses | a certified word for each variant | `witnesses.json` (served from the witness root) | `witness.py` |
| legality | will the SM run it? | `silicon_legality.json` | `evidence.py:_legality` |
| measured | how fast, which pipe, what latency? | `measured/data/isa/<arch>/` (not under `schemas/`) | `measured.py` |

Every variant-keyed axis binds the schema the process decodes with: an artifact whose `_meta`
arch or schema sha256 disagrees is suppressed, with the reason in `/api/archs`
`archs[].suppressed`. Variant keys are schema-local, so a stale artifact could pin a verdict on the
wrong variant. Two exceptions. An explicit JDI preview: a `proof.json` whose `just_do_it` has
`enabled` and `non_default` true (`_preview_allows_stale_evidence`), which labels itself unsafe; it
is not a way to earn a proof. And the measured axis: a stale census loses only its variant-keyed index; its
opcode-keyed data still serves, and its pipe records carry over only through a verified rekey
("Binding to the served schema" below).

## `/api/archs`, the truth manifest

`server/assets.py:api_archs`. Per arch: `primary`, `loaded`, `schema_sha256` (what the decoder
loaded), `capabilities` (the order is `_CAPABILITY_ORDER`), `assets` (URLs), `suppressed`
(reasons), `proof`, `attestation` (the headline plus `corpus_checked`), `counts`. Top level:
`current` (the primary), `corpus_warming` (until the boot warm finishes), `corpus_absent`,
`corpus_expected`, `corpus_error`, `corpus_degraded`, `f2fp`, and on a shared studio only (`VIEWER_SHARED`)
`shared` (true) and `shared_sentences` (the nvdisasm and Followed-by sentences the page shows).

- A capability is on only when its artifact is present, fresh and bound. A missing artifact is
  "no data", never zero coverage.
- Exact proof metadata must match the arch and the live schema's sha256 and carry positive,
  zero-failure audit and strong round-trip totals. It also binds the `sass` binary it was earned
  with (`evidence.assembler_binary_sha256`): a build no pin names shows `unpinned engine
  (<sha12>): evidence not earned`, any other build "proof binds another sass build", each with
  both shas and the fix where one works (`make sass-pinned` where it would install the pinned
  copy, or `SASS_SERVE_BIN` set to an older generation's binary per `tools/ruler.py`).
- Three kinds of arch: exact (proof binds), candidate (browsable, no exact claim, visibly
  candidate) and data-only (a corpus member with no schema: searchable, never routed through the
  primary's schema). `VIEWER_ABSENT_ARCH_NOTE` names why an arch ships no schema.
- An engine that inherits evidence (an ACCEPTED generation with an `inherits` record in
  `tools/ruler.py`) serves its parent's proof, which keeps binding the
  parent's sha256 (`ruler.binds`). The served proof then carries `inherited` (`engine`, `from`,
  `tier`, this arch's sampled `rows`, `probes`), and the badge reads `exact · inherited from
  <parent>` with a detail naming both engines and the check that tied them.
- `attestation.corpus_checked`: true when this host re-hashed the corpus the attestation names;
  false when that row cache is absent here, so the attestation stands on its schema and
  modifier-order bindings alone.
- The corpus-decode headline is strict: `rows_agree` with `basis: "identical"` (decode text equals
  nvdisasm after the sanctioned branch and relocation normalisation; a row nvdisasm itself refuses
  counts as agreement when the schema declines it too). An attestation from an older audit falls
  back to `basis: "routed"` (`rows_decoded`). The page treats only an explicit
  `basis: "identical"` as strict, so a pre-basis server renders as routed. The arch picker shows a
  rate only for an arch below 100%. (`js_viewer_ux_headline.mjs`,
  `test_viewer_arch_spelling.py`.)
- Retired arches (`rsi_core.arches.DROPPED_ARCHS`) are out of the schema registry
  (`app.py:_discover_archs`), the matrix endpoints (`evidence.py:_attest_archs`) and the arch list,
  even when a corpus index for one is still mounted (`DroppedArchesStayOutTest` in
  `test_viewer_multiarch_backend.py`).

## Per-arch assets never fall back

- `server/assets.py:_arch_asset_path(app, arch, name)` resolves exactly `schemas/<arch>/<name>`
  for a served row of `tools/served_assets.py`, else `None`. No search order, primary default or
  sibling fallback: one SM's coverage, pipes, proof or samples shown for another would be a
  confident lie. Absence degrades (404, an omitted manifest URL, "No proof metadata").
- A flat URL (`/samples.json`, `/ptx_correlation.json`, ...) answers the primary's
  `schemas/<arch>/` file (`_primary_flat_asset`). The one viewer-root copy the server serves is
  the arch-neutral `viewer/descriptions.json` (`_ARCH_NEUTRAL_ASSETS`), and only while its stamp
  (`_artifact_arch_stamp`: realpath under `schemas/<arch>/`, else `_meta.arch`, else the arch in
  `_meta.schema`) names no other arch. The other data files in `viewer/` are legacy copies some
  producer scripts still write; the server does not read them.
- Flat `/schema.json` is the schema this process decodes (`_send_schema_payload`), not a static
  file. A shadow-root deployment (`viewer/` symlinked from elsewhere) once booted the page from one
  schema generation while the APIs answered from another, so every lookup missed. Pinned by
  `ArchAssetIsolationTest.test_flat_schema_url_is_the_schema_this_process_decodes_with`.
- Bare row-cache references in coverage metadata resolve under `$CORPUS_BUILD_DIR/<arch>/`, so
  same-named caches of different SMs cannot collide. Bundles validate the exact bytes the static
  server will choose, compressed siblings included.

## Producing per-arch assets

These files are produced by the ISA data pipeline, which is not part of this release: the release
ships them, finished, under `schemas/<arch>/`, and `tools/served_assets.py:ROWS` lists which ones the
viewer serves and what each binds. Notes for anyone who replaces one:

- Build to a staging tree and point the viewer at it (`VIEWER_SCHEMAS_DIR`, `VIEWER_SCHEMA_MAP`);
  never edit a served file by hand, because each binds the schema's sha256.
- A file that cannot be earned for an arch stays absent. The viewer then says "no data", which is
  true, rather than showing a neighbour's numbers.
- `tileir_correlation.json.gz` is one document for every arch, the same file copied to each.
- `variant_pipes.json`: an arch without measurements gets an `available: false` record, never a
  neighbour's numbers. The page reads neither pipe catalog (`test_variant_pipe_resolution.py`);
  `viewer/pipes.json` links sm_103a's for `tools/stall`.

## Silicon legality

`silicon_legality.json` (the same artifact `tools/sass_legality.py` and the assembler read) records what the SM did when an
encoding was launched. Keep the three refusal tiers apart:

| Tier | Who refuses | When you find out |
|---|---|---|
| assembler-rejected | `tools/sass_assemble.py` (fail closed) | locally, at once |
| oracle-rejected | nvdisasm, in context | at build time |
| SM-illegal | the GPU: `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715) after a clean nvdisasm decode | only on silicon |

`_legality(arch)` is lazy and identity-cached, and fails closed like `_attest`: an artifact whose
`_meta.arch` or 16-hex `_meta.schema_sha` (`sha256(schema.json)[:16]`) disagrees is suppressed
with a reason. Verdicts: `legal`, `sm-illegal`, `oracle-rejected`, `mixed`, `untested`.
`GET /api/legality?vk=|text=` and `/api/legality_matrix` mirror the attest pair;
`SASS_SILICON_LEGALITY` overrides the file for the primary arch only. The page no longer renders
legality, pipe or measured labels (the panels were retired), so these routes are API-only. Tests: `test_api_legality.py`.

## Measured silicon (the ISA census)

`/api/measured?vk=&base=` over `measured/data/isa/<arch>/` (root `WIKI_ISA_DATA`, else the
sibling walk-up, else absent). Rules,
which are the census's own:

1. Cadence is not peak. `throughput.json` solo `cyop` is a one-warp issue cadence, not a
   functional-unit peak. The 32-warp `occ1024` record is a separate, quieter row (per SM), never
   merged; the producer's `cyop_pooled_unreliable` is shown under that name.
2. The measured pipe (NCU attribution) prints beside the inherited one (`prior`, from
   `pipes.json`) with an agrees/differs badge, never instead of it.
3. Latency is only ever a producer → consumer pair; a ladder clean only on its last rung renders
   as `≤ N cy — unresolved`.
4. Laws carry their scope chip (`census-i32v1`) and print `unexplained_cells` as a headline.
5. Unmeasured must not look measured: a missing axis is a dim "not measured" row; an arch without
   a census shows no numbers (a measurement never transfers between SMs).

Binding to the served schema:

- Freshness is per key space: a census built against another `schema_sha` loses its variant-keyed
  index (throughput, pipe) and keeps the opcode-keyed axes (latency pairs, laws), tagged.
- The pipe axis may be re-keyed across a schema generation (`_pipe_rekey`): only through a
  tombstone verified `oracle-render-equivalent`; a merge collision refuses the whole arch; merge
  chains resolve, cycles refuse; carried records are tagged `rekeyed_from`, `rekey_verified`,
  `rekey_census_sha`. Cadence is never carried, even on a clean merge (several separately timed
  variants folded into one, or one variant timed twice with different answers, cannot be
  reconciled by a tolerance). It is lazy.
  Tests: `test_api_measured_pipe_rekey.py`.
- A record carrying `encoding` (the exact word measured, its gate decode and key, the arch and the
  manifest schema's sha256) never enters the key index.
  `_encoding_bind(arch)` routes the word under the schema this process decodes the arch with and
  compares our decode with the gate text. The states are `_ENC_BINDING_STATES` (served as
  `binding_states`); a `bound` record is served under the routed key, refused ones are listed
  (`binding_refused`, capped) and never raise a flag. `malformed` is decided by `_encoding_fault`,
  the viewer's copy of the census producer's own encoding check. Tests:
  `test_api_measured_encoding_binding.py`.

## PTX presence

`GET /api/ptx_presence` (`evidence.py:api_ptx_presence`) unions every arch's oracle-tier head
lists into one cross-SM index for the PTX ↔ SASS page's SM filter (each per-arch
`ptx_correlation` stamps only its own SM). Every known arch lands in exactly one state:
`covered_archs` (gave at least one head), `empty_archs` (readable, zero records; regenerate),
`unreadable_archs` (parse failed) or `missing_archs` (no artifact). One traversal,
`_ptx_oracle_evidence_heads`, both classifies the arch and builds the index, so the two cannot
disagree. A filter that cannot be judged fails closed and says how many heads it hid.
Tests: `test_api_ptx_presence.py`, `js_ptx_presence_logic.mjs`.

## F2FP layer model

`/api/f2fp`, `/api/f2fp_search`, `/api/f2fp_combo` read `viewer/db/f2fp_index.<arch>.json.gz`
(only the `.gz` is committed). Five arches
have one; the others show no F2FP surface, which is normal. `F2FP_INDEX_DIR` names the one
directory for every arch (no per-arch fallback). A resolution that finds no index at all prints one
loud startup line and sets `/api/archs` `f2fp.dark: true`: on a tree carrying the indexes that is
a misconfiguration (a shadow-tree deployment once went dark on every arch unnoticed). An alias is a
string in an encoding explanation and a census object in a variant profile: read it only through
`f2fpAliasText` / `f2fpAliasCensus`. A failure shows inline in the section and goes to
`console.error`; absence (`available: false`) hides it. Taxonomy and axes live in
`tools/f2fp/layers.py`, shared with `schema_decode.py --explain`. Tests:
`test_f2fp_layers.py`, `test_api_f2fp.py`, `js_f2fp_logic.mjs`,
`test_viewer_f2fp_ui.py`.

## Register R/W badges

Operand chips carry R / W / RW with a register width ("R ×2" a 64-bit pair, "×a-b" when the width
varies across modifier combinations). `schemas/<arch>/rw_annotations.json` routes corpus rows, classifies sampled texts with the
scheduler's `sass_rw.classify` and attributes the activity to operand slots. The page loads the
browsed arch's file (`loadRw`) and drops it unless it binds the served schema. A dim ∅ marks an
encoded register operand with no observed activity: a schema suspicion, not a failure.
Tests: `test_rw_annotate.py`, `js_rw_chip_logic.mjs`.
