# Comparison: symmetric value waves and correlation

CUDA Explorer can compare any two immutable kernel versions as a true reference
and candidate pair. The result combines static SASS alignment, lane-complete
dynamic values, provenance and correlation diagnostics without treating an
approximation as an execution fact. For an LLM, start from `explain`
([EXPLAIN.md](EXPLAIN.md)) or from `trace --text` and `trace-diff --text`.
For references, run comparisons and expected outputs, see
[COMPARISONS.md](COMPARISONS.md).

The implementation seams are:

- `comparison.py`: constructs `version@1`, `value-wave@1`, and
  `comparison@1`;
- the browser diff-wave view: renders the same `comparison@1` artifact rather
  than maintaining a separate interpretation of the data. One limit is the
  page's own: an integer past 2^53 reaches it rounded to a double, so its lane
  matrix draws two such values that parse alike as `unsure`, never `equal`
  (a float lane is a double on both sides and stays exact); the value-wave
  metric compares them exactly.

## Pair model: any A versus any B

`A` is the selected reference and `B` is the selected candidate. Neither side
means "original" or "current" in the artifact contract: a UI may pin any
snapshot as the reference and compare the live version, an older snapshot, a
compiler variant, or another branch against it. Mutable artifact names and
`current:<name>` selectors are snapshotted from the bytes that are current at
request time; an immutable `v_…` ID or derived-version alias resolves only to
its frozen resources.

```python
from lineinfo_split.comparison import build_comparison
from lineinfo_split.versions import version_descriptor

reference = version_descriptor(
    artifact_a, artifact_file="artifacts/baseline.json", label="baseline")
candidate = version_descriptor(
    artifact_b, artifact_file="artifacts/current.json", label="current")
comparison = build_comparison(
    artifact_a,
    artifact_b,
    reference=reference,
    candidate=candidate,
    trace_a=source_trace_a,
    trace_b=source_trace_b,
    sass_trace_a=sass_trace_a,
    sass_trace_b=sass_trace_b,
)
```

A `version@1` descriptor carries stable artifact, source-attribution, and
function-SASS hashes plus target, lineage, compile, resource, and capability
metadata. A `comparison@1` ID is derived from both version identities,
artifact hashes, and supplied traces; its `created_at` timestamp is not part
of that identity. Rebuilding the same pair with the same observations
therefore addresses the same comparison.

Successful same-size patches, length edits, whole-function SASS text edits,
and KernelBox reschedules are also catalogued as immutable versions. A derived
version carries its parent/edit lineage and a byte-exact frozen cubin.
Length/text/reschedule variants are freshly disassembled; source attribution
is retained only for rows whose address and SASS text are unchanged. Their
capabilities therefore distinguish exact raw cubin/static SASS from inherited,
not-recertified dataflow or latency analysis. Recompiling the original C++
source is not represented as a source trace of a cubin-derived version.

## Artifact contracts

`lineinfo-split/comparison@1` is the self-contained pair envelope:

- `reference` and `candidate` are immutable `version@1` descriptors;
- `a` and `b` are slim static artifacts containing the source-part and SASS
  rows needed for joins;
- `match` is the labeled structural `match@1` alignment;
- `value_wave` is the symmetric dynamic comparison;
- `has_values` is true only when at least one static alignment row actually
  links to a non-empty observed source or direct-SASS series. Merely supplying
  a trace envelope, matching trace metadata, or an empty capture does not set
  it. One-sided observed rows do set it; comparability is a separate, stricter
  field.

`lineinfo-split/value-wave@1` contains:

- `sides.a/b.series`: deduplicated series with dynamic instances keyed by
  `(warp, iter, occurrence)` and exact `[[lane, value], ...]` cells. A
  source-projected instance also carries its records' probe `type`, or
  `types` (lane → type) when its lanes recorded more than one. Two cells are
  equal only with one type where both carry one, as the trace diff compares
  (`trace.same_value`): an `i32` 1 and a `u32` 1 are two values, and a
  first divergence between them names `a_type` and `b_type`;
- `alignments`: every matched and unmatched static SASS row linked to its A/B
  series and, only when observable and launch domains agree, a metric;
- `metrics`: equality, domain, correlation, error, and first-difference data
  for each paired series;
- `summary`: scalar coverage and divergence counts plus the earliest observed
  divergence across either side;
- `provenance`: capture meaning, fidelity/comparability, caveats, and
  `launch_domains`: each observable's own cross-side launch/input check,
  `{compatible, note}` for `source-projected` and `sass-direct`
  (`comparability` speaks for the wave's primary observable only).

The static matcher is intentionally not total. Unmatched SASS and one-sided
value domains remain explicit instead of being forced into a plausible pair.
This includes instructions in wholly unmatched functions, labeled
`a-function-only` or `b-function-only`. A first divergence may be a changed
common cell, an A-only cell, or a B-only cell. It is ordered by the minimum
available per-side observed sequence, with A winning an exact sequence tie;
the record retains `a_seq`, `b_seq`, `ordering_side`, and `ordering_seq`,
and names where it happened: `metric`, `a_series`/`b_series`, and each side's
`label`, source `line` or SASS `pc` when the series has one (`a_label`,
`a_line`, `b_pc`, ...).
Cross-side and cross-warp sequence order is observational, not a stable causal
total order.

## Value provenance and trust

Each side of an aligned row is one of:

- `sass-direct`: raw destination bits captured at the traced SASS PC. This is
  the preferred row value when both sides contain it.
- `source-projected`: a C++ sub-expression observation projected through the
  row's line-info part attribution. It is useful semantic context, but is not
  a claim that the row's destination register was captured at that PC.
- `unobserved`: no value series is available for the row.

The combined row is `mixed-provenance` when one side is direct and the other
projected. Both values remain visible, but the automatic A/B metric is
withheld because they are different observables. A complete wave can have
mode `hybrid` when direct values cover some rows and projected values provide
context for others.

Direct-SASS comparability is `comparable` only when both fidelity gates pass,
neither capture is clamped, and the launch/input domains agree. A failed gate
yields `invalid-fidelity`; a clamp yields `partial-clamped`; incompatible
geometry or inputs yield `incompatible-launch-domain`. Source projection is
`comparable-projected` only with traces on both sides and matching launch/input
domains, only when neither capture is partial, and only when at least one
aligned pair has a shared, commonly observed cell. A partial source capture
(`trace.partial_reasons`: a probe-buffer overflow, a saturated counter, the
device cap, a hang) agrees with the other side over its kept records only,
as a clamped direct capture does: it yields `partial-capture` with
`a_partial`/`b_partial`, a caveat naming what each side dropped, and each
side's `coverage.partial` lists the reasons. Direct comparability likewise
requires a shared directly observed cell, not merely two successful trace
envelopes. Otherwise values remain inspectable but cross-side statistics are
withheld.

New source and exact-SASS captures carry the same
`lineinfo-split/deterministic-input@1` input model. Its SHA-256 fingerprints
the normalized kernel parameter types in ABI order and the versioned seeded
input generator; parameter names and grid/block geometry are deliberately
excluded. Geometry remains an independently checked domain field. When either
capture has an explicit fingerprint, both sides must have complete, equal
fingerprints or metrics are withheld. Two older captures with no fingerprint
remain mutually compatible when grid/block match, with an explicit legacy
deterministic-input note; a fingerprint missing on only one side is not
silently treated as compatible.

Source traces are accepted for automatic comparison only when the catalog and
payload bind them to the exact immutable version ID, the complete artifact
SHA-256, the source hash, and the trace-content SHA-256. The complete artifact
hash covers the multi-file generation and generated attribution, not only the
main CUDA source text. Direct traces are similarly content-verified and must
name the exact version and the SHA-256 of the frozen cubin that was actually
executed. A stale or tampered trace is skipped with a note instead of being
silently attached to a nearby version.

The current direct tracer covers in-scope destination GPR, uniform-register,
predicate, and path-only events. Its artifact records the exact limitations:
control-transfer paths are implied, environment-tainted R1-derived producers
are excluded, very wide GPR destinations are clipped at eight registers, and
a capacity clamp marks the result partial. Uncaptured instructions are shown
as unobserved, never synthesized as zero.

Each alignment also carries `a_direct_state` and `b_direct_state`. The states
distinguish `dynamically-observed`, `in-scope-unexecuted`, and
`outside-tracer-scope`; `no-direct-capture`, `different-function`, and
`no-row` explain why those execution states do not apply. In particular, an
in-scope instruction that did not execute is not conflated with an instruction
the tracer could not observe.

For a path-only event (`class: "none"`), the series encoding is
`active-mask`. Each active lane is materialized as the boolean observation
`true`, and the hexadecimal active mask is retained on the instance. Inactive
lanes are absent domain cells rather than fabricated `false` register values,
so mask divergence appears honestly as A-only/B-only lane membership.

Always carry this provenance into a screenshot, report, or model prompt.
Visual proximity between a projected waveform and a SASS row does not turn it
into a direct register observation.

## Exact capture of an immutable version

Use the capture endpoint to execute the frozen cubin belonging to any runnable
catalogued version, including a cubin-derived patch/edit/reschedule:

```json
POST /api/sass_capture
{
  "version": "v_…",
  "kernel": "kernel_name",
  "grid": [1, 1, 1],
  "block": [32, 1, 1],
  "max_slots": 512,
  "classes": ["gpr", "ur", "pred", "none"]
}
```

`version` may be an immutable ID or a catalogued immutable alias. The server
integrity-checks the frozen artifact and cubin, requires `kernel` to be one of
that version's functions, and derives only the launch signature from the
frozen source snapshot. `sass_vtrace` then runs against the frozen cubin bytes,
not a recompilation. The normalized `sass-trace@1` is content-addressed and
records the exact version ID, complete artifact/source hashes, captured cubin
hash, deterministic input-model fingerprint, launch domain, fidelity,
coverage, and clamp state. It is stored as a capture item (listed in the
`sindex.json` view), and a later `/api/compare` auto-selects it only for that
exact version.

**Reading a comparison as text.** `compare {a, b, format: "text"}` adds
the first page of the aligned rows to its reply (the `/mcp` default):
one line a row, `row a b tier | A sass | B sass | values`, where
`values` is the row's metric (`relation different/common differ`, one-sided
cells, the largest absolute difference, the lanes that changed), under one
header per function pair. `changed_only` (default true) keeps the rows
whose SASS text differs, that one side lacks, or whose values differ;
`limit` (64) sizes the page; `format: "json"` gives the rows as objects.
`comparison_get {comparison, offset, limit, changed_only, format}` pages a
stored comparison (by its `comparison_id` or file) with the same rows and a
`head` (the two version ids, the value wave's summary, its caveats, the
per-function match statistics); `series: true` lists instead every value
series of both sides (`side series provenance where instances label`),
the `{side, series}` pairs `correlate` takes. Both are hermetic:
`comparison_get` reads the stored file and never recomputes it, and only
while the file hashes to the `comparison_sha256` that compare recorded in
the comparison's catalog entry (the `mindex.json` view; `comparison_stale` otherwise; a comparison stored before the
catalog kept hashes refuses `comparison_unverified`: run compare again).

This operation executes GPU code and obeys the server's run gate. No visible
GPU, an unsupported launch signature, failed resource integrity, or a disabled
run capability returns a structured refusal and never substitutes a simulated
waveform. Capturing A and B with the same grid/block domain, then comparing
their immutable IDs, is the direct every-lane SASS waveform workflow; the
shared fingerprint verifies that both captures also used the same deterministic
input model.

The input half of that check is one function, `trace.input_identity`, and
the trace diff and the part matcher ask it too, so no reader confirms what
another withholds. Fingerprints must be equal; a capture without one never
pairs with a capture that has one; two captures without one (from before
fingerprints) are taken to share the legacy input model, and the note says
so. Only an absent `input_model` (or null) is such a capture: one that is
present but empty or has no sha256 is incomplete and pairs with nothing.
The fingerprint covers clang's canonical parameter type spellings,
qualifiers included, but a qualifier never changes the seeded bytes. So
when two fingerprints differ, the identities are compared again with
`const`, `volatile` and the `restrict` spellings dropped from the parameter
types. If nothing else differs, the inputs are the same, and the note names
the parameter. The stored sha256 is never rewritten, so old captures keep
pairing. When the inputs differ, the wave withholds its metrics
(`incompatible-launch-domain`), the diff's `summary.identical` is false with
`summary.inputs` saying why, and every matched pair with values is
`inputs-differ`.

## Equality, correlation, and error

The equality/domain fields are the verdict-bearing data. Common typed values
are compared by their encoded value bits; direct SASS values are compared as
raw hexadecimal bits. `a_only` and `b_only` are execution-domain differences,
not missing zeroes.

Correlation fields are diagnostics for *how* divergent values move together,
not proof of semantic equivalence:

| field | meaning |
|---|---|
| `pearson` | linear correlation over common finite typed values |
| `spearman` | rank/monotonic correlation, with average ranks for ties |
| `slope`, `intercept` | least-squares fit `B ≈ slope*A + intercept` |
| `r2` | coefficient of determination for that fit |
| `max_abs`, `mean_abs`, `max_rel` | typed numeric error magnitudes |
| `bit_agreement` | mean fraction of equal bits per common raw-bit cell |

Numeric-fit fields are `null` for raw-bit series. `bit_agreement` is `null`
for typed series. A correlation or fit may also be `null` when there are too
few finite samples or insufficient variance. For example, perfect correlation
with a non-unit slope still means that values differ; exact equality and
domain counts decide that verdict.

Per-lane behavior is summarized in each metric's `lanes` and
`changed_lanes` ranges. Exact lane values are stored once, in each series'
`instances`.

## Correlating any waveform against every other waveform

Matched-row metrics are deliberately strict. For exploratory debugging across
SASS instructions and C++ sub-expressions, use the bounded one-to-many
correlation surface:

```json
POST /api/correlate
{
  "comparison": "cmp_…",
  "anchor": {"side": "a", "series": 17},
  "against": "both",
  "top_k": 12,
  "min_common": 3,
  "raw_interpretation": "auto"
}
```

The result joins cells only on exact `(warp, iter, occ, lane)` identity.
Sequence order or a similar-looking lane pattern never substitutes for a
shared domain. It reports overlap/Jaccard, exact equality, Pearson/Spearman,
affine fit, and either decoded numeric or width-aware Hamming/bit-agreement
metrics. Exact equality of typed cells needs one recorded `type` where both
carry one, as the value-wave metric does, and every common cell must
compare: a raw cell that does not parse leaves the pair short of
`identical`. A pair the value wave does not vouch for is never `identical`
either. Where it would be, its relation names the first failed gate, in the
wave's own order: `invalid-fidelity` (a direct capture whose fidelity gate
did not pass), `partial-capture` (a source capture's `coverage.partial`, a
clamped direct capture; a source coverage without `coverage.partial`, as in
a wave written before it, vouches for no completeness, since a device or
capture cap left no mark there, and names any `overflow`/`deadlock` flag
it has), then `incompatible-launch-domain` (a cross-side
pair of one observable whose `provenance.launch_domains` check failed; a
wave written before that field answers from its alignments'
`domain_compatible`, and with neither nothing vouches for the domain).
Such a result lists every reason in `identity_withheld` (`{gate, side,
why}`), and a partial capture also sets `complete: false` and `partial`
naming what each side dropped. Cross-layer SASS↔C++ numeric decoding occurs only when dtype and raw
width identify a defensible integer or IEEE-754 interpretation; provenance is
still reported as `cross-layer`.

This API cannot accidentally become an all-pairs quadratic job. It materializes
one anchor, scans candidates once, returns deterministic top-K results, and
enforces hard limits on candidates, cells per series, and total cell visits.
Pass explicit `candidates` lists to batch larger investigations. Correlation is
descriptive, not causal, and never replaces exact/domain verdicts.

## Offline CLI workflow

The complete offline CLI path is JSON-in/JSON-out:

```bash
kernelscope compare reference.json current.json \
  --trace-a reference.trace.json --trace-b current.trace.json \
  -o comparison.json
kernelscope correlate comparison.json --anchor a:17 --against both \
  --top-k 12 -o relationships.json
```

`compare` is hermetic: it compiles and executes nothing. It accepts two
existing `artifact@1` files and optional source/direct-SASS trace files, then
emits the same self-contained `comparison@1` consumed by the browser and HTTP
API. `correlate` exposes the bounded one-to-many engine directly; explicit
`--candidate a:ID` / `b:ID` options can be repeated for tightly scoped agent
queries. When no output file is supplied, each command writes only JSON to
stdout, so shell agents do not have to strip progress prose.

For broad relationship search over HTTP, ask `/api/correlate` for a small
top-K aggregate first, then fetch the `instances` of the returned series only.
This keeps exact lane arrays out of a prompt until they are needed.
