# Acceptance predicates and tiered compare

This page is the wire and storage contract for judging a compare run: the per-kernel acceptance predicate
(how close the outputs must be to the reference), the two tiers of evidence, and the verdict that every
client renders. The evaluator is `src/lineinfo_split/acceptance.py`. It is pure, fails closed, and imports
nothing from the serve.

## 1. Storage: `ref_config`

A kernel's predicate is stored in its aliases head in the item store (`serve/ref_ops.py`), and the version
view shows it as `ref_config[name]` (`versions.ref_config_of`):

```json
"ref_config": {
  "<name>": {
    "acceptance": {"tolerance": {"max_ulp": 1,
                                  "per_output": {"y": {"max_abs": 1e-6}}}},
    "authored_for_version_id": "v_...",   // the reference pin at authoring time
    "set_at": "<UTC time>"
  }
}
```

The predicate is not part of the version descriptor, because descriptors are immutable and a policy must not
be welded to content identity. Storing it per kernel name while recording the version it was authored
against surfaces both failure modes: a predicate kept per name only would silently survive a re-pin, and one
kept per version only would silently vanish.

**Staleness** is judged against the reference that actually ran as side 0 of the compare when
`ref == "ref"`. It is null for `"original"`, `"stated"`, an ad-hoc `v_...` or `patch:...` comparison, or when
no pinned version ran. It is judged from the same catalog snapshot that resolved the alias before dispatch,
so a re-pin and re-author during the GPU dispatch cannot judge side A's outputs under side B's predicate and
call it fresh. A predicate authored while no reference was pinned, and later used with `ref == "ref"`,
reports `predicate_stale: true`, because "authored unbound, now bound" is exactly the silent survival that
`authored_for_version_id` exists to surface.

## 2. Predicate schema

`acceptance.validate_predicate` checks this shape:

```json
{"tolerance": {
   "max_abs":  1e-6,            // tier 1, from compare[].max_abs_diff
   "max_rel":  1e-4,            // tier 1, from compare[].max_rel_diff
   "max_ulp":  1,               // tier 2, numscope ulp.p100
   "exact_pct": 99.5,           // tier 2, numscope exact fraction * 100
   "per_output": {"<buffer name>": { ...the same keys except per_output... }}
}}
```

- **Unknown keys are refused**, because a silently ignored key is a tolerance the author believes is enforced
  and is not. An empty tolerance is refused too.
- **`post_quant`** (NVFP4 post-quantization exactness) is refused by name: "post_quant is not available in
  this build (no NVFP4 comparator)". No NVFP4 comparator ships with numscope, so the key could never be
  evaluated. A predicate stored before the refusal fails every verdict with the same reason, because evaluate
  validates again, and never passes vacuously.
- **`exact_pct` thresholds finer than the readback** are refused. With the default 512-sample readback, a
  `pct` below 100 with `100 - pct < 100/512` (about 0.195) is refused when it is authored, and again at
  evaluation against the actual per-buffer `read_back`. `100` is always allowed, since zero mismatches can
  be expressed.
- **Scope.** A flat tolerance applies to every output, and `per_output[name]` replaces it wholesale for that
  output. An output that is neither named nor covered by a flat tolerance requires bit identity: the compare
  row's own `within_tol` does not apply under a pinned predicate.
- **Integers.** `max_abs` on an integer buffer is judged on the exact difference
  (`compare[].max_abs_diff_int`), never on the float `max_abs_diff`, which rounds past 2^53. An integer row
  without the exact value is refused there.
- **Finite thresholds.** `max_abs`, `max_rel` and `max_ulp` must be finite, because `1e309` parses to
  Infinity, and `inf <= inf` would accept a non-finite difference.
- **Tier-2 evidence must cohere with the compare it certifies**, or the check fails closed: `n == read_back`
  (a 1-element report certifies nothing about a 512-element compare), the exact-path accounting must add up
  (`0 <= exact <= n` and `exact + mismatch == n`), and fractions lie in [0, 1]. Pathologies are fatal on
  their own: numscope's ULP percentiles and exact fractions cover finite pairs only, so a spurious NaN is
  invisible to them. A tolerance relaxes magnitude, never validity.
- **Bit identity means bit patterns.** `+0.0` against `-0.0` is a difference (observable through `1/x` or
  `copysign`), reported with `max_abs_diff` honestly 0.0, so a `max_abs` tolerance may accept what bit
  identity refuses.
- **Only compared elements are judged.** A run reads back a leading window of each buffer, and the worker
  hashes the whole buffer on each side (`compare[].compared` is `full`, `digest+window` or `window`). When
  the whole-buffer digests differ past the window (`tail_unverified`, `differs_beyond_window`), or a replay
  that needs the whole buffer has no digest (`unverified_beyond_window`), the predicate refuses: a
  `whole_buffer` check fails, and the reason names `run {same_as}` or a full compare. Equal whole-buffer
  digests establish identity only when the readback and the worker's comparison agree with them. A reported
  NaN mismatch rules out a pass, equal integer readbacks must also agree in their bytes, and a saved `full`
  row with a count must cover that count by readback or by a whole-buffer comparison. Older sample-only rows
  can still carry a sample basis in `notes` and `evaluated[name].basis`.
- **The default, with no predicate stored**, is the compare row's own per-buffer tolerance (`within_tol`):
  the plan's `tol` for that buffer, else its `atol` and `rtol`, else 1e-5. `identical` is still reported
  separately, and the reply's outcome turns the two into one word (below). A compare row without
  `within_tol` (an older response) keeps the bit-identical rule and fails closed. With zero absolute
  tolerance the measured maximum relative error must fit the relative tolerance, and with zero relative
  tolerance the maximum absolute error must fit the absolute tolerance.
- **The word a person reads comes from the server.** A compare's `outcome` carries `word`, one of
  "identical", "within tolerance", "identical in a sample" or "different" ("failed" when a check other than
  the outputs failed, and the state itself when the state claims nothing), and `tolerance`, whose `text`
  says what judged it. `serve/run_outcome.py:compare_word` is the only place that picks the word, and
  "identical" needs every judged buffer to be known identical, so a changed output never reads as equal. The
  History tree (from the stored record, whose older rows say only "passed"), the reference strip and panel,
  and the H5 Explorer's Diff tab (`h5_diff`'s `word` and `tolerance`, from `serve/run_outcome.py:diff_reading`)
  print these and word nothing themselves.

## 3. API

### `ref_config` (hermetic op)

- `{name}` reads: `{ok, stage: "done", name, ref_config: {...}|null, changed, current_ref_version_id,
  tolerance_rule, stale: bool|null, elapsed_ms}`. `tolerance_rule` says what judges a compare that has no
  predicate. `stale` is null with no stored predicate or no pin, true when the predicate was authored while
  no reference was pinned and one now is, and otherwise the result of comparing the recorded pin.
- `{name, acceptance: {...}}` validates with `validate_predicate`. A refusal answers
  `400 {ok: false, stage: "invalid", errors: [...]}` and stores nothing. On success the op stores
  `{acceptance, authored_for_version_id: <current pin or null>, set_at}` and returns the read shape with
  `changed: true`.
- `{name, clear: true}` removes the entry.

### `sassrun` in compare mode

- Each `run.compare[i]` carries `"role": "input"|"output"|null` (from `meta[i]["role"]`; null when the
  metadata predates roles, which consumers read as "output"). A plan's `outputs` list sets these roles on
  both sides ([LAUNCH_PLAN.md](LAUNCH_PLAN.md)).
- A row may carry `"not_judged": "<why>"` when the plan's `atol` is `acceptance.ALL_ACCEPTING_ATOL` (1e30) or
  more, or its `readback` is 0. `evaluate` lists such a row as `{role: "not_judged", why, skipped, verified:
  false}`: never a fail, never a pass and never counted. A pinned predicate still judges every output, so a
  plan cannot exempt a buffer from it.
- A row may carry `"sig_role"`, the signature's role where the plan's `outputs` changed it. Under a pinned
  predicate a row with `sig_role: "output"` is judged whatever its `role` (`acceptance.judged_as_output`),
  and the verdict lists it with `plan_role: "input"` and a note naming it.
- The request flag `"numscope": true` (off by default) turns on tier 2. Tier 2 also runs when the stored
  predicate needs tier-2 evidence (`max_ulp` or `exact_pct`), because the predicate is itself an explicit,
  recorded opt-in, and otherwise every client would have to know to set the flag or watch pinned predicates
  fail closed. With neither, tier 2 never runs and costs nothing.
- **Tier-2 mechanics.** After `compare_outputs`, while the outputs still hold raw Python floats (before
  sanitizing for JSON), the serve builds per-output numpy arrays in each buffer's real dtype, filtered to
  `role == "output"`, with the candidate being the patched or current side and the reference the reference
  or original side. It calls `numscope.compare_outputs(cand, ref, op=<name>, dtypes=...)`. bf16 values arrive
  widened to f32 and must be compared with `dtypes={name: "bfloat16"}`, or the ULP grid is wrong by 16
  mantissa bits. The reply gains:

  ```
  "numscope": {"report": <MultiOutputReport.summary(), sanitized>,
               "html_file": "items/capture/ns_<stem>/<stem>.numscope.html",
               "sampled": {"<output>": {"read_back": n, "count": total}}}
  ```

  If numscope cannot be imported, the block is `"numscope": {"stage": "unavailable"}`, never an op failure.
  The run keeps the report's inputs in a capture it owns, and the HTML report is rendered from them on the
  first open of `data/<html_file>` (`captures.numscope_html`), which the UI links. A failed render answers
  500 `numscope_render_failed`. The block carries only the evidence numscope computes (ULP and exactness).
- **The verdict** is always present in compare mode:

  ```
  "verdict": acceptance.evaluate(compare_raw,
                                  predicate=<stored acceptance or None>,
                                  numscope_summary=<summary or None>,
                                  expected_outputs=<see below>)
             + {"predicate_stale": bool|null,
                "authored_for_version_id": str|null}
  ```

  The serve evaluates the raw compare list, before sanitizing, and then sanitizes the whole block for the
  wire. `expected_outputs` holds the metadata names of every buffer position present in either side's
  outputs, so a position that one side dropped becomes a named failure instead of disappearing.

### `sass_diff` of a version against itself

When `a` resolves to the same immutable id as `b`, the reply is a success with `same_id: true`, empty
function lists and `identical: true`, so the reference strip shows the SASS as equal to the reference rather
than as an error.

### `numscope_diff` stays non-hermetic

Its inputs are host file paths outside the artifact work dir, and that, not GPU work, is why `--no-allow-run`
gates it (the module docstring of `serve/numscope_ops.py` says so). The tier-2 path above has no such
exposure, because it runs in memory over buffers the run already returned, inside `sassrun`.

## 4. Clients render, never re-derive

- `webui/refcompare.js` paints the outputs chip from `verdict.pass` and `verdict.reasons`. An empty or
  malformed compare arrives as a failed verdict with a reason, so it never reads green. With no predicate the
  strip looks as it always did. A pinned tolerance adds one small `tol` badge, and clicking the strip toggles
  one panel that shows the predicate JSON, the per-output `verdict.evaluated` rows, the sampling basis
  (`sampled.read_back` of `sampled.count` elements), staleness ("authored against a different reference")
  and an editor that posts to `ref_config`. A tier-2 chip shows numscope's headline ("N pathological, p99 ULP
  x") and links `data/<html_file>`.
- `webui/project.js` and `webui/sassedit.js` use `verdict` when it is present, and keep their local rules only
  as a fallback for old stored responses.

## 5. Limits

- There is no second dispatch with a larger readback. The window basis is stated, and a pinned predicate
  refuses a window whose whole-buffer digests differ (section 2). numscope does not run on the benchmark
  path, and there are no predicate types beyond the schema above.
- The serve and the web UI deploy from one tree (the serve reads `webui/` from disk on each request), so a
  mismatch between client and server is limited to a stale browser cache. Within that window an old cached
  `refcompare.js` against a new server can still paint a structurally empty compare of a scalar-only kernel
  green, because the reply stays `ok: true` and the old client ignores the failed `verdict`. This is
  accepted, because refusing structurally empty compares at the top level would change tier 1's meaning for
  every consumer to close a cache-lifetime gap.
