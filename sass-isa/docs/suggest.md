# The lenient assembler — oracle-verified "is-this-what-you-meant"

`tools/suggest.py` takes a SASS line the strict assembler refuses and says what
the writer probably meant, built on the modcombo token→variant index
(`tools/modcombo.py`). The viewer serves it as `POST /api/suggest`
(viewer/docs/SERVER.md). Three strictly separated layers; the lower ones never
know the upper ones exist.

```
tools/suggest_llm.py   OPTIONAL re-rank/annotate, env-gated, stubbed model
        │                (SASS_SUGGEST_LLM; breaches fall back loudly)
tools/suggest.py       deterministic engine: candidates + verification +
        │                diagnosis + completions.  NO model call, ever.
tools/sass_assemble.py the strict assembler (fail-closed, S1 oracle check)
tools/modcombo.py      the schema's own carrier tables (SupportIndex)
```

## What a suggestion IS

For an input the strict assembler refuses, a suggestion is a **concrete
alternative text** with:

* the byte-level result (`ic_hex`, `vk`) it assembles to,
* a diff against the input (`edits`, human-readable, one line per edit),
* the strict failing reason it resolves (`resolves`, when derived from one),
* a verification status that was EARNED, not claimed:

* a `semantic_delta` + `risk` tier (below),
* `verify: "oracle-confirmed"` — nvdisasm, probed **by this engine** over the
  produced word, printed the suggestion's own text.

### Three outcomes, decided by nvdisasm — not by the strict gate

The gate accepts a row when the oracle's text matches EITHER the request or
the schema's canonical spelling, so its pass is not evidence for what we
display.  Every produced word is therefore read back in one independent probe
(`Suggester._oracle_texts`), and the reading routes the candidate:

| nvdisasm prints | where it goes | shown as |
|---|---|---|
| the candidate text | `suggestions` | a did-you-mean correction |
| the **author's own input** | `encodes_input` + a `schema-writer-defect` diagnosis | **never** a correction: "your text is nvdisasm-canonical; the schema spells these bytes differently" — the alternate spelling is an internal alias, marked `presentation: not-a-correction` |
| a third text, or nothing (illegal word) | `schema_disagreements` (count + ≤3 examples) | not shown |

That middle row matters most on the sm_80 `LDG` class, where
offering our `.64`-at-the-head spelling as "did you mean" would tell an author
that correct NVIDIA syntax is wrong.

A `tripwires` list catches the one way this can still lie: the assembler keeps
each row's FIRST oracle refusal while later retry rounds re-assemble the row,
so if `(ic, oracle_sass)` ever came from different rounds the claim would be
about bytes nobody probed.  Our probe of that exact word is the check; a
disagreement drops the candidate and records the pairing defect.

### Semantic risk, abstention, and `auto_apply_id`

Edit cost cannot tell a typo from a change of load width, signedness, cache
policy, scope, rounding, saturation or predicate — so every correction carries
`semantic_delta` (`added` / `removed` / **`moved`** tokens, classified) and a
`risk` of `typo` or `semantic`.  Rules:

* `semantic` rows sort below every `typo` row and always set
  `requires_confirmation`.
* `auto_apply_id` is `None` — the engine ABSTAINS, with a reason — when the
  best row changes meaning (`semantic-change`), loses a token the author wrote
  (`information-loss`), ties with a materially different repair (`ambiguous`:
  `.T16` is one edit from both `.S16` and `.U16`), or the input turns out to
  be nvdisasm-canonical (`input-is-canonical`: nothing to correct).
* Three things a token-set diff cannot see, and all three are measured
  defects, not hypotheticals:
  - MOVED tokens. `LDG.E R24,[R14.64+0x100]` → `LDG.E.64 R24,[R14+0x100]`
    keeps every token and swaps a 32-bit load from a 64-bit address for a
    64-bit load from a 32-bit address. `attachment` + `width`.
  - WHICH OCCURRENCE. `FFMA R0, R1.reuse, R1, R2` → `FFMA R0, R1, R1.reuse,
    R2` moves the reuse hint between two registers with the same name;
    placements are keyed by atom occurrence, not spelling.
  - OPERAND ARITY. `LEA.X R15, R2, c[0][0x19c], R15, 0x3, P3` → `LEA.X R15,
    R2, c[0][0x19c], 0x3, P3` drops a source that is also the destination, so
    the token set is unchanged; atom occurrence COUNTS are compared too.

`auto_apply_id` is computed before the optional LLM layer runs and is never
moved by it.

### PC-relative: `unsupported-context`

A branch/call/RET target renders against the instruction ADDRESS, which a
single-instruction request does not carry (the assembler masks exactly that
immediate).  No round-trip claim is possible, so the payload returns
`verdict: "unsupported-context"` with a remedy instead of suggestions, and
PC-relative *candidates* are dropped as well.

## Candidate families (deterministic, schema-derived)

| family | source | example |
|---|---|---|
| `adopt` | the refusal's own `canonical '<text>' != input` / `decoded '<text>'` payload, or the OracleMismatch's nvdisasm reading | `LDG.E R24, [R14.64+0x100]` → `LDG.E.64 R24, [R14+0x100]` |
| `fuse` | stacked per-bit flag tokens whose bit UNION hits a fused group value of a same-base variant | `R2.H1.B1` → `R2.B3` (the F2FP selector class) |
| `move` | a dotted token moved head↔operand/atom↔atom, only where a same-base carrier can PRINT it at the target position | `[R4.64]` → `.64` head |
| `permute` | bracket address atoms reordered (≤3 atoms, ≤6 orders) | `[R4+UR8]` → `[UR8+R4]` |
| `subst` | UNKNOWN token → nearest tokens in the position's real alphabet (edit distance ≤2) | `.STRNG` → `.STRONG` |
| `drop` | unknown token removed (ranked last) | |

Bounded: ≤64 candidates, one `assemble_batch` (pipelined), one batched
oracle probe.  Warm-call budget <1 s is a pinned test
(`test_suggest.py::EndToEnd::test_warm_call_is_sub_second`).

## Diagnosis — when no suggestion is honest

The sm_80 assembly failures (`no writer for missing token 'U16'/'64'/...`)
are genuine writer gaps: the schema DECODES the token (a decode-only carrier
shape) but no assembler writer exists.  Faking a repair there would be the
confident-wrongness defect class.  Instead the payload carries:

* `writer-gap` — the assembler's own refusal, corroborated by the carrier
  rows (label, `where`, window bits, example vk) that print the token on the
  decode side.  On that evidence the schema producer is the thing to fix.
* `gated-token` — every carrier that prints the token does so only under a
  render precondition (`when`).  "The gate is unsatisfied by THIS line" and
  "the writer for the gated shape is missing" are indistinguishable from one
  refusal, so the finding names both and claims neither.
* `attachment-writer-gap` — the schema can write every token of the line, but
  its writer only places one of them where its own DECODER does not.  The
  refusal carries the decode, so the moved token is named exactly.  This is
  the `LDG` class above, and sm_80's largest single defect family (249 of 755
  failing rows).
* `operand-shape` — the variants the strict assembler TRIED left the address
  atoms unmatched (the operand-form sibling of a token writer gap).  Stated
  existentially: it is not a proof that no variant anywhere absorbs them.
* `input-oracle-mismatch` — the input's OWN bytes are read by nvdisasm as a
  different instruction: the schema's writer and the oracle disagree.

Every finding carries `from_primary`: the strict assembler contributes one
refusal per candidate VARIANT, so a reason can describe a variant the author
never asked for.  Only findings from the preferred candidate's refusal (the
one the round trip records) count as coverage — measured on sm_80, an
alternative candidate's "unmatched sub-operand atom" was otherwise firing an
`operand-shape` diagnosis on 755/755 rows.
* `no-carrier` — no carrier of any same-base variant prints the token on
  this arch; nearest alphabet tokens listed.
* `unknown-token` / `unknown-mnemonic` — with nearest spellings.
* `schema-writer-defect` — the `encodes_input` case above.

## Surfaces

* **CLI**: `python3 tools/suggest.py suggest --arch sm_103a --text '...'`
  (also `--schema <path>` for out-of-tree schemas, `--json`);
  `python3 tools/suggest.py complete --mnemonic LDG --mods E,128` — legal
  completions per carrier with window evidence.
* **Strict assembler opt-in**: `sass_assemble.py --suggest[=K] <schema> '<line>'`
  — prints repairs/diagnosis to stderr after the FAIL lines; advisory only,
  never masks the failure, exceptions isolated.
* **Viewer**: `GET /api/complete?mnemonic=&mods=&arch=` (pure schema, never
  shells nvdisasm — safe per keystroke; every offered token carries its
  provenance tier) and `POST /api/suggest {arch?, text, k?, control?}`
  (heavy-slot bounded, LRU-cached per (arch, schema sha, schema OBJECT
  identity, SUGGEST_VERSION, text, k, control)).  `control` is the
  stall/yield/barrier word: bits 105-121 are NOT in SASS text, so without it
  every `ic_hex` carries assembler defaults and the payload says so
  (`control_source`, `control_note`).  Same two cost classes as the
  `/api/modcombo` + `/api/modcombo_synth` pair.
* **Library**: `suggest.Suggester(schema_path).suggest(text, control=...)`;
  `suggest.completions(schema, mnemonic, mods)`.

## The LLM layer (optional by construction)

`tools/suggest_llm.py` — OFF unless `SASS_SUGGEST_LLM` is truthy; the model
command itself comes from `SASS_SUGGEST_LLM_CMD` (JSON on stdin/stdout) and
is absent by default (identity stub).  Contract: the response may only
reorder / drop / annotate the deterministic suggestions by id
(`{"order": [...], "notes": {...}}`).  Any invented id, duplicate, or
malformed note is `LLMContractError` → deterministic order kept, breach
recorded in `payload["llm"]`.  The context pack sent to the model is
schema-free: the model has no authority over legality, so it never sees the
evidence either.  Every breach shape is pinned in
`test_suggest.py::LLMBoundary`.

Prose from the model is validated as prose: a note that spells something
shaped like a SASS instruction is a contract breach, because a suggestion the
engine never verified must not be copy-pasteable out of an annotation.  The
response is size-capped before it is parsed.
