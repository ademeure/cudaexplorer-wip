# METRICS: accuracy, defined once

Every accuracy claim in the ISA Viewer links here instead of restating a number. The decoder's
reference is NVIDIA's `nvdisasm`. A schema "scores X%" only ever means that X% of a set's rows
decode to *literal* nvdisasm agreement, with PC-relative branch targets normalized or excluded.

## Today's schemas: the corpus audit

The viewer's About page and its architecture picker read this audit from each arch's
`schemas/<arch>/corpus_attest.json` (its `_meta` block), which binds to that arch's
`schema.json` by sha256. The audit decodes every unique row of the arch's corpus, which is SASS
that a real compiler emitted for that arch (`source_class` `real-native`), and compares the
decode with nvdisasm's text for the same bytes.

| arch | rows audited | rows that agree with nvdisasm | rows nvdisasm refuses and the schema declines |
|---|---:|---:|---:|
| sm_75 | 34,484,663 | 34,484,663 | 160 |
| sm_80 | 97,811,563 | 97,811,563 | 0 |
| sm_89 | 32,012,487 | 32,012,487 | 0 |
| sm_90a | 121,036,317 | 121,036,317 | 1 |
| sm_100a | 117,002,743 | 117,002,743 | 1 |
| sm_103a | 36,485,748 | 36,485,748 | 1 |
| sm_120a | 96,581,802 | 96,581,802 | 1 |

The counts are `rows_total`, `rows_ok` and `rows_refused_agreed`. A row that nvdisasm itself
refuses (`__UNKNOWN_INSTRUCTION`) counts as agreement only when the schema declines it too.

The audit **rewards overfitting**, because a hand-patched schema can win here and still fail on
unseen encodings. Read it as a no-regress floor, never as a quality headline.

## How the viewer shows it

- **The headline.** The About page prints the share of corpus rows that agree with nvdisasm. It
  says "100%" only when the counts are equal, never from a rounded percentage, so an arch that is
  one row short shows `99.9999%`. The details under it give the row counts.
- **The architecture picker.** It appends the percentage to an SM's name only while that SM falls
  short of 100%.
- **Older artifacts.** An attestation without `rows_ok` only counts rows that route to a variant
  (basis `routed`), and the viewer says so instead of claiming text agreement.
- **Missing evidence.** When an arch ships no attestation, the viewer says the audit is
  unavailable. Unknown is never shown as zero or as a pass.

## Compiler probe outcomes

The compiler probe rollup (`coverage.json`) counts what happened to SASS written for each PTX
probe: exact decode agreement, a difference only in a relative branch target, a decode mismatch, no
matching variant, a decode error, a probe that ptxas rejected, or a probe that produced no SASS.
Rejected and empty probes never reached a decode comparison, so they stay out of the pass rate.
This repository does not ship the probe rollup, so the viewer reports it as unavailable.

## Unverified instruction keys

`schemas/<arch>/unverified.json` lists the instruction keys that appear in an external assembler
reference but in no cubin of the attestation corpus and no compiler probe. Their encodings are
inferred from the schema's solver and modifier masks without a ground-truth check against
nvdisasm. The About page shows the 30 opcodes with the most such keys.
