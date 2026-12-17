# VARIANTS — alternative compilations, diffed against the base

`src/lineinfo_split/variants.py` + `cli variants` build named VARIANTS of a
kernel and diff each against the base build through the existing matching
layer (`match.match_artifacts`, `docs/MATCHING.md`) — answering "what does the
compiler do to THIS kernel if I change THAT one knob?" with the full
part-anchored SASS alignment instead of a raw disassembly diff.

```
lineinfo-split variants tests/kernels/loopy.cu --variant nounroll --variant fastmath --arch sm_89
```

Per variant this produces, under `--out` (default `webui/data`):

| file | what | catalog |
|---|---|---|
| `<kernel>__<variant>.json` | a standard `artifact@1` of the variant build (full split/parts/SASS treatment) + an additive `variant` provenance key | merged into `index.json` (entry carries `variant` + `base`) |
| `<kernel>__vs__<kernel>__<variant>.match.json` | a `matchview@1` diff base↔variant (JSON; the summary table below is its reading) | merged into `mindex.json` |

plus a compact terminal summary table (variant / kernel / split-identical /
insns base→variant / %matched / headline diffs). The base artifact is built in
`work/variants/base/` but NOT rewritten into the data dir — an existing
pipeline-produced `<kernel>.json` stays untouched. Exit codes: 0 = all
variants built and split-verified, 1 = a variant's split identity could not
be verified, 2 = error.

## The model: variant = source transform + compile-flag delta

The base builds with the fast-math default every build takes, and each
variant appends its delta to the base's flags (`--no-fast-math` gives an IEEE
base). `NVCC_APPEND_FLAGS` adds a flag but never takes one away, so on a
fast-math base the `fastmath` variant adds nothing, and its notes say so. A
variant artifact's `nvcc_flags` hold the appended delta too.

A `Variant` (registry `variants.VARIANTS`) names a SOURCE TRANSFORM plus a
COMPILE-FLAG delta. V1 ships:

| name | transform | flag delta |
|---|---|---|
| `nounroll` | inject `#pragma unroll 1` immediately before every loop statement (for / range-for / while / do) in device functions of the MAIN file | — |
| `o2` | — | device codegen at ptxas -O2 (appended `-Xptxas -O2`; ptxas takes the LAST `-O`, so it overrides the pipeline's default `-Xptxas -O3`) |
| `fastmath` | — | `--use_fast_math` |
| `maxrreg64` | — | `-maxrregcount=64` |

The variant source is written to `work/variants/<name>/<kernel>__<name>.cu`
(flag-only variants copy the source verbatim — the distinct filename gives the
artifact its `<kernel>__<variant>` identity, and the matcher corresponds the
renamed file by `files[]` order, noted per MATCHING.md). Two structural
properties are established rather than assumed:

- **closure mirroring**: the base artifact's project-file closure (headers)
  is mirrored byte-identical into the variant tree, so quoted includes
  resolve to the same headers, the headers are split like the base's, and
  the variant's `files[]` matches the base's in length and order — which is
  exactly what the matcher's file correspondence keys on (equal-length lists
  correspond by order; unequal lists would drop part correspondence for a
  perfectly ordinary `#include "h.h"` kernel). `-I <original dir>` remains as
  fallback for angle-bracket/parent-relative includes.
- **relocation purity**: the variant compiles a RENAMED copy under
  `work/variants/`, and path/name-sensitive source (`__FILE__` etc.) could
  change SASS from the move alone. Before attributing any diff to the
  variant delta, a verbatim copy at the variant location is compiled at BASE
  flags and SASS-diffed against the base source
  (`artifact.variant.relocation_check`); only `identical: true` licenses
  "the diff is the delta" — anything else is surfaced in the matchview
  `view_notes`, never silently.

### Flag plumbing is probed, never assumed

`pipeline.build_artifact` is used read-only and takes no free-form nvcc flags,
so flag deltas ride the documented `NVCC_APPEND_FLAGS` environment variable
(CUDA ≥ 11.5), set around the variant's build only — which reaches EVERY nvcc
invocation of that build, including the split-identity verification compiles
(exactly what the invariant needs: split and unsplit compile under the same
delta). Per the no-silent-heuristics rule, support is proven before use by a
TWO-SIDED probe at the requested arch: a control compile of a trivial kernel
with no appended flag must SUCCEED (else nothing can be concluded — e.g. the
arch itself is unsupported — and the variant refuses with that reason), and
the same compile with a bogus appended flag must FAIL (`nvcc --version`
ignores the variable, so only a real compile is evidence). If the bogus
compile succeeds (env ignored), flag variants REFUSE with a structured error
instead of silently rebuilding the base.

`o2` rides this same env path rather than `build_artifact(opt_ptxas=...)` for
an invariant-critical reason: the `opt_ptxas` parameter reaches the ARTIFACT
cubins but NOT the verification compiles inside `split_tree_verified`, whose
`opt` lands as nvcc's positional `-O` — a HOST-only flag (measured on this
toolchain: `nvcc -O0` leaves device code at the ptxas default, while
`-Xptxas -O0` changes it). Verifying at one device-opt while displaying
another would break the invariant. Appending `-Xptxas -O2` reaches every
compile, and ptxas takes the LAST `-O` (warning on redefinition), so the
split identity is proven at the variant's actual device-opt level; the
artifact's `ptxas_opt` label is corrected to match.

## THE INVARIANT — what is (and is not) claimed

**A variant is NOT SASS-identical to the base BY DESIGN** — that difference is
the product. The only identity claimed is WITHIN each variant: **the split of
the variant source is SASS-identical to the unsplit variant source**, proven
by the standard verification (`verify.split_tree_verified`) that
`build_artifact` runs, under the variant's own flags. That proof is
`artifact["verified"]` (echoed in the summary's split-identical column and in
`artifact.variant.invariant`). Never claim more: a variant whose split
identity cannot be verified exits 1 and says so.

The two guarantees compose: because split==unsplit holds on BOTH sides, the
base↔variant match is a diff of the real machine code of both configurations,
displayed with sub-expression provenance.

## nounroll: pragma injection rules

A standalone libclang visitor in `variants.py` (the splitter's parse machinery
— `clang_setup`, `cuda_shim`, `is_device_fn` — reused read-only; `splitter.py`
untouched) locates every for/range-for/while/do statement inside
`__global__`/`__device__` function definitions and inserts `#pragma unroll 1`
as its OWN line, indentation-matched, immediately above the loop line.
Conservative rules, all recorded in `artifact.variant.transform`
(`injected[]` / `skipped[]` with reasons) and in `notes`:

- **existing-pragma skip**: a loop already governed by ANY `#pragma unroll`
  spelling (bare, `unroll N`, `unroll(N)`) on the preceding lines — scanning
  upward over code-free lines and other pragma lines — is skipped. This also
  makes the transform IDEMPOTENT (re-running injects nothing). "Code-free" is
  decided on COMMENT-STRIPPED text (a real block-comment scanner, state
  carried across lines): `int x = 0; /* c */` is code and detaches a pragma
  above it, while a multi-line block comment does not. The stripper is
  quote-naive (a string literal containing `/*` can over-strip), whose worst
  consequence is a conservative, recorded skip — never a wrong injection.
- **multi-statement lines skip**: a loop that shares its line with preceding
  code (`if (p) for (...)`, `x = 1; while (...)`, the inner loop of a
  one-line nest) is skipped — a pragma inserted before that LINE would not
  immediately precede the LOOP.
- **keyword sanity**: if the reported extent does not literally start with a
  loop keyword (macro-expanded loops), skip + note.
- **main file only (V1)**: loops in headers (including toolkit headers) and
  in host functions are never touched; device-loop counts per other file are
  noted so nothing disappears silently. Loops inside extended device LAMBDAS
  are not visited either (the visitor walks named __global__/__device__
  function definitions, like the splitter).

Line mapping: insertions are computed on original coordinates and applied
bottom-up; each pragma occupies a fresh line, so no pre-existing line moves
horizontally. No `#line` directives are played — the variant is honest new
source, and the variant artifact's lineinfo is self-consistent because it
compiles (and displays) the variant source itself. `injected[].line` is the
original line, `injected[].out_line` the shifted one.

Interaction with the splitter: the split may hoist a for-init's temps between
the pragma and the `for` line, which would detach the pragma IN THE SPLIT
source only — but then split(variant) ≠ variant, the verification catches it,
and the per-statement fallback leaves that statement tracking-only. The
invariant machinery self-protects; nothing needs to special-case it.

## Reading a variant diff

The web page that drew these files (compare.html) is retired. In
CUDA Explorer, open the variant: its banner's **SASS vs base** sets B on the
state bar to the base's saved build. Only the SASS and Source panes diff a
variant against its base; run results (timing, NCU, Warp timeline, traces)
stay the variant's own. The button needs two things, and says which is
missing: the base's catalog row must record the same absolute source path
as the variant's `base_source` (a relative path is no proof), and the base
needs a saved build (a run or a rebuild on the serve saves one). The
`.match.json` file keeps the tiered alignment for scripts and the terminal
summary.
In the file, A is always the base, B the variant; `view_notes` restate this plus the EXACT
per-side split==unsplit verification status (never a categorical claim) and
any relocation-check caveat. Everything MATCHING.md says applies; the
variant-specific reading:

- **nounroll on an unrolled loop**: the base's unrolled copies fan **N-1**
  into the variant's rolled body — block groups of kind `N-1` and insn pairs
  with `kind: "N-1"`, `iter: 0..k-1` (occurrence order, per
  `method.iter_tags`). loopy at sm_89: 104 → 40 insns, the body FFMA carries
  7 base copies onto 1 variant instruction.
- **restructured beyond block matching**: a heavily unrolled straight-line
  body (gemm's x16 K-loop) may score below the block threshold against its
  rolled form; the matcher then honestly leaves the blocks unmatched rather
  than forcing a pairing — the summary surfaces this as
  `unmatched blocks A b2(61) / B b2(24)+b3(8)+b4(2)` and the file keeps the
  unmatched mass as unpaired rows. That residue IS the answer, not a
  failure to answer.
- **flag variants**: same-count, high-`exact`-tier matches with a handful of
  `anchored`/unmatched rows = localized codegen drift (fastmath's contracted
  math); 100% `exact` on equal counts = the knob did nothing for this kernel
  (ptxas -O2 vs -O3 on gemm is bitwise-identical — reported honestly, as in
  MATCHING.md).
- if a `#pragma unroll 1` did NOT change the SASS, the diff simply shows
  `no structural change` — some loops (data-dependent trip counts the
  compiler never unrolled, e.g. stencil5 which has no loop at all) are
  already "rolled"; the tool reports that, it does not manufacture a diff.

## Measured results (sm_89, an earlier CUDA toolkit)

| kernel | variant | split-identical | insns base→var | %matched A/B | headline |
|---|---|---|---|---|---|
| loopy | nounroll | yes | 104 → 40 | 62.5/82.5 | loop b2+b5+b8 x7 → b1 x1, 45 → 10 insns |
| loopy | fastmath | yes | 104 → 104 | 88.5/88.5 | 12/12 insns drifted inside 1-1 blocks |
| sgemm_tiled | nounroll | yes | 112 → 80 | 44.6/60.0 | unmatched blocks A b2(61) / B b2(24)+b3(8)+b4(2) — x16-unrolled K-loop body vs rolled loop, beyond block matching |
| sgemm_tiled | o2 | yes | 112 → 112 | 100/100 | no structural change (ptxas -O2 == -O3 here, degenerate — honest) |
| stencil5 | nounroll | yes | 40 → 40 | 100/100 | no loops in the kernel; nothing to prevent |
| stencil5 | fastmath | yes | 40 → 40 | 100/100 | no change (no div/sqrt/transcendentals; FMA contraction already active at -O3) |

## Future directions

- **CompileIQ integration** (named future target, not implemented): feed each
  variant's artifact + match into a compile-intelligence loop that proposes
  the NEXT variant to try (unroll factors, launch bounds, restrict/const
  annotations) from the measured structural deltas, closing the loop
  variant → diff → hypothesis → variant.
- Variant stacking (`nounroll+fastmath` as one build) and user-defined
  variants (a flags string / a source-patch file) — the `Variant` dataclass
  already models both axes.
- Per-variant latency comparison over matched pairs (MATCHING.md's
  cross-version latency note): `1-N` groups sum their N side before
  comparing.
- Value-layer verdicts for variants (`--trace` like `cli match`) — for
  `fastmath` the interesting outcome is precisely which sub-expressions
  change bits.
