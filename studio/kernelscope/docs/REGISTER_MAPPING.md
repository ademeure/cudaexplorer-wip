# Register ↔ variable mapping: feasibility, approaches, and what we built

Goal: connect SASS **registers** to CUDA C++ **variables** (and sub-expressions),
ideally for the **optimized** code you actually profile, and assess how
reliable/precise/thorough this can be. Measured with an earlier CUDA toolkit.

## TL;DR

| Build | What the compiler emits about variables/registers | Mapping possible? |
|---|---|---|
| `-G` (= `-O0 -g`) | **Authoritative**: `.nv_debug_info_reg_sass` (PTX-reg ↔ SASS-reg per PC-range), `.nv_debug_info_reg_type`, `.debug_info` (var → PTX-reg) | **Yes, exact** — but code is unoptimized (not what you ship), with redundant register copies |
| `-O3 -lineinfo` | **Only** line table (`.debug_line`, no columns), embedded optimized PTX (`.nv_debug_ptx_txt`), param ABI (`.nv.info`) | **No variable/register debug at all** |

**`ptxas` refuses optimized + debug** (`"Optimized debugging not supported"`), and
`-g`/`-lineinfo` are mutually exclusive. So there is **no compiler-emitted
register↔variable map for optimized code** — that information is discarded.

The splitter is what makes a mapping possible anyway for optimized code (below).

## Approaches evaluated (and why most were rejected)

- **Value-correlation across the 32 warp lanes** (read each variable and each
  register per lane, match the 32-value vectors). *Rejected as a primary method*:
  fails on warp-uniform values, constants, dead variables, coincidental
  collisions, and `-G`'s redundant copies (e.g. `i`'s value matched R9/R10/R18).
  Only a spot cross-check at best.
- **`cuda-gdb info scope` / `info address`**: authoritatively reports a variable's
  home as a **PTX** register (`%r1`), *not* the SASS register; statically on a
  cubin it returns `$bad_register_number`. Useful only with a live context, and
  even then it doesn't print the SASS register.
- **`nvdisasm --print-life-ranges` (`-plr`)**: computes SASS register live-ranges
  (birth/death) statically — but **purely from SASS dataflow**, so it does **not**
  bridge to PTX or source. Its legitimate use is identifying which register an
  instruction defines and how long it lives, not what variable it is.
- **`nvdisasm --print-line-info-ptx` (`-gp`)**: bridges SASS-instruction → PTX-line.
  But the PTX `.loc` **columns do not distinguish sub-expressions** — every op of a
  complex statement shares one column (the statement start). So columns can't give
  sub-line attribution; **splitting is required**.
- **Decoding `.nv_debug_info_reg_sass`**: authoritative and decodable — but
  exists only at `-G`. A `-G` mode built on it, whose decode matched cuda-gdb on
  320 of 320 registers, was removed on 2026-09-23.

## What we built (optimized `-O3 -lineinfo`, static, no runtime)

The only authoritative thing at `-O3` is the **line table** (verified 100%
instruction coverage). The splitter makes it sub-expression-precise: each split
line defines exactly one value. So (`src/lineinfo_split/regmap.py`):

> For a split line *L* defining value *v*, *v*'s **home register** is the
> destination register of the **last** SASS instruction attributed to *L* by
> lineinfo. The destination registers of the *other* instructions on *L* are
> **connected** (related to computing *v*), not claimed to *be* *v*.

- **Imports are line-level.** An imported cubin (IMPORT_BINARY.md)
  never compiles its source, so it has no split lines. Its map
  (`regmap.build_line_register_map`, `level: "line"`) has one binding per source
  line its rows name, under the same home rule over the whole line. A line can
  compute several values, so its home is the line's last one, and the Bindings
  pane says the map is line-level.
- Destination registers are extracted by **SASS syntax** (strip an optional
  predicate guard; if the first operand is a GPR it's the dest; memory `[…]`,
  `P#`, `UR#`, `RZ` ⇒ no GPR dest) — no opcode tables.
- Every binding carries its **full instruction evidence**, so any case can be
  re-judged with full context (the project's
  no-heuristics principle).
- **Honest gaps, not fabrication**: FMA-contracted, CSE'd, and copy-elided values
  legitimately have *no* register and show `—` with zero instructions (e.g. in
  `complex_math`, `a[i]*b[i]` is fused into a later FFMA; the duplicate `a[i]`
  loads are CSE'd).
- **Contracted arithmetic (`classification: "contracted"`)** — a *refinement of the
  home rule*, added after the live cross-validator (`crossval`, below) refuted the
  naive "last attributed insn" home for `t0 = blockIdx.x * blockDim.x`. On sm_120
  that line's only attributed SASS is `S2UR UR4, SR_CTAID.X` + `LDC R7, c[0x0][0x360]`
  — pure operand *ingests*; the multiply is contracted into the **next** line's
  `IMAD R7, R7, UR4, R0`. The old rule named `R7` (which holds *blockDim.x*, an
  operand) as `t0`'s home — a live SASS-level trace disagreed 32-for-32. So an
  **arithmetic** part (the splitter's structural `arith` fact: binary
  `+ - * / % << >> & | ^` or unary `- ~` — a genuine combination of operands)
  whose every register-writing attributed instruction is a value-**ingest** op
  (`S2R/S2UR/CS2R/LDC/LDCU/LDG/LDS/LDL/LD/ULDC`) **and** that materialises **≥2
  distinct operand registers** is now classified `contracted`: no home, the ingest
  dests shown as *connected*, the (labeled-lexical) `fused_into` consumer inferred
  as for a fused value. An ingest dest is by definition an input operand, never a
  binary-op result, so a two-operand arithmetic line with no compute instruction
  can only be a contraction. The `≥2` guard is essential — see the limitation
  below.
- **Flagged limitation — loop unrolling**: it duplicates a line's instructions
  across iterations, so "the last instruction on *L*" is ambiguous. We surface the
  instruction-cluster count and flag `unrolled_suspect`; we do not guess.

Reliability: the *source attribution* (instruction → sub-expression) is as
authoritative as `-lineinfo` itself; the *home-register* choice is a clearly
labeled, static best-effort that splitting makes well-grounded (one value per
line). Runtime validation (cuda-gdb reading the register and comparing to the
expected value — which works on optimized code) is a planned enhancement, not
required for the static map.

## Live cross-validation (`crossval`) — a standing tripwire for the home rule

`src/lineinfo_split/crossval.py` (CLI: `lineinfo-split crossval <file.cu>
--kernel <k>`) is the first *live oracle* for the home-register best-effort. It
runs two fully independent value captures on identical inputs — the source-level
probe trace vs sass-isa's SASS-level `sass_vtrace` (a byte-level cubin edit)
— and, for every exactly-mapped `(sub-expression, iteration, lane)`, proves the
bits agree. Home claims whose opcode is *not* a plausible producer of the part's
source operation (its structural `load`/`cast`/`arith` fact plus its literal
operator token) are compared at an **advisory** tier: a disagreement there is reported as
`home_refuted[]` (evidence against the best-effort home) rather than a capture
mismatch. This is exactly how the `blockIdx.x * blockDim.x` mis-home above was
found. `extra-tests/kernelscope/test_crossval.py` runs it in CI-adjacent form (auto-skipped without
the GPU/tools); `test_contracted_home_is_not_claimed` is the regression that keeps
this class of bug from silently returning. To re-sweep every supported kernel:

```bash
for k in "saxpy.cu:saxpy" "stencil.cu:stencil5" "stencil_ref.cu:stencil_ref" \
         "stencil_bug.cu:stencil_bug" "rcpmix.cu:rcpmix" "loopy.cu:loopy"; do
  PYTHONPATH=src .venv/bin/python -m lineinfo_split.cli crossval \
    "tests/kernels/${k%%:*}" --kernel "${k##*:}"; done
```

After the `contracted` refinement the whole sweep reports **zero** `home_refuted`
findings (was 32 per kernel on the four `blockIdx.x*blockDim.x` kernels). Kernels
with FP64 transcendentals / division compile to `CALL/RET` subroutines that
`sass_edit` refuses to length-edit — crossval returns a structured
`vtrace-unsupported` verdict for those (an environment limit, not a mapping bug).

Each run works in a `run-*` directory of its own. A verdict that completed (ok,
or not ok with a mismatch, gate or clamp) names it as `workdir`: its split cubin,
seeds and trace data are the evidence, and it stays. A workdir keeps the newest
four of these and removes older ones as new ones land (`run_dirs.KEPT_RUN_DIRS`;
one holds up to 256 MiB of seeds and a capture of up to 16 MB). The seeds hold one
element per launched thread for each pointer parameter, so a run whose seeds
would pass the trace's cap (`KSCOPE_TRACE_SEED_MAX_BYTES`, 256 MiB over all its
buffers) refuses before it builds one (`seed_bytes_over_cap`), as the value
trace and `/api/sass_capture` do. A run that names no workdir, as the CLI's,
keeps them in `kscope-crossval-<uid>` under the temp dir, under the same cap. A
run that fails, or returns an error verdict, leaves nothing.

### Known limitation — single-operand contraction stays best-effort

The `contracted` reclassification requires **≥2** freshly-ingested operand
registers, because a *single* ingest dest can legitimately be the value:
identity/narrowing folds (`int t = n + 0;` → `LDC R7`; `p[i] & 0xffu` →
load-narrowed `LDG.E.U8 R9`; `threadIdx.x | 0` → `S2R R8`) leave the arithmetic
result *in* that ingest register. Locally — without solving instruction
fusion/scheduling — these are **indistinguishable** from a one-register
contraction. Concretely: on **sm_89**, `blockIdx.x * blockDim.x` compiles to
`S2R R2, SR_CTAID.X` with `blockDim.x` a *direct constant operand* of the next
line's IMAD (`IMAD R2, R2, c[0x0][0x0], R3`) — only **one** ingest register, so
the home stays the best-effort `R2` (which holds `blockIdx.x`, an operand). This
is the same mis-home class, deliberately **not** force-fixed: doing so would
mis-flag every genuine identity/narrowing fold. It is honestly labeled (the home
remains a documented best-effort, and `crossval` will still surface it as
`home_refuted` on an arch where that PC is instrumented). This is a "possible, not
proven" case in the sense of the no-heuristics principle — flagged, not fabricated.

## Store bindings: value register vs address register

A store statement (`c[i] = t13`) has no destination register — the last
lineinfo-attributed instruction is the `ST*` itself. The binding therefore
reports two distinct roles, extracted syntactically from the store
instruction (predicates, `desc[URn]` descriptor form, `STS`/`STL`/`RED`,
vector and `RZ` stores handled): **`store_value`** — the register whose
contents are written (`STG.E [R2.64], R5` → `R5`; this is the "home") —
and **`store_addr`** — the address operand registers (`R2`), surfaced
under the separate `addr` role and shown as "used computing", never as
"value of". Before this rule the address register was reported as the
home (or the binding was missing entirely for stores whose value came
straight from another named variable's register).
