# Chapter 01 — Floating-Point & Special Math (`01_fp_alu`, 31 Ops)

This chapter covers all 31 scalar, vector-packed, FP64, and multi-function transcendental (`MUFU`) arithmetic instructions across `sm_75`..`sm_120a`.

---

## 1. Execution Pipes, Issue Model & Hazard Rules

Each SMSP issues at most **1 instruction per warp per cycle (NO dual issue)** in program order:

| Pipe / Class | Representative Ops | Rate / SMSP | RAW (Same / Cross) | Notes |
|---|---|---|---|---|
| `fma` (steered) | `FFMA`, `FADD`, `FMUL`, `FHFMA`, `FHADD` | `1/cy` (`2` half-pipes) | `4 cy` / `5 cy` | `.reuse` supported; takes `fma` lite then heavy; needs 4+ chains at 1 warp/SMSP. |
| `fma_both` | `HFMA2`, `HADD2`, `HMUL2` (`f16`/`bf16x2`) | `1/2 cy` | `4 cy` / `5 cy` | Holds both FMA halves (serializes 1:1 with `FFMA` at `2.0 cy`), overlaps ALU! |
| `fma2` (`sm_100a`/`103a`) | `FFMA2`, `FADD2`, `FMUL2` | `1/2 cy` (`2x FP32`) | `4 cy` / `5 cy` | Uses `.F32x2.HI_LO` operand modifiers! Absent on `sm_120a`. |
| `alu` (Class A/B) | `FMNMX` (`1/cy`), `FSEL`, `FSET`, `FSETP`, `HMNMX2` | `0.5–1/cy` | `4 cy` / `5 cy` | `FMNMX3` (`sm_100a`/`103a`) does 3-input min/max (`sm_120a` uses two `FMNMX`). |
| `fp64` | `DFMA` (3 reg: `16 cy` SM), `DADD`/`DMUL`/imm-`DFMA` (`19 cy` SM) | B200 `1/2 cy`; B300/GB202 `1/16–19` SM | B200 `S8`; B300/GB202 `W` SB | **B200 FP64 SB is a NO-OP (space by `S8`); B300/GB202 MUST arm `W` SB!** Batch with `REG_C`. |
| `xu` / `mufu` | `MUFU` (`.RCP`, `.RSQ`, `.EX2`, `.LG2`, `.SIN`, `.COS`, `.SQRT`, `.TANH`) | `1/8 cy` SMSP (`B300 .EX2`: `4 cy`) | `W` SB (`~18 cy` release) | **Always wait `W` before reading `MUFU`.** Spread across `SR_VIRTID%4` SMSPs (`1` XU/SMSP). |

### Critical Architecture Deltas

- **Blackwell Datacenter (`sm_100a`/`sm_103a`) `FFMA2`/`FADD2`/`FMUL2`:** Always emit `.F32x2.HI_LO` operand modifiers (`FFMA2 R4, R6.F32x2.HI_LO, R8.F32x2.HI_LO, R4.F32x2.HI_LO`). Absent on `sm_120a`.
- **`HFMA2` / `HADD2` / `HMUL2` Silicon-Legality Nuance:** Blanket `.F32` variants (`HFMA2.F32`, most `HADD2.F32`, `HMUL2.BF16_V2.{FTZ,FMZ}`) are `sm-illegal` (`ILLEGAL_INSTRUCTION`), **EXCEPT the compiler-used negation idiom `HADD2.F32 Rd, -RZ, Rx`** (negating packed `H0`/`H1` components safely on ALU/FMA heavy). Keep native `HFMA2`/`HADD2`/`HMUL2` in register form.
- **Packed FP8 (`QFMA4`, `QADD4`, `QMUL4`):** `sm_100a`/`sm_103a` only;absent on `sm_120a`.
- **FP64 Traps (`B200` vs `B300`/`GB202`):** On B200, `DFMA`/`DADD`/`DMUL` ignore `W` barriers (use `S8`). On `B300` (`sm_103a`) and `GB202` (`sm_120a`), 1 SM-wide FP64 unit takes `16 cy` (3-reg `DFMA`) or `19 cy` (`DADD`/`DMUL`/imm-`DFMA`) and **REQUIRES** write `W` barriers (`49–55 cy` release, queuing higher under multi-warp load). Use `DFMA.RZ R_acc, -R_b, R_c, R_acc` instead of `DADD`/`DMUL` (`REG_C` batching).
- **`MUFU.EX2`:** Twice as fast on B300 (`4 cy`) as B200/GB202 (`8 cy`). Interleave 4+ `MUFU` ops with ALU/FMA work while `W` barriers drain across distinct SMSPs.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:01_fp_alu -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `FFMA` | all 7 | `fmaheavy` | 1cy / 4/5 | FMZ, FTZ, RM, RP, RZ, SAT | `R, R, R, R`; `R, R, R, FI` | D = A × B + C |
| `FADD` | all 7 | `fmaheavy` | 1cy / 4/5 | FTZ, RM, RP, RZ, SAT | `R, R, R`; `R, R, FI` | D = A + B |
| `FMUL` | all 7 | `fmaheavy` | 1cy / 4/5 | D2, D4, D8, FMZ, FTZ, M2, M4, M8, ... | `R, R, R`; `R, R, FI` | D = A × B |
| `FMNMX` | all 7 | `alu` | 1cy / 4/5 | FTZ, IS_A, NAN, XORSIGN | `R, P, R, R, P`; `R, P, R, FI, P` | D = Ps ? min(A, B) : max(A, B) |
| `FMNMX3` | sm_100a/103a | `alu (on sm_100a)` | 2cy / 4/5 | FTZ, NAN | `R, R, R, R, P`; `R, R, FI, R, P` | D = minmax3(A, B, C) |
| `FSEL` | all 7 | `alu` | 1cy / 4/5 | FTZ | `R, R, R, P`; `R, R, FI, P` | D = Ps ? A : B |
| `FSET` | all 7 | `alu` | 1cy / 4/5 | AND, BF, EQ, EQU, F, FTZ, GE, GEU, ... | `R, R, R, P`; `R, R, FI, P` | D = (A cmp B) ? 0xffffffff : 0 |
| `FSETP` | all 7 | `alu` | 1cy / - | AND, EQ, EQU, F, FTZ, GE, GEU, GT, ... | `P, P, R, R, P`; `P, P, R, FI, P` | Pd = (A ⋈ B) ∘ Ps |
| `FRND` | all 7 | `xu` | 8cy / - | BF16, CEIL, F16, F64, FLOOR, FTZ, TRUNC | `R, R`; `R, FI, FI` | D = round(A) |
| `FCHK` | all 7 | `xu` | 8cy / - | - | `P, R, R`; `P, R, FI` | Pd = range_check(A, B) |
| `FSWZADD` | all 7 | `fmaheavy` | 2cy / 4/5 | DXY, FTZ, NDV, RM, RP, RZ | `R, R, R, CONST` | D = A + swizzle_add(B) |
| `FFMA2` | sm_100a/103a | `fmaheavy (on sm_100a)` | 2cy / 4/5 | FMZ, FTZ, RM, RP, RZ | `R, R, R, R`; `R, R, R, FI` | D.xy = A.xy × B.xy + C.xy |
| `FADD2` | sm_100a/103a | `fmaheavy (on sm_100a)` | 2cy / 4/5 | FTZ, RM, RP, RZ | `R, R, R`; `R, R, FI` | D.xy = A.xy + B.xy |
| `FMUL2` | sm_100a/103a | `fmaheavy (on sm_100a)` | 2cy / 4/5 | FMZ, FTZ, RM, RP, RZ | `R, R, R`; `R, R, FI` | D.xy = A.xy × B.xy |
| `FHADD` | sm_100a+ | `fmaheavy` | 1cy / 4/5 | BF16, RM, RP, RZ, SAT | `R, R, UR`; `R, R, R` | D = f32(f16(A) + f16(B)) |
| `FHFMA` | sm_100a+ | `fmaheavy` | 1cy / 4/5 | BF16, RM, RP, RZ, SAT | `R, R, UR, R`; `R, R, R, UR` | D = f32(A * B) + C |
| `HFMA2` | all 7 | `fmaheavy` | 2cy / 4/5 | BF16_V2, F32, FMZ, FTZ, OOB, RELU, SAT | `R, R, R, R, P`; `R, R, R, FI, FI, P` | D.xy = A.xy × B.xy + C.xy |
| `HADD2` | all 7 | `fmaheavy` | 2cy / 4/5 | BF16_V2, F32, FTZ, SAT | `R, R, R`; `R, R, FI, FI` | D.xy = A.xy + B.xy |
| `HMUL2` | all 7 | `fmaheavy` | 2cy / 4/5 | BF16_V2, FMZ, FTZ, SAT | `R, R, R`; `R, R, FI, FI` | D.xy = A.xy × B.xy |
| `HMNMX2` | sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_120a | `alu` | 2cy / 4/5 | BF16_V2, FTZ, IS_A, NAN, XORSIGN | `R, P, P, R, R, P`; `R, P, P, R, FI, FI, P` | D.xy = minmax(A.xy, B.xy) |
| `HSET2` | all 7 | `alu` | 2cy / 4/5 | AND, BF, BF16_V2, EQ, EQU, F, FTZ, GE, ... | `R, R, R, P`; `R, R, FI, FI, P` | D.xy = (A.xy cmp B.xy) mask |
| `HSETP2` | all 7 | `alu` | 2cy / - | AND, BF16_V2, EQ, EQU, F, FTZ, GE, GEU, ... | `P, P, R, R, P`; `P, P, R, FI, FI, P` | Pd.xy = (A.xy ⋈ B.xy) ∘ Ps |
| `VHMNMX` | sm_90a, sm_100a, sm_103a | `alu (on sm_100a)` | 2cy / 4/5 | BF16_V2, FTZ, NAN, XORSIGN | `R, R, R, R, P`; `R, R, FI, FI, R, P` | D.xy = minmax3(A.xy, B.xy, C.xy) |
| `QFMA4` | sm_100a/103a | `fmaheavy (on sm_100a)` | 1cy / 4/5 | E2M1X4, E2M3X4, E3M2X4, E4M3X4, E5M2X4, E8X4, SATFINITE | `R, R, R, R`; `R, R, R, I` | D.b3210 = A.b3210 * B.b3210 + C.b3210 |
| `QADD4` | sm_100a/103a | `fmaheavy (on sm_100a)` | 1cy / 4/5 | E2M1X4, E2M3X4, E3M2X4, E4M3X4, E5M2X4, E8X4, SATFINITE | `R, R, R`; `R, R, I` | D.b3210 = A.b3210 + B.b3210 (4xFP8) |
| `QMUL4` | sm_100a/103a | `fmaheavy (on sm_100a)` | - / 4/5 | E2M1X4, E2M3X4, E3M2X4, E4M3X4, E5M2X4, E8X4, SATFINITE | `R, R, R`; `R, R, I` | D.b3210 = A.b3210 * B.b3210 (4xFP8) |
| `DFMA` | all 7 | `fp64` | 16cy / - | RM, RP, RZ | `R, R, R, R`; `R, R, R, FI` | D = A × B + C |
| `DADD` | all 7 | `fp64` | 19cy / - | RM, RP, RZ | `R, R, R`; `R, R, FI` | D = A + B |
| `DMUL` | all 7 | `fp64` | 19cy / - | RM, RP, RZ | `R, R, R`; `R, R, FI` | D = A × B |
| `DSETP` | all 7 | `fp64` | 19cy / - | AND, EQ, EQU, GE, GEU, GT, GTU, LE, ... | `P, P, R, R, P`; `P, P, R, FI, P` | Pd = (A ⋈ B) ∘ Ps |
| `MUFU` | all 7 | `xu` | 8cy / - | BF16, COS, EX2, F16, LG2, RCP, RCP64H, RSQ, ... | `R, R`; `R, FI, FI` | D = f(A) |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
FFMA2 R4, R6.F32x2.HI_LO, R8.F32x2.HI_LO, R4.F32x2.HI_LO ; // sm_100a
HADD2.F32 R4, -RZ, R6.H0_H0 ; // sm_120a: legal HADD2.F32 negation idiom
MUFU.EX2 R10, R4 ;            // Arm W0 on MUFU, fill 18+ cy before WAIT B0
FSEL R12, R4, R6, P0 ;
HFMA2.BF16_V2 R14, R16, R18, R14 ;
```
