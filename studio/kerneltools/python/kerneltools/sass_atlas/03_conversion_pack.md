# Chapter 03 — Conversions, Packing & Moves (`03_conversion_pack`, 12 Ops)

This chapter covers all 12 scalar/vector type conversion, narrow-format packing/unpacking (`FP16`/`BF16`/`TF32`/`FP8`/`FP4`), and register/matrix move instructions across `sm_75`..`sm_120a`.

---

## 1. Instruction Overview & Architecture Shifts

| Opcode | Role | Availability | Key Optimization & Hazard Notes |
|---|---|---|---|
| `F2F` | Scalar float cast (`F32` <-> `F16`/`BF16`/`F64`) | All 8 (`sm_75`..`sm_120a`) | Runs on **`XU` (`1/8` rate, write SB required!)**. Replace scalar `F2F` pairs with ALU **`F2FP`** (`1/2` rate, 4-5 cy)! |
| `F2I` / `I2F` | Scalar float <-> int conversion | All 8 | Runs on **`XU` (`1/8` rate, write SB required!)**. Replace 32-bit `I2F`/`F2I` in bulk paths with ALU `I2FP`/`F2IP` or 20-bit mantissa trick where exact. |
| `I2I` | Integer-to-integer sign/zero-extend + clamp | All 8 | Runs on `alu` (`1/2` rate), supports `.SAT`. |
| `F2FP` | Pack/unpack `F32` <-> `FP16x2`/`BF16x2`, `FP8` (`E4M3`/`E5M2`), `FP4` (`E2M1`), `FP6` (`E2M3`/`E3M2`) | All 8 (`sm_89`+ FP8, `sm_100a`+ `E2M1`/`E2M3`/`E3M2`) | **`.BF16.E2M1.UNPACK_B Rd, Rs.Bn, Rscale.H0` takes 3 operands (folding E8M0 scale inside unpack in 1 ALU op!), whereas `.F16.E2M1.UNPACK_B Rd, Rs.Bn` takes 2 operands (NO `.H0`!).** `.RS` stochastic rounding is `sm_100a`/`sm_103a` only (ILLEGAL on `sm_120a`!). |
| `I2FP` / `F2IP` / `I2IP` | Pack/convert integers <-> packed FP/int on ALU | `I2IP`: All 8; `I2FP`/`F2IP`: `sm_89`+ | Executes on ALU (`4-5 cy`) instead of XU `1/8`-rate pipes. |
| `MOV` | Register / constant / imm move | All 8 | On `sm_120a`, `MOV` is Class-B dynamically steered (treats ALU side as 5 cy / FMA-side alulite). **`MOV.64` destination MUST be even** and steals 2 issue slots! |
| `MOVM` | 8x8 matrix transpose move (`MOVM.16.MT88`) | All 8 | Runs on per-SM shared LSU/MIO queue (`W` barrier required!). |
| `SEL` / `NOP` | Branchless select / padding / `S0` anchor | All 8 | `SEL` reads predicate as data in `4 cy` (`5 cy` on `sm_120a`, vs `13 cy` `@P` guard). `SEL.64` takes 2 issue slots. |

### Epilogue Packing Strategy

1. Pair every two `FFMA` outputs (`R6`, `R8`) into `F2FP.E4M3.F32.PACK_AB_MERGE_C R4, R6, R8, RZ` or `F2FP.BF16.F32.PACK_AB R4, R6, R8, RZ` (ALU `1/2` rate) instead of scalar XU `F2F` + `PRMT`.
2. On `sm_100a`/`sm_103a`, stochastic rounding `.RS` exists (`sm_120a` rejects `.RS`). For `E2M1` dequant -> BF16 with power-of-2 scales, fuse scale bytes directly into `F2FP.BF16.E2M1.UNPACK_B R12, R4.B2, R6.H0`.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:03_conversion_pack -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `F2FP` | all 7 | `alu` | 2cy / 4/5 | BF16, E2M1, E2M3, E3M2, E4M3, E5M2, E8, F16, ... | `R, R, R, R`; `R, R, R, FI` | D = pack(convert(A), convert(B)) |
| `I2FP` | sm_89+ | `alu` | 2cy / 4/5 | F32, RZ, S32, U32 | `R, R`; `R, I` | D = pack_fp(int_to_fp(A), int_to_fp(B)) |
| `F2IP` | sm_89+ | `alu` | 2cy / 4/5 | F32, NTZ, RELU, S8, TRUNC, U8 | `R, R, R, R`; `R, R, R, FI` | D = pack_int(A, B) |
| `I2IP` | all 7 | `alu` | 2cy / 4/5 | S16, S2, S32, S4, S8, SAT, SATRELU, U16, ... | `R, R, R, R`; `R, R, I, R` | D = pack_int(A, B) |
| `F2F` | all 7 | `xu` | 8cy / - | BF16, F16, F32, F64, FTZ, RM, RP, RZ | `R, R`; `R, FI, FI` | D = convert(A) |
| `F2I` | all 7 | `xu` | 8cy / - | BF16, CEIL, F16, F64, FLOOR, FTZ, NTZ, S16, ... | `R, R`; `R, FI, FI` | D = int(A) |
| `I2F` | all 7 | `xu` | 8cy / - | BF16, F16, F64, RM, RP, RZ, S16, S64, ... | `R, R`; `R, I` | D = float(A) |
| `I2I` | all 7 | `alu` | 2cy / 4/5 | S16, S32, S8, SAT, U16, U8 | `R, R`; `R, I` | D = convert(A) |
| `MOV` | all 7 | `alu` | 1cy / 4/5 | 64, SPILL | `R, R, I`; `R, I` | D = A |
| `MOVM` | all 7 | `lsu` | 2cy / - | 16, M832, M864, MT88, U4TO8 | `R, R` | D = transpose_or_expand(A) |
| `SEL` | all 7 | `alu` | 1cy / 4/5 | 64 | `R, R, R, P`; `R, R, I, P` | D = Ps ? A : B |
| `NOP` | all 7 | `control` | - / - | - | `` | nothing |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
F2FP.BF16.E2M1.UNPACK_B R12, R4.B2, R6.H0 ;   // 3-op scaled E2M1 -> BF16x2
F2FP.F16.E2M1.UNPACK_B R14, R4.B2 ;           // 2-op unscaled E2M1 -> F16x2 (no .H0)
F2FP.E4M3.F32.PACK_AB_MERGE_C R4, R6, R8, RZ ; // ALU-rate 2xF32 -> FP8 pair
F2F.F16.F32 R10, R12 ;                         // XU 1/8-rate: arm W scoreboard
MOV R20, R4 ;
```
