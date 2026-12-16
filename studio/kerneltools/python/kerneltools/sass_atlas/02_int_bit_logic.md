# Chapter 02 — Integer, Bitwise, Shift & Permute (`02_int_bit_logic`, 24 Ops)

This chapter covers all 24 integer multiply-add, 3-input ALU/LUT, vector integer SIMD (`V*`), funnel shift, byte permute, and bitfield instructions across `sm_75`..`sm_120a`.

---

## 1. Execution Pipes & Optimization Notes

| Subgroup | Mnemonics | Throughput / Hazard | Inline SASS / Tuning Rule |
|---|---|---|---|
| Core Int ALU | `IADD`, `IADD3`, `IMNMX`, `IABS`, `ISETP`, `LEA` | 64–128 ops/cy (`alu`); `4 cy` same / `5 cy` cross | `IADD3` computes `a + b + c` (with optional `.X` carry-in/out on predicates) in one cycle; prefer over two `IADD`s. `ISETP` -> `@P` guard requires `13 cy` stall on Blackwell (`sm_100a`/`sm_120a`). |
| Int Mul-Add | `IMAD`, `IMUL`, `IDP`, `CLMAD` | `IMAD.WIDE` produces 64-bit pointer arithmetic in one op | `IMAD` multiplies and adds `Ra * Rb + Rc` in `fma_heavy`/INT pipe. `CLMAD` (`sm_100a`+) performs carryless Galois-field multiply-add (`CRC`/hashing/Z2). |
| LUT Logic | `LOP3` | 1 cycle, 3 inputs, immediate 8-bit truth table (`imm8`) | Collapse any arbitrary boolean expression on up to 3 registers (masks, MUX, bit-blend, parity, zero-byte scan) into one `LOP3.LUT` op! |
| Shifts & Bits | `SHF`, `PRMT`, `BMSK`, `BREV`, `FLO`, `POPC`, `SGXT` | `SHF.{L,R}` 64-bit funnel shift; `PRMT` 4-byte crossbar | Replace multi-shift + mask extract sequences with single `PRMT` (crossbar over two 32-bit regs) or `SHF.R.U32.HI` (`__funnelshift_r`). |
| SIMD Integer | `VIADD`, `VIMNMX`, `VIMNMX3`, `VIADDMNMX`, `VABSDIFF`, `VABSDIFF4` | Byte/halfword SIMD ops (`U8`/`S8`/`U16`/`S16`) | `VABSDIFF4` handles 4x8-bit absolute difference sum in one op (video/quantization metrics). `VIADDMNMX` fuses add + min/max. |

### Critical Mechanics

- **`LOP3.LUT` Truth Table Formula:** Encode `imm8` with basis `A = 0xF0`, `B = 0xCC`, `C = 0xAA` in `LOP3.LUT Rd, Ra, Rb, Rc, imm8, !PT`. Useful encodings: `A ^ B ^ C = 0x96`, `(A ? B : C) = 0xCA`, `(C ? A : B) = 0xE4`, `maj(A,B,C) = 0xE8`, `~A & (B | C) = 0x0E`.
- **`PRMT` Byte Crossbar (BF16 <-> FP32 vs u16 Unpack!):** Over `{Rb:Ra}` (`0..3` = bytes of `Ra`, `4..7` = bytes of `Rb`, `0x8` = zero/sign fill). To unpack packed **BF16x2** `Ra = [hi16, lo16]` cleanly into two FP32 floats with `RZ` in high reg: **`0x1044` extracts low BF16 -> FP32** (`[b1, b0, 0, 0]`) and **`0x3254` extracts high BF16 -> FP32** (`[b3, b2, 0, 0]`). **Trap:** `0x5410` zero-extends low u16 (`[0, 0, b1, b0]`) and does NOT produce FP32!
- **`CLMAD` & `IADD` Arch Deltas:** `CLMAD` requires `.LO`/`.HI` and **even, non-overlapping register pairs** (`CLMAD.LO R4, R6, R8, R10`). Standalone 2-input `IADD R4, R6, R8` is real Class-B on `sm_120a`, whereas `sm_100a`/`sm_103a` route 2-input integer adds to **`IADD3 R4, R6, R8, RZ`** (`IADD.XOR` is `sm-illegal` in `silicon_legality.json`!).
- **`IMAD` vs `IADD3` Scheduling:** On `sm_120a`, `IMAD` uses heavy FMA halves while `IADD3`/`LEA`/`LOP3` run on Class-A ALU (overlapping `FFMA`/`HFMA2` for free!); avoid `IADD.64`/`IMAD.WIDE` (2 issue slots / 4 cy) inside compute inner loops.
- **`ISETP` to `@P0` Guard:** Costs `13 cy` (`S13`); compare values with branchless `FSEL`/`SEL`/`ISETP -> SEL` (`4 cy`, `5 cy` on `sm_120a`) when possible.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:02_int_bit_logic -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `IADD` | sm_100a+ | `alu` | 1cy / 4/5 | 64, X | `R, P, R, R, P`; `R, P, R, I, P` | D = A + B |
| `IADD3` | all 7 | `alu` | 2cy / 4/5 | X | `R, P, P, R, R, R, P, P`; `R, P, P, R, I, R, P, P` | D = A + B + C |
| `IMAD` | all 7 | `fmaheavy` | 2cy / 4/5 | HI, IADD, MOV, SHL, U32, WIDE, X | `R, R, R, R, P`; `R, P, R, R, R, P` | D = A × B + C |
| `IMUL` | sm_100a/103a | `fmaheavy (on sm_100a)` | - / - | IADD, MOV, SHL, U32, WIDE, X, XOR | `R, R, R, R, P`; `R, P, R, R, R, P` | D = A × B |
| `IABS` | all 7 | `alu` | 2cy / 4/5 | - | `R, R`; `R, I` | D = \|A\| |
| `IMNMX` | all 7 | `alu` | 1cy / 4/5 | S64, U32, U64 | `P, P, R, R, R, P, P`; `P, P, R, R, I, P, P` | D = Ps ? min(A, B) : max(A, B) |
| `ISETP` | all 7 | `alu` | 1cy / - | AND, EQ, EX, F, GE, GT, LE, LT, ... | `P, P, R, R, P, P`; `P, P, R, I, P, P` | Pd = (A ⋈ B) ∘ Ps |
| `LEA` | all 7 | `alu` | 2cy / 4/5 | HI, SX32, X | `R, P, R, R, R, I, P`; `R, P, R, R, I, I, P` | D = (A << S) + B |
| `IDP` | all 7 | `fmaheavy` | 2cy / 4/5 | 2A, 4A, HI, LO, S16, S8, U16, U8 | `R, R, R, R`; `R, R, UR, R` | D = dot4(A, B) + C |
| `CLMAD` | sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_120a | `fp64` | - / - | HI, LO | `R, R, R, R`; `R, R, UR, R` | D = carry_less_mul(A, B) ^ C |
| `VIADD` | sm_90a+ | `alu` | 1cy / 4/5 | 16X2, 32, ISAT, S16X2, S32, S8X4, U8X4 | `R, R, R`; `R, R, I` | D = packed_add(A, B, C) |
| `VIMNMX` | sm_90a+ | `alu` | 1cy / 4/5 | RELU, S16X2, S32, S8X4, U16X2, U32, U8X4 | `R, R, R, P`; `R, R, I, P` | D = packed_minmax(A, B) |
| `VIMNMX3` | sm_90a, sm_100a, sm_103a | `alu (on sm_100a)` | 2cy / 4/5 | RELU, S16X2, U16X2, U32 | `R, R, R, R, P`; `R, R, I, R, P` | D = packed_minmax3(A, B, C) |
| `VIADDMNMX` | sm_90a, sm_100a, sm_103a | `alu (on sm_100a)` | 2cy / 4/5 | RELU, S16X2, U16X2, U32 | `R, R, R, R, P`; `R, R, R, I, P` | D = minmax(A + B, C) |
| `VABSDIFF` | sm_75, sm_80, sm_89, sm_90a, sm_100a, sm_103a | `alu (on sm_100a)` | 2cy / 4/5 | U32 | `R, P, R, R, R`; `R, P, R, R, I` | D = \|A - B\| (+ C) |
| `VABSDIFF4` | sm_75, sm_80, sm_89, sm_90a, sm_100a, sm_103a | `alu (on sm_100a)` | 2cy / 4/5 | ACC, U8 | `R, P, R, R, R`; `R, P, R, R, I` | D = sum4(\|A.b - B.b\|) + C |
| `LOP3` | all 7 | `alu` | 2cy / 4/5 | LUT, PAND | `P, R, R, R, R, I, P`; `P, R, R, I, R, I, P` | D = LUT(A, B, C) |
| `SHF` | all 7 | `alu` | 2cy / 4/5 | HI, L, R, S32, S64, U32, U64, W | `R, R, R, R`; `R, R, R, I` | D = 32 bits of the 64-bit {C:A} shifted by B |
| `PRMT` | all 7 | `alu` | 2cy / 4/5 | B4E, ECL, ECR, F4E, RC16, RC8 | `R, R, R, R`; `R, R, R, I` | D = bytes of {C:A} chosen by selector B |
| `BMSK` | all 7 | `alu` | 2cy / 4/5 | W | `R, R, R`; `R, R, I` | D = ((1 << B) − 1) << A |
| `BREV` | all 7 | `xu` | 8cy / - | - | `R, R`; `R, I` | D = bit-reverse(A) |
| `FLO` | all 7 | `xu` | 8cy / - | SH, U32 | `R, P, R`; `R, P, I` | D = position of the leading one of A |
| `POPC` | all 7 | `xu` | 8cy / - | - | `R, R`; `R, I` | D = popcount(A) |
| `SGXT` | all 7 | `alu` | 2cy / 4/5 | U32, W | `R, R, R`; `R, R, I` | D = sign-extend A from bit B |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
IADD R4, R6, R8 ;                       // sm_120a Class-B 2-input add
IADD3 R4, R6, R8, RZ ;                  // sm_100a 2-input add via IADD3
IMAD.WIDE R4, R2, R3, R6 ;
IADD3 R8, R4, R5, RZ ;
LOP3.LUT R10, R8, R12, R14, 0x96, !PT ; // 3-input XOR
PRMT R16, R8, 0x1044, RZ ;              // low BF16 -> exact FP32
PRMT R18, R8, 0x3254, RZ ;              // high BF16 -> exact FP32
SHF.R.W.U32 R20, R8, 0x10, R8 ;         // circular rotate /funnel
CLMAD.LO R4, R6, R8, R10 ;              // GF2 carry-less multiply-add
ISETP.LT.AND P0, PT, R8, R10, PT ;
```
