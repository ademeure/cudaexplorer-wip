# Chapter 07 — Uniform Datapath (`07_uniform_datapath`, 54 Ops)

This chapter covers all 54 uniform register (`UR*`), uniform predicate (`UP*`), uniform ALU/branch (`U*`), register-transfer (`S2UR`, `CS2UR`, `R2UR`), and uniform TMA/tcgen05 instructions across `sm_75`..`sm_120a`.

---

## 1. Uniform Datapath (`UDP`) Issue Model & Real Cost

The Uniform Datapath executes warp-wide scalar integer, bitwise, predicate, constant-load (`LDCU`/`ULDC`), and (`sm_120a`-only!) uniform FP (`UFFMA`/`UFADD`/`UFMUL`/`UFRND`/`UFSEL`/`UF2FP`) operations on `UR*` / `UP*` registers.

1. **SMSP Issue Slot Cost (NOT Free Dual-Issue!):** Uniform ops consume the SMSP's **1 instruction/cycle issue slot**. A mixed stream runs in **`1+U` cycles on GB202 (`sm_120a`)** (`1` cy/op) and **`max(1+U, 2U)` cycles on B200 (`sm_100a`)** (`2` cy per uniform op unless alternating 1:1 with vector ops!). Offloading an operation to `UR*` only wins when it **eliminates vector ops** (e.g. uniform loop control via `UIADD3`+`UISETP`+`BRA.U`, replacing `S2R`/repeated address math, or freeing vector RF to lift occupancy) — never duplicate work into `UR*`.
2. **Uniform registers.** Inline SASS can allocate `UR0..UR79` on `sm_100a`, `sm_103a` and `sm_120a`. On `sm_90a` it stops at `UR62`.
3. **`sm_120a` Uniform FP & Cross-Domain Timing:**
   - `sm_120a` adds full 1-cy uniform FP (`UFADD`/`UFFMA`/`UFMUL`/`UFMNMX`/`UFSEL`/`UFSETP`/`UF2FP`/`UF2F`/`UI2FP`) — hoist loop-invariant FP broadcasts/scaling into `UR*`.
   - **Uniform-to-scalar/vector RAW edges (`sm_120a`):** `UR` prod -> `UIADD3` `4 cy`; **`UR` prod -> `UMOV` `6 cy` (sched 7)**; `UR` -> vector fixed pipe `6 cy`; `UR` -> LSU/MUFU/DMUL `8 cy` (sched 9); `UMOV` -> next op `1 cy` (`2` to LSU UR); `R2UR` -> UIADD3/other/LSU `8/10/12 cy` (`W` scoreboarded!).
   - **`S2UR SR_CLOCKLO` Latency Trap:** Takes `~30-36 cy`; use `CS2R.32 Rd, SR_CLOCKLO` (`>= 4 cy`) inside clock brackets instead.
4. **Blackwell Uniform TMA & `tcgen05`:** `UTMALDG`, `UTMASTG`, `UTMAREDG`, `UTMACCTL`, `UTMAPF`, `UBLKCP`, `UBLKRED`, and `tcgen05` (`UTC*`) run as uniform ops from `ELECT` lanes.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:07_uniform_datapath -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `UIADD3` | all 7 | `uniform` | 1cy / 4/6 | 64, X | `UR, UP, UP, UR, UR, UR, UP, UP`; `UR, UP, UP, UR, I, UR, UP, UP` | D = A + B + C |
| `UIMAD` | all 7 | `uniform` | 1cy / 4/6 | HI, U32, WIDE, X | `UR, UR, UR, UR, UP`; `UR, UP, UR, UR, UR, UP` | D = A × B + C |
| `UIABS` | sm_120a | `uniform` | 1cy / 4/6 | - | `UR, UR`; `UR, I` | UD = \|UA\| |
| `UIMNMX` | sm_120a | `uniform` | 1cy / 4/6 | S64, U32, U64 | `UP, UP, UR, UR, UR, UP, UP`; `UP, UP, UR, UR, I, UP, UP` | UD = UPs ? min(UA, UB) : max(UA, UB) |
| `UISETP` | all 7 | `uniform` | 1cy / - | AND, EQ, EX, F, GE, GT, LE, LT, ... | `UP, UP, UR, UR, UP, UP`; `UP, UP, UR, I, UP, UP` | Pd = (A ⋈ B) ∘ Ps |
| `ULEA` | all 7 | `uniform` | 1cy / 4/6 | HI, SX32, X | `UR, UP, UR, UR, UR, I, UP`; `UR, UP, UR, UR, I, I, UP` | D = (A << S) + B |
| `UCLEA` | all 7 | `uniform` | 1cy / 4/6 | - | `UR, UP, UR, I, I`; `UR, UP, UR, UR, I` | UD = const_lea(UA, UB, shift) |
| `UVIADD` | sm_120a | `uniform` | 1cy / 4/6 | 16X2, 32, ISAT, S16X2, S32, S8X4, U8X4 | `UR, UR, UR`; `UR, UR, I` | UD = packed_add(UA, UB) |
| `UVIMNMX` | sm_120a | `uniform` | 1cy / 4/6 | RELU, S16X2, S32, S8X4, U16X2, U32, U8X4 | `UR, UR, UR, UP`; `UR, UR, I, UP` | UD = packed_minmax(UA, UB) |
| `ULOP3` | all 7 | `uniform` | 1cy / 4/6 | LUT, PAND | `UP, UR, UR, UR, UR, I, UP`; `UP, UR, UR, I, UR, I, UP` | D = LUT(A, B, C) |
| `USHF` | all 7 | `uniform` | 1cy / 4/6 | HI, L, R, S32, S64, U32, U64, W | `UR, UR, UR, UR`; `UR, UR, UR, I` | D = 32 bits of the 64-bit {C:A} shifted by B |
| `UPRMT` | all 7 | `uniform` | 1cy / 4/6 | - | `UR, UR, UR, UR`; `UR, UR, I, UR` | UD = byte_permute(UA, UB, UC) |
| `UBMSK` | all 7 | `uniform` | 1cy / 4/6 | W | `UR, UR, UR`; `UR, UR, I` | UD = ((1 << UB) - 1) << UA |
| `UBREV` | all 7 | `uniform` | 1cy / 4/6 | - | `UR, UR`; `UR, I` | UD = bit_reverse(UA) |
| `UFLO` | all 7 | `uniform` | 1cy / 4/6 | SH, U32 | `UR, UP, UR`; `UR, UP, I` | UD = leading_one(UA) |
| `UPOPC` | all 7 | `uniform` | 1cy / 4/6 | - | `UR, UR`; `UR, I` | UD = popcount(UA) |
| `USGXT` | all 7 | `uniform` | 1cy / 4/6 | U32, W | `UR, UR, UR`; `UR, UR, I` | UD = sign_extend(UA, UB) |
| `UMOV` | all 7 | `uniform` | 1cy / 1 | 64 | `UR, I`; `UR, UR` | D = A |
| `MOV64IUR` | sm_120a | `alu` | 1cy / 6 | - | `R, I`; `R, UR` | D:D+1 = 64-bit imm / UR pair |
| `USEL` | all 7 | `uniform` | 1cy / 4/6 | 64 | `UR, UR, UR, UP`; `UR, UR, I, UP` | UD = UPs ? UA : UB |
| `UP2UR` | all 7 | `uniform` | 1cy / 4/6 | B1, B2, B3 | `UR, CONST, UR, I`; `UR, CONST, UR, UR` | UD = pack(UP) |
| `UR2UP` | all 7 | `uniform` | 1cy / - | - | `CONST, UR, I`; `CONST, UR, UR` | UP_mask = unpack(UA) |
| `UPLOP3` | all 7 | `uniform` | 1cy / - | LUT | `UP, UP, UP, UP, UP, I, I`; `UP, UP, UP, UR, CONST, UP, I, I` | UPd = LUT(UPa, UPb, UPc) |
| `ULEPC` | sm_90a+ | `uniform` | 1cy / 4/6 | - | `UR`; `UR, I` | UD = current_PC |
| `R2UR` | all 7 | `alu` | 2cy / 8/10 | BROADCAST, FILL, OR | `P, UR, R` | UD = A (from one lane) |
| `S2UR` | all 7 | `adu` | 3cy / - | - | `UR, CONST` | UD = special register |
| `CS2UR` | sm_120a | `uniform` | 1cy / 4/6 | 32 | `UR, CONST` | UD = special_reg_64 |
| `UFADD` | sm_120a | `uniform` | 1cy / 4/6 | FTZ, RM, RP, RZ, SAT | `UR, UR, UR`; `UR, UR, FI` | UD = UA + UB (uniform FP32) |
| `UFFMA` | sm_120a | `uniform` | 1cy / 4/6 | FMZ, FTZ, RM, RP, RZ, SAT | `UR, UR, UR, UR`; `UR, UR, UR, FI` | UD = UA * UB + UC (uniform FP32) |
| `UFMUL` | sm_120a | `uniform` | 1cy / 4/6 | D2, D4, D8, FMZ, FTZ, M2, M4, M8, ... | `UR, UR, UR`; `UR, UR, FI` | UD = UA * UB (uniform FP32) |
| `UFMNMX` | sm_120a | `uniform` | 1cy / 4/6 | FTZ, IS_A, NAN, XORSIGN | `UR, UP, UR, UR, UP`; `UR, UP, UR, FI, UP` | UD = UPs ? min(UA, UB) : max(UA, UB) |
| `UFRND` | sm_120a | `uniform` | 1cy / 4/6 | BF16, CEIL, F16, FLOOR, FTZ, TRUNC | `UR, UR`; `UR, FI, FI` | UD = round(UA) (uniform FP32) |
| `UFSEL` | sm_120a | `uniform` | 1cy / 4/6 | FTZ | `UR, UR, UR, UP`; `UR, UR, FI, UP` | UD = UPs ? UA : UB (uniform float) |
| `UFSET` | sm_120a | `uniform` | 1cy / 4/6 | AND, BF, EQ, EQU, F, FTZ, GE, GEU, ... | `UR, UR, UR, UP`; `UR, UR, FI, UP` | UD = (UA cmp UB) ? 0xffffffff : 0 |
| `UFSETP` | sm_120a | `uniform` | 1cy / - | AND, EQ, EQU, F, FTZ, GE, GEU, GT, ... | `UP, UP, UR, UR, UP`; `UP, UP, UR, FI, UP` | UPd = (UA cmp UB) op UPs |
| `UFHADD` | sm_120a | `uniform` | 1cy / 4/6 | BF16, RM, RP, RZ, SAT | `UR, UR, UR` | UD = f32(f16(UA) + f16(UB)) |
| `UFHFMA` | sm_120a | `uniform` | 1cy / 4/6 | BF16, RM, RP, RZ, SAT | `UR, UR, UR, UR` | UD = f32(UA * UB) + UC |
| `UF2F` | sm_120a | `uniform` | 1cy / 4/6 | BF16, F16, F32, FTZ, RM, RP, RZ | `UR, UR`; `UR, FI, FI` | UD = convert_fp(UA) |
| `UF2FP` | sm_89+ | `uniform` | 1cy / 4/6 | BF16, E4M3, E5M2, F16, F32, MERGE_C, PACK_AB, PACK_AB_MERGE_C, ... | `UR, UR, UR, UR`; `UR, UR, UR, FI` | UD = pack_fp(UA, UB) |
| `UF2I` | sm_120a | `uniform` | 1cy / 4/6 | BF16, CEIL, F16, FLOOR, FTZ, NTZ, S16, S8, ... | `UR, UR`; `UR, FI, FI` | UD = fp_to_int(UA) |
| `UF2IP` | sm_120a | `uniform` | 1cy / 4/6 | F32, NTZ, RELU, S8, TRUNC, U8 | `UR, UR, UR, UR`; `UR, UR, UR, FI` | UD = pack_int(fp_to_int(UA), fp_to_int(UB)) |
| `UI2F` | sm_120a | `uniform` | 1cy / 4/6 | BF16, F16, RM, RP, RZ, S16, S8, U16, ... | `UR, UR`; `UR, I` | UD = int_to_fp(UA) |
| `UI2FP` | sm_120a | `uniform` | 1cy / 4/6 | F32, RZ, S32, U32 | `UR, UR`; `UR, I` | UD = pack_fp(int_to_fp(UA), int_to_fp(UB)) |
| `UI2I` | sm_120a | `uniform` | 1cy / 4/6 | S16, S32, S8, SAT, U16, U8 | `UR, UR`; `UR, I` | UD = sat_convert_int(UA) |
| `UI2IP` | sm_120a | `uniform` | 1cy / 4/6 | RELU, S16, S2, S32, S4, S8, SAT, U16, ... | `UR, UR, UR, UR`; `UR, UR, I, UR` | UD = pack_sat_int(UA, UB) |
| `LDCU` | sm_100a+ | `misc` | 4cy / - | 128, 256, 64, HDRUNPACK, S16, S8, TEXUNPACK, U16, ... | `UR, UR, URI, I, UP`; `UR, UR, cx[UR][URI], I` | UD ← constant[bank][addr] |
| `ULDC` | sm_75, sm_80, sm_89, sm_90a | `uniform (on sm_90a)` | - / - | 64, S16, S8, U16, U8 | `UR, c[I][I]`; `UR, URI, I, UP` | UD = const[bank][offset] |
| `USTGR` | sm_100a/103a | `lsu (on sm_100a)` | - / - | 64, E, EFL2, ELL2, GPU, MMIO, NA, S16, ... | `URI, UR` | uniform global store with release |
| `UREDGR` | sm_100a/103a | `lsu (on sm_100a)` | - / - | 64, ADD, E, EFL2, ELL2, GPU, MMIO, NA, ... | `URI, UR` | uniform async global reduction with release |
| `UMEMSETS` | sm_100a+ | `lsu` | - / - | 64 | `URI, CONST, UR` | async initialize shared memory |
| `USETMAXREG` | sm_90a+ | `adu` | - / - | CTAPOOL, DEALLOC, TRY_ALLOC | `UP, UR`; `UP, I` | reallocate warp register budget |
| `USETSHMSZ` | sm_90a+ | `uniform` | 1cy / 4/6 | FLUSH | `UR`; `I` | set shared memory window size |
| `UGETNEXTWORKID` | sm_100a+ | `misc` | - / - | BROADCAST, SELFCAST | `UR, UR` | UD = next_work_id |
| `UVIRTCOUNT` | sm_100a+ | `uniform` | 1cy / 4/6 | DEALLOC, SMPOOL | `I`; `UR` | read/update virtual resource counter |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
LDCU.64 UR4, c[0x0][UR2+0x160] ;
UIADD3 UR6, UPT, UPT, UR6, 0x40, URZ ;
UISETP.LT.U32.AND UP0, UPT, UR6, UR10, UPT ;
BRA.U !UP0, 0x20 ;
UFFMA UR12, UR14, UR16, UR12 ; // sm_120a
```
