# Chapter 05 — Tensor Cores, TMA & Blackwell `tcgen05` (`05_tensor_tma_tcgen05`, 33 Ops)

This chapter covers all 33 warp-level MMA (`HMMA`/`IMMA`/`BMMA`/`DMMA`/`QMMA`/`OMMA`), warpgroup `WGMMA`/`GMMA`, TMA async tensor copy/reduce (`UTMA*`, `UBLK*`), and 5th-gen Blackwell `tcgen05` (`UTC*`, `LDTM`, `STTM`, `ACQBULK`) instructions across `sm_75`..`sm_120a`.

---

## 1. Tensor Core Evolution Across Architectures

| Architecture | Tensor Family | Peak MAC / SM / Cycle | Operand & Accumulator Model | Key Hazards & Facts |
|---|---|---|---|---|
| `sm_75`..`sm_89` | `HMMA`, `IMMA`, `BMMA`, `DMMA`, `QMMA` | Varies by shape (`16816`, `1688`, `884`) | All operands (`A`, `B`, `C/D`) in GPRs (`R*`), aligned %4 (`F32`) or %2 (`F16`) | `QMMA` adds FP8 warp MMA (`sm_89`). |
| `sm_90a` (Hopper) | `HGMMA`, `IGMMA`, `BGMMA`, `QGMMA`, `UTMA*` | 4x warpgroup MMA (`128` threads) | `A` in GPR or SMEM `desc`, `B` in SMEM `desc`, `D` in GPRs | Warpgroup `wgmma.fence` + `WARPGROUP.DEPBAR` before reading accumulator GPRs. |
| `sm_100a` / `sm_103a` (B200/B300) | `tcgen05` (`UTCOMMA`, `UTCQMMA`, `UTCIMMA`, `UTCHMMA`, `UTCBAR`), `LDTM`/`STTM`, `UTMA*` | `BF16`: 4096, `FP8`: 8192, `FP4`: 16384 (`B200`), 24576 (`B300`, `K=96`) | Single-thread uniform `UTC*` issues 1-SM or 2-SM MMA reading SMEM/`TMEM` into `TMEM` | **`TMEM` is NOT SMEM:** read/write via `LDTM`/`STTM` after `UTCBAR` mbarrier wait (`T=A -> TS/TT + STTM` on `sm_103a` hits `24,576 MAC/SM/cy`). `sm_103a` adds 96-B swizzle (`w2[22]`); `IMMA` i8 degrades (`65 cy`) and `UTCIMMA` is removed! |
| `sm_120a` (GB202 / GeForce Blackwell) | `HMMA`, `IMMA`, `QMMA`, `OMMA.SF` (NO `tcgen05`) | `BF16`: 512, `FP8`: 1024, `FP4`: 2048 (`OMMA.SF`) | Warp MMA in GPRs (`16 cy` per SMSP; `1` warp/SMSP saturates!) | **`tcgen05` (`UTC*`, `LDTM`, `STTM`) does NOT exist on `sm_120a`!** `HMMA` F32/S32 D->C is interlocked on GB202 (F16 acc is NOT interlocked: needs 23 cy!); epilogue `D0/D1` land at `+20 cy`, `D2/D3` at `+28 cy`. Use `OMMA.SF` with `UR` scale selector. |

### Critical Tensor & TMA Rules

1. **Uniform TMA (`UTMALDG`, `UTMASTG`, `UTMAREDG`, `UBLKCP`):** TMA runs on uniform `UR*` descriptors from an elected lane (`ELECT`) and supports at most **4 live TMA UR operands** cleanly without UR thrash. Use `.shared::cta` on `sm_120a` (`32 B/cy/SM`, cluster multicast drops to slow path).
2. **`HMMA` F32 vs F16 & B200 Tail Gap:** On `sm_120a`, F32/S32 `HMMA` D->C is interlocked at 16 cy (`sched(nvidia_mimicry+rows)`), whereas **F16 accumulation (`2` regs) is NOT interlocked (needs `23 cy`)** and `B200`/`B300` `HMMA` corrupts below `15 cy` (`W` scoreboard is a NO-OP on all MMAs!). Split accumulators or interleave 2+ tiles (`ptxas` pads 12 cy at loop tail on B200 unless unrolled).
3. **`OMMA.SF` MXFP4/FP4 (`sm_120a`):** Syntax: `OMMA.SF.16864.F32.E2M1.E2M1.E8.4X R0, R4, R8, R0, UP0, R12, R16, UR8` (`D`, `A`, `B`, `C`, `UP`, scale_A, scale_B, selector `UR`).
4. **TMA 96-B Swizzle (`B300` vs `B200`):** Descriptor word `w2[22]` enables 96-B swizzle on `sm_103a`, ignored on `sm_100a`; faults `715` if rows `> 96 B`, non-zero span, or atomic reductions.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:05_tensor_tma_tcgen05 -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `HMMA` | all 7 | `tensor` | 16cy / - | 16816, 16832, 1684, 1688, BF16, F16, F32, SP, ... | `R, R, R, R, UP, R, I` | D = A × B + C (warp tile) |
| `IMMA` | all 7 | `tensor` | 16cy / - | 16816, 16832, 16864, S8, SAT, SP, U8 | `R, R, R, R, UP, R, I` | D = A × B + C (warp tile) |
| `BMMA` | sm_75, sm_80, sm_89, sm_90a | `tensor (on sm_90a)` | - / - | 168128, 168256, 88128, AND, POPC | `R, R, R, R, UP` | D = popc(A ^ B) + C (warp tile) |
| `DMMA` | sm_80, sm_89, sm_90a, sm_100a, sm_103a, sm_120a | `fp64` | 146cy / - | 8X8X4, RM, RP, RZ | `R, R, R, R, UP` | D = A × B + C (warp tile, FP64) |
| `QMMA` | sm_89, sm_120a | `tensor` | 16cy / - | 16816, 16832, 16864, E2M1, E2M3, E3M2, E4M3, E5M2, ... | `R, R, R, R, UP, R, I`; `R, R, R, R, UP, R, R, UR, I` | D = A × B + C (warp tile, FP8/FP6/FP4) |
| `OMMA` | sm_120a | `tensor` | 16cy / - | 168128, 16864, 4X, E2M1, E8, F32, SF, SP, ... | `R, R, R, R, UP, R, R, UR, I` | D = A * B + C (warp FP4/MXFP4) |
| `HGMMA` | sm_90a | `tensor (on sm_90a)` | - / - | 64X104X16, 64X104X32, 64X104X8, 64X112X16, 64X112X32, 64X112X8, 64X120X16, 64X120X32, ... | `R, gdesc[UR], R, UP, R, I, ENUM`; `R, R, gdesc[UR], R, UP, R, I, ENUM` | D = A * B + C (warpgroup FP16/BF16) |
| `IGMMA` | sm_90a | `tensor (on sm_90a)` | - / - | 64X112X32, 64X112X64, 64X128X32, 64X128X64, 64X144X32, 64X144X64, 64X160X32, 64X160X64, ... | `R, gdesc[UR], R, UP, R, ENUM`; `R, R, gdesc[UR], R, UP, R, I, CONST` | D = A * B + C (warpgroup INT8) |
| `QGMMA` | sm_90a | `tensor (on sm_90a)` | - / - | 64X104X32, 64X104X64, 64X112X32, 64X112X64, 64X120X32, 64X120X64, 64X128X32, 64X128X64, ... | `R, gdesc[UR], R, UP, R, I, ENUM`; `R, R, gdesc[UR], R, UP, gsb, R, I` | D = A * B + C (warpgroup FP8) |
| `BGMMA` | sm_90a | `tensor (on sm_90a)` | - / - | 64X112X256, 64X128X256, 64X144X256, 64X160X256, 64X16X256, 64X176X256, 64X192X256, 64X208X256, ... | `R, gdesc[UR], R, UP, CONST`; `R, R, gdesc[UR], R, UP, CONST` | D = popc(A ^ B) + C (warpgroup) |
| `WARPGROUP` | sm_90a | `adu (on sm_90a)` | - / - | ARRIVE, DEPBAR, LE, WAIT | `CONST, I` | warpgroup arrive / wait / sync |
| `WARPGROUPSET` | sm_90a | `adu (on sm_90a)` | - / - | AC, SB | `UR, CONST` | set warpgroup arrival count |
| `UTCHMMA` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 2CTA, ASHIFT, WS | `gdesc[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], UR, UP, I`; `tmem[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], UR, UP, I` | tcgen05 MMA (FP16/BF16/TF32) |
| `UTCQMMA` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 2CTA, ASHIFT, WS | `tmem[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], UR, UP`; `gdesc[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], UR, UP` | tcgen05 MMA (FP8/MXFP8) |
| `UTCOMMA` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 2CTA, 4X | `gdesc[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], tmem[UR], UP`; `tmem[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], tmem[UR], UP` | tcgen05 MMA (FP4/MXFP4) |
| `UTCIMMA` | sm_100a | `tensor (on sm_100a)` | - / - | 2CTA, ASHIFT, WS | `gdesc[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], UR, UP`; `tmem[UR], gdesc[UR], tmem[UR], tmem[UR], idesc[UR], UR, UP` | tcgen05 MMA (INT8, sm_100a) |
| `UTCBAR` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 2CTA, A0TX, FLUSH, MULTICAST, WAKEUP | ``; `UR, UR, UR` | tcgen05 commit arrival on mbarrier |
| `UTCCP` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 128DP128BIT, 2CTA, 2X64DP128BIT_LW01_LW23, 2X64DP128BIT_LW02_LW13, 4DP256BIT, 4X32DP128BIT, S, T, ... | `tmem[URI], gdesc[UR]` | async copy smem -> TMEM |
| `UTCSHIFT` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 2CTA, DOWN | `tmem[URI]` | shift columns/lanes in TMEM |
| `UTCATOMSWS` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 2CTA, ALIGN, AND, CAS, FIND_AND_SET, OR | `UP, UR, UR, UR`; `UP, UR, UR` | atomic on tcgen05 SW state |
| `LDTM` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 16DP128BIT, 16DP256BIT, 16DP32BIT_T0_T15, 16DP32BIT_T16_T31, 16DP64BIT, PACK16BIT, X128, X16, ... | `R, tmem[URI]` | D = tmem[addr] |
| `STTM` | sm_100a/103a | `tensor (on sm_100a)` | - / - | 16DP128BIT, 16DP256BIT, 16DP32BIT_T0_T15, 16DP32BIT_T16_T31, 16DP64BIT, EXPAND16BIT, X128, X16, ... | `tmem[URI], R` | tmem[addr] = A |
| `UTMALDG` | sm_90a+ | `tensor` | - / - | 1D, 2D, 3D, 4D, 5D, GATHER4, IM2COL, MULTICAST, ... | `UR, UR, UR, desc[UR]`; `UR, UR, desc[UR]` | TMA tensor load global -> shared |
| `UTMASTG` | sm_90a+ | `tensor` | - / - | 1D, 2D, 3D, 4D, 5D, IM2COL, SCATTER4 | `UR, UR, desc[UR]` | TMA tensor store shared -> global |
| `UTMAPF` | sm_90a+ | `tensor` | - / - | 1D, 2D, 3D, 4D, 5D, GATHER4, IM2COL, L2, ... | `UR, UR, UR, desc[UR]`; `UR, UR, desc[UR]` | TMA tensor prefetch to L2 |
| `UTMAREDG` | sm_90a+ | `tensor` | - / - | 1D, 2D, 3D, 4D, 5D, ADD, AND, DEC, ... | `UR, UR, desc[UR]` | TMA tensor reduction shared -> global |
| `UTMACCTL` | sm_90a+ | `tensor` | - / - | IV, IVALL, PF | ``; `UR` | TMA tensor-map cache control |
| `UTMACMDFLUSH` | sm_90a+ | `tensor` | - / - | - | `` | commit pending TMA bulk group |
| `UBLKCP` | sm_90a+ | `tensor` | - / - | DST_G_BYTE_MASK, G, GPU, LTC128B, LTC256B, LTC64B, MULTICAST, S, ... | `UR, UR, UR, desc[UR]` | async 1D bulk copy (g<->s or s->s) |
| `UBLKPF` | sm_90a+ | `tensor` | - / - | L2 | `UR, UR, desc[UR]` | async 1D bulk prefetch to L2 |
| `UBLKRED` | sm_90a+ | `tensor` | - / - | ADD, AND, BF16, DEC, F16, F32, F64, FTZ, ... | `UR, UR, UR, desc[UR]` | async 1D bulk reduction |
| `ACQBULK` | sm_90a+ | `control` | - / - | - | `` | wait until bulk release state completes |
| `ACQSHMINIT` | sm_100a+ | `control` | - / - | - | `` | wait until shared-memory initialization completes |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
UTMALDG.2D [UR4], [UR8], desc[UR12] ;                                           // sm_100a
UTCHMMA gdesc[UR4], gdesc[UR6], tmem[UR12], tmem[UR8], idesc[UR9], UR10, UP0 ;  // sm_100a
LDTM.16dp128bit R4, tmem[UR12+0x3000003] ;                                      // sm_100a
UTCBAR.FLUSH ;                                                                  // sm_100a
HMMA.16816.F32 R0, R4, R8, R0 ;                                                 // sm_120a
OMMA.SF.16864.F32.E2M1.E2M1.E8.4X R0, R4, R8, R0, UP0, R12, R16, UR8 ;          // sm_120a
```
