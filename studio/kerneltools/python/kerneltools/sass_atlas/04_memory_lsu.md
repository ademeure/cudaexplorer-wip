# Chapter 04 — Memory, LSU, Atomics & Cache Control (`04_memory_lsu`, 25 Ops)

This chapter covers all 25 global, shared, local, generic, async-copy, reduction, atomic, fence, and cache-control (`CCTL`) instructions across `sm_75`..`sm_120a`.

---

## 1. Address Spaces, Coalescing & Measured Bandwidth Rules

| Subgroup | Mnemonics | Scope / Modifiers | Key Measured Facts & Hazards (`B200`/`B300`/`GB202`) |
|---|---|---|---|
| Global Load/Store | `LDG`, `STG`, `LD`, `ST` | `.E`, `.U`, `.32/.64/.128/.256`, `.CONSTANT`, `.STRONG.{CTA,GPU,SYS}`, `.EF`/`.LU`/`.CS` | **256-bit `LDG.E.256` / `STG.E.256`** (`sm_100a`+): saturates B200/B300 HBM at ~7.35 TB/s with ~40% fewer instructions than `.128`. On GB202 (`sm_120a`), DRAM reads do not merge across misaligned requests and aligned SM pairs share 32 B/cy L2 write capacity. |
| Shared Load/Store | `LDS`, `STS`, `LDSM`, `STSM` | `.32/.64/.128`, `LDSM.16.{M88,MT88}.{1,2,4}` | **Zero-bank-conflict rule:** 32 lanes accessing distinct banks at `.128` achieve ~128 B/cy/SM. Using `.shared::cluster` (`LD.E`/`ST.E` generic over rank) for **own** shared memory falls off `LDS`/`STS` onto generic L1/L2 paths or faults (`715` on peer rank). |
| Local & Const | `LDL`, `STL`, `LDC`, `LDTRAM` | `.U8/.S8/.U16/.S16/.32/.64/.128` | `LDC` reads constant cache (`c[0x0][offset]`); spills hit `LDL`/`STL` (keep register pressure below spill threshold!). `LDTRAM` loads attribute/vertex RAM (`a[UR+imm]`); Blackwell `TMEM` uses `LDTM`/`STTM` (`05_tensor_tma_tcgen05`). |
| Async & Prefetch | `LDGSTS`, `LDGDEPBAR`, `CCTL`, `CCTLL`, `CCTLT` | `LDGSTS.E.{32,64,128}` + `.BYPASS` (`sm_80`+); `CCTL.{IV,IVALL,WB,WBALL}` | `LDGSTS` + `LDGDEPBAR` bypasses registers into SMEM (`sm_80`+). `CCTL.IVALL` flushes L1 on acquire fences; avoid `fence.acq_rel.sys` where `ld.acquire.sys` (`CCTL.IVALL` alone) suffices (`~150 ns` vs `3,000+ cy` `MEMBAR.SYS`). |
| Atomics & Reductions | `ATOM`, `ATOMG`, `ATOMS`, `RED`, `REDG`, `REDS` | `.ADD`, `.MIN`, `.MAX`, `.CAS`, `.EXCH`, `.INC`, `.DEC`, `.STRONG.{CTA,GPU,SYS}` | **`REDG` vs `ATOMG`:** Use `RED`/`REDG` when the old value is unused (hardware fire-and-forget reduction in L2 without returning a register or blocking on `W` barrier until ordered). |
| Fences & Errbar | `MEMBAR`, `ERRBAR`, `CGAERRBAR` | `MEMBAR.{SC,ALL}.{CTA,SM,GPU,SYS}`, `.VC` | **Cluster DSMEM hazard:** `ST.E` to peer shared memory + bare `SYNCS` leaves stale bytes across TPCs! Require `MEMBAR.ALL.GPU` or `.VC` before `SYNCS.ARRIVE` (unless using `red.async` / ordered protocol). |

### Critical Memory Hazards

- **`LDG.E.ENL2.256` Reversed Quad Order (`sm_100a`/`103a`):** In `LDG.E.ENL2.256 R8, R4, desc[UR4][R2.64]`, the **low 16 bytes land in the 2nd register quad (`R4:R7`) and high 16 bytes land in the 1st register quad (`R8:R11`)**! Swapping them corrupts data silently (`B300`/`B200`).
- **Polling / Multi-GPU Ordering:** Weak `LDG.E` (or `.CONSTANT`/`.NC`) can be hoisted out of loops by `ptxas`. Multi-GPU / cross-CTA flags MUST use `LDG.E.STRONG.SYS` (or `.GPU` with release) inside loops.
- **L2 Cache Policies & Split Scoreboards:** Tag streaming weights `.CONSTANT`/`.LU`/`.CS` to spare hot activations. Never assign all `LDG`s in a loop to one scoreboard (`W0` alone): split independent streams across `W0`/`W1`, arm `STG` with a read scoreboard (`R0..R5`) at **arming stall `S2`** (`S4+` under store-queue saturation wrote another register's value on `STG` `[E0081]`; apply `S2` conservatively to `STS`/`STTM`/`ATOMS` as well), and wait on that `B*` before overwriting source GPRs.
- **LDS & LDSM Hygiene:** `LDS` + `Y` adds unnecessary yield stall latency on tight SMEM loops; keep `!Y` on inner `LDS`/`LDSM` loads and XOR-swizzle `(row & 7) << 4` to stay bank-conflict-free (`+2 cy` per conflicting wavefront on `sm_120a`). `ATOMS.POPC.INC.32 RZ, [R4+UR4]` increments shared atomics in 2 operands without a scalar GPR return.

---

## 2. Schema-Synced Mnemonic Reference

<!-- GEN:FAMILY:04_memory_lsu -->
| Mnemonic | Arches | Pipe (sm_120a) | Cadence / RAW | Key Modifiers | Operand Forms | Summary |
|---|---|---|---|---|---|---|
| `LD` | all 7 | `lsu` | 4cy / - | 128, 64, CONSTANT, CTA, E, EF, EL, EU, ... | `R, RI, P`; `R, desc[UR][RI], P` | D ← generic[addr] |
| `LDG` | all 7 | `lsu` | 4cy / - | 128, 256, 64, CONSTANT, CTA, E, EF, EFL2, ... | `P, R, RI, P`; `R, R, desc[UR][RI], I, P` | D ← global[addr] |
| `LDS` | all 7 | `lsu` | 2cy / - | 128, 64, S16, S8, U16, U8 | `R, RI`; `R, RURI` | D ← shared[addr] |
| `LDL` | all 7 | `lsu` | 2cy / - | 128, 64, EF, EL, EU, LU, NA, S16, ... | `R, RI`; `R, desc[UR][RI]` | D ← local[addr] |
| `LDC` | all 7 | `adu` | 2cy / - | 64, IL, IS, ISL, S16, S8, U16, U8 | `R, c[I][RI]`; `R, cx[UR][RI]` | D ← constant[bank][addr] |
| `LDSM` | all 7 | `lsu` | 2cy / - | 16, 2, 4, 8, M816, M832, M88, MT1616, ... | `R, RI`; `R, RURI` | D ← matrix fragments from shared memory |
| `LDGMC` | sm_90a+ | `lsu` | - / - | 32, 64, ADD, AND, BF16X2, BF16X4, BF16X8, E, ... | `R, RURI` | D = multicast_reduce_global[addr] |
| `LDGSTS` | all 7 | `lsu` | 6cy / - | 128, 64, BYPASS, CONSTANT, CTA, E, EF, EL, ... | `RURI, desc[UR][RI], P`; `RI, desc[UR][RI], P` | shared[dst] ← global[src] (async) |
| `LDTRAM` | all 7 | `lsu` | - / - | AB, C | `R, a[URI]` | D = tram[addr] |
| `ST` | all 7 | `lsu` | 6cy / - | 128, 64, CONSTANT, CTA, E, EF, EL, EU, ... | `RI, R`; `desc[UR][RI], R` | generic[addr] ← A |
| `STG` | all 7 | `lsu` | 6cy / - | 128, 256, 64, CONSTANT, CTA, E, EF, EFL2, ... | `RI, R`; `desc[UR][RI], R, R, I` | global[addr] ← A |
| `STS` | all 7 | `lsu` | 4cy / - | 128, 64, S16, S8, U16, U8 | `RI, R`; `RURI, R` | shared[addr] ← A |
| `STL` | all 7 | `lsu` | 4cy / - | 128, 64, EF, EL, EU, LU, NA, S16, ... | `RI, R`; `desc[UR][RI], R` | local[addr] ← A |
| `STSM` | sm_90a+ | `lsu` | - / - | 16, 2, 4, 8, M88, MT168, MT88 | `RI, R`; `RURI, R` | shared ← matrix fragments |
| `STAS` | sm_90a+ | `lsu` | - / - | 128, 64 | `RURI, R` | dsmem[addr] = A (async + mbar) |
| `ATOM` | all 7 | `lsu` | 8cy / - | 128, 32, 64, ADD, AND, ARRIVE, BF16X2, BF16X4, ... | `P, R, RI, R`; `P, R, RI, R, R` | D = mem[addr]; mem[addr] = op(D, B) |
| `ATOMG` | all 7 | `lsu` | 8cy / - | 128, 64, ADD, AND, BF16X2, BF16X4, BF16X8, CAS, ... | `P, R, RI, R`; `P, R, RI, R, R` | D = global[addr]; global[addr] = op(D, B) |
| `ATOMS` | all 7 | `lsu` | 4cy / - | 128, 32, 64, ADD, AND, ARRIVE, CAS, CAST, ... | `R, RI, R`; `R, RI, R, R` | D = shared[addr]; shared[addr] = op(D, B) |
| `RED` | sm_75, sm_80, sm_89 | `lsu (on sm_89)` | - / - | 64, ADD, AND, CONSTANT, CTA, DEC, E, EF, ... | `RI, R`; `RURI, R` | mem[addr] = op(mem[addr], B) |
| `REDG` | sm_90a+ | `lsu` | 6cy / - | 64, ADD, AND, BF16X2, BF16X4, BF16X8, CONSTANT, CTA, ... | `RI, R`; `desc[UR][RI], R` | global[addr] = op(global[addr], B) |
| `REDAS` | sm_90a+ | `lsu` | - / - | 64, ADD, AND, DEC, INC, MAX, MIN, OR, ... | `RURI, R` | dsmem[addr] = op(dsmem[addr], B) |
| `CCTL` | all 7 | `lsu` | - / - | C, DEEP, DML2, E, I, IV, IVALL, IVALLP, ... | ``; `P, RI` | cache maintenance on addr |
| `CCTLL` | all 7 | `lsu` | - / - | IV, IVALL, PF1, PF2, RS, WB, WBALL | `RI`; `RUR` | local cache maintenance on addr |
| `CCTLT` | all 7 | `lsu` | - / - | IVTH | `R`; `UR` | texture cache maintenance |
| `QSPC` | all 7 | `lsu` | - / - | D, E, G, L, S | `P, R, RI`; `P, R, RURI` | Pd = query_space(addr) |
<!-- /GEN -->

---

## 3. SASS patterns

```sass
LDG.E.ENL2.256 R8, R4, desc[UR4][R2.64] ; // sm_100a: low 16B in R4, high 16B in R8
LDG.E.128.CONSTANT R4, desc[UR4][R2.64] ;
LDG.E.STRONG.SYS R8, desc[UR4][R2.64] ;
LDS.128 R12, [R2] ;
LDSM.16.M88.4 R4, [R2] ;
STS.128 [R2+0x80], R4 ;
ATOMS.POPC.INC.32 RZ, [R4+UR4] ;
```
