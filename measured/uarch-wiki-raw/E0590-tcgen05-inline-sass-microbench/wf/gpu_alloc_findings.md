## x_alloc: the TMEM allocator, fences, waits and commit (B200, sm_100a)

All paths are relative to `$SP/tc5/x_alloc/`. **FINDINGS.md was not written**: the harness refuses report `.md` files from subagents, so this text is the findings, and every number cites a file and cell.

**Method**
- Timed regions are inline SASS, built with KernelScope `inline_sass` (sb_scope `program+stalls`, verify `inline`). Patch ids and shas are in `tc5x_alloc_N.patches.json`.
- Plain-PTX kernels (`ptx4.cu`, `ptx5.cu`) ran as built.
- Everything ran through KernelBox on all 148 SMs; the cluster cells used 74 clusters of 2.
- Timing is `CS2R.32 SR_CLOCKLO` in SM cycles (≈1965 MHz). Per-SM values are identical unless a min/p50/max range is shown.
- MMA cells pass the value gate (`bad` = 0) in `res_al2_cm_*.json` and `res_mc_*.json`.
- **Variant B** keeps a real PTX alloc of 512 columns in the prologue (so the cubin carries EIATTR 0x4f) and clears/restores the bitmap with `UTCATOMSWS.AND/OR`. **Variant A** (`tc5x_alloc_6`) has no PTX tcgen05 alloc at all.

### 1. What ptxas emits
Source: the earlier session's donor build `tc5x_alloc_0`, files `donor_dis.txt`, `donor_dis_b.txt` and `ptx4_dis.txt`. I re-read them in this session; nothing was rebuilt.

| PTX | SASS | notes (rows) |
|---|---|---|
| `tcgen05.alloc.cta_group::1 [s], N` | `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, URd, URn`, with URn = N>>5 (granules of 32 columns) | `ELECT`; on failure an **unbounded software retry** `NANOSLEEP 0x64` loop; then `STS dst = idx<<5`; plus guardrail `ATOMS.OR` on bitmaps at smem 0x40+0x14 and 0x40+0x18 (d_alloc32 rows 8-29) |
| `alloc.cta_group::2` | `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN`, executed only by the even CTA | result handed to the odd CTA through `STAS` and a guardrail mbarrier at 0x40+0x8 (d_alloc2cta rows 14-71) |
| `dealloc` (::1 and ::2) | `UTCATOMSWS.AND URZ, ~mask` | two guardrail checks leading to `CALL __cuda_sm10x_tcgen05_guardrail_trap_*` (`BPT.TRAP`) (d_dealloc rows 14-56) |
| `relinquish_alloc_permit` (::1 and ::2) | `UVIRTCOUNT.DEALLOC.SMPOOL 0x80`, plus `STS.U8 [0x40+0x1c],1` | d_relinq row 14 |
| `fence::before_thread_sync` / `after_thread_sync` | **no instruction**; a NOP remains | d_fbefore/d_fafter row 8 |
| `wait::ld` | **no instruction**; becomes the consumer's scoreboard wait on the LDTM | d_waitld rows 4/8 |
| `wait::st` | `FENCE.VIEW.ASYNC.T` | d_waitst row 8 |
| `commit` / `.multicast::cluster` / `cta_group::2` | `UTCBAR [UR], URZ` / `UTCBAR.MULTICAST [UR], URZ, URmask` / `UTCBAR.2CTA(.MULTICAST)` | d_commit 12, d_commit_mc1 14, d_commit2 12, d_commit_mc2 14 |

Kernels containing alloc, dealloc or relinquish carry EIATTR 0x4f (6 for ::1, 7 for ::2); see `nvinfo.py tc5x_alloc_0.cubin`.

### 2. The allocator instruction itself (inline SASS, 148 SMs)

| quantity | value | source |
|---|---|---|
| FIND_AND_SET.ALIGN result latency (issue to dependent MOV) | **39 cy**, the same for 32/64/128/256/512 columns and for success or failure | `res_al2_ops_B.json` `lat_*col`: t2-t0 50/50/51 cy, minus 9 cy of CS2R stall and 2 cy of MOV, from control bits in `tc5x_alloc_5_patched_dis.txt` rows 99-104; `res_al2_tp_B.json` `fail_n1`/`fail_n16` slope 39.0 cy/op |
| FSA back-to-back, as KernelScope schedules it | 39 cy/op (every FSA waits on the previous one's scoreboard, `W0 B0`) | `res_al2_tp_B.json`; `tc5x_alloc_7_patched_dis.txt` rows 113-128 |
| FSA with 6 rotating predicates | 12.19 cy/op on `tc5x_alloc_11`, 17.06 cy/op on `tc5x_alloc_17` (build-dependent scoreboard assignment) | `res_al2_tp_B5.json`, `res_al2_tp_B6.json` |
| **FSA pipelined, wait masks binary-edited out** | **4.47-4.50 cy/op failing, 3.63 cy/op success stream** (loop overhead included, about 0.44 cy/op), so roughly 10 in flight | `binpatch_fsa.py`, `binpatch_fsa_edits.json`, `res_al2_tp_nowait.json` |
| FSA + AND pair, scheduler-serialised | 39 cy/pair (19.5 cy/op) | `res_al2_tp_B.json` `pair_*col` |
| AND/OR (the dealloc form) back-to-back | 3.4375 cy/op, i.e. about 3 cy plus loop overhead | `res_al2_tp_B.json` `and_noop`/`or_noop` |
| AND/OR result (old bitmap) visibility | stale at ≤29 cy after issue, visible at ≥30 cy (1,480 CTA samples; clean nominal points: 25 and 27 stale, 33 visible) | `an_opsnop.json`, `res_al2_opsnop_B.json`; `res_al2_opsdly_B.json` (9 cy stale, ≥41 cy gap visible) |
| UVIRTCOUNT.DEALLOC.SMPOOL (relinquish) | 1 issue slot (t1-t0 = 6 vs NOP 2, of which S5 sits on the CS2R) | `res_al2_ops_B.json` `rel_then_alloc` |

Semantics (`res_al2_ops_B.json`; variant A identical in `res_al2_ops_A.json` and `res_al2_tp_A.json`):
- Failure returns UP0 = 0 without blocking.
- `.ALIGN` placement is first-fit at aligned positions. The `align` cell gave 1→0, 2→2, 1→1, 4→4, 1→8, and then 8 failed.
- Non-ALIGN `FIND_AND_SET` is unaligned first-fit and accepts n = 3 and n = 5. The `noalign` cell gave 0, 1, 3, 7, 0xa, 0xb.
- These all trap with **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**: `.ALIGN` with n = 3 (`odd_align`), n = 17 (`big`) and n = 0 (`zero`).
- AND/OR destinations return the **old** bitmap: `last` = 0x1…0xffff in `res_al2_tp_B.json` `pair_*`.
- Relinquish twice, or alloc after relinquish, does not trap.
- Without EIATTR 0x4f, the allocator instructions work identically (variant A).
- **Tool-model miss:** KernelScope models AND/OR with a UR destination as fixed-latency 16 cy. Silicon is still stale at 16 cy (`andor_ret`, `lat_*` AND value 0x0). The same model caused the REFUSED_SCHED in `build5.log`/`build7.log` (first attempts).

### 3. PTX-level sequences (including guardrails)
Sources: `an_ptx4.json` (`cost_*`, `second_*`) and `res_ptx5.json`.

| op | cycles |
|---|---|
| alloc ::1, any N from 32 to 512 | 216 (`cost_*`); a second alloc in the same CTA costs 203-204 (`second_*` `alloc2_cy`) |
| dealloc ::1 | 180-181 |
| relinquish | +10 (39 vs 29 cy on the rep with vs without it) |
| fence::before / ::after_thread_sync | 2, vs 1 for an empty asm or a back-to-back clock pair |
| wait::ld with nothing outstanding | 2 |
| alloc ::2 (2-CTA cluster, 32..512) | rank 0: 363; rank 1: 597 (waits for the handoff) |
| dealloc ::2 | 266 |

### 4. Exhaustion, blocking and CTA admission
- **The admission gate is CONFIRMED** (`an_ptx4_overlap.json`, `an_ptx4b.json`). A kernel carrying EIATTR 0x4f gets a new CTA launched on an SM only while no resident CTA still holds its alloc permit:
  - Without relinquish, 0/148 SMs ever had two overlapping CTAs. This held for 2, 3 and 8 CTAs per SM allowed by smem, and even when the alloc is never executed (`two_noalloc_hold200k`). The next CTA starts 1128-1420 cy (544-704 ns) after the previous one deallocates.
  - With relinquish, all 148 SMs overlap. In `eight_*_relq`, the maximum CTAs alive at once was 7-9 for 32 columns, 5 for 128 columns (4 holders plus 1 spinning) and 2 for 512 columns.
- **Blocking is software.** With relinquish and 512 columns, the second CTA's alloc spins 199,276-199,568 cy (the 200k-cycle hold) and returns 58/183/269 cy (min/p50/max) after the holder's dealloc (`two_512_hold200k_relq`).
- **Second alloc in the same CTA** (`res_ptx4.json`):
  - It succeeds when it fits, with aligned placement: (32,64)→0x40, (32,128)→0x80, (32,256)→0x100, (64,128)→0x80, (256,256)→0x100, (32,32)→0x20.
  - If it cannot fit, it **hangs**: `second_256_512_m0`, `second_512_32_m0` and `second_512_32_m1` hit WorkerTimeoutError at 3.0 s.
  - Alloc after relinquish works (`second_128_128_m1`→0x80).
  - Dealloc followed by re-alloc returns 0x0.
- **Without EIATTR 0x4f**, two co-resident CTAs share one 16-granule bitmap per SM (`res_al2_share_A.json`, 148/148 SMs):
  - FSA 8 in both gave granules 0 and 8.
  - FSA 16 in both gave one success and one failure.
  - 4×FSA 1 in both gave interleaved granules.

### 5. UTCBAR commit (bf16 SS, warp 0; `res_al2_cm_B2.json`, reproduced exactly by `res_al2_cm_C2.json` on another build)

Each cell lists commit→mbarrier observed / total from the first MMA, in cy.

| k MMAs | M128 N256 (128 cy/MMA) | M128 N64 (48) | M64 N64 (32) |
|---|---|---|---|
| 1 | 196 / 223 | 100 / 127 | 84 / 111 |
| 2 | 296 / 351 | 120 / 175 | 88 / 143 |
| 4 | 496 / 607 | 160 / 271 | 96 / 207 |
| 8 | 875 / 1119 | 240 / 463 | 112 / 335 |
| 16 | 896 / 2143 | 315 / 847 | 144 / 591 |
| 64 | 896 / 8287 | 315 / 3151 | 235 / 2127 |

- **Law:** the arrival is observed at t0 + T1 + (k-1)·MMA_cy, with T1 = 223/127/111.
- Commit→arrive grows by (MMA_cy - ≈28 cy issue) per MMA until the in-order tcgen05 queue backs up. It then plateaus at 896 (= 7×128) / 315 / about 235 cy.
- At the plateau, the **UTCBAR itself stalls at issue**: 106 / 26 / 10 cy (`commit_issue`, k ≥ 16), so the commit takes a queue slot.
- The record's `single_done` values (232/136/120, `res_bf16_ss.json`) sit exactly 9 cy above T1. The slopes are identical.
- **Issue cost:** about 1 cy (t2-t1 = 2 including the CS2R). A back-to-back UTCBAR stream costs 5.19 cy each (`ladders` C). Commits interleaved with MMAs cost nothing: the A and B slopes are equal at 128, 48 and 32.
- **The dedup claim is REFUTED** (it comes from HARNESS gotcha and the README "Commit rule"):
  - A commit with no MMA since the previous, already waited, commit arrived 61-62 cy after issue on all SMs (`dedup` ok = 1, `spin_end` 63-64).
  - A first-ever commit with no tcgen05 op in the kernel also arrived (`first_commit` ok = 1, `spin_end` 63-67).
  - With a count-2 barrier: MMA followed by two UTCBARs completes the phase at 230 cy (`cnt2_double` ok = 1). A single commit leaves it incomplete for 64 TRYWAITs (`okA` = 0, 498,704 cy, i.e. about 7.8k cy ≈ 4 µs per unsatisfied TRYWAIT). The next commit with no MMA completes it 70 cy later (`okB` = 1, `res_al2_cm_C2.json`).
  - The hang is reproduced by MMA, UTCBAR [bar], UTCBAR [bar] on a **count-1** barrier: WorkerTimeoutError at 8.0 s (`res_al2_cm_B2.json` `M128N256_samebar`). Two arrivals advance two phases, so the parity wait aliases.
- MMA; UTCBAR [bar]; UTCBAR [bar2] (`double_bar_bar2`): bar completes at 220 cy, bar2 ok by 281.

### 6. Waits (`res_al2_cm_B2.json` `M128N256_waits`, 32x32b.x1)
- FENCE.VIEW.ASYNC.T alone: 2 cy.
- After an STTM, the fence also issues in 2 cy: it does not block at issue.
- STTM → fence → dependent LDTM → consume: 34 cy.
- LDTM → consume (the wait::ld scoreboard wait): 12 cy; 14 cy total.

### 7. UTCBAR.MULTICAST (cta_group::1) in a 2-CTA cluster (M128 N64, 1 MMA, 74 clusters)
- Issue: 2 cy. Local arrival 122 cy after the commit for both mask 1 and mask 3, so delivery to the peer adds nothing locally.
- Mask 2 never completes the local barrier (bounded check 0) but reaches the peer.
- Round trip (commit → peer wakes → PTX remote arrive from lane 0 → rank 0 observes): 478 cy for mask 3, 488 cy for mask 2 (`res_mc_v2.json`).
- Globaltimer one-way estimate, commit to peer warp observing its barrier: mean 68-72 ns, min 64, max 96, n = 222, quantised at 32 ns, about 134-141 cy (`res_mc_v3.json`).
- A PTX `mbarrier.arrive.release.cluster` to the peer takes a mean 372-379 ns to wake it.
- **Trap:** a remote arrive executed by all 32 lanes gave **CUDA_ERROR_LAUNCH_FAILED (719)**. The coredump reads "Warp Barrier Arrival Mismatch" at `SYNCS.PHASECHK.TRANS64.TRYWAIT` (`raw_mc_core.json`, `res_mc_v1.json`).

### Harness traps hit (each was refused or failed with the exact code)
- **REFUSED_MATCH unresolvable_base:** happens when a file has several kernels and a PTX alloc. Fix: one function per artifact (`tc5x_alloc_1_*_dry.json`, `dry5.log`).
- **multi_entry_region:** the `__syncwarp()` divergence slow path rejoins at the start of a region. Fix: `__syncwarp(); pad_s = c;` (`build8.log` history).
- **foreign_row_in_region:** a binder constant-propagated inside `if (msk == 3)`. Fix: bind from another cfg word (`build9.log` history).
- **REFUSED_BIND:** a block that writes URZ, or that reads an unwritten UVP0 (`dry6.log`).
- **TRYWAIT bounded spins:** the first cm run timed out at 15 s because 2000 bounded TRYWAITs at about 7.8k cy each add up (`res_al2_cm_B_try1_timeout.json`).