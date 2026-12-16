## x_alloc: TMEM allocator, fences, waits and commit (B200, sm_100a) — reviewed

All paths are relative to `$SP/tc5/x_alloc/`. FINDINGS.md was not written (the harness refuses report .md files from subagents). This review re-derived every number from the raw_*.json outputs with independent decoding. Items marked [corrected] or [downgraded] differ from the agent's text.

**Method**
- Timed regions are inline SASS (KernelScope `inline_sass`, sb_scope `program+stalls`); patch ids and shas are in `tc5x_alloc_N.patches.json`.
- The plain-PTX kernels (`ptx4.cu`, `ptx5.cu`) ran as built. Their `%clock` reads compile to S2UR/CS2R pairs.
- All cells ran on 148 SMs; the cluster cells used 74 clusters of 2. Clocks are SM cycles (≈1965 MHz).
- Value gate (D == nMMA × 16, uniform fills): bad = 0 in every cm/mc cell that completed. The samebar cell hung, and its bad = 0 comes from a zero-filled salvage.
- **Variant B** has a PTX alloc of 512 in the prologue (EIATTR 0x4f expected) and clears/restores the bitmap with `UTCATOMSWS.AND/OR`. **Variant A** (`tc5x_alloc_6`) has no PTX tcgen05 op. The patched cubins' nv.info was not saved, so A's lack of 0x4f is inferred from the source and from its behaviour.

### 1. What ptxas emits (donor `tc5x_alloc_0`, `donor_dis*.txt`, `ptx4_dis.txt`): CONFIRMED
| PTX | SASS |
|---|---|
| `alloc.cta_group::1 [s], N` | `ELECT`, `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, URd, URn` (URn = N>>5), an unbounded `NANOSLEEP 0x64` retry loop, `STS dst = idx<<5`, and guardrail `ATOMS.OR` at smem 0x54/0x58 |
| `alloc.cta_group::2` | `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN`, even CTA only; result handed over via `STAS` and the guardrail mbarrier at 0x48 |
| `dealloc` (::1 and ::2) | `UTCATOMSWS.AND URZ, ~mask` (no .2CTA) plus two guardrail trap calls |
| `relinquish_alloc_permit` | `UVIRTCOUNT.DEALLOC.SMPOOL 0x80` + `STS.U8 [0x5c], 1` |
| `fence::before/after_thread_sync` | no instruction (a NOP remains) |
| `wait::ld` | the consumer's scoreboard wait on the LDTM (a NOP when nothing is outstanding) |
| `wait::st` | `FENCE.VIEW.ASYNC.T` |
| `commit` (/.multicast / ::2) | `UTCBAR [UR], URZ` / `UTCBAR.MULTICAST [UR], URZ, URmask` / `UTCBAR.2CTA(.MULTICAST)` |

EIATTR 0x4f is 6 for ::1 and 7 for ::2 on every kernel with alloc, dealloc or relinquish, and absent on commit/fence/wait kernels (verified by parsing `tc5x_alloc_0.cubin`).

### 2. The allocator instruction (inline SASS, 148 SMs)
| quantity | value | source |
|---|---|---|
| FIND_AND_SET.ALIGN result latency (issue to dependent MOV) | **39 cy**, the same for 32-512 columns and for success or failure | `res_al2_ops_B.json` t2-t0 50/50/51 − CS2R S9 − MOV S2; `tc5x_alloc_5_patched_dis.txt` rows 99-103; `res_al2_tp_B.json` fail slope 624 cy / 16 ops |
| FSA back-to-back as scheduled (W0 B0 on each) | 39 cy/op | `res_al2_tp_B.json`; `tc5x_alloc_7` rows 113-128 |
| FSA with 6 rotating predicates | 12.19 cy/op (`tc5x_alloc_11`), 17.06 (`tc5x_alloc_17`). These are exactly 5×39/16 and 7×39/16: the longest same-scoreboard FSA chain per iteration, not the predicates | `res_al2_tp_B5/B6.json` |
| [corrected] FSA with wait masks binary-edited out | The loop sustains ≥1 failing FSA per 3.63 cy (58 cy per 16 ops). That loop is issue-bound: 28 cy of FSA stall bits + a 22-cy loop tail. The hardware throughput limit was **not** reached. The '4.5 cy/op failing' cell is not a throughput: its first FSA keeps a B0 wait on the previous iteration's FSAs (one 39-cy latency per iteration). The '3.63 success stream' is mislabeled: the bitmap is full after iteration 1, so the slope is over failing FSAs. Loop overhead is ≥1.375 cy/op, not 0.44. 'About 10 in flight' is unmeasured | `binpatch_fsa_edits.json`, `res_al2_tp_nowait.json`, `tc5x_alloc_17_patched_dis.txt` rows 472-490 and 530-548 |
| FSA + AND pair (scheduler-serialised) | 39 cy/pair | `res_al2_tp_B.json` pair_* |
| [downgraded] AND/OR back-to-back (UR destination; the URZ dealloc form was not timed) | 3.4375 cy/op including the loop: 55 cy per 16 ops with a 22-cy loop tail in the control bits. The per-op cost lies somewhere in about 2.1-3.4 cy | `res_al2_tp_B.json` and_noop/or_noop |
| [corrected] AND/OR result (old bitmap) visibility | stale at 27 cy after issue (clean samples); visible by ≤30 cy. So 28-30 cy, probably 30: the opsdly dly0 read lands about 29 cy after the AND and is stale, if build 10's control bits match those of the identical block in build 14 | `an_opsnop.json`, `res_al2_opsdly_B.json` |
| UVIRTCOUNT.DEALLOC.SMPOOL | issues in its S1 slot (t1-t0 = 6 = CS2R S5 + S1) | `res_al2_ops_B.json` rel_then_alloc |

Semantics (`res_al2_ops_B.json`; variant A identical in `res_al2_ops_A.json` / `res_al2_tp_A.json`):
- A failed FSA returns UP0 = 0 without blocking (same 39 cy).
- `.ALIGN` places at the lowest free aligned position: 1→0, 2→2, 1→1, 4→4, 1→8, then 8 fails. Freed space is reused at 0. First-fit vs best-fit is not distinguished.
- Non-ALIGN `FIND_AND_SET` is unaligned, packs at the lowest address, and accepts n = 3 and 5: 0, 1, 3, 7, 0xa, 0xb.
- [corrected] Traps (715): `.ALIGN` n = 0 traps (isolated). The cell [3,3,5,6,7,1] traps and the cell [17,32,…] traps, but which op traps in each is not isolated.
- AND/OR destinations return the **old** bitmap (pair_* last = 0x1…0xffff). A read 16 cy after issue is stale, which is a KernelScope fixed-latency model miss (`andor_ret`). The build5/build7 REFUSED_SCHED attribution is not supported by the saved logs.
- Relinquish twice, or alloc after relinquish, does not trap.
- A failed FSA appears to leave its destination UR unchanged (0xf survives in `res_al2_tp_nowait.json`): PLAUSIBLE.

### 3. PTX-level sequences (`an_ptx4.json`, `res_ptx5.json`)
| op | cycles |
|---|---|
| alloc ::1, any N 32-512 | 216; a second alloc in the same CTA 203-204 |
| dealloc ::1 | 180-181 |
| [corrected] relinquish | 15 cy of issue on this schedule (ELECT S1, IMAD S1, UVIRTCOUNT S11, STS.U8 S2). The measured 39 vs 29 cy compares fall-through with a taken branch (≈5-cy penalty) |
| fence::before / after_thread_sync | 2 (one NOP), vs 1 for an empty asm or a clock pair |
| wait::ld with nothing outstanding | 2 (one NOP) |
| alloc ::2 (32-512) | rank 0: 363; rank 1: 597 (includes waiting for rank 0's handoff) |
| dealloc ::2 | 266 |

Do not quote `alloc1_cy` (p_second) or the p_two `alloc_cy_*` as alloc cost: they include a cold global load of the parameters (about 2.4k cy even when no alloc runs).

### 4. Exhaustion, blocking and CTA admission
- **Admission gate (CONFIRMED)** (`an_ptx4_overlap.json`, `an_ptx4b.json`). A kernel with EIATTR 0x4f gets a new CTA on an SM only while no resident CTA still holds its alloc permit.
  - Without relinquish: 0/148 SMs had overlapping CTAs. This held for 2, 3 and 8 CTAs/SM allowed by smem, and also with no alloc executed (`two_noalloc_hold200k`).
  - [corrected] The next CTA's first clock read comes **1118-1420 cy (512-704 ns)** after the previous CTA's dealloc. That interval includes the old CTA's tail and exit plus the launch.
  - With relinquish: all 148 SMs overlap. Max CTAs alive at once: 7-9 for 32 columns (smem-limited), 5 for 128 columns (4 holders + 1 spinning), 2 for 512 columns.
- **Blocking is software** (the NANOSLEEP 0x64 retry loop). With relinquish and 512 columns, the second CTA's alloc spins 199,276-199,568 cy and returns 58/183/269 cy (min/p50/max) after the holder's dealloc (`two_512_hold200k_relq`).
- **Second alloc in the same CTA** (`res_ptx4.json`):
  - It succeeds when it fits, with aligned placement: (32,64)→0x40, (32,128)→0x80, (32,256)→0x100, (64,128)→0x80, (128,256)→0x100, (256,256)→0x100, (32,32)→0x20.
  - It **hangs** when it cannot fit (`second_256_512_m0`, `second_512_32_m0`, `second_512_32_m1`: WorkerTimeout 3.0 s).
  - Alloc after relinquish works (→0x80). Dealloc followed by re-alloc returns 0x0.
- **Without EIATTR 0x4f** (`res_al2_share_A.json`, 148/148 SMs): two co-resident CTAs that start within 3-5 cy of each other share one 16-granule bitmap. FSA 8 in both gives granules 0 and 8; FSA 16 in both gives one success and one failure; 4×FSA 1 in both gives interleaved granules.

### 5. UTCBAR commit (bf16 SS, warp 0; `res_al2_cm_B2.json`, identical in `res_al2_cm_C2.json`)
Each cell is commit→mbarrier observed / total from the first MMA, in cy.

| k | M128N256 (128 cy/MMA) | M128N64 (48) | M64N64 (32) |
|---|---|---|---|
| 1 | 196 / 223 | 100 / 127 | 84 / 111 |
| 2 | 296 / 351 | 120 / 175 | 88 / 143 |
| 4 | 496 / 607 | 160 / 271 | 96 / 207 |
| 8 | 875 / 1119 | 240 / 463 | 112 / 335 |
| 16 | 896 / 2143 | 315 / 847 | 144 / 591 |
| 64 | 896 / 8287 | 315 / 3151 | 235 / 2127 |

- **Law (exact at all 21 points):** the arrival is observed at t0 + T1 + (k−1)·MMA_cy, with T1 = 223/127/111. The record's `single_done` (232/136/120, `gen/res_bf16_ss.json`) is exactly 9 cy above T1, with identical slopes.
- Commit→arrive grows by (MMA_cy − 28) per MMA, since the MMA loop issues at 28 cy/MMA. It plateaus at 896 (= 7×128) and 315 cy for the two M128 shapes. [corrected] For M64N64 only k = 64 departs from the linear trend (235 vs 336), so no plateau is established.
- [corrected] UTCBAR stalls at issue once the tcgen05 queue backs up:
  - M128N256: 23 cy at k = 8 and 106 cy at k ≥ 16.
  - M128N64: 26 cy at k ≥ 16.
  - M64N64: 10 cy at k = 64 only (2 cy at k = 16 and 32).
- Issue cost: t2−t1 = 2 cy including the CS2R. Commits interleaved with MMAs cost nothing while MMA-bound (A = B slopes at 128/48/32). [downgraded] A back-to-back UTCBAR loop runs 5.19 cy/op **including** its loop tail, so the per-UTCBAR cost is lower and not isolated.
- **The dedup claim is REFUTED** (HARNESS gotcha / README "Commit rule"):
  - A commit with no MMA since the previous, already-waited commit arrives ≤61-62 cy after issue on all SMs (`dedup` ok = 1, no deferred extra arrival).
  - [corrected] The first commit with **no prior MMA** arrives too (`first_commit` ok = 1). The prologue had executed tcgen05.alloc and relinquish.
  - On a count-2 barrier: MMA + two UTCBARs completes the phase at 230 cy (`cnt2_double`). A single commit leaves it incomplete through 64 TRYWAITs (498,704 cy ≈ 7.8k cy each, assuming the default limit of 64). A following commit with no new MMA completes it 70 cy later (`res_al2_cm_C2.json`).
  - MMA; UTCBAR [bar]; UTCBAR [bar] on a **count-1** barrier hangs (WorkerTimeout 8 s, `M128N256_samebar`). This is consistent with two arrivals advancing two phases and aliasing the parity wait. The mechanism is inferred (strongly supported by `cnt2_double`), not observed.
  - MMA; UTCBAR [bar]; UTCBAR [bar2]: bar completes at 220 cy; bar2 was already complete when checked at 281 cy.

### 6. Waits (`res_al2_cm_B2.json` M128N256_waits, 32x32b.x1)
- FENCE.VIEW.ASYNC.T alone: 2 cy.
- After an STTM (which itself takes 9 cy at issue), the fence also issues in 2 cy: it does not block.
- STTM → fence → dependent LDTM → consume: 34 cy.
- LDTM → consume (the wait::ld scoreboard wait): 12 cy; 14 cy total. The readback is correct.

### 7. UTCBAR.MULTICAST (cta_group::1) in a 2-CTA cluster (M128N64, 1 MMA, 74 clusters)
- Issue: 2 cy. Local arrival is 122 cy after the commit for both mask 1 and mask 3 (`res_mc_v2.json`).
- Mask 2 never completes the local barrier (64-TRYWAIT check) but does reach the peer.
- Round trip (commit → peer wakes → lane-0 PTX `arrive.release.cluster` → rank 0 observes): 478 cy for mask 3 and 488 cy for mask 2 (v2, reps 1-3; rep 0 593-1023). [added] In v3, rank 1 stores to global before its release arrive, which inflated this to 602-1054 cy. Release-ordering of pending stores dominates these legs.
- Globaltimer one-way, commit issue to the peer warp observing its barrier: every sample is 64 or 96 ns, mean 68-72 ns (≈134-141 cy, n = 222; `res_mc_v3.json`). The 32-ns quantum and cross-SM skew are unmeasured, and the interval includes MMA completion (local arrival ≈61 ns).
- [downgraded] The PTX ping-pong baseline (mean 372-379 ns, bimodal 256-288 vs 448 ns) includes the release ordering of 8 pending global stores from the previous rep. It is not a remote-arrive latency.
- **Trap:** the v1 kernel (all-32-lane remote arrives, no `__syncwarp`) gave CUDA_ERROR_LAUNCH_FAILED (719), with the coredump reading "Warp Barrier Arrival Mismatch" at `SYNCS.PHASECHK.TRANS64.TRYWAIT` (`raw_mc_core.json`). Lane-0 arrives plus `__syncwarp` fixed it; the two changes were not separated.

### Harness traps hit
- **REFUSED_MATCH `unresolvable_base`:** several kernels plus a PTX alloc in one artifact (`tc5x_alloc_1_*_dry.json`, `dry5.log`). Fix: one function per artifact.
- **Multi-entry region:** `dry5.log` shows the a2_cm "branches into the marker loop … exactly one entry" refusal. The fix was `__syncwarp(); pad_s = c;`. build8.log no longer holds the refusal text.
- **foreign_row_in_region:** no record survives (build9.log only says 'build ok').
- **REFUSED_BIND:** a block that writes URZ, or that reads an unwritten UVP0 (`dry6.log`).
- **First cm run timed out at 15 s** (`res_al2_cm_B_try1_timeout.json`). [corrected] The cause is unknown: 2000 bounded TRYWAITs at ≈7.8k cy add up to only ≈8 ms, and the run's configuration was not saved.

### Open items (agent's, still valid)
- NOT-EVALUATED:
  - inline-SASS latency/throughput of UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN
  - UTCBAR.2CTA(.MULTICAST) timing
  - a CTA exiting with TMEM still allocated
  - a cta_group::2 kernel under the admission gate
  - UTCBAR.MULTICAST outside a cluster
  - B300
- FSA hardware throughput: re-measure with the first-FSA wait also removed (or pointed at its own scoreboard), S1 stall bits, a bitmap reset per iteration for a true success stream, and a NOP-loop baseline for the loop tail.
- Isolate which of n ∈ {3,5,6,7} and {17,32} trap: one op per cell.
- Exact one-way commit→peer latency, and the PTX remote-arrive latency without pending global stores.
- Record README and HARNESS.md corrections:
  - (a) The dedup gotcha is REFUTED. An empty commit arrives; the observed hang fits parity aliasing from two arrivals on a count-1 barrier.
  - (b) relinquish_alloc_permit gates CTA admission per SM for EIATTR 0x4f kernels.