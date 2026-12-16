# E0590 — tcgen05 on B200 (and B300) via inline SASS: every encoding bit, every runtime input, MMA/TMEM latency and throughput across all shapes, semantics

**Trimmed copy.** This folder is a trimmed copy of the original experiment folder (2,722 files, 80 MB), kept as an example of how the agents did this work. It keeps the write-ups (this README, `HARNESS.md`, the analyst and reviewer reports in `wf/`, the `FINDINGS.md` files), the generators, harness libraries and tools, a few kernel sources, the main scripts of each topic and a small sample of result files. Left out are logs and stderr, cubins, pickles and other binary dumps, bulk raw and per-run JSON results (including `rates.json` and `encoding/*.json`), the copies of the `gen/` harness inside each `x_*/` folder, most machine-generated `.cu` scaffolds, near-duplicate scripts, hash lists, the prior-records digest `prior/digest.md` and the per-run summaries in `gen/run1/` and `gen/run2/`, so many files named below are missing on purpose. Private paths and names in the scripts were replaced by placeholders such as `<scratch>`, and the scripts are not expected to run as they are. Paths that start with `wiki/`, such as `wiki/CLAUDE.md` (the archive's rules) and `wiki/experiments/…`, and the source name `wiki103` (the archive's B300 tree) belong to the private record archive, not to this folder. This paragraph and its blank line add two lines, so a line N cited in the ERRATUM below is line N + 7 of this copy instead of N + 5.

**ERRATUM (2026-10-13):** No measured cycle count, trap or value of this record is overturned; the follow-up E0591 measured most open items and confirmed
most laws out of sample, and it corrects a mislabelled multicast mask (line 717), the tc5_tm3 forwarding argument (line 3508), the "only medians are stored"
note (line 1397), stale HARNESS and x_cg2b provenance claims, an off-rule estimator in the 14 two-CTA rates (≤ 0.70 cy), and over-general scopes or counts
(i8 and .ws legality, block-scaled sparse and A_KEEP costs, TS-latency miss counts, B300 TMEM misses, NVML-clock conversions) — see [ERRATUM](#erratum-2026-10-13--corrections-and-extensions-from-e0591) at the end.

**Identity:** canonical number **E0590**. The work was done under the working number **E0580**, and files inside `gen/`, `x_*/`, `wf/`
and `HARNESS.md` still say E0580. It was sealed on its branch as E0589 and renumbered to E0590 before reaching main, because
concurrent unmerged branches hold E0580–E0589 (one branch: E0580–E0588 TMA series and E0589-l2-throughput-clock-domain;
another branch: E0580). No citation of E0580-tcgen05 or E0589-tcgen05 exists on main.

**Status: SEALED 2026-10-12.**

**Silicon:**
- NVIDIA B200, sm_100a, 148 SMs. Many boards were used; every one gave identical cycle counts. NVML clock 1965 MHz post-batch.
- NVIDIA B300 SXM6 AC, sm_103a, 148 SMs, NVML clock 2032 MHz, for §6.
- All runs went through Modal KernelBox; SASS was written via KernelScope inline SASS.

**Brief.** Inline-SASS microbenchmarking of tcgen05 on B200, for both latency and throughput:
- across all shapes, including small-N/large-M and small-M/large-N (small-batch inference);
- covering the MMA and TMEM read/write;
- validating and extending all prior records;
- decoding the exact format and meaning of every bit of the instructions and of their uniform-register (UR) inputs;
- K=96 and a small validation sample on B300 (FP4 K=64 latency).

**Where each part of the brief is answered:**

| brief item | answer | section |
|---|---|---|
| MMA throughput, all shapes | one law per family, each retrodicted: dense 1-CTA 323/0, sparse 142/0, round-3 N-step-8/.ws 183/0, 2-CTA TS 112/112; 2-CTA SS laws REFUTED | §3.2–3.9 |
| MMA latency, all shapes | single-MMA completion laws per kind/form (SS + .ws 223/223, TS 100/100 + 150/150), per-column D visibility, commit → arrival (1-CTA and 2-CTA) | §3.11 |
| small N with large M; small M with large N | best per-SM configuration and % of peak at N = 8..64 (128 rows/SM) and at 32/64 rows/SM for N = 64..256 | §3.10 (a), (b) |
| TMEM read/write (LDTM/STTM) latency and throughput | every shape and .xN (v2: 147 cells, law 343/400 exact), per-SP ceiling, LDTM latency max(11, 10 + U/2), register ↔ TMEM value maps | §5.1–5.6a |
| other TMEM traffic | UTCCP, UTCSHIFT, alloc, UTCBAR, fences, UR forwarding | §5.7–5.15 |
| every bit of the instructions | 128-bit field maps, legality, control word, sm_103a differences | §1 |
| every bit of the UR inputs, and what they mean | smem descriptor, idesc (dense, block-scaled), TMEM addresses, sparse metadata, scale factors, masks, D/A layouts; arithmetic semantics | §2, §4 |
| all existing data, validated and extended | verdict on every quantitative prior tcgen05 claim (22 records, R1/R3/R5/K1/K4, wiki103, `wiki/tcgen05-and-hmma-b200.md`) | §7 |
| K=96 on B300 | idesc bit 31; cost law 117/117 (28/28 parameter-free cells); collector, 2-CTA, latency, semantics | §6.1–6.7 |
| B300 validation sample, FP4 K=64 latency | B300 = B200 in SM cycles except 5/24 TMEM fields; FP4 K=64 single MMA 134 / 230 cy (N64 / N256) on both | §6.8 |
| what was not measured | NOT-EVALUATED lists | §1.12, §2.13, §3.13, §4.10, §5.17, §6.11, §7.11 |

## Headline results

All results are on B200 (sm_100a) unless marked B300. Every 1-CTA dense and sparse throughput cell in `gen/` (465/465) is value-gated and identical on all 148 SMs; cells without a per-cell gate are listed in §0.4, and the 2-CTA slow SM pairs in §3.9. Per-rung data
for the 2219 rate records is in `rates.json` (all REDERIVABLE; 979 from the `gen/` sweeps plus 1240 from the topic directories).

**Encoding** (§1).
- There are complete 128-bit maps for UTC{H,I,Q,O}MMA, LDTM/STTM, UTCCP, UTCSHIFT, UTCBAR, UTCATOMSWS, UVIRTCOUNT and FENCE.VIEW.ASYNC, together with the control-word legality per opcode (nvdisasm bit flips over 25 base words, `encoding/*.json`; decoder legality is not silicon legality, and the open bits are listed in §1.12).
- The MMA word holds:
  - the form (SS/TS/±SF) in [9:12);
  - the kind in [72:74);
  - .ASHIFT at bit 74 and the scale_d immediate in [75:79);
  - BUFFER in [79:81), and B_KEEP/B_REUSE at 81/82;
  - .WS at bit 83, A_KEEP at 84, .2CTA at 85 and A_REUSE at 86;
  - the accumulate predicate in [87:91);
  - the extra-UR operand (SF pair, lane mask or zero-column descriptor) in [48:56).
- B300 uses the same map.
- LDTM/STTM shape codes 6/7 trap 715. On LDTM/STTM, the fields nvdisasm ignores are also ignored by the hardware (one all-ones pattern per field, 32x32b.x1 template only, `x_tmcp2/res_sv_edit.json`; other patterns, templates and opcodes NOT-EVALUATED, §5.6, §5.17).

**Runtime inputs** (§2). Every field of the smem descriptor, the instruction descriptor (per kind), the TMEM address, the sparse metadata, the scale factors, the disable-output-lane mask and the .ws zero-column descriptor has been measured (the few untested bits are listed in §2.13). That includes the traps (715/716/700), the alignment rules and every D/A layout in TMEM, including the register↔(lane, column) map of every LDTM/STTM shape (x1/x2 value-checked; .x4 and wider NOT-EVALUATED, §5.17). Field × kind combinations still untested (e.g. block-scaled idesc bits 3 and 6, zero-column bits 37–38, every descriptor law under cta_group::2, all of §2 on B300) are listed in §2.13.

**MMA cost** (§3, laws applied to every cell). All laws are kind-independent, except the block-scaled TS floor of 12 and a few 2-CTA block-scaled cells (§3.3, §3.8):

| family | law (cy/MMA) | retrodiction (hits/misses) |
|---|---|---|
| dense SS | `max(F_M, (M+N)/4, N/2)`, F64 = 23, F128 = 39 | 190/0 |
| TS | 8 at N=8, 9 at N=16, N/2 above (every N in steps of 8); block-scaled max(12, N/2) | 100/0 + 150/0 |
| .ws | legal N found: 64, 128, 256; every other N tried (16, 32, 72, 80, 96, 112, 144, 192, 224) traps 715. SS: 12 + N/4 (M=32), 16 + N/4 (M=64), max(48, 10 + N/2) (M=128). TS: 12 + N/4 (M ≤ 64), max(42, 10 + N/2) (M=128) | 33/0 in-sample; TS branch 21/0 out of sample (round 3) |
| sparse | `max(F_M, M/4 + N/2)`; TS 9/10/N/2 | 142/0 |
| A_KEEP | SS costs exactly TS. 2+ issuing warps or CTAs on one SM lose the benefit ("one A collector per SM" is an interpretation, §3.5) | — |
| .ws B_KEEP | max(7+M/4, M·N/256): REFUTED as stated, miss hws_ss M32 N128 18 vs 16. Lost with 2/4 issuers (14/14 B cells, `x_misc2/res_cs.json`) | 8/1 (`gen/res_mm2_coll.json`) |

- Multi-issuer throughput is unchanged.
- 2-CTA: TS laws CONFIRMED; SS laws REFUTED (M128 has an in-sample refit, 86/86; M256 is a measured table). M=256 has exact 3-MMA cycles, and some SM pairs inside SM16–31 run slow in 2-CTA (that this is 2-CTA-only is a cross-board inference).
- New traps: i8 at N%16 == 8 with N ≥ 40; 2-CTA at N%16 == 8 (N8–56 tried; N72–248 NOT-EVALUATED); block-scaled at M ≠ 128 in 1-CTA.
- §3 has a small-batch configuration table.
- Latency: D columns become visible progressively, two columns per cycle, starting ≈42 cy after issue for SS M128, ≈26 for SS M64 and ≈10 for TS (poll-timestamp frame; +14 cy in the LDTM-issue frame). The commit is observed ≈52.5 cy after the last column in that frame (≈38.5 in the LDTM-issue frame).

**Semantics** (§4).
- One float accumulation law reproduces 737,280/737,280 cells over 90 dumps (`x_num2/retro_result.json`); commit rate 185,678/185,678 (§4.2). Scope: M128 N64, 1-CTA, K-major, no swizzle; 2-CTA, sparse, .ws and block-scaled are NOT-EVALUATED:
  - per-product and C truncation toward zero onto 2^(X−25), where X = max exponent sum of the nonzero products and C, clamped to X ≥ −133;
  - an exact sum;
  - RZ to fp32, or RNE for the f16 accumulator.
  - NaN gives 0x7fffffff (0x00007fff with the f16 accumulator). Overflow gives ±inf. Every zero F32 result is +0 (the F16 zero sign is NOT-EVALUATED).
- Block-scaled kinds follow LAW-O/LAW-Q, reproducing 819,200/819,200 cells (`x_blockscale/retro_law.json`). Commit rate 19,746/19,746, but 15,650 of those are the fit data (exp9 + exp13); the only a-priori discriminating hits are exp14's 4,096 nvf4 cells, which an F=36 variant fits equally (§4.4).
- Sparse metadata format, index clamping and tf32 half-indexing.
- scale_d computes `D = A·B + D·2^-s`. It also applies to dense f8f6f4, which the assembler refuses, is ignored on i8 and block-scaled kinds, and traps on .ws.
- .ASHIFT rewrites the A tile in TMEM.
- Collector value semantics: BUFFER0–3 select B-collector storage (distinct storage shown for three pairs; four simultaneously valid buffers is NOT-EVALUATED), and an A-reuse window (its pipe-drain cause is an inference).
- Undocumented formats: E3M4 at format code 2, and sign-magnitude int4 (0..7, −0..−7) at UTCOMMA.4X format 0.
- int8: saturate clamps and no-saturate wraps.

**TMEM** (§5).
- The streaming rate is per sub-partition (warp % 4): 2 columns per cycle for 32x32b, halved for 16x256b. SM ceilings are 1024 / 512 / 256 B/cy for LD and ST alike. LD and ST share a sub-partition's bandwidth (per-SP law 178 hits / 6 named misses, `x_tmcp2/laws_tl.json`; v2 sweep law 343/400 exact, §5.2–5.2a).
- LDTM latency (issue → dependent issue) is max(11, 10 + U/2). The earlier max(19, 18 + U/2) equals 8 + that latency; how the 8 cy split between R2UR forwarding and consumer issue is NOT-EVALUATED (the tc5_tm3 binary was not disassembled).
- UTCCP moves ≈64 source B/cy for every shape except 4x256b. 4x256b is issue-bound: one warp issues it every 4.000 cy, an upper bound on the copy time; the copy unit's own rate is NOT-EVALUATED. Layout, decompression and ordering laws are recorded.
- Every UTCBAR arrives. The earlier "commit dedup" claim is REFUTED (parity was passed in bit 0).
- R2UR→MMA forwarding takes 6 cy, and R2UR→LDTM/STTM/UTCCP 12 cy. The "≥32 cy" figure is REFUTED.

**B300** (§6).
- K=96 is idesc bit 31 on the ordinary UTCOMMA(.BLOCK16): `cy = max(F, smem_bytes/128, N/2)`, which retrodicts 117/117 cells (`x_b300/k96_analysis.json`). 29 of them sit on floors (4 K=96 floors fitted on 12 cells); the parameter-free test is 28/28 K=96 cells (§6.3).
- Validation against B200 gave identical cycle counts in every MMA, UTCCP, forwarding, 2-CTA and LDTM-poll cell; TMEM matched 19/24 fields (the 5 misses are 16-warp cells, ≤ 2 cy).
- FP4 K=64 single-MMA latency is not lower on B300: 134 cy (N64) and 230 cy (N256) on both GPUs, same day (`x_b300/compare_b300_b200.json`; §6.8).
- The sm_103a KernelScope assembler mis-encodes TS block-scaled UTCQMMA.

**Prior records** (§7). Verdicts on every prior tcgen05 claim: CONFIRMED, REFUTED, REFINED (= REFUTED as stated, with the replacement given) or NOT-EVALUATED.

Sections: §0 method/reproduction · §1 encoding · §2 UR inputs · §3 MMA cost & latency · §4 semantics · §5 TMEM/UTCCP/alloc/commit/forwarding ·
§6 B300 · §7 prior records.

## 0. Silicon, method, reproduction, record layout

### 0.1 Silicon

| GPU (KernelBox `gpu` block) | cc / arch | SMs | NVML SM clock (post-batch) | boards (distinct uuids) | where |
|---|---|---|---|---|---|
| "NVIDIA B200" | 10.0 / sm_100a | 148 | 1965 MHz current = max = applications; mem 3996 MHz; P0 in every sample (2,331 samples) | 180 across all record JSONs (152 before round 3); 19 in `gen/` | `gen/` and 11 topic dirs (`x_alloc`, `x_b300`, `x_blockscale`, `x_cg2b`, `x_desc2`, `x_masks`, `x_misc2`, `x_num2`, `x_scaled`, `x_tmcp2`, `x_utccp`); no committed JSON in `x_sparse/` or `x_main/` carries a device block |
| "NVIDIA B300 SXM6 AC" | 10.3 / sm_103a | 148 | 2032 MHz (current = max = applications); mem 3996 MHz; P0 (200 samples) | 16 | `x_b300/` only (run 2026-10-12 13:56–14:44 UTC per `wf/gpu_b300_reviewed.md`; NVML samples in committed JSON 14:07–14:42) |

Both report `l2_bytes` 132,644,864. Census: every `gpu` block in every record JSON, by my script over the record at commit 394d3530 (the per-file boards are in each `raw_*.json` → `results[].gpu`). At 78b6c04f, before round 3, the same script gives 152 B200 boards and 1,938 samples.

Boards behind the `gen/` stores, by run (R1/R2/R3 defined in §0.5):

| store | R1 (commit a316e096) | R2 (6452bd15) | R3 = current file (6cff87ce) |
|---|---|---|---|
| bf16_ss | bfb76fd2 | 339db024 | 2c45b2f7 |
| fmt_ss | f54e7d09 | b9bf953b | 75d07953 |
| fmt_ts | 8330cdbb | b80fe5f0 | (R2 file kept) |
| fmt_ws | 8fced409 | ae326f7f | e884b440 |
| sp_ss / sp_ts / sp_wsiso | raw not kept | 9cf91a7a / 28613907 / 2f3c0f66 | 49f6c830 / 65a377b4 / a63c817a |
| cg2 | a705fbf3 | 2a00e67f | (R2 kept) |
| cp, mm2_multi+coll, mm2_lat, sp_probe | — | 85654701, d58de23f, 7ddad14f, 37ceca99 | (R2 kept) |
| cbt parity-31 rerun (separate run, commit bf1aeff7, NVML 12:52 UTC) | — | — | ab9e93e7 (`gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`) |

- Timer: `CS2R.32 Rx, SR_CLOCKLO` (SM cycles). Clocks were not controlled; NVML is sampled once after each batch. Wall-time conversions use 1965 MHz (B200) / 2032 MHz (B300).
- Every `gen/` MMA timing cell: grid 148 CTAs × 128 threads, 98,304 B smem (`tools/kbrun.py: item`), one CTA per SM. smid takes 148 distinct values in every cell: per `wf/ana_revalidate_verified.md` §3 (R2), and by my check of the current raw of all 7 1-CTA stores (465/465 cells). 2-CTA cells: 74 clusters of 2.
- Not recorded anywhere in the record: driver and nvcc/ptxas versions of the KernelScope builds (NOT-EVALUATED). The only saved build reply in `gen/` (`gen/build.json`, artifact `tc5_mma_h`) shows `nvcc_flags ['--use_fast_math']`, the KernelScope default. `gen/rl_*.json` and `gen/res_tm_*.json` carry no device uuid.

### 0.2 Inline-SASS method

**Build → patch → retrieve → run.**
1. CUDA scaffold (`gen/*.cu`, emitted by `gen/gen_mma.py`, `gen_sem.py`, `gen_tm.py`, `gen_cp.py`, `gen_mma2.py`, `gen_cg2.py`, `gen_rl.py`). Its timed or semantic regions are `__sass__(in(x), out(y), inout(z)) { …SASS… }` blocks. Binders: `$x` = C variable; scratch `UV#` (uniform 32-bit), `UDV#` (uniform .x/.y pair), `V#`, `VP#`; raw registers and labels allowed (`HARNESS.md`).
2. `gen/ksb.py <artifact> <file.cu>`: KernelScope `propose_version` (fallback `kernel_new`; `gpu_type` hardcoded B200 in `gen/ksb.py`, while sm_103a builds used `x_b300/ksb103.py` with B300), then `inline_sass` with `sb_scope "program+stalls"`, `verify "inline"` on all functions → `<artifact>.patches.json` = `{"all": {patch_id, sha}}`. Example: `gen/tc5_mma_all.patches.json` = patch 3, sha 4058496f…, 17 kernels.
3. `tools/kbrun.py: get_patched_cubin` takes the cubin from KernelScope `run {dry_run:"submit"}` and asserts its sha256 equals the patches file. Only patched cubins are run.
4. KernelBox `submit_cubin_batch` items (`kbrun.item` / `simple_item`): cubin b64 + per-cell cfg words + outputs. `eval_timeout_s` is 20 s for grouped safe cells and 3–5 s for risky cells (one cell per item). `salvage` snapshots recover the outputs of hung items. Since R2 every output is inlined (zlib+b64) in the saved `raw_*.json`, except `gen/raw_sp_probe_0.json` (R2, 07:56 UTC), which holds only volume references.
- Runtime inputs come from a 16-word cfg row per cell (`gen/gen_mma.py` docstring, `gen/cfglib.py: cfg`): idesc, A/B smem offsets and descriptors, TMEM D / TS-A / SFA / SFB / sparse-metadata columns, expect, ladder, flags (incl. nreps and check column), and the single-MMA count. New idesc/descriptor variants therefore need no rebuild.
- Artifacts: 14 base builds with committed patch files (`gen/tc5_{mma_all,mma_h,sem,mm2,cg2,cp,tm,tm2,tm3,rl,rl2,rl3,cbt,wt}.patches.json`; `tc5_mma_h` was later lost in a KernelScope restart), and 69 topic-build names `tc5x_<topic>_<n>` referenced in `x_*/` and `wf/` at 394d3530: alloc 16, b300 12, utccp 11, misc2 8, tmcp2 6, masks 5, cg2b 4, scaled 3, sparse 2, blockscale 1, num2 1; desc2 built none (54 before round 3). `tc5x_misc2_5` (probe v3) was refused on every try and never built (`x_misc2/build_5_try*_refused.log`; no `tc5x_misc2_5.patches.json`).

**Binary edits of patched cubins** (128-bit word edits with `tools/cubin.py`-style patching):

| tool / log | field edited | why |
|---|---|---|
| `gen/binpatch_rl.py`, `gen/rl_ldtm_edits.json` | stall count 1–15 of the LDTM after each UR producer; `rl_ldtm_edit2` also clears the SB3 wait (bit 119) in 45 words | R2UR/UIADD3/UMOV→LDTM forwarding. Only LDTM was binary-edited; the other consumers used assembler-pinned stalls (22 distances up to 40), so the checkpoint README's "stall bits were binary-edited" overstates. The script that produced `gen/rl_ldtm.json` is not committed, and which cubin ran is not recorded (`wf/ana_revalidate_verified.md` §6) |
| `x_scaled/mpatch.py`, `x_scaled/variants.py` | bits 75–78 (scale_d imm), 74 (.ASHIFT), 87–90 (accumulate predicate) | modifiers on kinds the assembler refuses |
| `x_masks/msk_edit.py` | operand UR [48:56), bits 84/86/81/82, BUFFER [79:81) | lane/zero-column masks, collector modifiers |
| `x_utccp/shpatch.py`, `shpatch2.py` | UTCSHIFT words into placeholders | `inline_sass` refuses UTCSHIFT (REFUSED_BIND) |
| `x_alloc/binpatch_fsa.py` (`binpatch_fsa_edits.json`) | FIND_AND_SET wait masks | allocator throughput |
| `x_cg2b/ws_edit.py` (`ws_edit_report.json`) | bit 83 (.WS) cleared in 132 words | control for the .2CTA.WS trap |
| `x_blockscale/exp17_cubin_edits.json` | first UTCOMMA → UPT | accumulator-C test |
| `x_b300/qsts_edits.json` | bits 72–73 → 11 in 18 words | repairs the sm_103a assembler's TS block-scaled UTCQMMA (§0.7) |

**Bit-flip encoding method** (field maps are in §1). `tools/bitflip.py` flips one bit of a donor word, writes the variant into the donor cubin and disassembles it with nvdisasm through KernelBox `sass_analyze`. Words nvdisasm rejects are located from its error addresses and marked ILLEGAL. `tools/combo.py` enumerates all 2^k settings of k enum bits; `tools/fields.py` diffs tokens against the base. Donors: `donors/donor1.cu`, `donor2.cu`, `donor3.cu` and `isa1.cu`, built only to be disassembled; every flip base is a `donor1.cubin` word. The sm_103a donor actually built and decoded is `x_b300/donor/d103.cu` (`tc5x_b300_1`, 19 kernels); `donors/donor103.cu` never built.
- Data: 25 single-flip files × 128 bits = 3,200 variants (`encoding/*.json`; readable `encoding/*.txt` for all but `flip_utchmma`). 5 combo files = 272 combos: `combo_mma_kind` 128 over bits {9,10,11,62,63,72,73} (no `.txt`), `combo_utccp` 64, `combo_ldtm` 32, `combo_sttm` 32, `combo_utcbar` 16.
- Limits:
  - nvdisasm acceptance is not silicon legality. Silicon legality comes from the 715/716/700 traps in the run data; for example `UTCHMMA.2CTA.WS` decodes but traps 715 (`wf/gpu2_cg2b_reviewed.md` Part 3), and `UTCHMMA.WS.ASHIFT` assembles but traps (`wf/gpu_scaled_reviewed.md`).
  - `bitflip.py` also labels an unattributable batch failure ILLEGAL, and 4 combos are `<missing>`, all in `combo_mma_kind` (`wf/ana_enc-misc-mma_verified.md` conventions).
  - sm_103a: 27 bits were flipped on 2 base words (`x_b300/donor/flip103.py`, `x_b300/donor/flips/`). All 19 sm_103a MMA donor words decode with the sm_100a field map (`x_b300/donor/fieldcheck.json`).

### 0.3 Timing estimator, per-rung data, `rates.json`

- **MMA ladder** (`gen/gen_mma.py`, `gen/sweep.py: summarise`): per cell, one `!UPT` clear MMA, then rungs of 2/4/8/16 loop iterations × 16 back-to-back MMAs (`ladder_mma` = 32/64/128/256), 3 reps per rung. t0 = CS2R before the first MMA; issue = t1−t0 (after the last MMA issues and the loop exits); done = t2−t0 (after `UTCBAR` + `SYNCS.PHASECHK.TRANS64.TRYWAIT` spin).
- **Estimator.** Per CTA: rep-median per rung → least-squares slope (`lsq`) = cy/MMA, with intercept `icpt` and max |residual|; the same for the issue times (`issue_cy`). Cell value `cy` = median over CTAs; `cy_min`/`cy_max` over CTAs; `icpt` = CTA-median; `resid` = max over CTAs. `single_done` = median over CTAs of the minimum of the 4 "short" single-MMA samples (t0 → MMA → commit → wait); `single_min` = min over CTAs.
- **Stored per cell:** `ladder_mma`, `rung_done_med` and `rung_issue_med` (CTA-median of the rep-median), and `rung_done_cta0_reps`. All per-CTA words are in `gen/raw_*.json`.
- **Spread** (current `gen/` files, my check):
  - In the 7 1-CTA stores (bf16_ss, fmt_ss/ts/ws, sp_ss/ts/wsiso), 465/465 numeric cells have integer `cy`, `cy_min = cy_max`, `resid` 0 and `nctas` 148. `issue_cy = cy` in 464/465; the exception is i_ts s8 M64 N8 at 7.985, a first-rung offset.
  - In the same current raw, all 275,280 (cell, CTA, rung) rep triplets (465 × 148 × 4) are bit-identical. The R2 figure, 191,216 = 323 cells × 148 × 4 over the 4 dense stores, is in `wf/ana_revalidate_verified.md` §3.
  - 2-CTA (`gen/res_cg2.json`, 74 clusters): `cy_min = cy_max` in 118/128, `resid` 0 in 119/128, non-integer in 9/128. The non-integer cells are M256 N96 49.33 ×6 kinds and block-scaled M256 N64 43.34 ×3, explained by a 3-MMA issue period (`wf/gpu2_cg2b_reviewed.md`).
- **Other estimators:**

| instrument | ladder | statistic | file |
|---|---|---|---|
| multi-issuer / collector | 32/64/128/256 MMAs per warp, 3 reps | `rung_ymax_med` = CTA-median of max-over-warps done; `cy_per_mma_SM` = slope / nissue | `gen/res_mm2_{multi,coll}.json` |
| UTCCP | 8/16/32/64 copies | `cy_per_copy`, `single_done`. No icpt/resid stored; from raw, icpt is 48 (47 for 4x256b, 44 for 32x128b_x4) and resid 0 | `gen/res_cp.json`, `gen/raw_cp.json` |
| TMEM LD/ST | 4 and 8 ops; 8 reps, rep 0 dropped | median over 148 CTAs × nw warps × reps 1–7; 2-point slope (ld8−ld4)/4. A 2-rung ladder cannot show curvature; the round-3 re-measurement with 1–32-op rungs (`x_tmcp2/res_tl.json`) shows the (4,8) slope inflates ST (H-11) | `gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json`, `gen/run_tm.py` |
| LDTM-poll latency | — | 148 CTAs × 8 reps, reps 0–1 dropped; min = max (first_visible and commit_wait) in all 72 cells, even including the dropped reps | `gen/res_mm2_lat.json`, `gen/raw_mm2_lat_0.json` |

- **`rates.json`** (= `gen/rates.json`, written by `gen/build_rates.py`; extended at commit e60398d2 to every `x_*/**/*.json` record that carries `ladder_mma` and per-rung medians): 2,219 records in the `wiki/tools/experiment_ladder.py` format `{id, cy, M: [rung x], per_warp: [{elapsed: [...]}], unit, source}`, plus `divisor` on 121 multi-issuer / multi-CTA records (77 ÷ 2, 44 ÷ 4).
  - `classify()`: 2,219/2,219 REDERIVABLE. `survey()`: E0590 = 2,219 REDERIVABLE, 0 NO-LADDER, 0 NO-ARRAY (debt 0, so absent from `wiki/tools/ladder_debt.json`).
  - Re-derivation (closed-form OLS on each record's own (M, elapsed), ÷ `divisor`): reproduces `cy` exactly in 2,205/2,219, including all 979 `gen/` records (max |Δ| 4.5e-13 with `numpy.linalg.lstsq`). **The 14 misses** are the two-CTAs-per-SM cells `x_misc2/res_two.json` cells 9–17 and `x_misc2/res_two_ak.json` cells 5–9. They publish cy = (median over 296 CTAs of the per-CTA slope) ÷ 2 (`slope_hist`), not the slope of the rung medians ÷ 2 that their `note` in `rates.json` states; |Δ| = 0.005–0.700 cy, largest for res_two_ak h_ss_ak M128 N16 (42.247 published, 42.948 from the rungs).
  - 396 of the 434 `x_cg2b` records come from sha256-only files (`res_grid`, `res_grid2`, `res_odd`, `res_ts4`, `res_layout`, `res_legal_{n,kind,sp}.json`). Their rungs are now in the record, but their ids are list indices (`summ/i`), so each record's (kind, form, M, N) is only in the uncommitted source. Joined to those files, the committed cy reproduce H-14 (TS 112/112) and H-15 (SS M128 74/86, M256 71/86).

| source | records | source | records |
|---|---|---|---|
| `res_tm_…_v2.json` (LD + ST per cell, 147 cells) | 294 | `res_sp_ss.json` | 65 |
| `res_fmt_ss.json` | 142 | `res_sp_ts.json` | 59 |
| `res_cg2.json` | 128 | `res_bf16_ss.json` | 48 |
| `res_fmt_ts.json` | 100 | `res_mm2_multi.json` | 47 |
| `res_mm2_coll.json` | 45 | `res_fmt_ws.json` | 33 |
| `res_sp_wsiso.json` | 18 | **`gen/` total** | **979** |
| `x_cg2b/` (12 files) | 434 | `x_misc2/` (9 files) | 312 |
| `x_b300/` (16 files) | 294 | `x_masks/res_exp4.json` | 172 |
| `x_blockscale/tm1_result.json` | 28 | **total** | **2,219** |

- **Not in `rates.json`** (outside the lint, which reads only record-root `*.json`): rates whose files carry no `ladder_mma`:
  - UTCCP (`gen/res_cp.json`, `x_utccp/`, `x_tmcp2/res_cpl.json`, `x_b300/res_cp_*.json`) and UTCSHIFT (`x_utccp/`, `x_tmcp2/res_sh*.json`);
  - the round-3 TMEM ladders (`x_tmcp2/res_tl.json`, `res_mix.json`; rungs of 1–32 ops) and the B300 TMEM sample (`x_b300/res_tm_*.json`);
  - the allocator (`x_alloc/`) and modifier timings (`x_scaled/`).
  - The 294 TMEM records that are in it are 2-rung.

### 0.4 Value gates

**What the timing gate checks** (`gen/gen_mma.py` CHECK block).
- After the ladder, each of the 4 warps reads D column 0 and column `check_col` of its own 32-lane quadrant with `tcgen05.ld.32x32b.x1`.
- want = expect × nmma. nmma counts the clear MMA, every ladder MMA and every MMA of the 4 short-loop reps (`single` each). For integer kinds the product is an int product.
- `half_lanes` masks lanes 16–31 of each quadrant (M=64).
- `bad` = Σ over CTAs of mismatches (2 checks × 128 threads = 256 max per CTA). CTA 0 dumps both words per thread.
- The fills are uniform, so the gate proves count × K and the footprint corner, not operand routing or descriptor semantics. Those come from the unique-valued semantics instruments (`gen/sem*.py`, `x_*/`).
- D is not re-initialised between the cells of an item. A pass can therefore come from stale TMEM written at the same `d_rel` by an earlier cell: in R2, fmt_ws SS M64 N64 passed 3/3 with a wrong check column while the single-cell TS item failed (`wf/ana_revalidate_verified.md` §2).

**Fixes** (R2 = `gen/run2/` before the fix, R3 = current `gen/`):

| fix | code | cells failing in R2 → R3 | bad per failing CTA |
|---|---|---|---|
| half-lane mask at M=64 (lanes 16–31 of each quadrant hold no D row) | `gen/sw_bf16.py` passes `half_lanes=(M == 64)`; `kinds.cell` already did | bf16 SS M64: 32 → 0 | 128 |
| fp6/fp4 expects: the byte fills 0x08/0x0c/0x02 decode under chunk16 packing to 8.5 / 40.28125 / 16 per MMA, not 32 | `gen/kinds.py` e2m3/e3m2/e2m1 | fmt_ss e2m3/e3m2/e2m1 (M64 N16; M128 N16/64/256): 12 → 0; sp_ss e2m1: 3 → 0 | 128 (M64) / 256 (M128) |
| .ws D footprint: N/4 columns at M=32, N/2 at M=64, all 128 lanes (from `sem4_result.json`) | `gen/kinds.py: cell` sets `check_col = N·M/128 − 1` for .ws M<128; no half-lane mask on .ws | fmt_ws (h/q/iws SS M32 ×3 N, M64 N128/256; hws_ts M32/M64 N64/128): 19 → 0; sp_wsiso: 12 → 0 | 128 |
| sparse metadata column 448 (= fill_a; tf32 nibble 8 = invalid half pair → 6 instead of 8 per MMA in rows with (m/8) odd) → column 256 | `gen/sw_sp.py` `META = 256` | sp_ss tf32: 11 → 0; sp_ts tf32: 11 → 0 | 64 (M64) / 128 (M128) |

- Total 100 → 0 failing cells; no timing field changed (§0.5). Cause of the tf32 case: `wf/gpu_sparse_reviewed.md` Q4. Causes of the others: `wf/ana_revalidate_verified.md` §2.
- **Current state:** 465/465 numeric 1-CTA cells pass (bf16 48, fmt_ss 142, fmt_ts 100, fmt_ws 33, sp_ss 65, sp_ts 59, sp_wsiso 18).
- The gate can fail: the 100 R2 failures above, and the B300 K=96 control with expect 64, which gives bad 37,888 = 148 × 256 (`wf/gpu_b300_reviewed.md` §1).
- **2-CTA:** `gen/res_cg2.json` `bad` is not a gate (`wf/ana_cg2_verified.md`, `wf/ana_prior_verified.md` §9).
  - It is Σ R[60] = nmma per cluster: 107,818 = 74 × 1457 in all 128 cells.
  - nmma = 1457 is off by one (1456 issued), and there is no clear MMA, so D accumulates across cells.
  - It is superseded by the `x_cg2b` gate: both ranks, 128 lanes × 256 columns; [0, W) must equal nmma × inc and every other column must keep the sentinel. 128/128 cells pass, `gate_failures` = [] (`x_cg2b/ana_grid.json`).
  - The `x_cg2b` negative controls are host-side only (`x_cg2b/res_ctl.json`).
- **Cells without a per-cell gate:**
  - `gen/res_mm2_{multi,coll}.json`: v0 = 1186209792 = 23056.0f = (1 + 3·30·16)·16 in 92/92, issuer 0 only; the D of warps 1–3 is never read.
  - `gen/res_mm2_lat.json`: only checks "differs from sentinel".
  - All TMEM sweeps: no value check.
  - `gen/res_sp_probe.json`: 1 tf32 cell has bad = 18944 (the column-448 case); superseded by `res_sp_ss/ts.json`.
  - `gen/res_sp_ws.json`: 27/27 cells are 715 because trapping N=256 cells shared items with good ones. The rerun with one cell per item is `res_sp_wsiso.json`: 18 ran, 9 trap at N=256.

### 0.5 Replication

| run | commit (UTC) | what | per-rung raw |
|---|---|---|---|
| R1 | 3dab2855 / a316e096 (2026-10-11 14:44 / 14:52; NVML 11:52–14:51); first sparse sweep committed only as summaries at 6452bd15 | first sweeps; summaries now in `gen/run1/` | lost: `raw_*.json` held only volume-blob references, which expire 300 s after a run |
| R2 | 6452bd15 (2026-10-12 08:47; NVML samples from 07:56) | full replication on other boards: bf16, fmt ss/ts/ws, sparse probe/ss/ts/ws/wsiso, mm2 multi/coll/lat, cg2, cp; summaries in `gen/run2/` | inline in `gen/raw_*.json` (for the 6 R3-rerun stores, only in git at 6452bd15) |
| R3 | 6cff87ce (2026-10-12 10:06; NVML 09:40–10:03) | gate-fix rerun of bf16, fmt_ss, fmt_ws, sp_ss, sp_ts and sp_wsiso on 6 further boards; current `gen/res_*.json` | inline |

Comparison (my diff of `gen/run1/`, `gen/run2/` and `gen/`, keyed by form/mod/kind/M/N/probe):
- **R1 vs R2: every slope identical.**
  - `cy` in 48 + 142 + 100 + 33 (bf16, fmt ss/ts/ws) + 65 + 59 + 18 + 11 (sparse ss/ts/wsiso/probe) + 128 (cg2) cells, `cy_per_mma_SM` in 47 + 45 (multi, coll), and `cy_per_copy` in 16: 712 slopes in all.
  - `first_visible` and `commit_wait` 72/72.
  - `issue_cy`, `cy_min/max`, `resid`, `bad` and `v0` are identical.
  - Error cells are identical: fmt_ss 6, fmt_ws 9, cg2 10, sp_ws 27, sp_wsiso 9.
- **Only difference:** bf16 `single_done`, `single_min` and `icpt` are 1 cy lower in R2 in 48/48 cells: 88+N/2 and 104+N/2 vs 89+N/2 and 105+N/2.
  - R1 ran on build `tc5_mma_h` (res sha 6e09fa52); R2 and R3 ran on `tc5_mma_all` (sha 4058496f; `gen/sw_bf16.py` comment).
  - The f16/tf32 h-kind cells of `res_fmt_ss.json`, and its 3 bf16 cells, were on `tc5_mma_all` in every run and read 88/104 in R1 too.
  - Single-MMA latency is therefore build-dependent at ±1 cy; slopes are not.
- **R2 vs R3:** every field except `bad` is identical in all 365 numeric cells of the 6 rerun stores.
- **2-CTA on a new build:** `x_cg2b` (`tc5x_cg2b_*`, board b6192b85) reproduces every `gen/res_cg2.json` slope (`d_old` = 0 in 128/128 rows, `x_cg2b/ana_grid.json`). Ladder-intercept kind offsets, however, shift between builds: +2 (bf16, 32 cells), +3 (e4m3, block-scaled, TS nvf4; 80 cells) and +11 (s8, 16 cells) (`x_cg2b/icpt_check.txt`).
- **Not replicated:** the TMEM v2 sweep (single run; `gen/run2/` holds a byte-identical copy; only the B300-vs-B200 32x32b sample in §6), and all topic-dir semantics beyond the reps inside each topic.

### 0.6 Agent workflow

All GPU work went through the `HARNESS.md` harness. Every write-up was checked by an independent agent that re-derived each claim from raw files on CPU only. Reviewer statuses are CONFIRMED / WRONG / UNSUPPORTED / NOT-CHECKABLE; topic `verdicts.json` files use CONFIRMED / REFUTED / NOT-EVALUATED (a reviewer UNSUPPORTED counts as NOT-EVALUATED). Where an analyst/findings file and its verified/reviewed counterpart disagree, the latter is authoritative.

| round | driver | topics | outputs in `wf/` | reviewer statuses (C / W / U / NC) |
|---|---|---|---|---|
| A: CPU analysis of `gen/` | analyst + adversarial verifier per topic | revalidate, latency, multi-coll, cg2, tmem, enc-tm, enc-cp-bar, enc-misc-mma, prior; semur idesc/numerics/sdesc | `ana_<t>_{analyst,verified}.md` + `.json`; `semur_<t>_{analyst,verified}.md` + `.json` | 378 / 58 / 20 / 5 |
| B: GPU round 1 | `wf_gpu_semantics.js` | sparse, scaled, masks, blockscale, utccp, alloc, b300 (dirs `x_<topic>/`) | `gpu_<t>_{findings,reviewed}.md` + `.json` | 280 / 19 / 29 / 7 |
| C: GPU round 2 | `wf_round2.js` | cg2b, desc2 done; num2, tmcp2, misc2 paused (commit 67c29280) | `gpu2_<t>_{findings,reviewed}.md` + `.json` | 99 / 6 / 4 / 2 |
| D: GPU round 3 | `wf_round3.js` (75-min cap, one topic per run) | misc2, num2, tmcp2: all finished (18:55–19:29 UTC); in the record at commit 394d3530 | `gpu3_<t>_{findings,reviewed}.md` + `.json` | 128 / 9 / 9 / 5 |
| synthesis | `wf_synth.js` | one writer + one fidelity verifier per README section | this README | — |

Round 3 by topic (statuses counted from `wf/gpu3_<t>.json`; boards counted from the raw files):

| topic | wall time (UTC) | runs / boards | reviewer statuses (C / W / U / NC) | `verdicts.json` (C / R / NE) | review downgrades and corrections | not committed (sha256 + bytes in `<dir>/LARGE_ARTIFACTS.sha256`) |
|---|---|---|---|---|---|---|
| `x_misc2` | 18:57–19:29 (`wf/gpu3_misc2_reviewed.md`) | 14 batch files in `x_misc2/raw/`; 14 B200 boards; 77 traps, all 715, no hangs | 51 / 6 / 3 / 1 | 48: 41 / 2 / 5 | 3 claims → UNSUPPORTED ('.ws N only {64,128,256}', 'dense M=32 bkeep sweep impossible', .ws M64 TS slope); 6 WRONG corrected (raw count 14, not 12; lat2 bounds; lat4 frame +14 cy; commit-gap values; .ws M32 slope not general; stall sums explain only i_ss +6 and qs/o4 −2). Corrections merged into §3 | 7: `raw/raw_lat4_0.json`, plus `dis/tc5_mm2_lat_dis.json`, `dis/tc5x_misc2_1_dis.json` and `dis/tc5x_misc2_7_dis.json` with their patched cubins |
| `x_num2` | build 18:57 (`x_num2/build_1.log`), verdicts 19:22 (`x_num2/verdicts.json`) | 7 experiments e1–e7 (e2 submitted as 24 + 8 items: `x_num2/raw/e2_0.json`, `e2_24.json`); 8 B200 boards; artifact `tc5x_num2_1` | 41 / 1 / 3 / 1 | 81: 72 / 7 / 2 | UNSUPPORTED: e5m2 0xfd/0xff NaN (never in any input); tf32 MN-major 'D = 0' (all-zero D-init; legality stands); 'every gate can fail' (TS == SS cannot show A came from TMEM). WRONG: `x_num2/zero_result.json` −0 category labels (conclusion holds). Negate tested without C only | 28: `e{1..7}_{cases,hw}.pkl`, `raw/e1_0.json`, `raw/e{1..7}_outs.pkl.z`, `prior_v/sem{3..6}_outs.pkl`, cubins `tc5x_num2_1`, `tc5x_scaled_1` |
| `x_tmcp2` | 18:55–19:24 per findings (NOT-CHECKABLE; file mtimes 18:57–19:23) | builds `tc5x_tmcp2_1`–`_6`; 12 raw files; 18 B200 boards | 36 / 2 / 3 / 3 | 39: 36 / 1 / 2 | 3 claims → UNSUPPORTED (old tc5_tm3 18-cy constant attribution, FENCE-release split, UTCCP.4x256b 'pipe rate'); 2 statements corrected ('concave / +5 cy' example: +2 cy, convex; UTCSHIFT.2CTA issue unthrottled through 32 shifts) | 12: `raw_tl.json`, `raw_tl_pad.json`, `raw_sv_{val,align,align2,edit}.json`, cubins `tc5x_tmcp2_1`, `_2`, `_2_edit`, `_3`, `_3_cpi`, `_3_sh` |

- Totals over the 24 `wf/*.json`: 1,058 claim checks (885 CONFIRMED, 92 WRONG, 62 UNSUPPORTED, 19 NOT-CHECKABLE) and 295 listed method flaws or missed items (A 135, B 99, C 25, D 36: misc2 12, num2 9, tmcp2 15).
- Topic `verdicts.json`:
  - `x_blockscale`: 22 (1 REFUTED; the others CONFIRMED, some with qualifiers).
  - `x_cg2b`: 49 (43 C / 5 R / 1 NE).
  - `x_desc2`: 69 (68 C / 1 R).
  - `x_sparse`: 44 (43 C / 1 NE, the NE later superseded by an i8-TS CONFIRMED entry).
  - `x_misc2`: 48 (41 C / 2 R / 5 NE). The review downgrades 2 CONFIRMED entries to UNSUPPORTED (= NOT-EVALUATED): the universal '.ws N only {64,128,256}' and 'dense M=32 bkeep sweep impossible' (`wf/gpu3_misc2_reviewed.md`).
  - `x_num2`: 81 (72 C / 7 R / 2 NE). The review downgrades the e5m2 0xfd/0xff part of one CONFIRMED entry and the 2 tf32 MN-major value entries to UNSUPPORTED (`wf/gpu3_num2_reviewed.md`).
  - `x_tmcp2`: 39 (36 C, 5 of them qualified / 1 R / 2 NE). The review downgrades 3 claims to UNSUPPORTED (`wf/gpu3_tmcp2_reviewed.md`).
- GPU-agent rules (from the round scripts): own directory and artifact names only; save every raw batch; risky cells one per item with short timeouts; traps are findings with exact codes; per-rung data for every rate; "never claim from a value gate you have not shown can fail" (`wf_round2.js`).
- `wf/` holds 72 files = 12 CPU topics × 3 + 7 round-1 topics × 3 + 2 round-2 topics × 3 + 3 round-3 topics × 3. The `wf_*.js` scripts, `wfx.py` (splits workflow results into the `wf/` files) and `sync_record.py` live in the scratch root and are not in the record.

### 0.7 Toolchain and harness pitfalls found

| issue | consequence | status / fix | evidence |
|---|---|---|---|
| KernelBox volume outputs expire 300 s after a run | R1 `raw_*.json` held dangling blob refs; R1 slopes cannot be re-derived | Scratch `mcp/kbrun.py: run_batch` inlines outputs (zlib+b64, `inline_volume_outputs`). The record's `tools/kbrun.py` is an older copy without that function or the transient-failure retry, so re-running from the record copy saves dangling refs again. `gen/raw_sp_probe_0.json` still holds only refs, and the `x_sparse` expGATE raw was not saved | `HARNESS.md`; `wf/ana_revalidate_verified.md` §3; diff of `tools/kbrun.py` vs scratch `mcp/kbrun.py` |
| batch submit > ~40 MB (cubin b64 per item) | HTTP 413 / ConnectionReset; `run_batch` returns a dict without `results` | check for `results`; use smaller submits | `HARNESS.md` |
| cells that trap share an item with good cells | the whole item fails | one risky cell per item | `gen/res_sp_ws.json` (27/27 715) vs `res_sp_wsiso.json`; `wf/gpu_utccp_reviewed.md` (cp1 / first cp_t lost to shared-item traps) |
| KernelBox `disassemble_kernel` is admin-only | — | build on KernelScope, disassemble with `sass_analyze` | `HARNESS.md` |
| quotas: 4 concurrent KernelBox batches per token, 3 KernelScope operations | retries | `kbrun.call` / `run_batch` retry | `HARNESS.md` |
| KernelScope HTTP reply lost (RemoteDisconnected) while the build continues; a lost `propose_version` reply can still create the kernel | stale patch files | poll `patches`, then `gen/ksfinish.py` | `HARNESS.md`; `wf/gpu_sparse_reviewed.md` |
| KernelScope restart lost `tc5_mma_h` | bf16 rerun on `tc5_mma_all`: single_done −1 cy | build id recorded per store | §0.5 |
| KernelScope capacity | `donors/donor103.cu` build failed at checkpoint 1 | a rewritten donor, `x_b300/donor/d103.cu`, built as `tc5x_b300_1` (19 kernels) | checkpoint README; `x_b300/FINDINGS.md` §0; `wf/gpu_b300_reviewed.md` |
| scheduler latency model: R2UR→UTC*MMA modelled at ≥32 cy (sm_100a table, per the checkpoint README) and 13 cy (sm_103a); silicon needs 6 | over-stalled code. The B300 forwarding kernel needed `force`, and so did the B200 `tc5_rl` build. Round 3: the same model keeps 32 cy between the idesc R2UR and UTCIMMA, but 16 before UTCHMMA (`lat_i_ss` vs `lat_h_ss`). That put the t0 CS2R 6 cy earlier in lat_i_ss (S15 vs S9) and produced the old i_ss +6 cy poll offset (§3.11 (c)) | measured table in §5 | `gen/rl_*.json`; `gen/tc5_rl.patches.json` (`force: true`); `x_b300/tc5x_b300_3.inline_sass.json`; `x_misc2/dis/tc5_mm2_lat_dis.json` (sha256 only) |
| scheduler fixed-latency miss: a UTCATOMSWS AND/OR result read 16 cy after issue is stale (still stale at 27 cy, visible by ≤30 cy) | wrong old-bitmap reads | — | `wf/gpu_alloc_reviewed.md` §2 |
| sm_103a assembler emits TS block-scaled UTCQMMA with kind bits [72:74) = 00 (otherwise 2117/2118 MMA donor words bit-exact; cp donor 976/976) | 715 on silicon | patch bits 72–73 to 11 | `x_b300/qsts_edits.json`, `x_b300/res_qsts_fixed.json` |
| assembler schema gaps: UTCQMMA `.A_KEEP` absent; UTCSHIFT refused (REFUSED_BIND); scale_d imm accepted only on UTCHMMA (0x1/0xf; refuses 0x0, 0x10 and I/Q/O), though silicon applies it to f8f6f4; `UTCHMMA.WS.ASHIFT` accepted but traps | — | binary edits (§0.2) | `HARNESS.md`; `wf/gpu_scaled_reviewed.md`; `wf/gpu_utccp_reviewed.md` |
| binder/matcher refusals: compile-time constants rematerialised into a region; marker/back-edge refusals; REFUSED_BIND (block writes URZ, or reads an unwritten UVP0); REFUSED_MATCH `unresolvable_base` (several kernels + a PTX alloc in one artifact); multi-entry region | build failures | runtime binder values; `__syncwarp()` before each block and `#pragma unroll 1`; one function per artifact; `__syncwarp(); pad_s = c;` | `HARNESS.md`; `wf/gpu_alloc_reviewed.md` |
| inline_sass refusals in round 3. Per-warp if/else SASS blocks (`cs_bp`, `cs_bbw`) → REFUSED_MATCH `multi_entry_region`. A predicated STS 15 cy after its ISETP, where the model needs 18 (`two_h_ss` scaffold) → REFUSED_SCHED. `UMOV UR12, URZ` in binder-spill code is flagged `live_out_def_in_region` when the code after the block has predicated R2UR/STG stores; a constant `meta` binder triggers it too | the per-warp-role collector kernels and probe v3 (`lat3_*`, `tc5x_misc2_5`) never built | unpredicated stores fixed lat4 (build_7 → patched, `x_misc2/build_7.log`). Per-warp roles remain unbuildable | `x_misc2/build_2_try3_bp_refused.log`, `x_misc2/build_2_try4_bbw_refused.log`, `x_misc2/build_2_try5_sched_refused.log`, `x_misc2/build_5_try*_refused.log`, `x_misc2/build_7_try1_refused.log`, `x_misc2/build_7_try2_refused.log` |
| lat4 CUDA-C poll loop: the recorded `%clock` CS2R sits 14 cy of static stalls before the LDTM (CS2R S1, R2UR S1, VIADD S5, ISETP S7) | first-visible times were labelled 'LDTM-issue' but are poll timestamps, 14 cy early | both frames reported (§3.11 (c)). Next probe: an inline-SASS CS2R immediately before the LDTM, or subtract the static offset | `wf/gpu3_misc2_reviewed.md`; `x_misc2/dis/tc5x_misc2_7_dis.json` (sha256 only; `lat4_h_ss` rows 667–671) |
| lat4 filter tm − t0 == 2 discards about half (49.7–50.9% per cell) of TS and block-scaled-SS samples (tm − t0 = 3 in 48–50%, outliers at 6 and 17–29) | thinner dither coverage: TS N256 and qs/o2/o4_ss N64 c63 have 22–27-cy intervals | — | `wf/gpu3_misc2_reviewed.md`; `x_misc2/an_lat4b.json` |
| round-3 kernel value gate checks only columns 0 and N−1, with uniform fills | detects dropped or duplicated MMAs, but not writes beyond N or column mis-mapping. N%16 == 8 legality leans on the N/2 throughput | — | `wf/gpu3_misc2_reviewed.md` |
| The findings note '#pragma unroll 1 with a literal stride, else ptxas emits a refused CALL.REL.NOINC' | not adopted: no x_misc2 build log records such a refusal (NOT-CHECKABLE). The instruction itself appears only as compiler guardrail-trap and `div_u16` calls in the `tc5_mm2` disassembly | — | `wf/gpu3_misc2_reviewed.md`; `x_misc2/dis/tc5_mm2_lat_dis.json` (sha256 only) |
| TRYWAIT parity passed in bit 0 (`gen/cbt.cu` second-phase word `one` = 1); SYNCS.PHASECHK reads bit 31 | the false "empty commit is deduplicated" rule | rerun with 0x80000000: every UTCBAR arrives | `gen/run_cbt.py` (parity-word comment); `gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`; checkpoint README "Commit rule" |
| harness bugs fixed: gate half-lane / fp6-fp4 expects / .ws column / sparse metadata column (§0.4); cg2 nmma off by one with no clear MMA; pre-fix TMEM x1 cells placed the second op at column offset = register count, so the 2-column ops (32x32b PACK, 16x64b x1) sat at odd column 1 and faulted 716 MISALIGNED (16x128b x1 at offset 2 and 16x256b x1 at offset 4 ran); `16x32bx2` rows time one SASS half-op, so register-side B/op is 2× overstated | — | fixed in R3, `x_cg2b` and TMEM v2 (147/155 OK, 0 MISALIGNED) | `wf/ana_revalidate_verified.md`; `wf/ana_tmem_verified.md` ("MISALIGNED cause", ceilings); `x_main/NOTES.md` |
| mm2 pre-fix run: 47/47 multi and 45/45 coll cells WorkerTimeout (20 s), not only h_ts | — | the attributed cause ("lane-0-only readback") cannot be audited, because no differing code version is committed: NOT-EVALUATED | `wf/ana_multi-coll_verified.md` |
| `HARNESS.md` still states the dedup rule ("a commit with nothing outstanding is deduplicated … hangs") | misleads agents | REFUTED (H-08); to be removed | `HARNESS.md`; `wf/gpu_alloc_reviewed.md` §5 |
| `gen/gen_sem.py` cannot be exec'd as-is (self-rewriting `.replace`); a file named `dis.py` shadows the stdlib | — | `x_sparse/gen_sem2c.py` uses `rindex`; rename the file | `wf/gpu_sparse_reviewed.md`; `HARNESS.md` |

### 0.8 Record layout

2,714 committed files, 70,753,889 B (`git ls-files` at 394d3530; 2,714 files and 71,399,001 B at e60398d2, after the `rates.json` extension; 2,148 files and 55,438,276 B at 78b6c04f, before round 3). A working-tree `find` also counts 3 untracked `__pycache__` files.

| path | content |
|---|---|
| `README.md` | this record |
| `HARNESS.md` | agent guide: isolation rules, tools, build flow, gotchas, the two instruments, measurement discipline |
| `rates.json` | 2,219 per-rung rate records (979 `gen/` + 1,240 topic-dir; §0.3); identical to `gen/rates.json` |
| `tools/` | `mcpc.py` (MCP client; URLs and tokens from env, never stored), `kbrun.py` (older copy, see §0.7), `cubin.py`, `sassdis.py`, `analyze.py`, `bitflip.py`, `combo.py`, `fields.py` |
| `donors/` | donor kernels for disassembly (`donor1–3.cu/.cubin`, `isa1.cu`, `donor103.cu` (never built)) |
| `encoding/` | 25 bit-flip files + 5 combo files (`.json` raw; `.txt` readable, except `flip_utchmma` and `combo_mma_kind`) |
| `prior/digest.md` | digest of the 22 prior tcgen05/UTC* records (1,130 lines) |
| `gen/` | generators; libraries (`cfglib.py`, `kinds.py`, `semlib.py`, `sweep.py`); runners (`sw_*.py`, `run_*.py`, `sem*.py`); scaffolds (`*.cu`); 14 `*.patches.json`; current results `res_*.json` + `raw_*.json` (R2, or R3 for the 6 gate-fixed stores); logs (`gate_sw_*`, `gate2_*`, `rep_sw_*`, sweep logs); `cbt_result*.json`, `rl_*.json`, `sem2–4_result.json`; `laws.py` → `laws_retro.json`; `build_rates.py` |
| `gen/run1/` | R1 summaries and logs |
| `gen/run2/` | R2 summaries and `rep_sw_*` logs |
| `x_main/` | `NOTES.md` (16x32bx2 lowering, TMEM laws), `tm_laws.py` → `tm_laws_out.txt` |
| `x_sparse/`, `x_scaled/`, `x_masks/`, `x_blockscale/`, `x_utccp/`, `x_alloc/`, `x_b300/` | round-1 GPU topics: copied harness, scripts, `raw*/`, `res_*`/`exp*` results, logs; `FINDINGS.md` in `x_b300`, `x_scaled`, `x_utccp`; `x_masks/results_log.json` indexes its experiments |
| `x_cg2b/`, `x_desc2/` | round-2 GPU topics, same structure |
| `x_misc2/`, `x_num2/`, `x_tmcp2/` | round-3 GPU topics (commit 394d3530), same structure; `x_misc2/results_log.json` indexes its experiments |
| `*/verdicts.json` | `x_blockscale`, `x_cg2b`, `x_desc2`, `x_misc2`, `x_num2`, `x_sparse`, `x_tmcp2` |
| `wf/` | 72 analyst/verifier and findings/reviewer files (§0.6) |
| `*/LARGE_ARTIFACTS.sha256` | sha256 + bytes + scratch path of every file not committed (> 1,000,000 B, `.pkl`, `.npy`, `.pkl.z`, or `.cubin`/`.b64` > 100,000 B; rule in scratch `sync_record.py`) |

| `LARGE_ARTIFACTS.sha256` in | entries | bytes | notable |
|---|---|---|---|
| `gen/` | 8 | 14,732,480 | `sem3–6_outs.pkl` (2.4–4.9 MB), `cp_dumps_last.npy`, `rl_ldtm_*.cubin` (also present in `gen/`) |
| `x_sparse/` | 119 | 807,157,482 | 112 raw `.pkl` dumps |
| `x_blockscale/` | 29 | 70,450,624 | |
| `x_desc2/` | 20 | 66,888,811 | |
| `x_masks/` | 35 | 63,078,342 | |
| `x_cg2b/` | 17 | 33,493,561 | `res_grid.json`, `res_grid2.json`, `res_ts4.json`, `res_layout.json`, `res_legal_{kind,n,sp}.json`, `res_odd.json`, their `raw/*_0.json`, and 2 cubins |
| `x_misc2/` | 7 | 30,348,872 | `raw/raw_lat4_0.json` (21.5 MB); `dis/tc5_mm2_lat_dis.json`, `dis/tc5x_misc2_1_dis.json`, `dis/tc5x_misc2_7_dis.json` and their 3 patched cubins |
| `x_num2/` | 28 | 28,017,297 | `e1–e7_{cases,hw}.pkl`, `raw/e1_0.json`, `raw/e1–e7_outs.pkl.z`, `prior_v/sem3–6_outs.pkl`, 2 cubins |
| `x_tmcp2/` | 12 | 21,191,267 | `raw_tl.json`, `raw_tl_pad.json`, `raw_sv_{val,align,align2,edit}.json`, 6 cubins |
| `x_b300/` | 8 | 18,294,207 | |
| `x_utccp/` | 7 | 8,701,936 | |
| `x_scaled/` | 19 | 5,465,038 | |
| `x_alloc/` | 1 | 109,264 | |
| **total** | **310** | **1,167,929,181** | |

Some deciding evidence exists only as these sha256-pinned scratch files: for example the sem3–6 dumps behind H-16, the 2-CTA grid raw behind H-14/H-15 (`x_cg2b/ana_grid.json` is the committed summary; the per-rung medians and cy of those cells are in `rates.json`, without cell labels, §0.3), the round-3 e1 dump behind the H-16 C-truncation and H-17 B-operand cases (`x_num2/raw/e1_0.json`, `x_num2/e1_hw.pkl`; the scores are in the committed `x_num2/e1_result.json`), and the TMEM ladder raw behind H-11 (`x_tmcp2/raw_tl.json`; summary `x_tmcp2/res_tl.json`). `x_misc2/`, `x_num2/` and `x_tmcp2/` are in the record, except the 7 / 28 / 12 large files listed with sha256 and byte counts in their `LARGE_ARTIFACTS.sha256`. Not in the record: the workflow scripts (§0.6).

### 0.9 Hypothesis ledger

Verdicts are CONFIRMED / REFUTED / NOT-EVALUATED. The round-3 results (`x_misc2`, `x_num2`, `x_tmcp2`) are merged; no item is pending.

| ID | hypothesis | verdict | deciding evidence (every miss named) |
|---|---|---|---|
| H-M1 | Every surviving `gen/` 1-CTA MMA timing cell passes the value gate | CONFIRMED (current files) | 465/465 bad = 0 (`gen/res_{bf16_ss,fmt_ss,fmt_ts,fmt_ws,sp_ss,sp_ts,sp_wsiso}.json`). At checkpoint 6452bd15 the same claim was false in 100 cells, all from harness causes (§0.4, `gen/run2/`). Caveat: a pass can be stale TMEM (§0.4) |
| H-M2 | Every throughput slope reproduces on another run/board | CONFIRMED | 712/712 slopes and 72/72 latency cells identical R1 vs R2; R3 identical in every non-`bad` field of 365 cells (§0.5). The boards differ wherever R1 is known (bf16, fmt ss/ts/ws, cg2). For the sparse, mm2 and cp stores the R1 board is unrecorded (raw never committed) |
| H-M3 | Every rate in `rates.json` re-derives from its stored rungs (rule 4a) | REFUTED for 14 of 2,219 | 2,219/2,219 classify REDERIVABLE; OLS ÷ `divisor` reproduces `cy` exactly in 2,205, including all 979 `gen/` records. Misses: `x_misc2/res_two.json` cells 9–17 and `x_misc2/res_two_ak.json` cells 5–9, which publish a median of per-CTA slopes (|Δ| ≤ 0.700 cy). UTCCP, round-3 TMEM, allocator and modifier rates are outside it (§0.3) |
| H-01 | Checkpoint MMA-family bit map (opcode 0x1ea, form [9:12), operand URs, kind [72:74), modifiers 74–90) | CONFIRMED, with corrections | Form 011/111 is legal only for kind Q with b63 = 0; .ASHIFT exists on TS only; the scale_d imm is rendered for kind H only; bit 91 must be 1; "reuse 122–125" is not observable (`wf/ana_enc-misc-mma_verified.md` §4–5; `encoding/flip_utchmma.json`, `encoding/combo_mma_kind.json`) |
| H-02 | R2UR→UTC*MMA forwarding needs ≥32 cy (scheduler table) | REFUTED | UTC*MMA needs 6 cy after R2UR (UIADD3 2, UMOV 1). LDTM, STTM and UTCCP each need 12 (R2UR) / 8 (UIADD3) / 2 (UMOV) (`gen/rl_{hmma,imma,qmma,sttm,utccp,ldtm}.json`; `wf/ana_revalidate_verified.md` §6). B300: 66/66 identical (`x_b300/compare_b300_b200.json`) |
| H-03 | 1-CTA SS = max(23, 16+N/4, N/2) (M64), max(39, 32+N/4, N/2) (M128); TS = 8 (N8), 9 (N16), else N/2; block-scaled TS max(12, N/2) | CONFIRMED | SS 190/190 (`gen/res_bf16_ss.json`, `gen/res_fmt_ss.json`), TS 100/100 (`gen/res_fmt_ts.json`); 0 misses |
| H-04 | Checkpoint WS law: 12+N/4 (M32), 16+N/4 (M64), 48/74/138 at N64/128/256 (M128) | REFUTED | 30/33 (`gen/res_fmt_ws.json`). Misses, all hws_ts bf16: M64 N64 28 vs 32, M64 N128 44 vs 48, M128 N64 42 vs 48. The in-sample replacement max(12+N/4, (M+N)/4 [SS only], N/2+10 [M128 only]) fits 33/33 (`wf/ana_revalidate_verified.md` §4; `gen/laws_retro.json` dense 323/0). Round 3, out of sample: hws_ts N256 runs 76 / 76 / 138 at M32 / M64 / M128 (bad 0), as the replacement predicts; the checkpoint M64 term gives 80 (`x_misc2/res_item2.json`, grp `hws_ts_256`) |
| H-05 | MMA rate is limited per issuing warp ("issue-limited") | REFUTED | Per-SM cy is identical across issuer counts in 16/16 (form, M, N) groups with ≥2 counts; the 2 other groups (h_ss M64/M128 N256) ran one count only. Warp slope = nissue × SM slope in 47/47 (`gen/res_mm2_multi.json`) |
| H-06 | E0038: an M=64 N=8 MMA hangs | REFUTED | 23 cy, bad 0 for bf16, f16, tf32, e4m3, s8, u8 (`gen/res_bf16_ss.json`, `gen/res_fmt_ss.json`) |
| H-07 | SS with `.A_REUSE.A_KEEP` costs exactly the TS law | CONFIRMED | 9/9. `A_REUSE` without a prior `A_KEEP` = plain in 9/9 (`gen/res_mm2_coll.json`). The WS `B_KEEP` candidate max(7+M/4, M·N/256) misses M32 N128 (18 vs 16) (`gen/laws_retro.json` collector 44/1) |
| H-08 | A UTCBAR with nothing outstanding is deduplicated and its wait hangs | REFUTED | Every UTCBAR arrives: an empty commit in 57 cy (mode 0), two empty commits at 49/95 (mode 6) (`gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`); dedup and first_commit ok (`x_alloc/res_al2_cm_B2.json`). The hangs are modes 2 and 13, where two arrivals on a count-1 barrier alias the parity, and mode 15 (UTCBAR.MULTICAST outside a cluster; 715 in the bit-0 run) |
| H-09 | Single bf16 SS MMA, t0→observed completion = 89+N/2 (M64), 105+N/2 (M128) | REFUTED (build-dependent) | 88/104 + N/2 in 48/48 cells on `tc5_mma_all` (`gen/res_bf16_ss.json`, R2 and R3); 89/105 only on the lost `tc5_mma_h` build (`gen/run1/res_bf16_ss.json`) |
| H-10 | LDTM-poll first-visible ≈ 107 + 0.53·col | REFUTED | Stale: it fits the pre-replication file (3dab2855). Current nvf4 M128 N256: col 0 = 158, col 255 = 262 (`gen/res_mm2_lat.json`), quantised by the 52-cy poll loop; the feasible column slope of that probe is 0.426–0.557 (`wf/ana_latency_verified.md` §1, §4), and the round-3 timestamped probe pins it to [0.495, 0.505] (nvf4) and [0.496, 0.509] (bf16) at M128 N256 (`x_misc2/an_lat4b.json`, §3.11 c2) |
| H-11 | TMEM LD ceilings 1024 / 512 / 256 B/cy/SM (32x32b / 16x64b, 16x128b / 16x256b) | CONFIRMED (LD and ST, 32x32b; per SP) | Max LD per shape: 1024.0 / 514.0 (16x64b, 2-point slope) / 512.0 / 256.0 (`gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json`). Law retrodiction: 376 hits / 24 misses, all named in `x_main/tm_laws_out.txt`. ST exceeds the ceiling in 4 two-rung cells (32x32b and 16x32bx2 at nw8: x2 1365.3, x4 1092.3). 16x32bx2 B/op is 2× overstated, so its real values are 682.7/546.1, still above its 512 ceiling. Round 3 (`x_tmcp2`) finds the cause in the 2-point (4,8) slope: the first STTMs of a burst are absorbed. With SM-window rungs over 1–32 ops and the 16→32 marginal, 32x32b.x2 and .x4 at nw8 give 2.000 and 4.000 cy/op = 1024 B/cy (the (4,8) per-warp slope of the same x2 cell is 1.375 cy/op ≈ 1489 B/cy), and x32 nw16 gives 8.12 cols/cy (+1.5%; 7.97 by least squares) (`x_tmcp2/res_tl.json`); "ST above 1024" is REFUTED. The ceiling is per sub-partition (SP = warp % 4), 256 B/cy per SP: 32x32b.x32 LD costs 16 / 32 / 48 / 64 cy/op per warp for 1–4 warps in one SP, and 16 for 4 warps in 4 SPs (`x_tmcp2/res_tl.json`; §5.2). An SP limit cannot be told from a per-lane-quadrant limit, since warp w addresses quadrant w%4 (`wf/gpu3_tmcp2_reviewed.md` (1)). The 16x32bx2 cells (682.7/546.1) were not re-measured. Raw `x_tmcp2/raw_tl.json` is sha256-only |
| H-12 | wiki103 (a B300 record flagged UNRELIABLE in `prior/digest.md`): ≈53 B/cy/warp TMEM rate | REFUTED | B200 32x32b plateau 256 B/cy/warp at nw=4 (`wf/ana_tmem_verified.md`); B300 32x32b x32 at 1024 B/cy/SM (`x_b300/compare_b300_b200.json`, `wf/gpu_b300_reviewed.md` §4) |
| H-13 | UTCCP moves 64 B/cy/SM of smem source data for every shape except 4x256b, independent of LBO/SBO/swizzle | CONFIRMED | `gen/res_cp.json` (16 cells); `x_utccp/res_cp_t2.json` (12 legal geometries, bit-identical); 4x256b 6.625 cy/copy (loop-inclusive), single 77 cy (`wf/ana_revalidate_verified.md` §5, `wf/gpu_utccp_reviewed.md` Q4) |
| H-14 | 2-CTA TS: M256 max(12, N/2), M128 max(13, 10+N/8, N/4) | CONFIRMED | 64/64 bf16/nvf4 + 48/48 e4m3/s8/mxf8/mxf4 cells, gated on both ranks (`wf/gpu2_cg2b_reviewed.md` Part 1; `x_cg2b/ana_grid.json`; `res_grid2.json`, `res_ts4.json` uncommitted) |
| H-15 | 2-CTA SS: M256 max(39, 35+N/8, N/2), M128 max(17+N/8, N/4) | REFUTED | M256 71/86. Misses: N80 (45.337 bf16/e4m3/s8; 46.000 block-scaled), N96 49.332 (all 6 kinds), block-scaled N64 43.337. M128 74/86. Misses: N112 (30 vs 31) and N128 (32 vs 33), all 6 kinds. The 86-cell counts are from `wf/gpu2_cg2b_reviewed.md` Part 1 over uncommitted `res_grid`/`res_grid2`/`res_legal_n`/`res_legal_kind` (48 + 8 + 16 + 14 cells per M); re-scoring the cy committed in `rates.json` (ids `x_cg2b/res_*.json:summ/i`, joined to those files for the cell labels) reproduces 74/86 and 71/86. The committed `x_cg2b/ana_grid.json` (gen grid, 128 cells) shows 113 hits and 15 misses (M128 N128 ×6, M256 N96 ×6, M256 N64 block-scaled ×3); see also `x_cg2b/verdicts.json` |
| H-16 | Float accumulation: each product truncated toward zero to 2^(X−25), X = max(product exponent sums, exponent of C); exact sum; one RZ to fp32 | CONFIRMED (completed in round 3) | 229,376/229,376 cells over 28 dumps in 2 independent implementations. It is the only 100% variant of the search over 26 single-MMA dumps (`wf/semur_numerics_verified.md` §1–2; `gen/sem3_result.json`, `gen/sem4_result.json`; sem3–6 pickles uncommitted). C's own low bits are truncated toward zero onto the grid: CONFIRMED. `c_small_bf16` scores 8192 vs C exact 1019, F24 3872 and F26 4001; tf32 and f16 score 8192 vs C exact 1032 / 995 (`x_num2/e1_result.json`); e4m3, e2m1 and the f16 accumulator score 8192 vs C exact 3097 / 4705 / 5110 (`x_num2/e4_result.json`). x_num2 completes the law: (1) X runs over nonzero products only; (2) subnormal operands anchor at 1−bias, a subnormal C at −126; (3) X := max(X, −133), fitted on `x_num2/sub_subnormal_out_bf16_result.json` and confirmed a priori by e3 `sub_floor_bf16` / `sub_floor_tf32` (no clamp 7606 / 7588 of 8192; `x_num2/e3_result.json`), mechanism open; (4) the final RZ applies to f32 output; c_format 0 instead rounds once RNE to f16. Retrodiction: 737,280/737,280 cells over 90 dumps from 8 boards (`x_num2/retro_result.json`; re-implemented independently by the reviewer, `wf/gpu3_num2_reviewed.md`). The clamp is inactive on the 28 earlier dumps (min X = −1), so their 229,376 fit is unchanged (`x_num2/prior_xrange.json`). Scope: M128 N64, 1-CTA, K-major, no swizzle; 2-CTA, sparse, .WS and block-scaled are untested (`wf/gpu3_num2_reviewed.md` Open) |
| H-17 | tf32 A-operand inputs are truncated toward zero to 10 mantissa bits | CONFIRMED (A and B) | The only 100% variant over 11 tf32 dumps. sem3 'A has sub-tf32 bits': RNE-10 766/8192, floor 766. sem4 'A=v+2^-10': keep-11 720, keep-9 1261 (`wf/semur_numerics_verified.md` §6). B operand: also truncated toward zero to 10 bits, CONFIRMED (`x_num2/e1_result.json`): `tf32_B_low_bits` scores 8192 vs RNE-10 1, keep-23 0 and keep-11 1; `tf32_AB_low_bits` scores 8192 vs 0 (RNE-10 and keep-23). Truncation precedes NaN/Inf detection: fp32 0x7f800001 acts as ±inf in 567/567 discriminating cells, of 1,289 cells with that operand (`x_num2/tf32nan_result.json`) |
| H-18 | fp6/fp4 under kind::f8f6f4 use the chunk16 container (16 elements in the first 12/8 B of each 16-B chunk) | CONFIRMED | `gen/sem3_result.json`; the chunk16 expects 8.5/40.28125/16 pass in 12/12 gate cells (`gen/gate_sw_fmt_py_ss.log`); 25/25 mxf8f6f4 format pairs exact (`x_blockscale/exp5.log`) |
| H-19 | scale_input_d imm s gives D = A·B + D_old·2^-s | CONFIRMED (f16, bf16, tf32, f8f6f4) | 272/272 cell groups (`x_scaled/p1a_h_an.log`; random data only for bf16 M128, uniform for the rest); model-free 8192/8192 × 3 (`x_scaled/p2_dinit_result.json`). Not applied on i8 or block-scaled; .WS traps 715; cy/MMA and latency unchanged (`wf/gpu_scaled_reviewed.md`) |
| H-20 | .ASHIFT makes the MMA read A shifted | REFUTED | A is read unshifted. After the read, the A tile in TMEM is rewritten: lane i ← i+1 within each 32-lane block, with lanes 31/63/95/127 kept (`x_scaled/p2_ash_result.json`) |
| H-21 | Disable-output-lane UR (cta_group::1): 4 URs, bit i of UR[base+j] = TMEM lane 32j+i, disabled lanes keep old D, no cy cost | CONFIRMED | `x_masks/exp1_result.json`. Base 4-aligned (UR1/2/6 trap); cta_group::2 reads 8 URs. cy/MMA unchanged, single-MMA completion +0 to +1 cy; the value gate was off for the masked timing cells (`wf/gpu_masks_reviewed.md` R1) |
| H-22 | Sparse metadata: one nibble per K-group, idx0 = min(bits[1:0], 2), idx1 = max(bits[3:2], 1); invalid codes neither trap nor zero | CONFIRMED | 16 codes × 8 kinds (`x_sparse/expA_*.json`); 36/36 prediction cells, 389,120 values exact (`x_sparse/expVAL.json`) |
| H-23 | Block-scaled kinds accumulate exactly, then round once (RZ) | REFUTED | On random data: mx4x8 14,991, mxf4 15,012, mxf8 13,309 of 16,384 (nvf4 16,384, which does not discriminate) (`x_blockscale/exp9.log`). LAW-O (F=35) / LAW-Q (F=25) score 16,384/16,384 on 2 seeds (`x_blockscale/an9_final.json`), but they were fitted on exp9/exp13; exp14 (4,096 cells) is the only a priori hit (`wf/gpu_blockscale_reviewed.md` A1) |
| H-24 | idesc bit 31 selects K=96 for mxf4/nvf4 | CONFIRMED on B300; REFUTED on B200 (bit ignored) | B300 SS M128 N64: 72 cy, D = 96 per MMA, bad 0 (`x_b300/res_k96_B300.json`); B200: D and cy unchanged (`x_blockscale/an4_ksize.json`) |
| H-25 | On the validation sample, B300 cycle counts equal B200's (and FP4 K=64 latency is not lower on B300) | CONFIRMED for MMA, UTCCP, R2UR, 2-CTA and LDTM-poll; REFUTED for TMEM (5/24 fields, ≤2 cy) | MMA 99/99 fields, FP4 K=64 180/180, UTCCP 12/12, R2UR 66/66 (`x_b300/compare_b300_b200.json`); 2-CTA 15/15 (`x_b300/cg2_vs_b200.json`); LDTM-poll 12/12, quantised by the poll loop (`wf/gpu_b300_reviewed.md` §4). FP4 K=64 single is 134 cy (N64) / 230 cy (N256) on both. TMEM 19/24; misses (B300 vs B200), all nw16, one run each: x1 ld_lat 29 vs 31, x1 ld_cy 5.75 vs 5.5, x1 st_lat 36 vs 34, x32 st_lat 89.5 vs 88.5, x32 st_cy 64.5 vs 66.5 |
| H-26 | Prior: smem-descriptor bits [46:49) = 0b001 and [53:61) = 0xB0 are required | REFUTED (B200 SASS path; not as a PTX contract) | 72 single-field cells unchanged, no trap (`wf/gpu2_desc2_reviewed.md` (6); `x_desc2/exp4_result.json`; `x_desc2/verdicts.json`, which counts 68 single-cell items) |
| H-27 | UTCCP → TS-form MMA accumulator (back-to-back SASS) is ordered | REFUTED | Lane-ordered race in 32/36 cells: ord2 15/18, ord3 5/6, ord5 9/9, ord6 3/3 (`x_utccp/sum_ord2.txt`, `sum_ord3.txt`, `res_ord5.json`, `res_ord6.json`). Operand RAW (TS-A, SFA) is ordered 45/45. FENCE.VIEW.ASYNC.T does not help; commit + wait restores order (`wf/gpu_utccp_reviewed.md` Q5) |
| H-28 | K=96 (B300) cost law cy = max(F, smem_bytes/128, N/2) | CONFIRMED | 117/117 cells. 29 sit on floors; 4 K=96 floors were fitted on 12 cells. The parameter-free test is 28/28 K=96 cells (`x_b300/k96_analysis.json`, §6.3) |
| H-29 | TMEM LD/ST streaming is limited per sub-partition (warp % 4), not per SM | CONFIRMED | Per-SP law 178 hits / 6 named misses; 8 k=8 LD cells excluded (`x_tmcp2/laws_tl.json`, §5.2a) |
| H-30 | LDTM issue → dependent-issue latency = max(11, 10 + U/2) | CONFIRMED | 13/13 cells, 8 unpadded and 5 padded (`x_tmcp2/lat_decomp.json`, §5.2a) |
| H-31 | 2-CTA single-MMA commit→arrival laws (SS/TS × M128/M256 with kind offsets) | CONFIRMED in-sample | 208/208 (group, N) points (`x_cg2b/latency_fit.json`). The N16 values and the offsets were fitted on the same data (§3.11) |
| H-32 | 1-CTA TS single-MMA completion step laws per kind (round 3), replacing "N rounded down to a multiple of 16" | CONFIRMED / old rule REFUTED | Old rule misses 28/28 cells (`x_misc2/res_item2.json`, §3.11) |
| H-33 | One dense float accumulation law (anchor X from nonzero products and C, X ≥ −133, per-term and C truncation onto 2^(X−25), exact sum, RZ to F32 / RNE to F16) | CONFIRMED | 737,280/737,280 cells over 90 dumps. Commit rate (cells where the law differs from the best non-grid baseline) 185,678/185,678 (`x_num2/retro_result.json`; `wf/critic/commit_rate.{py,json,log}`, §4.2) |

## 1. SASS encoding of every tcgen05 instruction (bit maps)

**Conventions.** One 128-bit word; bit 0 = LSB of the 32-hex-digit string (most significant digit first); ranges `[lo:hi)`. The sub-opcode `[9:12)` is given as a value v = b9 + 2·b10 + 4·b11, because the earlier drafts mixed LSB-first strings (MMA table) with MSB-first strings (LDTM, UTCCP). ILLEGAL = nvdisasm refused the word; `tools/bitflip.py:57–59` also files a single word whose failure it could not attribute as ILLEGAL. `<missing>` (`bitflip.py:48`) = the batch returned rows with no attributable error, but none at that index; legality is unknown.

**Method.** Each of 25 base words was flipped one bit at a time (128 flips each), and 5 multi-bit combination sets were run over the enum fields. Every word was disassembled with nvdisasm through KernelBox `sass_analyze` (`tools/bitflip.py`, `tools/combo.py`). Raw data is in `encoding/*.json` and the readable form in `encoding/*.txt`; they agree line for line (`flip_utchmma` and `combo_mma_kind` have no `.txt`, only `.json`). All 25 bases are ptxas words of `donors/donor1.cubin`. Their PTX is assigned by program order in `donors/donor1.cu`; the MMA word counts match the PTX counts (18 in donor1, 13 in donor2b, 8 in donor2a). The verified analyses are `wf/ana_enc-tm_verified.md`, `wf/ana_enc-cp-bar_verified.md` and `wf/ana_enc-misc-mma_verified.md`. For this section the following were re-derived on the CPU from raw JSON and cubins: the control-field counts over the 25 files, every combo legality count, the 9-file MMA flip table, the non-MMA flip fields and ignored ranges, the LDTM/STTM encoder round-trip, and the donor-word decodes behind §1.9. Silicon results from the third GPU round are marked [round 3]. They come from `x_tmcp2/` and `x_misc2/` (reviews: `wf/gpu3_tmcp2_reviewed.md`, `wf/gpu3_misc2_reviewed.md`), and their numbers were spot-checked against those raw files for this section.

### 1.1 Opcodes and shared fields

| instruction | [0:9) | v = [9:12) | low 12 bits | guard [12:16) | bit 91 | flip bases (`encoding/`) |
|---|---|---|---|---|---|---|
| UTCHMMA / UTCIMMA / UTCQMMA / UTCOMMA | 0x1ea | form: 2 SS, 4 TS, 6 SS+SF, 7 TS+SF | 0x5ea / 0x9ea / 0xdea / 0xfea | UP | 1 | `flip_utchmma.json`, `utchmma_ts`, `utchmma_ws`, `utchmma_ws_b`, `utcimma`, `utcqmma`, `utcqmma_bs`, `utcomma`, `utcomma4x` |
| LDTM | 0x1ee | 4 (sm_103a `LDTM.STAT`: 2) | 0x9ee | UP | 1 | `ldtm`, `ldtm_x4`, `ldtm_pack`, `ldtm_16dp32` |
| STTM | 0x1ed | 4 | 0x9ed | UP | 1 | `sttm`, `sttm_x8`, `sttm_expand`, `sttm_16dp32` |
| UTCCP | 0x1e7 | 4 | 0x9e7 | UP | 1 | `utccp`, `utccp128` |
| UTCSHIFT | 0x1e6 | 4 | 0x9e6 | UP | 1 | `utcshift` |
| UTCBAR | 0x1e9 | 1 (sm_103a `.FLUSH`: 4, from the variant name `UTCBAR_09E9` only, `prior/digest.md:949`) | 0x3e9 | UP | 1 | `utcbar` |
| UTCATOMSWS | 0x1e3 | 2 FIND_AND_SET, 4 AND/OR (CAS: 1, inferred from the variant name `UTCATOMSWS_13E3`, `prior/digest.md:929`) | 0x5e3 / 0x9e3 | UP | 1 | `atomsws_fas`, `atomsws_and` |
| UVIRTCOUNT | 0x04c | 4 | 0x84c | UP | **0** | `uvirtcount` |
| FENCE.VIEW.ASYNC | 0x1c6 | 1 | 0x3c6 | **regular P** | **0** | `fence_t` |

- **Guard.** [12:15) is the predicate index (7 = PT/UPT) and bit 15 negates. Flips 12/13/14/15 give `@UP6/@UP5/@UP3/@!UPT` in all UTC*, LDTM, STTM and UVIRTCOUNT files, and `@P6/@P5/@P3/@!PT` in `fence_t`.
- **Bit 91.** The base value is 1 in 23/23 UTC*/LDTM/STTM files, and clearing it is ILLEGAL. The base value is 0 in `fence_t` and `uvirtcount`, and setting it is ILLEGAL there (re-derived).
- **[9:12) flips** are ILLEGAL in every file. The exception is the legal MMA form changes (§1.2): `utcqmma_bs` flips 9/10/11 give v 7/4/2, and `utcqmma` flip 11 gives v 6.
- **UR fields** are 8 bits wide and not range-checked: nvdisasm prints UR127…UR254 and odd values for paired operands without complaint. 0xff = URZ.
- **TMEM-address immediate** (LDTM, STTM, UTCCP, UTCSHIFT): a signed 32-bit value split across [40:64) (bits 0–23) and [72:80) (bits 24–31). Bit 79 prints as `+-0x80000000`. Each flipped value equals base XOR 2^k, checked flip by flip. ptxas folds constant PTX address offsets into it, e.g. `[taddr+320]` → `tmem[UR9+0x140]` (`prior/digest.md` l.479/486) and donor1 `[t+8]` → `+0x8`.
- **Silicon semantics of the immediate [round 3]** (`x_tmcp2/res_sv_edit.json`, `x_tmcp2/res_cpi.json`; edits re-disassembled in `x_tmcp2/t2edit_report.json`, `x_tmcp2/c2edit_cpi.json`). The immediate is added to the UR address with 32-bit wraparound.
  - LDTM/STTM 32x32b.x1 at base column 16: +1 goes to column 17 and −1 to column 15 (LD and ST); +0x100 goes to column 272 (LD; the ST target lies outside the dump) (`x_tmcp2/chk_sv_edit.json`, 0 mismatches in 128 cells per cell).
  - UTCCP.128dp128bit at base column 8: +4 lands at columns 12–15, −4 at columns 4–7.
  - Lane field: a lane offset of 1 traps 716 on LDTM, STTM and UTCCP (LDTM/STTM also −1). Lane ±32 and 0x80000000 are ignored on LDTM/STTM, as are ±32, +64 and 0x80000000 on UTCCP; data stays in the warp's own quadrant (UTCCP: bit-identical to imm 0).
  - UTCSHIFT's immediate was not edited.
- **Single flips of [0:9) that land on another opcode:**
  - UTC*MMA: none; 9/9 files are ILLEGAL except `utchmma_ts` bit 6 → `QSPC.G`.
  - LDTM: b2 → 0x1ea `UTCHMMA` in `ldtm` and `ldtm_x4`, but ILLEGAL in `ldtm_pack` (W2) and `ldtm_16dp32` (W1). The probable cause is that MMA write-SB values are illegal [inference; bits 80/87 also differ]. b3 → `UTCSHIFT`; b5 → 0x1ce `ULEPC`.
  - STTM: b3 → 0x1e5 `<missing>`; b2 (→0x1e9) and b5 (→0x1cd) are ILLEGAL.
  - UTCCP: b0 → `UTCSHIFT.???0`; b1 → 0x1e5 `<missing>`; b2 → `UTCATOMSWS.AND`; b5 → `UCGABAR_ARV`; b6 → `SYNCS.ARRIVE.TRANS64`.
  - UTCSHIFT: b0 → `UTCCP.T.S.U4x16P64 … gdesc[UR0]`; b1 → 0x1e4 `<missing>`; b3 → `LDTM.16dp128bit.PACK16BIT`; b6 → `REDG.ADD.EF.F16x2.RN.MMIO.GPU`.
  - UTCBAR: b5 → `USETSHMSZ`; every other bit in 0–11 is ILLEGAL.
  - UTCATOMSWS.AND: b2 → `UTCCP.T.S`; b6 → `ATOMG.ADD.EF.F16x2.RN`. UTCATOMSWS.FIND_AND_SET: none (bits 0–11 all ILLEGAL).
  - UVIRTCOUNT: b2 → `VIMNMX.U32`, b3 → `STSM.16.M88`, b6 → `ISETP.F.U32.AND`.
  - FENCE: b1 → `REDUX.S32`.
  - The identities of 0x1e4 and 0x1e5 are NOT-EVALUATED.

### 1.2 UTC*MMA (UTCHMMA / UTCIMMA / UTCQMMA / UTCOMMA)

Operand print order: `A, B, tmem[D], tmem[URn], idesc[URn+1][, tmem[URsf] | URmask], [!]UPacc[, imm]`.

| flip base | word | nvdisasm (ctl) | donor row, PTX |
|---|---|---|---|
| `flip_utchmma.json` | 0011e2000800000e00ff040a080075ea | `UTCHMMA gdesc[UR8], gdesc[UR10], tmem[UR14], tmem[UR4], idesc[UR5], UP0` {S1 W- R0 B0} | donor1[96], kind::f16 SS |
| `utchmma_ts` | 0045e2000800000e00ff040c100079ea | `UTCHMMA tmem[UR16], gdesc[UR12], …` {S1 W- R2 B2} | [100], f16 A=[tmem] |
| `utchmma_ws` | 0009e2000808000e00ff040a080075ea | `UTCHMMA.WS …` | [116], .ws f16 |
| `utchmma_ws_b` | 0007e200080e800e00ff040a080075ea | `UTCHMMA.WS gdesc[UR8], gdesc[UR10].B_REUSE.B_KEEP.BUFFER1, …` | [118], .ws collector::b1::use |
| `utcimma` | 0001e2000800010e00ff040a080075ea | `UTCIMMA …` | [99], i8 |
| `utcqmma` | 0009e2000800030e00ff040a080075ea | `UTCQMMA …` | [98], f8f6f4 |
| `utcqmma_bs` | 0007e2000800030e0010040a08007dea | `UTCQMMA …, tmem[UR16], UP0` | [101], mxf8f6f4.block_scale |
| `utcomma` | 0009e2000800000ec014040a080075ea | `UTCOMMA …, tmem[UR20], UP0` | [103], mxf4.block_scale |
| `utcomma4x` | 0001e2000800000e8016040a080075ea | `UTCOMMA.4X …, tmem[UR22], UP0` | [106], mxf4nvf4.block_scale.block16 |

**Field map.** "9/9" means all nine MMA flip files.

| bits | field | values and rendering scope | evidence |
|---|---|---|---|
| [0:9) | opcode 0x1ea | flips ILLEGAL (see §1.1) | 9/9 |
| [9:12) | form v | 2 SS (A = smem desc), 4 TS (A = TMEM), 6 SS+SF operand, 7 TS+SF operand. v 0/1/3/5 are ILLEGAL for every kind. v 6/7 are legal only with kind Q and b63 = 0 | `combo_mma_kind.json`; `utcqmma_bs` flips 9/10/11 |
| [12:16) | guard | §1.1 | 9/9 |
| [16:24) | ignored | — | 9/9 |
| [24:32) | A: smem-desc UR (`gdesc`, 64-bit) or TMEM-address UR (TS) | flip 24 → `gdesc[UR9]`; ts flip 24 → `tmem[UR17]`. Whether this is a pair index for TS+SF is NOT-EVALUATED: the harness binds a UDV pair (`gen/gen_mma.py:42,51`) | 9/9 |
| [32:40) | B smem-desc UR | flip 32 → `gdesc[UR11]` | 9/9 |
| [40:48) | index n, printed `tmem[URn], idesc[URn+1]`. URn = sparse-metadata TMEM address, URn+1 = idesc | flip 40 → `tmem[UR5], idesc[UR6]` (odd n accepted). Dense vs `.sp` donor pairs differ only at bit 41 (UR4 → UR6) plus bits the forms set differently: donor1[96]/[115], [116]/donor2b[92], donor2a[122]/[135] {41}; donor1[101]/donor2b[85] {41,49}; donor2b[84]/[87] {41,75,77} | 9/9 |
| [48:56) | SF / mask UR, 0xff = none. Scaled forms (v 6/7, all O) print `tmem[URn]`: URn = SFA TMEM address, URn+1 = SFB. Unscaled forms print a trailing `URn`: the disable-output-lane mask base (non-.ws) or the zero-column-mask pair (.ws) | flip 48 → `tmem[UR17/21/23]` (scaled) or `UR254` (unscaled) | 9/9; SFA/SFB halves: §1.2 silicon table |
| [56:62) | ignored | — | 9/9 |
| 62 | O scale vector: 1 → bare `UTCOMMA` (2X: mxf4, mxf4nvf4.block32); 0 → `UTCOMMA.4X` on sm_100a, `UTCOMMA.BLOCK16` on sm_103a (block16 / scale_vec::4X). Ignored when b63 = 0 | utcomma flip 62 → `.4X`; utcomma4x flip 62 → `UTCOMMA`; no change in the 7 non-O files, so mxf8f6f4 has no scale-vector bit | 9/9 |
| 63 | O family (UTCOMMA). Requires kind 0 and v 2/4 | I/Q flip 63 ILLEGAL. H flip 63 → `UTCOMMA.4X …, tmem[URZ]`. O flip 63 → UTCHMMA with [48:56) printed as a plain `UR20/UR22` | 9/9 |
| [64:72) | D TMEM-address UR | flip 64 → `tmem[UR15]` | 9/9 |
| [72:74) | kind = b72 + 2·b73: 0 H (f16, bf16, tf32), 1 I (i8), 3 Q (f8f6f4, mxf8f6f4); 2 is ILLEGAL | flip 72 H↔I; flip 73 I↔Q, ILLEGAL on H; 0/32 legal combos with kind 2 | 9/9, `combo_mma_kind.json` |
| 74 | `.ASHIFT` | rendered only on TS UTCHMMA (flip), TS UTCIMMA and dense TS UTCQMMA (assembled, `x_scaled/probe_bits.json`). No change on the 8 SS bases. Not rendered on TS UTCQMMA+SF or TS UTCOMMA (`x_scaled/p1_dis.json`, `p3_o2ts_dis.json`) | `utchmma_ts` flip 74 |
| [75:79) | `scale_input_d` immediate s (0 = none), printed as a trailing `0xs` | flips 75–78 → `0x1/0x2/0x4/0x8` in the 4 H files (including .WS); no rendered change in the I/Q/O files | 9/9 |
| [79:81) | B collector buffer 0–3 (`.BUFFERn`) | rendered on H/I/Q unscaled, SS and TS. Not rendered on scaled Q/O, with b63 = 1, or with .2CTA (one datapoint: `utchmma_ws_b` flip 85 drops `.B_REUSE.B_KEEP.BUFFER1`) | 9/9 |
| 81 / 82 | `.B_KEEP` / `.B_REUSE` | same scope as [79:81) | 9/9 |
| 83 | `.WS` | H/I/Q unscaled, SS and TS; no change on scaled Q/O | 9/9 |
| 84 | `.A_KEEP` (on the A operand) | all forms. [round 3] The TS form both assembles and executes: the assembler emits `UTCHMMA tmem[A].A_KEEP`, `tmem[A].A_REUSE` and `tmem[A].A_REUSE.A_KEEP` (`x_misc2/dis/tc5x_misc2_4_dis.json`), and they run at plain TS cy in 8/8 shapes (M128 N8–128, M64 N8/16/64; `x_misc2/res_b4.json`) | 9/9 |
| 85 | `.2CTA` | all forms; nvdisasm accepts `UTCHMMA.2CTA.WS` | 9/9 |
| 86 | `.A_REUSE` | all forms | 9/9 |
| [87:90) | accumulate (enable_input_d) UP index, 7 = UPT | 87/88/89 → UP1/UP2/UP4 | 9/9 |
| 90 | accumulate negate | → `!UP0` | 9/9 |
| 91 | must be 1 | ILLEGAL when cleared | 9/9 |
| [92:105) | ignored | — | 9/9 |
| [105:128) | control word, §1.8. Write SB must be 7; read SB is legal | — | 9/9 |

**Form × O × kind legality** (`combo_mma_kind.json`, bits [9,10,11,62,63,72,73]; 128 words: 20 legal, 104 ILLEGAL, 4 `<missing>`; re-derived):

| kind (b72,b73) | b63,b62 | v 2 SS | v 4 TS | v 6 SS+SF | v 7 TS+SF | v 0/1/3/5 |
|---|---|---|---|---|---|---|
| H (0,0) | 0,x | UTCHMMA | UTCHMMA | ILL | ILL | ILL |
| H (0,0) | 1,0 | `UTCOMMA.4X …, tmem[URZ]` | `UTCOMMA.4X` TS | ILL | ILL | ILL |
| H (0,0) | 1,1 | `UTCOMMA …, tmem[URZ]` | `UTCOMMA` TS | ILL | ILL | ILL |
| I (1,0) | 0,x | UTCIMMA | UTCIMMA | ILL | ILL | ILL |
| I (1,0) | 1,x | ILL | ILL | `<missing>` | `<missing>` | ILL |
| (0,1) | any | ILL | ILL | ILL | ILL | ILL |
| Q (1,1) | 0,x | UTCQMMA | UTCQMMA | `UTCQMMA …, tmem[URZ]` | `UTCQMMA` TS `…, tmem[URZ]` | ILL |
| Q (1,1) | 1,x | ILL | ILL | ILL | ILL | ILL |

The 4 `<missing>` words are `0011e2000800010e80ff040a08007dea`, `…80ff040a08007fea`, `…c0ff040a08007dea` and `…c0ff040a08007fea`. Their legality is NOT-EVALUATED. The `<missing>` mechanism does not point to ILLEGAL.

**Not in the instruction word** (every ptxas pair compared over bits < 105):
- **Kind sub-type is in the idesc.** f16 and tf32 give the same word (donor1[96] vs [97]). mxf4 and mxf4nvf4.block32 differ only in the [48:56) UR index ([103] vs [107], bits {50, 51}). block16 additionally clears b62 ([103]^[106] = {49, 62}).
- **sf_id is in the idesc** (`a_sf_id` [29:31), `b_sf_id` [4:6), `gen/cfglib.py`). No instruction bit was observed for it, and no PTX operand varies it.
- **Sparsity has no `.SP` bit.** It is idesc bit 2; the metadata address goes in URn of [40:48).
- **K = 96 (sm_103a only)** is idesc bit 31 on the ordinary UTCOMMA / UTCOMMA.BLOCK16 word (§1.10).

**What the MMA modifier fields do on B200 silicon** (encoding-level verdicts; the full semantics are in the semantics sections):

| field | verdict | evidence |
|---|---|---|
| [75:79) imm s, kind H | CONFIRMED: D = A·B + D_old·2^−s for s = 1..15 (272/272 cell groups). Model-free check: bit-identical to a plain MMA on D_old·2^−s (8192/8192 cells × 3). With the accumulate predicate off (`!UPT`) it has no effect. Throughput and latency unchanged (h_ss M128 N256: 128 cy/MMA, completion 232) | `x_scaled/p1a_h_an.log`, `x_scaled/p2_dinit_result.json`, `x_scaled/p1c_scale_result.json` |
| imm s on dense Q (f8f6f4), kind I, block-scaled Q/O | Applied on dense f8f6f4, SS and TS (30 cells), even though nvdisasm does not print it and the assembler refuses it. I (s8/u8) and block-scaled: D_old is not scaled and there is no trap. Sparse (idesc bit 2) follows the dense rules (s = 1, uniform fills only) | `x_scaled/p1g_result2.json`, `x_scaled/p1a_r.log`, `x_scaled/p5.log` |
| imm s with `.WS` | 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION) on all 9 SS shapes (M 32/64/128 × N 64/128/256) and TS M128 N64. The s = 0 control runs | `x_scaled/p1d_ws.log`, `x_scaled/p2_ws.log` |
| imm assembler (KernelScope) | accepts 0x1 and 0xf only on UTCHMMA (SS, TS, .WS); refuses 0x0 and 0x10, and the immediate on UTCIMMA/UTCQMMA/UTCOMMA (REFUSED_BIND) | `x_scaled/probe_bits.json` |
| bit 74 `.ASHIFT` | TS only. The MMA reads A **unshifted** ("reads A shifted" is REFUTED), then rewrites the A tile in TMEM: lane i ← lane i+1 for i%32 = 0..30, while lanes 31/63/95/127 keep their value. Applied for bf16, tf32, e4m3, s8, mxf4, nvf4 (mxf4/nvf4 by binary edit only; their lane map is fixed only modulo 14). No observed effect on mxf8 (UTCQMMA+SF; the effect on scale factors is untested). 715 on SS (M 64/128), .WS SS, TS M=64, with A_KEEP, and 2-CTA SS M256 N64; .WS TS also traps (assembled `UTCHMMA.WS.ASHIFT` only, weaker control). Cost: unchanged from N ≥ 32; 8→12 (N=8), 9→12 (N=16) and 12→14 (N=24) cy/MMA; single completion +4 cy at N ≥ 32 (102→106 at N=64), +8 at N=24, +0 at N ≤ 16, +2 for nvf4 | `x_scaled/p2_ash_result.json`, `x_scaled/p1e.log`, `x_scaled/p1c_ash_n_result.json`, `x_scaled/p1c_ash_b_result.json`, `x_scaled/p1c_ash_result.json`; `wf/gpu_scaled_reviewed.md` |
| bit 83 + bit 85 (`.2CTA.WS`) | 715 at M 32/64/128 and SS/TS (18 items), and at M=256 (`res_wsctl.json`). The bit-83-cleared control runs at M 128/256. The control does not separate .WS from the M-illegality at M 32/64 | `x_cg2b/res_legal_ws.json`, `x_cg2b/res_wsctl.json` (re-derived) |
| [79:81) on non-.ws | `.BUFFER1` alone → 715. A non-.ws B_KEEP followed by B_REUSE → 715, but the modifier responsible is not isolated. On .ws, BUFFERn selects distinct storage for the pairs tested (b1/b2, b0/b3, b0/b1); "4 independent buffers" is NOT-EVALUATED | `wf/gpu_masks_reviewed.md` R4 |
| [48:56) disable-output-lane, cg1 | 4 URs read from a 4-aligned base: UR0 and UR4 work; UR1, UR2 and UR6 → 715. Bit i of UR[base+j] = TMEM lane 32j+i; disabled lanes keep their old D. cy/MMA unchanged; single completion +0..+1 (SS M128 N64: 136 → 137) | `wf/gpu_masks_reviewed.md` R1, `x_masks/` |
| [48:56) disable-output-lane, cg2 | 8 URs: words 0–3 → rank 0, words 4–7 → rank 1. A UR4 base → 715, so 8-alignment rests on one case | same |
| [48:56) .ws zero-column mask | 2 URs from an even base: UR1 and UR3 → 715; UR0, UR2 and UR6 work. The content is the PTX descriptor (bit 39 gates it; bits 56–61 shift the column) | `wf/gpu_masks_reviewed.md` R2 |
| [48:56) SF pair | URn = SFA TMEM address, URn+1 = SFB: the harness binds `UDV3.x = sfa`, `.y = sfb` (`gen/gen_mma.py:52`), and the bit-exact SF layout reads SFA at the `sfa` column (lane m) and SFB at the `sfb` column. An SF address at an odd column → 716 (CUDA_ERROR_MISALIGNED_ADDRESS) | `wf/gpu_blockscale_reviewed.md` (base layout, verdict 2) |
| [40:48) metadata URn | An odd metadata TMEM column traps: col 257 → 716 for bf16 and e4m3 (the only odd column tested, so "must be even" rests on one column; other odd columns NOT-EVALUATED); col 258 works. The lane field (32<<16) is ignored at M=128 | `wf/gpu_sparse_reviewed.md` |

**Corrections to the checkpoint README MMA table.** Each of these was a miss of the stated map:
- (a) "SS+scale (Q/O) `011`, TS+scale `111`": v 6/7 are **Q-only**. UTCOMMA always uses v 2/4 and always carries the SF operand (REFUTED for O).
- (b) The kind row's strings mix notations. The values are H 0, I 1, Q 3, and 2 is ILLEGAL.
- (c) Bit 74 `.ASHIFT` is TS-only.
- (d) The scale_d immediate is rendered only for H, but silicon applies it to H and dense Q.
- (e) "62 OMMA 2X": nvdisasm never prints `.2X`. Bit 62 = 1 is the bare `UTCOMMA` mnemonic and 0 is `.4X`/`.BLOCK16`.
- (f) [40:48) is one index: URn = metadata TMEM address, URn+1 = idesc.
- (g) "reuse 122–125" has no observable effect in any file (§1.8).
- (h) Missing from the table: bit 91 must be 1; accumulate negate is bit 90; [16:24), [56:62), [92:105) and [122:128) are ignored.

The row "write barrier 110–112 illegal on MMA" is CONFIRMED (9/9).

### 1.3 LDTM / STTM (tcgen05.ld / tcgen05.st)

| file | word | disasm | reg | UR | imm | v | [83:86) | b80 | ctl |
|---|---|---|---|---|---|---|---|---|---|
| ldtm | 001fe200080400000000000e001279ee | `LDTM R18, tmem[UR14]` | 18 | 14 | 0 | 2 | 0 | 0 | S1 W- R- B0 |
| ldtm_x4 | 000fe200081400000000040e000c79ee | `LDTM.x4 R12, tmem[UR14+0x4]` | 12 | 14 | 4 | 2 | 2 | 0 | S1 W- R- B- |
| ldtm_pack | 000ea200080d00000000300e000479ee | `LDTM.x2.PACK16BIT R4, tmem[UR14+0x30]` | 4 | 14 | 0x30 | 2 | 1 | 1 | S1 W2 R- B- |
| ldtm_16dp32 | 000e62000882000000002a0e000679ee | `LDTM.16dp32bit_t16_t31 R6, tmem[UR14+0x2a]` | 6 | 14 | 0x2a | 5 | 0 | 0 | S1 W1 R- B- |
| sttm | 020fe2000804000e00000004000079ed | `STTM tmem[UR14], R4` | 4 | 14 | 0 | 2 | 0 | 0 | S1 W- R- B5 |
| sttm_x8 | 000fe200081c000e00000804000079ed | `STTM.x8 tmem[UR14+0x8], R4` | 4 | 14 | 8 | 2 | 3 | 0 | S1 W- R- B- |
| sttm_expand | 000fe200080d000e00003004000079ed | `STTM.x2.EXPAND16BIT tmem[UR14+0x30], R4` | 4 | 14 | 0x30 | 2 | 1 | 1 | S1 W- R- B- |
| sttm_16dp32 | 000fe2000888000e00002804000079ed | `STTM.16dp32bit_t0_t15.x2 tmem[UR14+0x28], R4` | 4 | 14 | 0x28 | 4 | 1 | 0 | S1 W- R- B- |

The bases are donor1 rows 138, 139, 146, 145 (LDTM) and 129, 130, 136, 134 (STTM), built from `donors/donor1.cu:57–74`.

| bits | LDTM | STTM | evidence |
|---|---|---|---|
| [0:12) | 0x1ee, v 4 | 0x1ed, v 4 | §1.1 |
| [12:16) | guard UP | guard UP | 8/8 |
| [16:24) | **Rd** (8 bits) | ignored | ldtm b16–23 → R19, R16, R22, R26, R2, R50, R82, R146 |
| [24:32) | ignored (sm_103a `LDTM.STAT`: a second register, `prior/digest.md:953`) | ignored | 8/8 |
| [32:40) | **TMEM-address UR** | **Rs** | ldtm → UR15…UR142; sttm → R5…R132 |
| [40:64) + [72:80) | TMEM immediate (signed 32-bit, §1.1) | same | ldtm_x4 b79 → `+-0x7ffffffc`; silicon [round 3]: §1.1 |
| [64:72) | ignored | **TMEM-address UR** | sttm → UR15…UR142 |
| 80 | `.PACK16BIT` | `.EXPAND16BIT` | b80 adds it on the plain bases and removes it on the pack/expand bases |
| 81, 82, 87 | shape enum v = 4·b87 + 2·b82 + b81 | same | table below |
| [83:86) | `.xN`, N = 2^value | same | table below |
| 86, [88:91), [92:105) | ignored | ignored | 8/8 |
| 91 | must be 1 | must be 1 | 8/8 |

**Hardware check of the ignored fields [round 3].** The tested template is a 32x32b.x1 LDTM and STTM at column 16. With all-ones written into [24:32), 86, [88:91), [92:105), LD [64:72) and the ST Rd field [16:24), it executes with the unedited value map: 0 mismatches in 128 checked cells per cell, LD and ST (`x_tmcp2/res_sv_edit.json`, `x_tmcp2/chk_sv_edit.json`). The edits flipped 8/1/3/13/8 bits as intended (`x_tmcp2/t2edit_report.json`). Only one pattern per field and one template were tested.

The README's "{80,81,82,87,83}" is the combo bit set, not the enum: bit 80 is PACK/EXPAND and bit 83 is .xN bit 0.

| v | suffix | PTX shape (ptxas) |
|---|---|---|
| 0 | `.16dp128bit` | 16x128b (donor1 rows 132, 141) |
| 1 | `.16dp256bit` | 16x256b (rows 133, 143) |
| 2 | (none) | 32x32b |
| 3 | `.16dp64bit` | 16x64b (rows 131, 140) |
| 4 | `.16dp32bit_t0_t15` | 16x32bx2, first half, at addr |
| 5 | `.16dp32bit_t16_t31` | 16x32bx2, second half, at addr + immHalfSplitoff |
| 6 / 7 | `.INVALID6` / `.INVALID7` | — |

nvdisasm accepts all 8 values of v in both opcodes, with and without bit 80: 64/64 combo lines decode (`encoding/combo_ldtm.json`, `combo_sttm.json`; re-derived).

**Executed [round 3]:** v = 6 and 7 (`.INVALID6`/`.INVALID7`; edited from the v = 2 base by bit 87 alone, and by bits 81 and 87) trap 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION) on LDTM and STTM (`x_tmcp2/res_sv_edit.json`, `x_tmcp2/t2edit_report.json`). v = 5 (`_t16_t31`) executes with the value map in §5.5/§5.6a (`x_tmcp2/res_sv_val.json`).

**.xN** (value → N): 0 → x1, …, 7 → x128.
- In single flips, nvdisasm showed every value except STTM .x64 and LDTM .x128.
- LDTM .x128 (value 7) is ptxas output for `32x32b.x128` (donor2b[99], donor2a[143]).
- `gen/tm_c.cu` assembles and runs `LDTM.x128`, `STTM.x64`, `STTM.x128`, `LDTM.x64.PACK16BIT` and `STTM.x64.EXPAND16BIT`.
- Executed on B200 (`gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json`, nw 4/8; re-derived): x1–x32 on all 5 shapes; x64 on 32x32b, 16dp64, 16dp128, t0_t15 and 32x32b PACK; x128 on 32x32b, 16dp64 and t0_t15.
- Never decoded and never run: 16dp128bit.x128, 16dp256bit.x64 and 16dp256bit.x128. They need 256, 256 and 512 registers, and the `gen/gen_tm.py` filter n·regs ≤ 128 excludes them.
- SASS .xN equals the PTX `.num` (donor1 rows 129–146).

**16x32bx2 lowering.** One PTX op becomes two half-ops on the same register base:
- `.16dp32bit_t0_t15` at the address, and `.16dp32bit_t16_t31` at address + immHalfSplitoff. The two words differ in bit 81 (and in the immediate).
- PTX `st.16x32bx2.x2 [t+40], 4` → `STTM…t0_t15.x2 +0x28` (row 134) plus `STTM…t16_t31.x2 +0x2c` (row 135).
- PTX `ld.16x32bx2.x1 [t+40], 2` → rows 144 (+0x28) and 145 (+0x2a).
- `x_main/ld16.sass.txt` shows t16_t31 at +0x7, +0x10 and +0x5 for immHalfSplitoff 7, 16 and 5.
- The split is by thread, CONFIRMED [round 3] (`x_tmcp2/res_sv_val.json`, `x_tmcp2/chk_sv_val.json`; x1, x2 and PACK, LD and ST, 0 mismatches).
  - `_t0_t15` moves threads 0–15 to/from lanes 0–15 of the warp's quadrant; threads 16–31 are untouched.
  - `_t16_t31` at the same address moves threads 16–31 to/from the same lanes 0–15 (lane j−16); threads 0–15 are untouched.
  - The two halves therefore differ only by the column immediate (immHalfSplitoff).
- One harness "16x32bx2" row times one half-op: 64N TMEM bytes.

**Encoder.** It round-trips 100 distinct words (8 bases, 64 combos and 38 compiler words from donor1, donor2 and `gen/rl_ldtm_*.cubin`; the sets overlap: the bases are among the 38 and combo 00100 equals the ldtm/sttm bases), the 7 words of `x_main/ld16.cubin`, and all 576 legal field-bit flips (re-derived):
```
w = (0x9ee if LD else 0x9ed) | (up&7)<<12 | neg<<15
w |= (Rd<<16 | UR<<32) if LD else (Rs<<32 | UR<<64)
w |= (imm & 0xffffff)<<40 | ((imm>>24)&0xff)<<72
w |= pk<<80 | (v&1)<<81 | (v>>1&1)<<82 | log2N<<83 | (v>>2)<<87 | 1<<91
w |= stall<<105 | (0 if yield else 1)<<109 | wsb<<110 | rsb<<113 | waitmask<<116   # LD: rsb=7; ST: wsb=7
```

**Faults.**
- The pre-fix `MISALIGNED_ADDRESS` (16x64b.x1 and 32x32b.x1.PACK at nw 4/8/16) was a harness bug: it put a ≥2-column op at an odd column. With v2 there are 0 MISALIGNED.
- [round 3] 16dp64bit, 16dp128bit, 16dp256bit and every PACK16BIT/EXPAND16BIT form tested at an odd column (32x32b .x1/.x2 PACK and the half-warp PACK forms) trap 716 at odd columns and run at even ones: 16/80 offset cells in `x_tmcp2/chk_sv_align.json` and 6 more in `x_tmcp2/chk_sv_align2.json`. 16dp128bit/16dp256bit need only even alignment (exact values at column 2). Plain 32x32b .x1/.x2 and 16dp32bit .x1 (both halves) run at any column, offsets 1/2/3/4/8 tested (`x_tmcp2/res_sv_align.json`, `x_tmcp2/res_sv_align2.json`).
- [round 3] INVALID6/INVALID7 trap 715, and `_t16_t31` executes (`x_tmcp2/res_sv_edit.json`, `x_tmcp2/res_sv_val.json`). `gen/gen_tm.py` still maps 16x32bx2 to t0_t15 only, so `_t16_t31` has no timing.

### 1.4 UTCCP (tcgen05.cp): `UTCCP.T.S[.2CTA][.shape][.decomp] tmem[URa+imm], gdesc[URb]`

Bases:
- `utccp`: `0023e200080000000000001a0e0079e7`, `UTCCP.T.S tmem[UR14], gdesc[UR26]` {S1 W- R1 B1}.
- `utccp128`: `0003e200081800000000001a0e0079e7`, `.128dp128bit`.
- Both are donor1[119]/[120].

| bits | field | evidence |
|---|---|---|
| [24:32) | TMEM-destination UR | → UR15…UR142 |
| [32:40) | smem-descriptor UR (64-bit pair, `gdesc[]`); odd values are not rejected | → UR27…UR154 |
| [40:64) + [72:80) | TMEM immediate (§1.1) | certified witness `UTCCP.T.S.128dp128bit tmem[UR17+0x1c0], gdesc[UR30]` (`prior/digest.md:925`); silicon [round 3]: §1.1, `x_tmcp2/res_cpi.json` |
| [16:24), [64:72), 82, [89:91), [92:105) | ignored. Bit 82 changes 0/32 combo pairs | flips; `combo_utccp.json` |
| [80:82) | decompression d (bit 80 = LSB): 0 none, 1 `.U4x16P64`, 2 `.U6x16P32`, 3 `.INVALID3` | combos |
| {83, 84, 88} | shape s = b83 + 2·b84 + 4·b88 | table below |
| 85 | `.2CTA` | flip 85; executed [round 3], `x_tmcp2/res_cp2.json` |
| 86 / 87 | destination / source space: 0 = `.T` / `.S`, 1 = `.???1` | flips |
| 91 | must be 1 | flip |

All 64 combos over bits {80, 81, 82, 83, 84, 88} decode, none ILLEGAL (re-derived).

| s | nvdisasm | PTX | ptxas word | cy/copy | single (cy) | source rows → lanes |
|---|---|---|---|---|---|---|
| 0 | (none) | .128x256b | donor1[119]; donor2a[136] (.2CTA) | 64 | 112 | r = lane |
| 1 | `.INVALID1` | — | — | — | — | — |
| 2 | `.4dp256bit` | .4x256b | donor1[121] | 6.625 (loop-bound, below) | 77 | r = lane/32 (lanes 0, 32, 64, 96) |
| 3 | `.128dp128bit` | .128x128b | donor1[120] | 32 | 77 | r = lane |
| 4 | `.2x64dp128bit_lw02_lw13` | .64x128b.warpx2::02_13 | donor1[123] | 16 | 77 | r = lane % 64 |
| 5 | `.2x64dp128bit_lw01_lw23` | .64x128b.warpx2::01_23 | donor1[124] | 16 | 77 | r = 32·(lane//64) + lane % 32 |
| 6 | `.4x32dp128bit` | .32x128b.warpx4 | donor1[122]; donor2a[137] (.2CTA) | 8 | 77 | r = lane % 32 |
| 7 | `.INVALID7` | — | — | — | — | — |

- **4x256b rate [round 3].** The table's 6.625 is loop-bound: at 8/16/32 copies per loop iteration it gives 6.625 / 5.3125 / 4.65625 cy/copy = 4 + 21/U exactly (148 CTAs, min = max). The ladder is issue-bound (done − issue = 46 at every rung), so 4.000 cy is the loop-free single-warp issue interval, an upper bound on the copy unit's time per copy, not a measured copy-unit rate (`x_tmcp2/res_cpl.json`).
- **Sources.** Timing and layout are from `gen/res_cp.json` / `gen/raw_cp.json` (148 CTAs, min = max slope, residual 0).
- **Layout law.** Source byte offset = (r//8)·SBO + (r%8)·16 + (c//4)·LBO + (c%4)·4. It matches 32768/32768 cells in each of 12 rows; LBO matters only for 256-bit shapes.
- **Decompression laws** (`gen/raw_cp.json`, 1024/1024 cells; `x_utccp/res_cp1.json`, `res_dec2.json`, 0 mismatches):
  - d1: output byte e = nibble e of the chunk's low 64 bits, << 2.
  - d2: output byte e = 6-bit field e of the low 96 bits, at bits [0:6).
  - The padding is ignored.
  - Rates: 128x256b u4 and u6 run at 64 cy/copy, single 112 (`gen/res_cp.json`). On the other 5 shapes they equal the plain rates (`x_utccp/res_dec2.json`).
- **Address traps.** A TMEM column of 1 or 2 → 716 on all shapes. A footprint past column 511 → 700 (2 cells) (`wf/gpu_utccp_reviewed.md`).
- **Never executed:** INVALIDn, `???` tokens.
- **`.2CTA` executed [round 3]** (`x_tmcp2/res_cp2.json`).
  - In a 2-CTA cluster each CTA's TMEM receives the full footprint from its own smem (per-rank source tag), at the same TMEM address and smem offset, whichever rank issues.
  - cy/copy equals 1-CTA: 64 / 32 / 8 for 128x256b / 128x128b / 32x128b_x4, and 6.375 (loop-bound) for 4x256b.
- **TMEM immediate executed [round 3]** (`x_tmcp2/res_cpi.json`; §1.1).

### 1.5 UTCSHIFT (tcgen05.shift): `UTCSHIFT[.2CTA].DOWN tmem[URa+imm]`

Base: `utcshift` `000fe20008010000000000000e0079e6` (donor1[125]).

| bits | field |
|---|---|
| [24:32) | TMEM-address UR |
| [40:64) + [72:80) | TMEM immediate |
| 80 | direction: 1 = `.DOWN`, 0 = `.???0` |
| 85 | `.2CTA` (ptxas for cta_group::2: donor2a[138]; witness `000fd80008210000…`, `prior/digest.md:926`); executed [round 3], `x_tmcp2/res_sh2c.json` |
| [16:24), [32:40), [64:72), [81:85), [86:91), [92:105) | ignored (no gdesc, no shape) |

**Executed on B200**, though KernelScope `inline_sass` refuses UTCSHIFT (REFUSED_BIND, "sass_rw does not know 'UTCSHIFT.DOWN'", `x_utccp/build1d.log`).
- **How it was built:** a UTCCP placeholder, binary-patched (bit 0 → 0, bit 80 → 1, [32:40) → 0) and re-disassembled (`x_utccp/shpatch.json`).
- **Semantics:** lane l ← l+1 inside each 32-lane sub-partition; lanes 31/63/95/127 keep their value; 8 columns from taddr.col.
- **Rate:** 12.000 cy/shift for a dependent chain. [round 3] The rate is the same for 2/4/8 independent 8-column targets (`x_tmcp2/res_sh.json`), so it is not a per-target dependency; whether it is a pipe interval or unit-wide serialization of all shifts is not distinguished.
- **Traps:** col 1 or 2, or lane 1 or 16 → 716; col 508 → 700.
- Sources: `x_utccp/res_sh1.json`, `res_sh2.json`; `wf/gpu_utccp_reviewed.md`.
- **`.2CTA` executed [round 3]** (binary-patched from a `UTCCP.T.S.2CTA.4dp256bit` placeholder; `x_tmcp2/c2edit_sh2c.json`, `x_tmcp2/res_sh2c.json`).
  - It shifts both CTAs' TMEM, each on its own data, with the same lane/column semantics; 0 mismatches from either issuing rank.
  - Dependent chain 12.000 cy/shift; single shift 97 cy.

### 1.6 UTCBAR (tcgen05.commit): `UTCBAR[.2CTA][.A0TX][.WAKEUP][.MULTICAST] [URbar], URx[, URmask]`

Base: `utcbar` `0003e200080000ff000000ff120073e9`, `UTCBAR [UR18], URZ` (donor1[126]).

| bits | field |
|---|---|
| [24:32) | mbarrier-address UR |
| [32:40) | second UR operand. ptxas always emits URZ (0xff); its meaning is NOT-EVALUATED |
| [64:72) | multicast CTA-mask UR, printed only when ≠ URZ. ptxas puts the mask here (donor2b[96] UR15; donor2a[139] UR23); non-multicast commits use 0xff |
| 75 | `.MULTICAST` (ptxas sets it for `.multicast::cluster`: donor2b[96], donor2a[139]) |
| 76 | `.WAKEUP` (not printed when bit 85 = 1) |
| 77 | `.A0TX` |
| 85 | `.2CTA` (donor2a[139], [140]) |
| [16:24), [40:64), [72:75), [78:85), [86:91), [92:105) | ignored |
| [110:113) | must be 7 (write SB flips ILLEGAL) |

- **Combos.** All 16 combinations of {75, 76, 77, 85} are legal (`combo_utcbar.json`, re-derived). Print order is `2CTA.A0TX.WAKEUP.MULTICAST`.
- **Disassembly does not tie the bits together.** MULTICAST with mask = URZ decodes, and a mask without MULTICAST decodes.
- **Silicon:**
  - Plain `[bar], URZ`: every timing kernel.
  - `UTCBAR.MULTICAST [UV1], URZ, UV3` with mask = 1, 1-CTA launch, no cluster: 715 in the bit-0-parity run (`gen/cbt_result_12_13_14_15.json` result 3) and a 2 s hang in the bit-31-parity run (`gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`).
  - `UTCBAR.2CTA.MULTICAST … UV7` with mask = 3: runs in `gen/res_cg2.json` (128/138 rows timed; the 10 ERROR rows follow the MMA shape).
  - cta_group::1 MULTICAST inside a 2-CTA cluster: local arrival 122 cy after commit for mask 1 and mask 3. Mask 2 never completes the local barrier but reaches the peer (`x_alloc/res_mc_v2.json`).
  - WAKEUP and A0TX: never executed.
- **FLUSH.** sm_103a `@UP0 UTCBAR.FLUSH` (v = 4 by its variant name) is two bits from this base. Whether it exists on sm_100a is NOT-EVALUATED.

### 1.7 UTCATOMSWS, UVIRTCOUNT, FENCE.VIEW.ASYNC

**UTCATOMSWS** (`atomsws_fas`: `000e24000800080000000006000475e3` `FIND_AND_SET.ALIGN UP0, UR4, UR6` {S2 W0 R- B-}; `atomsws_and`: `0001e200080000000000000400ff79e3` `AND URZ, UR4`)

| bits | field |
|---|---|
| [9:12) | v 2 = FIND_AND_SET, 4 = AND/OR |
| [16:24) | UR operand 1 (destination; 0xff = URZ) |
| [32:40) | UR operand 2 (FAS: column count in 32-column units, N>>5; AND/OR: bitmap operand, dealloc passes ~mask) |
| 75 | `.ALIGN` (FAS only) |
| [81:84) | FAS result UP index |
| 85 | `.2CTA` |
| 87 | AND = 0 / OR = 1 (AND/OR class only; no donor emits OR) |
| [24:32), [40:75), [76:81), 84, 86, [88:91), [92:105) | ignored |

On silicon (`wf/gpu_alloc_reviewed.md`, `x_alloc/res_al2_ops_B.json`):
- FAS result latency is 39 cy for 32–512 columns, success or failure. A failed FAS returns UP = 0 without blocking.
- Bit 75 = 0 (non-ALIGN FIND_AND_SET) runs and packs unaligned (n = 3 and 5 accepted).
- `.ALIGN` with n = 0 → 715.
- AND/OR return the **old** bitmap.
- CAS was never encoded or run.

**UVIRTCOUNT.DEALLOC.SMPOOL 0x80** (`uvirtcount`, `000fe20000000000000000800000784c`, donor1[35]):
- [12:16) guard UP; [32:64) imm32 (0x80); [16:32) and [64:91) ignored, with no .2CTA bit.
- donor2a[79] (cta_group::2) has the same bits < 105.
- Bit 91 must be 0.
- No single flip changes `.DEALLOC` or `.SMPOOL`; whether other ops exist is NOT-EVALUATED.
- On silicon it issues in its S1 slot (`x_alloc/res_al2_ops_B.json`).

**FENCE.VIEW.ASYNC.{T,S}** (`fence_t`, `000e24000000020000000000000073c6`, donor1[137]):
- The guard is a **regular P predicate**.
- [72:74) scope: b73 = 1 → `.T`; b72 = b73 = 0 → `.S`; b72 = b73 = 1 → ILLEGAL; b72 = 1, b73 = 0 not tested.
- [16:72), [74:91) and [92:105) are ignored. Bit 91 must be 0.
- Control: any read SB → ILLEGAL; write SB legal (base W0).
- `.S` appears in ptxas prologues (donor1[46], donor2b[45], donor2a[88]) next to the mbarrier-init `SYNCS.EXCH.64` (`prior/digest.md:830`). Its PTX source is NOT-EVALUATED.

### 1.8 Control word [105:128), all opcodes

Re-derived over the 25 flip files:

| bits | field | encoding | legality |
|---|---|---|---|
| [105:109) | stall S | value; flips from S1 give S3/S5/S9 | S0 ILLEGAL in 25/25 (23 S1 bases at bit 105; the 2 S2 bases, `fence_t` and `atomsws_fas`, at bit 106, while their bit-105 flip gives a legal S3) |
| 109 | yield | active-low: base 1, `Y` printed when 0 | 25/25 |
| [110:113) | write scoreboard, 7 = none | index | **must be 7** (flips → 6/5/3 ILLEGAL) on UTC*MMA (9 files), STTM (4) and UTCBAR: 14 files. Legal on LDTM, UTCCP, UTCSHIFT, UTCATOMSWS, UVIRTCOUNT and FENCE: 11 files. Non-7 bases: FAS W0, fence W0, ldtm_16dp32 W1, ldtm_pack W2 |
| [113:116) | read scoreboard, 7 = none | index | **ILLEGAL** on LDTM (4) and FENCE.VIEW.ASYNC (5 files). Legal elsewhere; MMA bases carry R0–R4 |
| [116:122) | wait mask | bit 116+i = scoreboard i | legal everywhere |
| [122:126) | "reuse" | — | no change in text or control in 25/25. The README row is not supported |
| [126:128) | — | — | no change in 25/25 |

Caveats:
- "Must be 7" rests on the single-flip values 6/5/3; values 0/1/2/4 were never fed to nvdisasm.
- All 45 distinct compiler LDTM/STTM words (donor1, donor2, `gen/rl_ldtm_*.cubin`, `x_main/ld16.cubin`) have LDTM read SB = 7 and STTM write SB = 7 (re-derived).
- The combo files carry no control field.
- The silicon UR→consumer stall minima (R2UR/UIADD3/UMOV) are in the UR-forwarding section. The KernelScope sm_103a scheduler schema models R2UR→UTCHMMA as 13 cy against the silicon 6 cy (on sm_100a it kept 16 cy before UTCHMMA and 32 before UTCIMMA, §0.7), so that build needed `force` (`x_b300/tc5x_b300_3.inline_sass.json`).

### 1.9 PTX → SASS (ptxas, sm_100a)

Words are from `donors/donor1.cubin` and `donors/donor2.cubin`, decoded on the CPU for this section; there is also `x_alloc/donor_dis*.txt`.

| PTX | SASS / bits | rows |
|---|---|---|
| `alloc.cta_group::1 [s], N` | ELECT; `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, URd, URn` (URn = N>>5) in a `NANOSLEEP 0x64` retry loop (DEPBAR 0x91a); `STS idx<<5`; guardrail ATOMS | donor1[16], [22] (differ only at bit 33), [20]; `x_alloc` |
| `alloc.cta_group::2` | `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN` (bit 85), even CTA only, handed over via STAS | donor2a[21], [28] |
| `dealloc` ::1 and ::2 | `UTCATOMSWS.AND URZ, ~mask`, **bit 85 = 0 for both** | donor1[194], donor2a[309] |
| `relinquish_alloc_permit` ::1/::2 | `UVIRTCOUNT.DEALLOC.SMPOOL 0x80` + `STS.U8 [0x5c], 1`; ::1 and ::2 identical | donor1[35], donor2a[79] |
| `fence::before_thread_sync` / `after_thread_sync` | no instruction (a NOP remains) | `wf/gpu_alloc_reviewed.md` |
| `wait::st` | `FENCE.VIEW.ASYNC.T` | donor1[137] |
| `wait::ld` | no FENCE; the consumer's scoreboard wait | donor1; `x_alloc` |
| ELF | EIATTR 0x4f = 6 (::1) / 7 (::2) on kernels with alloc/dealloc/relinquish; absent on commit/fence/wait kernels | `wf/gpu_alloc_reviewed.md` §1 (the parsed cubin `tc5x_alloc_0.cubin` is not committed) |
| `mma kind::f16` / `kind::tf32` | UTCHMMA, identical words (kind 0) | donor1[96] / [97] |
| `kind::i8` / `kind::f8f6f4` | UTCIMMA (kind 1) / UTCQMMA (kind 3) | [99] / [98] |
| `kind::mxf8f6f4.block_scale [sfa],[sfb]` | UTCQMMA v 6 (SS), `tmem[URsf]` at [48:56). TS (v 7) is not in the sm_100a donors; it comes from the combos and the sm_103a ptxas word `d_mxf8_ts` | [101]; donor2a[125] |
| `kind::mxf4.block_scale`, `mxf4nvf4.block_scale.block32`, `scale_vec::2X` | UTCOMMA, b63 = 1, b62 = 1 (v 2/4) | [103], [107] |
| `kind::mxf4nvf4.block_scale.block16`, `scale_vec::4X` | `UTCOMMA.4X`, b62 = 0 | [106]; donor2a[133] |
| A = `[tmem]` | v 4 | donor1[100]; donor2b[74], [79], [80], [84], [87], [89] |
| `…, q, 3` / `…, q, 5` (scale_input_d) | [75:79) = 3 / 5 (`UP0, 0x3`) | donor1[108]; donor2b[84] |
| enable_input_d predicate `q` | accumulate UP at [87:91) | all |
| `collector::a::fill / use / lastuse / discard` | `.A_KEEP` (84) / `.A_REUSE.A_KEEP` (84+86) / `.A_REUSE` (86) / none | donor1[109], [113], [110], [114] |
| `.ws collector::b0::fill / b1::use / b2::lastuse / b3::discard` | `.B_KEEP` (81; buffer 0 is not printed) / `.B_REUSE.B_KEEP.BUFFER1` (81+82, buf 1) / `.B_REUSE.BUFFER2` (82, buf 2) / `.BUFFER3` (buf 3) | donor1[117], [118]; donor2b[90], [91] |
| `.ws` | bit 83 (also `.ws` i8 TS: donor2b[89]) | donor1[116] |
| `.sp` | no bit; the metadata address goes to URn of [40:48) | §1.2 pairs |
| `.ashift` (A = [tmem] only) | bit 74 | donor2b[79], [80] |
| disable_output_lane, cg1 (4 words) / cg2 (8 words) | [48:56) = UR20/UR24/UR28 (4-aligned) / UR8 | donor2b[73], [74], [80]; donor2a[134] |
| `.ws` zero-column mask | [48:56) = UR34 (pair) | donor2b[93] |
| `cta_group::2` | bit 85 on MMA, UTCCP, UTCSHIFT, UTCBAR, alloc FAS; **not** on dealloc AND or UVIRTCOUNT | donor2a |
| `tcgen05.cp` shapes 128x256b / 128x128b / 4x256b / 32x128b.warpx4 / 64x128b::02_13 / ::01_23 | s = 0 / 3 / 2 / 6 / 4 / 5 | donor1[119]–[124] |
| `.b8x16.b4x16_p64` / `.b8x16.b6x16_p32` | d = 1 / 2 | donor2b[95] / [94] |
| `shift.cta_group::1.down` / `::2` | `UTCSHIFT.DOWN` (bit 80) / `+.2CTA` | donor1[125] / donor2a[138] |
| `commit…b64 [bar]` | `UTCBAR [URbar], URZ` ([32:40) = [64:72) = 0xff) | donor1[126] |
| `commit….multicast::cluster [bar], mask` (::1 / ::2) | `UTCBAR.MULTICAST [URbar], URZ, URmask` (bit 75, mask at [64:72)) / `UTCBAR.2CTA.MULTICAST` | donor2b[96] / donor2a[139]; plain ::2 donor2a[140] |
| `ld/st` shapes, `.num`, `[t+k]` | v enum, .xN = `.num`, k folded into the immediate | donor1[129]–[146] |
| `pack::16b` / `unpack::16b` | bit 80 (`.PACK16BIT` / `.EXPAND16BIT`) | donor1[146] / [136] |
| `16x32bx2` | two half-ops (§1.3) | donor1[134]/[135], [144]/[145] |

### 1.10 sm_103a (B300) differences

Sources: `x_b300/donor/` (`d103.cu`, 19 kernels; `fieldcheck.json`; `flips/hmma.txt`, `flips/omma_blk16.txt`; `crossval_asm*.json`) and `wf/gpu_b300_reviewed.md`.

| item | sm_100a | sm_103a | evidence |
|---|---|---|---|
| MMA field positions (opcode, form, guard, A, B, idesc pair, SF UR, b62, b63, D, kind, .WS) | §1.2 | identical in all 19 ptxas words (guard and accumulate predicate are not varied in these words) | `x_b300/donor/fieldcheck.json` |
| b63 = 1, b62 = 0 (mxf4nvf4.block16, scale_vec::4X) | `UTCOMMA.4X` | `UTCOMMA.BLOCK16`; same bits | `encoding/utcomma4x.txt`, `x_b300/donor/flips/omma_blk16.txt` |
| b63 = 1, b62 = 1 (mxf4, block32, 2X) | `UTCOMMA` | `UTCOMMA` | `x_b300/donor/mma_words.json` |
| bit 72 on UTCHMMA (kind I) | `UTCIMMA` | ILLEGAL in the decoder; silicon not tested | `x_b300/donor/flips/hmma.txt` |
| bit 11 (v 2 → 6) on UTCHMMA and UTCOMMA.BLOCK16 | ILLEGAL | decodes as `UTCQMMA …, tmem[URZ]` / `tmem[UR16]`, i.e. with kind 0 and b63 = 0 or 1. Other kinds were not flipped | same |
| other bits flipped (29 single-bit flips on 2 bases: 10 on UTCHMMA, 19 on UTCOMMA.BLOCK16; 19 distinct bit positions) | — | same as sm_100a: 9, 10, 73 ILLEGAL; 48 SF UR; 62, 63; 74/75/79–83 no change on UTCOMMA; 84 A_KEEP; 85 .2CTA; 86 A_REUSE; 87 UP1; UTCHMMA 74 no change, 83 .WS | same |
| O-family TS | v 4 | v 4, A printed as one UR (`d_mxf4_ts`, `d_nvf4b16_ts`) | `fieldcheck.json` |
| K = 96 (FP4 block-scaled) | idesc bit 31 is ignored: D = 64/MMA, 48 cy, no trap | idesc bit 31 on the **same** UTCOMMA / UTCOMMA.BLOCK16 word (`d_*_k96c` differ from K=64 only in UR numbers); D = 96/MMA | `x_b300/res_k96probe_B200.json`, `x_b300/donor/mma_words.json`, `x_b300/res_k96_B300.json` |
| KernelScope assembler | — | 2117/2118 MMA-donor and 976/976 cp-donor instructions are bit-exact. The one mismatch: TS block-scaled `UTCQMMA` (mxf8 TS) is emitted with kind [72:74) = 00, which the sm_103a nvdisasm still prints as UTCQMMA, but silicon gives 715 (N 64 and 256). Patching bits 72–73 to 11 (18 words) runs at 32 / 128 cy (N 64 / 256), single 104 / 202, bad 0 | `x_b300/donor/crossval_asm.json`, `crossval_asm_cp.json`, `x_b300/tc5x_b300_9_mmawords.json`, `x_b300/res_qsts_asis.json`, `x_b300/res_qsts_fixed.json`, `x_b300/qsts_edits.json` (re-derived) |
| UTCCP spellings | 6 shapes + U4x16P64/U6x16P32 | same 8 tokens | `x_b300/donor/d103cp_dis.txt` |
| sm_103a-only witnesses | — | `LDTM.STAT.16dp32bit_t0_t15.x2.MAX.S32.NAN R3, R124, tmem[UR12]`: v[9:12) = 2, [24:32) = an extra register (R3, printed first; [16:24) = R124), v = 4 and xN = 1 at the sm_100a positions; [64:72) = 0x11 presumably holds `.MAX.S32.NAN` [inference]. `@UP0 UTCBAR.FLUSH` (variant name only) | `prior/digest.md:949,953` |
| same words on silicon | — | B300 = B200 on the same-day sample: MMA 11 cells, 99/99 fields; UTCCP 12/12; TMEM 32x32b 19/24 fields (the 5 misses are all 16-warp cells, ≤ 2 cy) | `wf/gpu_b300_reviewed.md` §4, `x_b300/compare_b300_b200.json` |

### 1.11 Prior encoding claims checked

| prior claim (`prior/digest.md`) | verdict | evidence |
|---|---|---|
| l.997–1006 field map: [0,9) opcodes, [9,12) 0x5ea/0x9ea/0xdea/0xfea, guard, A/B/idesc-pair/SF/D UR bytes, kind H0/I1/Q3, bit 85 .2CTA | CONFIRMED | §1.1–1.2 |
| l.1002 ".4X/.BLOCK16 same bit 62, unresolved" | CONFIRMED: b62 = 0 prints `.4X` (sm_100a) or `.BLOCK16` (sm_103a) for the same word | §1.10 |
| l.1005 "bits 79/84 track .BUFFER1/.A_KEEP, inconsistently on OMMA" | Resolved: 79 = buffer index bit 0, not rendered on scaled Q/O; 84 = A_KEEP in 9/9 | §1.2 |
| l.752 (E0576, B300) "`UTCOMMA.BLOCK16` → 715 at decode even guarded" | REFUTED for this build: UTCOMMA.BLOCK16 SS and TS ran on B300 with bad 0 (e.g. nvf4 M128 N16 K=96: 59 cy/MMA) | `x_b300/tc5x_b300_2_mmawords.json`, `x_b300/res_k96_B300.json` |
| l.1124 "sm_100a refuses TS `UTCOMMA.4X`" | REFUTED when A is written as a UDV pair: o4_ts ran, 10/10 cells bad 0. The single-UR (`tmem[UV2]`) binder refusal (`group_too_narrow`) is reported, but its log was not preserved | `gen/res_fmt_ts.json`, `gen/gen_mma.py:42` |
| l.1125 "sm_103a refuses UTCOMMA.4X (needs .BLOCK16), TS UTCOMMA, TS scaled UTCQMMA; UTCCP.T.S mis-assembly open" | .4X/.BLOCK16 is spelling only (same bits); assembler refusal of the `.4X` text NOT-EVALUATED. TS UTCOMMA: REFUTED (assembled and ran, `x_b300/res_k96_B300.json`). TS scaled UTCQMMA: not refused but **mis-assembled** (kind 00 → 715). UTCCP mis-assembly: REFUTED (976/976) | §1.10 |
| l.1129 "never paste B200 NVFP4 SASS into B300 (.4X vs .BLOCK16)" | Text-level only: the same field bits (b63 = 1, b62 = 0) print `.4X` on sm_100a and `.BLOCK16` on sm_103a | §1.10 |

### 1.12 NOT-EVALUATED (encoding)

- Legality of the 4 `<missing>` I + b63 + v 6/7 words, and the identity of opcodes 0x1e4/0x1e5. Fix: single-word nvdisasm runs with the raw output.
- Whether [24:32) is a pair index for TS+SF A. `.ASHIFT` and scale_d rendering on TS I/Q come only from assembled words; there are no flips.
- UTCBAR: the [32:40) operand, `.FLUSH` on sm_100a (double flip of bits 9 and 11), WAKEUP/A0TX on silicon.
- On silicon: UTCCP `.INVALID1`/`.INVALID7` (shape) and `.INVALID3` (decompression), every `???` token, and the UTCSHIFT immediate. (LDTM/STTM INVALID6/7, UTCCP/UTCSHIFT `.2CTA` and the LDTM/STTM/UTCCP immediates were run in round 3: §1.1, §1.3–1.5.)
- LDTM/STTM ignored fields with patterns other than all-ones, or on templates other than 32x32b.x1 at column 16; `_t16_t31` timing.
- The UTCCP.4x256b copy-unit rate: it needs more than one issuing warp, or an issue path faster than 4 cy/copy (`x_tmcp2/res_cpl.json`).
- Write/read SB values 0/1/2/4 where 6/5/3 are illegal.
- FENCE b72 = 1, b73 = 0; the PTX source of `FENCE.VIEW.ASYNC.S`; other UVIRTCOUNT ops; UTCATOMSWS.CAS.
- sm_103a: only 29 single-bit flips (19 distinct bits) on 2 MMA bases; no LDTM/STTM/UTCCP/UTCBAR flips; kind I on silicon.

## 2. Runtime (UR) inputs: descriptors, idesc, TMEM addresses, layouts

**Conventions for this section.**
- **Configuration.** B200 sm_100a with cta_group::1 unless a row says otherwise. Bit 0 is the LSB of the low 32-bit UR word.
- **Error codes.**
  - 715 = `CUDA_ERROR_ILLEGAL_INSTRUCTION`
  - 716 = `CUDA_ERROR_MISALIGNED_ADDRESS`
  - 700 = `CUDA_ERROR_ILLEGAL_ADDRESS`
- **Traps are clean faults; none hung:**
  - x_desc2: 68×716, 6×715 and 3×700 among 391 items on 21 B200s (`wf/gpu2_desc2_reviewed.md`).
  - x_blockscale: 715×77, 716×30, 700×17.
  - x_sparse: only 715 and 716.
  - x_masks: only 715.
  - Round 3: x_num2 10×715 and x_misc2 77×715, each in a one-cell item (`wf/gpu3_num2_reviewed.md`, `wf/gpu3_misc2_reviewed.md`). x_tmcp2: 37×716 and 4×715, no other code (`x_tmcp2/chk_sv_align.json`, `chk_sv_align2.json`, `chk_sv_edit.json`, `res_cpi.json`).
- **Instrument (a), random data plus a byte-exact numpy model.**
  - Runners: `gen/sem2.py`…`sem6.py`. Results: `gen/sem2_result.json`, `sem3_result.json`, `sem4_result.json`. sem5 and sem6 have no result file; their numbers come from the pickles via `wf/semur_idesc_verified.md`.
  - The sem3–6 TMEM dumps (`sem*_outs.pkl`) are not committed. Their sha256 values are in `gen/LARGE_ARTIFACTS.sha256`.
  - CPU re-derivation is in `wf/semur_sdesc_verified.md` and `wf/semur_idesc_verified.md`.
- **Instrument (b), address tags (x_desc2).**
  - The operand under test holds unique per-address tags. The other operand is a one-hot identity (K-major, no swizzle, LBO 128, SBO 256), so D decodes to the byte address read for every (row, k).
  - The reviewer re-scored every cell. Input sha256 values reproduce for all 314 items that returned output.
- **Two blind spots of (b).**
  - A K permutation shared by A and B is invisible.
  - "Absolute address" means relative to the `__align__(1024)` smem arena, because the arena base was never recorded.
- **Instrument (c), round 3 (x_num2).** The CPU review is `wf/gpu3_num2_reviewed.md`; where it corrects the findings, the review is used.
  - Random data at M=128, N=64, K-major, no swizzle, LBO 128, SBO 256.
  - Mode 1 accumulates onto an arbitrary initial D (C) image. Mode 3 runs !UPT over an all-zero D-init, so a 0 read back in mode 3 cannot be told from an unwritten D.
  - Each law is scored against named alternative models on the same dump (`x_num2/*_result.json`).
- **Other round-3 sources.** Legality: x_misc2 (`wf/gpu3_misc2_reviewed.md`). LDTM/STTM/UTCCP addresses: x_tmcp2 (`wf/gpu3_tmcp2_reviewed.md`).
- **Large files not committed.** Files over 1 MB and all `.pkl` dumps are listed only with their sha256 in each directory's `LARGE_ARTIFACTS.sha256`. Cited here:
  - `x_cg2b/res_grid.json`, `res_grid2.json`, `res_ts4.json`, `res_layout.json`, `res_legal_n.json`, `res_legal_kind.json`, `res_legal_sp.json`;
  - `x_sparse/exp2C.json`, `expWS.json`, `expX1.json`, `expSF2.json`, `expL3ref_*_m257_*.pkl`.
  - The committed summaries are the matching `*.log` files where they exist (e.g. `x_cg2b/grid.log`, `x_cg2b/legal_n.log`, `x_sparse/exp2C.log`, `x_sparse/coll4.log`).

### 2.1 Shared-memory matrix descriptor (`gdesc[UDVn]`, 64-bit; `.x` = bits [0:32))

| bits | field | measured meaning | verdict | evidence |
|---|---|---|---|---|
| [0:14) | start address >>4 | Byte address >>4. Odd multiples of 16 B are honoured with no trap, except under mode 1 (716; see Mode-1 alignment). Cells: no swizzle +16/+48/+400 (rounded-start rivals 0/2048); 128B +16/+48/+80; 64B and 32B +16; MN-major +16 under none/128B/64B/32B. At 32B +16 the start-relative-phase rival scores 1792/2048; at 128B/64B +16 it equals the law. Field bit 12 (+65536, +73776) is honoured (start-mod-64K rival 0). Field bit 13 (+131072, past the 96 KiB arena) → 700, so it is not masked. | CONFIRMED | `x_desc2/exp1_result.json`, `x_desc2/exp9_result.json`, `gen/sem3_result.json` |
| [14:16) | gap | Bits 14 and 15 set one at a time on one operand: no effect, no trap. Also set jointly with bits 30/31 under mode-1 tf32 MN (2048,512): no effect. | CONFIRMED (bf16 128B, K- and MN-major; mode-1 tf32 MN jointly) | `x_desc2/exp4_result.json`, `x_desc2/exp14_result.json` |
| [16:30) | LBO >>4 | Role depends on the layout (see the law table). Used as given, including non-dense values, values up to 32768 B, and the degenerate pairs (0,0), (16,32), (48,80). | CONFIRMED | `x_desc2/exp1_result.json`, `x_desc2/exp2_result.json` |
| [30:32) | gap | Same as [14:16) | CONFIRMED (same configs) | `x_desc2/exp4_result.json`, `x_desc2/exp14_result.json` |
| [32:46) | SBO >>4 | Role depends on the layout. Non-dense values are honoured, up to 6144 B (M=64). | CONFIRMED | `x_desc2/exp1_result.json` |
| [46:48) | version | Values 0–3 give identical D in three configs: (1) no swizzle, LBO 128/SBO 256, same descriptor on A and B; (2) 0/2/3 on one operand under 128B K- and MN-major; (3) 0/3 under mode-1 tf32 MN-major (2048,512). | CONFIRMED: no effect (those configs) | `gen/sem2_result.json`, `x_desc2/exp4_result.json`, `x_desc2/exp14_result.json` |
| 48 | — | 1: no effect, same three configs | CONFIRMED (those configs) | same |
| [49:52) | base_offset | Swizzle-phase offset (law below). Ignored without swizzle (bo 1/5/6/7, 2048/2048 each). | CONFIRMED | `gen/sem4_result.json`, `x_desc2/exp1_result.json` |
| 52 | lbo_mode | 1: no effect at the no-swizzle dense point (128,256), under 128B with one operand, and under mode-1 tf32 MN (2048,512)/(512,2048). It does not prevent the mode-1 LBO=16 trap. At (128,256) it cannot separate "relative LBO" from "LBO ignored". | CONFIRMED: no effect (those configs) | `gen/sem2_result.json`, `x_desc2/exp4_result.json`, `x_desc2/exp6_result.json` |
| [53:61) | — | Each bit alone: no effect. Bits 53/56/60 were set on both operands with no swizzle; bits 53–60 on one operand with 128B K/MN. Pattern 0xB0 together with version=1: no effect under 128B K/MN and under mode-1 tf32 MN. | CONFIRMED: no effect (those configs) | `gen/sem2_result.json`, `x_desc2/exp4_result.json` (72 cells), `x_desc2/exp14_result.json` |
| [61:64) | layout/swizzle | 0 = none; 1 = 128B with 32-B atom ("mode 1"); 2 = 128B; 4 = 64B; 6 = 32B. 3, 5 and 7 → 715 (within the 3-s timeout). | CONFIRMED | `gen/sem2_result.json`, `x_desc2/exp6_result.json`, `x_desc2/exp7_result.json` |

The gen/sem2 reserved-bit cells put the same modified descriptor on A and B, so a shared K permutation would have been invisible there. x_desc2/exp4 modifies one operand only, which removes that blind spot.

**Address laws.** Notation:
- a = un-swizzled address.
- r = row along M/N; kb = byte offset along K.
- mb = byte offset along M/N; k = K index.
- S = swizzle row size: 128, 64 or 32 B.
- The XOR uses address bits [7:10), [7:9) or [7] (CUTLASS Swizzle<3|2|1,4,3>). The rival that uses the S-byte row index fails swz=4 (6975 bad) and swz=6 (4022 bad) (`gen/sem2_result.json`).

| layout | a | physical address | verdict, discrimination | evidence |
|---|---|---|---|---|
| K-major, no swizzle | start + (r//8)·SBO + (r%8)·16 + (kb//16)·LBO + kb%16 (core matrix 8 rows × 16 B; LBO = 16-B K-chunk stride; SBO = 8-row group stride) | a | CONFIRMED. Tested pairs: (256,512), (2048,128), (4096,256), (512,2832), (16384,256), (32768,1024), (4112,2832), (128,3056), degenerate pairs, and M=64 SBO 4096/6144. Rivals: dense 64–1024/2048, swapped 128. UTCCP uses the same roles (`gen/res_cp.json`). | `x_desc2/exp1_result.json`, `gen/sem2_result.json` |
| K-major, swizzled S | start + (r//8)·SBO + (r%8)·S + kb, with kb < S | a ^ ((((a>>7) − bo) & (S/16−1)) << 4) | CONFIRMED. SBO ≠ 8S is honoured (128B: 2048/1152/1088; 64B: 1024/640/576; 32B: 512/384/320; dense-SBO rival 128/2048). LBO is ignored while the K bytes fit in one row (LBO=4096 gives the same map; single cell). | `gen/sem2_result.json`, `gen/sem3_result.json`, `gen/sem4_result.json`, `x_desc2/exp1_result.json` |
| MN-major, no swizzle | start + (mb//16)·SBO + (k//8)·LBO + (k%8)·16 + mb%16 (core matrix 8 k-rows × 16 B; LBO = 8-k group stride; SBO = 16-B MN group stride) | a | CONFIRMED for bf16 at (128,256), (128,2048), (2048,128), (4096,512) and (384,3056). Swapped rival 128/2048; K-major rival 256/2048. This closes the semur "LBO role UNSUPPORTED" item. | `x_desc2/exp2_result.json` |
| MN-major, swizzled S | start + (mb//S)·LBO + (k//8)·SBO + (k%8)·S + mb%S (atom 8 k-rows × S; LBO = MN-atom stride; SBO = 8-k-row group stride) | same XOR | CONFIRMED for bf16 at 128B, 64B and 32B, with both roles varied (swapped rival 256–1024; no-swizzle rival 8–64 of 2048). Also bo 3, start +16 and start +32 (atom-then-add rival 640/768/1536). | `x_desc2/exp2_result.json`, `x_desc2/exp9_result.json` |
| mode 1, K-major | start + (r//4)·SBO + (r%4)·128 + kb (4-row atoms of 128-B rows; LBO not used) | a ^ ((((a>>7) − bo) & 3) << 5) (32-B granule; bo mod 4) | CONFIRMED for tf32 across LBO/SBO/start/bo. bf16, f16, u8 and e4m3 at (128,1024) only. `exp9_result.json` scores the f16 cell 0/2048 because it decodes bf16 tags; decoded as f16 it is 2048/2048. 16-B-granule rival 8–16/1024. | `x_desc2/exp7_result.json`, `x_desc2/exp9_result.json`, `x_desc2/exp9_f16_check.json`, `x_desc2/exp9_8_result.json` |
| mode 1, MN-major (tf32 only) | start + (mb//128)·LBO + (k//4)·SBO + (k%4)·128 + mb%128 (atom 4 k-rows × 128 B) | same 32-B XOR | CONFIRMED at 1024/1024 for (1024,1024), (2048,512), (512,2048), (4096,1024), (1024,4096), (4096,640) and (2304,512). Also: M=64, start +2048, bo 1/2/3/5, the B operand, and starts +32…+1280. The start-relative rival scores 0 at +128…+1280 and equals the law at +32/+64/+96. The group size of 4 and the LBO/SBO roles rest only on cells with SBO ≠ 512 and LBO ≠ SBO: the 8-k-row rival is identical at SBO=512, and the roles are identical at (1024,1024). | `x_desc2/exp6_result.json`, `x_desc2/exp7_result.json` |

**Mode-1 alignment.**
- 716 whenever start, LBO or SBO is an odd multiple of 16 B. Start and SBO were tested only at 16; LBO at 16 and 48.
- Runs when all three are 32-B aligned (LBO=0 also runs).
- The gen/sem2 `swz=1` 716 (K-major bf16, LBO=16) is caused by LBO=16 alone: `M1 A K bf16 (16,1024)` → 716, while `(128,1024)` gives 2048/2048.
- CONFIRMED (`x_desc2/exp6_result.json`, `x_desc2/exp7_result.json`). "SBO < 32" versus "SBO ≡ 16 mod 32" is NOT-EVALUATED.

**Swizzle phase and base_offset (bo).**

| layout | phase law | verdict, discrimination | evidence |
|---|---|---|---|
| 128B | ((addr>>7) − bo) & 7 on absolute bits; bo ∈ {1..7} | CONFIRMED. sem4: "sub" passes 7/7 placements; "add" and "xor" fail 6/7; "ignore" fails 7/7. Full-dump retrodiction: 21/21 for the law; add, xor and ignore each miss 18. x_desc2: bo 5 and 6 at start 0 and at 640/768/1664/2816 give 2048/2048 (ignore and add rivals 0). | `gen/sem4_result.json`, `x_desc2/exp1_result.json` |
| 128B, phase source | Absolute bits, not start-relative | CONFIRMED. sem3 start=+128, bo=0: absolute-swizzled data 8192/8192; start-relative data 8018 bad; start-relative rival scores 174/8192 on the absolute cell. In x_desc2 only the start-0 and anchored families together exclude start-relative phase. | `gen/sem3_result.json`, `x_desc2/exp1_result.json` |
| 64B | ((addr>>7) − bo) & 3; bo used mod 4 | CONFIRMED. bo 0..7 at start 0. At starts 128/256/384/1408 only bo=0 and bo=(start>>7)&3 were run. add/xor fail for odd bo. Start-relative rival 0/2048. | `x_desc2/exp1_result.json` |
| 32B | bit4 ^= bit7 ^ (bo&1) | CONFIRMED (sub, add and xor are identical for a 1-bit phase). Start-relative rival 0/2048. | `x_desc2/exp1_result.json` |
| none | bo ignored | CONFIRMED | `x_desc2/exp1_result.json` |
| mode 1 | ((addr>>7) − bo) & 3, shifted << 5; bo mod 4 (bo=5 ≡ 1) | CONFIRMED | `x_desc2/exp7_result.json` |

- **Anchoring.** bo = (start>>7)&7 anchors pattern row 0 at the start address. sem4 (+128·k, bo=k) equals sem3's start-relative placement for k = 1, 2, 3, 7. CONFIRMED.
- **B operand.** Same law (`B sw* bo=*` 1024/1024; the bo-ignored and add rivals score 0 wherever they differ from the law). The B-descriptor law is also unchanged under TS (M=128, M=64), `.ws` M=128 and SS M=64: 16/16 cells (`x_desc2/exp13_result.json`).
- **Earlier failures explained** (`wf/semur_sdesc_verified.md`).
  - The law reproduces all 11 earlier base_off failures: sem2 bo=1/2/7 (bad 5978/7968/5975 plus row-0 values) and 8 sem3 cells (dumps 8192/8192 under the law).
  - Only the 4 sem3 start-relative cells fail because B carried bo=k.
  - The other 7 (sem2 bo=1/2/7 and sem3 absolute-address bo=1/2/3/7) fail because A was swizzled on absolute bits while A carried bo≠0. With B.bo=0 they still show 7968–8022 bad.

**K-block start advance.**

| layout | rule | verdict | evidence |
|---|---|---|---|
| 128B | start += 32·j (bf16 K=16) with bo=0; the hardware XORs afterwards. j=0..3 each 8192/8192; "swizzle atom base then add" rival 2162/2171/658 of 8192 at j=1/2/3. | CONFIRMED | `gen/sem3_result.json` |
| 64B | start += 32 (+32/+160/+544 give 2048/2048; atom-then-add 1024) | CONFIRMED | `x_desc2/exp1_result.json` |
| 32B | One bf16 K-block fills an atom row. +32/+64 follow the absolute model (start-relative rival 1536/1024 of 2048). | CONFIRMED | `x_desc2/exp1_result.json` |
| mode 1, K-major tf32 | +32/+64/+96 (atom-then-add rival 512/512/256 of 1024) | CONFIRMED | `x_desc2/exp7_result.json` |
| none (start + 2·LBO·j); MN-major (start += 2·SBO) | Consistent, but the cells only show that the programmed start is honoured | NOT-EVALUATED as a law | `x_desc2/exp1_result.json`, `x_desc2/exp2_result.json` |
| sparse SS 128B | A +32 B per K-block, B +64 B | CONFIRMED | `x_sparse/expSWZ.json` |

The failing gen/sem2 `swz128 start+32B` cell was a test bug: its data were placed at +32 after swizzling. The law reproduces its 7968 bad elements and its [0,0,0] row 0.

**Element containers in shared memory.**

| data | container | verdict | evidence |
|---|---|---|---|
| 16-bit (2 B), tf32 (4 B), 8-bit (1 B) | Element bytes along K or MN. At (128,256) the byte law does not depend on width: tf32, f16 (F32 accumulate), five i8 cells and mixed A=e4m3/B=e2m1 are all 8192/8192. | CONFIRMED | `gen/sem3_result.json` |
| e4m3, e5m2 ("byte") | 7511 and 8173 of 8192 exact. Max relative error 1.07e-7 and 7.95e-8 (≤0.94 ulp), so the misses are accumulation rounding, not layout. | CONFIRMED | `gen/sem3_result.json`, `wf/semur_sdesc_verified.md` |
| fp6/fp4 under kind::f8f6f4 and mxf8f6f4 | chunk16: 16 elements bit-packed LSB-first into the first 16·w/8 B (fp4 8 B, fp6 12 B) of each 16-B chunk, so K=32 spans 32 B per row. `byte`/`byte_hi` fail (8163–8192 bad). MN-major uses chunk16 along MN. Rivals: byte 325–514, packed32 618–774, reversed order 46–284. | CONFIRMED. MN-major coverage: e2m1 none/128B/64B/32B; e3m2 none/128B; e2m3 none; B e2m1 none; mxf8f6f4 e2m1 none. | `gen/sem3_result.json`, `x_desc2/exp2_G_result.json`, `x_desc2/exp10_result.json` |
| mxf4 (UTCOMMA 2X), nvf4 (UTCOMMA.4X) | fp4 packed 2 per byte; 64 elements = 32 B per row; no-swizzle K-major core law. 8192/8192 (chunk16 rival 2466). | CONFIRMED. Absolute nibble order NOT-EVALUATED: A and B share it, and the "nibble-swapped" rival (538/570) only shows A matches smem B. | `x_desc2/exp10_result.json` |

**MN-major (idesc bits 15/16) support per kind.**
- "D=0" means: no trap, and A·B contributes exactly 0. In `x_desc2/exp11_result.json`, `!UPT` gives D=0 in 4096/4096 cells while the K-major controls give tags.
- The `UPT` arm keeps a D-init of 1.5, but it has no positive control: the tags are below 1.5's ulp.

| kind | none | 128B | 64B | 32B | mode 1 | evidence |
|---|---|---|---|---|---|---|
| bf16 | ok | ok | ok | ok | D=0 | `x_desc2/exp2_result.json`, `x_desc2/exp9_result.json` |
| f16 | NOT-EVALUATED | NOT-EVALUATED | NOT-EVALUATED | NOT-EVALUATED | D=0 | `x_desc2/exp9_result.json` |
| tf32 | D=0 | D=0 (A and B) | D=0 | D=0 | ok | `x_desc2/exp2_result.json`, `x_desc2/exp6_result.json` |
| u8 (i8), e4m3 (f8f6f4) | ok | ok (A cells never exercise LBO; only B N=256 does) | ok | ok | D=0 (the u8 "4096/4096" in `exp9_8_result.json` is a zero/address-0 collision) | `x_desc2/exp2_8_result.json`, `x_desc2/exp9_8_result.json` |
| mxf8 (e4m3) | A ok | A ok | B ok | NOT-EVALUATED | NOT-EVALUATED | `x_desc2/exp10_mxf8_nan.json` (non-NaN rows exact 3168/3104/1632; a NaN code anywhere in a row makes the D row NaN, post-hoc model) |
| mxf4, nvf4 (A) | 715 | 715 | NOT-EVALUATED | NOT-EVALUATED | NOT-EVALUATED | `x_desc2/exp10_result.json` (6/6 items; K-major controls run) |

- **Random-data value check (x_num2: M=128, N=64, no swizzle, LBO 128, SBO 256; `x_num2/major_result.json`).** The smem images were built K-major and run with idesc bit 15 (A) or bit 16 (B) set. The MMA reads them through the MN-major no-swizzle law (LBO = K-group stride, SBO = MN-group stride).
  - bf16, e4m3, e2m1 and s8, A and B each: 8192/8192.
  - The K-major model scores 0–32, and swapping the LBO/SBO roles scores 0–39 (the latter is a reviewer recomputation, `wf/gpu3_num2_reviewed.md`).
  - tf32 MN-major runs without trap, but its D reads 0 with an all-zero D-init (mode 3), so "wrote 0" cannot be told from "did not write". The value is NOT-EVALUATED; it is consistent with the tf32 "D=0" entries above but adds no evidence for them. A rerun needs a sentinel or a nonzero C.

### 2.2 Instruction descriptor, dense kinds (`idesc[URx]`, 32-bit)

| bits | field | measured meaning | verdict | evidence |
|---|---|---|---|---|
| [0:2) | sparse selector | Sparse only. 16-bit kinds (f16, bf16, tf32): 0 and 1 are legal and read metadata column meta+sel; 2 and 3 → 715 (M=128 and M=64). 8-bit kinds (tested: e4m3, u8; M=128 and M=64): only 0; 1–3 → 715. 52 isolated cells over 8 kinds, block-scaled included: 19 run, 33 → 715. e5m2, s8 and the sub-byte f8f6f4 kinds: NOT-EVALUATED. | CONFIRMED (kinds tested) | `x_sparse/expSEL.json` (re-counted), `x_sparse/expVAL.json` |
| 2 | sparse enable | Accepted with no trap for bf16, f16, tf32, e4m3, e5m2, fp6/fp4 (chunk16), u8 and s8, and value-exact (section 2.8). It changes the cost: bf16 SS M128N64 48→64 cy, M64N64 32→48 cy. | CONFIRMED | `gen/res_bf16_ss.json`, `gen/res_sp_ss.json`, `gen/res_sp_probe.json`, `x_sparse/expVAL*.json` |
| 3 | saturate | i8 (S32), with C near the int32 limits: bit 3 = 1 clamps to INT32_MAX/INT32_MIN and bit 3 = 0 wraps. Discriminating cells: s8×s8 161 (+79/−82), u8×u8 977, s8×u8 108, u8×s8 79; each model scores 8192/8192 on its own bit setting. Float kinds trap 715: bf16, tf32, e4m3, e2m1, e2m3, and f16 inputs with c_format 0. f16 inputs with F32, e5m2, e3m2 and e3m4: NOT-EVALUATED. | CONFIRMED | `gen/sem2_result.json`, `gen/sem3_result.json`, `x_num2/i8_result.json`, `x_num2/e2_result.json` (`sat_bf16`, `sat_tf32`, `sat_e4m3`, `sat_f16_f16acc`), `x_num2/e5_result.json` (`sat_e2m1`, `sat_e2m3`) |
| [4:6) | c_format | 1 = F32 for bf16, f16, tf32 and f8f6f4. 0 = F16: legal with f16 inputs and with every f8f6f4 format (e4m3, e5m2, e2m3, e2m1, e3m2, e3m4), rounded once RNE (semantics §4.1); 715 on bf16 and on tf32. 2 = S32: required by i8 (F32 on i8 → 715), 715 on bf16. 3 → 715 on bf16. 0 and 3 on i8 → 715. c_format 2/3 on f16, tf32 and f8f6f4: NOT-EVALUATED. | CONFIRMED | `gen/sem2_result.json`, `gen/sem3_result.json`, `x_num2/e2_result.json` (`cfmt0_*`, `i8_cfmt0`, `i8_cfmt3`), `x_num2/e7_result.json` |
| 6 | — | Ignored on bf16. A 3-bit c_format in which code 5 aliases F32 is not excluded. | CONFIRMED (bf16) | `gen/sem2_result.json` |
| [7:10) | a_fmt | kind::f16: 0 = f16, 1 = bf16. kind::tf32: 2. kind::f8f6f4: 0 e4m3, 1 e5m2, **2 E3M4** (bias 3, subnormals; only 0x7f/0xff are NaN, exhaustive), 3 e2m3, 4 e3m2, 5 e2m1; 6/7 → 715 on A. kind::i8: 0 u8, 1 s8 (each sign combination 8192/8192; s8×s8 read as u8×u8 would match 0/8192). Controls swapping the 8-bit or fp6 codes match 0–1/8192. | CONFIRMED | `gen/sem3_result.json`, `x_blockscale/exp7.log`, `x_blockscale/an5c_e3m4.json` |
| [10:13) | b_fmt | Same codes as a_fmt. A and B may differ (A=e4m3, B=e2m1 exact). E3M4 on B: 254/256 codes, the misses being the 0x7f/0xff NaNs. Dense 6/7 on B: NOT-EVALUATED. | CONFIRMED | `gen/sem3_result.json`, `x_blockscale/exp7.log` |
| 13 | negate A | bf16, tf32, e4m3, e2m1: D = −AB. tf32, e4m3 and e2m1 were tested without C: 8192/8192 each, while the "negate ignored" model scores 128/128/140 (chiefly the two all-zero A rows). i8 → 715. | CONFIRMED | `gen/sem2_result.json`, `gen/sem3_result.json`, `x_num2/e2_result.json` (`neg10_*`) |
| 14 | negate B | bf16, tf32, e4m3, e2m1 honoured; tf32, e4m3 and e2m1 with the same scores (8192/8192 each vs "ignored" 128/128/140). Setting 13 and 14 together gives +AB (bf16, tf32, e4m3, e2m1). s8×s8 negate B → 715. f16 inputs, e5m2, e2m3, e3m2, e3m4 and u8: NOT-EVALUATED. Negate with C present: NOT-EVALUATED. | CONFIRMED | `gen/sem2_result.json`, `x_num2/e2_result.json` (`neg01_*`, `neg11_*`, `i8_negB`) |
| 15, 16 | A / B MN-major | See the per-kind table in 2.1 | CONFIRMED (per kind) | 2.1 |
| [17:23) | N>>3 | Sets the written column count exactly: 64 columns at N=64; N=256 sets bit 22 and writes 256 columns. N=0 → 715. | CONFIRMED | `gen/sem3_result.json`, `gen/sem4_result.json`, sem5 |
| 23 | — | Ignored on bf16. This refutes an M>>3 field starting at bit 23. | CONFIRMED (bf16) | `gen/sem2_result.json` |
| [24:29) | M>>4 | 4 (M=64) and 8 (M=128) are legal. 2 (M=32) → 715 without `.ws` and is legal with `.ws`. 3, 6, 7 and 16 (M=48/96/112/256) → 715 at cta_group::1. | CONFIRMED | `gen/sem2_result.json`, `gen/res_fmt_ws.json` |
| 29 | — | Ignored on bf16 non-ws | CONFIRMED (bf16) | `gen/sem2_result.json` |
| [30:32) | max_shift (`.ws`) | Upper bound on the zero-column-mask shift, s ≤ {0, 8, 16, 32}[max_shift], else 715. Boundaries s8/9, s16/17 and s32/33 were checked. M=32 with max_shift=3 → 715 even without a shift. On its own it changes neither values nor timing. Ignored on non-`.ws` (one value cell). Bits 30 and 31 are each ignored on bf16 non-ws. | CONFIRMED | `x_masks/exp2c_result.json`, `x_masks/res_exp4.json`, `gen/sem2_result.json` |

### 2.3 Instruction descriptor, block-scaled kinds

Kinds:
- **mxf8**: UTCQMMA+SF, f8f6f4 data, ue8m0 scales, K=32 (one block).
- **mxf4**: UTCOMMA 2X, e2m1, ue8m0, K=64 (2 blocks of 32).
- **nvf4**: UTCOMMA.4X, e2m1, ue4m3, K=64 (4 blocks of 16).
- **mx4x8**: UTCOMMA.4X with bit23=1 (ue8m0).

Field layout per `x_blockscale/bslib.py idesc_bsx`.

| bits | field | measured meaning | verdict | evidence |
|---|---|---|---|---|
| [0:2) | sparse selector | Only 0 is legal; 1–3 → 715 (mxf8, mxf4, nvf4 at M=128) | CONFIRMED | `x_sparse/expSEL.json` |
| 2 | sparse enable | Accepted SS and TS at M=128 with N ∈ {16,32,64,128,256} and value-exact (2.8, 2.9). mxf8 M128N64 SS costs 48→64 cy. M=64 → 715. | CONFIRMED | `gen/res_fmt_ss.json`, `gen/res_sp_ss.json`, `gen/res_sp_ts.json`, `x_sparse/expVAL4.json` |
| 3 | — | — | NOT-EVALUATED | — |
| [4:6) | b_sf_id | Selects the SFB byte (2.9). 1X: 0–3. 2X: 0 or 2; 1/3 → 715. 4X: 0 only; 1–3 → 715. Same rule on SS and TS. | CONFIRMED | `x_blockscale/an1_exp1.log`, `x_blockscale/exp7.log`, `x_blockscale/exp18.log` |
| 6 | — | — | NOT-EVALUATED | — |
| [7:10) | a_fmt | UTCQMMA+SF (mxf8f6f4): 0 e4m3, 1 e5m2, 2 E3M4, 3 e2m3, 4 e3m2, 5 e2m1; all 25 A×B pairs of {0,1,3,4,5} exact at 16384/16384; 6/7 → 715 on A and on B. UTCOMMA 2X: only 1 (e2m1) is legal; 0 and 2–7 → 715 on A and on B. UTCOMMA.4X: **0 = sign-magnitude int4** (0..7, −0..−7) on A and B, under ue4m3 and ue8m0; 1–7 read as E2M1 (2–7 tested only with ue4m3/nvf4). | CONFIRMED | `x_blockscale/exp5.log`, `x_blockscale/exp7.log`, `x_blockscale/exp8.log`, `x_blockscale/exp10.log` |
| [10:13) | b_fmt | Same codes and rules as a_fmt | CONFIRMED | same |
| 13, 14 | negate A/B | Honoured on all four kinds: −32/−64 for one bit set, + for both | CONFIRMED | `x_blockscale/exp8.log` |
| 15 | A MN-major | mxf8 works (2.1). mxf4 and nvf4 → 715 (none, 128B). | CONFIRMED | `x_desc2/exp10_result.json`, `x_desc2/exp10_mxf8_nan.json` |
| 16 | B MN-major | mxf8 B 64B works. mxf4/nvf4 B MN-major: NOT-EVALUATED. | CONFIRMED (mxf8) | `x_desc2/exp10_mxf8_nan.json` |
| [17:23) | N>>3 | See 2.4 | CONFIRMED | `x_blockscale/exp4.log` |
| 23 | scale format | 1 = ue8m0, 0 = ue4m3. bit23=0 → 715 on 1X (with e4m3, e2m3, e3m2 and e2m1 data) and on 2X. 4X accepts both; bit23=1 on 4X decodes ue8m0 (mx4x8: 32768/32768 ue8m0 vs 325–398 for ue4m3 models). | CONFIRMED | `x_blockscale/exp3.log`, `x_blockscale/exp8.log` |
| [24:29) | M>>4 | Only M=128 at cta_group::1. M=32, 64 and 256 → 715 for all 4 kinds. TS at M=64 also → 715 (mxf8, mxf4, nvf4 at N16/64/256, 9/9, round 3). | CONFIRMED | `x_blockscale/exp4.log`, `x_misc2/res_item2.json` (grp bs_ts_M64) |
| [29:31) | a_sf_id | Selects the SFA byte, with the same per-X legality as b_sf_id. mxf8: for sf_id 0..3, D[m,0] = 32·2^(code−127) reproduces all 128 rows. 2–4 rows per sf_id are non-finite by test design (codes 250–254 → inf, 0xFF = NaN). | CONFIRMED | `x_blockscale/an1_exp1.log`, `wf/semur_idesc_verified.md` (sem5) |
| 31 | k_size | **Ignored on B200.** D is bit-identical for all 4 kinds, K is unchanged (no K=96), there is no trap, and cy/MMA and single-MMA completion are identical. | CONFIRMED | `x_blockscale/an4_ksize.json`, `x_blockscale/exp4.log`, `x_blockscale/tm1.log` |

### 2.4 Legal shapes (idesc M/N fields; "legal" = runs without trap)

| form | M | N that ran | traps | evidence |
|---|---|---|---|---|
| cg1 dense SS, bf16 | 64 | 8..256 step 8 (32 values). Half-lane gate: bad 0 on all 32 (re-read). The pre-fix full-lane gate gave bad 18944 = 148·64·2 on every N, which is the layout (2.6). | — | `gen/res_bf16_ss.json`, `gen/run1/res_bf16_ss.json` |
| cg1 dense SS, bf16 | 128 | 16..256 step 16, plus 8, 24 and 40 | M=32 (non-ws), 48, 96, 112, 256; N=0 | `gen/res_bf16_ss.json`, `gen/res_fmt_ss.json`, `gen/sem2_result.json` |
| cg1 dense SS: f16, tf32, e4m3, s8, u8 | 64 | {8,16,24,32,48,64,96,128,192,256}, half-lane gate bad 0 (re-read) | — | `gen/res_fmt_ss.json` |
| (same kinds) | 128 | {16,32,48,64,96,128,192,256}; e4m3, mxf8 and nvf4 also 8, 24, 40 | — | `gen/res_fmt_ss.json` |
| cg1 dense SS: e5m2, e2m3, e3m2, e2m1 | 64, 128 | (64,16), (128,16), (128,64), (128,256) | — | `gen/res_fmt_ss.json` |
| cg1 dense TS: bf16, e4m3, s8, tf32 | 64, 128 | Same N sets as SS, bad 0. bf16 and nvf4 at M128 also N=8 and 24. Block-scaled TS (mxf8, mxf4, nvf4) runs at M=128 only; M=64 traps (round 3, below). | — | `gen/res_fmt_ts.json` (re-read) |
| cg1 dense TS, bf16 (round 3) | 64, 128 | Every multiple of 8 from 8 to 256 (32/32 at each M), bad 0 | — | `x_misc2/res_item2.json` (grp ts_step8, ts_step8_M64) |
| cg1 TS, e4m3 (dense) and nvf4 (block-scaled) (round 3) | 128 | Every multiple of 8 from 8 to 256 (32/32 each), bad 0 | — | `x_misc2/res_item2.json` (grp ts_step8) |
| cg1 dense, kind::i8 (s8, u8) (round 3) | 64, 128 | N%16 == 0 (rows above), plus N8 and N24. s8 i_ts M128: every N%16==0 from 16 to 256 plus N8 and N24 (18/18, bad 0). M=64 N8/N24: s8 and u8 SS, s8 TS. | Every N%16 == 8 with N ≥ 40 tried: i_ts s8 M128 N40..248 (14/14); i_ss s8 M128 N40/56/72/248; i_ss and i_ts s8 M64 N40/56/248; u8 i_ss/i_ts M128 N40/248 | `x_misc2/res_item2.json`, `x_misc2/res_item2b.json`, `gen/res_fmt_ss.json`, `gen/res_fmt_ts.json` |
| cg1, other kinds at N%16 == 8 with N ≥ 40 (round 3) | 128 | SS bf16 N56/72/248; SS e4m3, nvf4, mxf8 and TS mxf8, tf32 at N56/248 (13/13, bad 0; this gate checks columns 0 and N−1 only) | — | `x_misc2/res_item2b.json` |
| cg1 block-scaled TS (mxf8, mxf4, nvf4) (round 3) | 64 | — | N16/64/256 (9/9) | `x_misc2/res_item2.json` (grp bs_ts_M64) |
| cg1 `.ws` SS (round 3) | 32, 64, 128 | — | bf16 N ∈ {72,80,112,144,192,224} (18/18); e4m3 (qws_ss) and s8 (iws_ss) N ∈ {16,32,96} (18/18) | `x_misc2/res_item2.json` (grp ws_N, ws_kind_N) |
| cg1 `.ws` TS: bf16, e4m3 (qws_ts), s8 (iws_ts) (round 3) | 32, 64, 128 | bf16 N256 at M32/64/128 (76/76/138 cy, bad 0); e4m3 and s8 at {64,128,256} (18/18, bad 0) | bf16 M128 N80/192; e4m3/s8 M128 N32 | `x_misc2/res_item2.json` (grp hws_ts_256, hws_ts_N), `x_misc2/res_b3.json` |
| cg1 block-scaled SS (mxf8, mxf4, nvf4, mx4x8) | 128 | {8,16,24,32,40,48,56,72,104,120,136,200,248,256}: D==K on exactly 128·N cells, sentinel kept on the rest of 128×256. Also {16,32,48,64,96,128,192,256} in res_fmt_ss. | M=32, 64, 256; N=0 | `x_blockscale/exp4.log` (re-read), `gen/res_fmt_ss.json` |
| cg1 `.ws` SS: bf16, e4m3, s8 | 32, 64, 128 | {64,128,256}. With the gate at column N·M/128−1, all bad 0 and all 128 CTA-0 lanes correct (re-checked). | bf16 N ∈ {16,32,96} at all three M | `gen/res_fmt_ws.json`, `gen/raw_fmt_ws_0.json` |
| cg1 `.ws` TS (bf16) | 32, 64, 128 | {64,128}, bad 0 | — | `gen/res_fmt_ws.json` |
| cg1 sparse `.ws` | 32, 64, 128 | 64, 128 | N=256 for bf16, e4m3, s8. `res_sp_ws.json` is all-error only because its items (9 cells each) each contain an N=256 cell. | `gen/res_sp_wsiso.json`, `gen/sp_wsiso.log`, `gen/sp_ws.log` |
| cg1 sparse SS and TS: bf16, tf32, s8, e4m3 | 64, 128 | M=64: {8,16,32,64,128,256}; M=128: {16,32,64,128,256}. All bad 0 in the current files (re-read). | — | `gen/res_sp_ss.json`, `gen/res_sp_ts.json` |
| cg1 sparse SS: e5m2, e2m1 | 64, 128 | (64,16), (128,64), (128,256) | — | `gen/res_sp_ss.json` |
| cg1 sparse block-scaled SS and TS (mxf8, mxf4, nvf4) | 128 | {16,32,64,128,256}, bad 0 under uniform fill. The mxf4 TS (o2_ts) sparse semantics are NOT-EVALUATED. | M=64 | `gen/res_sp_ss.json`, `gen/res_sp_ts.json`, `x_sparse/expVAL4.json` |
| cg2 dense SS/TS | 128, 256 | Every multiple of 16 from 16 to 256 for SS bf16/nvf4 and TS bf16/nvf4; other kinds (e4m3, s8, mxf8, mxf4, f16, tf32, e5m2, e2m3, e3m2, e2m1, u8) at subsets. Gated on both ranks. | N%16==8 (SS 40/56, TS 8/24; old run SS 8/24); M=64; `UTCHMMA.2CTA.WS` at M=32/64/128/256. The control (bit 83 cleared) does not separate `.WS` from M-illegality at M=32/64. | `x_cg2b/res_legal_n.json`, `x_cg2b/res_legal_ts.json`, `x_cg2b/res_legal_m64.json`, `x_cg2b/res_legal_ws.json`, `x_cg2b/res_wsctl.json`, `x_cg2b/res_legal_kind.json`, `gen/res_cg2.json` |
| cg2 sparse | 128, 256 | bf16/e4m3/s8/tf32 SS and bf16 TS. Block-scaled sparse is legal at M=256 only. | block-scaled sparse at M=128 | `x_cg2b/res_legal_sp.json` |

Three points:
- The cg1 legal set includes N%16==8 at M=128, except kind::i8 at N ≥ 40, which traps at M64 and M128 (round 3). cta_group::2 rejects N%16==8, and N=72..248 with N%16==8 was not tried there.
- `.ws` legality among the N tried is exactly {64, 128, 256}.
- 20 multiples of 8 were never tried with `.ws`: 8, 24, 40, 48, 56, 88, 104, 120, 136, 152, 160, 168, 176, 184, 200, 208, 216, 232, 240 and 248. For those, "`.ws` N only {64,128,256}" is NOT-EVALUATED (`wf/gpu3_misc2_reviewed.md`).

### 2.5 TMEM address operands (32-bit: column = addr & 0xffff, lane = addr >> 16)

| operand | column rule | lane-field rule | evidence |
|---|---|---|---|
| D, SS/TS non-ws | **Must be even** (SS cells only; no TS cell offset the D column). +1 and +3 → 716. +2/+4/+6/+8/+16/+34 run (M=128 bf16 N=32, row map intact), as do +2 (M=64) and +100 (D exactly at cols 100..163; 100 ≡ 4 mod 32, so no 32-column alignment). | Offsets 1–15 (bits 16–19) → 716 at M=64 and M=128 (30 items). +16 (bit 20): at M=64 rows move to lane 32·(m//16)+16+m%16; at M=128 → 716. +48 behaves as +16 at M=64 and → 716 at M=128. +32 (bit 21), +64, +96, +128, +256 and +32768 (bits 22, 23, 24, 31) have no effect. +32 comes from sem2 only (row 0 and lane span recorded). For 128/256/32768 "ignored" and "wraps mod 128" are indistinguishable. | `x_desc2/exp3_result2.json`, `x_desc2/exp8_result.json`, `gen/sem2_result.json` |
| D footprint vs column 512 | Cols 240..271 and 448..511 run (cols ≥256 never dumped). 480..543 and 496..527 → 700. "Crossing 512" vs "start ≥ 480" is NOT-EVALUATED: no cell starts ≥464 and ends ≤511. | — | `x_desc2/exp12_result.json` |
| D, `.ws` | +2 runs at M=32 | +16 → 716 at M=32/64/128 (N=64). +32 and +64 have no effect; the ws law holds on every word. | `x_desc2/exp3_result2.json`, `x_desc2/exp8_result.json` |
| TS-A, non-ws | **Multiple of 4.** bf16: +1/+2/+3/+6 → 716, +4 runs. tf32/e4m3/nvf4: +2 → 716; +4 and +8 run with the layout shifted. u8 and mxf8: only +4 was run, so the trap side is NOT-EVALUATED. | +1 → 716. +32 and +64 have no effect; A is always read from the D lane. At M=64, A lane bit 4 must equal D lane bit 4: a0/d16, a32/d16 and a16/d0 → 716; a48/d16, a16/d48 and a16/d16 run. At M=128, a+16/d+16 → 716. | `x_desc2/exp3_result2.json`, `x_desc2/exp8_result.json`, `x_desc2/exp12_result.json` |
| TS-A, `.ws` | — | +16 on D or on A → 716. +32 on D or on A has no effect. Only hws_ts M128 N64 was run. | `x_desc2/exp14_ws_result.json` |
| SFA / SFB | Odd (+1/+3/+5) → 716. +2/+4/+8 (and +16 for ue8m0) are used as given, with no rounding. +32 (all kinds) and +16 (nvf4) cannot be told from "ignored" because the code pattern repeats. | Lane 1 and 16 (SFA and SFB) and lane 31 (SFA) → 716. Lane 32/64/96 is ignored. | `x_blockscale/an2_addr.json` (re-read) |
| SF footprint | SFA@508 (4 columns) and SFB@504 (N=256, 8 columns) are legal. SFA@510/512/600 and SFB@508/512 → 700, so SF column bit 9 is not ignored. A footprint past the 256-column allocation but inside 512 (SFA 254/256/384, SFB 256/300) does not trap, and the bytes read as 0x00 in one run (D = 0x02800000 mxf8, 0x03000000 mx4x8). Forced vs stale zero: NOT-EVALUATED. | — | `x_blockscale/an2_addr.json`, `x_blockscale/exp18.log`, `x_blockscale/an18_unalloc.json` |
| sparse metadata | Column 257 → 716 (bf16 and e4m3; the only odd column tried). Column 258 is used exactly. Selector 1 reads meta+1 (16-bit kinds). | Lane 32 (bit 21) is ignored at M=128 | `x_sparse/coll4.log` (16 errors per kind) and `x_sparse/verdicts.json` (dumps `expL3ref_*_m257_*.pkl` not committed); `x_sparse/expL3_*_m258_*.json`, `x_sparse/expL3_*_m2097408_*.json` |
| LDTM / STTM taddr (UR + SASS immediate) | 32x32b .x1/.x2 and 16dp32bit_t0_t15/_t16_t31 .x1 run at any column (offsets 1/2/3/4/8, values at the exact offset). 16x64b, 16x128b, 16x256b and every PACK16BIT/EXPAND16BIT form tested need an even column: odd offsets give 716 (16 of the 80 column-offset cells in `x_tmcp2/chk_sv_align.json`, plus 32x32b.x2.PACK and the half-warp PACK forms at +1 in `x_tmcp2/chk_sv_align2.json`). 16x128b/16x256b need only even alignment (exact at column 2). 32x32b.x2 at column 510 runs (LD value-checked; the ST target lies outside the dump). The immediate is added with 32-bit wraparound (base column 16: +1 gives column 17, −1 column 15, +0x100 column 272 for LD). | Relative to the warp's quadrant. 32x32b: +1 and +16 give 716 (+1 also on 16x64b). 16-lane forms: +16 runs and selects lanes 16–31 of the quadrant; +8 gives 716 (tested on 16x64b and 16x128b). +32 and +64 (tested on 32x32b and 16x64b) and the immediates ±32 and 0x80000000 (32x32b.x1) are ignored: data stays in the warp's own quadrant (4 warps, unique fill). Immediate lane ±1 → 716. | `x_tmcp2/res_sv_align.json`, `x_tmcp2/res_sv_align2.json`, `x_tmcp2/res_sv_edit.json`, `x_tmcp2/chk_sv_*.json` |
| UTCCP taddr immediate | 128x128b at base column 8: +4 lands at columns 12–15, −4 at columns 4–7. | Lane +1 gives 716. Lane ±32, +64 and 0x80000000 are ignored (bit-identical to imm 0). | `x_tmcp2/res_cpi.json` |

**Not tested here.**
- D column bits ≥9: no D start ≥512 was tried.
- Any TMEM address offset under cta_group::2.
- D column alignment with c_format=0 and for sparse or block-scaled kinds.
- TS-A lane offsets for tf32, 8-bit and block-scaled kinds.

### 2.6 D layouts in TMEM (D[m][n] → lane, column; d = D base column)

| form | mapping | footprint per CTA | verdict | evidence |
|---|---|---|---|---|
| cg1 M=128 (SS/TS, F32/S32) | lane m, column d+n, one 32-bit element per column | 128 lanes × N | CONFIRMED. sem3/sem4 dumps are exactly lanes 0..127 × cols 0..63, with values matching for bf16, f16, tf32, f8f6f4 and i8. The tag map gives row m → lane m on all 4096 words. | `gen/sem3_result.json`, `gen/sem4_result.json`, `x_desc2/exp3_result2.json` |
| cg1 M=128, c_format=0 (F16) | lane m, column n. The f16 is in bits [0:16) and bits [16:32) are written 0. **Not** packed two per column. | 128 × N | CONFIRMED on SS: the low halves match on 128×64 cells and every high half is 0. The scale immediate at s=15 also gives 0x4c06 in the low half with 0 above. This corrects sem3's printed "f16 pairs packed … match=False", which tested the packing hypothesis. x_num2 extends this row to TS, to f8f6f4 inputs and to C. **TS:** the 3 F16-accumulator TS cases (`f16acc_ties_f16in`, `c_small_f16acc`, `gridF_f16acc_e5m2`) equal SS bit for bit (`x_num2/extra_result.json`, `ts_vs_ss`); A was also present in smem, so they do not show that A was read from TMEM. **f8f6f4 SS:** the c_format 0 cells for e4m3, e5m2, e2m3, e3m2, e3m4 and e2m1 score 8192/8192 under the F16 model (`x_num2/e2_result.json`, `x_num2/e7_result.json`). **C:** the F16 accumulator reads C from the low 16 bits only. Rows whose initial high half is 0xabcd score 4096/4096. Reading C from the high half scores 18 (reviewer, `wf/gpu3_num2_reviewed.md`); ignoring C scores 18. **High half:** written 0 in 8192/8192 cells (`x_num2/extra_result.json`, `f16acc_C_high_half`). | `gen/sem3_result.json` (`f16 in f16 acc (cfmt0)`), `x_scaled/p1a_h_result.json`, `x_num2/extra_result.json` |
| cg1 M=64 (SS, TS, sparse) | lane 32·(m//16) + m%16, column d+n | Lanes L%32<16 (0–15, 32–47, 64–79, 96–111) × N; other lanes untouched | CONFIRMED. The full SS row map comes from address tags: all 64 rows found, 2048 words, other lanes keep the sentinel. TS gives the exact lane mask. The current CTA-0 gate dumps (re-checked with the verifier's decoder) show the good lanes are exactly {L%32<16} for: bf16 SS (32/32 N); f16/tf32/e4m3/s8 SS (10 N each); e5m2/e2m3/e3m2/e2m1 SS N=16; u8 SS N≥96; TS bf16/e4m3/s8/tf32 (10 N each); sparse bf16/tf32/e4m3/s8 SS and TS (6 N each); and sparse e5m2/e2m1 SS N=16. In the sparse cells the other lanes read 0. Sparse M=64 equals dense. Lane masks (2.10) use the same physical lanes. | `x_desc2/exp3_result2.json`, `gen/sem4_result.json`, `gen/raw_bf16_ss.json`, `gen/raw_fmt_ss_0.json`, `gen/raw_fmt_ts_0.json`, `gen/raw_sp_ss_0.json`, `gen/raw_sp_ts_0.json`, `x_sparse/expTS.json`, `x_masks/exp1_result.json` |
| cg1 `.ws` M=128/64/32 | With C = N·M/128: lane m + M·⌊n/C⌋, column n mod C. M=64 gives lane m+64·⌊n/(N/2)⌋, col n mod N/2. M=32 gives lane m+32·⌊n/(N/4)⌋, col n mod N/4. | 128 lanes × C | CONFIRMED on every word, with exactly M·N cells written and the sentinel elsewhere. Cells: unique-value sem5 M=32/64 N=64/128/256 and M=128 N=128/256; random-data sem4 M=32/64/128 N=64. Sparse `.ws` equals dense (bf16, e4m3 qws, u8 iws; 12/12). | `gen/sem4_result.json`, sem5 (`wf/semur_idesc_verified.md`), `x_sparse/expWS.json`, `x_sparse/expX1.json` |
| cg1 block-scaled M=128 | lane m, column n (assumed by the SF analyses) | 128 × N (D==K on 128·N cells; sentinel kept elsewhere for N=8..256) | Footprint CONFIRMED. The element map is NOT-EVALUATED: fills were uniform. | `x_blockscale/exp4.log`, sem5 |
| cg2 M=256 (dense = sparse) | CTA ⌊m/128⌋, lane m%128, column n | 128 × N on both ranks | CONFIRMED with values (dense and sparse bf16, N=64/128; probes (0,0)…(255,127)). The x_cg2b two-rank gate with W=N passes on every gated M=256 cell: 64 in res_grid (74 clusters), plus grid2 24, ts4 24, legal_kind 14, legal_n 16, layout 25 and wsctl 2. | `x_sparse/exp2C.json`, `x_cg2b/res_grid.json`, `res_grid2.json`, `res_ts4.json`, `res_legal_kind.json`, `res_legal_n.json`, `res_layout.json`, `res_wsctl.json` |
| cg2 M=128, dense | CTA ⌊m/64⌋, lane 64·⌊n/(N/2)⌋ + m%64, column n mod N/2 (the `.ws` M=64 pattern per CTA) | 128 × N/2 on both ranks | CONFIRMED, e.g. (64,0) → CTA1 lane 0, and (0,32) at N=64 → CTA0 lane 64 col 0. All gated cg2 M128 dense cells use W=N/2 and pass: grid 64, grid2 24, ts4 24, legal_kind 14, legal_n 16, layout 15, wsctl 4. | `x_sparse/exp2C.json` (re-read), `x_cg2b/res_grid.json`, `res_grid2.json`, `res_ts4.json`, `res_legal_kind.json`, `res_legal_n.json`, `res_layout.json`, `res_wsctl.json` |
| cg2 M=128, sparse | CTA ⌊m/64⌋, lane 32·((m%64)//16) + (m%64)%16, column n (the M=64 pattern per CTA) | Lanes L%32<16 × N | CONFIRMED (bf16/e4m3/s8/tf32 SS, bf16 TS gated) | `x_sparse/exp2C.json`, `x_cg2b/res_legal_sp.json` |

**Cross-checks of the layouts.**
- **Operand split at cta_group::2.** CTA r holds A rows [rM/2, (r+1)M/2) and B rows [rN/2, (r+1)N/2) (`x_sparse/exp2C.json`).
- **Timing gate and stale D.** The timing gate can pass on D left by an earlier cfg with the same nmma.
  - The pre-fix gate checked `.ws` cells at column N−1. This is in the first run, `gen/run1/res_fmt_ws.json`, and in the commit-6452bd15 replication, now `gen/run2/res_fmt_ws.json`; their gate values are identical. M32 and M64 cells failed (bad 18944), except hws/qws/iws_ss M64N64, which passed on stale D: col 63 had been written by the preceding M32N256 cfg.
  - The fix in `gen/kinds.py` checks column N·M/128−1 (`.ws`) and uses the half-lane gate for non-ws M=64. The current files pass (re-checked).
  - The stale-D effect remains visible in the current `gen/raw_fmt_ss_0.json`: u8 M64 N8–N64 has all 128 lanes equal to the gate value, because lanes with L%32≥16 hold s8 M128 values from the same item. The half-lane gate masks this.
  - So a grouped res cell proves only "no trap" unless both checked columns lie inside the cfg's written region.

### 2.7 TS-A operand layout per kind (A row m sits in the D lane of row m; a = A base column)

| kind | A[m,k] location | verdict | evidence |
|---|---|---|---|
| 16-bit (tested bf16) | column a + k//2; even k in bits [0:16), odd k in bits [16:32) | CONFIRMED at M=128 and M=64 (the swapped-half rival has 8024 bad). At M=64, lanes with L%32≥16 were filled with +inf, are not read, and D stays finite and exact. | `gen/sem4_result.json`, `x_desc2/exp3_result2.json` |
| tf32 | column a + k | CONFIRMED: 1024/1024 at M128, 512/512 at M64 | `x_desc2/exp5_result.json` |
| e4m3, u8, mxf8 | column a + k//4, byte k%4 (little-endian) | CONFIRMED: 4096/4096 at M128 and 2048/2048 at M64 (mxf8 M128 only) | `x_desc2/exp5_result.json` |
| e3m2 and e2m3 (f8f6f4); e3m2 (mxf8f6f4) | One element per byte (column a + k//4, byte k%4). The value comes from the low 6 bits; bits 6–7 are ignored. | CONFIRMED: 4096/4096 (packed rival 197, chunk16 rival 324) | `x_desc2/exp5_result.json`, `x_desc2/exp12_result.json` |
| e2m1 (f8f6f4 and mxf8f6f4) | One element per byte, **decoded as E2M3 from the low 6 bits**: the e2m1 code belongs in bits [2:6), and bits [0:2) are read | CONFIRMED: 4096/4096 (M128), 2048/2048 (M64). Rival "bits[2:6), low bits ignored" 993; low-nibble rival 136. | `x_desc2/exp5_fp4ts_result.json` |
| mxf4, nvf4 | 8 nibbles per 32-bit column; column a + k//8, nibble k%8; K=64 in 8 columns | CONFIRMED 8192/8192 (chunk16 rival 2501, chunk32B 4368). Nibble order is relative to smem B; absolute order NOT-EVALUATED. | `x_desc2/exp5_result.json` |
| sparse TS (bf16, tf32, e4m3, mxf8, nvf4, u8) | Compressed A (32 B per row) in 8 consecutive columns at the D lane, little-endian; M=64 TS tested for bf16/tf32/e4m3/u8 | CONFIRMED (bit-exact gather-GEMM) | `x_sparse/expVAL.json`, `x_sparse/expVAL4.json`, `x_sparse/expX1.json` (u8 i_ts M128/M64), `x_sparse/expTS.json` (tf32 M64 TS) |
| `.ws` TS (dense and sparse) | Lane block b reads its own copy of A at lane M·b + m, so A must be replicated in every lane block (garbage-copy fingerprinting) | CONFIRMED | `x_sparse/expX2.json`, `x_sparse/expVAL4.json`, `x_desc2/exp14_ws_result.json` |

TS-A alignment and lane rules are in 2.5. TS-A for s8 and f16-format A is NOT-EVALUATED. x_num2's f16-input TS cases equal SS bit for bit (`x_num2/extra_result.json`), but A was also present in smem, so they do not settle it (`wf/gpu3_num2_reviewed.md`). `.ASHIFT` rewrites the TS-A tile after the read; see the semantics section (`wf/gpu_scaled_reviewed.md`).

### 2.8 Sparse metadata (4th MMA operand, `tmem[URx]`)

**Nibble code.**
- There is one 4-bit nibble per K group.
- The first kept item is idx0 = min(bits[1:0], 2); the second is idx1 = max(bits[3:2], 1).
- No code traps and none is zeroed. Repeated indices (codes 1, 5, a, b) gather the same B element twice. Code (2,1) is used as given.
- Exact for all 16 codes × 8 kinds (`x_sparse/expA_*.json`). The clamp also predicts random garbage codes (`x_sparse/expVAL3.json`, `x_sparse/exp2C.json`).

| kind | logical group | index unit | sparsity | K per MMA (A holds K/2) | compressed j feeding group g |
|---|---|---|---|---|---|
| f16, bf16 | 4 | element | 2:4 | 32 | 2g, 2g+1 |
| tf32 | 2 elements = 4 16-bit halves | half | 1:2 | 16 | g |
| e4m3, e5m2, fp6/fp4 (chunk16), u8, s8, mxf8 | 4 | element (not pairs) | 2:4 | 64 | 2g, 2g+1 |
| mxf4, nvf4 | 8 | pair of fp4 | 4:8 pair-wise | 128 | 4g..4g+3 |

**tf32.**
- value = tf32trunc((H[idx1]<<16) | H[idx0]), with H = [lo(el0), hi(el0), lo(el1), hi(el1)]. Bit-exact for 16/16 codes (`x_sparse/expTF.json` with `x_sparse/expA_*.json`).
- Exactly safe codes: 0x0 and 0x4 (el0); 0xE and 0xF (el1). Other codes splice halves, e.g. code 8 gives lo(el0) | lo(el1)<<16.

**TMEM layout** (meta = metadata base column; sel = idesc[1:0]):

| kinds | shape | (row m, group g) → column, lane, nibble | evidence |
|---|---|---|---|
| 16-bit (f16, bf16, tf32) | M=128 | column meta+sel; lane (m&~15) \| (m&7) \| ((g/4)<<3); nibble 4·((m>>3)&1) + g%4. Construction: word(L) = (W[L&~8] >> 16h & 0xffff) \| ((W[L\|8] >> 16h & 0xffff) << 16), with h = (L>>3)&1 and W[m] = the natural 8-nibble word of row m. | `x_sparse/expL2_*.json`, `x_sparse/expL3_*.json`, `x_sparse/expB_*.json`, `x_sparse/expVAL.json` |
| 8-bit, fp4 | M=128 | column meta + g/8; lane m; nibble g%8 (so 2 columns) | same |
| 16-bit / 8-bit | M=64 | Same laws applied to the D lane dl = 32·(m/16) + m%16; lanes 16–31 of each quadrant are unused | `x_sparse/expL3_*.json`, `x_sparse/expVAL.json`, `x_sparse/expVAL2.json` |
| `.ws` M=32/64/128 | nb = 4/2/1 lane blocks | Lane block b computes D columns [b·N/nb, (b+1)·N/nb) and reads its own copy at lane M·b + (16-bit law on m, or m for 8-bit). Replication is required. | `x_sparse/expL3_*ws*.json`, `x_sparse/expVAL3.json`, `x_sparse/expVAL4.json` |
| cg2 M=256 | — | Each CTA applies the M=128 law to m%128 in its own TMEM | `x_sparse/exp2C.json` |
| cg2 M=128 | — | Each CTA applies the M=64 law to m%64. The M=128 law misses 6014/6037 of 8192 for bf16/e4m3. | `x_sparse/exp2C2.json` (re-read) |

**End-to-end checks.**
- `x_sparse/expVAL.json`: 36/36 cells exact, 389,120 values, 0 mismatches, 0 stray writes in cols 0–255 (re-counted). Coverage: 8 kinds at M=128; bf16/tf32/e4m3/u8 at M=64; selector 1 for bf16/f16/tf32 at M=128 and M=64; TS for 5 kinds; N=256 for bf16/e4m3/nvf4.
- Also exact:
  - `x_sparse/expVAL2.json`: sub-byte, 8/8.
  - `x_sparse/expVAL4.json`: e5m2, s8, 8-bit `.ws`, selector 1 with bf16 `.ws` (M32/M64 N128), and 2 accumulating MMAs (= 2×ref).
  - `x_sparse/expSWZ.json`: 128B swizzle.
  - `x_sparse/expMN.json`: MN-major, the dense MN law with K → K/2.
  - `x_sparse/exp2C3.json`: selector 1 with cg2 (bf16 M=256 and M=128, 0 mismatches). e4m3 sel=1 at cg2 M=256 → 715.
- **SS A operand.** 32 B per row per MMA for every kind; dense K-major law (tested at LBO 128 / SBO 256).

**tf32 gate failure (the open item in `wf/semur_idesc_verified.md`) explained.**
- **The symptom, pre-fix.** Every tf32 sparse cell had bad 18944 (M128) or 9472 (M64), in SS and TS. Sources: `gen/run1/res_sp_ss.json` and `gen/run1/res_sp_ts.json`, re-read; `gen/run2/` holds identical values; `gen/res_sp_probe.json` (not rerun) gives 18944.
  - The semur verifier saw, in the then-current per-lane CTA-0 dumps, that lanes L%16≥8 read 8670 = 6·1445 instead of 11560 = 8·1445 at both checked columns.
  - Those `gen/raw_sp_{ss,ts}_0.json` files have since been overwritten by the post-fix rerun. Re-checked: they now hold 0 words equal to 8670 and 5304 equal to 11560.
- **The cause.** `gen/sw_sp.py` placed the metadata at column 448, which held the fill 0x3f800000.
  - Rows with (m/8) odd read the upper nibbles 0, 8, f, 3.
  - Code 8 selects halves (0,2), which is 0 for tf32 1.0 data, and it feeds groups g and g+4. Hence 6 instead of 8 per MMA.
- **Reproduced** in the semantics instrument (`x_sparse/expT.json`): value counts {6: 4096, 8: 4096}, with the 6-rows exactly those where (m/8) is odd; the bf16 control is 16.0 everywhere. `x_sparse/expGATE.json` holds only a summary, because its raw per-lane results were not saved.
- **Fix.** META=256 is in `gen/sw_sp.py`. The current `gen/res_sp_ss.json` and `gen/res_sp_ts.json` show tf32 bad = 0 at every M and N (re-read).
- **Caveat.** Column 256 holds code 0 only for unscaled kinds. It holds 0x7f7f7f7f (codes f/7) for mxf8/mxf4 and 0x38383838 (codes 8/3) for nvf4 (`gen/kinds.py`), and it is also the SFA column in that cfg.
  - The `gen/sw_sp.py` comment reads "column 256 = fill_sf (0 for unscaled kinds -> code 0 = valid for every kind incl. tf32 halves)" and does not mention the block-scaled fills.
  - The block-scaled gates pass only because uniform fills make D independent of the indices.

### 2.9 Block-scale factors (SFA = `tmem[UDV3.x]`, SFB = `tmem[UDV3.y]`)

| item | law | verdict | evidence |
|---|---|---|---|
| SFA location | Scale j of row m is at TMEM lane m, column sfa + m/32, byte j. Footprint: 4 columns at M=128. | CONFIRMED bit-exact (cb and lane codes; 128/128 per A test) | `x_blockscale/an1_exp1.log` |
| SFB location | Scale j of column n, as read by D row m, is at lane 32·(m/32) + n%32, column sfb + n/32, byte j. Each 32-lane sub-partition reads its own copy (4× replication). Footprint: ceil(N/32) columns. | CONFIRMED (1024/1024 per B test) | `x_blockscale/an1_exp1.log` |
| byte selection | 1X (mxf8, K=32): byte = sf_id (0–3), with column and lane unchanged, including fp6/fp4 data. 2X (mxf4, 2 blocks): block j uses byte sf_id + j, with sf_id ∈ {0,2}. 4X (nvf4, mx4x8, 4 blocks of 16): bytes 0–3, sf_id 0 only. | CONFIRMED (8192 A cells and 32768 B cells exact; each illegal (kind, operand, sf_id) → 715) | `x_blockscale/an1_exp1.log`, `x_blockscale/exp5.log` |
| TS forms | 1X: column and byte verified; the TS lane law is NOT-EVALUATED (cb pattern only). 2X TS: only the byte set is verified. 4X TS: only the sum of the 4 bytes is verified. | CONFIRMED (as scoped) | `x_blockscale/exp7.log`, `x_blockscale/exp18.log` |
| under sparsity | Same layout and number of scales per MMA as dense, but each scale covers 2× the logical K. SFA: lane m, column sfa + m/32, byte j/B, where j is the compressed position and B = 32 (mx) or 16 (nv). SFB: lane 32·(m/32) + n%32, column sfb + n/32, byte k/(2B). The logical-k rival fails. | CONFIRMED: 54 runs, 884,736 cells exact; reviewer subset 102,400/102,400 | `x_sparse/expSF2.json` |
| code formats | ue8m0 (bit23=1) and ue4m3 (bit23=0, 4X only). The ue4m3 sign bit is ignored: 0x80 = 0, 0xb8 = 1.0. 0x7f/0xff → NaN. Full arithmetic is in the semantics section. | CONFIRMED | `x_blockscale/exp3.log`, `x_blockscale/an3_special.json` |

Addressing and footprint rules are in 2.5. The block-scaled mxf8 under `.ASHIFT` and the scale immediate were run only with uniform scale factors and no SF dump (`wf/gpu_scaled_reviewed.md`); any effect on SF selection is NOT-EVALUATED.

### 2.10 Disable-output-lane operand (non-`.ws`)

ptxas lowers cg1 `{dl0..dl3}` → `UR20..23` (operand UR20) and cg2 8 words → `UR8..15` (operand UR8) (`wf/gpu_masks_reviewed.md` R0).

| item | law | verdict | evidence |
|---|---|---|---|
| URs read, cg1 | 4. Words 4–7 all ones disable nothing. Words 1<<k disable lanes 0, 33, 66 and 99. | CONFIRMED | `x_masks/exp1_result.json` |
| base, cg1 | Must be 4-aligned. UR0 and UR4 work (UR4 reads UR4..7). UR1, UR2 and UR6 → 715; only these three misaligned bases were tried. | CONFIRMED | `x_masks/exp1_result.json`, `x_masks/exp9_result.json` |
| bit map | Bit i of UR[base+j] = physical TMEM lane 32j+i. Holds for 10 single-bit, 4 full-word and 4 random cells, with no partial lanes; also TS, i8 and e4m3. At M=64 it is the physical lane (rows at 32·(m//16)+m%16); the row-index hypothesis fails on all 3 M64 cells. | CONFIRMED | `x_masks/exp1_result.json` |
| disabled lanes | Keep their old D. In `!acc` cells disabled lanes still hold the sentinel, not 0. Columns ≥ N are untouched (N=64 cells). | CONFIRMED | `x_masks/exp1_result.json` |
| cg2 | 8 URs. Words 0–3 map to rank 0 (the issuer in every test), lanes 32j+i; words 4–7 map to rank 1. Holds at M=256 and M=128. A UR4 base → 715, which is the only evidence for 8-alignment. | CONFIRMED | `x_masks/exp10_result.json` |
| `.sp` forms, block-scaled | — | NOT-EVALUATED | — |

### 2.11 `.ws` zero-column-mask descriptor (64-bit, `UR34` pair in ptxas output)

| bits | field (PTX name) | measured meaning | verdict | evidence |
|---|---|---|---|---|
| [0:32) | sc0..sc3, 8 bits each | Start count of sub-mask i: the first run is shortened to max(L_first − sc_i, 1). It is not a plain skip of sc_i bits (`sc5_M128`, `sc5fs1_M128` differ from the naive model). Tested only for (skip,use) = (2,3) and (1,2). | CONFIRMED | `x_masks/exp2_result.json`, `x_masks/exp2c_result.json` |
| [32:36) | fs0..fs3 | First value (0 = use B, 1 = zero) of sub-mask i; runs alternate from it | CONFIRMED | `x_masks/zc_model_check.json` |
| [36:39) | reserved | Bit 36 alone, with Non-Zero=0 and no shift: no trap, no change. Bits 37–38, and bit 36 with Non-Zero=1: NOT-EVALUATED. | NOT-EVALUATED (beyond that cell) | `x_masks/exp2_result.json` (`resv36_M128`) |
| 39 | Non-Zero Mask | 0 gives an all-zero mask whatever the other fields (`nz0_fields`: sc0=3, fs0=1, skip 2, use 3 → mask 0). It is not a raw bitmask. | CONFIRMED | `x_masks/zc_model_check.json` |
| [40:48) | "Skip Span" | **Runs of 1 (B column zeroed) last field+1 columns** | CONFIRMED (the PTX field text has skip/use swapped; the PTX examples agree with silicon) | `x_masks/zc_model_check.json`, `x_masks/ptx_excerpt_zcmask.txt` |
| [48:56) | "Use Span" | **Runs of 0 (B column used) last field+1 columns** | CONFIRMED | same |
| [56:62) | Column Shift | Output column n reads B column n+s at every M (cells S+1, +2, +5, +8, +9, +16, +17, +32). Legal only if s ≤ {0,8,16,32}[idesc max_shift] (2.2). | CONFIRMED | `x_masks/exp2_result.json`, `x_masks/exp2c_result.json` |

- **Sub-masks by M.**
  - M=128: one sub-mask over N columns; sc1–3 and fs1–3 are ignored.
  - M=64: mask0 covers [0,N/2) and mask1 [N/2,N).
  - M=32: four quarters.
- **Mask indexing.** The mask bit indexes the output column, after the shift.
- **Effect of a zeroed column.** It contributes 0: D=0 under `!acc`; D is unchanged under acc.
- **Model check.** Model2 matches 55/55 cells (re-counted, `x_masks/zc_model_check.json`).
- **Operand.** 2 URs; junk in words 2–3 has no effect. The base must be even: UR1 and UR3 → 715; UR0, UR2 and UR6 work.
- **Other forms.** Works on TS `.ws`. On a B_REUSE MMA the mask applies at the reusing MMA, and the collector stores the unmasked B.
- Evidence: `x_masks/exp2_result.json`, `x_masks/exp8_result.json`, `x_masks/exp9_result.json`.

### 2.12 Law misses and corrections in this scope

| law / claim | status | evidence |
|---|---|---|
| `prior/digest.md` R1: smem-desc [46:49) "must be 0b001", [53:61) "must be 0xB0" | REFUTED as a B200 hardware requirement (version 0 works; each bit alone has no effect; 72 one-operand cells). Not refuted as a PTX contract. | `gen/sem2_result.json`, `x_desc2/exp4_result.json` |
| E0038 law 2: "idesc 0x04020010 (f16 M64 N8) hangs; invalid idesc hangs without fault" | REFUTED. It runs at 23 cy with gate bad 0, and fresh values sit exactly on lanes L%32<16. Every invalid idesc tested faults with 715. | `gen/res_fmt_ss.json` (`h_ss f16 64 8`), `gen/raw_fmt_ss_0.json` |
| "N must be a multiple of 16 at M=128" | REFUTED for cta_group::1 (2.4), except for kind::i8 (s8, u8). For i8, every N%16==8 with N ≥ 40 tried traps 715, at M=64 as well; N8 and N24 run. The rule holds for cta_group::2. | `gen/res_bf16_ss.json`, `x_blockscale/exp4.log`, `x_cg2b/res_legal_n.json`, `x_misc2/res_item2.json`, `x_misc2/res_item2b.json` |
| PTX zero-column-mask field text (Skip Span = used−1, Use Span = zeroed−1) | Contradicted by silicon and by PTX's own examples | `x_masks/zc_model_check.json` |
| semur analyst: "+896 start works" | Wrong: honoured only by retrodiction; every +896 cell failed because B carried bo=7 | `wf/semur_sdesc_verified.md` |
| semur analyst: "B base_off confound explains the base_off failures"; "'ignore' rival misses 21" | Wrong for 7 of 11 cells (A swizzled absolute while A carried bo≠0); the ignore rival misses 18, not 21 | `wf/semur_sdesc_verified.md` |
| semur analyst: tf32 sparse "col N−1 wrong on every lane" | Wrong: lanes L%16≥8 are wrong at both columns; root cause in 2.8 | `wf/semur_idesc_verified.md`, `x_sparse/expT.json` |
| semur analyst: "bf16 M64 passes the half-lane gate in res_fmt_ss.json"; "res_sp_ws 12 cells per item"; "M=128 lane offsets NOT-EVALUATED" | Wrong (no such cell, only TS; 9 per item; +32 was evaluated) | `wf/semur_idesc_verified.md` |
| semur (verified): M=64 row order and MN-major LBO role "UNSUPPORTED" | Now CONFIRMED by x_desc2 tag maps | `x_desc2/exp3_result2.json`, `x_desc2/exp2_result.json` |
| gen/sem3 printout "f16 pairs packed … match=False" | Tested the packed-pair hypothesis; the actual layout is one f16 per column (2.6) | `gen/sem3_result.json` |
| x_desc2 agent: 379 items / ~20 devices; "64B bo 0..7 at all starts"; TS-A column rule "tested for u8/mxf8"; "crossing 512 → 700"; "fp4 nibble LSB-first"; per-cell "start-relative rival 0" | Corrected: 391 items / 21 devices; bo 0..7 only at start 0; u8/mxf8 only +4; start ≥480 not excluded (evidence is exp12, not exp8); nibble order unobservable; start-relative is excluded only by the two families together | `wf/gpu2_desc2_reviewed.md`, `wf/gpu2_desc2.json` (review) |
| x_desc2 `exp9_8_result.json` u8 MN mode-1 "4096/4096"; mxf8 MN "4096/4096" | Zero/address-0 collision (D was all 0); NaN==NaN counted as matches (non-NaN exact 3168/3104/1632) | `wf/gpu2_desc2.json` (review) |
| x_sparse agent: "fill_sf=0, column 256 holds code 0 for every kind"; "selector ≥1 illegal also with .2CTA"; even-column explanation of selector legality; "sw_sp.py fix not applied" | Wrong / not established: see 2.8. Only e4m3 sel=1 at M=256 was tested at cg2. The explanation was never tested. The fix is applied (tf32 bad=0). | `wf/gpu_sparse_reviewed.md` |
| x_blockscale agent: SF offsets "+16/+32 used as given" | Only +2/+4/+8 (and +16 ue8m0) discriminate | `wf/gpu_blockscale_reviewed.md` |
| x_masks agent: "reserved bits 36–38 ignored" | Only bit 36 with Non-Zero=0 was tested | `wf/gpu_masks_reviewed.md` |
| `wf/semur_idesc_verified.md` gate numbers (bf16 M64 bad 18944; `.ws` M64N64 stale pass; tf32 sparse 18944/9472; "bf16 M64 SS never run with the half-lane gate") | These describe the pre-fix gen files, verified at 08:52. Those are commit 6452bd15's `gen/res_*.json`, now kept as `gen/run2/`; the earlier first run in `gen/run1/` has identical gate values. Commit 6cff87ce reran `gen/res_{bf16_ss,fmt_ss,fmt_ws,sp_ss,sp_ts,sp_wsiso}.json` and their `raw_*` files with the gate and expect fixes; they show bad 0 with the same lane-set evidence (2.6). `gen/res_fmt_ts.json` (bad 0 before and after), `gen/res_sp_probe.json` (still tf32 18944) and `gen/res_cg2.json` were not rerun. | `gen/run1/res_bf16_ss.json`, `gen/run2/res_bf16_ss.json`, `gen/run1/res_fmt_ws.json`, `gen/run2/res_fmt_ws.json`, `gen/run1/res_sp_ss.json`, `gen/res_bf16_ss.json` (re-read) |
| `gen/res_cg2.json` value gate (bad 107818 on all 128 non-error cells) | Uninterpretable. Superseded by the x_cg2b two-rank gate and the 2.6 layouts. | `wf/semur_idesc_verified.md`, `x_cg2b/res_grid.json` |

### 2.13 NOT-EVALUATED in this scope

**Smem descriptor.**
- LBO >32768 B; SBO >6144 B.
- K-major swizzled LBO when K exceeds an atom row. This cannot be observed on dense MMA: every kind reads ≤32 B of K per row.
- Mode 1 with sub-byte K-major and with M=64 K-major. The mode-1 SBO alignment rule form.
- Reserved bits under 64B/32B swizzle and no-swizzle MN-major; reserved bits on non-bf16 kinds, except jointly in the mode-1 tf32 MN cell.
- f16 MN-major outside mode 1.
- MN-major mxf8 32B and mode 1; mxf4/nvf4 B MN-major.
- Why tf32 MN-major (modes 0/2/4/6) and non-tf32 mode-1 MN-major contribute 0.
- Every descriptor law under cta_group::2.

**Dense idesc.**
- Bit 3 on f16 inputs with F32, and on e5m2, e3m2 and e3m4. x_num2 settled the rest: bf16, tf32, e4m3, e2m1, e2m3 and f16 with F16 trap 715, and i8 clamps or wraps (2.2).
- c_format 2/3 on f16, tf32 and f8f6f4. c_format 0 is settled (legal on f16 and f8f6f4, 715 on bf16 and tf32), and so is c_format 0/3 on i8 (715).
- Bits 6, 23 and 29 on non-bf16 kinds.
- Negate on f16-input, e5m2, e2m3, e3m2, e3m4 and u8, and negate with C present: x_num2 tested negate without C only, so negating the product and negating the result are not separated. b_fmt 6/7 (dense).
- The tf32 MN-major value under bits 15/16 with a nonzero D-init or a sentinel (2.1).
- Sparse selector ≥1 on e5m2, s8 and the sub-byte f8f6f4 kinds.
- `.ws` N at the 20 multiples of 8 never tried with any kind (2.4). For e4m3 and s8, only N ∈ {16, 32, 64, 96, 128, 256} (SS) and {32, 64, 128, 256} (TS) were tried.
- kind::i8 at N%16==8 under sparse (`wf/gpu3_misc2_reviewed.md`).

**Block-scaled idesc.**
- Bits 3 and 6.
- The TS SF lane law and TS block-to-byte order.
- SF column offsets that are not multiples of the code period (+34, +48).
- mxf4 TS (o2_ts) sparse semantics.

**TMEM addresses.**
- D column bits ≥9.
- "Crossing 512" vs "start ≥480".
- D alignment with c_format 0 and for sparse/block-scaled kinds.
- TS-A lane offsets for non-bf16 kinds; TS-A column trap side for u8/mxf8.
- Lane/column offsets of SF and metadata under TS/`.ws`.
- Odd metadata columns other than 257; selector 1 with an offset metadata column.
- All TMEM offsets under cta_group::2.

**Layouts.**
- The block-scaled D element map.
- Sub-byte TS-A at M=64 for fp6.
- Sparse metadata semantics at cg2 for u8, tf32 and f16 (tf32 cg2 sparse runs and gates under uniform fill, `x_cg2b/res_legal_sp.json`); selector 2/3 at cg2; block-scaled sparse at cg2 (beyond legality and the M=256 rate).
- 8-bit `.ws` TS sparse.
- Sparse 64B/32B swizzle.

**Masks.**
- Zero-column bits 37–38, and bit 36 with Non-Zero=1.
- Lane masks and zero-column masks on `.sp` forms.
- Lane-mask bases other than UR0/1/2/4/6 (cg1) and UR4 (cg2).

**B300 (sm_103a):** none of the laws in this section was rerun there.

## 3. MMA issue cost and latency across all shapes

### 3.1 Units and instrument facts
- **cy** = least-squares slope of done time (t2−t0: commit + mbarrier wait) over a 32/64/128/256-MMA ladder (16× unrolled bodies), 3 reps, 148 CTAs (one per SM; smid 0..147 distinct in every cell). 1-CTA: cy per MMA per SM. 2-CTA: cy per 2-CTA instruction per SM pair. Per-SM MAC/cy = instruction MACs / 2 / cy assumes both pipes are occupied for that time. That is an inference: it is supported by a peer 1-CTA burst queueing behind a running 2-CTA burst (`x_cg2b/ana_concdiag3.json`), not measured as a rate.
- **Throughput is set by the pipe, not the issuing warp.** issue slope = done slope in 322/323 dense cells; the exception is i_ts s8 M64 N8 (7.985 vs 8.0, a first-rung offset; rungs 2–4 step exactly 8/MMA) (`wf/ana_revalidate_verified.md` §1). The README label "issue-limited" is REFUTED (§3.5).
- **Determinism.** In 323/323 dense cells resid = 0, cy is an integer and cy_min = cy_max over the 148 SMs. All 191,216 (cell, CTA, rung) rep triplets are bit-identical, and every slope re-derives exactly from `gen/raw_*.json` (`wf/ana_revalidate_verified.md` §3). Run 1 (`gen/run1/`) and the checkpoint-2 rerun have identical cy in every store (re-checked). The four 1-CTA dense stores ran on 4 distinct B200 boards (current `raw_*.json` gpu.uuid: bf16_ss 2c45b2f7, fmt_ss 75d07953, fmt_ts b80fe5f0, fmt_ws e884b440; R2: 339db024, b9bf953b, b80fe5f0, ae326f7f), and one law set fits all of them. Exceptions exist only in 2-CTA (slow SM pairs, §3.9).
- **Value gates.** Every numeric cell of `gen/res_{bf16_ss,fmt_ss,fmt_ts,fmt_ws,sp_ss,sp_ts,sp_wsiso}.json` now has bad = 0 (re-checked). The gate fixes (`gen/gate_sw_*.log`, `gen/gate2_sp_*.log`) were: half_lanes for M64, chunk16 expects for e2m3/e3m2/e2m1, WS check column, and sparse metadata at TMEM col 256. `gen/res_cg2.json` has bad ≠ 0 in all 128 numeric cells (its gate was broken). Its slopes are nevertheless exact: the gated x_cg2b rerun reproduces them with max |Δ| = 0 (`wf/gpu2_cg2b_reviewed.md`).
- **Peak and % of peak.** Dense M128 N256 = 128 cy for every kind, so the dense peak is 256·K MAC/cy/SM: bf16/f16 4096 (K16), tf32 2048 (K8), f8f6f4/i8/mxf8 8192 (K32), mxf4/nvf4 16384 (K64) (K per kind: `wf/gpu_sparse_reviewed.md` Q1, `wf/gpu_blockscale_reviewed.md`). "% of peak" below = rows-per-SM·N·K / (cy · 256·K). It is kind-independent wherever cy is. For sparse it counts logical K (2× dense).
- **Round 3 (`x_misc2/`, B200, wall clock 18:57–19:29 UTC).** Source: `wf/gpu3_misc2_reviewed.md`, whose corrections override `wf/gpu3_misc2_findings.md`. The 183 numeric 1-CTA throughput cells all have resid = 0, an integer cy, cy_min = cy_max over 148 SMs, and bad = 0: `x_misc2/res_item2.json` 152, `res_item2b.json` 13, `res_b3.json` 18. They ran on 6 distinct boards (gpu_uuid 49860e0e, 8095dbe3, 86fdb1de, cd51b308, d3a8ff12, e852a597; re-derived here).
  - **Traps.** All 77 are 715, each in a one-cell item with a 4–6 s timeout. Nothing hung, and no trap poisoned a later item in the same batch.
  - **Gate caveat.** The round-3 value gate checks only columns 0 and N−1, with uniform fills. It catches dropped or duplicated MMAs, but not writes beyond N or column mis-mapping. Legality at N%16 == 8 therefore also leans on the N/2 throughput to rule out round-up (`wf/gpu3_misc2_reviewed.md`, method flaws).
  - **Files outside the record.** `x_misc2/raw/raw_lat4_0.json` and `x_misc2/dis/{tc5_mm2_lat_dis,tc5x_misc2_1_dis,tc5x_misc2_7_dis}.json` are pinned by sha256 only (`x_misc2/LARGE_ARTIFACTS.sha256`).

### 3.2 Law table and retrodiction (all families)
`gen/laws.py` applies every law mechanically and writes `gen/laws_retro.json`. Re-running it on CPU on 2026-10-12 reproduced that file byte-identically.

| family | law (cy/MMA) | data | hits / misses / trap cells | verdict |
|---|---|---|---|---|
| dense SS (1-CTA) | max(F_M, (M+N)/4, N/2), F64 = 23, F128 = 39 ≡ max((M+max(N,28))/4, N/2) | `gen/res_bf16_ss.json`, `gen/res_fmt_ss.json` | 190 / 0 | CONFIRMED (prior E0539 law, 13 kinds) |
| dense TS | N8 → 8, N16 → 9, else N/2; block-scaled TS max(12, N/2) | `gen/res_fmt_ts.json` | 100 / 0 | CONFIRMED |
| dense .ws | SS: M32 12+N/4, M64 16+N/4, M128 max(48, 10+N/2). TS: M≤64 12+N/4, M128 max(42, 10+N/2) | `gen/res_fmt_ws.json` | 33 / 0 | CONFIRMED in-sample (the SS/TS split was written after the data). Round 3 CONFIRMS the TS branch out of sample (21/21, below). No new legal SS N exists among the N tried, so the SS branch is still in-sample only |
| (README .ws law, no SS/TS split) | M32 12+N/4, M64 16+N/4, M128 48/74/138 | same | 30 / 3: hws_ts M64 N64 28 vs 32, M64 N128 44 vs 48, M128 N64 42 vs 48 | REFUTED for TS |
| dense 1-CTA total | — | the 4 stores | **323 / 0 / 15 traps** (block-scaled M64 ×6; hws_ss N16/32/96 ×9, all 715) | — |
| sparse 1-CTA | SS max(F_M, M/4+N/2); TS N8 → 9, N16 → 10, else N/2 (block-scaled max(12, N/2)); .ws {M32: 12, M64: 16, M128: 32} + N/2 | `gen/res_sp_{ss,ts,wsiso}.json` | **142 / 0 / 9 traps** (.ws N256, 715) | CONFIRMED in-sample |
| collector | A_KEEP SS = TS law; A_REUSE without a prior A_KEEP ("alast") = plain; .ws B_KEEP = max(7+M/4, M·N/256) | `gen/res_mm2_coll.json` | **44 / 1**: hws_ss bkeep M32 N128 18 vs 16 | A_KEEP and alast CONFIRMED; B_KEEP law REFUTED as stated (fitted 8/9) |
| multi-issuer | per-SM cy = dense law, independent of 1/2/4 issuing warps | `gen/res_mm2_multi.json` | **47 / 0** | CONFIRMED |
| 2-CTA, old law, old run | SS M128 max(17+N/8, N/4); SS M256 max(39, 35+N/8, N/2); TS M128 max(13, 10+N/8, N/4); TS M256 max(12, N/2) | `gen/res_cg2.json` | **113 / 15 / 10 traps** (misses: SS M128 N128 32 vs 33 ×6 kinds; SS M256 N96 49.33 vs 48 ×6; block-scaled SS M256 N64 43.34 vs 43 ×3) | superseded by the next row |
| 2-CTA, gated rerun | same laws | `x_cg2b/laws_cg2b.json`, `x_cg2b/res_ts4.json` | TS 64/64 (bf16/nvf4) + 48/48 (e4m3/s8/mxf8/mxf4); SS M128 74/86; SS M256 71/86 | TS CONFIRMED; both SS laws REFUTED (§3.9) |
| dense TS, N = 8..256 in steps of 8 (round 3; N%16 == 8 with N ≥ 40 is out of sample) | N8 → 8, N16 → 9, else N/2; block-scaled max(12, N/2) | `x_misc2/res_item2.json` (grp ts_step8, ts_step8_M64), `x_misc2/res_item2b.json` (mxf8/tf32 TS N56/248) | **150 / 0 / 14 traps**: bf16 M128 32, bf16 M64 32, e4m3 M128 32, s8 M128 18 (+14 traps, kind::i8 N%16 == 8 with N ≥ 40, §3.3), nvf4 M128 32, mxf8/tf32 4 | CONFIRMED |
| dense SS M128 at N%16 == 8 (round 3) | max(39, 32+N/4, N/2) | `x_misc2/res_item2b.json` | **9 / 0**: bf16 N56/72/248 = 46/50/124; e4m3, nvf4, mxf8 N56/248 = 46/124 | CONFIRMED out of sample |
| dense .ws TS (round 3) | M≤64 12+N/4, M128 max(42, 10+N/2), i.e. the TS branch of max(12+N/4, (M+N)/4 [SS only], N/2+10 [M128 only]) | `x_misc2/res_item2.json` (grp hws_ts_256), `x_misc2/res_b3.json` (qws_ts e4m3, iws_ts s8; artifact tc5x_misc2_3) | **21 / 0 / 4 traps**: hws_ts N256 76/76/138 (M32/M64/M128); qws_ts and iws_ts 28/44/76 at M32 and M64, 42/74/138 at M128 (N64/128/256). Traps: hws_ts M128 N80/192, qws_ts/iws_ts M128 N32 | CONFIRMED out of sample |
| (README .ws law) on the same 21 TS cells | M32 12+N/4, M64 16+N/4, M128 48/74/138 | same | 12 / 9: all 7 M64 cells (e.g. hws_ts M64 N256 76 vs 80) and qws/iws_ts M128 N64 (42 vs 48) (computed here) | REFUTED for TS |
| round-3 1-CTA total | — | `x_misc2/res_item2.json`, `res_item2b.json`, `res_b3.json` | **183 / 0 / 77 traps**. The 183 include 3 repeats of hws_ss M128 48/74/138 (grp ws_ref). Traps are all 715: TS 14, .ws TS 4, .ws SS N72–224 18, .ws e4m3/s8 N16/32/96 18, block-scaled TS M64 9, kind::i8 SS/TS 14 (re-derived here) | — |

Reading of the SS law (an inference from `wf/ana_revalidate_verified.md` §4, not a measured mechanism): every kind moves a 32-B K-slice per operand row, so (M+N)·32 B per MMA at 128 B/cy gives (M+N)/4. N/2 is the D-write term (2 accumulator columns/cy). The sparse SS law M/4+N/2 is what the same reading gives for a 32-B compressed A row plus a 64-B logical-K B row. A_KEEP does not simply delete the A term: it replaces the SS law by the TS law, 8/9 floors included. .ws B_KEEP fits max(7+M/4, M·N/256) in 8/9 cells (§3.6).

### 3.3 Dense 1-CTA (SS / TS / .ws)
cy/MMA. bf16 is shown; every other kind is identical at every shared (form, M, N), with the TS floor exception below. Sources: `gen/res_bf16_ss.json` (M64 N8..256 step 8, M128 step 16), `gen/res_fmt_{ss,ts,ws}.json`. Round-3 cells: `x_misc2/res_item2.json` (TS N40, .ws TS N256), `x_misc2/res_b3.json` (.ws TS N32 traps).

| form | N=8 | 16 | 24 | 32 | 40 | 48 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SS M64 | 23 | 23 | 23 | 24 | 26 | 28 | 32 | 48 | 64 | 96 | 128 |
| SS M128 | 39 | 39 | 39 | 40 | 42 | 44 | 48 | 56 | 64 | 96 | 128 |
| TS M64 = M128 | 8 | 9 | 12 | 16 | 20 (s8: 715) | 24 | 32 | 48 | 64 | 96 | 128 |
| TS block-scaled (M128) | 12 | 12 | 12 | 16 | 20 (nvf4) | 24 | 32 | 48 | 64 | 96 | 128 |
| .ws SS M32 / M64 / M128 | — | 715 | — | 715 | — | — | 28 / 32 / 48 | 715 | 44 / 48 / 74 | — | 76 / 80 / 138 |
| .ws TS M32 / M64 / M128 | — | — | — | 715 at M128 (e4m3, s8) | — | — | 28 / 28 / 42 | — | 44 / 44 / 74 | — | 76 / 76 / 138 |

- **Binding terms** (`wf/ana_revalidate_verified.md` §1): SS64: floor 22, (M+N)/4 14, tie 6, N/2 44 cells. SS128: floor 21, (M+N)/4 46, tie 9, N/2 28. TS dense: N8 5, N16 8, N/2 61. The middle term binds at M64 N32–56 and M128 N32–112.
- **Kind independence: CONFIRMED.** The 13 kinds are f16, bf16, tf32, e4m3, e5m2, e2m3, e3m2, e2m1, s8, u8, mxf8, mxf4 and nvf4. The spread is 0.000 at all 21 (M, N) points that have ≥2 kinds (`wf/ana_prior_verified.md` row 3). Block-scaled SS equals dense SS at every shared N, so scale factors are free. The only kind effect on 1-CTA cy is the block-scaled TS floor of 12 at N ≤ 24 (+4/+3/0 over 8/9/12). Latency intercepts do depend on kind (§3.11).
  - Round 3 extends this. e4m3 equals bf16 at all 32 TS N-step-8 points, and s8 at its 18 legal points (`x_misc2/res_item2.json`). qws_ts e4m3 and iws_ts s8 equal hws_ts at all 9 (M, N) points (`x_misc2/res_b3.json`).
  - Legality is not kind-independent: kind::i8 traps at N%16 == 8 with N ≥ 40 (below).
- **Legality** (`gen/res_fmt_*.json`, `wf/ana_revalidate_verified.md` §1; round 3: `x_misc2/res_item2.json`, `x_misc2/res_item2b.json`, `x_misc2/res_b3.json`):
  - N = 8/24/40 are legal at M128 with bad = 0: SS bf16/e4m3/mxf8/nvf4 run at 39/39/42, TS bf16 at 8/12, TS nvf4 at 12/12.
  - **Round 3: every multiple of 8 from 8 to 256 is legal** for TS bf16 at M64 and M128, and for TS e4m3 and nvf4 at M128 (32/32 each; grp ts_step8, ts_step8_M64). At N56/72/248, SS bf16 runs, and so do SS e4m3/nvf4/mxf8 and TS mxf8/tf32 at N56/248, all with bad 0 (13/13).
  - **kind::i8 (s8, u8) traps 715 at N%16 == 8 with N ≥ 40, in every form tried** (round 3, 28/28 cells):
    - i_ts s8 M128 at N40..248 (14/14, `res_item2.json`);
    - i_ss s8 M128 at N40/56/72/248, i_ss and i_ts s8 M64 at N40/56/248, and u8 i_ss/i_ts M128 at N40/248 (14/14, `res_item2b.json`).
    - i8 N8 and N24 run: i_ts M128 at 8 and 12 cy, and s8/u8 M64 N8/24 in `gen/res_fmt_ss.json`. Other M, cta_group::2 and sparse i8 were not tested.
  - Block-scaled at M64 traps 715 (SS mxf8/mxf4/nvf4 × N16/64). Round 3: block-scaled TS at M64 also traps, for mxf8/mxf4/nvf4 × N16/64/256 (9/9, grp bs_ts_M64). So 1-CTA block-scaled is M128-only in both SS and TS. The round-3 run had no block-scaled SS M64 control of its own.
  - .ws at N16/32/96 traps 715. Round 3 extends this to e4m3 (qws_ss) and s8 (iws_ss) at M32/64/128 (18/18, grp ws_kind_N).
  - .ws at N72/80/112/144/192/224 traps 715 (round 3): hws_ss bf16 at M32/64/128 (18/18, grp ws_N), hws_ts M128 N80/192 (grp hws_ts_N), and qws_ts/iws_ts M128 N32 (`res_b3.json`).
    - So the N72/80 points that would have separated max(48, 10+N/2) from max(12+N/4, (M+N)/4 [SS], 10+N/2 [M128]) do not exist. The two laws coincide at every legal N tried.
  - **.ws legal set among the N tried: exactly {64, 128, 256}** (CONFIRMED for the tried set).
    - As a universal rule, "only {64, 128, 256}" is NOT-EVALUATED: 20 multiples of 8 were never tried (8, 24, 40, 48, 56, 88, 104, 120, 136, 152, 160, 168, 176, 184, 200, 208, 216, 232, 240, 248) (`wf/gpu3_misc2_reviewed.md`).
    - .ws at N8/24/48 is among them and remains NOT-EVALUATED.
  - .ws TS forms (round 3): hws_ts N256 runs at M32/64/128. qws_ts (e4m3) and iws_ts (s8) exist and run at N64/128/256 with bad 0 (`x_misc2/res_b3.json`, artifact tc5x_misc2_3).
- E0038's "M64 N8 hangs" is REFUTED: it runs at 23 cy (README; `gen/res_fmt_ss.json` f16/tf32/e4m3/s8/u8 bad = 0).

### 3.4 Sparse (2:4 / 1:2 / 4:8 pair) 1-CTA
Source: `gen/res_sp_{ss,ts,wsiso}.json`, 142 numeric cells, bad = 0. The kinds are bf16, tf32, e4m3, e5m2, e2m1, s8, mxf8, mxf4 and nvf4, and cy is kind-independent except the block-scaled TS floor of 12. The compressed operand is A, the M side (`wf/gpu_sparse_reviewed.md`).

| form | N=8 | 16 | 32 | 64 | 128 | 256 | dense cy at N128 / N256 | logical-rate gain at N256 |
|---|---|---|---|---|---|---|---|---|
| SS M64 | 23 | 24 | 32 | 48 | 80 | 144 | 64 / 128 | 2·128/144 = 1.78× |
| SS M128 | — | 40 | 48 | 64 | 96 | 160 | 64 / 128 | 1.60× |
| TS M64 = M128 | 9 (M64 only) | 10 | 16 | 32 | 64 | 128 | 64 / 128 | 2.00× |
| TS block-scaled M128 | — | 12 | 16 | 32 | 64 | 128 | same | 2.00× |
| .ws SS M32 / M64 / M128 | — | — | — | 44 / 48 / 64 | 76 / 80 / 96 | 715 | (.ws dense 44 / 48 / 74 at N128) | — |

- Sparse .ws N256 traps 715 for bf16/e4m3/s8 at M32/64/128 (9 cells, `gen/res_sp_wsiso.json`). The cause is not isolated.
- `gen/res_sp_ws.json` shows 27/27 cells as 715. `gen/sp_ws.log` ran them as 3 items for 27 cells and every item failed, which fits each item holding trapping N256 cells. The isolated rerun `res_sp_wsiso.json` runs all 18 non-N256 cells. Attributing the failures to mixed items failing together (`wf/gpu_sparse_reviewed.md` harness gotchas) is an inference, not an isolated test.
- Sparse 2-CTA rates are in §3.9.

### 3.5 Multi-issuer (1, 2, 4 warps issuing to separate D regions with shared A/B descriptors)
Source: `gen/res_mm2_multi.json`, 47 cells. h_ss covers M64/M128 × N16..256; h_ts covers M128 N8..128 and M64 N8/16/64.
- Per-SM cy is identical for ni = 1/2/4 in all 18 (form, M, N) groups. Per-warp slope = ni × per-SM in 47/47 cells; for example h_ss M128 N16 gives 39 per SM and 39/78/156 per warp.
- The SS floors 23/39 and the TS floors 8/9 do not shrink with more issuers. They are per-SM pipe limits, so "issue-limited" is REFUTED.
- Byte-identical A/B descriptors across warps give no implicit cross-warp operand reuse.
- **NOT-EVALUATED:**
  - ni = 4 at N ≥ 128, and N256 beyond ni = 1 (the 256-column D budget). Two CTAs × 1 warp at N256 is now measured (below); 2 warps in one CTA at N256 is not.
  - .ws and scaled kinds. Round 3 covers .ws only as B_KEEP ladders (below).
  - per-warp fairness and queue order (only medians are stored);
  - correctness of the D of warps 1–3 in mm2_multi (v0 is warp 0 only). The round-3 cs/pred kernels check every issuer's D; the round-3 TS A_KEEP multi-issuer cells check warp 0 only.

(`wf/ana_multi-coll_verified.md` Q1.)

**Collector use with concurrent issuers (round 3; `x_misc2/res_cs.json`, kernels cs_kk / cs_bb, artifact tc5x_misc2_2).** Each issuing warp runs its own fill-then-reuse ladder:
- A: `.A_KEEP`, then `.A_REUSE.A_KEEP`.
- B: .ws `.B_KEEP`, then `.B_REUSE.B_KEEP` on BUFFER0.

The operand is the same for every warp (stride 0) or distinct per warp (stride 8 KiB).

| ladder (bf16) | 1 issuer, cy/MMA | 2 / 4 issuers, per-SM cy | plain law |
|---|---|---|---|
| SS M128 A_KEEP, N16 / 64 / 128 | 9 / 32 / — | 39 / 48 / 64 (N128: 2 issuers only) | 39 / 48 / 64 |
| .ws M128 B_KEEP, N64 / 128 | 39 / — | 48 / 74 (N128: 2 issuers only) | 48 / 74 |
| .ws M32 B_KEEP, N64 / 256 | 15 / — | 28 / 76 | 28 / 76 |

- **CONFIRMED: concurrent issuers lose the keep speed-up completely.** Per-SM cy equals the plain law in 10/10 A cells and 14/14 B cells, for the same and for distinct operands. Example rungs at SS M128 N16: 1 issuer [390, 678, 1254, 2406]; 2 issuers [2571, 5067, 10059, 20043].
- With distinct A (values 1–4) or distinct B (1, .5, .25, .125) per warp, every issuer's D is exact. No warp consumed another warp's collector contents.
- "One collector per SM" is an interpretation. The data cannot tell a single shared collector from a fast path that needs consecutive MMAs from the same warp (`wf/gpu3_misc2_reviewed.md`).
- **TS + A_KEEP with 2/4 issuers** (`x_misc2/res_b4.json`): per-SM cy stays 9 (N16) and 32 (N64) at M128, and per-warp cy = ni × per-SM. Only warp 0's D is checked in these cells.
- **Across CTAs** (`x_misc2/res_two_ak.json`, artifact tc5x_misc2_8): two co-resident CTAs, each with one A_KEEP issuer.

| SS + A_KEEP, cy/MMA per SM | M128 N16 | M128 N32 | M128 N64 | M64 N16 | M64 N64 |
|---|---|---|---|---|---|
| 1 CTA/SM | 9 | 16 | 32 | 9 | 32 |
| 2 CTAs/SM | 42.25 | 40.08 | 48.17 | 23.13 | 32.06 |
| plain SS law | 39 | 40 | 48 | 23 | 32 |

  - CONFIRMED: the A_KEEP speed-up is lost across CTAs too.
  - M128 N16 exceeds 39 because its 32-MMA rung did not overlap (398 cy, against 390 alone). Its last rung is 512 MMAs per SM in 20038 cy, i.e. 39.1 cy.
- **Mixed roles via predication** (warp 0 keeps, the other warps issue plain; `x_misc2/res_pred.json`):
  - Every issuer's D is exact.
  - Throughput is confounded by the cost of the guard-false MMA (§3.7). Every variant, including the all-plain control, gives 46 / 44 cy per SM at N16 and 62.5 / 56.75 at N64 for 2 / 4 issuers.
- **NOT-EVALUATED:** whether a plain MMA from another warp is what evicts the collector.
  - inline_sass refused the per-warp if/else SASS blocks (`multi_entry_region`; `x_misc2/build_2_try3_bp_refused.log`, `x_misc2/build_2_try4_bbw_refused.log`).
  - The predicated substitute is confounded.

**Two CTAs per SM, plain issue (round 3; `x_misc2/res_two.json`, kernels two_h_ss / two_h_ts, artifact tc5x_misc2_2).**
- Setup: 296 CTAs with 256-column allocations (relinquished), 2 CTAs on each of the 148 SMs, TMEM bases 0 and 256.
- Whole-cfg windows overlap on 148/148 SMs, with 0 rendezvous timeouts and bad 0.

| form | 1 CTA/SM | 2 CTAs/SM, per SM | 2 CTAs/SM, per CTA |
|---|---|---|---|
| SS M128 N16 / 64 / 128 / 256 | 39 / 48 / 64 / 128 | 39.007 / 47.998 / 64.003 / 128.001 | 78.01 / 96.00 / 128.01 / 256.00 |
| SS M64 N64 / 256 | 32 / 128 | 32.049 / 127.995 | 64.10 / 255.99 |
| TS M128 N16 / 64 / 128 | 9 / 32 / 64 | 9.196 / 32.168 / 64.004 | 18.39 / 64.34 / 128.01 |

- **CONFIRMED: two CTAs share one tensor pipe.** Per-CTA slope doubles and per-SM cy is unchanged: within 0.05 cy for SS, and +2.2% for TS N16.
- The TS N16 excess comes from the 32-MMA rung, which did not overlap: 355 cy in both configurations. The 256-MMA rung is 4573 vs 2371 cy.
- Per-rung overlap and rendezvous skew were not measured, and non-overlapping short rungs bias the 4-point slope (`wf/gpu3_misc2_reviewed.md`).

### 3.6 Collector: A_KEEP / A_REUSE, B_KEEP / B_REUSE, BUFFER, shifted reuse
Source: `gen/res_mm2_coll.json`, h_ss and hws_ss, bf16, nissue = 1, 45 cells. The coll sweep has no TS cell.

| SS M, N | plain | A_REUSE.A_KEEP | A_REUSE only (alast) | speed-up |
|---|---|---|---|---|
| 128, 8 / 16 / 32 / 64 / 128 | 39 / 39 / 40 / 48 / 64 | 8 / 9 / 16 / 32 / 64 | = plain (9/9) | 4.88× / 4.33× / 2.5× / 1.5× / 1.0× |
| 64, 8 / 16 / 32 / 64 | 23 / 23 / 24 / 32 | 8 / 9 / 16 / 32 | = plain | 2.88× / 2.56× / 1.5× / 1.0× |

| .ws SS M, N | plain | B_REUSE.B_KEEP | max(7+M/4, M·N/256) | % of peak with B_KEEP |
|---|---|---|---|---|
| 32, 64 / 128 / 256 | 28 / 44 / 76 | 15 / **18** / 32 | 15 / **16 MISS** / 32 | 53 / 89 / 100 |
| 64, 64 / 128 / 256 | 32 / 48 / 80 | 23 / 32 / 64 | hit ×3 | 70 / 100 / 100 |
| 128, 64 / 128 / 256 | 48 / 74 / 138 | 39 / 64 / 128 | hit ×3 | 82 / 100 / 100 |

- **A_KEEP turns SS into exactly the TS law**, including the 8/9 floors, in 9/9 cells. Deleting the A term from the SS law would predict 7/8 at N8/16 instead (`wf/ana_multi-coll_verified.md` Q2).
- **BUFFER0–3 have identical B_KEEP cost.** Each buffer reproduces the mm2 bkeep column exactly (`x_masks/res_exp4.json` slots hws_rk0..3). Distinct storage is shown only for the pairs b1/b2, b0/b3 and b0/b1. Four simultaneously valid buffers is NOT-EVALUATED (`wf/gpu_masks_reviewed.md` R4).
- **Shifted reuse costs the same as unshifted reuse.** Steady-state shift-8 reuse (BUFFER0 + shift 8, max_shift 1) runs at the unshifted B_KEEP rates (M128 39/64/128, M64 23/32/64, M32 15/18/32; single-MMA +1 cy). BUFFER0 + max_shift 3 traps 715 at M32 (`x_masks/res_exp4.json` slot hws_rk0_z). The first shifted reuse after an unshifted fill was NOT-EVALUATED.
- **A_REUSE.A_KEEP plus a lane mask** runs at 32/64 cy (M128 N64/128), the same as akeep (`x_masks/res_exp4.json` h_ss_ark_m).
- **Conditions for the keep rates** (`wf/gpu_masks_reviewed.md` R4):
  - A collector:
    - It is kept only inside a reuse window. Measured from before MMA1 to after MMA2 issue, M128N64 reuses at 64 cy and drops at ≥96 cy; M128N256 reuses at 160 and drops at ≥192 (32-cy granularity). The N256 cells cannot separate "reused" from "MMA2 not written", and the pipe-drain cause is an inference.
    - After a commit + wait, A_REUSE silently re-reads smem through its own descriptor.
    - Any intervening MMA without A flags drops the collector.
  - B buffers survive commit + wait and a 1056-cy gap.
  - Non-.ws `.BUFFER1` alone traps 715, and a non-.ws B_KEEP → B_REUSE pair traps 715. Which modifier causes the pair trap is not isolated. Non-.ws B-collector reuse is therefore unusable as tested; only .ws B_KEEP was timed.
  - Both keep rates hold only with a single MMA issuer per SM (round 3). With 2/4 concurrent issuing warps, or a second A_KEEP CTA on the SM, per-SM cy is the plain law (§3.5; `x_misc2/res_cs.json`, `x_misc2/res_two_ak.json`).
- The bkeep rows are the all-reuse steady state: every ladder MMA uses the same descriptors. The cost of alternating fill and reuse is NOT-EVALUATED.
- **A_KEEP on TS (round 3; `x_misc2/res_b4.json`, artifact tc5x_misc2_4):** CONFIRMED legal, with no gain.
  - `UTCHMMA tmem[A].A_KEEP`, `.A_REUSE` and `.A_REUSE.A_KEEP` assemble (`x_misc2/dis/tc5x_misc2_4_dis.json`) and run.
  - cy equals plain TS at all 8 shapes for akeep and alast: M128 N8/16/32/64/128 = 8/9/16/32/64 and M64 N8/16/64 = 8/9/32. The A collector gives TS nothing.
  - Warp 0's D is correct.
- **bkeep N sweep at M32: NOT-EVALUATED.**
  - Every .ws N tried outside {64, 128, 256} trapped (§3.3), so no further point could be measured among the N tried. 20 multiples of 8 were never tried.
  - The M32 B_KEEP data are still the three points 15/18/32. The law max(7+M/4, M·N/256) stays REFUTED as stated at M32 N128 (`wf/gpu3_misc2_reviewed.md`).
- **Collector sharing across warps and across CTAs:** settled in §3.5. The speed-up is lost under concurrent issue.

### 3.7 Modifier costs

| modifier | cy/MMA | single-MMA completion | source |
|---|---|---|---|
| scale_d immediate s = 1, 15 | **unchanged.** Includes sparse; 2-CTA cy and issue slope are also unchanged | unchanged (h_ss 128×256: 128 cy, 232) | `x_scaled/p1c_scale_result.json`, `p3_cg2_result.json`, `p5_result.json` (`wf/gpu_scaled_reviewed.md`) |
| scale_d on .ws | 715 | — | `x_scaled/p1d_ws.log` |
| .ASHIFT (TS M128) | N8 8→12, N16 9→12, N24 12→14; unchanged from N32 up. The 8 cells fit max(12, 8+N/4, N/2), a 2-constant fit and not a validated law. 2-CTA TS: cy unchanged (bf16 M256 N64/256 32/128, M128 N64 18; nvf4 M256 N128 64; old ungated cg2 harness). Traps 715 on SS (M64/M128), .ws SS, 1-CTA TS M64, with A_KEEP, and on 2-CTA SS M256 N64 | +0 at N ≤ 16; +8 at N24; +4 at N ≥ 32 (bf16/tf32/f16/e4m3/s8); +2 nvf4; mxf8 0 | `x_scaled/p1c_ash_n_result.json`, `p1c_ash_b_result.json`, `p3_cg2_result.json` (`wf/gpu_scaled_reviewed.md`) |
| disable-output-lane mask (cta_group::1, 4 URs; the 8-UR cta_group::2 form is untimed) | **unchanged:** SS M64/128 × N64/128/256 and TS N16..256 | +0 to +1 (SS M128 N64 136 → 137) | `x_masks/res_exp4.json`. The gate was off for masked timing cells, so the run itself does not prove the mask was active |
| .ws zero-col mask (zero / ex2 / all columns) | **unchanged** | +1 | `x_masks/res_exp4.json` slot hws_z |
| idesc max_shift alone | unchanged | unchanged | `x_masks/res_exp4.json` |
| .ws column shift | see the table below | see below | `x_masks/res_exp4.json` |
| guard predicate false (`@!UP` UTCHMMA[.WS], round 3) | The MMA does not execute: D counts exactly the active MMAs in 41/41 cells. It still costs pipe time. With 1 issuer and pairs of one active + one guard-false MMA, the pair costs 43+N/2 at M128 and 21+N/4 for .ws M32: SS N16/64/128 = 51/75/107 (plain alone 39/48/64); .ws M128 N64/128 = 75/107 (plain 48/74); .ws M32 N64/256 = 37/85 (plain 28/76). The cost is the same whether the active MMA is plain or A_KEEP/B_KEEP (7/7 shapes). Whether the off MMA drops the collector or only occupies the pipe is NOT-EVALUATED | — | `x_misc2/res_pred.json`, `x_misc2/res_pred2.json` (`wf/gpu3_misc2_reviewed.md`) |

.ws column-shift cost. Each cell gives cy/MMA, plain → shift 8 (max_shift 1) / shift 32 (max_shift 3), followed by single-MMA completion in brackets: zero-desc control → shift 8 / shift 32. The zero-desc control is itself +1 over no mask.

| M | N=64 | N=128 | N=256 |
|---|---|---|---|
| 128 | 48 → 50 / 56 [137 → 139 / 145] | 74 → 76 / 82 [169 → 171 / 177] | 138 → 140 / 146 [233 → 235 / 241] |
| 64 | 32 → 34 / 42 [107 → 111 / 121] | 48 → 50 / 60 [123 → 127 / 139] | 80 → 82 / 92 [155 → 159 / 171] |
| 32 (shift 8 only; max_shift 3 traps at M32) | 28 → 32 [99 → 103] | 44 → 48 [115 → 119] | 76 → 80 [147 → 151] |

M128 costs exactly s/4 cy at both shifts. M64 costs +2 at s8 and +10/+12/+12 at s32; M32 costs +4 at s8. No law is fitted. Shift on a B_KEEP reuse (steady state) costs 0 (§3.6).

### 3.8 Block-scaled, N = 8..256
- **SS M128 follows the dense SS law for every block-scaled kind.** For mxf8/mxf4/nvf4/mx4x8 at N = 8/16/24/40 cy = 39/39/39/42 and single = 106/110/114/122; N64 gives 48 and 134; N256 gives 128 and 230 (`x_blockscale/raw/tm1_*.json` via `wf/gpu_blockscale_reviewed.md` R6; `gen/res_fmt_ss.json`). Single-MMA completion = 102 + N/2 in all 30 `res_fmt_ss` block-scaled cells.
- **Variants change nothing.** base, k_size = 1 (idesc bit 31), sf_id = 3 (mxf8) and sf_id = 2 (mxf4) are identical. idesc bit 31 is ignored on B200: no K=96, identical cy and completion (`x_blockscale/an4_ksize.json`). 25 distinct B200 nodes ran the x_blockscale batches.
- M = 32/64, M256 without 2-CTA, and N = 0 trap 715 (`x_blockscale/exp4.log`). TS has a floor of 12 for N ≤ 24 (§3.3).
- **Round 3** (`x_misc2/res_item2.json`, `x_misc2/res_item2b.json`):
  - nvf4 TS M128 runs at every multiple of 8 at max(12, N/2) (32/32), and mxf8 TS N56/248 = 28/124.
  - nvf4 and mxf8 SS M128 at N56/248 run at 46/124, with single_done 130/226 = 102 + N/2 (4/4, computed here).
  - Block-scaled TS at M64 traps 715 (9/9, §3.3).
- **2-CTA block-scaled exceptions** (`x_cg2b/laws_cg2b.json`):
  - SS M256 N64 = 43.337 (3-MMA cycle 130/3), against 43 for other kinds.
  - SS M256 N80 = 46.000, against 45.337.
  - Sparse SS M256 N64 = 52, against 51.
  - Sparse block-scaled M128 traps 715.

### 3.9 2-CTA (cta_group::2): the gated re-measurement
Source: `wf/gpu2_cg2b_reviewed.md`, which supersedes `wf/ana_cg2_verified.md`; files are under `x_cg2b/`.
- **Gate.** Both ranks, 128 lanes × 256 columns, 74 clusters. 128/128 grid cells pass. nmma is exact. Host-side negative controls fail by the predicted counts; no device-side negative control was run.
- **Units.** cy is per instruction per SM pair. M256 holds 128 rows/SM. M128 holds 64 rows/SM, stored as N/2 columns × 128 lanes per CTA.
- **Measured cy** (`x_cg2b/laws_cg2b.json`):
  - bf16 and nvf4 are measured at every multiple of 16. e4m3, s8, mxf8 and mxf4 are measured at N16..128, 192 and 256.
  - f16, tf32, e5m2, e2m3, e3m2, e2m1 and u8 run at bf16 rates at N64/N256, M128/M256 (`res_legal_kind.json`).

| N | 16 | 32 | 48 | 64 | 80 | 96 | 112 | 128 | 144..256 |
|---|---|---|---|---|---|---|---|---|---|
| SS M128 | 19 | 21 | 23 | 25 | 27 | 29 | **30** | **32** | N/4 |
| SS M256 | 39 | 39 | 41 | 43 (block-scaled **43.337**) | **45.337** (bf16/e4m3/s8), **46.000** (block-scaled) | **49.332** (all 6) | 56 | 64 | N/2 |
| TS M128 | 13 | 14 | 16 | 18 | 20 | 24 | 28 | 32 | N/4 |
| TS M256 | 12 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | N/2 |

- **SS M128 law max(17+N/8, N/4): REFUTED, 74/86.** It misses only at N112 (30 vs 31) and N128 (32 vs 33), in all 6 kinds. The fitted law max(N/4, 16+N/8+[N≤96]) gives 86/86; it is in-sample, not predicted.
- **SS M256 law max(39, 35+N/8, N/2): REFUTED, 71/86.** It misses at N64 for block-scaled ×3, N80 ×6 and N96 ×6.
- **TS laws: CONFIRMED.** M256: max(12, N/2). M128: max(13, 10+N/8, N/4). The coverage is 64/64 bf16/nvf4 plus 48/48 e4m3/s8/mxf8/mxf4 (re-checked from `x_cg2b/res_ts4.json`).
- **The 2-CTA TS floor of 12 at M256 applies to every kind,** unlike the 1-CTA floor, which is block-scaled only.
- **Smem layout does not matter.** The law-missing rates are the same with no swizzle (SBO 256/512) and with 32B/64B/128B swizzle (`res_layout.json`, 40 cells). This assumes the descriptors were honoured.
- **Non-integer rates are exact 3-MMA issue cycles in every cluster** (`stamps_grid.txt`; `res_odd.json` gives done(n+3) − done(n) = 148 and 130 for n = 96..103):

| cell | issue intervals | period |
|---|---|---|
| M256 N96, all 6 kinds | {50, 49, 49} | 148/3 |
| M256 N64, block-scaled | {44, 43, 43} | 130/3 |
| M256 N80, bf16/e4m3/s8 | {45, 45, 46} | 136/3 |

  - Block-scaled N80 is a flat 46.
  - Ladders that are not a multiple of 3 give 49.32–49.36 and 43.33–43.35.
  - The mechanism is NOT-EVALUATED. So is the cause of the M128 N112/128 shortfall.
- **Other cadence facts:**
  - Narrow TS issues in a strict 2-MMA alternation (bf16 M128 N16 8/18; nvf4 10/16), with pair sums = 2 × slope. The stamps do not perturb the rate (208/208 cells).
  - Completion alternation is not general: M256 N64 bf16 completes 44/42, and M256 N128 is a flat 64.
  - M128 N96 (29 cy) completes in a 28/30 alternation while its unrolled issue stamps are a flat 29. It sits inside the single-MMA loop-overhead regime. The short loop costs 30 cy per iteration for TS; SS reaches 29.
- **Slow pairs:**
  - They are SM pairs (16,17)…(30,31); rank 1 = smid0+1 in all 31,672 cluster-cells.
  - Narrow TS gets +1 cy/MMA: the long interval of the alternation is +2. Example: e4m3 TS M128 N16 cy_max 14 vs cy 13 (`res_ts4.json`).
  - Sparse SS M128 N64 is also +1 (40 vs 39) on board abdbfa30.
  - Dense SS keeps its intervals; only intercept and latency rise, by +1 or +3.
  - Membership varies by board. b6192b85 and 966d06e8 (and 2a00e67f in the old run): clusters 11–18. b22c5753 and 926ba22a: 11 and 13–18. 091fcff5 and f70ddf7c: 12–18. abdbfa30: 11 and 14–18. The slow pairs are always inside SM16–31 and are the same whichever rank issues (`slow_cluster_boards.txt`).
  - Whether this is 2-CTA-specific is a cross-board inference: in 1-CTA TS on b80fe5f0, SMs 16–31 are normal, but that board never ran a 2-CTA cell.
- **Legality:**

| case | result | file |
|---|---|---|
| N%16 == 8, M128/256: SS N40/56 and TS N8/24 (bf16/nvf4, gated rerun); SS N8/24 (old run only) | 715 | `res_legal_n.json`, `res_legal_ts.json`; `gen/res_cg2.json` |
| N72..248 with N%16 == 8 | NOT-EVALUATED | — |
| N80…240 in steps of 16 | legal, gated | `res_legal_n.json` |
| M64 | 715 | `res_legal_m64.json` |
| .WS.2CTA, M32/64/128/256, SS/TS | 715 (the control does not separate .WS from M-illegality at M32/64) | `res_legal_ws.json`, `res_wsctl.json` |
| control: bit 83 cleared (132 words) | runs, gate 0 at M128/256 only | `ws_edit_report.json`, `res_wsctl.json` |
| sparse bf16/e4m3/s8/tf32 SS and bf16 TS, M128/256 | legal, gated. SS M128 N64 39 / N256 128; M256 N64 51 (52 block-scaled) / N256 128. TS M128 and M256: N64 32 / N256 128 | `res_legal_sp.json` |
| sparse block-scaled M128 | 715; M256 legal | `res_legal_sp.json` |
| odd CTA issuing | legal: identical slopes, stamps, gate and issuer latency | `res_swap.json` |

- **Peer (rank 1) completion slope** equals the issuer's: within 0.01 in grid/grid2/ts4 and within 0.09 in legal_n.
- **Peer arrival lag** (`swap_lag.json`):
  - The role-swap mean is 9.0–10.9 cy for a single MMA and 10.75–11.5 cy for ladder rungs.
  - Raw ping-based medians are 1.5–5 cy (rank 0 → 1) and 16–19 cy (1 → 0). A symmetric ~10 cy plus ping bias fits as well as asymmetric lags of ~3 and ~17 cy, so the direction split is NOT-EVALUATED.
  - Ping RTT is ~572 cy. Per-cluster common-clock estimates scatter from −51 to +486 cy; only the median bias (5–9 cy) is usable.
- **Mixing cta_group::1 and ::2 in one kernel** (outside the documented PTX model per the reviewed write-up; `res_conc.json`, `ana_concdiag3.json`):
  - Rank 1 issuing cta_group::1 alone into a ::2 allocation runs at the 1-CTA law, gate 0.
  - A 2-CTA burst that starts first keeps its solo time. The peer 1-CTA burst queues behind it: M256 N128 peer finishes at 2090 vs 1130 solo (its issue takes 1600 vs 661 cy), and the pair saves only 97–123 cy against serial.
  - If the 1-CTA work starts first, the 2-CTA burst is delayed 45–145 cy.
  - Longer concurrent streams hang in every shape (WorkerTimeout at 4–5 s, no CUDA error). In 32+32, rank 1's first burst completes in only 2, 43 and 3 of 74 clusters. In 12 × (16+16), 28–49 of 74 clusters complete all 12 bursts in 3 of 5 shapes. Steady-state concurrent throughput is NOT-EVALUATED.
  - The mode-1 multi-burst loop is not lock-stepped. Rank 1's per-burst period exceeds rank 0's by a median 13–85 cy (mode 0: 0.1–0.4). In incomplete clusters rank 0 is always exactly 2 bursts ahead, and the after_kill snapshot 0.26–0.31 s later agrees, so rank 0 passed a cluster barrier that rank 1 had not reached. The median start skew is 688–1081 cy. Whether the hangs follow from this is NOT-EVALUATED.
- **The peak is the same as 1-CTA.** M256 N256 = 128 cy per pair = 4096 bf16 MAC/cy/SM.

### 3.10 Small-batch table: best per-SM configuration
cy/MMA (% of the dense peak per SM, kind-independent; §3.1). Sources: §3.3–3.9 files (`gen/res_fmt_*.json`, `gen/res_bf16_ss.json`, `gen/res_mm2_coll.json`, `gen/res_sp_*.json`, `x_cg2b/laws_cg2b.json`). Percentages were computed on CPU from those cy values. "—" = not measured. 715 = illegal.

**(a) Small N (batch on N = 8..64), large M (weights on the M side, A operand).** Rows/SM: 128 unless noted.

| configuration (operand condition) | N=8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|
| 1-CTA SS M128 (A and B from smem every MMA) | 39 (10.3) | 39 (20.5) | 39 (30.8) | 40 (40.0) | 44 (54.5) | 48 (66.7) |
| 2-CTA SS M256 (each SM fetches its own 128 A rows + N/2 B rows) | 715 | 39 (20.5) | 715 | 39 (41.0) | 41 (58.5) | 43 (74.4) |
| 2-CTA SS M128 (64 rows/SM) | 715 | 19 (21.1) | 715 | 21 (38.1) | 23 (52.2) | 25 (64.0) |
| .ws SS M128 plain | — | 715 | — | 715 | — | 48 (66.7) |
| .ws SS M128 + B_KEEP (B = activations held in a collector buffer; all-reuse steady state) | — | 715 | — | 715 | — | **39 (82.1)** |
| 1-CTA SS M128 + A_KEEP (needs the same A on consecutive MMAs) | 8 (50.0) | 9 (88.9) | — | 16 (100) | — | 32 (100) |
| 1-CTA TS M128 (A resident in TMEM) | **8 (50.0)** | **9 (88.9)** | **12 (100)** | 16 (100) | 24 (100) | 32 (100) |
| 1-CTA TS M128, block-scaled kinds | 12 (33.3) | 12 (66.7) | 12 (100) | 16 (100) | 24 (100) | 32 (100) |
| 2-CTA TS M256 (all kinds) | 715 | 12 (66.7) | 715 | 16 (100) | 24 (100) | 32 (100) |
| 2-CTA TS M128 (64 rows/SM) | 715 | 13 (30.8) | 715 | 14 (57.1) | 16 (75.0) | 18 (88.9) |
| sparse 2:4 A, 1-CTA SS M128 (logical K) | — | 40 (40.0) | — | 48 (66.7) | — | **64 (100)** |
| sparse, 1-CTA TS M128 | — | 10 (160) | — | 16 (200) | — | 32 (200) |
| sparse, 2-CTA SS M256 | — | — | — | — | — | 51 (125.5) |

- **When A is fetched from smem every MMA:**
  - At N16 every dense SS option gives 20.5–21.1%.
  - At N32/48, 2-CTA SS M256 is best: 41.0/58.5%, against 40.0/54.5% for 1-CTA.
  - Best at N64 is .ws M128 + B_KEEP at 82.1%, which needs every MMA to reuse the same activation tile. Without B_KEEP, best at N64 is 2-CTA SS M256 at 74.4%.
  - Below N64 no .ws option exists: N16/32 trap, and N8/24/48 are untested. Round 3 adds e4m3/s8 traps at N16/32. N8/24/48 are still untried (§3.3).
- **When A is not re-fetched (TS or A_KEEP):** 1-CTA M128 reaches 50 / 88.9 / 100% at N 8 / 16 / ≥24. Among dense options it is the only one above 66.7% at N ≤ 24. From N32, 2-CTA TS M256 ties it at 100%.
- **2-CTA caveats.** Block-scaled 2-CTA SS M256 N64 is 43.337 cy (73.8%, not 74.4%). On slow SM16–31 pairs (§3.9), narrow 2-CTA TS is +1 cy/MMA (`x_cg2b/res_ts4.json` cy_max: M128 N16 14 vs 13, M256 N16 13 vs 12).
- **Operand-supply cost is not included.** A fresh M128 A tile is 4096 B (32 B/row for every kind). UTCCP 128x256b moves it in 64 cy at 64 B/cy/SM (`gen/res_cp.json`), which is longer than any of these MMAs. Whether UTCCP overlaps MMA issue is NOT-EVALUATED.
- **A_KEEP only helps if the same A really repeats.** It keeps A only within the reuse window (§3.6). With weights on A, A repeats only if several B (activation) tiles share one A tile.
  - It also needs a single MMA issuer per SM (round 3). With 2/4 concurrent issuing warps, or a second A_KEEP CTA on the SM, per-SM cy falls back to the plain SS law (§3.5; `x_misc2/res_cs.json`, `x_misc2/res_two_ak.json`).
  - The same holds for .ws B_KEEP: with 2/4 issuers, M128 N64 runs at 48, not 39 (`x_misc2/res_cs.json`).

**(b) Small M (batch on M; 32 or 64 rows/SM), large N (weights on the N side, B operand).**

| configuration | rows/SM | N=64 | 128 | 256 |
|---|---|---|---|---|
| 1-CTA SS M64 | 64 | 32 (50.0) | 64 (50.0) | 128 (50.0) |
| 1-CTA TS M64, or SS M64 + A_KEEP (activations kept) | 64 | 32 (50.0) | 64 (50.0) TS | 128 (50.0) TS |
| .ws SS M64 | 64 | 32 (50.0) | 48 (66.7) | **80 (80.0)** |
| .ws TS M64 | 64 | 28 (57.1) | 44 (72.7) | **76 (84.2)** (round 3, `x_misc2/res_item2.json` grp hws_ts_256) |
| .ws SS M64 + B_KEEP (weights reused across ≥2 activation tiles) | 64 | 23 (69.6) | 32 (100) | 64 (100) |
| .ws SS M32 | 32 | 28 (28.6) | 44 (36.4) | 76 (42.1) |
| .ws SS M32 + B_KEEP | 32 | 15 (53.3) | 18 (88.9) | 32 (100) |
| 2-CTA SS M128 (64 distinct rows per SM, 128 per pair) | 64 | 25 (64.0) | **32 (100)** | 64 (100) |
| 2-CTA TS M128 | 64 | 18 (88.9) | 32 (100) | 64 (100) |
| reference: 1-CTA SS M128 | 128 | 48 (66.7) | 64 (100) | 128 (100) |

- 1-CTA M64 is capped at 50% at every N by the N/2 term. A_KEEP does not lift that cap at N ≥ 64.
- With 64 rows/SM, the 100% options are:
  - 2-CTA M128: SS at N ≥ 128, TS at N ≥ 80 (TS N80 = 20 cy). This needs 128 distinct batch rows per SM pair. With 64 rows per pair, one CTA's rows are padding.
  - .ws M64 + B_KEEP at N ≥ 128. This needs ≥2 consecutive MMAs sharing a B tile.
- Without operand reuse at 64 rows, .ws M64 SS N256 (80%) is the best single-CTA option. With A (activations) resident in TMEM, .ws TS M64 N256 does better: 76 cy, 84.2% (round 3; percentage computed here from `x_misc2/res_item2.json`).
- At 32 rows/SM only `.ws` runs (non-.ws M=32 traps 715: one bf16 SS cell, `gen/sem2_result.json`; §2.4), and only .ws M32 + B_KEEP exceeds 50%.
- The prior E0548 claim "cg2 TS never beats cg1 per SM" holds only against the best cg1 at the same N. At matched 64 rows/CTA, cg2 M128 TS beats cg1 M64 TS by 1.14–2.0× at N32–128 (`wf/ana_prior_verified.md` row 30).
- Sparse is omitted from (b) because the sparse operand is A, the batch side here.

### 3.11 Single-MMA latency

**(a) t0 → observed completion (`single_done`: one MMA, loop tail, UTCBAR, mbarrier wait)** (`wf/ana_latency_verified.md` §5). single_done = single_min in all 323 cells. Round-3 cells: `x_misc2/res_item2.json`, `res_item2b.json`, `res_b3.json` (same cubin family, tc5_mma_all patch 3, for item2/item2b).

| group (file) | law (cy) | cells | misses |
|---|---|---|---|
| SS f16/tf32/bf16 (`gen/res_fmt_ss.json`, `gen/res_bf16_ss.json`) | 88 + 16·[M128] + N/2 | 39 + 48 | 0 |
| SS e4m3/e5m2/e2m3/e3m2/e2m1 | 85 + 16·[M128] + N/2 | 37 | 0 |
| SS s8/u8 | 91 + 16·[M128] + N/2 | 36 | 0 |
| SS mxf8/mxf4/nvf4 (M128) | 102 + N/2 | 30 | 0 |
| TS bf16/tf32 (M64 = M128) | **78 for N ≤ 24, else 70 + N/2** (round 3) | 38 + 64 bf16 N-step-8 (`x_misc2/res_item2.json`) + 2 tf32 N56/248 (`x_misc2/res_item2b.json`) | 0 (re-derived here). The earlier max(78, 70 + N/2) missed 3: N24 78 vs 82 (bf16 M64, bf16 M128, tf32 M64) |
| TS e4m3 | **77 for N ≤ 24, else 69 + N/2** | 18 + 32 (`x_misc2/res_item2.json`) | 0. Earlier max(77, 69 + N/2): 1 miss, M64 N24 77 vs 81 |
| TS s8 | **84 for N ≤ 24, else 75 + N/2** | 18 + 18 (`x_misc2/res_item2.json`) | 0. Earlier max(84, 75 + N/2): 1 miss, M64 N24 84 vs 87. N%16 == 8 with N ≥ 40 traps (§3.3) |
| TS mxf8/mxf4/nvf4 (M128) | **77 for N ≤ 16; 72 + N/2 for 24 ≤ N ≤ 128; 74 + N/2 for N ≥ 136** | 26 + 32 nvf4 (`x_misc2/res_item2.json`) + 2 mxf8 (`x_misc2/res_item2b.json`) | 0. Earlier max(77, 72 + N/2): 9 misses, N16 77 vs 80 ×3, N192 170 vs 168 ×3, N256 202 vs 200 ×3 |
| .ws SS h / q / i, M32 | 82 / 79 / 85 + N/4 | 9 | 0 |
| .ws SS h / q / i, M64 | 90 / 87 / 93 + N/4 | 9 | 0 |
| .ws SS h / q / i, M128 | 104 / 101 / 107 + N/2 | 9 + 3 (round-3 ws_ref repeats: 136/168/232) | 0 |
| .ws TS bf16, M32/M64 | 72 + N/4 | 4 + 2 (round 3: N256 136/136) | 0 |
| .ws TS bf16, M128 | 70 + N/2 | 2 + 1 (round 3: N256 198) | 0 |
| .ws TS e4m3 (qws_ts), M32/M64 / M128 (round 3, `x_misc2/res_b3.json`) | 70 + N/4 / 68 + N/2 | 6 / 3 | 0 |
| .ws TS s8 (iws_ts), M32/M64 / M128 (round 3, `x_misc2/res_b3.json`) | 77 + N/4 / 75 + N/2 | 6 / 3 | 0 |

- **Fit totals.** SS + .ws: 223/223 exact.
  - Round 3 adds SS M128 N56/72/248 at 9/9 (bf16 104, e4m3 101, nvf4/mxf8 102 + N/2) and .ws at 24/24 (computed here).
  - TS: the max() laws fit 86/100, |resid| ≤ 4. The step laws above fit 100/100 `gen/res_fmt_ts.json` cells (re-derived here) and 150/150 round-3 cells. The nvf4 N ≥ 136 branch is in-sample, from round 3.
  - N24 completes as fast as N ≤ 16 (the floor), although its throughput is N/2 = 12.
  - TS has no M dependence: bf16 M64 = M128 at all 32 N-step-8 points. SS M128 − M64 = 16 for every kind.
- **REFUTED: the alternative max(F, a + 8·⌊N/16⌋)** ("N rounded down to a multiple of 16").
  - It fit 74/74 h/q/i TS cells in `wf/ana_latency_verified.md`.
  - At N%16 == 8 with N ≥ 40 it misses 28/28 bf16/e4m3 M128 cells and 14/14 bf16 M64 cells, because the measured value is a + N/2. For example, bf16 N40 = 90, not 86 (`x_misc2/res_item2.json`; `wf/gpu3_misc2_reviewed.md`).
- **Sparse vs dense, computed here from `gen/res_sp_*.json` against the dense stores:**
  - SS: dense + 2 in 65/65 cells.
  - TS h/q/i: +2 at N ≥ 32 (32/32) and +0 at N ≤ 16 (12/12, floored).
  - TS block-scaled: +0 (15/15).
  - .ws M128: +2 (6/6).
  - .ws M32/M64: the dense intercept + N/2 instead of + N/4 (12/12).

**(b) Commit → arrival.**
- **1-CTA bf16 SS** (`x_alloc/res_al2_cm_B2.json`, re-read; `wf/gpu_alloc_reviewed.md` §5). The test issues k MMAs in a rolled loop, then a UTCBAR, then waits.

| k | M128N256 (128 cy) commit→arrive / t0→arrive | M128N64 (48) | M64N64 (32) |
|---|---|---|---|
| 1 | 196 / 223 | 100 / 127 | 84 / 111 |
| 2 | 296 / 351 | 120 / 175 | 88 / 143 |
| 4 | 496 / 607 | 160 / 271 | 96 / 207 |
| 8 | 875 / 1119 | 240 / 463 | 112 / 335 |
| 16 | 896 / 2143 | 315 / 847 | 144 / 591 |
| 64 | 896 / 8287 | 315 / 3151 | 235 / 2127 |

  - **Arrival law: exact at all 24 points in the file** (k = 1/2/3/4/8/16/32/64 × 3 shapes, re-checked; `wf/gpu_alloc_reviewed.md` counts 21). Arrival is observed at t0 + T1 + (k−1)·cy, with T1 = 223/127/111. `single_done` (232/136/120) = T1 + 9.
  - **Loop issue cost.** The rolled loop (MMA + IADD3 + ISETP + BRA) issues at 25 + 28·(k−1) cy until the tcgen05 queue backs up: t1−t0 = 25/53/81/109/221 for k = 1/2/3/4/8 at all three shapes. At k = 16 it is 1141 for M128N256 and 506 for M128N64. M64N64 stays on the line through k = 32 (445/893) and reads 1882 at k = 64.
  - **UTCBAR issue.** It costs 2 cy, but stalls to 23 (k = 8) and 106 (k ≥ 16) at M128N256, to 26 (k ≥ 16) at M128N64, and to 10 (k = 64) at M64N64.
  - **Commit→arrive plateaus** at 896 (= 7·128) and 315 cy for the two M128 shapes. M64N64 departs from the linear trend only at k = 64 (235 vs 336), so no plateau is established there.
  - **Round 3 (x_misc2 item 5): NOT-EVALUATED, not re-run.** The UTCBAR issue cost, arrival vs outstanding MMAs and the cta_group::1 MULTICAST in a cluster were skipped as already settled by `x_alloc` (this block; `wf/gpu_alloc_reviewed.md` §5, §7). They are 3 NOT-EVALUATED entries in `x_misc2/verdicts.json`. That evidence covers bf16 SS only, so TS commit arrival vs k remains open.
- **Empty commit:** 57 cy on a fresh kernel; ≤ 61–62 cy after issue when no MMA ran since the last waited commit. Every UTCBAR arrives; the old "dedup" claim is REFUTED (README commit rule; `gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`).
- **2-CTA, cluster medians of t2 − tc** (`x_cg2b/latency_fit.json`, `latency_fit_ca.json`):

| form | commit→arrival | bf16 t0→arrival at N = 16 / 64 / 128 / 256 |
|---|---|---|
| SS M256 | 102 + N/2 (N16: 114) | 150 / 170 / 202 / 266 |
| SS M128 | 81 + 3N/8 for N ≤ 128; 97 + N/4 for N ≥ 128 | 123 / 141 / 165 / 197 |
| TS M256 | 70 + N/2 (N16: 82) | 116 / 136 / 168 / 232 |
| TS M128 | 78 + N/4 | 116 / 128 / 144 / 176 |

  - Kind offsets on commit→arrival: e4m3 0; SS block-scaled +3; s8 −3; TS nvf4/mxf8/mxf4 +3. TS M256 block-scaled is +5 instead of +3 at N ≥ 144 for nvf4 and at N256 for mxf8/mxf4 (`wf/gpu2_cg2b_reviewed.md`; reading it as +3 then +5 more misses all 8 nvf4 N ≥ 144 points by 3).
  - Retrodiction (computed here): the four laws with these offsets fit 208/208 (group, N) points of `x_cg2b/latency_fit.json` (SS bf16/e4m3/s8/mxf8/mxf4/nvf4 and TS bf16/nvf4, M128 and M256). This is in-sample: the N16 values and the offsets were fitted on the same data.
  - t0 → commit issue is 34–36 cy (51 for s8).
  - These are harness-specific absolute values. Do not compare them 1:1 with the 1-CTA `single_done` (different code-gen).

**(c) LDTM-poll visibility per column** (`gen/res_mm2_lat.json`, 72 cells, zero spread over 1184 samples; `wf/ana_latency_verified.md` §1–4). A loop polls LDTM on one column until any lane leaves the sentinel. first_visible (fv) = c + 52·polls, so each column is resolved only to the 52-cy poll period: visibility lies in (fv − 52, fv].

| form | M | fv(polls): N16 c0 | N256 c0 | N128 c127 | N256 c255 | commit_wait N256 c0 |
|---|---|---|---|---|---|---|
| h_ss bf16 | 128 | 159 (3) | 160 (3) | 212 (4) | 264 (5) | 230 |
| h_ss bf16 | 64 | 108 (2) | 108 (2) | 160 (3) | 264 (5) | 214 |
| h_ts bf16 | 64 = 128 | 106 (2) | 106 (2) | 158 (3) | 210 (4) | 196 |
| q_ss e4m3 | 128 | 158 (3) | 159 (3) | 209 (4) | 261 (5) | 227 |
| q_ss e4m3 | 64 | 106 (2) | 107 (2) | 157 (3) | 261 (5) | 211 |
| i_ss s8 | 128 | 165 (3) | 166 (3) | 218 (4) | 270 (5) | 235 |
| i_ss s8 | 64 | 114 (2) | 114 (2) | 166 (3) | 270 (5) | 219 |
| qs_ss mxf8 / o4_ss nvf4 | 128 | 157 (3) | 158 (3) | 210 (4) | 262 (5) | 228 |

- **Column 0 does not depend on N.** It takes the same poll count at every N from 16 to 256: 2 polls for M64 SS and TS, 3 for M128 SS. Writeback is progressive: at M64 N256 col 0 was readable ≥ 60 cy before the MMA finished, assuming completion → observed ≤ 46 cy. The timestamped probe (c2) shows this directly, without the assumption.
- **Kind shifts the loop timeline, not the poll count.** Against h_ss, i_ss is +6 in all 14 cells, qs/o4 −2, h_ts −2/−3, and q_ss −1 to −3.
- **The i_ss +6 is a code-scheduling artifact: CONFIRMED (round 3).**
  - **Cause.** In the patched `tc5_mm2` cubin, the CS2R that reads t0 just before the MMA has stall S15 in lat_i_ss, against S9 in lat_h_ss (S6 in q_ss/qs_ss/o4_ss, whose MMA is S3; S7 in h_ts) (`x_misc2/dis/tc5_mm2_lat_dis.json`, sha256 only, rows 541–547). The scheduler keeps 32 cy between the idesc R2UR and UTCIMMA, but only 16 cy before UTCHMMA.
  - **Stall sums.** CS2R + MMA stalls are h_ss 11, i_ss 17, and 9 for q_ss, qs/o4 and h_ts. They reproduce i_ss +6 in 14/14 cells and qs/o4 −2 in 16/16.
  - **Not explained:** q_ss −1 at col 0 and −3 at col N−1, and h_ts −3 at M128 N64 c63. A constant stall shift cannot produce column-dependent offsets, so these residuals are NOT-EVALUATED.
  - **Silicon check.** The decisive evidence is the equal-stall probe (c2). With S1/S1 stalls, i_ss intervals equal h_ss in 6/6 cells, and i_ss commit completion is 1 cy earlier: 221 vs 222 at N256, 125 vs 126 at N64 (`x_misc2/res_lat4.json`, `x_misc2/an_lat4b.json`).
- **commit_wait = max(fv + 46, a_lat + N/2)** holds in 72/72 cells (and 16/16 in the old run). 62 cells are commit-latency-limited (t2 − t1 = 46); the 10 N256 c0 cells are completion-limited and define a_lat by construction, so the N/2 slope is not independently tested by this probe.
- **Column law.** Column c becomes visible at ≈ T_done(N) − (N−1−c)/2 + δ. A common slope b ∈ [0.426, 0.557] is feasible (b = 0.5 in every group). δ ∈ [7.5, 10.5] in the loop-exit frame reproduces 72/72 poll counts. The sharper timestamped probe (c2) pins the slope (h_ss M128 N256: b ∈ [0.496, 0.509] over 10 columns) and gives first-visible times in the t0 frame. The true TMEM-write time remains NOT-EVALUATED (c2).

**(c2) Per-column first-visible time from a timestamped, dithered probe** (round 3). Sources: `x_misc2/an_lat4b.json` (from `x_misc2/raw/raw_lat4_0.json`, sha256 only) and `x_misc2/res_lat4.json`; artifact tc5x_misc2_7, generator `x_misc2/gen_lat4.py`; review `wf/gpu3_misc2_reviewed.md`.
- **Method.**
  - Warp 0 issues one MMA after a 0–63-NOP dither sled.
  - Warps 1–3 each poll their own lane quadrant with LDTM, starting 259–356 cy before t0, and record a `%clock` per poll. No sample hit on the first poll or reached the poll limit.
  - Each cell uses 74 CTAs × 64 dithers × 3 quadrants; there are 119 (form, N, column) cells.
  - t0 is the CS2R 1 cy before the MMA (stalls S1/S1 in every form). Only samples with tm − t0 = 2 are kept. For TS and block-scaled SS that is ~49% of samples, which thins the dither coverage.
  - All 119 intervals are consistent (L < U).
- **Frame.** The recorded poll timestamp is a CS2R taken 14 cy of static stalls **before** the LDTM issues (CS2R S1, R2UR S1, VIADD S5, ISETP S7; `x_misc2/dis/tc5x_misc2_7_dis.json`, sha256 only).
  - Values below are in that poll-timestamp frame. Add 14 for the LDTM-issue frame.
  - The LDTM issue→sample offset, and so the true TMEM-write time, is NOT-EVALUATED.
- **Earlier probe versions:**
  - **Probe v1** (`x_misc2/gen_lat2.py`, `x_misc2/res_lat2.json`) is REFUTED as an absolute-time probe.
    - Its dither block costs ≥ 156 cy (td ≥ 162 after t0), so the first poll already saw D in 116/119 cells. qs/o2/o4_ss N256 c255 had polls {1, 2}.
    - It gives only upper bounds: every probed column is visible by 176 (q_ts) to 200 cy after t0.
    - Its match of tm − t0 to the CS2R + MMA stall bits in all 14 forms is near-tautological.
  - **Probe v3** (`x_misc2/gen_lat3.py`) never ran. Every build was refused with `live_out_def_in_region UMOV UR12, URZ` (`x_misc2/build_5_try*_refused.log`).

Column law V(c) = a + c/2, in cy after t0:

| form | a, poll frame | a, LDTM-issue frame | notes |
|---|---|---|---|
| SS M128 bf16 | (41, 42] | (55, 56] | slope b ∈ [0.496, 0.509] over 10 columns of h_ss N256; same a at N64 |
| SS M128 s8 / e4m3 | (41, 42] at N64 | (55, 56] at N64 | intervals identical to h_ss at the same columns; the 3-column N256 fit alone gives only (33, 44] |
| SS M128 block-scaled (mxf8/mxf4/nvf4) | (42, 43] | (56, 57] | |
| SS M64 bf16 | (25, 26] | (39, 40] | |
| TS bf16/e4m3 (M64 = M128) | (9.5, 10] | (23.5, 24] | pinned by N64; the N256 cells have 22–27-cy intervals |
| TS s8 (i_ts) | (9, 9.5] | (23, 23.5] | |
| TS block-scaled | (12.5, 13] at N64; (14, 15] at N256 | +14 | column 0 moves with N here |
| .ws M64 SS | (27, 28] | (41, 42] | b ∈ [0.489, 0.511] at N256 over N/2 = 128 columns |
| .ws M64 TS | (11, 12] | (25, 26] | slope not measured (0.36–0.71 feasible); a assumes 0.5 and rests on one narrow column |
| .ws M128 SS / TS (N64) | (37.5, 42.5] / (9.5, 10] | +14 | consistent with dense M128 SS / TS |

h_ss M128 N256 column intervals (poll frame): c0 (32,44], c16 (49,50], c32 (57,58], c64 (73,74], c96 (89,90], c128 (97,109], c160 (121,123], c192 (137,139], c224 (153,155], c255 (160,172].

- **.ws M32 is not one line.** NOT-EVALUATED as a law (`x_misc2/an_lat4b.json`):
  - hws_ss writes about 1 TMEM column per cy: N64 slope 1.0–1.4 cy/col; at N256, c0 (23,24], c32 (55,56], c63 (82,84].
  - hws_ts M32 N64 is ≤ 0.57 cy/col (c8 (24,26], c15 (27,28]).
  - hws_ts M32 N256 has a feasible slope of [0.813, 1.322].
- **Writeback is progressive: CONFIRMED directly.** At M ≥ 64, column 0 is visible about N/2 cy before the last column (2 columns per cy).
  - Example: h_ss M128 N256 c0 is visible by ≤ 44 cy and c255 in (160, 172], while commit-observed completion is 222.
  - Column 0 does not depend on N for SS (same a at N64 and N256). The dense TS N256 cells are too wide to tell.
  - Block-scaled TS a moves by ~2 cy between N64 and N256. That is consistent with its +2 single_done step at N ≥ 136 (§3.11a), an inference.

Commit-observed completion vs the last column:

| cell | t2 − t0 (cw_med) | V(last col), poll frame | gap, poll frame | gap, LDTM-issue frame |
|---|---|---|---|---|
| SS M128 N256 | 222 | ≈ 169.5 | ≈ 52.5 | ≈ 38.5 |
| SS M64 N256 | 206 | ≈ 153.5 | ≈ 52.5 | ≈ 38.5 |
| TS N256 | 190 | ≈ 137.5 | ≈ 52.5 | ≈ 38.5 |
| .ws M64 SS N256 | 144 | ≈ 91.5 | ≈ 52.5 | ≈ 38.5 |

- These t2 − t0 values belong to the lat4 cubin; compare within one cubin (§3.11d). Other forms in `x_misc2/res_lat4.json`:

| form | t2 − t0 |
|---|---|
| i_ss M128 N64 / N256 | 125 / 221 |
| block-scaled SS M128 N64 / N256 | 127 / 223 |
| i_ts N64 / N256 | 93 / 189 |
| block-scaled TS N64 / N256 | 97 / 195 |
| hws_ss M32 N64 / N256 | 88 / 136 |
| hws_ts M32 and M64, N64 / N256 | 80 / 128 |

**(d) Build and harness dependence of absolute latency (±1–3 cy; slopes never move).**
- `gen/res_bf16_ss.json` (cubin tc5_mma_all) gives 88/104 + N/2. `gen/run1/res_bf16_ss.json` (tc5_mma_h, now lost) gives 89/105: −1 cy in 48/48 cells, with identical cy.
- The lat harness reads −2 against the fmt harness (s8: 0).
- `x_masks/res_exp4.json` h_ts base gives 77/101/133/197 against `gen/res_fmt_ts.json` 78/102/134/198 (−1).
- 2-CTA new-minus-old intercepts on the same cells are +2 (bf16), +3 (e4m3, block-scaled, TS nvf4) and +11 (s8) (`x_cg2b/icpt_check.txt`).
- Treat absolute single-MMA latencies as ±3 cy across builds (s8 2-CTA intercept: +11); compare only within one cubin.

### 3.12 README statements this section corrects
- "MMA throughput (issue-limited, 1 issuing warp per SM)": the pipe is per-SM, and the issue slope only mirrors back-pressure (§3.5). REFUTED.
- .ws table "M=128: 48/74/138" without an SS/TS split: hws_ts misses 3 cells (§3.2).
- "WS, M=64: 16+N/4" (round 3): it also mispredicts .ws TS M64 at N256 (80 vs 76) and qws_ts/iws_ts M64 at N64/128/256 (32/48/80 vs 28/44/76). The replacement max(12+N/4, (M+N)/4 [SS], N/2+10 [M128]) hits 21/21 round-3 TS cells out of sample (§3.2). REFUTED for TS.
- "single MMA 89+N/2 (M64), 105+N/2 (M128)": these hold only for the lost tc5_mma_h build. Current files give 88/104 for f16/tf32/bf16, with per-kind offsets (§3.11a). "TS ≈ 70+N/2" is floored at 78/77/84 for N ≤ 24.
- Round 3 refines "TS ≈ 70+N/2" further (§3.11a). bf16/e4m3/s8 are 78/77/84 for N ≤ 24 and otherwise 70/69/75 + N/2, including N%16 == 8. Block-scaled is 77 (N ≤ 16), 72 + N/2 (24–128) and 74 + N/2 (≥ 136).
- "LDTM-poll ≈ 107 + 0.53·col (col 0 at 107, col 255 at 242)" is stale. It is two poll-grid points of the superseded 34-cy-period run. Current: col 0 = 158 (3 polls), col 255 = 262 (5 polls) for nvf4 M128 N256.
  - Round 3, timestamped probe: nvf4 M128 N256 c0 (42,43] and c255 (169,171] cy after t0 in the poll frame (+14 at LDTM issue).
  - The fitted slope range [0.495, 0.505] excludes 0.53 (`x_misc2/an_lat4b.json`).
- Legality "N = 8/24/40 are legal at M=128" does not hold for kind::i8. s8/u8 N40, and every N%16 == 8 with N ≥ 40, trap 715 in SS and TS at M64 and M128 (§3.3).
- Legality "WS with N ∈ {16, 32, 96} traps": N72/80/112/144/192/224 also trap, as do e4m3/s8 at 16/32/96. The legal set among the N tried is {64, 128, 256}; untried N are NOT-EVALUATED (§3.3).
- Cell counts:
  - mm2_multi is 47 (not 48);
  - mm2_coll is 45 (not 46);
  - mm2_lat is 72 (not 73);
  - cg2 is 138, with 10 ILLEGAL_INSTRUCTION (not 141/141). The README figures were log line counts.

### 3.13 Not measured / still open after round 3
Round 3 (`x_misc2`) has finished, and its results are merged into §3.1–3.12. Source: `wf/gpu3_misc2_reviewed.md`, which overrides `wf/gpu3_misc2_findings.md`.

`x_misc2/verdicts.json` lists 48 entries: 41 CONFIRMED, 2 REFUTED and 5 NOT-EVALUATED. The review downgrades two of the CONFIRMED entries to unsupported extrapolations, and this section reports them as NOT-EVALUATED:
- ".ws N is only {64, 128, 256}" as a universal law;
- "a dense M=32 bkeep sweep is impossible".

- **Settled by round 3:**
  - the timestamped column probe and the i_ss +6 (§3.11c, c2);
  - .ws legality at N72–224 and for e4m3/s8 at N16/32/96, plus hws_ts N256 and qws/iws_ts (§3.2, §3.3);
  - block-scaled TS at M64 (715);
  - TS cy and single_done at N steps of 8 (§3.2, §3.11a);
  - kind::i8 N%16 == 8 legality at M64/M128 (§3.3);
  - A_KEEP on TS, and collector use across warps and CTAs (§3.5, §3.6);
  - two CTAs per SM (§3.5);
  - the guard-false MMA cost (§3.7).
- **Attempted but not settled (NOT-EVALUATED):**
  - **A plain MMA from another warp as the collector evictor.** The per-warp if/else builds were refused (`multi_entry_region`), and the predicated substitute is confounded.
  - **The LDTM issue→sample offset**, and so the true TMEM-write time per column.
  - **Writeback slopes:** a .ws M32 column-write law (hws_ss ≈ 1 col/cy; hws_ts N64 ≤ 0.57 cy/col) and the .ws M64 TS slope (0.36–0.71 feasible).
  - **The residual q_ss −1/−3 and h_ts −3 offsets** of the old poll probe.
  - **The guard-false MMA:** whether it drops the collector or only occupies the pipe.
  - **.ws coverage gaps:** the M32 bkeep N sweep, and .ws legality at the 20 untried multiples of 8.
  - **Two-CTA timing:**
    - per-rung overlap and rendezvous skew;
    - single-MMA completion under contention (A_KEEP M128 N16 single_med 151 vs 112 cy, `x_misc2/res_two_ak.json`).
  - **Per-issuer D in the TS A_KEEP 2/4-issuer cells** (only warp 0 is checked).
  - **Writes beyond N or column mis-mapping at N%16 == 8**, which the column-0/N−1 gate cannot detect.
- **Not covered by round 3:**
  - kind::i8 N%16 == 8 at other M, at cta_group::2 and on sparse forms;
  - TS commit arrival vs outstanding MMAs. The UTCBAR item was skipped as settled by x_alloc, which covers bf16 SS only.
- **UTCBAR:** cta_group::1 UTCBAR.MULTICAST inside a 2-CTA cluster is measured: issue 2 cy, local arrival 122 cy after the commit for masks 1 and 3; mask 2 reaches only the peer (`wf/gpu_alloc_reviewed.md` §7).
- **NOT-EVALUATED with no run planned:**
  - alternating B_KEEP fill/reuse cost;
  - the first shifted reuse after an unshifted fill;
  - UTCCP/MMA overlap;
  - 2-CTA lane-mask throughput;
  - mechanisms of the 3-MMA cycle and of the M128 N112/128 shortfall;
  - steady-state concurrent cta_group::1+::2 streams;
  - UTCBAR.2CTA(.MULTICAST) timing, and UTCBAR arrival beyond k = 64 outstanding MMAs;
  - B300 (sm_103a) for every item here except the separate B300 sample.

## 4. Semantics: arithmetic, sparsity, modifiers, collectors

B200 (sm_100a) only; no cell in this section ran on B300. Each D cell is compared bit-exactly (as uint32) with a numpy model or an exact expected value. The model reads the operands back from the smem/TMEM images that were actually uploaded. A CPU verifier or reviewer re-derived every claim from the raw dumps (`wf/semur_numerics_verified.md`, `wf/gpu_sparse_reviewed.md`, `wf/gpu_scaled_reviewed.md`, `wf/gpu_masks_reviewed.md`, `wf/gpu_blockscale_reviewed.md`, `wf/gpu3_num2_reviewed.md`, `wf/gpu3_misc2_reviewed.md`), and their corrections are applied here.

Trap codes: 715 = CUDA_ERROR_ILLEGAL_INSTRUCTION, 716 = CUDA_ERROR_MISALIGNED_ADDRESS, 700 = CUDA_ERROR_ILLEGAL_ADDRESS. The round-3 numerics run `x_num2` has finished. Every item this section formerly marked **round-3 pending** now carries its x_num2 result, or an explicit NOT-EVALUATED with the reason (summary in §4.10). The round-3 run `x_misc2` has also finished. Its i8 shape traps (§4.3) and its collector-sharing and guard-predicate results (§4.9) are integrated from `wf/gpu3_misc2_reviewed.md`, which wins over `wf/gpu3_misc2_findings.md`. All 77 x_misc2 traps were 715, each in a one-cell item, and nothing hung (`wf/gpu3_misc2_reviewed.md`).

**x_num2 instrument** (`wf/gpu3_num2_reviewed.md`; where it differs from `wf/gpu3_num2_findings.md`, the review wins).
- Artifact `tc5x_num2_1`, patch 2, cubin sha256 f0537434…e087 (`x_num2/cub/`, `x_num2/tc5x_num2_1.patches.json`), built by `x_num2/gen_num2.py`. Plain kernels `sem2_{h,q,i}_{ss,ts}` at cta_group::1, M=128, N=64, K-major, no swizzle, LBO 128, SBO 256.
- Mode 1 runs MMA(UPT) on a per-cell D-init image, so C can differ per cell. Mode 3 runs MMA(!UPT). When a case has no C, its D-init image is all zeros, so a +0 read in mode 3 cannot be told from an unwritten D.
- Each case is one 128×64 dump, scored bit-exactly as uint32 against exact Python-integer models with named alternatives (`x_num2/n2lib.py`). f16 results must sit in the low 16 bits with the high half 0.
- Files: per-batch scores in `x_num2/e1_result.json` … `x_num2/e7_result.json`; raw run returns in `x_num2/raw/eN_*.json`; dumps and inputs in `x_num2/eN_hw.pkl` and `x_num2/eN_cases.pkl`.
- The 7 batches ran on 8 B200 boards (`x_num2/raw/eN_*.json`): e1 e7c0616f; e2 e46c0703 and cd51b308; e3 63703f8e; e4 49860e0e; e5 3718f6d1; e6 2483a72a; e7 35fa8594.
- `x_num2/verdicts.json` has 81 entries: 72 CONFIRMED, 7 REFUTED (the rejected alternatives) and 2 NOT-EVALUATED (`x_num2/verd.log`).
- Every x_num2 trap was 715, in a one-cfg item with a 3 s timeout. No hangs.

**Provenance gap (§4.1–4.3, §4.4 SF map; also some x_blockscale and x_scaled cells).**
- The sem3–sem6 TMEM dumps are not committed; their sha256 values are in `gen/LARGE_ARTIFACTS.sha256`.
- sem5 and sem6 have no result JSON in `gen/`.
- The CPU re-derivation scripts and logs that `wf/semur_numerics_verified.md` cites (`v/*.log`, `an/*.log`) sit in an uncommitted working copy.
- Numbers marked † were read directly from those logs and do not appear in the verified write-up.
- Some numbers exist only as recomputations from uncommitted raw pickles (sha256 in the per-directory `LARGE_ARTIFACTS.sha256`):
  - the full-cell exp16 accumulator scores (`x_blockscale/exp16.pkl`);
  - the per-32-element LAW-O alternative (`x_blockscale/exp9_arith.pkl`);
  - the 5/8192 model-free discrimination count (`x_scaled/raw/p2_dinit_outs.pkl.z`).
- Numbers marked ‡ come only from the x_num2 reviewer's independent model, as reported in `wf/gpu3_num2_reviewed.md`. The reviewer's scripts are not in the record.

### 4.1 Element formats, packing, conversions

**Dense formats** (idesc a/b format codes, kind::f8f6f4). Coverage counts are the codes the hardware actually read (`wf/semur_numerics_verified.md` §3, `v/layout_check.log`).

| code | format | encoding | smem layout | codes exercised | verdict | evidence |
|---|---|---|---|---|---|---|
| 0 | e4m3 | bias 7; 0x7e = 448 | 1 B/element | sem3: 164 (±0 incl. 0x80, normals 2^-6..16). sem5: 238 incl. ±448, no zero or subnormal | CONFIRMED | `wf/semur_numerics_verified.md` §3 |
| 1 | e5m2 | bias 15 | 1 B/element | 84 (±0, normals 2^-6..16) | CONFIRMED | same |
| 2 | **E3M4** | bias 3, has subnormals; only 0x7f/0xff are NaN | 1 B/element | Exhaustive uniform sweep of all 256 codes on A and B, block-scaled and dense: 127/128 and 254/256 match, and the only misses are the NaN codes 0x7f/0xff (`x_blockscale/exp7.log`). Random block-scaled: 116 codes (0x00..0xd8), 16384/16384 for A=fmt2 and for B=fmt2 (`x_blockscale/an5c_e3m4.json`). Dense random data (x_num2 `mixed_e3m4xe3m4`): 8192/8192; reading code 2 as e4m3 or e5m2 scores 0 ‡. Dense NaN codes: 2432/2432 cells give 0x7fffffff | CONFIRMED (block-scaled and dense) | `x_blockscale/exp7.log`, `x_blockscale/an5c_e3m4.json`, `x_num2/e1_result.json`, `x_num2/extra_result.json` (`e3m4_nan`) |
| 3 | e2m3 (fp6) | subnormals decoded | chunk16 | 64/64 | CONFIRMED | `wf/semur_numerics_verified.md` §3 |
| 4 | e3m2 (fp6) | subnormals decoded | chunk16 | 58/64 (±20/24/28 never drawn) | CONFIRMED | same |
| 5 | e2m1 (fp4) | subnormals decoded | chunk16 | 16/16 | CONFIRMED | same |
| 6, 7 | — | 715 (block-scaled on A and B; dense tested on A only) | — | — | — | `x_blockscale/exp5.log` (block-scaled), `x_blockscale/exp7.log` (dense) |

**chunk16 packing** (fp6/fp4):
- Each 16-B chunk of a K-major row holds 16 consecutive K elements.
- The elements are bit-packed LSB-first into the first 16·nb/8 bytes, read as one little-endian integer: element i sits at bits [i·nb, (i+1)·nb). fp4 uses bytes 0–7 (element 2j in the low nibble of byte j); fp6 uses bytes 0–11.
- Bytes 8–15 (fp4) and 12–15 (fp6) are **ignored** padding.
- So a K=32 row takes 32 B for every f8f6f4 type, the same as fp8. CONFIRMED.
- Evidence (`wf/semur_numerics_verified.md` §3):
  - Read as chunk16, all 9 sub-byte dumps give 8192/8192, including the "wrong" D values of the `byte`/`byte_hi` images.
  - Byte, byte_hi and dense 32-element readings score 0–35/8192.
  - The `byte`/`byte_hi` images have nonzero padding: 3028/3072 (e2m3), 3004/3072 (e3m2) and 5773/6144 (e2m1) image padding bytes. In the bytes the MMA reads, 1514/1536, 1510/1536 and 2885/3072 are nonzero.
  - The D of 'e2m1 byte' and 'e2m1 byte_hi' is bitwise identical.
- **K order inside a chunk:**
  - fp4 LSB-first is CONFIRMED by the mixed test A=e4m3 × B=e2m1. LSB-first scores 8192; MSB-first, byte, byte_hi and dense all score 0.
  - fp6 LSB-first is CONFIRMED by x_num2, using a byte-format partner. A=e4m3 × B=e2m3, e4m3 × e3m2, e2m3 × e4m3 and e5m2 × e2m3 each score 8192/8192 LSB-first and 0 MSB-first-in-chunk (`x_num2/e1_result.json`, `mixed_*`).
  - fp4 is re-confirmed the same way: e2m1 × e5m2 and e3m4 × e2m1 score 8192 against 0 (same file).
  - The order is invisible when both operands are sub-byte: e3m2 × e2m1 and e2m1 × e2m3 score 8192 under both orders (same file).
- **fp6/fp4 subnormals** are decoded, not flushed: CONFIRMED. The FTZ alternative scores 5–732/8192.
- **−0 inputs:** −0 codes were drawn (e4m3/e5m2 0x80 among the 164/84 codes read; fp4 0x8 among the 16) and act as zero products under the law. An all-(−0) sum gives +0 for F32 output (x_num2, §4.2); for F16 output its sign is NOT-EVALUATED.
- **fp8 subnormal, NaN/Inf and large-exponent inputs** (x_num2, F32 accumulator; scores /8192):
  - **Subnormals** are decoded exactly, not flushed: CONFIRMED. `e4m3_subnormal_negzero` (A codes 0x00–0x07 with random sign) scores 8192; the input-FTZ model scores 512 (`x_num2/e1_result.json`).
  - **e4m3:** 0x7f and 0xff are NaN (D = 0x7fffffff), and e4m3 has no inf. `special_e4m3` scores 8192, against 3770 for a model that outputs 0x7fc00000 NaN (`x_num2/e1_result.json`). 0x7f fed 1326 cells and 0xff 1751 ‡. Decoding 0x7f as the finite value 480 scores 4170 ‡.
  - **e5m2:** 0x7c/0xfc are ±inf. 0x7d, 0x7e, 0x7f and 0xfe are NaN (561, 438, 510 and 220 cells ‡). `special_e5m2` scores 8192 against 805 (`x_num2/e1_result.json`).
  - e5m2 0xfd and 0xff never appeared in any input: NOT-EVALUATED. The review corrects the findings' "0xfd–0xff are NaN".
  - **E3M4** (code 2): see the table above.
  - **Large e5m2 exponents** follow the law 8192/8192:
    - `anchor_e5m2`: B codes 0x5c–0x7b, i.e. 2^8 up to 57344, the largest finite e5m2 (`x_num2/e1_result.json`);
    - `gridF_f16acc_e5m2` and `gridF_f32acc_e5m2`: A up to 1.75·2^15 (`x_num2/e4_result.json`).
- **Harness consequence.**
  - The uniform "ONE" fills in `gen/kinds.py` decode under chunk16 to 8.5 / 40.28125 / 16 per K=32 SS MMA for e2m3 / e3m2 / e2m1 (TS: 10 / −6.5 / 4; `x_scaled/p1g_result2.json`).
  - Commit 6452bd15 still had bad ≠ 0 for those cells.
  - The current record uses these expects, and the cells pass with bad 0 (`gen/res_fmt_ss.json`, `gen/gate_sw_fmt_py_ss.log`).

**Mixed A/B formats.**

| test | result | evidence |
|---|---|---|
| Dense A=e4m3 × B=e2m1 (idesc 0x08101410; A byte, B chunk16) | 8192/8192, CONFIRMED | `wf/semur_numerics_verified.md` §4 |
| Sparse A=e4m3 × B=e2m1, M=128 and M=64 | exact, CONFIRMED | `x_sparse/expVAL2.json` |
| Block-scaled mxf8f6f4, all 25 A×B pairs of {e4m3, e5m2, e2m3, e3m2, e2m1} | 16384/16384 each, CONFIRMED (data chosen so every sum is exact, so this says nothing about rounding) | `x_blockscale/exp5.log` |
| Dense, x_num2 (F32, random data): A×B = e4m3×e2m3, e4m3×e3m2, e2m3×e4m3, e5m2×e2m3, e3m2×e2m1, e2m1×e5m2, e4m3×e5m2, e2m1×e2m3, e3m4×e2m1 | 8192/8192 each under the §4.2 law, CONFIRMED | `x_num2/e1_result.json` (`mixed_*`) |
| Dense subnormal-anchor pairs, x_num2: e4m3×e5m2, e2m3×e5m2, e3m2×e5m2, e2m1×e5m2 | 8192/8192 each, CONFIRMED | `x_num2/e6_result.json` |
| The other dense ordered A≠B pairs of codes 0–5 | NOT-EVALUATED: 12 of the 30 ordered pairs have been run (the 11 above plus e4m3×e2m1); the other 18 were not | — |

**tf32 input conversion.** CONFIRMED: A is **truncated toward zero to 10 mantissa bits** (the low 13 bits of the fp32 pattern are masked). Of every variant with kept bits 8..23 × {trunc, RNE}, only this one is 100% on all 11 tf32 dumps (`wf/semur_numerics_verified.md` §6).

| alternative | score (/8192) | dump |
|---|---|---|
| RNE to 10 bits | 766 (7426 cells discriminate) | sem3 'tf32 (A has bits below tf32 mantissa)' |
| floor (round down) to 10 bits | 766 / 1316 / 583 | that dump / sem4 'A=v+2^-10' / the others |
| keep 11 bits | 766 / 720 / 1261 | sem3 'A has bits below' † / sem4 'A=v+2^-10' / 'A=v+2^-11' |
| keep 9 bits | 766 / 1261 | sem3 'A has bits below' † / sem4 'A=v+2^-10' |

B's low 13 bits were 0 in every sem3/sem4 tf32 dump, so those dumps could not test B. x_num2 settles it. CONFIRMED: **B is also truncated toward zero to 10 mantissa bits** (`x_num2/e1_result.json`).
- `tf32_B_low_bits`: trunc-10 8192, RNE-10 1, keep-23 (full fp32) 0, keep-11 1.
- `tf32_AB_low_bits` (both operands carry low bits): trunc-10 8192, RNE-10 0, keep-23 0.
- Truncation happens before NaN/Inf detection. An fp32 0x7f800001 operand, whose payload sits only in the dropped bits, acts as ±inf in 567/567 discriminating cells of `special_tf32` (A-only 288, B-only 236 ‡); the NaN model scores 0 (`x_num2/tf32nan_result.json`).

**f16 accumulator (c_format=0, f16 inputs, idesc 0x08100000).** Source: `wf/semur_numerics_verified.md` §5.
- D elements are **not** packed in pairs. Each element takes one 32-bit TMEM column: f16 in the **low 16 bits**, high 16 bits written 0 (8192/8192).
- The low half equals f16(exact) in 8192/8192 cells. The pair-packed hypothesis scores 199/4096 and is REFUTED. sem3's "f16 pairs packed … match=False" (`gen/sem3_result.json`) was a wrong hypothesis, not a hardware failure.
- **Output rounding and precision (x_num2): CONFIRMED.**
  - Products and C sit on the same F=25 grid as with F32 (§4.2), and the grid sum is rounded **once, RNE ties-to-even**, to f16. RZ is REFUTED.
  - Overflow gives ±inf, and NaN gives 0x00007fff.
  - Inputs: f16 and all six f8f6f4 formats. tf32 cannot use c_format 0: it traps 715 (`cfmt0_tf32`, `x_num2/e2_result.json`).

| case (`x_num2/eN_result.json`) | inputs | law | alternatives (/8192) |
|---|---|---|---|
| `f16acc_f16in` (e1) | f16 | 8192 | RZ 4123 (on the grid or exact); F11–F16 with RZ 2761–4164; exact-RNE 8191 |
| `f16acc_ties_f16in` (e3) | f16, tie design | 8192 | RZ32-then-RNE 7940, exact-RNE 6932, RN ties-away 6476, RZ 4404 |
| `gridF_f16acc_f16in` (e4) | f16 | F=25 unique among F20–F30 | F24 4695, F26 5238, exact 3831 |
| `c_small_f16acc` (e4) | f16, C in the low half | 8192 | C exact 5110, C-RNE 6563 ‡, C-floor 6564 ‡, F24 4807, F26 5343 |
| `gridF_f16acc_e5m2` (e4) | e5m2 | F=25 unique | F24 2740, F26 2667, exact 187. This case does not test the rounding mode ‡ |
| `cfmt0_e4m3`, `cfmt0_e5m2`, `cfmt0_e2m3`, `cfmt0_e4m3_C` (e2) | f8f6f4 | 8192 each | RZ 4070 / 4135 / 6397 / 4105 |
| `f16acc_ties_e4m3` (e3) | e4m3, tie design | 8192 | Ties-away 7968. RZ32-then-RNE and exact-RNE do not discriminate (8192). 4 rows are accidentally NaN because 480 was encoded as 0x7f ‡ |
| `f16acc_ties_e2m1`, `f16acc_e3m2`, `f16acc_e3m4` (e7) | fp4, fp6, E3M4 | 8192 each | RZ 6183 / 4738 / 4194; ties-away 6194 / 7601 / 8158 |
| `cfmt0_e2m1` (e2) | e2m1 | 8192 | Every alternative also scores 8192, so this case is NOT-EVALUATED; e7 supersedes it |
| `f16acc_ovf` (e1) | f16, overflow | RNE with ±inf: 8192 | RZ with inf 7898; RZ with max (0x7bff) 331 |
| `special_f16acc` (e3) | NaN/inf inputs and C | 0x00007fff: 8192 | 0x7e00 2324; 0xffff 2324 |

- **C read and high half (x_num2):** the F16 accumulator reads C from the low 16 bits only and writes 0 to the high half.
  - In `f16acc_f16in_C` the odd rows start with high half 0xabcd, and they match 4096/4096.
  - Taking C from the high half scores 18 ‡; ignoring C scores 18.
  - Every output high half is 0 (8192/8192).
  - Evidence: `x_num2/extra_result.json` (`f16acc_C_high_half`).
- TS: `c_small_f16acc_TS`, `f16acc_ties_f16in_TS` and `gridF_f16acc_e5m2_TS` equal SS bit for bit (`x_num2/extra_result.json`, `ts_vs_ss`).
- NOT-EVALUATED: the sign of a zero f16 result (zero-sign tests used F32 output only); a subnormal f16 C.

**Accumulator-format legality.** These trap with 715 (`gen/sem2_result.json`, `gen/sem3_result.json`):
- c_format=0, 2 or 3 with bf16 inputs;
- c_format=1 (F32) with i8.
- x_num2 adds (`x_num2/e2_result.json`): c_format=0 with tf32 (`cfmt0_tf32`); c_format=0 or 3 with i8 (`i8_cfmt0`, `i8_cfmt3`).
- c_format=0 is legal with f16 and with all six f8f6f4 formats (table above). c_format 2/3 with f16, tf32 or f8f6f4 inputs: NOT-EVALUATED.

**Negate (idesc bits 13/14) and saturate (bit 3) bits.**

| kind | negate A | negate B | both | saturate bit 3 | evidence |
|---|---|---|---|---|---|
| bf16 (kind::f16) | D = −AB, CONFIRMED | D = −AB, CONFIRMED | +AB | 715 | `gen/sem2_result.json`; x_num2 `sat_bf16` (`x_num2/e2_result.json`) |
| i8 | 715 | s8×s8: 715 (`i8_negB`). u8: NOT-EVALUATED | — | Legal: bit 3 = 1 clamps to INT32_MAX/MIN, bit 3 = 0 wraps (§4.3) | `gen/sem3_result.json`, `x_num2/e2_result.json`, `x_num2/i8_result.json` |
| mxf8, mxf4, nvf4, mx4x8 | −K | −K | +K | — | `x_blockscale/exp8.log` (uniform data) |
| tf32 | D = −AB, CONFIRMED (no C) | D = −AB, CONFIRMED (no C) | +AB | 715 | `x_num2/e2_result.json` (`neg10/neg01/neg11_tf32`, `sat_tf32`) |
| e4m3 | D = −AB, CONFIRMED (no C) | D = −AB, CONFIRMED (no C) | +AB | 715 | `x_num2/e2_result.json` (`neg*_e4m3`, `sat_e4m3`) |
| e2m1 (f8f6f4) | D = −AB, CONFIRMED (no C) | D = −AB, CONFIRMED (no C) | +AB | 715 | `x_num2/e2_result.json` (`neg*_e2m1`), `x_num2/e5_result.json` (`sat_e2m1`) |
| e2m3 | NOT-EVALUATED (not in x_num2's negate set) | NOT-EVALUATED | — | 715 | `x_num2/e5_result.json` (`sat_e2m3`) |
| f16 | NOT-EVALUATED | NOT-EVALUATED | — | 715 with c_format 0 (`sat_f16_f16acc`). With F32: NOT-EVALUATED | `x_num2/e2_result.json` |
| e5m2, e3m2, e3m4 | NOT-EVALUATED | NOT-EVALUATED | — | NOT-EVALUATED | — |

- x_num2 negate scores (/8192, `x_num2/e2_result.json`):
  - Each single bit is applied in 8192 cells.
  - The "negate ignored" model scores 128 (tf32, e4m3) and 140 (e2m1). 128 of those cells are the two all-zero A rows.
  - With both bits set, the applied and ignored models both score 8192.
- Negate was tested without C, so negating the products cannot be told from negating the result ‡.

### 4.2 Dense float accumulation law (kind::f16, kind::tf32, kind::f8f6f4)

**Law** (`wf/semur_numerics_verified.md` §1), for each D[m,n]:
1. Decode every element exactly as M·2^e (tf32 first truncated, §4.1).
2. Form each product p_k = a_k·b_k exactly. Its anchor exponent is the **exponent sum** s_k = ea_k + eb_k (unbiased), not the normalised product exponent.
3. X = max(s_k, e_C), where e_C is the unbiased exponent of the fp32 C when accumulating.
4. Truncate every p_k **toward zero (sign-magnitude)** to a multiple of **2^(X−25)**. Normal products lie in [2^s, 2^(s+2)), so the window spans 2^(X+1) down to 2^(X−25).
5. Sum the truncated terms (plus C) exactly.
6. Round **once, toward zero**, to fp32. Exact cancellation gives **+0**.

**Retrodiction.** 229,376/229,376 cells over all 28 float dumps: sem3 15, sem4 10, sem5 3. That is 0 misses, from two independent implementations. The alignment is one window over the full K of the instruction (16 for bf16, 32 for e4m3).

**Round-3 completion of the law (x_num2; `wf/gpu3_num2_reviewed.md`).** Each point below is CONFIRMED against named alternatives (tables below).
- **Step 3 uses only the nonzero products.** Zero products and a zero C are excluded. A subnormal operand anchors at its format's 1−bias, not at its actual exponent; a subnormal f32 C anchors at −126.
- **New clamp: X := max(X, −133)** after step 3, so the grid is never finer than 2^−158.
  - It can act only with bf16/tf32 products and C zero or absent.
  - Mechanism: NOT-EVALUATED. A grid floor, an implicit accumulator anchor at −133 and flushing products below 2^−158 are equivalent on the tested data ‡.
- **Step 4 also applies to C:** C bits below 2^(X−25) are truncated toward zero.
- **Step 6 is the F32 rule.**
  - Subnormal F32 results are produced (gradual, RZ), and overflow gives ±inf.
  - With c_format 0, the same grid sum is rounded once to f16, RNE ties-to-even (§4.1).
  - The intermediate sum does not overflow.
- **Inputs:** tf32 A and B are truncated before NaN/Inf detection, and the negate bits flip the sign (§4.1).
- **Retrodiction:** 737,280/737,280 cells over 90 float dumps from the 7 batches e1–e7 (`x_num2/retro_result.json`, cell `TOTAL`). The reviewer's independent model reproduces it ‡. Commit rate (wiki/CLAUDE.md §4d; cells where the law differs from the same model with exact terms, i.e. F = 10^6 and no clamp, at the same output rounding): 185,678/185,678 cells, in 53 of the 90 dumps; the other 37 dumps have no discriminating cell (computed for this README with `x_num2/n2lib.py: model_D` on the sha256-pinned `x_num2/e1–e7_{cases,hw}.pkl`).
  - The clamp never acts on the 28 earlier sem3–5 dumps (min X = −1, `x_num2/prior_xrange.json`), so the 229,376-cell retrodiction above is unchanged.
- **TS:** 11 replayed cases (bf16, tf32, f16→F16, e4m3, e5m2) are bitwise identical to SS (`x_num2/extra_result.json`, `ts_vs_ss`).
  - A was also in smem, so this does not show by value that TS reads A from TMEM ‡.
  - The TS replays ran on board 3718f6d1 (e5), a different board from each SS source (e1/e3/e4). These 11 × 8192 cells are therefore also bit-identical across boards.

**Anchor and C evidence** (x_num2, mode 1 where C is present; scores /8192, law 8192 in every row):

| claim | case (file) | alternatives |
|---|---|---|
| C below the anchor is truncated toward zero onto the grid | `c_small_bf16` (`x_num2/e1_result.json`) | C exact 1019 (7173 discriminating cells), C-RNE 4475 ‡, C-floor 4507 ‡, F24 3872, F26 4001 |
| same | `c_small_tf32` (e1) | C exact 1032, C-RNE 4461 ‡, C-floor 4503 ‡ |
| same | `c_small_f16` (e1) | C exact 995, C-RNE 4518 ‡, C-floor 4484 ‡ |
| same, f8f6f4 | `c_small_e4m3` (`x_num2/e4_result.json`) | C exact 3097, C-RNE 5254 ‡, C-floor 5137 ‡ |
| same | `c_small_e2m1` (e4) | C exact 4705, C-RNE 5378 ‡, C-floor 5314 ‡ |
| A dominating C sets the anchor; products are truncated toward zero to 2^(e_C−25) | `c_dom_bf16` (e1) | C not in the anchor 5385; products RNE 5598 ‡; products floor 1531 ‡. C exact also scores 8192 (C is above the grid, so this case does not test C truncation) |
| Zero products are excluded from the anchor | `zero_anchor_bf16` (e1) | zero at 1−bias 7154; zero at −bias 7307 |
| same, with large e5m2 exponents | `anchor_e5m2` (e1) | zero at 1−bias 5812; zero at −bias 6154; subnormal at its actual exponent 5153 |
| A zero C is excluded | `subnormal_out_bf16` C=0 cells | a zero C anchored at −126 scores 3869/6144 ‡ |
| A subnormal operand anchors at 1−bias | `sub_anchor_bf16_v2` (`x_num2/e3_result.json`) | actual exponent 1940; F24 2554; F26 2811 |
| same, per input type | `sub_anchor_f16xf16` / `tf32xtf32` / `e4m3xe5m2` / `e2m3xe5m2` / `e3m2xe5m2` / `e2m1xe5m2` (`x_num2/e6_result.json`) | actual exponent 1723 / 1323 / 2715 / 1777 / 3774 / 2942 |
| A subnormal f32 C anchors at −126 | `sub_floor_Canchor_bf16` (e3) | actual exponent 6610; −127 7936 ‡; C not in the anchor 6400 ‡. Every clamp variant also scores 8192, so this case does not test the clamp |
| Clamp X ≥ −133, fitted | `subnormal_out_bf16` (e1; `x_num2/sub_subnormal_out_bf16_result.json`) | no clamp 8189; −132 8186; −134 8190; scan from −136 to −121 and over grid floors 2^−162 to 2^−149: only −133 / 2^−158 gives 8192 |
| Clamp X ≥ −133, tested a priori | `sub_floor_bf16` (e3) | no clamp 7606; −132 8094; −134 8102; −126 7309; grid ≥ 2^−149 6790 |
| same | `sub_floor_tf32` (e3) | 7588 / 8092 / 8100 / 7296 / 6773 |
| First subnormal-anchor design | `sub_anchor_bf16` (e1) | every alternative also 8192 (0 discriminating cells; a B-exponent bug): NOT-EVALUATED, superseded by `sub_anchor_bf16_v2` |

**Commit rate** (wiki/CLAUDE.md §4d: only cells where the law differs from RZ(exact sum)). In the 26 single-MMA dumps these occur only in the two wide-range dumps: 1627 bf16 + 1334 e4m3 cells (8192 − 6565 and 8192 − 6858), and all are hit. Every other single-MMA dump has D == RZ(exact) in 8192/8192 cells (`wf/semur_numerics_verified.md` §1; `v/acc_alt.log` †).

**Which dumps pin F=25.**
- Over all 26 single-MMA float dumps, only (F=25, exponent-sum anchor, RZ terms, RZ output) is 100%.
- The runner-up (F=26, normalised anchor) scores 211,859/212,992. Over the 15 non-tf32 dumps that is 121,747/122,880, the same 1133-cell deficit; the 11 tf32 dumps are 100% under both.
- Only the two wide-range dumps discriminate (scores /8192):

| alternative | sem4 'bf16 wide-range rounding' | sem5 'e4m3 wide-range 1 MMA' |
|---|---|---|
| **law (F=25)** | **8192** | **8192** |
| F=24 / F=26 | 6175 / 7119 | 6258 / 7259 |
| normalised-product anchor, F=25 (best F=26) | 7196 (7630) | 7412 (7621) |
| floor (two's-complement) term truncation | 4933 | 6086 |
| per-term RNE | 6455 | 6823 |
| RNE output | 5086 | 5271 |
| RN(exact sum) | 4609 | 4832 |
| RZ(exact sum) | 6565 | 6858 |
| exact sum → truncate to 2^(X−25) → RZ | 6606 | 6909 |
| K split into separately aligned groups | 6625–7215 (groups 2/4/8) | 6884–7496 (groups 2/4/8/16) |

The other dumps are consistent with the law but do not pin F (`wf/semur_numerics_verified.md` §1):
- e4m3 moderate range is consistent for F ≥ 25, and there the hardware equals RZ(exact).
- e5m2 is consistent for F ≥ 24.
- f16→f32, every tf32 dump, fp6/fp4 and the mixed dump are consistent for F 18–33, because their sums are exact.

**F=25 per input type (x_num2).** The law scores 8192/8192 in every row; the other scores are /8192.

| input (accumulator) | case (batch; file `x_num2/eN_result.json`) | F=24 | F=26 | other |
|---|---|---|---|---|
| bf16 (F32) | `c_small_bf16` (e1) | 3872 | 4001 | C exact 1019 |
| f16 (F32) | `sub_anchor_f16xf16` (e6) | 2374 | 2493 | — |
| tf32 (F32) | `sub_anchor_tf32xtf32` (e6) | 2115 | 2155 | — |
| e4m3 (F32) | `gridF_Cdom_e4m3` (e4) | 6029 | 7154 | exact-then-RZ 6826 |
| e5m2 (F32) | `gridF_Cdom_e5m2`; `gridF_f32acc_e5m2` (e4) | 6645; 2740 | 7552; 2667 | 7332; exact 180 |
| e3m4 (F32) | `gridF_Cdom_e3m4` (e4) | 5832 | 7033 | 6599 |
| e2m3 (F32) | `gridF_Cdom_e2m3` (e4); `gridF_Cdom_hi_e2m3` (e5) | 7129; 3218 | 7782; 5299 | 7667; 4318 |
| e3m2 (F32) | `gridF_Cdom_e3m2` (e4); `gridF_Cdom_hi_e3m2` (e5) | 7155; 3654 | 7796; 6043 | 7662; 5493 |
| e2m1 (F32) | `gridF_Cdom_e2m1` (e4); `gridF_Cdom_hi_e2m1` (e5) | 8110; 5147 | 8192 (does not discriminate); 6960 | 8192; 6746 |
| f16 (F16) | `gridF_f16acc_f16in`; `c_small_f16acc` (e4) | 4695; 4807 | 5238; 5343 | exact 3831; C exact 5110 |
| e5m2 (F16) | `gridF_f16acc_e5m2` (e4) | 2740 | 2667 | exact 187 |

The `gridF_Cdom_*` cases use a dominating C with e_C from 8 to 23; the `gridF_Cdom_hi_*` cases use e_C from 22 to 27 (`x_num2/verd.log`). `gridF_f16acc_e4m3` and `gridF_f32acc_e4m3` do not discriminate: every F ≥ 23 scores 8192 (`x_num2/e4_result.json`).

**Direct evidence for per-term truncation.** \|D\| > \|exact\| in 1038/8192 (e4m3 wide) and 1172/8192 (bf16 wide) cells. No toward-zero rounding of the exact sum can produce that.

**Wide-range statistics** (all 8192 cells; `wf/semur_numerics_verified.md` §8; † = `v/c_and_wide.log`, `v/wide_check2.log`):

| | e4m3 (sem5, 1 MMA) | bf16 (sem4) |
|---|---|---|
| distinct codes | 238 (no zero or subnormal) | 1518 † |
| max exponent-sum spread in one cell (binades) | 28 | 37 |
| products wholly below the grid | 1114 / 262,144 | 4275 / 131,072 |
| products losing nonzero bits | 17,659 | 30,858 † |
| D == RN(exact) / RZ(exact) | 4832 / 6858 | 4609 / 6565 |
| D below / equal / above exact | 3744 / 626 / 3822 | 3975 / 105 / 4112 † |
| \|D\| > \|exact\| | 1038 | 1172 |
| max \|D − exact\| | 26.625 grid LSB (2^(X−25)); 512 ulp | 29.09 LSB; 717.06 ulp |

The earlier figures of 18.44 / 15.39 LSB, 352 ulp and 231/246/35 came from a 512-cell sample and understate these.

**C participation** (two-MMA dumps: the first MMA runs with !UPT, the second with UPT, so D2 = f(C=D1, A·B); scores /8192; `wf/semur_numerics_verified.md` §2):

| dump | C used | law | D2 == 2·D1 | C excluded from max | e_C offset −2/−1/+1/+2 | separate RZ add / RNE-both |
|---|---|---|---|---|---|---|
| sem5 e4m3 wide, 2 MMAs | hardware D1 (law reproduces it 8192/8192) | 8192 | 8063 | 8063 | 8063/8062/7629/5794 | 8063 / 6152 |
| sem5 bf16 wide, 2 MMAs | model D1 (joint test) | 8192 | 7955 | 7955 | 7955/7956/7487/5373 | 7955 / 6003 |

- e_C exceeds every product exponent sum in 4110 (e4m3) and 4826 (bf16) cells; 129 and 237 of them change the result.
- RNE on the final add only is identical to RZ, because C + RZ(dot) = 2C is exact, so that variant does not discriminate.
- C's unbiased exponent enters the anchor max directly: CONFIRMED.
- **C's own low bits are truncated toward zero onto the grid: CONFIRMED by x_num2.**
  - The x_num2 cases put C far below the anchor (`c_small_*`, anchor table above). C-exact, C-RNE ‡ and C-floor ‡ are REFUTED.
  - The sem5 two-MMA dumps above could not show this. No cell there has C bits below the grid, structurally, because D1 is already on its grid and a larger C has a coarser ulp.
- **Checkpoint README** ("C is aligned onto the same grid", Semantics paragraph): earlier confirmed only for the exponent. It is now CONFIRMED in full, since C's exponent enters the anchor and its low bits are truncated onto the grid.
- **C behaviour by input type (x_num2):**
  - The same rule is CONFIRMED for f16 and tf32 inputs (`c_small_f16`, `c_small_tf32`), for e4m3 and e2m1 (`c_small_e4m3`, `c_small_e2m1`) and for c_format=0 (`c_small_f16acc`).
  - For the other f8f6f4 types it is CONFIRMED only as a dominating C entering the anchor (`gridF_Cdom_*`).
  - NOT-EVALUATED: C below the anchor with e5m2, e3m4, e2m3 or e3m2 inputs; a subnormal f16 C.

**Special values.**
- **+0 on cancellation.** 2709 cells over the 26 single-MMA dumps give +0 (269 of them in the 15 non-tf32 dumps), all exact cancellations; −0 occurs 0 times. This does not separate RZ from RN.
- **All-(−0) sums give +0: CONFIRMED by x_num2, for F32 output only.** Every IEEE −0 cell reads +0 ‡:
  - 1024 cells with C = −0 in mode 1. These are sentinel-safe, because an unwritten D would read back the −0 C.
  - 2048 cells without C (mode 3).
  - 32 e4m3 cells.
  - 2 `neg11_tf32` cells.
  - No −0 appears in any of the 90 x_num2 dumps ‡.
  - `x_num2/zero_result.json` reaches the right conclusion, but its category labels are wrong (`n2lib.value(-0)` returns +0.0), so the reviewed census is the one to cite.
  - The sign of a zero F16 result: NOT-EVALUATED.
- **Initial D (C) specials**, from the scale-immediate kernel at s=0 (`x_scaled/p1a_h_result.json`, `x_scaled/p3_den.log`):
  - NaN C 0x7fc00000 or 0x7f800001 gives D = 0x7fffffff (canonical NaN); only these two positive encodings were tested.
  - −0 + (+0 product) gives +0.
  - ±inf C stays ±inf; FLT_MAX and subnormal C (2^-127, 2^-149) pass through unchanged, so there is no FTZ on C.
  - With a +16 product, C = 2^24−1 gives 0x4b800007 (RZ; RN-even would give 0x4b800008).
  - x_num2 adds two NaN encodings, C = 0x7fc01234 and the negative NaN 0xffffffff: both give 0x7fffffff. A ±inf C plus an inf product of the opposite sign gives 0x7fffffff; with the same sign the inf is kept (`x_num2/special_result.json`, `special_bf16` and `special_f16` categories).
- **NaN/Inf inputs in A/B and dense overflow (x_num2, F32 accumulator): CONFIRMED.**
  - Any NaN input gives canonical 0x7fffffff. This covers quiet, signalling, payload-carrying and negative NaNs, a NaN C, inf·0 and inf + (−inf). The payload is not propagated.
  - Finite overflow gives ±inf, not FLT_MAX.

| case (`x_num2/e1_result.json`) | law | FLT_MAX-on-overflow model | 0x7fc00000-NaN model |
|---|---|---|---|
| `special_bf16` | 8192 | 7716 (476 discriminating cells) | 2498 |
| `special_tf32` | 8192 | 7687 (505) | 3065 |
| `special_f16` | 8192 | 8192 (does not discriminate) | 2498 |

  Census by input category: `x_num2/special_result.json`. With f8f6f4 inputs, an overflow can only come from C, and +inf vs FLT_MAX was not discriminated: NOT-EVALUATED.
- **No intermediate overflow** (x_num2): CONFIRMED. In 14/14 cells the product sum exceeds FLT_MAX and a C of ∓FLT_MAX brings it back into range; D is the finite law value in every one (`x_num2/extra_result.json`, `intermediate_overflow_cells`; exact rational recount ‡).
- **fp32 subnormal outputs of a dense dot product** (x_num2) are gradual and RZ: CONFIRMED. `subnormal_out_bf16` scores 8192, against output-FTZ 12 (`x_num2/e1_result.json`) and RNE 4380 ‡ (3809 discriminating subnormal cells ‡). Block-scaled overflow is in §4.4, and scaled-C underflow in §4.6.
- **Zero products and subnormals in the anchor** (x_num2): CONFIRMED, as listed in the completion of the law above. Zero products are excluded, subnormal operands anchor at 1−bias, and a subnormal C anchors at −126. The prior dumps could not settle this: whether zero products enter the max changes X in only 24 of their cells, all in an exact-sum dump.

**Corrections to the sem3 verdict JSON** (`gen/sem3_result.json`; `gen/sem4_result.json` needs none):
- 'e4m3 byte' and 'e5m2 byte' report match=False (681 and 19 cells). That is the reference rounding, not the encoding: the hardware equals RZ(exact) in 8192/8192 cells of both dumps.
- The byte/byte_hi fp6/fp4 mismatches are the chunk16 layout (§4.1).

### 4.3 int8 (kind::i8, c_format=2 / S32; `wf/semur_numerics_verified.md` §7)

| test (idesc) | a/b signedness | law | opposite-signedness model | max \|sum\| |
|---|---|---|---|---|
| s8×s8 (0x081004a0) | 1/1 | 8192/8192 | 0 | 120,387 † |
| u8×u8 (0x08100020) | 0/0 | 8192/8192 | 0 | 799,421 † |
| s8×u8 (0x081000a0) | 1/0 | 8192/8192 | 3 | 220,753 † |
| u8×s8 (0x08100420) | 0/1 | 8192/8192 | 17 | 208,387 † |
| s8×s8 with saturate bit 3 (0x081004a8) | 1/1 | 8192/8192 | 0 | 120,387 |

- **Signedness bit.** Bit 0 of a_fmt and of b_fmt selects signed (1) or unsigned (0), independently per operand. The result is an exact int32 dot product: CONFIRMED.
- **Saturation and wrap** (x_num2, mode 1 with C near INT32_MAX/MIN; scores /8192; `x_num2/i8_result.json`).
  - Bit 3 = 0 wraps (two's complement) and bit 3 = 1 clamps to INT32_MAX/INT32_MIN: CONFIRMED for all four signedness combinations.
  - The C design is needed because one K=32 MMA without C cannot reach saturation: at most 32·255·255 = 2,080,800 < 2^31.

| signedness (idesc with bit 3 = 0 / 1) | bit 3 = 0: wrap / clamp model | bit 3 = 1: clamp / wrap model | discriminating cells (+ / −) | batch |
|---|---|---|---|---|
| s8×s8 (0x081004a0 / 0x081004a8) | 8192 / 8031 | 8192 / 8031 | 161 (79 / 82) | e1 |
| u8×u8 (0x08100020 / 0x08100028) | 8192 / 7215 | 8192 / 7215 | 977 (977 / 0) | e5 |
| s8×u8 (0x081000a0 / 0x081000a8) | 8192 / 8084 | 8192 / 8084 | 108 (49 / 59) | e5 |
| u8×s8 (0x08100420 / 0x08100428) | 8192 / 8113 | 8192 / 8113 | 79 (35 / 44) | e5 |

  Wrong-signedness models score ≤ 79 on these dumps ‡.
- **Traps (715):** negate A (bit 13) on i8, and c_format=1 on i8 (`gen/sem3_result.json`). x_num2 adds negate B on s8×s8, c_format=0 on i8 and c_format=3 on i8 (`x_num2/e2_result.json`: `i8_negB`, `i8_cfmt0`, `i8_cfmt3`). Negate on u8: NOT-EVALUATED.
  - **Round 3 (x_misc2, `wf/gpu3_misc2_reviewed.md`):** kind::i8 (s8 and u8) with N%16 == 8 and N ≥ 40 also traps 715 in every form tried. That is SS and TS, M64 and M128, 28/28 cells:
    - s8 TS M128 at all 14 such N from 40 to 248 (`x_misc2/res_item2.json`);
    - s8 SS M128 N40/56/72/248; s8 SS and TS M64 N40/56/248; u8 SS and TS M128 N40/248 (14 cells, `x_misc2/res_item2b.json`).
  - i8 N8 and N24 run: s8 TS M128, bad 0 (`x_misc2/res_item2.json`).
  - The trap is specific to i8. At M128 N56/72/248, bf16, e4m3, nvf4 and mxf8 SS and mxf8 and tf32 TS run with bad 0, 13/13 (`x_misc2/res_item2b.json`; the gate checks columns 0 and N−1 only). Shape legality details are in §2.4 and §3.3.

### 4.4 Block-scaled kinds: scale-factor selection, scale arithmetic, LAW-O / LAW-Q

**Kinds** (`wf/gpu_blockscale_reviewed.md`):

| label | SASS | data | scale | K per MMA |
|---|---|---|---|---|
| mxf8 | UTCQMMA+SF (1X) | e4m3 (any f8f6f4 format) | ue8m0 | 32, one block of 32 |
| mxf4 | UTCOMMA 2X | e2m1 (fmt 1) | ue8m0 | 64, two blocks of 32 |
| nvf4 | UTCOMMA.4X | e2m1 | ue4m3 | 64, four blocks of 16 |
| mx4x8 | UTCOMMA.4X | e2m1 | ue8m0 (idesc bit 23 = 1) | 64, four blocks of 16 |

**Scale-factor TMEM map** (M=128; the same for every kind). CONFIRMED: H1 scores 368,640/368,640 on 18 sem6 dumps (3 kinds × A/B × 3 phases), and x_blockscale exp1 re-verified it bit-exactly (`wf/semur_numerics_verified.md` §9, `x_blockscale/an1_exp1.log`).
- **SFA for A row m:** TMEM lane **m**, column **sfa + m/32**.
- **SFB for B row n, as read by D row m:** lane **32·(m/32) + n%32**, column **sfb + n/32**. SFB must therefore be replicated in every lane quadrant that D uses.
- REFUTED alternatives (scores out of 8192 for SFA, 32768 for SFB):
  - SFA from lane m%32: 4096 (phase 2) and 2048 (phase 3).
  - SFA with no column step: 2048 (phase 1).
  - SFB from quadrant 0 only: 24576 (phase 2) and 20480 (phase 3).
  - B rows n ≥ 128 wrapping onto sfb + (n%128)/32: e.g. 20480 (mxf8 phase 1).
- **Location for n ≥ 128** (N=256): every D[:,128:] = blk·nblk·1.0, so the cells read hold 1.0. That is consistent with sfb + n/32 but NOT-EVALUATED.
- **Correction:** sem6's own printout of lanes 25/26 for mxf4/nvf4 is an artifact of its `decode_set`, which merges equal-exponent blocks. The true lane is m.

**Byte selection and sf_id** (idesc bits 29–30 = a_sf_id, bits 4–5 = b_sf_id). Every legal cell is bit-exact: 128/128 per A test and 1024/1024 per B test in the agent's decode (`x_blockscale/an1_exp1.log`, `exp7.log`, `exp18.log`, `exp5.log`).

| kind | legal sf_id | bytes read | 715 |
|---|---|---|---|
| mxf8 (1X) | 0–3 | byte = sf_id. sem5: each of the 8 SFA/SFB sf_id tests scores 8192/8192 at byte = sf_id, with the 128 code-255 NaN cells (SFA sf_id=0) taken as 0x7fffffff; the raw H1 count there is 8064 (`v/sf_check.log` †). Any other byte scores 128 (SFA) or 0 (SFB). | none |
| mxf4 (2X) | 0, 2 | block j uses byte sf_id + j: {0,1} or {2,3} | 1, 3 (A and B, SS and TS) |
| nvf4, mx4x8 (4X) | 0 | bytes 0–3 | 1–3 (SS and TS) |

- For 1X, sf_id leaves the column and lane unchanged (SS). fp6/fp4 data behave the same (exp5).
- TS checks cover only part of the map (TS used all-ones A):
  - 1X: the column and the byte;
  - 2X: the set of bytes;
  - 4X: only the sum of the 4 bytes.
  - The TS lane law and the TS block-to-byte order are NOT-EVALUATED.
- nvf4 "bytes 0–3" against "bytes 0–2 plus byte 0 of the next column" is separated only for rows/columns 96–127 (`wf/semur_numerics_verified.md` §9, `v/sf_check.log` †):
  - SFA: the alternative scores 0/2048 in phases 1 and 3 (192/2048 in phase 2).
  - SFB: 0/4096 in phase 1 (352 and 384 in phases 2 and 3).
  - Quadrants 0–2 do not separate them.

**SF address legality** (`x_blockscale/an2_addr.json`, `an18_unalloc.json`):

| case | result |
|---|---|
| column offset +1/+3/+5 (odd) | 716 |
| offset +2/+4/+8 (and +16 for ue8m0) | used as given, not rounded: CONFIRMED |
| offset +32 (all kinds) and +16 (nvf4) | indistinguishable from "offset ignored", because the code pattern repeats every 32/16 columns: NOT-EVALUATED |
| lane field 1 or 16 (SFA and SFB), 31 (SFA only) | 716 |
| lane field 32/64/96 | ignored (lane law exact) |
| SFA at col 508 (4 cols); SFB at col 504 (N=256, 8 cols) | legal |
| SFA at 510/512/600; SFB at 508/512 (crossing col 512) | 700 |
| footprint at or past the end of a 256-column allocation (SFA 254/256/384, SFB 256/300) | no trap. Bytes read 0x00 in a single run (D = 0x02800000 mxf8, 0x03000000 mx4x8); forced zero vs stale zero is NOT-EVALUATED |

**Other idesc fields** (`x_blockscale/exp3.log`, `exp4.log`, `exp8.log`, `exp10.log`, `an4_ksize.json`, `tm1.log`):

| field | result |
|---|---|
| bit 23 (scale format) | bit23 = 0 traps 715 on UTCQMMA+SF (e4m3, e2m3, e3m2, e2m1 data) and on UTCOMMA 2X. 4X accepts both; bit23 = 1 on 4X decodes ue8m0. |
| bit 31 | **ignored** on B200: D is bit-identical for all 4 kinds, there is no K=96, no trap, and cy/MMA and single-MMA completion are identical |
| UTCOMMA 2X data format | any value other than 1 → 715 |
| UTCOMMA.4X data format | codes 1–7 read as E2M1 (2–7 tested only with ue4m3). **Code 0 = sign-magnitude int4** (0..7, −0..−7) on A and on B, with both scale formats |
| negate bits 13/14 | honoured on all four kinds |
| fp4 data layout (UTCOMMA) | 2 elements per byte, element 2j in the low nibble, 32 B per K=64 row (not chunk16). Consistent with the random-data runs (16384/16384 per seed, `x_blockscale/exp9_arith.py`, `an9_final.json`). K order within a row is invisible because A and B share the packing: NOT-EVALUATED |
| shape | M=64 (N=64/128), M=32, M=256 without 2-CTA, and N=0 → 715. M=128 with N=8..256 is legal: D==K for columns < N and the sentinel is kept for columns ≥ N. Uniform fills, so the mapping at odd N is not verified. |

**Scale arithmetic.** Full 256×256 code grid, data 1.0, D = K·f(a)·f(b) (`x_blockscale/an3_special.json`, `exp3.log`, `exp15.log`):

| kind | ue8m0 model | ue4m3 signed | ue4m3 sign ignored |
|---|---|---|---|
| mxf8, mxf4, mx4x8 | **65536/65536** | 710 (mxf8), 708 (mxf4, mx4x8) | 740 (mxf8), 738 (mxf4, mx4x8) |
| nvf4 | 738 | 33784 by float equality (33278 bit-exact) | **65536/65536** |

- **ue8m0** (f = 2^(c−127)):
  - 0x00 = 2^-127, not flushed: 0x00×0xfe gives K.
  - 0xff gives NaN 0x7fffffff with any partner, including 0x00.
  - With result exponent e: zero iff e < −149; **denormal iff −149 ≤ e ≤ −127**; +inf 0x7f800000 iff e > 127. Overflow is +inf, not FLT_MAX, although the output rounding is RZ.
  - Counts: mxf8 8778 inf / 2576 denormal / 5050 zero / 511 NaN. mxf4 and mx4x8: 8911 / 2553 / 4950 / 511.
  - Inf was seen only for positive power-of-two results; negative overflow is NOT-EVALUATED.
  - sem5 agrees: code 0 gives D = 0x02800000 (128 cells), code 255 gives 0x7fffffff (128), codes 250–254 give +inf (640), and codes 240–249 are exact (`wf/semur_numerics_verified.md` §9).
- **ue4m3:**
  - The sign bit is ignored: 0x80 = 0 and 0xb8 = 1.0.
  - 0x7f and 0xff are NaN even with a zero partner (nvf4: 1020 NaN cells).
  - Subnormal codes are exact: 0x01×0x01 = 64·2^-18.
  - The maximum is 12,845,056, so inf cannot occur.
- **NaN scale with all-zero data:** still gives 0x7fffffff, on SFA or SFB, for mxf4, mx4x8 and nvf4 (`x_blockscale/exp15.log`).

**LAW-O (UTCOMMA 2X/4X: mxf4, nvf4, mx4x8)** (`x_blockscale/an9_final.json`, `exp11.log`, `exp13.log`, `exp14.log`):
1. Split K into 16-element chunks; a 2X block is 2 chunks.
   - The per-32-element alternative is REFUTED: mxf4 16326/16315 vs 16384.
   - That number is a reviewer re-fit (`wf/gpu_blockscale_reviewed.md`), reproduced from `x_blockscale/exp9_arith.pkl`.
2. P_c = s_c·Σ_chunk a·b, exact.
3. E = max es_c over the chunks that hold a nonzero product.
   - The "nonzero product" vs "nonzero A element" readings are not separated, because B was nonzero everywhere.
   - REFUTED: all chunks set the grid. A zero-data block at scale 2^51 truncates nothing (exp11: that model scores 88–89/128).
   - Chunk rule L1 scores 128/128 against 111/111/94 for the alternatives; on the 51 discriminating rows 51 against 34/34/17 (exp13).
   - For ue8m0, es_c is the sum of the two scale exponents.
   - For ue4m3 (nvf4) the exponent is **not unique**: "sum of floor(log2) of each scale, F=35" and "floor(log2(sfa·sfb)), F=36" predict every measured nvf4 cell identically.
4. Truncate each P_c toward zero to 2^(E−35).
5. Sum exactly, then RZ to fp32; positive overflow gives +inf.

**LAW-Q (UTCQMMA+SF, mxf8; e4m3 data only).**
- Each product is truncated toward zero to 2^(max(e_a+e_b) + es − 25), using nominal element exponents; the sum is RZ'd to fp32.
- The actual-exponent variant (grid set by the largest actual term) is REFUTED: 14602/14659 vs 16384 (`x_blockscale/exp9.log`, F25 column).

**Width and alternative scores** on random data (/16384 per seed, `x_blockscale/an9_final.json`):

| kind | F−1 / **F** / F+1 (seed 0; seed 1) | exact sum then RZ (seed 0; seed 1) |
|---|---|---|
| mx4x8 (F=35) | 16212 / **16384** / 16220; 16219 / **16384** / 16249 | 14991; 15023 |
| mxf4 (F=35) | 16303 / **16384** / 16280; 16298 / **16384** / 16286 | 15012; 15289 |
| mxf8 (F=25) | 12201 / **16384** / 14263; 12339 / **16384** / 14328 | 13309; 13382 |
| nvf4 | 16384 for F 34–36 (not discriminating) | 16384 |

**Accumulators** (narrow scope):
- **LAW-Q** with C = D1 of an identical preceding MMA (C≈S, same sign): the grid is 2^(max(E, ⌊log2\|C\|⌋) − 25).
  - Over all cells it gives 16384/16384 on both seeds; offset k = −1 gives 16093/16111 and k = +1 gives 15152/15166.
  - Those full-cell numbers are the reviewer's extension (`wf/gpu_blockscale_reviewed.md`), reproduced with `x_blockscale/exp16_accum.py` at NC=16384 on `exp16.pkl`.
  - The committed `x_blockscale/exp16.log` and `exp16_result.json` cover only the first 4096 cells per seed: k=0 4096/4096, k=−1 4010/4021.
  - D1 came from the exp9 run on a different B200 node (GPU uuids 2ca648fa… vs 12f7d1cc…, `x_blockscale/raw/exp9_0.json`, `exp16_0.json`), so cross-GPU determinism is assumed.
- **LAW-O** with uniform C exactly cancelling S, e_C ∈ {19, 20} > E = 10: the grid is 2^(max(E, ⌊log2\|C\|⌋) − 35). F=35 gives 128/128 in all 4 configurations, F=34/36 give 127, and C-exact gives 118–119 (`x_blockscale/an17.json`).
- NOT-EVALUATED: an independent per-cell or opposite-sign C, e_C < E, and whether C is truncated.

**Retrodiction of LAW-O/LAW-Q** (`x_blockscale/retro_law.json`):
- 819,200/819,200 cells over exp3/5/7/9/11/12/13/14, with **0 misses**.
- Commit rate, counting only cells where the law differs from exact-then-RZ: 19,746/19,746.
  - 15,650 of those (exp9 + exp13) are the data the law was fitted on.
  - The a-priori discriminating hits are exp14: 4096 nvf4 cells, equally fit by the F=36 product-exponent variant.
- Not discriminated:
  - Rounding of block-scaled sums with non-power-of-two scales. exp9 nvf4 drew mantissa-carrying ue4m3 codes 0x01..0x7e, but every cell equals exact-then-RZ (`x_blockscale/exp9_arith.py`, `an9_final.json`).
  - ue4m3 scales where the two nvf4 exponent definitions give different results.

**Sparse block-scaled** (`x_sparse/expSF2.json`, `x_sparse/check_sf.json`). 54 runs (dense controls plus sparse), 884,736 cells, all exact; the checked subset is 102,400/102,400 (dense and sparse).
- The SF layout and the number of scales per MMA match dense (1X/2X/4X).
- Each scale covers **twice the logical K**:
  - SFA byte j/B, where j is the compressed position and B = 32 (mx) or 16 (nv).
  - SFB byte k/(2B).
- The logical-k-block alternative fails.
- Block-scaled sparse at M=64 → 715 (`x_sparse/expVAL4.json`).

### 4.5 Sparse MMA (idesc bit 2) semantics (`wf/gpu_sparse_reviewed.md`)

**Metadata code** (`x_sparse/expA_*.json`; all 16 codes × 8 kinds, exact). Each K-group has one 4-bit nibble.
- The first kept element takes logical index **idx0 = min(bits[1:0], 2)**; the second takes **idx1 = max(bits[3:2], 1)**.
- No code traps and the hardware zeroes none: 128 sparse cells plus 8 dense controls. Invalid codes are **clamped**:
  - Codes 1, 5, a and b give repeated indices, so the same B element is gathered for both A elements.
  - (2,1) is used in the order given.
- The clamp law also predicts random garbage codes exactly (`x_sparse/expVAL3.json`, `x_sparse/exp2C.json`).

| kind | group (logical K) | index unit | compressed j feeding group g | sparsity | K/MMA (A holds K/2) |
|---|---|---|---|---|---|
| f16, bf16 | 4 | element | 2g, 2g+1 | 2:4 | 32 |
| tf32 | 2 elements = 4 halves | 16-bit half | g | 1:2 | 16 |
| e4m3, e5m2, e2m3/e3m2/e2m1 (chunk16), u8/s8, mxf8 | 4 | element (not pairs) | 2g, 2g+1 | 2:4 | 64 |
| mxf4, nvf4 | 8 | pair of fp4 | 4g..4g+3 | 4:8 pair-wise | 128 |

**tf32 half-indexing.** The A value is `tf32trunc((H[idx1]<<16) | H[idx0])` with H = [lo(el0), hi(el0), lo(el1), hi(el1)]. CONFIRMED, bit-exact for 16/16 codes, but only with `expTF.json` and `expA` taken together.
- Valid codes are 0x4 (el0) and 0xE (el1); 0x0 and 0xF are also exactly safe.
- Other codes splice halves. For example, code 8 gives lo(el0) | lo(el1)<<16.

**Selector idesc[1:0]** (`x_sparse/expSEL.json`, 52 isolated cells; `x_sparse/exp2C3.json`):
- **16-bit kinds (f16, bf16, tf32):**
  - sel 1 reads column meta+1 with the identical law (M=128, M=64, .ws, cta_group::2).
  - sel 2 and 3 → 715.
- **8-bit and fp4 kinds (e4m3, u8, mxf8, mxf4, nvf4):** only sel 0 is legal; 1–3 → 715. The block-scaled kinds were tested at M=128 only.
- **cta_group::2:** only e4m3 sel 1 at M=256 was tested (715).
- An even-column/column-pair explanation is a hypothesis, not tested.

**Metadata TMEM layout** (sel = idesc[1:0]; `x_sparse/expL2_*`, `expL3_*`, `expB_*`, `expVAL*.json`):

| kind group, shape | (row m, group g) → column, lane, nibble |
|---|---|
| 16-bit, M=128 | column meta+sel; lane `(m&~15) \| (m&7) \| ((g/4)<<3)`; nibble `4·((m>>3)&1) + g%4` |
| 8-bit and fp4, M=128 | column meta + g/8; lane m; nibble g%8 |
| 16-bit, M=64 | the same law on the D-lane dl = (m/16)·32 + m%16 (lanes 16–31 of each quadrant unused) |
| 8-bit, M=64 | lane dl, column g/8, nibble g%8 |
| .ws, M=32/64/128 (nb = 4/2/1) | lane block b computes D columns [b·N/nb, (b+1)·N/nb) and reads its own copy at lane M·b + (16-bit law on m, or m for 8-bit). Replication is required. |
| cta_group::2, M=256 / M=128 | each CTA uses the M=128 law on m%128 / the M=64 law on m%64, in its own TMEM (`exp2C.json`, `exp2C2.json`) |

- **16-bit metadata word builder** (M=128): `word(L) = (W[L&~8] >> 16h & 0xffff) | (W[L|8] >> 16h & 0xffff) << 16`, with h = (L>>3)&1. For M=64, apply it on the D-lane.
- **Metadata address:**
  - Column 257 → 716 for bf16 and e4m3. That is 2 launches of 8 cfgs per kind, and no other odd column was tested.
  - Column 258 is used exactly.
  - Lane field 32<<16 is ignored at M=128.

**End-to-end prediction** (`x_sparse/expVAL.json`): 36/36 runs, 389,120 values, 0 mismatches, 0 stray writes in TMEM columns 0–255 (columns 256–511 were not scanned).
- Coverage: 8 kinds at M=128; bf16, tf32, e4m3 and u8 at M=64; sel 1 for bf16, f16 and tf32 at M=128/64; TS for 5 kinds; N=256 for bf16, e4m3 and nvf4.
- Also exact:
  - e5m2, s8, 8-bit .ws, and 2 accumulating MMAs (= 2×ref) (`expVAL4.json`);
  - sub-byte f8f6f4 (e2m1/e2m3/e3m2 same-format plus e4m3×e2m1, M=128 and M=64; 8/8 runs, `expVAL2.json`);
  - 128B swizzle, where A advances +32 B per K-block and B +64 B (`expSWZ.json`);
  - MN-major, the dense law with K → K/2 (`expMN.json`).

**Operand and D layout under sparsity** (`expTS.json`, `expWS.json`, `expX1.json`, `expX2.json`, `exp2C*.json`):
- **SS A:** 32 B per MMA for every kind, following the dense K-major law.
- **TS A:** at the D-lane in 8 consecutive columns, little-endian. Tested for bf16, tf32, e4m3, mxf8, nvf4 and u8; at M=64 for bf16, tf32, e4m3 and u8.
- **.ws TS A:** each lane block reads its own replicated copy of A, as dense does.
- **D layout:**
  - Sparse M=64 and sparse .ws equal dense (bf16, e4m3 qws and u8 iws; 12/12).
  - .ws M=32 → lane 32·(n div N/4) + m, column n mod N/4.
  - .ws M=64 → lane 64·(n div N/2) + m, column n mod N/2.
- **cta_group::2 operand split:** CTA r holds A rows [rM/2, (r+1)M/2) and B rows [rN/2, (r+1)N/2).
- **cta_group::2 at M=128:** sparse **differs** from dense.
  - Dense: lane 64·(n div N/2) + m%64, column n mod N/2.
  - Sparse: lane ((m%64)/16)·32 + (m%64)%16, column n.
  - At M=256, D row m sits in CTA m/128 at lane m%128 for both.

**Throughput-probe value gate (tf32).**
- `gen/res_sp_probe.json` had bad 18944 = 128 × 148.
- Cause:
  - The metadata sat at column 448, filled with 0x3f800000.
  - Rows with (m/8) odd read the upper nibbles 0, 8, f and 3.
  - Code 8 = halves (0,2), which is 0 for 1.0 data. It feeds groups g and g+4, so D = 6 instead of 8 per MMA.
  - `x_sparse/expT.json` reproduces it with value counts {6: 4096, 8: 4096}.
- The throughput-instrument copy `x_sparse/expGATE.json` is summary-only (8670 = 6×1445 against 11560 = 8×1445) because its raw per-lane results were not saved.
- Fix: metadata at column 256 (`gen/sw_sp.py`). tf32 bad = 0 at every M and N in `gen/res_sp_ss.json` and `gen/res_sp_ts.json`.
- Caveat: for mxf8/mxf4 column 256 holds 0x7f7f7f7f, for nvf4 0x38383838, and it is also the SFA column. The gate passes only because uniform fills make D independent of the indices.

NOT-EVALUATED (sparse):
- block-scaled sparse with cta_group::2;
- mxf4 TS (o2_ts);
- cta_group::2 for u8, tf32 and f16, and selector 2/3 with .2CTA;
- .ws with N=256;
- 8-bit .ws TS;
- odd metadata columns other than 257, and selector 1 with an offset metadata column;
- 64B/32B swizzle.

### 4.6 scale_input_d immediate (SASS bits 75..78; `wf/gpu_scaled_reviewed.md`)

| question | result | evidence |
|---|---|---|
| arithmetic | **D = A·B + D_old·2^-s**, s = 1..15: CONFIRMED. All 272 cell groups (17 configs × 16 s) match, and for s ≥ 1 no full cell matches the alternatives H0/H2/H3. Random data only for bf16 SS/TS M=128; f16, tf32 and M=64 used uniform data. | `x_scaled/p1a_h_an.log` |
| model-free check | imm s on D_old = X is bit-identical to a plain MMA on D_old = X·2^-s: 8192/8192 in 3 comparisons (SS s1, TS s1, TS s15). s1(X) equals plain(X) in only 5/8192 cells. | `x_scaled/p2_dinit_result.json`; the 5/8192 count from raw `x_scaled/raw/p2_dinit_outs.pkl.z` |
| alignment exponent | the **scaled** exponent: 128/128 cells (SS+TS) equal the exact sum. The unscaled-exponent model fails in 24 cells (12 SS + 12 TS), e.g. s=15, D_old=2^30 → 32776.0078125. | `x_scaled/p1d_grid_result.json` |
| forming D_old·2^-s | exact exponent shift; denormals produced, not flushed (2^-126 → 0x100 at s=15); underflow is RZ (33/33 cells match RZ, 15/33 RN-even; 0x3 at s=1 → 0x1; 0x00800003 at s=1 → 0x400001; negative cells exclude round-down); the sum is RZ at every s (s=1: (2^24−1)·2^-1 + 16 → 0x4b00000f, where RN gives 0x4b000010; positive sums only) | `x_scaled/p1a_h_result.json`, `x_scaled/p3_den.log` |
| on a !UPT MMA | no effect (bit-identical to plain) | `x_scaled/p2_dinit_result.json` |
| f16 accumulator | applied (s=15 → 0x4c06, low 16 bits, high 16 written 0); SS only | `x_scaled/p1a_h_result.json` |
| 2-CTA | bf16 s=1 at M=256 only (applied) | `x_scaled/p6.log` |
| .WS | **715** on every form tried, with a running s=0 control on all 9 shapes. Binary-edited SS covers M ∈ {32,64,128} × N ∈ {64,128,256}, s=1 (UPT, UPT second MMA, !UPT) and s=15 UPT, plus s=15 !UPT at M=32 N=64 only; binary-edited TS covers M=128 N=64 s=1; assembled SS/TS covers s=1, M=32/128, N=64. | `x_scaled/p1d_ws.log`, `p1a_h.log`, `p2_ws.log` |
| i8 | D_old not scaled, no trap (SS, uniform fills) | `x_scaled/p1a_r.log`, `p1g_result2.json`, `p3_cg2.log`, `p5.log` |
| dense f8f6f4 (e4m3, e5m2, e2m3, e3m2, e2m1) | **applied** on SS and TS (30 cells consistent with AB + 3072·2^-s; 2-CTA SS e4m3 M=256 only), although PTX documents the immediate only for f16/tf32 and the assembler refuses the spelling | `x_scaled/p1g_result2.json`, `p3_cg2.log` |
| block-scaled (mxf8 UTCQMMA+SF, mxf4/nvf4 UTCOMMA) | D_old not scaled, no trap. A/B/SF were uniform and SF was not dumped, so other effects are untested. | `x_scaled/p1a_r.log`, `p3_cg2.log`, `p5.log` |
| sparse | follows the dense rule: applied for f16, tf32 and f8f6f4; not for i8 and nvf4 (s=1, uniform fills) | `x_scaled/p5.log` |
| assembler | accepts 0x1 and 0xf (only these probed) on UTCHMMA only (SS, TS, .WS); refuses 0x0, 0x10, and the immediate on UTCIMMA/UTCQMMA/UTCOMMA (REFUSED_BIND) | `x_scaled/probe_build.log`, `probe_accept.json` |
| cost | none: cy/MMA, issue slope and single-MMA completion are unchanged for base, s=1 and s=15 (e.g. h_ss 128×256: 128 cy/MMA, 232 cy), including sparse. 2-CTA: cy/MMA only (that harness has no single rung). | `x_scaled/p1c_scale_result.json`, `p3_cg2_result.json`, `p5_result.json` |

NOT-EVALUATED:
- a scaled −0 and negative NaN payloads with AB ≠ 0 (the −0 and NaN cells above had AB = +0 and give the same output at s=0);
- 2-CTA with tf32 or s ≠ 1, and 2-CTA single-MMA latency;
- the immediate combined with the lane mask or max_shift;
- whether the .WS trap depends on any idesc field.

### 4.7 .ASHIFT (SASS bit 74): TMEM A-tile rewrite (`wf/gpu_scaled_reviewed.md`)

| question | result | evidence |
|---|---|---|
| what the MMA reads | A **unshifted**; "reads A shifted" is REFUTED | `x_scaled/p2_ash_result.json`, `p1e_result.json` |
| side effect | **after the read, rewrites the A tile in TMEM**: lane i ← old lane i+1 for i%32 = 0..30 (124/128 lanes); lanes 31/63/95/127 keep their value. Each 32-lane sub-partition shifts on its own, with no wrap. The rewrite follows the A address (A at rel col 288 → only those 8 columns change). Columns outside the tile are untouched within the dumped window (rel cols 256..319). All 8 columns were seen to shift with e4m3/s8 data; bf16/tf32 images distinguish only column 0. Control: the imm-only kernel leaves A unchanged. | `x_scaled/p2_ash_result.json` |
| later MMAs | a following plain, ASHIFT or A_REUSE MMA (producer without A_KEEP) sees the shifted tile. Two ASHIFTs shift by 2: lanes 28..35 hold rows 30,31,31,31,34,35,36,37. | `x_scaled/p1f.log`, `p4.log`, `p2_ash_result.json` |
| 2-CTA (M=256, M=128) | each CTA's tile is rewritten with the same pattern, and no row crosses CTAs (CTA0 lane 127 keeps row 127); bf16 only | `x_scaled/p6.log` |
| kinds | **applied:** bf16, tf32, e4m3 (dense UTCQMMA), s8 (UTCIMMA), mxf4/nvf4 (UTCOMMA, binary edit; rows 14-periodic, so the lane map is fixed only mod 14). **No observed effect, no trap:** mxf8 (UTCQMMA+SF); the effect on SF is untested. **Not tested for semantics:** f16-format A, other f8f6f4 formats, u8. | `x_scaled/p2_ash_result.json`, `p1h_result.json`, `p3_o2ts_result.json` |
| legality | legal only on **TS** (1-CTA M=128; 2-CTA). **715** with running controls: SS (M=128 and M=64), .WS SS, 1-CTA TS M=64 (bf16, e4m3), ASHIFT + A_KEEP, 2-CTA SS (M=256 N=64). .WS TS traps too, but only in the assembled form without a same-kernel control. | `x_scaled/p1e.log`, `p1b.log`, `p2_ash.log`, `p4.log`, `p3_cg2.log` |
| assembler | accepts TS UTCHMMA, UTCIMMA, dense UTCQMMA, and `UTCHMMA.WS.ASHIFT` (which then traps); refuses SS `UTCHMMA.ASHIFT`, the `.ASHIFT.WS` order, `UTCQMMA.ASHIFT` with SF, and `UTCOMMA.4X.ASHIFT` | `x_scaled/probe_build.log`, `probe_accept.json` |

**Cost** (TS, M=128; `x_scaled/p1c_ash_n_result.json`, `p1c_ash_b_result.json`, `p1c_ash_result.json`):

| N | 8 | 16 | 24 | 32 | 48 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|
| bf16 cy/MMA base → ash | 8 → 12 | 9 → 12 | 12 → 14 | 16 → 16 | 24 → 24 | 32 → 32 | 64 → 64 | 128 → 128 |
| bf16 single-MMA completion (cy) base → ash | 78 → 78 | 78 → 78 | 78 → 86 | 86 → 90 | 94 → 98 | 102 → 106 | 134 → 138 | 198 → 202 |

- The same +4 cy shows up at N ≥ 32 for tf32 (134 → 138, N=128), f16 (134 → 138), e4m3 (85 → 89 at N=32; 101 → 105 at N=64) and s8 (107 → 111).
- nvf4 shows +2 (136 → 138); mxf8 shows +0.
- The 8 ASHIFT cy cells of `p1c_ash_n_result.json` (bf16 N=8..64, e4m3 N=16/32) fit max(12, 8+N/4, N/2). That is a 2-constant fit with the 8+N/4 term set essentially by the N=24 point, not a validated law.
- The timing kernels use uniform A, so they do not show that the rewrite hazard is ordered correctly at ladder rates.

NOT-EVALUATED:
- A tiles at a non-zero lane base;
- the cost under concurrent LDTM/STTM;
- `UTCOMMA.ASHIFT` and `UTCOMMA.ASHIFT.4X` spellings;
- block-scaled ASHIFT with non-uniform SF;
- semantics at TS M=128 N=8/24/40.

### 4.8 Disable-output-lane mask, .ws zero-column mask, max_shift (`wf/gpu_masks_reviewed.md`)

The UR-vector operand sits in MMA bits [48:56). ptxas lowering (CONFIRMED):

| PTX | SASS |
|---|---|
| cg1 disable-output-lane `{dl0..dl3}` | UR20..23, operand UR20 |
| cg2 disable-output-lane, 8 words | UR8..15, operand UR8 |
| `.ws` zero-column mask | UR34 pair |
| `collector::a::fill / use / lastuse / discard` | `.A_KEEP / .A_REUSE.A_KEEP / .A_REUSE / none` |
| `.ws collector::bN::fill / use / lastuse / discard` | `.B_KEEP / .B_REUSE.B_KEEP / .B_REUSE / none`, plus `.BUFFERn` |

**Disable-output-lane (non-.ws).** All CONFIRMED (`x_masks/exp1_result.json`, `exp9_result.json`, `exp10b_result.json`).
- **cg1** reads 4 URs; words 4–7 set to all ones disable nothing.
- **Bit mapping:** bit i of UR[base+j] disables **TMEM lane 32j+i**. Words 1<<k disable lanes 0, 33, 66 and 99. This holds on single-bit, full-word and random cells, and for TS, i8 and e4m3.
- **Base alignment:** the base must be 4-aligned. UR0 and UR4 work; UR1, UR2 and UR6 → 715 (the only misaligned bases tried).
- **Disabled lanes keep their old D.** In !acc cells they still hold the sentinel, not 0. Columns ≥ N are untouched (shown at N=64).
- **M=64** uses the same physical-lane mapping: rows sit in lanes (m/16)·32 + m%16. The row-index hypothesis fails on all 3 M=64 cells (reviewer recomputation; the `match_H_row_index` key has no archived script).
- **cg2** reads 8 URs: words 0–3 → rank 0 (the issuing CTA in every test) at lanes 32j+i, and words 4–7 → rank 1, at M=256 and M=128.
  - A UR4 base → 715, so the 8-alignment rests on this single case.
  - `M256_rand_acc` has the same disabled set as `M256_rand`; its "mixed" lanes are only a baseline artifact.
- **Cost:** cy/MMA is unchanged for SS M=64/128 × N=64/128/256 and for TS N=16..256. Single-MMA completion rises by +0 to +1 cy (SS M128N64 136 → 137; `x_masks/res_exp4.json`).
  - The value gate was off for masked timing cells, so for `h_ss_m` the run itself does not show that the mask was active.
  - For the timing artifact `tc5x_masks_2`, only the first MMA of blocks 0 and 1 was re-disassembled.

**.ws zero-column mask** (2 URs, the PTX descriptor rather than a raw bitmask; model2 matches 55/55 cells). All CONFIRMED (`x_masks/exp2_result.json`, `exp2c_result.json`).
- **Bit 39** gates the whole mask.
- **Run structure.** Each sub-mask alternates starting with fs_i. Runs of 1 (B column zeroed) last skip+1 columns and runs of 0 last use+1. This matches the PTX examples; the PTX field text has the two swapped.
- **sc_i** shortens the first run to max(L_first − sc_i, 1). It is not a plain skip, and was tested only for (skip, use) = (2,3) and (1,2).
- **Sub-masks per M:** M=128 uses one (sc1–3 and fs1–3 are ignored), M=64 two halves, M=32 four quarters.
- **A zeroed column contributes 0:** D = 0 with !acc, D unchanged with acc.
- **Column shift**, bits 56–61: output column n reads B column n+s at every M. Mask bits index the output column after the shift.
- **Base:** UR0, UR2 and UR6 work; UR1 and UR3 → 715. Junk in words 2–3 has no effect.
- **Other forms:** works on TS .ws. On a B_REUSE MMA the mask applies at the reusing MMA, and the collector stores the unmasked B.
- **Reserved bits 36–38:** NOT-EVALUATED. Only bit 36 was set, with Non-Zero=0 and no shift; it neither trapped nor changed D.

**idesc max_shift [30:32) on .ws.** CONFIRMED.
- A shift s is legal only if s ≤ {0, 8, 16, 32}[max_shift]; otherwise 715. Every s ≥ 1 traps with max_shift=0, and the boundaries s8/9, s16/17 and s32/33 behave as stated.
- M=32 with max_shift=3 traps even without a shift.
- On its own it has no effect on values, cy/MMA or completion, and it is ignored on non-.ws forms (one value cell).
- It does not change the B_KEEP fill width: exactly N columns are captured (N=64 with max_shift 0–3; N=128 with 0 only).

**Zero-column cost** (`x_masks/res_exp4.json`, slot `hws_z`).
- Descriptors zero, ex2 and all-columns-zero leave cy/MMA unchanged; single-MMA completion rises by +1 cy.
- A column shift costs throughput:

| cy/MMA (single-MMA cy): base → shift 8 (max_shift 1) / shift 32 (max_shift 3) | N=64 | N=128 | N=256 |
|---|---|---|---|
| M=128 | 48 → 50 / 56 (136 → 139 / 145) | 74 → 76 / 82 (168 → 171 / 177) | 138 → 140 / 146 (232 → 235 / 241) |
| M=64 | 32 → 34 / 42 (106 → 111 / 121) | 48 → 50 / 60 (122 → 127 / 139) | 80 → 82 / 92 (154 → 159 / 171) |
| M=32 (shift 8 only) | 28 → 32 (98 → 103) | 44 → 48 (114 → 119) | 76 → 80 (146 → 151) |

Per-rung example, M128 N64 shift 8: 1689 / 3289 / 6489 / 12889 cy for 32 / 64 / 128 / 256 MMAs.

### 4.9 Collector value semantics (`wf/gpu_masks_reviewed.md`; data encoding D = (m+1) + 512(n+1) + v·2^18 + w·2^20; every x_masks collector test ran twice, bit-identical)

**Round-3 rows** (marked "round 3"; `wf/gpu3_misc2_reviewed.md`) come from x_misc2 artifacts tc5x_misc2_2 (`x_misc2/res_cs.json`), tc5x_misc2_4 (`x_misc2/res_b4.json`) and tc5x_misc2_6 (`x_misc2/res_pred.json`, `x_misc2/res_pred2.json`) (`x_misc2/results_log.json`). They use a different value check:
- Warp w's A region holds the uniform bf16 value a_w and its B region b_w.
- In each of 148 CTAs, every lane of the first and last TMEM column of warp w's D tile must equal nmma·16·a_w·b_w. Here nmma = 1441 is the number of MMAs that execute (`x_misc2/sw_coll2.py`, `x_misc2/sw_pred.py`).
- `x_misc2/res_b4.json` stores warp 0's value only.

**A collector (non-.ws; SS and TS share one).**

| rule | verdict |
|---|---|
| Inside the reuse window (back-to-back, or commit without wait), `.A_REUSE` ignores its own descriptor and uses the filled A (`ak\|ar`, `ak\|bar3\|ar`, `mak\|mar` all give v=1) | CONFIRMED |
| A_REUSE skips the smem read | NOT-EVALUATED by value: no in-window smem rewrite was done. Indirect support only: mm2 A_KEEP 8 cy against 39 cy plain at M128N8. |
| After commit + wait, separate blocks, or an idle spin, REUSE silently re-reads smem through its **own** descriptor, with no trap | CONFIRMED |
| Drop threshold, measured from before MMA1 to after MMA2 issue: M128N64 reuses at 64 cy and drops at ≥ 96; M128N256 reuses at 160 and drops at ≥ 192; granularity 32 cy | measured. The N256 cells cannot separate "reused" from "MMA2 not written", and the pipe-drain cause is an inference. |
| Any intervening MMA without A_KEEP/A_REUSE drops the collector (plain SS, plain .ws, .ws B_KEEP) | CONFIRMED |
| Concurrent issuers on one SM (round 3): 2 or 4 warps, each doing an `.A_KEEP` fill + `.A_REUSE.A_KEEP` ladder with distinct A values 1–4. Every issuer's D = nmma·16·a_w exactly, so no warp consumes another warp's collector contents (`x_misc2/res_cs.json`, var kk, astride 8192; 5 cells at M128 N16/64/128). The predicated mixed-role variant (warp 0 A_KEEP ladder, the other warps plain SS, distinct A) is also exact per issuer (`x_misc2/res_pred.json`, var pkp). The rate falls to the plain SS law (§3.5): 39 / 48 / 64 cy/MMA per SM at N = 16 / 64 / 128 in 10/10 multi-issuer cells, with the same or distinct A. One issuer gets 9 / 32 at N = 16 / 64 (`x_misc2/res_cs.json`) | CONFIRMED. Ownership tagging, smem refetch and per-warp collectors are not distinguished (NOT-EVALUATED) |
| TS (`UTCHMMA tmem[A]`) with `.A_KEEP` / `.A_REUSE` / `.A_REUSE.A_KEEP` (round 3; modifiers present in `x_misc2/dis/tc5x_misc2_4_dis.json`): it runs, and warp 0's D is correct in 28/28 cells, 8 of them plain controls. cy/MMA equals plain TS at all 8 shapes: 8/9/16/32/64 at M128 N8/16/32/64/128, and 8/9/32 at M64 N8/16/64. With 2 or 4 issuers at M128 N16/64 it stays 9 / 32 per SM (`x_misc2/res_b4.json`) | CONFIRMED. Per-issuer values in its 2/4-issuer cells were not checked (NOT-EVALUATED) |
| `use` keeps the collector, `lastuse` invalidates it, and REUSE without a prior KEEP reads memory | CONFIRMED |
| .ASHIFT together with A_KEEP | 715 (§4.7) |

**B collector (.ws, `.BUFFERn`).**

| rule | verdict |
|---|---|
| BUFFERn selects distinct storage for b1/b2, b0/b3 and b0 vs b1; at least two buffers can be valid at once | CONFIRMED |
| Four independent buffers | NOT-EVALUATED: no 3- or 4-way fills, and b0/b2, b1/b3 and b2/b3 never tested |
| A never-filled buffer reads smem | CONFIRMED (assumes no stale state across launches) |
| Buffers survive commit + wait and a 1056-cy gap | CONFIRMED |
| B_REUSE skips smem and ignores its own descriptor (rewrite test plus rewrite control) | CONFIRMED |
| Concurrent .ws issuers (round 3): 2 or 4 warps, each running a `.B_KEEP` fill + `.B_REUSE.B_KEEP` ladder on BUFFER0 with distinct B per warp (1, .5, .25, .125). Every issuer's D is exact (`x_misc2/res_cs.json`, var bb, bstride 8192; 7 cells at M128 N64/128 and M32 N64/256). The predicated mixed-role variants (warp 0 BUFFER0 vs the others BUFFER1, or warp 0 B_KEEP vs the others plain .ws) are also exact per issuer (`x_misc2/res_pred.json`, vars pbb1, pbp). The rate falls to the plain .ws law in 14/14 multi-issuer cells, with the same or distinct B: 48 / 74 cy/MMA per SM at M128 N64/128, and 28 / 76 at M32 N64/256. One issuer gets 39 (M128 N64) and 15 (M32 N64) (`x_misc2/res_cs.json`) | CONFIRMED. Per-warp buffers vs smem refetch are not distinguished (NOT-EVALUATED) |
| Invalidation: lastuse; a .ws discard on buffer n invalidates n (n = 0, 3), while d0 and d2 spare b1; a non-.ws MMA invalidates b0 (with A_KEEP) and b1 (plain); a TS .ws discard invalidates b0 | CONFIRMED (b2/b3 not tested for the non-.ws and TS cases) |
| Reuse with a different N or M re-reads smem | CONFIRMED |
| **Column-shifted reuse:** columns whose source is < N come from the buffer; the extra s columns are fetched from the **fill's** smem address, never the reuse descriptor | CONFIRMED |
| A shifted `use` extends the buffer | measured once, but rests on a second smem-rewrite slot with no positive control (`x_masks/exp6c.log`) |
| Non-.ws: `.BUFFER1` alone → 715; a B_KEEP-then-B_REUSE pair → 715, but which modifier traps is not isolated | CONFIRMED / NOT-EVALUATED |

**Guard predicate (round 3).**
- A UTCHMMA or UTCHMMA.WS whose uniform guard predicate is false (`@!UP`) does not execute. D counts exactly the active MMAs in 41/41 cells (`x_misc2/res_pred.json` 27, `x_misc2/res_pred2.json` 14). The active MMAs covered plain, A_KEEP, B_KEEP, BUFFER0 and BUFFER1 forms. CONFIRMED.
- It still costs pipe time (§3.7).
- Whether it invalidates a collector is NOT-EVALUATED. One issuer alternating active and guard-false MMAs costs the same per pair whether the active MMA is plain or KEEP: 51 / 75 / 107 cy at M128 N16/64/128, and 37 / 85 at .ws M32 N64/256 (`x_misc2/res_pred2.json`). That does not separate a dropped collector from pipe occupancy.

**Collector cost** (`x_masks/res_exp4.json`). B_REUSE.B_KEEP costs the same on BUFFER0–3 and reproduces mm2 bkeep exactly:

| cy/MMA | N=64 | N=128 | N=256 |
|---|---|---|---|
| M=128 | 39 | 64 | 128 |
| M=64 | 23 | 32 | 64 |
| M=32 | 15 | 18 | 32 |

- Repeated same-shift reuse (shift 8) costs the same as unshifted reuse. This is the steady state; a first shifted reuse after an unshifted fill was not measured.
- A_REUSE.A_KEEP with a lane mask runs at 32 / 64 cy/MMA for N = 64 / 128, the same as mm2 akeep.
- mm2 "alast" runs at plain speed, consistent with the smem fallback.

NOT-EVALUATED:
- lane and zero-column masks on .sp forms;
- cg2 lane-mask cost;
- block-scaled collectors;
- whether a plain MMA from another warp evicts a collector. The per-warp if/else kernels were refused with `multi_entry_region` (`x_misc2/build_2_try3_bp_refused.log`, `x_misc2/build_2_try4_bbw_refused.log`), and the predicated substitute is confounded by the guard-false cost;
- concurrent issuers each on its own buffer, BUFFER0–3 (the same refusal; only the BUFFER0 vs BUFFER1 mixed variant ran);
- whether a guard-false MMA invalidates a collector.

### 4.10 Round-3 (x_num2) outcome and remaining gaps

These were the eight explicit x_num2 targets. The scope of every x_num2 cell: cta_group::1, M=128, N=64, K-major, no swizzle, SS plus 11 TS replays. Sources: `wf/gpu3_num2_reviewed.md` and the `x_num2/` files cited in §4.1–4.3.

| # | target | outcome | where |
|---|---|---|---|
| 1 | Is C truncated onto the 2^(max(s, e_C) − 25) grid, with C both much smaller than and dominating the products? | CONFIRMED: truncated toward zero. C-exact, C-RNE ‡ and C-floor ‡ are REFUTED. A dominating C sets the anchor | §4.2 |
| 2 | Do zero products enter the anchor? What is the anchor of a subnormal operand? | Zero products, and a zero C, are excluded: CONFIRMED. A subnormal operand anchors at 1−bias (bf16, f16, tf32, e4m3, e2m3, e3m2, e2m1): CONFIRMED. A subnormal C anchors at −126: CONFIRMED. New: the clamp X ≥ −133 is CONFIRMED (fitted, then tested a priori); its mechanism is NOT-EVALUATED | §4.2 |
| 3 | tf32 truncation of the B operand | CONFIRMED: truncated to 10 bits, before NaN/Inf detection. RNE and keep-more-bits are REFUTED | §4.1 |
| 4 | f16 accumulator output rounding and precision (f16, tf32 and f8f6f4 inputs) | F=25 grid with one RNE ties-to-even rounding: CONFIRMED for f16 and all six f8f6f4 formats; RZ is REFUTED. Overflow gives ±inf and NaN gives 0x00007fff. tf32 inputs cannot use c_format 0 (715) | §4.1 |
| 5 | fp8 subnormal, NaN/Inf and −0 inputs; NaN/Inf/overflow propagation; fp32 subnormal outputs | CONFIRMED: fp8 subnormals decode exactly; the NaN/inf code sets; canonical NaN 0x7fffffff; overflow gives ±inf, not FLT_MAX; no intermediate overflow; gradual RZ subnormal outputs; an all-(−0) sum gives +0 (F32 output only). e5m2 0xfd/0xff: NOT-EVALUATED (never in an input) | §4.1, §4.2 |
| 6 | fp6 element order inside chunk16; dense mixed formats other than e4m3×e2m1; dense E3M4 | fp6 LSB-first: CONFIRMED. 11 more ordered mixed pairs: CONFIRMED (12 of 30 now run). Dense E3M4: re-CONFIRMED on random data | §4.1 |
| 7 | int8 saturation and wrap with C near INT32_MAX/MIN (bit 3 on/off); c_format 0/3 on i8; negate B on i8 | Bit 3 = 0 wraps and bit 3 = 1 clamps: CONFIRMED for 4 signedness combinations. c_format 0/3 → 715. s8 negate B → 715 | §4.3 |
| 8 | negate/transpose bits on tf32 and f8f6f4; the saturate bit on float kinds | Negate is honoured on tf32, e4m3 and e2m1 (tested without C). The saturate bit traps 715 on tf32, e4m3, e2m1, e2m3 and f16 with F16 accumulation, as on bf16. Major (transpose) bits are legal, and bf16, e4m3, e2m1 and s8 read the MN-major no-swizzle layout (runtime-input section). The tf32 MN-major value is NOT-EVALUATED (all-zero D-init) | §4.1 |

Still NOT-EVALUATED after x_num2 (dense numerics):
- the mechanism of the X ≥ −133 clamp (grid floor, implicit anchor, or flush below 2^−158), and whether it also applies to block-scaled kinds;
- every x_num2 law outside its scope: cta_group::2, sparse, M=64, N > 64, swizzled layouts, .ws;
- the zero sign of an F16 result; a subnormal f16 C;
- e5m2 0xfd/0xff;
- +inf vs FLT_MAX on overflow with f8f6f4 inputs (reachable only through C);
- C below the anchor with e5m2, e3m4, e2m3 or e3m2 inputs;
- negate with C present (negating the product vs the result); negate on f16 inputs, e5m2, e2m3, e3m2, e3m4 and u8;
- the saturate bit on f16 inputs with F32, and on e5m2, e3m2 and e3m4;
- c_format 2/3 on f16, tf32 and f8f6f4 inputs;
- the 18 dense mixed ordered pairs not run;
- the tf32 MN-major value (needs a sentinel or nonzero D-init);
- a TS read of A from TMEM shown by value (needs poisoned smem A).

Block-scaled numerics gaps that are **not** in x_num2's explicit list, so they stay NOT-EVALUATED:
- the nvf4 LAW-O exponent definition (needs ue4m3 scales where the two definitions give different results);
- nonzero product vs nonzero A element in the chunk rule (needs a chunk with nonzero A but zero B);
- an independent C and e_C < E for LAW-O/LAW-Q;
- discriminating rounding cases with non-power-of-two ue4m3 scales;
- fp4 K order within a UTCOMMA row;
- the SF location for n ≥ 128;
- SF column offsets that are not multiples of the code-pattern period (e.g. +34, +48);
- the TS lane law and the TS block-to-byte order;
- forced vs stale zero outside the allocation.

## 5. TMEM load/store, UTCCP/UTCSHIFT, allocation, commits, UR forwarding

Silicon: B200 sm_100a, 148 SMs, NVML ≈1965 MHz.

Source write-ups:
- `wf/ana_tmem_verified.md`, `wf/ana_enc-tm_verified.md`
- `wf/gpu_utccp_reviewed.md`, `wf/ana_enc-cp-bar_verified.md`
- `wf/gpu_alloc_reviewed.md`, `wf/ana_revalidate_verified.md`
- `wf/gpu3_tmcp2_reviewed.md` (round 3, `x_tmcp2`; its corrections win over `wf/gpu3_tmcp2_findings.md` and `x_tmcp2/verdicts.json`)
- `wf/gpu3_misc2_reviewed.md` (round 3, `x_misc2`; its corrections win over `wf/gpu3_misc2_findings.md` and `x_misc2/verdicts.json`)
- `x_main/NOTES.md`

Where an analyst or findings version disagrees with these, these win. "(re-derived)" means this section recomputed the number on CPU from the named file.

Round 3: `x_tmcp2` (TMEM/UTCCP/UTCSHIFT gaps; builds tc5x_tmcp2_1 … _6) has finished and is folded in below, marked **[round 3]**. `x_tmcp2/verdicts.json` lists 39 entries (36 CONFIRMED, 1 REFUTED, 2 NOT-EVALUATED). The review downgrades three of them (old-harness constant attribution, FENCE-release split, UTCCP.4x256b "pipe rate"); they appear here as NOT-EVALUATED with the reason. The raw ladders `x_tmcp2/raw_tl.json`, `raw_tl_pad.json`, `raw_sv_{val,align,align2,edit}.json` and the `_1`–`_3` cubins are sha256-pinned in `x_tmcp2/LARGE_ARTIFACTS.sha256`, not committed; the `res_*`, `chk_*`, `laws_tl.json`, `lat_decomp.json` and `dis_*` summaries are. `x_misc2` has also finished. Its item 5 (commit costs) was skipped as already settled by `x_alloc` and is NOT-EVALUATED in round 3 (§5.12). Its two-CTA-per-SM run (§5.13) and its timestamped LDTM probe (§5.12) are folded in below.

### 5.1 LDTM/STTM harness

Files:
- Generator and runner: `gen/gen_tm.py` and `gen/run_tm.py` (artifact tc5_tm3).
- Results: `gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json` and `gen/tm_c.log` (commit 6452bd15).
- **v2 supersedes** the pre-fix files, which came from the git 3dab2855 generator: `gen/res_tm_32x32b.json` + `gen/tm_a.log`, and `gen/res_tm_16x64b_16x128b_16x256b_16x32bx2.json` + `gen/tm_b.log`.

**Launch**
- 148 CTAs, one per SM, with nw ∈ {4, 8, 16} warps.
- Warp w uses lane quadrant w%4 and column group w/4. Each group gets 512/(nw/4) columns.
- At nw=4 there is one warp per sub-partition (SP).

**Timed blocks** (inline SASS, CS2R→CS2R after `__syncthreads`, with `R2UR UV0; R2UR UV1; NOP; NOP` before t0)
- LD lat: `LDTM; IADD3` consuming the first and last destination registers.
- ST lat: `STTM; FENCE.VIEW.ASYNC.T; LDTM.x1 (32x32b); IADD3`.
- cy/op: (8-op block − 4-op block)/4. This is a 2-point slope with no icpt/resid.
- Reps: 8, rep 0 dropped, so each median covers 148·nw·7 samples.
- Register sets: two sets and two TMEM regions alternate when regs/op ≤ 64. At regs/op = 128 there is one set.
- The second region sits at ta + cols when 2·cols fits the warp group's column budget. Otherwise it aliases the first (tb = ta; `gen/gen_tm.py`).

**Not recorded:** no value gate (O[63] is never checked), no per-sample raw file, no clock. TB/s figures below use 1965 MHz from `gen/raw_bf16_ss.json`.

**v2 cell counts**
- 155 cells: 147 OK and 8 `LAUNCH_OUT_OF_RESOURCES`, all at nw=16.
- The 8 failures: 32x32b x64/x128, 32x32b.PACK x64, 16x64b x64, 16x128b x32, 16x256b x16, 16x32bx2 x64/x128.
- 0 MISALIGNED.
- 4 further nw=16 cells were skipped by the runner's column-budget filter: 16x64b x128, 16x128b x64, 16x256b x32, 16x256b.PACK x16 (re-derived from `gen/gen_tm.py` combos).

### 5.2 Cost unit and laws

U is the cost in 32x32b-column units per warp op (`wf/ana_tmem_verified.md`):

| SASS op | U/op | tmem_cols |
|---|---|---|
| 32x32b.xN | N | N |
| 16dp32bit_t0_t15.xN (one 16x32bx2 half) | N | N |
| 16dp64bit.xN | 2N | 2N |
| 16dp128bit.xN | 4N | 4N |
| 16dp256bit.xN | 16N | 8N |
| any shape .PACK16BIT / .EXPAND16BIT | 2 × the unpacked U | 2 × |

`x_main/NOTES.md` states the same law per lane-word:
- An op moving W words streams at R = 64 (32x32b), 32 (16x64b, 16x128b, 16x32bx2 half) or 16 (16x256b) words/cy, and U/2 = W/R.
- Equivalently, each warp moves 2 TMEM columns/cy for every shape except 16x256b, which moves 1 column/cy.

Laws, in the verified form. The (L−8)/k term replaces the fixed 5.5-cy LD floor in `x_main/NOTES.md`.

| quantity | law |
|---|---|
| LD latency, nw=4 | L = max(19, 18 + U/2) |
| ST latency (STTM + FENCE.VIEW.ASYNC.T + dependent LDTM.x1), nw=4 | L + 12 |
| LD cy/op, nw=4 | max((L − 8)/k, U/2); k = 2 for two register sets (regs/op ≤ 64), k = 1 for one set (regs/op = 128) |
| ST cy/op, nw=4 | max(1, U/2) |
| cy/op at nw = 8 or 16 | max(cy/op at nw=4, (nw/4)·U/2) |
| SM ceiling | 2 U/cy per SP = 8 U/cy/SM |

Notes on the laws:
- **The (L−8)/k term is a harness artifact.**
  - For the single-set (k = 1) cells, `wf/ana_tmem_verified.md` attributes it to WAW on the register set, not to TMEM.
  - For k = 2 the same cause is inferred from the k-dependence.
  - [round 3] L − 8 = max(11, 10 + U/2) is the measured LDTM issue → dependent-issue latency, and a single warp's LD interval is that latency divided by k for k = 1–4 (x1: 11 / 5.5 / 3.4375 / 2.75 cy/op). This register-set reuse limit is CONFIRMED (§5.2a; `x_tmcp2/res_tl.json`).
- **Saturation points.** LD saturates when (nw/4)·U ≥ 10 + U/2, i.e. U ≥ 20 / 6.7 / 2.9 at nw = 4 / 8 / 16. ST saturates from U = 2 at nw=4.
- **The constant 18** includes the CS2R and IADD3 overhead.
  - [round 3] The LDTM latency itself is now measured: issue → dependent issue = max(11, 10 + U/2) in 13/13 cells (§5.2a; `x_tmcp2/lat_decomp.json`).
  - [round 3] The tc5_tm3 latencies equal 8 + that latency in every 32x32b nw4 cell. How those 8 cy split between the R2UR forwarding stall and consumer issue is NOT-EVALUATED, because the tc5_tm3 binary was not disassembled (§5.2a, §5.15).
- **Per-SP or SM-wide ceiling: per SP, CONFIRMED [round 3]** from nw=1/2/3/4 ladders (§5.2a; `x_tmcp2/res_tl.json`). Caveat: warp w can only address lane quadrant w%4, so a per-SP limit cannot be told apart from a per-lane-quadrant datapath limit.
- **Equal U is law-equal, not bit-identical** (v1, `wf/ana_tmem_verified.md`):
  - 16x128b.xN ≡ 16x64b.x(2N) only for N = 1, 2; at N ≥ 4 ld4/ld8 differ by 1 cy even at nw=4.
  - 16x256b.xN ≡ 32x32b.x(16N) only for x1↔x16.

**Retrodiction of the verified law on v2** (re-derived; 147 cells, 400 predictions):

| quantity | nw | cells | exact | 0<\|r\|≤0.5 | 0.5<\|r\|≤1 | \|r\|>1 |
|---|---|---|---|---|---|---|
| LD lat, ST lat, LD cy/op, ST cy/op | 4 | 53 each | 53 each (212/212) | 0 | 0 | 0 |
| LD cy/op | 8 | 53 | 51 | 2 | 0 | 0 |
| ST cy/op | 8 | 53 | 41 | 12 | 0 | 0 |
| LD cy/op | 16 | 41 | 33 | 8 | 0 | 0 |
| ST cy/op | 16 | 41 | 6 | 9 | 6 | 20 |
| **total** | | 400 | **343** | 31 | 6 | **20** |

**Misses with |r| > 0.5.** All 26 are ST cy/op at nw=16, given as measured/predicted:
- 32x32b: x1 4/2, x4 11/8, x8 17.25/16, x16 33/32, x32 66.5/64.
- 16x32bx2: x1 4/2, x4 11.25/8, x8 17.25/16, x16 32.75/32, x32 66.5/64.
- 16x64b: x2 9.375/8, x4 17/16, x16 66.5/64.
- 16x128b: x1 9.375/8, x2 17/16, x4 30/32.
- 16x256b: x1 29.75/32, x2 62.25/64.
- PACK forms:
  - 32x32b x4 17/16, x16 65.75/64;
  - 16x64b x1 9.75/8, x4 30/32;
  - 16x128b x1 17.25/16, x4 61.875/64;
  - 16x32bx2 x4 17/16, x16 66.5/64.
- [round 3] The two x1 misses (32x32b and 16x32bx2, 4/2) match the per-SP small-op floor m·max(1, U/2) = 4 at m = 4 warps per SP (re-derived; §5.2a). 32x32b x4 nw16 ST also misses the per-SP law in round 3: 9.0625 vs 8 on the window marginal (`x_tmcp2/laws_tl.json`).

**The `x_main/NOTES.md` law** (`x_main/tm_laws.py` → `x_main/tm_laws_out.txt`, tolerance max(1 cy, 5%)) gives 376 hits and 24 misses (re-run, same).
- 11 misses are nw=4 LD cy/op, all fitted exactly by the (L−8)/k term:
  - the knee: 7 vs 5.5;
  - single-set cells: 74/138 vs 64/128.
- 13 misses are ST at nw=16.

**Loaded latency** (re-derived, v2):
- nw=8: p10 equals the unloaded L in 53/53 cells.
- nw=16: p10 is L+1 in 19 cells and L+2 in 22.
- In v1 (`wf/ana_tmem_verified.md`):
  - p90−p10 at nw=8 was U/2 (−3 … +4).
  - At nw=16 the spread was a constant 18 cy for U ≤ 8, and "U/2 per queued warp" fits only U ≥ 16.

**v1↔v2 reproducibility** (`wf/ana_tmem_verified.md`):
- At nw=4, 35/39 cells are identical; the other 4 differ only in st4/st8, by +1.
- Overall, 49/106 common cells differ. nw≥8 medians move by several cy, e.g. 16x64b x2 nw16 ST 6.625 → 9.375.
- The harness also changed between runs.

### 5.2a Round-3 ladders: per-SP law, LDTM latency, LD/ST sharing (`x_tmcp2`)

**Harness** (build tc5x_tmcp2_1, `x_tmcp2/t2_tl.cu`; 16-NOP variant tc5x_tmcp2_4, `x_tmcp2/t2_tlpad.cu`; mixed LD/ST tc5x_tmcp2_5, `x_tmcp2/t2_mix.cu`):
- 16 CTAs. Active-warp masks: nw1, nw2_diffSP, nw2_sameSP, nw3_sameSP, nw4_1perSP, nw4_sameSP, nw8 (2 per SP), nw16 (4 per SP). SP = warp % 4, and warp w addresses lane quadrant w % 4.
- Ladders of 1/2/4/8/16/32 ops; every rung stores raw t0/t1; 112 samples per rung per active warp.
- Slopes are taken from the SM window (max t1 − min t0). Law verdicts use the marginal between the 16- and 32-op rungs.
- Kernels: 32x32b.x1 with k = 1/2/3/4/8 register sets; 32x32b x2/x4/x8/x16/x32, 16x64b.x8 and 16x256b.x2 with k = 2.

**Per-SP ceiling, CONFIRMED** (`x_tmcp2/res_tl.json`). 32x32b.x32, window marginal in cy/op per warp. SM cols/cy is re-derived as active warps × 32 / marginal.

| config | m (warps in busiest SP) | LD | ST | SM cols/cy (LD) |
|---|---|---|---|---|
| nw1 | 1 | 16.000 | 16.000 | 2 |
| nw2_diffSP | 1 | 16.000 | 16.000 | 4 |
| nw2_sameSP | 2 | 32.000 | 32.0625 | 2 |
| nw3_sameSP | 3 | 48.000 | 48.125 | 2 |
| nw4_sameSP | 4 | 64.000 | 63.000 | 2 |
| nw4_1perSP | 1 | 16.000 | 16.000 | 8 |
| nw8_2perSP | 2 | 32.000 | 32.0625 | 8 |
| nw16_4perSP | 4 | 64.000 | 63.0625 | 8 |

- One warp gets 256 B/cy (2 cols/cy; nw1 rungs LD 40/53/85/149/277/533, ST 48/64/96/160/288/544). One SP is capped at 2 cols/cy. The SM reaches 1024 B/cy (8 cols/cy) only with all 4 SPs busy.
- A single SM-wide pipe would give two same-SP warps 16 cy/op each; they get 32. Per-warp LD marginals equal the window (32/48/64), so same-SP warps interleave.
- Configurations that differ only in idle SPs give identical medians: nw1 = nw2_diffSP = nw4_1perSP, nw2_sameSP = nw8, nw4_sameSP = nw16.

Other kernels, same marginal, LD / ST cy/op per warp (`x_tmcp2/res_tl.json`):

| kernel (U) | nw1 | nw2_sameSP | nw3_sameSP | nw4_sameSP | nw4_1perSP | nw16 |
|---|---|---|---|---|---|---|
| 32x32b.x1 k1 (1) | 11 / 1 | 11 / 2 | 11 / 3.6875 | 11 / 3.9375 | 11 / 1 | 11 / 3.9375 |
| 32x32b.x1 k2 (1) | 5.5 / 1 | 5.5 / 2 | 5.5 / 4.0625 | 5.5 / 4.25 | 5.5 / 1 | 5.5 / 4.0 |
| 32x32b.x2 (2) | 5.5 / 1 | 5.5 / 2 | 5.5625 / 3.5625 | 5.5 / 4.0 | 5.5 / 1 | 5.5 / 4.0 |
| 32x32b.x4 (4) | 6 / 2 | 6 / 4 | 6 / 6.25 | 8 / 8.625 | 6 / 2 | 8 / 9.0625 |
| 32x32b.x8 (8) | 7 / 4 | 8 / 7.9375 | 12 / 12.8125 | 16 / 15.875 | 7 / 4 | 16 / 16.25 |
| 32x32b.x16 (16) | 9 / 8 | 16 / 16 | 24 / 24.625 | 32 / 31.9375 | 9 / 8 | 32 / 32.4375 |
| 16x64b.x8 (16) | 9 / 8 | 16 / 16 | 24 / 24.5625 | 32 / 32.75 | 9 / 8 | 32 / 32.875 |
| 16x256b.x2 (32) | 16 / 16 | 32 / 32.0625 | 48 / 48.125 | 64 / 64.125 | 16 / 16 | 64 / 64.125 |

In bytes, a lone 16x256b.x2 warp gets 64 B/cy (1024 B / 16 cy, re-derived).

**Per-SP law** (`x_tmcp2/laws_tl.json`). U is in 32x32b-column units, k is the number of register sets (≤ 4), m the warps in the busiest SP, and L = max(11, 10 + U/2):
- LD cy/op per warp = max(L/k, U/2, m·max(1, U/2)).
- ST cy/op per warp = m·max(1, U/2).
- Retrodicted on the same cells (tolerance 5% + 0.3 cy): 178 hits, 6 misses, 8 k=8 LD cells excluded. CONFIRMED, with caveats: about half the cells duplicate others; the tolerance is 35% at 1 cy; the marginal is one difference of two medians.
- The 6 misses are small-op STs: x1 k1/k2 and x2 at nw3_sameSP (3.688 / 4.062 / 3.562 vs 3), x1 k4/k8 at nw4_1perSP (1.375 vs 1), and x4 at nw16 (9.062 vs 8).
- A small cross-SP ST interaction passes the tolerance: nw2_diffSP x1 k3/k4/k8 ST 1.125 vs 1.
- At nw=4 (m = 1) the law reduces to the §5.2 law, with L = (§5.2 L) − 8. At nw ≥ 8 it adds the small-op floor m·max(1, U/2).

**Small ops cost at least about 1 cy per LDTM/STTM per SP.**
- Four x1 LD warps in one SP (k = 3/4) run at 3.8125 / 3.9375 cy/op each.
- x1/x2 ST with 2 warps per SP runs at 2.000.
- The floor equals the SP's 1 instruction/cy issue limit (the windows hold only LDTM/STTM). Whether the TMEM pipe sets it is NOT-EVALUATED.

**Register sets** (nw1, 32x32b.x1): 11.000 / 5.500 / 3.4375 / 2.750 cy/op for k = 1/2/3/4, i.e. L/k with L = 11.
- k = 3 is exactly ceil(n/3)·11: rungs for 4/8/16/32 ops are 38/49/82/137.
- **k = 8 runs at 5.5 cy/op** (rungs 42/42/42/42/85/173). In the SASS, sets 0–3 use scoreboards SB2–SB5 and sets 4–7 all share SB0 (`x_tmcp2/dis_tl.json`, s32_x1_k8 rows 281–296). From round 2 on, the set-4..7 loads therefore form a serial chain: 4 × 11 cy per 8 ops.

**Window constants and LDTM latency** (`x_tmcp2/lat_decomp.json`, derived from `res_tl.json`, `res_tl_pad.json`, `dis_tl.json`, `dis_tlpad.json`):
- An empty window (CS2R; CS2R) costs 2 cy. A consume-only window costs 4 cy per chained IADD3 (k = 1/2/3/4/8: 4/8/12/16/32). These are static stalls.
- The scheduler puts S10 (k = 1) or S8 (k = 2 kernels) on the CS2R that opens each LD/ST window, and S2 on empty and consume windows. This is the R2UR→LDTM forwarding stall; the R2UR→LDTM distance is 13 cy in both cases. For k = 3/4/8 the stall lands before the window.
- The k = 1 control words were decoded from `x_tmcp2/cub/tc5x_tmcp2_1.cubin` (sha256-pinned); `dis_tl.json` has no s32_x1_k1 rows.
- With 16 NOPs every CS2R gets S1, and ld1 drops by exactly the stall difference.

| kernel | U | k | ld1 window (2 NOPs) | CS2R stall | consumer stalls | L (LDTM issue → dependent issue) | ld1 window (16 NOPs) | st1 − ld1 (2 NOPs) |
|---|---|---|---|---|---|---|---|---|
| 32x32b.x1 | 1 | 1 | 23 | 10 | 2 | 11 | 14 | 12 |
| 32x32b.x1 | 1 | 2 | 25 | 8 | 6 | 11 | 18 | 8 |
| 32x32b.x2 | 2 | 2 | 25 | 8 | 6 | 11 | — | 8 |
| 32x32b.x4 | 4 | 2 | 26 | 8 | 6 | 12 | — | 8 |
| 32x32b.x8 | 8 | 2 | 28 | 8 | 6 | 14 | 21 | 8 |
| 32x32b.x16 | 16 | 2 | 32 | 8 | 6 | 18 | — | 8 |
| 32x32b.x32 | 32 | 2 | 40 | 8 | 6 | 26 | 33 | 8 |
| 16x256b.x2 | 32 | 2 | 40 | 8 | 6 | 26 | 33 | 8 |

- **L = max(11, 10 + U/2), CONFIRMED** in 13/13 cells (8 unpadded, 5 padded). Unpadded k = 3 and k = 4 windows (CS2R S1) also give L = 11. The padded cells re-check the stall bookkeeping, not L itself.
- **The tc5_tm3 constant (§5.1).** Its 32x32b nw4 LD latencies 19/19/20/22/26/34/50/82 equal 8 + L(U) exactly, so its in-window static overhead is 8 cy, including its one consumer IADD3. With a 2-cy consumer that would leave about 6 cy of forwarding stall, not 8–10. tc5_tm3 has the same prologue as the k = 2 kernels here, which got S8 and would predict 21 for x1; tc5_tm3 measured 19. The split is NOT-EVALUATED because the tc5_tm3 binary was not disassembled.
- **The ST window** (STTM + FENCE.VIEW.ASYNC.T + dependent LDTM.x1 + consume) equals the LD window + 8 cy at k = 2 for every U, and + 12 at k = 1, the same "+12" tc5_tm3 measured. Splitting it into a fence release of L(U) and an 11-cy dependent load is NOT-EVALUATED. The split is not identifiable, because it assumes the dependent LDTM.x1 takes 11 cy even right after a large STTM. The padded cells miss it in 2/5: x1_k1 13 vs 11, x8 15 vs 14.

**LDTM and STTM share the SP's bandwidth, CONFIRMED** (`x_tmcp2/res_mix.json`, `raw_mix.json`). Marginals are cy/op per warp (16→32); the window is the SM window at the 32-op rung.

| kernel | config | LD warp | ST warp | window, 32 ops each (cy) |
|---|---|---|---|---|
| 32x32b.x32 | LD alone / ST alone | 16.0 | 16.0 | 533 / 544 |
| | 1 LD + 1 ST, same SP | 32.3125 | 20.0 | 1056 |
| | 1 LD + 1 ST, different SPs | 16.0 | 16.0 | 549 |
| 32x32b.x8 | LD alone / ST alone | 7.0 | 4.0 | 238 / 160 |
| | same SP | 10.5625 | 5.0 | 357 |
| | different SPs | 7.0 | 4.0 | 238 |
| 32x32b.x2 | LD alone / ST alone | 5.5 | 1.0 | 190 / 65 |
| | same SP | 6.8125 | 1.0 | 229 |
| | different SPs | 5.5 | 1.0 | 190 |

- x32 in one SP moves 32 + 32 ops in 1056 cy, about 1.94 cols/cy, close to the 2-col cap.
- One LD warp plus one ST warp in each of the 4 SPs reproduces the same-SP pair: windows 1056 (x32), 358 (x8) and 231 (x2).
- While both stream, the ST warp runs at 20 cy/op (1.6 cols/cy, measured). At x8 the ST warp also gets 1.6 cols/cy (5.0 cy/op).
- The LD warp gets about 0.4 cols/cy. This is inferred from the rung totals, assuming the 2-col cap.
- Whether the split comes from arbitration priority, or from the LD warp's k = 2 outstanding loads against freely queued STs, is NOT-EVALUATED.

**ST above 1024 B/cy: REFUTED** (§5.3).

### 5.3 Per-shape latency and throughput (v2, re-derived)

Latency at nw=4 (cy). ST latency = LD latency + 12 in 53/53 cells.

| shape | LD law | LD measured, by .xN |
|---|---|---|
| 32x32b | max(19, 18+N/2) | x1–x128: 19, 19, 20, 22, 26, 34, 50, 82 |
| 16x32bx2 half (t0_t15) | identical to 32x32b | x1–x128: 19, 19, 20, 22, 26, 34, 50, 82 |
| 16x64b | max(19, 18+N) | x1–x128: 19, 20, 22, 26, 34, 50, 82, 146 |
| 16x128b | 18+2N | x1–x64: 20, 22, 26, 34, 50, 82, 146 |
| 16x256b | 18+8N | x1–x32: 26, 34, 50, 82, 146, 274 |
| PACK | 18 + 2× the base shape's term | 32x32b x1/4/16/64: 19, 22, 34, 82<br>16x32bx2 x1/4/16: 19, 22, 34<br>16x64b x1/4/16: 20, 26, 50<br>16x128b x1/4/16: 22, 34, 82<br>16x256b x1/4/16: 34, 82, 274 |

Single-register-set LD cy/op = L − 8:
- 32x32b and 16x32bx2 x128: 74;
- 16x64b x128 and 16x128b x64: 138;
- 16x256b x32: 266.

Ceilings are TMEM-side (cells × 4 B) per SM, and are the same for LD and ST:

| shape | TMEM B/cy/SM | register-side B/cy/SM | TB/s (TMEM side, ×148 × 1.965 GHz) |
|---|---|---|---|
| 32x32b | 1024 | 1024 | 297.8 |
| 16x32bx2 half-op | 512 | 512 (`bytes_per_op` = 128N overstates it 2×; `tmem_bytes_per_op` = 64N is correct) | 148.9 |
| 16x64b, 16x128b | 512 | 512 | 148.9 |
| 16x256b | 256 | 256 | 74.4 |
| 32x32b PACK/EXPAND | 1024 | 512 | 297.8 |
| 16x* PACK/EXPAND | same as the unpacked shape | ½ of the unpacked shape | 148.9 (16x64b/16x128b/16x32bx2), 74.4 (16x256b) |

Register-side rate per warp at the nw=4 plateau (bytes_per_op / cy/op, re-derived on v2):
- 32x32b: 256 B/cy.
- 128 B/cy: 16x64b, 16x128b and 32x32b PACK. The 16x32bx2 half-op is also 128 B/cy real; the file prints 256.
- 16x256b: 64 B/cy.
- 16x* PACK: 64 B/cy for 16x64b and 16x128b PACK, 32 B/cy for 16x256b PACK; 16x32bx2.PACK prints 128 and is really 64.
- Single-register-set cells: 221.4 / 118.7 / 61.6 B/cy.
- The 32x32b, 16x64b, 16x128b, 16x256b and 32x32b PACK values match `wf/ana_tmem_verified.md` (v1).

First .xN reaching ≥97% of the TMEM ceiling (re-derived on v2). PACK was run only at .x1/.x4/.x16 (plus .x64 for 32x32b).

| shape | LD nw4 | LD nw8 | LD nw16 | ST nw4 | ST nw8 | ST nw16 |
|---|---|---|---|---|---|---|
| 32x32b, 16x32bx2 half | x32 | x8 | x4 | x2 | x2 | x2 |
| 16x64b | x16 | x4 | x2 | x1 | x1 | x1 |
| 16x128b | x8 | x2 | x1 | x1 | x1 | x4 |
| 16x256b | x2 | x1 | x1 | x1 | x1 | x1 |
| PACK 32x32b, 16x32bx2 | x16 | x4 | x4 | x1 | x1 | x1 |
| PACK 16x64b | x16 | x4 | x4 | x1 | x1 | x4 |
| PACK 16x128b | x4 | x1 | x1 | x1 | x1 | x4 |
| PACK 16x256b | x1 | x1 | x1 | x1 | x1 | x1 |

Comparison with the v1 table in `wf/ana_tmem_verified.md`:
- The v1 table has only the ST nw=4 column, and only 32x32b PACK.
- Where the two overlap they agree, except where v2 added x1 cells:
  - 16x64b ST nw4 is x1 (v1: x2, because x1 faulted);
  - PACK ST nw4 is x1 (v1: x4, because PACK x1 faulted).

The README sentence "1024 B/cy/SM from x8 with ≥8 warps or x32 with 4 warps" holds for 32x32b LD at nw = 4 and 8; nw=16 reaches it from x4. ST saturates from x2 at any nw.

**Above-ceiling cells (TMEM-side, re-derived).** The 2-point slope assumes every warp's window overlaps. v2 has these above-ceiling cells:
- ST nw8 32x32b x2 and PACK x1: 1365.3 (+33.3%); ST nw8 32x32b x4: 1092.3.
- ST nw8 16x64b x1, 16x32bx2 x2 and 16x32bx2.PACK x1: 682.7 (+33.3% of 512).
- 546.1 (+6.7%) in several 16x* nw8/nw16 ST cells:
  - nw8: 16x64b x2, 16x128b x1, 16x32bx2 x4, 16x64b.PACK x1;
  - nw16: 16x128b x4, 16x64b.PACK x4.
- 16x128b.PACK x4 nw16 ST: 529.6 (+3.4%).
- 16x256b nw16 ST: x1 275.4 (+7.6%), x2 263.2 (+2.8%).
- ≤ +0.8%:
  - 16x64b x8 nw16: LD 514.0, ST 516.0;
  - 16x128b nw16 ST: x8 514.0, x16 512.5.

**[round 3] These are artifacts of the 2-rung slope, CONFIRMED; "ST above 1024 B/cy" is REFUTED** (`x_tmcp2/res_tl.json`, `x_tmcp2/laws_tl.json`):
- 32x32b.x2 at nw8, SM-window rungs for 1/2/4/8/16/32 ops: 40/42/44/51/67/99 cy. The 16→32 marginal is 2.000 cy/op = 1024 B/cy.
- On the same data, the (4, 8) per-warp slope gives 1.375 cy/op (1489 B/cy), and even the (4, 8) window slope gives 1.75 cy/op (about 1170 B/cy).
- Cause: the first STTMs of a burst are absorbed. The window marginal per op over successive rungs is 2, 1, 1.75, 2, 2 cy, so the curve is convex: 2 → 4 ops costs +2 cy, and 4 → 8 ops costs +7 (window) / +5.5 (per warp).
- tc5_tm3 shows the same artifact: 32x32b x2 nw8 st4/st8 = 36.5/42.5 → 1.5 cy/op → 1365 B/cy (`wf/gpu3_tmcp2_reviewed.md`).
- Cells re-measured with the window marginal (TMEM B/cy/SM, re-derived from `x_tmcp2/res_tl.json`):
  - 32x32b ST nw8: x2 1024.0 (2.000 cy/op), x4 1024.0 (4.000).
  - 16x64b x8 nw16: LD 512.0, ST 498.4 (32.000 / 32.875 cy/op).
  - 16x256b x2 nw16: LD 256.0, ST 255.5 (64.000 / 64.125).
  - 32x32b x32 nw16 ST: 8.12 cols/cy (63.06 cy/op), 7.97 on the least-squares fit, within +1.5% of 1024 B/cy.
- Not re-measured: the 16x64b x1/x2, 16x128b, 16x32bx2 and PACK cells listed above. They are NOT-EVALUATED individually, because round 3 timed no 16x128b, 16dp32bit or PACK form.

### 5.4 PACK16BIT / EXPAND16BIT

- **32x32b.xN.PACK equals 16x64b.xN.**
  - v1 shows this in 8/8 pairs (`wf/ana_tmem_verified.md`).
  - In v2 it holds in 10/11 pairs. The exception is x16 nw16, where st4/st8 differ by 1–2 cy (re-derived).
- **At nw=4 it is law-equal to 32x32b.x(2N).** At x64 the slope is 64 vs 74, a register-set effect.
- **A packed op costs the TMEM time of 2× the columns.** The TMEM-side rate is unchanged and the register-side rate halves.
- **Lowering.** PTX `32x32b.x2.pack::16b {%0,%1}` (`donors/donor1.cu:74`) becomes `LDTM.x2.PACK16BIT R4, tmem[UR14+0x30]`, i.e. N registers ↔ 2N columns.
- **Values, CONFIRMED [round 3]** (`x_tmcp2/res_sv_val.json`, `x_tmcp2/chk_sv_val.json`; LD and ST, 0 mismatches, 0 unexpected writes; §5.6a):
  - `.PACK16BIT`: the register holds lo16(column 2c) | lo16(column 2c+1) << 16. The high halves are dropped.
  - `.EXPAND16BIT`: register bits [0:16) go to column 2c and [16:32) to column 2c+1, each zero-extended.
  - Checked on 32x32b x1/x2, 16x64b, 16x128b, 16x256b, t0_t15 and t16_t31 (x1 PACK each).
  - The fill has distinct lo16 and hi16 halves, so truncation is distinguished from taking the high half or saturating.
  - The PACK timings above come from tc5_tm3, which has no value gate.

### 5.5 16x32bx2 lowering

Evidence: `x_main/NOTES.md`, `x_main/ld16x32.cu`, `x_main/ld16.sass.txt`, `wf/ana_enc-tm_verified.md`.

- **CONFIRMED: one PTX op becomes two SASS ops.** PTX `tcgen05.ld/st.16x32bx2.xN [t], imm` becomes `LDTM.16dp32bit_t0_t15.xN Rd, tmem[UR]` plus `LDTM.16dp32bit_t16_t31.xN Rd, tmem[UR+imm]`, with the same register base.
  - The PTX immHalfSplitoff becomes the TMEM-address immediate: 7 → +0x7, 16 → +0x10, and for st 5 → +0x5 (`x_main/ld16.sass.txt` rows 6–14).
  - The donors agree: rows 134/135 and 144/145 of `donors/donor1.cubin`.
  - t0_t15 and t16_t31 are shape-enum values 4 and 5, differing in bit 81.
- **CONFIRMED [round 3]: the split is by thread** (`x_tmcp2/res_sv_val.json`; x1, x2 and PACK, LD and ST, 4 warps, 0 mismatches; §5.6a):
  - `_t0_t15` moves threads 0–15 ↔ lanes 0–15 of the warp's quadrant (lane j). Threads 16–31 are untouched.
  - `_t16_t31` at the same address moves threads 16–31 ↔ the same lanes 0–15 (lane j−16). Threads 0–15 are untouched.
  - So the second half of a PTX 16x32bx2 differs from the first only by the column immediate, not by lane.
- **What the harness times.** `gen/gen_tm.py` emits t0_t15 only, so its "16x32bx2" rows time one half-op, with U = N.
- **Half-op vs 32x32b.**
  - A half-op is bit-identical to 32x32b.xN in 21/22 v1 pairs (`wf/ana_tmem_verified.md`) and 20/22 v2 pairs (re-derived; nw16 st8 ±1).
  - It does this while moving half the bytes, so its ceiling is 512 B/cy/SM.
- **NOT-EVALUATED: the full PTX op cost.** It is inferred to be 2 half-ops (U = 2N). `_t16_t31` now executes with the value map above, but no round-3 ladder timed any 16dp32bit form: `x_tmcp2/t2_tl.cu` times only 32x32b, 16x64b.x8 and 16x256b.x2.

### 5.6 TMEM errors, alignment, prior records

- **OUT_OF_RESOURCES cause (inferred).** The cells use R32 up to about R159 across two register sets, and 512 threads × 160 registers > 65,536. The cubin register count was not stored.
- **Old MISALIGNED (716) cells were a harness bug.** The affected cells were 32x32b.x1.PACK and 16x64b.x1, at nw 4/8/16. The pre-fix generator placed the second op at column = register count, which put a 2-column op at an odd column:
  - `gen/tm_b.cu:47` `LDTM.16dp64bit R33, tmem[UV0+0x1]`;
  - `gen/tm_a.cu:1467` `LDTM.PACK16BIT R33, tmem[UV0+0x1]`.
- **Offsets that did run:** 16x128b.x1 at column offset 2 and 16x256b.x1 at offset 4.
- **Column rule [round 3]** (`x_tmcp2/res_sv_align.json`, `res_sv_align2.json`, `chk_sv_align.json`, `chk_sv_align2.json`; build tc5x_tmcp2_2; LD and ST alike).
  - The suspected rule "a 2-column op must start at an even column" is REFUTED as worded: 32x32b.x2 (2 columns) runs at columns 1 and 3 with exact values.
  - The rule depends on the form, and is CONFIRMED as follows:

| form | odd column (1, 3) | even column | evidence |
|---|---|---|---|
| 32x32b .x1/.x2; 16dp32bit_t0_t15 / _t16_t31 .x1 | runs, values at the exact offset | runs (2/4/8) | `res_sv_align.json` |
| 16x64b, 16x128b, 16x256b .x1; 32x32b.x1.PACK/EXPAND | 716 | runs (2/4/8) | same; 16 of 80 offset cells trap |
| 32x32b.x2.PACK, t0_t15.PACK, t16_t31.PACK | 716 (column 1) | 32x32b.x2.PACK runs at 2 | `res_sv_align2.json` |
| 16x64b/16x128b .x2, 16x256b.x2, 16x256b.PACK | not tried | 16x64b/16x128b .x2 and 16x256b.PACK run at 2; 16x256b.x2 at 2 and 4 | same |

  - 16x128b and 16x256b run at column 2 with exact values, so they need only even alignment, not 4- or 8-column alignment.
  - 32x32b.x2 at column 510 (the last two columns) runs. LD values were checked; the ST target lies outside the dumped columns 0–127 and was not value-checked.
  - The unique-per-cell fill rules out silent rounding to an aligned column.
- **Lane offsets [round 3]** (relative to the warp's quadrant; `x_tmcp2/res_sv_align.json`, `res_sv_align2.json`):
  - 32x32b: +1 and +16 → 716.
  - The 16-lane forms (t0_t15, t16_t31, 16x64b, 16x128b, 16x256b) accept +16, which selects lanes 16–31 of the quadrant (0 mismatches).
  - +8 → 716. This was tested on 16x64b and 16x128b only.
  - +32 and +64 are ignored. This was tested on 32x32b and 16x64b.
- **Fixed in v2:** all 6 cells run. At nw=4 both shapes give LD 19, ST 31, and 5.5 / 1.0 cy/op, matching the U=2 law.
- **Never decoded or run:** 16dp128bit.x128, 16dp256bit.x64 and 16dp256bit.x128 (they need 256 / 256 / 512 registers).
- **Executed in round 3** (binary edits of a 32x32b.x1 LDTM/STTM at column 16, re-disassembled in `x_tmcp2/t2edit_report.json`; results `x_tmcp2/res_sv_edit.json`, `chk_sv_edit.json`; LD and ST):

| edit | result |
|---|---|
| shape enum 6 / 7 (`.INVALID6` / `.INVALID7`; only bit 87, and 81, changed) | 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION) |
| all-ones in the nvdisasm-ignored fields [24:32), 86, [88:91), [92:105), LD [64:72), ST Rd [16:24) | ignored: the unedited value map, 0 mismatches. One pattern per field, 32x32b.x1 template only |
| immediate +1 / −1 | column 17 / 15 |
| immediate +0x100 | column 272 for LD; the ST target lies outside the dump |
| immediate lane ±1 | 716 |
| immediate lane ±32, 0x80000000 | ignored: data stays in the warp's own quadrant, and a rotation would have been detected |

  - So the TMEM-address immediate is added to the UR address with 32-bit wraparound. `_t16_t31` is covered in §5.5 and §5.6a.
- **Prior records:**
  - wiki103's "~53 B/cy/warp" was a B300 figure and is flagged UNRELIABLE in `prior/digest.md`. It is REFUTED for B200 only: the 32x32b plateau here is 256 B/cy/warp.
  - E0549's STTM figures (879.68 / 919.80 / 944.66 B/cy at x8/x16/x32 with 4 warps, 8 IMAD.MOV per STTM) are below the 1024 measured here (`wf/ana_tmem_verified.md`).
  - [round 3] E0390's B200 single-warp x8 figures (ld 1.75 / st 4.9 cy per 1-KB op). A lone warp runs 32x32b.x8 at LD 7.0 cy/op (k = 2, = L/k) and ST 4.0. One warp cannot exceed 256 B/cy (x32 nw1: 16.000 cy/op, LD and ST), i.e. 4.0 cy per x8 op. So ld 1.75 (about 585 B/cy) is REFUTED, and st is 4.0, not 4.9 (`x_tmcp2/res_tl.json`).
- **B300 sample** (`wf/gpu_b300_reviewed.md`):
  - The same-day TMEM 32x32b x1/x32 cells at 4/8/16 warps (x32 LD latency 34, 1024 B/cy/SM) reproduce 19/24.
  - All 5 misses are 16-warp cells, each ≤2 cy, from one run each.

### 5.6a LDTM/STTM register ↔ TMEM value maps (round 3, CONFIRMED)

Evidence: `x_tmcp2/res_sv_val.json` and `x_tmcp2/chk_sv_val.json` (build tc5x_tmcp2_2, `x_tmcp2/t2_sv.cu`; 1 CTA, 4 warps, warp w at lane base 32w).
- 19 variants, each loaded and stored, make 38 cells: 0 mismatches and 0 unexpected writes in every cell.
- The variants: 32x32b x1/x2/x1.PACK/x2.PACK; 16x64b, 16x128b and 16x256b x1/x2/x1.PACK; t0_t15 and t16_t31 x1/x2/x1.PACK.
- The TMEM fill is unique per (lane, column) and the ST data unique per (thread, register). LD cells leave TMEM unchanged.
- Lanes are relative to the warp's quadrant; j is the thread's lane in the warp.

| shape | register r of thread j → (lane, column) |
|---|---|
| 32x32b | (j, r) |
| 16x64b | write j = 16h + 4q + 2b + a; then (8a + 4h + q, 2r + b) |
| 16x128b | write r = 2p + s; then (j/4 + 8s, 4p + j%4) |
| 16x256b | write r = 4p + 2s + e; then (j/4 + 8s, 8p + 2(j%4) + e) |
| 16dp32bit_t0_t15 | threads 0–15: (j, r); threads 16–31 untouched |
| 16dp32bit_t16_t31 (same address) | threads 16–31: (j − 16, r); threads 0–15 untouched |

- 16x256b.x1 writes exactly 4 registers (R64–R67; R68–R71 keep the sentinel); .x2 writes 8.
- PACK16BIT / EXPAND16BIT: §5.4.
- Maps at .x4 and wider are NOT-EVALUATED: only x1/x2 were run.

### 5.7 UTCCP (smem → TMEM): rates and latency

Evidence:
- `gen/res_cp.json` and `gen/raw_cp.json`: 148 CTAs, a ladder of 8/16/32/64 copies, two LBO/SBO settings; per-SM placement not recorded. Every slope re-derives exactly from raw, with resid 0 (`wf/ana_revalidate_verified.md` §3 and §5).
- `x_utccp/res_cp_t2.json`: 12 legal geometries.
- `x_utccp/res_dec2.json` and `x_utccp/res_mi1.json`.
- [round 3] `x_tmcp2/res_cpl.json`, `res_cp2.json`, `res_cpi.json` (build tc5x_tmcp2_3, `x_tmcp2/c2.cu`).

The slopes include one loop branch per 8 copies.

| PTX shape | SASS suffix (enum v, bits {88,84,83}) | cy/copy | single t0→done | issue icpt | rung_done 8/16/32/64 (cy) | src B/copy | TMEM B/copy | src B/cy | TMEM B/cy |
|---|---|---|---|---|---|---|---|---|---|
| .128x256b | (none) v0 | 64 | 112 | −339 | 560/1072/2096/4144 | 4096 | 4096 | 64 | 64 |
| .128x128b | .128dp128bit v3 | 32 | 77 | −147 | 304/560/1072/2096 | 2048 | 2048 | 64 | 64 |
| .64x128b.warpx2::02_13 / ::01_23 | .2x64dp128bit_lw02_lw13 v4 / _lw01_lw23 v5 | 16 | 77 | −51 | 176/304/560/1072 (02_13) | 1024 | 2048 | 64 | 128 |
| .32x128b.warpx4 | .4x32dp128bit v6 | 8 | 77 | −3 | 108/172/300/556 | 512 | 2048 | 64 | 256 |
| .4x256b | .4dp256bit v2 | 6.625 | 77 | +1 | 100/153/259/471 | 128 | 128 | 19.3 | 19.3 |
| .128x256b.b8x16.b4x16_p64 / .b6x16_p32 | .U4x16P64 / .U6x16P32 (bits {81,80} = 1/2) | 64 | 112 | — | — | — | 4096 | — | — |

Encoding notes:
- v1 and v7 (INVALID1/7) and decompression value 3 (INVALID3) were never executed.
- `.2CTA` is bit 85.
- Bit-level layout is in `wf/ana_enc-cp-bar_verified.md`.

Rate and latency facts:
- **Intercepts.** The completion intercept is 48 cy (47 for 4x256b, 44 for 32x128b_x4). Per-CTA min = max over 148 CTAs.
- **Issue is back-pressured.** The issue slope equals the done slope in 16/16 cells.
- **The engine moves 64 B/cy of source for every shape except 4x256b,** so the replicating shapes get their replication for free.
- **4x256b** runs at 53 cy per 8-copy loop iteration.
  - [round 3] The 53 cy is the loop, CONFIRMED (`x_tmcp2/res_cpl.json`; 148 CTAs, min = max, resid 0).
  - With U = 8 / 16 / 32 copies per iteration it runs at 6.625 / 5.3125 / 4.65625 cy/copy. That is exactly 4 + 21/U (iteration times 53 / 85 / 149 = 4U + 21).
  - rung_done: 100/153/259/471 (U = 8), 132/217/387/727 (16), 196/345/643/1239 (32).
  - The ladder is issue-bound at every U: issue slope = done slope, and done − issue = 46 cy at every rung.
  - So 4.000 cy is the loop-free single-warp issue interval of UTCCP.4x256b. That is an upper bound on the copy unit's time per copy, i.e. at least 32 source B/cy (128 B / 4.000, re-derived).
  - The copy unit's own 4x256b rate is NOT-EVALUATED. It needs more than one issuing warp, or an issue path faster than 4 cy/copy.
  - 32x128b_x4 (8.000) and 128x128b (32.000) do not change at U = 8/16/32: they are back-pressured, and 128x128b issue runs about 195 cy ahead of done.
  - The gate checks only that the changed-cell count equals the footprint (32 / 512 / 512); values were not compared with the smem image.
- **Single-copy split.**
  - Issue (t0 → issued, including about 28 cy of loop) is 31 cy for every shape.
  - Done − issue is 81 cy for 128x256b and 46 for the others.
  - 46 cy equals the commit→observe floor (§5.12), so only 128x256b shows a latency of its own, about +35 cy [inference].
  - Small-shape own latency is unresolved. The PTX LDTM poll in `x_utccp/res_poll1.json` has only about 51-cy resolution.
- **Rate is flat vs geometry, CONFIRMED.**
  - All 12 legal geometries give bit-identical rates (`x_utccp/res_cp_t2.json`).
  - Covered: LBO/SBO (128,256), (2048,128), odd, same-bank, aliasing (0,0), and 128/64/32B swizzle.
  - Contention with other smem traffic is NOT-EVALUATED.
- **Decompression adds nothing.**
  - 128x256b_u4 runs at 64.000 (`x_utccp/res_cp_t2.json`).
  - 128x256b_u6 runs at 64 (`gen/res_cp.json`).
  - u4/u6 on the other 5 shapes equal the plain rates (`x_utccp/res_dec2.json`).
- **The copy engine is per SM.** Multi-issuer rates from plain-PTX builds, slope over 16/32/64 copies per warp (cy/copy/SM, re-read from `x_utccp/res_mi1.json`):

| shape | 1 warp | 2 warps | 4 warps |
|---|---|---|---|
| 128x256b | 63.99 | 63.90 | 64.01 |
| 128x128b | 49.60 | 32.06 | 32.01 |
| 32x128b_x4 | 49.58 | 24.85 | 12.39 |
| 4x256b | 49.67 | 24.85 | 12.41 |

  - A PTX issuer floor of about 49.6 cy per `tcgen05.cp` per warp comes from ptxas' ELECT/PLOP3/BRA wrapper (`x_utccp/dis_mi.json`). A single PTX issuer cannot reach the hardware rate of any shape smaller than 128x256b.
  - 32x128b_x4 and 4x256b scale as ≈49.6/n_warps up to 4 warps (re-derived), so 4 PTX issuers still do not reach their inline-SASS rates of 8 / 6.625.
- **UTCCP.T.S.2CTA [round 3], CONFIRMED** (`x_tmcp2/res_cp2.json`, `raw_cp2.json`; cluster of 2, cta_group::2 alloc, 8 clusters, ladders from rank 0):
  - Each CTA's TMEM receives the full shape footprint from its own shared memory, at the same TMEM address and smem offset. A per-rank source tag shows this: the ranks differ only in bit 27, at identical cells.
  - Issuing from rank 1 behaves the same as issuing from rank 0.

| shape | 2CTA cy/copy | 1-CTA cy/copy | 2CTA rung_done 8/16/32/64 | 2CTA rung_issue 8/16/32/64 | 2CTA single, t0 → issuer's barrier | 1-CTA single |
|---|---|---|---|---|---|---|
| 128x256b | 64 | 64 | 589/1101/2125/4173 | 54/105/723/2771 | 141 | 112 |
| 128x128b | 32 | 32 | 333/589/1101/2125 | 54/105/403/1427 | 109 | 77 |
| 32x128b_x4 | 8 | 8 | 141/205/333/589 | 54/105/207/419 | 97 | 77 |
| 4x256b | 6.375 | 6.625 | 120/171/273/477 | 54/105/207/411 | 100 | 77 |

  - For the first three shapes each SM still moves 64 source B/cy, and the pair moves 128 B/cy.
  - 4x256b is loop/issue-bound in both builds (different loop bodies), at about 20 B/cy per SM.
  - Single-copy completion is timed on the issuer's own barrier, with min = max over 8 clusters. The peer CTA's completion time is NOT-EVALUATED.
  - The comparison with the 1-CTA column also mixes a different commit path (UTCBAR.2CTA.MULTICAST here).
- **TMEM immediate on UTCCP [round 3]** (`x_tmcp2/res_cpi.json`, `raw_cpi.json`, re-disassembly in `x_tmcp2/c2edit_cpi.json`; 128x128b at base column 8):
  - +4 lands at columns 12–15, and −4 at columns 4–7.
  - Lane +1 → 716.
  - Lane ±32, +64 and 0x80000000 are ignored, with values bit-identical to imm 0.
- **B300 same-day:** 128x256b (64 cy, single 112) and 128x128b (32 / 77) reproduce 12/12 cells, with all 15 stored fields identical (`wf/gpu_b300_reviewed.md`).

### 5.8 UTCCP smem → TMEM layout law (CONFIRMED)

Evidence:
- `gen/raw_cp.json` CTA-0 dump: 32768/32768 cells for 12 non-decompressed rows, with cells outside the footprint keeping the sentinel.
- `x_utccp/res_cp1b.json`, `res_baseoff.json`, `res_cp1c.json`, `res_lane.json`, `res_cp2.json`: 6 shapes × 13 geometries, 0 mismatches, 0 extra writes in TMEM cols 0–255.

**Source byte address, no swizzle:** `start + (r%8)·16 + (r//8)·SBO + j·LBO + 4w`, for source row r, 16-B chunk j (j = 1 only for 256-bit shapes) and word w. It lands in TMEM column col0 + 4j + w.
- Holds for (LBO, SBO) = (128,256), (2048,128), (272,528)@+16, (0,0), (16,16) and (128,0).
- LBO/SBO = 0 aliases rows legally.

**Swizzle 128B/64B/32B** (layout 2/4/6, T = 128/64/32, m = 7/3/1): `a = start + (r%8)·T + (r//8)·SBO + 4c`, then physical = `a XOR ((((a>>7) − base_offset) & m) << 4)`.
- The "minus" base_offset form fits all 36 swizzled cells and all 10 cp1c rows (base_offset 1/3/7).
- "Plus" and "none" fail every base_offset=2 cp1b cell (6) and the SW128/SW64 cp1c rows with base_offset 1/3/7.
- At base_offset 0 the three forms coincide. For SW32 with base_offset 1, minus and plus cannot be told apart.
- LBO is ignored by 256-bit shapes under SW128. Under SW64/SW32 this was not testable.

**Layout 1** (SWIZZLE_128B_BASE32B) traps 715 on all shapes.

| shape | TMEM lanes written by source row r | cols |
|---|---|---|
| 128x256b | r | 8 |
| 128x128b | r | 4 |
| 4x256b | 32r + (taddr.lane % 32) | 8 |
| 64x128b 02_13 | r and r+64 (rows 0–31 → warps 0, 2; rows 32–63 → warps 1, 3) | 4 |
| 64x128b 01_23 | r<32: r, r+32; r≥32: r+32, r+64 | 4 |
| 32x128b.warpx4 | r, r+32, r+64, r+96 | 4 |

**taddr rules and traps** (`x_utccp/res_lane.json`, `res_cp2.json`, `x_utccp/FINDINGS.md` trap table):
- **Column must be a multiple of 4.**
  - Columns 1 and 2 trap 716 on all 6 shapes.
  - Column 3 traps 716 (tested on 128x256b only).
  - Columns 4, 8 and 12 run and shift the map.
- **Lane must be a multiple of 32.**
  - Otherwise it traps 716 on 128x256b, 128x128b, 64x128b_01_23 and 32x128b_x4.
  - 4x256b instead uses lane%32.
  - Lane bits 32/64/96 are ignored (not tested on 64x128b_01_23).
- **Footprint past column 511 traps 700.**
  - Two cells, both with a full 512-column allocation.
  - Whether a smaller allocation traps at its own boundary is NOT-EVALUATED.
- **Source past the CTA's 96 KiB smem** gave 700 [attribution inferred from a multi-config item].

### 5.9 Decompression value map (CONFIRMED)

Evidence, 0 mismatches:
- `x_utccp/res_cp1.json` items 6–15 (40 cells), `res_dec2.json` (80 cells), `res_cp2.json` items 0–11, `res_ord7.json`.
- `gen/raw_cp.json` (1024/1024 cells, both LBO/SBO).

| form | TMEM byte e (0..15) of each 16-B chunk | bits in the byte | ignored | all-ones source gives |
|---|---|---|---|---|
| U4x16P64 | nibble e of the low 8 bytes (LSB first) | [2:6) | bytes 8–15 | 0x3C |
| U6x16P32 | 6-bit field e of the low 12 bytes | [0:6) | bytes 12–15 | 0x3F |

- Data 0 with padding 0xFF gives all-zero output.
- The footprint is the plain shape's footprint on all 6 shapes.
- **MMA consumption** (`x_utccp/res_ord7.json`):
  - UTCQMMA TS kind::f8f6f4 against a 32×32 identity B reads the bytes as e2m1/e2m3.
  - D equals the decoded codes, with 0/4096 mismatches × 4 cells × 2 reps.
  - The −0 code reads back as +0.0.
- **K order:** the u6 cell shows TMEM byte e = K element e over the whole 32-element row. The u4 cell (codes mod 16) only shows the order within each 16-element half.

### 5.10 UTCSHIFT.DOWN

Evidence: `x_utccp/res_sh1.json`, `res_sh2.json`, `res_shord1.json`, `res_ord4.json`; [round 3] `x_tmcp2/res_sh.json`, `res_sh2c.json`.

Encoding (`wf/ana_enc-cp-bar_verified.md`): opcode 0x1e6, bit 80 = .DOWN (0 prints `.???0`), bit 85 = .2CTA, and the signed imm32 is split across [40:64) and [72:80).

- **Build.** inline_sass refuses UTCSHIFT (REFUSED_BIND), so the shift was made by binary-patching placeholders (`x_utccp/shpatch.py`). A compiled-PTX control gives the same semantics.
- **Semantics, CONFIRMED** (independent model, 0 mismatches):
  - Lane l takes the value of lane l+1 within each 32-lane quadrant.
  - Lanes 31/63/95/127 keep their value, and nothing crosses an SP.
  - After 127 shifts every lane holds its quadrant's lane 31.
  - 8 columns starting at taddr.col move. Columns 12 and 500 are accepted.
  - Lane bits 32/64/96 are ignored.
  - Traps: column 1 or 2, or lane 1 or 16 → 716; column 508 → 700.
- **Timing.** Every shift in the ladder targets the same 8 columns, so this is a dependent chain on 148 SMs:

| shifts | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| done (cy) | 152 | 248 | 440 | 824 |
| issued (cy) | 45 | 141 | 333 | 717 |

  - 12.000 cy/shift, icpt 56, resid 0 (re-read from `x_utccp/res_sh1.json`).
  - The issue slope is also 12, so an issue limit cannot be separated from back-pressure. The same loop shape issues 4x256b copies at 6.625 cy, which makes back-pressure from the shift unit plausible.
    - [round 3] UTCSHIFT.2CTA issues at 6.375 cy/shift through 32 shifts while completing at 12 (below), which further supports back-pressure [inference: different kernel].
  - A single shift: issue 31 cy, done 77 (done − issue = 46).
  - **Independent targets [round 3]** (`x_tmcp2/res_sh.json`, `raw_sh.json`, binary patch checked in `x_tmcp2/c2edit_sh.json`; 148 CTAs):
    - T = 1/2/4/8 distinct 8-column targets give identical rungs 152/248/440/824 (issue 45/141/333/717), i.e. 12.000 cy/shift. T = 1 reproduces the `x_utccp` rungs exactly.
    - 0 mismatches against the per-target model, and each T fails the other T's models, so the gate discriminates.
    - CONFIRMED: the 12 cy is not a per-target data dependency. Whether it is a pipe interval or a unit-wide serialization of all shifts is NOT-EVALUATED.
- **UTCSHIFT.2CTA.DOWN [round 3], CONFIRMED** (`x_tmcp2/res_sh2c.json`, `raw_sh2c.json`; build tc5x_tmcp2_6, binary patch checked in `x_tmcp2/c2edit_sh2c.json`; cluster of 2, 8 clusters):
  - It shifts both CTAs' TMEM, each on its own data, with the 1-CTA semantics: lane l ← l+1 within each quadrant, lanes 31/63/95/127 keep their value, 8 columns move.
  - 0 mismatches from either issuing rank. The gate can fail: 992 cells differ from the unshifted fill, 4096 from a peer-data model and 960 from a 2-shift model.
  - The dependent chain runs at 12.000 cy/shift (done 181/277/469/853, resid 0).
  - A single shift takes 97 cy, from t0 to the issuer's barrier (min = max over 8 clusters). The peer's completion time is NOT-EVALUATED.
  - Issue rungs 54/105/207/483: issue is unthrottled through 32 shifts (6.375 cy/shift) and throttled only by 64. 1-CTA issue already follows 12 cy/shift from the 8-shift rung on (45/141/333/717).

### 5.11 Ordering hazards: UTCCP / UTCSHIFT ↔ MMA

These results are for hand-scheduled back-to-back SASS (S1 stalls, no scoreboard waits), from `wf/gpu_utccp_reviewed.md` Q3 and Q5. The first (cold-icache) rep of ord8/ord11 issued later and is excluded.

| producer → consumer | ordered? | evidence |
|---|---|---|
| UTCCP → MMA operand (TS-A of UTCHMMA/UTCQMMA/UTCIMMA; SFA of block-scaled UTCQMMA), including behind 4–8 queued copies | **yes**, 45/45. The MMA waits: hts 128x256b N=8 done at 149 cy when the copy feeds A vs 112 when it feeds D; 341 with 4 queued copies | `x_utccp/res_ord1_cls.json`, `sum_ord2.txt`, `sum_ord3.txt` |
| UTCCP → accumulator D of a **TS-form** MMA (UTCHMMA, UTCQMMA f8f6f4, UTCIMMA s8; M=128 and M=64) | **no.** A deterministic lane-ordered race in 32/36 cells; e.g. hts 128x256b N=8: lanes 0–7 ok, 8–23 stale D, 24–127 lose the MMA result. Fails 15/18 ord2, 5/6 ord3, 9/9 ord5, 3/3 ord6 | `sum_ord2.txt`, `sum_ord3.txt`, `res_ord5.json`, `res_ord6.json` |
| same, with FENCE.VIEW.ASYNC.T in between | no | same |
| same, with commit + mbarrier wait in between | yes, all forms and N | same |
| UTCCP → **SS-form** MMA D (UTCHMMA SS M128/64; UTCQMMA SS block-scaled) | yes in every cell, even behind 4 queued 128x256b copies (hss DQ N=8: 357 vs 165 cy). Mechanism NOT-EVALUATED | `sum_ord3.txt` |
| MMA → UTCCP onto the same D (WAW) | **no** for short MMAs (hts/hss/qts/its N=8, q N=16). On a coarse grid (128x256b and 32x128b_x4) the copy must trail an N=8 MMA by 12–19 cy (TS) or 36–49 cy (SS); longer N was ordered | `res_ord11.json` |
| shift(A)→MMA, MMA→shift(A), shift(D)→MMA, cp→shift, shift→cp | yes (128/128 lanes) | `res_ord4.json` |
| MMA → shift(D) | **no** at N=8: all lanes end with the unshifted MMA result. At N=64, cols 2, 3, 6, 7 hold the shifted *old* D, so the MMA write is lost. Ordered at N=256 | `res_ord4.json` |
| shift pairs in compiled PTX (ptxas ~50-cy ELECT spacing plus scoreboard waits) | all ordered | `res_shord1.json` |

**Copy write order** [inference from the race, supported by the LDTM poll within warp 1; `x_utccp/res_ord8.json`, `res_poll1.json`]:
- The copy writes rows in ascending order.
  - For 128x256b at N=8, at MMA issue times t = 8 … 56 cy the rows seen are 2t − 8.
  - At N=256, cols 4–7 lag by 8 rows.
- 128x128b advances about 3–4 rows/cy.
- Race-free thresholds lie in (56,72], (32,40], (16,24] and (8,16] cy for 128x256b / 128x128b / 64x128b / 32x128b_x4. The fit gives about 68 cy for 128x256b.

**Not covered:**
- Whether this contradicts PTX's "implicitly pipelined" cp→mma pair is NOT-EVALUATED. The PTX text was not re-read, and compiled-PTX cp→mma(D) was not run.
- The D race on UTCOMMA, .WS, block-scaled TS and 2CTA is NOT-EVALUATED.

**No hang:** a commit after copies only, or after shifts only, completes.

### 5.12 Commit (UTCBAR) semantics and costs

**Commit rule, corrected.** The old "a UTCBAR with nothing outstanding is deduplicated and the wait hangs" is **REFUTED**. Every UTCBAR arrives once.
- Why the old runs misled:
  - They passed parity 1 (bit 0). SYNCS.PHASECHK reads parity from bit 31, so the second wait tested the wrong phase.
  - Superseded runs: `gen/cbt_result.json`, `gen/cbt_result_4_0_5_6_7_8_9_10_11.json`, `gen/cbt_result_12_13_14_15.json`.
- The rerun with parity 0x80000000 is `gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json` (re-derived).
- Conditions: `gen/cbt.cu`, grid = 1 CTA, warp 0, one run per mode, count-1 mbarriers, bf16 SS M128 N64 MMA (idesc 0x08100490).
- Notation: times are in cy from t0. CB = `UTCBAR [bar], URZ`; W0/W1 = wait on parity 0/1.

| mode | sequence | t1 | t2 |
|---|---|---|---|
| 0 | CB, W0 (fresh kernel) | 57 | — |
| 1 | MMA, CB, W0 · CB, W1 | 139 | 185 |
| 2 | MMA, CB, CB, W0, W1 | hang (2.0 s) | |
| 3 | STTM, CB, W0 | 60 | — |
| 4 | MMA, CB, W0 | 139 | — |
| 5 | MMA, CB, W0 · MMA, CB, W1 | 139 | 265 |
| 6 | CB, W0 · CB, W1 | 49 | 95 |
| 7 | MMA, CB, W0 · STTM, CB, W1 | 139 | 186 |
| 8 | MMA, CB(bar), W · CB(bar2), W | 139 | 185 |
| 9 | MMA, CB(bar), CB(bar2), W(bar), W(bar2) | 139 | 184 |
| 10 | STTM, CB, W0 · STTM, CB, W1 | 49 | 96 |
| 11 | CB, W0 · MMA, CB, W1 | 50 | 176 |
| 12 | MMA, CB(bar), W · CB(bar2), W(bar2) → t1 · CB(bar), W1 | 184 | 230 |
| 13 | MMA, CB(bar), CB(bar2), CB(bar), W0(bar), W(bar2), W1(bar) | hang (2.0 s) | |
| 14 | CB(bar), CB(bar2), W(bar), W(bar2) | 59 | 104 |
| 15 | MMA, CB, W0 · UTCBAR.MULTICAST mask=0x80000000, W1 | hang (2.0 s) | |

What the modes show:
- **An empty commit arrives.**
  - With no prior tcgen05 op it is observed 49–59 cy from t0: modes 0, 6, 11, 14 at 57 / 49 / 50 / 59.
  - After a lone STTM (modes 3, 10) it takes 60 / 49 cy.
  - Mode 0 (57) vs mode 6 (49) is unexplained. Mode 0 issues `R2UR UV1` right before t0, but UR forwarding into UTCBAR was not measured.
- **A second commit is observed 45–47 cy after the first** (t2 − t1).
  - This holds in modes 1, 6, 7, 8, 9, 10, 12 and 14.
  - In modes 9 and 14 both commits are issued before the first wait.
- **Hangs in modes 2 and 13.** Two commits to the same count-1 barrier before the first wait complete two phases, so the parity wait on the first phase blocks. The mechanism is inferred.
- **Mode 15 is a confound.**
  - The multicast mask is `R2UR UV3, $one`, so it was 0x80000000 in the p31 run but 1 in the bit-0 run.
  - The bit-0 run with mask 1 (no cluster) gave CUDA_ERROR_ILLEGAL_INSTRUCTION (715), in `gen/cbt_result_12_13_14_15.json` result 3.
  - The p31 hang used a mask without the own CTA's bit. In a cluster such a mask never completes the local barrier (x_alloc mask 2, below).
  - The README line "illegal in bit-0 run, hang in bit-31 run" therefore compares two different masks. Only mask=1 → 715 shows that the multicast is illegal outside a cluster.

**148-SM confirmation** (`x_alloc/res_al2_cm_B2.json`; re-read; bf16 SS, warp 0, `wf/gpu_alloc_reviewed.md` §5). The lat/ladder cells are identical in `res_al2_cm_C2.json`.
- **First commit with no prior MMA arrives.** Spin end at 63–64 cy from t0, issue 2; C2 gives 63–67. The prologue had run tcgen05.alloc and relinquish.
- **A commit with no MMA since the previous, already-waited commit also arrives.** Spin end at 63 cy (C2: 64), with no deferred extra arrival.
- **Count-2 barrier** (`res_al2_cm_C2.json`):
  - MMA + two UTCBARs completes the phase at 230 cy.
  - A single commit leaves it incomplete through 64 TRYWAITs (498,704 cy).
  - A following empty commit completes it 70 cy later.
- **Same count-1 barrier twice hangs.** MMA; UTCBAR [bar]; UTCBAR [bar] hangs (WorkerTimeout 8 s, `M128N256_samebar`). This is consistent with parity aliasing.
- **Two barriers.** MMA; UTCBAR [bar]; UTCBAR [bar2]: bar completes at 220 cy, and bar2 was already complete when checked at 281.

**Commit→observed arrival vs number of MMAs before the commit** (k; 148 SMs, re-read from `x_alloc/res_al2_cm_B2.json`; bf16 SS only). Each cell is commit→arrive / total from the first MMA, in cy; the UTCBAR issue stall is in brackets where it is above 2.

| k | M128N256 (128 cy/MMA) | M128N64 (48) | M64N64 (32) |
|---|---|---|---|
| 1 | 196 / 223 | 100 / 127 | 84 / 111 |
| 2 | 296 / 351 | 120 / 175 | 88 / 143 |
| 3 | 396 / 479 | 140 / 223 | 92 / 175 |
| 4 | 496 / 607 | 160 / 271 | 96 / 207 |
| 8 | 875 / 1119 [23] | 240 / 463 | 112 / 335 |
| 16 | 896 / 2143 [106] | 315 / 847 [26] | 144 / 591 |
| 32 | 896 / 4191 [106] | 315 / 1615 [26] | 208 / 1103 |
| 64 | 896 / 8287 [106] | 315 / 3151 [26] | 235 / 2127 [10] |

- **Law:** total = T1 + (k−1)·MMA_cy, with T1 = 223 / 127 / 111. It is exact at 24/24 points (re-derived).
  - `gen/res_bf16_ss.json` single_done (232 / 136 / 120) is T1 + 9.
  - Commit→arrive grows by (MMA_cy − 28) per MMA, because the MMA loop issues at 28 cy/MMA.
  - It plateaus at 896 (= 7 × 128) and 315 cy for the M128 shapes. For M64N64 only k = 64 departs from the line, so no plateau is established.
- **Issue cost** is 2 cy including the CS2R. UTCBAR stalls at issue once the tcgen05 queue backs up, as bracketed above.
- **Interleaved commits are free while MMA-bound.** MMA+commit and MMA-only ladders have equal done slopes, 128 / 48 / 32.
- **Back-to-back UTCBAR** runs at 5.19 cy/op *including* its loop tail (16/32/64/128 ops: 86/169/335/667 cy issue). The per-UTCBAR cost is not isolated.
- **Commit→observe floor ≈46 cy in three harnesses:**
  - cbt mode 1: 185 − 139;
  - `x_utccp` single copy/shift: done − issue = 46;
  - t2 − t1 = 46 in 62/72 `gen/res_mm2_lat.json` cells (`wf/ana_latency_verified.md`).
  - [round 3] The issue-bound UTCCP.4x256b ladders also give done − issue = 46 at all 12 rungs (U = 8/16/32; `x_tmcp2/res_cpl.json`).
  - [round 3] Timestamped LDTM probe (`x_misc2/res_lat4.json`, `x_misc2/an_lat4b.json`; §3.11 c2). Commit-observed t2 − t0 trails the law-predicted visibility of the last D column by ≈ 52.5 cy in the poll-timestamp frame, and by ≈ 38.5 cy in the LDTM-issue frame (the poll timestamp is read 14 cy before the LDTM issues; `wf/gpu3_misc2_reviewed.md`). This holds in all 4 N256 cells checked (re-read: cw_med in `res_lat4.json`, law a in `an_lat4b.json`):

| cell | t2 − t0 | V(last column), poll frame | gap, poll frame | gap, LDTM-issue frame |
|---|---|---|---|---|
| SS M128 N256 (c255) | 222 | ≈169.5 (a ∈ (41, 42]) | ≈52.5 | ≈38.5 |
| SS M64 N256 (c255) | 206 | ≈153.5 (a ∈ (25, 26]) | ≈52.5 | ≈38.5 |
| TS N256 (c255) | 190 | ≈137.5 (a ∈ (9.5, 10], pinned at N64; N256 c255 interval (130, 152]) | ≈52.5 | ≈38.5 |
| .ws M64 SS N256 (c127) | 144 | ≈91.5 (a ∈ (27, 28]) | ≈52.5 | ≈38.5 |

    - V(last) uses V(c) = a + c/2 at the upper end of a. The LDTM issue→sample offset is NOT-EVALUATED, so this is not a commit→observe floor in the TMEM-write frame.
    - `wf/gpu3_misc2_findings.md` and `x_misc2/verdicts.json` give "about 50 cy" with V(last) 171.5 (SS M128) and 91 (.ws M64); the review's values above win (§5.16).

**UTCBAR.MULTICAST (cta_group::1) in a 2-CTA cluster** (`x_alloc/res_mc_v2.json`, `res_mc_v3.json`; M128N64, 1 MMA, 74 clusters):
- Issue takes 2 cy. Local arrival is 122 cy after the commit for masks 1 and 3.
- Mask 2 never completes the local barrier (64-TRYWAIT check) but does reach the peer.
- **Round trip:** commit → peer wakes → lane-0 `arrive.release.cluster` → rank 0 observes.
  - v2 reps 1–3: 478 cy (mask 3) and 488 cy (mask 2). Rep 0 took 593–1023.
  - In v3, rank 1 stores to global before its release arrive, which inflates the round trip to 602–1054 cy. Release ordering of pending stores dominates.
- **Globaltimer one-way** (commit issue → peer warp observes its barrier): every sample is 64 or 96 ns, mean 68–72 ns (≈134–141 cy, n = 222). Unresolved: the 32-ns quantum, cross-SM skew, and the included MMA completion (local arrival ≈61 ns).
- **PTX ping-pong baseline** (mean 372–379 ns, bimodal 256–288 vs 448 ns) includes the release ordering of 8 pending global stores from the previous rep. It is not a remote-arrive latency (downgraded in `wf/gpu_alloc_reviewed.md` §7).
- **Trap.** All-32-lane remote arrives without `__syncwarp` gave 719 with "Warp Barrier Arrival Mismatch" (`x_alloc/raw_mc_core.json`). Lane-0 arrives plus `__syncwarp` fixed it; the two changes were not separated.
- **UTCBAR.2CTA.MULTICAST (mask 3)** ran in 128/138 `gen/res_cg2.json` rows. The 10 ERROR rows are cg2_h_ss/cg2_o4_ss at specific (M,N), which points to the MMA shape (`wf/ana_enc-cp-bar_verified.md`).
- **x_misc2 item 5: NOT-EVALUATED in round 3 (skipped, not re-run).** It covered the commit issue cost, arrival vs outstanding MMAs and the cta_group::1 multicast commit in a 2-CTA cluster. These were judged already settled by `x_alloc` (this subsection; `wf/gpu_alloc_reviewed.md` §5, §7) and are 3 NOT-EVALUATED entries in `x_misc2/verdicts.json`. That evidence is bf16 SS only, so TS commit arrival vs outstanding MMAs remains open (`wf/gpu3_misc2_reviewed.md`).
- **NOT-EVALUATED:** UTCBAR.2CTA(.MULTICAST) commit timing (in no round-3 scope).
- **Not executed or not determined** (`wf/ana_enc-cp-bar_verified.md`):
  - WAKEUP and A0TX were never executed.
  - The meaning of the 2nd UR operand [32:40) is NOT-DETERMINED.
  - Whether sm_100a has a FLUSH form is NOT-DETERMINED.

### 5.13 Allocation: tcgen05.alloc / dealloc / relinquish

Evidence: `wf/gpu_alloc_reviewed.md`, which re-derived its numbers from `x_alloc/raw_*.json`. Inline-SASS timings are on 148 SMs. [round 3] Two-CTA co-residency: `x_misc2/res_two.json`, `x_misc2/res_two_ak.json` (`wf/gpu3_misc2_reviewed.md` §4).

**PTX → SASS** (donor `x_alloc/tc5x_alloc_0`, `x_alloc/donor_dis*.txt`, `x_alloc/ptx4_dis.txt`; CONFIRMED):

| PTX | SASS |
|---|---|
| `alloc.cta_group::1 [s], N` | ELECT; `UTCATOMSWS.FIND_AND_SET.ALIGN UP0, URd, URn` (URn = N>>5); unbounded `NANOSLEEP 0x64` retry loop; `STS dst = idx<<5`; guardrail `ATOMS.OR` at smem 0x54/0x58 |
| `alloc.cta_group::2` | `UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN`, even CTA only; the result is handed over via STAS and the guardrail mbarrier at 0x48 |
| `dealloc` (::1 and ::2) | `UTCATOMSWS.AND URZ, ~mask` (no .2CTA), plus two guardrail trap calls |
| `relinquish_alloc_permit` | `UVIRTCOUNT.DEALLOC.SMPOOL 0x80` + `STS.U8 [0x5c], 1` |
| `fence::before/after_thread_sync` | no instruction (one NOP remains) |
| `wait::ld` | the consumer's scoreboard wait on the LDTM (a NOP when nothing is outstanding) |
| `wait::st` | `FENCE.VIEW.ASYNC.T` |
| `commit` / `.multicast` / `::2` | `UTCBAR [UR], URZ` / `UTCBAR.MULTICAST [UR], URZ, URmask` / `UTCBAR.2CTA(.MULTICAST)` |

EIATTR 0x4f is 6 for ::1 and 7 for ::2. It is present on every kernel with alloc, dealloc or relinquish, and absent on commit/fence/wait-only kernels.

**Instruction costs:**

| quantity | value |
|---|---|
| FIND_AND_SET.ALIGN result latency (issue → dependent MOV) | 39 cy, the same for 32–512 columns and for success or failure |
| FSA back-to-back (W0 B0 on each) | 39 cy/op |
| FSA with 6 rotating predicates | 12.19 / 17.06 cy/op, exactly 5×39/16 and 7×39/16: the longest same-scoreboard chain, not the predicates |
| FSA with wait masks binary-edited out | ≥1 failing FSA per 3.63 cy. The loop is issue-bound (28 cy of stall bits + a 22-cy tail); the hardware limit was **not** reached. "4.5 cy/op" and "3.63 success stream" are withdrawn (`wf/gpu_alloc_reviewed.md` corrections) |
| FSA + AND pair | 39 cy/pair |
| AND/OR back-to-back (UR destination; the URZ dealloc form was not timed) | 3.4375 cy/op including the loop; the per-op cost is about 2.1–3.4 |
| AND/OR old-bitmap visibility | stale at 27 cy; visible by ≤30 cy (28–30) |
| UVIRTCOUNT.DEALLOC.SMPOOL | issues in its S1 slot |

**Semantics:**
- A failed FSA returns UP0 = 0 without blocking.
- `.ALIGN` places at the lowest free aligned position (1→0, 2→2, 1→1, 4→4, 1→8, then 8 fails). Freed space is reused. First-fit vs best-fit is not distinguished.
- Non-ALIGN FSA is unaligned, packs low (0, 1, 3, 7, 0xa, 0xb), and accepts n = 3 and 5.
- **Traps.** `.ALIGN` with n = 0 traps 715. Which op traps in the [3,3,5,6,7,1] and [17,32,…] cells is not isolated.
- AND/OR return the **old** bitmap.
- Relinquishing twice, or allocating after relinquish, does not trap.
- A failed FSA leaving its destination UR unchanged: NOT-EVALUATED (consistent with 0xf surviving in `x_alloc/res_al2_tp_nowait.json`; not tested directly).

**PTX-level sequence costs** (`x_alloc/an_ptx4.json`, `res_ptx5.json`):

| op | cy |
|---|---|
| alloc ::1, N = 32–512 | 216 (a second alloc in the same CTA: 203–204) |
| dealloc ::1 | 180–181 |
| relinquish | 15 cy of issue on this schedule (the measured 39 vs 29 includes a ≈5-cy taken-branch difference) |
| fence::before/after_thread_sync | 2 (vs 1 for an empty asm) |
| wait::ld with nothing outstanding | 2 |
| alloc ::2 | rank 0: 363; rank 1: 597 (includes the handoff) |
| dealloc ::2 | 266 |

Do not quote `alloc1_cy` (p_second) or the p_two `alloc_cy_*` as alloc cost. They include a cold global load of the parameters, about 2.4k cy even when no alloc runs.

**Admission, exhaustion and sharing:**
- **Admission gate, CONFIRMED.** A kernel with EIATTR 0x4f gets a new CTA on an SM only while no resident CTA still holds its alloc permit.
  - Without relinquish, 0/148 SMs had overlapping CTAs, even with no alloc executed.
  - The next CTA's first clock read comes 1118–1420 cy (512–704 ns) after the previous CTA's dealloc.
  - With relinquish, all 148 SMs overlap.
  - **Two 256-column allocations per SM (round 3), CONFIRMED.** With relinquish and 296 CTAs, every one of the 148 SMs ran 2 CTAs with TMEM bases 0 and 256. Execution windows overlapped on 148/148 SMs, with 0 rendezvous timeouts and bad 0 in all 17 two-CTA cells (`x_misc2/res_two.json`, `x_misc2/res_two_ak.json`; fields ctas_per_sm_hist, tbase_hist, sms_overlapping; re-read).
    - The overlap is of the whole-configuration window. Per-rung overlap and start skew were not measured, and the shortest rung need not overlap: TS M128 N16's 32-MMA rung is 355 cy with 1 and with 2 CTAs (`x_misc2/res_two.json`).
    - With plain SS/TS MMAs the two CTAs share one tensor pipe: per-CTA slope doubles and per-SM cy is unchanged within 2.2% (worst TS M128 N16 9.196 vs 9; `x_misc2/res_two.json`; §3.5).
    - With A_KEEP in both CTAs the A_KEEP speed is lost: M128 N16 42.25 cy per SM vs 9 with one CTA (`x_misc2/res_two_ak.json`; §3.6).
  - Max CTAs alive at once: 7–9 at 32 columns (smem-limited), 5 at 128 (4 holders + 1 spinning), 2 at 512.
- **Blocking is software** (the NANOSLEEP retry). With 512 columns and relinquish, the second CTA's alloc spins 199,276–199,568 cy and returns 58 / 183 / 269 cy (min/p50/max) after the holder's dealloc.
- **Second alloc in the same CTA** succeeds when it fits, with aligned placement: (32,64)→0x40 … (256,256)→0x100.
  - It **hangs** when it cannot fit: WorkerTimeout 3 s in `second_256_512_m0` and `second_512_32_m0/m1` (`x_alloc/res_ptx4.json`).
  - Alloc after relinquish works (→0x80). Dealloc followed by re-alloc returns 0x0.
- **Without EIATTR 0x4f** (`x_alloc/res_al2_share_A.json`, 148/148 SMs), two co-resident CTAs that start within 3–5 cy of each other share one 16-granule bitmap:
  - FSA 8 in both gives granules 0 and 8;
  - FSA 16 in both gives one success and one failure;
  - 4×FSA 1 in both gives interleaved granules.
- **NOT-EVALUATED:**
  - inline-SASS timing of `.2CTA` FSA;
  - a CTA exiting with TMEM still allocated;
  - a cta_group::2 kernel under the admission gate;
  - FSA hardware throughput;
  - per-n trap isolation;
  - per-rung overlap and start skew of two co-resident CTAs;
  - B300.

### 5.14 Fences and waits

| measurement | cy | evidence |
|---|---|---|
| FENCE.VIEW.ASYNC.T alone | 2 | `x_alloc/res_al2_cm_B2.json` M128N256_waits (148 SMs, 32x32b.x1; re-read) |
| STTM issue | 9 | same |
| FENCE.VIEW.ASYNC.T after STTM: issues without blocking | 2 | same |
| STTM → fence → dependent LDTM → consume | 34 | same |
| LDTM issue / scoreboard wait to consume / total | 2 / 12 / 14; readback correct | same |
| TMEM harness: (STTM + fence + LDTM.x1) − LD latency | +12 exactly, 53/53 nw=4 v2 cells | `gen/res_tm_…_v2.json` (re-derived) |
| [round 3] `x_tmcp2` harness: ST window (STTM + fence + dependent LDTM.x1 + consume) − LD window, nw1 | +8 at k=2 (7/7 unpadded cells, U = 1–32); +12 at k=1 | `x_tmcp2/lat_decomp.json` |
| [round 3] FENCE.VIEW.ASYNC.T release time after an STTM (claimed = L(U)) | NOT-EVALUATED: only the sum is measured. The split assumes an 11-cy dependent LDTM.x1 even right after a large STTM, and the padded build misses it in 2/5 cells (13 vs 11, 15 vs 14) | `x_tmcp2/lat_decomp.json`, `wf/gpu3_tmcp2_reviewed.md` |
| FENCE.VIEW.ASYNC.T between UTCCP and a TS-MMA accumulator | does not order (§5.11) | `x_utccp/res_ord*.json` |

### 5.15 UR forwarding (producer → tcgen05 consumer)

**Method.**
- The producer writes UV0 = NEW with a pinned stall plus NOP padding; the consumer then reads UV0, and its side effect shows OLD or NEW.
- There are 22 distances from 1 to 40 cy (`gen/gen_rl.py`).
- Thresholds were re-derived from `gen/rl_*.json`.

| consumer | R2UR | UIADD3 | UMOV | file | how the distance was set |
|---|---|---|---|---|---|
| UTCHMMA / UTCIMMA / UTCQMMA | 6 | 2 | ≤1 (smallest tested) | `gen/rl_hmma.json`, `rl_imma.json`, `rl_qmma.json` | assembler-pinned stall + NOPs |
| STTM | 12 | 8 | 2 | `gen/rl_sttm.json` | same |
| UTCCP (4dp256bit) | 12 | 8 | 2 | `gen/rl_utccp.json` | same |
| LDTM | 12 | 8 | 2* | `gen/rl_ldtm.json` | binary-patched stall 1–15 (`gen/binpatch_rl.py`) |

- All 18 series are monotone: OLD below the threshold, NEW at and above it.
- \*LDTM UMOV from stall 2 up reads the sentinel 0x7fc0dead (col 128), so "NEW" is inferred from no longer reading OLD. That UMOV writes the absolute column 0x80 rather than tbase+0x80 is an [inference, analyst text only].
- **Coverage limits:**
  - each point is a single run on grid = 1, with no device id;
  - the script that produced `rl_ldtm.json` is not committed;
  - `rl_ldtm_edit2.cubin` differs from `edit` in 45 words (SB3 wait cleared, bit 119), and which cubin ran is not recorded.
- **README correction:** only LDTM was binary-edited (`wf/ana_revalidate_verified.md` §6).
- **REFUTED:** the scheduler-table "≥32 cy R2UR→UTCIMMA". Silicon gives 6.
- **KernelScope model mismatch.** The KernelScope sm_103a scheduler schema models R2UR→UTCHMMA as 13 cy, so the B300 forwarding kernel had to be built with `force` (`wf/gpu_b300_reviewed.md`).
- **R2UR→LDTM forwarding inside the timed window, `x_tmcp2` harness [round 3], CONFIRMED** (static control words; `x_tmcp2/dis_tl.json`, k=1 from `x_tmcp2/cub/tc5x_tmcp2_1.cubin`, sha256-pinned):
  - The R2UR→LDTM distance is 13 cy. The scheduler puts S10 (k=1) or S8 (k=2) on the window-opening CS2R, so 8–10 cy of the ld1 window are forwarding stall.
  - Padding with 16 NOPs (CS2R S1) lowers ld1 by exactly the stall difference: 23→14 (k=1), 25→18 (k=2), 28→21 (x8), 40→33 (x32, 16x256b.x2) (`x_tmcp2/lat_decomp.json`).
  - The 13 cy is the scheduler's distance, not the silicon threshold (12, `gen/rl_ldtm.json`).
- **NOT-EVALUATED:**
  - UTCOMMA, UTCBAR and UTCSHIFT consumers;
  - whether R2UR→LDTM forwarding falls inside the tc5_tm3 (v2) timed window, because that binary was not disassembled.
    - Its LD latencies equal 8 + L(U) (§5.2a). That leaves about 6 cy of forwarding stall if its consumer costs 2 [inference].
    - The earlier weak evidence against still stands: v2 adds an R2UR before t0 and the nw=4 LD latency is unchanged.
- **B300 same-day:** R2UR→UTCHMMA 6, UIADD3 2, UMOV 1 reproduce 66/66 (`wf/gpu_b300_reviewed.md`). The forced build also changed wait masks on ≥8 consumers, which was not audited.

### 5.16 Record-text corrections in this scope

| where | says | correct statement | evidence |
|---|---|---|---|
| README "UTCBAR.MULTICAST outside a cluster (mode 15)" | 715 in the bit-0 run, hang in the bit-31 run | the two runs used masks 1 and 0x80000000; only mask 1 → 715 bears on legality | `gen/cbt.cu` mode 15 (`R2UR UV3, $one`), `gen/run_cbt.py` |
| HARNESS.md l.42–43 (record copy) | "a commit with nothing outstanding is deduplicated and the mbarrier wait then hangs" | REFUTED: every UTCBAR arrives | §5.12 |
| `x_utccp/FINDINGS.md` "Traps" footnote | "the dedup rule only bites when nothing is outstanding" | superseded by §5.12 | same |
| README UR forwarding | "Stall bits were binary-edited" | only LDTM; the other consumers used assembler-pinned stalls | `wf/ana_revalidate_verified.md` §6 |
| README TMEM | "x1 with PACK16BIT gives MISALIGNED_ADDRESS, still open"; tm_b "not yet analysed" | fixed in v2 (0 MISALIGNED); analysed in §5.2–§5.6 | `gen/res_tm_…_v2.json` |
| README UTCCP | rate "—" for 64x128b, 32x128b_x4 and 4x256b | 64 / 64 / 19.3 source B/cy | §5.7 |
| `wf/gpu3_tmcp2_findings.md` (6), `x_tmcp2/verdicts.json` | the ST rung curve is "concave"; "4 ops cost 5 cy more than 2 ops at nw8 x2" | convex (window marginal per op 2, 1, 1.75, 2, 2 cy); 2→4 ops +2 cy; 4→8 ops +7 (window) / +5.5 (per warp) | `x_tmcp2/res_tl.json`; `wf/gpu3_tmcp2_reviewed.md` |
| same (5) | UTCSHIFT.2CTA issue "not throttled until more than 16 shifts are queued" | unthrottled through 32 issued shifts (54/105/207, 6.375 cy/shift); throttled by 64 (483) | `x_tmcp2/res_sh2c.json` |
| same (5) | UTCCP.2CTA single copy "t0 → both barriers" | t0 → the issuer's own barrier; the peer is not timed | `x_tmcp2/res_cp2.json` |
| same | "UTCCP.4x256b pipe rate 4.000"; "8–10 cy of the old 18 + U/2 constant are R2UR forwarding"; "FENCE releases L(U) after the STTM" | a loop-free issue interval (upper bound on copy time); holds for the `x_tmcp2` harness only; the split is not identifiable. All three are NOT-EVALUATED as stated | §5.7, §5.2a, §5.14 |
| `x_tmcp2/verdicts.json` | `dis_tl.json` row 115 cited for s32_x1_k1 | `dis_tl.json` holds only s32_x1_k2, s32_x1_k8 and s32_x32_k2; the k=1 words were decoded from `x_tmcp2/cub/tc5x_tmcp2_1.cubin` | `wf/gpu3_tmcp2_reviewed.md` |
| `wf/gpu3_misc2_findings.md` (1), `x_misc2/verdicts.json` | commit-observed completion trails the last column's visibility by "about 50 cy"; V(last) 171.5 (SS M128 N256) and 91 (.ws M64 SS N256) | ≈52.5 cy in the poll-timestamp frame (V(last) ≈169.5 / 153.5 / 137.5 / 91.5), ≈38.5 in the LDTM-issue frame (the poll timestamp is read 14 cy before the LDTM issues); not a TMEM-write-frame floor | `x_misc2/res_lat4.json`, `x_misc2/an_lat4b.json`; `wf/gpu3_misc2_reviewed.md`; §5.12 |

### 5.17 Round-3 status and other NOT-EVALUATED items

- **Settled by x_tmcp2 (round 3):**
  - Per-SP vs SM-wide ceiling: per SP, CONFIRMED (§5.2, §5.2a).
  - The 18-cy LD constant: LDTM latency max(11, 10 + U/2) CONFIRMED; 8–10 cy of in-window forwarding stall CONFIRMED for the `x_tmcp2` harness; the tc5_tm3 split is NOT-EVALUATED (§5.2a, §5.15).
  - Value-checked LDTM/STTM, including PACK/EXPAND, t0_t15 vs t16_t31, and 16x256b x1 writing 4 registers: CONFIRMED (§5.4, §5.5, §5.6a).
  - Alignment at column offsets 1/2/3/4/8 and at lane offsets: a per-form rule, CONFIRMED; the "2-column op" wording is REFUTED (§5.6).
  - INVALID6/7 → 715; nvdisasm-ignored bits are ignored by the hardware; the TMEM-address immediate on LDTM/STTM/UTCCP is added with wraparound, and lane ±1 traps: CONFIRMED (§5.6, §5.7).
  - UTCCP 4x256b at 16/32 copies per iteration: loop-bound, CONFIRMED; the copy unit's own rate is NOT-EVALUATED (§5.7).
  - UTCCP.2CTA: CONFIRMED (§5.7).
  - UTCSHIFT independent-shift throughput: 12.000 cy/shift, CONFIRMED. UTCSHIFT.2CTA: CONFIRMED (§5.10).
  - ST above 1024 B/cy at nw=8 small .xN: REFUTED, a 2-point-slope artifact (§5.3).
- **Settled by x_misc2 (round 3):**
  - Two 256-column allocations per SM with relinquish: 2 CTAs on 148/148 SMs at TMEM bases 0 and 256, CONFIRMED (§5.13).
  - Commit-observed completion vs last-column visibility at N256: ≈52.5 cy (poll-timestamp frame) / ≈38.5 cy (LDTM-issue frame) in 4/4 cells (§5.12).
  - x_misc2 item 5 (commit issue cost, arrival vs outstanding MMAs, cta_group::1 multicast commit in a 2-CTA cluster): skipped, NOT-EVALUATED in round 3; the `x_alloc` results in §5.12 stand (`x_misc2/verdicts.json`).
- **NOT-EVALUATED:**
  - UTCCP under competing smem traffic;
  - UTCCP overflow with a smaller allocation;
  - the TS-vs-SS D-ordering mechanism;
  - the D race on UTCOMMA, .WS, block-scaled TS and 2CTA;
  - UTCBAR.2CTA(.MULTICAST) commit timing;
  - TS commit arrival vs outstanding MMAs. x_misc2 item 5 was skipped as already settled by x_alloc, which is bf16 SS only (`x_misc2/verdicts.json`, `wf/gpu3_misc2_reviewed.md`);
  - the LDTM issue→sample offset, so the commit→last-column gap in the TMEM-write frame (§5.12);
  - exact one-way commit→peer latency;
  - the items listed at the end of §5.13;
  - LDTM/STTM value maps at .x4 and wider (only x1/x2 checked);
  - the full PTX 16x32bx2 op cost (no 16dp32bit form timed);
  - whether the ≈1 op/cy/SP small-op floor comes from the TMEM pipe or the SP's issue limit; per-SP vs per-lane-quadrant datapath (confounded by hardware);
  - the 6 small-op ST cells off the per-SP law, and the cross-SP ST interaction at x1 with k ≥ 3 (1.125–1.375 vs 1);
  - what sets the LD/ST split inside one SP (arbitration priority vs outstanding-request asymmetry);
  - the tc5_tm3 in-window stall split (needs that binary disassembled);
  - the FENCE.VIEW.ASYNC.T release time after an STTM;
  - the UTCCP.4x256b copy-unit rate (needs more than one issuing warp, or a faster issue path);
  - whether UTCSHIFT's 12 cy is a pipe interval or a unit-wide serialization of all shifts;
  - the peer-CTA completion time of UTCCP.2CTA and UTCSHIFT.2CTA;
  - ST values at column 272 (imm +0x100) and columns 510/511 (outside the dump);
  - ignored-bit patterns other than all-ones, and templates other than 32x32b.x1;
  - lane +8 on 16x256b, t0_t15 and t16_t31, and PACK forms of 16x64b/16x128b/16x256b at odd columns (both extrapolated);
  - the 16x64b x1/x2, 16x128b, 16x32bx2 and PACK above-ceiling cells of §5.3 (not re-measured).

## 6. B300 (sm_103a): K=96 and a validation sample

Silicon: "NVIDIA B300 SXM6 AC" (cc 10.3, sm_103a, 148 SMs), with same-harness B200 controls ("NVIDIA B200", sm_100a), from the `gpu` field of `x_b300/raw_val_{B300,B200}_0.json`. Run 2026-10-12 13:56–14:44 UTC; GPU batches 14:03–14:43. NVML SM clock sampled after each batch: 2032 MHz (B300), 1965 MHz (B200). The clock during kernels was not measured or controlled. Cycle counts are SM cycles (CS2R SR_CLOCKLO). Every MMA cell ran on 148 SMs (74 clusters for cta_group::2), and cy_min == cy_max in every cell.

All paths below are under `x_b300/` unless they start with `gen/` (this record's B200 runs), `encoding/` (sm_100a bit maps) or `wf/` (write-ups).

KernelScope artifacts:

| artifact | role |
|---|---|
| `tc5x_b300_1` | ptxas MMA donor |
| `_2` | timing harness |
| `_3` | R2UR forwarding |
| `_4` | TMEM |
| `_5` | tcgen05.cp donor |
| `_6` | UTCCP |
| `_7`, `_10` | semantics |
| `_8` | collector and multi-issuer |
| `_9` | TS-scaled UTCQMMA |
| `_11` | cta_group::2 |
| `_12` | LDTM-poll latency |

Review of record: `wf/gpu_b300_reviewed.md`, with verdicts in the `review` field of `wf/gpu_b300.json`. Where `x_b300/FINDINGS.md` disagrees with the review, §6.10 lists the corrections.

### 6.1 sm_103a encoding: K=96 has no SASS form of its own

Donor `donor/d103.cu`: 19 kernels, arch sm_103a per `donor/tc5x_b300_1_build.json`. Disassembly in `donor/d103_dis.txt`, words in `donor/mma_words.json`.

| PTX (cta_group::1) | sm_103a SASS | 128-bit word |
|---|---|---|
| kind::mxf4.block_scale, mxf4nvf4.block32, scale_vec::2X | `UTCOMMA` (b63=1, b62=1) | `0041e20008000006c010040e0c0075ea` |
| kind::mxf4nvf4.block16, scale_vec::4X | `UTCOMMA.BLOCK16` (b62=0; the sm_100a `.4X` word) | `0041e200080000068010040e0c0075ea` |
| same PTX with constant idesc 0x88100480 (bit 31 = k_size) | `UMOV URx, 0x88100480`, then the same `UTCOMMA(.BLOCK16)` (`d103_dis.txt`:2071/2200/2330) | see below |

How the constant-idesc words differ from the K=64 words (`donor/fieldcheck.json`):
- SS (`d_nvf4b16_ss_k96c`, `d_mxf4_ss_k96c`): only in the D UR and idesc-pair UR fields.
- TS (`d_nvf4b16_ts_k96c`): also in the A UR (9→16) and B UR (12→10) numbers. This is register allocation only.

**K=96 selection.** K=96 is selected only by runtime idesc bit 31 on the ordinary instruction.
- CONFIRMED for the one PTX spelling compiled: ordinary block_scale PTX plus a constant idesc.
- A separate K=96 form under another spelling is NOT-EVALUATED.
- Silicon (§6.2) shows that the ordinary form plus bit 31 is enough.

**TS block-scaled A operand.** It is printed as one UR (`tmem[UR9]`). Form bits 9–11 = 4 (low word ends `0x79ea`). The scaled form codes 6/7 occur only on UTCQMMA.

**Field map.**
- All 19 sm_103a words decode consistently with the sm_100a field map: opcode, form 2/4/6/7, A/B/idesc/scale/D UR, kind [72:74), b62/b63, and .WS (bit 83).
- 25/27 sm_100a words also decode consistently. The other 2 are UTCIMMA, which the checker regex does not parse (`donor/fieldcheck.json`).
- The guard (always PT) and the accumulate predicate never vary in these words and were not compared.
- Timing build `tc5x_b300_2`: 138 tcgen05 rows in 6 kernels (UTCOMMA, UTCOMMA.BLOCK16, UTCHMMA(.WS), UTCBAR, LDTM) decode with 0 field errors (`chk_build.py` → `tc5x_b300_2_mmawords.json`).

**Bit flips (nvdisasm decoder only).** 29 single-bit flips: 19 on `UTCOMMA.BLOCK16` and 10 on `UTCHMMA` (`donor/flips/omma_blk16.{txt,json}`, `donor/flips/hmma.{txt,json}`). The review's "27 (17 + 10)" is a miscount.

Against the sm_100a maps (`encoding/utcomma4x.txt`, `encoding/flip_utchmma.json`), only two bits differ:

| bit | sm_103a | sm_100a |
|---|---|---|
| 72 on UTCHMMA (kind H→I) | ILLEGAL | `UTCIMMA` |
| 11 (form 2→6), both bases | `UTCQMMA …` | ILLEGAL |

"No I kind on sm_103a" is therefore a decoder statement: kind=01 never ran on silicon.

Flips with the same result on sm_103a and sm_100a:

| bit(s) | result |
|---|---|
| 9, 10, 73, and 72 on UTCOMMA.BLOCK16 | ILLEGAL |
| 48 | scale UR+1 |
| 62 | BLOCK16↔UTCOMMA (no change on UTCHMMA) |
| 63 | O↔H family |
| 74, 75, 79–83 on UTCOMMA.BLOCK16; 74 on UTCHMMA | no printed change |
| 84 | `.A_KEEP` |
| 85 | `.2CTA` (both bases) |
| 86 | `.A_REUSE` |
| 87 | UP1 |
| 83 on UTCHMMA | `.WS` |

**Assembler cross-check.** KernelScope sass-isa assembler with the sm_103a schema (`crossval_asm`). This is not NVIDIA's assembler.
- MMA donor: 2117/2118 checked instructions are bit-exact. 266 were skipped (branch/label operands the assembler declines).
- The only mismatch is TS block-scaled `UTCQMMA` (`d_mxf8_ts` @0x3b0) (`donor/crossval_asm.json`):
  - original `0x0041e20008000306000e040c09007fea`;
  - assembled `0x000fc20008000006000e040c09007fea`;
  - diff = 0x300<<64, i.e. kind [72:74) emitted as 00 instead of 11. §6.9 has the silicon consequence.
- tcgen05.cp donor: 976/976 checked instructions are bit-exact, 112 skipped (`donor/crossval_asm_cp.json`).
  - Only 8 of the checked instructions are UTCCP, one per shape.
  - The prior note "sm_103a UTCCP.T.S mis-assembly" is not reproduced.

### 6.2 K=96 legality and value

D per MMA = v0/1445 (`sw_val` harness). The value gate checks 128 lanes × columns {0, N−1} × 148 SMs = 37888 words.

| cell (M=128 N=64 unless noted) | idesc | B300 | B200 | evidence |
|---|---|---|---|---|
| nvf4 / mxf4 SS + bit 31 | 0x88100480 / 0x88900480 | 72 cy, single 152, **96/MMA** (v0 138720), bad 0. With expect 64: bad 37888 (all words wrong), so the gate can fail | 48 cy, single 134, **64/MMA** (v0 92480): bit ignored. With expect 96: bad 37888 | `res_k96probe_{B300,B200}.json` |
| all 40 K=96 sweep cells (SS/TS, N=8..256) | bit 31 | bad 0 against 96/MMA | — | `res_k96_B300.json` |
| mxf8f6f4 (scaled UTCQMMA) + bit 31 | 0x88900000 | runs: 48 cy, single 134, 32/MMA (unchanged) | — | `res_extra_B300.json` |
| dense f8f6f4 e2m1 + bit 31 (bit 31 = max_shift on dense idesc) | 0x88101690 | 48 cy, single 133, 16/MMA (unchanged) | — | same |
| dense bf16 + bit 31 | 0x88100490 | 48 cy, single 136, 16/MMA (unchanged) | — | same |
| block-scaled **M=64** SS N=64, K=64 and K=96, nvf4 and mxf4 | 0x04100480, 0x84100480, 0x04900480, 0x84900480 | 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION), 4/4 cells | — | same |
| sparse (idesc bit 2) + bit 31, SS and TS, nvf4 and mxf4 | 0x88100484 / 0x88900484 | **715**, 4/4 cells | runs as sparse K=64: 64 cy SS / 32 cy TS, 64/MMA | `res_sp103_{B300,B200}.json` |
| sparse FP4 K=64 (K_sp=128), SS / TS | 0x08100484 / 0x08900484 | 64 / 32 cy, single 136 / 104, 64/MMA | identical | same |

- CONFIRMED: K=96 exists on sm_103a for the FP4 block-scaled kinds (UTCOMMA mxf4/nvf4) and is silently ignored on sm_100a.
- CONFIRMED: on B300, bit 31 is a no-op for mxf8f6f4, dense f8f6f4 and bf16: no trap, no extra products, same cost.
- Block-scaled M=64 traps for both K. Only SS N=64 was tested.
- "K=96 and sparsity are mutually exclusive" is an inference from one config:
  - M128 N64, uniform fills;
  - sparse metadata at TMEM column 256, the same column as SFA (`sfa_rel`=256).

### 6.3 K=96 throughput at M=128 and the shared-memory read law

Data: `res_k96_B300.json` and `res_k64_B300.json` (same artifact `tc5x_b300_2`, sha 3432af58…). Analysis: `anal_k96.py`, `k96_analysis.json`, `k96_table.md`. The slope is over 32/64/128/256 back-to-back MMAs × 3 reps.

Each cell below is cy/MMA, with single-MMA latency in parentheses. K=64 nvf4 = mxf4 in every cell.

| N | SS nvf4 K96 | SS mxf4 K96 | SS K64 | TS nvf4 K96 | TS mxf4 K96 | TS K64 |
|---|---|---|---|---|---|---|
| 8 | 59 (124) | 55 (124) | 39 (106) | 18 (78) | 14 (77) | 12 (77) |
| 16 | 59 (128) | 55 (128) | 39 (110) | 18 (86) | 14 (78) | 12 (77) |
| 24 | 59 (132) | 57 (132) | 39 (114) | 18 (90) | 14 (86) | 12 (84) |
| 32 | 60 (136) | 60 (136) | 40 (118) | 18 (94) | 16 (90) | 16 (88) |
| 48 | 66 (144) | 66 (144) | 44 (126) | 24 (102) | 24 (98) | 24 (96) |
| 64 | 72 (152) | 72 (152) | 48 (134) | 32 (110) | 32 (106) | 32 (104) |
| 96 | 84 (168) | 84 (168) | 56 (150) | 48 (126) | 48 (122) | 48 (120) |
| 128 | 96 (184) | 96 (184) | 64 (166) | 64 (142) | 64 (138) | 64 (136) |
| 192 | 120 (220) | 120 (216) | 96 (198) | 96 (178) | 96 (172) | 96 (170) |
| 256 | 144 (252) | 144 (248) | 128 (230) | 128 (210) | 128 (204) | 128 (202) |

B300 K=64 equals B200 K=64 in all 36 shared cells, for cy, single, icpt, rung_done_med and bad (180/180 fields, `compare_b300_b200.json`).
- The B200 side is `gen/res_fmt_{ss,ts}.json`, an earlier run, not a same-day control.
- B200 has no mxf4 N=8/24 cells, and adds nvf4 SS N=40 (42 cy).

**Law: cy/MMA = max(F, smem_bytes/128, N/2), smem_bytes = (SS ? M·K/2 : 0) + N·K/2** (FP4 = K/2 bytes per row). At M=128 this gives:
- SS K=64: max(39, 32+N/4, N/2);
- **SS K=96: max(F, 48+3N/8)**; N/2 never binds below N=384;
- TS K=64: max(12, N/2);
- **TS K=96: max(F, N/2)**.

| scored set | cells | hits | notes |
|---|---|---|---|
| K=96 B300 + K=64 B300 + K=64 B200 | 40 + 40 + 37 = 117 | 117 | no misses (`k96_analysis.json`; re-scored with numpy) |
| of which floor-bound | 29 | — | 12 K=96 cells fix the 4 fitted K=96 floors: SS nvf4 59 / mxf4 55, TS nvf4 18 / mxf4 14. 17 K=64 cells sit on the prior floors 39 (SS) and 12 (TS) |
| K=96 cells with no free parameter | 28 | 28 | SS N≥32 plus mxf4 N=24 (57 > F); TS N≥48 plus mxf4 N=32 |

- Verdict: CONFIRMED. The out-of-sample evidence is 28/28 K=96 cells.
- The law separates from the alternative "K=96 costs 1.5× K=64" at SS N=192/256: 120/144 measured vs 144/192 for the alternative.
- Interpretation (inference, tested only through §6.4): SS is bound by a 128 B/cy/SM shared-memory operand read, which at K=96 is A 6 KiB + B 48·N B. TS reads only B from smem and stays on the N/2 accumulator-column rate.
- Caveat for every K=96 timing (sw_val, mm2 and cg2 harnesses):
  - The smem descriptors use LBO=128, SBO=256 (`cfglib.py` default `a_desc`/`b_desc`).
  - At 48 B per row (3 K-chunks), chunk 2 of each 8-row group aliases chunk 0 of the next group.
  - Uniform fills hide this, and the byte count read is unchanged.
  - A non-aliased K=96 layout (SBO ≥ 384) was NOT-EVALUATED.

**MAC rate** (MAC/cy/SM = 128·N·K/cy; ratio K=96 : K=64 at equal N):

| form | N=8 | 16 | 24 | 32 | 48–128 | 192 | 256 |
|---|---|---|---|---|---|---|---|
| SS nvf4 | 0.992 | 0.992 | 0.992 | 1.0 | 1.0 | 1.2 | 1.333 |
| SS mxf4 | 1.064 | 1.064 | 1.026 | 1.0 | 1.0 | 1.2 | 1.333 |
| TS nvf4 | 1.0 | 1.0 | 1.0 | 1.333 | 1.5 | 1.5 | 1.5 |
| TS mxf4 | 1.286 | 1.286 | 1.286 | 1.5 | 1.5 | 1.5 | 1.5 |

- Peak K=96 = **24576 MAC/cy/SM = 1.5× the K=64 peak of 16384**. It is reached by:
  - 1-CTA TS at N≥48 (mxf4 also at N=32);
  - SS with `.A_REUSE.A_KEEP` at N≥32 (§6.4);
  - cta_group::2 M=256: TS at N≥64, SS at N≥192 (§6.5).
- Plain 1-CTA SS peaks at 21845 (N=256).
- Arithmetic only, at the 2032 MHz post-batch NVML clock × 148 SMs × 2 FLOP: 24576 MAC/cy/SM ≈ 14.8 PFLOP/s dense FP4, vs ≈ 9.9 at 16384.

### 6.4 A held in the collector (`.A_REUSE.A_KEEP`) and multiple issuers

This is a falsification test of the A term. Files: `res_mm2_coll103.json`, `coll103_table.md`, and `coll103_model.json` = {hits 32, misses []}. Artifact `tc5x_b300_8` sets bits 84+86.

Predicted: with A reused, SS cost = max(F′, N·K/2/128, N/2) = N/2. The table gives measured cy/MMA per SM at M=128; nvf4 = mxf4 in every cell. D per MMA = v0/1441.

| mod | K | N=32 | N=64 | N=128 | N=256 | D/MMA |
|---|---|---|---|---|---|---|
| plain | 64 | 40 | 48 | 64 | 128 | 64 |
| plain | 96 | 60 | 72 | 96 | 144 | 96 |
| A_KEEP | 64 | 16 | 32 | 64 | 128 | 64 |
| A_KEEP | 96 | 16 | 32 | 64 | 128 | 96 |

- CONFIRMED 32/32. All 8 K=96 A_KEEP cells differ from the plain cost, and a K-scaled datapath would predict 48 at N=64.
- The plain cells reproduce §6.3 exactly with an independent kernel family.
- bf16 A_KEEP control: 9/32/64 cy at N=16/64/128, equal to the B200 values in `gen/res_mm2_coll.json`.
- Limits of the test:
  - It assumes an A_KEEP floor F′ ≤ 16 without stating it; the TS K=96 nvf4 floor is 18.
  - Under A_KEEP the B term never binds, so the B coefficient is untested.
  - No script that produced `coll103_model.json` is saved.
  - That the prediction was written before the run cannot be checked.

Multiple issuing warps (`res_mm2_multi103.json`): `nissue` warps each issue into their own D. The cost is cy per MMA per SM; nvf4 = mxf4 in every cell.

| mod | K | N | nissue=1 | 2 | 4 |
|---|---|---|---|---|---|
| plain | 64 | 32 / 64 / 128 | 40 / 48 / 64 | 40 / 48 / 64 | 40 / 48 / — |
| plain | 96 | 32 / 64 / 128 | 60 / 72 / 96 | 60 / 72 / 96 | 60 / 72 / — |
| A_KEEP | 64 | 64 | 32 | 48 | 48 |
| A_KEEP | 96 | 64 | 32 | 72 | 72 |

- The per-SM cost is independent of the number of issuers: per-warp slope = nissue × per-SM slope, and the range min == max. So every term of the law is per SM.
- The A_KEEP benefit is lost with ≥2 issuers: K=96 N=64 goes 32 → 72, K=64 goes 32 → 48. The mechanism (interleaved MMAs evict the kept A) is inference.
- Value check:
  - The dump reads only issuer 0's D (column 0, at lanes 0/32/64/96).
  - The D of issuers 1–3 was never read, although `res_mm2_multi103_vals.json` labels the words `per_mma_all_issuers`.
  - Per-issuer correctness for issuers ≥1 is NOT-EVALUATED.

### 6.5 K=96 with cta_group::2 (`UTCOMMA.2CTA[.BLOCK16]`, bit 85)

Artifact `tc5x_b300_11` clears D per cfg; the earlier B200 cg2 kernel did not. Results are in `res_cg2_103.json` (grouped) and `res_cg2_103_iso.json` (one cfg per item), with the table in `cg2_table.md`. Values are cy/MMA per cluster over 74 clusters; MAC/cy/SM = M·N·K/cy/2.

| cell | N=32 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|
| SS nvf4 K96 M256 | 59 | 65 | 71 | 78 | 96 | 128 |
| SS mxf4 K96 M256 | 57 | 63 | 69 | 76 | 96 | 128 |
| per-CTA smem law max(48+3N/16, N/2) | 54 | 60 | 66 | 72 | 96 | 128 |
| TS nvf4/mxf4 K96 M256 | — | 32 | — | 64 | — | 128 |
| SS nvf4/mxf4 K64 M256 (law: 40, 64, 128) | — | 43.337 | — | 64 | — | 128 |
| TS nvf4/mxf4 K64 M256 | — | 32 | — | 64 | — | 128 |
| SS nvf4/mxf4 K64 M128 | — | 25 | — | — | — | 64 |
| SS nvf4/mxf4 **K96 M128** | — | 715 | — | 715 | — | 715 |

**M=128 at K=96.** SS K=96 with cta_group::2 needs M=256.
- SS at M=128 traps (715) at N=64/128/256 for both kinds.
- TS at M=128 K=96 was never tried.
- In the grouped run, the item that held the trapping M=128 cells also took down K=96 M=256 SS N=128/256 (715). Run in isolation, those cells pass.

**M=256 at K=96.** Values are exact (96/MMA, both CTAs).
- TS = N/2 = 24576 MAC/cy/SM (1.5× K=64) at N≥64. TS N<64 was not run.
- SS reaches 24576 at N≥192, where N/2 binds.

**Extending the 1-CTA law to cta_group::2 (each CTA reads M/2 rows of A and N/2 rows of B) is REFUTED as exact.** The N/2 ceiling part holds. Named misses:
- K=96 SS nvf4 N=32/64/96/128: +5/+5/+5/+6;
- K=96 SS mxf4 N=32/64/96/128: +3/+3/+3/+4 (intercept 53 / 51 vs 48, slope 3N/16);
- K=64 SS N=64, both kinds: 43.337 vs 40.

The mechanism is NOT-EVALUATED. K=96 N=64 comes from the grouped run; the other N come from the iso run.

**B300 vs B200 at K=64.** K=64 cta_group::2 on B300 = B200 in 15/15 cells (`cg2_vs_b200.json`).
- Only cy was compared, against `gen/res_cg2.json` (earlier run).
- No script that wrote `cg2_vs_b200.json` is saved. I re-derived it from `res_cg2_103.json` vs `gen/res_cg2.json`: 15 shared cells, all equal.

**Value check.** It covers TMEM lane 0, columns 0 and N−1, of cluster 0 only. The K=64 M=128 cells read 0 at column N−1 on both ranks; this is unexplained.

### 6.6 Latency

Single-MMA latency = issue → UTCBAR commit → mbarrier observed, median over 148 SMs. It includes loop and poll overhead, so it is used only as a relative measure. Values are in the §6.3 table.

| form | Δ single (K96 − K64) at N = 8 / 16 / 24 / 32 / 48 / 64 / 96 / 128 / 192 / 256 |
|---|---|
| SS mxf4 | +18 at every N |
| SS nvf4 | +18 ×8, then +22 / +22 |
| TS nvf4 | +1 / +9 / +6 / +6 / +6 / +6 / +6 / +6 / +8 / +8 |
| TS mxf4 | 0 / +1 / +2 / +2 / +2 / +2 / +2 / +2 / +2 / +2 |

- **SS K=96 single = 120 + N/2** holds in 18/20 cells (mxf4 10/10; nvf4 8/10). Named misses: nvf4 N=192 and 256 at 124 + N/2.
- SS K=64 single = 102 + N/2: 20/20 B300 cells, and the shared B200 cells are equal.
- The smem-read model predicts a K=96 latency penalty of +16 + N/8 (2 KiB more A + 16·N B more B at 128 B/cy).
  - REFUTED for latency: the mxf4 penalty is a constant +18 from N=8 to N=256.
  - The source of the +18 is NOT-EVALUATED.
- The K=96 value-probe harness gives the same TS N=64 singles: nvf4 110, mxf4 106 (`res_k96v_B300.json`).

**LDTM-poll "first visible D column"** (`res_mm2_lat103.json`, artifact `tc5x_b300_12`).
- Method: one MMA into a sentinel D; warp 0 polls TMEM lane 0 at column `probe`.
- Values are first_visible / commit_wait in cy; p5 = p95 in every cell.
- The poll loop quantises first_visible to about 51 cy (2–5 polls).

| form | N | probe | K=64 | K=96 |
|---|---|---|---|---|
| SS nvf4 (mxf4 same) | 16 | 0 / 15 | 157/203, 158/204 | 157/203, 157/203 |
| SS | 64 | 0 / 63 | 157/203, 158/204 | 157/203, **208/254** |
| SS | 256 | 0 / 255 | 158/228, 262/308 | 158/**250** (mxf4 246), 260/306 |
| TS nvf4 | 16 | 0 / 15 | 106/152, 106/152 | 106/152, 106/152 |
| TS nvf4 | 64 | 0 / 63 | 106/152, 158/204 | 106/152, 158/204 |
| TS nvf4 | 256 | 0 / 255 | 106/200, 210/256 | 106/208, **262/308** |

- At K=96, column 0 becomes visible at the same poll as K=64.
- The last column of SS N=64 and of TS N=256 needs one extra poll.
- Differences below one poll are NOT-EVALUATED.

### 6.7 K=96 semantics

Value probes: `res_k96v_B300.json`, M=128 N=64, per-MMA value = v0/1445.
- Values are identical for SS and TS.
- Every probe gives one distinct value across CTAs and lanes.
- In "SF byte j", every 32-bit scale word holds scale 1.0 in byte j and 0x00 elsewhere.
- A UE8M0 0x00 byte is 2⁻¹²⁷ rather than 0, but those products underflow.

| probe | nvf4 K64 | nvf4 K96 | mxf4 K64 | mxf4 K96 |
|---|---|---|---|---|
| A = 1, B = 2.0 (0x44444444) | 128 | **192** | 128 | **192** |
| all scales = 2.0 | 256 | **384** | 256 | **384** |
| SF byte 0 / 1 / 2 / 3 only | 16/16/16/16 | **32/32/16/16** | 32/32/0/0 | **32/32/32/0** |

- K=96 multiplies and scales exactly like K=64, over 96 K elements: bad 0 in the B=2 and SF=2 cells.
- Scale bytes per row at K=96:
  - mxf4 uses 3 scale bytes per row, bytes 0, 1 and 2;
  - nvf4 uses 6: byte lanes 0 and 1 twice, lanes 2 and 3 once.
- `sfa_rel` or `sfb_rel` = 383 → CUDA_ERROR_MISALIGNED_ADDRESS (716) in all 8 cells (nvf4/mxf4 × K64/K96 × SFA/SFB, SS).
  - 383 is odd, 31 mod 32 and 127 mod 128 at once, so the alignment granularity is NOT-EVALUATED.
  - "Odd column traps / ≥2-column alignment" is NOT-EVALUATED on B300 (reviewer: UNSUPPORTED).

**Non-uniform data.** Artifacts `tc5x_b300_7`/`_10`; results in `sem103/exp_k96sem{,2,3}_result.json`, re-decoded from raw by the reviewer.
- Setup: M=128, N=64, single MMA. The operand is one-hot in one K segment, and SF words carry a (column, byte) code.
- Provenance of the TS-A result: the mxf4 TS-A probe failed in exp2 (status=1, 32/32 cells) and was re-run in exp3; nvf4 TS-A is from exp2.

| question | K=64 | K=96 |
|---|---|---|
| A and B bytes consumed per K-major row | first 32 B (nvf4 segments 0–3 of 8 B; mxf4 segments 0–1 of 16 B) | **first 48 B** (nvf4 segments 0–5; mxf4 segments 0–2); the remaining segments contribute 0 |
| TS A in TMEM: columns that contribute (D = 8 per column) | j = 0..7 | **j = 0..11** (12 contiguous columns), all 128 lanes, both kinds |
| mxf4 scale for block s (SFA lane quadrant q, SFB n-group g) | (column q/g, byte s), s = 0..1 | same; block 2 → **byte 2 of the same word** |
| nvf4 scale for block s | (column q/g, byte s), s = 0..3 | s ≤ 3 as K=64; **s = 4, 5 → (column O + q/g, byte s − 4)** |
| uniform control (all ones, scales 1.0) | 64.0 everywhere | 96.0 everywhere |

The D columns outside the MMA keep their sentinel in every cell.

The nvf4 offset O was measured at 5 points:

| measured on | G (groups) | O | how well determined |
|---|---|---|---|
| SFA, M=128 | 4 | 4 | exact: bounded by the 1.0-only SF regions in exp2 |
| SFB, N=64 | 2 | 4 | mod-16 decode; the review flags no ambiguity, but no bound is documented |
| SFB, N=128 | 4 | 4 | mod-16 decode; the review flags no ambiguity, but no bound is documented |
| SFB, N=192 | 6 | 8 | **mod 16 only (8, 24, …)** |
| SFB, N=256 | 8 | 8 | exact: in the exp3 SFA N=256 run SFB was 1.0 only on columns 480..495, so O + 7 ≤ 15 |

The fitted rule is O = 4·⌈G/4⌉, with G = M/32 or N/32.
- Equivalently, the K=96 nvf4 scale tile is the K=64 tile padded to a multiple of 4 columns, followed by a second tile of the same width whose words use only bytes 0–1.
- The rule is fitted to these 5 points and is not tested beyond them.

### 6.8 B300 vs B200 validation sample: identical cycle counts except 5 TMEM fields

The law "B300 = B200 in SM cycles" is scored by `compare_b300_b200.py` (→ `compare_b300_b200.json`), plus `cg2_vs_b200.json` and `res_mm2_lat103.json`. Several field counts include redundant fields (cy_min/cy_max, bad, v0).

| category | B200 side | fields equal | misses |
|---|---|---|---|
| MMA SS bf16 N16/64/256, e4m3 N64/256, nvf4 and mxf4 K=64 N64/256, TS bf16 N64, WS bf16 M64 N128: 11 cells × (cy, cy_min, cy_max, single_done, single_min, icpt, rung_done_med, bad, v0) (`res_val_*.json`) | same day | 99/99 | — |
| FP4 K=64 M128 ladder, 36 cells × (cy, single, icpt, rung_done_med, bad) | `gen/res_fmt_{ss,ts}.json`, earlier run | 180/180 | — |
| UTCCP 128x256b and 128x128b, including lane/column placement (`res_cp_*.json`; all 15 stored fields equal) | same day | 12/12 | — |
| R2UR / UIADD3 / UMOV → UTCHMMA forwarding, 66 distance leaves (`rl_hmma_*.json`) | same day | 66/66 | — |
| TMEM 32x32b x1/x32 at 4/8/16 warps (ld_lat, ld cy/op, st_lat, st cy/op) (`res_tm_*.json`) | same day | 19/24 | x1 nw16: ld_lat 29 vs 31, ld cy/op 5.75 vs 5.5, st_lat 36 vs 34; x32 nw16: st_lat 89.5 vs 88.5, st cy/op 64.5 vs 66.5 |
| cta_group::2 K=64, cy only | `gen/res_cg2.json`, earlier run | 15/15 | — |
| LDTM-poll first_visible / commit_wait, nvf4 SS and bf16 SS, 12 cells | `gen/res_mm2_lat.json`, earlier run | 24/24 | — (resolution about 51 cy) |
| sparse FP4 K=64 SS/TS M128 N64 (§6.2) | same day | 4/4 cells | — |

- Verdict: CONFIRMED for every MMA, UTCCP, forwarding, cta_group::2 and LDTM-poll cell.
- The 5 TMEM misses are all 16-warp contended cells, ≤2 cy, one run each. Whether they are noise or an arch difference is NOT-EVALUATED.
- Scope: only these cells. Other shapes and kinds were deliberately not re-run on B300.

MMA values (identical on both GPUs):

| MMA cell | cy/MMA | single | icpt |
|---|---|---|---|
| SS bf16 M128 N16 / N64 / N256 | 39 / 48 / 128 | 112 / 136 / 232 | 73 / 88 / 104 |
| SS e4m3 M128 N64 / N256 | 48 / 128 | 133 / 229 | 85 / 101 |
| SS nvf4 = mxf4 K64 M128 N64 / N256 | 48 / 128 | **134 / 230** | 86 / 102 |
| TS bf16 M128 N64 | 32 | 102 | 70 |
| WS bf16 M64 N128 | 48 | 122 | 74 |

These sit on the B200 laws SS M128 max(39, 32+N/4, N/2), TS N/2 and .ws SS M64 16+N/4.

TMEM values (B300; B200 shown only where it differs):

| TMEM 32x32b | nw | LD lat | LD cy/op (B/cy/SM) | ST lat | ST cy/op |
|---|---|---|---|---|---|
| x1 | 4 / 8 | 19 / 20.5 | 5.5 (93 / 186) | 31 / 31.5 | 1.0 / 1.5 |
| x1 | 16 | 29 (B200 31) | 5.75 (B200 5.5) | 36 (B200 34) | 4.0 |
| x32 | 4 / 8 / 16 | **34** / 42 / 62.5 | 16 / 32 / 64 (**1024**) | 46 / 56.5 / 89.5 (B200 88.5) | 16 / 32 / 64.5 (B200 66.5) |

UTCCP (`res_cp_*.json`), rung_done for CTA0 at 8/16/32/64 copies:

| shape | cy/copy | single | rung_done |
|---|---|---|---|
| 128x256b | 64 | 112 | 560 / 1072 / 2096 / 4144 |
| 128x128b | 32 | 77 | 304 / 560 / 1072 / 2096 |

Forwarding: the first distance that reads the NEW value is the same on both GPUs.

| producer | first NEW distance |
|---|---|
| R2UR | 6 (distances 1–5 read OLD) |
| UIADD3 | 2 |
| UMOV | 1 |

- Pinned stall sums were verified in both cubins (`chk_rl_dist.py`, `rl_{B300,B200}_distances.json`).
- The forced build also added B3 waits on ≥8 consumer UTCHMMAs and changed further pinned fields. These wait-mask changes were not audited.

**FP4 K=64 single-MMA latency is NOT lower on B300.** It is 134 cy at N=64 and 230 cy at N=256 on both GPUs, same day. LDTM-poll gives the same answer independently.

Wall time: per-op differences can come only from the clock (2032 vs 1965 MHz NVML post-batch samples, about 3.4%). The clock during the kernels was not measured.

### 6.9 Toolchain hazards on sm_103a

**TS block-scaled UTCQMMA (mxf8f6f4 TS) is mis-assembled by the KernelScope sm_103a assembler.**
- Kind [72:74) is emitted as 00 where ptxas emits 11 (§6.1). nvdisasm still prints `UTCQMMA` (form 7).
- As assembled (`tc5x_b300_9`): 715 at N=64 and N=256 (`res_qsts_asis.json`). The SS control runs at 48/128 cy, single 134/230, 32/MMA.
- After patching bits 72–73 to 11: 32/128 cy, single 104/202, 32/MMA, bad 0 (`res_qsts_fixed.json`).
  - The patch touches 18 words, each changed by exactly 3<<72 and nothing else (`qsts_edits.json`).
  - The result equals the B200 mxf8 TS cells of `gen/res_fmt_ts.json` (earlier run).
- Remedy: binary-patch bits 72–73, or avoid the form.
- Every other donor MMA word assembles bit-exactly (`donor/crossval_asm.json`): all UTCHMMA (incl. .WS), UTCOMMA and UTCOMMA.BLOCK16 forms, SS UTCQMMA scaled and unscaled, and TS unscaled UTCQMMA.

**Scheduler stall model.**
- KernelScope's scheduler models R2UR → UTCHMMA as needing 13 cy ("R2UR's result needs 13", `tc5x_b300_3.inline_sass.json`).
- Silicon needs 6 (§6.8).
- The forwarding kernel therefore had to be built with `force`, as on B200.

**Binder and `tmem[UV2]`.**
- The binder reportedly refuses `tmem[UV2]` for the TS-scaled A operand (`group_too_narrow`).
- This is NOT-CHECKABLE: the log was overwritten by the successful rebuild.
- The harness uses `tmem[UDV4]` with `UMOV UDV4.y, URZ` (`tcmma103.cu`, `qsts103.cu`).

### 6.10 Corrections to `x_b300/FINDINGS.md` (from the review)

- Run end time: 14:44 UTC (GPU batches 14:03–14:43), not 14:50 or 14:55.
- "TS K=96 single = +2 (mxf4) / +6 (nvf4)" holds only for N=24..128. The full per-N deltas are in §6.6.
- "Every issuer's D re-checked, 0 mismatches" (§8 there) is WRONG: only issuer 0's D was read.
- "SF address at an odd column traps / must be ≥2-column aligned" is UNSUPPORTED: only column 383 was tried.
- "O = 8 vs 24 undetermined at N ≥ 192" is partly wrong: N=256 is determined (O=8). Only N=192 remains mod 16.
- "cta_group::2 SS has a +3…+5 cy intercept over the 1-CTA law" (§10 there): the residual over the per-CTA law is +3…+6 (nvf4 N=128: 78 vs 72).
- "Prediction written before the run" (A_KEEP) and "the earlier donor103 failure was capacity only" cannot be checked from the files.
- The review attached caveats to some CONFIRMED claims, and the sections above apply them:
  - "I kind gone" is decoder-only (§6.1);
  - "no dedicated K=96 form" covers one PTX spelling (§6.1);
  - 117/117 includes 29 floor-set cells (§6.3).

### 6.11 Open / NOT-EVALUATED

- K=96 with `.ws`, `scale_input_d`, disable-output-lane, and the `.A_KEEP`-only and B_KEEP collector variants. No block-scaled `.ws` form was built.
- K=96 single-MMA latency at cta_group::2 (the cg2 kernel has no single-MMA probe), K=96 cg2 TS at N<64, and K=96 cg2 TS at M=128.
- Mechanism of the cta_group::2 SS excess over the per-CTA smem law: +3..+6 cy at K=96, +3.34 at K=64 N=64.
- Mechanism of the constant +18 cy SS K=96 single-latency penalty.
- K=96 throughput with a non-aliased smem layout (SBO ≥ 384).
- The A_KEEP floor F′ and the B-term coefficient under A_KEEP.
- Per-issuer D values for issuers ≥1.
- nvf4 O at N=192 (known only mod 16). SF TMEM address alignment granularity.
- Sparse × K=96 beyond one config (metadata aliased with SFA, M128 N64). Block-scaled M=64 beyond SS N=64.
- Silicon behaviour of kind=01 (UTCIMMA) on sm_103a. Only the decoder was tested.
- TMEM 16-warp B300/B200 differences: noise or arch.
- Sub-poll LDTM visibility (K=96 vs K=64).
- Not re-run on B300 by design: other shapes and kinds, UTCCP shapes other than 128x256b/128x128b, TMEM shapes other than 32x32b, UTCSHIFT, UTCBAR modes, sparse beyond FP4 M128 N64.

## 7. Prior records: confirmed, refuted, refined

**Scope.** This section covers every quantitative tcgen05/UTC* claim, on B200 (sm_100a) or B300 (sm_103a), from two sources:
- `prior/digest.md`: the 22 records E0035–E0576, plus R1/R3/R5/K1/K4 and wiki103;
- `wiki/tcgen05-and-hmma-b200.md`.

HMMA-only claims are out of scope.

**Baseline.** The baseline is `wf/ana_prior_verified.md`, written at commit 6452bd15, with every correction it carries. It is updated here with everything measured afterwards (commits 6cff87ce–78b6c04f) and with GPU round 3 (`x_num2`, `x_tmcp2`, `x_misc2`). Round 3 is applied with the corrections of its CPU reviews (`wf/gpu3_num2_reviewed.md`, `wf/gpu3_tmcp2_reviewed.md`, `wf/gpu3_misc2_reviewed.md`). Where a verdict differs from that file, the row says so.

**Abbreviations.**
- Forms: h = bf16/f16/tf32 (UTCHMMA), q = f8f6f4 (UTCQMMA), i = s8/u8 (UTCIMMA), qs = mxf8, o2 = mxf4, o4 = nvf4. The suffixes `_ss`, `_ts` and `ws` mean SS, TS and .ws.
- 1C / 2C = cta_group::1 / ::2.
- nw = warps per CTA.

| verdict | meaning |
|---|---|
| CONFIRMED | Within the prior's stated precision, or within 0.2 cy on a slope. A larger Δ is stated in the row. |
| REFINED | Same law or sign, but a different number, scope or mechanism. In tri-state terms (wiki/CLAUDE.md §4c) the prior claim as stated is REFUTED; the row gives what replaces it. |
| REFUTED | An E0590 cell contradicts the claim. |
| NOT-EVALUATED | No E0590 cell bears on the claim. |

**Value-gate state at HEAD.**
- Commit 6cff87ce fixed four gate bugs: the bf16 M64 half-lane mask, the .ws check column, the fp6/fp4 chunk16 expects, and the sparse metadata column (now 256). No slope changed.
- Every surviving 1C throughput cell now passes its gate:

| file | cells passing |
|---|---|
| `gen/res_bf16_ss.json` | 48/48 |
| `gen/res_fmt_ss.json` | 142/142 |
| `gen/res_fmt_ts.json` | 100/100 |
| `gen/res_fmt_ws.json` | 33/33 |
| `gen/res_sp_ss.json` | 65/65 |
| `gen/res_sp_ts.json` | 59/59 |
| `gen/res_sp_wsiso.json` | 18/18 (plus 9 N256 traps) |

- This lifts the "ungated" caveats on rows 2 and 24 of `wf/ana_prior_verified.md`, and on the gate anomalies in its §9 (bf16 M64, fp6/fp4, WS, sparse tf32/e2m1).
- `gen/res_cg2.json` is still ungated. Its `bad` = 107818 = 74 × 1457 is the sum of nmma over clusters, not a mismatch count. Its rates are superseded by the gated grid `x_cg2b/laws_cg2b.json`: 272 entries, 260 cells with gate 0 on both ranks plus 12 traps (715); every old slope reproduces exactly (`wf/gpu2_cg2b_reviewed.md` Part 1).
- The raw `x_cg2b/res_grid*.json` files are large artifacts, listed by sha256 in `x_cg2b/LARGE_ARTIFACTS.sha256`.

### 7.1 1-CTA MMA throughput

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 1 | `cy = max(F_M, (M+N)/4, N/2)`, F64=23, F128=39, "a fit to eight points, not a law" [E0539; wiki §1 r6] | Matches 190/190 SS cells (13 kinds, 51 (M,N) points) with 0 misses (`gen/res_bf16_ss.json`, `gen/res_fmt_ss.json`; `gen/laws_retro.json` dense 323/323). (M+N)/4 binds at M64 N32–56 and M128 N32–112. Equivalent form: `max((M+max(N,28))/4, N/2)` (`wf/ana_revalidate_verified.md` §4). | CONFIRMED; now retrodicted as a law |
| 2 | bf16 M64 N16/32/64/128 = 23/24/32/64; M128 = 39/40/48/64 [E0539; wiki §3] | Identical values, gated at HEAD (`gen/res_bf16_ss.json`) | CONFIRMED |
| 3 | Cost does not depend on kind; spread ≤ 0.38 [E0544; wiki §1 r4, §5] | Spread is 0.000 at all 21 multi-kind (M,N) points. There are 51 points in all; 30 are bf16-only; 13 kinds. Sparse SS: spread 0.000 at all 11 (M,N) points, 9 kinds (`gen/res_sp_ss.json`). | CONFIRMED (tighter) |
| 4 | E0544 table values, incl. 23.180/39.062/… in `fmt_rate.json` [E0544] | E0590 values are integers, and every E0544 cell lies within 0.1875 of the law. The cause of E0544's `fmt_rate.json` bf16 mismatch is NOT-EVALUATED (bounded at ≤ 0.18). | CONFIRMED |
| 5 | Block scale factors are free in SS [E0544; wiki §5] | qs/o2/o4 = q/h at every shared (M,N) (`gen/res_fmt_ss.json`) | CONFIRMED |
| 6 | Floors 46.08 [E0391, E0536], 47.31/47.4 [R5], 55.75 [E0538], "~46 cy" | Address-free floors are 23 (M64) and 39 (M128) | REFUTED as a hardware cost (ELECT envelope plus loop) |
| 7 | "2 accumulator columns/cy" [E0391] | N/2 binds from N ≥ 64 at M64 and from N ≥ 128 at M128 | CONFIRMED |
| 8 | 4096 MAC/SM/cy at M128 N ≥ 128 [E0539] | M128 N128 = 64 cy | CONFIRMED |
| 9 | bf16 N16 should use HMMA; tcgen05 from N32 [E0539; wiki §3] | SS M128 N16/N24 = 840/1260 MAC/SM/cy; M64 = 712/1069 (N24 = 39 / 23 cy; M128 N24 is h_ss bf16 in `gen/res_fmt_ss.json`, M64 N24 in `gen/res_bf16_ss.json`). TS or A_KEEP at N16 = 9 cy = 3641 (`gen/res_fmt_ts.json`, `gen/res_mm2_coll.json`). | REFINED: the SS crossover lies between N16 and N24 at both M |
| 10 | Crossover N≈24 (M128), N≈47 (M64) [E0534]; M128 N16–32, M64 N32–64 [E0536] | M64: 712 at N16, 1069 at N24 | M64 REFUTED; M128 REFINED |
| 11 | R5 kind::f16 M128 47.31/48.72/64.56/128.50 (N32/64/128/256); mxf4nvf4 47.49…128.68; M64 N32 47.31, N256 128.43 [C:R5] | R5 sits +0.43 to +0.72 above E0590 at N ≥ 64, +7.31 to +8.49 at M128 N ≤ 32, and +23.31 at M64 N32 | REFINED: agrees to ≤ 0.72 at N ≥ 64; inflated by a floor below that |
| 12 | mxf4nvf4 M128 N8 is legal [R5] | o4_ss = 39 cy and o4_ts = 12 cy, bad 0 (`gen/res_fmt_ss.json`, `gen/res_fmt_ts.json`) | CONFIRMED |
| 13 | A second CTA gives +22%: 77.83 cy each at N32 and 251.9 at N256, i.e. 38.9 and 126.0 per SM. The floor belongs to the SM, not the issuing thread [R5; digest #10]. | With 1/2/4 issuing warps, per-SM cy is unchanged in 47/47 cells: M128 N32 40, M64 N16 23, TS N8 8 (`gen/res_mm2_multi.json`). B300 behaves the same (`x_b300/res_mm2_multi103.json`). Round 3 ran 2 CTAs/SM (`x_misc2/res_two.json`: 296 CTAs, windows overlapping on 148/148 SMs, bad 0, 0 timeouts). Per-SM cy equals the 1-CTA law: SS M128 N16/64/128/256 = 39.007/47.998/64.003/128.001 (per CTA 78.01/96.00/128.01/256.00); SS M64 N64/256 = 32.049/127.995; TS M128 N16/64/128 = 9.196/32.168/64.004. The TS N16 excess comes from the non-overlapping 32-MMA rung (`wf/gpu3_misc2_reviewed.md` §4). A second CTA adds no per-SM throughput with unrolled inline-SASS issue. R5's 126.0 per SM at N256 is not reproduced (128.001). R5's per-SM values are 1.1 and 2.0 below 40 and 128. R5's +22% compares its own 1-CTA 47.31 at N32 (row 11), which is 7.31 above E0590's 40, with its 2-CTA 38.9 per SM. R5's kernel was not re-run. | REFINED: the floor is per SM, now CONFIRMED with 2 CTAs/SM. R5's +22% for its own kernel is NOT-EVALUATED. |
| 14 | A dependent chain costs the same as independent streams; rotating accumulators do nothing [E0544; E0538/E0539/E0542; wiki §1 r3] | One D gives the same per-SM rate as per-issuer D regions at `dt+w·N` (`gen/res_mm2_multi.json`) | CONFIRMED |
| 15 | D→D latency bounded at ≤ 55.75 / 46.08 / 23 / 19 [E0538, E0539, E0542] | h_ts N8 chains into one D at 8.0 cy (`gen/res_fmt_ts.json`). This is an issue interval, so D→D ≤ 8. | REFINED (≤ 8) |
| 16 | TS = `max(floor, N/2)`, floor 8.93 / 9.07, same at M64 and M128 [E0548; wiki §3b] | Piecewise law: N8 → 8, N16 → 9, otherwise N/2, fits 74/74 dense TS cells. Block-scaled TS has a floor of 12 (N ≤ 24), fitting 26/26 (`gen/res_fmt_ts.json`). `max(9, N/2)` with floor 12 for block-scaled misses 5/100 (the five unscaled N8 cells, at 8.0); a literal `max(9, N/2)` for all kinds misses 9/100 (those 5 plus block-scaled N8/N16 at 12). M-independence holds (no cy differs between M64 and M128). Round 3 (`x_misc2/res_item2.json`): the piecewise law holds at every multiple of 8 from 8 to 256, including N%16 == 8. It fits bf16 M128 32/32, bf16 M64 32/32 (identical to M128), e4m3 M128 32/32 and s8 M128 18/18 legal cells; nvf4 = max(12, N/2) in 32/32. | REFINED |
| 17 | TS table: bf16 8.93/15.82/31.92/63.89; fp8 9.07/16.00; MXFP8 12.11/16.06; NVFP4 11.89/15.94/64.00 [E0548] | 9/16/32/64; 9/16; 12/16; 12/16/64 (Δ ≤ 0.19) | CONFIRMED |
| 18 | Scaled TS costs a flat ~3 cy [E0548; wiki §3b] | Floor of 12 at N ≤ 24, i.e. +4/+3/0 over unscaled at N8/16/24; 0 extra at N ≥ 32 | REFINED |
| 19 | TS is 4.37× SS (bf16 M128 N16) and 2.58× SS (M64 N16) [E0548] | 39/9 = 4.33×; 23/9 = 2.56× | CONFIRMED |
| 20 | NVFP4 reaches 16384 MAC/SM/cy at N32 [E0548; wiki §3b] | o4_ts N32 = 16 cy | CONFIRMED |
| 21 | The narrow-N SS floor is the A fetch [E0548 H1] | SS with A_KEEP equals the TS law in 9/9 cells (8/9/16/32/64 at N8/16/32/64/128). A_REUSE without a prior A_KEEP costs the same as plain SS (`gen/res_mm2_coll.json`). On B300, A_KEEP removes the SS K=96 penalty (`x_b300/res_mm2_coll103.json`). | CONFIRMED |
| 22 | TS N must be a multiple of 16 at M128 (CUTLASS) [wiki §3b] | h_ts M128 N8/N24 = 8/12 cy and o4_ts = 12/12 cy, bad 0. SS M128 N8/24/40 bad 0 (`gen/res_fmt_ts.json`, `gen/res_fmt_ss.json`). Round 3 (`x_misc2/res_item2.json`, `x_misc2/res_item2b.json`):<br>- bf16, e4m3 and nvf4 TS M128 run at every multiple of 8 (32/32 each, bad 0); mxf8 and tf32 TS run at N56/248.<br>- kind::i8 traps 715 at every N%16 == 8 with N ≥ 40 tried: i_ts s8 M128 N40–248 (14/14); i_ts s8 M64 and i_ss s8 M64 at N40/56/248; i_ss s8 M128 at N40/56/72/248; u8 SS and TS M128 at N40/248.<br>- i_ts s8 M128 N8/N24 run (8/12 cy). | REFUTED for every non-i8 kind tested. For kind::i8 at N ≥ 40 the multiple-of-16 rule holds (SS and TS, M64 and M128); N8 and N24 are the exceptions. |
| 23 | .ws needs N ≥ 64 [E0549 via FlashMLA] | Dense: N16/32/96 → 715, 9/9 (`gen/res_fmt_ws.json`); N64/128/256 run at M32/64/128. Sparse .ws N256 → 715 at M32/64/128 (`gen/res_sp_wsiso.json`). .2CTA.WS → 715 at M32–128 (`x_cg2b/res_legal_ws.json`) and M256 (`x_cg2b/res_wsctl.json`). Round 3 adds 715 at:<br>- bf16 hws_ss N72/80/112/144/192/224 at M32/64/128 (18/18; `x_misc2/res_item2.json`);<br>- bf16 hws_ts M128 N80/192 (`x_misc2/res_item2.json`);<br>- qws_ss e4m3 and iws_ss s8 at N16/32/96, M32/64/128 (18/18; `x_misc2/res_item2.json`).<br>qws_ts/iws_ts run at N64/128/256 (M32/64/128, bad 0) and trap at M128 N32 (`x_misc2/res_b3.json`). | REFINED: the legal set among the N tried is {64, 128, 256} dense and {64, 128} sparse. "Only these" is NOT-EVALUATED at the 20 multiples of 8 never tried. |
| 24 | .ws TS 27.72 / 44.47 (M64 N64/128) and 42.00 / 73.28 (M128); the sign flips with M [E0549] | hws_ts = 28/44/42/74 (Δ ≤ 0.72), bad 0 at HEAD (`gen/res_fmt_ws.json`). Ratios to plain TS: 0.875 / 0.69 / 1.31 / 1.16. | CONFIRMED (the M64 caveat in `wf/ana_prior_verified.md` is lifted) |

### 7.2 cta_group::2

The evidence here is the gated grid (`x_cg2b/laws_cg2b.json`, `wf/gpu2_cg2b_reviewed.md`) unless a row names another file.

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 25 | c1 cells: M128 N16/32/64/128 = 18.883/21.227/24.953/32.148, and c4 = 19/21/25/32.242. M256 = 39.000/39.156/43.070/64.000, with c4 42.695 at N64 [E0542; wiki §3] | M128: 19/21/25/32; M256: 39/39/43/64. Δ ≤ 0.23 (c1), ≤ 0.31 (c4). | CONFIRMED |
| 26 | "rows = rows one CTA holds", so M256 = 39 [E0542; wiki §1 r7]; the E0542 erratum says this is not general | 2C M256 equals 1C M128 only at N16 and N ≥ 128. At N32–112 it is cheaper: 39/41/43/45.337/49.33/56 against 40/44/48/52/56/60 (`gen/res_bf16_ss.json`), a 1.026–1.147× ratio | Erratum CONFIRMED; rule 7 REFUTED as general |
| 27 | Gain at 64 rows/CTA is 1.13–1.99× [E0542 erratum]; the wiki says 1.2–2.0× [wiki §1 r8] | 2C M128 against 1C M64: 1.211/1.143/1.280/2.000 at N16/32/64/128; 1.143–2.000 over N16–256; 4096 vs 2048 MAC/SM/cy at N ≥ 128 | CONFIRMED |
| 28 | At 128 rows/CTA the pair "matches cta_group::1 per SM and buys only issue slots" [wiki §1 r8] | 1.026–1.147× faster at N32–112 (row 26); equal at N16 and N ≥ 128 | REFINED |
| 29 | M ∈ {128, 256}, N a multiple of 16 in [16, 256]; M64 and N8 invalid; "the driver refuses" [E0542; wiki §1 r9] | All 16 multiples of 16 are legal for SS bf16/nvf4 and TS bf16/nvf4. N % 16 = 8 gives 715: SS N40/56 (`x_cg2b/legal_n.log`), TS N8/24 (`x_cg2b/legal_ts.log`), SS N8/24 (old run only, `gen/res_cg2.json`). M64 gives 715 (`x_cg2b/res_legal_m64.json`). N72–248 with N % 16 = 8 untested. | CONFIRMED, as a hardware trap |
| 30 | cg2 TS bf16: M128 14.10/18.12/32.42/64.11, M256 15.88/32.10/64.06/127.97; nvf4 M256 N128 64.68 [E0548] | 14/18/32/64 and 16/32/64/128 (Δ ≤ 0.68). TS laws: M256 = max(12, N/2) and M128 = max(13, 10+N/8, N/4), which fit 64/64 bf16/nvf4 plus 48/48 e4m3/s8/mxf8/mxf4 cells. | CONFIRMED |
| 31 | cg2 TS never beats cg1 per SM [E0548; wiki §3b] | Against the best cg1 (TS M128): 2C M256 N16 = 12 cy = 2731 vs 3641; equal from N32. 2C M128 TS beats 1C M64 TS by 1.14–2.0× at N32–128, and loses at N16 (13 vs 9). | CONFIRMED (scope: against the best cg1) |
| 32 | cg2 TS needs N ≥ 32 and a multiple of 32 (CUTLASS); "unavailable at N = 16" [E0548; wiki §3b] | TS N16 runs (M128 13, M256 12); N48/80/… run, all gated; only N8/24 give 715 | REFUTED |

### 7.3 Sparse

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 33 | Sparse f8f6f4 M128 N64/128/256 = 66.9/96.2/160.2 cy/iter [D:wiki103, B300] | B200 e4m3 sparse = 64/96/160 (`gen/res_sp_ss.json`). Sparse SS = `max(F_M, M/4 + N/2)` fits 65/65 cells, i.e. the dense law with the B term doubled. Sparse TS: N8 → 9, N16 → 10, otherwise N/2; block-scaled max(12, N/2); 59/59 (`gen/res_sp_ts.json`). B300 sparse mxf4/nvf4 M128 N64 = 64 SS / 32 TS, the same as B200 (`x_b300/res_sp103_B300.json`, `x_b300/res_sp103_B200.json`); these cells are ungated (`bad` = 635655159660 on both GPUs is not a mismatch count). B300 f8f6f4 sparse was not run. | REFINED: N64 is 2.9 lower; N128/N256 within 0.2 on B200 |
| 34 | idesc bit 2 = sparsity [D:wiki103] | Bit 2 changes cost (bf16 M128 N64 48 → 64; M64 N64 32 → 48). The output equals a 2:4 gather: 36/36 cells and 389,120 values exact (`x_sparse/expVAL.json`). | CONFIRMED |
| 35 | idesc [0,2) = sparse_id2 (CUTLASS) [digest §3] | 16-bit kinds: selector 1 reads metadata column meta+1; selectors 2/3 → 715. 8-bit and fp4 kinds: only selector 0 is legal; 1–3 → 715 (`x_sparse/expSEL.json`, 52 cells). | REFINED |

### 7.4 Latency and commit

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 36 | SS ≈ 113 + N/2 at M128, from two points 129/177 [E0544; wiki §4] | `single_done` = 104 + N/2 (M128) and 88 + N/2 (M64) in 48/48 bf16 cells (`gen/res_bf16_ss.json`). The first-run cubin gives 105/89 (`gen/run1/res_bf16_ss.json`), so the value is build-dependent by ±1. M128 intercepts by kind, with 0 misses (`gen/res_fmt_ss.json`): f16/tf32/bf16 104, f8f6f4 101, s8/u8 107, block-scaled 102. B300 is identical on the 9 sampled M128 SS cells (bf16 N16/64/256, e4m3/nvf4/mxf4 N64/256; `x_b300/res_val_B300.json`). | REFINED: slope CONFIRMED, intercept 9 lower |
| 37 | SS latency is flat in M [E0544, E0549] | +16 cy at M128 for every kind that has M64 cells | REFUTED |
| 38 | TS = 81 + N/2; NVFP4 +3; TS 32 cy shorter than SS [E0549; wiki §4] | Round 3 measured `single_done` at N = 8–256 in steps of 8 (`x_misc2/res_item2.json`).<br>**Step laws** (M64 = M128):<br>- bf16/tf32: 78 for N ≤ 24, else 70 + N/2.<br>- e4m3: 77, else 69 + N/2.<br>- s8: 84, else 75 + N/2.<br>- Block-scaled (mxf8/mxf4/nvf4): 77 for N ≤ 16, 72 + N/2 for N24–128, 74 + N/2 for N ≥ 136.<br>They fit 150/150 round-3 cells (146 in `x_misc2/res_item2.json` plus the 4 mxf8/tf32 TS cells in `x_misc2/res_item2b.json`) and 100/100 `gen/res_fmt_ts.json` cells (re-derived).<br>**The ⌊N/16⌋ alternative is REFUTED.** `max(F, a + 8⌊N/16⌋)` misses 28/28 bf16/e4m3 M128 and 14/14 bf16 M64 cells at N%16 == 8 with N ≥ 40; for example bf16 N40 = 90, not 86.<br>**Offsets to bf16:** e4m3 −1; s8 +6 (N ≤ 24) and +5 (N ≥ 32); nvf4 −1 (N8/16), +6 (N24), +2 (N32–128), +4 (N ≥ 136).<br>**SS − TS** = 34 (M128) and 18 (M64) at N16 and N ≥ 32. At N8/N24 it is 30/38 (M128) and 14/22 (M64) (`gen/res_fmt_ts.json`, `gen/res_bf16_ss.json`, `gen/res_fmt_ss.json`). | REFINED |
| 39 | The A fetch is an M-independent first-byte latency of 32 cy [E0549 interpretation; wiki §4] | SS − TS depends on M (18 at M64 vs 34 at M128); TS latency itself is M-independent | REFUTED |
| 40 | Column 0 becomes visible in (109, 150] [E0544] | **Readback frame** (`gen/res_mm2_lat.json`): bf16 M128 SS column 0 exits at 3 polls at every N (fv 159–160, P = 52 cy), i.e. it is visible within ≈ (107, 159].<br>**Round-3 timestamped probe** (`x_misc2/an_lat4b.json`):<br>- bf16 M128 SS column 0 is first visible in (32, 44] cy after the t0 CS2R at N256, and in (36, 44] at N64.<br>- That is the poll-timestamp frame; add 14 for the LDTM-issue frame. The LDTM issue → sample offset is NOT-EVALUATED.<br>- The column law V(c) = a + c/2 has a ∈ (41, 42] in the poll frame and (55, 56] in the LDTM-issue frame.<br>E0544's frame is not recorded here, so a direct comparison with (109, 150] is NOT-EVALUATED. | CONFIRMED (not sharper) in the readback frame only |
| 41 | `tcgen05.ld` does not wait for an in-flight MMA [E0038 law 4; E0544] | polls ≥ 2 in all 72 cells (`gen/res_mm2_lat.json`). Assuming completion→observation κ ≤ 46, column 0 is readable ≥ 60 cy before an M64 SS N256 MMA completes (`wf/ana_latency_verified.md` §4). Round 3 (`x_misc2/an_lat4b.json`, `x_misc2/res_lat4.json`): column 0 of an SS M128 N256 MMA is LDTM-visible ≤ 44 cy after t0 (poll frame). The same MMA's commit-observed completion is 222 cy. Columns appear progressively at 2 per cy, with c255 in (160, 172]. | CONFIRMED, now directly and without the κ ≤ 46 assumption |
| 42 | Cold MMA + commit + wait ≈ 1612 [E0038]; drain 1209/1525/1541 [E0391]; commit + wait 1284 cy/MMA [E0538]; commit 1163 [E0544 tcg_bar] | A single MMA + commit + wait takes 92–232 cy (`gen/res_bf16_ss.json` `single_done`), and 139 in cbt mode 4 (`gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`) | REFUTED as a hardware cost (envelope; rec #77) |
| 43 | A commit arrives once per lane, 32 times per warp [E0038 law 3] | One UTCBAR gives one arrival. An empty commit completes a count-1 barrier in 57 cy (mode 0). A count-2 barrier needs two UTCBARs: completion at 230 cy in `cnt2_double`; one UTCBAR leaves it incomplete through 64 TRYWAITs (`x_alloc/res_al2_cm_B2.json`). | REFUTED as a hardware law (the 32× is the ptxas ELECT envelope, which was not re-run) |
| 44 | A count-1 mbarrier with a 32-arrival commit "churns phase and hangs" [E0038 instrument] | MMA; UTCBAR [bar]; UTCBAR [bar] on a count-1 barrier hangs (`x_alloc` `M128N256_samebar`; cbt modes 2/13). This fits two phase advances plus parity aliasing; the mechanism is inferred. | CONFIRMED (mechanism inferred) |
| 45 | An elected commit is free: 0/1/2 commits leave an 11-cy window [E0544; wiki §1 r2, §4] | UTCBAR issue t2−t1 = 2 cy, including the CS2R. Commits interleaved with MMAs leave the slopes 128/48/32 unchanged (`x_alloc/res_al2_cm_B2.json`). | CONFIRMED for the UTCBAR itself (the PTX ELECT wrapper was not timed); `wf/ana_prior_verified.md` row 38 said NOT-EVALUATED |
| 46 | Back-to-back UTCBARs all arrive (`cmt.json`: 33 commits complete a count-33 barrier) [E0544] | Every UTCBAR arrives once. Two empty commits arrive at 49/95 cy (mode 6). A second commit to another barrier arrives 45 cy after the first (mode 9: 139 → 184). `x_alloc`: a commit with no new MMA since the last waited commit (`dedup`) arrives ≤ 61–62 cy after issue, and a first commit with no prior MMA (`first_commit`) also arrives, on all SMs (`x_alloc/res_al2_cm_B2.json`). | CONFIRMED; row 39 of `wf/ana_prior_verified.md` said NOT-DETERMINED |
| 47 | commit→flip = 50 cy with an elected commit (`tcg_bar1`) [E0544] | t2−t1 = 46 in 62/72 commit-latency-limited lat cells (`gen/res_mm2_lat.json`). Empty commit 57 (mode 0). A commit after a completed MMA's wait arrives 46 cy later (mode 1: 139 → 185). ≤ 61–62 in the `x_alloc` dedup cell. | REFINED: 46–62 depending on the instrument |
| 48 | A commit is free only with nothing outstanding; 61.75 cy in a loop; a ~200-cy drain; commit portion 31/243/275 at T28/48/56; "commit retires ALL prior tcgen05 work" [E0549–E0554; rec #81, #87; wiki §3b] | Arrival is observed at t0 + T1 + (k−1)·MMA_cy, exact at 24/24 points (k = 1/2/3/4/8/16/32/64 × 3 shapes; `wf/gpu_alloc_reviewed.md` counts 21). T1 = 223/127/111 for M128N256 / M128N64 / M64N64, each `single_done` − 9. UTCBAR stalls at issue for 10–106 cy only when the tcgen05 queue is backed up (`x_alloc/res_al2_cm_B2.json`). | Mechanism CONFIRMED; loop values NOT-EVALUATED |
| 49 | Commit window grows from 4 commits: 16/32/116/180 cy at 4/8/16/32 [E0544] | A back-to-back UTCBAR loop runs at 5.19 cy/op including its loop tail; the per-UTCBAR cost is not isolated (`x_alloc/res_al2_cm_B2.json`). E0544's 16 → 32 marginal of 4.0 cy/commit is consistent with that. | NOT-EVALUATED (consistent bound) |
| 50 | MMA issue costs 21 cy [E0544; wiki §4] | No E0590 cell isolates it | NOT-EVALUATED |

### 7.5 TMEM load/store

Evidence: `gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json` (v2), `x_main/NOTES.md`, `wf/ana_tmem_verified.md`; round 3 in `x_tmcp2/` (`wf/gpu3_tmcp2_reviewed.md`).

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 51 | `tcgen05.ld` round trip ~142–150 cy [E0038, E0390] | LD 32x32b x1 followed by a dependent IADD3 = 19 cy (nw 4) in the tc5_tm3 window. The law is max(19, 18 + U/2): x16 26, x32 34, x128 82. Round 3 isolates the LDTM issue → dependent-issue latency as max(11, 10 + U/2), 11 at x1; the other 8 cy are in-window harness overhead (§5.2a). B300: x1 19, x32 34 (`x_b300/res_tm_B300.json`). | REFUTED |
| 52 | ld + wait::ld = 2 cy [E0544; wiki §4] | 19 cy (row 51). LDTM → consume is 12 cy, 14 cy total (`x_alloc/res_al2_cm_B2.json` `M128N256_waits`). | REFUTED |
| 53 | STTM x8/16/32 = 4.66/8.91/17.34 cy, 880/920/945 B/cy [E0549; wiki §3b] | 4/8/16 cy/op at nw 4, i.e. 1024 B/cy/SM (the prior is 86/90/92% of it). Ceilings: 1024 (32x32b), 512 (16x64b/16x128b/one 16x32bx2 half-op), 256 (16x256b). | REFINED |
| 54 | An A tile crosses into TMEM in < 5 cy [E0549] | STTM x8 at nw 4 = 4.0 cy | CONFIRMED |
| 55 | Single warp: ld 1.75 / st 4.9 cy per 1 KB x8 op [E0390] | B200 nw = 1, round 3 (`x_tmcp2/res_tl.json`, 16 CTAs). A lone warp runs 32x32b.x8 at LD 7.0 cy/op and ST 4.0 cy/op. The LD value is L/k with 2 register sets and L = 14, the LDTM issue → dependent-issue latency (`x_tmcp2/lat_decomp.json`). nw 4 with one warp per sub-partition gives the same 7.0/4.0. One warp cannot exceed 256 B/cy: x32 nw1 gives LD and ST 16.000 cy/op, i.e. a floor of 4.0 cy per x8 op. So 1.75 cy (about 585 B/cy) is not reachable by one warp. Why E0390 measured it is NOT-EVALUATED. | REFUTED (ld); REFINED (st: 4.0, not 4.9) |
| 56 | TMEM ld ceiling ~53 B/cy/warp [D:wiki103, B300] | B200: LD x8 nw4 146 and x32 nw4 256 B/cy/warp. B300: x32 nw4 = 1024 B/cy/SM = 256 B/cy/warp (`x_b300/res_tm_B300.json`). | REFUTED on B200 and B300 |
| 57 | B300 ld 236 → 302 and st 311 → 411 window ladders [E0390] | Not the same quantity. B300 = B200 in 19/24 TMEM fields; the 5 misses are nw16 cells, each ≤ 2 cy (`x_b300/compare_b300_b200.json`). | NOT-EVALUATED (B300 ≡ B200 holds on the measured cells) |
| 58 | M64 D sits in lanes 0–15 of each 32-lane slice [E0038, E0391] | D occupies lanes with L % 32 < 16. The full SS map is lane = 32·(m//16) + m%16 (`x_desc2/exp3_result.json`). | CONFIRMED |
| 59 | 32x128b.warpx4 puts 512 B into 4 columns [E0544] | Replicated ×4 to lanes r, r+32, r+64, r+96; columns 0–3; 8 cy/copy (`gen/res_cp.json`, `x_utccp/res_cp1b.json`) | CONFIRMED |
| 60 | An A tile is 8 TMEM columns for every kind [E0548; wiki §3b] | bf16 column a+k//2 (`wf/semur_idesc_verified.md` §5); tf32 a+k; e4m3/u8 a+k//4; fp6 one element per byte; f8f6f4-e2m1 and mxf8f6f4-e2m1 one element per byte, decoded as E2M3 from the low 6 bits (`x_desc2/exp5_fp4ts_result.json`); mxf4/nvf4 8 nibbles per column (`x_desc2/exp5_result.json`). B300 K=96 TS A occupies 12 columns (`wf/gpu_b300_reviewed.md` §3). | CONFIRMED (K=96 extends it) |
| 61 | TMEM address = (lane<<16) \| column [R1] | The D column must be even (+1/+3 → 716). Lane offsets 1–15 → 716. +16 is honoured only at M64, where it shifts rows by 16 (+48 acts as +16); +16/+48 trap at M128. +32 (`gen/sem2_result.json`, row 0 and lane span only) and +64/+96/+128/+256/+32768 are ignored for SS D; +32 is also ignored on .ws D. Lane +16 traps on .ws D at M32/64/128 (`x_desc2/exp3_result.json`, `x_desc2/exp8_result.json`; `wf/gpu2_desc2_reviewed.md` §7). | REFINED |
| 61a | A warp cannot reach another warp's TMEM lane quadrant [E0549; wiki §3b register path] | Round 3 used 1 CTA of 4 warps, each at its own quadrant base (`x_tmcp2/t2_sv.cu`).<br>**Offsets that are ignored.** On LDTM/STTM these lane offsets have no effect, and the data stay in the warp's own quadrant (0 mismatches and 0 unexpected writes against a unique-per-(lane, column) fill):<br>- +32/+64 in the address register, on 32x32b and 16x64b (`x_tmcp2/res_sv_align.json`);<br>- the immediates ±32 lanes and 0x80000000, on 32x32b.x1 (`x_tmcp2/res_sv_edit.json`).<br>**Offsets that trap 716:**<br>- lane +1 on every form tried (32x32b and 16x64b, plus the ±1 immediate);<br>- +8 on 16x64b/16x128b;<br>- +16 on 32x32b.<br>**+16 on a 16-lane form** (16x64b, 16x128b, 16x256b, 16x32bx2 halves) selects lanes 16–31 of the same quadrant (`x_tmcp2/res_sv_align.json`, `x_tmcp2/res_sv_align2.json`).<br>This covers the register path only. UTCCP and MMA issued by one warp write all 128 lanes (§5.8). | CONFIRMED (register path, address-field routes tested) |

### 7.6 UTCCP and the allocator

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 62 | A 128x256b copy takes ≈ 64 cy [E0548; wiki §3b] | 64.000 cy/copy, single 112 cy. Rate is the same over 12 LBO/SBO/swizzle geometries (`x_utccp/res_cp_t2.json`, `gen/res_cp.json`). Other shapes: 128x128b 32, 64x128b 16, 32x128b_x4 8, 4x256b 6.625. u4/u6 decompression is also 64 (`gen/res_cp.json`). B300 128x256b (64 / 112) and 128x128b (32 / 77) are identical (`x_b300/res_cp_B300.json`); other shapes were not run on B300. | CONFIRMED |
| 63 | Refill excess × e ≈ 64 (68.1/60.1/64.0/64.1) [E0548] | Consistent with 64 (row 62) | CONFIRMED |
| 64 | The MMA does not interlock with a `tcgen05.cp` writing A; N16 refill cells were refused with acc = K × e [E0548; wiki §3b] | Back-to-back SASS: TS-A and SFA operand reads wait for the copy in 45/45 cells. For example, TS N8 completes at 149 cy when the copy feeds A, against 112 cy when it feeds D. What is unordered is the accumulator: a TS-form MMA's D after a copy into D races in 32/36 cells (15/18 ord2, 5/6 ord3, 9/9 ord5, 3/3 ord6), and commit + wait orders it (`x_utccp/res_ord1_cls.json`, `x_utccp/sum_ord2.txt`, `x_utccp/sum_ord3.txt`, `x_utccp/res_ord5.json`, `x_utccp/res_ord6.json`). SS-form MMAs saw the copy in every cell. | REFUTED for the A operand at SASS level; the cause of E0548's compiled-PTX failure is NOT-EVALUATED |
| 65 | The A-staging copy carries the ptxas ELECT envelope [E0548] | Compiled PTX costs ≈ 49.6 cy per `tcgen05.cp` per warp, from the ELECT wrapper (`x_utccp/dis_mi.json`) | CONFIRMED |
| 66 | alloc#1 cold / dealloc / alloc#2 / relinquish = 283/205/216/73 cy (B200) and 295/205/216/73 (B300) [E0390] | B200 PTX-level: alloc::1 216 cy (any N 32–512); a second alloc 203–204; dealloc 180–181; relinquish ≈ 15 cy of issue. FIND_AND_SET.ALIGN latency 39 cy (`x_alloc/an_ptx4.json`, `x_alloc/res_ptx5.json`, `x_alloc/res_al2_ops_B.json`). B300 was not run. | REFINED (B200); NOT-EVALUATED (B300) |
| 67 | Alloc cost does not depend on ncols; one CTA can take 512 [E0390] | 216 cy for 32–512 columns. FSA takes 39 cy for 32–512, on success or failure. | CONFIRMED |
| 68 | Alloc bookkeeping in smem from 0x40: mbarrier +0x8, masks +0x14/+0x18, flag +0x1c [digest §3] | Guardrail ATOMS.OR at 0x54/0x58; cg2 hand-off mbarrier at 0x48; relinquish does STS.U8 [0x5c] (`x_alloc/donor_dis.txt`) | CONFIRMED |
| 69 | relinquish → UTCATOMSWS.AND [wiki103]; dealloc = UTCATOMSWS.AND [E0038] | relinquish = `UVIRTCOUNT.DEALLOC.SMPOOL 0x80` + STS.U8; dealloc = `UTCATOMSWS.AND URZ, ~mask` (`x_alloc/donor_dis.txt`) | wiki103 REFUTED; E0038 CONFIRMED |
| 70 | Legal immediate ncols {32,…,512}; a register count is unchecked [digest §3] | At SASS level, non-ALIGN FIND_AND_SET accepts n = 3/5 and packs unaligned; `.ALIGN` with n = 0 → 715 (`x_alloc/res_al2_ops_B.json`) | REFINED |
| 70a | Scale tiles are staged by `32x128b.warpx4` from UNSWIZZLED smem [wiki §5 trap 3; digest §6] | UTCCP honours 128B/64B/32B swizzle (layouts 2/4/6) on all 6 shapes, 32x128b.warpx4 included; layout 1 (128B with 32-B base) → 715 on all shapes (`x_utccp/res_cp1b.json`; `wf/gpu_utccp_reviewed.md` Q2) | REFINED: unswizzled is not required |

### 7.7 Legality, faults, descriptors, block scale

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 71 | An invalid descriptor hangs forever, with no fault [E0038 law 2; wiki §1 r10; wiki §5 "four traps"] | Every invalid field tested trapped. 715: illegal M/N, c_format, saturate, i8 negate (negate is honoured on bf16 and block-scaled kinds), sf_id, format codes, swizzle 3/5/7, block-scaled M ≠ 128, WS N16/32/96, cg2 N % 16 = 8 or M64, sparse selector. 716: misaligned TMEM lane/column, odd SF column, odd sparse-metadata column (257), mode-1 swizzle with 16-B alignment. 700: TMEM footprint past column 511 (UTCCP, UTCSHIFT, SF; MMA D at 480–543, where crossing 512 is not separated from start ≥ 480) and an smem start beyond the allocation. Counts: `x_blockscale` 715×77 / 716×30 / 700×17; `x_desc2` 716×68 / 715×6 / 700×3; `x_sparse` and `x_cg2b` show 715/716 only; `gen/` shows 715 plus 701 register-limit launch failures (nw16 TMEM cells, a harness limit). B300 traps too (`x_b300/res_extra_B300.json`). The hangs E0590 did see were: two arrivals on a count-1 barrier; an alloc that cannot fit (software NANOSLEEP loop); UTCBAR.MULTICAST outside a cluster (bit-31 run); long concurrent 1C + 2C streams; and one `x_alloc` commit run that timed out at 15 s with cause unknown (`x_alloc/res_al2_cm_B_try1_timeout.json`). | REFUTED (B200, B300) |
| 72 | f16 M64 N8 (idesc 0x04020010) is invalid and hangs [E0038 law 2] | Runs at 23 cy with bad 0 (`gen/res_fmt_ss.json` h_ss f16 M64 N8). tf32/e4m3/s8/u8/bf16 M64 N8 also run at 23. Smem-desc version 0 works (sem2 M128 N64; `x_desc2/exp4_result.json`), so the version bits are an unlikely cause; version 0 was not run at M64 N8. | REFUTED; E0038's hang cause NOT-EVALUATED |
| 73 | E0038's i8 idesc 0x04020020 is labelled N16 but decodes to N8 [digest] | u8 M64 N8 runs at 23 cy, bad 0 | Legal shape; which of label or value was the typo is NOT-EVALUATED |
| 74 | Block-scaled kinds need M = 128 [E0544; wiki §5 trap 4] | M32/64/256 at 1C → 715 (`x_blockscale/exp4.log`; 6/6 M64 cells in `gen/res_fmt_ss.json`). B300 M64 → 715. | CONFIRMED |
| 75 | E2M1 = 1 under mxf4/nvf4 and 5 under f8f6f4 [E0544; wiki §5 trap 2] | Confirmed. Also: 4X code 0 = sign-magnitude int4, codes 1–7 read as E2M1 (2–7 tested with ue4m3 only) (`x_blockscale/exp10.log`); 2X with any code ≠ 1 → 715 (`x_blockscale/exp8.log`) | CONFIRMED |
| 76 | Bit 23 = scale format [E0544] | Confirmed. bit23 = 0 on 1X/2X → 715; 4X accepts both values (`x_blockscale/exp3.log`, `x_blockscale/exp8.log`) | CONFIRMED |
| 77 | Bits [4,6) are b_sf_id, so a usual cfmt = 1 there picks the wrong scale byte [E0544; wiki §5 trap 1] | 1X: sf_id 0–3 select byte sf_id. 2X: sf_id ∈ {0, 2} only; 1/3 → 715. 4X: sf_id 0 only; 1–3 → 715 (`x_blockscale/an1_exp1.log`). | REFINED: wrong byte for mxf8, a trap for mxf4/nvf4 |
| 78 | Bits [29,31) = a_sf_id [E0544] | Selects byte a_sf_id of the SFA word, 128/128 rows (mxf8; `wf/semur_idesc_verified.md` §2) | CONFIRMED (mxf8) |
| 79 | SFB needs ≥ 2-column alignment or the MMA misreads it [E0544] | An odd SF column → 716. Offsets +2/+4/+8 are used as given (`x_blockscale/an2_addr.json`). B300 column 383 → 716. | REFINED: it traps rather than misreading |
| 80 | A 128-row SF tile needs 4 TMEM columns [wiki §5 trap 3] | SFA(m, j) = lane m, column sfa + m/32, byte j | CONFIRMED |
| 81 | f8f6f4 enums E4M3 0 / E5M2 1 / E2M3 3 / E3M2 4 / E2M1 5; F16F32 F16 0 / BF16 1 / TF32 2; CFormat F16 0 / F32 1 / S32 2 [D:wiki103; CUTLASS] | Confirmed on B200 (sem3 chunk16; F16/BF16/TF32 = 0/1/2 in `gen/kinds.py`, all gated cells pass). The 681 and 19 mismatching e4m3/e5m2 cells are RZ accumulation, ≤ 0.94 ulp (`wf/semur_numerics_verified.md` §3, `wf/semur_sdesc_verified.md`). Code 2 = E3M4 (`x_blockscale/an5c_e3m4.json`); codes 6/7 → 715. On B300 only E2M1 = 5 (f8f6f4) and = 1 (mxf4/nvf4) were exercised. | CONFIRMED (B200) |
| 82 | Bit 31 (K=96) is a no-op on f8f6f4 [D:wiki103, B300] | On B300, mxf8f6f4, f8f6f4 e2m1 and bf16 with bit 31 run at 48 cy with K unchanged (v0 = 32/16/16 per MMA × 1445; `bad` there is not a gate) (`x_b300/res_extra_B300.json`). K=96 exists only for mxf4/nvf4 on B300: 72 cy and D = 96/MMA at M128 N64. On B200, bit 31 is ignored for all 4 block-scaled kinds (`x_blockscale/an4_ksize.json`). | CONFIRMED on B300; `wf/ana_prior_verified.md` row 60 said NOT-EVALUATED |
| 83 | Smem-desc bits "must be 0b001 / 0xB0" [R1] | Version 0–3, bit 48 and bits 52–60, set singly or as version 1 + 0xB0 jointly, give no effect and no trap (`x_desc2/exp4_result.json`, 72 cells; `wf/semur_sdesc_verified.md`) | REFUTED as a hardware requirement (not as a PTX contract) |
| 84 | SS does not need K-major A [wiki §3b] | MN-major A/B is honoured for bf16, 8-bit, mxf8 and sub-byte under swizzle modes 0/2/4/6, but gives D = 0 under mode 1 (bf16/f16/u8/e4m3). tf32 MN-major is the reverse: D = 0 under modes 0/2/4/6, honoured only under mode 1 (128B, 32-B atom). mxf4/nvf4 A MN-major → 715 (`x_desc2/exp2_result.json`, `x_desc2/exp6_result.json`, `x_desc2/exp7_result.json`, `x_desc2/exp9_result.json`, `x_desc2/exp10_result.json`; `wf/gpu2_desc2_reviewed.md` §3–4). | REFINED: holds except for fp4 block-scaled; mode-dependent for tf32 and the other kinds |
| 85 | There is no TS UTCOMMA [digest #7; R3/K4] | o2_ts/o4_ts run on B200 (`gen/res_fmt_ts.json`) and on B300 (`x_b300/res_k64_B300.json`) | REFUTED |
| 86 | `.scale_d` is "the enable-input-d immediate form" [E0549 prereg]; refused as "Unknown modifier" [R1] | The SASS immediate (bits 75–78) computes D = A·B + D_old·2^-s for s = 1..15 (`x_scaled/p1a_h_result.json`). It is separate from the accumulate predicate (bits 87–90), has no throughput cost (`x_scaled/p1c_scale_result.json`), and traps (715) on .WS (`x_scaled/p1d_ws.log`). Binary-edited, it is also applied on dense f8f6f4 and ignored on i8 and block-scaled kinds (`x_scaled/p1g_result2.json`). KernelScope accepts it only on UTCHMMA (`x_scaled/probe_accept.json`). | REFUTED (E0549 reading); REFINED (R1: accepted on UTCHMMA only) |
| 87 | The mxf4nvf4 M field is 2 bits (M/128) [R5] | (M>>4)<<24 and (M>>7)<<27 give the same word only at M128/M256, the only legal block-scaled M; at M64 they differ (0x04000000 vs 0) and the (M>>4) form traps (715), so no E0590 cell separates the two encodings | NOT-EVALUATED |

### 7.8 Encoding and UR forwarding

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 88 | The inferred 128-bit MMA map [digest §3] | 7/7 sm_100a witnesses decode correctly. Bits [79:81) = B buffer index, 84 A_KEEP, 86 A_REUSE, 81/82 B_KEEP/B_REUSE, 83 .WS, 85 .2CTA, 74 .ASHIFT, 75–78 scale immediate (`wf/ana_enc-misc-mma_verified.md`; `wf/gpu_masks_reviewed.md` R0; `wf/gpu_scaled_reviewed.md`) | CONFIRMED |
| 89 | Bit 62: .4X vs .BLOCK16 is open [digest; K4] | b62 = 0 prints .4X on sm_100a and .BLOCK16 on sm_103a; it is the same bit (`x_b300/donor/flips/omma_blk16.txt`) | REFINED (resolved) |
| 90 | Control-word layout [digest] | stall 105–108, yield 109, wbar 110–112 (illegal on MMA), rbar 113–115, wait mask 116–121 | CONFIRMED |
| 91 | All tcgen05.mma variants lower to UTCQMMA [D:wiki103] | Kind bits [72:74) are H 00 / I 01 / Q 11; O = bit 63 | REFUTED |
| 92 | UTCBAR has MULTICAST and 2CTA forms [E0542] | Combinations over bits {75, 76, 77, 85} decode. MULTICAST outside a cluster → 715 (bit-0 run) or a hang (bit-31 run, mode 15). | CONFIRMED |
| 93 | UR fields are 8 bits and URZ = 255 [E0576 Finding 2] | 8-bit UR fields; 0xff = none in [48:56) | CONFIRMED |
| 94 | UIADD3 → STTM needs a stall ≥ 8–9 [K1, sm_103a] | B200: 8 (`gen/rl_sttm.json`). B300 STTM consumer not run. | CONFIRMED (B200) |
| 95 | Uniform ALU → tensor unit = 9 [K1] | B200: UIADD3 → MMA 2; → STTM/UTCCP/LDTM 8. B300: UIADD3 → UTCHMMA 2 (`x_b300/rl_hmma_B300.json`). | REFINED |
| 96 | ptxas places R2UR → UTCHMMA/UTCQMMA/UTCOMMA/LDTM/STTM/UTCCP/UTCBAR ≥ 13 apart (sm_103a schedules) [E0572 `outputs/pairs_report.md`] | That is a compiler distance, not a silicon floor. Silicon: R2UR → MMA 6, → LDTM/STTM/UTCCP 12 on B200 (`gen/rl_*.json`); R2UR → UTCHMMA 6 on B300 (66/66 same-day, `x_b300/compare_b300_b200.json`). KernelScope's sm_103a scheduler models 13, so the B300 build needed `force`. | NOT-EVALUATED (different quantity) |
| 97 | Law Y (UR operands read late), Law M [K1] | Only RAW forwarding was measured | NOT-EVALUATED |

### 7.9 B300 (sm_103a)

Evidence is in `x_b300/` and `wf/gpu_b300_reviewed.md`. The B300 claims already covered above are rows 33, 56, 57, 66, 82 and 95.

| # | prior claim [source] | E0590 evidence | verdict |
|---|---|---|---|
| 98 | B300 ≡ B200 to ≤ 0.2%; 148 SMs [E0391] | `x_b300/compare_b300_b200.json`: same-day 11 MMA cells with 99/99 fields identical; UTCCP 12/12; R2UR 66/66; TMEM 19/24 (5 nw16 misses, ≤ 2 cy); FP4 K=64 ladder 180/180 against E0590's earlier B200 run. cg2 K=64 15/15 against `gen/res_cg2.json` (`x_b300/cg2_vs_b200.json`); LDTM-poll 12/12 (`x_b300/res_mm2_lat103.json`, `wf/gpu_b300_reviewed.md` §4). 148 SMs. Clocks were 2032 vs 1965 MHz (NVML). | CONFIRMED (in cycles) |
| 99 | B300 dense f16 M64 N16/64/128/256 and M128 N256 = 46.08/45.98/63.73/127.90/128.00; f8 M64 N16/N256 and M128 N256 = 46.18/128.04/128.10 [E0391] | M128 N256 bf16/e4m3 = 128 (Δ ≤ 0.10); bf16 M128 N16 = 39 (`x_b300/res_val_B300.json`). M64 SS was not run on B300. | M128 N256 CONFIRMED; the M64 cells NOT-EVALUATED on B300 (B200: 23/32/64/128 at N16/64/128/256) |
| 100 | B300 n1/n8 = 1589/2135, ≈ 75 cy/MMA, identical to B200 [E0038 r2] | B300 `single_done` is 112–232 cy (bf16 M128 N16–256), the same as B200 | Identity CONFIRMED; values REFUTED as a hardware cost |
| 101 | f8f6f4 M64 N8 = 64.4–65.3 cy/iter [D:wiki103, B300] | Not run on B300. B200 e4m3 M64 N8 = 23 (`gen/res_fmt_ss.json`). | NOT-EVALUATED (B300) |
| 102 | f8f6f4 M128 N256 = 128.12 (1 SM) / 128.20 (148 SMs) [D:wiki103, B300] | e4m3 M128 N256 = 128 (`x_b300/res_val_B300.json`) | CONFIRMED |
| 103 | A bad idesc traps with an illegal instruction (guardrails) [D:wiki103] | Block-scaled M64 (K=64 and K=96), sparse + bit 31, and cg2 K=96 M128 all give 715, from hand SASS with no compiler guardrail | CONFIRMED (trap) |
| 104 | `UTCOMMA.BLOCK16` → 715 at decode, even when guarded [E0576] | ptxas-emitted UTCOMMA.BLOCK16 (b62 = 0) runs: nvf4 M128 N64/N256 = 48/128 cy, bad 0 (`x_b300/tc5x_b300_2_mmawords.json`, `x_b300/res_val_B300.json`) | REFUTED; the cause of E0576's 715 is NOT-EVALUATED |
| 105 | kind::i8 / UTCIMMA is absent on sm_103a [E0038 ptxas 13.3; E0576 schema; wiki103] | The sm_103a disassembler decodes bit 72 on UTCHMMA as ILLEGAL (`x_b300/donor/flips/hmma.txt`). Silicon was not run. | CONFIRMED (toolchain); hardware NOT-EVALUATED |
| 106 | The sm_103a assembler refuses TS UTCOMMA and TS-scaled UTCQMMA; the UTCCP.T.S mis-assembly (B17) is open [digest §6] | KernelScope's sm_103a assembler reproduces 2117/2118 checked instructions of the MMA donor (`tc5x_b300_1`) bit-exactly, including SS/TS UTCOMMA(.BLOCK16); the one mismatch is the TS block-scaled UTCQMMA. TS-scaled UTCQMMA comes out with kind bits 00 and gives 715; with bits 72–73 patched to 11 it runs at 32/128 cy for N64/256, the same as B200 (`x_b300/res_qsts_fixed.json`). The cp donor (`tc5x_b300_5`): 976/976 checked instructions bit-exact, including 8 UTCCP (one per shape) (`x_b300/donor/crossval_asm.json`, `x_b300/donor/crossval_asm_cp.json`). | TS UTCOMMA and UTCCP REFUTED; TS-scaled UTCQMMA REFINED (mis-assembled, not refused) |
| 107 | Never paste B200 NVFP4 SASS into B300 (.4X vs .BLOCK16) [digest §6] | The bits are the same (b62 = 0); only the mnemonic differs. All 19 sm_103a MMA words decode with the sm_100a field map (`x_b300/donor/fieldcheck.json`). | REFINED |
| 108 | NCU-declared peaks: tensor 0.5, tc 1, tmem 4 per SM per cy [E0576] | These are NCU constants, which E0590 does not read. Measured on B200: at most 1 MMA per 8 cy per SM (h_ts N8 with 1/2/4 issuers); STTM x1 at 1 cy/op per warp at nw 4 (4 ops/cy/SM). | NOT-EVALUATED |

### 7.10 E0590's own earlier statements, superseded

| statement [where] | E0590 evidence | verdict |
|---|---|---|
| A commit with nothing outstanding is deduplicated, and waiting on it hangs [README before bf1aeff7; `HARNESS.md:42`, still present] | The old runs passed the TRYWAIT parity in bit 0, but SYNCS.PHASECHK reads it from bit 31. The bit-31 rerun shows every UTCBAR arrives once. Modes (`gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`): 0 → 57; 1 → 139/185; 6 → 49/95; 9 → 139/184. The only hangs are modes 2/13 (two arrivals on a count-1 barrier) and 15 (MULTICAST outside a cluster). `x_alloc` dedup and first_commit are ok on all SMs. | REFUTED (`HARNESS.md:42` needs the same correction) |
| ≥ 32 cy R2UR → UTCIMMA, from the scheduler table [README] | Silicon value 6 (`gen/rl_imma.json`). Round 3: KernelScope still schedules 32 cy between the idesc R2UR and UTCIMMA, against 16 before UTCHMMA. In `tc5_mm2` this moved the t0 CS2R (stall S15 vs S9) and produced the old i_ss +6 cy LDTM-poll offset (`x_misc2/dis/tc5_mm2_lat_dis.json`, sha256 only). | REFUTED |
| Single MMA = 89 + N/2 (M64), 105 + N/2 (M128) [README] | 88/104 at HEAD. 89/105 appears only in `gen/run1/`, which used another cubin. | REFINED |
| LDTM-poll first-visible ≈ 107 + 0.53·col [README] | Stale: those were poll-grid points of the old run (P = 34). The current values are 158/262 (3/5 polls, P = 52) (`gen/res_mm2_lat.json`). Round 3 (`x_misc2/an_lat4b.json`): the timestamped probe gives V(c) = a + c/2. nvf4 M128 N256 has c0 in (42, 43] and c255 in (169, 171] cy after t0 (poll frame; +14 at LDTM issue). Its fitted slope range [0.495, 0.505] excludes 0.53, as does bf16 M128 N256's [0.496, 0.509] over 10 columns. | REFUTED |
| Every cell passes a value gate [README] | False at 6452bd15 (63/323 cells had nonzero bad). True at HEAD for every 1C dense and sparse store. `gen/res_cg2.json` is still ungated. | REFINED |
| `gen/res_cg2.json` `bad` is a gate | It is the nmma sum, 74 × 1457, and nmma is off by one (`wf/ana_cg2_verified.md`) | REFUTED; superseded by `x_cg2b` |
| MMA throughput is "issue-limited" [README] | Per-SM cy is unchanged with 1/2/4 issuers in 47/47 cells (`gen/res_mm2_multi.json`) | REFUTED: it is tensor-pipe-limited |
| WS law: M64 = 16 + N/4; M128 = 48/74/138 [README] | It misses three hws_ts cells: M64 N64/128 (28/44 vs 32/48) and M128 N64 (42 vs 48). `max(12+N/4, (M+N)/4 [SS only], N/2+10 [M128 only])` fits 33/33 `gen/res_fmt_ws.json` cells plus the 9/9 plain hws_ss rows of `gen/res_mm2_coll.json`, in-sample (`wf/ana_revalidate_verified.md` §4). Round 3 (`x_misc2/res_item2.json`, `x_misc2/res_b3.json`):<br>- README M64 16+N/4 also misses hws_ts M64 N256 (80 vs 76), and qws_ts/iws_ts M64 at N64/128/256 (32/48/80 vs 28/44/76). README M128 also misses qws_ts/iws_ts N64 (48 vs 42).<br>- The README law scores 12/21 on the new TS cells.<br>- The replacement law fits all 21 out of sample, plus 3 ws_ref repeats (hws_ss M128 48/74/138). | REFINED; the replacement law is CONFIRMED out of sample for TS |
| Accumulation: an exact 25-bit grid with RZ; C aligned onto the same grid [README] | Before round 3: 229,376/229,376 cells, and F = 25 is the only width that fits (`wf/semur_numerics_verified.md`).<br>**Grid and C.** Round 3 (x_num2) shows F = 25 holds for every float input type (bf16 F24 3872 / F26 4001 vs 8192, `x_num2/e1_result.json`; gridF cells, `x_num2/e4_result.json`). C is aligned in full:<br>- Its exponent enters the anchor: `c_dom_bf16` 8192 vs C-not-in-anchor 5385 (`x_num2/e1_result.json`).<br>- Its low bits are truncated toward zero onto the grid: `c_small_bf16` 8192 vs C exact 1019, likewise tf32 1032 and f16 995 (`x_num2/e1_result.json`), and e4m3 3097, e2m1 4705 and the F16 accumulator 5110 (`x_num2/e4_result.json`).<br>**Rounding.** RZ holds only for F32 output. With c_format 0 the grid sum is rounded once RNE to f16: `f16acc_ties_f16in` 8192 vs RZ 4404 and ties-away 6476 (`x_num2/e3_result.json`).<br>**Three additions to the law:**<br>- Zero products are excluded from the anchor: `zero_anchor_bf16` 8192 vs 7154/7307 (`x_num2/e1_result.json`).<br>- Subnormal operands anchor at 1−bias: `sub_anchor_bf16_v2` 8192 vs 1940 (`x_num2/e3_result.json`).<br>- X ≥ −133: `sub_floor_bf16` 8192 vs no clamp 7606 (`x_num2/e3_result.json`). The clamp mechanism is open.<br>**Retrodiction:** 737,280/737,280 cells over 90 x_num2 dumps (`x_num2/retro_result.json`). The 229,376 earlier cells are unchanged, because the clamp is inactive there (min X = −1, `x_num2/prior_xrange.json`). | REFINED: the grid and C alignment are CONFIRMED (C truncation now shown); RZ is CONFIRMED only for F32 output (the F16 accumulator rounds RNE); the X ≥ −133 clamp is added |
| The x1 / PACK16BIT MISALIGNED error is an open harness bug [README] | The pre-fix generator addressed odd columns. v2 runs every x1 cell; 147/155 OK, with 8 OUT_OF_RESOURCES at nw16 (`x_main/NOTES.md`). | REFINED (fixed) |
| LD latency is "1 warp, unloaded" [README] | It was measured at nw = 4 | REFINED (label) |
| Background cell counts: lat 73, multi 48, coll 46, cg2 141 [README] | The real counts are 72/47/45/138 (cg2 includes 10 deliberate traps); the README values are log line counts | REFUTED |
| UR-forwarding "stall bits were binary-edited" [README] | Only LDTM was binary-edited; the other consumers used assembler-pinned stalls | REFINED |
| 2-CTA draft laws: SS M128 max(17+N/8, N/4); SS M256 max(39, 35+N/8, N/2) [`wf/ana_cg2_verified.md`] | On the gated grid they hit 74/86 and 71/86. Misses: M128 N112/128 at 30/32 vs 31/33 (all 6 kinds); M256 N80/96 plus block-scaled N64. The fitted law max(N/4, 16+N/8+[N≤96]) hits 86/86 in-sample. The TS laws hold 64/64 bf16/nvf4 (`x_cg2b/laws_cg2b.json`) + 48/48 e4m3/s8/mxf8/mxf4 (`res_ts4.json`, sha256 only; `wf/gpu2_cg2b_reviewed.md`). | SS REFUTED; TS CONFIRMED |
| 2C M128 D = N/2 columns per CTA (model from lane-0 dumps) [`wf/ana_cg2_verified.md`] | N/2 columns × 128 lanes per CTA on both ranks, gated | CONFIRMED |
| TS single latency: `max(F, a + 8⌊N/16⌋)` ("N rounded down to a multiple of 16") fits 74/74 h/q/i cells [`wf/ana_latency_verified.md`] | Misses 28/28 bf16/e4m3 M128 cells and 14/14 bf16 M64 cells at N%16 == 8 with N ≥ 40, because the measured value is a + N/2 (bf16 N40: 90 vs 86) (`x_misc2/res_item2.json`; row 38) | REFUTED |
| The i_ss +6 cy LDTM-poll offset has an unknown cause [this record, pre-round-3] | It is a scheduling artifact: the CS2R t0 stall is S15 vs S9. With equal S1/S1 stalls, i_ss equals h_ss in 6/6 cells and commits 1 cy earlier (221 vs 222; 125 vs 126) (`x_misc2/dis/tc5_mm2_lat_dis.json` (sha256 only), `x_misc2/res_lat4.json`). The same stall sums also explain qs/o4 −2 (16/16). They do not explain q_ss −1/−3 or h_ts −3 (M128 N64 c63) in `gen/res_mm2_lat.json` (`wf/gpu3_misc2_reviewed.md` §1). | Resolved: CONFIRMED as an artifact. The q_ss/h_ts residuals are NOT-EVALUATED. |
| N = 8/24/40 are legal at M=128 [README legality] | True for bf16/e4m3/mxf8/nvf4 SS (`gen/res_fmt_ss.json`) and for bf16/e4m3/nvf4 TS (`x_misc2/res_item2.json`). kind::i8 N40, and every N%16 == 8 with N ≥ 40 tried, traps 715 in SS and TS: s8 at M64 and M128, u8 at M128 (`x_misc2/res_item2.json`, `x_misc2/res_item2b.json`). i_ts s8 M128 N8/N24 run. | REFINED |
| .ws legal N is exactly {64,128,256}; "a dense M=32 bkeep N sweep is impossible" [`x_misc2/verdicts.json`, CONFIRMED there] | Consistent with every N tried, but 20 multiples of 8 were never tried (`wf/gpu3_misc2_reviewed.md`) | NOT-EVALUATED as universal rules |

### 7.11 Prior claims E0590 did not test (NOT-EVALUATED)

**ptxas lowering of tcgen05.mma** (only the cp and alloc envelopes were measured):
- ELECT envelope: 21 cy/MMA at M64, and naive guarded M64 N32 = 745 MAC [E0539].
- Per-MMA asm block: 18.17 vs 9.56 cy [E0552].
- Chain ladder: ≤ 4 dependent MMAs hide in the drain (1.33 cy/MMA) [E0544].

**Refill and pipeline laws [E0549–E0554]:**
- 490 cy/tile; mbarrier re-init ≈ 100 cy;
- T ≈ 28/20; S = 2 beats S = 3; 22.9 cy marginal tile;
- fence not needed for STTM-staged A (19 cy); probe 15–19 cy; every thread probes;
- a fresh A tile per MMA is free (9.56 vs 9.52); LDG prefetch;
- tokens-on-N vs tokens-on-A 7.09×; the 2-buffer hang.
- E0554's 9.27–9.54 cy bursts equal 9·n + 26–30 cy, using E0590's 9.0 TS N16 floor.

**Other NOT-EVALUATED claims:**
- FFMA/LDS side-stream is free [E0536; wiki §1 r13].
- TS co-issue cost. The waited TS-refill steady state.
- E0038 law 1: alloc/relinquish/dealloc are warp-collective, and a guarded call deadlocks.
- TS A cannot be transposed; M-major A [E0548/CUTLASS].
- The block-scaled accumulator is always fp32 [wiki §5].
- R5's own 2-CTA kernel and the cause of its +22% (2 CTAs/SM with inline-SASS issue is measured in row 13). Clusters wider than 2. tcgen05/HMMA tensor-port contention [E0576 G6].
- Gate gaps in E0552/E0553 (acc −36864; 536870400) and RE-015.
- The cause of E0544's `fmt_rate.json` bf16 mismatch.
- R5 clocks.

### 7.12 Statements on `wiki/tcgen05-and-hmma-b200.md` that E0590 changes

| location | page statement | change | evidence |
|---|---|---|---|
| §1 r2, §4 commit | An elected commit is free; E0038 law 3 is an envelope symptom | Keep. Add: one UTCBAR = one arrival; issue costs 2 cy; it stalls 10–106 cy behind queued MMAs; arrival = completion of the last queued MMA. | rows 43–48 |
| §1 r4, §5 | Kind spread ≤ 0.38 cy | 0.000 over 13 kinds; also holds for sparse (9 kinds) and 2C (6–13 kinds per point), except block-scaled M256 N64/N80, which are +0.337/+0.663 | rows 3, 33; `x_cg2b/laws_cg2b.json` |
| §1 r5, §3b(1) | TS floor 8.93/9.07; 39 → 8.93 | 8 (N8), 9 (N16), N/2 from N24 (every multiple of 8); block-scaled 12 at N ≤ 24 | rows 16–18 |
| §1 r6 | "A fit to eight points, not a law" | A law: 190/190 SS cells with 0 misses | row 1 |
| §1 r7 | `rows` = rows one CTA holds | REFUTED as general (N32–112) | row 26 |
| §1 r8 | 1.2–2.0×; at 128 rows/CTA it buys only issue slots | 1.14–2.00× (N16–256); 1.026–1.147× at 128 rows/CTA (N32–112) | rows 27–28 |
| §1 r9 | cg2 N % 16, M64/N8 invalid | Hardware 715; all 16 multiples of 16 are legal for SS and TS (bf16/nvf4) | row 29 |
| §1 r10, §5 "four traps", §5 `n/a` note | An invalid descriptor hangs forever | They trap with 715/716/700 | row 71 |
| §3 cg2 table | 18.88 / 21.23 / 24.95 / 32.15; 39.00 / 39.16 / 43.07 / 64.00 | 19/21/25/32 and 39/39/43/64, gated | row 25 |
| §3 decode rule | bf16 N16 → HMMA; best narrow-N rate 868 | SS crossover lies at N16–N24; TS/A_KEEP N16 = 3641 | row 9 |
| §3b(1) cg2 TS | Hard N ≥ 32 floor; unavailable at N = 16 | N16 legal (13/12 cy); never beats the best cg1 holds | rows 31–32 |
| §3b(2) | Copy ≈ 64 cy; not overlapped at narrow N | 64.000; other shapes 32/16/8/6.625; the operand read waits for the copy | rows 62, 64 |
| §3b register path | 4.66/8.91/17.34 cy, 880–945 B/cy | 4/8/16 cy, 1024 B/cy/SM; per-shape ceilings 1024/512/256 | row 53 |
| §3b .ws | N ≥ 64; "still takes A from TMEM"; 27.72/44.47/42.00/73.28 | Legal N among those tried is {64, 128, 256}: N16/32/72/80/96/112/144/192/224 trap, and sparse .ws N256 traps. 20 multiples of 8 are untried. An SS .ws form exists (hws_ss, A from smem), and M32 is legal (12 + N/4). qws_ts/iws_ts exist. Values 28/44/42/74, gated. | rows 23–24; `gen/res_fmt_ws.json`; `x_misc2/res_b3.json` |
| §3b "block scale factors stop being free, flat ~3 cy" | Flat ~3 cy | Floor of 12 only at N ≤ 24; 0 extra from N32 | row 18 |
| §3b "a tcgen05.cp into A is NOT automatically waited for" | Not waited for | REFUTED for the A operand at SASS level. The unordered case is the TS accumulator after a copy into D. | row 64 |
| §3b TS shape law | N % 16 at M128; cg2 N % 32 | 1C M128 TS is legal at every multiple of 8 for bf16/e4m3/nvf4. kind::i8 traps at N%16 == 8 from N40, and runs at N8/N24. cg2 TS is legal at every multiple of 16. | rows 22, 32 |
| §3b "MMA issue rate FLAT at ~9.5 cy" | ~9.5 cy | Hardware floor 9.0 (bf16 TS N16); the bursts are 9·n + 26–30 | row 16; §7.11 |
| §3b "61.75 cy in a loop" | Commit costs 61.75 cy | Commit cost = remaining queued MMA work; issue costs 2 cy | row 48 |
| §4 table | 113 + N/2; ld + wait::ld = 2 | 104 + N/2 (M128) and 88 + N/2 (M64) with kind intercepts; LDTM x1 issue → dependent issue 11 cy (19 cy in the tc5_tm3 window) | rows 36, 51–52 |
| §4 "cta_group::2 latency NOT-EVALUATED" | NOT-EVALUATED | Measured single-MMA commit→arrival (t2 − tc, cluster medians): SS M256 102 + N/2 (N16: 114); SS M128 81 + 3N/8 (N ≤ 128), 97 + N/4 (N ≥ 128); TS M256 70 + N/2 (N16: 82); TS M128 78 + N/4; t0→arrival adds 34–36 cy | `x_cg2b/latency_fit.txt`; `wf/gpu2_cg2b_reviewed.md` Part 1 |
| §4 TS latency | 81 + N/2; 32 cy shorter; NVFP4 +3; A fetch is M-independent | 70 + N/2, with 78 at N ≤ 24, at every multiple of 8. SS − TS = 34/18 at N16 and N ≥ 32. nvf4 −1/+6/+2/+4 at N8–16/N24/N32–128/N ≥ 136. The M-independent A fetch is REFUTED. | rows 38–39 |
| §5 trap 1 | cfmt = 1 picks the wrong scale byte; bit 31 = K size | sf_id rules per kind (row 77); bit 31 ignored on B200; K=96 on B300 mxf4/nvf4 only | rows 77, 82 |
| §5 trap 3 | SF staged from 512 B of UNSWIZZLED smem | UTCCP honours 128B/64B/32B swizzle on every shape incl. 32x128b.warpx4; only layout 1 traps (715) | row 70a |
| §5 "kind::mxf4nvf4 → UTCOMMA.4X" | UTCOMMA.4X | Same bits as sm_103a `UTCOMMA.BLOCK16` | rows 89, 107 |
| §6 NOT-EVALUATED list | Several open items | Now measured: .ws; `tcgen05.st`; cg2 for non-f16 kinds; narrow formats at M64; K=96 (B300); real numerics; cg2 latency; sm_103a (sample); sparse; `collector::a::`; TMEM load latency; `.scale_d`; 2 CTAs per SM; cross-quadrant TMEM register access. Still open: TS co-issue, the waited refill, clusters > 2, A/B operand readiness. Lint: "K = 96" is listed twice. | §§7.1–7.9 (rows 13, 61a) |

### 7.13 Contradictions in the digest (§4) after E0590

| # | contradiction | resolution |
|---|---|---|
| 1 | Commit arrivals: 32 per warp vs 1 | One arrival per UTCBAR (rows 43, 46) |
| 2 | "Free to the whole SM" | NOT-EVALUATED |
| 3 | E0544's bf16 column vs its `fmt_rate.json` | Bounded at ≤ 0.18; cause NOT-EVALUATED (row 4) |
| 4 | Latency: 113 + N/2; ld + wait = 2 vs 145 | 104 + N/2; LD 11 cy issue → dependent issue (19 cy in the tc5_tm3 window) (rows 36, 51) |
| 5 | Is N=8 legal? | Legal at 1C M64 for every non-block-scaled kind tested (SS and TS). At M128 it is legal for bf16/e4m3/mxf8/mxf4/nvf4 SS (mxf4: `x_blockscale` tm1) and for bf16/e4m3/s8/nvf4 TS (`x_misc2/res_item2.json`). 2C N8 traps. kind::i8 traps at N%16 == 8 from N40. (rows 22, 29, 72) |
| 6 | Hang vs trap on invalid descriptors | Trap, on B200 and B300 (rows 71, 103) |
| 7 | Does TS UTCOMMA exist? | It runs on B200 and B300, and assembles on sm_103a (rows 85, 106) |
| 8 | `.scale_d` | It is a SASS immediate (bits 75–78): D = AB + D_old·2^-s; the assembler accepts it only on UTCHMMA, and binary-edited it also applies to dense f8f6f4 (row 86) |
| 9 | `.ws` operands | The zero-column mask is a 2-UR PTX descriptor (55/55 cells, `x_masks/zc_model_check.json`). The B collector uses BUFFERn [79:81) and B_KEEP/B_REUSE 81/82. |
| 10 | Is the floor per SM or per thread? | Per SM, including with 2 CTAs/SM; address-free floors are 23/39 (rows 6, 13) |
| 11 | Mnemonics | Disassembly confirmed; the wiki103 mnemonic claims are REFUTED (rows 69, 91) |
| 12–13 | Gate gaps; RE-015 | NOT-EVALUATED |
| 14 | "bf16 N16 → HMMA" | Holds only for SS; TS/A_KEEP N16 = 3641 (row 9) |

## ERRATUM 2026-10-13 — corrections and extensions from E0591

**Headline:** No measured cycle count, trap or value of this record is overturned; the follow-up E0591 measured most open items and confirmed most laws out of sample, and it corrects a mislabelled multicast mask (line 717), the tc5_tm3 forwarding argument (line 3508), the "only medians are stored" note (line 1397), stale HARNESS and x_cg2b provenance claims, an off-rule estimator in the 14 two-CTA rates (≤ 0.70 cy), and over-general scopes or counts (i8 and .ws legality, block-scaled sparse and A_KEEP costs, TS-latency miss counts, B300 TMEM misses, NVML-clock conversions).

This record is SEALED; nothing above is edited. Source: E0591 (`../E0591-tcgen05-gap-closure/`: 16 reviewed GPU packages on B200 sm_100a and B300 sm_103a, plus CPU maintenance M1–M10). "Line N" is a line of this README as sealed and renumbered: 1a3c8a37 added one line in lines 3–6, so pre-renumber citations of lines ≥ 6 are one lower; the 4-line banner under the H1 (with its blank line) adds 5 to every line in the current file. One row per fact, listing every line that states it; a line can sit in several rows. Verdict column: the row's verdicts, most severe first, each with its lines, except one group written without lines, which covers the row's remaining lines. 418 lines, each counted at its most severe verdict: WRONG 9, IMPRECISE 53, RESOLVED-OPEN-ITEM 198, EXTENDED 158. Evidence paths are relative to this directory; details in E0591 §1–§8.

| E0590 line | statement (excerpt) | verdict | correction | evidence |
|---|---|---|---|---|
| 35, 98, 398, 835, 3909, 3915–3916, 3935, 4007, 4200 | “Validation against B200 gave …” | IMPRECISE; RESOLVED-OPEN-ITEM (3915, 4007); EXTENDED (3916, 4200) | TMEM: only 3/24 fields (nw16 stores) differ reproducibly (7 B300 vs 4 B200 runs) and their binaries differ in control fields → cause NOT-EVALUATED; 2 load misses are run variation. MMA identity: 303 1-CTA cells; cg2 K=64 25/25 [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/an16.json` |
| 56, 1027, 1029, 1277 | “… block-scaled idesc bits 3 and 6 …” | RESOLVED-OPEN-ITEM | Bit 3 → 715 on nvf4 and mxf8 (single-cfg items; the same images ran without it); bit 6 ignored on nvf4 (32768/32768), on mxf8 only uniform-fill evidence; mxf4 per bit open (only a grouped bit-3 + bit-6 item, 715). Line 56's cg2 part: see line 1108 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core4.json` |
| 56, 1108, 1264, 2416 | “Operand split at cta_group::2. CTA …” | RESOLVED-OPEN-ITEM (56, 1264); EXTENDED | bf16: each CTA applies the 1-CTA §2.1 laws to its local rows (all cells discriminating); cg2 M128 TS needs A replicated in lanes 64..127; M256 block-scaled (mxf8 N64) needs SFB for all N per CTA; other kinds, B under 64B swizzle and MN-major 64B open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 64, 1070–1071, 1273, 1369–1370, 1601, 1616, 1820, 1831, 1849, 4234, 4279 | “every other N tried (16, 32, 72 …” | IMPRECISE (64, 1070, 1820); RESOLVED-OPEN-ITEM; EXTENDED (1601) | Coverage per (form, kind, M) was thinner than the union (M3) [A:E0590 sm_100a@B200]. hws_ss traps at all 20 untried N × 3 M (60/60): bf16 SS legal set at N ≤ 256 = {64,128,256}; other forms 296/300 cells untried [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p03_ws/res_p03_ws.json` |
| 65, 1026, 1179, 1328, 1354, 1375, 1380–1382, 4099 | “sparse · max(F_M, M/4 + N/2); TS …” | IMPRECISE (65, 1328, 1354, 1375, 4099); EXTENDED | Unscaled sparse law CONFIRMED out of sample (706/706). Block-scaled sparse scores 180/186: SS N8 = 40 (law 39), TS N24 = 14 (law 12), all 3 kinds; so the kind effect is not only the TS floor. New cells: unscaled sparse SS M128 N8/24/40 39/44/52; block-scaled sparse TS N8/24/40 12/14/20 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p02_legality1cta/scores.compact.json` |
| 66, 309, 380, 1339, 1463, 2609, 3751, 3755, 4002 | “A_KEEP · SS costs exactly TS. 2+ …” | IMPRECISE (66, 380, 1463); RESOLVED-OPEN-ITEM (2609, 3755, 4002); EXTENDED | Block-scaled A_KEEP (binary edit, legal) costs the dense TS law (8.07/9 at N8/16), not the kind's floor 12 [A:E0591 sm_100a@B200]; B300 F′ = 8.07/9/12 (K64), 10/10/12 nvf4, 9/9/12 mxf4 (K96); B coefficient open [A:E0591 sm_103a@B300]. H-07 holds for B200 dense only. | `../E0591-tcgen05-gap-closure/x_p12_collB/result2.json` |
| 70, 388, 1527–1528, 1533, 1537–1538, 4229 | “SS laws REFUTED (M128 has an …” | EXTENDED | Pre-registered: the M128 refit and M256 table score 122/122 a priori on never-run cells (14 discriminating each), the old laws 108/122; 7 more kinds equal bf16 at SS N16–240 (196 cells) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p04_cg2/prereg.json` |
| 70, 1559, 1562–1563, 1618 | “some SM pairs inside SM16–31 run …” | EXTENDED | On 2 more boards the slow pairs (14 vs 13 / 13 vs 12) show no 1-CTA slowdown, but 1-CTA TS N16 is bound at 9 cy, so "2-CTA-only" stays UNSUPPORTED [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p04_cg2/ana.json` |
| 71, 1053, 1062, 1238, 1274, 1360, 1363, 1819, 1839, 1856 | “New traps: i8 at N%16 == 8 with N ≥ …” | IMPRECISE (71, 1819, 1839); RESOLVED-OPEN-ITEM (1274, 1363, 1856); EXTENDED | Every cell tried traps (E0590 28/28 [A:E0590 sm_100a@B200]; + u8 M64 ×2, sparse s8 ×4 [A:E0591 sm_100a@B200]), but the rule is extrapolated: tried 24/56 dense s8, 6/56 u8, 4/56 sparse s8 cells; u8 sparse never. Lines 71 and 1819 overgeneralise (M2). | `../E0591-tcgen05-gap-closure/x_p02_legality1cta/res_b3.json` |
| 71, 1069, 1569, 4090 | “2-CTA at N%16 == 8 (N8–56 tried …” | RESOLVED-OPEN-ITEM | 16/16 sampled dense 2-CTA cells at N72–248 (8 kinds) and 2/2 sparse s8 → 715; 368/384 not run [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p04_cg2/res_B.json` |
| 76, 2631 | “Scope: M128 N64, 1-CTA, K-major, no …” | EXTENDED | A priori 708,608/708,608 cells over 30 dumps outside that scope (M64, N128/256, swizzled, MN-major); 120,225 discriminating. 2-CTA, sparse, .ws, block-scaled still open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core3.json` |
| 81, 2312, 2342, 2345, 2644 | “For ue4m3 (nvf4) the exponent is …” | RESOLVED-OPEN-ITEM | Σ floor(log2 s), F=35: 32768/32768; floor(log2(sa·sb)), F=36: REFUTED (31488; 1280 discriminating cells per dump). The three nvf4 dumps count as one [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core4.json` |
| 85, 1469, 1620, 2564–2566 | “It is kept only inside a reuse …” | IMPRECISE (2565); RESOLVED-OPEN-ITEM (85, 2564); EXTENDED | The A reuse window grows with MMAs queued ahead of the fill (N256 q0 (184, 186] cy … q4 593/625), so an idle spin drops A only when it outlasts the window (line 2565); reuse tags remove the N256 caveat; A_REUSE ignores in-window smem rewrites at N256 (a discarded read not excluded; N64/N128 open) [A:E0591 sm_100a@B200]. Line 85's B-buffer part: see line 528. | `../E0591-tcgen05-gap-closure/x_p11_collA/result_p11_collA.json` |
| 131, 3736, 3958 | “Timer: CS2R.32 Rx, SR_CLOCKLO (SM …” | IMPRECISE (131); RESOLVED-OPEN-ITEM (3958); EXTENDED | SM clock = NVML only at idle; under a 2-ms bf16 MMA load B300 1.905 GHz (−6.3 %), B200 1.8192 GHz (−7.4 %, ramping), so wall-time conversions at the NVML clock understate MMA-bound durations by ~6–7 % (other loads NOT-EVALUATED). Line 3736's arithmetic is right at its stated clock; at 1.905 GHz it gives ≈ 13.9 / 9.2 PFLOP/s. The sustained B300/B200 ratio is NOT-EVALUATED [A:E0591 sm_103a@B300; A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/an16.json` |
| 149, 3495–3496 | “The script that produced …” | RESOLVED-OPEN-ITEM | Producer recovered; it ran rl_ldtm_edit2.cubin (M9) [A:E0590 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/e0590_producers/gen/run_rl_ldtm_edit2.py` |
| 185 | “not the slope of the rung medians ÷ …” | IMPRECISE | 13/14 notes are right; one (res_two_ak cells/6) is wrong (M7) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/maint_e0590/hm3_recomputed.json` |
| 186, 363, 387–388, 891 | “so each record's (kind, form, M, N) …” | WRONG; IMPRECISE (387, 891) | Commit 2084ede9, before the seal (403ba624), added `x_cg2b/res_*.compact.json` (8 files, equal to the full files except truncated per-SM ping/stamp arrays) and labelled all 434 x_cg2b ids in `rates.json` with (form, kind, M, N), so H-14/H-15 re-derive in-record. The full `res_*.json` named at lines 387 and 891 are indeed uncommitted (M10). | `../E0591-tcgen05-gap-closure/maint_e0590/pinned_audit.json` |
| 232, 1104, 1524, 2590 | “The x_cg2b negative controls are …” | RESOLVED-OPEN-ITEM (232, 1524); EXTENDED | Device-side controls hit pre-registered counts: @!UPT on one UTCHMMA.2CTA removes exactly one MMA on both ranks; idesc N96 against a W32 gate fails by exactly 151,552 words per rank (= 74 clusters × 128 lanes × 16 columns beyond W32, i.e. N/2 = 48 columns per CTA) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p04_cg2/ana.json` |
| 279, 977, 982–985, 991, 1034, 1261–1262, 1271, 2627, 2640, 4174 | “tf32 MN-major runs without trap, but its D reads 0 …” | RESOLVED-OPEN-ITEM; EXTENDED (983–984, 4174) | Rerun with sentinel/C controls: every "D=0" cell writes D with A·B = 0 (mechanism open). f16 and mxf8 follow the address law in all 4 layouts; s8 added; mxf4/nvf4 B MN-major → 715 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p07_mnmajor_tsa/result.json` |
| 310–311 | “Per-warp roles remain unbuildable” | IMPRECISE (310); RESOLVED-OPEN-ITEM | Per-warp roles build with bit-test dispatch; __syncwarp() per leaf was still refused in one scaffold (cause not isolated) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p11_collA/build_1.log` |
| 319, 3516, 4216 | “HARNESS.md still states the dedup …” | WRONG | HARNESS.md was corrected in 2084ede9 before the seal (403ba624); its remaining errors: M6. | `HARNESS.md` |
| 344, 363, 890 | “sha256 + bytes + scratch path of …” | IMPRECISE | Pins name non-durable scratch paths; 12 files > 1 MB even as xz (M10) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/maint_e0590/pinned_audit.json` |
| 378, 1391, 3769 | “Warp slope = nissue × SM slope in …” | IMPRECISE | Per-SM cy stands (warp 0 = published, 29/29, 93/93, 28/28), but per-warp slopes include warps desynced by a harness phase flip (20/29 B200, 14/28 B300 cells) [A:E0591 sm_100a@B200; A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p05_issuers/res_s3_desync_audit.json` |
| 387, 1539, 4091 | “H-14 · 2-CTA TS: M256 max(12, N/2) …” | EXTENDED | +72/72 a priori on never-run TS cells (only 4 discriminating, M128 N48) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p04_cg2/ana.json` |
| 404, 1866, 3375, 3549, 3552 | “UTCBAR.2CTA(.MULTICAST) commit timing …” | RESOLVED-OPEN-ITEM; EXTENDED (404, 3552) | 2-CTA bf16 SS M256 (mask 3): own arrival = T1 + (k−1)·cy (188/43 at N64, 284/128 at N256; k ≤ 64); commit→own for 1 MMA 143/239 = 102 + N/2 + 9 (+9 attributed to the instrument, not isolated); round trip − own = 383–384 cy (upper bound only); TS/.ws/block-scaled/M128 not run [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/result_p06.json` |
| 405, 1677, 4231 | “Old rule misses 28/28 cells” | IMPRECISE | Misses 44/44 at N%16==8, N ≥ 40 (incl. 2 tf32), 72/116 overall (M4) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/maint_e0590/item1_checks.json` |
| 528, 1464, 1473, 2578, 2587 | “Distinct storage is shown only for …” | RESOLVED-OPEN-ITEM | Four valid buffers CONFIRMED (all 6 pairs distinct); non-.ws B_KEEP, B_REUSE, B_REUSE.B_KEEP each → 715 alone (one cell each) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p12_collB/result2.json` |
| 533, 1077, 1080, 1082, 1084, 1090–1092, 1285–1289, 2250, 2264, 2396, 2398, 2439, 4139 | “Must be even (SS cells only; …” | RESOLVED-OPEN-ITEM; EXTENDED (533, 1077, 1082, 1084, 2250, 2264, 2396, 2398, 4139) | D column even also for c_format 0, sparse bf16, mxf8 and cg2 (+1 → 716, +2 exact); TS-A column +2 → 716 (u8, mxf8), lane +32 ignored, lane +16 → 716; metadata column +2 used and lane +32 ignored (TS, .ws, cg2 M256); SF likewise (TS, cg2 M256); odd metadata base → 716 [A:E0591 sm_100a@B200]; B300 SF granularity 2 [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p10_addr_desc/p10_result.json` |
| 717, 3315 | “and a 2 s hang in the bit-31-parity …” | WRONG (717); EXTENDED | The bit-31-parity run used mask 0x80000000, not 1 (line 3312; this record already says so at lines 3315 and 3515). Measured in 1-CTA non-cluster launches: mask 1 → 715; mask 0x80000000 → no trap and no arrival within 8 TRYWAITs (62,373 cy; 1 CTA); other masks untested [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/result_p06.json` |
| 718, 3373 | “(128/138 rows timed; the 10 ERROR …” | EXTENDED | The 5 cg2_h_ss rows → 715 as single cells (shape CONFIRMED); cg2_o4_ss open; .2CTA without MULTICAST arrives only locally [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/result_p06.json` |
| 827–828, 859, 3627, 3629, 4006, 4207 | “bit 72 on UTCHMMA (kind I) …” | RESOLVED-OPEN-ITEM; EXTENDED (828, 3627) | On B300 silicon a bit-72 (kind I) UTCHMMA word → 715 while the unedited same-batch control runs; both bit-11 words → 715; opcode vs idesc not separated; SS only [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p15_b300_corr/res_c5.json` |
| 858 | “the PTX source of FENCE.VIEW.ASYNC.S” | EXTENDED | ptxas emits it after MEMBAR.ALL.CTA for fence.proxy.async.shared::cta and also after mbarrier init (other sources not identified); alone it ordered the STS rewrite in every positive control [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p11_collA/dis_tc5x_p11_collA_1.json` |
| 900, 902, 905, 907–908, 1260, 4173 | “[14:16) · gap · Bits 14 and 15 set …” | RESOLVED-OPEN-ITEM (1260); EXTENDED | Bits 14, 15, 30, 31, 47, 48 and 53–60, set jointly on A, have no effect in 5 more layouts/kinds; lbo_mode = 1 likewise; never set singly; 8-bit kinds open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p10_addr_desc/p10_result.json` |
| 901, 903, 930, 933, 1257, 1259 | “Used as given, including non-dense …” | RESOLVED-OPEN-ITEM (933, 1257, 1259); EXTENDED | LBO 36880/65536/81920 B and SBO 12304/32768/65536 B used as given; LBO field 0x3fff + start 1024 → 700; SBO 48/80 → 716, 64 runs ("SBO < 32" REFUTED; "≡ 16 mod 32" vs "not ×64" open); mode 1 K-major holds at M64 tf32 and e2m1 (one cell each) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p10_addr_desc/p10_result.json` |
| 923, 1258, 1296, 2440 | “LBO is ignored while the K bytes …” | RESOLVED-OPEN-ITEM; EXTENDED (923) | Sparse B at 32B swizzle reads its second atom row at +LBO (0/8192 ×4); sparse 64B exact [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 961 | “none (start + 2·LBO·j); MN-major …” | EXTENDED | More starts honoured (2048/2048 ×9) but no cell separates the K-block-j model from the base law [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p10_addr_desc/p10_result.json` |
| 997, 1167, 1248, 1272, 2380–2381, 4101 | “8-bit kinds (tested: e4m3, u8 …” | RESOLVED-OPEN-ITEM (1272); EXTENDED | Selector 1 → 715 on e5m2, s8, e2m1, e3m2 (one cell each, no in-batch selector-0 control); at cg2 16-bit selector 1 is legal (reads meta+1) and bf16 selectors 2/3 → 715; even-column hypothesis consistent, untested [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 999–1000, 1003, 1267–1268, 1907, 1999, 2637–2638 | “f16 inputs with F32, e5m2, e3m2 and …” | RESOLVED-OPEN-ITEM | All → 715: saturate on f16→F32, e5m2, e3m2, e3m4; c_format 2/3 on f16, tf32, e4m3 (other f8f6f4 open); dense b_fmt 6/7 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core5.json` |
| 1001, 1008, 1010, 1269 | “Bits 6, 23 and 29 on non-bf16 kinds.” | RESOLVED-OPEN-ITEM (1269); EXTENDED | Also ignored on tf32, f16, e4m3, u8 (D bitwise = control, 12/0); bit 6 c_format alias still not excluded [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 1004–1005, 1270, 2006, 2011–2013, 2019, 2636 | “Negate was tested without C, so …” | RESOLVED-OPEN-ITEM; EXTENDED (1004) | With random C, negate flips the product sign (D = C ± A·B, 122,880/122,880 cells, a priori); −(A·B + C) and "ignored" REFUTED; honoured on bf16, tf32, e4m3, e2m1, f16, e5m2, e3m2, e2m3, e3m4 (the last 5: one negate bit each); u8 negate A/B → 715 (no in-batch u8 control) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core5.json` |
| 1009, 1037, 1064, 4164 | “2 (M=32) → 715 without .ws and is …” | EXTENDED | Also 715: non-.ws M32 in 10 more non-block-scaled cells; block-scaled TS M32 and sparse SS M32 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p02_legality1cta/res_b3.json` |
| 1047–1050, 1054, 1062–1063, 1069, 1315, 1333–1334, 1854, 4076, 4233 | “The cg1 legal set includes N%16==8 at M=128 …” | RESOLVED-OPEN-ITEM (1054, 1315, 1854); EXTENDED | N%16==8 legal at M128 for all 11 non-i8 kinds, at M64 for the 8 non-block-scaled, SS/TS and sparse; full-footprint unique-value gate 496/496 (no writes beyond N; e2m3/e3m2, sparse, .ws ungated); dense law 900/900 a priori [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p01_footprint/res_p01.json` |
| 1057, 1126, 1295, 2438 | “8-bit .ws TS sparse.” | RESOLVED-OPEN-ITEM (1295, 2438); EXTENDED | 8-bit .ws TS (e4m3, u8; dense and sparse) exact with A replicated per lane block (copies identical) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 1061, 1385, 4077 | “Sparse .ws N256 traps 715 for bf16/e4m3/s8 …” | EXTENDED | The trap needs sparse × .ws × N256 at M128 (dense .ws N256 and sparse .ws N128 run); "N256" vs "16 KiB of B per .ws MMA" not separable [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p01_footprint/summary_p01.json` |
| 1064, 1125, 1280, 2410, 2435 | “The mxf4 TS (o2_ts) sparse …” | RESOLVED-OPEN-ITEM; EXTENDED (1125, 2410) | mxf4 TS sparse exact (0/8192): A at column a + j//8, nibble j%8, D lane (A also in smem) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 1066, 1157–1158, 1294, 2392, 2434, 2436 | “cg2 sparse · 128, 256 …” | RESOLVED-OPEN-ITEM (1294, 2434, 2436); EXTENDED | cg2 sparse, value-exact at N64: tf32, f16, u8 (M256/M128), s8, e5m2 (M256), mxf8/mxf4 (M256, SF 1.0); every new N run gated; sparse s8 at N%16==8 and selectors 2/3 → 715 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 1078, 1089, 1246, 1283–1284, 4161 | “"Crossing 512" vs "start ≥480".” | RESOLVED-OPEN-ITEM | D at 480..511 runs → the 700 is "footprint crosses column 512", not "start ≥ 480"; D column bits 9, 15 → 700; LBO 0x3fff + start 1024 → 700 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p10_addr_desc/p10_result.json` |
| 1100 | “cg1 M=64 (SS, TS, sparse) · lane …” | EXTENDED | Value-exact on lanes L%32 < 16 in 7 random-data M64 dumps; "untouched" vs "rewritten with C + 0" inseparable (D-init = C) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core3.json` |
| 1102–1103, 1292, 2279 | “Footprint CONFIRMED. The element …” | RESOLVED-OPEN-ITEM; EXTENDED (1103) | cg1 M128 at all 16 N%16==8 values: mxf8 lane m, column n CONFIRMED with unique values; mxf4/nvf4 columns exact, rows only mod 4; mxf4 TS N64 exact with random data; cg2 M256 holds for mxf4 dense and mxf8/mxf4 sparse [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p01_footprint/res_p01.json` |
| 1113 | “So a grouped res cell proves only …” | IMPRECISE | Necessary, not sufficient: 427/1621 p02 passes had D already at the expected value (421 would pass with no write); only a sentinel refill between cfgs is diagnostic [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p02_legality1cta/res_b2.compact.json` |
| 1119, 1128, 2047, 2641 | “A was also in smem, so this does …” | RESOLVED-OPEN-ITEM; EXTENDED (1119) | With poisoned smem A, TS reads A from TMEM for bf16, f16, tf32, e4m3, u8, s8, mxf8, mxf4, nvf4 (8192/8192 vs smem ≤ 68; M128 N64); f16 16-bit and s8 8-bit rows CONFIRMED [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p07_mnmajor_tsa/result.json` |
| 1121–1123, 1293 | “e3m2 and e2m3 (f8f6f4); e3m2 …” | RESOLVED-OPEN-ITEM (1293); EXTENDED | e3m2 at M64: one element per byte, low 6 bits, at D lane 32·(m//16) + m%16 (2048/2048); e2m3/e3m2 decode and e5m2/e2m1 TS hold at every N tested (consistency only) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p10_addr_desc/p10_result.json` |
| 1187–1188 | “SFA location · Scale j of row m is …” | EXTENDED | mxf8 N64: M256 per-CTA local laws, SFB from the D row's CTA (all N); M128 SFA at the D lane 64·(n//32) + m%64 (local-row law REFUTED; post hoc), SFB lane 32·(L//32) + n%32 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p09_cg2desc_sparse/p09_result.json` |
| 1325, 1367, 1481–1482, 1832 | “No new legal SS N exists among the …” | EXTENDED | No legal bf16 SS .ws N outside {64,128,256} at N ≤ 256 (60/60 traps), so the SS branch cannot go out of sample on hws_ss; the M32 B_KEEP step never executed, so "impossible" stays an inference; B_KEEP 15/18/32 replicated, law 8/9 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p03_ws/res_p03_ws.json` |
| 1395–1398, 1417, 1853, 2569 | “ni = 4 at N ≥ 128, and N256 beyond …” | WRONG (1397); RESOLVED-OPEN-ITEM | mm3 replica: per-SM cy = the ni=1 value in every new cell (ni 3/4 at N128, 2 warps at N256; 39/39 .ws and block-scaled cells); every issuer's D exact (59 cells); on phase-synced cells the finish spread is exactly 2(ni−1) cy. `gen/raw_mm2_multi_0.json` holds per-warp per-rep stamps, so "only medians are stored" (line 1397) is wrong, though 20/29 of its cells have desynced warps [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p05_issuers/res_p05.json` |
| 1416, 1431, 1471, 1474, 1496, 1844, 1848, 2567–2568, 2592, 2610, 2612 | “"One collector per SM" is an …” | IMPRECISE (1471, 2567); RESOLVED-OPEN-ITEM; EXTENDED (1474) | By value (1-CTA): a foreign plain MMA evicts the A collector (39 cells); a non-owner REUSE reads its own descriptor (15/15) → one owner-tagged collector; guard-false MMAs evict too (18/18 with A flags); per SM vs per CTA untested [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p11_collA/verdicts.json` |
| 1423, 1441–1443, 3443–3444, 4067 | “SS M128 N16 / 64 / 128 / 256 · 39 / …” | IMPRECISE | Published values use median(per-CTA slope)/2, not the record rule; rule values in M7 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/maint_e0590/hm3_recomputed.json` |
| 1427, 1445–1447, 1851, 3442, 3460 | “CONFIRMED: two CTAs share one …” | IMPRECISE (1445); RESOLVED-OPEN-ITEM; EXTENDED (1427, 1446) | SM-window rates = the 1-CTA law (6/6 SS, 3/3 TS); the published deltas are estimator-specific (M7); 32-MMA rungs overlap 0.107–0.936; A_KEEP loss across CTAs CONFIRMED again [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p05_issuers/res_p05_two.json` |
| 1437, 3441 | “Whole-cfg windows overlap on …” | IMPRECISE | In M64 cells "bad 0" checks only lanes 0–15 (16–31 held matching stale D); rank-dependent rerun: lanes 0–15 exact [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p05_issuers/res_s3_two_rederive.json` |
| 1465, 1475, 1860–1861, 2602 | “The cost of alternating fill and …” | RESOLVED-OPEN-ITEM | (F R)×8: M128 45/69/133, M64 29/45/77, M32 21/33/57 cy/MMA (≈ mean of allF and allR); first shifted reuse = unshifted (9/9) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p12_collB/result2.json` |
| 1472, 2579–2580, 2582–2583, 2586, 2611 | “B buffers survive commit + wait and …” | RESOLVED-OPEN-ITEM; EXTENDED (1472, 2580, 2583) | Buffers survive cfg boundaries, not launches; concurrent .ws issuers lose them (per-warp buffers REFUTED); invalidation mapped for all 4 buffers; a shifted use stores extra rows [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p12_collB/result2.json` |
| 1574, 1610 | “sparse bf16/e4m3/s8/tf32 SS and …” | EXTENDED | Sparse 2-CTA rates measured at N16–224 (SS M128 23–112, M256 39–112; TS 18–112); every pre-registered law REFUTED; table in E0591 §2 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p04_cg2/ana.json` |
| 1619, 1862, 3250, 3254, 4277 | “UTCCP → MMA operand (TS-A of …” | IMPRECISE (4277); RESOLVED-OPEN-ITEM (1619, 1862); EXTENDED | Per-MMA UTCCP 128x256b A refill costs 66–128 cy/tile (below SS at N ≤ 128); UTCCP/MMA streams alternate 1:1, partly overlapped (TS N8 pair 66 vs 72 serial); SS waits for 128x256b copies even to a disjoint TMEM region [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p14_cp_mma_maps/res_p14.json` |
| 1661, 4109 | “TS mxf8/mxf4/nvf4 (M128) · 77 for N …” | EXTENDED | 74 + N/2 at N ≥ 136 holds for mxf8/mxf4 TS at all 16 N (32/32, 27 out of sample) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p01_footprint/summary_p01.json` |
| 1698, 1700–1701, 1857, 3340–3344, 3374, 3550 | “TS commit arrival vs outstanding MMAs remains open” | IMPRECISE (3342); RESOLVED-OPEN-ITEM; EXTENDED (1698, 3340–3341, 3344) | Arrival law exact at 130/130 points to k = 256 incl. TS, .ws, block-scaled; "MMA_cy − 28" 65/67; plateaus 896/994/315/274/235/221/62 cy; issue cost = the static schedule; the +9 of line 3341 is the static t0-CS2R stall of x_alloc's kernel (the single_done kernel not decoded) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/result_p06.json` |
| 1818, 4219 | “The fitted slope range [0.495 …” | IMPRECISE | A feasible range, not a fit (M5). | `../E0591-tcgen05-gap-closure/maint_e0590/item1_checks.json` |
| 1852 | “single-MMA completion under …” | RESOLVED-OPEN-ITEM | Reproduced (151 vs 112); contention when partners overlap within ±20 cy, not A_KEEP-specific (post hoc) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p05_issuers/res_s3_two_rederive.json` |
| 1893 | “The reviewer's scripts are not in …” | RESOLVED-OPEN-ITEM | Scripts recovered; every ‡ number reproduces (M8); inputs still pinned (M10) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/review_num2/` |
| 1987 | “C read and high half (x_num2): the …” | EXTENDED | Holds with random D-init high halves in 8 F16 dumps (high half always written 0; high-half-C rival ≤ 4914 of 8192, 7832 in the ±inf e5m2 dump) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/f16acc_census.json` |
| 2148 | “NOT-EVALUATED: C below the anchor …” | EXTENDED | Law beats C-exact on every discriminating cell for e5m2 (3352), e3m4 (3019), e2m3 (2163); RNE/floor not scored; e3m2 and subnormal f16 C open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core3.json` |
| 2234, 2649 | “Location for n ≥ 128 (N=256): every …” | EXTENDED | sfb + n/32 CONFIRMED for n = 128–223 (nvf4); n ≥ 224 and the lane law NOT-EVALUATED; n%128 wrap REFUTED [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core4.json` |
| 2308, 2645 | “The "nonzero product" vs "nonzero A …” | EXTENDED | "Nonzero product" wins (32768 vs 32000) only if group 7 does not read sfb+3, which is unpinned; "nonzero B" and "A or B" REFUTED [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core4.json` |
| 2344, 2647 | “Rounding of block-scaled sums with …” | EXTENDED | Law beats exact-then-RZ by 2304 cells/dump with npow2 scales, but residues are single bits and the dump equals the pow2 one: RZ vs floor unseparated [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p08_numerics/result_core4.json` |
| 2857, 3506, 3508, 3532, 3559, 4129 | “tc5_tm3 has the same prologue as …” | WRONG (3508); RESOLVED-OPEN-ITEM; EXTENDED (4129) | Disassembled: t0 CS2R carries S6 (318/318), so in-window 8 cy = 6 forwarding + 2 IADD3 (x1 19 vs 21) [A:E0591 sm_100a@B200, static control words]. | `../E0591-tcgen05-gap-closure/x_p14_cp_mma_maps/an_tm3.json` |
| 2999 | “OUT_OF_RESOURCES cause (inferred). …” | RESOLVED-OPEN-ITEM | Failing nw=16 kernels use 162 registers (86,016 > 65,536; error 701); kernels that ran ≤ 98 [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p14_cp_mma_maps/an_tm3.json` |
| 3013, 3016, 3021, 3032, 3064, 3554, 3564, 3566 | “Maps at .x4 and wider are NOT-EVALUATED” | RESOLVED-OPEN-ITEM; EXTENDED (3021) | Unpacked .x4-and-wider maps CONFIRMED in 33/33 variants (16x128b to .x64, 16x256b to .x32); column-1 and lane-8 traps extended; ST at 272 and 510–511 exact; PACK/EXPAND ≥ .x4 open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p14_cp_mma_maps/res_mv.json` |
| 3251–3253, 3269, 3475, 3548 | “UTCCP → accumulator D of a TS-form …” | RESOLVED-OPEN-ITEM (3269, 3548); EXTENDED | mxf8/mxf4 TS race like hts; fences only lengthen the ok prefix; commit + wait is the only tested fix; .WS TS ordered 16/16 without sync (mechanism open); 2CTA not built [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p13_order_war/res_p13_batch1.json` |
| 3306, 3505 | “Mode 0 (57) vs mode 6 (49) is …” | RESOLVED-OPEN-ITEM (3306); EXTENDED | 57 − 49 = 8 cy ≈ the 11-cy static t0-CS2R stall difference (3 cy unattributed); R2UR→UTCBAR threshold ≤ 13 cy, only the schedule was measured; UTCOMMA/UTCSHIFT consumers open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/res_s3_ctl_decode.json` |
| 3310, 4115 | “Two commits to the same count-1 …” | RESOLVED-OPEN-ITEM | Measured via arrive token + pending_count: each UTCBAR is one arrival; parity after n commits = n mod 2 → two phases CONFIRMED [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/res_p06b.json` |
| 3346–3347, 4120 | “The per-UTCBAR cost is not isolated.” | RESOLVED-OPEN-ITEM; EXTENDED (3347) | 4.0 cy per UTCBAR in an unrolled stream (vs 1 static): hardware limit; E0544 CONFIRMED; 4th harness 45 cy commit→observe [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p06_commit/result_p06.json` |
| 3718 | “At 48 B per row (3 K-chunks), chunk …” | EXTENDED | Shown on silicon: lanes 120–127 read B data (bad 2368 = 148 × 8 × 2) [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/an16.json` |
| 3720, 4001 | “A non-aliased K=96 layout (SBO ≥ …” | RESOLVED-OPEN-ITEM | 1-CTA K=96 FP4 SS: SBO 384/512 give the SBO-256 cost; SBO 512 value-exact with random data, SBO 384 only uniform-fill; the cg2 and A_KEEP timings still used the aliased descriptor [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/an16.json` |
| 3734, 3791, 3793, 3796–3797, 3811, 3998, 4230 | “TS = N/2 = 24576 MAC/cy/SM (1.5× …” | RESOLVED-OPEN-ITEM (3793, 3797, 3811, 3998); EXTENDED | cg2 TS K=96 M128 → 715 (4/4 cells, N64/256); M256 TS N16/32/48 legal (nvf4 18/18/24, mxf4 14/16/24 cy); SS single K96 − K64 +20; D footprint gated 18/18 (uniform fills); cg2 M128 D is N/2 columns per CTA, explaining the 0 at N−1 [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p15_b300_corr/res_c1_cg2.json` |
| 3757 | “No script that produced …” | RESOLVED-OPEN-ITEM | Producer recovered; reproduces byte-identically; codes F′ = 0 (M9) [A:E0590 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/e0590_producers/x_b300/coll103_model_producer.py` |
| 3773, 4003 | “The D of issuers 1–3 was never …” | RESOLVED-OPEN-ITEM | Issuer 1's D exact in 2 distinguishing launches; issuers 2–3 still NOT-EVALUATED [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/an16.json` |
| 3807, 3809 | “B300 vs B200 at K=64. K=64 …” | IMPRECISE (3807); RESOLVED-OPEN-ITEM | 15 = 13 FP4 K=64 + 2 bf16 cells (recovered producer; M9); gated rerun: 25/25 K=64 cells equal to the earlier (not same-day) B200 x_cg2b run [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p15_b300_corr/res_c1_summary.json` |
| 3828, 4000 | “The source of the +18 is …” | EXTENDED | Not the A fetch (persists under A_KEEP, by inference) nor B bytes (constant in N); mechanism still NOT-EVALUATED [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/an16.json` |
| 3868, 3890, 3892, 3897, 4004 | “383 is odd, 31 mod 32 and 127 mod …” | RESOLVED-OPEN-ITEM; EXTENDED (3890, 3897) | SF granularity 2 columns (381/385 → 716); SFB O = 4/4/8 at N64/128/192; rule a priori 16/16, now G = 1..8 [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p15_b300_corr/res_c3_sem.json` |
| 3877 | “A and B bytes consumed per K-major row …” | EXTENDED | Random-data full footprint exact (217,088 words); TS A from TMEM [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p15_b300_corr/res_c3_sem.json` |
| 4099, 4201, 4203 | “99 · B300 dense f16 M64 …” | RESOLVED-OPEN-ITEM | B300 M64 = 23/32/64/128 (f16), 23 (e4m3 N8, N16): E0391's ~46 and wiki103's 64.4–65.3 REFUTED as hardware costs; sparse e4m3 M128 = B200 (64/96/160) [A:E0591 sm_103a@B300]. | `../E0591-tcgen05-gap-closure/x_p16_b300_perf/res_p16_B300_b1.json` |
| 4162 | “version 0 was not run at M64 N8.” | RESOLVED-OPEN-ITEM | Version 0 at M64 N8 runs value-exact; E0038's hang not reproduced (cause open) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p01_footprint/res_p01.json` |
| 4177 | “so no E0590 cell separates the two …” | EXTENDED | Bits 24/26 and the bf16 control all → 715; no legality-only cell can separate the readings [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p01_footprint/summary_p01.json` |
| 4192 | “97 · Law Y (UR operands read late) …” | RESOLVED-OPEN-ITEM | Law Y holds for 4/10 operands (D address, idesc, B and UTCCP-source descriptors), so REFUTED as universal (idle pipe); Law M REFUTED (2 cells) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p13_order_war/res_p13b.json` |
| 4246 | “fence not needed for STTM-staged A …” | RESOLVED-OPEN-ITEM | One STTM needs no fence (28/28); behind ≥ 3 queued STTM.x8 the MMA reads old A (15/16); at 4 queued a waited fence, commit + wait or a NOP gap each fixes it (4/4); the 19-cy saving open [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/x_p13_order_war/res_p13b.json` |
| 4287 | “SS − TS = 34/18 at N16 and N ≥ 32” | IMPRECISE | 34/18 = M128/M64; M64 is 14/22 at N8/N24 (M4) [A:E0591 sm_100a@B200]. | `../E0591-tcgen05-gap-closure/maint_e0590/item1_checks.json` |

### Record maintenance M1–M10 (CPU only)

From this record's files, its sha256-pinned scratch files, or git history; scripts and outputs in `../E0591-tcgen05-gap-closure/maint_e0590/` (item1_checks.json, recompute_hm3.py → hm3_recomputed.json, pinned_audit.py → pinned_audit.json) and the directories named below. Tag [A:E0591 sm_100a@B200] unless stated.

**M1 (lines 64, 377, 1813) FINE.** The undivided .ws law (M64 16+N/4; M128 48/74/138) scores 12/21 on round-3 .ws TS cells (misses: hws_ts M64 N256 76 vs 80; qws/iws_ts M64 N64/128/256 28/44/76 vs 32/48/80; qws/iws_ts M128 N64 42 vs 48); line 64's SS/TS split 21/21, and 33/33 on `gen/res_fmt_ws.json` (old 30/33); SS M64 9/9 (32/48/80).

**M2 (lines 71, 1053, 1358–1363, 1819, 4233).** The 28/28 traps: i_ts s8 M128 N40…248 (14); i_ss s8 M128 N40/56/72/248; i_ss and i_ts s8 M64 N40/56/248; u8 i_ss/i_ts M128 N40/248; u8 never at M64 [A:E0590 sm_100a@B200] (E0591 added u8 M64 N40 SS and N248 TS → 715 [A:E0591 sm_100a@B200]). Read 1819 as "every N%16==8, N ≥ 40 cell tried (28/28): s8 at M64 and M128, u8 at M128 only; extrapolated beyond" (1053, 1360–1362, 4233 already exact). Line 1363: s8 TS M64 N8/N24 also run (8/12 cy, `gen/res_fmt_ts.json`); i8 SS M128 N8/N24 never run. Line 1358 FINE.

**M3 (lines 64, 1070, 1820 IMPRECISE; 1071 holds for the union).** The union (9 trap, 3 legal, 20 untried N) is right; per cell [A:E0590 sm_100a@B200] (`gen/res_fmt_ws.json`, `x_misc2/res_item2.json`, `x_misc2/res_b3.json`):

| form / kind | M | N trap (715) | N run | untried of 32 |
|---|---|---|---|---|
| hws_ss bf16 | 32, 64, 128 | 16 32 72 80 96 112 144 192 224 | 64 128 256 | 20 |
| qws_ss e4m3, iws_ss s8 | 32, 64, 128 | 16 32 96 | 64 128 256 | 26 |
| hws_ts bf16 | 128 | 80 192 | 64 128 256 | 27 |
| qws_ts e4m3, iws_ts s8 | 128 | 32 | 64 128 256 | 28 |
| hws/qws/iws_ts | 32, 64 | none tried | 64 128 256 | 29 |

**M4 (lines 405, 1657–1660, 1677, 4231, 4287).** Step laws FINE (150/150 round-3, 100/100 `gen/res_fmt_ts.json`). The refuted rule fits 74/74 there but 72/116 round-3 h/q/i TS cells; the 44 misses are all N%16==8, N ≥ 40: bf16 M128 14, e4m3 M128 14, bf16 M64 14, tf32 M128 N56/N248 2 (98/194 vs 94/190). bf16 SS − TS: M128 34 at all 16 shared N; M64 18 at N16 and N ≥ 32, 14 at N8, 22 at N24.

**M5 (lines 383, 1816–1818, 4219, "≈ 107 + 0.53·col"): numbers FINE; "fitted" at 1818 and 4219 IMPRECISE.** At 3dab2855 col 0 = 107 (3 polls), col 255 = 242 (7 polls): period 33.75, slope 0.529; now 158/262 (3/5 polls); probe nvf4 c0 ∈ (42, 43], c255 ∈ (169, 171], b ∈ [0.495, 0.505], bf16 [0.496, 0.509] — a feasible range of 3 interval constraints (columns 0, 128, 255), not a fit; line 383's "pins it to" is accurate.

**M6. `HARNESS.md`.** Lines 1/4 name E0580 and a non-existent `wiki/experiments/E0580-tcgen05-inline-sass-microbench/` (WRONG: it is this directory, E0590). Lines 42–45 "empty commit arrives in ~46-57 cy" (IMPRECISE): 49–59 cy from t0 with no prior op (modes 0/6/11/14: 57/49/50/59), 60/49 after a lone STTM (modes 3/10) (lines 3304–3305); first-commit spin end 63–67 cy (line 3318); 46 is the second-commit gap (45–47, line 3307) and mode 1's 139 → 185 [A:E0590 sm_100a@B200]. "TWO phases" is now measured (line 3310).

**M7. Two-CTA rates (lines 183–185, 373, 1423, 1441–1445, 3443–3444, 4067).** Record rule (line 183): OLS of (ladder_mma, CTA-median rung_done_med) ÷ divisor; published = median(per-CTA slope) ÷ 2. Recomputed from `rates.json` and from `x_misc2/raw/raw_two_0.json`, `raw_two_ak_0.json`: 14/14 consistent; the other 2,205 records |Δ| < 1e-9. cy/MMA per SM (law = the 1-CTA plain law, also for the A_KEEP rows; per CTA = 2×, last column):

| `x_misc2/` cell | law | published | rule | Δ | per CTA |
|---|---|---|---|---|---|
| res_two 9 SS M128 N16 | 39 | 39.0073 | 39.0388 | +0.031 | 78.01 → 78.08 |
| res_two 10 SS M128 N64 | 48 | 47.9980 | 47.8740 | −0.124 | 96.00 → 95.75 |
| res_two 11 SS M128 N128 | 64 | 64.0030 | 64.0728 | +0.070 | 128.01 → 128.15 |
| res_two 12 SS M128 N256 | 128 | 128.0006 | 128.0853 | +0.085 | 256.00 → 256.17 |
| res_two 13 SS M64 N64 | 32 | 32.0491 | 32.1363 | +0.087 | 64.10 → 64.27 |
| res_two 14 SS M64 N256 | 128 | 127.9953 | 127.9134 | −0.082 | 255.99 → 255.83 |
| res_two 15 TS M128 N16 | 9 | 9.1957 | 9.3175 | +0.122 | 18.39 → 18.64 |
| res_two 16 TS M128 N64 | 32 | 32.1680 | 32.1999 | +0.032 | 64.34 → 64.40 |
| res_two 17 TS M128 N128 | 64 | 64.0036 | 64.1382 | +0.135 | 128.01 → 128.28 |
| res_two_ak 5 A_KEEP M128 N16 | 39 | 42.2475 | 42.9478 | +0.700 | 84.50 → 85.90 |
| res_two_ak 6 A_KEEP M128 N32 | 40 | 40.0834 | 40.0882 | +0.005 | 80.17 → 80.18 |
| res_two_ak 7 A_KEEP M128 N64 | 48 | 48.1723 | 48.2573 | +0.085 | 96.34 → 96.51 |
| res_two_ak 8 A_KEEP M64 N16 | 23 | 23.1262 | 23.2694 | +0.143 | 46.25 → 46.54 |
| res_two_ak 9 A_KEEP M64 N64 | 32 | 32.0560 | 32.2373 | +0.181 | 64.11 → 64.47 |

Line 1445 → "within 0.14 cy SS (M64 N64 32.136), +3.5 % TS N16 (9.318)", TS N64/N128 +0.6/+0.2 %; line 3443 ("2.2 %", 9.196) → 3.5 % (9.318); line 1423 (42.25 | 40.08 | 48.17 | 23.13 | 32.06) → 42.95 | 40.09 | 48.26 | 23.27 | 32.24; line 3444 → 42.95. First rungs that do not overlap (A_KEEP N16 398 cy, TS N16 355 cy) bias the fit: 3-rung OLS ÷ 2 = 40.716 / 9.145 (max |residual| 727 / 59 cy). Line 185: 13/14 notes describe the median; `x_misc2/res_two_ak.json:cells/6` says OLS ("slope 80.176") although 40.0834 is the median (OLS 40.0882): `gen/build_rates.py` words notes by a 0.02-cy threshold (Δ 0.0048). Verdicts unchanged (H-M3 REFUTED 14/2,219).

**M8. ‡ numbers (line 1893).** The 9 scripts (mylaw, load, score, run_law, run_alt, extra_checks, census, fmtalt, more), 3 saved outputs (my_retro, my_alts, extra_checks) and re-run stdout (out/census, fmtalt, more; 2026-10-12) are in `../E0591-tcgen05-gap-closure/review_num2/`; all reproduce:

| lines | ‡ number | source |
|---|---|---|
| 1903 | 0 (code 2 as e4m3/e5m2) | fmtalt |
| 1928 | 1326, 1751; 4170 | census; my_alts special_e4m3 |
| 1929 | 561/438/510/220 | census |
| 1963 | 288, 236 (567) | extra_checks tf32nan |
| 1978, 2054–2058, 2142, 2620 | 6563/6564; 4475/4507; 4461/4503; 4518/4484; 5254/5137; 5378/5314 | my_alts c_rne/c_floor |
| 1979, 1981 | no rounding test; 4 NaN rows (256 = 4 × 64) | my_alts |
| 1989, 2047 | 18; A in smem (11 cases) | extra_checks |
| 2044 | 737,280/737,280 | my_retro (90 × 8192) |
| 2059 | 5598; 1531 | my_alts term_rne; more |
| 2062, 2178 | 3869/6144; 4380 (3809) | extra_checks subnormal_out |
| 2065 | 7936; 6400 | more; my_alts c_not_in_anchor |
| 2152–2157 | 1024/2048/32/2 → +0; no −0 in 90 dumps | extra_checks ieee_neg0 |
| 2177 | 14/14 | more |
| 2207 | ≤ 79 | extra_checks i8 |
| 2019, 2037 | — | `x_num2/cases2.py`; my_alts clamp |

They hard-code the scratch x_num2 path (load.py line 4) and `sys.path` /tmp/review2_num2, and read `x_num2/raw/e1_0.json` (1,003,499 B) and `x_num2/e1–e7_cases.pkl` (also behind `x_num2/retro_result.json`; not byte-regenerable after `x_num2/patch_models.py`).

**M9. Producers recovered from transcripts** (`../E0591-tcgen05-gap-closure/e0590_producers/provenance.json`). `gen/rl_ldtm.json` (lines 149, 3495–3496): run 2026-10-11T12:54:13Z → `../E0591-tcgen05-gap-closure/e0590_producers/gen/run_rl_ldtm_edit2.py`: `rl_ldtm_edit2.cubin` (SB3 wait cleared in 45 words), 45 items, mode = p·15 + d − 1, identical output (r2ur NEW from 12, uiadd3 from 8, umov sentinel at d ≥ 2); two earlier attempts failed; so the 12-cy threshold (lines 3489, 3503) is edit2's [A:E0590 sm_100a@B200]. `x_b300/coll103_model.json` (line 3757): 2026-10-12T14:23:54Z → `../E0591-tcgen05-gap-closure/e0590_producers/x_b300/coll103_model_producer.py`; CPU re-run gives {hits 32, misses []} and the table byte-identically; F′ = 0 (plain F 39 at K64, 59/55 at K96): N/2 in all 16 A_KEEP cells [A:E0590 sm_103a@B300]. `x_b300/cg2_vs_b200.json` (lines 3807–3809): 14:36:58Z → `../E0591-tcgen05-gap-closure/e0590_producers/x_b300/cg2_vs_b200_producer.py`; reproduces {hits 15}: 13 FP4 K=64 (nvf4 8, mxf4 5) + 2 bf16 (M256 N64/N256) [A:E0590 sm_103a@B300].

**M10. Pinned raws (lines 186, 344, 363, 387–388, 890–891).** 310 pins (in 13 `LARGE_ARTIFACTS.sha256` files) all match in the scratchpad (1,167,929,181 B; 51,417,148 B as xz), but the paths are not durable, so governance rule 4a (re-derivable from the record) fails for numbers resting only on them; 12 files exceed 1,000,000 B as xz (largest `x_misc2/raw/raw_lat4_0.json`, 14,354,872 B, sole raw of §3.11 (c2)). 2084ede9 had added `x_cg2b/res_{grid,grid2,layout,legal_kind,legal_n,legal_sp,odd,ts4}.compact.json` (full files minus ping_off/ping_rtt beyond 16 of 74 and stamp_iv_* beyond 16 of 32) and labelled all 434 x_cg2b ids. The 35 pinned files behind cited numbers (sem3–6; 8 x_cg2b; 3 `x_misc2/dis`; `x_tmcp2/raw_tl.json`, `raw_tl_pad.json`; 4 x_sparse + 2 m257 dumps; `x_blockscale/exp16.pkl`, `exp9_arith.pkl`; `x_scaled/raw/p2_dinit_outs.pkl.z`; `x_alloc/tc5x_alloc_0.cubin`; 8 x_num2 inputs) are 7,316,292 B as xz (4,257,968 B without the two TMEM raws); E0591 commits the 2 m257 dumps and lists the other 33 by sha256 in `../E0591-tcgen05-gap-closure/e0590_pinned/LARGE_ARTIFACTS.sha256` (each > ~100 KB uncompressed; 21 of them are < 100 KB as xz); committing them needs sign-off or a durable store. `raw_lat4_0.json` and the 1–4 MB batch raws (`x_cg2b/raw/*`, `x_blockscale/raw/exp5_0.json`, `x_tmcp2/raw_sv_*`) stay sha256-only: numbers resting only on them are UNKNOWN in the rule-4a sense.

**What still stands.** No measured cycle count, trap or value changes; the 9 WRONG lines are statements about masks, files or evidence; M7 moves 14 derived rates by ≤ 0.70 cy without verdict change.
