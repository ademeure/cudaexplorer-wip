# E0591 — tcgen05 gap closure: the open items of E0590, measured on B200 and B300

> **Trimmed copy.** This folder is a trimmed copy of the record as it stands in the private record archive, kept as an example of how the agents worked. It keeps the write-ups, the per-package agent findings and reviews (`wf/e0591_p*.json`), the harness and analysis scripts, the generators and a few of the generated `.cu` kernels, a small sample of plan and result files, and the compact verdict tables. Left out are logs and stderr, hash lists (`LARGE_ARTIFACTS.sha256`), cubins, pickles, GPU ledgers and budget files, raw KernelBox replies, bulk plan and result JSON, disassembly dumps, `rates.json` (about 1 MB; its producer `build_rates.py` is here), the section drafts `wf/e0591_sec_*.json` and `wf/wf_final_notes.json` (their checked text is this README), most generated `.cu` files, and the E0590 harness scripts that each package copied in unchanged or with only path edits (`gen_mma.py`, `sem*.py`, `sw_*.py`, `run*.py` and the like). References below to files that are not here are therefore expected. Paths that start with `wiki/`, such as `wiki/CLAUDE.md` (the archive's rules) and `wiki/experiments/…`, and the source name `wiki103` (the archive's B300 tree) belong to the private record archive, not to this folder. Private paths in the scripts are replaced by placeholders such as `<scratch>` and `<records>`, so the scripts do not run as they are.

**Status: SEALED 2026-10-13.** Follow-up to the sealed [A:E0590] ([../E0590-tcgen05-inline-sass-microbench/README.md](../E0590-tcgen05-inline-sass-microbench/README.md)). E0590 is immutable: every
correction this record makes to it is appended there as `## ERRATUM 2026-10-13 — corrections and extensions from E0591`, with a banner
under its H1. Wiki pages revised from §1–§8: tcgen05-sass-isa and tcgen05-and-hmma-b200 of the earlier wiki, whose content is now in [tcgen05-isa.md](../../../uarch-wiki/tcgen05-isa.md) and [tensor-cores.md](../../../uarch-wiki/tensor-cores.md).

**Identity:** canonical number **E0591**. This record and its parent were renumbered on 2026-10-12 (commit 1a3c8a37 of the private record archive, 23:32:51Z), before
either reached main: parent E0589 → **E0590**, this record E0590 → **E0591**. "E0589" always means the parent. Files written before the
renumbering keep the old numbers: in `triage_final.json`, `e0590_packages.json` (named after this record's old number), the root
`wf_gap.js` (as committed when the round opened) and most `x_p*/` files and `wf/e0591_p*.json`, read "E0590" as E0591. Files written
after it use the canonical numbers ("E0590" = the parent): `tools/HARNESS.md` (which names E0580 and E0589 as the parent's former
numbers), the prompt of `tools/wf_gap.js` (its description and § note still say E0589 for the parent), `wf/e0591_p12_collB.json`, the
section outputs `wf/e0591_sec_*.json`, `maint_e0590/`, `e0590_pinned/`, `e0590_producers/` and this README. Where a package text mixes
both (e.g. `wf/e0591_p15_b300_corr.json`), read by context.

**Silicon** (KernelBox `gpu` blocks of every package raw; census by CPU script for this README):

| GPU | cc / arch | SMs | L2 bytes | boards (uuid prefix) | NVML SM clock, post-batch | packages |
|---|---|---|---|---|---|---|
| "NVIDIA B200" | 10.0 / sm_100a | 148 | 132,644,864 | 23 in 24 B200 batches, one per batch (p14's second batch, 6 items all trapped, records none): b17ba044 (p01); 60c39b6f, 348d4ae1 (p02); 9b0041e7, 06fc459a (p03); 778d5fdd, 63703f8e (p04); 1c5b04be, 77955d07 (p05); 132cf634, aba2856e (p06); e2217d0b (p07); 63c4e2ca (p08); d51caffd (p09); a039ca64 (p10); 31002923, 5e188190, 76501951 (p11); 339db024 (p12); 750ee7e4, af93c445 (p13); 4da8f761 (p14); 694808ff (p16) | 1965 MHz current = max, P0, in every sample that carries clocks | p01–p14; p16 same-day controls |
| "NVIDIA B300 SXM6 AC" | 10.3 / sm_103a | 148 | 132,644,864 | 4: 4cb48e24, 258aeae9 (p15); 24db32d4, b9c11d44 (p16) | 2032 MHz current = max, P0 | p15, p16 |

- Timer: `CS2R.32 SR_CLOCKLO` / `%clock64`, SM cycles; every rate and latency here is a cycle count. Clocks are not controlled. The
  in-kernel clock equals NVML within 0.11 % idle; under an MMA load it is 6.3 % (B300) / 7.4 % (B200, still rising after 2 ms) below the
  NVML post-batch value (§8.6) [A:E0591 sm_103a@B300] [A:E0591 sm_100a@B200].
- **Toolchain — settles the ptxas half of E0590 §0.1 l.133** ("driver and nvcc/ptxas versions of the KernelScope builds (NOT-EVALUATED)"). The
  `.note.nv.tkinfo` section of all 69 local E0590 cubins (67 distinct; by file 61 sm_100a, 8 sm_103a; `toolchain.json`, written by
  `tools/tkinfo.py`) holds `Cuda compilation tools, release 13.4, V13.4.92` / `Build cuda_13.4.r13.4/compiler.38855100_0`, ptxas options
  `-lineinfo -O 3 -arch sm_100a|sm_103a -m 64` [A:E0591]. The 32 cubins in this round's scratch package dirs `tc5/x_p*/` (29 distinct;
  3 committed, the rest sha256-listed in each `LARGE_ARTIFACTS.sha256`) carry the same note (same parser, re-run on CPU for this README;
  only x_p14's copy of E0590's tc5_tm3 is also in `toolchain.json`). They include 7 of the 14 new builds: tc5x_p05_issuers_1,
  tc5x_p06_commit_1, tc5x_p11_collA_1, tc5x_p13_order_war_2 (= `lawm_base.cubin`), tc5x_p15_b300_corr_1, tc5x_p16_b300_perf_1 and _2.
  The driver version stays unknown: no KernelBox field reports it.

**Brief.** Measure on silicon the items E0590 left NOT-EVALUATED or open (its §1.12, §2.13, §3.13, §4.10, §5.17, §6.11, §7.11 lists and
the misc2 still_open list): legality of (kind, M, N) cells never run, out-of-sample tests of its cost laws, value semantics it inferred or
gated only weakly, collector/ordering/UR-lifetime hazards, and the B300 gaps. Designs are validated on CPU; laws are scored a priori where
a prediction existed (post-hoc fits are labelled as such), with discriminating-cell counts (rule 4d); verdicts are tri-state; every rate
is stored with its rungs and ladder (rule 4a, `rates.json`).

**Method.**

| stage | script → output | what it does |
|---|---|---|
| triage | `triage_final.json` | Two passes over E0590's open lists: an extractor, then an adversarial critic. Result: 7 groups g1–g7 with 39 CORE and 37 OVERFLOW items, plus 15 items judged not measurable, each with its reason |
| packaging | `e0590_packages.json` | The 39 CORE items as 16 packages p01–p16: GPU, budget (50–90 GPU-s), items, instruments to reuse |
| measure + review | `wf_gap.js` (final version `tools/wf_gap.js`) → `x_<pkg>/`, `wf/e0591_<pkg>.json` | Per package: one GPU agent (reads `tools/HARNESS.md`; reuses E0590 artifacts cfg-only first; 14 new KernelScope builds in total; budget enforced by `tools/kbrun.py`), then an independent CPU reviewer that re-derives every claim from the raw outputs (CONFIRMED / WRONG / UNSUPPORTED / NOT-CHECKABLE), lists method flaws and writes `corrected_md` |
| sections | `wf_sec.js` → `wf/e0591_sec_<A..H>.json` | Per pair of packages: a section writer, then an adversarial checker that re-derives every table number, law score, trap code and ledger sum with its own python and checks every quoted E0590 line. §1–§8 below are the `checked` outputs (`draft` is superseded) |
| assembly | `wf_final.js` | This head, the consolidated E0590 ERRATUM, the two wiki pages and `rates.json`, each followed by an adversarial check |

Precedence: the reviewer's corrections win over the GPU agent's findings, and the checker's over the writer's. Claims a review marked
WRONG or UNSUPPORTED are dropped or narrowed in the sections, which name each one.

## Headline results

- **1-CTA legality and footprint (§1.1–1.5).** The full-footprint unique-value gate at N%16 == 8 is exact in 496/496 cells (11 kinds,
  M64/M128, SS and TS, 0 words outside the footprint; CONFIRMED). With p02, every non-i8 kind has now run dense SS and TS at all 16
  N%16 == 8 values at M128 (the 8 non-block-scaled ones also at M64); the dense law scores 900/900 a priori. Non-`.ws` M32 traps 715 in
  15/15 cells (10 discriminating). [A:E0591 sm_100a@B200]
- **Sparse cost laws (§1.3).** The unscaled sparse law is CONFIRMED out of sample: 706/706, 320/320 on the discriminating never-run
  N%16 == 8 cells. The block-scaled sparse law is REFUTED at two N (180/186): SS M128 N8 = 40 (law 39), TS M128 N24 = 14 (law 12).
  [A:E0591 sm_100a@B200]
- **`.ws` legality (§2.1).** CONFIRMED, scope N ≤ 256: for bf16 SS `.ws` at M32/64/128 the legal N among the 32 multiples of 8 up to 256
  is exactly {64, 128, 256}; all 60 untried (N, M) cells (20 N × 3 M) trap 715 (60/60 discriminating). The other five `.ws` forms stay
  NOT-EVALUATED at those N (4 of 300 cells run, all 715). [A:E0591 sm_100a@B200]
- **cta_group::2 legality, laws, controls (§2.2–2.3).** 2-CTA dense N%16 == 8 traps 715 in 16/16 pre-registered cells (N72..248;
  CONFIRMED for these cells; 368 of 384 such cells not run individually). The in-sample SS M128 refit max(N/4, 16+N/8+[N≤96]) is
  CONFIRMED out of sample, 122/122 with 14 discriminating; the old SS M128 and M256 laws are REFUTED again (108 hits / 14 misses each);
  all five pre-registered 2-CTA sparse rate candidates are REFUTED. A device-side negative control now exists: one predicated-off
  UTCHMMA.2CTA is caught in every live D cell on both ranks. "The slowdown of the slow SM16–31 pairs is 2-CTA-only" is UNSUPPORTED (it
  is not visible in 1-CTA bf16 TS N16 on the same SMs). [A:E0591 sm_100a@B200]
- **Multi-issuer (§3.1–3.3).** Per-SM cy at ni = 2–4 equals the ni = 1 value: 93/93 a priori, all discriminating, CONFIRMED; every
  issuer's D is exact. The mm2/mm3/cs ladders flip the mbarrier phase in every warp, but only issuing warps commit, so a warp that was a
  non-issuer in an odd number of earlier cfgs "finishes" early (mechanism found post hoc by the p05 review): the desync predicted from
  the source and cfg order matches raw in 196/196 cells (92 discriminating, 21 of them out of sample on E0590 B200 and B300 raws).
  E0590's per-SM multi-issuer rates stand (29/29, Δ = 0); its per-warp slopes are IMPRECISE in the 20 desynced cells. Fairness is
  CONFIRMED on the 90 synced cells only: there the issuers' finish spread is exactly 2(ni−1) cy. [A:E0591 sm_100a@B200]
  [A:E0591 sm_103a@B300]
- **Two CTAs per SM (§3.4).** The SM-window per-SM cy (3-point fit) equals the 1-CTA law (9/9 plain cells; A_KEEP within 0.334 cy of
  the plain SS law): two co-resident CTAs share one pipe, and the A_KEEP speed-up is lost across CTAs (CONFIRMED). A single whose
  partner's single starts within ±20 cy takes one plain-law MMA time longer (13/14 cells, post hoc); E0590's 151-cy A_KEEP single equals
  that concurrent value, but its own concurrency was not measured. [A:E0591 sm_100a@B200]
- **Commit (§3.5–3.7).** Commit arrival total(k) = T1 + (k−1)·cy is CONFIRMED at 130/130 points (108 discriminating) for SS, TS, `.ws`
  and block-scaled forms, k ≤ 256; the M64N64 SS plateau is 235 cy. The two-commit hang is measured, not inferred: each UTCBAR is one
  arrival, and on a count-1 barrier the phase parity is n mod 2 (4/4). An unrolled UTCBAR stream issues at 4.0 cy per UTCBAR.
  `UTCBAR.2CTA [bar], URZ` (no MULTICAST) arrives on the issuer's barrier but not on the peer's barrier at the same offset ("also
  completes the peer bar" REFUTED). [A:E0591 sm_100a@B200]
- **MN-major and TS-A by value (§4.1–4.2).** With a sentinel D, a nonzero C and a K-major positive control, E0590's §2.1 per-kind
  MN-major table scores 47/47 a priori (94 arm-cells, all discriminating), and the MN-major address law is CONFIRMED by value, newly for
  f16 none/128B/64B/32B, s8 128B/64B/32B and 5 more mxf8 cells. tf32 MN-major none/128B/64B/32B writes D, but A·B contributes exactly 0;
  bf16, f16, e4m3, u8, s8 and mxf8 contribute exactly 0 in swizzle mode 1 (24 arm-cells). mxf4/nvf4 with B MN-major trap 715 ("runs"
  REFUTED). TS reads A from TMEM, not smem, for the 9 kinds tested (bf16, f16, tf32, e4m3, u8, s8, mxf8, mxf4, nvf4; M128 N64):
  147,456/147,456 values. [A:E0591 sm_100a@B200]
- **Float law out of scope (§4.3).** With an F32 accumulator the E0590 dense law is CONFIRMED a priori in 23 dumps, 536,576/536,576
  cells (N64–256, M64, 128B/64B/32B swizzles, MN-major, 8 input formats); 83 % of all 708,608 cells do not discriminate against exact
  terms. With an F16 accumulator only the single RNE output rounding is CONFIRMED; F and C truncation are NOT-EVALUATED.
  [A:E0591 sm_100a@B200]
- **Block-scaled, negate, formats (§4.4–4.5).** nvf4 LAW-O: es = Σ floor(log2 s) with F = 35 is CONFIRMED and floor(log2(sa·sb)) with
  F = 36 REFUTED (1280 discriminating cells); SFB sits at sfb + n/32 for n = 96–223 (n = 224–255 NOT-EVALUATED). Negate with C present
  flips the sign of the product: one bit gives D = C − A·B, both give C + A·B; 122,880/122,880 over 15 dumps, CONFIRMED; "negate the
  result" REFUTED. c_format 2/3 (f16, tf32, e4m3), saturate (f16→F32, e5m2, e3m2, e3m4), b_fmt 6/7 and u8 negate trap 715.
  [A:E0591 sm_100a@B200]
- **Runtime inputs (§5).** Under cta_group::2 each CTA reads its own smem rows by the 1-CTA descriptor laws (25/25 cells, all
  discriminating, bf16; CONFIRMED). The a-priori SF law is CONFIRMED at M=256 (each CTA needs SFB for all N, shown at N64) and REFUTED at
  M=128 (1 hit, 3 misses); there the pre-registered D-lane rival fits (4/4, picked after the miss), and TS-A is read at the D lane too
  (bf16, 2 discriminating cells), so lanes 64..127 need copies of A and SF (mxf8 N=64 for SF). cg2 sparse values are exact in 8/8 cells
  (tf32, f16, u8, s8, e5m2). A D column with bit 9 or 15 set traps 700 ("masked mod 512" REFUTED); LBO > 32 KiB and SBO > 6144 B are
  used as given. [A:E0591 sm_100a@B200]
- **Collectors (§6).** A guard-false MMA evicts the A collector, even one carrying A flags (18/18); so does a plain MMA from another warp
  (13/13 matched cells). Inside the window A_REUSE ignores smem content (N256), and the window grows with queued work. Concurrent `.ws`
  issuers lose their B buffers ("each keeps its own" REFUTED); four B buffers hold distinct data at once and all six pairs are distinct
  storage; no B-buffer state crosses a kernel launch (148/148 SMs). Block-scaled SS A_KEEP runs at the dense TS law (18/18).
  [A:E0591 sm_100a@B200]
- **TMEM ordering and UR lifetime (§7.1–7.4).** STTM → TS MMA without a fence is ordered for one STTM.x8 (28/28) but stale in 15 of 16
  cells once ≥ 3 STTMs are queued ahead (E0549's "fence not needed" scores 41/56: CONFIRMED only for one STTM.x8, REFUTED for ≥ 3
  queued). UTCCP → accumulator races for UTCHMMA, UTCQMMA and UTCOMMA TS under no sync, fence and fence + LDTM; only commit + wait
  orders them. Law Y is REFUTED as universal (4/10): with an idle pipe, overwrites ≤ 6 cy
  (UTCHMMA D address, idesc) or ≤ 4 cy (B descriptor, UTCCP source descriptor) after issue are used; the other six operands are read at
  issue. Law M is REFUTED for x1 at ≈ 3 cy (2 cells, no positive control). [A:E0591 sm_100a@B200]
- **UTCCP alongside MMA, TMEM maps (§7.5–7.6).** "Full overlap" is REFUTED (0/12): in steady state the two streams alternate 1:1.
  "Every MMA waits for all earlier copies" is REFUTED (4/24). A fresh UTCCP 128x256b A tile per TS MMA costs 66 / 80 / 128 cy per tile
  at N8 / 64 / 256, so E0590 §3.10's TS % of peak does not hold with that supply. The LDTM/STTM .x4–.x128 map law is CONFIRMED, 33/33
  (33 discriminating against reversed registers, 15 against stride-1). [A:E0591 sm_100a@B200]
- **B300 (§8).** B300 = B200 cycle for cycle on the 303 1-CTA cells tested (CONFIRMED; 0 discriminating for the law form; the prior
  B300 claims miss all 5 discriminating cells). The nvf4 SFB scale-tile offset O = 4·⌈G/4⌉ is CONFIRMED at G = 1..8, a priori at
  G = 1, 3, 5, 7; SF base columns need 2-column alignment (nvf4 K=96 SS). cg2 K=96 needs M=256: TS M128 traps 715 at N64/N256 (the 4
  misses of the pre-registered 28/32). The bit-72-edited UTCIMMA word traps 715 on sm_103a (attribution to the opcode rests on the
  sm_103a decoder rejecting it). "SM clock under MMA load = NVML post-batch" is REFUTED: B300 1.905 GHz vs 2032 MHz, B200 1.819 GHz over
  2 ms vs 1965 MHz. [A:E0591 sm_103a@B300] [A:E0591 sm_100a@B200]

## 0. GPU accounting

Billed GPU-s = Σ `gpu_s` in `x_<pkg>/gpu_ledger.jsonl` (kbrun `billed_s` estimates, not Modal invoices) [A:E0591]. Trap items, refusals
and lost submissions as counted in §1–§8.

| package | § | GPU | budget s | billed GPU-s | batches (not placed) | items | trap items | new builds | notes |
|---|---|---|---|---|---|---|---|---|---|
| p01_footprint | 1 | B200 | 60 | 60.51 | 1 (1) | 28 | 8 (715) | 0 | |
| p02_legality1cta | 1 | B200 | 90 | 49.12 | 2 | 25 | 19 (715) | 0 | submission 12e4d90fc333 (38 items) lost: no status after `starting` (the agent's KernelBox-restart cause is not checkable), in no ledger |
| p03_ws | 2 | B200 | 90 | 89.92 | 2 | 66 | 64 (715) | 0 | 1 item refused before launch (24 buffers > 16); probe c06c67648f1d lost (NOT-CHECKABLE) |
| p04_cg2 | 2 | B200 | 90 | 116.46 | 2 (2) | 49 | 20 (715) | 0 (1-byte edit) | |
| p05_issuers | 3 | B200 | 60 | 57.48 | 2 | 8 | 0 | 1 | 1 item refused (18 buffers > 16), re-run |
| p06_commit | 3 | B200 | 70 | 60.43 | 2 | 12 | 6 (715, deliberate) | 2 | |
| p07_mnmajor_tsa | 4 | B200 | 50 | 33.24 | 1 | 16 | 2 (715) | 0 (1 edit) | first submission 7058a3d62335 (20 items) lost, in no ledger |
| p08_numerics | 4 | B200 | 70 | 77.70 | 1 (1) | 30 | 16 (715) | 0 | |
| p09_cg2desc_sparse | 5 | B200 | 70 | 39.16 | 1 | 35 | 13 (715 ×9, 716 ×4) | 2 | |
| p10_addr_desc | 5 | B200 | 60 | 65.28 | 1 (1) | 26 | 14 (700 ×3, 716 ×11) | 0 | |
| p11_collA | 6 | B200 | 60 | 43.00 | 3 | 10 | 0 | 2 | |
| p12_collB | 6 | B200 | 60 | 22.22 | 1 | 16 | 3 (715) | 0 (edits) | first attempt refused by the session cap, 0 GPU-s (`wf/e0591_p12_collB_try1.json`) |
| p13_order_war | 7 | B200 | 60 | 42.96 | 2 (1) | 8 | 0 | 3 (+2 CPU edits) | batch-1 item refused (22 buffers > 16), re-run in batch 2 |
| p14_cp_mma_maps | 7 | B200 | 60 | 40.83 | 2 | 18 | 14 (716, deliberate) | 1 | |
| p15_b300_corr | 8 | B300 | 70 | 68.77 | 2 | 35 | 9 (715 ×7, 716 ×2) | 1 (+3 edits) | |
| p16_b300_perf | 8 | B300 + B200 | 80 | 72.67 (B300 36.69, B200 35.98) | 3 | 18 | 3 (715) | 2 | |
| **session** (`gpu_ledger_session.jsonl` = `mcp/gpu_ledger_all.jsonl`) | | | 1,100 (cap 1,250) | **939.75** (B200 834.29 in 24 batches, B300 105.46 in 4) | 28 (6) | 400 | 191 | 14 | Σ `modal_wait_s` 2,716.8 s |

- **Not placed** = the batch timeline never reached the placed state, so `billed_s` is modelled (`tools/kbrun.py: billed_s`): Σ item
  container time + 3 s per failed item + 1 s + 15 s boot, capped by `modal_wait_s`. The four packages above budget (p01, p04, p08, p10)
  are exactly those whose batches were all unplaced; their ledgers were re-priced after the batches ran.
- Lost submissions and p12's refused first attempt never reached a GPU ledger line; any cost of the three lost ones is unknown. The 3
  items KernelBox refused inside a batch (p03, p05, p13: buffer cap) are counted under items.

**Billing correction.** `modal_wait_s` (submit → result) is not the billed GPU time: it includes the wait for a machine to be placed,
which is not billed (KernelBox docs: "Modal bills the GPU only while the machine is up"). The batch timeline splits `submit_to_placed_s`
(waiting for a machine, including container boot) from `placed_to_finished_s` (machine running the items).
- **E0590 audit** (the `tools/gpu_audit.py` logic with its glob widened from `tc5/x_*` (217 batches) to all of `tc5/` (adds 12 batches
  found only in `gen/`: 229); that variant is `tools/gpu_audit_all.py`) [A:E0591, CPU re-analysis of E0590 raws]:

  | E0590, 229 batches | s |
  |---|---|
  | Σ `modal_wait_s`, all 229 | 9,530 |
  | 215 placed batches: Σ `modal_wait_s` / Σ `submit_to_placed_s` (placement wait) / Σ `placed_to_finished_s` (machine run) | 7,351 / 4,832 / 3,125 |
  | 14 batches never marked placed: Σ `modal_wait_s` / modelled `billed_s` | 2,179 / 414 |
  | kbrun `billed_s` model, all 229 (placed: run + ≤ 15 s boot) | 5,579 |

  Wait + run exceeds `modal_wait_s` by a median 2.5 s per placed batch, so the rows do not add up.
- Over all 229 batches, Σ `modal_wait_s` is 1.7× the `billed_s` model (9,530 / 5,579) and 2.7–3.0× the machine-run time (9,530 /
  (3,125 placed run + 0…414 s for the 14 unplaced batches, whose run time is not reported)); on the 215 placed batches alone it is 2.35×
  their run time (7,351 / 3,125). The statement made during the campaign, "the GPU machine was busy 9,384 s for 11 s of actual kernel
  execution" (`tools/HARNESS.md` l.37, over the first 222 batches, evidently the same Σ `modal_wait_s`; the 222-batch list was not
  saved), therefore overstated billed GPU time ≈ 1.7–3.0×: placement waits are not billed.
- **Real cost per unit** (`tools/HARNESS.md` "GPU-time efficiency"): the worker session costs ≈ 1–1.5 s per item (layout ≈ 0.7 s,
  teardown ≈ 1 s; up to ≈ 4 s with large buffers); HARNESS adds ≈ 2–3 s extra per trap (worker restart; placed batches of p06, p15,
  p16); kernels take µs. Least-squares run = a + b·items + c·failed items over placed batches [A:E0591]: E0590 (215) 3.3 s + 0.86 s/item
  + 0.04 s/failure; E0591 (the 19 placed batches the audit parses; it skips p13/p14, whose batch dict is nested under `raw`) 4.2 s +
  1.18 s/item − 0.26 s/failure. Neither fit shows a separate trap cost (p03: 63 salvaged 715 items in 64.3 s of run).
- **Consequence this round.** Before the re-pricing, the session ledger summed `modal_wait_s`. It reached 1,429 s of the 1,250-s cap and
  refused p12's first attempt. The 13 lines logged up to 23:39:53Z were re-priced from their raw timelines (`gpu_s_note`); the 15 later
  lines were written with `billed_s`. Session total 939.75 s; Σ `modal_wait_s` over the same 28 batches is 2,716.8 s (2.9×).

**Harness lessons** (the first six rows are now in `tools/HARNESS.md` and `tools/kbrun.py`; the last four are not yet in HARNESS.md):

| lesson | found by | evidence |
|---|---|---|
| Staged cubin refs: KernelScope `run {dry_run: "submit", cubins: "ref"}` returns `{file: staging/blob-<sha>.bin, sha256}` for `cubins[i]`; a 64-item batch was 0.11 MB instead of ≈ 75 MB | p03_ws | `x_p03_ws/refs.json`, `myrun.py`. p14 used it for a 5.3 MB cubin above the per-item inline cap of 1,945,600 B (cap NOT-CHECKABLE, no log) |
| `salvage {on_error: true}` returns outputs after a 715: put legal control rows before the one risky row, so each trap is pinned to its row and each item carries its own positive control | p03_ws | 64/64 traps pinned (§2.1); also p02 (19 items), p12 (3) |
| At most 16 buffers per item ("worker layout has 24 buffers > 16"); pack plan steps into one buffer triple with `{ptr, idx, offset}` | p03_ws | `x_p03_ws/raw/raw_b0.json` item 0; hit again by p05 (18), p13 (22); p12's first `plan.py` (38 and 44 buffers) would have hit it but never reached KernelBox (session cap) |
| At most 64 items per batch | p03_ws | p03 b1 ran 64; the limit itself is the agent's note (review: not checkable) |
| A KernelBox restart forgets queued submissions; `kbrun` now returns `{'error': 'lost submission …'}` and `run_batch` retries | p03_ws | c06c67648f1d (no raw, NOT-CHECKABLE); p02 12e4d90fc333 (`x_p02_legality1cta/run_b1_lost_submission_12e4d90fc333.log`); p07 7058a3d62335 (`x_p07_mnmajor_tsa/raw/b1_LOST.json`) |
| Session and package caps must count billed time, not `modal_wait_s` | p12 (first attempt) | `wf/e0591_p12_collB_try1.json` |
| At most 32 cubins and 32 outputs per item; one `func_name` per `cubins` entry; `'kernel': i` picks `func_names[i]` | p14, p16; p12 | `x_p14_cp_mma_maps/raw_all_rejected_{funcnames,cubins,outputs}.json`; p12: two `mma_h_ss` from different cubins give 8 vs 39 cy at N8 |
| Trapped items echo no input hash, no cubin sha and, without salvage, no gpu uuid: a trap's cell, binary and board rest on plan files | p02, p03, p04 (reviews) | §1, §2 |
| The timing kernel's value gate never resets D: 427 of 1,621 p02 passes were carry-over, 421 of them non-diagnostic | p02 (review) | §1 "Two instruments" |
| inline_sass: per-warp branches need bit-test dispatch and an unconditional out-binder write (`multi_entry_region`, `missing_out_write`); raw R32–R159 → REFUSED_BIND, R64–R191 builds; pinned tcgen05 rows → REFUSED_SCHED at `--sched-min-tier full-refill` | p11; p14; p13 | §6.7, §7.8 |

## 0.1 Record layout

| path | content |
|---|---|
| `README.md` | this record: head, §1–§8 (= `wf/e0591_sec_<A..H>.json` → `checked.section_md`), §9 |
| `x_p01_footprint/` … `x_p16_b300_perf/` | one dir per package (scratch `tc5/x_<pkg>/`): generators, `.cu` sources, plans and pre-registered predictions, decoded results (`res*`, `result*`, `summary*`, `ana*`), `verdicts.json`, `gpu_ledger.jsonl`, raw batch returns (`raw*`; files > 1 MB as `*.compact.json`), cubins and disassembly (`cub/`, `dis/`), and `LARGE_ARTIFACTS.sha256` (sha256 + bytes + scratch path of each file not committed: > 1 MB except a `*.compact.json` < 3 MB, any `.pkl`/`.pkl.z`/`.npy`, or a cubin/`.b64` > 100 KB; rule of `tools/sync_record.py`) |
| `wf/` | `e0591_<pkg>.json`: package result (`findings_md`, `files`, `open`) + independent review (`verdicts`, `method_flaws`, `corrected_md`), 16 packages plus `e0591_p12_collB_try1.json`; `e0591_sec_<A..H>.json`: section `draft` + adversarial `checked` (`section_md`, `e0590_erratum`, `wiki_facts`, `still_open`) |
| `triage_final.json` | the triage: 7 groups (39 CORE, 37 OVERFLOW items) and 15 not-measurable items with reasons |
| `e0590_packages.json` | the 16 packages (39 CORE items, GPU, budget, instruments) |
| `wf_gap.js` | the measure + review workflow as committed when the round opened (old numbers); `tools/wf_gap.js` is its final version (canonical paths and numbers in the prompt, an orchestrator-note hook), edited at 23:54Z while packages ran |
| `tools/` | `HARNESS.md` (harness guide as of this round), `kbrun.py` (KernelBox runner with budget and billed-GPU ledger), `gpu_audit.py` (glob `tc5/x_*`), `gpu_audit_all.py` (glob `tc5/`, the 229-batch audit of §0), `tkinfo.py`, `sync_record.py`, `compact_e0591.py`, `wf_gap.js`, `wf_sec.js`, `wf_final.js` |
| `toolchain.json` | `.note.nv.tkinfo` of the 69 local E0590 cubins |
| `gpu_ledger_session.jsonl` | session GPU ledger, 28 batches |
| `rates.json` | every cycles-per-op rate §1–§8 publish (MMA, commit, UTCCP, TMEM; from p01–p06, p12, p14–p16), with per-rung `elapsed` and ladder (rule 4a); producer `build_rates.py` |
| `maint_e0590/` | E0590 record maintenance (CPU only): `erratum_maint.md` (merged into the E0590 ERRATUM); `check_item1.py` → `item1_checks.json`; `recompute_hm3.py` → `hm3_recomputed.json` (the 14 two-CTA-per-SM rates by the record's estimator); `pinned_audit.py` → `pinned_audit.json` (310 sha256 pins); `build_files_to_add.py` → `files_to_add.json` (the 66 files it lists for `maint_e0590/`, `review_num2/`, `e0590_pinned/` and `e0590_producers/`) |
| `review_num2/` | E0590's reviewer-only (‡) x_num2 scripts (`mylaw.py`, `load.py`, `score.py`, `run_law.py`, `run_alt.py`, `extra_checks.py`, `census.py`, `fmtalt.py`, `more.py`) and outputs (`my_retro.json`, `my_alts.json`, `extra_checks.json`, `out/*.out`) |
| `e0590_producers/` | three E0590 producers recovered verbatim from the session transcripts (`gen/run_rl_ldtm_edit2.py`, `x_b300/coll103_model_producer.py`, `x_b300/cg2_vs_b200_producer.py`), `provenance.json` (transcript file, line, tool_use_id), `verify/` (CPU re-runs) |
| `e0590_pinned/` | E0590 raws pinned only by sha256: 35 files; the two x_sparse m257 dumps are committed as `.xz`, the other 33 are listed in `LARGE_ARTIFACTS.sha256` (xz sha256, bytes, scratch source) |

## 1. MMA legality and full-footprint gates, 1-CTA

Packages `x_p01_footprint/` (CORE 1, CORE 7a–d) and `x_p02_legality1cta/` (CORE 2a–d). Both ran on B200 only, cfg-only on existing patched cubins, with no KernelScope build. Every number in this section is [A:E0591 sm_100a@B200] unless it carries another tag. Where the independent review differs from a package agent's findings, the review's verdict is the one given here.

| package | board(s) | instrument (patched cubins) | batches | items | cells | trap items (all 715) | billed GPU-s, Σ `gpu_s` in `gpu_ledger.jsonl` |
|---|---|---|---|---|---|---|---|
| p01_footprint | b17ba044 | tc5_sem p2; tc5x_sparse_1 p2; tc5x_blockscale_1 p2; tc5_mma_all p3 (timing) | 1 | 28 | 557 | 8 | 60.51 |
| p02_legality1cta | 60c39b6f (b2), 348d4ae1 (b3) | tc5_mma_all p3 (sha256 4058496f…) | 2 | 25 (16 + 9) | 1896 distinct (1966 instances) | 19 | 49.12 (26.82 + 22.30) |

- The ledger figures are kbrun `billed_s` estimates, not invoices. p01's figure is modeled (container time plus a per-trap and boot allowance), and its raw file (`timeline.placed=false`) cannot pin down the true billed time.
- One p02 submission, `12e4d90fc333` (38 items, the original `plan1.json`), reached `starting` and then returned no status from 100 s on (`x_p02_legality1cta/run_b1_lost_submission_12e4d90fc333.log`). The stated KernelBox restart time cannot be checked from the package. It is in no ledger and its cost is unknown.
- The cubin sha256 equals the `patches.json` sha256 and every non-trapping item's `kernels[].cubin_sha256` (p01; p02 b2's 6 non-trapping items). Trapped items record no kernel hash.

**Two instruments.** The rest of this section depends on the difference between them.
- **Semantics instrument (p01, `tc5_sem`).** Before each cfg it refills all 128 lanes × 256 columns of D with the sentinel 0x7fc0dead and uses unique-valued operands. It then dumps the whole 128×256 region, so a pass shows what this cell wrote and where.
- **Timing kernel (p02, `gen_mma.py`).**
  - 148 CTAs. Ladder of 32/64/128/256 MMAs × 3 reps; cy/MMA is the slope. Per-rung `rung_done_med` and `ladder_mma` are stored per cell in `res_b2.json` / `res_b3.json`.
  - Its value gate reads columns 0 and N−1 under uniform fills, and D is never reset to a sentinel between cells. **In 427 of p02's 1621 value-gate passes, D already held the cell's expected total at every checked lane and column before the cell ran, in the same launch** (review re-analysis of `res_b2.json`/`res_b3.json`, reproduced here from the raw dumps). For 421 of them, all but the 6 NEG_sfa448 controls (which expect a mismatch), a cell that wrote nothing would also have passed: dense 85, unscaled sparse 206, block-scaled sparse 130.
  - p02's legality and "value-exact" statements therefore rest on completion on 148/148 CTAs plus N-dependent timing, not on its value gate.
- **p02 method (verified by the review).** Each item is one timing kernel running a multi-step plan. Cells are ordered: controls, then confident cells, then uncertain cells, then at most one predicted-trap terminal (10 of the 16 b2 items and all 9 b3 items have one). `salvage.on_error` reads the result arena after a 715. In all 19 trapped items, every earlier cell completed on 148/148 CTAs, the terminal has `n_started` = 0, and the salvage sha256 values verify.
  - An item-wide decode first made M32 cells appear to run on 145–147 CTAs. That decode is superseded (`res_b2_decoder_bug.json`); `p02lib.cell_base` applies the per-step offset `R = res + 64·(b·n_step + c)`.
  - The raw results record no kernel or cfg input hash for trapped items. The binding of each trap to its form and cell therefore rests on `plan2.json`/`plan3.json` and the `make_items` asserts; the consistent per-form timing corroborates it.
  - "Never run before" is relative to the 7 prior files in `plan1.PRIOR`, keyed on (form, kind, M, N, sparse). The review found no other overlap.
- **Determinism and replication (p02).** Every cell that ran has spread 0 over 148 CTAs and all reps (every rung and rep identical on all 148 CTAs, 148 distinct smids; 1947/1947 ran instances). Of the 70 replicate instances, all with identical cy, bad and v0, 58 (55 cells) ran on the second board 348d4ae1; the other 12 are same-board repeats inside b2 (the REF sparse M128 N64 cells).

**A-priori scoring.** The p02 predictions are stored in `plan2.json` (23:43:07Z) and `plan3.json` (23:48:15Z), before their batches; `pred_cy` equals E0590's `gen/laws.py` exactly. Per rule 4d, the table counts discriminating cells, i.e. cells where the law and a named rival predict differently (computed here from `x_p02_legality1cta/scores.json`, fields `prior`, `N`, `pred_cy`, `cy`).

| law | hits / misses | discriminating cells: hits / misses | rivals; non-discriminating cells |
|---|---|---|---|
| legality, `p02lib.pred_legal` (E0590 §2.4/§3.3 extrapolated: non-`.ws` M ∈ {64,128}, block-scaled M128 only, i8 traps at N%16==8 with N ≥ 40, sparse = dense) | 1896 / 0 | 1164 / 0: 1150 never-run cells that ran where a rival predicts 715, and 14 traps where a rival predicts a run | Rivals: RA "N%16==0 at M128" (CUTLASS); RB "the i8 N%16==8, N ≥ 40 trap applies to every kind"; RC "sparse only at the prior sparse N sets"; RD "no i8 exception"; RE "non-`.ws` M32 legal". Non-discriminating (732): 293 previously-run cells, 434 never-run cells no rival flags, and the 5 block-scaled M32 traps (M128-only rule) |
| rate, `gen/laws.py` `law_dense` / `law_sparse` | 1871 / 6; never-run cells 1578 / 6 (dense 804/0, unscaled sparse 618/0, block-scaled sparse 156/6; the review's 1572/1578 does not reproduce from `scores.json`) | 822 / 6 on the 828 never-run N%16==8 cells where law(N) ≠ law(N+8): dense 415/0, unscaled sparse 320/0, block-scaled sparse 87/6. The round-up rival scores 3 / 825 there: it predicts exactly the 3 block-scaled sparse SS N8 misses (40) | Rival: N rounded up to N+8. 16 never-run N%16==8 cells are non-discriminating (law(N) = law(N+8): 13 dense N8, 3 block-scaled sparse TS N8). Never-run N%16==0 cells test kind independence only |
| value gate as run | 1621 / 256 | — | The 256 misses are the agent's SS-chunk16 expects applied to sub-byte TS (CORE 2a). 421 of the hits are non-diagnostic (D carry-over, above) |
| E0590 §2.7 sub-byte TS-A decode (e2m3 10, e3m2 −6.5, e2m1 4 per MMA), recorded before the run, applied after it | 256 / 0 | 256 / 0 against the SS-chunk16 rival (8.5 / 40.28125 / 16), which matches 0 lanes. None of the 256 cells had D carry-over | — |

### 1.1 CORE 1 (p01): full-footprint value gate at N%16 == 8 — CONFIRMED, 496/496

**Question.** Do 1-CTA MMAs at N%16 == 8 write exactly the M lane map × columns [0, N) and nothing else? E0590's round-3 N%16 == 8 cells were gated at columns 0 and N−1 only, under uniform fills (E0590 §3.1, §3.13).

**Design.**
- sem instrument, sentinel refill of the full 128×256 region before every cfg. N = 8, 24, …, 248 (all 16 N%16 == 8 values) for 9 kinds; s8/u8 at N8/N24 only.
- Unique values:
  - D = m+1+128n for bf16/f16/tf32/e4m3/e5m2/mxf8;
  - D = m+128n for s8/u8;
  - D = n + 0.25·(m%4) for e2m1/mxf4/nvf4. These are unique per column within a row; with unit scales, e2m1 sums over K ≤ 64 cannot be unique over 128×256.
- Expected dump: D on the M-specific lane map (M128 lane m; M64 lane 32·(m//16)+m%16), and the sentinel in every other word.
- TS: smem A is poisoned with 0x44 and, at M64, so are the A lanes that must not be read. The CPU round-trip check `verify_img` passes on every image.

**Controls.**
- Each item has an nmma=2 cell. It scores 3072 bad words (bf16/e4m3/mxf8), 3071 (s8) or 3040 (mxf4/nvf4) against the 1-MMA model and passes the 2-MMA model.
- `analyze.py --selftest` flags synthetic N+8 over-writes and column swaps (re-run by the review).
- Host rival models (footprint N−8, footprint N+8, one-column shift) mismatch every cell by ≥ 512 (M64) or ≥ 1024 (M128) words. Given an exact pass these are tautological; they show only that the design is not degenerate.
- The sentinel refill is visible in the data: at every cfg transition where the previous footprint exceeds the next, those positions read the sentinel.

| item (`x_p01_footprint/res_p01.json`) | cells | pass | lanes written | words written outside the footprint |
|---|---|---|---|---|
| S_h_ss bf16/f16/tf32, M64+M128 | 96 | 96 | 64 / 128 | 0 |
| S_h_ts bf16/f16/tf32, M64+M128 | 96 | 96 | 64 / 128 | 0 |
| S_q_ss e4m3/e5m2/e2m1, M64+M128 | 96 | 96 | 64 / 128 | 0 |
| S_q_ts e4m3/e5m2/e2m1, M64+M128 | 96 | 96 | 64 / 128 | 0 |
| S_i_ss + S_i_ts s8/u8, M64+M128, N8/N24 | 8 + 8 | 16 | 64 / 128 | 0 |
| S_qs/o2/o4 _ss and _ts (mxf8/mxf4/nvf4), M128 | 6 × 16 | 96 | 128 | 0 |

**Result.** Every cell writes columns [0, N−1] exactly on the exact lane set, with 0 bad words and 0 words outside the footprint. The review re-scored all cells independently against the closed forms; a third closed-form re-score of the raw dumps here also gives 496/496 exact.

**Score.** The footprint law scores 496/496 over 11 kinds. All 496 cells discriminate against the round-up rival (a write of N+8 columns), because N+8 ≤ 256 lies inside the sentinel dump.
- For the footprint, 466 cells are out of sample. The other 30 are block-scaled SS cells (mxf8/mxf4/nvf4 at N8/24/40/56/72/104/120/136/200/248) whose footprint E0590's `x_blockscale/exp4.log` had already checked, with uniform fills.
- For the column and lane map, all 496 are out of sample: no earlier N%16 == 8 cell used unique values.

**Firsts on B200 (legal and value-exact):**
- mxf4 TS at N%16 == 8 (B300 had already run mxf4 TS M128 N8/N24, [A:E0590 sm_103a@B300] `x_b300/res_k64_B300.json`);
- f16/tf32 SS M128 at all 16 values, and M64 at N ≥ 40;
- e5m2/e2m1 SS and TS at all 16 values. Earlier SS had only N16/64/256 and there was no TS.

**Block-scaled D element map.**
- mxf8: lane m, column n holds on every word of 16 SS and 16 TS cells (unique values).
- mxf4/nvf4: the column map holds exactly. Rows are tagged mod 4 only, so any row permutation that preserves m%4 would go undetected; the lane set is still exact.

**TS-A (E0590 §2.7 listed f16 and s8 as NOT-EVALUATED).**
- A is read from TMEM at the D lane in all 248 TS cells. Each cell is exact while smem A and the unread M64 lanes hold poison.
- **f16:** k=0 is in word-0 bits [0:16) and k=1 in bits [16:32): CONFIRMED. The swapped-half and interleaved rivals score 17640–35560 bad words (review). Placement of k ≥ 2 is NOT-EVALUATED, because the V16 design sets A = B = 0 for k ≥ 2.
- **s8:** TS legality and value-exactness at N8/N24 are CONFIRMED. "s8 follows the u8 rule" is UNSUPPORTED: at N8/N24 a column-interleaved rival (column k%8, byte k//8) scores 0 bad. Only the big-endian rival is rejected (2048/4064 bad).
- e5m2 and e2m1 TS are exact under the E0590 §2.7 byte rule (e2m1 code in bits [2:6)) at all 16 values. Repeated slot values in the V8F/VF4 designs hide K permutations, so this is consistency with the rule, not a new layout proof.

**Stale-D re-check of grouped timing cells.** Two cells were each re-run as the only cell of an item:

| cell | cy / single_done / bad / v0 | equal to |
|---|---|---|
| G_q_ss_e4m3_N40 | 42 / 121 / 0 / 46240 | `gen/res_fmt_ss.json` |
| G_o4_ts_nvf4_N24 | 12 / 84 / 0 / 92480 | `gen/res_fmt_ts.json` |

Both match the grouped values, `rung_done_med` included (1423/2767/5455/10831 and 456/840/1608/3144). This speaks for these 2 cells only (`summary_p01.json` item1_gen_sample).

**Evidence:** `x_p01_footprint/res_p01.json`, `x_p01_footprint/summary_p01.json` (item1_footprint), `x_p01_footprint/verdicts.json`, raw `x_p01_footprint/raw_p01_0.json`.

**Limits (review):**
- fp4 rows are tagged only mod 4. Scale factors were all 1.0, so the SF-to-row mapping is untested; row-tagging SFA values would have closed this.
- K-order readings are limited by the repeated slot values in V8F (A slots 8–15 all 128, B slots 0–7 all 1) and VF4.
- e2m3/e3m2 and the sparse and `.ws` forms were not under this gate.

### 1.2 CORE 2a (p02): dense (kind, N) cells never run — CONFIRMED for the cells run; u8 trap rule UNSUPPORTED beyond 6 cells

**Question.** E0590 had e5m2/e2m3/e3m2/e2m1 at only 4 (M, N) points, and f16/tf32 SS never at N%16 == 8 with N ≥ 40. "N%16 == 8 is legal at M128 for every non-i8 kind" was therefore an extrapolation.

**Cells run.** 828 non-i8 cells, 748 of them never run before; 378 of the 828 are at N%16 == 8 with N ≥ 40:
- f16 and tf32, SS and TS, M64 and M128, all 32 multiples of 8 from 8 to 256;
- e5m2, e2m3, e3m2 and e2m1, SS and TS, M64 and M128, all 32 values;
- e4m3 SS/TS M64 at the 14 N%16 == 8 values with N ≥ 40;
- mxf4 TS M128, all 32 values.

Plus u8 SS/TS M64/M128 at every N%16 == 0 and at N8/N24 (72 cells), and the u8 trap terminals.

**Result.** All 828 + 72 cells ran on 148/148 CTAs. The dense laws hit 900/900 a priori (`law_dense`: SS max(F_M, (M+N)/4, N/2) with F64 = 23 and F128 = 39; TS N8 → 8, N16 → 9, otherwise N/2; block-scaled TS max(12, N/2)).

| cell | cy/MMA |
|---|---|
| h_ss f16/tf32 M128 N40 / 56 / 72 / 136 / 248 | 42 / 46 / 50 / 68 / 124 |
| h_ss f16/tf32 M64 N40 / 72 / 248 | 26 / 36 / 124 |
| q_ss e2m1 M64 N40 | 26 |
| h_ts f16 M128 N8 / 24 / 40 | 8 / 12 / 20 |
| o2_ts mxf4 M128 N24 / 40 | 12 / 20 |
| i_ss u8 M64 N40 (`res_b3.json` item 2 pos 4) | 715 |
| i_ts u8 M64 N248 (`res_b3.json` item 3 pos 4) | 715 |

**Combined with CORE 1, every dense non-i8 (kind, M, N%16 == 8) cell at cg1 has now run.**
- At M128, every non-i8 kind has run SS and TS at all 16 N%16 == 8 values. The kinds are f16, bf16, tf32, e4m3, e5m2, e2m3, e3m2, e2m1, mxf8, mxf4 and nvf4.
- At M64, the 8 non-block-scaled non-i8 kinds have done the same.
- The review lists 51 dense M128 N%16 == 8 cells that p02 left unrun: bf16 SS 10, e4m3 SS 11, mxf8 SS 6, mxf8 TS 12, mxf4 SS 6 and nvf4 SS 6. Every one of them is a value-exact full-footprint cell in `x_p01_footprint/res_p01.json`.

**Sub-byte TS values (agent's claim 9, a harness-expect correction, not a hardware result).**
- All 256 q_ts e2m3/e3m2/e2m1 cells (M64/M128, every N, e2m1 also sparse) failed the agent's SS-chunk16 expects.
- They equal the documented E0590 §2.7 TS-A law exactly: 10 / −6.5 / 4 per MMA. This holds on every live CTA-0 lane and on v0/v1 of all 148 CTAs, and the timing hits the TS law (`check_tsA_subbyte.json`; its n = 257 includes the trapped M32 terminal).
- The sparse e2m1 value of 4 also follows from the E0590 §2.8 code-0 metadata clamp.
- Uniform A: the K and lane map is not checked.

**Value-gate controls.**
- expect × 2 gives bad = 148·128·2 = 37888 in all 12 forms (13 instances). This shows only that the gate is armed.
- tf32 sparse with metadata at column 448 gives bad 18944 in SS and TS: 64 lanes read 8670 (6/MMA) and 64 read 11560 (8/MMA). This reproduces E0590 §2.8's tf32 gate failure in the timing kernel and shows that `meta_rel` addresses the metadata.

**Verdict.**
- CONFIRMED for the 828 + 72 cells.
- "Every multiple of 8" is not established for e4m3 SS/TS M64, where N80/112/144/160/176/208/224/240 never ran.
- "u8 traps at every N%16 == 8 with N ≥ 40" is UNSUPPORTED as a rule. 6 of the 56 cells are tested (the 2 above plus 4 E0590 M128 cells); 50 remain NOT-EVALUATED.

**Evidence:** `x_p02_legality1cta/res_b2.json`, `res_b3.json` (per-cell outcome, cy, per-rung ladders, bad, v0), `scores.json`, `tables.json`, `verdicts.json`, `check_tsA_subbyte.json`.

### 1.3 CORE 2b (p02): sparse at every multiple of 8 — unscaled law CONFIRMED out of sample; block-scaled sparse law REFUTED at two N

**Question.** E0590's sparse sets were M128 {16,32,64,128,256} and M64 {8,16,32,64,128,256}. e5m2/e2m1 had only (64,16), (128,64) and (128,256). The sparse law had never been tested off these sets.

**Cells run.** 892 sparse cells ran (780 never run before), 416 of them never-run N%16 == 8 cells:
- bf16, tf32, e4m3, e5m2 and e2m1 at every multiple of 8, M64 and M128, SS and TS;
- s8 at N ≤ 24 or N%16 == 0;
- mxf8/mxf4/nvf4 at M128, SS and TS, every multiple of 8.

**Unscaled sparse law: 706/706 a priori (618/618 on never-run cells; 320/320 on the discriminating never-run N%16 == 8 cells).** The law is SS max(F_M, M/4 + N/2); TS N8 → 9, N16 → 10, otherwise N/2.

| form | N=8 | 24 | 40 | 72 | 136 | 248 |
|---|---|---|---|---|---|---|
| sparse SS M128 (bf16, tf32, e4m3, e5m2, e2m1; s8 at N8/24 only) | 39 | 44 | 52 | 68 | 100 | 156 |
| sparse SS M64 (same kinds) | 23 | 28 | 36 | 52 | 84 | 140 |
| sparse TS M64 = M128 (same kinds) | 9 | 12 | 20 | 36 | 68 | 124 |

**Block-scaled sparse law** (SS max(39, 32+N/2), TS max(12, N/2)): **180/186, REFUTED at two N.** The 6 misses:

| form (mxf8 / mxf4 / nvf4) | measured | law | `rung_done_med` at 32/64/128/256 MMAs | cells |
|---|---|---|---|---|
| SS M128 N8 | 40 | 39 | 1348 / 2628 / 5188 / 10308 | `res_b2.json` items 10/12/14 pos 25 |
| TS M128 N24 | 14 | 12 | 516 / 964 / 1860 / 3652 | items 11 pos 26, 13 pos 58, 15 pos 26 |

- The full block-scaled sparse rows are SS 40/40/44/48/52 and TS 12/12/14/16/20 at N8/16/24/32/40, then the law.
- The neighbours follow the law: unscaled sparse SS N8 = 39 (bf16, tf32, e4m3, e5m2, e2m1, s8), unscaled sparse TS N24 = 12, dense block-scaled TS N24 = 12 (mxf8, mxf4, nvf4).
- SS N8 = 40 equals the block-scaled sparse N16 cost, which is what the round-up rival (N8 executed as N16) predicts. No full-footprint gate has been run on sparse forms, so a round-up at block-scaled sparse SS N8 is not excluded. TS N24 = 14 equals neither neighbour (12 and 16).
- Both misses reproduce on board 348d4ae1 for 5 of the 6 cells (`res_b3.json` items 4–8). o2_ss mxf4 N8 was not re-run.
- The candidates SS max(40, 32+N/2) and TS max(12, 8+N/4, N/2) fit 275/275 block-scaled sparse instances, but in sample only.

**kind::i8 under sparsity.**
- s8 sparse runs at N8 and N24, SS and TS, M64 and M128 (8 cells; e.g. M128 SS 39/44, TS 9/12).
- It traps 715 at M128 N40 in SS (`res_b2.json` item 8 pos 75) and in TS (`res_b3.json` item 1 pos 5).
- This is consistent with the dense i8 rule, but as a rule it is UNSUPPORTED: 2 of the 56 sparse s8 N%16 == 8, N ≥ 40 cells are tested, and u8 sparse was never run.

**Verdict.**
- The unscaled sparse law is CONFIRMED out of sample.
- The block-scaled sparse law is REFUTED at SS N8 and TS N24.
- "Sparse legal set = dense legal set" is UNSUPPORTED as a general rule. It holds where both were measured for the 9 kinds run sparse. f16, e2m3, e3m2 and u8 were never run sparse, and the i8 sparse trap set rests on 2 cells.

**Evidence:** `x_p02_legality1cta/res_b2.json`, `res_b3.json`, `scores.json` (misses with rungs), `tables.json`.

**Limits.** Uniform fills and columns 0/N−1 only: sparse value semantics at the new N are not checked, and 130 of the block-scaled sparse value passes (76 of the 96 N%16 == 8 cells) are D carry-over.

### 1.4 CORE 2c (p02): block-scaled sparse with the metadata column off SFA — CONFIRMED for runs and throughput; value check non-diagnostic

**Question.** E0590 §2.8 placed the block-scaled sparse metadata at column 256, which is also the SFA column in that cfg.

**Design.** 36 cells: mxf8/mxf4/nvf4 × SS/TS × N16/64/256, with metadata at relative column 264 (same bytes as SFA, fill_sf) or 448 (fill_a bytes, which differ from SFA). Negative control: SFA pointed at 448.

| form | N16 | N64 | N256 | metadata 264 / 448 vs 256 |
|---|---|---|---|---|
| SS (mxf8, mxf4, nvf4) | 40 | 64 | 160 | identical cy, no trap |
| TS (mxf8, mxf4, nvf4) | 12 | 32 | 128 | identical cy, no trap |

- NEG_sfa448: bad 37888 in 6/6 forms.
- **The value result is non-diagnostic.** All 36 metadata-264/448 cells run after the metadata-256 N256 cell of the same launch, which had already left the expected value at every checked position (36/36 carry-over). Column 264 also holds the SFA bytes; only 448 differs.

**Verdict.**
- CONFIRMED: moving the metadata off the SFA column changes neither legality nor cy, which removes the throughput part of the alias concern.
- E0590 §2.8's value caveat (the block-scaled gates pass only because uniform fills make D index-independent) is unchanged.

**Evidence:** `x_p02_legality1cta/res_b2.json` (items 10–15, `note` meta_col / NEG_sfa448), `verdicts.json`.

### 1.5 CORE 2d (p02): non-`.ws` M = 32 — CONFIRMED trap, 15/15

**Question.** E0590 rested the non-`.ws` M32 trap on one bf16 SS cell (`gen/sem2_result.json`).

**Design.** One M32 N64 terminal per item. In every trapped item all earlier cells completed on 148/148 CTAs; the terminal has `n_started` = 0 and records no ladder rung. The clear MMA is untimed, so "no CTA completed an M32 MMA" is not directly observed.

| group | M32 cells, all 715 |
|---|---|
| kind::f16 SS | tf32, f16 |
| kind::f16 TS | bf16, tf32 |
| f8f6f4 SS / TS | e4m3, e2m1 / e4m3, e2m1 |
| kind::i8 SS / TS | s8 / s8 |
| block-scaled TS | mxf8, mxf4, nvf4 |
| block-scaled sparse SS | mxf8, nvf4 |

- **Discriminating cells: 10 of 15.** The 5 block-scaled cells trap under the block-scaled M128-only rule anyway (E0590 §2.3).
- **Correction to the agent:** not every M32 cell followed legal M64/M128 cells of the same form and kind. b2 item 1 (h_ss f16 M32) contained no f16 cell, and its terminal ran alone in its own launch step (`plan2.json` item 1 layout). b3 item 6 (o2_ts mxf4 M32, dense) followed only sparse mxf4 cells.

**Evidence:** `x_p02_legality1cta/res_b2.json`, `res_b3.json`, `inspect_m32.json`.

### 1.6 CORE 7a (p01): sparse `.ws` N256 — CONFIRMED trap for sparse × `.ws` × N256; cause not separable

**Design.** One cell per item, uniform ones, M128.

| cell | idesc | result |
|---|---|---|
| A_hws_ss_bf16_N256, selector 0 | 0x8400494 | 715 |
| A_hws_ts_bf16_N256, selector 0 | 0x8400494 | 715 |
| A_hws_ss_tf32_N256, selector 0 | 0x8400914 | 715 |
| A_hws_ss_bf16_N256, selector 1 | 0x8400495 | 715 |
| control: dense `.ws` N256, SS and TS (A_ctl_hws_ss/ts) | 0x8400490 | runs; all 128×256 words = 16.0 |
| control: sparse `.ws` N128, bf16 / tf32 / bf16 selector 1 SS, bf16 TS | 0x8200494 / 0x8200914 / 0x8200495 / 0x8200494 | runs; footprint exact (16.0, tf32 8.0), sentinel elsewhere |

- In-batch controls drop sparsity (dense N256 runs) and drop N256 (sparse N128 runs).
- That non-`.ws` sparse N256 runs comes from E0590 §3.4, not from an in-batch control.
- "N256" and "16 KiB of B per `.ws` MMA" cannot be separated. Sparse doubles B to 64 B per row, so 16 KiB of B occurs only at sparse N256, and the `.ws` legal N set among the N tried is {64, 128, 256}.
- The controls show legality and footprint only, not sparse decode.

**Evidence:** `x_p01_footprint/res_p01.json`, `summary_p01.json` item7a, raw items 17–20 in `raw_p01_0.json`.

**Limits.** E0590 `gen/res_sp_wsiso.json` had already shown the trap for bf16/e4m3/s8 (9 cells). The new information is tf32, TS and selector 1 failing, and dense N256 and sparse N128 passing on the full footprint.

### 1.7 CORE 7b (p01): E0038's idesc 0x04020010 with smem-descriptor version 0 — CONFIRMED runs

**Cell.** B_E0038_v0: f16 M64 N8, with A and B descriptors whose high word is 0x10, so the version field is 0 (version 1 is 0x4010).

**Result.** The cell runs without hang or trap and is value-exact: 0 bad words, 64 lanes (L%32 < 16), columns 0..7, 0 words outside. The same shape with version 1 also passes (S_h_ss).

**Verdict.** Descriptor version 0 does not reproduce E0038's hang. The hang's cause stays NOT-EVALUATED.

**Evidence:** `x_p01_footprint/res_p01.json`, `summary_p01.json` item7b.

### 1.8 CORE 7c (p01): mxf4nvf4 idesc M-field width — NOT-EVALUATED

**Question.** Can a cell separate a 5-bit M>>4 field at [24:29) from a 2-bit (M>>7)<<27 field with checked bits 24–26 (E0590 §7 row 87)?

| cell (M128 N64 idesc with an extra bit) | idesc | M under the 5-bit field | result |
|---|---|---|---|
| C_nvf4_bit24 | 0x9100480 | 144 | 715 |
| C_nvf4_bit26 | 0xc100480 | 192 | 715 |
| C_mxf4_bit24 | 0x9900480 | 144 | 715 |
| C_bf16_bit24 (dense control) | 0x9100490 | 144 | 715 |

- No cell ran, and a trap does not separate the readings.
- The bf16 control's outcome was already fixed by recorded law (an illegal M gives 715), so that cell carried no information.
- By enumeration, the only legal block-scaled M on cta_group::1 is 128, where both encodings set only bit 27; the same holds for M256 on cta_group::2. **No legality-only cell can separate the two readings.**

**Evidence:** `x_p01_footprint/res_p01.json`, `summary_p01.json` item7c (raw items 13–16).

### 1.9 CORE 7d (p01): block-scaled TS single-MMA latency at N ≥ 136 — CONFIRMED, 32/32 (27/27 out of sample)

**Law under test** (E0590 §3.11a): single_done = 74 + N/2 at N ≥ 136, with the rival 72 + N/2.

**Cells.** mxf8 TS and mxf4 TS at M128, N = 136..256 in steps of 8 (16 N each; mxf4 from two items, T_mxf4_ts_N16 and T_mxf4_ts_N8).

| N | single_done (mxf8 = mxf4) | 74 + N/2 | 72 + N/2 | cy/MMA | `rung_done_med` 32/64/128/256 MMAs |
|---|---|---|---|---|---|
| 136 | 142 | 142 | 140 | 68 | 2250 / 4426 / 8778 / 17482 |
| 144 | 146 | 146 | 144 | 72 | 2378 / 4682 / 9290 / 18506 |
| 200 | 174 | 174 | 172 | 100 | 3274 / 6474 / 12874 / 25674 |
| 248 | 198 | 198 | 196 | 124 | 4042 / 8010 / 15946 / 31818 |
| 256 | 202 | 202 | 200 | 128 | 4170 / 8266 / 16458 / 32842 |

**Result.**
- 74 + N/2 is exact in 32/32 cells, with min = max over all 148 CTAs in every cell. The rival 72 + N/2 is exact in 0/32.
- All 32 cells discriminate between the two (2 cy apart).
- 5 cells repeat earlier B200 values: mxf8/mxf4 N192 = 170 and N256 = 202 (`gen/res_fmt_ts.json`), and mxf8 N248 = 198 (`x_misc2/res_item2b.json`). The package premise "in sample from nvf4 only" was inaccurate (E0590 row 38 already listed mxf8/mxf4). **27/32 are out of sample, 27/27 hits.**
- cy/MMA = N/2 in 32/32, with bad 0 and v0 = 1445 × expect.

**Evidence:** `x_p01_footprint/summary_p01.json` item7d (all 32 cells with `rung_done_med`, `rung_issue_med`, `ladder_mma` and CTA-0 reps), `x_p01_footprint/res_p01.json`.

**Limits.** The 128/136 branch boundary was not re-tested.

### Still open
- kind::i8 at N%16 == 8, N ≥ 40:
  - dense s8: 32 of 56 cells NOT-EVALUATED; dense u8: 50 of 56;
  - sparse s8: 54 of 56 NOT-EVALUATED;
  - u8 sparse: never run.
- Sparse forms never run: f16, e2m3, e3m2 and u8.
- Dense cells never run: e4m3 (and, per the review, s8) at M64/M128 N80/112/144/160/176/208/224/240.
- The block-scaled sparse SS N8 = 40 and TS N24 = 14:
  - their mechanism (SS N8 = 40 is also what a round-up to N16 would cost; not excluded for sparse forms);
  - an out-of-sample test of the candidates SS max(40, 32+N/2) and TS max(12, 8+N/4, N/2);
  - a replicate of o2_ss mxf4 N8.
- Block-scaled sparse value semantics:
  - with metadata at 264/448;
  - at the new N;
  - mxf4 TS sparse semantics.
  These need non-uniform data in the semantics instrument, or a sentinel reset in the timing kernel.
- The timing-kernel value gate has no D reset between cells, so carry-over passes (421 non-diagnostic here) count as hits. A sentinel reset, or excluding carry-over cells from the score, is needed before any "value-exact" claim from that kernel.
- Non-`.ws` M32 not tried: unscaled sparse; e5m2, e2m3, e3m2 and u8; f16 TS.
- TS-A layouts:
  - f16 for k ≥ 2;
  - s8 (the column-interleaved rival is not excluded);
  - the sub-byte TS-A K/lane map at M64 (fp6).
- fp4 D rows beyond m%4, and the SF-to-row map: scales were 1.0 throughout.
- Full-footprint gate not yet run for:
  - e2m3 and e3m2;
  - sparse and `.ws` forms at N%16 == 8;
  - cta_group::2.
- The cause of the sparse `.ws` N256 trap: N256 vs 16 KiB of B per MMA.
- E0038's hang cause.
- The mxf4nvf4 M-field width: no legality-only cell can decide it.
- The stale-D re-check of grouped gen/ cells covers 2 cells only.
- B300 (sm_103a): none of this section was run there.

## 2. .ws and cta_group::2: legality, cost laws out of sample, controls

Packages `x_p03_ws` (CORE 3) and `x_p04_cg2` (CORE 4, CORE 6). B200 only (sm_100a). Both ran cfg-only on existing E0590 cubins, with no KernelScope build. The only new binary is a 1-byte edit (`x_p04_cg2/cub/tc5x_cg2b_1_skip1.cubin`). Claims the package reviews marked WRONG or UNSUPPORTED are dropped or narrowed; each subsection lists them.

| package | CORE | boards (uuid prefix) | batches | items | cells | traps | billed GPU s (Σ `gpu_s`) |
|---|---|---|---|---|---|---|---|
| `x_p03_ws` | 3 | 9b0041e7 (b0), 06fc459a (b1) | 2 | 66 (b0 2, b1 64) | 64 untried + 64 in-launch control rows + 73 controls-item cells | 64, all 715; 1 more item refused by KernelBox before launch (24 buffers > 16) | 89.92 (10.63 + 79.29) |
| `x_p04_cg2` | 4, 6 | 778d5fdd (A), 63703f8e (B) | 2 | 49 (A 24, B 25) | 448 (A 419, B 29) | 20, all 715, all in B | 116.46 (34.83 + 81.63) |

- Ledgers: `x_p03_ws/gpu_ledger.jsonl` and `x_p04_cg2/gpu_ledger.jsonl`.
- An agent note in `x_p03_ws/subs.log` says an earlier probe submission (c06c67648f1d) was lost in a KernelBox restart. No raw output exists, so this is NOT-CHECKABLE. The submission is in neither ledger and its cost is unknown.

### 2.1 CORE 3: `.ws` legality at the 20 multiples of 8 E0590 never tried [A:E0591 sm_100a@B200]

**Question.** E0590 tried bf16 SS `.ws` (hws_ss) at 12 of the 32 multiples of 8 from 8 to 256. Nine trapped, and the legal set was exactly {64, 128, 256}. The other five `.ws` forms were tried at 3–6 N per (form, M) [A:E0590 sm_100a@B200]. E0590 left two claims NOT-EVALUATED (§2.4, §3.3, §3.13): "`.ws` N only {64,128,256}" and "a dense M=32 B_KEEP N sweep is impossible".
- Untried N: 8, 24, 40, 48, 56, 88, 104, 120, 136, 152, 160, 168, 176, 184, 200, 208, 216, 232, 240, 248.
- Plan: all six forms (hws/qws/iws × SS/TS) at M32/64/128; B_KEEP ladders at any newly legal N; out-of-sample re-scoring of the `.ws` rate, latency and B_KEEP laws.

**Instruments.**
- Cubins:
  - tc5_mma_all patch 3: hws_ss, hws_ts, qws_ss, iws_ss;
  - tc5x_misc2_3 patch 2: qws_ts, iws_ts;
  - tc5_mm2 patch 6: mm2_hws_ss_bkeep and plain.
- The ok item echoes cubin sha256 4058496f / fbd00dff / c8fea136, equal to each `*.patches.json` (`x_p03_ws/refs.json`).
- Cubins went as KernelBox staged refs. The 64-item payload was 0.11 MB; embedding the cubins in each item would have taken about 75 MB.

**Design and controls.**
- **Risky items.** Each risky item is one launch with two rows of the same kernel and M: an N64 control row, then the untried row.
  - The two rows differ only in the idesc N field (bits 17–22) and the gate column. This was checked for every planned row.
  - `salvage {on_error: true}` returns the outputs after a 715 (phase after_error). Each item therefore carries its own positive control, and the trap is pinned to the untried row. The control row is fully written in 148/148 CTAs, including its end-of-row bad/v0/smid words. The untried row has no words at all.
  - The controls item changes N between rows without trapping, which rules out "any mid-launch N change traps".
- **Conditional B_KEEP step.** The M32/M64 hws_ss items carried a mm2_hws_ss_bkeep ladder at [M,64] and [M,N]. It was set to run only if step 0 survived, and it never ran: salvage outputs 4–5 are all zero.
- **Controls item** (`x_p03_ws/raw/raw_b1.json` item 0): 8 steps packed into one cfg/res/dump triple with ptr offsets. KernelBox refuses more than 16 buffers per item (`x_p03_ws/raw/raw_b0.json` item 0: "worker layout has 24 buffers > 16").
  - The 6 `.ws` timing kernels at M32/64/128 × N64/128/256: 54 cells.
  - A value-gate negative control.
  - mm2 B_KEEP and plain at the 9 legal shapes: 18 cells.
- **Allocation.** 60 of the 64 risky slots went to hws_ss. The other 4 went to four of the other five forms; iws_ts got none.

**Untried cells** (`x_p03_ws/res_p03_ws.json` trap_cells; raw `x_p03_ws/raw/raw_b1.json`, `x_p03_ws/raw/raw_b0.json`)

| form (kind) | M | untried N run | result | in-launch N64 control: cy / single_done (148/148 CTAs, bad 0) | items |
|---|---|---|---|---|---|
| hws_ss (bf16 SS) | 32 | all 20 | 715 ×20 | 28 / 98 | b0 1 (N8); b1 1–19 |
| hws_ss | 64 | all 20 | 715 ×20 | 32 / 106 | b1 20–39 |
| hws_ss | 128 | all 20 | 715 ×20 | 48 / 136 | b1 40–59 |
| hws_ts (bf16 TS) | 64 | 8 | 715 | 28 / 88 | b1 60 |
| qws_ss (e4m3 SS) | 32 | 48 | 715 | 28 / 95 | b1 61 |
| iws_ss (s8 SS) | 128 | 24 | 715 | 48 / 139 | b1 62 |
| qws_ts (e4m3 TS) | 64 | 8 | 715 | 28 / 86 | b1 63 |

- The untried row completed in 0/148 CTAs in all 64 items.
- Every control-row value equals E0590 (`gen/res_fmt_ws.json`, `x_misc2/res_b3.json`) [A:E0590 sm_100a@B200].

**Controls item** (per-rung ladders of 32/64/128/256 MMAs: `x_p03_ws/res_p03_ws.json` controls). cy/MMA at N64/128/256, with single_done in brackets:

| form | M32 | M64 | M128 |
|---|---|---|---|
| hws_ss | 28/44/76 (98/114/146) | 32/48/80 (106/122/154) | 48/74/138 (136/168/232) |
| qws_ss | 28/44/76 (95/111/143) | 32/48/80 (103/119/151) | 48/74/138 (133/165/229) |
| iws_ss | 28/44/76 (101/117/149) | 32/48/80 (109/125/157) | 48/74/138 (139/171/235) |
| hws_ts | 28/44/76 (88/104/136) | 28/44/76 (88/104/136) | 42/74/138 (102/134/198) |
| qws_ts | 28/44/76 (86/102/134) | 28/44/76 (86/102/134) | 42/74/138 (100/132/196) |
| iws_ts | 28/44/76 (93/109/141) | 28/44/76 (93/109/141) | 42/74/138 (107/139/203) |
| mm2 hws_ss B_KEEP | 15/18/32 | 23/32/64 | 39/64/128 |

- mm2 plain equals the hws_ss row.
- D v0 = 23120 (bf16, 1445 MMAs × 16), 46240 (e4m3, s8) and 23056 (mm2, 1441 × 16).
- All 72 cells and their single_done values equal E0590 (`gen/res_fmt_ws.json`, `x_misc2/res_b3.json`, `x_misc2/res_item2.json`, `gen/res_mm2_coll.json`) [A:E0590 sm_100a@B200].
- Gate negative control: hws_ss M64 N128 with expect 15/MMA gives bad 37,888 = 148 × 128 × 2. Expect 16 gives 0. D is unchanged (23120).

**Laws** (rules 4b/4d)

| law | a-priori cells | hits / misses | discriminating cells | verdict |
|---|---|---|---|---|
| legality: bf16 SS `.ws` N ∈ {64,128,256} only (E0590 §3.3; NOT-EVALUATED there as a universal rule) | 60 | 60 / 0 | 60, against "every multiple of 8 is legal" (the cg1 non-`.ws` rule at M64/M128). E0590's 9 trapping N (of 12 tried) made the outcome likely | CONFIRMED for bf16 SS, N ≤ 256, M32/64/128 |
| `.ws` rate: SS M32 12+N/4, M64 16+N/4, M128 max(48, 10+N/2); TS M≤64 12+N/4, M128 max(42, 10+N/2) [A:E0590 sm_100a@B200] | 0 (no new legal cell among the 64 tested) | in-sample replication 54/54 | 0: the two SS-M128 readings, max(48, 10+N/2) and max(12+N/4, (M+N)/4, 10+N/2·[M128]), coincide at all 54 cells | out of sample NOT-EVALUATED |
| `.ws` single-MMA latency (E0590 §3.11a, 6 forms) | 0 | in-sample replication 54/54 | — | out of sample NOT-EVALUATED |
| `.ws` B_KEEP max(7+M/4, M·N/256) | 0 | in-sample 8/9; miss M32 N128, 18 vs 16 (the same miss as E0590) | — | REFUTED as stated (replicated); out of sample NOT-EVALUATED |

**Verdicts.**
- **CONFIRMED:** hws_ss traps 715 at all 20 untried N at M32, M64 and M128 (60/60).
- **CONFIRMED, scope N ≤ 256:** for bf16 SS `.ws` at M32/64/128, the legal N among all 32 multiples of 8 from 8 to 256 is exactly {64, 128, 256}.
  - The 20 N here are the complement of E0590's 12. E0590's cells: N16/32/96 in `gen/res_fmt_ws.json`; N72/80/112/144/192/224 in `x_misc2/res_item2.json` ws_N; legal 64/128/256.
  - Together they cover range(8, 257, 8) with no overlap.
  - N > 256 is untried; the idesc N field encodes up to 504.
- **CONFIRMED:** 4/4 other-form cells trap 715: hws_ts M64 N8, qws_ss M32 N48, iws_ss M128 N24 and qws_ts M64 N8.
  - That the iws_ss N24 trap is specific to `.ws` is an inference, not a test. E0590 ran i8 N24 only as i_ts M128 and as SS/TS M64; non-`.ws` i_ss M128 N24 was never run [A:E0590 sm_100a@B200].
- **NOT-EVALUATED:** "N only {64,128,256}" for hws_ts, qws_ss, qws_ts, iws_ss and iws_ts. Only 4 of their 300 cells at the 20 N were run.
- **B_KEEP: CONFIRMED for plain hws_ss, NOT-EVALUATED for B_KEEP itself.**
  - At M32, no multiple of 8 up to 256 other than 64/128/256 is legal for plain UTCHMMA.WS.
  - That a dense M32 B_KEEP sweep is impossible is an inference. B_KEEP uses the same idesc, but the B_KEEP form never ran at an untried N.
  - The M32 B_KEEP data stay 15/18/32.
- **NOT-EVALUATED:** B_KEEP ladders at a newly legal N. No such N exists for hws_ss.
- **CONFIRMED:** every hws_ss M128 point that separates max(48, 10+N/2) from max(32+N/4, 10+N/2) traps (items 40–44). These are N8/24/40/48/56, where the readings predict 48 against 34/38/42/44/46.
  - N72/80 also separate the readings and are illegal [A:E0590 sm_100a@B200].
  - So the two readings coincide at every legal bf16 SS M128 N ≤ 256.
- **CONFIRMED (method):** the trap is pinned to the untried row in 64/64 items.

**Narrowed or dropped per the review.**
- "iws_ss N24 trap is `.ws`-specific" (UNSUPPORTED): narrowed to an inference.
- "Dense M32 B_KEEP sweep impossible" (UNSUPPORTED for B_KEEP): narrowed to plain `.ws`.
- "218 of the remaining cells are informative" (UNSUPPORTED): replaced; see Still open.
- The 54 MB payload figure (WRONG): corrected to about 75 MB.
- "64 items per batch": not checkable, omitted.

**Limits.**
- **Provenance of the untried N.** Each risky item's untried N is known only from its plan file, because the cfg buffer was return-mode none and error items echo no input hash.
  - hws_ss M32 N8 (b0 item 1) rests on `x_p03_ws/plan_b0.json`, which the reconstructed `p03_b0.py` regenerated after the run.
  - That item's outputs pin only form and M (control row 28/98).
- **Salvage snapshots.** Salvage buffers are byte-identical within each (form, M) group, even across the two boards, because the kernel is fully deterministic.
  - Content alone therefore cannot show that each snapshot is that item's own post-error read.
  - Only the per-(form, M) control-row values anchor it.
- **Gate negative control.** It perturbs only the expected constant. With uniform fills it cannot reveal mapping errors. This limits semantic claims, not legality claims.
- **Allocation.** 60 of the 64 risky slots went to a form whose outcome was largely predicted. For the other five forms the question stays about 99% open.
- **Untested decode path.** The ok-item decode path for unpacked risky items was never exercised, because no risky item ran.

### 2.2 CORE 4: `cta_group::2` legality at N%16 == 8, a-priori SS/TS laws, 2-CTA sparse rates [A:E0591 sm_100a@B200]

**Instruments.**
- Cubins (`x_p04_cg2/cub/shas.json`; equal to the cubin_sha256 of every item that ran):
  - tc5x_cg2b_1 patch 1 (031e5aa1);
  - tc5x_cg2b_4 patch 1 (dacf34db);
  - tc5_mma_all patch 3 (4058496f).
- **Batch A:** 24 packed items, 419 cells, board 778d5fdd.
- **Batch B:** 25 items, 29 cells, board 63703f8e. Of these, 23 are isolated risky items and 2 are packed slow-pair items (3 cells each).
  - The 20 trapped items record neither a uuid nor a cubin sha, so their board and binary are known only from the plan.
- **Gate.** Both ranks, 128 lanes × 256 columns, 74 clusters. Columns [0, W) must equal nmma × expect, and every other column must keep the sentinel.
- **Pre-registration.** `x_p04_cg2/prereg.json` was written at 23:28:09Z, while both batches were in flight and before any result existed on the client. `x_p04_cg2/predictions.json` holds the CPU-validated W, nmma, gate counts and lane-0 col-0 value for every cell.

**4a. Legality at N%16 == 8** (`x_p04_cg2/res_B.json`, `x_p04_cg2/raw/B_0.json`, `x_p04_cg2/ana.json` legality)

| tag | cells | result |
|---|---|---|
| a_leg: 2-CTA dense, N72..248 | 16 isolated items covering all 12 N. Each of bf16, e4m3, s8, u8, tf32, nvf4, mxf8 and mxf4 appears 2×; each (SS\|TS, M128\|M256) appears 4×. Cells: bf16 SS M128 N72, TS M256 N248; e4m3 SS M256 N88, TS M128 N232; s8 SS M128 N104, TS M256 N216; u8 SS M256 N120, TS M128 N200; tf32 SS M128 N136, TS M256 N184; nvf4 SS M256 N152, TS M128 N168; mxf8 SS M128 N168, TS M256 N152; mxf4 SS M256 N184, TS M128 N136 | 16/16 715 |
| a_leg_sp2: 2-CTA sparse s8 SS | M128 N72, M256 N248 | 2/2 715 |
| a_leg_sp1: 1-CTA sparse s8 SS (mma_i_ss) | M128 N24, M128 N72, M64 N40 | N24 runs at 44.0 cy, bad 0; N72 and N40 trap 715 |
| c_sp16: 2-CTA sparse bf16 SS | M128 N16, M256 N16 | run, gate 0; 23 and 39 cy |

- Each trapping row differs from the legal row of the same kind/M/form at N+8 only in the idesc N field, the gate width W and an unused id. The reviewer regenerated the rows from `x_p04_cg2/p04_cells.py`.
- In-batch positive controls: the 5 batch-B items that ran (c_sp16 ×2, slow2, slow1 and a_leg_sp1 N24), all with gate 0.
- **CONFIRMED for these 16 cells:** 2-CTA dense N%16 == 8 traps at N72..248.
  - Score 16/16, pre-registered.
  - Against "N%16 == 8 is legal for every kind", all 16 cells discriminate. Against the cg1 rule (legal except kind::i8 at N ≥ 40), 12 discriminate; the 4 s8/u8 cells do not (computed here).
  - 368 of the 384 dense (kind × form × M × N) cells were not run individually: NOT-EVALUATED.
- **CONFIRMED 2/2:** 2-CTA sparse s8 traps at N%16 == 8. At N%16 == 0 it runs (batch A c_sp, gate 0).
- **CONFIRMED on 3 cells:** 1-CTA sparse s8 follows the dense kind::i8 rule.
  - No non-i8 sparse cell at N%16 == 8 with N ≥ 40 was run, here or in E0590 (`gen/res_sp_ss.json`).
  - The data therefore cannot tell "the i8 rule" from "sparse traps at N%16 == 8, N ≥ 40 for every kind": 0 discriminating cells.
- **Sparse s8 M128 N24 = 44.0 on all 148 CTAs.** This equals the 1-CTA sparse law max(F_M, M/4+N/2) = 44 [A:E0590 sm_100a@B200].
  - The prediction was not pre-registered. Linear interpolation of the in-sample N16 (40) and N32 (48) points also gives 44, so the cell does not discriminate.
  - It does show that the sparse bit took effect: the dense law gives 39.
- **CONFIRMED:** 2-CTA sparse bf16 SS N16 is legal: M128 23 cy, M256 39 cy, gate 0.
- **Limits.**
  - Batch B's positive controls cover only the 2-CTA h_ss/h_ts and the 1-CTA mma_h_ts/mma_i_ss forms. The legal-N contrast for the q/i/qs/o2 SS and TS forms comes from batch A (another board) and from E0590.
  - o4_ts ran at no legal N in this package.
  - The 1-CTA gate checks only columns 0 and N−1.

**4b. A-priori tests of the 2-CTA SS refit, the M256 table and the TS laws** (`x_p04_cg2/res_A.json`, with per-cluster done arrays; `x_p04_cg2/ana.json` b rows, with rung_done_med and rung_done_cl0_reps over 32/64/128/256 MMAs)

Cells never run before:
- b_ss_new: e4m3/s8/mxf8/mxf4 at SS N144/160/176/208/224/240, 24 per M.
- b_ss_kind: f16/tf32/e5m2/e2m3/e3m2/e2m1/u8 at SS N16/32/48/80/96/112/128/144/160/176/192/208/224/240, 98 per M.
- b_ts_new: e4m3/s8/mxf8/mxf4 at TS N48/80/112/144/160/176/208/224/240, 36 per M.

Tolerance is 0.01, or 0.05 for non-integer table entries.

| law (pre-registered) | cells | hits / misses | discriminating cells | verdict |
|---|---|---|---|---|
| SS M128 refit max(N/4, 16+N/8+[N≤96]) (in-sample 86/86 [A:E0590 sm_100a@B200]) | 122 | 122 / 0 | 14, against the old law: N112/N128 × the 7 b_ss_kind kinds, refit 30/32 vs old 31/33. The 24 b_ss_new cells sit in the N/4 regime that every candidate shares | CONFIRMED out of sample, on 14 discriminating cells |
| SS M256 measured table at N16/32/48/64/80/96/112/128: 39, 39, 41, 43 (43.337 block-scaled), 45.337 (46 block-scaled), 49.332, 56, 64; N/2 from N144 [A:E0590 sm_100a@B200] | 122 | 122 / 0 | 14, against the old law (N80/N96 × 7 kinds). The table is a lookup, so it tests kind independence, not generalisation in N | CONFIRMED (kind independence) |
| old SS M128 max(17+N/8, N/4) | 122 | 108 / 14; misses at N112 and N128 × f16/tf32/e5m2/e2m3/e3m2/e2m1/u8 | — | REFUTED again |
| old SS M256 max(39, 35+N/8, N/2) | 122 | 108 / 14; misses at N80 and N96 × the same 7 kinds | — | REFUTED again |
| TS M128 max(13, 10+N/8, N/4) [A:E0590 sm_100a@B200] | 36 | 36 / 0 | 4, against max(13, N/4): N48 × 4 kinds, 16 vs 13 (computed here). The other cells are in the N/4 regime | CONFIRMED |
| TS M256 max(12, N/2) [A:E0590 sm_100a@B200] | 36 | 36 / 0 | 0, against N/2: every cell has N ≥ 48, so the floor is inactive (computed here) | CONFIRMED; tests kind independence only |

- **The non-integer M256 rates hold on the 7 new kinds:** 45.337 at N80 and 49.3315 at N96, in every cluster. For example, u8 M256 N80 has rungs [1594, 3046, 5946, 11750].
  - Issue-interval stamps were not analysed for these kinds.
- **The M128 N112/128 shortfall (30/32) also holds on the 7 new kinds.**
- **Gate:** all 415 non-control 2-CTA cells that ran pass on both ranks: 410 in A (including skip1_pos_nostamps) and 5 in B.
  - bad_val, bad_sent and bad_own are all 0, nmma equals the host nmma, and v00 = nmma·expect in all 74 clusters (`x_p04_cg2/ana.json` gate_fail = []).
- **Limits.**
  - Fills are uniform, so the gate checks MMA count and D footprint, not operand or row mapping.
  - `x_p04_cg2/mk_verdicts.py` hard-codes CONFIRMED for 4b-1, 4b-2, 4b-4, 4c-4 and 6-1. Those verdicts rest instead on the reviewer's independent re-decode of `x_p04_cg2/raw/A_0.json` and `x_p04_cg2/raw/B_0.json`, which agrees with them.
  - The script's count of "419 + 6" gated cells is wrong; the correct count is 415.

**4c. 2-CTA sparse rates** (`x_p04_cg2/res_A.json` tag c_sp, `x_p04_cg2/res_B.json` tag c_sp16; per-rung data in `x_p04_cg2/ana.json` c rows)

The candidates were pre-registered when only N64 and N256 had been measured (E0590 `x_cg2b/res_legal_sp.json`). Every candidate fits both of those points, so every new cell is out of sample.

| candidate | hits / misses | named misses (measured vs predicted) | verdict |
|---|---|---|---|
| TS N/2 (N ≥ 32; M128 and M256) | 16 / 2 | bf16 N32 at M128 and M256: 18 vs 16 | REFUTED |
| SS M128 max(39, N/2) | 15 / 13 | N16 23 vs 39 (bf16); N32 28 and N48 34 vs 39; N80 44 vs 40; N96 50 vs 48 (bf16/e4m3/s8 each) | REFUTED |
| SS M128 max(39, 31+N/8, N/2) | 15 / 13 | the same cells; N80 44 vs 41 | REFUTED |
| SS M256 max(51 \| 52 block-scaled, N/2) | 10 / 36 | every cell from N16 to N160, e.g. N32 43 vs 51, N112 66 vs 56, N160 82 vs 80; hits only at N192/224 | REFUTED |
| SS M256 max(51 \| 52, 43+N/8, N/2) | 10 / 36 | the same cells, e.g. N80 55 vs 53, N96 60 vs 55 | REFUTED |

The two M128 candidates differ only at N80 (40 vs 41), and both miss there. The two M256 candidates differ only at N80/96/112.

cy per instruction per SM pair; every value is an integer slope. Starred columns are E0590 cells [A:E0590 sm_100a@B200]:

| form | 16 | 32 | 48 | 64* | 80 | 96 | 112 | 128 | 160 | 192 | 224 | 256* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SS M128 (bf16/e4m3/s8) | 23 | 28 | 34 | 39 | 44 | 50 | 56 | 64 | 80 | 96 | 112 | 128 |
| SS M256 (bf16/e4m3/s8) | 39 | 43 | 47 | 51 | 55 | 60 | 66 | 71 | 82 | 96 | 112 | 128 |
| SS M256 (mxf8/nvf4) | — | 44 | 48 | 52 | 56 | 60 | 66 | 71 | 82 | 96 | 112 | 128 |
| TS M128 = TS M256 (bf16) | — | 18 | 24 | 32 | 40 | 48 | 56 | 64 | 80 | 96 | 112 | 128 |

The N16 cells are bf16 only. Example rungs: SS M256 N96 bf16 = [2054, 3974, 7814, 15494].

- **Kind independence (observed):** bf16, e4m3 and s8 are equal at all 9 new N, at both M128 and M256. Block-scaled M256 is the dense rate +1 at N32..80 and equal to it from N96.
- **Logical % of peak** (sparse counts 2·K; computed here):
  - SS M256: N16/32/48 = 41.0 / 74.4 / 102.1%; N64 is 125.5% [A:E0590 sm_100a@B200].
  - SS M128 (64 rows/SM): N16/32/48/64 = 34.8 / 57.1 / 70.6 / 82.1%.
- **In-sample descriptions only (NOT-EVALUATED; no prediction tested):**
  - SS M256 = 35+N/4 at N16..80 (5/5); block-scaled 36+N/4 (4/4).
  - N/2 from N112 (M128) and from N192 (M256).
  - TS = N/2 from N48, with 18 at N32.
  - M256 N96..160 (60, 66, 71, 82) and M128 N16..96 (23, 28, 34, 39, 44, 50) fit no law tested.
- **Limits.** Uniform fills make sparse D equal to dense D, so evidence that sparse executed rests on rate differences and on the M128 half-lane footprint.
  - At M256 N16 the sparse rate equals the dense rate (39), so that cell alone does not show that sparse executed.
  - The M128 N16 cell does show it: 23 against the dense 19, and its footprint passes.

**Narrowed or dropped per the review.**
- "Batch B = 25 isolated risky items" (WRONG): corrected to 23 isolated items plus 2 packed slow-pair items.
- The 44 cy "out-of-sample bonus": narrowed; it was not pre-registered and does not discriminate.
- The gated-cell count: corrected from 419 + 6 to 415.

### 2.3 CORE 6: same-board slow pairs and device-side gate controls [A:E0591 sm_100a@B200]

**6.1 Slow SM pairs** (`x_p04_cg2/ana.json` slow, with per-cluster and per-SM slopes; per-cluster done arrays in `x_p04_cg2/res_A.json` and `x_p04_cg2/res_B.json`; tags slow2_* on cg2b_h_ts and slow1_* on mma_h_ts)

Design: in each batch, on one board, the package ran:
- 2-CTA bf16 TS N16: slow2_a and slow2_b at M128, slow2_m256 at M256;
- 1-CTA bf16 TS N16: slow1_a and slow1_b at M128, slow1_m64 at M64, with smid recorded.

| board | slow 2-CTA pairs (cluster) | 2-CTA slope, slow vs board median | 1-CTA TS N16, all 148 SMs (including the slow-pair SMs) |
|---|---|---|---|
| 778d5fdd (A) | (16,17) cl 11; (20,21), (22,23), (24,25), (26,27), (28,29), (30,31) cl 13–18 | M128 14 vs 13; M256 13 vs 12 | 9.0 (M128 ×2, M64) |
| 63703f8e (B) | (20,21) cl 13; (26,27), (28,29), (30,31) cl 16–18 | M128 14 vs 13; M256 13 vs 12 | 9.0 (M128 ×2, M64) |

- **CONFIRMED on 2 boards:** on the same board, the SMs of the slow 2-CTA pairs run 1-CTA bf16 TS N16 at the board value, 9.0.
- **"The slowdown is 2-CTA-only": UNSUPPORTED.** The 1-CTA comparator runs at 9 cy/MMA, a different binding limit from the 13-cy 2-CTA stream. A resource that is slow on these SMs but not saturated at 9 cy would give the same data.
  - What the data support: the slowdown is not visible in 1-CTA bf16 TS N16 (M128, M64) on the same SMs.
- **Membership.** Board A has slow clusters 11 and 13–18, E0590's b22c5753/926ba22a pattern [A:E0590 sm_100a@B200]. Board B has clusters 13 and 16–18, a new pattern. Both lie inside SM16–31.
- **Limits.** slow2_a and slow2_b share one launch and one cluster placement, so they are not independent replicates. Scope: bf16 TS N16 only.

**6.2 Device-side gate controls** (`x_p04_cg2/res_A.json`, `x_p04_cg2/ana.json` ctl, `x_p04_cg2/skip_edit_report.json`). Every control hit its pre-registered count exactly, on both ranks and in all 74 clusters.

| control | how | predicted = measured (per rank) |
|---|---|---|
| skip1_M256 | The first stamped UTCHMMA.2CTA becomes `@!UPT`. This is one byte (offset 873457, 0x75 → 0xf5, guard bit 15 = negate), in SASS row 1159 only; the new sha is ad5d92cc. Cell M256 N64 | bad_val 606,208 = 74·128·64; bad_sent 0; D = 24128 = 1508·16 in every cluster; nmma counts 1509 |
| skip1_M128 | same binary, M128 N64 | bad_val 303,104 = 74·128·32; bad_sent 0; D = 24128 |
| skip1_pos_nostamps | same binary with stamps off, so the edited MMA is never reached | 0 / 0; nmma 1445; D = 23120 |
| ctl_dev_footprint_M256 | idesc N80 against gate width W64 | bad_sent 151,552 = 74·128·16; bad_val 0 |
| ctl_dev_footprint_M128 | idesc N96 against W32 | bad_sent 151,552; bad_val 0 |
| ctl_expect | host-set expect 16.5 instead of 16 | bad_val 606,208 |
| ctl_pos | unchanged cell | 0 |

- **CONFIRMED:** one predicated-off 2-CTA MMA is detected in every live D cell on both ranks. This is the device-side negative control that E0590 lacked.
  - `@!UPT` on UTCHMMA.2CTA suppresses that MMA on both CTAs: D lacks exactly one MMA's contribution, and nothing is written outside [0, W).
- **CONFIRMED:** M128 2-CTA writes 128 lanes × N/2 columns per CTA on each rank.
  - The alternatives predict other counts: N columns per CTA would give bad_sent 606,208, and 64 lanes × N would give bad_val 151,552 plus bad_sent 303,104.
  - The rates (45.34 at N80, 29 at N96) match the idesc N, so the device honoured the wider N.
- ctl_expect tests the device comparator against a host constant; it does not simulate a fault on the device.

### Still open
- **`.ws` legality, other forms.** The 20 N E0590 never tried remain open for hws_ts, qws_ss, qws_ts, iws_ss and iws_ts at M32/64/128: 296 cells, NOT-EVALUATED. Run N8/24/48 per form and M first.
  - 78 of the iws cells (N%16 == 8 with N ≥ 40) are ambiguous only if they trap, because the kind::i8 rule also predicts a trap there. That rule was measured only at M64/M128. A pass at any of these cells would refute the `.ws` rule.
- **`.ws` at N > 256.** Untried for every form; the idesc N field encodes up to 504.
- **B_KEEP at an untried N** was never executed. One item with mm2_hws_ss_bkeep at M32 N8 as step 0 would turn "dense M32 B_KEEP sweep impossible" from an inference into a measurement.
- **Out-of-sample `.ws` laws.** The `.ws` rate and latency laws and max(7+M/4, M·N/256) can be scored out of sample only if some other-form `.ws` cell turns out to be legal.
- **2-CTA N%16 == 8.** 368 of the 384 dense cells were not run individually. 2-CTA sparse at N%16 == 8 was run only for s8, at 2 cells.
- **1-CTA sparse N%16 == 8.** Whether the trap is specific to i8 is untested; it needs a non-i8 sparse cell at N ≥ 40.
- **2-CTA sparse.**
  - Not run: TS at N16, tf32 rates (in sample only at N64/256) and mxf4 rates. mxf4 2-CTA sparse legality is unknown.
  - No law exists. The in-sample descriptions need an a-priori test: M256 35+N/4 and block-scaled 36+N/4 at N ≤ 80; N/2 from N112 at M128 and from N192 at M256; TS N/2 from N48.
  - M256 N96..160 and M128 N16..96 are unexplained.
  - Rate does not show that sparse executed at M256 N16.
- **Slow SM16–31 pairs.** Before the slowdown can be called 2-CTA-only, a 1-CTA comparator running at 13 cy/MMA or more on the same SMs is needed. SS and the other kinds have not been compared on the same board.
- **2-CTA gate scope.** It covers MMA count and footprint only, because fills are uniform. Operand and row mapping at the new kinds and N are unchecked.
- **3-MMA cycle.** Issue-interval stamps for the 7 new kinds at M256 N80/96 were not analysed. The mechanisms of the 3-MMA cycle and of the M128 N112/128 shortfall remain open.
- **Harness provenance.** Trapped items echo no input hash and no cubin sha, so a trapped cell's N and binary rest on plan files. The `x_p04_cg2` trapped items have no salvage and also echo no gpu uuid, so their board too rests on the plan; the `x_p03_ws` trapped items echo the uuid through salvage. Echoing all three would make trap cells self-contained.

## 3. Multiple issuers, two CTAs per SM, commit (UTCBAR) timing

Packages `x_p05_issuers/` (p05_issuers) and `x_p06_commit/` (p06_commit), B200 sm_100a, all 148 SMs unless noted. Each package's independent review overrides its agent's findings; claims a review marked WRONG or UNSUPPORTED are dropped or narrowed below. This section adds four CPU-only re-derivations, saved in the package dirs: `x_p05_issuers/s3_desync_audit.py` → `x_p05_issuers/res_s3_desync_audit.json` (mbarrier-phase audit of every multi-issuer launch in E0590 and E0591), `x_p05_issuers/s3_two_rederive.py` → `x_p05_issuers/res_s3_two_rederive.json` (two-CTA concurrency binning, SM-window fits, M64 stale-lane rule), `x_p06_commit/s3_ctl_decode.py` → `x_p06_commit/res_s3_ctl_decode.json` (static control words of the commit kernels) and `x_p06_commit/s3_ctl_decode2.py` → `x_p06_commit/res_s3_ctl_decode2.json` (static stalls of the UTCBAR streams, and of x_alloc's a2_cm loop from E0590 `x_alloc/tc5x_alloc_8_patched_dis.txt`).

| package | KernelScope builds | GPU batches | items | billed GPU s = Σ gpu_s (`gpu_ledger.jsonl`) | traps / refusals |
|---|---|---|---|---|---|
| p05_issuers | 1: `tc5x_p05_issuers_1` (mm3_* ×8, two3_* ×3) | 2 | 8 (7 + 1) | **57.48** (41.95 + 15.53) | 0 traps, 0 hangs, 0 rendezvous timeouts. 1 harness refusal: batch-0 item I7 (6 steps × 3 buffers = 18 > 16), re-run as one 5-step item without the two3_h_ts 1-CTA step. 139 + 25 cells ran |
| p06_commit | 2: `tc5x_p06_commit_1` (7 kernels), `tc5x_p06_commit_2` (mbs) | 2 | 12 (11 + 1) | **60.43** (44.1 + 16.33) | 6 deliberate 715 probes (5 cg2err shape cells, UTCBAR.MULTICAST mask 1 without a cluster); 0 hangs |

### 3.1 p05 CORE 5a — multi-issuer rates at the untested shapes, and every issuer's D

**Tested.** 2, 3 or 4 issuing warps per CTA (ni = 2/3/4), each writing its own D from a distinct A. These are the gaps E0590 §3.5 left open:
- ni ≥ 3 at N ≥ 128 (384–512 D columns);
- 2 warps at N256 (512-column allocation);
- plain .ws SS/TS;
- block-scaled SS (qs mxf8, o2 mxf4, o4 nvf4);
- per-issuer D;
- TS `.A_REUSE.A_KEEP` with 1/2/4 issuers and a distinct TMEM A per warp.

**Design and controls.** The new kernel mm3 (`x_p05_issuers/gen_p05.py` → `p05.cu`) is the E0590 mm2 ladder: 16 unrolled MMAs per loop, rungs of 32/64/128/256 MMAs per warp, 3 reps; rep median, OLS per CTA, median over 148 CTAs. It adds:
- absolute SR_CLOCKLO stamps per rung, rep and warp;
- a 0x7fc0dead prefill of D;
- per-issuer readback of columns 0 and N−1 on every valid lane of every CTA (CTA 0 dumps all 128 lanes).

mm3 has the same opcodes and modifiers as mm2 (`x_p05_issuers/dis/mma_opcode_summary.json`). It is **not** byte-identical (review): all 16 core UTCHMMA words differ in the D-tmem UR field (and in control bits on MMAs 1–3), and the loop counter is R31, not R8. Controls: NEG_perm (expectations swapped between issuers), NEG_gapcol (reads one column past each D), sameA, and a duplicate replica.

**Law (a priori, E0590 §3.5):** per-SM cy at ni > 1 equals per-SM cy at ni = 1 for the same (form, M, N), and per-warp cy = ni × per-SM. Rival: a per-warp issue limit (per-SM cy = law/ni). **Score: 93/93 multi-issuer cells, 0 misses, 93 discriminating** (92 against the ni = 1 cell of the same launch, 1 — hws_ss M64 N256 ni4 — against the E0590 law; 13 of the 93 are control or duplicate cells: 8 NEG_perm, 1 NEG_gapcol, 3 sameA, 1 replica_dup). min = max over 148 CTAs in every cell. CONFIRMED [A:E0591 sm_100a@B200].

| gap | cells | per-SM cy/MMA (= the ni=1 value) |
|---|---|---|
| ni ≥ 3 at N128 (512-column alloc) | h_ss M128 ni3/ni4, M64 ni4; hws_ss M128 ni4; h_ts M128 ni3; hws_ts M128 ni3 | 64 / 64 / 74 / 64 / 74 (per warp: 256 SS ni4, 296 .ws ni4, 192 TS ni3) |
| 2 warps at N256 (512-column alloc) | h_ss M128 / M64; hws_ss M128 | 128 / 128 / 138 |
| .ws SS, ni 2/4 (14 cells) | M32 N64 / N256; M64 N64 / N128 / N256; M128 N64 / N128 / N256 | 28 / 76; 32 / 48 / 80 (no ni=1 cell; equals the E0590 law); 48 / 74 / 138 |
| .ws TS, ni 2/3/4, per-warp TMEM A (10 cells) | M32 N64 / N256; M64 N128; M128 N64 / N128 | 28 / 76; 44; 42 / 74 |
| block-scaled SS M128, ni 2/4 (15 cells) | qs / o2 / o4 at N16 / N64 / N128 (N256 at ni1 only) | 39 / 48 / 64 (128), identical across the three kinds |
| TS A_KEEP, ni 1/2/4 (item I2) | M128 N16 / N64; M64 N16 | 9 / 32 / 9 |

- **ni = 4 TS at N ≥ 128: NOT-EVALUATED.** It cannot fit in one CTA: the mm3 TS D budget is 384 columns (SF at 256–383, A at 384–511). ni = 3 was measured instead.
- **Every issuer's D is exact.** CONFIRMED [A:E0591 sm_100a@B200]:
  - **49 replica cells of the E0590 mm2_multi grid** (h_ss M64/M128 N16–256, h_ts M64/M128 N8–128, ni 1/2/4 plus ni3). With A = 1/2/3/4 per warp, D = 1441·16·a = 23056 / 46112 / 69168 / 92224. bad 0 and sentinel 0 over 18944 lanes per issuer (9472 at M64). The CTA-0 dumps match lane by lane.
  - **69 more cells** (512-column, .ws, block-scaled): exact. Block-scaled values reach 368896 (o4).
  - **TS A_KEEP with a distinct TMEM A per warp:** every issuer is exact (10 cells), so no warp consumed another warp's A collector.
  - **Negative controls (9 cells) fail as designed:** NEG_perm gives bad 18944/18944 on every issuer; NEG_gapcol gives bad = sentinel = 18944/18944.
  - **M64 non-.ws D** occupies lanes 0–15 of each quadrant for every issuer; lanes 16–31 keep the sentinel (26 cells).

**Evidence.**
- `x_p05_issuers/res_p05.json`: per cell, rung_SM_span_med, rung_done_med_per_warp and value counts.
- Raw: `x_p05_issuers/raw/raw_p05_0.json`. Cfg rows: `x_p05_issuers/plan_p05.json`. Verdicts: `x_p05_issuers/verdicts.json`.

**Review limits.**
- Every scale factor is 1.0 (the o2 and o4 dumps are byte-identical), so SF application is not tested.
- D is checked at columns 0 and N−1 only.
- TS A_KEEP timing cannot separate keep from reload: plain TS already runs at 9/32.
- The 49 replica cells stand in for the mm2 artifact, whose warps 1–3 were never read.
- `items_meta_p05.json` was overwritten with the batch-"two" metadata. Decoding batch 0 needs `plan_p05.json`, which was verified against the sha256 of the cfg buffers sent.
- Some verdict text in `make_verdicts.py` is typed by hand.

### 3.2 p05 CORE 5b — start skew, finish order, fairness, and the mbarrier phase-flip defect

**Start skew is 0 cy** in every rung, rep and CTA of all 93 cells. The clear block shows exactly ni − 1 cy. CONFIRMED [A:E0591 sm_100a@B200].

**The defect.** The review found it in the source; this section confirms it in source and raw.
- Three kernel families execute `phase ^= 1; ph31 = phase << 31;` in **every** warp, after the clear block and after each rep: mm3 (`x_p05_issuers/gen_p05.py`), the E0590 mm2 ladder_kernel (`gen/gen_mma2.py`) and the cs_* kernels (`x_misc2/gen_coll2.py`, `gen_pred.py`).
- Only warps < nissue commit to their own `mbar[warp]`.
- A warp that was a non-issuer in an odd number of earlier cfgs of the same launch (13 flips per cfg) therefore waits on the parity of a phase that has already completed. Its TRYWAIT returns at once, and its t2 is not its completion.
- Warp 0 issues in every cfg, so it is never desynced.
- The two-CTA kernels are free of the defect: they have one mbarrier per CTA and only warp 0 issues and waits, and two3 flips only when it issued.

**Desync predicted from source, checked against raw** [A:E0591 sm_100a@B200]. The mechanism is post hoc: the p05 review stated it on the mm3 and mm2_multi raw. The cs, pred and B300 rows were first checked in this section, so they are out of sample (21 discriminating cells: pred 7, B300 14).

| launch source | multi-issuer cells | predicted desynced | synced cells: spread exactly 2(ni−1) cy at every rung, rep and CTA | desynced cells: every desynced warp "finishes" before every synced warp (all CTAs, rungs, reps) | max-over-warps per-SM cy = warp-0-only value |
|---|---|---|---|---|---|
| E0591 mm3 `x_p05_issuers/raw/raw_p05_0.json` | 93 | 51 | 42/42 | 51/51 | 93/93 |
| E0590 `gen/raw_mm2_multi_0.json` | 29 | 20 | 9/9 | 20/20 | 29/29 |
| E0590 `x_misc2/raw/raw_cs_0.json` | 24 | 0 | 24/24 | — | 24/24 |
| E0590 `x_misc2/raw/raw_pred_0.json` | 22 | 7 | 15/15 | 7/7 | 22/22 |
| E0590 `x_b300/raw_mm2_multi103_0.json` [A:E0591 sm_103a@B300] | 28 | 14 | 14/14 | 14/14 | 28/28 |

- **Score: 196/196 cells match.** 92 cells discriminate: the desynced cells, where the model names the early warps from the cfg order alone. In the synced cells the model and the no-defect rival agree.
- **What a desynced warp's t2 times (post hoc).** In the mm2/mm3 ladder kernels, a desynced warp's t2 − t1 at the 256-MMA rung is exactly 4·(ni·per-SM cy) − 16 on every sample in 103/103 desynced warps (89 on B200, 14 on B300); for example h_ss M128 N16 ni2 gives 296 = 4·78 − 16. Its TRYWAIT passes on a completed phase, so t2 marks the end of its own UTCBAR issue (inference: commit acceptance, not completion). In mm3 a desynced warp's t2 precedes the earliest synced warp's t2 by 0.79–4.5 of its own MMA times (3.2–9.6 per-SM MMA times; 61 warps). The cs_p* (pred) desynced warps do not follow the 4·(ni·per-SM) − 16 relation.

**Fairness: CONFIRMED, on synced cells only** [A:E0591 sm_100a@B200]. In the 90 synced B200 cells (42 + 9 + 24 + 15), the issuers' finish spread is exactly 2(ni − 1) cy at every rung from 32 to 256 MMAs per warp. Each issuer therefore gets an equal long-run share, and each issuer's completion slope is ni × per-SM.

**Observation order** (absolute stamps, 42 synced mm3 cells). Issuers see their barriers in consecutive 2-cy slots, in cyclic warp order:
- ni = 2: warp 1, then warp 0. Every sample in 21/24 cells; both orders occur in the 3 N256 512-column cells.
- ni = 3/4: rotations of 0 → 1 → 2 (→ 3), with a varying first warp.

This is the order in which barriers are observed. Pipe completion order is NOT-EVALUATED.

**Retracted** (review: WRONG):
- "lag bounded at 11.5 MMA-times";
- "warp 1 finishes 162 cy before warp 0 (h_ss M128 N16 ni2)";
- "finish spread is bimodal and history-dependent";
- "deterministic over 148 SMs" (23/51 desynced cells show 2–3 distinct per-CTA values);
- "open: mechanism of the bimodal spread".

**Not evidence** (review: numbers reproduce, reading does not): "the E0590 mm2_multi raw agrees" (warp 1 or 2 first, warp 0 last in all 444 samples of 29 cells) repeats the artifact.

**Evidence.** `x_p05_issuers/res_s3_desync_audit.json` (script `x_p05_issuers/s3_desync_audit.py`), `x_p05_issuers/res_p05.json`, `x_p05_issuers/res_existing.json`.

**Limits.**
- The agent's no-growth fairness gate cannot reject a constant offset, and it passed all 51 desynced cells.
- Fairness rests on 90 synced B200 cells. In the 48 E0590 cells the spread is of warp-relative t2 − t0 (no absolute stamps); start skew is measured as 0 only in mm3.

### 3.3 Which E0590 numbers the phase-flip defect touches

| E0590 quantity (section) | kernel / launches | desynced | verdict |
|---|---|---|---|
| per-SM cy of the 47 mm2_multi cells; law table 47/0; H-05 (§3.5, §3.2, §0.9) | mm2 ladder; max-over-warps rung medians ÷ ni | 20/29 multi-issuer cells | **stands**: warp 0 alone (never desynced) and the synced warps alone both give the published value in 29/29, Δ = 0 |
| per-warp slope = ni × per-SM, 47/47 (§3.5, H-05) | same | 20/29 | stands numerically; IMPRECISE: in those 20 cells the desynced warps' slope does not time completion |
| per-warp fairness and queue order (§3.5, NOT-EVALUATED, "only medians are stored") | same | 20/29 | the raw does store every warp's per-rep t1 − t0 / t2 − t0, but the 20 desynced cells are unusable; the 9 synced cells give spreads of 2 / 6 cy |
| collector under concurrent issuers, `x_misc2/res_cs.json` (10 A + 14 B cells, per-issuer D; §3.5, §3.6, §4.9) | cs_kk / cs_bb, same flip code | **0/24**: each ni comes in pairs, so non-issuer counts stay even | stands, per-warp data included |
| mixed roles, `x_misc2/res_pred.json` (46/44, 62.5/56.75; §3.5) | cs_p* | 7/22 | per-SM stands (22/22) |
| TS A_KEEP with 2/4 issuers, `x_misc2/res_b4.json` (9 / 32; §3.5, §3.6, §4.9) | mm2 ladder, one cfg per launch (28 launches) | 0 | stands |
| B300 multi-issuer, `x_b300/res_mm2_multi103.json`, including A_KEEP 32 → 48 / 72 (§6.4) | mm2 ladder (sm_103a) | 14/28 (including A_KEEP K=64 ni2/ni4) | per-SM stands (28/28) [A:E0591 sm_103a@B300]; per-warp slope IMPRECISE as above |
| two-CTA cells, `x_misc2/res_two.json` and `res_two_ak.json` (§3.5, §5.13) | two_kernel: one mbarrier, warp 0 only | — | not affected |
| D values (v0 and per-issuer readbacks) | read after the post-ladder __syncthreads + fence | — | not affected; the mm3 replicas are exact in the desynced cells too |

**Why the per-SM rate survives.**
- Warp 0 waits for its true completion before every __syncthreads, so no rep starts while the pipe is still busy.
- Every desynced warp observes before every synced warp, so max-over-warps is always a synced warp: the desync adds 0 cy to it at every rung.
- The slope is therefore untouched.

### 3.4 p05 CORE 3 — two CTAs per SM: per-rung overlap, SM-window rate, single latency next to a partner, M64 gate

**Tested.** Per-rung overlap and rendezvous skew of two co-resident CTAs; per-SM cy without the short-rung bias; and why the E0590 A_KEEP M128 N16 single took 151 cy instead of 112.

**Design.**
- Kernels two3_{h_ss, h_ts, h_ss_ak} (`x_p05_issuers/gen_p05.py`). They follow the E0590 two_kernel scheme (`x_misc2/gen_coll2.py`): `__launch_bounds__(128,2)`, a 256-column alloc + relinquish, and a per-SM rendezvous before every block.
- New: absolute SR_CLOCKLO stamps per rung (both CTAs read the same SM clock) and rank = arrival order.
- Single reps carry a programmable partner load: rep 0, partner issues 1 MMA; rep 1, partner idle; rep 2, 16 MMAs; rep 3, 4 MMAs.
- Scale: 296 CTAs = 148 SM pairs; 14 two-CTA cells plus 11 one-CTA baselines; 0 rendezvous timeouts.
- The TS 1-CTA baseline was dropped in the re-run, so the TS law is E0590's.

| cell | rung overlap, 32-MMA / 256-MMA (median) | start skew median / p90, range over rungs (cy) | 1-CTA law | SM-window per-SM cy, 4 / 3 / 2 pt | single, partner idle | single, partner single within ±20 cy (n SMs) | excess | all-SM median (agent's statistic) |
|---|---|---|---|---|---|---|---|---|
| h_ss M128 N16 | 0.795 / 0.974 | 254–291.5 / 370–451 | 39 | 39 / 39 / 39 | 112 | 151 (3) | +39 | 112 |
| h_ss M128 N64 | 0.796 / 0.978 | 263–309 / 458–597 | 48 | 48 / 48 / 48 | 136 | 184 (23) | +48 | 136 |
| h_ss M128 N128 | 0.838 / 0.982 | 216–296 / 600–623 | 64 | 64 / 64 / 64 | 168 | 232 (23) | +64 | 168 |
| h_ss M128 N256 | 0.930 / 0.995 | 66.5–198.5 / 463–558 | 128 | 128 / 128 / 128 | 232 | 360 (33) | +128 | 232 |
| h_ss M64 N64 | 0.730 / 0.978 | 140.5–274 / 563–706 | 32 | 32 / 32 / 32 | 120 | 152 (32) | +32 | 120 |
| h_ss M64 N256 | 0.936 / 0.995 | 65–145 / 431–544 | 128 | 128 / 128 / 128 | 216 | 344 (34) | +128 | 216 |
| h_ts M128 N16 | 0.107 / 0.975 | 56–287 / 461–537 | 9 | 8.997 / 9 / 9 | 78 | 86 (70) | +8 | 79 |
| h_ts M128 N64 | 0.765 / 0.977 | 99.5–218 / 464–620 | 32 | 32 / 32 / 32 | 102 | 134 (3) | +32 | 102 |
| h_ts M128 N128 | 0.835 / 0.986 | 78–239 / 418–508 | 64 | 64 / 64 / 64 | 134 | 198 (9) | +64 | 134 |
| A_KEEP M128 N16 | 0.606 / 0.999 | 8–229.5 / 360–504 | 39 (plain) | 41.115 / 39.334 / 39.000 | 112 | 151 (108) | +39 | 151 |
| A_KEEP M128 N32 | 0.932 / 0.995 | 39–84 / 545–576 | 40 | 40.072 / 40.000 / 40.000 | 120 | 160 (75) | +40 | 152 |
| A_KEEP M128 N64 | 0.886 / 0.992 | 73–146 / 558–610 | 48 | 48.080 / 47.964 / 48.000 | 136 | 184 (41) | +48 | 136 |
| A_KEEP M64 N16 | 0.803 / 0.999 | 8–116.5 / 499–628 | 23 | 23.004 / 22.984 / 22.891 | 96 | 119 (99) | +23 | 119 |
| A_KEEP M64 N64 | 0.796 / 0.988 | 67–179 / 536–664 | 32 | 32 / 32 / 32 | 120 | 152 (41) | +32 | 120 |

- **Overlap: CONFIRMED** [A:E0591 sm_100a@B200]. The 32-MMA rung overlaps only partly: median 0.107 (TS N16) to 0.936, minimum 0 on some SMs. The 256-MMA rung reaches ≥ 0.974 in every cell.
- **SM-window per-SM cy** [A:E0591 sm_100a@B200]: the window runs from the earliest t0 to the latest t2 over both CTAs; the 3-point fit uses rungs 64–256.
  - Plain cells equal the 1-CTA law exactly: 9/9 at 3 points and 8/9 at 4 points (TS N16 gives 8.997).
  - A_KEEP cells equal the plain SS law within 0.334 cy at 3 points.
  - This CONFIRMS that two CTAs share one pipe and that the A_KEEP speed-up is lost across CTAs.
  - The agent's "13/14 exact" is WRONG: 11/14 are exact at 3 points, and the 0.35 gate was set after seeing 0.334.
- **Single next to a concurrent partner single** [A:E0591 sm_100a@B200]. The agent's "contention only at N16/N32; plain singles are not delayed" is WRONG. It took medians over mostly non-concurrent SMs, while per-SM leads span about −600 to +500 cy.
  - Binned per SM pair, the median rank-0 single over SMs whose partner single starts within ±20 cy exceeds the partner-idle value by one plain-law MMA time of the shape in 13/14 cells (TS N16 gives +8 vs 9). On SMs with |lead| > 100 cy it equals the partner-idle value in 14/14. A_KEEP is not special.
  - This is a post-hoc regularity, not an a-priori law.
  - The plain-law reading and the keep-rate reading differ only in the 4 A_KEEP cells whose keep cy is below plain cy (M128 N16/32/64, M64 N16). All 4 fall on the plain-law side.
  - n is small in 3 cells (3, 3 and 9 SMs).
  - E0590's 151-cy median (`x_misc2/res_two_ak.json`) equals the concurrent value here; in E0591's replica cell 108 of the 148 SMs were concurrent and the all-SM median is also 151. E0590 has no absolute stamps, so its own concurrency is not measured. With the partner idle in the same launch, the single is 112, the 1-CTA value.
- **Single next to a streaming partner: not evaluated as designed.**
  - Rep 2 (partner issues 16 MMAs): the partner started 64–393.5 cy after rank 0 (median).
  - Rep 3 (partner issues 4 MMAs): the partner started 36.5–221 cy before rank 0. The rank-0 single grew by +11 cy at h_ss M128 N256 (243 vs 232) and +59 cy at h_ss M64 N256 (275 vs 216), and by ≤ 3 cy elsewhere.
  - In rep 2, the 23–57 SMs per cell where the partner started first show median delays of +6 cy (TS N16) to +452.5 cy (h_ss M128 N256: 684.5 vs 232, n = 36).
- **D values:** both CTAs are exact with rank-specific counts (rank 0: 1445 → 23120; rank 1: 1462 → 23392) in the 10 M128 cells.
- **M64 gate.** The review marks the agent's "refuted as evidence" WRONG; the rule is:
  - In the 4 two-CTA M64 cells with rank-dependent counts, bad = 128 (64 stale lanes × 2 columns) exactly on the CTAs whose rank differs from their rank in the launch's last M128 cfg, and 0 otherwise. Counts (CTAs with bad 128 / bad 0): h_ss M64 N64 102/194, M64 N256 154/142, A_KEEP M64 N16 160/136, M64 N64 146/150.
  - So lanes 0–15 are exact and lanes 16–31 are stale.
  - For E0590 (constant nmma = 1443, and an M128 cfg before every M64 cfg), the M64 "bad 0" tested lanes 0–15 only. The lanes-16–31 half compared stale M128 D, which equals the expectation.
  - `x_p05_issuers/res_two_m64_alias_check.json` uses the wrong reference (the immediately preceding cfg), so it does not show the rule for its two M64-after-M64 cells.
- **E0590's 14 cells, re-derived from its raw on CPU.**
  - The 2-point slope of the rung medians over the 128/256 rungs is within 0.246 cy of the plain law (TS N16 gives 9.230; the gate was set post hoc).
  - The median of per-CTA slopes reproduces the published 39.007 … 42.247.
  - The agent's "§3.5 'SS within 0.05 cy' REFUTED" is WRONG: it is an estimator change, and the SM window gives 0.000 deviation in 6/6 SS cells. The estimator question itself is in the maintenance erratum §7.

**Evidence.**
- `x_p05_issuers/res_p05_two.json`: per cell, rung_done_med_per_cta, rung_SM_span_med, overlap and skew.
- Raw: `x_p05_issuers/raw/raw_p05_two.json`.
- `x_p05_issuers/res_s3_two_rederive.json` (script `x_p05_issuers/s3_two_rederive.py`) and `x_p05_issuers/res_existing.json`.

**Review limits.**
- Both CTAs use identical uniform fills, so cross-CTA operand or collector sharing would go undetected. Only D separation at columns 0 and N−1 is tested.
- `res_existing.json` holds keys that `ana_existing.py` does not produce.

### 3.5 p06 CORE 1 — commit arrival vs outstanding MMAs, k = 1 … 256, SS / TS / .ws / block-scaled

**Tested.** When one UTCBAR arrives after k back-to-back MMAs. E0590 measured this only for bf16 SS (x_alloc). Here: h_ts, hws_ss, qs_ss (mxf8) and o4_ts (nvf4), with k extended to 128 and 256.

**Design.**
- The x_alloc al2b_cm scheme, rebuilt as `x_p06_commit/gen_p06.py` → `p06.cu`, kernels cm_<form>. Warp 0 issues; 1 CTA per SM.
- Sequence: t0 → k MMAs in a rolled loop → t1 → UTCBAR → t2 → spin → t3.
- 3 reps × 148 SMs = 444 samples per rung, with min = max at every rung.
- The value gate is bad = 0 in 13/13 cells.

| cell | cy/MMA | T1 | MMA issue, 1st / steady | commit→arrive at k = 1 / 2 / 4 / 8 / 16 / 64 / 256 | plateau (from k) | UTCBAR issue at plateau |
|---|---|---|---|---|---|---|
| h_ss M128N256 | 128 | 232 | 34 / 28 | 196 / 296 / 496 / 875 / 896 / 896 / 896 | 896 (16) | 106 (23 at k = 8) |
| h_ss M128N64 | 48 | 136 | 34 / 28 | 100 / 120 / 160 / 240 / 315 / 315 / 315 | 315 (16) | 26 |
| h_ss M64N64 | 32 | 120 | 34 / 28 | 84 / 88 / 96 / 112 / 144 / 235 / 235 | 235 (64) | 10 |
| h_ts M128N256 | 128 | 198 | 32 / 28 | 164 / 264 / 464 / 864 / 994 / 994 / 994 | 994 (16) | 106 |
| h_ts M128N64 = M64N64 | 32 | 102 | 32 / 28 | 68 / 72 / 80 / 96 / 128 / 274 / 274 | 274 (64) | 10 |
| hws_ss M128N64 | 48 | 136 | 34 / 28 | = h_ss M128N64 | 315 (16) | 26 |
| hws_ss M64N64 | 32 | 106 | 34 / 28 | 70 / 74 / 82 / 98 / 130 / 221 / 221 | 221 (64) | 10 |
| hws_ss M32N64 | 28 | 98 | 34 / 28 | 62 at every k | 62 (1) | 2 |
| qs_ss M128N256 (mxf8) | 128 | 230 | 31 / 30 | 197 / 295 / 491 / 875 / 896 / 896 / 896 | 896 (16) | 106 (10 at k = 8) |
| qs_ss M128N64 | 48 | 134 | 31 / 30 | 101 / 119 / 155 / 227 / 315 / 315 / 315 | 315 (16) | 26 |
| o4_ts M128N256 (nvf4) | 128 | 202 | 31 / 28 | 169 / 269 / 469 / 869 / 994 / 994 / 994 | 994 (16) | 106 |
| o4_ts M128N64 | 32 | 104 | 31 / 28 | 71 / 75 / 83 / 99 / 131 / 274 / 274 | 274 (64) | 10 |

- **Arrival law** total(k) = T1 + (k−1)·MMA_cy (E0590 §5.12, with cy from §3.3). Residual 0 at **130/130** points. CONFIRMED [A:E0591 sm_100a@B200].
  - 108 points discriminate against an issue-bound rival.
  - k = 1 fixes T1 in each of the 13 cells.
  - hws_ss M32N64 has cy = loop issue = 28, so its 9 points do not discriminate.
- **The M64N64 SS plateau is now established:** 235 cy at k = 64, 128 and 256. E0590 had left it open.
- **Growth law** (a priori, E0590): before the plateau, commit→arrive grows by (MMA_cy − loop cy) per MMA. Score: **65/67** pre-plateau points (k ≥ 2); **56/58 on the 58 discriminating points**.
  - Misses: h_ss M128N256 at k = 8 (875 vs 896; the miss is already in E0590's own table) and qs_ss M128N256 at k = 8 (875 vs 883).
  - In both misses the UTCBAR issue stall has already risen (23, 10), and stall + commit→arrive stays on the line (898, 885).
  - The 9 hws_ss M32N64 points do not discriminate.
  - The agent's "13/13 cells" tested only k = 1–4 (review: WRONG).
  - Loop issue: 28 cy/MMA; 30 for UTCQMMA qs (so growth is 98/MMA at N256); 28 for UTCOMMA.4X o4.
- **UTCBAR issue** (t2 − t1, CS2R included): 2 cy until the queue backs up, then the plateau values tabulated (106 / 26 / 10 / 2).
  - The transition is not a clean step: 23 at h_ss N256 k = 8; qs passes through 10 at k = 8; h_ts/o4 N256 jump from 2 to 106.
  - The agent's "step function" is WRONG (review).
- **The x_alloc table reproduces at 24/24 points**, checked against `x_alloc/res_al2_cm_B2.json` for both commit→arrive and the issue-stall brackets.
  - T1 is +9 cy higher here (232/136/120 vs 223/127/111). That equals `gen/res_bf16_ss.json` single_done.
  - The +9 lies entirely in the MMA-issue segment: +9 at all 24 points; k = 1 issue is 34 cy here and 25 in x_alloc.
- **Where the first-iteration excess comes from** (this section's control-word decode) [A:E0591 sm_100a@B200].
  - In all 5 cm kernels, the k = 1 issue time equals the sum of the static stalls from t0 to t1, 5/5.
  - The t0 CS2R carries 11 / 9 / 11 / 8 / 8 cy for h_ss / h_ts / hws_ss / qs / o4: a static wait the assembler placed before the first MMA, after the R2UR operand setup.
  - The loop body adds 23 cy (MMA 1 + IADD3 4 + ISETP 13 + BRA 5), giving 34 / 32 / 34 / 31 / 31. The steady 28 (30 for qs) exceeds the 23 static cycles.
  - x_alloc's patched a2_cm cubin was not saved, but its patched disassembly with control fields was (E0590 `x_alloc/tc5x_alloc_8_patched_dis.txt` rows 336–340, linked to the run by artifact name tc5x_alloc_8): the same loop body with 2 cy on the t0 CS2R, 25 static = its measured k = 1 issue.
  - The 9-cy difference of the t0-CS2R stall equals the +9 offset, so the +9 vs x_alloc is this static stall. T1 and single_done are therefore instrument-specific to within this stall; the single_done kernel itself was not decoded.

**Evidence.**
- `x_p06_commit/result_p06.json` (core1, per rung: t0_to_arrive, commit_to_arrive, utcbar_issue_stall, mma_issue).
- `x_p06_commit/res_p06_b1.json`; raw `x_p06_commit/raw_p06_b1.json`; `x_p06_commit/res_s3_ctl_decode.json` (cm_first_iteration); `x_p06_commit/res_s3_ctl_decode2.json` (xalloc_a2_cm_first_iteration).

**Review limits.**
- At hws_ss M32N64, cy equals the loop issue cost, so that cell cannot separate MMA-bound from issue-bound.
- The kernel design is the same as x_alloc's, so any systematic effect is shared.

### 3.6 p06 CORE 2 — UTCBAR.2CTA(.MULTICAST) timing, bf16 SS M256, 74 clusters

**Design.** Kernel c2_cm (`x_p06_commit/gen_p06.py`); only intra-SM clock deltas are used.
- Rank 0 issues k MMAs (k = 0 … 64) and one `UTCBAR.2CTA.MULTICAST` (mask 3), then waits on its own barrier with a bounded TRYWAIT loop.
- Rank 1 waits on its own barrier, then replies with a lane-0 `mbarrier.arrive.release.cluster` on rank 0's back barrier.
- Controls:
  - mask 1 (the peer must never complete);
  - the no-MULTICAST form `UTCBAR.2CTA [bar], URZ`;
  - the 5 cg2_h_ss ERROR rows of `gen/res_cg2.json`, re-run as gated single cells (the 5 cg2_o4_ss ERROR rows were not run).
- The value gate passes on both ranks in every row.

| k | N64: MMA issue / commit→own / round trip / t0→own | N256: same |
|---|---|---|
| 0 | 25 [4] / 74 / 457 / 103 | 25 [4] / 74 / 457 / 103 |
| 1 | 43 / 143 / 526 / 188 | 43 / 239 / 622 / 284 |
| 2 | 71 / 157 / 540 / 230 | 71 / 339 / 722 / 412 |
| 4 | 127 / 187 / 570 / 316 | 127 / 539 / 922 / 668 |
| 8 | 239 / 247 / 630 / 488 | 239 / 939 / 1322 / 1180 |
| 16 | 463 / 367 / 750 / 832 | 463 / 1739 / 2122 / 2204 |
| 32 | 911 / 607 / 990 / 1520 | 1343 [106] / 2803 / 3186 / 4252 |
| 64 | 1940 [21] / 935 / 1318 / 2896 | 5439 [106] / 2803 / 3186 / 8348 |

Values are medians over 74 clusters × 3 reps; [n] is the UTCBAR issue stall where it is above 2 cy.

- **Issuer own-barrier law** total = T1 + (k−1)·cy, with cy from E0590 §3.9. CONFIRMED within 1 cy [A:E0591 sm_100a@B200]: 14/14 points within 1 cy, 8/14 exact; 12 discriminating points (k = 1 fixes T1).
  - N64: T1 188, cy 43; residual 0 at k = 1 and −1 at k = 2…64.
  - N256: T1 284, cy 128; residual 0 at 7/7 k.
- **Commit→own for one MMA** is 143 / 239 cy (N64 / N256).
  - That is E0590 H-31 (102 + N/2) + 9 at both N. The N/2 slope reproduces; the constant +9 is not isolated, and this harness waits with a bounded loop.
  - At N256, commit→own plateaus at 2803 cy for k = 32 and 64 (only 2 rungs), with a 106-cy issue stall. At N64, k = 64 shows a 21-cy stall.
- **Empty 2-CTA commit (k = 0):** observed 74 cy after issue (73 without MULTICAST). The 1-CTA empty commit is 45 cy (cbt2), but the two use different wait loops, so the difference is not a clean 2-CTA cost (review).
- **Peer side: an upper bound only.**
  - Round trip minus own arrival is 383 cy in 67 clusters and 384 in 7, at all 16 (k, N) points including k = 0.
  - That bounds peer offset + peer observe + remote arrive + issuer observe. There is no lower bound, so the agent's "the peer arrival trails the issuer's" is UNSUPPORTED.
  - Rep 0 of the first k in each cfg row is a warm-up outlier: its round trip at k = 1 is 645–1030 (N64) and 734–1134 cy (N256); at k = 16 it is 863–1232 and 2231–2626.
- **Mask 1:** the issuer arrives 12/12, and the peer never completes (0/12 within 8 TRYWAITs, in all 74 clusters). So the peer check can fail.
- **`UTCBAR.2CTA [bar], URZ` without MULTICAST runs**, but arrives only on the issuing CTA's barrier [A:E0591 sm_100a@B200].
  - r1_ok is 0/12 within 4 TRYWAITs (about 31,300 cy). "Also completes the peer bar" is REFUTED; only the peer barrier at the same smem offset was checked.
  - Its own-arrival timing equals the multicast form: 143 / 157 / 187 cy at k = 1 / 2 / 4.
  - In the mask-1 and no-multicast rows, the round-trip column is rank 1's wait timeout (about 62.4k / 31.3k cy), not a latency.
- **The cg2 ERROR rows.** The 5 cg2_h_ss rows (M128N8, M256N8, M64N64, M128N24, M256N24) each trap 715 as single gated cells, while the same kernel and commit run at M256 N64/N256.
  - The trap follows the MMA shape: every one has N % 16 ≠ 0 or M = 64. M vs N is not separated within this kernel.
  - The 5 cg2_o4_ss rows are NOT-EVALUATED.

**Evidence.** `x_p06_commit/result_p06.json` (core2, per rung), `x_p06_commit/res_p06_b1.json`, and raw `x_p06_commit/raw_p06_b1.json` (results[3..7] are the cg2err traps).

**Review limits.**
- The 2803 plateau rests on 2 rungs; there is no k ≥ 128 at 2-CTA.
- The positive controls for the cg2err rows are M256 only.

### 3.7 p06 CORE 4 — UTCBAR details: stream cost, the 57/49 split, the two-commit hang, mbarrier readout, MULTICAST outside a cluster

**Design.**
- Kernel cbt2 (`x_p06_commit/gen_p06.py`): the gen/cbt.cu scheme with the parity in bit 31, sections A–D, one risky cell per item.
- Kernel mbs (`x_p06_commit/gen_p06b.py` → `p06b.cu`, build `tc5x_p06_commit_2`): reads the PTX `mbarrier.arrive` state token and `pending_count`.

**(a) UTCBAR stream** [A:E0591 sm_100a@B200]:

| U (unrolled, no loop tail) | 16 | 32 | 64 |
|---|---|---|---|
| issue cy (min = max, 148 SMs × 3 reps) | 66 | 130 | 258 |
| a following commit, observed after the stream ends (cy) | 48 | 48 | 48 |

- That is 4.0 cy per UTCBAR. The static schedule gives each UTCBAR 1 cy (`x_p06_commit/res_s3_ctl_decode2.json`, stream_unrolled), so 4 cy is a hardware issue limit.
- **Stamped stream** (CS2R + UTCBAR pairs, static 2 cy per pair): median stamps are 11, 13, 15, 17, 22, 26, … The first 4 UTCBARs go at the static 2 cy, the later ones at 4 cy.
  - Later stamps spread by up to +46 cy across SMs.

**(b) 57 vs 49 cy (cbt modes 0 and 6).**
- Both E0591 replicas reproduce 57/49 in either order, so it is not a first-commit effect.
- **Distance sweep** (t0; R2UR UV1; d NOPs; UTCBAR): issue is 16 cy for d = 0–12, 20 at d = 16 and 28 at d = 24 (median). Commit→observe is a constant 45 cy at every d.
- **The control-word decode in this section narrows the reading.**
  - The issue time equals the static R2UR→UTCBAR distance + 3 at 12/12 points. For d ≤ 12 the assembler pads R2UR→UTCBAR to 13 cy (as a stall on the R2UR or on the NOPs); at d = 16 and 24 the NOPs give 17 and 25.
  - R2UR sets no scoreboard, and UTCBAR waits on none.
  - So "UTCBAR issues at max(16, d+4)" measures the static schedule, not a silicon UR-age threshold.
  - The review's "the barrier UR must be about 12 cy old" holds only as the schedule's 13 cy. Silicon is bounded at ≤ 13 cy: every run at 13 hit the right barrier.
- **What this means for 57 vs 49.** In the mode-0 replica the t0 CS2R carries 12 cy of that wait inside the timed window; in mode 6 it carries 1 cy.
  - The measured 8-cy gap equals the 11-cy static difference to within 3 cy, which are not attributed.
  - CONFIRMED as the main cause (static decode plus model; the replicas carry no issue stamp): the R2UR→UTCBAR wait inside the window.

**(c) The two-commit hang mechanism is now measured** [A:E0591 sm_100a@B200] (`x_p06_commit/res_p06b.json`, 148 SMs).
- **Token encoding:** bit 63 is the parity of the current phase; bits [43:63) hold (2^20 − pending) mod 2^20; the low word is 0.
- **Calibration** used software arrivals: a fresh count-1 barrier gives 0x7ffff800, count 3 gives 0x7fffe800, and count 1 after one completed phase gives 0xfffff800.

| barrier count | sequence | token high word | pending | phase parity |
|---|---|---|---|---|
| 3 | 1 empty CB | 7ffff000 | 2 | 0 |
| 3 | MMA, CB, CB | 7ffff800 | 1 | 0 |
| 5 | MMA, CB, CB | 7fffe800 | 3 | 0 |
| 5 | MMA, CB, CB, CB | 7ffff000 | 2 | 0 |
| 1 | MMA, CB | fffff800 | 1 | 1 |
| 1 | MMA, CB, CB | 7ffff800 | 1 | 0 (= fresh) |
| 1 | MMA, CB, CB, CB | fffff800 | 1 | 1 |
| 1 | CB, CB (no MMA) | 7ffff800 | 1 | 0 |

- **Each UTCBAR is one arrival:** pending = count − n in 4/4 unique predictions (4 discriminating: dedup and empty-skip predict otherwise in each).
- **On count 1 the phase parity is n mod 2** (4/4). Two commits complete two phases, so a wait on the first phase's parity hangs. CONFIRMED; E0590 had only inferred this.
- **Wait test** (`res_p06_b1.json` section C): after MMA,CB,CB at count 1, parity 1 passes at the first TRYWAIT and parity 0 never passes within 4. The controls (MMA,CB at count 1; MMA,CB,CB at count 2) give the opposite result.
  - Review limit: a barrier with zero completions gives the same signature (fresh count 3: test_wait parity 1 = 1 on an incomplete phase 0). The tokens and the controls are what settle it.

**(c′) REFUTED: a plain `ld.volatile.shared` of the 8-byte mbarrier word shows neither phase nor pending count.**
- After `mbarrier.inval` + `mbarrier.init` it reads lo = ((2^20 − count) mod 2^20) << 1 and hi = the same << 11 (counts 1, 2, 3, 5, 42 and 1048575).
- It never changes on UTCBAR or PTX arrivals (96-poll loop, nchg 0).
- In mbs, where the barriers had only a plain init, it reads 0 throughout.
- Review limit: that init-form contrast crosses two kernels and builds.

**(d) UTCBAR.MULTICAST in a non-cluster launch** (grid 1) [A:E0591 sm_100a@B200]:
- mask 1 traps 715 (item 9);
- mask 0x80000000 does not trap, issues in 11 cy, and never arrives within 8 TRYWAITs (62,373 cy; n = 1 CTA).
- "Illegal outside a cluster" holds for mask 1. The agent's "for mask 1 only" is UNSUPPORTED: no other mask was run.

**Evidence.**
- `x_p06_commit/result_p06.json` (core4: a_stream, b_forwarding, c_two_commit, c_token, d_multicast_nocluster).
- `x_p06_commit/res_p06_b1.json`, `x_p06_commit/res_p06b.json`; raw `x_p06_commit/raw_p06_b1.json`, `x_p06_commit/raw_p06b.json`.
- `x_p06_commit/res_s3_ctl_decode.json` (script `x_p06_commit/s3_ctl_decode.py`) and `x_p06_commit/res_s3_ctl_decode2.json` (script `x_p06_commit/s3_ctl_decode2.py`).
- `x_p06_commit/verdicts.json`: 92 claims, 88 CONFIRMED, 3 REFUTED, 1 NOT-EVALUATED. Its cg2err text says "10 rows", but 5 were run.

**Review limits.**
- The distance sweep did not test d = 7, 9, 11 or 13–15.
- The 57/49 decomposition rests on the static schedule plus a model; the replicas have no issue stamp.
- The stamped-stream spacing is a median.
- MULTICAST outside a cluster was run with 2 masks on 1 CTA each, and this package has no in-cluster 1-CTA multicast control.

### 3.8 Still open
- **Multi-issuer finish order.**
  - Fix the phase flip: flip only in warps that committed, or give every warp a commit. Then re-measure per-warp completion order.
  - Separate pipe completion order from the 2-cy cyclic barrier-observation order.
- **Multi-issuer coverage.**
  - ni = 4 TS at N ≥ 128 does not fit in one CTA with 512 columns.
  - Not run: multi-issuer qws_ss / iws_ss, block-scaled TS issuers (qs_ts / o2_ts / o4_ts) and non-unit scale factors.
  - Per-issuer D on B300 (§6.4) remains NOT-EVALUATED.
- **Two CTAs per SM.**
  - Single latency next to a streaming partner: delay rank 0 on purpose.
  - Test the "+1 plain-law MMA time when the partner's single starts within ±20 cy" regularity a priori, with per-SM concurrency gating, including plain SS M128 N16 and TS N64 (only 3 concurrent SMs each).
  - Use distinct per-CTA operands for two-CTA A_KEEP; uniform fills hide cross-CTA collector sharing.
  - M64 two-CTA value gate: prefill a sentinel or use a half-lane check.
- **cta_group::2 commit.**
  - The 5 cg2_o4_ss ERROR rows.
  - 2-CTA commit timing for TS, .ws and block-scaled forms, for M128, and for k ≥ 128 (the 2803 plateau beyond k = 64).
  - UTCBAR.2CTA.MULTICAST with mask 2.
  - M vs N as the cause of the cg2_h_ss traps.
- **One-way commit→peer latency.** Only the ≤ 383–384-cy round-trip bound exists, and the sign of the peer offset is unknown.
- **Silicon thresholds.**
  - The silicon R2UR→UTCBAR forwarding threshold below 13 cy needs binary-patched stalls (the §5.15 method).
  - UTCOMMA and UTCSHIFT consumers are NOT-EVALUATED.
- **Instrument offsets.**
  - The +9 vs H-31 in the 2-CTA harness.
  - The bounded-loop vs plain-spin difference behind the 74 vs 45 cy empty commits.
- **LDS of the mbarrier word.** Repeat the contrast (init encoding after inval+init, 0 after a plain init) within one kernel.
- **Queue mechanics.**
  - The UTCBAR stream onset: 4 UTCBARs at 2 cy, then 4 cy (buffer depth).
  - The transition stall values (23, 10).
  - The mechanism behind the plateau values (896 / 994 / 315 / 274 / 235 / 221 / 2803).
- **UTCBAR not yet run.**
  - MULTICAST outside a cluster with masks other than 1 and 0x80000000.
  - WAKEUP / A0TX on silicon, and the meaning of the 2nd UR operand [32:40).

## 4. Arithmetic semantics: MN-major, TS-A source, float law scope, LAW-O/LAW-Q, negate and formats

All cells in this section ran on B200 (sm_100a); none ran on B300. Two packages: `x_p07_mnmajor_tsa` (CORE 1–2) and `x_p08_numerics` (CORE 3–5). Both are cfg-only runs on existing artifacts; no new build.

**Artifacts.**
- `tc5x_num2_1` (`sem2_{h,q,i}_{ss,ts}`, cubin sha256 f0537434…):
  - *harness mode 1* = one UPT MMA on a per-cell D-init (C) image;
  - *harness mode 3* = one `!UPT` MMA on the sentinel D 0x7fc0dead.
- `tc5_sem` (block-scaled `sem_qs/o2/o4`, sha 9cd7cc73…): used unedited by p08 (CORE 4) and by the p07 TS cells.
  - The p07 SS cells used a binary-edited copy, sha f70bee8c…. In it, the first MMA of `sem_qs_ss`/`sem_o2_ss`/`sem_o4_ss` (instruction 458, the nmma = 1 path) is UPT, and the 479/480 pair is untouched.
  - The edit log is in `x_p07_mnmajor_tsa/plan.json`.
- `tc5x_blockscale_1` (`sem_o2_ts`, sha 8700cf80…).
- For every item that ran, the cubin sha256 that KernelBox reports equals the `patches.json` sha; for the edited copy it equals the `plan.json` sha (`x_p07_mnmajor_tsa/raw/b2.json`, `x_p08_numerics/raw/batch1.json`).

**Terms.**
- *Swizzle mode 1* = smem-descriptor layout code 1: 128B with a 32-B atom, the tf32 MN-major layout of E0590 §2.1.
- *Harness mode 1/3* = the accumulate / `!UPT` kernels above.

**Method.**
- Every D cell is compared bit-exactly, as uint32, with an exact-rational model and named rivals. Both were fixed before the submit:
  - p08: `x_p08_numerics/pred_pre.pkl` (23:30:44) and `x_p08_numerics/bs_pred.pkl` (23:31:02). The batch was submitted at ≈23:32 and returned at 23:36:07.
  - p07: `x_p07_mnmajor_tsa/plan.json` (00:02:10). The batch returned at 00:04:05, after 87.5 s. Every scored rival differs from the law in ≥ 8081/8192 elements of every cell, with the one exception given in §4.1.
- The decoded hardware D in `raw/b2.json` and `raw/batch1.json` equals `b2_hw.pkl.z` / `hw_batch1.pkl` in every cell that ran. Rescoring against `plan.pkl` and against `pred_pre.pkl`/`bs_pred.pkl` reproduces every table number below.
- Each package had an independent review. Where the review and the agent differ, the review is used, and its method caveats are carried as limits.

**GPU accounting.** Billed GPU-s = Σ `gpu_s` in the package's `gpu_ledger.jsonl`. This is kbrun's billed estimate, not a Modal invoice.

| package | ledger batches | items | cfg rows / cases | trapping items (715) | billed GPU-s |
|---|---|---|---|---|---|
| p07_mnmajor_tsa | 1 (`p07_b2`, sid be3b88b748e4) | 16 | 196 cfg rows | 2 | 33.24 |
| p08_numerics | 1 (`p08_batch1`, sid e6881ada2903) | 30 | 68 cases | 16 | 77.7 |

- **p07:** 33.24 s = 18.24 s placed-to-finished + a 15-s boot allowance (batch timeline in `raw/b2.json`).
  - A first submission (7058a3d62335, 20 items) was lost on the KernelBox side and has no ledger line. Any cost it had is outside the 33.24 s (agent note `x_p07_mnmajor_tsa/raw/b1_LOST.json`).
  - The plan was regrouped and resubmitted as `p07_b2`.
- **p08:** the ledger value was patched from the raw timeline (placed = false): 13.70 s of summed container time + 16 traps × 3 s + 1 s + a 15-s boot allowance = 77.70 s.

### 4.1 CORE 1 (p07): MN-major operands with a sentinel D and a nonzero C [A:E0591 sm_100a@B200]

**What was tested.** E0590 §2.1 left several MN-major cells NOT-EVALUATED:
- f16 MN-major in none, 128B, 64B and 32B;
- mxf8 MN-major in 32B and in swizzle mode 1;
- mxf4/nvf4 B MN-major;
- the tf32 MN-major value.

Its "D=0" cells also had no positive control.

p07 reran every layout with A or B MN-major (idesc bit 15 or 16) for bf16, f16, tf32, e4m3, u8, s8 and mxf8, and ran mxf4/nvf4 with B MN-major. mxf4/nvf4 A MN-major is a known 715 and was not run. All cells are cg1 SS, M=128, N=64, one MMA.

**Design and controls.**
- **Image.** One smem image per kind, made of twelve 8-KiB regions. Each region holds its own random logical matrix:
  - A and B K-major;
  - A and B MN-major in none, 128B, 64B, 32B and swizzle mode 1.
  - Values are small dyadics, so C + A·B is exact in f32/s32.
- **Arms.**
  - Dense: the sentinel arm is harness mode 3 on D = 0x7fc0dead. The C arm is harness mode 1 on a random C image (integers −60..60 for float kinds, −1000..1000 for i8).
  - Block-scaled (edited `tc5_sem`): the sentinel arm is nmma 2 (`!UPT` then UPT), which expects 2·A·B. The C arm is one UPT MMA on a uniform C = 1000.0.
- **Positive control:** the K-major A and B of the same image, in both arms.
- **Rivals** (/8192): contributes 0 (D = 0 or D = C), sentinel kept, a K-major read of the MN bytes, swapped LBO/SBO, and edit-wrong (block-scaled).
  - A nibble-swap rival was planned only for the fp4 B-MN cells. Those cells trapped, so it was never scored.
  - Every rival differs from the law in ≥ 8081/8192 elements, except swapped LBO/SBO for tf32 none/128B/64B/32B. That rival equals the law there, because the tf32 descriptor geometry has LBO == SBO.
- **Check on the block-scaled edit:**
  - The K-major C arm gives 1000 + A·B in 8192/8192 for all 3 kinds. The edit-wrong rival (A·B) scores 0.
  - The sentinel-arm edit-wrong rival is mis-specified: an unedited kernel would give NaN there. So only the C arm validates the edit (review).
  - Single-MMA time (`T_cycles[1]`) is 136–140 cy for nmma 1 and 184–188 cy for nmma 2 (`x_p07_mnmajor_tsa/result.json`).

**Numbers.** Source: `x_p07_mnmajor_tsa/result.json`, cells `<kind> SS A:<layout> B:<layout> arm=sent|C`.
- All scores are /8192 and are identical in both arms.
- "0" means A·B contributes exactly 0: the sentinel arm reads 0x0 in 8192/8192, and the C arm returns C bit-exact in 8192/8192. For mxf8, C is the uniform 1000.0.
- The number in brackets is the law's score in that cell. It counts the elements where A·B happens to be 0.

| kind | K-major control | A MN none / 128B / 64B / 32B | A MN swizzle mode 1 | B MN none / 128B / 64B / 32B | B MN swizzle mode 1 |
|---|---|---|---|---|---|
| bf16 | 8192 | 8192 ×4 | 0 (53) | 8192 ×4 | 0 (61) |
| f16 | 8192 | 8192 ×4 | 0 (55) | 8192 ×4 | 0 (65) |
| tf32 | 8192 | 0 ×4 (110 / 92 / 89 / 84) | 8192 | 0 ×4 (110 / 77 / 76 / 91) | 8192 |
| e4m3 | 8192 | 8192 ×4 | 0 (50) | 8192 ×4 | 0 (50) |
| u8 | 8192 | 8192 ×4 | 0 (0) | 8192 ×4 | 0 (0) |
| s8 | 8192 | 8192 ×4 | 0 (23) | 8192 ×4 | 0 (19) |
| mxf8 | 8192 | 8192 ×4 | 0 (39) | 8192 ×4 | 0 (42) |
| mxf4 | 8192 | not run | not run | item S5 (10 cfgs, none first): 715, no outputs | in item S5 |
| nvf4 | 8192 | not run | not run | item S8 (10 cfgs, none first): 715, no outputs | in item S8 |

**A-priori score** (rule 4d). The predictor is the E0590 §2.1 per-kind table (ok → the MN-major address law; D=0 → A·B contributes 0), plus the x_num2 s8 no-swizzle cells.
- **Predicted cells.** 47 (kind, operand, layout) cells had a prediction:
  - bf16 10, f16 2 (mode 1), tf32 10, u8 10, e4m3 10;
  - s8 2 (none);
  - mxf8 3 (A none, A 128B, B 64B).
- **Score:** 47/47 hits (94 arm-cells), 0 misses. Every arm-cell discriminates: the law and "contributes 0" differ in ≥ 8082/8192 elements of each.
- **Unpredicted cells.** 23 cells had no prior prediction:
  - f16 none–32B ×8;
  - s8 128B/64B/32B/mode 1 ×8;
  - mxf8 A 64B/32B/mode 1 and B none/128B/32B/mode 1 ×7.
- In those 23, the plan's uniform address law hits 19. It misses the 4 mode-1 cells of s8 and mxf8 (A and B), which contribute 0 like the other mode-1 kinds.

**Separation.**
- Over the 136 law cells (118 SS, 18 TS), the best rival reaches 111/8192 (swapped LBO/SBO, tf32 A swizzle mode 1).
- Over the 40 contributes-0 cells, the law reaches at most 110/8192.
- 136 + 40 + 20 trapped rows = 196 cfg rows.

**u8:** values are 1..15, so a law value of 0 is impossible. The zeros in the u8 swizzle mode 1 cells cannot be collisions.

**Verdicts.**
- **The MN-major address law (E0590 §2.1), checked by value:**
  - CONFIRMED for f16 none/128B/64B/32B on A and B. This is new; f16 matches bf16 in every tested cell.
  - CONFIRMED for s8 128B/64B/32B (new). s8 none is re-confirmed.
  - CONFIRMED for mxf8 A and B none/128B/64B/32B. E0590 had only A none, A 128B and B 64B, so A 64B, B none, B 128B and both 32B cells are new.
  - Re-CONFIRMED, now with a positive control, for bf16, e4m3 and u8.
- **tf32 MN-major none/128B/64B/32B (A and B):** the MMA writes D, and A·B contributes exactly 0. CONFIRMED in 16 arm-cells.
- **tf32 in swizzle mode 1 (A and B)** gives the law. CONFIRMED.
- **MN-major in swizzle mode 1 contributes exactly 0** for bf16, f16, e4m3, u8, s8 and mxf8, on A and on B. CONFIRMED in 24 arm-cells; s8 and mxf8 are new.
- **mxf4 and nvf4 B MN-major:** "runs without trap" is REFUTED.
  - Both items gave 715 (`x_p07_mnmajor_tsa/raw/b2.json` results[11] and [12]).
  - The K-major controls S3/S4 passed on the same cubin, function and image.
  - Which layout row traps, and whether every layout traps: NOT-EVALUATED.
- **"A tf32 user who picks MN-major outside swizzle mode 1 silently gets C or zeros"** is UNSUPPORTED as a general statement (review). It holds only for the tested descriptors.

**Evidence.**
- `x_p07_mnmajor_tsa/result.json`
- `x_p07_mnmajor_tsa/summary.json`
- `x_p07_mnmajor_tsa/verdicts.json` (120 entries: 88 CONFIRMED, 22 REFUTED, 10 NOT-EVALUATED; from `verdicts.py`)
- `x_p07_mnmajor_tsa/raw/b2.json`
- `x_p07_mnmajor_tsa/b2_hw.pkl.z`
- `x_p07_mnmajor_tsa/plan.json`
- `x_p07_mnmajor_tsa/plan.pkl`
- `x_p07_mnmajor_tsa/p7lib.py`

**Limits (review).**
- **Geometry.** Each layout was run with one LBO/SBO geometry. Only one operand was MN-major at a time; A and B were never both MN-major. The tf32 geometry in none/128B/64B/32B has LBO == SBO.
- **LBO not exercised.** In some cells MN holds a single atom, so the MN-atom stride (LBO) is never used:
  - 8-bit A 128B (e4m3, u8, s8, mxf8);
  - 8-bit B 128B and 64B;
  - bf16/f16 B 128B.

  These cells confirm SBO and the swizzle, not the LBO role. For tf32 none and swizzled, the k-group stride is never exercised (K=8 is one k-group).
- **Zero tail.** 62.5% of each 96-KiB image is unwritten and zero.
  - By design, "contributes 0" cannot be told apart from a read that lands in a region's zero tail.
  - The reviewer's CPU sweep of 360 alternative address laws found that an all-zero read needed an offset of ≥ 2 KiB. The alternative is therefore implausible, but it is not excluded.
  - The mechanism (operand read as zero, product dropped, or a zero-tail read) is NOT-EVALUATED.
- **Block-scaled C.** The block-scaled C arm uses a uniform C = 1000.0, which is weaker than the dense random C.
- **No salvage.** S5 and S8 ran without `salvage {on_error: true}` and without a legal control row first, so the trapping row is unknown.
- **Scope:** M=128, N=64, one MMA, cg1, uniform scale factors 1.0, base_offset 0.

### 4.2 CORE 2 (p07): TS forms read A from TMEM, shown by value [A:E0591 sm_100a@B200]

**What was tested.** E0590 §2.7 and §4.10 left two items NOT-EVALUATED:
- "a TS read of A from TMEM shown by value": the x_num2 TS replays equalled SS, but A was also in smem;
- the TS-A layout for s8 and for f16-format A.

p07 ran the TS form of 9 kinds while the smem at the SS A location held a different random matrix.

**Design and controls.**
- **Kernels:** `sem2_{h,q,i}_ts` (tc5x_num2_1), `sem_qs_ts`/`sem_o4_ts` (unedited tc5_sem) and `sem_o2_ts` (tc5x_blockscale_1). M=128, N=64, one MMA, cg1.
- **A in TMEM** at column 256, lane base 0, packed by the E0590 §2.7 TS-A law (`x_p07_mnmajor_tsa/p7lib.py`, `ts_tmem`):
  - 16-bit: column a + k//2;
  - tf32: column a + k;
  - 8-bit: column a + k//4, byte k%4;
  - fp4: column a + k//8, nibble k%8.
- **B** is K-major in smem.
- **Poison:** the smem A_K region (the SS A input) differs from the TMEM A in 908–7373 elements (review).
- **Arms:**
  - dense: sentinel (`!UPT`) and C (UPT);
  - block-scaled: nmma 1 (A·B) and nmma 2 (2·A·B).
- **Poison control.** On silicon, the same image run SS reproduces the smem-A reference in 8192/8192.
  - This is literal for the 12 dense arms and the 3 block-scaled nmma 2 arms (15 of 18).
  - For the 3 block-scaled nmma 1 arms it follows exactly from the SS C arm (1000 + A_K·B_K).

**Numbers.** Scores are /8192 and identical in both arms. Cells: `<kind> TS A:K B:K arm=*` in `x_p07_mnmajor_tsa/result.json`.

| kind (kernel) | TMEM-A law | smem-A rival | contributes-0 rival |
|---|---|---|---|
| bf16 (`sem2_h_ts`) | 8192 | 43 | 72 |
| f16, f16 A and B (`sem2_h_ts`) | 8192 | 47 | 74 |
| tf32 (`sem2_h_ts`) | 8192 | 68 | 88 |
| e4m3 (`sem2_q_ts`) | 8192 | 28 | 45 |
| u8 (`sem2_i_ts`) | 8192 | 9 | 0 |
| s8 (`sem2_i_ts`) | 8192 | 20 | 17 |
| mxf8 (`sem_qs_ts`) | 8192 | 32 | 51 |
| mxf4 (`sem_o2_ts`) | 8192 | 24 | 31 |
| nvf4 (`sem_o4_ts`) | 8192 | 13 | 28 |

**Verdict.** TS reads A from TMEM, not from smem. CONFIRMED for bf16, f16, tf32, e4m3, u8, s8, mxf8, mxf4 and nvf4.
- 18 arm-cells, 147,456/147,456 values, 0 misses (a priori: the TMEM image was packed by the E0590 §2.7 law).
- In each cell, ≥ 8124/8192 elements discriminate against the smem-A rival.
- This also confirms by value the §2.7 TS-A packing for f16 (the 16-bit row) and s8 (the 8-bit row), which E0590 had left NOT-EVALUATED.

**Evidence.**
- `x_p07_mnmajor_tsa/result.json`
- `x_p07_mnmajor_tsa/verdicts.json`
- `x_p07_mnmajor_tsa/p7lib.py`

**Limits.**
- Tested only at M=128, N=64, with A at TMEM column 256 / lane base 0, K-major smem B, cg1 and one MMA.
- Not run: TS with an MN-major B, TS at M=64, `.ws`, sparse and cg2 TS.

### 4.3 CORE 3 (p08): the dense float law outside the x_num2 scope, a priori [A:E0591 sm_100a@B200]

**What was tested.** The law is E0590 §4.2:
- the anchor X is the maximum exponent sum over the nonzero products and C, with X ≥ −133;
- every product and C is truncated toward zero to 2^(X−25);
- the terms are summed exactly;
- the sum is rounded once: RZ to F32, or RNE to F16.

E0590 tested its round-3 parts only at cg1, M=128, N=64, K-major, no swizzle (§4.10). p08 predicted 30 dumps outside that scope on CPU before the submit.

**Design and controls.**
- **Data:** random wide-range values. C is random with both signs and is supplied through harness mode 1; about 1/16 of the F32 C cells and 1/20 of the F16 C cells are zero. The F16 C has random high halves. Unused swizzle-row bytes are filled with junk (0x31).
- **Shapes:** 128×256 ×16, 128×128 ×6, 64×256 ×3, 64×128 ×3, 64×64 ×1, 128×64 ×1.
- **Layouts:** eleven combinations.
  - K-major none/128B/64B/32B, with A and B always in the same mode.
  - MN-major none/128B/64B/32B (bf16, f16), plus e4m3 at 64B.
  - Mixed: MNnone/MN64B, MN128B/MN64B, MN32B/K-none.
- **Inputs:**
  - into F32: bf16, f16, tf32, e4m3, e5m2, e2m1, e2m3 and e3m4;
  - into F16 (c_format 0): f16 ×4, e4m3, e3m2 and e5m2.
- **Rivals:**
  - F=24 and F=26;
  - exact terms at the same output rounding (F = 10^6, no clamp). This is the commit-rate rival of wiki/CLAUDE.md §4d.
  - RNE output (F32) or RZ output (F16);
  - C not truncated ("C exact");
  - the image read as K-major with no swizzle.
- **Independent check:** the reviewer's own implementation reproduces the predictions cell for cell in all 47 dense dumps of the batch.

**Score.** A priori, with no misses.

| group | dumps | cells | law hits / misses | cells where the rival differs from the law (every one hit by the law) |
|---|---|---|---|---|
| F32 accumulator | 23 | 536,576 | 536,576 / 0 | exact terms 120,205; F24 133,680; F26 73,604; RNE output 188,591; C exact 44,877; K-major-none read 445,157 of 446,464 (18 layout dumps) |
| F16 accumulator | 7 | 172,032 | 172,032 / 0 | exact terms 20; F24 22; F26 16; RZ output 78,291; C exact 5; K-major-none read 106,014 of 106,496 (5 layout dumps) |
| total | 30 | 708,608 | 708,608 / 0 | exact terms (commit rate) 120,225/120,225 |

- **Against the exact-terms rival, most cells do not discriminate.** In 588,383 of the 708,608 cells (83%), the law equals the exact-terms model at the same rounding. The 708,608 score is therefore inflated by non-discriminating cells.
- The discriminating evidence is the per-rival count in the table above.
- Under F16 accumulation, only the output rounding (RNE vs RZ) is strongly discriminated.

**Per dump.** Source: `x_p08_numerics/result_core3.json`. Rival scores are out of the dump's cells.

| dump | M×N | A / B layout | inputs → acc | law hits/cells | cells ≠ exact terms | F24 | F26 | output-rounding rival | C exact | K-major-none read |
|---|---|---|---|---|---|---|---|---|---|---|
| `bf16_M128_N128_K` | 128×128 | K none / K none | bf16 → F32 | 16384/16384 | 4131 | 11518 | 13810 | RNE 10115 | 15296 | — |
| `bf16_M128_N256_K` | 128×256 | K none / K none | bf16 → F32 | 32768/32768 | 8599 | 23049 | 27394 | RNE 20228 | 30456 | — |
| `bf16_M128_N256_K128B` | 128×256 | K 128B / K 128B | bf16 → F32 | 32768/32768 | 8614 | 22835 | 27382 | RNE 20149 | 30458 | 6 |
| `bf16_M128_N256_K64B` | 128×256 | K 64B / K 64B | bf16 → F32 | 32768/32768 | 8370 | 23008 | 27464 | RNE 20100 | 30515 | 5 |
| `bf16_M128_N256_K32B` | 128×256 | K 32B / K 32B | bf16 → F32 | 32768/32768 | 8476 | 22958 | 27409 | RNE 20216 | 30516 | 0 |
| `bf16_M64_N256_K` | 64×256 | K none / K none | bf16 → F32 | 16384/16384 | 4213 | 11715 | 13733 | RNE 9970 | 15272 | — |
| `bf16_M64_N128_K128B` | 64×128 | K 128B / K 128B | bf16 → F32 | 8192/8192 | 2002 | 5788 | 6977 | RNE 5071 | 7618 | 1 |
| `bf16_M128_N256_MN128B` | 128×256 | MN 128B / MN 128B | bf16 → F32 | 32768/32768 | 8291 | 23230 | 27511 | RNE 20259 | 30521 | 0 |
| `bf16_M128_N128_MNnone_MN64B` | 128×128 | MN none / MN 64B | bf16 → F32 | 16384/16384 | 4269 | 11505 | 13688 | RNE 10092 | 15183 | 0 |
| `bf16_M64_N64_MN32B_K` | 64×64 | MN 32B / K none | bf16 → F32 | 4096/4096 | 1041 | 2886 | 3442 | RNE 2556 | 3800 | 1 |
| `f16_M128_N256_K128B` | 128×256 | K 128B / K 128B | f16 → F32 | 32768/32768 | 10266 | 20922 | 26070 | RNE 20083 | 30285 | 1 |
| `f16_M128_N128_MNnone` | 128×128 | MN none / MN none | f16 → F32 | 16384/16384 | 5189 | 10524 | 13030 | RNE 10109 | 15142 | 0 |
| `f16_M128_N128_MN128B_MN64B` | 128×128 | MN 128B / MN 64B | f16 → F32 | 16384/16384 | 5181 | 10437 | 13080 | RNE 9976 | 15127 | 0 |
| `f16_M128_N64_MN32B` | 128×64 | MN 32B / MN 32B | f16 → F32 | 8192/8192 | 2647 | 5138 | 6466 | RNE 5063 | 7549 | 0 |
| `f16acc_f16_M128_N256_K` | 128×256 | K none / K none | f16 → F16 | 32768/32768 | 5 | 32762 | 32765 | RZ 16354 | 32768 | — |
| `f16acc_f16_M128_N256_K64B` | 128×256 | K 64B / K 64B | f16 → F16 | 32768/32768 | 5 | 32764 | 32763 | RZ 16431 | 32768 | 89 |
| `f16acc_f16_M64_N256_K32B` | 64×256 | K 32B / K 32B | f16 → F16 | 16384/16384 | 1 | 16383 | 16383 | RZ 8283 | 16384 | 25 |
| `f16acc_f16_M128_N128_MN128B` | 128×128 | MN 128B / MN 128B | f16 → F16 | 16384/16384 | 2 | 16382 | 16383 | RZ 8265 | 16384 | 22 |
| `tf32_M128_N256_K128B` | 128×256 | K 128B / K 128B | tf32 → F32 | 32768/32768 | 6900 | 29085 | 30667 | RNE 22351 | 28570 | 1241 |
| `tf32_M64_N128_K` | 64×128 | K none / K none | tf32 → F32 | 8192/8192 | 1764 | 7204 | 7681 | RNE 5527 | 7208 | — |
| `e4m3_M128_N256_K128B` | 128×256 | K 128B / K 128B | e4m3 → F32 | 32768/32768 | 7315 | 23568 | 27858 | RNE 20786 | 29114 | 0 |
| `e4m3_M64_N256_K` | 64×256 | K none / K none | e4m3 → F32 | 16384/16384 | 3648 | 11592 | 13912 | RNE 10318 | 14604 | — |
| `f16acc_e4m3_M128_N256_K64B` | 128×256 | K 64B / K 64B | e4m3 → F16 | 32768/32768 | 2 | 32765 | 32767 | RZ 19376 | 32767 | 125 |
| `e4m3_M128_N128_MN64B` | 128×128 | MN 64B / MN 64B | e4m3 → F32 | 16384/16384 | 3432 | 11923 | 14069 | RNE 10320 | 14621 | 0 |
| `e5m2_M128_N256_K32B` | 128×256 | K 32B / K 32B | e5m2 → F32 | 32768/32768 | 7981 | 23481 | 27448 | RNE 20723 | 29416 | 1 |
| `e2m1_M128_N256_K128B` | 128×256 | K 128B / K 128B | e2m1 → F32 | 32768/32768 | 2694 | 30147 | 31261 | RNE 25537 | 30074 | 50 |
| `f16acc_e3m2_M128_N256_K` | 128×256 | K none / K none | e3m2 → F16 | 32768/32768 | 4 | 32763 | 32764 | RZ 16919 | 32764 | — |
| `e2m3_M128_N256_K64B` | 128×256 | K 64B / K 64B | e2m3 → F32 | 32768/32768 | 2163 | 30592 | 31554 | RNE 24862 | 30605 | 1 |
| `e3m4_M128_N256_K32B` | 128×256 | K 32B / K 32B | e3m4 → F32 | 32768/32768 | 3019 | 29791 | 31066 | RNE 23574 | 29749 | 0 |
| `f16acc_e5m2_M64_N128_K128B` | 64×128 | K 128B / K 128B | e5m2 → F16 | 8192/8192 | 1 | 8191 | 8191 | RZ 8113 | 8192 | 221 |

**Sub-results.**
- **M=64 D footprint, random data.**
  - In all 7 M=64 dumps, D lands on lanes 32·(m//16) + m%16, and every other lane keeps its D-init (`untouched_kept` = the full mask).
  - All seven are harness mode 1 with D-init = C. So "not written" cannot be told apart from "rewritten with C + 0".
- **f16 MN-major.**
  - With F32 accumulation, none, 128B/64B (mixed) and 32B each score 100%, and the layout rival scores 0.
  - With the F16 accumulator, only 128B was run: 16384/16384, layout rival 22.
  - This agrees with §4.1.
- **tf32 MN-major, swizzle none and 128B.** A·B contributes exactly 0, in agreement with §4.1.
  - `tf32_M128_N64_MNnone_mode3` (harness mode 3, sentinel): D = 0 in 8192/8192; the sentinel is kept in 0 cells.
  - `tf32_M128_N64_MN128B_C` (harness mode 1, random C): D == C in 8192/8192. The law applied to the data scores 449.
- **F16 accumulator.**
  - **High half:** written 0 in every cell of all 8 F16 dumps (`x_p08_numerics/f16acc_census.json`).
    - The D-init high halves were random: 7,691–25,820 distinct values per dump, 3.0–3.5% of them inf/NaN codes.
    - No high-half value propagates.
  - **C is read from the low half.** The evidence is the law match.
    - In the review's CPU check (not in the package files), a rival that reads C from the high half scored 954–3914 in the 5 f16-input F16 dumps and 4914 in the e3m2 dump.
    - It scored 14335/31709 in the e4m3 dump and 7832/7916 in the e5m2 dump, where ±inf dominates. These counts are on cells whose C high half is finite.
  - **Overflow:** f8 overflow gives ±inf, as the law predicts.
    - `f16acc_e4m3_M128_N256_K64B`: 5967 cells (+2895/−3072).
    - `f16acc_e5m2_M64_N128_K128B`: 8047 cells (+4016/−4031). That is 98% of the dump, so this dump says little about the F16 law.
  - **Zero sign:** no F16 result was zero, so the sign of an F16 zero stays NOT-EVALUATED.
- **C truncation per input type (F32).**
  - The C-exact rival loses in each of the 23 F32 dumps, with 296–4198 discriminating cells per dump.
  - This includes e5m2 (3352), e3m4 (3019) and e2m3 (2163). For these formats E0590 had only a dominating-C test.
  - C-RNE and C-floor were not scored, so the direction of the C truncation rests only on the law match.
  - e3m2 into F32 was not run with this rival.

**Verdicts.**
- **F32 accumulator: CONFIRMED** (23 dumps, 0 misses; every named rival loses in every dump). The law holds a priori:
  - at M=64 and M=128, N=64–256;
  - for K-major 128B/64B/32B (A and B in the same mode), MN-major none/128B/64B/32B and the three mixed layouts;
  - for bf16, f16, tf32, e4m3, e5m2, e2m1, e2m3 and e3m4.
- **F16 accumulator:**
  - The single RNE output rounding is CONFIRMED: RZ output loses 78,291 cells.
  - The grid width F and C truncation under F16 accumulation are NOT-EVALUATED. Summed over the 7 dumps, F24 and F26 differ from the law in only 22 and 16 cells (1–6 per dump), and C exact in 5. C exact ties the law in 5 of the 7 dumps.
  - The agent's statement "rivals score below the law in every discriminating dump" is WRONG for those 5 dumps (review).
- **X ≥ −133:** NOT-EVALUATED here. It never binds: the law without it is identical in 47/47 dense dumps.

**Evidence.**
- `x_p08_numerics/result_core3.json`
- `x_p08_numerics/pred_pre.pkl`
- `x_p08_numerics/pre_validation.json`
- `x_p08_numerics/cases.pkl`
- `x_p08_numerics/hw_batch1.pkl`
- `x_p08_numerics/raw/batch1.json`
- `x_p08_numerics/f16acc_census.json`
- `x_p08_numerics/an_p8.log`
- `x_p08_numerics/verdicts.json`: 73 agent entries, 71 CONFIRMED and 2 NOT-EVALUATED. The review overrides four of them:
  - entry 32: the F16-acc part covers 128B only;
  - entry 65: conditional;
  - entry 66: its premise is WRONG;
  - entries 69/70: mxf8 bit 6 is UNSUPPORTED.

**Limits (review).**
- **Shared K-permutation.** A dot product cannot see a K-permutation that A and B share. The same-mode swizzle laws are therefore pinned only up to such a permutation. Only the three mixed dumps pin the relative K order of different layouts.
- **Coverage gaps:**
  - MN-major covers bf16 and f16 (all four layouts) and e4m3 at 64B only;
  - there is no sub-byte MN-major;
  - in CORE 3, e3m2 appears only with F16 accumulation.
- **Per-term rounding.** Per-term RNE onto the grid ties the truncating law in the e2m1, e2m3, e3m4, F16-e4m3 and F16-e3m2 dumps. For those, term truncation vs per-term RNE is not discriminated.
- **Layout gate.**
  - The `run_p8.py` layout round trip writes and reads with the same address function. It catches address collisions only, not a wrong layout law.
  - The block-scaled images had no round trip.
  - Layout correctness therefore rests on the hardware value match.

### 4.4 CORE 4 (p08): LAW-O on nvf4 a priori; block-scaled reserved bits [A:E0591 sm_100a@B200]

**What was tested.** E0590 §4.4 left several LAW-O items open:
- **the nvf4 exponent definition:** es = Σ floor(log2 s) with F=35 and floor(log2(sa·sb)) with F=36 fit every earlier nvf4 cell equally;
- **the chunk rule:** nonzero product vs nonzero A element;
- **the SFB location** for n ≥ 128;
- **rounding** with non-power-of-two ue4m3 scales;
- **block-scaled idesc bits** 3 and 6.

LAW-Q (mxf8), mxf4 and mx4x8 were not re-tested a priori.

**Design** (`x_p08_numerics/p8bs.py`, an extension of E0590 x_blockscale exp14). nvf4 (UTCOMMA.4X, ue4m3), M=128, N=256, one K=64 MMA, unedited `sem_o4_ss`.
- **Chunk 0** (k 0..15):
  - A rows with (m//16) even hold +1.0 and −1.0; the other rows are zero.
  - B holds 1.0, except column group 7 (n 224–255), which is zero.
  - Chunk 0's products are nonzero but sum to 0, so the chunk only sets the grid.
- **Chunk 1** (k 16..31): A has m%16 elements of 0.5, and B is all 0.5. So P1 = (m%16)·0.25·sa1·sb1, truncated onto 2^(E−F).
- **Block-0 scales:**
  - SFA, one per lane quadrant: {0x78, 0x7c, 0x7e, 0x72};
  - SFB, one per 32-column group at sfb + g: {0x78, 0x7e, 0x7c, 0x70, 0x7a, 0x76, 0x68, 0x78}.
- **Block-1 scales** (subnormal ue4m3 codes, value = code × 2^−9):
  - "pow2": SA1 0x01, SB1 {1,1,1,1,2,3,4,1}. The label is loose: code 3 in group 5 is not a power of two.
  - "npow2": SA1 0x07, SB1 {5,5,5,5,6,3,7,5}.
- Every lane holds the same SFB.
- **Predictions** are in `x_p08_numerics/bs_pred.pkl`, written before the submit. `result_core4.json` was recomputed from `p8bs.py` afterwards; its scores equal those from `bs_pred.pkl`.

**Scores.** Per dump, /32768. The scores are identical in `nvf4_lawO_pow2`, `nvf4_lawO_npow2` and `nvf4_bit6`.

| model | score | cells differing from the law |
|---|---|---|
| **law: es = Σ floor(log2 s), F=35; a chunk counts if it holds a nonzero product; SFB at sfb + n/32** | **32768** | — |
| es = floor(log2(sa·sb)), F=36 | 31488 | 1280 |
| es = floor(log2(sa·sb)), F=35 | 30720 | 2048 |
| Σ floor, F=34 / F=36 | 27392 / 30464 | 5376 / 2304 |
| a chunk counts if it holds a nonzero A element | 32000 | 768 |
| … a nonzero B element / A or B nonzero | 30464 / 29696 | 2304 / 3072 |
| SFB wraps to sfb + (n%128)/32 | 21248 | 11520 |
| exact sum, then RZ | 30464 | 2304 |
| reviewer: per-product truncation / RNE at the grid / nonzero-chunk-sum rule | 28736 / 31616 / 30464 | 4032 / 1152 / 2304 |

- The law scores 98,304/98,304 over 3 dumps, with 0 misses.
- The three dumps give identical score vectors under all 13 scored models: 10 in `result_core4.json` and 3 from the review. The independent discriminating evidence is therefore one dump's worth, e.g. 1280 cells against the F=36 variant.

**Verdicts.**
- **Exponent definition:** es = Σ floor(log2 s) with F=35 is CONFIRMED. floor(log2(sa·sb)) with F=36 is REFUTED:
  - it scores 31488/32768, and the law hits all 1280 discriminating cells;
  - the reviewer found no SFB column assignment with which the F=36 variant fits.
- **Chunk rule, "nonzero product" vs "nonzero A element":** NOT-EVALUATED unconditionally.
  - The only cells that separate the two are in column group 7, and the SFB column for that group is not pinned.
  - "Nonzero A element" fits 32768/32768 if group 7 reads its SFB from sfb+3.
  - If group 7 reads any other column, as sfb + n/32 predicts, "nonzero product" is CONFIRMED and "nonzero A element" is REFUTED (32000).
  - "Nonzero B element" and "A or B nonzero" are REFUTED for any column map.
- **SFB location:**
  - sfb + n/32 is CONFIRMED for n = 128–223: columns sfb+4..6 are pinned uniquely, as is sfb+3 for n = 96–127.
  - n = 224–255 is NOT-EVALUATED: sfb+{0,1,2,3,7} all fit. Groups 0–2 fit any of sfb+{0,1,2,7}.
  - A global n%128 wrap is REFUTED (21248).
  - The SFB lane law for n ≥ 128 is NOT-EVALUATED: every lane held the same SFB.
  - The agent's "distinct SFB in each of the 8 column groups" is WRONG: groups 0 and 7 share bytes, and groups 0–3 share SB1.
- **Non-power-of-two ue4m3 scales:**
  - The law beats exact-then-RZ: 32768 vs 30464.
  - But every truncated residue is exactly one positive bit, and the npow2 dump scores identically to pow2 under all models. It adds no independent rounding test.
  - Truncation toward zero vs floor is not separated, because there are no negative partial sums.
  - The chunk-1 scale exponents never set a binding grid.
- **Block-scaled output is F32 with idesc bits [4:6) = 0** (the dense c_format position, which is b_sf_id 0): CONFIRMED, but not new. Every earlier block-scaled run used this default.
  - nvf4: nonzero high halves in 30432 cells (pow2, bit6) and 30720 cells (npow2).
  - mxf8: 0x43800000 = 256.0f in 8192/8192 cells, with the sentinel kept beyond N (24576).
- **Reserved bit 6:**
  - Ignored on nvf4: `nvf4_bit6` (idesc 0x84004c0) scores 32768/32768, with the same rival scores as the dumps with the bit clear.
  - On mxf8 (`mxf8_bit6`, 0x8900040), only "D unchanged under uniform data" is shown: 256.0f in 8192/8192, as in `mxf8_control`. "Ignored" is UNSUPPORTED there, because all data were 1.0 with one SFA byte of 2^3.
- **Reserved bit 3** gives 715 on nvf4 (`nvf4_bit3`, 0x8400488) and on mxf8 (`mxf8_bit3`, 0x8900008). The same images ran without bit 3.

**Evidence.**
- `x_p08_numerics/result_core4.json`
- `x_p08_numerics/p8bs.py`
- `x_p08_numerics/bs_pred.pkl`
- `x_p08_numerics/raw/batch1.json`
- `x_p08_numerics/hw_batch1.pkl`

**Limits.**
- Only nvf4 (ue4m3) was tested a priori.
- Not run:
  - LAW-Q (mxf8), mxf4 and mx4x8;
  - for LAW-O/LAW-Q, an independent per-cell or opposite-sign C, e_C < E, and C truncation.
- The mxf8 cells use uniform fills, so they can detect only effects that change that scalar.

### 4.5 CORE 5 (p08): negate with C present; accumulator, saturate and format legality [A:E0591 sm_100a@B200]

**What was tested.** E0590 tested negate (idesc bits 13/14) without C only, so "negate the product" could not be told apart from "negate the result". It also left these NOT-EVALUATED:
- negate on f16, e5m2, e2m3, e3m2, e3m4 and u8;
- saturate (bit 3) on f16 with F32, and on e5m2, e3m2 and e3m4;
- c_format 2/3 on f16, tf32 and f8f6f4;
- dense b_fmt 6/7.

**Design.**
- **Shape:** harness mode 1 with a random C per cell; M=128, N=64; K-major, no swizzle; one MMA.
- **Law:** the §4.2 law with the operand sign flipped: D = C + (−1)^(nA+nB)·A·B.
- **Rivals:** "negate the result" −(A·B + C), "negate ignored", and exact terms.
  - (−A)·B + C and −(A·B) + C are identical under sign-symmetric truncation, so they are not separated. The item did not require it.
- **Legality cells:** one cfg per item, in the same batch as legal controls on the same functions (except i8: there is no u8 control).

**Negate numbers.** Source: `x_p08_numerics/result_core5.json`; scores are /8192.

| dump | idesc | inputs → acc | bit | law | cells ≠ exact terms | −(A·B + C) | negate ignored |
|---|---|---|---|---|---|---|---|
| `negA_C_bf16` | 0x8102490 | bf16 → F32 | A | 8192/8192 | 2083 | 2664 | 2 |
| `negB_C_bf16` | 0x8104490 | bf16 → F32 | B | 8192/8192 | 2131 | 2581 | 7 |
| `negA_C_tf32` | 0x8102910 | tf32 → F32 | A | 8192/8192 | 1743 | 4939 | 317 |
| `negB_C_tf32` | 0x8104910 | tf32 → F32 | B | 8192/8192 | 1681 | 4890 | 351 |
| `negA_C_e4m3` | 0x8102010 | e4m3 → F32 | A | 8192/8192 | 1822 | 2386 | 0 |
| `negB_C_e4m3` | 0x8104010 | e4m3 → F32 | B | 8192/8192 | 1919 | 2379 | 0 |
| `negA_C_e2m1` | 0x8103690 | e2m1 → F32 | A | 8192/8192 | 660 | 540 | 18 |
| `negB_C_e2m1` | 0x8105690 | e2m1 → F32 | B | 8192/8192 | 686 | 551 | 16 |
| `negAB_C_bf16` | 0x8106490 | bf16 → F32 | A and B | 8192/8192 | 2041 | 0 | 8192 (= law by construction) |
| `negA_C_f16` | 0x8102010 | f16 → F32 | A | 8192/8192 | 2590 | 1946 | 0 |
| `negB_C_f16acc_f16` | 0x8104000 | f16 → F16 | B | 8192/8192 | 1 | 2724 | 43 |
| `negA_C_e5m2` | 0x8102490 | e5m2 → F32 | A | 8192/8192 | 2028 | 4255 | 0 |
| `negB_C_e2m3` | 0x8104d90 | e2m3 → F32 | B | 8192/8192 | 508 | 531 | 2 |
| `negA_C_e3m2` | 0x8103210 | e3m2 → F32 | A | 8192/8192 | 801 | 532 | 0 |
| `negB_C_e3m4` | 0x8104910 | e3m4 → F32 | B | 8192/8192 | 725 | 530 | 0 |

- The law scores 122,880/122,880 over 15 dumps, a priori, with 0 misses. The commit rate against exact terms is 21,419/21,419.
- Discriminating cells:
  - 91,432 against −(A·B + C), i.e. 3253–8192 per dump;
  - 113,932 against "negate ignored" in the 14 single-bit dumps. In `negAB_C_bf16` the two coincide by construction, so that dump contributes 0.
- Equal idesc values (e.g. `negA_C_e4m3` / `negA_C_f16`) are different kinds: the kind is set by the kernel (`sem2_q_ss` vs `sem2_h_ss`).

**Legality.** Each cell is a single-cfg item, and every one traps with CUDA_ERROR_ILLEGAL_INSTRUCTION (715). The idesc values come from `x_p08_numerics/cases.pkl`, because trapping items return no input hashes.

| cell | kind / inputs | idesc | field |
|---|---|---|---|
| `negA_u8` / `negB_u8` | i8, u8×u8 | 0x8102020 / 0x8104020 | negate A / negate B |
| `cfmt2_f16` / `cfmt3_f16` | f16 | 0x8100020 / 0x8100030 | c_format 2 / 3 |
| `cfmt2_tf32` / `cfmt3_tf32` | tf32 | 0x8100920 / 0x8100930 | c_format 2 / 3 |
| `cfmt2_e4m3` / `cfmt3_e4m3` | f8f6f4, e4m3 | 0x8100020 / 0x8100030 | c_format 2 / 3 |
| `sat_f16_f32acc` | f16 → F32 | 0x8100018 | saturate |
| `sat_e5m2_f32acc` / `sat_e3m2_f32acc` / `sat_e3m4_f32acc` | f8f6f4 → F32 | 0x8100498 / 0x8101218 / 0x8100918 | saturate |
| `bfmt6_e4m3` / `bfmt7_e4m3` | f8f6f4, A e4m3 | 0x8101810 / 0x8101c10 | b_fmt 6 / 7 |

**Verdicts.**
- **Negate with C present flips the sign of the operand (product).** One bit gives D = C − A·B; both bits give C + A·B. CONFIRMED on:
  - bf16, tf32, e4m3 and e2m1 (A and B);
  - f16 into F32 (A) and f16 into F16 (B);
  - e5m2 (A), e2m3 (B), e3m2 (A) and e3m4 (B).

  "Negate the result" and "negate ignored" are REFUTED.
- **u8 negate A and negate B trap 715:** CONFIRMED. This batch has no non-negated u8 control, so the attribution relies on the earlier x_num2 u8 runs.
- **Other 715 traps, CONFIRMED:**
  - c_format 2 and 3 on f16, tf32 and e4m3;
  - saturate on f16 into F32, and on e5m2, e3m2 and e3m4;
  - dense b_fmt 6 and 7.

**Evidence.**
- `x_p08_numerics/result_core5.json`
- `x_p08_numerics/verdicts.json`
- `x_p08_numerics/raw/batch1.json` (items 10–23)
- `x_p08_numerics/cases.pkl`

**Limits.**
- Only one negate bit was tested for each new format (A or B, not both).
- In `negB_C_f16acc_f16`, only 1 cell separates the law from exact terms. The negate verdict there rests on the −(A·B + C) rival (2724) and on "negate ignored" (43).
- Not run: c_format 2/3 on f8f6f4 formats other than e4m3, and b_fmt 6/7 with other A formats.

### 4.6 Still open
- **mxf4/nvf4 B MN-major:** which layout row traps. Next step: one cfg per item, or `salvage {on_error: true}` with a legal K-major row first.
- **mxf4/nvf4 A MN-major** in 64B, 32B and swizzle mode 1 (not run; none/128B are known 715).
- **Mechanism of "A·B contributes exactly 0"** (tf32 MN-major none/128B/64B/32B; non-tf32 MN-major in swizzle mode 1): operand read as zero, product dropped, or a read of zero-filled smem. Distinguishing them needs a nonzero background fill.
- **MN-major coverage:**
  - A and B both MN-major in one MMA;
  - more than one LBO/SBO geometry per layout, including tf32 with LBO ≠ SBO;
  - the LBO role in the single-atom cells (8-bit A 128B, 8-bit B 128B/64B, bf16/f16 B 128B);
  - nonzero base_offset;
  - MN-major at M=64, sparse, `.ws` and cg2;
  - sub-byte MN-major numerics.
- **TS:**
  - TS with an MN-major B;
  - TS-A from TMEM shown by value at M=64, `.ws`, sparse and cg2;
  - TS forms at N > 64.
- **F16 accumulation:**
  - the grid width F and C truncation (F24/F26 differ from the law in only 22/16 cells and C exact in 5, over 7 dumps);
  - the sign of a zero F16 result;
  - a subnormal f16 C.
- **X ≥ −133 clamp:** it never binds in p08. Its mechanism, and whether it applies to block-scaled kinds, are open.
- **Float law, remaining cells:**
  - cg2, sparse and `.ws`;
  - K-major swizzles with A and B in different modes;
  - e3m2 into F32 outside the x_num2 scope;
  - per-term RNE vs truncation for e2m1, e2m3, e3m4, F16-e4m3 and F16-e3m2;
  - C-RNE vs C-floor for e5m2, e3m4 and e2m3;
  - C below the anchor with e3m2.
- **M=64 footprint with a harness-mode-3 sentinel:** written vs untouched lanes.
- **nvf4:**
  - the SFB column for n = 224–255;
  - the SFB lane law for n ≥ 128;
  - "nonzero product" vs "nonzero A element" in a design that does not depend on an unpinned SFB column.
- **LAW-O/LAW-Q:**
  - LAW-Q (mxf8), and mxf4/mx4x8 LAW-O, a priori on new seeds;
  - an independent per-cell or opposite-sign C, e_C < E, and C truncation. `tc5_sem` has no per-cell D-init, so this needs a build or a cubin edit.
  - non-power-of-two ue4m3 rounding with negative partial sums (truncation toward zero vs floor).
- **Block-scaled idesc:** bit 6 on mxf8 with non-uniform data.
- **Negate and legality:**
  - the second negate bit on f16 (per accumulator), e5m2, e2m3, e3m2 and e3m4;
  - u8 negate with a non-negated u8 control in the same batch;
  - c_format 2/3 on f8f6f4 formats other than e4m3.

## 5. Runtime inputs: cta_group::2 descriptors, sparse semantics, TMEM-address and smem-descriptor edges, idesc bits

This section covers two packages: `x_p09_cg2desc_sparse` (CORE 1, 2, 5) and `x_p10_addr_desc` (CORE 3, 4).
- **Silicon.** Everything ran on B200. Every item that ran reports `NVIDIA B200` in its raw file; trapping items carry only the requested type (B200). Nothing in this section was run on B300.
- **Review.** Each package was reviewed on CPU (`wf/e0591_p09_cg2desc_sparse.json`, `wf/e0591_p10_addr_desc.json`). Where the review disagrees with the package, the review is used.
- **Numbering.** Package files call this record E0590 and its parent E0589. Read those as E0591 and E0590.
- **No timing.** This section has no rates, so no per-rung data applies.

### 5.0 Runs, instruments, accounting [A:E0591 sm_100a@B200]

| package | builds | batch (sid) | items / cells | trapping items (cells) | billed GPU s | `verdicts.json` C/R/NE: package → after review |
|---|---|---|---|---|---|---|
| `x_p09_cg2desc_sparse` | **New:** `tc5x_p09_cg2desc_sparse_1` (sha c65992c1…; `sem2c_i_ss`, `sem2c_qs_ss`, `sem2c_o2_ss`; `gen_sem2c.py` regenerates the `tc5x_sparse_2` source byte for byte) and `tc5x_p09_cg2desc_sparse_2` (sha 7e53043e…; `sem_qws_ts`, `sem_iws_ts`). **Reused:** `tc5x_scaled_3` (S1–S3, r14, r15), `tc5x_sparse_2` (S4, S5, r16), `tc5_sem`, `tc5x_blockscale_1` (S9) | 1 (4f5f028ca332) | 35 / 121 (102 ok) | 13 (19): 715 in r1–r6 and C5–C7; 716 in r8, r9, r12, r13 | 39.16 | 61/9/6 → 61/8/7 |
| `x_p10_addr_desc` | None. cfg-only runs on `tc5_sem` (h_ss, h_ts, hws_ss, q_ss, q_ts, qs_ss, qs_ts) and on `tc5x_sparse_1` (i_ts) | 1 (2929dc9441a3) | 26 / 88 (74 ok) | 14 (14): 700 ×3, 716 ×11 | 65.28 | 64/3/0 → 53/3/11 |

- **Billed GPU s.** This is the sum of `gpu_s` in each package's `gpu_ledger.jsonl` (one line each), 104.44 s in total.
- **Traps.** Every trap was a clean fault (`CUDA_ERROR_ILLEGAL_INSTRUCTION (715)`, `CUDA_ERROR_MISALIGNED_ADDRESS (716)`, `CUDA_ERROR_ILLEGAL_ADDRESS (700)`) and nothing hung. Every trapping item held one cell, except p09 C5–C7, which held 3 cells each.
- **Changes from the review.**
  - p09: the E0590 §4.5 entry (verdicts.json entry 56) moves from REFUTED to NOT-EVALUATED (§5.2).
  - p10: the 9 K-block-advance entries (58–66) and the 2 "SBO ≡ 16 mod 32" rule entries (40, 41) move to NOT-EVALUATED (§5.4); the 716 observations behind entries 40 and 41 stand. Bit 46 is removed from the 5 reserved-bit entries (44, 47, 50, 53, 56).
- **Input integrity (review).**
  - p09: for every OK item (22), the cubin sha256 equals the patch sha, and the cfg, smem and TMEM input sha256 equal `plan.pkl`.
  - p10: for all 12 successful items, the input sha256 equals the cells rebuilt from `p10_cells.py`. The pkl dumps equal the raw-decoded dumps (74 cells).
- **CPU self-tests.**
  - `p09_fake.py` synthesises a dump that obeys every a-priori law, plus one perturbed word. `p09_an.py` returns 16383/16384 with 1 non-tag (`x_p09_cg2desc_sparse/p09_result_fake.json`). The fake result predates the GPU result (file times 23:34 vs 23:39).
  - The output of `p09_validate.py` was not saved. The review re-ran it and it passes.
- **Instruments.**
  - Address tags (E0590 instrument b). p09 makes the tags unique per CTA rank and adds TMEM tags for TS-A.
  - Random data against a byte-exact model (E0590 instrument a).
  - SF code maps (p09): all data are 1.0, so D/32 = 2^(code−127).
  - Shift equivalence (p10): the +2 cell must equal the +0 control shifted by 2. Negative control: 16/3840 (sparse), 0/3840 (mxf8).
  - Reference equivalence (p10): the test cell must equal the "used as given" reference cell. The law and rival references share only 18–768 words.
- **Gate limits that apply below.**
  - In p09, the stray-write gate cannot fail on 72 of the 102 OK cells, because their dump window equals the footprint: the 40 cg2 M=256 cells other than D column +2/+100 (N=64, plus the N=128 TS and N=256 B-tag cells), and the 32 cg1 M=128 cells (all CORE 5, swizzle, o2_ts, r10/r11 and `.ws` M=128 cells).
  - In p10, the `written` fields count undumped, zero-filled columns. No claim uses them.

### 5.1 CORE 1 (p09): smem descriptors, TMEM offsets, TS-A and SF under cta_group::2 [A:E0591 sm_100a@B200]

**Questions tested.**
- Does each CTA of a cg2 pair read its own smem rows with the 1-CTA laws of E0590 §2.1?
- Which TMEM offsets are honoured, ignored or trap under cg2?
- Where are TS-A and the scale factors read?

**Design and controls.**
- **Descriptor cells:** bf16 tags, unique per rank. A-tag cells pair a tagged A with a one-hot B; B-tag cells do the reverse.
- **TS-A cells:** TMEM tags encode (rank, lane, column, half). The smem A region is zeroed, so A can only come from TMEM.
- **SF cells (mxf8, N=64):** the codes encode either (rank, column) (SA1/SB1) or the lane (SA2/SB2). All data are 1.0.
- **Pre-registration:** the laws and rivals were fixed in `p09_plan.py` (23:32) before the run; the SF models, including the D-lane rivals, already appear in `p09_result_fake.json` (23:34), before the batch returned (23:39).

**5.1a Smem descriptor laws (bf16).** Score = law hits/misses over cells.

| law (a priori) | layouts (LBO,SBO) | score | disc. cells | rivals (matches) | verdict |
|---|---|---|---|---|---|
| A, M=256: row m is read from CTA m//128 as local row m%128, under the §2.1 law | K none (2048,128), (4112,2832), (128,256) start+400; K 128B SBO 1152; K 128B SBO 1024 bo5; K 64B SBO 640 bo3; K 32B SBO 384 bo1; MN none (128,2048); MN 128B (2048,1024); MN 32B (512,256) | 10/0, 16384/16384 each | 10 | no-split (rank 0 serves all rows) 8192; LBO/SBO swapped 1024; swizzle ignored 0–1536; bo ignored 0 | CONFIRMED |
| A, M=128: CTA m//64, local row m%64 | K none (2048,128); K 128B SBO 1152; K 128B bo5; K 32B bo1; MN none (128,2048); MN 128B (2048,1024) | 6/0, 8192/8192 each | 6 | no-split 4096; swapped 1024; swizzle ignored 0–768 | CONFIRMED |
| B, M=256: row n from CTA n//(N/2), local row n%(N/2) | at N64: K none, K 128B bo5, MN none, K 32B bo1; at N256: K none (128,256) | 5/0 (16384; 65536 at N256) | 5 | no-split 8192 (32768 at N256); swapped 4096; bo ignored 0 | CONFIRMED |
| B, M=128 | at N64: K none, K 128B bo5, MN none; at N128: K none (128,256) | 4/0 (8192; 16384) | 4 | no-split 4096 (8192); swapped 2048 | CONFIRMED |

**5.1b TMEM offsets and TS-A under cg2 (bf16 unless stated).**

| operand / probe | M | result | rival or control (matches) |
|---|---|---|---|
| D column +2, +100 | 256, 128 | exact on both CTAs (4 cells) | Stray gate non-vacuous: 0 stray among 16384–40960 non-footprint words. 100 ≡ 4 mod 32, so there is no 32-column alignment |
| D column +1 | 256 | 716 | no legal control in the same item; S1 ran the same cfg with D +2 (and +0) in this batch |
| D lane +32 | 256 | ignored: 16384/16384 under the no-offset map | dump = footprint |
| TS-A law: A row m at CTA m//128, lane m%128, column a + k//2 | 256 | 3/0: a+0 at N64 and a col +4 at N64 (16384 each); a+0 at N128 (32768) | column-ignored 0 (col +4 cell). 1 disc. cell: the two a+0 cells carry no recorded rival |
| TS-A law: A for D(m,n) at CTA m//64, lane 64·(n//(N/2)) + m%64 (the D lane of (m,n)), column a + k//2 | 128 | 2/0: a+0 and a col +8, 8192/8192 each | lane m%64: 4096; lane 64+m%64: 4096; column-ignored: 0 (col +8 cell). 2 disc. |
| TS-A column +2 | 256 | 716 | no legal control in the same item; S3 ran the same cfg at a +0 and +4 in this batch |
| TS-A lane +32 | 256 | ignored: source lane m%128 on 16384/16384 | lane-honoured 0 (review) |
| metadata column 258 (+2), bf16 and e4m3 | 256, 128 | 0 mismatches in all 4 cells | column-ignored 349 / 180 (bf16, M256 / M128); 76 / 43 (e4m3) |
| metadata lane +32, bf16 | 256 | ignored: 0/16384 mismatches | lane-honoured (wrap) 403/16384 (review) |
| SFA and SFB column +2, mxf8 | 256 | used as given | column-ignored 0/16384 each (the SFB model is the review's) |
| SFA and SFB lane +32, mxf8 | 256 | ignored | lane-honoured 0/16384 each (review) |

- **Consequence.** For cg2 M=128 TS (bf16), each CTA's 64 A rows must be written twice, at lanes m%64 and 64+m%64, as for `.ws` lane blocks (E0590 §2.7). This reads the (m,n) labels through the E0590 cg2 M=128 D layout (see Review limits).
- **Status of that law.** The law was stated a priori (the hypothesis line in `p09_plan.py`). It rests on 2 discriminating cells.

**5.1c SF location under cg2 (mxf8, N=64).** The a-priori law is the one `p09_fake.py` synthesises: the 1-CTA SF law of E0590 §2.9 applied to the local row ml = m%(M/2), in the CTA that holds the D row.
- SFA: lane ml, column sfa + ml//32.
- SFB: lane 32·(ml//32) + n%32, column sfb + n//32.

| M | cell | a-priori law | other pre-registered models |
|---|---|---|---|
| 256 | SA1 (SFA rank, column) | 16384/16384 | global row, sfa + m//32: 8192 |
| 256 | SA2 (SFA lane) | 16384/16384 | D lane: 16384 (identical at M=256) |
| 256 | SB1 (SFB rank, column) | 16384/16384 | rank = B-half owner n//(N/2): 8192; column sfb + (n%(N/2))//32: 8192 |
| 256 | SB2 (SFB lane) | 16384/16384 | 32·(Dlane//32) + n%32: 16384 (identical at M=256) |
| 256 | SFA col +2, SFB col +2, SFA lane +32, SFB lane +32 | 4 × 16384/16384 | see 5.1b |
| 128 | SA1 | 8192/8192 | global row: 4096 |
| 128 | SA2 | **4096/8192, miss** | D lane L = 64·(n//32) + m%64: 8192/8192 |
| 128 | SB1 | **4096/8192, miss** | column sfb + (n%(N/2))//32: 8192/8192; B-half owner: 2048 |
| 128 | SB2 | **4096/8192, miss** | lane 32·(L//32) + n%32: 8192/8192 |

- **A-priori score: 9 hits, 3 misses.** The misses are M128 SA2, SB1 and SB2: `verdicts.json` entries 24, 26 and 29 (REFUTED).
- **Discriminating cells: 10 of 12.**
  - 8 against the recorded rivals: M256 SA1, SB1, SFA col +2 and SFB col +2, plus the 4 M128 maps.
  - 2 more against the review's lane-honoured model: the M256 lane +32 cells.
  - M256 SA2 and SB2 do not discriminate, because the D lane equals ml at M=256.
- **M=256: the a-priori law is CONFIRMED.** Each CTA applies the 1-CTA law to its local row, in its own TMEM. SFB comes from the CTA that holds the D row, at column sfb + n//32. So **each CTA needs SFB for all N**, not only for its own B half (shown at N=64).
- **M=128: the a-priori law is REFUTED (1 hit, 3 misses); the pre-registered D-lane rival is CONFIRMED (4/4 on the M=128 maps, 3 of them discriminating against the a-priori law).** It was picked after the a-priori law missed.
  - SFA sits at the D lane L = 64·(n//32) + m%64, column sfa + (m%64)//32. The column follows m%64, not L: the D-lane-column model scores 4096.
  - SFB sits at lane 32·(L//32) + n%32, column sfb + (n%(N/2))//32.
  - Like TS-A, the SF must therefore be present in lanes 64..127.
  - At N=64, n//32 equals n//(N/2), and the SFB column term is the constant sfb. So "n%(N/2)", "n%32" and "constant" are not separated.

**Verdicts.** The descriptor laws and the cg2 M=128 TS-A D-lane law are CONFIRMED. The offsets are as tabulated. SF location (N=64 only): the a-priori local-row law is CONFIRMED at M=256 and REFUTED at M=128, where the pre-registered D-lane rival is CONFIRMED.

**Evidence.**
- `x_p09_cg2desc_sparse/p09_result.json`: items S1, S2, S3 and S6; metadata cells in S4 and S5; r12–r16.
- `x_p09_cg2desc_sparse/verdicts.json`, entries 0–34.
- `x_p09_cg2desc_sparse/p09_plan.py`, `x_p09_cg2desc_sparse/p09_fake.py`, `x_p09_cg2desc_sparse/p09_result_fake.json`.

**Review limits.**
- The descriptor and TS-A laws were tested on bf16 only.
- The D, TS-A, metadata and SF lane offsets were tested at M=256 only, and only at +32.
- The SF cells used mxf8 at N=64 with all-1.0 data. They therefore assume the cg2 block-scaled D element map, which is confirmed separately at M=256 in §5.2.
- The B identity is the same in both CTAs and both halves. The cg2 M=128 (m,n) labels (TS-A and SF) therefore rest on the E0590 bf16 cg2 M=128 D layout, and the data do not show which B half feeds lanes 64..127.
- The stray gate is vacuous on every cg2 M=256 cell here except D column +2/+100.

### 5.2 CORE 2 (p09): sparse semantics gaps [A:E0591 sm_100a@B200]

**Tested.** The sparse items left NOT-EVALUATED in E0590 §4.5 and §2.13.

**Design and controls.**
- Random data and random metadata were scored against a byte-exact gather model (the E0590 §2.8 laws).
- The package rebuilt references from the stored images (`ref_from`) for the sp2 and sp1 cells only.
- The review independently rebuilt the S4, S5, S8, r10, r11, r16, S13 and S14 references, plus the `.ws` and swizzle references. All agree.
- tf32 metadata used only the clean codes 0x4 and 0xE.

| item | cells (N=64) | result | rivals (matches) | verdict |
|---|---|---|---|---|
| cg2 sparse values | tf32, f16 and u8 at M256 and M128; s8 and e5m2 at M256. u8 and s8 run on UTCIMMA.2CTA (new build) | 0 mismatches in all 8 cells | "M=128 law per CTA" at M=128: 2156 (tf32), 2165 (f16), 2058 (u8) of 8192. At M=256 the only recorded rival (tf32, the same model) equals the law, 16384/16384. Refs hold 79–1589 distinct values, at most 4% zeros | CONFIRMED |
| cg2 selector 1 | tf32 M256; f16 M128 | exact: reads meta+1 | selector-ignored: 295/16384 for tf32 (review; the package's 0 was an artifact of NaN-marking), 163/8192 for f16 | CONFIRMED |
| cg2 selectors 2 and 3 | bf16 M256 | 715, 715 | legal control in this batch: S4 bf16 M256, selector 0 (metadata column 258), same kernel | CONFIRMED |
| block-scaled sparse, cg2 M=256, SF = 1.0 | mxf8 sparse; mxf4 sparse; mxf4 dense control | 0/16384 in all 3 | D-map row- and column-shift rivals: 40–211/16384 (review) | CONFIRMED for values and for the cg2 M=256 block-scaled D element map. The SF law under sparsity at cg2 is NOT-EVALUATED |
| mxf4 TS (o2_ts) sparse, cg1 M128 | sparse cell; dense TS control | 0/8192 in both. Compressed A sits at column a + j//8, nibble j%8, at the D lane | shift rivals 13–26 (review) | CONFIRMED. The random-data dense control also confirms the cg1 o2_ts D map (lane m, column n) |
| 8-bit `.ws` TS (UTCQMMA.WS and UTCIMMA.WS, A in TMEM) | dense: e4m3 M128 and M64, u8 M128. Sparse: e4m3 M128, M64 and M32, u8 M64 | 0 mismatches in all 7. A (and, for sparse, the metadata, column g//8) was placed at lane M·b + m in every lane block b, as identical copies | none recorded | CONFIRMED for values. Which block's copy is read is untested. Legality was already in E0590 §2.4 |
| sparse 64B swizzle, cg1 M128 | bf16 and e4m3, A start +0 and +32 B | 0/8192 in all 4 | start-ignored: 151 (bf16), 29 (e4m3) of 8192 (review) | CONFIRMED |
| sparse 32B swizzle, where B reads 64 B of K per row | bf16 and e4m3, each at (LBO 4096, SBO 512) and at (LBO 12288, SBO 512, bo 1) | 0/8192 in all 4. The second 32-B atom row is at +LBO | LBO ignored (+256): 36–206; chunk at +SBO: 47–235 (review) | CONFIRMED, for 32B only |
| selector 1, cg1 M128 | e5m2, s8, e2m1, e3m2 | 715 in all 4 | no in-batch sel=0 control. Sel 0 is legal per E0590 §2.2 and §2.4 | CONFIRMED |
| odd metadata base column 259 | bf16, e4m3 | 716, 716 | odd column rounded down (recorded rival) predicts a run | CONFIRMED |
| even base column with selector 1 | bf16 at 258 (reads 259); f16 at 260; tf32 at 262 | 0/8192 in all 3 | offset-ignored and selector-ignored: 114–201 (review; the package's tf32 zeros are NaN-marking artifacts) | CONFIRMED |

**Laws and scores.**
- **E0590 per-CTA metadata law, applied to new kinds.** At M=256 each CTA uses the M=128 law on m%128; at M=128 it uses the M=64 law on m%64.
  - Score 8/0, but only 3 cells discriminate (the M=128 cells).
  - None of the 5 M=256 cells has a discriminating rival (tf32's recorded rival equals the law there), so non-discriminating cells inflate the 8/0.
- **K-major swizzled LBO.** When one MMA reads more K than one swizzle row, the next atom row sits at +LBO.
  - Score 4/0, all 4 discriminating.
  - Whether the XOR is applied after or before adding LBO has 0 discriminating cells: both LBO values have address bit 7 clear.
  - The law cannot be observed at 64B or 128B swizzle, where no MMA reads K beyond one atom row.
- **Metadata column parity applies to the base column only.** Score 5/0 (2 traps, 3 runs).
  - The 2 traps discriminate against the recorded rival "odd column rounded down".
  - The 3 runs discriminate against "parity applies to the column read"; that rival was not recorded, and E0590's base 256 + selector 1 (reading 257) already contradicted it.
- **E0590 §4.5 even-column/column-pair explanation of selector legality.** The package marked it REFUTED, because 8-bit selector 1 gives 715 while an odd base column gives 716. The review overturns this:
  - The new cells fit the hypothesis. An odd base column traps for both widths, a 16-bit selector reaches odd column 259, and 8-bit selector 1 is illegal.
  - The 715/716 difference only shows that the 8-bit selector rule is enforced as instruction legality rather than as an address fault.
  - **The mechanism is NOT-EVALUATED, and the hypothesis is not refuted.**

**Evidence.**
- `x_p09_cg2desc_sparse/p09_result.json`: items S4–S14 and r1–r11.
- `x_p09_cg2desc_sparse/verdicts.json`, entries 35–57.
- `x_p09_cg2desc_sparse/p09_cg2sp.cu`, `x_p09_cg2desc_sparse/p09_wsts.cu`.

**Review limits.**
- The stray gate is vacuous on the cg2 M=256 cells and on the cg1 M=128 cells (including `.ws` M=128); it is non-vacuous on cg2 M=128 and `.ws` M=64/M=32.
- The TS cells (S9–S12) also left a copy of A in smem. That A came from TMEM rests on the SASS form, not on the data.
- In the `.ws` cells, A and the metadata are identical in every lane block, so which block's copy is read is untested.
- tf32 was tested with clean metadata codes only.

### 5.3 CORE 3 (p10): TMEM-address edges, cta_group::1 [A:E0591 sm_100a@B200]

**Tested.** The TMEM items left open in E0590 §2.5 and §2.13.

**Design and controls.**
- 17 items held one cell each: the 15 trap-candidate probes (14 trapped; C3.2 ran) and the two mode-1 probes of C4.2 (both ran).
- Grouped value cells carry their own +0 controls.
- **TS-A lanes:** 2-digit TMEM tags. The review reverse-looked up every element over the whole TMEM image.
- **D +2:** shift equivalence.
- **Metadata and SF offsets:** reference equivalence. Each test cfg differs from the base only in the meta, sfa or sfb word.
- No trap predictions were recorded.

| operand, probe | kind, shape | result | rivals (matches); discriminating cells |
|---|---|---|---|
| D column bit 9 (d_rel 0x240) and bit 15 (0x8040) | SS bf16 M128 N64 | 700, 700 | "masked mod 512" would run at column 0x40: REFUTED. 2 disc. |
| D at columns 480..511 | SS bf16 M128 N32 | runs. Dumped columns 0..255 all keep the sentinel (no wrap) | "start ≥ 480 → 700" REFUTED. "Footprint crossing column 512 → 700" scores 5/0 together with E0590's cells (480..543 and 496..527 → 700; 240..271 and 448..511 run). Only this cell discriminates |
| D column +1 | c_format 0 (f16 in, F16 acc), sparse bf16, mxf8; SS M128 N32 | 716 in all 3 | the +0 controls ran in grouped items |
| D column +2 | same 3 kinds | f16 tags 2048/2048 (columns 0..1 sentinel, high halves 0); sparse 4096/4096; mxf8 4096/4096 | rounded-to-column-0: 0. Unshifted: 16 (sparse), 0 (mxf8). Negative controls 16/3840 and 0/3840. 3 disc. |
| TS-A lane +32 | tf32, e4m3, u8, mxf8; TS M128 | ignored: 1024/1024 (tf32), 4096/4096 (others); controls full | honoured: 0. 4 disc. against "honoured", 0 against "lane mod 32" |
| TS-A lane +16 | tf32, e4m3, mxf8 | 716 in all 3 | u8 not run |
| TS-A column +2 | u8, mxf8 | 716, 716 | With E0590's +4 runs, "multiple of 4" fits every kind tested. +1 and +3 not run for u8 and mxf8 |
| metadata column 290 (+2) | sparse TS bf16 M128; `.ws` SS bf16 M128 N64 | used as given: 4096/4096; 8192/8192 | unshifted reference: 18; 41 |
| metadata lane +32 | same 2 forms | ignored: 4096/4096; 8192/8192 | lane-rolled reference: 18; 34 |
| SFA and SFB column +2 | mxf8 TS M128 | used as given: 4096/4096 each | 544 (SFA), 416 (SFB) |
| SFA and SFB lane +32 | mxf8 TS M128 | ignored: 4096/4096 each | 768 (SFA), 608 (SFB) |
| SFA column +1 | mxf8 TS M128 | 716 | SFB +1 not run |
| fp6 TS-A at M=64 | e3m2, q_ts M64 | one element per byte, value from the low 6 bits, at D lane 32·(m//16) + m%16: 2048/2048. Unused lanes keep the sentinel | packed6 93; chunk16 156; high 6 bits 46 (review); lane m 538 (review) |

**Verdicts.** Every row is CONFIRMED or REFUTED as tabulated; the review leaves `verdicts.json` entries 0–30 unchanged.

**Evidence.**
- `x_p10_addr_desc/p10_result.json`, cells C3.1–C3.8.
- `x_p10_addr_desc/verdicts.json`.
- `x_p10_addr_desc/raw/p10_batch1.json` (error strings).
- `x_p10_addr_desc/p10_cells.py`.

**Review limits.**
- Every "lane field ignored" result (TS-A, metadata, SFA, SFB) rests on +32 alone. That cannot separate "ignored" from "masked to the 32-lane quadrant".
- "D even" for the three new kinds rests on +1 and +2; +3 was not run.
- Under TS, the 2-column SF granularity was shown for SFA only.
- C3.2 shows only that nothing faults. The columns 480..511 are never dumped, so a silently dropped write is not excluded.
- The sparse D-alignment cells used all-zero metadata. That is fine for placement but says nothing about the metadata.
- D column bits 10–14 were not run.

### 5.4 CORE 4 (p10): smem-descriptor edges, cta_group::1 [A:E0591 sm_100a@B200]

**Tested.** The descriptor items left open in E0590 §2.1 and §2.13.

**Design and controls.** Address tags (E0590 instrument b). Rivals that are identical to the law on CPU are flagged as `nondisc_rivals` in `p10_result.json`.

| item | cells | result | rivals (matches); non-discriminating | verdict |
|---|---|---|---|---|
| LBO above 32 KiB (A, K-major none, SBO 256) | LBO 36880, 65536, 81920 | 2048/2048 in all 3 | mod-32K 1024; dense-128 1024. mod-64K equals the law at 36880 | CONFIRMED, 3 disc. |
| SBO above 6144 B (B, K-major none, N16, LBO 128) | SBO 12304, 32768, 65536 | 256/256 in all 3 | capped-6144 128; dense-256 128. mod-32K and mod-16K equal the law at 12304 | CONFIRMED, 3 disc. |
| LBO field 0x3fff (0x3fff0 B), start 1024 | 1 | 700 | The cell's own model was "start+LBO wraps mod 2^18", i.e. an in-arena read at start−16 that runs. That model is REFUTED | Silent wrap REFUTED. The cause is NOT-EVALUATED: an out-of-window sum, a larger modulus and a field check would all give 700 |
| mode 1 K-major, tf32, M=64, (128,1024) | 1 | 512/512 on the M=64 D lanes; unused lanes keep the sentinel | sw128 8; 16-B granule 128 (review); M=128 lanes 128 (review) | CONFIRMED (single cell) |
| mode 1 K-major, e2m1 under kind::f8f6f4 (q_ss), M128 N32, (128,1024) | 1 | 4096/4096 with chunk16 packing | m1_packed32B 2182: it equals the law by construction on the 2048 elements with k<16, and matches 134/2048 with k≥16. 16-B granule 1246 (1024 by construction). sw128-chunk16 340. byte container 539. high nibble first 308 (review) | CONFIRMED (single cell) |
| mode-1 SBO, K-major tf32, LBO 128 | SBO 48, 80, 64 | 716, 716, 1024/1024 | dense-512: 32. floor-32 and ceil-32 equal the law at 64 | "SBO < 32 → 716" REFUTED (48 and 80 discriminate). "SBO ≡ 16 mod 32 → 716" vs "SBO not a multiple of 64 → 716": NOT-EVALUATED, see below |
| reserved bits 14, 15, 30, 31, 47, 48 and 53..60, set jointly on A | 64B K bf16 (0,512); 32B K bf16 (0,256); none MN bf16 (2048,128); 128B K tf32 (0,1024); 64B MN bf16 (4096,512). Each has a clean control | full score in all 5; controls full | address-law rivals: no-swizzle 128 / 128 / 64 / 8; K-major 256 | CONFIRMED (bf16, tf32). The package also listed bit 46 as set, but bit 46 (version) is already 1 in the clean descriptor, so it was never varied (decoded from the cfgs) |
| lbo_mode (bit 52) = 1 | the same 5 configs | full score in all 5 | — | CONFIRMED. Only none MN and 64B MN discriminate, the 2 configs that use LBO |
| K-block start | K none (2048,128) and MN none (2048,128) at +4096, +8192, +12288; MN 128B (8192,1024) at +2048, +4096, +6144 | 2048/2048 in all 9 | start-ignored 0 (review, all 9). The "K-block j" model equals the base law at the programmed start in all 9 cells. The rivals start+LBO·j, start+32j and start+SBO·j model other programmed starts and cannot fail | "Programmed start honoured": CONFIRMED. K-block advance as a law: NOT-EVALUATED, see below |

- **Reserved bits and lbo_mode=1 are no-effect laws.** Per rule 4d their 5/0 scores commit to no nonzero effect. For lbo_mode, the 2 MN cells discriminate against "LBO ignored"; no specific rival was scored for the reserved bits.
- **Mode-1 SBO form.** No K-major cell separates "≡ 16 mod 32" from "not a multiple of 64": the traps are at 16, 48 and 80, and the runs at 64, 128, 512, 640, 1024 and 2048. The package's "≡ 16 mod 32" holds for K-major only if E0590's MN-major (2048,32) run carries over.
- **K-block advance.** 0 cells discriminate. The review overturns the package's CONFIRMED, so the E0590 status is unchanged.
- **MN 128B "XOR after the add".** 0 cells discriminate, because every start is a multiple of 1024. A start of +128 would separate the two models.

**Evidence.**
- `x_p10_addr_desc/p10_result.json`, cells C4.1–C4.5.
- `x_p10_addr_desc/verdicts.json`, entries 31–66.
- `x_p10_addr_desc/raw/p10_batch1.json`.

**Review limits.**
- Mode 1 at M=64 and mode 1 with e2m1 each rest on one cell, at (128,1024).
- The reserved bits were set jointly, and only on bf16 and tf32.

### 5.5 CORE 5 (p09): idesc bits [A:E0591 sm_100a@B200]

**Tested.**
- Dense idesc bits 6, 23 and 29 on kinds other than bf16.
- Block-scaled bits 3 and 6.

**Design and controls.** Random data at M128 N64 SS, cg1. Each bit cell is compared with a byte-exact reference and with the bit-off control in the same item.

| kind (c_format) | control | bit 6 | bit 23 | bit 29 |
|---|---|---|---|---|
| tf32 (F32) | 0/8192 | 0/8192; D bitwise equal to the control | same | same |
| f16 (F32) | 0/8192 | same | same | same |
| e4m3 (F32) | 0/8192 | same | same | same |
| u8 (S32) | 0/8192 | same | same | same |

- **Dense bits 6, 23 and 29 have no effect: 12/0.**
  - This is a no-effect law, so per rule 4d it commits to no nonzero effect, and no recorded rival predicts a specific change of D.
  - E0590 §2.2 left open a 3-bit c_format alias: with c_format 1 or 2, setting bit 6 gives code 5 or 6. That alias also predicts an unchanged D, so the 4 bit-6 cells do not discriminate against it.
- **Block-scaled bits 3 and 6: NOT-EVALUATED per bit.**
  - On mxf8, mxf4 and nvf4, the grouped item (control, bit 3 and bit 6 in one launch, 5-s timeout) trapped 715.
  - The control's legality was not shown in this batch. It is inferred from earlier `tc5_sem` block-scaled M128 N64 runs (x_blockscale exp1/exp2), and from the same SF columns running here on other builds.
  - So bit 3, bit 6, or both trap 715.

**Evidence.**
- `x_p09_cg2desc_sparse/p09_result.json`, items C1 and C3–C7.
- `x_p09_cg2desc_sparse/verdicts.json`, entries 58–75.

**Review limits.**
- Only one shape was tested (M128 N64 SS).
- The dump window equals the footprint (columns 0..63), so any stray write outside the footprint is invisible.

### 5.6 Still open

**Idesc and selectors**
- **Block-scaled idesc bits 3 and 6, one at a time.** Needs 6 one-cell items (mxf8, mxf4, nvf4 × bit 3, bit 6) plus an in-batch legal control.
- **Dense idesc bits 6, 23 and 29 beyond the tested cells.**
  - Other shapes and forms: M=64, N≠64, TS, `.ws`.
  - A bit-6 cell where a 3-bit c_format alias would change D.
- **Sparse selectors.**
  - Selector 1 on e2m3.
  - The 8-bit selector traps with an in-batch sel=0 control.
  - tf32 with non-clean metadata codes at cg2.

**cta_group::2**
- **TMEM offsets.**
  - D and TS-A lane +16, at M256 and M128.
  - All lane offsets at M=128.
  - Lane offsets of +64 and +96.
  - Odd SF and metadata columns.
- **SF law.**
  - The cg2 M=128 SF law at N>64: n%(N/2) vs n%32 vs constant for the SFB column, and n//32 vs n//(N/2) in the lane term.
  - The SF law with non-uniform data.
  - Block-scaled sparse at cg2 with non-uniform SF, i.e. the SF law under sparsity.
- **Descriptors and TS-A.**
  - Descriptor and TS-A laws on kinds other than bf16.
  - cg2 64B swizzle for B, and MN-major 64B.
  - Which B half feeds lanes 64..127 for cg2 M=128 TS and SF. This needs distinct B halves.
- **p10's TMEM and descriptor edges** have not been run under cg2.

**Sparse operands**
- **K-major swizzled LBO with LBO address bit 7 set.** Separates XOR-before from XOR-after adding LBO.
- **8-bit `.ws` TS.** Which lane block's copy is read, using copies that differ.
- **TS reads of A shown by value.** Needs poisoned smem A, for mxf4 o2_ts and for `.ws` TS.
- **E0590 §4.5 even-column/column-pair mechanism.** Consistent with every cell so far, but untested.

**TMEM addresses**
- **Stray writes outside the footprint.** Needs a dump wider than N in the cells whose dump window equals the footprint.
- **D column.**
  - Column bits 10–14.
  - The D values at columns 480..511, to separate execution from a silent drop. This needs a dump of columns ≥ 256.
  - D +3 for c_format 0, sparse and block-scaled kinds.
- **TS-A.**
  - For kinds other than bf16: lane +1, +64 and +96, and the M=64 lane-bit-4 rule.
  - Lane offsets for mxf4 and nvf4.
  - u8 lane +16.
  - Column +1 and +3 for u8 and mxf8.
- **"Lane field ignored" vs "masked to the 32-lane quadrant".** For TS-A, metadata, SFA and SFB; needs +64 and +96 under TS and `.ws`.
- **Metadata.** Selector 1 with an offset column, and odd columns, under TS and `.ws`.
- **SF.**
  - SFB +1 under TS.
  - SF offsets under `.ws`. No block-scaled `.ws` form has been built.
  - The TS SF lane law and the TS block-to-byte order.

**Smem descriptor**
- **Mode-1 SBO rule form.** Needs a K-major cell at SBO 96 or 160.
- **Reserved bits.**
  - Set one at a time under 64B, 32B and MN-major layouts.
  - On 8-bit kinds.
  - Bit 46 as a varied bit.
- **K-block advance as a law.** Needs MN 128B with a start whose address bits 7..9 are non-zero (e.g. +128).
- **Mode 1.** fp6 sub-byte K-major, and sub-byte at M=64.
- **LBO and SBO wrap.**
  - The cause of the 700 at LBO field 0x3fff.
  - LBO field bit 13 alone.
  - The SBO wrap.

**Other silicon**
- **B300 (sm_103a).** Everything in this section.

## 6. Collectors: A_KEEP/A_REUSE, B_KEEP/B_REUSE/BUFFERn semantics and cost

This section covers two packages, both run on B200 only; nothing here ran on B300. Each package has an independent review, and the review wins: claims it marks WRONG or UNSUPPORTED are dropped or narrowed below. "E0590 §x" means a section of the parent record. Every table value below was re-derived for this section by an independent decode of `x_p11_collA/raw/batch{1,2,3}.json` and `x_p12_collB/raw/batch2.json`. Two review figures did not reproduce and are corrected here: the smallest invalidating foreign-op offset in §6.2 (15 cy, not about 21) and the pair-model fit count in §6.5 (5/9 shapes, not 6/9).

| package | CORE items | batches (sid) | items | traps | billed GPU-s = Σ `gpu_s` in `gpu_ledger.jsonl` | `verdicts.json` |
|---|---|---|---|---|---|---|
| `x_p11_collA` | 1-3 | 3 (3461c21f7d01, 0b5c6abf1ed3, 4495c34e1910) | 10 (4+3+3) | 0 | 43.0 (18.49 + 7.25 + 17.26) | 20: 15 CONFIRMED / 3 REFUTED / 2 NOT-EVALUATED |
| `x_p12_collB` | 4-6 | 1 (bc30bf140455; B200 uuid 339db024) | 16 | 3 (all 715, all predicted, each pinned to its cfg by salvage) | 22.22 | 25: 24 CONFIRMED / 0 REFUTED / 1 NOT-EVALUATED |
| total | | 4 | 26 | 3 | 65.22 | |

The reviews correct several CONFIRMED entries in both `verdicts.json` files. The verdicts below already include those corrections.

**p11 instruments.** Generators are `x_p11_collA/gen_cw.py` (artifact tc5x_p11_collA_1) and `x_p11_collA/gen_cw2.py` (tc5x_p11_collA_2); disassembly is in `x_p11_collA/dis_tc5x_p11_collA_{1,2}.json`. Every launch is 1 CTA, M128. A tests use SS bf16, B tests use `.ws`.
- **Blocks.**
  - **W** (warp 0): q plain MMAs queued, then an `.A_KEEP` fill (A slot 1, version v1), then a spin delay of 32 cy per iteration. Optionally a guarded mid MMA follows (`@UP0`, set at runtime) and an in-window rewrite (4× `STS.U16` + `FENCE.VIEW.ASYNC.S`). The block ends with `.A_REUSE.A_KEEP` or a plain MMA.
  - **PWA**: warps 0 and 1 run in one region with a per-warp branch, ordered by an smem-flag handshake.
  - **BK / BR / GX**: `.ws` B_KEEP, B_REUSE and a guarded `.ws` MMA with BUFFERn and no collector bits (a discard; bsel 4 = non-`.ws`), with BUFFER0-3 chosen at runtime.
  - **WM**: minimal rewrite path. **WG**: guarded MMA that carries A flags. **WF**: counted loop plus NOP pads.
- **Value encoding.** D = (m+1) + 512(n+1) + v·2^18 + (u·w)·2^20, decoded as the tag [v, u·w].
  - u is the A slot: 1 is the fill, 3 is the reuse MMA's own descriptor. w is the B slot.
  - A reuse that reads [1,1] kept the collector; one that reads [1,3] dropped it.
- **Gap** = from before MMA1 to after MMA2 issue, in SM-clock stamps.
- **Decode of the raw data** (review, reproduced here).
  - Each of the 3456 regions is either one tag with a full (m,n) map, or pure sentinel.
  - The cfg rows and the smem image hash-match what ran.
  - Tags are identical across reps in all 235 repeated groups (the review: D bit-identical).
  - The compact dumps sample 16 of 512 columns; the 6 full-dump cells are consistent.
  - The cell counts in `verdicts.json` count a cell once per check; distinct counts are given below.
  - The synthetic decode-chain check covered batch 1 only.

**p12 instruments.** The plan is `x_p12_collB/plan2.py`. All kernels are binary edits of E0590 artifacts tc5x_masks_1/2 and tc5_mma_all, with edit reports in `x_p12_collB/edit_report_cB_*.json`.
- **msk kernel** (value tests): 1 CTA, `.ws` kind::f16 SS M128 N64.
  - D = (m+1) + 512(n+1) + v·2^18 + w·2^20.
  - Image img0 puts B1..B4 = w1..w4 in smem; img1 puts w5..w8 at the same addresses.
- **mt / mma ladders** (costs): 148 CTAs, 32/64/128/256 MMAs, 3 reps.
  - Per-rung data is in `x_p12_collB/result2.json` (`rung_done_med`, `cta0_points`).
  - The value gate is a uniform fill, D = nmma·expect, so it checks only the MMA count.
- **Replicates** are duplicate chains inside one launch, not independent runs.
- **Harness facts.**
  - KernelBox allows at most 16 buffers per item. An earlier plan for this package (`x_p12_collB/plan.py`), refused before submission and never on a GPU, had items with 38 and 44 buffers.
  - `plan2.py` packs each role into one buffer, so every item has at most 7. A CPU check shows the packed cfg bytes equal the per-step bytes.
  - `'kernel': i` selects `func_names[i]` from parallel cubin slots. This batch confirms it: two `mma_h_ss` taken from different cubins give 8 vs 39 cy at N8.

### 6.1 CORE 1 (p11): a guard-false MMA evicts the collectors

**Question.** Does a guard-false MMA (`@!UP0`, false at runtime) between a fill and a reuse drop the A collector and the `.ws` B buffers? E0590 §3.7 and §4.9 left "drops the collector vs only occupies the pipe" NOT-EVALUATED.

**Design and controls.**
- In the A tests the reuse's own descriptor points at slot 3, so a keep reads [1,1] and a drop reads [1,3].
- Controls:
  - no mid MMA at the same or a matched gap;
  - a guard-true mid MMA, which writes slot 4;
  - W2b matched-timing pairs: same path and the same scratch-target dummy rewrite, differing only in the guard-false MMA;
  - WM: back-to-back fill → reuse.
- B tests: B_KEEP fill on BUFFER0 or BUFFER1 (w1), then a mid step, then B_REUSE whose own descriptor reads w3; the fill rows are rewritten to w2 before the reuse.

| A cell (M128 SS) | gap (cy) | reuse reads |
|---|---|---|
| N256 q0, guard-false plain or `.WS` mid | 142 | own descriptor [1,3]: drop |
| N256 q0, no mid | 145 | [1,1]: keep |
| N256 q1/q2, guard-false mid | 142 (q2 d64: 206) | drop; no-mid keeps at 145/209 |
| N256 q1/q2, W2b guard-false + dummy rewrite | 239 / 307 | drop |
| N256 q1/q2, W2b dummy rewrite, no guard-false MMA | 238 / 306 | keep |
| N64/128/256 WG: fill → guard-false `.A_REUSE.A_KEEP` or `.A_KEEP` → reuse (adjacent in SASS) | 4 | drop, 18/18 |
| N64/128/256 WM: fill → reuse | 3 | keep |
| WG guard-true `.A_REUSE.A_KEEP` / guard-true `.A_KEEP` | 4 | uses slot 1 and keeps / refills from slot 4 |
| N256: fill v1 → guard-false → in-window rewrite to v2 → A_REUSE (own descriptor = fill rows) | 173 / 239 / 307 | v2 [2,1]: drop (the matched dummy path keeps at 176/238/306) |

| `.ws` B: BUFFER0/1 fill w1 → mid step → B_REUSE (own descriptor w3) | reuse reads |
|---|---|
| guard-false mid naming the same buffer, the other buffer, or non-`.ws` | w3, 12/12 |
| no mid | w1 |
| active `.ws` discard on the other buffer (d1 vs b0, d0 vs b1) | w1 |
| active `.ws` discard BUFFER1 vs b1 | w3 (new: d1 invalidates b1) |
| active non-`.ws` mid | w3 |

The guard-false MMA writes nothing: at N256, D1 stays [1,1], and at N64, D3 stays sentinel.

**Verdicts [A:E0591 sm_100a@B200].**
- A guard-false plain or `.WS` MMA evicts the A collector: CONFIRMED. 82 distinct cells; `verdicts.json` counts 104 check instances.
- The eviction also happens when the guard-false MMA carries `.A_REUSE.A_KEEP` or `.A_KEEP`: CONFIRMED, 18/18. The rival claim "a guard-false MMA with A flags keeps the collector" is REFUTED.
- `.ws` B: a mid step holding a guard-false MMA invalidates BUFFER0/1, whichever buffer it names: CONFIRMED for the step (28 distinct cells).
- A `.ws` discard on BUFFER1 invalidates b1 and spares b0: CONFIRMED (2 reps each).
- **Bearing on E0590 §3.7 (inference, not tested here).** The A-side ladder pkp in E0590's `x_misc2/res_pred2.json` (generator `x_misc2/gen_pred.py`) alternates REUSE with a guard-false plain MMA, so by this result it very likely never reused. That fits the equal plain and KEEP pair cost. The package did not test back-to-back guard-false plain MMAs, the B ladders or `.ws` M32, and it measured no guard-false timing. The agent's "eviction and occupancy are both real" is therefore UNSUPPORTED.

**Evidence.**
- `x_p11_collA/res1.json`: W2_*, B1_*.
- `x_p11_collA/res2.json`: W2b_*.
- `x_p11_collA/res3.json`: WG_*, WM_*.
- `x_p11_collA/verdicts.json`: C1-A-guardfalse-evicts, C1-A-guardfalse-with-A-flags, C1-A-spec, C1-B-guardfalse-invalidates, B-discard-rules-ext.
- WG adjacency: `x_p11_collA/dis_tc5x_p11_collA_2.json` rows 648-650 and 684-686.

**Review limits.**
- **B side confound.** Each B1 mid step is its own region ending in a UTCBAR commit + mbarrier wait. With g = 0 that commit has no executed MMA, and there is no empty-step control. So on the B side, "the guard-false MMA invalidates" is not separated from "an empty commit invalidates". The A-side WG test has no commit and is not affected.
- **Out-of-window cells.** The N64 q4 rewrite cells lie outside the window and carry no weight.

### 6.2 CORE 2 (p11): cross-warp eviction and concurrent `.ws` buffers

**Question.** Two items E0590 §3.5 and §4.9 left NOT-EVALUATED:
- Does a plain MMA from another warp evict the A collector?
- Do concurrent `.ws` issuers, each on its own BUFFER0-3, keep their buffers?

**A design (PWA block).**
- Warp 0 stamps t0, issues an `.A_KEEP` fill, then nk `.A_REUSE.A_KEEP` filler MMAs from the same slot (they keep the collector and the pipe busy).
- An smem-flag handshake places warp 1's operation before warp 0's `.A_REUSE.A_KEEP` (own descriptor at slot 3), all inside one region. Warp 1 does one of: a plain MMA (w1plain), `.A_KEEP` (w1keep), or nothing (idle).
- Controls:
  - hs_idle: the same handshake, with the reuse issued at the matched time;
  - selfplain: warp 0's own plain MMA, a positive drop control;
  - solo_nohs.

**B design.**
- Concurrent B_KEEP fills (tags 1..4), then an smem rewrite of the fill rows, then a reuse whose own descriptor reads tags 9..12.
- Controls: a solo warp on each buffer.
- The Bb_* cells each add one foreign op, with issue stamps.

| A cell | warp-0 reuse issue (cy after t0 = the fill) | warp-0 reuse |
|---|---|---|
| Pb N256 nk3/nk4 hs_idle | 406 | keep 6/6 |
| Pb N256 nk3/nk4 hs_w1plain | 406 | drop 6/6 |
| P N256 nk2 hs_idle r0 / hs_w1plain r1 | 324 / 324 | keep / drop |
| Pb N128 nk8 hs_idle / hs_w1plain | 566 / 502 | keep / drop |
| N64 handshake, nk0 and N128 nk4 cells | — | uninformative: the idle control already drops |

At N256, warp 0's D1 = [1,2]. So warp 1's MMA was the last writer of D1, and it executed after warp 0's fill and fillers.

| B cell | reuse reads |
|---|---|
| 4 warps on BUFFER0..3 (B2_conc4_own) or all on BUFFER0 (B2_conc4_buf0), 2 reps; 2 warps (Bb_d_conc2_own), 3 reps | each warp's own descriptor (9..12); the fills read 1..4 |
| one warp alone on each of BUFFER0..3 (B2_solo_buf0-3) | w1 (keep), 8/8 |
| a foreign op whose after-issue stamp is 15-39 cy after warp 0's own op in that step (Bb_a fill on BUFFER2: 39; Bb_b B_REUSE miss on BUFFER2: 37 / 15 / 15; Bb_c fill on the same BUFFER0: 21; 3 reps each) | warp 0's BUFFER0 reads its own descriptor (3). In Bb_c that is neither warp 0's refill w5 nor the foreign w6 |
| controls: own fill or own reuse on another buffer | keep (1) |
| B2_conc4_then_w0_buf0: warp 3's fill stamped 9 cy after warp 0's (76 vs 67) | keep (1) |
| Bb_f, B2_conc4_then_w0_buf1-3: reuse of a buffer that another warp filled | own descriptor (9) |

**Verdicts [A:E0591 sm_100a@B200].**
- A plain MMA from another warp evicts the A collector: CONFIRMED. 39 distinct cells; the matched-timing evidence is at N256. Among the cells whose idle control keeps, the w1plain cells drop in 13/13.
- Concurrent `.ws` issuers lose their buffers, and each reuse falls back to its own descriptor (smem): CONFIRMED. "Each keeps its own buffer" is REFUTED.
- The three tested foreign ops, issued 15-39 cy after warp 0's own op, invalidate warp 0's buffer: CONFIRMED. (The review's "at least about 21 cy" does not reproduce: Bb_b r1/r2 invalidate at a 15-cy offset.)
- "Any foreign MMA invalidates a warp's B buffers" as a general rule: UNSUPPORTED. B2_conc4_then_w0_buf0 kept its buffer at a 9-cy offset. `verdicts.py` had set that cell's expected tag to the observed keep, so its gate could not fail. Pipe order of MMAs issued less than about 15 cy apart from different SMSPs is NOT-EVALUATED.
- "A buffer filled by another warp is never consumed": UNSUPPORTED. In every such cell warp 0's own fill was issued later (stamp 67 vs 13-52), so invalidation alone already predicts the result.
- "First value-level evidence that BUFFER2/3 hold B": WRONG, because E0590 §4.9 had already shown b1/b2 and b0/b3 to be distinct storage. The solo keeps on BUFFER0-3 are CONFIRMED.

**Evidence.**
- `x_p11_collA/res1.json`: P_*, B2_*.
- `x_p11_collA/res2.json`: Pb_*, Bb_* (step-1 per-warp `tim` stamps).
- `x_p11_collA/verdicts.json`: C2.1-crosswarp-plain-evicts, C2.2-concurrent-buffers, B-foreign-mma-invalidates.

**Review limits.**
- Every launch is 1 CTA, so eviction by another CTA was not tested by value.
- Foreign `.ws` and TS MMAs against the A collector were not tested.
- The cross-warp B tests did not cover M32/M64.

### 6.3 CORE 3 (p11): A collector: smem skip, ownership, reuse window vs queued work

**(1) Does A_REUSE skip the smem read?**

Design and controls:
- The test rewrites the fill rows from v1 to v2 in-window. The A_REUSE that follows has its own descriptor either at the rewritten rows ("same") or at slot 3 ("other").
- Controls:
  - a plain MMA2 at the comparable point;
  - MMA1's own D;
  - a scratch-target dummy rewrite: the same path with no data change, as a timing control;
  - the same test outside the window, as a negative control.

| M128 N256 | gap (cy) | A_REUSE, descriptor at the rewritten rows | A_REUSE, descriptor at slot 3 | plain MMA2 | timing control |
|---|---|---|---|---|---|
| W block, q0 / q1 / q2 | 176 / 238 / 306 | v1 | slot 1, v1 | v2 (gap 167 / 229 / 297) | keep |
| WM minimal path | 157 | v1 | slot 1, v1 | v2 | keep |
| outside the window (W block q0, delay 32/64/96) | 208 / 240 / 272 | v2 | own descriptor [1,3] | v2 | drop |

**Verdict [A:E0591 sm_100a@B200].** Inside the window at N256, A_REUSE ignores the smem content: CONFIRMED (56 distinct cells; `verdicts.json` counts 67).
- The decisive test is the slot-3 descriptor returning slot 1. It does not depend on when the rewrite lands.
- Outside the window, A_REUSE reads the rewritten rows: CONFIRMED.
- At N64/N128 the question is NOT-EVALUATED. The shortest rewrite paths take 109 and 125 cy, and the timing controls drop.

**Review limits.**
- "Skips" here means that A_REUSE does not use the smem content. A read whose data is discarded cannot be excluded by value.
- The plain-MMA2 and A_REUSE controls are only roughly time-matched. In the W block a taken BRA sits before the plain MMA2 but after the A_REUSE, so the 167 vs 176 cy difference is code layout.

**(2) Ownership.**

| cells | reads |
|---|---|
| Pb N256 nk2/3/4 hs_w1keep, P N256 nk2 hs_w1keep, Pb N128 nk8 hs_w1keep(_reuse) (all with a keeping idle control) | warp-0 reuse: own descriptor [1,3], 15/15 |
| hs_w1keep_reuse cells (P N64 nk0/4/8, Pb N128 nk4/8) | warp 1's back-to-back reuse: slot 2 (its own fill), 10/10 |

Each w1keep cell separates three models:
- per-warp collectors predict slot 1 (warp 0's own fill);
- an untagged shared collector predicts slot 2 (warp 1's A);
- an owner-tagged collector predicts slot 3 (warp 0's own descriptor).

All 15 cells read slot 3.

**Verdicts [A:E0591 sm_100a@B200].**
- Per-warp collectors that survive foreign MMAs: REFUTED (§6.2 matched timing).
- Untagged shared collector: REFUTED. This assumes warp 1's fill is still live at warp 0's reuse: its after-issue stamp precedes warp 0's reuse by 119 cy at N256 nk3/4 (tx 287 vs 406), 153 cy at nk2 and 47 cy at N128 nk8, with the pipe busy, inside the ≥184-cy single-warp N256 window.
- Consistent model, with untested scope: one A collector owned by its last filler. Foreign plain, `.A_KEEP` and `.A_KEEP` + reuse MMAs evict it.
  - Per SM vs per CTA cannot be told apart, because every launch is 1 CTA.
  - Foreign `.ws` and TS MMAs were not tested.
  - So the agent's "one A collector per SM" and "any MMA from another warp" are UNSUPPORTED as stated.
- Fill and reuse need not be back-to-back. The collector kept at 406 cy (N256 nk3/4) and 566 cy (N128 nk8) after the fill, across about 220-270 cy of idle handshake while filler MMAs kept the pipe busy.
  - The idle time is the fill-to-reuse distance minus the solo_nohs reuse-issue times (158/186/298 cy).
  - The agent's "idle handshake ≥ 400 cy" is WRONG: 406 and 566 are fill-to-reuse distances, not idle time.

**(3) Reuse window vs queued work.**

Design:
- **W block.** There is no rewrite. The delay sweep gives gaps of 145 + 32k cy.
- **Queued work.** q = 0/1/2/4 plain MMAs are queued before the fill; the qissue stamps are 25/43/71/127 cy.
- **WF block.** A counted loop plus NOP pads.

| shape | q | W block: last keep / first drop (cy) | WF: (last keep, first drop] (cy) |
|---|---|---|---|
| N256 | 0 | 177 / 209 | (184, 186] |
| N256 | 1 | 273 / 305 | (269, 288] |
| N256 | 2 | 369 / 401 | — |
| N256 | 4 | 593 / 625 | — |
| N64 | 0-2 | — / 145 (the block minimum) | q0 only: drops at every gap ≥ 126 |
| N64 | 4 | 177 / 209 | — |

- Every bracket is monotone. There are 0 'other' tags, and D1 = [1,1] in every cell (W3 50-67 cells per row, WF 90 per row).
- The slot-1 vs slot-3 tag separates "reused" from "dropped" in every cell, so E0590's N256 caveat ("reused" vs "MMA2 not written") does not apply here.
- E0590's own brackets are consistent with these: N256 kept at 160 and dropped at ≥ 192; N64 kept at 64 and dropped at ≥ 96. N64 was not re-measured below 126 cy.
- **Window extension per queued N256 MMA.** The average over 4 queued MMAs is 96-112 cy (W block: ((593−209), (625−177)] / 4). The first queued MMA adds (83, 104) cy (WF: (269−186, 288−184)).

**Law scoring (pipe-drain arithmetic).** Rule 4d asks which cells discriminate:
- Against the fixed-window rival, all 4 cells discriminate.
- Between the two arithmetic variants, only WF q1 discriminates: the 64-cy W brackets contain both 110 and 105. The agent's 3 hits are therefore non-discriminating against the reviewer's variant.

| model | predicted extension q1 / q2 / q4 (cy) | W brackets (64,128] / (160,224] / (384,448] | WF q1 shift (83, 104) | hits / misses |
|---|---|---|---|---|
| agent, a priori: 128·q − q-path length (18/46/102) | 110 / 210 / 410 | 3 hits | miss | 3 / 1; miss = WF N256 q1 |
| rival: fixed window | 0 / 0 / 0 | 3 misses | miss | 0 / 4 |
| reviewer, post hoc: 128·q − age of the first queued MMA at MMA1 issue (about 23/51/107 cy in W, about 25 in WF) | 105 / 205 / 405 (WF q1 about 103) | 3 hits | hit | 4 / 0 (retrodiction, not a priori) |

**Verdict [A:E0591 sm_100a@B200].** The window grows with queued work: CONFIRMED. That the cause is pipe drain remains an inference.

**Review limits.**
- **Gaps depend on the code path.** In the W block the A_REUSE path has a taken BRA between MMA2 and the t1 stamp (dis_1 rows 277-281); WF and WM do not. Gaps are therefore comparable only within one block and path. The agent's combined q1 bracket (273, 288] is UNSUPPORTED.
- **The WF sweep has holes.** Its steps are 1-2 cy within one loop count, but there are nine 19-cy holes between loop counts, and the q1 threshold falls in one of them. The NOP pads move the gap non-monotonically (f = 0 gives 188 cy, f = 7 gives 180). The agent's "1-3 cy steps" is therefore WRONG.
- **Spin cost.** The W-block spin loop iterates in exactly 32 cy. The no-rewrite gaps are 145 + 32k, the rewrite-path gaps 176 + 32k, and the guard-false path gaps 142/173/206.

**Evidence.**
- `x_p11_collA/result_p11_collA.json`: W3_window_thresholds, W3_sweep, WF_fine_thresholds, WF_fine_sweep.
- `x_p11_collA/res1.json`, `x_p11_collA/res2.json`, `x_p11_collA/res3.json`.
- `x_p11_collA/verdicts.json`: C3.1-skip, C3.1-drop-reads-rewritten, C3.2-ownership, C3.2-per-warp-collectors, C3.2-untagged-shared, C3.3-window-vs-queue, C3.3-finer-than-32, open-N64-skip.

### 6.4 CORE 4 (p12): B buffers: four at once, all pairs, invalidation, non-.ws 715, second rewrite slot, cross-launch state

**Design.** The msk kernel runs value tests in cfg chains within one launch. Between steps it reloads the smem image, restores and dumps TMEM, and does a commit + wait.

**(1) Four buffers hold different data at once.**

Main chain (fills c0-c1 on img0, then the image is swapped to img1 before c2):

| cfg | operations | reads |
|---|---|---|
| c0 | fill b0, b1, b2 | w1, w2, w3 |
| c1 | fill b3 | w4 |
| c2 | use b0, b1, b2 | w1, w2, w3 |
| c3 | use b3; lastuse b0, b1 | w4, w1, w2 |
| c4 | lastuse b2, b3; r0 again | w3, w4, w5 (smem: negative control) |

3-buffer chain:

| cfg | operations | reads |
|---|---|---|
| c0 | fill b1, b2, b3 | w2, w3, w4 |
| c1 | use b1, b2, b3 | w2, w3, w4 |
| c2 | plain `.ws` read of the B2 address; lastuse b1, b2 | w6, w2, w3 |
| c3 | lastuse b3; b1 again; b0 never filled in this chain | w4, w6, w5 |

All 128×64 entries are exact. The two replicates (A_, B_) are identical.

**(2) Pairs.**
- pairA: fill k_a with B1, fill k_b with B2, rewrite B1 to B5, read r_a.
- pairB: as pairA, then rewrite B2 to B6 and read r_b.

| pair | pairA r_a | pairB r_b |
|---|---|---|
| b0/b2, b2/b0, b1/b3, b3/b1, b2/b3, b3/b2 | w1 (both replicates) | w2 |
| positive control b1/b2 | w1 | — |
| negative control k0/k0 (same buffer) | w2 (overwritten) | — |

**(3) Invalidation**, read by a lastuse after rewrite B←w5:

| op between fill and lastuse | b1 | b2 | b3 |
|---|---|---|---|
| none (eff_base) | — | w1 | w1 |
| non-`.ws` plain UTCHMMA | w5 (control) | w5 | w5 |
| non-`.ws` `.A_KEEP` | — | w5 | w5 |
| TS `.ws` discard BUFFER0 | — | w1 | w1 |
| SS `.ws` discard BUFFER0 | — | w1 | w1 |
| SS `.ws` discard on its own index | w5 | w5 | — |
| TS `.WS .BUFFERn` with no collector bits (new binary edit), own n | w5 (d1) | w5 (d2) | w5 (d3) |
| TS `.WS .BUFFERn`, another n | — | w1 (after d1, after d3) | w1 (after d2); b0 after d2: w1 |

The TS MMA's own D reads v3 w3, from smem rather than from the kept w1. Each R_tws item ran a known-legal TS-discard control cfg first, which read w1.

**(4) Non-`.ws` 715 isolation.**
- Items R_nonws_bk, R_nonws_br and R_nonws_brk each have a plain h_ss control in cfg 0, which ran and read v1 w1.
- Cfg 1 is a single non-`.ws` UTCHMMA (kind::f16 SS M128 N64, BUFFER0, the first MMA of its cfg, nothing kept before it) carrying `.B_KEEP`, `.B_REUSE` or `.B_REUSE.B_KEEP` alone.
- Each traps 715. Cfg 1 left no D (all zero) and no timing record.

**(5) Second rewrite slot.** In the D3 column ranges below, columns 56-63 come from B rows 64-71 (decoded row offset +8).

| cell | D2 (use) | D3 (shift-8 lastuse) |
|---|---|---|
| rw2_pos: plain read after rewrite 2 | — | w4, all 64 columns |
| rw2_neg: unshifted fill, unshifted use, shift-8 lastuse | w1, all columns | columns 0-55 w1, 56-63 w4 |
| rw2_orig: shift-8 use, shift-8 lastuse | columns 0-55 w1, 56-63 w2 | columns 0-55 w1, 56-63 w2 |

**(6) Cross-launch and cross-session state.**

| test | fill | then, without a fill | a stale buffer would read | measured |
|---|---|---|---|---|
| 1-CTA msk, launch 1 → launch 2 | b0..b3 = w1..w4 | lastuse b0..b3 on img1 | w1..w4 | w5..w8; plain `.ws` control w5 |
| 148-CTA ladder, 148 distinct smid in every launch | b0..b3 with B = 1: D = 272 (clear + 16-MMA body = 17 MMAs × 16) on every CTA | lastuse b0 / b1 / b2 / b3 in later launches (smem B = 2) | 16 | 32 on 148/148 CTAs, each buffer |
| cross-session: XS_fillB → XS_readB_fillA, separate worker processes, same uuid | same | same | 16 | 32 on 148/148 |
| A collector: A_KEEP launch → A_REUSE launch (msk; ladder; XS) | v1 / 16 | A_REUSE | v1 / 16 | v3 (img1) / 32 |

**Verdicts [A:E0591 sm_100a@B200].**
- (1) Four simultaneously valid buffers: CONFIRMED. The buffers also survive cfg boundaries within one launch: CONFIRMED.
- (2) The three untested pairs b0/b2, b1/b3 and b2/b3, each filled in both orders (6 cells, 2 replicates), are distinct storage: CONFIRMED. With E0590's b1/b2, b0/b3 and b0/b1, all six pairs are now covered. On its own, pairB's w2 would also fit a shared buffer overwritten by the second fill. The pairA reads in both orders, together with the k0/k0 control, are what discriminate.
- (3) Non-`.ws` plain and `.A_KEEP` MMAs invalidate b2 and b3: CONFIRMED. `.ws` d0 (TS and SS) spares b2 and b3: CONFIRMED. Own-index SS discard invalidates b1 and b2: CONFIRMED; with E0590's n = 0, 3 this now covers all four buffers.
- (3) TS `.WS .BUFFER1/2/3` with no collector bits is legal, discards its own buffer and spares the others: CONFIRMED, kind::f16 M128 N64 only.
- (4) `.B_KEEP` alone, `.B_REUSE` alone and `.B_REUSE.B_KEEP` alone each trap 715 on non-`.ws` UTCHMMA: CONFIRMED for one cell each. "The B collector works only on `.ws`" is UNSUPPORTED as a general rule. The supported wording: every non-`.ws` B-collector encoding tried traps, which adds E0590's `.BUFFER1` alone to the three here.
- (5) A shifted use extends the buffer, and an unshifted use does not: CONFIRMED. This replicates E0590's `x_masks/exp6c.log`, now with a working positive control. No descriptor points at B2, and rw2_neg shows that a re-read at the fill address would have returned w4.
- (6) No B-buffer state crosses a kernel launch: CONFIRMED, both in 1-CTA msk and on all 148 SMs. The cross-session XS cells add no independent evidence. Item order is not recorded, and a read that ran first would also give 32; the conclusion follows from the cross-launch result. The agent's timing support was WRONG: Σ container_total_s is 14.30 s over 13 items, not about 17.7 s.
- (6) No stale A state across a launch: UNSUPPORTED as isolation evidence. The test cannot fail, because by E0590 §3.6 A_REUSE re-reads smem after any commit + wait, and every fill launch ends with one.

**Evidence.**
- `x_p12_collB/result2.json`: items S_value, R_tws_d1/d2/d3, R_nonws_bk/br/brk, X_crosslaunch, XS_*.
- `x_p12_collB/raw/batch2.json`: the R_nonws after_error salvage snapshots.
- `x_p12_collB/verdicts.json`: CORE4(1)-(6).
- `x_p12_collB/edit_report_cB_msk.json`, `x_p12_collB/edit_report_cB_mtC.json`.

**Review limits.**
- **Sentinel collision.** The analysis decode lets the sentinel 2^23 decode as w8. A strict re-decode (m and n exact, no sentinel) finds every claimed region fully written, so no result changes.
- **What clears the buffers is not identified.** Each launch deallocs and re-allocs TMEM, milliseconds apart. A launch-boundary reset, the dealloc and idle decay are not separated.
- **No in-kernel positive control in the ladder test.** The mt kernel never changes smem between a fill and a lastuse. The ladder cross-launch result therefore rests on the msk semantics and on the disassembly of the edited L:n clear words. b1..b3 are read 2-4 launches after the fill.
- **No SM identity in msk.** The 1-CTA msk test does not record smid, so it does not show that both launches ran on the same SM.
- **Narrow scope.** The 715 isolation and the TS BUFFERn legality are one shape each.

### 6.5 CORE 5 (p12): cost of `.ws` fill/reuse patterns

**Question.** E0590 §3.6 left two costs NOT-EVALUATED: alternating B_KEEP fill and B_REUSE.B_KEEP reuse, and the first shifted reuse after an unshifted fill.

**Design.**
- `.ws` SS, one issuer, 148 CTAs, 9 shapes (M32/64/128 × N64/128/256).
- 16-MMA loop bodies. F = B_KEEP fill, R = B_REUSE.B_KEEP, L = lastuse (B_REUSE without KEEP).
- The shifted variants use a zero-column descriptor that shifts by 8.
- Each rate is a per-CTA LSQ over rungs of 32/64/128/256 MMAs (rep-median done time), then the median over CTAs. All 148 CTAs give identical slopes with zero residual.
- The value gate is bad 0 in 126/126 cells, but with uniform fills it checks only the MMA count.

| body (fills per 16) | M128 N64 / 128 / 256 | M64 N64 / 128 / 256 | M32 N64 / 128 / 256 |
|---|---|---|---|
| allF = plain (16) | 48 / 74 / 138 | 32 / 48 / 80 | 28 / 44 / 76 |
| r1 = (F R)×8 (8) | 45 / 69 / 133 | 29 / 45 / 77 | 21 / 33 / 57 |
| r2 = (F R R)×5 + R (5) | 43 / 67.125 / 131.125 | 27 / 40.125 / 72.125 | 19 / 26.875 / 47.625 |
| r3 = (F R R R)×4 (4) | 42 / 66.5 / 130.5 | 26 / 38.5 / 70.5 | 18 / 25.5 / 44.5 |
| r4 = (F R R R R)×3 + R (3) | 41.375 / 65.875 / 129.875 | 25.375 / 36.875 / 68.875 | 17.375 / 23.375 / 41.375 |
| allR (0) | 39 / 64 / 128 | 23 / 32 / 64 | 15 / 18 / 32 |
| r1 − mean(allF, allR) | +1.5 / 0 / 0 | +1.5 / +5 / +5 | −0.5 / +2 / +3 |

| comparison (9 shapes each) | result |
|---|---|
| r1L = (F L)×8 vs r1; r3L = (F R R L)×4 vs r3 | equal in 9/9 for both |
| sh_r1 = (F2 Rs)×8, u_r1 = (F2 R2)×8, r1 | equal in 9/9 |
| sh_r3 = (F2 Rs Rs Rs)×4 vs u_r3 (= r3) | equal in 7/9; +0.5 at M128 N64 and M64 N64 |
| sh_allR vs allR | equal in 9/9 |
| single completion: sh_*/u_* vs r* (operand UR carried) | +1 in 9/9: 137/169/233, 105/121/153, 89/97/113 vs 136/168/232, 104/120/152, 88/96/112 |

**Verdicts [A:E0591 sm_100a@B200].**
- The table is CONFIRMED. The review re-derived every number per CTA, and so did this section.
- The agent labeled r2 and r4 as period-3 and period-5 patterns: WRONG. A 16-MMA body cannot hold those periods; the true bodies (`x_p12_collB/edit_report_cB_mtA.json`) are given in the table.
- The steady fall from allF to allR in 9/9 shapes is CONFIRMED, but it is mostly built in by the fill fraction.
- Lastuse costs the same as reuse-keep: CONFIRMED.
- The first shifted reuse costs the same as an unshifted reuse: CONFIRMED by timing.
- **Replication.** allF reproduces E0590's `.ws` SS law in 9/9 cells (M32 12 + N/4, M64 16 + N/4, M128 max(48, 10 + N/2)). allR reproduces E0590's B_KEEP table in 9/9 cells, including the M32 N128 miss (18 vs 16) of max(7 + M/4, M·N/256).

**Law scoring (rule 4d).** No law was stated a priori.
- **Linear-fill-fraction model.** The natural parameter-free rival is cost = f·allF + (1−f)·allR, computed here from the table.
  - It is exact in 8 of the 36 r1-r4 cells, all at M128 N128/N256.
  - It misses the other 28 by −0.5 to +5 cy/MMA.
- **Reviewer's pair model (post hoc, uses r1 as an input; not a law).** An adjacent F→R pair costs 2·r1, and each R→R costs allR.
  - It gives r3 = (r1 + allR)/2 exactly in 9/9 shapes.
  - With the true bodies, r2 = (10·r1 + 6·allR)/16 and r4 = (6·r1 + 10·allR)/16 are exact in 5/9 shapes (M128 N128/N256, M64 N128/N256, M32 N256). At M128 N64, M64 N64, M32 N64 and M32 N128 they are off by +0.25/+0.25/+0.25/−0.5 (r2) and +0.125/+0.125/+0.125/−0.25 (r4). The review's "6/9" does not reproduce.
  - Between it and the linear model, 21 of the 27 r2-r4 cells discriminate (7 per row; the two models coincide where r1 = mean(allF, allR), i.e. M128 N128/N256).

**Evidence.** `x_p12_collB/result2.json`, item T_patterns, steps 0-13, with per-rung `rung_done_med` and `cta0_points`. Also `x_p12_collB/verdicts.json` CORE5 and `x_p12_collB/edit_report_cB_mtA.json` / `x_p12_collB/edit_report_cB_mtB.json` for the loop bodies.

**Review limits.**
- With uniform fills, the value gate cannot tell a collector read from an smem read, and it cannot show that the shift took effect in the mt kernel (only columns 0 and N−1 are checked). The only sign of the shift is the +0.5 cy at two shapes. The shift encoding is the operand UR pair (0, 8<<24), the same one that gave a decoded +8 row offset in msk.
- Why 2·r1 differs from allF + allR (+3 at M128 N64 and M64 N64, +10 at M64 N128/256, −1/+4/+6 at M32 N64/128/256, 0 at M128 N128/256) is not modeled.

### 6.6 CORE 6 (p12): block-scaled A_KEEP

**Question.** E0590 §4.9 left block-scaled collectors NOT-EVALUATED, and the assembler schema lacks `.A_KEEP` on UTCQMMA.

**Design.**
- The kernels are binary edits: `.A_KEEP` (bit 84) on the first MMA and `.A_REUSE.A_KEEP` (bits 84 + 86) on all the others. They cover SS UTCQMMA mxf8, UTCOMMA mxf4 and UTCOMMA.4X nvf4.
- Shape: M128, one issuer, 148 CTAs, N8..256, 1445 MMAs.
- Controls in the same run:
  - plain block-scaled SS and TS;
  - dense bf16 A_KEEP SS;
  - bf16 plain SS and TS.
- Value gate: D = nmma × expect, which is 46240 for mxf8 and 92480 for mxf4/nvf4, with bad 0.

| cy/MMA, M128 | N8 | N16 | N32 | N64 | N128 | N256 |
|---|---|---|---|---|---|---|
| A_KEEP SS, mxf8 = mxf4 = nvf4 | 8.07 | 9 | 16 | 32 | 64 | 128 |
| plain block-scaled SS | 39 | 39 | 40 | 48 | 64 | 128 |
| block-scaled TS | — (E0590 law: 12) | 12 | 16 | 32 | 64 | 128 |
| bf16 A_KEEP SS | 8 | 9 | 16 | 32 | 64 | — |
| bf16 plain SS / TS | 39 / — | 39 / 9 | 40 / 16 | 48 / 32 | 64 / 64 | — |

N8 rungs (A_KEEP mxf8/mxf4/nvf4) are 354 / 610 / 1122 / 2162 cy at 32 / 64 / 128 / 256 MMAs. The increments are 8, 8 and 8.125 cy/MMA, and 8.07 is their LSQ slope.

**Law scoring.** The test applies E0590's law "A_KEEP: SS costs exactly TS" to new cells, so it is a priori. The law has two readings.
- The kind's own TS law, max(12, N/2), scores 12/18. It misses all 6 discriminating cells: N8 and N16 for each of the 3 kinds (8.07 vs 12 and 9 vs 12).
- The dense TS law (8 / 9 / N/2) scores 18/18. N8 counts as a hit at 8.07 vs 8.
- The 12 cells at N32-N256 do not discriminate between the readings.

**Verdicts [A:E0591 sm_100a@B200].**
- The edit is legal on all three kinds (no trap), and the value gate passes: CONFIRMED.
- A_KEEP SS runs at the dense TS law, and beats block-scaled TS at N16 (9 vs 12): CONFIRMED. It equals block-scaled TS from N32 up.
- The bf16 controls match E0590 §3.6.
- Single completion with A_KEEP equals plain SS (106 / 110 / 118 / 134 / 166 / 230 cy). This is identical by construction, because a commit + wait precedes each single MMA and drops the collector, so it says nothing about A_KEEP latency.
- A value check with non-uniform A and SFA: NOT-EVALUATED.

**Evidence.** `x_p12_collB/result2.json`, items C_akeep_mxf8, C_akeep_mxf4, C_akeep_nvf4 and C_controls (per-rung `rung_done_med`). Also `x_p12_collB/verdicts.json` CORE6, `x_p12_collB/edit_report_cB_mma.json` and `x_p12_collB/edit_mma.log`.

**Review limits.**
- "Legal" means only that nothing trapped. The uniform-fill gate cannot check the kept A or SFA.
- Coverage is M128 with one issuer. TS N8 was not run in this batch.

### 6.7 Side findings (p11): fence lowering, rewrite-path cost, per-warp builds

**Rewrite-path cost [A:E0591 sm_100a@B200].** The in-window path is 4× `STS.U16` + `FENCE.VIEW.ASYNC.S`.

| configuration | path cost added (cy) |
|---|---|
| N256 q0 | +31 (176 − 145) |
| N256 q1 | +93 (238 − 145) |
| N256 q2 | +161 (306 − 145) |
| N64 q4 | +57 (202 − 145) |

- A scratch target, which changes no data, costs the same.
- At N256 q2 with delay setting d64, the rewrite path still ends at 306 cy, +97 over the no-rewrite gap of 209 at that setting. So the path waits until a fixed completion time.
- Whether the STS or the fence does the waiting is untested: there is no STS-only or fence-only variant. The agent's heading "the fence waits on queued MMAs" is UNSUPPORTED.
- Evidence: `x_p11_collA/res1.json`, `x_p11_collA/res2.json`, `x_p11_collA/verdicts.json` side-fence-cost.

**PTX lowering [A:E0591 sm_100a@B200].** ptxas lowers `fence.proxy.async.shared::cta` to `MEMBAR.ALL.CTA` + `FENCE.VIEW.ASYNC.S`.
- The sites are `x_p11_collA/dis_tc5x_p11_collA_1.json` rows 152-153 and 563-564, and `x_p11_collA/dis_tc5x_p11_collA_2.json` rows 152-153 and 821-822.
- BAR.SYNC sites without the proxy fence (dis_1 rows 529/635/641) have no MEMBAR.
- `FENCE.VIEW.ASYNC.S` also follows the mbarrier init without a MEMBAR (dis_1 row 57), so it has more than one PTX source.
- The hand-written in-region fence omitted the MEMBAR and still sufficed in every positive control.
- The agent's "lowers to `FENCE.VIEW.ASYNC.S`" was incomplete, and it answers E0590 §1.12's open item only in part.

**Per-warp regions [A:E0591 sm_100a@B200].** inline_sass refused three forms:
- a dense `if (var == k)` chain, which compiles to a BRX jump table into the region (`multi_entry_region`);
- a pad + `__syncwarp()` per branch, after which ptxas branches into the marker loop (`multi_entry_region`);
- an out binder not written on every path (`missing_out_write`).

The fixes are bit-test dispatch (`if (var & bit)`) and writing the binder unconditionally first (`MOV $tx, RZ`). With them, the per-warp-role kernels that E0590 could not build ran. Evidence: `x_p11_collA/build_1_try1_switch_refused.log`, `x_p11_collA/build_1_try2_pad_refused.log`, `x_p11_collA/build_1_try3_outbinder_refused.log`, `x_p11_collA/gen_cw.py`. The try1/try2 source forms were not saved, so they are NOT-CHECKABLE.

### 6.8 Still open

**A collector**
1. A_REUSE skip at N64/N128. It needs an in-window rewrite shorter than 109/125 cy, for example fewer STS rows or a pre-armed fence.
2. Per SM vs per CTA collector scope. This needs eviction by another CTA, tested by value.
3. Foreign `.ws` and TS MMAs against the A collector; the TS-form A collector under in-window rewrite and cross-warp eviction.
4. The N64 reuse window below 126 cy in the p11 instrument (E0590's (64, 96] stands), and calibration of the W/WF gap offset.
5. The pipe-drain cause of the window, which is still an inference (the age-corrected arithmetic is post hoc).
6. A-collector cross-launch isolation with a design that can fail, that is, with no commit + wait ending the fill launch.

**B buffers**

7. Pipe order of foreign MMAs issued less than about 15 cy apart from different SMSPs (B2_conc4_then_w0_buf0 kept at a 9-cy offset; the smallest invalidating offset measured is 15 cy, Bb_b r1/r2).
8. B-buffer ownership isolated from invalidation: another warp's fill as the last MMA before warp 0's reuse.
9. On the B side, a guard-false MMA without its own commit, plus an empty-step control. Also guard-false vs BUFFER2/3, and cross-warp B at M32/M64.
10. What clears B buffers across launches: a launch-boundary reset, TMEM dealloc or idle decay. This needs a fill → delayed lastuse within one launch, a fill → dealloc → alloc within one launch, and a kernel that exits without dealloc.
11. Cross-session item order, which needs per-item timestamps.
12. Non-`.ws` B-collector traps beyond UTCHMMA kind::f16 SS M128 N64 BUFFER0 (TS, I/Q/O kinds, other shapes, BUFFER2/3), and TS `.ws` BUFFERn beyond kind::f16 M128 N64.

**Costs**

13. The split of the E0590 §3.7 guard-false pair cost (43 + N/2) into eviction and pipe occupancy. This needs back-to-back guard-false plain MMAs, the B ladders and `.ws` M32 with guard-false timing.
14. Why 2·r1 differs from allF + allR (+3 at M128/M64 N64, +10 at M64 N128/256, −1/+4/+6 at M32 N64/128/256). Also exact period-3/5 patterns (a 15- or 30-MMA body), and value evidence that the shift operand acts in the mt kernel.
15. STS-only vs fence-only cost of the in-window rewrite, and why it waits on queued MMAs.

**Block-scaled and other**

16. Block-scaled A_KEEP by value, with non-uniform A/SFA: an A_KEEP edit of the x_blockscale semantic kernels. Also block-scaled TS N8 in the same run, M64, and 2+ issuers.
17. `FENCE.VIEW.ASYNC.S`: the remaining PTX sources, whether the `MEMBAR.ALL.CTA` that ptxas emits is ever needed, and FENCE b72 = 1 / b73 = 0.
18. B300 (sm_103a): nothing in this section ran there, so every fact here is tier D on sm_103a.

## 7. TMEM ordering, UR lifetime, UTCCP alongside MMA, LDTM/STTM value maps

Packages `x_p13_order_war/` (CORE 1a, 1b, 2) and `x_p14_cp_mma_maps/` (CORE 3, 4, 5). All silicon is B200 sm_100a; no cell ran on B300. Each package's independent review is applied below: where a package's findings or `verdicts.json` disagree with this section, this section wins.

| package | billed GPU-s (Σ `gpu_s`, `gpu_ledger.jsonl`) | batches | items | traps / failures | artifacts |
|---|---|---|---|---|---|
| p13_order_war | 42.96 (23.20 + 19.76) | 2 | 8 (5 + 3) | no GPU trap or hang. Batch-1 item 5 (w_cp_d, w_cp_desc, w_ldtm, w_sttm, w_sttm_data, lawm, lawm_e) failed before launch (22 buffers > the KernelBox cap of 16) and was re-run in batch 2 | tc5x_p13_order_war_1 (patch 1, sha 76b46fba…), _2 (patch 2, 748610d2…), _3 (patch 2, 901766f2…). CPU-edited `w_edit.cubin` (563342d0…) and `lawm_edit.cubin` (4fadb10b…): a byte diff against `lawm_base.cubin` (748610d2…) shows only control bits (≥ 105) changed, only in `.text` of w_mma_d/idesc/adesc/bdesc, w_bar, w_cp_d, w_cp_desc, w_sttm_data (15 bytes each), w_ldtm (1) and lawm (2) |
| p14_cp_mma_maps | 40.83 (19.49 + 21.34) | 2 | 18 (12 + 6) | 14 deliberate 716 probes (8 in batch 1, 6 in batch 2), none unexpected | tc5x_p14_cp_mma_maps_1 (patch 1, sha 9e6986f8…, 5,306,712 B). It ran from a staged ref and no local copy exists, so its sha and size are NOT-CHECKABLE. CORE 5 disassembles E0590's tc5_tm3 patch 1 (`x_p14_cp_mma_maps/dis/tc5_tm3_patched.cubin`, sha 6f91c95a…, re-hashed) |

**Verdict files.**
- `x_p13_order_war/verdicts.json` has 96 rows: 71 CONFIRMED, 20 REFUTED, 5 NOT-EVALUATED. The 5 NOT-EVALUATED rows are stale "cell ran" rows for the batch-1 w_* kernels lost to the buffer cap: `verdicts_p13.py` renames w_ to w1_ before its error filter. All five series re-ran in batch 2 (§7.3).
- `x_p14_cp_mma_maps/verdicts.json` has 26 rows (22 CONFIRMED, 2 REFUTED, 2 NOT-EVALUATED), plus `verdicts_core5.json` (4 CONFIRMED). About 10 of the 26 are hard-coded in `verdicts.py` with no gate, and §7.5–§7.6 correct several of them.

### 7.1 CORE 1a: STTM → MMA ordering, same warp [A:E0591 sm_100a@B200]

**Tested.** Does a TS UTCHMMA read TMEM that STTM wrote just before it, with no fence?

**Design** (`x_p13_order_war/gen_p13.py`):
- A binary tree of `__sass__` leaves, selected by cfg word 13. Mbarriers are re-initialised for every cell, leaf-ID asm sits before and after each block, and every cell dumps 128 × 512 TMEM.
- Warp 0 issues STTM.x8 32x32b into lanes 0–31. Lanes 32–127 are the in-cell stale reference and held their expected value in every cell (no ctrl_bad).
- The MMA is UTCHMMA M128 bf16 K16 with B = 1.0.
- d is the STTM stall 1 plus pinned NOPs. It is checked by t1 − t0 = 9 + d: 10/11/13/17/25/41/73 for d = 1…64 (one d = 8 cell: 20).
- Control words (`dis_ctl_item1.json`): with no fence the MMA carries no wait. With a fence the MMA waits the fence's barrier (SB1, or SB0 in q4fv).
- N8 and N256, 2 reps per cell.

**(i) STTM-staged TS-A** (old A 2.0 gives D 32, new A 1.0 gives D 16). Evidence: `x_p13_order_war/res_p13_batch1.json` (raw `raw_p13.json`) and `res_p13b.json` (raw `raw_p13b.json`; sAq = tc5x_p13_order_war_3).

| cell | ordered cells |
|---|---|
| one STTM.x8, no fence, d = 1/2/4/8/16/32/64 | 4/4 at each d (28/28) |
| one STTM.x8 + FENCE.VIEW.ASYNC.T; + fence + dependent LDTM.x1 (read-back 0x3f803f80 in 32/32 lanes); + commit + mbarrier wait | 4/4 each |
| 0 / 1 / 2 STTM.x8 to other columns queued ahead of the target STTM, no fence | 4/4 each |
| 3 queued | **0/4**. All 32 lanes read the old A (256/256 cells at N8, 8192/8192 at N256) |
| 4 queued | **1/4**. The one ordered cell issued 7 cy later (t1 − t0 21 vs 14). Batch-1 q4: 0/4 |
| 8 queued | **0/4** |
| 4 queued, then: target STTM issued first (t1q); FENCE.VIEW.ASYNC.T that the MMA waits (q4fv); fence + LDTM + consume; commit + wait; an 8/16/32/64-cy NOP gap | 4/4 each |

- After every run the target data and every queued column hold their values in TMEM. The stale cells are a late landing, not a lost write.
- At 4 queued STTMs, the race-free gap lies in (1, 8] cy.
- "A fence the MMA waits on is sufficient" was shown at 4 queued STTMs only.

**A-priori score of E0549's "fence not needed for STTM-staged A"** (E0590 §7.11), on the 56 no-fence cells:
- 28/28 single-STTM cells and 12/12 cells with 0–2 queued STTMs hit.
- 1/16 hit with ≥ 3 queued. The 15 misses: q3 4, q4 3, batch-1 q4 4, q8 4.
- Total 41/56. All 56 discriminate: the rival "STTM → MMA needs a fence" allows a stale A in each, and the scaffold detects one when it happens (the 15 misses read D = 32). The 40 hits are cells where the law predicts no race, so they score it only for ≤ 2 queued STTMs.
- **Verdict:** CONFIRMED only for one STTM.x8 from warp 0. REFUTED once 3 or more STTMs are queued ahead, which is how a wider K tile is normally staged.

**(ii) STTM-written C/bias in D.** STTM writes 5.0 into D columns 0–7, then the MMA accumulates (UPT).
- `sD_hts` (TS; D = 37) and `sD_hss` (SS; D = 21) are ordered in 44/44 + 44/44 cells: no fence at d = 1–64, fence, LDTM, commit + wait, and 4 queued.
- These cells show no STTM → accumulator race. That does not establish "no race" in general: only warp 0, STTM.x8 32x32b, at most 4 queued (the A-side race starts at 3) and N8/N256 were run.

**Limits:** one STTM shape (32x32b.x8), warp 0 only, bf16 TS only, 2 reps.

### 7.2 CORE 1b: UTCCP.T.S 128x256b → accumulator D, remaining forms [A:E0591 sm_100a@B200]

**Tested.** The forms E0590 §5.11 left NOT-EVALUATED, and the fence variants with the MMA waiting the fence.

**Design.**
- The copy writes C = 5 into D columns 0–7, and the MMA accumulates.
- Each lane is classed ok, stale_read or lost (`x_p13_order_war/an_p13.py`).
- Copy-to-MMA distance d = 1 (S1); 2 reps.
- Evidence: `x_p13_order_war/res_p13_batch1.json` (raw `raw_p13.json`); per-cell lane classes in `summary_p13.json`.

**Signatures** (lanes; "split" = cols 0–3 ok, cols 4–7 lost). UTCQMMA TS block-scaled mxf8 (e4m3, ue8m0; `cD_qs_ts`) and UTCOMMA TS mxf4 (`cD_o2_ts`) are identical in every cell. `cD_hts` at N8 with no sync reproduces E0590 §5.11.

| sync between copy and MMA | hts N8 | hts N64 / N256 | qs, o2 N16 | qs, o2 N64 / N256 |
|---|---|---|---|---|
| none | 0–7 ok, 8–23 stale, 24–127 lost | 0–7 ok, 8–127 lost | 0–15 ok, 16–23 stale, 24–127 lost | 0–7 ok; 8–15 split; 16–127 lost |
| FENCE.VIEW.ASYNC.T, with the MMA waiting the fence's SB1 | 0–23 ok, 24–39 stale, 40–127 lost | 0–23 ok, 24–127 lost | 0–31 ok, 32–39 stale, 40–127 lost | 0–23 ok; 24–31 split; 32–127 lost |
| fence + dependent LDTM + consume | 0–47 ok, 48–63 stale, 64–127 lost | 0–47 ok, 48–127 lost | 0–55 ok, 56–63 stale, 64–127 lost | 0–47 ok; 48–55 split; 56–127 lost |
| commit + mbarrier wait | ordered | ordered | ordered | ordered |

- Each of hts, qs and o2 races in all 6 cells (3 N × 2 reps) under none, fence and fence + LDTM. Only commit + wait orders them (6/6 each).
- The fence-wait control word is in `dis_ctl_item1.json` for hts and qs (`UTCHMMA/UTCQMMA {B1}` after `FENCE {W1}`) and in `dis_p13_1.json` leaf 2 for o2.
- In every fence + LDTM cell (hts/qs/o2 6 each, .WS 4), the LDTM.x1 that waited the fence (`LDTM {B1}`) read the pre-copy fill 100.0 (0x42c80000) at the copy's destination column in 32/32 lanes (`res_p13_batch1.json` `lv_lane0`, `lv_lanes_eq0`). So the fence did not make the copy visible to that LDTM either. This read-back was re-derived for this section; the package findings and review do not discuss it.

**UTCHMMA.WS TS bf16 M128, N64/N128 (`cD_hws_ts`)** is ordered in 16/16 cells (37.0 in lanes 0–127, columns 0–7), including with no sync.
- The mechanism is NOT-EVALUATED.
- The .WS MMA completes about 35 cy later than hts (t_done 167 vs 132 at N64), so a timing window is not excluded.
- No N8/N16 cell and no distance ladder were run.

**2-CTA forms:** NOT-EVALUATED (not built).

### 7.3 CORE 2: UR write-after-read lifetime after UTC* issue (Law Y) [A:E0591 sm_100a@B200]

**Tested.** K1's Law Y: a tcgen05 op reads a UR operand some cycles after it issues, so overwriting the UR early changes what the op does.

**Design.**
- A writer (UMOV, or a vector MOV for STTM data) overwrites the operand d cy after the consumer issues.
- d ∈ {1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40}, 2 reps each.
- Two controls run in every series: `pre` (writer before the consumer) read NEW in 10/10 series, and `ctl` (tool-scheduled) read OLD in 10/10.

**What the scheduler already does** (`x_p13_order_war/w_edits.json`, writer_ctl):
- KernelScope exact_safe models Law Y for UTCHMMA, UTCCP and UTCBAR. It gives the consumer a read barrier (UTCHMMA R4/R5, UTCCP R4/R0, UTCBAR R0) and makes the writer wait it, overriding a pinned `{S1 W- R- B-}` span.
- It also protects the STTM vector-source WAR. It inserts no WAR wait for the LDTM/STTM address UR.
- Batch 1 ran with this protection, and every d-cell read OLD. t1 − t0 is flat at 25 cy for the MMA (d ≤ 14) and at 17 cy for UTCBAR (d ≤ 8). So the read barrier released about 14 cy after an idle UTCHMMA issued and about 9 cy after UTCBAR (`res_p13_batch1.json`).

**Batch 2** (`w_edit.cubin`, edited on the CPU):
- The writer's read-barrier wait was cleared for d = 1…32 in the MMA, UTCCP, UTCBAR and STTM-data series. The d=1 consumer stall changed from S2 to S1; the others were already S1.
- The d = 40 leaf was never edited (binpatch_w's leaf label is off by one), so its writer still waited. It reads OLD regardless.
- w_sttm needed no edit (no `.text.w_sttm` byte changed); w_ldtm had only the d=1 stall edit.
- Distance check: t1 − t0 = d + 11 (MMA), d + 8 (UTCCP, UTCBAR, LDTM, STTM address) and d + 9 (STTM data) in every cell. The cause of that extra cycle is not identified.

| consumer | UR operand | read | NEW at d ≤ | OLD from d ≥ |
|---|---|---|---|---|
| UTCHMMA | D TMEM address | late | 6 | 8 |
| UTCHMMA | idesc | late | 6 | 8 |
| UTCHMMA | B smem descriptor | late | 4 | 5 |
| UTCHMMA | A smem descriptor | at issue | — | 1 |
| UTCCP | source smem descriptor | late | 4 | 5 |
| UTCCP | destination TMEM address | at issue | — | 1 |
| UTCBAR (empty commit) | mbarrier address | at issue | — | 1 |
| LDTM | address UR | at issue | — | 1 |
| STTM | address UR | at issue | — | 1 |
| STTM | data registers | at issue | — | 1 |

- Evidence: `x_p13_order_war/res_p13b.json` (raw `raw_p13b.json`).
- Every cell is uniform: 1024 cells for MMA/UTCCP, 32 lanes for LDTM/STTM, one poll bit for UTCBAR; 2/2 reps.
- d = 7 was not run, so the D/idesc threshold is bracketed in (6, 8].
- The idesc OLD signal is the untouched fill (columns 8–15 = 100.0). That is negative evidence, gated only implicitly: base columns 0–7 = 16 in 1024/1024 cells show the MMA ran.

**A-priori score.** As a universal rule for tcgen05 UR operands, Law Y scores 4/10 series.
- Hits: UTCHMMA D, idesc and B descriptor; UTCCP source descriptor.
- Misses: UTCHMMA A descriptor, UTCCP destination, UTCBAR, LDTM address, STTM address, STTM data.
- All 10 series discriminate: `pre` and `ctl` show that both outcomes can be observed in each one.
- **Verdict:** REFUTED as universal; CONFIRMED for the 4 operands above.

**Scope (review).**
- These are idle-pipe values: one SS bf16 M128 N8 MMA (idesc N8 → N16), nothing outstanding, an empty commit, 1 CTA.
- With 2 reps per distance, intermittent misses near a threshold (K1 reported 5–264/1000) cannot be excluded.
- The protection is a hardware read scoreboard released when the operand is read, not a fixed delay. So "the hazard is at most 8 cy, and exact_safe's ≈ 14 cy is conservative" is NOT-EVALUATED with MMAs queued ahead, at larger N, and for a commit that tracks an outstanding MMA (`w_bar_mma` was never built).

### 7.4 CORE 2: Law M, STTM → FENCE.VIEW.ASYNC.T → LDTM [A:E0591 sm_100a@B200]

**Tested.** K1's Law M: an LDTM after STTM + FENCE.VIEW.ASYNC.T must wait the fence's write barrier, or it reads stale TMEM.

**Design.** `lawm_e` is `x_p13_order_war/lawm_edit.cubin`. The leaf labels in `lawm_edits.json` are all off by one (10/11/1024 are really 9/10/11). The mapping below comes from the leafpre and leafid immediates in `lawm_base_rows.json`.

| leaf | LDTM wait mask | t1 − t0 (cy) | LDTM result |
|---|---|---|---|
| lawm (unedited) | fence and STTM barriers | 33 | FRESH |
| u (row 625) | B2,5 → B5: the fence bit (W2) is cleared, but the LDTM still waits the STTM register-read barrier (R5) | 30 | FRESH, 32/32 lanes, 2 cells |
| u2 (row 641) | B2,3 → none | 24 | FRESH, 32/32 lanes, 2 cells |
| u3 | unedited | 33 | FRESH |

- In u2, STTM.x1 → FENCE.VIEW.ASYNC.T → LDTM.x1 at the same address, about 3 cy apart (STTM S1 + FENCE S2) with no wait, reads the stored value. A stale read would show 0x42c80000.
- **A-priori score:** 0/4 cells: u2 2 (every LDTM wait cleared) and u 2 (fence wait cleared, STTM read-barrier wait kept). Law M predicts a stale read in all 4 and the no-wait rival a fresh one, so all 4 discriminate. The verdict rests on the 2 u2 cells: Law M is REFUTED for x1 at about 3 cy (`x_p13_order_war/res_p13b.json`).
- **Limits:** 2 no-wait cells at one distance, x1 only, and no positive control showing that a stale LDTM can be observed in this scaffold.
- **`nf`** (STTM.x1 → LDTM.x1, no fence, d = 1–32) reads FRESH, but it is not a no-wait test. The LDTM waited the STTM read barrier (R5/B5) because its destination register is the STTM source register (a WAR), and t1 − t0 is flat at 30 for d ≤ 8.

### 7.5 CORE 3: UTCCP alongside MMA; A-tile hand-off [A:E0591 sm_100a@B200]

**Tested.**
- Whether UTCCP and MMA overlap (NOT-EVALUATED in E0590 §3.10 and §3.13).
- Whether an SS MMA issued after copies waits for them regardless of address.
- What it costs to feed TS a fresh copied A tile per MMA.

**Design** (`x_p14_cp_mma_maps/gen_cm.py`):
- Kernels cm_{h_ts,h_ss}_{c256,c32x4}: 32 CTAs, bf16 M128.
- Copies go to TMEM columns 256+, D sits at 0–255, and the TS-A buffers at 384/392/400/408.
- Per-rung data are in `x_p14_cp_mma_maps/res_p14.json`: `streams[].rungs[]` (n_mma, n_cp, alone and concurrent done times, window), `seq[].grid`, and `handoff[].h0/h1/h2/hm/hc` (steps, issue, done). Raw reps are in `res_cm.json`; raw output in `raw_all.json`.
- **Value gate:** 216/216 stream/seq rows have 0 device mismatches over 128 lanes × 2 columns (0 and N−1) × 32 CTAs. The negative control (expected 17 × nmma) flags 256 per CTA in 4/4 kernels (D = 784). The fills are uniform, so the gate counts MMAs and does not check copy payloads.

**Each stream alone reproduces E0590 §3.10 and §5.7** [A:E0590 sm_100a@B200]: TS N8/32/64/256 = 8/16/32/128 cy/MMA, SS N8/64 = 39/48, UTCCP 128x256b 64.000 and 32x128b_x4 8.0 cy/copy (7.98–8.13 in the short N8/N32 ladders). Per-CTA done times are identical for the MMA-alone and 128x256b-alone ladders; 32x128b_x4 alone has a constant 15–19 cy per-CTA spread that does not change the slope (`res_cm.json` minmax).

**Two warps: warp 0 runs an MMA ladder, warp 1 a copy ladder** (durations matched when run alone).
- "Full overlap" (window = the longer stream alone), stated a priori, holds in 0/12 cells; all 12 discriminate (alone sum ≠ alone max). For example TS N8 + 128x256b: top-rung window 3923 vs 2114. REFUTED.
- In steady state the two streams **alternate 1:1**. Between rungs 2 and 3, the other stream completes 1.00 op per op of the shorter stream in 11/12 cells and 0.98 in TS N32 + 32x128b_x4. Between rungs 1 and 2 (startup) the ratio is 0.97–1.14 (TS N32 + 32x128b_x4 is not comparable there: the shorter stream changes). Per-CTA spread in the concurrent cells is 0–16 cy.
- The pair cost is the rung-2→3 increment of the shorter stream's concurrent done time (`res_p14.json` rungs[].mma_conc / cp_conc). The 1:1 ratio takes the other stream's tail at its alone rate (method of review script `pairs.py`, not in the package; re-derived for this section).

Cost of one MMA + one copy, cy. In parentheses: the serial pair cost, then the per-pair overlap (serial − pair)/(serial − max):

| pair | N8 | N32 | N64 | N256 |
|---|---|---|---|---|
| TS + 128x256b | 66 (72, 0.75) | 72 (80, 0.5) | 80 (96, 0.5) | 128 (192, 1.0) |
| TS + 32x128b_x4 | 10 (16, 0.75) | 16 (24, 1.0) | 32 (40, 1.0) | 128 (136, 1.0) |
| SS + 128x256b | 98 (103, 0.13) | — | 112 (112, 0) | — |
| SS + 32x128b_x4 | 42 (47, 0.63) | — | 56 (56, 0) | — |

- **Each stream is held to the other's pace.** At TS N8–N64 the MMAs complete one per copy (66/72/80 cy per MMA beside 128x256b). At N256 the copies complete one per MMA: 128 cy/copy for both copy shapes. Neither stream has priority; the package's "MMA has priority at N256" is WRONG.
- **The package's whole-run rates are superseded by the pair costs above.** These slopes blend the contended phase with an uncontended tail:
  - MMA "with copies": 15.25/30/56, and SS 79.0/91.4;
  - copies: 96 at TS N256; 11.9/14.0/15.5 beside TS with 32x128b_x4;
  - "84 cy/copy", a startup-burst artifact.
- The whole-run overlap fractions (0.14/0.17/0.28/0.51; SS 0.093/0.017/0.147/0.024) mostly reflect the op-count ratio fixed by the matched-duration design, not hardware.
- SS N8 + 32x128b_x4 is mostly overlapped (42 against 39 parallel / 47 serial), not "nearly serial". Beside 32x128b_x4, the TS MMA rate is unchanged from N32 up, not only from N64.
- Every window includes an uncorrected 87–137 cy inter-warp start skew.
- **Candidate law (post-hoc, not CONFIRMED):** TS pair cost = max(T_mma, T_cp + N/4). It fits 8/8 TS pair cells within 0.125 cy (N8 + 32x128b_x4: 10.125 vs 10), in-sample. Against max(T_mma, T_cp) only 4 of the 8 cells discriminate (TS + 128x256b N8/32/64, TS + 32x128b_x4 N8); against the serial sum all 8 do.

**One warp issues kc copies to a disjoint region (columns 256+), then mm MMAs, then one commit** (`res_p14.json` seq[], grid kc 0/1/4 × mm 0/1/16). Values are measured / parallel prediction / serial prediction, using a 46-cy commit floor:

| copies → MMAs | 1 MMA | 16 MMAs |
|---|---|---|
| 4 × 128x256b → SS N8 | 371 / 316 / 387 | 956 / 829 / 972 |
| 4 × 128x256b → SS N64 | 399 / 316 / 415 | 1119 / 992 / 1135 |
| 4 × 32x128b_x4 → SS N8 | 244 / 244 / 269 | 829 / 829 / 854 |
| 4 × 32x128b_x4 → SS N64 | 272 / 272 / 297 | 992 / 992 / 1017 |
| 4 × 128x256b → TS N8 | 318 / 316 / 360 | 636 / 637 / 780 |
| 4 × 128x256b → TS N32 | 324 / 316 / 368 | 643 / 643 / 786 |
| 4 × 128x256b → TS N64 | 332 / 316 / 384 | 785 / 721 / 864 |
| 4 × 128x256b → TS N256 | 401 / 337 / 480 | 2321 / 2257 / 2400 |
| 4 × 32x128b_x4 → TS N8/32/64/256 | 216, 224, 240, 336 (parallel − 1) | 636, 642, 720, 2256 (parallel − 1) |

- **The SS delay does not need a copy into D.** After 4 × 128x256b into a disjoint region, the SS MMA completes at exactly serial − 16 in 4/4 measurements. The only copy-into-D comparison is E0590 §5.11, from another scaffold (357 vs 165 [A:E0590 sm_100a@B200]); no into-D control ran in this launch.
- **"Every MMA waits for all earlier copies" (unit-wide ordering), stated a priori, scores 4/24** (only SS after 128x256b, at serial − 16). All 24 discriminate: serial − parallel ≥ 25, or about 14 with a 57-cy commit floor. The misses:
  - SS after 32x128b_x4: exactly parallel, 4/4;
  - TS after 32x128b_x4: parallel − 1, 8/8;
  - TS after 128x256b: below serial in 8/8, by at least 42 cy. N8/N32 are within +8 of parallel, and N64 with 1 MMA is +16. N64 with 16 MMAs and N256 with 1 and 16 MMAs are +64 cy (one copy) above parallel, unexplained.
- **Verdict:** REFUTED. The mechanism of the SS delay is NOT-EVALUATED. The serial SS pair costs are consistent with shared smem-read throughput, but an ordering rule is not excluded.

**A-tile hand-off.** One warp copies the next A tile (UTCCP 128x256b) into one of 4 rotating buffers, then runs the TS MMA on the current tile (`res_p14.json` handoff[]; 3 rungs of 8/16/32 tiles, residual 0 except hm N8 0.86):

| N | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| h0: copy + MMA, cy per A tile | 66 | 68 | 72 | 80 | 96 | 128 |
| hm: MMAs only | 8.18 | 9 | 16 | 32 | 64 | 128 |
| hc: copies only | 64 | 64 | 64 | 64 | 64 | 64 |
| h1: + commit to a sink mbarrier after each copy | 66 | 68 | 72 | 80 | 96 | 128 |
| h2: + commit + wait before each MMA | 116.5 | 116.25 | 119.25 | 125.25 | 139 | 190 |
| h0 as % of dense peak (N/2 cy) | 6.1 | 11.8 | 22.2 | 40 | 66.7 | 100 |

- **h0 is below SS M128 at every N ≤ 128.** SS N8 is 39 vs 66 and N64 is 48 vs 80, both measured here; N16/32/128 (39/40/64) come from E0590 §3.10 [A:E0590 sm_100a@B200].
- **The E0590 §3.10 TS figures (50/88.9/100% at N8/16/≥24) do not hold** when every MMA gets a fresh UTCCP 128x256b A tile. That is true whether one warp or two issue: the two-warp TS + 128x256b pair costs equal h0 at N8/32/64/256. Other supply paths are untested: 128x128b ×2, STTM-written A, A reused across N tiles.
- **h1 has the same slope as h0 at every N** (done times +1 cy; its issue timestamps are one tile period, 66–128 cy, later). A commit per copy costs no throughput.
- **Laws.** Both candidates are post-hoc. Of the 6 cells, only N8/N16 discriminate, because hm ≠ N/2 only there.
  - The package's max(T_mma, 64 + T_mma/2) scores 4/6. It misses N8 by +2.09 and N16 by +0.5, so 0/2 on the discriminating cells: UNSUPPORTED.
  - max(T_mma, 64 + N/4) scores 6/6, 2/2 discriminating. It is a candidate only.
- **UTCCP → TS-A ordering in the hand-off.** A is prefilled with 2.0, every copy brings 1.0, and B = 1.0.
  - Only row 0 discriminates (N8 h0, first iteration): D = 432 in all 256 dumped cells of CTA 0 and in lane 0 of all 32 CTAs, where stale A would give 480 and a never-copied A 800. (The device-side counter flags this row because it expects 16 × nmma.)
  - The other 89 of the 90 rows equal 16 × nmma under any ordering, because TMEM persists and every copy brings 1.0.
  - CONFIRMED for N8 h0 only.

### 7.6 CORE 4: LDTM/STTM value maps .x4–.x128; column and lane limits [A:E0591 sm_100a@B200]

**Design** (`x_p14_cp_mma_maps/gen_mv.py`, mv_* kernels):
- All 128 lanes × 512 columns are checked.
- The fill is unique per (lane, column) (hi^lo = 0x5555). ST data are unique per (thread, register) (hi^lo = 0xA5A5). The sentinel has hi = 0xeeee.
- Raw registers R64–R191.
- Evidence: `res_mv.json` and `res_pk.json` (raw `raw_all.json`, `raw_probe2.json`).

**.x4–.x128 law, CONFIRMED.** Register block p of an .xN op lands at column p × (the column width of one x1 op), and each block follows the E0590 §5.6a x1 map.
- Variants: 32x32b x4–x128, 16x64b x4–x128, 16x128b x4–x64, 16x256b x4–x32, t0_t15 and t16_t31 x4–x128 (33).
- 33/33 variants, LD and ST: 0 mismatches and 0 unexpected writes. LD leaves TMEM unchanged, and the number of registers written matches the prediction.
- A-priori score (an extension of the x1/x2 law): 33/33.
- Discriminating cells: 33 against the reversed-register rival, which mismatches in 33/33. Only 15 against the stride-1 rival (the 16x64b/128b/256b variants). For the 18 width-1 variants (32x32b, t0_t15, t16_t31) stride-1 is identical to the law. The package's "both negative controls mismatch in every variant" is WRONG.

**Address limits:**
- 32x32b.x1 at base column 16 with immediate +0x100: ST writes exactly column 272 (128 cells), and LD is exact.
- 32x32b.x2 at column 510 writes 510–511, and .x1 at 511 writes 511. Values are exact, and nothing wraps into low columns.
- **Column 1 → 716 in 8/8:**
  - LD: 16x64b.x2, 16x128b.x2, 16x256b.x2, and the x1.PACK of 16x64b, 16x128b and 16x256b;
  - ST: 16x64b.x2 and 16x256b.x2.
  - The same kernels run exactly at column 0. At column 2 the .x2 forms and 16x256b.PACK run exactly (0 mismatches against the shifted reference); d64/d128 PACK were not tried at column 2.
- **Lane +8 → 716 in 6/6:** t0_t15, t16_t31 and 16x256b x1, LD and ST. Lane +16 is exact on the same 3 forms (3/3).
- **x1 PACK16BIT/EXPAND16BIT** of 16x64b, 16x128b and 16x256b equals E0590 §5.4 composed with the unpacked map: 4 cells, 0 mismatches. There is no negative control, but the unique codes make an accidental pass impossible.

**Limits:**
- Only column 1 and lane +8 were probed.
- The positive controls (column 0) ran in another item, not in the same launch.
- NOT-EVALUATED: ST at column 1 for 16x128b.x2 and for the x1 EXPAND forms of 16x64b, 16x128b and 16x256b (4 of the 18 planned probes); PACK/EXPAND at .x4 and wider.

### 7.7 CORE 5: tc5_tm3 window decomposition and the nw=16 launch failures [A:E0591 sm_100a@B200, static control words; no GPU]

This disassembles E0590's tc5_tm3 (patch 1): `x_p14_cp_mma_maps/dis/tc5_tm3_patched.cubin` (sha 6f91c95a…) → `dis/tc5_tm3_dis.json` → `an_tm3.py` → `an_tm3.json`.

- **Opening stall.** 318/318 timed windows (6 per kernel × 53 kernels) open with `CS2R.32 {S6}`.
  - R2UR(UR0) → first LDTM/STTM is 13 cy: 7 cy before t0 (R2UR S2, R2UR S3, NOP S1, NOP S1) and 6 cy inside the window.
  - The R2URs carry no scoreboard, so the stall is static.
- **E0590's LD latency 8 + L(U) splits as 6 + L(U) + 2.** 6 cy is the R2UR→LDTM forwarding stall on the CS2R, L = max(11, 10 + U/2), and 2 cy is the IADD3 consumer stall. This holds in 53/53 nw=4 cells.
  - The 53/53 is non-discriminating. Every kernel has the same S6 + S2, so the match restates E0590's ld = 8 + L(U) and cannot rank different 8-cy splits.
  - The split rests on the control words. It agrees with E0590 x_tmcp2's padded build (CS2R S1): 1 + 11 + 2 = 14 [A:E0590 sm_100a@B200].
- **x1 = 19 here (6 + 11 + 2), against 21 for x_tmcp2 k = 2.** The k = 2 kernels got CS2R S8 (E0590 `x_tmcp2/lat_decomp.json`). The prologue source is the same; the scheduler stall differs.
- **nw=16 LAUNCH_OUT_OF_RESOURCES (701)** (`dis/tc5_tm3_regcount.json`, EIATTR_REGCOUNT):
  - The 8 failing kernels have 162 registers: 168 allocated × 512 threads = 86,016 > 65,536. The raw R32–R159 override `__launch_bounds__(512,1)`.
  - Every kernel that ran at nw=16 (41) has ≤ 98 registers.
  - The 4 runner-skipped nw=16 kernels (16x64b x128, 16x128b x64, 16x256b x32, 16x256b.PACK x16) also have 162.

### 7.8 Toolchain findings

| # | finding | verdict | evidence |
|---|---|---|---|
| 1 | A KernelScope span pins every control bit. tcgen05 rows carry a rule wait on SB5 (plausibly the alloc's UTCATOMSWS W5), so pinned tcgen05 rows are REFUSED_SCHED ("cannot be covered without changing a pin"). Workaround: unpin the tcgen05 rows and pad with pinned NOPs. The refusal came from a scheduler ladder started at `--sched-min-tier full-refill`; the log says the shallower tiers did not run | CONFIRMED at that tier | `x_p13_order_war/build1c.log` |
| 2 | exact_safe overrides a pinned writer's `B-` with a WAR wait on the consumer's read barrier (UTCHMMA, UTCCP, UTCBAR, STTM data) | CONFIRMED | `x_p13_order_war/w_edits.json` |
| 3 | REFUSED_MATCH multi_entry_region ("BRA … branches into the marker loop") hit w_bar_mma (builds 2, 2c, 2d, 2e) and w_cp_desc (2f). Build 2g succeeded from `p13_2.cu`, which has one `__syncwarp()` before and one after each leaf tree (22 in 11 functions, against 211 per-leaf calls in `p13_2_v1.cu`) but also drops the pinned spans and adds leaf-ID asm; w_bar_mma was dropped. `p13_1.cu` built with 56 per-leaf `__syncwarp()` calls | build outcome CONFIRMED; the per-leaf `__syncwarp()`/BRA.DIV cause is NOT-CHECKABLE (not isolated) | `x_p13_order_war/build2*.log`; `p13_2_v1.cu`, `p13_2.cu`, `p13_1.cu` |
| 4 | KernelBox caps an item at 16 buffers ("worker layout has 22 buffers > 16") | CONFIRMED | `x_p13_order_war/raw_p13.json` item 4 |
| 5 | The leaf-label regex in binpatch_w.py and binpatch_m.py is off by one leaf: it reads the next block's leafpre | CONFIRMED (review) | `x_p13_order_war/lawm_base_rows.json`, `w_edits.json` |
| 6 | Raw R32–R159 in inline SASS → REFUSED_BIND ("R36 is live into the region"); R64–R191 builds | CONFIRMED | `x_p14_cp_mma_maps/build1_fail_R32.log` |
| 7 | submit_cubin_batch takes one func_name per cubins entry, at most 32 cubins and at most 32 outputs per item | CONFIRMED | `x_p14_cp_mma_maps/raw_all_rejected_{funcnames,cubins,outputs}.json` |
| 8 | A 5.3 MB patched cubin exceeds the per-item inline cap (1,945,600 B), so get_patched_cubin/ksfinish fail with item_too_large. The staged-ref workaround (`studio run {dry_run:'submit', cubins:'ref'}`) works. The inline_sass reply was lost in an HTTP 303 loop, but the patch became active | cap NOT-CHECKABLE (no log); workaround CONFIRMED | `x_p14_cp_mma_maps/ref_dry.json`, `build2.log`, `keys_probe2.json` |
| 9 | Per-function inline_sass dry_run fails on multi-function files ("zero matched instances") | NOT-CHECKABLE (no log) | — |
| 10 | The KernelBox cost estimator (HARNESS formula 15 + 12 × 1.2 + 8 × 3 = 53.4 s) over-predicted p14 batch 1 (12 items, 8 trapping); 19.49 s was billed | CONFIRMED | `x_p14_cp_mma_maps/gpu_ledger.jsonl` (billed); prediction re-derived from the formula |

### 7.9 Still open

- **UTCCP → D race:**
  - 2-CTA forms;
  - distance ladders beyond d = 1;
  - `.WS` at N8/N16 and with a ladder, to separate a timing window from an ordering guarantee.
- **UTCCP → fence → LDTM visibility:** the fence-waiting LDTM read the pre-copy value in 22/22 cells at one distance; no ladder.
- **STTM → MMA:**
  - other STTM shapes (x32/x128, 16x*) and other TS kinds;
  - warps 1–3 and cross-warp STTM → MMA;
  - STTM → D with ≥ 8 queued, and on SS;
  - a waited fence with deeper queues;
  - whether ptxas makes the MMA wait the `wait::st` fence in compiled PTX.
- **Law Y:**
  - d = 7;
  - a busy pipe (MMAs queued ahead) and larger N;
  - UTCQMMA/UTCOMMA operands, scale-factor and sparse-metadata URs, UTCSHIFT;
  - a commit with an outstanding MMA (`w_bar_mma`);
  - B300;
  - more than 2 reps near the thresholds;
  - the extra cycle in the STTM-data series.
- **Law M:**
  - larger STTMs and more distances;
  - a positive control;
  - a no-wait, no-fence STTM → LDTM (`nf` aliased the registers).
- **UTCCP + MMA:**
  - the mechanism of the SS delay behind 128x256b copies, with an into-D control in the same launch;
  - whether 1:1 alternation is an arbiter rule: unequal issue ratios, 3–4 issuing warps, 128x128b, an mbarrier ring;
  - an out-of-sample test of max(T_mma, T_cp + N/4) and the origin of its N/4 term;
  - the +64 cy at TS N64/N256 after 128x256b copies.
- **Fresh-A supply:**
  - hand-off ordering at N ≥ 16 and in h1/h2, with a fresh prefill per row;
  - other supply paths (128x128b ×2, STTM-written A, A reused across N tiles);
  - SS vs TS + UTCCP at matched N16/32/128 in one launch.
- **TMEM maps:**
  - ST/EXPAND at column 1 for 16x128b.x2 and the x1 PACK forms;
  - d64/d128 PACK at column 2;
  - odd columns other than 1 and lane offsets other than +8/+16;
  - PACK/EXPAND at .x4 and wider;
  - 16dp128bit.x128 and 16dp256bit.x64/x128 (never run).
- **Record hygiene:**
  - a local copy of the tc5x_p14_cp_mma_maps_1 patched cubin (sha 9e6986f8…);
  - the review re-derivation scripts (`pairs.py`, `laws.py`, `recheck_mv_cm.py`), which are not yet in `x_p14_cp_mma_maps/`;
  - the toolchain gotchas of §7.8 are not yet in HARNESS.md.

## 8. B300 (sm_103a)

Two GPU packages, each measured by one agent and re-derived by an independent CPU review. Where the review marks a finding WRONG or UNSUPPORTED it is dropped or narrowed here, and its method caveats are carried under each item. Evidence directories: `x_p15_b300_corr/` (correctness: CORE 1, 3, 5) and `x_p16_b300_perf/` (performance: CORE 2, 4, 6, 7). "E0590 §n" is the sealed parent record.

| package | GPU (boards, uuid prefix) | batches | items | trap items (deliberate, isolated) | billed GPU s (Σ `gpu_s` in `gpu_ledger.jsonl`) |
|---|---|---|---|---|---|
| `p15_b300_corr` | B300: 4cb48e24 (main batch), 258aeae9 (K=64 reference batch) | 2 | 35 (34 + 1 with 4 plan steps) | 9: 715 ×7, 716 ×2 (one cell per item, except E1's item, which held 3 cfgs) | **68.77** (59.87 + 8.90) |
| `p16_b300_perf` | B300: 24db32d4 (b1), b9c11d44 (b2); B200: 694808ff (b1) | 3 | 18 (12 + 5 + 1) | 3: 715 ×3, one cell each (trap items carry no gpu record) | **72.67** (B300 28.21 + 8.48; B200 35.98) |

**Builds.**
- p15: one new KernelScope artifact, `tc5x_p15_b300_corr_1` (sha 9dc17ffc…). It is E0590's `x_cg2b` two-rank 128×256 sentinel-gate instrument, retargeted to sm_103a by `gen_cg2b103.py` (NVFP4 spelled `UTCOMMA.2CTA.BLOCK16`). It has 4 kernels (o4/o2 × SS/TS) with 66 MMA words each, checked by disassembly (`x_p15_b300_corr/cg2b_words.json`).
- p15 reused `tc5x_b300_10` (sem103b, sha ba7758…), `tc5x_b300_2` (sha 3432af58…) and three binary-edited copies of `tc5x_b300_2`. Each copy differs from the original in 18 words by one 0→1 bit (bit 72 or bit 11); the review verified this byte by byte.
- p16: `clk.cu` built for sm_103a (`tc5x_p16_b300_perf_1`) and sm_100a (`_2`). Everything else reran E0590 artifacts with new cfgs: B300 `tc5x_b300_2/_4/_8`; B200 `tc5_mma_all`, `tc5_tm3`.

**Pre-registration.**
- p15 wrote `x_p15_b300_corr/predictions.json` at 23:29:17Z, before its first batch (submitted ≈ 23:32:42Z; ledger entry 23:33:52Z). The K=64 reference batch and the cg2 TS max(F, N/2) comparison came after the run.
- p16 scored E0590's existing predictors (`x_p16_b300_perf/laws.py`: `law_dense`, `law_sparse`, `law_coll`).
- p16 `verdicts.json` uses labels outside the tri-state vocabulary (REFINED, "NONZERO"). They are restated tri-state below.

**Harness limits** (stated in `x_p16_b300_perf/p16.py`; the refused submits were not logged):
- at most 32 outputs per item;
- `func_names` must match `cubins` one to one.

**Conventions.**
- cy = cy/MMA, the slope over 32/64/128/256-MMA ladders. Per-rung medians and the ladder are stored in every cited result file.
- single = single-MMA latency (issue → UTCBAR → mbarrier observed). It includes commit and poll overhead, so it is used only as a K96 − K64 or B300 − B200 difference.

### 8.1 CORE 1 — cta_group::2 on B300: full two-rank gate and the K=96 gaps [A:E0591 sm_103a@B300]

**Tested.**
- (a) Why E0590 §6.5 read 0 at column N−1 in the K=64 M=128 cg2 cells.
- (b) K=96 cg2 values over the whole D footprint on both ranks.
- (c) The K=96 cg2 cells E0590 never ran: TS at M=128 and TS at N<64.
- (d) K=96 cg2 single-MMA latency.

**Design and controls.**
- The gate reads every word of TMEM lanes 0–127 × columns 0–255 × 74 clusters on each rank: 2,424,832 words per rank.
  - Columns [0, W) must equal nmma × the per-MMA value (nmma = 1509).
  - Columns [W, 256) must keep the sentinel 0xdeadbeef.
- A, B and SF are uniform fills.
- Negative control: W = N on two K=64 M=128 SS N64 cells. If D is N/2 columns wide, this must fail by exactly 128·32·74 = 303,104 words per rank.
- Each risky cell ran in its own item.
- K=64 slopes and latencies come from a same-day reference batch, on another B300 board (258aeae9).

| cells | W | bad_val / bad_sent per rank | pre-registered |
|---|---|---|---|
| K=64 M=128; nvf4/mxf4 × SS/TS × N 64/256 (8) | N/2 | 0 / 0 on both ranks | 0 / 0 |
| same, SS N64 nvf4/mxf4, W = N (2) | N | **303,104** / 0 on both ranks; lane 127 col 63 = 0xdeadbeef | 303,104 / 0 |
| K=96 M=256; SS N 64/128/256 and TS N 16/32/48/64/128/256, × nvf4/mxf4 (18) | N | 0 / 0; value = 144,864 = 96 × 1509 | 0 / 0, 96/MMA |
| K=96 M=128 TS N 64/256 × nvf4/mxf4 (4; raw items 4, 5, 9, 10) | — | **715** in 4/4 | "runs" (tagged risky): **4 misses** |

Pre-registered C1 score: **28/32**. The named misses are nvf4/mxf4 TS K=96 M=128 at N64 and N256. All 28 hits are discriminating:
- 10 footprint cells separate W = N/2 from W = N;
- 18 K=96 cells separate 96/MMA from 64/MMA. 12 of them (SS and TS at N 64/128/256) repeat E0590 §6.5 cells, where 96/MMA had been read at lane 0, columns 0/N−1, cluster 0 only; new are the 6 TS N<64 cells and the full two-rank footprint.

Cost and latency (rank 0; the K=64 rows come from the reference batch):

| row | N=16 | 32 | 48 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| TS M256 K96 nvf4, cy | 18 | 18 | 24 | 32 | 64 | 128 |
| TS M256 K96 mxf4, cy | 14 | 16 | 24 | 32 | 64 | 128 |
| TS M256 K64 (both kinds), cy | 12 | 16 | 24 | 32 | 64 | 128 |
| SS M256 K96 nvf4 / mxf4, cy | — | — | — | 65 / 63 | 78 / 76 | 128 / 128 |
| SS M256 K64 (both), cy | — | — | — | 43.337 | 64 | 128 |
| TS single K96 nvf4 | 121 | 129 | 137 | 145 | 177 | 245 |
| TS single K96 mxf4 | 121 | 127 | 135 | 143 | 175 | 239 |
| TS single K64 (both) | 119 | 123 | 131 | 139 | 171 | 237 |
| SS single K96 (both kinds) | — | — | — | 191 | 223 | 287 |
| SS single K64 (both) | — | — | — | 171 | 203 | 267 |

**Verdicts.**
- **(a) The zeros at column N−1 are explained.** At M=128, cg2 D is N/2 columns × 128 lanes per CTA on both ranks, so column N−1 lies outside D. E0590's `x_b300/cg2_103.cu` zero-filled columns 0–255 per cfg, which is why it read 0. CONFIRMED as a footprint only: uniform fills do not test the (m,n) → (lane, column) map.
- **(b)** K=96 M=256 gives 96/MMA on both ranks over the whole D footprint, with the sentinel kept beyond it, in 18/18 cells. CONFIRMED as a magnitude-plus-footprint check.
- **(c) Legality.** cta_group::2 K=96 needs M=256 for both SS (E0590 §6.5: N 64/128/256) and TS (here: N 64/256; other N are extrapolated). TS at M=256 is legal at N 16/32/48, at 96/MMA.
- **(c) Cost law.** All 12 K=96 TS cells (N 16–256) equal max(F, N/2), with the 1-CTA K=96 TS floors F = 18 (nvf4) and 14 (mxf4) from E0590 §6.3. The score is **12/12 but post hoc**, and only **3 cells are discriminating**: nvf4 N16 and N32, and mxf4 N16. These are the floor-bound cells, where the law differs from the K=64 law max(12, N/2). The other 9 cells equal N/2 under every rival.
  - Consequence: the K=96 peak of 24576 MAC/cy/SM is reached by cg2 TS at N ≥ 48, and by mxf4 also at N32.
- **(d) SS latency.** SS K96 − K64 single = **+20 at N 64/128/256 for both kinds**, identical over 4 reps. The 1-CTA penalty (E0590 §6.6) is +18 for mxf4 at every N and for nvf4 at N ≤ 128, but +22 for nvf4 at N 192/256. At nvf4 N256 the cg2 penalty is therefore below the 1-CTA one.
- **(d) TS latency.** TS K96 − K64 single:
  - nvf4: +2/+6/+6/+6/+6/+8;
  - mxf4: +2/+4/+4/+4/+4/+2 (N 16 → 256).
- **(d) Peer arrival.** Rank 1 arrives within ±3 cy of rank 0 in the 74-cluster medians (ping-offset corrected, assuming min-RTT/2); single clusters scatter from −14 to +58 cy.
- **Reproductions.**
  - SS K96 cy reproduces E0590 §6.5: nvf4 65/78/128, mxf4 63/76/128; TS 32/64/128.
  - B300 K=64 cg2 equals the B200 `x_cg2b` instrument in **25/25 cells**, in cy, single and all 4 rung medians (E0590 `x_cg2b/res_grid.json`, `res_ts4.json`, sha256-listed in E0590; the hashes match the files used). That B200 data is an earlier run, not a same-day control. mxf4 TS N48 has no B200 counterpart.

**Evidence.**
- `x_p15_b300_corr/res_c1_cg2.json`: gate, with `rung_done_med` for 28/28 ok cells.
- `x_p15_b300_corr/res_c1_k64ref.json`: 18 cells.
- `x_p15_b300_corr/res_c1_summary.json`.
- `x_p15_b300_corr/raw/p15_all_0.json` items 0–13, and `raw/p15_k64ref_0.json`.
- `x_p15_b300_corr/predictions.json`, `verdicts.json`.

**Limits (review).**
- Uniform fills make (b) a magnitude (96 vs 64) and footprint check. It cannot detect a wrong (m,n) → (lane, column) map, a wrong A/B half per CTA, or a wrong SF tile layout under cg2. Random-data cg2 K=96 semantics are NOT-EVALUATED.
- Every SS K=96 cell used the aliased descriptor: LBO 128, SBO 256 at 48-B rows (the E0590 §6.3 caveat).
- Only the value half of the gate has a failing control. No control shows `bad_sent` firing.
- `summarize_c1.py` keys K=64 cells by (form, kind, M, N), so the W = N control overwrites the W = N/2 cell. This is harmless, because the timings are identical.

### 8.2 CORE 2 — E0590's 1-CTA cost laws on B300 [A:E0591 sm_103a@B300; same-day control A:E0591 sm_100a@B200]

**Tested.**
- Whether B300 follows E0590's 1-CTA cost laws, and B200's cycle counts, beyond the 11-cell sample of E0590 §6.8.
- The prior B300 claims that E0590 could not test on B300 (§7.3 row 33; §7.9 rows 99 and 101).

**Design and controls.**
- E0590 cfg lists `sw_bf16`/`sw_fmt`/`sw_sp` were run on E0590's timing build `tc5x_b300_2`, on B300 24db32d4.
- Same-day B200 control: `tc5_mma_all` on 694808ff, for the dense and sparse SS/TS items.
- Cells were scored with `law_dense`/`law_sparse` (E0590 §3).
- Three cells known to trap on B200 each ran in their own item.
- Value gate: uniform fills; columns 0 and N−1 of 128 lanes × 148 SMs.

| scored set | cells | misses |
|---|---|---|
| `law_dense`/`law_sparse` on dense SS 135, TS 56, WS 9 and sparse SS 54, TS 43, WS 6. M32 (WS only), M64, M128; N8–256; bf16, f16, tf32, e4m3, e5m2, e2m3, e3m2, e2m1, mxf8; sparse also mxf4, nvf4 | 303 | 0 |
| same-day B200, 4 fields (cy, single, icpt, bad) | 286 | 0 |
| earlier B200 `gen/res_*.json` (E0590), 3 fields (cy, single, icpt) | 303 | 0 |
| legality: qs_ss mxf8 M64 N64; hws_ss bf16 M64 N32; sparse hws_ss bf16 M64 N256 | 3 | 715 on B300, as in E0590's B200 runs |

cy_min == cy_max over the 148 CTAs in every cell, and bad = 0 everywhere.

Prior B300 claims. Rung data is in `x_p16_b300_perf/res_p16_B300_b1.json`; e.g. f16 M64 N16 rungs are 809/1545/3017/5961.

| E0590 §7 row | prior claim | B300 now (cy/MMA) | verdict |
|---|---|---|---|
| 99 [E0391] | f16 M64 N16 / N64 = 46.08 / 45.98 | 23 / 32 | REFUTED as a hardware cost (E0391 measured an envelope) |
| 99 [E0391] | f16 M64 N128 / N256 = 63.73 / 127.90 | 64 / 128 | CONFIRMED |
| 99 [E0391] | f8 M64 N16 = 46.18 | e4m3 23 | REFUTED as a hardware cost |
| 99 [E0391] | f8 M64 N256 = 128.04 | e4m3 128 | CONFIRMED |
| 101 [wiki103] | f8f6f4 M64 N8 = 64.4–65.3 cy/iter | e4m3 23 (rungs 802/1538/3010/5954) | REFUTED as a hardware cost |
| 33 [wiki103] | sparse f8f6f4 M128 N64/128/256 = 66.9/96.2/160.2 | sparse e4m3 64 / 96 / 160 (bad 0) | N64 REFUTED as stated (2.9 lower); N128/256 CONFIRMED |

**Verdict.** CONFIRMED for the 303 tested cells: B300 = B200 cycle for cycle, and both sit on the E0590 laws.
- The law score is 303/0, but it has **0 discriminating cells for the laws**. These are the B200 (form, kind, M, N) points the laws were fitted and retrodicted on (E0590 §3), so the score tests B300 = B200, not the law form.
- Against the prior B300 claims there are **5 discriminating cells**: f16 M64 N16 and N64, e4m3 M64 N8 and N16, and sparse e4m3 M128 N64. The law scores 5/5; the priors score 0/5.

**Evidence.**
- `x_p16_b300_perf/res_p16_B300_b1.json`: items dense, sparse_ss, sparse_ts, smalln, sparse_ws and trap_*.
- `x_p16_b300_perf/res_p16_B200_b1.json`.
- `x_p16_b300_perf/an16.json` core2 (per-cell `rung_done_med` with ladder), `an16.log`.

**Limits (review).**
- "Every legal 1-CTA cell" is UNSUPPORTED: the result holds for the 303 tested cells only.
  - hws_ts, qws_ss, iws_ss and qs_ts are not in `tc5x_b300_2`, so they were not run.
  - 1-CTA dense FP4 was not rerun here (E0590 `x_b300/res_k64_B300.json`: 180/180 fields against the earlier B200 run).
- The value gate is weak: uniform fills, columns 0 and N−1 only, and D is never cleared. bf16 → f16 (both 23120) and e4m3 → e5m2 (both 46240) run back to back, so a short write is undetectable for those kinds.
- The small-N, sparse-WS and trap cells have only the earlier B200 comparison. The board of the trap items is not stored.

### 8.3 CORE 3 — K=96 semantics: full footprint, nvf4 scale-tile offset, SF address alignment [A:E0591 sm_103a@B300]

**Design.** Build `tc5x_b300_10` (sem103b). All cells are 1-CTA M=128, raw items 14–29. There are three families:
- **FF (full footprint).**
  - Random e2m1 A and B; every scale 1.0; non-aliased smem layout (LBO 128, SBO 512).
  - nvf4/mxf4 × SS/TS × N 8/32/128/256 at K=96, plus the same images at K=64 as controls.
  - Sentinel 0x7fc0dead in columns [N, 256).
  - TS cells place a different random A in smem as a decoy.
- **OR (scale-tile offset).**
  - nvf4 K=96 SS. SFB holds a 16-column code window (columns 384–399, zeros outside; SFA ones at 480–495), so each decoded column is bounded rather than known only mod 16.
  - One scale block s ∈ {0, 3, 4, 5} is active per cell; N = 32…256 in steps of 32.
- **AL (alignment).** nvf4 K=96 SS N64, block 0, with the SF base column varied (code window 376–406).

FF results:

| quantity | result |
|---|---|
| D[m][n] = Σ_{k<96} a(m,k)·b(n,k), 16 K=96 cells | **217,088 / 217,088 words exact**, max error 0 |
| columns [N, 256) keep the sentinel | 307,200 / 307,200 |
| K=64 model on the K=96 cells | ≤ 76 words per cell |
| K=64 control cells (same images) | 16/16 exact; the K=96 model matches ≤ 76 words per cell |
| TS decoy (random A in smem) | ≤ 41 words per cell, so TS A is read from TMEM (12 columns) |

FF score: 32/32 a-priori cells, all discriminating. The K=96 and K=64 models differ in ≥ 99.5 % of each cell's words. Because the data are random, FF also shows that the LBO 128 / SBO 512 descriptor is honoured at K=96 (1-CTA M=128).

OR results. O is the column offset of the second nvf4 scale tile; the rule is O = 4·⌈G/4⌉ with G = N/32.

| N | G | rule O | rival O = G | observed O (blocks 4, 5) | status |
|---|---|---|---|---|---|
| 32 | 1 | 4 | 1 | 4 | a priori |
| 64 | 2 | 4 | 2 | 4 | E0590 fit point, known only mod 16 there; now bounded |
| 96 | 3 | 4 | 3 | 4 | a priori |
| 128 | 4 | 4 | 4 | 4 | E0590 fit point, mod 16 there |
| 160 | 5 | 8 | 5 | 8 | a priori |
| 192 | 6 | 8 | 6 | **8 exactly** | E0590 fit point, mod 16 there (8 or 24); now bounded |
| 224 | 7 | 8 | 7 | 8 | a priori |
| 256 | 8 | 8 | 8 | 8 | E0590 fit point |

- Blocks 0 and 3 read column sfb + n/32, byte s, at every N. Blocks 4–5 read column sfb + O + n/32, byte s − 4.
- Score: 32/32 cells decode exactly, **16 of them a priori** (N 32/96/160/224 × blocks 0/3/4/5). N 64/128/192/256 are E0590's SFB fit points, re-measured with bounded decode.
- **Discriminating cells against O = G: 12** (blocks 4/5 at N 32, 64, 96, 160, 192 and 224), **8 of them a priori**. At N 64 and 192, E0590's mod-16 data had already excluded O = G. Against O = 24 at N=192 (E0590's ambiguity): 2 cells.
- The other 20 cells are non-discriminating: blocks 0/3 everywhere, plus N 128/256, where O = G equals the rule.

AL results:

| SF base column | mod 4 | result |
|---|---|---|
| SFB 381, SFB 385 | 1 | 716 (CUDA_ERROR_MISALIGNED_ADDRESS) |
| SFB 382, SFB 386 | 2 | runs; reads exactly column sfb + n/32 (382/383, 386/387) |
| SFB 388, 392, 400 | 0 | runs; exact |
| SFA 386 | 2 | runs; reads exactly sfa + m/32 (386–389) |
| SFB 384, SFA 384 (controls) | 0 | exact |

**Verdicts.**
- FF: CONFIRMED.
- O = 4·⌈G/4⌉ for SFB: CONFIRMED at every G = 1..8 (N a multiple of 32 up to 256), a priori at G = 1, 3, 5, 7. N=192 gives O = 8 exactly. O = G is REFUTED at N 32, 64, 96, 160, 192 and 224; it coincides with the rule at N 128 and 256.
- SF TMEM column alignment is **2 columns**: CONFIRMED in scope. A ≥ 4-column rule is REFUTED by SFB 382/386 and SFA 386. There is no rounding to an aligned column. This is the same rule E0590 §2.5 found on B200: odd → 716, +2/+4/+8 used as given.

**Evidence.**
- `x_p15_b300_corr/res_c3_sem.json`: FF, OR, AL and ALctl cells.
- `x_p15_b300_corr/raw/p15_all_0.json` items 14–29.
- `x_p15_b300_corr/predictions.json`, `validate_cpu.py`.

**Limits (review).**
- FF used uniform scales, so the SF layout is tested only through the OR/AL windows. FF is 1-CTA M=128 only.
- The OR/AL windows are lane-uniform. The column/byte map is tested; the SFA/SFB lane map is not.
- OR covers SFB only, at M=128 SS. Blocks 1–2 were not probed; their placement is inferred.
- AL probed block 0 only, so second-tile addressing from a 2-mod-4 base is untested. No odd SFA column other than E0590's 383 was probed.
- Code collision: the SF ones code 0x38 equals a window code, so a stray read would decode as (397, 3) in OR or (389, 3) in AL. No observation hit it.
- `validate_cpu.py` re-derived only the FF expectations, the C1 cfg rows and the C5 edits. The reviewer re-derived the OR/AL images and predicted columns from the item seeds and found them as intended.

### 8.4 CORE 4 — K=96 performance: non-aliased layout, A_KEEP floor, per-issuer D, the +18 cy [A:E0591 sm_103a@B300]

**(1) Non-aliased layout.**

Design (build `tc5x_b300_2`, K=96 FP4 SS M128):
- Fills A = 1.0 and B = 2.0, so the expected value is 192/MMA (277,440 = 1445 × 192).
- SBO 384 and SBO 512 at a_off 0.
- SBO 384 placed so that A ends exactly at 48 KiB (`sbo384_tight`).
- Negative control `alias_into_B`: SBO 256 with a_off = 48 KiB − 4096, so chunk 2 of group 15 falls into B.
- K=64 control at the same a_off.

| cell (nvf4 and mxf4) | N64 cy / single | N256 cy / single | bad |
|---|---|---|---|
| SBO 256 (default) | 72 / 152 | 144 / 252 (nvf4), 248 (mxf4) | 0 |
| SBO 384, a_off 0 | 72 / 152 | 144 / 252, 248 | 0 |
| SBO 384, tight (A ends at 48 KiB) | 72 / 152 | 144 / 252, 248 | 0 |
| SBO 512 | 72 / 152 | 144 / 252, 248 | 0 |
| `alias_into_B` (SBO 256) | 72 / 152 | 144 / 252, 248 | 2368 = 148 × 8 lanes × 2 cols: exactly lanes 120–127 = 369,920 = 1445 × 256, as predicted |
| K=64 at a_off 48 KiB − 4096 | 48 / 134 | 128 / 230 | 0 |

- **Timing: CONFIRMED.** SBO 384/512 cost exactly what the aliased SBO 256 costs. SBO 512 is shown honoured at K=96 by the random-data FF cells of §8.3 (another kernel), so the aliasing does not distort E0590 §6.3's 1-CTA K=96 SS timings (inference across two kernels).
- **Chunk-2 placement: CONFIRMED for g = 15.** At LBO 128 / SBO 256, chunk 2 of 8-row group g is read from [256, 384) B past the group start (bracketed by `alias_into_B` and `sbo384_tight`), i.e. from group g+1. Other g follow from the linear address formula.
- With a uniform A fill, the SBO 384/512 values here cannot show that SBO is honoured: an aliased read gives the same 192. SBO 384 has no random-data test.

**(2) A_KEEP floor F′.**

Design: mm2 build `tc5x_b300_8` (E0590 §6.4), `.A_REUSE.A_KEEP` ladders at M=128 for nvf4/mxf4, K 64/96 and N 8–256, with plain ladders as controls. Values are cy/MMA:

| K | kind | N8 | N16 | N24 | N32 | N48–256 |
|---|---|---|---|---|---|---|
| 64 | nvf4 = mxf4 | 8.07 | 9 | 12 | 16 | N/2 |
| 96 | nvf4 | 10 | 10 | 12 | 16 | N/2 |
| 96 | mxf4 | 9 | 9 | 12 | 16 | N/2 |
| reference: TS K64, block-scaled (E0590 §6.3) | — | 12 | 12 | 12 | 16 | N/2 |
| reference: TS K96 nvf4 / mxf4 (E0590 §6.3) | — | 18 / 14 | 18 / 14 | 18 / 14 | 18 / 16 | N/2 |

- D is exact (v0 = 1441 × per-MMA) on lanes 0/32/64/96 in every cell. The plain K64/K96 ladders reproduce E0590 §6.3 exactly, e.g. mxf4 K96 N64 rungs 2384/4688/9296/18512.
- **F′ measured.** At K=64, A_KEEP equals the dense f16 TS law (8/9/N/2), except N8 = 8.07. That is a 0.07 miss at the 0.01 criterion: the 256-MMA rung runs at 8.125 cy/MMA.
- **`law_coll`, "SS with A kept costs exactly TS" (E0590 H-07), is REFUTED for FP4 on B300 under either reading.**
  - As coded (dense TS 8/9/N/2): 35/40. Misses: K64 N8 for both kinds (8.07 vs 8), K96 nvf4 N8 and N16 (10/10 vs 8/9), and K96 mxf4 N8 (9 vs 8).
  - As same-kind TS (K64 max(12, N/2); K96 max(18 or 14, N/2)): 29/40. It misses all 11 cells where that floor exceeds N/2. At K=64 A_KEEP is also below the block-scaled TS floor of 12.
  - **Discriminating cells** (where the dense and the same-kind TS readings differ): **11**. These are K64 N8/N16 for both kinds, K96 nvf4 N8–N32 and K96 mxf4 N8–N24. The dense reading scores 6/11 on them and the same-kind reading 0/11. The other 29 cells are N/2 under every reading.
- **B-term coefficient under A_KEEP: NOT-EVALUATED.** N/2 binds at every N ≥ 24 at 1-CTA M=128 (3N/8 < N/2). The data bound it above by N/2 at both K.
- Multi-issuer costs reproduce E0590 §6.4: K64 plain with 2 issuers 48 per SM; A_KEEP K96 with 2 issuers 72 (the benefit is lost); K96 plain with 4 issuers 72.

**(3) Per-issuer D.**

Design: readback cfgs (nissue = 0, d_rel = issuer × 64) right after each multi-issuer cfg. TMEM persists across launches, so the stale value a column held before the launch is the control.

| launch (N64) | column (issuer) | before launch (stale) | after | distinguishing |
|---|---|---|---|---|
| mxf4 K64 plain, 2 issuers | 64 (1) | 138,336 | 92,224 = 1441 × 64 | yes |
| nvf4 K96 A_KEEP, 2 issuers | 64 (1) | 92,224 | 138,336 = 1441 × 96 | yes |
| nvf4 K96 plain, 4 issuers | 64/128/192 (1–3) | 138,336, left in columns 0–255 on all lanes by the preceding mxf4 K96 N256 cell | 138,336 | **no** |

- Controls: column 256 holds the fill_sf bits (0x38383838 nvf4, 0x7f7f7f7f mxf4; match). In the K64 launch, the unwritten column 128 holds 138,336 ≠ 92,224. In the A_KEEP launch, the unwritten column equals the issuer value, so it is not distinguishing.
- Verdict: **issuer 1 CONFIRMED**, on the first column of each 64-column D at lanes 0/32/64/96. **Issuers 2–3 NOT-EVALUATED**: the review found a sentinel collision, so their readback could not fail.

**(4) The +18 cy attribution.** Hypothesis: the +18 cy SS K=96 single-latency penalty (E0590 §6.6) is the A fetch from smem.

A_KEEP ladder intercepts, in cy (the slope is N/2 at N ≥ 24):

| K / kind | N8 | N16 | N24–128 | N192 | N256 |
|---|---|---|---|---|---|
| K64 (both kinds) | 93.1 (slope 8.07) | 100 | 102 | 102 | 102 |
| K96 nvf4 | 116 | 120 | 120 | 124 | 124 |
| K96 mxf4 | 114 | 118 | 120 | 120 | 120 |

- Under A_KEEP (rate N/2, no A smem traffic) the K96 − K64 intercept stays **+18 at N24–128, and +22 for nvf4 at N ≥ 192** (mxf4 +18). At N8/N16 the deltas are +21…+23 / +18…+20.
- This is the plain SS single-latency signature: 102 + N/2 vs 120 + N/2, with nvf4 at 124 + N/2 for N ≥ 192 (E0590 §6.6).
- A CPU re-analysis of E0590's `x_b300` mm2 data gives the same intercepts (`res_k96_icpt_cpu.json`).
- Plain SS single = icpt + slope holds on 40/40 FP4 SS cells (E0590 `x_b300/res_k96_B300.json`, `res_k64_B300.json`), but fails on 9/40 FP4 TS cells (floor-bound small N).
- Verdicts:
  - "+18 is the A fetch": **REFUTED by inference only.** The inferred A_KEEP single (120 + N/2) equals the plain SS law. The direct discriminator, single-MMA latency under A_KEEP, was NOT measured: the mm2 kernel does not time its first MMA.
  - "+18 is B bytes" (smem model +16 + N/8): REFUTED, as already in E0590 §6.6, because the penalty is constant in N.
  - Mechanism: NOT-EVALUATED. For reference, the TS penalties are mxf4 0…+2 and nvf4 +1…+9 (E0590 §6.6).

**Evidence.**
- `x_p16_b300_perf/res_p16_B300_b1.json`: item dense (tag core4_sbo) and items mm2_main and mm2_smalln.
- `x_p16_b300_perf/an16.json`: core4_sbo, and core4_mm2 with `rung_ymax_med` and ladder.
- `x_p16_b300_perf/res_k96_icpt_cpu.json`, `verdicts.json`.

**Limits (review).**
- Uniform fills throughout.
- The mm2 ladders (A_KEEP, multi-issuer, readback) used the aliased LBO 128 / SBO 256 descriptor.
- The issuer readback reads one column per D.
- F′ was measured at 1-CTA M=128 only.
- The +18 attribution rests on single = icpt + slope, which is not universal.

### 8.5 CORE 5 — sm_103a encoding hazards on silicon: UTCIMMA and bit 11 [A:E0591 sm_103a@B300]

**Design.**
- Binary edits of `tc5x_b300_2` (sha 3432af58…). Each edited cubin differs in 18 instruction words by one 0→1 bit (`core5_edits.json`).
- One item per edit, with a same-batch unedited control (E0). E1's item held 3 cfgs (s8, u8 and a wrong-expectation control); E2 and E3 one cfg each.

| cell | edit | sm_103a nvdisasm | idesc | result |
|---|---|---|---|---|
| E0 | none (`mma_h_ss` bf16 M128 N64) | UTCHMMA | 0x08100490 | 48 cy in all 148 CTAs, single 136, bad 0, D = 16/MMA |
| E1 | bit 72 (kind H → I) on all 18 UTCHMMA words of `mma_h_ss` | **rejected**: "Unrecognized operation for functional unit 'uC'" at 0x1b90 and 0x1e60, both edited words | 0x081004a0 (s8) | **715** |
| E2 | bit 11 (form 2 → 6) on the UTCHMMA words | `UTCQMMA …, tmem[URZ]` | 0x08900000 (mxf8) | **715** |
| E3 | bit 11 on the UTCOMMA.BLOCK16 words of `mma_o4_ss` | `UTCQMMA …, tmem[UR26]`, b63 = 1 | 0x08100480 (nvf4) | **715** |

**Verdicts.**
- **UTCIMMA (kind 01) does not run on B300.** The edited word traps 715 and the sm_103a decoder rejects it. CONFIRMED that it traps. Attributing the trap to the opcode rests on the decoder rejection: no cross-control separates the opcode from the s8 idesc.
- The s8/u8 value cells and the wrong-expectation control were lost to the trap: NOT-EVALUATED, and moot.
- **Both bit-11 words trap 715.** They ran with block-scaled idescs, so whether the opcode or an idesc/operand mismatch causes the trap is NOT-EVALUATED.

**Evidence.**
- `x_p15_b300_corr/res_c5.json`, `core5_edits.json`, `edit_imma_disasm_error.json`.
- `x_p15_b300_corr/edit_imma.cubin`, `edit_h_b11.cubin`, `edit_o4_b11.cubin`.
- `x_p15_b300_corr/raw/p15_all_0.json` items 30–33.

**Limits (review).**
- SS form only, and one idesc per edit.
- No cross-controls: unedited word + s8 idesc, edited word + bf16 idesc, or the edited cubin on B200.
- The trap fires on the first (clear) MMA.

### 8.6 CORE 6 — in-kernel SM clock vs NVML [A:E0591 sm_103a@B300; A:E0591 sm_100a@B200]

**Design.**
- `clk.cu` (`tc5x_p16_b300_perf_1` for sm_103a, `_2` for sm_100a): 148 CTAs on 148 SMs read %clock64 and %globaltimer over 10 windows of 200 µs.
- Steps: idle0 → MMA load → idle1. The load is a bf16 M128 N256 SS ladder, 32 MMAs per commit/wait (≈ 91 % MMA duty), for 2 ms, with D checked.
- NVML is the KernelBox post-batch sample.
- CPU check first: E0590 `x_alloc/res_ptx4.json` p_two hold200k records (B200 2b5a257c, idle spin, ~102 µs windows) give 1.96445 GHz (`res_clock_ptx4_B200.json`).

| GPU | board | idle0 / idle1 (GHz) | MMA load, whole 2 ms (GHz) | per window, first → last (GHz) | NVML (MHz) | load vs NVML |
|---|---|---|---|---|---|---|
| B300 | 24db32d4 | 2.0305 / 2.0297 | 1.9049 | 1.9045 → 1.9051, flat | 2032 | −6.3 % |
| B300 | b9c11d44 | 2.0325 / 2.0325 | 1.9050 | 1.9054 → 1.9051, flat | 2032 | −6.3 % |
| B200 | 694808ff | 1.9648 / 1.9649 | 1.8192 | 1.7496 → 1.8443, still rising (window p1 1.731) | 1965 | −7.4 % (−6.1 % at the last window) |

Under load both GPUs run at 140.39 cy/MMA (commit/wait-inclusive), and D is exact in 148/148 CTAs.

**Verdicts.**
- The idle in-kernel clock equals NVML within 0.11 % on all three boards: CONFIRMED.
- "SM clock under MMA load = NVML post-batch sample": REFUTED on all three boards.
- The B300/B200 wall-time ratio under this load is NOT-EVALUATED as a sustained value, because the B200 had not settled. The candidate values are:
  - 1.047 from the whole-2-ms clocks;
  - 1.033 at the B200's last window;
  - 1.034 from NVML.

  E0590 §6.8's 3.4 % is not shown wrong. The agent's "+4.7 %, refined" is dropped per the review.

**Evidence.**
- `x_p16_b300_perf/res_p16_B300_b1.json`, `res_p16_B300_b2.json` and `res_p16_B200_b1.json` (item clk).
- `x_p16_b300_perf/an16.json` core6_clock (per-window medians).
- `x_p16_b300_perf/res_clock_ptx4_B200.json`, `clk.cu`.

**Limits (review).**
- One load shape (bf16 M128 N256 at ≈ 91 % duty) over 2 ms, and one B200 board.
- The FP4 / K=96 load clock was not measured.
- The two clk builds differ (sm_103a vs sm_100a), which is probably harmless for a clock ratio.

### 8.7 CORE 7 — TMEM 16-warp B300/B200 differences: noise, build or architecture [A:E0591 sm_103a@B300; A:E0591 sm_100a@B200]

**Design.**
- TMEM 32x32b x1/x32 at 4/8/16 warps, with 4 fields each (ld_lat, ld cy/op, st_lat, st cy/op): 24 fields.
- B300 ran `tc5x_b300_4` (sm_103a) on two new boards, 3 consecutive launches in one worker session each.
- B200 ran `tc5_tm3` (sm_100a) on one new board, 3 launches.
- The E0590 single runs were added (B300 15724bb4, B200 bf0bbac2), giving 7 B300 runs on 3 boards and 4 B200 runs on 2 boards.

| field (32x32b, nw16) | B300 (7 runs) | B200 (4 runs) | ranges separate | verdict |
|---|---|---|---|---|
| x1 ld_lat (E0590 miss) | 31 ×6; 29 ×1 (E0590 run, 15724bb4) | 31 ×4 | no | difference REFUTED (not reproducible) |
| x1 ld cy/op (E0590 miss) | 5.5 ×4; 5.75 ×3 | 5.5 ×4 | no | difference REFUTED |
| x1 st_lat (E0590 miss) | 36.5 ×4; 36.0 ×3 | 34 ×4 | yes | reproducible; cause NOT-EVALUATED |
| x32 st_lat (E0590 miss) | 89.5 ×7 | 88.5 ×4 | yes | reproducible; cause NOT-EVALUATED |
| x32 st cy/op (E0590 miss) | 64.0 ×6; 64.5 ×1 | 66.5 ×4 | yes | reproducible; cause NOT-EVALUATED |
| x1 st cy/op (new candidate) | 4.125 ×4; 3.875 ×2; 4.0 ×1 | 4.0 ×4 | no | difference REFUTED |

- The other 18 fields are equal on all 11 runs.
- Same-session repeats are identical except on b9c11d44. There rep 0 gives (x1 nw16 ld cy/op, st_lat, st cy/op) = (5.5, 36.5, 4.125) and reps 1–2 give (5.75, 36.0, 3.875). Those tm steps followed the 2-ms MMA clock load in the same session.
- **The 3 store-field differences reproduce, but whether they are architecture is NOT-EVALUATED.** The agent's "architecture difference, CONFIRMED" is UNSUPPORTED per the review.
  - The two cubins (sha edf5b007 / 6f91c95a) have identical instruction bits but differ in control fields in 94/265 (x1) and 94/327 (x32) words, including every STTM timed window.
  - In those windows the STTM read scoreboard is R0 vs R5.
  - The opening CS2R of the ST x4/x8 windows waits on SB1/SB5 only in the B300 build.
  - The pre-window BAR stall is S1 vs S6.

**Evidence.**
- `x_p16_b300_perf/an16.json`: core7_tm (per run) and core7_table.
- `x_p16_b300_perf/res_p16_B300_b1.json`, `res_p16_B300_b2.json` and `res_p16_B200_b1.json` (item tm).
- E0590 `x_b300/res_tm_{B300,B200}.json`.

**Limits (review).**
- Silicon vs build is not separated; a control-field-matched binary pair is needed.
- The repeats are consecutive launches in one session, not independent sessions. Board-to-board and run-to-run variance are not separated.
- B200 has 2 boards, one of them a single E0590 run, so the B200 side is provisional.

### 8.8 Still open

- **cg2 K=96 semantics.** Random-data semantics for cta_group::2 K=96 M=256 (element map, A/B half per CTA, SF tile under cg2), and cg2 K=96 with a non-aliased SS descriptor (SBO ≥ 384).
- **cg2 gate control.** A failing control for the sentinel half of the cg2 gate (W below the true footprint).
- **cg2 K=96 coverage.** SS at N<64 other than N=32, and TS at M=128 for N other than 64/256 (legality there is extrapolated).
- **cg2 latency cause.** Why the cg2 SS K=96 single-latency penalty is +20, when the 1-CTA one is +18 (mxf4; nvf4 N ≤ 128) or +22 (nvf4 N 192/256).
- **Source of the 1-CTA SS K=96 penalty** (+18/+22). The direct test is single-MMA latency under A_KEEP, which needs an mm2_103 variant that times its first MMA.
- **B-term coefficient under A_KEEP.** It is bounded by ≤ N/2. Separating it needs M=256 cg2 or another way to lower the N/2 ceiling.
- **Per-issuer D for issuers 2–3.** Rerun with a distinct sentinel pre-filled in the issuer columns; the A_KEEP unwritten-column control needs the same fix.
- **SBO 384 at K=96.** A non-uniform-data run with SBO 384 (SBO 512 is shown by FF), chunk-2 placement for g ≠ 15, and the mm2 (A_KEEP) and cg2 K=96 timings with SBO ≥ 384.
- **SF addressing beyond nvf4 K=96 M128 N64 SS block 0:**
  - mxf4/mxf8, TS and K=64;
  - second-tile blocks (s ≥ 4) from a 2-mod-4 base;
  - odd SFA columns other than 383;
  - the SFA/SFB lane map (all windows were lane-uniform);
  - placement of SFB blocks 1–2;
  - the O rule at M ≠ 128 and for SFA.
- **UTCIMMA on sm_103a.** The TS form, other idescs, and the opcode-vs-idesc cross-controls: unedited word + s8 idesc, edited word + bf16 idesc, and the edited cubin on B200.
- **Bit-11 words.** The trap cause (opcode vs idesc/operand), and bit 11 combined with kind 11 on an H word.
- **Forms not yet run on B300.** hws_ts, qws_ss, iws_ss and qs_ts need a ksb103 rebuild; qs_ts also needs the bits 72–73 repair.
- **Same-day B200 controls** for the p15 cg2 cells and for the p16 B300 small-N, sparse-WS and trap cells.
- **Stronger CORE 2 value gate:** non-uniform fills, D cleared between cfgs, and full-column checks.
- **SM clock under load.**
  - Windows longer than 2 ms (does the B200 ramp settle?).
  - More B200 boards, FP4/K=96 and other load shapes and duty cycles.
  - The sustained B300/B200 wall-time ratio.
- **TMEM store fields** (x1 nw16 st_lat, x32 nw16 st_lat, x32 nw16 st cy/op).
  - A control-field-matched binary pair, to separate silicon from build.
  - A third B200 board, and independent-session repeats.
  - Board vs run-to-run variance of the x1 nw16 load fields.

## 9. Still open

Three parts: what §1–§8 leave open (their `still_open` lists, merged and deduplicated), the triage OVERFLOW items no package took up, and
the items the triage judged not measurable. Measured values quoted here carry their section's tag.

### 9.1 Open after E0591, by topic

**Legality**
- kind::i8 at N%16 == 8, N ≥ 40: dense s8 32/56, dense u8 50/56 and sparse s8 54/56 cells NOT-EVALUATED; u8 sparse never run. Whether
  the 1-CTA sparse N%16 == 8 trap is i8-specific needs a non-i8 sparse cell at N ≥ 40 (§1.2–1.3, §2.2).
- Never run: sparse f16, e2m3, e3m2, u8; dense e4m3 (and s8) at M64/M128 N80/112/144/160/176/208/224/240; non-`.ws` M32 for unscaled
  sparse, e5m2, e2m3, e3m2, u8 and f16 TS (§1).
- `.ws`: the 20 N E0590 never tried, for hws_ts, qws_ss, qws_ts, iws_ss and iws_ts at M32/64/128 (296 cells; run N8/24/48 per form and
  M first; a pass at any iws N%16 == 8, N ≥ 40 cell would refute the `.ws` rule, a trap there is ambiguous with the i8 rule); N > 256
  for every form (the idesc N field encodes up to 504); B_KEEP at an untried N never executed (one M32 N8 step would turn "dense M32
  B_KEEP sweep impossible" into a measurement) (§2.1).
- cta_group::2 at N%16 == 8: 368 of 384 dense cells not run individually; 2-CTA sparse at N%16 == 8 only for s8 (2 cells); 2-CTA sparse
  TS N16, tf32 and mxf4 rates, and mxf4 2-CTA sparse legality not run (§2.2).
- Sparse `.ws` N256 trap: N256 vs 16 KiB of B per `.ws` MMA cannot be separated by a dense/sparse cell pair (§1.6). E0038's hang cause
  (descriptor version 0 ruled out, §1.7). mxf4nvf4 idesc M-field width: see §9.3.
- mxf4/nvf4 MN-major: which B layout row traps 715 (items S5/S8 ran without salvage); A MN-major in 64B, 32B and swizzle mode 1 not run
  (§4.1).
- Block-scaled idesc bits 3 and 6 one at a time (the grouped item trapped; needs 6 one-cell items plus an in-batch legal control), and
  bit 6 on mxf8 with non-uniform data (§4.4, §5.5).
- c_format 2/3 on f8f6f4 formats other than e4m3; u8 negate with a non-negated u8 control in the same batch (§4.5).

**Cost laws and rates**
- Block-scaled sparse SS M128 N8 = 40 and TS M128 N24 = 14 [A:E0591 sm_100a@B200]: mechanism (SS N8 = 40 is also a round-up to N16, not
  excluded because no full-footprint gate has run on sparse forms); out-of-sample test of the in-sample candidates max(40, 32+N/2) and
  max(12, 8+N/4, N/2); a replicate of o2_ss mxf4 N8 (§1.3).
- Block-scaled TS single-latency branch boundary (72+N/2 → 74+N/2 between N128 and N136) not re-tested (§1.9).
- `.ws` rate and latency laws and max(7+M/4, M·N/256) can be scored out of sample only once some other-form `.ws` cell is legal; bf16
  SS has no new legal N up to 256 (§2.1).
- 2-CTA sparse has no law: a-priori tests of M256 35+N/4 (block-scaled 36+N/4) at N ≤ 80, N/2 from N112 (M128) and from N192 (M256), TS
  N/2 from N48; M256 N96..160 (60/66/71/82 cy) and M128 N16..96 (23/28/34/39/44/50 cy) unexplained; at M256 N16 the rate (39 = dense)
  does not show that sparse executed [A:E0591 sm_100a@B200] (§2.2).
- 2-CTA 3-MMA issue cycle and M128 N112/128 shortfall: mechanisms open; stamps of the 7 new kinds at M256 N80/96 not analysed (§2.2).
- Slow SM16–31 pairs: calling the slowdown 2-CTA-only needs a same-board 1-CTA comparator at ≥ 13 cy/MMA; SS and other kinds not compared
  on one board; slow2_a/slow2_b are not independent replicates (§2.3).

**Multi-issuer, two CTAs per SM, commit (UTCBAR)**
- Fix the mbarrier phase flip in mm3/mm2/cs (flip only in warps that committed, or give every warp a commit), then measure per-warp
  completion order and separate pipe completion order from the 2-cy cyclic barrier-observation order (§3.2).
- Not run: multi-issuer qws_ss/iws_ss, block-scaled TS issuers (qs_ts/o2_ts/o4_ts), non-unit scale factors. ni = 4 TS at N ≥ 128 is
  infeasible in one CTA (the TS D budget is 384 columns) (§3.1).
- Two CTAs per SM: single latency next to a streaming partner (delay rank 0 on purpose); an a-priori test, with per-SM concurrency gating,
  of "+1 plain-law MMA time when the partner's single starts within ±20 cy" (SS M128 N16 and TS N64 had 3 concurrent SMs each, TS N128 9);
  distinct per-CTA operands for two-CTA A_KEEP; an M64 two-CTA gate with a sentinel prefill or half-lane check (§3.4).
- 2-CTA commit: TS, `.ws` and block-scaled forms, M128, k ≥ 128 (the N256 plateau of 2803 cy rests on k = 32/64), MULTICAST mask 2; the
  5 `gen/res_cg2.json` cg2_o4_ss ERROR rows; M vs N as the cause of the 5 cg2_h_ss traps [A:E0591 sm_100a@B200] (§3.6).
- One-way commit → peer latency: only a k-independent round-trip bound ≤ 383–384 cy exists [A:E0591 sm_100a@B200]; the sign of the peer
  offset is unknown (§3.6; §9.3).
- Silicon R2UR → UTCBAR forwarding threshold below the assembler's static 13 cy (binary-patched stalls, the E0590 §5.15 method); distance
  points d = 7, 9, 11 and 13–15; UTCOMMA and UTCSHIFT consumers (§3.7).
- Instrument offsets: the +9 cy over H-31 in the 2-CTA harness; 74 vs 45 cy empty commits (bounded loop vs plain spin); whether the
  `gen/res_bf16_ss.json` single_done kernel carries the same 11-cy t0-CS2R stall as the cm kernels (not decoded)
  [A:E0591 sm_100a@B200] (§3.5–3.7).
- Queue mechanics: UTCBAR stream onset (first 4 at 2 cy, then 4 cy: issue-buffer depth?), transition stalls 23 and 10 cy, and the
  commit → arrive plateaus 896/994/315/274/235/221/2803 cy [A:E0591 sm_100a@B200] (§3.5–3.7).
- `ld.volatile.shared` of the mbarrier word: repeat the init-encoding vs 0 contrast within one kernel (§3.7).
- UTCBAR.MULTICAST outside a cluster with masks other than 1 and 0x80000000 (each run on 1 CTA); WAKEUP/A0TX on silicon; meaning of the
  2nd UR operand [32:40) (§3.7).

**Arithmetic semantics**
- Mechanism of "A·B contributes exactly 0" (tf32 MN-major none/128B/64B/32B; other kinds in swizzle mode 1): operand read as zero,
  product dropped, or a read of zero-filled smem; needs a nonzero background fill (§4.1).
- MN-major coverage: A and B both MN-major; more than one LBO/SBO geometry per layout (tf32 with LBO ≠ SBO); the LBO role in single-atom
  cells (8-bit A 128B, 8-bit B 128B/64B, bf16/f16 B 128B); nonzero base_offset; MN-major at M=64, sparse, `.ws`, cg2; sub-byte MN-major
  numerics (§4.1, §4.3).
- TS: MN-major B; TS-A from TMEM shown by value under `.ws` and sparse (incl. mxf4 o2_ts; the §5.2 cells left a copy of A in smem) and
  on cg2 kinds other than bf16. §4.6 lists M=64, cg2 and N > 64 as open; §1.1's TS cells (smem A poisoned, M64/M128, every N%16 == 8
  up to 248) and §5.1's cg2 bf16 TS-A cells (smem A zeroed) already show A read from TMEM there (§1.1, §4.2, §5.1, §5.2).
- TS-A layouts: fp6 TS-A at M=64 for e2m3 (e3m2 is exact in §5.3); f16 (k ≥ 2) and s8 placement at M=64. §1.1's f16 k ≥ 2 and s8
  byte-order items are closed at M128 N64 by §4.2's random-data TS cells (§1.1, §4.2, §5.3).
- fp4 (e2m1/mxf4/nvf4) D row map beyond m%4 and the SF-to-row map (all scales were 1.0; a row-tagging SFA design closes both) (§1.1).
- F16 accumulation: grid width F and C truncation (over 7 dumps F24/F26 differ from the law in only 22/16 cells, C exact in 5)
  [A:E0591 sm_100a@B200]; the sign of a zero F16 result; a subnormal f16 C (§4.3).
- X ≥ −133 clamp: never binds in p08; its mechanism and whether it applies to block-scaled kinds (§4.3; overflow g3[7]).
- Float law: cg2, sparse, `.ws`; K-major swizzles with A and B in different modes; e3m2 into F32 outside the x_num2 scope; per-term RNE vs
  truncation for e2m1, e2m3, e3m4, F16-e4m3, F16-e3m2; C-RNE vs C-floor for e5m2, e3m4, e2m3; C below the anchor with e3m2 (§4.3).
- M=64 D footprint with a harness-mode-3 sentinel (written vs untouched lanes) (§4.3).
- nvf4: SFB column for n = 224–255; SFB lane law for n ≥ 128; "nonzero product" vs "nonzero A element" in a design that does not depend
  on an unpinned SFB column (§4.4).
- LAW-Q (mxf8) and mxf4/mx4x8 LAW-O a priori on new seeds; LAW-O/LAW-Q with an independent per-cell or opposite-sign C, e_C < E and C
  truncation (`tc5_sem` has no per-cell D-init: needs a build or a cubin edit); non-power-of-two ue4m3 rounding with negative partial sums
  (toward zero vs floor) (§4.4).
- Negate: the second bit on f16 (per accumulator), e5m2, e2m3, e3m2, e3m4 (§4.5).
- Block-scaled sparse value semantics with the metadata at 264/448 and at the new N: uniform fills plus D carry-over make the timing-kernel
  gate non-diagnostic (§1.3–1.4).

**Runtime inputs: descriptors, TMEM addresses, idesc, sparse metadata, scale factors**
- cg2 TMEM offsets: D and TS-A lane +16 (M256, M128); all lane offsets at M=128; lane +64/+96; odd SF and metadata columns; p10's TMEM and
  descriptor edges under cg2 (§5.1, §5.3–5.4).
- cg2 SF: the M=128 law at N > 64 (SFB column n%(N/2) vs n%32 vs constant; n//32 vs n//(N/2) in the lane term); the SF law with
  non-uniform data; block-scaled sparse at cg2 with non-uniform SF (§5.1–5.2).
- cg2 descriptor and TS-A laws on kinds other than bf16; cg2 64B swizzle for B and MN-major 64B; which B half feeds lanes 64..127 at cg2
  M=128 (needs distinct B halves) (§5.1).
- K-major swizzled LBO with LBO address bit 7 set, to separate XOR-before from XOR-after the LBO add (shown at 32B only) (§5.2).
- Sparse: selector 1 on e2m3; the 8-bit selector traps with an in-batch sel=0 control; tf32 with non-clean metadata codes (incl. cg2);
  8-bit `.ws` TS: which lane block's copy is read (needs non-identical copies); E0590 §4.5's even-column/column-pair mechanism
  (consistent with every cell, untested) (§5.2).
- Dense idesc bits 6/23/29 at M=64, N ≠ 64, TS and `.ws`, and a bit-6 cell where a 3-bit c_format alias would change D (§5.5).
- Stray writes outside the footprint for the 72 p09 cells whose dump window equals the footprint (40 cg2 M=256, 32 cg1 M=128) (§5.0).
- D column bits 10–14; D values at columns 480..511 (needs a dump of columns ≥ 256) to tell execution from a silent drop; D +3 for c_format
  0, sparse and block-scaled kinds (§5.3).
- TS-A for kinds other than bf16: lane +1, +64, +96 and the M=64 lane-bit-4 rule; mxf4/nvf4 lane offsets; u8 lane +16; column +1/+3 for
  u8 and mxf8 (§5.3).
- "Lane field ignored" vs "masked to the 32-lane quadrant" for TS-A, metadata, SFA and SFB (needs +64/+96 under TS and `.ws`) (§5.3).
- Metadata selector 1 with an offset column, and odd metadata columns, under TS and `.ws`; SFB +1 under TS; SF offsets under `.ws` (no
  block-scaled `.ws` form is built); the TS SF lane law and TS block-to-byte order (§5.3).
- Smem descriptor: the mode-1 SBO rule form (a K-major cell at SBO 96 or 160 separates "≡ 16 mod 32" from "not a multiple of 64");
  reserved bits one at a time under 64B, 32B and MN-major, on 8-bit kinds, and bit 46 varied; K-block advance as a law (MN 128B with a
  start whose address bits 7..9 are non-zero, e.g. +128, which also tests XOR-after-add); mode 1 with fp6 K-major and sub-byte at M=64;
  the cause of the 700 at LBO field 0x3fff; LBO field bit 13 alone; the SBO wrap (§5.4).

**Collectors**
- A collector: A_REUSE skip at N64/N128 (needs an in-window rewrite shorter than 109/125 cy); per-SM vs per-CTA scope (eviction by another
  CTA, by value); foreign `.ws` and TS MMAs against it, and the TS-form A collector under rewrite and cross-warp eviction; the N64 window
  below 126 cy in this instrument (E0590's (64, 96] stands) and calibration of the W/WF gap offset; the pipe-drain cause of the window
  (the age-corrected arithmetic is post hoc); cross-launch isolation with a design that can fail (no commit + wait ending the fill launch)
  [A:E0591 sm_100a@B200] (§6.1–6.4).
- B buffers: pipe order of foreign MMAs issued < ≈ 15 cy apart from different SMSPs (kept at a 9-cy offset, invalidated at 15 cy)
  [A:E0591 sm_100a@B200]; ownership isolated from invalidation; a guard-false MMA without its own commit plus an empty-step control,
  guard-false vs BUFFER2/3, cross-warp B at M32/M64; what clears B buffers across launches (launch reset vs dealloc vs idle decay:
  fill → delayed lastuse, fill → dealloc → alloc, exit without dealloc); cross-session item order; non-`.ws` B-collector traps beyond
  UTCHMMA kind::f16 SS M128 N64 BUFFER0, and TS `.ws` BUFFERn beyond kind::f16 M128 N64 (§6.1–6.4).
- Costs: split of E0590 §3.7's guard-false pair cost (43 + N/2 [A:E0590 sm_100a@B200]) into eviction vs occupancy (back-to-back
  guard-false plain MMAs, the B ladders, `.ws` M32); why 2·r1 ≠ allF + allR (+3 at M128/M64 N64, +10 at M64 N128/256, −1/+4/+6 at M32
  N64/128/256) [A:E0591 sm_100a@B200]; exact period-3/5 bodies (15- or 30-MMA); value evidence that the shift operand acts in the mt
  kernel; STS-only vs fence-only cost of the in-window rewrite and why it waits on queued MMAs (§6.1, §6.5, §6.7).
- Block-scaled A_KEEP by value with non-uniform A/SFA (an A_KEEP edit of the x_blockscale semantic kernels); block-scaled TS N8 in the
  same run; M64; 2+ issuers; block-scaled B collectors (no block-scaled `.ws` form built) (§6.6).
- FENCE.VIEW.ASYNC.S: its remaining PTX sources, whether the `MEMBAR.ALL.CTA` ptxas emits is ever needed, FENCE b72 = 1 / b73 = 0 (§6.7).

**TMEM ordering, UR lifetime, UTCCP alongside MMA, TMEM maps**
- UTCCP → D race: 2-CTA forms (not built); distance ladders beyond d = 1; UTCHMMA.WS TS at N8/N16 with a ladder, to separate a timing
  window (the `.WS` MMA completes ≈ 35 cy later) from an ordering guarantee (§7.2).
- UTCCP → FENCE.VIEW.ASYNC.T → LDTM: the fence-waiting LDTM.x1 at the copy destination read the pre-copy value in 22/22 cells at one
  distance [A:E0591 sm_100a@B200]; no ladder; not assessed by the package review (§7.2).
- STTM → MMA: other STTM shapes (x32/x128, 16x*), other TS kinds, warps 1–3 and cross-warp, STTM → D with ≥ 8 queued and on SS, a waited
  fence with deeper queues; whether ptxas makes the MMA wait the `wait::st` fence in compiled PTX (§7.1).
- Law Y: d = 7 (the D/idesc threshold is bracketed in (6, 8] cy [A:E0591 sm_100a@B200]); a busy pipe and larger N; UTCQMMA/UTCOMMA
  operands, SF and sparse-metadata URs, UTCSHIFT; a commit with an outstanding MMA (`w_bar_mma` never built); > 2 reps near thresholds;
  the unexplained extra cycle in the STTM-data series (§7.3).
- Law M: larger STTMs and more distances; a positive control showing a stale LDTM is observable; a no-wait, no-fence STTM → LDTM (`nf`
  aliased the LDTM destination with the STTM source) (§7.4).
- UTCCP + MMA: the mechanism of the SS delay behind 128x256b copies (shared smem-read throughput vs an address-independent rule; needs an
  into-D control in the same launch); whether 1:1 alternation is an arbiter rule (unequal ratios, 3–4 issuing warps, 128x128b copies, an
  mbarrier ring); an out-of-sample test of the post-hoc max(T_mma, T_cp + N/4) and the origin of its N/4 term; the +64 cy at TS N64/N256
  after 4 × 128x256b copies [A:E0591 sm_100a@B200] (§7.5).
- Fresh-A supply: hand-off ordering at N ≥ 16 and in h1/h2 with a fresh prefill per row (only 1 of 90 rows discriminated); other paths
  (128x128b ×2, STTM-written A, A reused across N tiles); SS vs TS + UTCCP at matched N16/32/128 in one launch (§7.5).
- TMEM maps: ST/EXPAND at column 1 for 16x128b.x2 and the x1 PACK forms of 16x64b/16x128b/16x256b (4 probes); d64/d128 PACK at column 2;
  odd columns other than 1 and lane offsets other than +8/+16; PACK/EXPAND at .x4 and wider; 16dp128bit.x128 and 16dp256bit.x64/x128
  (§7.6; §9.3).

**B300 (sm_103a)**
- §1–§7 ran on B200 only (§3.2's desync audit read E0590's B300 raw): every fact there, Law Y and the §5 runtime-input edges included, is
  tier D on sm_103a.
- cg2 K=96: random-data semantics at M=256 (element map, A/B half per CTA, SF tile); a non-aliased SS descriptor (SBO ≥ 384); a failing
  control for the sentinel half of the two-rank gate; SS at N < 64 other than N32, TS M=128 at N other than 64/256 (legality
  extrapolated); the cause of the +20 cy cg2 SS K=96 penalty [A:E0591 sm_103a@B300] vs the 1-CTA +18 (mxf4; nvf4 N ≤ 128) or +22
  (nvf4 N192/256) [A:E0590 sm_103a@B300] (§8.1).
- 1-CTA K=96: the source of the +18/+22 cy SS penalty [A:E0590 sm_103a@B300] (the direct test, single-MMA latency under A_KEEP, needs an
  mm2_103 variant that times its first MMA); the B-term coefficient under A_KEEP (bounded ≤ N/2; needs M=256 cg2 or another way below
  the N/2 ceiling); SBO 384 with non-uniform data, chunk-2 placement for g ≠ 15, and the mm2 (A_KEEP) and cg2 K=96 timings with
  SBO ≥ 384 (§8.4).
- Per-issuer D for issuers 2–3 on B300 (sentinel collision; rerun with a distinct sentinel; the A_KEEP unwritten-column control is also
  non-distinguishing) (§8.4, §3.8).
- SF addressing beyond nvf4 K=96 M128 N64 SS block 0: mxf4/mxf8, TS, K=64, second-tile blocks (s ≥ 4) from a 2-mod-4 base, odd SFA
  columns other than 383; the SF lane map (all windows were lane-uniform); SFB blocks 1–2; the O rule for SFA and at M ≠ 128 (§8.3).
- UTCIMMA on sm_103a: the TS form, other idescs, opcode-vs-idesc cross-controls (unedited word + s8 idesc, edited word + bf16 idesc, the
  edited cubin on B200); bit-11 UTCQMMA words: the trap cause, and bit 11 with kind 11 on an H word (§8.5).
- Forms not run on B300: hws_ts, qws_ss, iws_ss, qs_ts (a ksb103 rebuild; qs_ts also needs the bits 72–73 repair). Same-day B200 controls
  for the p15 cg2 cells and the p16 small-N, sparse-WS and trap cells. A stronger CORE 2 value gate: non-uniform fills, D cleared between
  cfgs, full columns (bf16 → f16 and e4m3 → e5m2 pairs are blind to short writes) (§8.2).
- SM clock under load: windows longer than 2 ms (does the B200 ramp settle?), more B200 boards, FP4/K=96 and other load shapes and duty
  cycles; the sustained B300/B200 wall-time ratio (candidates 1.047 / 1.033 / 1.034) [A:E0591 sm_103a@B300] [A:E0591 sm_100a@B200]
  (§8.6).
- TMEM store fields that differ reproducibly (x1 nw16 st_lat, x32 nw16 st_lat, x32 nw16 st cy/op): a control-field-matched binary pair to
  separate silicon from build, a third B200 board, independent-session repeats; board vs run-to-run variance of the x1 nw16 load fields
  (ld_lat 29 in E0590's run [A:E0590 sm_103a@B300] vs 31 in the 6 E0591 runs; ld cy/op 5.5 ×4 / 5.75 ×3 over the 7 B300 runs
  [A:E0591 sm_103a@B300]) (§8.7).

**Instruments, harness, record hygiene**
- Timing-kernel value gate: D is never reset between cells (427 of 1,621 p02 passes were carry-over, 421 non-diagnostic
  [A:E0591 sm_100a@B200]); a sentinel reset, or excluding carry-over cells, is needed before any "value-exact" claim from it.
  Uniform-fill gates (2-CTA, multi-issuer, B300 CORE 2) check MMA counts (2-CTA: and the footprint; multi-issuer: which issuer wrote, at
  columns 0 and N−1), not operand or row mapping (§1, §2.2, §3.1, §8.2).
- Full-footprint unique-value gate not yet run for e2m3/e3m2, for sparse and `.ws` forms at N%16 == 8, or at cta_group::2 beyond the
  bf16 tag cells of §5.1 (whose stray gate is vacuous at M=256) (§1.1, §5.0).
- Stale-D re-check of grouped `gen/` timing cells covers 2 cells only (§1.1).
- Trap provenance: trapped items echo no input hash and no cubin sha, and without salvage no gpu uuid, so a trapped cell's N, binary and
  board rest on plan files; `x_p03_ws` b0 item 1 rests on a reconstructed plan (§2).
- Toolchain: whether per-leaf `__syncwarp()` causes REFUSED_MATCH `multi_entry_region` (not isolated); whether pinned tcgen05 rows build at
  a shallower `--sched-min-tier` (§7.8).
- Record hygiene: no local copy of the tc5x_p14_cp_mma_maps_1 patched cubin (sha 9e6986f8…); the p14 review's re-derivation scripts
  (`pairs.py`, `laws.py`, `recheck_mv_cm.py`) are not in `x_p14_cp_mma_maps/`; the §7.8 toolchain gotchas are not yet in `tools/HARNESS.md`
  (§7.9).

### 9.2 Triage OVERFLOW items not taken up

All 37 OVERFLOW items of `triage_final.json` (`gN[i]` = group N, `items[i]`) stayed queued: the 16 packages cover exactly the 39 CORE
items. Where a package touched one in passing, the last column says so.

| id | item | touched in E0591 |
|---|---|---|
| g1[7] | Latency probes needing one build (lat4 rebuild): LDTM-issue frame via a CS2R right before the LDTM (removes the +14-cy poll frame); `.ws` M32 column-write law and `.ws` M64 TS slope; residual q_ss −1/−3 and h_ts −3 offsets; block-scaled TS column-0 shift with N; the tm−t0 == 2 filter that drops ≈ 49 % of TS / block-scaled SS samples | — |
| g1[8] | MMA issue cost without back-pressure (E0544's "21 cy"): CPU recovery from `gen/raw_*.json` R[48..55] first, else unrolled 1–4 MMAs into an empty queue | §3.5 decodes only the rolled-loop issue (first iteration = static stalls) |
| g2[4] | Steady-state concurrent cta_group::1 + ::2 streams; hangs vs the cluster-barrier desync; peer-SM pipe occupancy during a 2-CTA stream (the 2-CTA MAC/cy/SM assumes both pipes busy) | — |
| g2[5] | One-way commit → peer latency from %globaltimer (≥ 2000 dithered reps, symmetric-exchange skew check) | §3.6: round-trip bound only; §8.1: B300 rank 1 within ±3 cy of rank 0 assuming min-RTT/2 |
| g2[6] | The two changes behind the 719 fix (lane-0 arrive vs `__syncwarp`); PTX remote-arrive latency without pending global stores | — |
| g2[7] | Clusters wider than 2: cta_group::1 and ::2 MMAs in 4-CTA clusters (legality, rate, gate) | — |
| g2[8] | Commit and ELECT-envelope prior claims: E0038 law 3 (1 vs 32 arrivals), ELECT wrapper cost, commit loop 61.75 cy / ≈ 200-cy drain, E0544 commit window and column-0 frame, E0539/E0552/E0553 envelopes and gate gaps, RE-015 | — |
| g2[9] | Refill and pipeline prior laws of E0549–E0554 (490 cy/tile, re-init ≈ 100 cy, S=2 vs S=3, 22.9-cy marginal tile, probe 15–19 cy, fresh A free, LDG prefetch, tokens 7.09×, 2-buffer hang, bursts 9·n + 26–30) | §7.1 settles only "STTM-staged A needs no fence" (REFUTED for ≥ 3 queued STTMs) |
| g2[10] | The x_alloc commit run that timed out at 15 s in all 3 cells (tc5x_alloc_8 patch 1) | — |
| g3[5] | Edge numerics: sign of a zero F16 result; subnormal f16 C; C below the anchor for e5m2/e3m4/e2m3/e3m2; +inf vs FLT_MAX via C near FLT_MAX; negative overflow in block-scaled kinds | §4.3: f8 overflow under F16 accumulation gives ±inf; no F16 zero occurred |
| g3[6] | e5m2 codes 0xfd/0xff as A and B; the 18 dense ordered A ≠ B format pairs | — |
| g3[7] | X ≥ −133 clamp: grid floor vs implicit anchor vs flush below 2^−158; block-scaled kinds | §4.3: never binds in 47/47 dumps |
| g3[8] | LAW-O/LAW-Q gaps: SF column offsets +34/+48 with a non-periodic code; TS SF lane law and 2X/4X block-to-byte order; forced vs stale zero past the allocation; block-scaled D element map with non-uniform fills | §1.1: mxf8 D map exact with unique values, fp4 rows tagged mod 4 only; §5.2: cg1 o2_ts and cg2 M=256 block-scaled D maps exact with random data (SF = 1.0) |
| g3[9] | Float-law scope for `.ws`, sparse 2:4 (incl. c_format 0) and cta_group::2, scored a priori on existing dumps | p09 produced cg2 and sparse dumps; not scored with the float law |
| g3[10] | fp4 order at block granularity and the K order inside a UTCOMMA row (per-block SF, sparse metadata indices) | — |
| g4[5] | Replicate a sample of topic-dir semantics (desc2, sparse, masks, blockscale, scaled) on other boards, bit for bit | — |
| g5[6] | Masks: lane/zero-column masks on `.sp` (incl. block-scaled); 2-CTA lane-mask throughput; other lane-mask base URs; zero-column bits 36–38; sc_i start count; `.ws` column-shift cost law s = 1..32; masked timing with the gate on | — |
| g5[7] | scale_d immediate: 2-CTA tf32 and s ≠ 1; 2-CTA single latency; scaled −0 / negative-NaN; `.WS` 715 dependence; block-scaled imm with non-uniform SF; random data for f16/tf32/M64; RZ for negative sums; KernelScope immediates 0x2..0xe | — |
| g5[8] | `.ASHIFT`: TS M128 N8/24/40; nonzero lane base; f16/e5m2/e2m3/e3m2/e2m1/u8; mxf8/mxf4 with an SF dump; non-periodic fp4 rows; `.WS` TS trap control; UTCOMMA.ASHIFT spellings; cost law max(12, 8+N/4, N/2) out of sample; cost under LDTM/STTM; ordering at ladder rate; sparse | — |
| g6[5] | Compiled-PTX tcgen05.cp → tcgen05.mma into the copied D (does ptxas insert a wait?); cause of E0548's compiled-PTX refill failure | — |
| g6[6] | UTCCP: 4x256b rate with 2–4 warps; small-shape latency via a timestamped LDTM poll; overflow with a smaller allocation; lane bits on 64x128b_01_23, lane%32 trap on 64x128b_02_13; u4 decompression K order; "source past 96 KiB → 700" isolation; column 3 on other shapes; value check of the 4x256b ladder | — |
| g6[7] | UTCSHIFT 12 cy/shift: pipe interval vs unit-wide serialization; peer-completion bound of UTCCP.2CTA / UTCSHIFT.2CTA | — |
| g6[8] | UR forwarding: UTCOMMA, UTCBAR, UTCSHIFT consumers; rl_ldtm rerun with a committed script; the 18 series on ≥ 2 boards | the rl_ldtm producer is recovered (`e0590_producers/gen/run_rl_ldtm_edit2.py`), not re-run |
| g6[9] | TMEM throughput: 16dp32bit forms; above-ceiling v2 cells by the window-marginal method; v2 sweep on another board with a value check | — |
| g6[10] | TMEM contention: the 6 small-op STTM cells off the per-SP law; cross-SP ST at x1 k ≥ 3; LD/ST split inside one SP; k = 8 register sets vs scoreboard sharing | — |
| g6[11] | Release time of FENCE.VIEW.ASYNC.T after an STTM | §7.4: x1 STTM → fence → LDTM with every LDTM wait cleared reads fresh at ≈ 3 cy (2 cells) |
| g6[12] | Allocator: UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN timing; FSA throughput; per-n trap isolation n ∈ {3,5,6,7,17,32}; failed-FSA destination UR; next CTA after an exit with TMEM allocated; cg2 under the relinquish gate; E0038 law 1; first- vs best-fit; URZ dealloc timing | — |
| g6[13] | sm_100a encoding on silicon by binary edit (UTCCP .INVALID1/7/3, ??? tokens, UTCSHIFT immediate, UTCBAR [32:40)/.WAKEUP/.A0TX/.FLUSH, LDTM/STTM ignored fields, scoreboard values, FENCE b72/b73, UVIRTCOUNT ops, UTCATOMSWS.CAS) and nvdisasm-only words (4 `<missing>` words, opcodes 0x1e4/0x1e5, [24:32) pair index, 16dp128bit.x128 / 16dp256bit.x64/x128, the PTX source of FENCE.VIEW.ASYNC.S) | §6.7: ptxas lowers `fence.proxy.async.shared::cta` to MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S (one source of several) |
| g6[14] | Smem/SM-resource contention: UTCCP and SS MMA rates under LDS/STS streams (the 128 B/cy smem-read inference); FFMA/LDS side streams on the MMA ladder; tcgen05 vs HMMA tensor-port contention | — |
| g6[15] | TS refill pipeline (A staged by STTM or UTCCP, fence/commit wait, TS MMA) as a per-tile cost law | §7.5 measured the UTCCP path at N8–256: 66–128 cy per tile, 116.25–190 cy with commit + wait before each MMA [A:E0591 sm_100a@B200]; STTM path and a cost law open |
| g7[7] | sm_103a toolchain hazards: `.4X` spelling refusal and `tmem[UV2]` binder refusal (keep logs); cause of E0576's UTCOMMA.BLOCK16 715 | — |
| g7[8] | K=96 variants: scale_input_d, disable-output-lane, `.A_KEEP`-only, B_KEEP; binary-edited UTCOMMA.WS; sparse × K=96 beyond M128 N64 with metadata off SFA; block-scaled M64 beyond SS N64; a K=96 PTX spelling | — |
| g7[9] | Non-MMA units on B300: UTCCP shapes, UTCSHIFT, UTCBAR modes, allocator timings, TMEM shapes beyond 32x32b and per-SP ladders, R2UR/UIADD3/UMOV forwarding, 2-CTA grid beyond 15 cells, multi-issuer/collectors, scale_d/`.ASHIFT`/mask spot checks | — |
| g7[10] | §2/§4 laws spot-checked on sm_103a (descriptors, idesc, TMEM addressing, metadata, SF, float law) | §8.3: K=96 FP4 full footprint with LBO 128/SBO 512, SF tile offset and alignment only |
| g7[11] | Sub-poll LDTM visibility, K=96 vs K=64, B300 vs B200 (lat4 build for sm_103a) | — |
| g7[12] | sm_103a LDTM.STAT (tcgen05.ld with reduction): PTX spelling, [64:72) field, value and timing | — |
| g7[13] | sm_103a encoding coverage (single-bit flips of LDTM/STTM/UTCCP/UTCBAR, more MMA bases); ptxas sm_103a R2UR → consumer distances; audit of the forced B300 forwarding build's wait masks (no GPU) | — |

### 9.3 Not measurable (triage), with E0591's bearing

| item | reason |
|---|---|
| LDTM issue → sample offset, hence the true TMEM-write time of each D column and the commit → last-column gap | Not identifiable: every observable is (writer time) − (reader sample offset) for some writer/reader pair, leaving one common shift. Best possible is 0 ≤ offset ≤ the LDTM latency (11 cy at x1 [A:E0590 sm_100a@B200]); only the 14-cy poll frame is removable (g1[7]) |
| Per-SP vs per-lane-quadrant TMEM datapath | Warp w can address only lane quadrant w%4 with LDTM/STTM, so sub-partition and quadrant are one variable in every buildable experiment |
| Cause of the ≈ 1 op/cy/SP small-op TMEM floor (TMEM pipe vs the SP's 1 instr/cy issue) | Every LDTM/STTM is an SP-issued instruction at ≤ 1 instr/cy and nothing else issues TMEM LD/ST, so a TMEM limit ≥ 1 op/cy can never be exposed |
| One-way cross-SM latency without a common clock (rank 0 → 1 vs 1 → 0, absolute commit → peer and peer-CTA completion) | SR_CLOCKLO is per SM and unsynchronised (offset estimates −51…+486 cy [A:E0590 sm_100a@B200]): only round trips and bounds. %globaltimer averaging (g2[5]) works only if globaltimer has no cross-SM skew, which a symmetric exchange can check but not prove. E0591: bound ≤ 383–384 cy (§3.6) [A:E0591 sm_100a@B200] |
| Residual mechanisms: (1) 2-CTA 3-MMA cycle and M128 N112/128 shortfall; (2) cg2 SS excess over the per-CTA smem law; (3) the slow SM16–31 pairs; (4) why tf32 / mode-1 MN-major contribute nothing; (5) why SS MMAs wait for UTCCP while TS accumulators race; (6) why the A-reuse window ends | Need NVIDIA design internals; KernelBox exposes cycles, traps and values only. E0591 narrowed (3): not visible in 1-CTA bf16 TS N16 on the same SMs, "2-CTA-only" UNSUPPORTED (§2.3); (4): D is written, A·B contributes exactly 0 (§4.1); (5): SS waits behind 128x256b copies into a disjoint region, unit-wide ordering REFUTED 4/24 (§7.5); (6): the window grows with queued work (§6.3) [A:E0591 sm_100a@B200]; and "the K=96 +18 cy SS penalty is the A fetch" is REFUTED by inference only (§8.4) [A:E0591 sm_103a@B300] |
| NCU-declared peaks (tensor 0.5 / tc 1 / tmem 4 per SM per cy, E0576) | KernelBox gives no profiler or NCU counter access; only the measured cycle equivalents exist |
| Behaviour at locked, fixed or different SM clocks; R5's own clocks | No clock control in the tooling; R5's run cannot be revisited. All results are SM-cycle counts. E0591 measured the in-kernel clock idle and under MMA load (§8.6) |
| Driver and CUDA/nvcc/ptxas versions behind the runs and builds | No GPU measurement can reveal them. E0591 settled ptxas on CPU from `.note.nv.tkinfo` (CUDA 13.4, V13.4.92, build compiler.38855100_0; `toolchain.json`); the driver stays unknown |
| Width of the mxf4nvf4 idesc M field (5-bit M>>4 vs 2-bit (M>>7)<<27) | Measurable only if a bit-24/25/26 cell runs. E0591's cells (nvf4 bit 24 and bit 26, mxf4 bit 24, plus a dense bf16 bit-24 control) all trapped 715 (§1.8) [A:E0591 sm_100a@B200], and at the only legal block-scaled M (128 at cg1, 256 at cg2) both readings give the same bits, so no legality-only cell can separate them |
| fp4 element order inside one scale block or one sparse 4-group | A dot product is unchanged by a permutation applied to both A and B, which share the packing; block-level and 4-group order are measurable (g3[10]) |
| Running 16dp128bit.x128, 16dp256bit.x64, 16dp256bit.x128 LDTM/STTM | They need 256, 256 and 512 registers per thread, above the 255 limit; their decoding is measurable with nvdisasm (g6[13]) |
| `.WS` vs M-illegality for UTCHMMA.2CTA.WS at M32/M64 | cta_group::2 traps 715 at M32/M64 with bit 83 cleared too, so no cell can attribute the trap to `.WS` there; at M128/M256 the bit-83 control already isolates `.WS` |
| Historical attributions without surviving inputs (mm2 pre-fix WorkerTimeout; E0038's idesc typo; E0390's ld 1.75 cy/op and B300 window ladders; R5's 2-CTA kernel and +22 %; "prediction written before the run" and "donor103 failed for capacity only"; the overwritten `tmem[UV2]` log; E0544's fmt_rate bf16 mismatch) | No differing code version is committed, E0390/E0038 have no inputs, R5's kernel is not in the repo, and the rest ask about past intent or lost logs; E0544's mismatch is CPU re-analysis only |
| Record-maintenance items of E0590 (README/HARNESS text fixes, the stale dedup gotcha and E0580 path, H-M3's 14 per-CTA-median rates, reviewer-only ‡ numbers, uncommitted producers, sha256-only raws) | Not measurements. Done on CPU in this round: `maint_e0590/erratum_maint.md` (merged into E0590's ERRATUM), `review_num2/`, `e0590_producers/`, `e0590_pinned/` |
| Whether the UTCCP → TS-accumulator race contradicts the PTX ISA's "implicitly pipelined" cp → mma pair | A documentation question; what compiled PTX does is measurable (g6[5]) |
