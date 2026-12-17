## x_sparse: sparse tcgen05 MMA semantics on B200 (E0580 extension), after review

**Status.** About 75 minutes of wall-clock. All five questions are answered on silicon. There are 44 verdicts in `verdicts.json`: 43 CONFIRMED, plus 1 NOT-EVALUATED that was later superseded.
- No error string in the pickles is anything but 715 or 716, and no log shows a timeout.
- Every trap is listed below with its error code.

**Review note.** A reviewer re-derived every semantics claim below on CPU from the raw `.pkl` dumps.
- The reviewer's model is independent of the agent's code. It decodes operands from the actual smem/TMEM image bytes, reads metadata by the stated law and does a gather-GEMM.
- Every SS, TS, .ws, 2CTA, selector, swizzle, MN-major and scale-factor dump matched bit-exactly with 0 stray writes.
- Alternative laws fail with large mismatch counts, so the experiments can tell the laws apart.
- Exception: the expGATE throughput-instrument numbers. Their raw per-lane data was not saved.

### Method
- **Instrument.** `tc5_sem` (patch 2), kernels `sem_<form>`. The library is `sp_lib.py`, with `semrun.py` choosing the cubin per form.
- **Design.**
  - A is the compressed operand: K/2 per row, with power-of-two (or all-ones) values that encode the compressed position j.
  - B is one-hot over the logical K: `B[n,k] = 1` iff `k == n`.
  - Metadata comes from a TMEM image; TMEM column 256+c is image column c. `meta_rel` is the 4th operand, `tmem[UDV2.x]`.
- **Lane identification.** `exp_l3.py` (reference, lane-digit and single-nibble runs) together with `check3.py`.
- **Prediction tests.** `exp_val*.py`: random data, random valid codes placed by the law, and garbage in every other metadata bit. The output is compared bit-exactly against a numpy gather-GEMM.
- **New artifacts.**
  - `tc5x_sparse_1`, patch 2, sha 39d0f3de…: `sem_i_ts`, `sem_qws_ss`, `sem_iws_ss`, `sem_hws_ts`.
  - `tc5x_sparse_2`, patch 1, sha 4f94b4a7…: `sem2c_h_ss`, `sem2c_q_ss` (cta_group::2).

### Q1. Metadata format
**Nibble code** (`expA_*.json`, all 16 codes × 8 kinds, exact):
- There is one 4-bit nibble per K-group.
- The first kept item takes `idx0 = min(bits[1:0], 2)`. The second takes `idx1 = max(bits[3:2], 1)`.
- Which compressed positions feed group g depends on the kind:

| kind | compressed j feeding group g |
|---|---|
| 2:4 kinds | j = 2g and 2g+1 |
| tf32 | j = g |
| fp4 | j = 4g..4g+3 |

| kind | group (logical K) | index unit | sparsity | K per MMA (A holds K/2) |
|---|---|---|---|---|
| f16, bf16 | 4 | element | 2:4 | 32 |
| tf32 | 2 elements = 4 halves | 16-bit half (valid codes 0x4 = el0, 0xE = el1; also 0x0 and 0xF) | 1:2 | 16 |
| f8f6f4 types (e4m3, e5m2, e2m1/e2m3/e3m2 in the chunk16 container), i8 (u8/s8), mxf8 | 4 | element, not pairs | 2:4 | 64 |
| mxf4, nvf4 | 8 | pair of fp4 | 4:8 pair-wise | 128 |

- **tf32 half-index model.** The hardware uses `tf32trunc((H[idx1]<<16) | H[idx0])` with H = [lo(el0), hi(el0), lo(el1), hi(el1)]. This is bit-exact for 16/16 codes.
  - Two experiments are needed together.
    - `expTF.json` separates the low halves. Its B pair shares the same high half, so it cannot separate half 1 from half 3.
    - `expA` (one-hot B) separates half 1 from half 3.
- **Sub-byte f8f6f4 types follow the 8-bit law** (`expVAL2.json`, 8/8 exact).

**TMEM layout** (sel = idesc[1:0]):

| kind group | shape | (row m, group g) → column, lane, nibble | source |
|---|---|---|---|
| 16-bit (f16, bf16, tf32) | M=128 | column meta+sel; lane `(m&~15) \| (m&7) \| ((g/4)<<3)`; nibble `4·((m>>3)&1) + g%4` | expL2, expL3, expB, expVAL (exact) |
| 8-bit and fp4 | M=128 | column meta + g/8; lane m; nibble g%8 | expB, expL3, expVAL |
| 16-bit | M=64 | same law on the D-lane dl = (m/16)·32 + m%16 (lanes 16–31 of each quadrant unused) | expL3, expVAL |
| 8-bit | M=64 | lane dl, column g/8, nibble g%8 | expL3, expVAL, expVAL2 |
| .ws, M=32/64/128 (nb = 4/2/1) | — | lane block b computes D columns [b·N/nb, (b+1)·N/nb) and reads its own copy at lane M·b + (16-bit law on m, or m for 8-bit). Replication is required. | expL3 ws, expVAL3, expVAL4 (e) |
| cta_group::2, M=256 | — | each CTA uses the M=128 law on m%128 in its own TMEM | exp2C |
| cta_group::2, M=128 | — | each CTA uses the M=64 law on m%64 | exp2C2 |

**How to build a 16-bit metadata column** (M=128):
- `word(L) = (W[L&~8] >> 16h & 0xffff) | (W[L|8] >> 16h & 0xffff) << 16`, with h = (L>>3)&1.
- For M=64, apply the same formula on the D-lane.

**Metadata address.**
- Column 257 gives CUDA_ERROR_MISALIGNED_ADDRESS (716) for bf16 and e4m3. This was 2 launches of 8 cfgs per kind, and no other odd column was tested.
- Column 258 is used exactly.
- The lane field 32<<16 is ignored at M=128.

**End-to-end prediction** (`expVAL.json`):
- 36/36 cells exact: 389,120 values, 0 mismatches, 0 stray writes in TMEM columns 0–255.
- Coverage:
  - 8 kinds at M=128.
  - bf16, tf32, e4m3 and u8 at M=64.
  - Selector 1 for bf16, f16 and tf32 at M=128 and M=64.
  - TS for 5 kinds.
  - N=256 for bf16, e4m3 and nvf4.
- Also exact:
  - `expVAL4.json`: e5m2, s8, 8-bit .ws, and 2 accumulating MMAs (= 2×ref).
  - `expSWZ.json`: 128B swizzle.
  - `expMN.json`: MN-major.

### Q2. Sparsity selector idesc[1:0]
- **16-bit kinds:**
  - Selector 1 reads column meta+1 with the identical law. This holds at M=128 and M=64, with .ws (`expVAL4` c) and with cta_group::2 (`exp2C3`).
  - Selector 2 or 3 gives 715 (bf16/f16/tf32, M=128 and M=64).
- **8-bit and fp4 kinds (e4m3, u8, mxf8, mxf4, nvf4):**
  - Only selector 0 is legal; 1, 2 and 3 give 715. This is from `expSEL.json`: 52 isolated cells, with the block-scaled kinds at M=128 only.
  - With cta_group::2, only e4m3 sp_id2=1 at M=256 was tested (715).
- **Hypothesis, not tested.** The even-column requirement and the 8-bit column pair might explain the selector legality.

### Q3. Invalid metadata
- No code traps, and no code is zeroed by the hardware. All 128 sparse cells ran (16 codes × 8 kinds), plus 8 dense controls.
- Instead, idx0 is clamped to at most 2 and idx1 to at least 1.
  - Repeated indices (codes 1, 5, a, b) gather the same B element for both A elements.
  - (2,1) is used as given.
- The clamp model also exactly predicts results with random garbage codes (`expVAL3` bf16 q0only, `exp2C` cta0only).
- **tf32** splices halves. For example, code 8 gives lo(el0) | lo(el1)<<16.

### Q4. Throughput-probe value gate (tf32, bad = 18944 = 128 × 148)
- **Cause.** `sw_sp.py` placed the metadata at TMEM column 448 (fill_a = 0x3f800000).
  - Rows with (m/8) odd read the upper nibbles 0, 8, f, 3.
  - Code 8 = halves (0,2), which is 0 for tf32 1.0 data. It feeds groups g and g+4, so D = 6, not 8, per MMA.
- **Reproduction in the semantics instrument** (`expT.json`, raw-verified):
  - Value counts are {6: 4096, 8: 4096}.
  - The rows holding 6 are exactly the rows with (m/8) odd.
  - In the single-nibble probes, nibbles 0–3 hit the even row-octets and nibbles 4–7 hit the odd ones.
  - The bf16 control gives 16.0 everywhere.
- **Throughput instrument** (`expGATE.json`, summary only, because the raw results were not saved): meta 448 gives bad 128/CTA, with 8670 = 6×1445 against 11560 = 8×1445.
- **Fix: meta_rel = 256** gives bad 0.
  - expGATE shows this at M=128 and M=64.
  - The later sweep in gen/ (`res_sp_ss.json` and `res_sp_ts.json`, run after `sw_sp.py` was set to META=256) independently shows tf32 bad = 0 at every M and N.
- **Caveat about column 256.** It holds code 0 only for unscaled kinds (fill_sf = 0).
  - For mxf8/mxf4 it holds 0x7f7f7f7f (codes f/7); for nvf4 it holds 0x38383838 (codes 8/3).
  - It is also the SFA column in that cfg.
  - The gate still passes only because uniform fills make D independent of the indices.
- **Exactly-safe tf32 nibbles:** 0x0, 0x4, 0xE, 0xF.

### Q5. Layouts

**D layout**
- Sparse M=64 has the dense M=64 D layout (`expTS`, `expWS`).
- Sparse .ws equals dense .ws for bf16 (`expWS`), e4m3 qws and u8 iws (`expX1`, 12/12):
  - M=32 → lane 32·(n div N/4) + m, column n mod N/4.
  - M=64 → lane 64·(n div N/2) + m, column n mod N/2.

**cta_group::2**
- CTA r holds A rows [rM/2, (r+1)M/2) and B rows [rN/2, (r+1)N/2).
- At M=256, D row m is in CTA m/128, lane m%128 (dense = sparse).
- At M=128, sparse differs from dense:
  - Dense: lane 64·(n div N/2) + m%64, column n mod N/2.
  - Sparse: lane ((m%64)/16)·32 + (m%64)%16, column n.

**A operand**
- **SS:** 32 B per MMA for every kind. It follows the dense K-major law (tested LBO 128 / SBO 256).
  - With 128B swizzle, A advances +32 B per K-block and B advances +64 B.
  - MN-major follows the dense MN-major law with K → K/2.
- **TS:** A sits at the D-lane in 8 consecutive columns, little-endian.
  - Tested for bf16, tf32, e4m3, mxf8, nvf4 and u8.
  - M=64 TS was tested for bf16/tf32/e4m3/u8.
- **.ws TS:** each lane block reads its own copy of A at lane M·b + m, so A must be replicated in every block.
  - Garbage-copy fingerprinting confirms the own-copy behaviour.
  - Dense needs the same (`expX2`), so this is a .ws-TS property.

### Extra: block-scale factors under sparsity
These are from `expSF2`, M=128, N=128. All 54 runs (884,736 cells) are exact, and the checked subset is 102,400/102,400.
- The layout and the number of scales per MMA are the same as dense: 1X for mxf8, 2X for mxf4, 4X for nvf4.
- Each scale covers twice the logical K.
  - **SFA:** lane m, column sfa + m/32, byte j/B, where j is the compressed position and B = 32 (mx) or 16 (nv).
  - **SFB:** lane 32·(m/32) + n%32, column sfb + n/32, byte k/(2B).
- An alternative that uses logical-k blocks fails.

### Traps and error codes (each from isolated items unless noted)
| case | error | source |
|---|---|---|
| sp_id2 = 2/3 (16-bit kinds); sp_id2 ≥ 1 (8-bit/fp4 kinds); e4m3 sp_id2=1 with .2CTA at M=256 | CUDA_ERROR_ILLEGAL_INSTRUCTION (715) | `expSEL.json` (52 cells), `exp2C3.json` |
| metadata at TMEM column 257 (the only odd column tested; 8 cfgs per item) | CUDA_ERROR_MISALIGNED_ADDRESS (716) | `expL3ref_*_m257_*.pkl` |
| block-scaled sparse at M=64 (mxf8, mxf4, nvf4) | 715 | `expVAL4.json` (a) |

### Harness gotchas
- **Mixed items fail together.** In `coll1.log`, 4 tf32 selector-1 expB cells (B c7 n4–n7) failed only because they shared an item with trapping sp_id2=2 cells. Keep risky cells one per item.
- **`gen_sem.py` cannot be exec'd as-is**, because of its self-rewriting `.replace`. `gen_sem2c.py` uses `rindex` instead.
- **A lost `propose_version` reply** can still create the kernel. Use the explicit `inline_sass` patch (patch 2 here).
- **`exp_l3.py`** needed a guard for fewer than 2 distinct signatures; it is now fixed.
- **Save the `results` of every raw batch.** `exp_gate.py` stripped them.

### Open items
- Block-scaled sparse with cta_group::2: NOT-EVALUATED.
- mxf4 TS (o2_ts): NOT-EVALUATED.
- cta_group::2 for u8, tf32 and f16, and selector 2/3 with .2CTA: NOT-EVALUATED.
- .ws with N=256: NOT-EVALUATED.
- 8-bit .ws TS: NOT-EVALUATED.
- Other odd metadata columns, and selector 1 with an offset metadata column: NOT-EVALUATED.
- Swizzle modes 64B and 32B: NOT-EVALUATED.
- Collector modifiers, .ASHIFT, scale_d, the disable-output-lane UR, and f16-accumulate D packing: NOT-EVALUATED.
- B300 (sm_103a): NOT-EVALUATED.
- **Throughput sweep:** the meta_rel = 256 fix is already in `gen/sw_sp.py`, and the reruns show tf32 bad = 0. For block-scaled kinds, column 256 aliases the SFA column; this is harmless for uniform-fill gates.
- **README:** merge these laws into the E0580 README.
- **Large artifacts:** the 112 raw .pkl dumps total about 794 MB and need LARGE_ARTIFACTS sha256 entries if committed.