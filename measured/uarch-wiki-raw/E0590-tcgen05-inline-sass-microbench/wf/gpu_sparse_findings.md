## x_sparse: sparse tcgen05 MMA semantics on B200 (E0580 extension)

**Status.** About 75 minutes of wall-clock. All five questions are answered on silicon. There are 44 verdicts in `verdicts.json`: 43 CONFIRMED, plus 1 NOT-EVALUATED that was later superseded. No hangs occurred, and every trap is listed below with its error code.

**Note on FINDINGS.md.** The harness refused to let me write a `.md` report file, so this text is the findings write-up. The incremental record that survives a crash is `x_sparse/verdicts.json`. Each entry in it has the claim, the verdict, the source file and cell, and a timestamp.

### Method
- **Instrument.** `tc5_sem` (patch 2), kernels `sem_<form>`. The library is `sp_lib.py`, with `semrun.py` extended to choose the cubin per form.
- **Design.**
  - A is the compressed operand: K/2 per row, with values that are exact powers of two (or all ones) encoding the compressed position j.
  - B is one-hot over the logical K (`B[n,k] = 1` iff `k == n`), so the bits of `D[m,n]` say which j selected logical k = n.
  - Metadata comes from a TMEM image; TMEM column 256+c is image column c. `meta_rel` is the 4th operand, `tmem[UDV2.x]`.
- **Lane identification.** `exp_l3.py`: 16 uniform-code reference runs, then base-b "lane digit" runs plus single-nibble runs. Each (row, group) is mapped to (column, lane, nibble), and `check3.py` checks the result against a formula.
- **Prediction tests.** `exp_val*.py`: random data, random valid codes placed by the law, and every unused metadata bit set to random garbage. The output is compared bit-exactly against a numpy gather-GEMM.
- **New artifacts.**
  - `tc5x_sparse_1`, patch 2, sha 39d0f3de…: `sem_i_ts`, `sem_qws_ss`, `sem_iws_ss`, `sem_hws_ts`. Source: `sem_x1.cu`, from `gen_sem.py`.
  - `tc5x_sparse_2`, patch 1, sha 4f94b4a7…: `sem2c_h_ss` and `sem2c_q_ss`, a cta_group::2 semantics instrument. Source: `gen_sem2c.py` → `sem2c.cu`.

### Q1. Metadata format (per kind)

**Nibble code** (`expA_bf16.json`, `expA_tf32_e4m3_u8_mxf8_mxf4_nvf4_f16.json`, cells `<kind> code 0..f`):
- There is one 4-bit nibble per K-group.
- The first kept element takes `idx0 = min(bits[1:0], 2)`. The second takes `idx1 = max(bits[3:2], 1)`.
- Compressed j = 2g and 2g+1 feed group g.

| kind | group (logical K) | index unit | sparsity | K per MMA (A holds K/2) |
|---|---|---|---|---|
| f16, bf16 | 4 | element | 2:4 | 32 |
| tf32 | 2 elements = 4 halves | **16-bit half** (valid codes 0x4 = el0, 0xE = el1) | 1:2 | 16 |
| e4m3 and other f8f6f4 types, i8 (u8/s8), mxf8 | 4 | **element (byte), not pairs** | 2:4 | 64 |
| mxf4, nvf4 | 8 | **pair** of fp4 | 4:8 pair-wise | 128 |

- **Kinds are element-wise, not pair-wise.** e4m3 code 8 selects k = 4g and 4g+2 (`expA_…json` cell 'e4m3 code 8'). The same holds for u8 and mxf8.
- **tf32 half-index model is bit-exact.** The hardware uses `tf32trunc((H[idx1]<<16) | H[idx0])` with H = [lo(el0), hi(el0), lo(el1), hi(el1)]. 16/16 codes match (`expTF.json`).
- **Sub-byte f8f6f4 types follow the 8-bit law.** e2m1, e2m3, e3m2, and A=e4m3 × B=e2m1 use the dense "chunk16" container: 8/8 cells exact (`expVAL2.json`).

**TMEM layout** (sel = idesc[1:0]):

| kind group | shape | (row m, group g) → column, lane, nibble | source |
|---|---|---|---|
| 16-bit (f16, bf16, tf32) | M=128 | column meta+sel; lane `(m&~15) \| (m&7) \| ((g/4)<<3)`; nibble `4·((m>>3)&1) + g%4` | `expL2_{bf16,tf32}_M128_sp0_m256_h_ss.json` + `anB_*.json`: 1024/1024 (`check_layout.py f16M128`) |
| 8-bit and fp4 (e4m3, u8, mxf8, mxf4, nvf4) | M=128 | column meta + g/8 (64 bits = 2 columns); lane m; nibble g%8 | `expB_{e4m3,u8,mxf4}_M128_sp0_m256.json` (256/256); `expL3_{nvf4,mxf8}_M128_*.json` (2048/2048) |
| 16-bit | M=64 | same law on the D-lane dl = (m/16)·32 + m%16: lane `(dl&~15) \| (m&7) \| ((g/4)<<3)` | `expL3_{bf16,tf32}_M64_*.json`: 512/512 |
| 8-bit | M=64 | lane dl, column g/8, nibble g%8 | `expL3_{e4m3,u8}_M64_*.json`: 1024/1024 |
| .ws, M=32/64/128 (nb = 4/2/1 lane blocks) | — | lane block b computes D columns [b·N/nb, (b+1)·N/nb) and reads its **own copy**: lane (128/nb)·b + (16-bit law on m, or m for 8-bit). Replication is required: with only block 0 filled, the mismatches fall exactly in blocks 1–3 (`expVAL3.json`, q0only) | `expL3_*hws_ss_wsN128*.json`, `expL3_*{qws,iws}_ss_wsN128*.json`: all cells (B shifted into every block) |
| cta_group::2, M=256 | — | each CTA holds its 128 rows with the M=128 law on local row m%128, in its own TMEM | `exp2C.json` meta=both 0/16384; cta0only → errors only in rows 128–255 |
| cta_group::2, M=128 | — | each CTA uses the **M=64 law** on local row m%64 | `exp2C2.json` 0/8192; the lane=row alternative gives 6014/6037 bad |

- **How to build a 16-bit metadata column.** Let W[m] be the 32-bit row metadata (nibble g = group g). Then `word(lane L) = (W[L&~8] >> 16h & 0xffff) | (W[L|8] >> 16h & 0xffff) << 16`, with h = (L>>3)&1. So the low half of a word belongs to row L&~8 and the high half to row L|8, both for K-half h.
- **Metadata address** (`expL3_*_m258_*.json`, `expL3_*_m2097408_*.json`):
  - Column 257 (odd) gives **CUDA_ERROR_MISALIGNED_ADDRESS (716)**.
  - Column 258 is used exactly.
  - The lane field (32<<16) is ignored at M=128.
- **End-to-end prediction (`expVAL.json`).** 36/36 cells exact: 0 mismatches of 389,120 values and 0 stray writes. This covers 8 kinds at M=128, M=64, selector 1, TS, and N=256.
- **Further prediction runs, all exact:** `expVAL4.json` (e5m2, s8, 8-bit .ws, 2 accumulating MMAs = 2×ref), `expSWZ.json` (128B swizzle), and `expMN.json` (MN-major).

### Q2. Sparsity selector idesc[1:0]
- **16-bit kinds:**
  - Selector 1 reads column meta+1 with the identical lane/half/nibble law: 1024/1024 for bf16 and tf32 (`expL3_{bf16,tf32}_M128_sp1_*.json`, `anB_*_sp1_*.json`).
  - The same holds with .ws (`expVAL4.json` (c)) and with cta_group::2 (`exp2C3.json`).
  - Selector 2 or 3 gives **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**.
- **8-bit and fp4 kinds (e4m3, u8, mxf8, mxf4, nvf4):**
  - Only selector 0 is legal; 1, 2 and 3 give **715**. This was checked at M=128 and M=64, one cell per item (`expSEL.json`, 48 cells), and with .2CTA (`exp2C3.json`).
- **How this fits together.** A 16-bit MMA needs one 32-bit column, and the column must be even, so the selector is how you reach the odd column. An 8-bit or fp4 MMA needs an even/odd column pair, so its selector must be 0.

### Q3. Invalid metadata
- No code traps, and no code zeroes the result: all 16 codes × 8 kinds ran, 136/136 ok (`expA_*.json`).
- Instead, idx0 is clamped to at most 2 and idx1 to at least 1.
  - Repeated indices (codes 1, 5, a, b, …) multiply the same B element twice.
  - idx0 > idx1 (code 6 = (2,1)) is used as given.
  - idx0 = 3 behaves as 2, and idx1 = 0 behaves as 1.
- **Exception: tf32.** Because tf32 indexes 16-bit halves, mixed codes splice halves of two elements together. For example, code 8 gives lo(el0) | lo(el1)<<16. The result is exactly predicted (`expTF.json`).

### Q4. Throughput-probe value-gate anomaly (tf32: bad = 18944 = 128 per CTA)
- **Cause.** `sw_sp.py` placed the metadata at TMEM column 448, which holds fill_a = 0x3f800000. Rows with (m/8) odd read the upper 16 bits, nibbles 0,8,f,3. Nibble code 8 is halves (0,2): for tf32 that is lo(el0) + lo(el1), which equals 0. Each nibble feeds two K-groups (g and g+4), so 2 of the 8 products vanish and D = 6, not 8, per MMA.
- **Reproduction in the semantics instrument** (`expT.json`, cell 'tf32 sp M128 N64 meta@448=fill_a'): value counts {6.0: 4096, 8.0: 4096}. A single nibble set to 8 in positions 0–3 hits the even row-octets; in positions 4–7 it hits the odd ones.
- **Why other kinds passed.** For other kinds, code 8 = (0,2) is a valid pair, so uniform fills give the correct sum (bf16 control: 16.0 everywhere).
- **Reproduction in the throughput instrument** (`expGATE.json`, 2 CTAs, not a throughput run): meta 448 gives bad = 128/CTA, and the bad lanes hold 8670 = 6×1445 against 11560 = 8×1445. **Fix: meta_rel = 256** (fill_sf = 0, so code 0 = element 0), which gives bad = 0 at both M=128 and M=64.
- **Practical note.** Exactly-safe tf32 nibbles are 0x0, 0x4, 0xE and 0xF.

### Q5. Layouts

**D layout**
- Sparse M=64 has the dense M=64 D layout: lanes (m/16)·32 + m%16, and nothing is written elsewhere (`expTS.json`).
- Sparse .ws D layout equals dense .ws D layout exactly:
  - bf16 at M=32/64/128 × N=64/128 (`expWS.json`).
  - e4m3 qws and u8 iws (`expX1.json`, 12/12 pairs).
  - The maps: M=32 → lane 32·(n div N/4) + m, column n mod N/4. M=64 → lane 64·(n div N/2) + m.

**cta_group::2**
- CTA r holds A rows [rM/2, (r+1)M/2) and B rows [rN/2, (r+1)N/2) (`exp2C.json`).
- At M=256, D row m is in CTA m/128, lane m%128 — the same for dense and sparse.
- **At M=128, the sparse D layout differs from dense** (`exp2C.json`, all cells):
  - Dense: lane 64·(n div N/2) + m%64, column n mod N/2.
  - Sparse: lane ((m%64)/16)·32 + (m%64)%16, column n.

**A operand**
- **SS:** the compressed A is 32 B per MMA for every kind (K/2 elements). It uses the dense K-major descriptor law: no swizzle with LBO 128 / SBO 256. With 128B swizzle, A advances +32 B per K-block and B advances +64 B (`expSWZ.json`). MN-major A and/or B follow the dense MN-major law with K → K/2 (`expMN.json`).
- **TS:** A sits at the D-lane in 8 consecutive columns, packed little-endian. This holds for bf16, tf32, e4m3, mxf8, nvf4 and u8 (`expTS.json`, `expX1.json` i_ts).
- **.ws TS:** A must be replicated in every lane block. This is also true for dense, so it is a .ws-TS property, not a sparse one (`expX1.json` vs `expX2.json`).

### Extra: block-scale factors under sparsity
These are checked against a dense control (`expSF2.json`, `check_sf.json`: 102,400/102,400 cells).
- The TMEM layout and the number of scales per MMA are the same as dense: 1X for mxf8, 2X for mxf4, 4X for nvf4.
- **Each scale covers twice the logical K.**
  - SFA(m, blk) is at lane m, column sfa + m/32, byte = j/B, where j is the compressed position and B = 32 for mx or 16 for nv.
  - SFB(n, blk) is at lane 32·(m/32) + n%32, column sfb + n/32, byte = k/(2B). Each D-row quadrant reads its own SFB copy.

### Traps and error codes (all isolated, one cell per item)
| case | error | source |
|---|---|---|
| sp_id2 = 2/3 (16-bit kinds); sp_id2 ≥ 1 (8-bit/fp4 kinds, also .2CTA) | CUDA_ERROR_ILLEGAL_INSTRUCTION (715) | `expSEL.json`, `exp2C3.json` |
| metadata at an odd TMEM column | CUDA_ERROR_MISALIGNED_ADDRESS (716) | `expL3ref_*_m257_*.pkl` |
| block-scaled sparse at M=64 | 715 | `expVAL4.json` (a) |

### Harness gotchas found
- **Mixed items fail together.** Packing cells of different experiments into one item means one trap kills its neighbours. In `coll1.log`, 4 tf32 selector-1 cells are shown as ERR only for this reason. Keep risky cells one per item.
- **`gen_sem.py` cannot be exec'd as-is.** Its `.replace("if __name__ == '__main__':", ...)` also rewrites its own string literal, so gen_mma's main block runs and emits duplicate definitions. `gen_sem2c.py` cuts the main block with `rindex` instead.
- **Lost build reply still creates a kernel.** When the `propose_version` reply was lost (RemoteDisconnected), the kernel was still created with an auto-applied exact_safe patch 1. I ran `inline_sass` explicitly and used patch 2.
- **Bug in my own instrument (fixed).** `exp_l3.py` looped forever when every reference cell had errored (fewer than 2 distinct signatures). It now guards against that case.