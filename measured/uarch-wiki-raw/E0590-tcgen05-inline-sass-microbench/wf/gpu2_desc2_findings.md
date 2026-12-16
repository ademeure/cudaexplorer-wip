## x_desc2: smem-descriptor and TMEM-address gaps on B200 (E0580 extension)

I filled every item on the topic list on real B200s (sm_100a, 379 batch items across about 20 devices; uuids are in each `raw/*.json` → `results[].gpu`). Wall clock was 15:21–16:30 UTC.

- **Verdicts:** `verdicts.json` holds 69 machine-readable verdicts (68 CONFIRMED, 1 REFUTED). Each one names its file and cell.
- **No new artifacts.** Everything ran on existing patched cubins: `tc5_sem` p2; `tc5x_sparse_1` p2 for `i_ts`/`hws_ts`; `tc5x_blockscale_1` p2 for `o2_ts`; and `tc5x_scaled_1` p2 for the D-init kernel `sem2_h_ss`, used read-only from a copy.
- **No throughput was measured**, so there is no ladder data.
- **Write-up location.** I could not write a .md file, so this text is the write-up.
- **Paths.** All paths below are relative to `X = $SP/tc5/x_desc2/`.

### Method: address-tag instrument (`dlib.py`, `kcells.py`)
Instead of testing pass/fail hypotheses, I made the hardware tell me which address it read.

**How the tags work.**
- The tested operand is filled with tags: every 2-byte bf16 slot, 4-byte tf32 slot, or byte carries a code that encodes its own image address.
- 8-bit operands use two-digit tags: two images per cell. For u8 under kind::i8 the digit is a byte value; for e4m3 under kind::f8f6f4 it is a base-251 code.
- The other operand is a one-hot identity in the known-good layout (K-major, no swizzle, LBO 128 / SBO 256). So `D[m,n] = A[m, n%K]` for an A-tag cell, and `D[m,n] = B[n, m%K]` for a B-tag cell.
- Decoding D gives the exact byte address read for every logical (row, k). That map is compared element by element with the byte-exact model (`kmaj`, `mnmaj`, `swz_phys`, and `m1addr`/`m1K` for mode 1), and with named rivals scored the same way.
- Replicated columns and rows give a consistency check (`cons`).

**Sub-byte cells** use random data, with hypotheses evaluated after the run (`an_g.py`, `exp5.py`, `exp10.py`).

**Value gates can fail.** Rivals score from 0 up to partial counts in the discriminating cells. Examples: the start-relative rival scores 0/2048 at start +128 (64B swizzle), the swapped-role rival 128/2048, and the 16-B-granule law 8–16/1024 on mode-1 cells.

**Isolation.** Risky cells ran one per item with a 3 s timeout. One 8-cell group in exp6 was lost to a single trap and was rerun cell by cell in exp7.

### (1) base_offset: 64B, 32B and no swizzle; values 5 and 6

All 2048 element addresses match in every cell.
- **No swizzle:** bo = 1, 5, 6 or 7 has no effect (exp1_result.json, `none bo=*`).
- **128B swizzle, bo = 5 and 6:** follows the sub law `phase = ((addr>>7) − bo) & 7` on absolute address bits. This holds at start 0 and at anchored starts 640, 768, 1664 and 2816. The bo-ignored, add and start-relative rivals each score 0/2048 (`sw128 bo=5/6`).
- **64B swizzle:** `addr ^= (((addr>>7) − bo) & 3) << 4`. bo is used mod 4 (bo=4 ≡ 0, bo=5 ≡ 1). All bo 0..7 were tested, at starts 0, 128, 256, 384 and 1408.
- **32B swizzle:** `addr ^= (((addr>>7) − bo) & 1) << 4`. bo is used mod 2.
- **Phase source:** the phase comes from absolute address bits for 64B and 32B too (start-relative rival 0/2048).
- **B operand:** follows the same law (`B sw* bo=*`).

### (2) K-block advance
- **64B swizzle:** start += 32 B with bo = 0. The hardware applies the XOR afterwards (`sw64 Kblk start=+32/+160/+544`). The "swizzle the atom base, then add" rival scores 1024/2048.
- **32B swizzle:** one bf16 K-block (32 B) fills an atom row, so there is no advance inside the atom. Starts +32, +64 and +4096 follow the absolute model.
- **No swizzle:** K-block j sits at start + 2·LBO·j. Tested with LBO 128 and SBO 1024; the contiguous start+32j rival scores 0.
- **MN-major:** start += 2·SBO (16 k-rows) for 128B, 64B and 32B swizzle (exp2).

### (3) Swizzle mode 1 (128B with 32B atom)
**Trap rule.** It traps with **CUDA_ERROR_MISALIGNED_ADDRESS (716)** in every tested cell where start, LBO or SBO is an odd multiple of 16 B:
- start +16; LBO 16 or 48; SBO 16.
- It never trapped when all three were 32-B aligned. That covered starts +32…+1280, LBO 0/32/64/96/128/256/640/1024 and SBO 32…640 (exp7_result.json).
- The earlier K-major trap had LBO=16; that is the whole cause.
- lbo_mode (bit 52) makes no difference.

**Layout law, tf32 MN-major** (exp6, a priori):
- The atom is 4 k-rows × 128 B, i.e. 32 tf32 along MN.
- LBO is the MN-atom stride; SBO is the stride between 4-k-row groups.
- The XOR is on 32-B granules: `phys = a ^ ((((a>>7) − bo) & 3) << 5)`, on absolute address bits, with bo taken mod 4.
- It holds for (1024,1024), (2048,512), (512,2048), (4096,1024), (1024,4096), (4096,640) and (2304,512); at M=64; for K-block start+2048; for bo 1/2/3/5; and for the B operand.
- Rivals: roles swapped 256/1024; 8-k-row group 512/1024; 16-B-granule law ≤128/1024.

**Layout law, K-major** (tf32, bf16, f16, u8, e4m3):
- 4-row atoms of 128-B rows; 4-row groups at SBO; the same 32-B XOR.
- K-advance is start += 32.
- Evidence: exp7 `M1 A K *`; exp9 (f16 checked by decoding the image as f16); `exp9_8_result.json`.

**Other MN-major types (bf16, f16, u8, e4m3) with mode 1:** no trap, but D = 0.

### (4) MN-major layouts
**bf16, A and B.**
- No swizzle: `addr = start + (mn·2//16)·SBO + (k//8)·LBO + (k%8)·16 + (mn·2)%16`. Non-dense values were honoured: (2048,128), (4096,512), (384,3056).
- 128B, 64B and 32B swizzle: the atom is 8 k-rows × S bytes along MN; LBO is the MN-atom stride and SBO the K-group stride. Both roles were varied separately, e.g. 64B (2048,512) and (1024,4096).
- Base offset 3, start +16 and start +32 (MN sub-atom offset) all match.
- B operand MN-major with 128B, 64B and 32B swizzle matches (exp2 `B MN bf16 *`).

**8-bit (u8 under kind::i8, e4m3 under kind::f8f6f4), A and B.** These follow the same law with element size 1: the core is 8 k-rows × 16 B = 16 elements along MN. Tested with no swizzle, 128B, 64B and 32B (`exp2_8_result.json`, 4096/4096 and 8192/8192).

**mxf8 (UTCQMMA+SF).** MN-major A (none, 128B) and B (64B) follow the 8-bit law (`exp10_mxf8_nan.json`, 4096/4096). An e4m3 NaN code anywhere in a row turns the whole D row into NaN.

**Sub-byte (e2m1, e3m2, e2m3) MN-major.** This uses a chunk16 container along MN: 16 consecutive MN elements are packed LSB-first into the first 16·w/8 bytes of each 16-B chunk. It holds with no swizzle and with 128B, 64B and 32B swizzle, for the B operand, and for mxf8f6f4 with e2m1 data (exp2_G_result.json, exp10_result.json, 4096/4096). Rivals: byte container 325–514; packed32 618–774.

**tf32 MN-major with any swizzle other than mode 1** (A or B): no trap, D = 0 (exp2).

**Why D = 0** (exp11_result.json, D-init instrument):
- With !UPT, D = 0 in 4096/4096 cells, while the K-major controls give nonzero tags. So the operand contributes exactly 0.
- With UPT on a D-init image of 1.5, D stays 1.5 in 4096/4096 cells, so D is not overwritten.
- Caveat: the UPT control cannot discriminate on its own, because the tags at low addresses are tiny.

**mxf4 (UTCOMMA 2X) and nvf4 (UTCOMMA.4X) with A MN-major:** **trap 715** (no swizzle and 128B). Their K-major smem layout is packed 2 per byte, LSB first, 32 B per row (8192/8192).

### (5) Starts, LBO and SBO values
- **Start at odd multiples of 16 B:** honoured with no trap, for K-major (none, 128B, 64B, 32B) and MN-major.
- **Start field bit 12** (+65536) is honoured. **Bit 13** (arena + 128 KiB, past the allocation) gives **CUDA_ERROR_ILLEGAL_ADDRESS (700)** (exp9).
- **No-swizzle K-major LBO/SBO** are used as given, including values above 2048:
  - pairs (4096,256), (16384,256), (32768,1024), (512,2832), (4112,2832), (128,3056);
  - M=64 with SBO 4096 and 6144;
  - degenerate pairs (48,80), (16,32) and (0,0).
- **Swizzled K-major SBO ≠ 8·S** is honoured: 128B 2048/1152/1088; 64B 1024/640/576; 32B 512/384/320.
- **K-major 128B ignores LBO**, because K ≤ the atom row (exp1).

### (6) Descriptor bits 14–15, 30–31, 46–48, 52–60, one at a time

Applied on one operand only (an A-tag cell with A's descriptor changed, or a B-tag cell with B's descriptor changed), under K-major 128B and MN-major 128B, across 68 single-cell items (exp4_result.json):
- Every bit, and version = 0, 2 and 3, leaves the address map unchanged and nothing traps.
- The same holds under mode 1, and for the combined version=1 + [53:61)=0xB0 pattern (exp14_result.json).
- **REFUTED:** the prior requirement that bits [46:49) must be 0b001 and [53:61) must be 0xB0.

### (7) TMEM D address

**Row maps.**
- SS M=64: the full map is row m → lane 32·(m//16) + m%16. All 64 rows were identified by their tags; the other lanes keep the sentinel.
- SS M=128: lane m (exp3_result2.json).

**Lane offsets on D.**
- Lane offsets 1–15 **trap 716** at both M=64 and M=128 (30 items).
- At M=128, +16 and +48 **trap 716**.
- At M=64, +16 shifts the rows to 32·(m//16) + 16 + m%16, and +48 behaves like +16.
- Lane offsets 64, 96, 128, 256 and 32768 (address bits 22–24 and 31) are ignored at both M.

**Column alignment.**
- The D column must be even: +1 and +3 trap 716; +2, +4, +6, +8, +16 and +34 work.
- D may cross column 256 and may end at column 511. A D footprint crossing column 512 gives **700** (exp8, exp12).

**`.ws` forms.**
- `.ws` SS: +16 traps 716 at M=32, 64 and 128; +32 and +64 are ignored (the ws law holds on every word).
- `.ws` TS: +16 on D or on A traps 716; +32 is ignored (exp14).

**TS-A operand.**
- Lane +1 or +16 traps 716; +32 and +64 are ignored, and A is read from the D lane.
- The A column must be a multiple of 4: +2, +3 and +6 trap 716; +4 and +8 work. Tested for bf16, tf32, e4m3, nvf4, u8 and mxf8.
- At TS M=64, A lane bit 4 must equal D lane bit 4. a+0/d+16 and a+32/d+16 trap 716; a+48/d+16 and a+16/d+48 run.

### (8) TS-A layouts (exp5_result.json, exp5_fp4ts_result.json, exp12)

Each D lane reads A from the same TMEM lane.

| kind | A[m,k] position in TMEM | result |
|---|---|---|
| tf32 | column a + k | 1024/1024 |
| 8-bit: e4m3 (f8f6f4), u8 (i8), mxf8 | column a + k//4, byte k%4 | 4096/4096 at M=128, 2048/2048 at M=64 |
| fp6 (e3m2, e2m3) under f8f6f4 and under mxf8f6f4 | one element per byte, value from the low 6 bits | 4096/4096 |
| **e2m1 under f8f6f4 and mxf8f6f4** | one element per byte, **decoded as E2M3 from the low 6 bits** | 4096/4096 |
| mxf4, nvf4 | packed 8 nibbles per column, LSB first, column a + k//8 | 8192/8192 |

For the e2m1 row: the e2m1 code belongs in bits [2:6), and bits [0:2) are not ignored. The rival "code in bits [2:6), low bits ignored" scores 993/4096.

**B descriptor under other forms** (exp13): the B-operand law is unchanged under the TS form, the `.ws` form and SS M=64 (1024/1024 each).

### Traps seen (all isolated items; no hangs)
- **716 MISALIGNED_ADDRESS:**
  - mode 1 with a start, LBO or SBO that is not 32-B aligned;
  - D lane offset not 0 mod 32 (not 0 mod 16 at M=64);
  - odd D column;
  - TS-A column not 0 mod 4;
  - TS-A lane +1/+16 (and lane bit 4 ≠ D's at M=64);
  - `.ws` D/A lane +16.
- **715 ILLEGAL_INSTRUCTION:** mxf4 and nvf4 with A MN-major.
- **700 ILLEGAL_ADDRESS:** start field bit 13 (beyond the allocation); D crossing TMEM column 512.

### Harness notes
- B200 capacity stalls held batches in "starting" for up to 10 min. `run_batch` recovered on its own.
- My exp6 grouping put one trapping cell into an 8-cell item and lost all 8 cells. They were rerun singly in exp7.
- My e4m3 decoder first lacked NaN. It was fixed in `an_exp10b.py`, and the 3168/4096 interim count is superseded.
- `exp7 'M1 A K tf32 (128,2048)'` reads into the identity region. It was checked against the image contents (`exp7_k2048_imgcheck.json`, 1024/1024).