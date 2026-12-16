## x_desc2: smem-descriptor and TMEM-address gaps on B200 (E0580 extension), as corrected by review

**Reviewer re-derivation (CPU only).**
- I reloaded every `raw/*.json` and verified each D output against its sha256.
- For all 314 items with outputs, the cfg, smem-image and TMEM-image sha256 recorded by KernelBox equal the bytes rebuilt from the experiment scripts.
- I re-scored every value cell with independently written tag decoders (bf16, tf32, two-digit u8/e4m3, fp4/fp6/e4m3) and address models (K-major, MN-major, 128B/64B/32B swizzle, mode 1).
- The 77 trapped items record no input hashes or GPU uuid.

**Run summary.**
- 391 batch items on 21 distinct B200 (sm_100a) devices.
- Existing patched cubins only: `tc5_sem` p2, `tc5x_sparse_1` p2 (i_ts, hws_ts), `tc5x_blockscale_1` p2 (o2_ts), `tc5x_scaled_1` p2 (sem2_h_ss). The cubin sha values in raw match the patches files.
- `verdicts.json`: 69 entries (68 CONFIRMED, 1 REFUTED). Three need scoping or correction; see below.

### Method
- **Tags.** The operand under test is filled with unique per-address tags; the other operand is a one-hot identity (K-major, no swizzle, LBO 128 / SBO 256). Decoding D gives the byte address read for each (row, k).
- **K-permutations.** A permutation of K applied equally to both operands is unobservable by construction. All K-order statements are therefore relative to the identity operand. In particular, the fp4 nibble order ("LSB first") is not measured.
- **Two-digit tags.** These are unique below 63001 (e4m3) and 65536 (u8). For u8, D=0 decodes as address 0.

### (1) base_offset
- **No swizzle:** bo 1/5/6/7 has no effect (2048/2048 each).
- **128B, bo 5 and 6:** phase = ((addr>>7) − bo) & 7 on (arena-relative, 1024-aligned) absolute bits. This holds at start 0 and at anchored starts 640, 768, 1664 and 2816.
  - The bo-ignored and add rivals score 0.
  - No start-relative law fits both cell families: start-relative with bo fits only the start-0 cells, and start-relative without bo only the anchored ones.
- **64B:** addr ^= (((addr>>7) − bo) & 3) << 4, with bo used mod 4.
  - bo 0..7 was tested at start 0.
  - At starts 128/256/384/1408 only bo=0 and bo=(start>>7)&3 were tested.
- **32B:** bit 4 ^= bit 7 ^ (bo & 1). The sub, add and xor forms are identical for a 1-bit phase.
- **Phase source:** absolute bits for 64B and 32B (start-relative rival 0/2048).
- **B operand:** same law.

### (2) K-block advance
- **64B:** start += 32 with bo=0; the XOR is applied after (atom-then-add rival 1024/2048).
- **32B:** a bf16 K-block fills an atom row. Starts +32 and +64 follow the absolute model (start-relative rival 1536 and 1024).
- **No swizzle (start + 2·LBO·j) and MN-major (start += 2·SBO):** consistent, but these cells only show that the programmed start is honoured. Neither is a discriminating test.

### (3) Swizzle mode 1 (128B, 32-B atom)
**Trap rule.** 716 in every tested cell where start, LBO or SBO is an odd multiple of 16 B; no trap when all three are 32-B aligned.
- Start and SBO were tested only at 16; LBO at 16 and 48.
- The earlier K-major trap is explained by LBO=16 alone.
- lbo_mode has no effect in the cells tested.

**tf32 MN-major law.**
- Atom: 4 k-rows × 128 B. LBO is the MN-atom stride; SBO is the stride between 4-k-row groups.
- XOR: phys = a ^ ((((a>>7) − bo) & 3) << 5) on absolute bits, with bo mod 4.
- Matches 1024/1024 for (1024,1024), (2048,512), (512,2048), (4096,1024), (1024,4096), (4096,640) and (2304,512); at M=64; at start+2048; with bo 1/2/3/5; for the B operand; and at starts +32…+1280.
- The SBO-group and role conclusions rest on the cells with SBO ≠ 512 and LBO ≠ SBO. At SBO=512 the 8-k-row rival is identical, and at (1024,1024) the roles are.

**K-major law.**
- 4-row atoms of 128-B rows, groups at SBO, same 32-B XOR.
- tf32: many configs, including start +32/+64/+96 (atom-then-add rival 256–512).
- bf16, f16 (decoded as f16; the B one-hot reads 1.875), u8 and e4m3: (128,1024) only.

**Other types, MN-major:** bf16, f16, u8 and e4m3 in mode 1 give D = 0 (one stride pair each). exp9_8_result.json's "4096/4096" for u8 MN is a zero/address-0 collision.

### (4) MN-major
- **bf16 no swizzle:** addr = start + (mn·2//16)·SBO + (k//8)·LBO + (k%8)·16 + (mn·2)%16. Non-dense values are honoured.
- **bf16 swizzled:** atom 8 k-rows × S; LBO is the MN-atom stride, SBO the K-group stride. Both roles were varied. bo 3, start +16 and start +32 match. B MN-major matches at 128B, 64B and 32B.
- **8-bit (u8, e4m3, A and B):** element size 1. In the A 128B cells LBO is not exercised (one atom); only the B N=256 cell tests it.
- **mxf8:** A (none, 128B) and B (64B) follow the 8-bit law.
  - Non-NaN rows agree exactly: 3168, 3104 and 1632.
  - NaN rows (an e4m3 0x7f/0xff code anywhere in the row) match the post-hoc NaN-propagation model exactly.
- **Sub-byte:** chunk16 container along MN.
  - e2m1: none, 128B, 64B and 32B.
  - e3m2: none and 128B.
  - e2m3: none only.
  - B operand: e2m1, no swizzle.
  - mxf8f6f4: e2m1, no swizzle.
- **tf32 MN-major, modes 0/2/4/6:** D = 0 (B tested with 128B only).
- **Why D = 0 (exp11):**
  - !UPT gives D = 0, while the K-major controls give tags.
  - UPT on a D-init of 1.5 stays 1.5. The controls also stay exactly 1.5 (the tags are below 1.5's ulp), so this arm has no positive control in this experiment.
- **mxf4/nvf4 A MN-major:** trap 715.
- **mxf4/nvf4 K-major smem:** fp4 packed 2 per byte, 32 B per row, with the same nibble order as B. The absolute nibble order is not observable.

### (5) Start, LBO, SBO
- Starts at odd multiples of 16 B are honoured for all modes, K-major and MN-major.
- Start field bit 12 is honoured. Bit 13 (beyond the allocation) gives 700.
- Non-dense and > 2048 no-swizzle LBO/SBO are used as given, including the degenerate pairs.
- Swizzled K-major SBO ≠ 8S is honoured.
- K-major 128B ignores LBO (one cell).

### (6) Reserved and fixed descriptor bits
- **Bits 14–15, 30–31, version 0/2/3, bit 48 and bits 52–60, one at a time on one operand (bf16 128B, K-major and MN-major):** map unchanged, no trap (72 cells).
- **Mode 1:** only tf32 MN (2048,512) was tested, with version 0/3, bit 48, bit 52, the 0xB0 pattern and bits 14/15/30/31 jointly; no change. With SBO=512, a change of k-group size would be invisible in that cell.
- **Combined version=1 + 0xB0 pattern:** unchanged under 128B K-major and MN-major.
- **Prior "must be 0b001 / 0xB0":** refuted as a hardware requirement on the B200 SASS path. Not refuted as a PTX contract.

### (7) TMEM D address
- **Row maps:** SS M=64 maps m → lane 32·(m//16) + m%16 (full map, the other lanes keep the sentinel). M=128 maps m → lane m.
- **Lane offsets:**
  - 1–15 trap 716 at both M. +16 and +48 trap at M=128.
  - At M=64, +16 shifts the rows by 16, and +48 behaves like +16.
  - +64, +96 (bits 21+22), +128, +256 and +32768 have no effect.
- **D column:** must be even (+1 and +3 trap; +2, +4, +6, +8, +16 and +34 run). Tested with bf16, f32 accumulate, N=32.
- **TMEM column boundaries (exp12):**
  - D at 240..271 and at 448..511 runs; values at col ≥ 256 are not observable.
  - D at 480..543 and at 496..527 gives 700.
  - Whether the cause is crossing column 512 or a start column ≥ 480 is not determined.
- **.ws SS:** +16 traps at M=32, 64 and 128; +32 and +64 have no effect.
- **.ws TS:** +16 on D or on A traps; +32 has no effect.
- **TS-A lane:**
  - +1 traps. +16 traps unless D lane bit 4 matches (at M=64).
  - +32 and +64 have no effect, and A is read from the D lane.
- **TS-A column:** must be a multiple of 4 for bf16 (+1/+2/+3/+6 trap) and for tf32, e4m3 and nvf4 (+2 traps; +4 and +8 run). For u8 and mxf8 only +4 was run (no trap-side test).

### (8) TS-A layouts
| kind | A[m,k] in TMEM | result |
|---|---|---|
| tf32 | column a+k | 1024/1024 (M128), 512/512 (M64) |
| e4m3, u8 | column a+k//4, byte k%4 | 4096/4096 (M128), 2048/2048 (M64) |
| mxf8 | column a+k//4, byte k%4 | M128 only |
| e3m2, e2m3 under f8f6f4 | one element per byte, low 6 bits | 4096/4096 |
| e3m2 under mxf8f6f4 | one element per byte, low 6 bits | 4096/4096 |
| e2m1 under f8f6f4 and mxf8f6f4 | one element per byte, decoded as E2M3 from the low 6 bits | 4096/4096; rival 993 |
| mxf4, nvf4 | 8 nibbles per column, column a+k//8 | 8192/8192; nibble order relative to smem B |

The B descriptor law is unchanged under TS, `.ws` and SS M=64 (exp13).

### Traps
- 68 × 716, 6 × 715 and 3 × 700, with no hangs.
- The only non-isolated trap was the exp6 8-cell group, which was rerun singly in exp7.