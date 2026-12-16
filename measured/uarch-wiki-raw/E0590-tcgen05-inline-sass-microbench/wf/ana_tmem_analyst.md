## TMEM load/store (LDTM/STTM): analysis of `gen/tm_a.log`, `gen/res_tm_32x32b.json`, `gen/tm_b.log`, `gen/res_tm_16x64b_16x128b_16x256b_16x32bx2.json`

Scratch scripts used for every number below (read-only on the record): `<scratch>/tm_an{,2,3,4,5}.py` and `tm_fix.py`.

### What the harness measures (from `gen/gen_tm.py` and `gen/run_tm.py`)
- **Launch.** 148 CTAs, 1 per SM, with nw ∈ {4, 8, 16} warps. Warp w uses lane quadrant w%4 and column group w/4, and each group gets 512/(nw/4) columns. So each SP has w = nw/4 warps. The rows labelled "nw=4" therefore have one warp per SP, with all four SPs running at the same time.
- **Timed region.** Every region is `R2UR UV0; NOP; NOP; CS2R t0; <body>; CS2R t1`, placed after `__syncthreads`. There are 8 reps and rep 0 is dropped, so each median covers 148·nw·7 samples (4144 / 8288 / 16576).
- **`LD lat`** is `LDTM.xN` followed by an `IADD3` that consumes the first and last destination registers. It is CS2R→CS2R, so it includes the timer and consume overhead.
- **`ST lat`** is `STTM.xN; FENCE.VIEW.ASYNC.T; LDTM V3` (a plain 32x32b.x1 at the same address, so it has a real RAW dependency through TMEM), followed by an `IADD3` on V3.
- **`cy/op`** is (median of the 8-op block − median of the 4-op block)/4. That is a 2-point slope, not the 2/4/8/16 ladder used for the MMAs. There is no icpt or resid, and no `raw_tm*.json`.
  - The 4/8-op blocks alternate two register sets (R32…, R32+regs…) and two TMEM offsets (0 and `cols`) when regs/op ≤ 64.
  - When regs/op = 128, all ops reuse one register set and one address.
- **`B/op`** is `SHAPES[sh][2]·num` = 128 B × (32-bit registers per thread per op). That is the **register bytes per warp per instruction**:
  - 32x32b, 16x64b, 16x32bx2: 128·N
  - 16x128b: 256·N
  - 16x256b: 512·N
  - PACK: 128·N
- **`B/cy/SM`** is nw·B/op / cy/op. It assumes the timed windows of all warps overlap completely.
- **`(a, b)` after LD lat** is the (p10, p90) of all samples, **not** (min, max) over warps.
- **No value gate.** `O[63]=v` is written but `run_tm.py` never checks it. There are no "bad" counts, and the data moved is not verified.

### A single cost-unit law covers every shape
Let U be the cost of one op in "32x32b-column units". Ops whose (U, regs) match give **bit-identical** medians and p10/p90 at every nw, even across the two separate batches (tm_a vs tm_b). The 11 identity classes come from `tm_an3.py` on both res files.

| SASS op (gen name) | regs/thread/op | 32-bit TMEM cols/op | lanes | **U/op** | identity evidence |
|---|---|---|---|---|---|
| `LDTM/STTM .xN` (32x32b) | N | N | 32 | N | reference |
| `.16dp32bit_t0_t15 .xN` ("16x32bx2") | N | N | 16 | N | ≡ 32x32b.xN at all nw (20 of 21 cells bit-identical) |
| `.16dp64bit .xN` | N | 2N | 16 | 2N | ≡ 32x32b.x(2N) at nw=4 |
| `.16dp128bit .xN` | 2N | 4N | 16 | 4N | ≡ 16x64b.x(2N) at all nw |
| `.16dp256bit .xN` | 4N | 8N | 16 | **16N** (2 units per column) | ≡ 32x32b.x(16N) at nw=4 |
| `.xN.PACK16BIT` / `.EXPAND16BIT` | N | 2N | 32 | 2N | ≡ 16x64b.xN at nw=4/8/16 |

**Laws at nw=4.** These hold in all 41 OK nw=4 cells. The residual is 0 everywhere except U=1, which is +0.5 (`tm_an3.py`).
- LD lat = max(19, 18 + U/2).
- ST lat = LD lat + 12, **exactly**, in all 41 cells.
- LD cy/op = max((LDlat − 8)/k, U/2), where k = 2 register sets, or k = 1 when regs/op = 128. This reproduces 74 / 138 / 266 cy exactly for the single-set cells.
- ST cy/op = max(1, U/2).

**Multi-warp.** cy/op(nw) = max(cy/op at nw=4, (nw/4)·U/2). This fits every LD cell to within −0.25 cy, and the ST cells with U ≥ 4; the exceptions are listed under anomalies.

So the ceiling is **2 U/cy per SP, or 8 U/cy/SM**. Whether it is really per SP or shared across the SM is NOT-DETERMINED (see follow-ups).

**Loaded latency** (`tm_an5.py`):
- nw=8: p10 equals the unloaded L in 39/39 cells, and p90−p10 = U/2 (−3 … +4).
- nw=16: p10 = L+1…2, and p90−p10 ≈ 3U/2 (−10 … +16.5).
- So each op waits U/2 cycles for every other warp of its SP queued ahead of it.

### Per-shape latency vs num (nw=4, cycles)

| shape | LD lat | ST lat (STTM + fence + dep. LDTM) | nums measured |
|---|---|---|---|
| 32x32b | max(19, 18+N/2): 19,19,20,22,26,34,50,82 | max(31, 30+N/2): 31…94 | x1–x128 |
| 16x32bx2 (t0_t15) | identical to 32x32b | identical | x1–x128 |
| 16x64b | 18+N: 20,22,26,34,50,82,146 | 30+N | x2–x128 (x1 faulted) |
| 16x128b | 18+2N: 20,22,26,34,50,82,146 | 30+2N | x1–x64 |
| 16x256b | 18+8N: 26,34,50,82,146,274 | 30+8N | x1–x32 |
| 32x32b PACK16BIT / EXPAND16BIT | 18+N: 22,34,82 | 30+N: 34,46,94 | x4, x16, x64 |

The constant 18 includes the CS2R/IADD3 overhead. The fitted 8-cycle offset in the slope law suggests a "pure" LDTM completion time of about 10+U/2 (11 at U=1). That number is inferred, not measured directly.

### Throughput ceilings and how much work saturates them

Plateau values are from both res files. The TB/s figures assume 1965 MHz, which comes from `raw_bf16_ss.json`, a different batch; the TMEM runs did not record a clock.

| shape | register B/cy/SM | TMEM-cell B/cy/SM | chip-wide TB/s (register side) |
|---|---|---|---|
| 32x32b | **1024** | 1024 | 297.8 |
| 16x32bx2 (t0_t15 only) | 1024 as printed; **512** if only threads 0–15 receive data | 512 (16 lanes × N cols) | 297.8 / 148.9 |
| 16x64b | **512** | 512 | 148.9 |
| 16x128b | **512** | 512 | 148.9 |
| 16x256b | **256** | 256 | 74.4 |
| 32x32b PACK / EXPAND | **512** | 1024 cell bytes, 512 B of 16-bit payload | 148.9 |

First num that reaches ≥97% of the ceiling. Cells marked * read *above* the ceiling, which is a measurement artifact.

| shape | LD nw=4 | LD nw=8 | LD nw=16 | ST nw=4 |
|---|---|---|---|---|
| 32x32b / 16x32bx2 | x32 (x16 = 910.2) | x8 (x4 = 682.7) | x4 (1057.0*) | x2 (x1 = 512.0) |
| 16x64b | x16 (x8 = 455.1) | x4 (x2 = 341.3) | x2 (528.5*) | x2 (first rung) |
| 16x128b | x8 (x4 = 455.1) | x2 (x1 = 341.3) | x1 (528.5*) | x1 |
| 16x256b | x2 (x1 = 227.6) | x1 | x1 | x1 |
| PACK | x16 (x4 = 292.6) | x4 | x4 | x4 (first rung) |

**When LD saturates.** With this harness (2 register sets per warp), LD saturates when (nw/4)·U ≥ 10 + U/2.
- 1 warp/SP: U ≥ 20, so the first rung is U=32.
- 2 warps/SP: U ≥ 6.7, so U=8.
- 4 warps/SP: U ≥ 2.9, so U=4.

As Little's law: each SP needs about 2·(10+U/2) U in flight.

**When ST saturates.** ST reaches the ceiling with one warp per SP from U=2. STTM issue sets a floor of 1 STTM/cy/warp. This is why ST reaches 1024 at x2 with 4 warps, while LD needs x32.

**Comparison with prior records.**
- At nw=4 and U ≥ 32 a warp moves 256 B/cy, which refutes wiki103's "53 B/cy/warp" (`prior/digest.md`).
- E0391's STTM figures with 4 warps (880 / 920 / 945 B/cy at x8/x16/x32, with 8 IMAD.MOV per STTM) sit below the 1024 measured here.

### What PACK16BIT / EXPAND16BIT cost
- **Identical timing.** `32x32b.xN.PACK16BIT` is bit-identical to `16x64b.xN` in all 8 fields at all nw, and identical to `32x32b.x(2N)` at nw=4 (`tm_an2.py`, `tm_an3.py`).
- **What that means.** A packed op costs as many TMEM cycles as reading 2N full 32-bit columns:
  - the register-side ceiling halves, from 1024 to 512 B/cy/SM;
  - the TMEM-cell rate stays at 1024;
  - latency becomes 18+N instead of 18+N/2.
- **Benefit.** PACK saves registers and ALU pack instructions, not TMEM time. EXPAND behaves the same on the ST side.
- **Which reading of `.xN` this supports.** The data supports "SASS `.xN.PACK16BIT` = N registers ↔ 2N columns".
  - The PTX `tcgen05.ld.32x32b.x2.pack::16b {%0,%1}` at `[t+48]` (`donors/donor1.cu:74`) disassembles to `LDTM.x2.PACK16BIT R4, tmem[UR14+0x30]` (`encoding/ldtm_pack.txt` base). In that donor `.num` counts registers.
  - This has not been value-checked.

### Every error cell (17 of 123; 106 OK)

| file | shape | num | pk | nw | error | class | cause |
|---|---|---|---|---|---|---|---|
| res_tm_32x32b.json | 32x32b | 1 | Y | 4, 8, 16 | CUDA_ERROR_MISALIGNED_ADDRESS (716) | MISALIGNED | 2nd register-set op at column offset 1 (below) |
| res_tm_16x64b….json | 16x64b | 1 | N | 4, 8, 16 | 716 | MISALIGNED | same cause |
| res_tm_32x32b.json | 32x32b | 64, 128 | N | 16 | CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES (701) | OUT_OF_RESOURCES | registers |
| res_tm_32x32b.json | 32x32b | 64 | Y | 16 | 701 | OUT_OF_RESOURCES | registers |
| res_tm_16x64b….json | 16x64b | 64, 128 | N | 16 | 701 | OUT_OF_RESOURCES | registers |
| res_tm_16x64b….json | 16x128b | 32, 64 | N | 16 | 701 | OUT_OF_RESOURCES | registers |
| res_tm_16x64b….json | 16x256b | 16, 32 | N | 16 | 701 | OUT_OF_RESOURCES | registers |
| res_tm_16x64b….json | 16x32bx2 | 64, 128 | N | 16 | 701 | OUT_OF_RESOURCES | registers |

That is 6 MISALIGNED and 11 OUT_OF_RESOURCES.

**OUT_OF_RESOURCES rule.** All 11 OOR cells are exactly the nw=16 cells with regs/op ≥ 64, and no nw=16 cell with regs/op ≤ 32 failed.
- Those cells use the hand-placed range R32…R159: two 64-register sets, or one 128-register set.
- That is 160 regs × 512 threads = 81,920, which exceeds the 65,536 registers per SM.
- The regs/op = 128 cells cannot run at 16 warps by construction.
- The regs/op = 64 cells would fit with a single register set (R32–R95).

**The task premise is partly wrong.** Only **16x64b**.x1 faults. 16x128b.x1, 16x256b.x1 and 16x32bx2.x1 ran (9 OK cells in tm_b.log).

### Why the x1 cells fault, and how to fix it
- **Cause.** In `gen_tm.py:kernel()`, `cols = n*(1 if sh in ('32x32b','16x64b','16x32bx2') else (2 if sh=='16x128b' else 4))` is the **register count**, not the TMEM column footprint. The footprint per x1 is: 32x32b 1, 16x64b 2, 16x128b 4, 16x256b 8, and ×2 for PACK.
- **The PACK line does nothing.** `if pk: cols = max(1, cols // 2) if False else cols` is a no-op because of the `if False`, and it would halve where it should double.
- **What the odd ops become.** The odd ops of each multi-op block (`ld(1)`, `st(1)`, …) address `tmem[UV0+cols]`. For x1 that is `UV0+0x1`:
  - `tm_b.cu` line 47: `LDTM.16dp64bit R33, tmem[UV0+0x1]`
  - `tm_a.cu` line 1467: `LDTM.PACK16BIT R33, tmem[UV0+0x1]`
- **What separates faulting from running cells.** Exactly four configs get an odd offset:
  - 32x32b.x1 and 16x32bx2.x1 have a 1-column footprint, and they **ran**.
  - 16x64b.x1 and 32x32b.x1.PACK16BIT have a 2-column (64-bit per lane) footprint, and they **faulted**.
  - 16x128b.x1 at offset 2 (4-column footprint) ran, so its alignment requirement is at most 2 columns.
- **Suspected rule.** A 64-bit-wide TMEM access must start at an even column. The data do not support "aligned to the full footprint".
- **Not determined.** Which block faulted (LD block 1 or ST block 4) cannot be told from the logs.
- **Side effect.** In 22 configs (all 16x64b/128b/256b cells, and every PACK cell) the second register set's TMEM region overlaps half of the first. No timing effect is visible, because every identity above holds.

**Fix** (for `gen_tm.py:kernel()`):
```python
FOOT = {'32x32b': 1, '16x32bx2': 1, '16x64b': 2, '16x128b': 4, '16x256b': 8}  # 32-bit cols per lane per .x1
cols = max(n * FOOT[sh] * (2 if pk else 1), 2)  # PACK/EXPAND: N regs <-> 2N cols; even and disjoint
```
- `tm_fix.py` checks this against all 41 combos: every non-OOR cell's top column (off + footprint) stays within the 512/(nw/4) budget.
- Also: use a single register set when regs/op = 64 so the nw=16 cells fit.
- Also: emit the `t16_t31` half at base+imm (or count B/op = 64·N) for 16x32bx2.
