# x_main notes (main-loop experiments)

## PTX tcgen05.ld/st .16x32bx2 lowering (ld16x32.cu, artifact tc5x_main_ld16, ld16.sass.txt)
ptxas lowers one PTX `tcgen05.ld.16x32bx2.xN [t], imm` into TWO SASS ops writing the same destination registers:
`LDTM.16dp32bit_t0_t15.xN Rd, tmem[UR]` (threads 0-15) and `LDTM.16dp32bit_t16_t31.xN Rd, tmem[UR+imm]` (threads 16-31);
same for STTM. The PTX immHalfSplitoff becomes the TMEM-address immediate in bits [40:48) of the second op
(word 000fe2000882000000000704000479ee: [32:40)=UR4, [40:48)=0x07). t16_t31 vs t0_t15 differs in bit 81.
Consequence for the TMEM sweep: the harness's '16x32bx2' rows time ONE half-op (16 lanes x N columns x 4 B = 64N bytes, 16 threads'
registers), so its register-side B/op (128N) is overstated 2x; use tmem_bytes_per_op (64N) — a PTX 16x32bx2 op is two of these.

## TMEM LD/ST laws (res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json, artifact tc5_tm3, tm_laws.py -> tm_laws_out.txt)
Fixed harness (gen_tm.py): ops now advance by the true column footprint (32x32b N, 16x64b 2N, 16x128b 4N, 16x256b 8N, 16x32bx2 N; x2 for
PACK16BIT/EXPAND16BIT); x1 cells no longer fault (the old MISALIGNED errors were the harness addressing a 2/4/8-column op at an odd column).
Per warp (one warp per 32-lane quadrant), an op moving W TMEM words streams at R = 64 words/cy (32x32b), 32 (16x64b, 16x128b, one
16x32bx2 half-op), 16 (16x256b). LD latency (nw=4) = 18 + W/R; cy/op = max(5.5 LD | 1 ST, (nw/4)·W/R); ST(+fence+dep LD) latency = LD + 12.
SM ceilings: 1024 TMEM B/cy (32x32b), 512 (16x64b/16x128b/16x32bx2), 256 (16x256b), LD and ST alike; PACK/EXPAND: same TMEM-side rate.
Retrodiction: 376 hits / 24 misses over all 147 surviving cells (misses named in tm_laws_out.txt): the LD knee (x4-x8 ops: 7 cy vs 5.5),
x128-wide single-register-set cells (+10 cy: harness reuses one register set when 2 sets do not fit), and ST at nw=16 small ops (contention).
Remaining errors: 8 cells at nw=16 with >= ~120 live registers/thread -> LAUNCH_OUT_OF_RESOURCES (512 threads x regs > 64K), a harness limit.
