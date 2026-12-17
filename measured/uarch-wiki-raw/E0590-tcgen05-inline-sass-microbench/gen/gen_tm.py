#!/usr/bin/env python3
"""gen_tm.py: TMEM load/store latency + throughput, timed regions in inline SASS (raw register ranges).
Kernel tm_<id>(out, prm, nrep): every warp w (quadrant w%4, column group w/4) runs, per rep:
  b0 LD latency  : t0; LDTM; IADD3 consume; t1
  b1 LD x4       : t0; 4 x LDTM (alternating 2 register sets when they fit); consume; t1
  b2 LD x8       : t0; 8 x LDTM; consume; t1
  b3 ST latency  : t0; STTM; FENCE.VIEW.ASYNC.T (wait::st) + consume; t1
  b4 ST x4 / b5 ST x8 : t0; n x STTM; FENCE.VIEW.ASYNC.T; t1
out[(blockIdx*warps + w) * 64 + rep * 8 + b] = cycles (rep < 8)"""
import sys
SHAPES = {  # name: (SASS shape suffix, regs per x1, bytes per x1 per warp)
 '32x32b':  ('', 1, 128), '16x64b': ('.16dp64bit', 1, 128), '16x128b': ('.16dp128bit', 2, 256),
 '16x256b': ('.16dp256bit', 4, 512), '16x32bx2': ('.16dp32bit_t0_t15', 1, 128),
}
NUMS = [1, 2, 4, 8, 16, 32, 64, 128]
def combos():
    out = []
    for sh, (_, rpx, _) in SHAPES.items():
        for n in NUMS:
            if n * rpx <= 128: out.append((sh, n, False))
    for n in (1, 4, 16, 64): out.append(('32x32b', n, True))
    for sh in ('16x64b', '16x128b', '16x256b', '16x32bx2'):
        for n in (1, 4, 16):
            if n * SHAPES[sh][1] <= 64: out.append((sh, n, True))
    return out
def ncols(sh, n, pk):
    return n * {'32x32b': 1, '16x64b': 2, '16x128b': 4, '16x256b': 8, '16x32bx2': 1}[sh] * (2 if pk else 1)
def kid(sh, n, pk): return f"{sh}_x{n}{'_pk' if pk else ''}"
def numsuf(n): return '' if n == 1 else f'.x{n}'
def kernel(sh, n, pk):
    suf, rpx, bpx = SHAPES[sh]
    regs = n * rpx
    ldop = f"LDTM{suf}{numsuf(n)}{'.PACK16BIT' if pk else ''}"
    stop = f"STTM{suf}{numsuf(n)}{'.EXPAND16BIT' if pk else ''}"
    # 32-bit TMEM columns covered per op: 32x32b.xN: N; 16x64b.xN: 2N; 16x128b.xN: 4N; 16x256b.xN: 8N; 16x32bx2.xN: N;
    # PACK16BIT/EXPAND16BIT: two 16-bit columns per register, so twice the columns. (E0580 fix: was N/N/2N/4N, unpacked.)
    cols = n * {'32x32b': 1, '16x64b': 2, '16x128b': 4, '16x256b': 8, '16x32bx2': 1}[sh] * (2 if pk else 1)
    two = regs <= 64
    rA, rB = 32, 32 + regs
    last = lambda r0: f'R{r0 + regs - 1}'
    def ld(i):
        r0 = rA if (i % 2 == 0 or not two) else rB
        return f"{ldop} R{r0}, tmem[UV1]" if (two and i % 2) else f"{ldop} R{r0}, tmem[UV0]"
    def st(i):
        r0 = rA if (i % 2 == 0 or not two) else rB
        return f"{stop} tmem[UV1], R{r0}" if (two and i % 2) else f"{stop} tmem[UV0], R{r0}"
    consume = f"IADD3 $v, PT, PT, R{rA}, {last(rA)}, RZ"
    consume2 = f"IADD3 $v, PT, PT, R{rB}, {last(rB)}, $v" if two else ""
    def blk(body):
        b = '\n            '.join(x for x in body if x)
        return f'''__sass__(in(ta), in(tb), out(t0), out(t1), inout(v)) {{
            R2UR UV0, $ta
            R2UR UV1, $tb
            NOP
            NOP
            CS2R.32 $t0, SR_CLOCKLO
            {b}
            CS2R.32 $t1, SR_CLOCKLO
        }}'''
    init = [f"MOV R{r}, $ta" for r in range(rA, rA + (2 * regs if two else regs))]
    blocks = [
        blk([ld(0), consume]),
        blk([ld(i) for i in range(4)] + [consume, consume2]),
        blk([ld(i) for i in range(8)] + [consume, consume2]),
        blk([st(0), "FENCE.VIEW.ASYNC.T", "LDTM V3, tmem[UV0]", "IADD3 $v, PT, PT, $v, V3, RZ"]),
        blk([st(i) for i in range(4)] + ["FENCE.VIEW.ASYNC.T", "LDTM V3, tmem[UV0]", "IADD3 $v, PT, PT, $v, V3, RZ"]),
        blk([st(i) for i in range(8)] + ["FENCE.VIEW.ASYNC.T", "LDTM V3, tmem[UV0]", "IADD3 $v, PT, PT, $v, V3, RZ"]),
    ]
    initblk = '__sass__(in(ta), inout(v)) {\n            ' + '\n            '.join(init) + '\n        }'
    body = ''
    for i, b in enumerate(blocks):
        body += f'''
            __syncthreads();
            {{ unsigned t0 = zero, t1 = zero;
            {b}
              if (lane == 0 && rep < 8) O[rep * 8 + {i}] = t1 - t0; }}'''
    return f'''
extern "C" __global__ void __launch_bounds__(512, 1)
tm_{kid(sh, n, pk)}(unsigned* out, const unsigned* __restrict__ prm, unsigned nrep)
{{
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32, nw = blockDim.x / 32;
    const unsigned zero = prm[lane];
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // quadrant = warp % 4; column group = warp / 4, each group gets 512 / (nw / 4) columns
    const unsigned grp = warp / 4, ngrp = nw / 4 ? nw / 4 : 1;
    const unsigned ta = tbase_s + (((warp % 4) * 32) << 16) + grp * (512 / ngrp) + zero;
    const unsigned budget = 512 / ngrp;   // columns per warp group
    const unsigned tb = ta + ((2 * {cols} <= budget) ? {cols} : 0);   // second register set's columns (aliases the first if it would not fit)
    if ({cols} > budget) {{ if (lane == 0) out[(blockIdx.x * nw + warp) * 64 + 62] = 0xdeadu; }}
    unsigned* O = out + (blockIdx.x * nw + warp) * 64;
    unsigned v = zero;
    {initblk}
    #pragma unroll 1
    for (unsigned rep = 0; rep < nrep; ++rep) {{{body}
    }}
    O[63] = v;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase_s) : "memory");
}}
'''
HDR = '__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }\n'
if __name__ == '__main__':
    sel = combos()
    if len(sys.argv) > 1 and sys.argv[1] != 'all':
        shapes = sys.argv[1].split(',')
        sel = [c for c in sel if c[0] in shapes]
    sys.stdout.write(HDR + ''.join(kernel(*c) for c in sel))
