#!/usr/bin/env python3
"""gen_t2.py (x_tmcp2): TMEM LDTM/STTM timing ladders with selectable active-warp sets + value-checked semantics kernels.
 tl_<id>(out, prm, slot): timing. Active warps = prm[32] bitmask; warp w uses quadrant w%4 (hardware), column base prm[64+w].
   Per active warp, 14 timed blocks x 8 reps, raw t0/t1 (absolute SR_CLOCKLO) stored:
   O = out + ((slot*gridDim.x + blockIdx.x)*16 + warp)*256 ; O[(blk*8+rep)*2 + 0/1] = t0/t1
   blk 0 = empty (CS2R;CS2R) ; 1 = consume only (IADD3 over the k register sets) ; 2..7 = LD ladder n = 1,2,4,8,16,32 ops
   (k register sets round robin, set j at TMEM column base + j*cols) then consume ; 8..13 = ST ladder n = 1..32 ops,
   FENCE.VIEW.ASYNC.T, dependent LDTM x1 at set 0, consume.
 sv_<id>(out, prm): semantics, 128 threads. TMEM lanes x cols [0,512) filled with F(l,c) = ((code^0x5555)<<16)|code,
   code = l<<9|c. mode prm[32] bit0: LD R64..R71 (pre-set 0xeeee000i) <- op at tbase+quadrant+prm[33]; out[tid*8+i].
   bit1: R64..R71 = S(tid,i) = ((0xC000|tid<<3|i)<<16)|(0x4000|tid<<3|i); ST op at the same address; then
   dump lanes 0..127 x cols [0,128) -> out[1024 + tid*128 + c].
 sv_e<k>: identical copies of the 32x32b.x1 template, binary-edited afterwards (t2edit.py)."""
import sys
TSH = {  # id: (op suffix, n, pack, regs/op, cols/op, k sets)
}
def _add(sid, suf, n, pk, rpx, cpx, ks):
    for k in ks:
        TSH[f'{sid}_x{n}{"_pk" if pk else ""}_k{k}'] = (suf, n, pk, n * rpx, n * cpx * (2 if pk else 1), k)
_add('s32', '', 1, False, 1, 1, (1, 2, 3, 4, 8))
for n in (2, 4, 8, 16, 32): _add('s32', '', n, False, 1, 1, (2,))
_add('d64', '.16dp64bit', 8, False, 1, 2, (2,))
_add('d256', '.16dp256bit', 2, False, 4, 8, (2,))

def numsuf(n): return '' if n == 1 else f'.x{n}'

PAD = 2
def tl_kernel(tid_, spec, pad=None):
    pad = PAD if pad is None else pad
    suf, n, pk, regs, cols, k = spec
    ldop = f"LDTM{suf}{numsuf(n)}{'.PACK16BIT' if pk else ''}"
    stop = f"STTM{suf}{numsuf(n)}{'.EXPAND16BIT' if pk else ''}"
    base = [32 + j * regs for j in range(k)]
    ur = [f'UV{j}' for j in range(k)]
    addr_in = ', '.join(f'in(a{j})' for j in range(k))
    r2ur = '\n            '.join(f'R2UR {ur[j]}, $a{j}' for j in range(k))
    def ld(i): j = i % k; return f'{ldop} R{base[j]}, tmem[{ur[j]}]'
    def st(i): j = i % k; return f'{stop} tmem[{ur[j]}], R{base[j]}'
    consume = [f'IADD3 $v, PT, PT, R{b}, R{b + regs - 1}, $v' for b in base]
    def blk(body):
        b = '\n            '.join(x for x in body if x)
        return f'''__sass__({addr_in}, out(t0), out(t1), inout(v)) {{
            {r2ur}
            {nops}
            CS2R.32 $t0, SR_CLOCKLO
            {b}
            CS2R.32 $t1, SR_CLOCKLO
        }}'''
    nops = '\n            '.join(['NOP'] * pad)
    LAD = [1, 2, 4, 8, 16, 32]
    blocks = [blk([]), blk(consume)]
    blocks += [blk([ld(i) for i in range(m)] + consume) for m in LAD]
    blocks += [blk([st(i) for i in range(m)] + ['FENCE.VIEW.ASYNC.T', f'LDTM V3, tmem[{ur[0]}]', 'IADD3 $v, PT, PT, $v, V3, RZ']) for m in LAD]
    init = [f"MOV R{r}, $a0" for r in range(32, 32 + k * regs)]
    initblk = '__sass__(in(a0), inout(v)) {\n            ' + '\n            '.join(init) + '\n        }'
    body = ''
    for i, b in enumerate(blocks):
        body += f'''
            __syncthreads();
            if (act) {{ unsigned t0 = zero, t1 = zero;
              __syncwarp();
            {b}
              if (lane == 0 && rep < 8) {{ O[({i} * 8 + rep) * 2] = t0; O[({i} * 8 + rep) * 2 + 1] = t1; }} }}'''
    aset = '\n    '.join(f'const unsigned a{j} = ta + {j * cols};' for j in range(k))
    return f'''
extern "C" __global__ void __launch_bounds__(512, 1)
tl_{tid_}(unsigned* out, const unsigned* __restrict__ prm, unsigned slot)
{{
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned zero = prm[lane];
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const bool act = (prm[32] >> warp) & 1u;
    const unsigned ta = tbase_s + (((warp % 4) * 32) << 16) + prm[64 + warp] + zero;
    {aset}
    unsigned* O = out + ((slot * gridDim.x + blockIdx.x) * 16 + warp) * 256;
    unsigned v = zero;
    if (act) {{
    {initblk}
    }}
    #pragma unroll 1
    for (unsigned rep = 0; rep < 8; ++rep) {{{body}
    }}
    if (act && lane == 0) O[255] = v;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase_s) : "memory");
}}
'''


def mix_kernel(tid_, spec):
    """tm_mix_<id>: per rung n (1..32), warps with bit set in prm[33] run the LD rung while the other active warps run the ST rung
    at the same time (same block index). O[(i*8+rep)*2] = t0, +1 = t1, i = rung index 0..5."""
    suf, n, pk, regs, cols, k = spec
    ldop = f"LDTM{suf}{numsuf(n)}"
    stop = f"STTM{suf}{numsuf(n)}"
    base = [32 + j * regs for j in range(k)]
    ur = [f'UV{j}' for j in range(k)]
    addr_in = ', '.join(f'in(a{j})' for j in range(k))
    r2ur = '\n            '.join(f'R2UR {ur[j]}, $a{j}' for j in range(k))
    def ld(i): j = i % k; return f'{ldop} R{base[j]}, tmem[{ur[j]}]'
    def st(i): j = i % k; return f'{stop} tmem[{ur[j]}], R{base[j]}'
    consume = [f'IADD3 $v, PT, PT, R{b}, R{b + regs - 1}, $v' for b in base]
    def blk(body):
        b = '\n            '.join(x for x in body if x)
        return f'''__sass__({addr_in}, out(t0), out(t1), inout(v)) {{
            {r2ur}
            NOP
            NOP
            CS2R.32 $t0, SR_CLOCKLO
            {b}
            CS2R.32 $t1, SR_CLOCKLO
        }}'''
    LAD = [1, 2, 4, 8, 16, 32]
    body = ''
    for i, m in enumerate(LAD):
        bl = blk([ld(q) for q in range(m)] + consume)
        bs = blk([st(q) for q in range(m)] + ['FENCE.VIEW.ASYNC.T', f'LDTM V3, tmem[{ur[0]}]', 'IADD3 $v, PT, PT, $v, V3, RZ'])
        body += f'''
            __syncthreads();
            if (act) {{ unsigned t0 = zero, t1 = zero;
              if (ldr) {{
              __syncwarp();
            {bl}
              }} else {{
              __syncwarp();
            {bs}
              }}
              if (lane == 0 && rep < 8) {{ O[({i} * 8 + rep) * 2] = t0; O[({i} * 8 + rep) * 2 + 1] = t1; }} }}'''
    init = [f"MOV R{r}, $a0" for r in range(32, 32 + k * regs)]
    initblk = '__sass__(in(a0), inout(v)) {\n            ' + '\n            '.join(init) + '\n        }'
    aset = '\n    '.join(f'const unsigned a{j} = ta + {j * cols};' for j in range(k))
    return f'''
extern "C" __global__ void __launch_bounds__(512, 1)
tm_mix_{tid_}(unsigned* out, const unsigned* __restrict__ prm, unsigned slot)
{{
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned zero = prm[lane];
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const bool act = (prm[32] >> warp) & 1u;
    const bool ldr = (prm[33] >> warp) & 1u;
    const unsigned ta = tbase_s + (((warp % 4) * 32) << 16) + prm[64 + warp] + zero;
    {aset}
    unsigned* O = out + ((slot * gridDim.x + blockIdx.x) * 16 + warp) * 256;
    unsigned v = zero;
    if (act) {{
    {initblk}
    }}
    #pragma unroll 1
    for (unsigned rep = 0; rep < 8; ++rep) {{{body}
    }}
    if (act && lane == 0) O[255] = v;
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase_s) : "memory");
}}
'''

SV = {}   # id: (ld op, st op)
for sid, suf in [('s32', ''), ('d64', '.16dp64bit'), ('d128', '.16dp128bit'), ('d256', '.16dp256bit'),
                 ('t0', '.16dp32bit_t0_t15'), ('t16', '.16dp32bit_t16_t31')]:
    SV[f'{sid}_x1'] = (f'LDTM{suf}', f'STTM{suf}')
    SV[f'{sid}_x2'] = (f'LDTM{suf}.x2', f'STTM{suf}.x2')
    SV[f'{sid}_x1_pk'] = (f'LDTM{suf}.PACK16BIT', f'STTM{suf}.EXPAND16BIT')
SV['s32_x2_pk'] = ('LDTM.x2.PACK16BIT', 'STTM.x2.EXPAND16BIT')
NEDIT = 16
for e in range(NEDIT): SV[f'e{e}'] = ('LDTM', 'STTM')

def sv_kernel(vid, ops):
    ldop, stop = ops
    rr = ', '.join(f'out(r{i})' for i in range(8))
    ss = ', '.join(f'in(s{i})' for i in range(8))
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
sv_{vid}(unsigned* out, const unsigned* __restrict__ prm)
{{
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned zero = prm[lane];
    const unsigned mode = prm[32], rel = prm[33];
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, lrow = (warp * 32) << 16;
    {{  unsigned v[32];
        for (unsigned cb = 0; cb < 512; cb += 32) {{
            for (unsigned i = 0; i < 32; ++i) {{ const unsigned code = (tid << 9) | (cb + i); v[i] = ((code ^ 0x5555u) << 16) | code; }}
            tmem_st32(tbase + lrow + cb, v);
        }}
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned ta = tbase + lrow + rel + zero;
    unsigned r0 = zero, r1 = zero, r2 = zero, r3 = zero, r4 = zero, r5 = zero, r6 = zero, r7 = zero;
    if (mode & 1u) {{
        __syncwarp();
        __sass__(in(ta), {rr}) {{
            R2UR UV0, $ta
            NOP
            NOP
            MOV R64, 0xeeee0000
            MOV R65, 0xeeee0001
            MOV R66, 0xeeee0002
            MOV R67, 0xeeee0003
            MOV R68, 0xeeee0004
            MOV R69, 0xeeee0005
            MOV R70, 0xeeee0006
            MOV R71, 0xeeee0007
            {ldop} R64, tmem[UV0]
            MOV $r0, R64
            MOV $r1, R65
            MOV $r2, R66
            MOV $r3, R67
            MOV $r4, R68
            MOV $r5, R69
            MOV $r6, R70
            MOV $r7, R71
        }}
        out[tid * 8 + 0] = r0; out[tid * 8 + 1] = r1; out[tid * 8 + 2] = r2; out[tid * 8 + 3] = r3;
        out[tid * 8 + 4] = r4; out[tid * 8 + 5] = r5; out[tid * 8 + 6] = r6; out[tid * 8 + 7] = r7;
    }}
    if (mode & 2u) {{
        const unsigned sb = ((0xC000u | (tid << 3)) << 16) | (0x4000u | (tid << 3)) | zero;
        const unsigned s0 = sb, s1 = sb + 0x10001u, s2 = sb + 0x20002u, s3 = sb + 0x30003u,
                       s4 = sb + 0x40004u, s5 = sb + 0x50005u, s6 = sb + 0x60006u, s7 = sb + 0x70007u;
        __syncwarp();
        __sass__(in(ta), {ss}) {{
            R2UR UV0, $ta
            NOP
            NOP
            MOV R64, $s0
            MOV R65, $s1
            MOV R66, $s2
            MOV R67, $s3
            MOV R68, $s4
            MOV R69, $s5
            MOV R70, $s6
            MOV R71, $s7
            {stop} tmem[UV0], R64
            FENCE.VIEW.ASYNC.T
        }}
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    for (unsigned cb = 0; cb < 128; cb += 32) {{
        unsigned v[32]; tmem_ld32(tbase + lrow + cb, v);
        for (unsigned i = 0; i < 32; ++i) out[1024 + tid * 128 + cb + i] = v[i];
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}}
'''

def header():
    exec(open('gen_sem.py').read().split("def emit(forms)")[0], g := {})
    return g['HDR']

if __name__ == '__main__':
    which = sys.argv[1]
    H = header()
    if which == 'mix':
        sys.stdout.write(H + ''.join(mix_kernel(k, TSH[k]) for k in ['s32_x32_k2', 's32_x8_k2', 's32_x2_k2']))
    elif which == 'tlpad':
        sel = ['s32_x1_k1', 's32_x1_k2', 's32_x32_k2', 'd256_x2_k2', 's32_x8_k2']
        sys.stdout.write(H + ''.join(tl_kernel(k, TSH[k], pad=16) for k in sel))
    elif which == 'tl':
        sys.stdout.write(H + ''.join(tl_kernel(k, v) for k, v in TSH.items()))
    else:
        sys.stdout.write(H + ''.join(sv_kernel(k, v) for k, v in SV.items()))
