#!/usr/bin/env python3
"""gen_mv.py (x_p14_cp_mma_maps): LDTM/STTM register <-> TMEM value maps up to .x128, full 512-column TMEM check.
mv_<id>(out, prm, slot): 128 threads (warp w -> lane quadrant w). TMEM lanes 0..127 x cols 0..511 filled with
  F(l,c) = ((code^0x5555)<<16)|code, code = l<<9|c (unique; hi^lo = 0x5555).
  prm[32] mode: bit0 LD: R64..R191 preset 0xeeee0000|i, LDTM<op> R64, tmem[UV0(+imm)] at ta = tbase + (32w<<16) + prm[33];
                 all 128 registers -> smem (STS) -> O[tid*128 + i]; then TMEM vs F: changed count O[16384], list O[16400..) (<=256 pairs).
                bit1 ST: R64..R191 = S(tid,i) (LDS from smem), lo = 0x4000|tid<<7|i, hi = lo^0xA5A5 (hi^lo = 0xA5A5, never a fill value),
                 STTM<op> tmem[UV0(+imm)], R64; FENCE.VIEW.ASYNC.T; wait::st; TMEM vs F over all 128 x 512 cells:
                 changed count O[16385], list O[16928 + 2k] = lane<<16|col, O[16929 + 2k] = value (k < 16640).
  O = out + slot * STRIDE."""
import sys
STRIDE = 50240
RB = 64   # raw register base (R32.. collided with compiler-live registers: REFUSED_BIND, build1_fail_R32.log)
LDLIST, STLIST, LDMAX, STMAX = 16400, 16928, 256, 16640
MV = {}   # id: (ld op, st op, imm)
SUF = {'s32': '', 'd64': '.16dp64bit', 'd128': '.16dp128bit', 'd256': '.16dp256bit', 't0': '.16dp32bit_t0_t15', 't16': '.16dp32bit_t16_t31'}
RPX = {'s32': 1, 'd64': 1, 'd128': 2, 'd256': 4, 't0': 1, 't16': 1}
def nsuf(n): return '' if n == 1 else f'.x{n}'
def add(sid, n, pk=False, imm=''):
    vid = f'{sid}_x{n}' + ('_pk' if pk else '') + ('_i' + imm[1:] if imm else '')
    MV[vid] = (f'LDTM{SUF[sid]}{nsuf(n)}' + ('.PACK16BIT' if pk else ''), f'STTM{SUF[sid]}{nsuf(n)}' + ('.EXPAND16BIT' if pk else ''), imm)
for sid in SUF:
    for n in (4, 8, 16, 32, 64, 128):
        if n * RPX[sid] <= 128: add(sid, n)
for sid in ('d64', 'd128', 'd256'): add(sid, 2); add(sid, 1, pk=True)
for sid in ('d256', 't0', 't16', 's32'): add(sid, 1)
add('s32', 2)
add('s32', 1, imm='+0x100')

def mv_kernel(vid, ops):
    ldop, stop, imm = ops
    regs = range(RB, RB + 128)
    preset = '\n            '.join(f'MOV R{r}, 0xeeee{r - RB:04x}' for r in regs)
    sts = '\n            '.join(f'STS [V0+0x{(r - RB) * 512:x}], R{r}' if r > RB else f'STS [V0], R{RB}' for r in regs)
    lds = '\n            '.join(f'LDS R{r}, [V0+0x{(r - RB) * 512:x}]' if r > RB else f'LDS R{RB}, [V0]' for r in regs)
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
mv_{vid}(unsigned* out, const unsigned* __restrict__ prm, unsigned slot)
{{
    extern __shared__ __align__(16) unsigned smv[];
    __shared__ unsigned tbase_s, nld_s, nst_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned zero = prm[lane];
    const unsigned mode = prm[32], rel = prm[33];
    unsigned* O = out + (size_t)slot * {STRIDE};
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    if (tid == 0) {{ nld_s = 0; nst_s = 0; }}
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
    const unsigned sa = smem_u32(smv) + tid * 4;
    if (mode & 1u) {{
        __syncwarp();
        __sass__(in(ta), in(sa)) {{
            R2UR UV0, $ta
            MOV V0, $sa
            NOP
            NOP
            {preset}
            {ldop} R{RB}, tmem[UV0{imm}]
            {sts}
        }}
        __syncwarp();
        for (unsigned i = 0; i < 128; ++i) O[tid * 128 + i] = smv[i * 128 + tid];
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (unsigned cb = 0; cb < 512; cb += 32) {{
            unsigned v[32]; tmem_ld32(tbase + lrow + cb, v);
            for (unsigned i = 0; i < 32; ++i) {{
                const unsigned code = (tid << 9) | (cb + i), f = ((code ^ 0x5555u) << 16) | code;
                if (v[i] != f) {{ const unsigned k = atomicAdd(&nld_s, 1u); if (k < {LDMAX}) {{ O[{LDLIST} + 2 * k] = (tid << 16) | (cb + i); O[{LDLIST} + 2 * k + 1] = v[i]; }} }}
            }}
        }}
        __syncthreads();
        if (tid == 0) O[16384] = nld_s;
    }}
    if (mode & 2u) {{
        __syncthreads();
        for (unsigned i = 0; i < 128; ++i) {{ const unsigned lo = 0x4000u | (tid << 7) | i; smv[i * 128 + tid] = (((lo ^ 0xA5A5u) << 16) | lo) ^ zero; }}
        __syncthreads();
        __syncwarp();
        __sass__(in(ta), in(sa)) {{
            R2UR UV0, $ta
            MOV V0, $sa
            NOP
            NOP
            {lds}
            {stop} tmem[UV0{imm}], R{RB}
            FENCE.VIEW.ASYNC.T
        }}
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        for (unsigned cb = 0; cb < 512; cb += 32) {{
            unsigned v[32]; tmem_ld32(tbase + lrow + cb, v);
            for (unsigned i = 0; i < 32; ++i) {{
                const unsigned code = (tid << 9) | (cb + i), f = ((code ^ 0x5555u) << 16) | code;
                if (v[i] != f) {{ const unsigned k = atomicAdd(&nst_s, 1u); if (k < {STMAX}) {{ O[{STLIST} + 2 * k] = (tid << 16) | (cb + i); O[{STLIST} + 2 * k + 1] = v[i]; }} }}
            }}
        }}
        __syncthreads();
        if (tid == 0) O[16385] = nst_s;
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}}
'''

def emit_kernels():
    return ''.join(mv_kernel(k, v) for k, v in MV.items())

if __name__ == '__main__':
    exec(open('gen_sem.py').read().split("def emit(forms)")[0], g := {})
    sys.stdout.write(g['HDR'] + emit_kernels())
    sys.stderr.write(f'{len(MV)} kernels: {list(MV)}\n')
