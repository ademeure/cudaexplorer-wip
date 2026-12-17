#!/usr/bin/env python3
"""gen_sem.py: tcgen05 semantics instrument. Per cfg: copy a host smem image (96 KiB) into the arena,
STTM a host TMEM image into columns [256,512) (all 128 lanes), fill D columns [0, ncols) with a sentinel,
run 1 or 2 MMAs (first !UPT, second UPT) in inline SASS, commit, wait, and dump TMEM lanes 0..127 x cols [0, ncols).

cfg row (16 x u32): 0 idesc  1 a_off|0x80000000=TS  2 a_lo_tmpl 3 a_hi 4 b_off 5 b_lo_tmpl 6 b_hi 7 d_rel 8 a_tmem_rel
 9 sfa_rel 10 sfb_rel 11 meta_rel (0xffffffff none) 12 nmma (1|2) 13 ncols to dump (<=256, multiple of 32) 14 sentinel 15 img index
images: smem images [nimg][96 KiB], tmem images [nimg][128 lanes][256 cols] u32
out: per cfg [128 lanes][ncols] u32 at cfg * 128 * 256
"""
import sys
sys.path.insert(0, '.')
_src = open('gen_mma.py').read().replace("if __name__ == '__main__':", 'if False:')
exec(_src)   # FORMS, mma_line, setup_lines, BINDERS, HEADER
_mma_kernel = kernel

def kernel(form):
    setup = '\n            '.join(setup_lines(form))
    first = mma_line(form, acc='!UPT'); second = mma_line(form, acc='UPT')
    blk = lambda body: f'''__sass__({BINDERS}, out(t0), out(t1), out(t2)) {{
            {setup}
            CS2R.32 $t0, SR_CLOCKLO
            {body}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}'''
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
sem_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ out, unsigned* __restrict__ tim,
           const unsigned* __restrict__ simg, const unsigned* __restrict__ timg)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, bar = smem_u32(&mbar), abase = smem_u32(arena);
    const unsigned lrow = (warp * 32) << 16;
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 16 * c;
        const unsigned img = C[15];
        // smem image
        for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[img * (96 * 1024 / 4) + i];
        // tmem image: cols 256..511 of this warp's 32 lanes; and D sentinel in cols [0, ncols)
        {{
            unsigned v[32];
            const unsigned* T = timg + (size_t)img * 128 * 256 + (size_t)tid * 256;
            for (int cb = 0; cb < 256; cb += 32) {{
                for (int i = 0; i < 32; ++i) v[i] = T[cb + i];
                tmem_st32(tbase + lrow + 256 + cb, v);
            }}
            for (int i = 0; i < 32; ++i) v[i] = C[14];
            for (unsigned cb = 0; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned idesc = C[0], aoff = C[1] & 0x7fffffffu;
        const unsigned alo = C[2] | (((abase + aoff) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned d1 = dt, d2 = dt, d3 = dt;
        unsigned t0 = 0, t1 = 0, t2 = 0;
        if (warp == 0) {{
            __syncwarp();
            if (C[12] >= 2) {{
                {blk(first + chr(10) + '            ' + second)}
            }} else {{
                {blk(first)}
            }}
            phase ^= 1; ph31 = phase << 31;
            if (lane == 0) {{ tim[3 * c] = t1 - t0; tim[3 * c + 1] = t2 - t0; tim[3 * c + 2] = 0x5e5e0000u | c; }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {{
            const unsigned ncols = C[13];
            unsigned* O = out + (size_t)c * 128 * 256 + (size_t)tid * 256;
            for (unsigned cb = 0; cb < ncols; cb += 32) {{
                unsigned v[32];
                tmem_ld32(tbase + lrow + cb, v);
                for (int i = 0; i < 32; ++i) O[cb + i] = v[i];
            }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}}
'''

HDR = HEADER + r'''
__device__ __forceinline__ void tmem_ld32(unsigned t, unsigned (&v)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
                   "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]),
                   "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
                   "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
                 : "r"(t) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}
'''

def emit(forms):
    return HDR + ''.join(kernel(f) for f in forms)

if __name__ == '__main__':
    sys.stdout.write(emit(sys.argv[1].split(',')))
