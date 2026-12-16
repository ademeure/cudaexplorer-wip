#!/usr/bin/env python3
"""gen_sem2c.py: cta_group::2 semantics instrument (2-CTA cluster). Per cfg (sem cfg row, gen_sem.py), each CTA rank r loads
smem image 2*C[15]+r and TMEM image 2*C[15]+r (cols 256..511), fills D cols [0,256) with the sentinel; rank 0 warp 0 issues
1 or 2 UTC*MMA.2CTA (first !UPT, second UPT), commits with UTCBAR.2CTA.MULTICAST [bar], URZ, mask; both ranks wait on their
own mbarrier; each rank dumps its TMEM lanes 0..127 x cols [0, ncols) to out[(cfg*2 + rank)][128][256].
cfg word 12 = nmma (low 8 bits) | multicast mask << 8."""
import sys
sys.path.insert(0, '<scratch>/tc5/x_sparse')
_src = open('<scratch>/tc5/x_sparse/gen_sem.py').read()
_src = _src[:_src.rindex("if __name__ == '__main__':")]   # drop gen_sem's own main block only
exec(_src)   # FORMS, mma_line, setup_lines, BINDERS, HEADER, HDR (with tmem_ld32)
OP2 = {'UTCHMMA': 'UTCHMMA.2CTA', 'UTCIMMA': 'UTCIMMA.2CTA', 'UTCQMMA': 'UTCQMMA.2CTA', 'UTCOMMA': 'UTCOMMA.2CTA', 'UTCOMMA.4X': 'UTCOMMA.2CTA.4X'}
def mma2(form, acc):
    l = mma_line(form, acc=acc); op = FORMS[form][0]
    return OP2[op] + l[len(op):]
def kernel2c(form):
    setup = '\n            '.join(setup_lines(form) + ['R2UR UV7, $mask'])
    first = mma2(form, '!UPT'); second = mma2(form, 'UPT')
    blk = lambda body: f'''__sass__({BINDERS}, in(mask), out(t0), out(t1), out(t2)) {{
            {setup}
            CS2R.32 $t0, SR_CLOCKLO
            {body}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR.2CTA.MULTICAST [UV1], URZ, UV7
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}'''
    wait_only = '''__sass__(in(bar), in(ph31), out(t2)) {
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }'''
    return f'''
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
sem2c_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ out, unsigned* __restrict__ tim,
           const unsigned* __restrict__ simg, const unsigned* __restrict__ timg)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, bar = smem_u32(&mbar), abase = smem_u32(arena);
    const unsigned lrow = (warp * 32) << 16;
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 16 * c;
        const unsigned img = C[15] * 2 + rank;
        for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[img * (96 * 1024 / 4) + i];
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
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned idesc = C[0], aoff = C[1] & 0x7fffffffu;
        const unsigned alo = C[2] | (((abase + aoff) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned d1 = dt, d2 = dt, d3 = dt, mask = C[12] >> 8;
        unsigned t0 = 0, t1 = 0, t2 = 0;
        if (warp == 0) {{
            __syncwarp();
            if (rank == 0) {{
                if ((C[12] & 0xff) >= 2) {{
                    {blk(first + chr(10) + '            ' + second)}
                }} else {{
                    {blk(first)}
                }}
            }} else {{
                {wait_only}
            }}
            phase ^= 1; ph31 = phase << 31;
            if (lane == 0) {{ tim[3 * (2 * c + rank)] = t1 - t0; tim[3 * (2 * c + rank) + 1] = t2 - t0; tim[3 * (2 * c + rank) + 2] = 0x5e5e0000u | c; }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {{
            const unsigned ncols = C[13];
            unsigned* O = out + ((size_t)c * 2 + rank) * 128 * 256 + (size_t)tid * 256;
            for (unsigned cb = 0; cb < ncols; cb += 32) {{
                unsigned v[32];
                tmem_ld32(tbase + lrow + cb, v);
                for (int i = 0; i < 32; ++i) O[cb + i] = v[i];
            }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}}
'''
if __name__ == '__main__':
    forms = sys.argv[1].split(',')
    sys.stdout.write(HDR + ''.join(kernel2c(f) for f in forms))
