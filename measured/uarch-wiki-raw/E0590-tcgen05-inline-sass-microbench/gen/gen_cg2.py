#!/usr/bin/env python3
"""gen_cg2.py: cta_group::2 ladder (2-CTA cluster). cfg rows as tcmma (gen_mma.py); res as tcmma, per cluster (rank 0 times).
Rank 0 issues UTC*MMA.2CTA; commit = UTCBAR.2CTA.MULTICAST [bar], URZ, mask(=3); both ranks wait on their own barrier."""
import sys
sys.path.insert(0, '.')
_src = open('gen_mma.py').read().replace("if __name__ == '__main__':", 'if False:')
exec(_src)
OP2 = {'UTCHMMA': 'UTCHMMA.2CTA', 'UTCIMMA': 'UTCIMMA.2CTA', 'UTCQMMA': 'UTCQMMA.2CTA', 'UTCOMMA': 'UTCOMMA.2CTA', 'UTCOMMA.4X': 'UTCOMMA.2CTA.4X'}
def mma2(form, acc='UPT'):
    l = mma_line(form, acc=acc)
    op = FORMS[form][0]
    return OP2[op] + l[len(op):]
def kernel2(form, unroll=16):
    setup = '\n            '.join(setup_lines(form) + ['R2UR UV7, $mask'])
    body = '\n            '.join([mma2(form)] * unroll)
    blk = lambda pre, core: f'''__sass__({BINDERS}, in(mask), in(iters), out(t0), out(t1), out(t2)) {{
            {setup}
            {pre}
            CS2R.32 $t0, SR_CLOCKLO
        {core}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR.2CTA.MULTICAST [UV1], URZ, UV7
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}'''
    loop_core = f'''loop:
            {body}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop'''
    wait_only = f'''__sass__(in(bar), in(ph31), out(t2)) {{
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}'''
    return f'''
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
cg2_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena);
    {{
        const unsigned lrow = (warp * 32) << 16;
        unsigned v[32];
        for (int i = 0; i < 32; ++i) v[i] = fill_sf;
        for (int cb = 256; cb < 384; cb += 32) tmem_st32(tbase + lrow + cb, v);
        for (int i = 0; i < 32; ++i) v[i] = fill_a;
        for (int cb = 384; cb < 512; cb += 32) tmem_st32(tbase + lrow + cb, v);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 16 * c;
        unsigned* R = res + 64 * ((blockIdx.x / 2) * ncfg + c);
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = 0u, d1 = dt, d2 = dt, d3 = dt, mask = C[11];
        const unsigned ladder = C[13], flags = C[14];
        const unsigned nreps = (flags >> 8) & 0xff ? ((flags >> 8) & 0xff) : 3;
        const unsigned bar = smem_u32(&mbar);
        unsigned nmma = 1;
        #pragma unroll 1
        for (int p = -1; p < 4; ++p) {{
            const unsigned iters = p < 0 ? (C[15] & 0xff) : ((ladder >> (8 * p)) & 0xff);
            if (!iters) continue;
            #pragma unroll 1
            for (unsigned r = 0; r < (p < 0 ? 1u : nreps); ++r) {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
                if (warp == 0) {{
                    __syncwarp();
                    if (rank == 0) {{
                        {blk('MOV V0, $iters', loop_core)}
                    }} else {{
                        {wait_only}
                    }}
                    if (rank == 0 && lane == 0 && p >= 0) {{ R[2 * (p * 4 + r)] = t1 - t0; R[2 * (p * 4 + r) + 1] = t2 - t0; }}
                }}
                phase ^= 1; ph31 = phase << 31;
                nmma += iters * 16;
            }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (warp == 0) {{
            unsigned v0, v1;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v0) : "r"(dt) : "memory");
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v1) : "r"(dt + ((flags >> 16) & 0xff)) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (lane == 0 && blockIdx.x < 2) {{ dump[(c * 2 + rank) * 2] = v0; dump[(c * 2 + rank) * 2 + 1] = v1; }}
            if (lane == 0 && rank == 0) {{ R[60] = nmma; R[61] = v0; R[62] = v1; unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); R[63] = smid; }}
        }}
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}}
'''
if __name__ == '__main__':
    forms = sys.argv[1].split(',') if len(sys.argv) > 1 else ['h_ss', 'h_ts', 'q_ss', 'i_ss', 'qs_ss', 'o2_ss', 'o4_ss', 'o4_ts']
    sys.stdout.write(HEADER + ''.join(kernel2(f) for f in forms))
