#!/usr/bin/env python3
"""gen_mma2.py: (1) multi-issuer MMA ladder: nissue warps (1..4) per CTA, each its own D (dt + w*dstride) and mbarrier,
started together; (2) collector-reuse bodies (A_KEEP/A_REUSE); (3) LDTM-poll datapath latency probe.
cfg row (16 u32): 0 idesc 1 a_off 2 a_lo 3 a_hi 4 b_off 5 b_lo 6 b_hi 7 d_rel 8 at_rel 9 sfa 10 sfb 11 dstride
 12 nissue 13 ladder(4xu8) 14 nreps 15 probe col (latency kernel) / unused
res: [(cta*ncfg + c) * 256 + warp * 64 + 2*(p*4+r) + {0 issue,1 done}]"""
import sys
sys.path.insert(0, '.')
_src = open('gen_mma.py').read().replace("if __name__ == '__main__':", 'if False:')
exec(_src)

MODS = {'plain': ('', ''), 'akeep': ('.A_REUSE.A_KEEP', ''), 'alast': ('.A_REUSE', ''), 'afill': ('.A_KEEP', ''),
        'bkeep': ('', '.B_REUSE.B_KEEP')}

def ladder_kernel(form, mod, unroll=16):
    amod, bmod = MODS[mod]
    setup = '\n            '.join(setup_lines(form))
    body = '\n            '.join([mma_line(form, amod=amod, bmod=bmod)] * unroll)
    clr = mma_line(form, acc='!UPT', amod=('.A_KEEP' if mod in ('akeep', 'alast') else ''), bmod=('.B_KEEP' if mod == 'bkeep' else ''))
    blk = lambda pre, core: f'''__sass__({BINDERS}, in(iters), out(t0), out(t1), out(t2)) {{
            {setup}
            {pre}
            CS2R.32 $t0, SR_CLOCKLO
        {core}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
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
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
mm2_{form}_{mod}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar[4];
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    if (tid < 4) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar[tid])) : "memory");
    if (tid == 0) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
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
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 16 * c;
        unsigned* R = res + 256 * (blockIdx.x * ncfg + c) + 64 * warp;
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned nissue = C[12], ladder = C[13], nreps = C[14];
        const unsigned dt = tbase + C[7] + warp * C[11], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = 0u, d1 = dt, d2 = dt, d3 = dt;
        const unsigned bar = smem_u32(&mbar[warp]);
        const bool issuer = warp < nissue;
        {{   // clear (and fill collectors)
            unsigned t0 = 0, t1 = 0, t2 = 0, iters = C[15];
            __syncthreads();
            if (issuer) {{
                __syncwarp();
                {blk('MOV V0, $iters', clr)}
            }}
            phase ^= 1; ph31 = phase << 31;
        }}
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {{
            const unsigned iters = (ladder >> (8 * p)) & 0xff;
            if (!iters) continue;
            #pragma unroll 1
            for (unsigned r = 0; r < nreps; ++r) {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                __syncthreads();
                if (issuer) {{
                    __syncwarp();
                    {blk('MOV V0, $iters', loop_core)}
                    if (lane == 0) {{ R[2 * (p * 4 + r)] = t1 - t0; R[2 * (p * 4 + r) + 1] = t2 - t0; }}
                }}
                phase ^= 1; ph31 = phase << 31;
            }}
        }}
        __syncthreads();
        {{
            unsigned v0; asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v0) : "r"(tbase + ((warp * 32) << 16) + C[7]) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (blockIdx.x == 0 && lane == 0) dump[c * 4 + warp] = v0;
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

def latency_kernel(form):
    """LDTM-poll: after one MMA (!UPT) into D (pre-filled with sentinel), warp 0 polls TMEM lane 0 col (probe)
    until the value changes. t_first = issue -> first changed read. Then commit+wait (also timed: t_bar)."""
    setup = '\n            '.join(setup_lines(form))
    first = mma_line(form, acc='!UPT')
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
lat_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena), bar = smem_u32(&mbar);
    {{
        const unsigned lrow = (warp * 32) << 16;
        unsigned v[32];
        for (int i = 0; i < 32; ++i) v[i] = fill_sf;
        for (int cb = 256; cb < 384; cb += 32) tmem_st32(tbase + lrow + cb, v);
        for (int i = 0; i < 32; ++i) v[i] = fill_a;
        for (int cb = 384; cb < 512; cb += 32) tmem_st32(tbase + lrow + cb, v);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }}
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg * 8; ++c) {{
        const unsigned* C = cfgs + 16 * (c / 8);
        unsigned* R = res + 4 * (blockIdx.x * ncfg * 8 + c);
        // sentinel into D cols 0..255 (all lanes), make it visible to the tensor core
        {{
            const unsigned lrow = (warp * 32) << 16;
            unsigned v[32];
            for (int i = 0; i < 32; ++i) v[i] = C[14];
            for (int cb = 0; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = 0u, d1 = dt, d2 = dt, d3 = dt, probe = dt + C[15], sent = C[14];
        if (warp == 0) {{
            unsigned t0 = 0, t1 = 0, t2 = 0, polls = 0;
            __syncwarp();
            __sass__({BINDERS}, in(probe), in(sent), out(t0), out(t1), out(t2), out(polls)) {{
            {setup}
            R2UR UV7, $probe
            MOV $polls, RZ
            CS2R.32 $t0, SR_CLOCKLO
            {first}
        poll:
            LDTM V2, tmem[UV7]
            IADD3 $polls, PT, PT, $polls, 0x1, RZ
            ISETP.NE.U32.AND VP1, PT, V2, $sent, PT
            VOTE.ANY V4, PT, VP1
            ISETP.EQ.U32.AND VP2, PT, V4, RZ, PT
            @VP2 BRA poll
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
            }}
            if (lane == 0) {{ R[0] = t1 - t0; R[1] = t2 - t0; R[2] = polls; }}
        }}
        phase ^= 1; ph31 = phase << 31;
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

def emit2(ladders, lats):
    return HEADER + ''.join(ladder_kernel(f, m) for f, m in ladders) + ''.join(latency_kernel(f) for f in lats)

if __name__ == '__main__':
    L = [('h_ss', 'plain'), ('h_ss', 'akeep'), ('h_ss', 'alast'), ('h_ts', 'plain'),
         ('hws_ss', 'bkeep'), ('hws_ss', 'plain'), ('o4_ss', 'plain'), ('q_ss', 'plain')]
    T = ['h_ss', 'h_ts', 'q_ss', 'o4_ss', 'i_ss', 'qs_ss']
    sys.stdout.write(emit2(L, T))
