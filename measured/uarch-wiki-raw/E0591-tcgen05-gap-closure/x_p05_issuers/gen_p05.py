#!/usr/bin/env python3
"""gen_p05.py (package p05_issuers, artifact tc5x_p05_issuers_1). One source, three kernel families; SASS cores are
byte-identical to the mm2 / two_* kernels that built before (gen_mma2.ladder_kernel, gen_coll2.two_kernel); only C++ changed.

(A) mm3_<form>_<mod>: multi-issuer ladder (nissue warps), per-warp DISTINCT operands, ABSOLUTE SR_CLOCKLO stamps, every issuer's D read.
  params: cfgs, ncfg, res, dump, f0..f11 (12 smem regions of 8 KiB, region r filled with u32 f_r), fsf (TMEM cols 256..383),
          ft0..ft3 (TMEM cols 384+32w .. +31 = per-warp TS A region w)
  cfg row (32 u32): 0 idesc 1 a_off 2 a_lo 3 a_hi 4 b_off 5 b_lo 6 b_hi 7 d_rel 8 at_rel 9 sfa_rel 10 sfb_rel 11 dstride
     12 nissue 13 ladder(4xu8) 14 nreps 15 clear iters (=1, runtime) 16 a_wstride (smem bytes) 17 at_wstride (TMEM cols)
     18 ncol (readback cols 0 and ncol-1 of each issuer's D) 19 b_wstride (bytes) 20..23 expected u32 of issuer 0..3 (lanes 0..nl-1 of
     every quadrant, cols 0 and ncol-1) 24 nl (#valid lanes per 32-lane quadrant) 25 sentinel col count S (D cols [0,S) := sentinel
     0x7fc0dead in all lanes before the clear) 26..31 unused
  res row per (cta,cfg) 512 u32, block of 128 per warp w (issuer w for timing, lane quadrant w for readback):
     [2*(p*4+r)] t1-t0 [+1] t2-t0 ; [32+2*(p*4+r)] t0 abs [+1] t2 abs ; [64] clear t0 abs [65] clear t2 abs [66] smid
     [80+2*i] lane-0 value of issuer i's D col 0 in quadrant w, [81+2*i] col ncol-1 ; [88+i] #lanes (of nl) in quadrant w where
     col0 or col ncol-1 != expected[i] ; [92+i] #lanes (of nl) where col0 or col ncol-1 == sentinel
  dump (blockIdx 0 only): [(c*4+i)*256 + 2*lane + {0,1}] = issuer i D col 0 / col ncol-1, lane 0..127
(B) two3_<form>[_ak]: two co-resident CTAs (__launch_bounds__(128,2), 256-col alloc + relinquish), per-SM rendezvous before every block,
  ABSOLUTE stamps per rung, rank = arrival order at the first rendezvous, single reps with a programmable partner load.
  cfg row (16 u32): as gen_coll2.two_kernel (0..8, 12 want, 13 ladder, 14 nreps | clear iters<<8, 15 colN) plus
     11 partner word: single rep r (0..3): rank-0 CTA issues 1 MMA; rank>=1 CTA issues ((C[11] >> 8r) & 0xff) MMAs (0 = idle, skips)
  res row per (cta,cfg) 128 u32: [2*(p*4+r)] t1-t0 [+1] t2-t0 ; [32+2*(p*4+r)] t0 abs [+1] t2 abs ; [64+2r] single issue [+1] single done
     (rel) ; [72+2r] single t0 abs [+1] t2 abs ; [80] clear t0 abs [81] clear t2 abs ; [82] rank ; [83] single iters of this CTA (packed u8x4)
     [96] gts [97] gte [98] want [99] seen [100] smid [101] tmo [102] tbase [103] nmma [104] bad [105] v0 [106] v1 [107] blockIdx
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_src = open(os.path.join(HERE, 'gen_mma.py')).read().replace("if __name__ == '__main__':", 'if False:')
exec(_src)
_ml0 = mma_line

MODS = {'plain': ('', ''), 'akeep': ('.A_REUSE.A_KEEP', '')}

def tblk(setup, pre, core):
    return f'''__sass__({BINDERS}, in(iters), out(t0), out(t1), out(t2)) {{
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

def loop_core(line, unroll=16):
    body = '\n            '.join([line] * unroll)
    return f'''loop:
            {body}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop'''

def mm3_kernel(form, mod):
    amod, bmod = MODS[mod]
    setup = '\n            '.join(setup_lines(form))
    clr = _ml0(form, acc='!UPT', amod=('.A_KEEP' if mod == 'akeep' else ''))
    core = loop_core(_ml0(form, amod=amod, bmod=bmod))
    fparams = ', '.join('unsigned f%d' % i for i in range(12))
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
mm3_{form}_{mod}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           {fparams}, unsigned fsf, unsigned ft0, unsigned ft1, unsigned ft2, unsigned ft3)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar[4];
    __shared__ unsigned tbase_s;
    __shared__ unsigned FT_s[12];
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (tid == 0) {{ FT_s[0] = f0; FT_s[1] = f1; FT_s[2] = f2; FT_s[3] = f3; FT_s[4] = f4; FT_s[5] = f5; FT_s[6] = f6; FT_s[7] = f7;
                    FT_s[8] = f8; FT_s[9] = f9; FT_s[10] = f10; FT_s[11] = f11; }}
    __syncthreads();
    #pragma unroll 1
    for (unsigned i = tid; i < ARENA_WORDS; i += 128) ((unsigned*)arena)[i] = FT_s[i >> 11];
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
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    {{
        const unsigned lrow = (warp * 32) << 16;
        unsigned v[32];
        for (int i = 0; i < 32; ++i) v[i] = fsf;
        for (int cb = 256; cb < 384; cb += 32) tmem_st32(tbase + lrow + cb, v);
        for (int i = 0; i < 32; ++i) v[i] = ft0;
        tmem_st32(tbase + lrow + 384, v);
        for (int i = 0; i < 32; ++i) v[i] = ft1;
        tmem_st32(tbase + lrow + 416, v);
        for (int i = 0; i < 32; ++i) v[i] = ft2;
        tmem_st32(tbase + lrow + 448, v);
        for (int i = 0; i < 32; ++i) v[i] = ft3;
        tmem_st32(tbase + lrow + 480, v);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 32 * c;
        unsigned* R = res + 512 * (blockIdx.x * ncfg + c) + 128 * warp;
        {{   // sentinel into D cols [0, C[25])
            const unsigned lrow = (warp * 32) << 16, S = C[25];
            unsigned v[32];
            for (int i = 0; i < 32; ++i) v[i] = 0x7fc0deadu;
            #pragma unroll 1
            for (unsigned cb = 0; cb < S; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1] + warp * C[16]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4] + warp * C[19]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned nissue = C[12], ladder = C[13], nreps = C[14], ncol = C[18], nl = C[24];
        const unsigned dt = tbase + C[7] + warp * C[11], at = tbase + C[8] + warp * C[17], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = 0u, d1 = dt, d2 = dt, d3 = dt;
        const unsigned bar = smem_u32(&mbar[warp]);
        const bool issuer = warp < nissue;
        {{
            unsigned t0 = 0, t1 = 0, t2 = 0, iters = C[15];
            __syncthreads();
            if (issuer) {{
                __syncwarp();
                {tblk(setup, 'MOV V0, $iters', clr)}
                if (lane == 0) {{ R[64] = t0; R[65] = t2; R[66] = smid; }}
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
                    {tblk(setup, 'MOV V0, $iters', core)}
                    if (lane == 0) {{ R[2 * (p * 4 + r)] = t1 - t0; R[2 * (p * 4 + r) + 1] = t2 - t0;
                                      R[32 + 2 * (p * 4 + r)] = t0; R[33 + 2 * (p * 4 + r)] = t2; }}
                }}
                phase ^= 1; ph31 = phase << 31;
            }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        #pragma unroll 1
        for (unsigned w = 0; w < 4; ++w) {{
            if (w >= nissue) break;
            const unsigned base = tbase + ((warp * 32) << 16) + C[7] + w * C[11];
            unsigned v0, v1;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v0) : "r"(base) : "memory");
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v1) : "r"(base + ncol - 1) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            const unsigned ex = C[20 + w];
            const bool valid = lane < nl;
            const unsigned nbad = __popc(__ballot_sync(0xffffffffu, valid && (v0 != ex || v1 != ex)));
            const unsigned nsen = __popc(__ballot_sync(0xffffffffu, valid && (v0 == 0x7fc0deadu || v1 == 0x7fc0deadu)));
            if (lane == 0) {{ R[80 + 2 * w] = v0; R[81 + 2 * w] = v1; R[88 + w] = nbad; R[92 + w] = nsen; }}
            if (blockIdx.x == 0) {{ dump[(c * 4 + w) * 256 + 2 * (warp * 32 + lane)] = v0; dump[(c * 4 + w) * 256 + 2 * (warp * 32 + lane) + 1] = v1; }}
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

def two3_kernel(form, ak=False):
    setup = '\n            '.join(setup_lines(form))
    if ak:
        line = _ml0(form, amod='.A_REUSE.A_KEEP'); clr = _ml0(form, acc='!UPT', amod='.A_KEEP')
    else:
        line = _ml0(form); clr = _ml0(form, acc='!UPT')
    name = f'two3_{form}' + ('_ak' if ak else '')
    return f'''
extern "C" __global__ void __launch_bounds__(128, 2)
{name}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s, tmo_s, seen_s, rank_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    #pragma unroll 1
    for (unsigned i = tid; i < ARENA_WORDS; i += 128) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(smem_u32(&tbase_s)) : "memory");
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
    const unsigned tbase = tbase_s, bar = smem_u32(&mbar), abase = smem_u32(arena);
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    {{
        const unsigned lrow = (warp * 32) << 16;
        unsigned v[32];
        for (int i = 0; i < 32; ++i) v[i] = fill_a;
        for (int cb = 128; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 16 * c;
        unsigned* R = res + 128 * (blockIdx.x * ncfg + c);
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase, sfb = tbase;
        const unsigned meta = 0u, d1 = dt, d2 = dt, d3 = dt;
        const unsigned want = C[12], ladder = C[13], nreps = C[14] & 0xff, colN = C[15], pw = C[11];
        unsigned* ctr = dump + c * 256 + smid;
        unsigned k = 0, nmma = 1, sit = 0;
        if (tid == 0) {{ tmo_s = 0; seen_s = 0; rank_s = atomicAdd(ctr, 1u); }}
        __syncthreads();
        const unsigned gts = gtimer_lo();
        const unsigned rank = rank_s;
        ++k; sm_wait(ctr, want * k, &tmo_s, &seen_s);
        if (warp == 0) {{
            unsigned t0 = 0, t1 = 0, t2 = 0, iters = (C[14] >> 8) & 0xff;  /* runtime 1 (cfg word 14 bits 8..15) */
            __syncwarp();
            {tblk(setup, 'MOV V0, $iters', clr)}
            if (lane == 0) {{ R[80] = t0; R[81] = t2; }}
        }}
        phase ^= 1; ph31 = phase << 31;
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {{
            const unsigned iters = (ladder >> (8 * p)) & 0xff;
            if (!iters) continue;
            #pragma unroll 1
            for (unsigned r = 0; r < nreps; ++r) {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                sm_rendezvous(ctr, want * (++k), &tmo_s, &seen_s);
                if (warp == 0) {{
                    __syncwarp();
                    {tblk(setup, 'MOV V0, $iters', loop_core(line))}
                    if (lane == 0) {{ R[2 * (p * 4 + r)] = t1 - t0; R[2 * (p * 4 + r) + 1] = t2 - t0;
                                      R[32 + 2 * (p * 4 + r)] = t0; R[33 + 2 * (p * 4 + r)] = t2; }}
                }}
                phase ^= 1; ph31 = phase << 31;
                nmma += iters * 16;
            }}
        }}
        #pragma unroll 1
        for (unsigned r = 0; r < 4; ++r) {{
            unsigned t0 = 0, t1 = 0, t2 = 0;
            const unsigned one = (C[14] >> 8) & 0xffu;   /* runtime 1 */
            const unsigned iters = rank == 0 ? one : ((pw >> (8 * r)) & 0xffu);
            sit |= iters << (8 * r);
            sm_rendezvous(ctr, want * (++k), &tmo_s, &seen_s);
            if (iters != 0u) {{
                if (warp == 0) {{
                    __syncwarp();
                    {tblk(setup, 'MOV V0, $iters', loop_core(line, 1))}
                    if (lane == 0) {{ R[64 + 2 * r] = t1 - t0; R[65 + 2 * r] = t2 - t0; R[72 + 2 * r] = t0; R[73 + 2 * r] = t2; }}
                }}
                phase ^= 1; ph31 = phase << 31;
                nmma += iters;
            }}
        }}
        const unsigned gte = gtimer_lo();
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {{
            const unsigned lrow = (warp * 32) << 16;
            unsigned v0, v1;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v0) : "r"(dt + lrow) : "memory");
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v1) : "r"(dt + lrow + colN) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            const unsigned want_v = __float_as_uint(16.0f * (float)nmma);
            const unsigned bad = (v0 != want_v) + (v1 != want_v);
            const unsigned nbad = __reduce_add_sync(0xffffffffu, bad);
            __shared__ unsigned badw[4];
            if (lane == 0) badw[warp] = nbad;
            __syncthreads();
            if (tid == 0) {{
                R[82] = rank; R[83] = sit;
                R[96] = gts; R[97] = gte; R[98] = want; R[99] = seen_s; R[100] = smid; R[101] = tmo_s; R[102] = tbase; R[103] = nmma;
                R[104] = badw[0] + badw[1] + badw[2] + badw[3]; R[105] = v0; R[106] = v1; R[107] = blockIdx.x;
            }}
            __syncthreads();
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(tbase) : "memory");
}}
'''

HELPERS = '''
__device__ __forceinline__ unsigned gtimer_lo() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return (unsigned)t; }
__device__ __forceinline__ void sm_wait(unsigned* ctr, unsigned target, unsigned* tmo, unsigned* seen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        const long long s = clock64();
        unsigned v;
        while ((v = *(volatile unsigned*)ctr) < target) { if (clock64() - s > 4000000) { ++*tmo; break; } }
        *seen = max(*seen, v);
        __threadfence_block();
    }
    __syncthreads();
}
__device__ __forceinline__ void sm_rendezvous(unsigned* ctr, unsigned target, unsigned* tmo, unsigned* seen) {
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(ctr, 1u);
        const long long s = clock64();
        unsigned v;
        while ((v = *(volatile unsigned*)ctr) < target) { if (clock64() - s > 4000000) { ++*tmo; break; } }
        *seen = max(*seen, v);   /* unpredicated: '@P0 STS' after ISETP was refused by the scheduler (build_2_try5) */
        __threadfence_block();
    }
    __syncthreads();
}
'''

MM3 = [('h_ss', 'plain'), ('h_ts', 'plain'), ('hws_ss', 'plain'), ('hws_ts', 'plain'), ('qs_ss', 'plain'), ('o2_ss', 'plain'),
       ('o4_ss', 'plain'), ('h_ts', 'akeep')]
TWO = [('h_ss', False), ('h_ts', False), ('h_ss', True)]
if __name__ == '__main__':
    mm3 = MM3
    if len(sys.argv) > 1: mm3 = [tuple(x.split(':')) for x in sys.argv[1].split(',')]
    out = HEADER + HELPERS + ''.join(mm3_kernel(f, m) for f, m in mm3) + ''.join(two3_kernel(f, a) for f, a in TWO)
    sys.stdout.write(out)
