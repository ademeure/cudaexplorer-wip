#!/usr/bin/env python3
"""gen_lat4.py (= gen_lat3 with the polling warps in CUDA C, clock via %clock): multi-warp latency probe (fixes gen_lat2, whose dither block cost >=170 cy so every first poll already saw D).
Per sample: sentinel fill of D (all lanes), __syncthreads, then
  warp 0: clock-spin dither of dly cycles; CS2R t0; MMA(!UPT); CS2R tm; UTCBAR; wait; CS2R t2
  warps 1..3: poll TMEM lane quadrant w (lanes 32w..32w+31) at column probe from BEFORE the MMA:
      loop { prev=cur; CS2R cur; LDTM; until any lane != sentinel or polls == limit }; record prev (last sentinel read) and cur.
All clocks are raw SR_CLOCKLO (one SM clock shared by the warps). V(col, quadrant w) in (tp_w, tc_w] (LDTM-issue frame).
cfg row (16 u32): 0 idesc 1 a_off 2 a_lo 3 a_hi 4 b_off 5 b_lo 6 b_hi 7 d_rel 8 at_rel 9 sfa 10 sfb 11 ndither 12 dstep
 13 poll limit 14 sentinel 15 probe col
res per sample (16 u32): [0] t0 [1] tm [2] t2 [3] dly | warp w=1..3: [4+3(w-1)] tp [5+..] tc [6+..] polls | [13] t_poll_start w1"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_src = open(os.path.join(HERE, 'gen_mma.py')).read().replace("if __name__ == '__main__':", 'if False:')
exec(_src)

def lat3_kernel(form):
    setup = '\n            '.join(setup_lines(form))
    first = mma_line(form, acc='!UPT')
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
lat4_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    #pragma unroll 1
    for (unsigned i = tid; i < ARENA_WORDS; i += 128) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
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
    const unsigned nd = cfgs[11];
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg * nd; ++c) {{
        const unsigned* C = cfgs + 16 * (c / nd);
        unsigned* R = res + 16 * (blockIdx.x * ncfg * nd + c);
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
        const unsigned meta = 0u, d1 = dt, d2 = dt, d3 = dt, sent = C[14], lim = C[13];  /* runtime 0: a constant meta was rematerialised as UMOV URx, URZ in the region (build_5_try3) */
        const unsigned dly = (c % nd) * C[12];   /* lat4: 6-bit NOP-sled dither before t0 (lat2 structure) */
        const unsigned probe = dt + ((warp * 32) << 16) + C[15];
        if (warp == 0) {{
            unsigned t0 = 0, tm = 0, t2 = 0;
            __syncwarp();
            __sass__({BINDERS}, in(dly), out(t0), out(tm), out(t2)) {{
            {setup}
            LOP3.LUT V5, $dly, 0x1, RZ, 0xc0, !PT
            ISETP.NE.U32.AND VP3, PT, V5, RZ, PT
            @!VP3 BRA dl0
            NOP
            dl0:
            LOP3.LUT V5, $dly, 0x2, RZ, 0xc0, !PT
            ISETP.NE.U32.AND VP3, PT, V5, RZ, PT
            @!VP3 BRA dl1
            NOP
            NOP
            dl1:
            LOP3.LUT V5, $dly, 0x4, RZ, 0xc0, !PT
            ISETP.NE.U32.AND VP3, PT, V5, RZ, PT
            @!VP3 BRA dl2
            NOP
            NOP
            NOP
            NOP
            dl2:
            LOP3.LUT V5, $dly, 0x8, RZ, 0xc0, !PT
            ISETP.NE.U32.AND VP3, PT, V5, RZ, PT
            @!VP3 BRA dl3
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            dl3:
            LOP3.LUT V5, $dly, 0x10, RZ, 0xc0, !PT
            ISETP.NE.U32.AND VP3, PT, V5, RZ, PT
            @!VP3 BRA dl4
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            dl4:
            LOP3.LUT V5, $dly, 0x20, RZ, 0xc0, !PT
            ISETP.NE.U32.AND VP3, PT, V5, RZ, PT
            @!VP3 BRA dl5
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            NOP
            dl5:
            CS2R.32 $t0, SR_CLOCKLO
            {first}
            CS2R.32 $tm, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
            }}
            R[0] = t0; R[1] = tm; R[2] = t2; R[3] = dly;
        }} else {{
            // polling warps in plain CUDA (an inline-SASS poll block made every lat3 build fail: live_out_def_in_region UMOV UR12, URZ)
            unsigned polls = 0, ts, cur, prev;
            asm volatile("mov.u32 %0, %%clock;" : "=r"(ts) :: "memory");
            cur = ts; prev = ts;
            #pragma unroll 1
            while (true) {{
                prev = cur;
                asm volatile("mov.u32 %0, %%clock;" : "=r"(cur) :: "memory");
                unsigned v;
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(v) : "r"(probe) : "memory");
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                ++polls;
                if (__any_sync(0xffffffffu, v != sent) || polls >= lim) break;
            }}
            /* unpredicated stores (all lanes write the same value): predicated R2UR/STG here made UR12 look live across the region (build_7_try2) */
            R[4 + 3 * (warp - 1)] = prev; R[5 + 3 * (warp - 1)] = cur; R[6 + 3 * (warp - 1)] = polls; R[12 + warp] = ts;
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
FORMS_LAT = ['h_ss', 'h_ts', 'i_ss', 'i_ts', 'q_ss', 'q_ts', 'qs_ss', 'qs_ts', 'o2_ss', 'o2_ts', 'o4_ss', 'o4_ts', 'hws_ss', 'hws_ts']  # (lat3) hws_ss (build_5_try3, try5) and hws_ts refused twice: live_out_def_in_region UMOV UR12,URZ (build_5_try2, build_5_try4)
if __name__ == '__main__':
    fs = sys.argv[1].split(',') if len(sys.argv) > 1 else FORMS_LAT
    ks = ''.join(lat3_kernel(f) for f in fs)
    sys.stdout.write(HEADER + ks)
