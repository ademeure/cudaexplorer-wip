#!/usr/bin/env python3
"""gen_cg2b.py: corrected cta_group::2 timing instrument (E0580 x_cg2b).

Differences from gen/gen_cg2.py:
 * per cell: D cols [0,256) of BOTH ranks are filled with a sentinel (all 4 warps, tcgen05.st), then a !UPT clear 2-CTA MMA;
 * nmma counts exactly the MMAs issued (clear + ladder + short + stamps);
 * value gate on BOTH ranks, all 128 lanes x all 256 D columns: cols [0,W) must equal nmma*expect on live lanes
   (half_lanes flag: only lanes%32<16 are live, the others must keep the sentinel), every other column must keep the sentinel
   (except the rank-1 private 1-CTA region in modes 1/2, which must equal nmma1*expect1);
 * both ranks record SR_CLOCKLO at block entry (tb, raw) and completion (t2); rank-1 smid recorded;
 * a DSMEM ping-pong (8 rounds, thread 0 of each rank) per cell gives the rank1-rank0 clock offset;
 * 'short' section: 4 reps with per-rep counts n_r (cfg word 24, 4 x u8) of 1-MMA loop iterations (latency, odd-length ladders);
 * 'stamps' section: prefill iters x 16 MMAs (cfg word 23, 0xff = skip), then 32 MMAs each followed by CS2R.32 (per-MMA issue stamps);
 * mode bit 2 (4): roles swapped -- rank 1 issues the 2-CTA MMAs/commits, rank 0 only waits (odd-CTA issue legality, symmetric arrival timing);
 * concurrency modes (CONC forms only): mode 1 = rank 1 issues its own cta_group::1 ladder (idesc1, D at dt1) concurrently with rank 0's
   2-CTA ladder; mode 2 = rank 1 issues the 1-CTA ladder alone (rank 0 does only the 2-CTA clear).

cfg row (32 x u32): words 0..15 as cfglib.cfg (15: unused here), 16 W (D columns per CTA), 17 sentinel, 18 mode, 19 idesc1,
 20 d1_rel (column), 21 W1, 22 expect1, 23 stamp prefill iters (0xff = no stamps), 24 short counts (4 x u8, 0 = skip rep), 25 multicast mask (3)
res (256 u32 per (cluster, cfg); rank r at +128r):
 [0..63] ladder (p*4+r)*4 + {0: t0-tb, 1: t1-tb, 2: t2-tb (2-CTA arrival), 3: rank0 tc-tb (after commit) / rank1 own 1-CTA done-tb}
 [64..79] ladder tb raw    [80..95] short r*4 + same 4    [96..99] short tb raw
 [100..103] clear (same 4)   [104] clear tb raw
 [108] bad_val [109] bad_sent [110] bad1 [111] nmma [112] nmma1 [113] lane0 col0 [114] lane127 col W-1 [115] smid [116] rank
 [117] 0xc2b00000|c [118] cluster [119] rank1-region lane0 col d1
dump (128 u32 per (cluster, cfg); rank r at +64r): [0..32] stamps raw (s0 before first stamped MMA, s_k after MMA k), [33] tb raw,
 [34] tc raw, [35] t2 raw, [36] stamped-block t0 raw (= before prefill); [40..47] ping T0 (rank0) / T1 (rank1) raw, [48..55] T2 raw (rank0)
"""
import sys

FORMS = {
 'h_ss':  ('UTCHMMA', False, False), 'h_ts':  ('UTCHMMA', True, False),
 'i_ss':  ('UTCIMMA', False, False), 'i_ts':  ('UTCIMMA', True, False),
 'q_ss':  ('UTCQMMA', False, False), 'q_ts':  ('UTCQMMA', True, False),
 'qs_ss': ('UTCQMMA', False, True),  'qs_ts': ('UTCQMMA', True, True),
 'o2_ss': ('UTCOMMA', False, True),  'o2_ts': ('UTCOMMA', True, True),
 'o4_ss': ('UTCOMMA.4X', False, True), 'o4_ts': ('UTCOMMA.4X', True, True),
 'hws_ss': ('UTCHMMA.WS', False, False), 'hws_ts': ('UTCHMMA.WS', True, False),
}
CONC = {'h_ss'}

def op2(op):
    p = op.split('.')
    return '.'.join([p[0], '2CTA'] + p[1:])

def mma_line(form, acc='UPT', cg2=True):
    op, ats, sc = FORMS[form]
    a = 'tmem[UDV4]' if ats else 'gdesc[UDV0]'
    s = ', tmem[UDV3]' if sc else ''
    return f"{op2(op) if cg2 else op} {a}, gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y]{s}, {acc}"

def setup_lines(form, dt='dt', bar='bar', idesc='idesc', mask=True):
    _, ats, sc = FORMS[form]
    L = [f"R2UR UV0, ${dt}", f"R2UR UV1, ${bar}", "R2UR UDV0.x, $alo", "R2UR UDV0.y, $ahi",
         "R2UR UDV1.x, $blo", "R2UR UDV1.y, $bhi", "R2UR UDV2.x, $meta", f"R2UR UDV2.y, ${idesc}"]
    if ats: L += ["R2UR UDV4.x, $at", "UMOV UDV4.y, URZ"]
    if sc: L += ["R2UR UDV3.x, $sfa", "R2UR UDV3.y, $sfb"]
    if mask: L += ["R2UR UV7, $mask"]
    L += ["NOP", "NOP"]
    return L

B0 = "in(dt), in(bar), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc), in(at), in(sfa), in(sfb), in(ph31), in(mask)"
B1 = "in(dt1), in(bar1), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc1), in(at), in(sfa), in(sfb), in(ph1), in(bar), in(ph31)"
J = '\n            '
WAIT0 = '''        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin'''
WAIT1 = '''        spin1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar1], $ph1
            @!VP0 BRA spin1'''
COMMIT2 = 'UTCBAR.2CTA.MULTICAST [UV1], URZ, UV7'
COMMIT1 = 'UTCBAR [UV1], URZ'

def r0_block(form, core, extra_in=''):
    """rank 0: tb, setup, t0, core, t1, commit (multicast), tc, wait, t2"""
    return f'''__sass__({B0}{extra_in}, out(tb), out(t0), out(t1), out(tc), out(t2)) {{
            CS2R.32 $tb, SR_CLOCKLO
            {J.join(setup_lines(form))}
            CS2R.32 $t0, SR_CLOCKLO
{core}
            CS2R.32 $t1, SR_CLOCKLO
            {COMMIT2}
            CS2R.32 $tc, SR_CLOCKLO
{WAIT0}
            CS2R.32 $t2, SR_CLOCKLO
                }}'''

def r1_wait_block():
    return f'''__sass__(in(bar), in(ph31), out(tb), out(t2)) {{
            CS2R.32 $tb, SR_CLOCKLO
{WAIT0}
            CS2R.32 $t2, SR_CLOCKLO
                }}'''

def r1_own_block(form, core, wait2cta=True, extra_in=''):
    """rank 1 own cta_group::1 stream: tb, setup1, t0, core, t1, commit (1-CTA) on bar1, wait bar1 -> tc, [wait bar0 -> t2]"""
    w0 = (WAIT0 + '\n            CS2R.32 $t2, SR_CLOCKLO') if wait2cta else '            CS2R.32 $t2, SR_CLOCKLO'
    return f'''__sass__({B1}{extra_in}, out(tb), out(t0), out(t1), out(tc), out(t2)) {{
            CS2R.32 $tb, SR_CLOCKLO
            {J.join(setup_lines(form, dt='dt1', bar='bar1', idesc='idesc1', mask=False))}
            CS2R.32 $t0, SR_CLOCKLO
{core}
            CS2R.32 $t1, SR_CLOCKLO
            {COMMIT1}
{WAIT1}
            CS2R.32 $tc, SR_CLOCKLO
{w0}
                }}'''

def loop_core(line, unroll):
    body = J.join([line] * unroll)
    return f'''            MOV V0, $iters
        loop:
            {body}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop'''

def stamp_block(form):
    mma = mma_line(form)
    st = J.join(f'{mma}\n            CS2R.32 $s{k + 1}, SR_CLOCKLO' for k in range(32))
    outs = ', '.join(f'out(s{k})' for k in range(33))
    return f'''__sass__({B0}, in(spre), out(tb), out(t0), {outs}, out(tc), out(t2)) {{
            CS2R.32 $tb, SR_CLOCKLO
            {J.join(setup_lines(form))}
            MOV V0, $spre
            CS2R.32 $t0, SR_CLOCKLO
            ISETP.EQ.AND VP2, PT, V0, RZ, PT
            @VP2 BRA stamped
        loop:
            {J.join([mma] * 16)}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
        stamped:
            CS2R.32 $s0, SR_CLOCKLO
            {st}
            {COMMIT2}
            CS2R.32 $tc, SR_CLOCKLO
{WAIT0}
            CS2R.32 $t2, SR_CLOCKLO
                }}'''

def kernel(form, unroll=16):
    conc = form in CONC
    clr0 = r0_block(form, '            ' + mma_line(form, '!UPT'))
    lad0 = r0_block(form, loop_core(mma_line(form), unroll), ', in(iters)')
    sho0 = r0_block(form, loop_core(mma_line(form), 1), ', in(iters)')
    if conc:
        clr1 = r1_own_block(form, '            ' + mma_line(form, '!UPT', cg2=False))
        lad1c = r1_own_block(form, loop_core(mma_line(form, cg2=False), unroll), True, ', in(iters)')
        lad1s = r1_own_block(form, loop_core(mma_line(form, cg2=False), unroll), False, ', in(iters)')
        r1_clear = f'''if (mode & 3) {{
                        {clr1}
                    }} else {{
                        {r1_wait_block()}
                    }}'''
        r1_ladder = f'''if (mode & 1) {{
                        {lad1c}
                    }} else if (mode & 2) {{
                        {lad1s}
                    }} else {{
                        {r1_wait_block()}
                    }}'''
    else:
        r1_clear = r1_wait_block()
        r1_ladder = r1_wait_block()
    return f'''
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
cg2b_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
            unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar[2];
    __shared__ unsigned tbase_s;
    __shared__ unsigned pflag;
    __shared__ unsigned badw[4][3];
    __shared__ unsigned vlast;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    }}
    if (tid == 0) {{
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar[0])) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar[1])) : "memory");
        pflag = 0;
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena);
    const unsigned lrow = (warp * 32) << 16;
    {{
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
    const unsigned bar = smem_u32(&mbar[0]), bar1 = smem_u32(&mbar[1]);
    unsigned peer_flag; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_flag) : "r"(smem_u32(&pflag)), "r"(rank ^ 1u));
    unsigned phase = 0, ph31 = 0, phase1 = 0, ph1 = 0, pcount = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 32 * c;
        unsigned* R = res + 256 * ((blockIdx.x / 2) * ncfg + c) + 128 * rank;
        unsigned* S = dump + 128 * ((blockIdx.x / 2) * ncfg + c) + 64 * rank;
        const unsigned idesc = C[0];
        const unsigned aoff = C[1] & 0x7fffffffu;
        const unsigned alo = C[2] | (((abase + aoff) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned ladder = C[13], flags = C[14];
        const unsigned nreps = (flags >> 8) & 0xff ? ((flags >> 8) & 0xff) : 3;
        const unsigned W = C[16], sent = C[17], mode = C[18], idesc1 = C[19], d1c = C[20], dt1 = tbase + C[20], W1 = C[21];
        const unsigned spre = C[23], shortn = C[24], mask = C[25], issuer = (mode >> 2) & 1u;
        unsigned nmma = 0, nmma1 = 0;
        // 1. sentinel fill of D cols [0,256), both ranks, all warps
        {{
            unsigned v[32];
            for (int i = 0; i < 32; ++i) v[i] = sent;
            for (int cb = 0; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // 2. clock ping-pong (thread 0 of each rank)
        if (tid == 0) {{
            #pragma unroll 1
            for (unsigned k = 0; k < 8; ++k) {{
                ++pcount;
                unsigned x, ta, tz;
                if (rank == 0) {{
                    asm volatile("mov.u32 %0, %%clock;" : "=r"(ta) :: "memory");
                    asm volatile("st.relaxed.cluster.shared::cluster.u32 [%0], %1;" :: "r"(peer_flag), "r"(pcount) : "memory");
                    do {{ asm volatile("ld.relaxed.cluster.shared::cta.u32 %0, [%1];" : "=r"(x) : "r"(smem_u32(&pflag)) : "memory"); }} while (x != pcount);
                    asm volatile("mov.u32 %0, %%clock;" : "=r"(tz) :: "memory");
                    S[40 + k] = ta; S[48 + k] = tz;
                }} else {{
                    do {{ asm volatile("ld.relaxed.cluster.shared::cta.u32 %0, [%1];" : "=r"(x) : "r"(smem_u32(&pflag)) : "memory"); }} while (x != pcount);
                    asm volatile("mov.u32 %0, %%clock;" : "=r"(ta) :: "memory");
                    asm volatile("st.relaxed.cluster.shared::cluster.u32 [%0], %1;" :: "r"(peer_flag), "r"(pcount) : "memory");
                    S[40 + k] = ta;
                }}
            }}
        }}
        // 3. clear MMA (2-CTA !UPT by rank 0; rank 1 clears its private 1-CTA region in modes 1/2)
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        if (warp == 0) {{
            unsigned tb = 0, t0 = 0, t1 = 0, tc = 0, t2 = 0;
            __syncwarp();
            if (rank == issuer) {{
                {clr0}
            }} else {{
                {r1_clear}
            }}
            if (lane == 0) {{ R[100] = t0 - tb; R[101] = t1 - tb; R[102] = t2 - tb; R[103] = tc - tb; R[104] = tb; }}
        }}
        phase ^= 1; ph31 = phase << 31; nmma = 1;
        if (mode & 3) {{ phase1 ^= 1; ph1 = phase1 << 31; nmma1 = 1; }}
        // 4. ladder
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {{
            const unsigned iters = (ladder >> (8 * p)) & 0xff;
            if (!iters) continue;
            #pragma unroll 1
            for (unsigned r = 0; r < nreps; ++r) {{
                unsigned tb = 0, t0 = 0, t1 = 0, tc = 0, t2 = 0;
                asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
                if (warp == 0) {{
                    __syncwarp();
                    if (rank == issuer) {{
                        if (!(mode & 2)) {{
                            {lad0}
                        }}
                    }} else {{
                        {r1_ladder}
                    }}
                    if (lane == 0) {{ R[4 * (p * 4 + r)] = t0 - tb; R[4 * (p * 4 + r) + 1] = t1 - tb; R[4 * (p * 4 + r) + 2] = t2 - tb;
                                     R[4 * (p * 4 + r) + 3] = tc - tb; R[64 + p * 4 + r] = tb; }}
                }}
                if (!(mode & 2)) {{ phase ^= 1; ph31 = phase << 31; nmma += iters * {unroll}; }}
                if (mode & 3) {{ phase1 ^= 1; ph1 = phase1 << 31; nmma1 += iters * {unroll}; }}
            }}
        }}
        // 5. short: rep r runs n_r single-MMA loop iterations
        #pragma unroll 1
        for (unsigned r = 0; r < 4 && !(mode & 2); ++r) {{
            const unsigned iters = (shortn >> (8 * r)) & 0xff;
            if (!iters) continue;
            unsigned tb = 0, t0 = 0, t1 = 0, tc = 0, t2 = 0;
            asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
            if (warp == 0) {{
                __syncwarp();
                if (rank == issuer) {{
                    {sho0}
                }} else {{
                    {r1_wait_block()}
                }}
                if (lane == 0) {{ R[80 + 4 * r] = t0 - tb; R[81 + 4 * r] = t1 - tb; R[82 + 4 * r] = t2 - tb; R[83 + 4 * r] = tc - tb; R[96 + r] = tb; }}
            }}
            phase ^= 1; ph31 = phase << 31; nmma += iters;
        }}
        // 6. stamps
        if (spre != 0xffu && !(mode & 2)) {{
            asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
            if (warp == 0) {{
                __syncwarp();
                if (rank == issuer) {{
                    unsigned tb = 0, t0 = 0, tc = 0, t2 = 0, {', '.join(f's{k} = 0' for k in range(33))};
                    {stamp_block(form)}
                    if (lane == 0) {{ {' '.join(f'S[{k}] = s{k};' for k in range(33))} S[33] = tb; S[34] = tc; S[35] = t2; S[36] = t0; }}
                }} else {{
                    unsigned tb = 0, t2 = 0;
                    {r1_wait_block()}
                    if (lane == 0) {{ S[33] = tb; S[35] = t2; }}
                }}
            }}
            phase ^= 1; ph31 = phase << 31; nmma += spre * 16 + 32;
        }}
        // 7. value gate, both ranks, all lanes, all 256 D columns
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {{
            unsigned want, want1;
            if (flags & 1) {{ want = (unsigned)((int)C[12] * (int)nmma); want1 = (unsigned)((int)C[22] * (int)nmma1); }}
            else {{ want = __float_as_uint(__uint_as_float(C[12]) * (float)nmma); want1 = __float_as_uint(__uint_as_float(C[22]) * (float)nmma1); }}
            const bool live = !(flags & 4) || (lane < 16);
            const bool own = (mode & 3) && rank == 1;
            unsigned bv = 0, bs = 0, b1 = 0, v00 = 0, vlw = 0, v1r = 0;
            #pragma unroll 1
            for (unsigned cb = 0; cb < 256; cb += 32) {{
                unsigned v[32];
                tmem_ld32(tbase + lrow + cb, v);
                #pragma unroll
                for (int i = 0; i < 32; ++i) {{
                    const unsigned col = cb + i, x = v[i];
                    if (col < W) {{ if (live) bv += (x != want); else bs += (x != sent); }}
                    else if (own && col >= d1c && col < d1c + W1) b1 += (x != want1);
                    else bs += (x != sent);
                    if (col == 0) v00 = x;
                    if (col == W - 1) vlw = x;
                    if (col == d1c) v1r = x;
                }}
            }}
            bv = __reduce_add_sync(0xffffffffu, bv); bs = __reduce_add_sync(0xffffffffu, bs); b1 = __reduce_add_sync(0xffffffffu, b1);
            if (lane == 0) {{ badw[warp][0] = bv; badw[warp][1] = bs; badw[warp][2] = b1; }}
            if (tid == 127) vlast = vlw;
            __syncthreads();
            if (tid == 0) {{
                R[108] = (flags & 2) ? 0xffffffffu : badw[0][0] + badw[1][0] + badw[2][0] + badw[3][0];
                R[109] = badw[0][1] + badw[1][1] + badw[2][1] + badw[3][1];
                R[110] = badw[0][2] + badw[1][2] + badw[2][2] + badw[3][2];
                R[111] = nmma; R[112] = nmma1; R[113] = v00; R[114] = vlast; R[115] = smid; R[116] = rank;
                R[117] = 0xc2b00000u | c; R[118] = blockIdx.x / 2; R[119] = v1r;
            }}
            __syncthreads();
        }}
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}}
'''

HEADER = r'''// cg2b.cu (generated by x_cg2b/gen_cg2b.py): corrected cta_group::2 timing + value gate instrument.
#define ARENA_WORDS (96 * 1024 / 4)
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void tmem_st32(unsigned t, const unsigned (&v)[32]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
                 "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
                 :: "r"(t), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
                    "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]),
                    "r"(v[16]), "r"(v[17]), "r"(v[18]), "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]),
                    "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]), "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31]) : "memory");
}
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

if __name__ == '__main__':
    forms = sys.argv[1].split(',')
    sys.stdout.write(HEADER + ''.join(kernel(f) for f in forms))
