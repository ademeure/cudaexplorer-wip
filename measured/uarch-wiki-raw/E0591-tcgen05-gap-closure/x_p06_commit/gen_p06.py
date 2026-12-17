#!/usr/bin/env python3
"""gen_p06.py (x_p06_commit, E0590 package p06_commit): one source, three instruments.

cm_<form> (forms h_ss h_ts hws_ss qs_ss o4_ts; 1 CTA/SM, warp 0 issues; scaffold = gen_mma.py PRO/CFG/CHECK):
  per cfg row (cfglib.cfg, 16 u32; C[13] = k0 | k1<<16, C[15] = k2 | k3<<16, 16-bit k = number of MMAs before the commit):
  clear MMA + commit + wait, then for each k_p (p<4, k=0 skipped) 3 reps of
     t0; k x (MMA; IADD3; ISETP; BRA) ; t1; UTCBAR [bar]; t2; spin (TRYWAIT parity bit 31); t3
  res row 64 u32 per (cta, cfg): [4(3p+r)+j] j: 0 t1-t0 (k MMAs issued) 1 t2-t1 (UTCBAR issue) 2 t3-t2 (commit->arrive)
  3 t3-t0 (first MMA issue -> arrive);  [60] mismatches (D == nmma*expect) [61] D lane0 col0 [62] D lane0 colN-1 [63] smid

c2_cm (2-CTA cluster, cta_group::2 alloc, rank 0 warp 0 issues UTCHMMA.2CTA bf16 SS; grid 148 = 74 clusters):
  cfg row 32 u32: [0..15] cfglib.cfg (C[13] = k0|k1<<16, C[15] = k2|k3<<16, k = 0xffff -> 0 MMAs = empty commit),
  [16] mask (UV7 runtime) [17] mode: bit0 commit form 0 = UTCBAR.2CTA.MULTICAST [bar], URZ, mask / 1 = UTCBAR.2CTA [bar], URZ;
  bit1 rank 1 waits its own bar (bounded) before its remote arrive [18] lim (TRYWAIT iterations, rank0 bar & rank1 bar)
  [19] clear mask (3) [20] lim for rank 0's wait on back (round trip)
  per rep: rank 0: t0; k x MMA.2CTA; t1; COMMIT; tc; bounded wait own bar -> t2, ok; bounded wait back -> t3, okb.
           rank 1: bounded wait own bar (if mode&2) -> ok1; lane 0 mbarrier.arrive.release.cluster on rank 0's back.
  res row 64 u32 per (cluster, cfg): rank 0 [4(3p+r)+j] j: 0 t1-t0, 1 tc-t1 (commit issue), 2 t2-tc (commit->own bar, or 0xffffffff),
       3 t3-tc (commit->back = peer round trip, or 0xffffffff); [48] rank0 own-bar ok count [49] back ok count
       [50] rank1 own-bar ok count [51] rank1 bounded-wait iterations used (sum) [52] rank1 smid
       [56] rank0 mismatches [57] rank1 mismatches [58] rank0 D lane0 col0 [59] rank1 D lane0 col0 [60] nmma [63] rank0 smid

cbt2 (1 CTA per SM, no cluster; warp 0): cfg row 32 u32: [0..15] cfglib.cfg (bf16 M128N64 clear-form MMAs), [16] section bits
  1 A (UTCBAR streams) 2 B (R2UR->UTCBAR distance) 4 C (two-commit mechanism, mbarrier words) 8 D (UTCBAR.MULTICAST, mask = [18])
  32 B order: run the mode-6 replica before the mode-0 replica; [17] lim; [18] multicast mask; [19] lim for the 'expected-fail' waits.
  res row 256 u32 per (cta, cfg), see LAYOUT_CBT.
"""
import sys
sys.path.insert(0, '.')
import gen_mma as GM

FORMS = ['h_ss', 'h_ts', 'hws_ss', 'qs_ss', 'o4_ts']
J = '\n            '

def spin(barv='bar', phv='ph31', lab='spin'):
    return f'''{lab}:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [${barv}], ${phv}
            @!VP0 BRA {lab}'''

def bounded(barv, phv, okv, itv, limv='lim', lab='b'):
    """bounded TRYWAIT spin on [$barv] parity $phv; $okv = 1 if the phase completed, $itv = iterations left."""
    return f'''MOV V2, ${limv}
        {lab}spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [${barv}], ${phv}
            @VP0 BRA {lab}done
            IADD3 V2, PT, PT, V2, -0x1, RZ
            ISETP.NE.AND VP1, PT, V2, RZ, PT
            @VP1 BRA {lab}spin
        {lab}done:
            SEL ${okv}, RZ, 0x1, !VP0
            MOV ${itv}, V2'''

# ------------------------------------------------------------------------------------------------ cm_<form>
def cm_kernel(form):
    setup = J.join(GM.setup_lines(form))
    one = GM.mma_line(form)
    clr = GM.mma_line(form, acc='!UPT')
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
cm_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
          unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    SCAFFOLD_PROLOGUE
    __shared__ volatile unsigned pad_s;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        CFG_LOAD
        const unsigned k01 = C[13], k23 = C[15];
        if (warp == 0) {{
            {{
                __syncwarp(); pad_s = c;
                __sass__({GM.BINDERS}) {{
            {setup}
            {clr}
            UTCBAR [UV1], URZ
            {spin()}
                }}
                phase ^= 1; ph31 = phase << 31;
            }}
            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {{
                const unsigned k = ((p < 2 ? k01 : k23) >> (16 * (p & 1))) & 0xffff;
                if (!k) continue;
                #pragma unroll 1
                for (unsigned r = 0; r < 3; ++r) {{
                    unsigned t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                    __syncwarp(); pad_s = r;
                    __sass__({GM.BINDERS}, in(k), out(t0), out(t1), out(t2), out(t3)) {{
            {setup}
            MOV V0, $k
            CS2R.32 $t0, SR_CLOCKLO
        loop:
            {one}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
            CS2R.32 $t2, SR_CLOCKLO
            {spin()}
            CS2R.32 $t3, SR_CLOCKLO
                    }}
                    phase ^= 1; ph31 = phase << 31; nmma += k;
                    if (lane == 0) {{ unsigned* L = R + 4 * (3 * p + r); L[0] = t1 - t0; L[1] = t2 - t1; L[2] = t3 - t2; L[3] = t3 - t0; }}
                }}
            }}
        }}
        SCAFFOLD_CHECK
    }}
    SCAFFOLD_EPILOGUE
}}
'''.replace('SCAFFOLD_PROLOGUE', GM.PRO).replace('CFG_LOAD', GM.CFG).replace('SCAFFOLD_CHECK', GM.CHECK).replace('SCAFFOLD_EPILOGUE', GM.EPI)

# ------------------------------------------------------------------------------------------------ c2_cm
MMA2 = 'UTCHMMA.2CTA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], UPT'
CLR2 = 'UTCHMMA.2CTA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT'
SETUP2 = '''R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV1.x, $blo
            R2UR UDV1.y, $bhi
            R2UR UDV2.x, $meta
            R2UR UDV2.y, $idesc
            R2UR UV7, $mskr
            NOP
            NOP'''
B2 = 'in(dt), in(bar), in(back), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc), in(mskr), in(ph31), in(pb31), in(lim), in(limb)'

def c2_rep(commit):
    return f'''__sass__({B2}, in(k), out(t0), out(t1), out(tc), out(t2), out(t3), out(ok), out(okb), out(nit), out(nitb)) {{
            {SETUP2}
            MOV V0, $k
            CS2R.32 $t0, SR_CLOCKLO
            ISETP.EQ.AND VP2, PT, V0, RZ, PT
            @VP2 BRA after
        loop:
            {MMA2}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
        after:
            CS2R.32 $t1, SR_CLOCKLO
            {commit}
            CS2R.32 $tc, SR_CLOCKLO
            {bounded('bar', 'ph31', 'ok', 'nit', 'lim', 'b')}
            CS2R.32 $t2, SR_CLOCKLO
            {bounded('back', 'pb31', 'okb', 'nitb', 'limb', 'k')}
            CS2R.32 $t3, SR_CLOCKLO
                    }}'''

def c2_kernel():
    mc = c2_rep('UTCBAR.2CTA.MULTICAST [UV1], URZ, UV7')
    nm = c2_rep('UTCBAR.2CTA [UV1], URZ')
    return r'''
__device__ __forceinline__ void cl_sync() { asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ void arrive_remote(unsigned a) {
    asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory"); }
extern "C" __global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(128, 1)
c2_cm(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
      unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar, mback;
    __shared__ unsigned tbase_s;
    __shared__ volatile unsigned pad_s;
    __shared__ unsigned badw[4];
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    unsigned rank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mback)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    cl_sync();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena);
    const unsigned bar = smem_u32(&mbar), back = smem_u32(&mback);
    unsigned peer_back; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_back) : "r"(back), "r"(0u));
    unsigned phase = 0, ph31 = 0, pb = 0, pb31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {
        const unsigned* C = cfgs + 32 * c;
        unsigned* R = res + 64 * ((blockIdx.x / 2) * ncfg + c);
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned flags = C[14], k01 = C[13], k23 = C[15];
        const unsigned msk = C[16], mode = C[17], lim = C[18], mclr = C[19], limb = C[20];
        unsigned nmma = 1;
        for (int p = 0; p < 4; ++p) { const unsigned k = ((p < 2 ? k01 : k23) >> (16 * (p & 1))) & 0xffff; if (k && k != 0xffff) nmma += 3 * k; }
        cl_sync();
        if (rank == 0 && warp == 0) {
            {
                unsigned mskr = mclr, t0 = 0, ok = 0, nit = 0;
                __syncwarp(); pad_s = c;
                __sass__(''' + B2 + r''', out(ok), out(nit)) {
            ''' + SETUP2 + r'''
            ''' + CLR2 + r'''
            UTCBAR.2CTA.MULTICAST [UV1], URZ, UV7
            ''' + bounded('bar', 'ph31', 'ok', 'nit', 'lim', 'c') + r'''
                }
                if (ok) { phase ^= 1; ph31 = phase << 31; }
            }
            unsigned nok = 0, nokb = 0;
            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                unsigned k = ((p < 2 ? k01 : k23) >> (16 * (p & 1))) & 0xffff;
                if (!k) continue;
                if (k == 0xffff) k = 0;
                #pragma unroll 1
                for (unsigned r = 0; r < 3; ++r) {
                    const unsigned mskr = msk;
                    unsigned t0 = 0, t1 = 0, tc = 0, t2 = 0, t3 = 0, ok = 0, okb = 0, nit = 0, nitb = 0;
                    __syncwarp(); pad_s = r;
                    if (mode & 1) {
                        ''' + nm + r'''
                    } else {
                        ''' + mc + r'''
                    }
                    if (ok) { phase ^= 1; ph31 = phase << 31; ++nok; }
                    if (okb) { pb ^= 1; pb31 = pb << 31; ++nokb; }
                    if (lane == 0) { unsigned* L = R + 4 * (3 * p + r); L[0] = t1 - t0; L[1] = tc - t1; L[2] = ok ? t2 - tc : 0xffffffffu; L[3] = okb ? t3 - tc : 0xffffffffu; }
                }
            }
            if (lane == 0) { R[48] = nok; R[49] = nokb; unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); R[63] = smid; }
        }
        if (rank == 1 && warp == 0) {
            {   // the clear commit (mask 3) arrives here too
                unsigned ok = 0, nit = 0;
                __syncwarp(); pad_s = c;
                __sass__(in(bar), in(ph31), in(lim), out(ok), out(nit)) {
            ''' + bounded('bar', 'ph31', 'ok', 'nit', 'lim', 'c') + r'''
                }
                if (ok) { phase ^= 1; ph31 = phase << 31; }
            }
            unsigned nok = 0, its = 0;
            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const unsigned k = ((p < 2 ? k01 : k23) >> (16 * (p & 1))) & 0xffff;
                if (!k) continue;
                #pragma unroll 1
                for (unsigned r = 0; r < 3; ++r) {
                    if (mode & 2) {
                        unsigned ok = 0, nit = 0;
                        __syncwarp(); pad_s = r;
                        __sass__(in(bar), in(ph31), in(lim), out(ok), out(nit)) {
            ''' + bounded('bar', 'ph31', 'ok', 'nit', 'lim', 'w') + r'''
                        }
                        if (ok) { phase ^= 1; ph31 = phase << 31; ++nok; }
                        its += lim - nit;
                    }
                    __syncwarp();
                    if (lane == 0) arrive_remote(peer_back);
                    __syncwarp();
                }
            }
            if (lane == 0) { R[50] = nok; R[51] = its; unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); R[52] = smid; }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        cl_sync();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {
            const unsigned colN = (flags >> 16) & 0xff;
            const unsigned lrow = (warp * 32) << 16;
            unsigned v0, v1;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v0) : "r"(dt + lrow) : "memory");
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v1) : "r"(dt + lrow + colN) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            const unsigned want = __float_as_uint(__uint_as_float(C[12]) * (float)nmma);
            const unsigned bad = (v0 != want) + (v1 != want);
            const unsigned nbad = __reduce_add_sync(0xffffffffu, bad);
            if (lane == 0) badw[warp] = nbad;
            __syncthreads();
            if (tid == 0) { R[56 + rank] = badw[0] + badw[1] + badw[2] + badw[3]; R[58 + rank] = v0; if (rank == 0) R[60] = nmma; }
            __syncthreads();
        }
        cl_sync();
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    cl_sync();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}
'''

# ------------------------------------------------------------------------------------------------ cbt2
LAYOUT_CBT = """cbt2 res row (256 u32 per (cta, cfg)):
 A  [0..17]  unrolled UTCBAR [sink] streams U = 16/32/64 (no loop), rep r<3: [6u+2r] t1-t0 (U commits issued) [6u+2r+1] t2-t0
             (then UTCBAR [bar] + wait: stream drained and observed);  [18..50] stamped stream: s_k - s0, k = 1..32 (UTCBAR; CS2R) x 32;
             [51] stamped stream: observed arrival of a final UTCBAR [bar] - s0
 B  [64..71] replicas, rep r<2: [64+2r] mode-0 replica (R2UR UV1; t0; UTCBAR; spin; t1): t1-t0, [65+2r] 0;
             [68+2r] mode-6 replica (R2UR UV1 then 5 R2UR/UMOV; t0; UTCBAR; spin; t1) t1-t0;  [72 + 4i + 2r] distance d_i
             (t0; R2UR UV1; d_i NOPs; UTCBAR; ti; spin; t1): ti-t0, [+1] t1-t0, d = DLIST
 C  [128 + 24j] sub-test j<4 (fresh mbarrier each): [0] wb lo [1] wb hi (word before) [2] nchg [3..14] 4 x (t-t0, lo, hi) of
             changes seen by the LDS poll loop (NPOLL iterations) [15] poll loop total cycles [16] wa lo [17] wa hi (word after)
             [18] ok wait parity 1 [19] iterations used [20] ok wait parity 0 [21] iterations used [22] t(after CBs issued)-t0 [23] -
             j: 0 = MMA, CB, CB (count 1)  1 = MMA, CB (count 1)  2 = MMA, CB, CB (count 2)  3 = CB, CB (count 1, no MMA)
    [224..239] mbarrier word mapping: init counts 1, 2, 3, 5, 42, 0xfffff  -> [224+2i] lo, hi (i<6); [236..237] count-3 barrier after one
             PTX arrive; [238..239] count-1 barrier after one PTX arrive
 D  [240] t1-t0 (UTCBAR.MULTICAST issue) [241] ok (local bar phase completed within lim) [242] t2-t0 [243] wb lo [244] wb hi [245] wa lo [246] wa hi
 [250] nmma [251] mismatches (D lane x col0 == 16 after the last clear MMA, all 128 lanes x col 0 / col 63) [252] D lane0 col0 [254] smid [255] 0xcb7"""

DLIST = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24]
NPOLL = 96
SETUPC = '''R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV1.x, $blo
            R2UR UDV1.y, $bhi
            R2UR UDV2.x, $meta
            R2UR UDV2.y, $idesc
            R2UR UV9, $sink
            NOP
            NOP'''
BC = 'in(dt), in(bar), in(sink), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc), in(ph31)'
CLRC = 'UTCHMMA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT'

def cbt_kernel():
    A = ''
    for u, U in enumerate((16, 32, 64)):
        A += f'''
            #pragma unroll 1
            for (unsigned r = 0; r < 3; ++r) {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                __syncwarp(); pad_s = r;
                __sass__({BC}, out(t0), out(t1), out(t2)) {{
            {SETUPC}
            CS2R.32 $t0, SR_CLOCKLO
            {J.join(['UTCBAR [UV9], URZ'] * U)}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
            {spin()}
            CS2R.32 $t2, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ R[{6 * u} + 2 * r] = t1 - t0; R[{6 * u} + 2 * r + 1] = t2 - t0; }}
            }}'''
    st = J.join(f'UTCBAR [UV9], URZ\n            CS2R.32 $s{k + 1}, SR_CLOCKLO' for k in range(32))
    outs = ', '.join(f'out(s{k})' for k in range(33))
    decl = 'unsigned ' + ', '.join(f's{k} = 0' for k in range(33)) + ', se = 0;'
    stores = ' '.join(f'R[{17 + k}] = s{k} - s0;' for k in range(1, 33))
    A += f'''
            {{
                {decl}
                __syncwarp(); pad_s = 7;
                __sass__({BC}, {outs}, out(se)) {{
            {SETUPC}
            CS2R.32 $s0, SR_CLOCKLO
            {st}
            UTCBAR [UV1], URZ
            {spin()}
            CS2R.32 $se, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ {stores} R[51] = se - s0; }}
            }}'''
    # B: replicas and distance sweep
    rep0 = f'''
            #pragma unroll 1
            for (unsigned r = 0; r < 2; ++r) {{
                unsigned t0 = 0, t1 = 0;
                __syncwarp(); pad_s = r;
                __sass__(in(bar), in(ph31), out(t0), out(t1)) {{
            R2UR UV1, $bar
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR [UV1], URZ
            {spin()}
            CS2R.32 $t1, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ R[64 + 2 * r] = t1 - t0; R[65 + 2 * r] = 0; }}
            }}'''
    rep6 = f'''
            #pragma unroll 1
            for (unsigned r = 0; r < 2; ++r) {{
                unsigned t0 = 0, t1 = 0;
                __syncwarp(); pad_s = r;
                __sass__(in(dt), in(bar), in(sink), in(alo), in(ahi), in(idesc), in(ph31), out(t0), out(t1)) {{
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $sink
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR [UV1], URZ
            {spin()}
            CS2R.32 $t1, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ R[68 + 2 * r] = t1 - t0; R[69 + 2 * r] = 0; }}
            }}'''
    Bd = ''
    for i, d in enumerate(DLIST):
        nops = (J + J.join(['NOP'] * d)) if d else ''
        Bd += f'''
            #pragma unroll 1
            for (unsigned r = 0; r < 2; ++r) {{
                unsigned t0 = 0, ti = 0, t1 = 0;
                __syncwarp(); pad_s = r;
                __sass__(in(bar), in(ph31), out(t0), out(ti), out(t1)) {{
            CS2R.32 $t0, SR_CLOCKLO
            R2UR UV1, $bar{nops}
            UTCBAR [UV1], URZ
            CS2R.32 $ti, SR_CLOCKLO
            {spin()}
            CS2R.32 $t1, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ R[{72 + 4 * i} + 2 * r] = ti - t0; R[{73 + 4 * i} + 2 * r] = t1 - t0; }}
            }}'''
    # C: two-commit mechanism on fresh barriers mb[j]
    def csub(j, body, mma):
        return f'''
            {{
                const unsigned b = smem_u32(&mb[{j}]);
                const unsigned long long wb = ldb(b);
                unsigned t0 = 0, tq = 0;
                __syncwarp(); pad_s = {j};
                __sass__({BC}, in(b), out(t0), out(tq)) {{
            {SETUPC}
            R2UR UV3, $b
            NOP
            NOP
            CS2R.32 $t0, SR_CLOCKLO
            {(CLRC + J) if mma else ''}{body}
            CS2R.32 $tq, SR_CLOCKLO
                }}
                {'++nmma;' if mma else ''}
                unsigned long long last = wb; unsigned nch = 0;
                const unsigned tp0 = clk();
                #pragma unroll 1
                for (int i = 0; i < {NPOLL}; ++i) {{
                    const unsigned long long w = ldb(b);
                    const unsigned tc = clk();
                    if (w != last) {{
                        if (nch < 4 && lane == 0) {{ R[{128 + 24 * j} + 3 + 3 * nch] = tc - t0; R[{128 + 24 * j} + 4 + 3 * nch] = (unsigned)w; R[{128 + 24 * j} + 5 + 3 * nch] = (unsigned)(w >> 32); }}
                        ++nch; last = w;
                    }}
                }}
                const unsigned tp1 = clk();
                const unsigned long long wa = ldb(b);
                unsigned ok1 = 0, n1 = 0, ok0 = 0, n0 = 0;
                const unsigned p1 = C[20], p0 = C[21];
                __syncwarp(); pad_s = 100 + {j};
                __sass__(in(b), in(p1), in(limf), out(ok1), out(n1)) {{
            {bounded('b', 'p1', 'ok1', 'n1', 'limf', 'x')}
                }}
                __syncwarp(); pad_s = 200 + {j};
                __sass__(in(b), in(p0), in(limf), out(ok0), out(n0)) {{
            {bounded('b', 'p0', 'ok0', 'n0', 'limf', 'y')}
                }}
                if (lane == 0) {{
                    unsigned* Q = R + {128 + 24 * j};
                    Q[0] = (unsigned)wb; Q[1] = (unsigned)(wb >> 32); Q[2] = nch; Q[15] = tp1 - tp0; Q[16] = (unsigned)wa; Q[17] = (unsigned)(wa >> 32);
                    Q[18] = ok1; Q[19] = limf - n1; Q[20] = ok0; Q[21] = limf - n0; Q[22] = tq - t0;
                }}
            }}'''
    C = csub(0, 'UTCBAR [UV3], URZ' + J + 'UTCBAR [UV3], URZ', True) + csub(1, 'UTCBAR [UV3], URZ', True) + \
        csub(2, 'UTCBAR [UV3], URZ' + J + 'UTCBAR [UV3], URZ', True) + csub(3, 'UTCBAR [UV3], URZ' + J + 'UTCBAR [UV3], URZ', False)
    D = f'''
            {{
                const unsigned b = smem_u32(&mb[4]);
                const unsigned long long wb = ldb(b);
                unsigned t0 = 0, t1 = 0, t2 = 0, ok = 0, nit = 0;
                const unsigned p0 = C[21];
                __syncwarp(); pad_s = 300;
                __sass__(in(b), in(mskm), in(p0), in(lim), out(t0), out(t1), out(t2), out(ok), out(nit)) {{
            R2UR UV3, $b
            R2UR UV4, $mskm
            NOP
            NOP
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR.MULTICAST [UV3], URZ, UV4
            CS2R.32 $t1, SR_CLOCKLO
            {bounded('b', 'p0', 'ok', 'nit', 'lim', 'm')}
            CS2R.32 $t2, SR_CLOCKLO
                }}
                const unsigned long long wa = ldb(b);
                if (lane == 0) {{ R[240] = t1 - t0; R[241] = ok; R[242] = t2 - t0; R[243] = (unsigned)wb; R[244] = (unsigned)(wb >> 32);
                                 R[245] = (unsigned)wa; R[246] = (unsigned)(wa >> 32); }}
            }}'''
    return r'''
__device__ __forceinline__ unsigned long long ldb(unsigned a) {
    unsigned long long w; asm volatile("ld.volatile.shared.u64 %0, [%1];" : "=l"(w) : "r"(a) : "memory"); return w; }
__device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c) :: "memory"); return c; }
__device__ __forceinline__ void mb_reinit(unsigned a, unsigned cnt) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(a) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(cnt) : "memory"); }
extern "C" __global__ void __launch_bounds__(128, 1)
cbt2(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
     unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar, msink, mb[8], mm[8];
    __shared__ unsigned tbase_s;
    __shared__ volatile unsigned pad_s;
    __shared__ unsigned badw[4];
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1048575;" :: "r"(smem_u32(&msink)) : "memory");
        for (int i = 0; i < 8; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mb[i])) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mm[i])) : "memory");
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena);
    const unsigned bar = smem_u32(&mbar), sink = smem_u32(&msink);
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {
        const unsigned* C = cfgs + 32 * c;
        unsigned* R = res + 256 * (blockIdx.x * ncfg + c);
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned sec = C[16], lim = C[17], mskm = C[18], limf = C[19];
        unsigned nmma = 0;
        if (warp == 0) {
            __syncwarp();
            if (lane == 0) {
                mb_reinit(smem_u32(&mb[0]), 1); mb_reinit(smem_u32(&mb[1]), 1); mb_reinit(smem_u32(&mb[2]), 2);
                mb_reinit(smem_u32(&mb[3]), 1); mb_reinit(smem_u32(&mb[4]), 1);
                mb_reinit(smem_u32(&mm[0]), 1); mb_reinit(smem_u32(&mm[1]), 2); mb_reinit(smem_u32(&mm[2]), 3);
                mb_reinit(smem_u32(&mm[3]), 5); mb_reinit(smem_u32(&mm[4]), 42); mb_reinit(smem_u32(&mm[5]), 1048575);
                mb_reinit(smem_u32(&mm[6]), 3); mb_reinit(smem_u32(&mm[7]), 1);
                asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (sec & 1) {''' + A + r'''
            }
            if (sec & 2) {
                if (sec & 32) {''' + rep6 + rep0 + r'''
                } else {''' + rep0 + rep6 + r'''
                }''' + Bd + r'''
            }
            if (sec & 4) {''' + C + r'''
                if (lane == 0) {
                    for (int i = 0; i < 6; ++i) { const unsigned long long w = ldb(smem_u32(&mm[i])); R[224 + 2 * i] = (unsigned)w; R[225 + 2 * i] = (unsigned)(w >> 32); }
                    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&mm[6])) : "memory");
                    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&mm[7])) : "memory");
                    unsigned long long w = ldb(smem_u32(&mm[6])); R[236] = (unsigned)w; R[237] = (unsigned)(w >> 32);
                    w = ldb(smem_u32(&mm[7])); R[238] = (unsigned)w; R[239] = (unsigned)(w >> 32);
                }
                __syncwarp();
            }
            if (sec & 8) {''' + D + r'''
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {
            const unsigned lrow = (warp * 32) << 16;
            unsigned v0, v1;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v0) : "r"(dt + lrow) : "memory");
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v1) : "r"(dt + lrow + 63) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            const unsigned want = 0x41800000u;   // 16.0f: every MMA here is an overwrite (!UPT) of 1x1 over K=16
            const unsigned bad = (sec & 4) ? (v0 != want) + (v1 != want) : 0;
            const unsigned nbad = __reduce_add_sync(0xffffffffu, bad);
            if (lane == 0) badw[warp] = nbad;
            __syncthreads();
            if (tid == 0) {
                R[250] = (sec & 4) ? 3 : 0; R[251] = badw[0] + badw[1] + badw[2] + badw[3]; R[252] = v0;
                unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); R[254] = smid; R[255] = 0xcb7;
            }
            __syncthreads();
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}
'''

def emit():
    out = GM.HEADER
    for f in FORMS: out += cm_kernel(f)
    out += c2_kernel()
    out += cbt_kernel()
    return out

if __name__ == '__main__':
    sys.stdout.write(emit())
