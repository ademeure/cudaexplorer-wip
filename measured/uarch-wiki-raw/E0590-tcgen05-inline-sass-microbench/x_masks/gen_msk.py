#!/usr/bin/env python3
"""gen_msk.py: semantics instrument for the bits-[48:56) UR vector operand (disable-output-lane / zero-column-mask),
idesc max_shift and the collector modifiers (A_KEEP/A_REUSE, B_KEEP/B_REUSE, BUFFERn).

Kernel msk(cfgs, ncfg, out, tim, simg, timg): per cfg (88 u32):
  hdr  [0] image index  [2] D sentinel (cols [0,256) of all 128 lanes)  [3] nsteps (1..3)
       [4] rewrite-after-step (0xffffffff none)  [5] rewrite dst smem byte off  [6] src off (same smem image)  [7] len bytes
       [8] second rewrite-after-step [9] dst [10] src [11] len
  step s at 16 + 24*s:
       [0] variant  [1] idesc  [2] a_off  [3] a_lo_tmpl [4] a_hi  [5] b_off  [6] b_lo_tmpl [7] b_hi  [8] d_rel  [9] a_tmem_rel
       [10] accumulate (0 -> !acc, else acc)  [12..19] 8 u32 loaded into an 8-aligned uniform octet UXV0.0..7 (mask operand)
  Each step = one __sass__ block: setup, MMA(s), UTCBAR commit, mbarrier wait. Variants >= 100 are PAIR blocks: two MMAs
  back-to-back in one block (no commit between), first with step s params, second with step s+1 params (then s += 2).
  Between steps (after the step named in hdr[4] / hdr[8]) all 128 threads copy smem bytes simg[src..src+len) -> arena[dst..]
  then fence.proxy.async + tcgen05 fences + __syncthreads.
Dump: TMEM lanes 0..127 x cols [0,256) -> out[cfg][lane][256]; tim[cfg][s] = (t1-t0, t2-t0) per step.
"""
import sys

# Slots: every block is a BASE form (plain SASS the inline_sass rw-model knows) tagged with UMOV UV7, 0x7a0NN;
# the modifiers under test are applied afterwards by binary edits of the patched cubin (msk_edit.py):
# mask = octet member index whose UR number goes into bits [48:56); a/b = modifier bit list.
BASE = {'h_ss': ('UTCHMMA', False), 'h_ts': ('UTCHMMA', True), 'hws_ss': ('UTCHMMA.WS', False), 'hws_ts': ('UTCHMMA.WS', True),
        'i_ss': ('UTCIMMA', False), 'q_ss': ('UTCQMMA', False)}
A_KEEP, A_REUSE, B_KEEP, B_REUSE = 84, 86, 81, 82
V = []   # (name, base, mask member or None, extra bit list, buffer index)
def add(name, base, mask=None, bits=(), buf=0): V.append((name, base, mask, tuple(bits), buf))
add('h_ss', 'h_ss')
add('h_ss_m0', 'h_ss', 0); add('h_ss_m1', 'h_ss', 1); add('h_ss_m2', 'h_ss', 2); add('h_ss_m4', 'h_ss', 4)
add('h_ts_m0', 'h_ts', 0); add('i_ss_m0', 'i_ss', 0); add('q_ss_m0', 'q_ss', 0)
add('hws_ss', 'hws_ss'); add('hws_ss_z0', 'hws_ss', 0); add('hws_ss_z1', 'hws_ss', 1); add('hws_ts_z0', 'hws_ts', 0)
add('h_ss_ak', 'h_ss', None, [A_KEEP]); add('h_ss_ar', 'h_ss', None, [A_REUSE]); add('h_ss_ark', 'h_ss', None, [A_KEEP, A_REUSE])
add('h_ts_ak', 'h_ts', None, [A_KEEP]); add('h_ts_ar', 'h_ts', None, [A_REUSE]); add('h_ts_ark', 'h_ts', None, [A_KEEP, A_REUSE])
for b in range(4):
    add(f'hws_k{b}', 'hws_ss', 0, [B_KEEP], b); add(f'hws_r{b}', 'hws_ss', 0, [B_REUSE], b)
    add(f'hws_rk{b}', 'hws_ss', 0, [B_KEEP, B_REUSE], b); add(f'hws_d{b}', 'hws_ss', 0, [], b)
add('h_ss_bk', 'h_ss', None, [B_KEEP]); add('h_ss_br', 'h_ss', None, [B_REUSE]); add('h_ss_b1', 'h_ss', None, [], 1)
add('h_ss_m0_ak', 'h_ss', 0, [A_KEEP])
VID = {v[0]: i for i, v in enumerate(V)}
# pairs: (name, first slot spec, second slot spec): two MMAs in one block, no commit between
PAIRS = [('pA_k_r', 'h_ss_ak', 'h_ss_ar'), ('pB_k0_r0', 'hws_k0', 'hws_r0'), ('pB_k0_r1', 'hws_k0', 'hws_r1'),
         ('pA_n_r', 'h_ss', 'h_ss_ar'), ('pA_k_rk', 'h_ss_ak', 'h_ss_ark')]
PID = {p[0]: 100 + i for i, p in enumerate(PAIRS)}

def line(v, second=False):
    op, ts = BASE[V[VID[v]][1]]
    if second:
        a = 'tmem[UDV6]' if ts else 'gdesc[UDV3]'; b = 'gdesc[UDV4]'; d = 'UV4'; acc = 'UVP1'
    else:
        a = 'tmem[UDV5]' if ts else 'gdesc[UDV0]'; b = 'gdesc[UDV1]'; d = 'UV0'; acc = 'UVP0'
    return f'{op} {a}, {b}, tmem[{d}], tmem[UDV2.x], idesc[UDV2.y], {acc}'

B1 = 'in(dt), in(bar), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc), in(at), in(acc), ' + \
     ', '.join(f'in(m{i})' for i in range(8)) + ', in(ph31)'
B2 = 'in(dt2), in(alo2), in(ahi2), in(blo2), in(bhi2), in(at2), in(acc2)'
SET1 = ['R2UR UXV0.%d, $m%d' % (i, i) for i in range(8)] + \
       ['R2UR UV0, $dt', 'R2UR UV1, $bar', 'R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV1.x, $blo', 'R2UR UDV1.y, $bhi',
        'R2UR UDV2.x, $meta', 'R2UR UDV2.y, $idesc', 'R2UR UDV5.x, $at', 'UMOV UDV5.y, URZ', 'R2UR UV3, $acc',
        'UISETP.NE.U32.AND UVP0, UPT, UV3, URZ, UPT']
SET2 = ['R2UR UV4, $dt2', 'R2UR UDV3.x, $alo2', 'R2UR UDV3.y, $ahi2', 'R2UR UDV4.x, $blo2', 'R2UR UDV4.y, $bhi2',
        'R2UR UDV6.x, $at2', 'UMOV UDV6.y, URZ', 'R2UR UV6, $acc2', 'UISETP.NE.U32.AND UVP1, UPT, UV6, URZ, UPT']

def block(mmas, pair, tag):
    setup = ['UMOV UV7, 0x%x' % tag] + SET1 + (SET2 if pair else []) + ['NOP', 'NOP']
    body = '\n            '.join(mmas)
    st = '\n            '.join(setup)
    binders = B1 + (', ' + B2 if pair else '')
    return f'''__sass__({binders}, out(t0), out(t1), out(t2)) {{
            {st}
            CS2R.32 $t0, SR_CLOCKLO
            {body}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
            UIADD3 UV7, UXV0.0, UXV0.1, UXV0.2
            UIADD3 UV7, UXV0.3, UXV0.4, UV7
            UIADD3 UV7, UXV0.5, UXV0.6, UV7
            UIADD3 UV7, UXV0.7, UV7, URZ
                }}'''

def kernel(names=None, pairs=None):
    names = names if names is not None else [v[0] for v in V]
    pairs = pairs if pairs is not None else [p[0] for p in PAIRS]
    br = []
    for n in names:
        br.append(f'''if (var == {VID[n]}u) {{  // {n}
                {block([line(n)], False, 0x7a000 + VID[n])}
            }}''')
    for p in pairs:
        _, f, s = PAIRS[[q[0] for q in PAIRS].index(p)]
        br.append(f'''if (var == {PID[p]}u) {{  // {p}
                {block([line(f), line(s, second=True)], True, 0x7a000 + PID[p])}
            }}''')
    chain = '\n            else '.join(br)
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
msk(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ out, unsigned* __restrict__ tim,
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
        const unsigned* C = cfgs + 88 * c;
        const unsigned img = C[0];
        for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[img * (96 * 1024 / 4) + i];
        {{
            unsigned v[32];
            const unsigned* T = timg + (size_t)img * 128 * 256 + (size_t)tid * 256;
            for (int cb = 0; cb < 256; cb += 32) {{
                for (int i = 0; i < 32; ++i) v[i] = T[cb + i];
                tmem_st32(tbase + lrow + 256 + cb, v);
            }}
            for (int i = 0; i < 32; ++i) v[i] = C[2];
            for (unsigned cb = 0; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned nsteps = C[3];
        #pragma unroll 1
        for (unsigned s = 0; s < nsteps; ++s) {{
            const unsigned* P = C + 16 + 24 * s;
            const unsigned* Q = C + 16 + 24 * (s + 1 < 3 ? s + 1 : s);
            const unsigned var = P[0];
            const unsigned idesc = P[1];
            const unsigned alo = P[3] | (((abase + P[2]) >> 4) & 0x3fff), ahi = P[4];
            const unsigned blo = P[6] | (((abase + P[5]) >> 4) & 0x3fff), bhi = P[7];
            const unsigned dt = tbase + P[8], at = tbase + P[9], acc = P[10], meta = P[11];
            const unsigned m0 = P[12], m1 = P[13], m2 = P[14], m3 = P[15], m4 = P[16], m5 = P[17], m6 = P[18], m7 = P[19];
            const unsigned alo2 = Q[3] | (((abase + Q[2]) >> 4) & 0x3fff), ahi2 = Q[4];
            const unsigned blo2 = Q[6] | (((abase + Q[5]) >> 4) & 0x3fff), bhi2 = Q[7];
            const unsigned dt2 = tbase + Q[8], at2 = tbase + Q[9], acc2 = Q[10];
            unsigned t0 = 0, t1 = 0, t2 = 0;
            if (warp == 0) {{
                __syncwarp();
            {chain}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ tim[6 * c + 2 * s] = t1 - t0; tim[6 * c + 2 * s + 1] = t2 - t0; }}
            }}
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            #pragma unroll 1
            for (int r = 0; r < 2; ++r) {{
                if (C[4 + 4 * r] == s) {{
                    const unsigned dst = C[5 + 4 * r], src = C[6 + 4 * r], len = C[7 + 4 * r];
                    for (unsigned i = tid; i < len / 4; i += 128)
                        ((unsigned*)(arena + dst))[i] = simg[img * (96 * 1024 / 4) + src / 4 + i];
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                    __syncthreads();
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                }}
            }}
            if (var >= 100u) ++s;
        }}
        {{
            unsigned* O = out + (size_t)c * 128 * 256 + (size_t)tid * 256;
            for (unsigned cb = 0; cb < 256; cb += 32) {{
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

HEADER = r'''// msk.cu (generated by gen_msk.py)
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

def emit(names=None, pairs=None):
    return HEADER + kernel(names, pairs)

if __name__ == '__main__':
    names = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] != 'all' else None
    pairs = sys.argv[2].split(',') if len(sys.argv) > 2 else None
    sys.stdout.write(emit(names, pairs))
