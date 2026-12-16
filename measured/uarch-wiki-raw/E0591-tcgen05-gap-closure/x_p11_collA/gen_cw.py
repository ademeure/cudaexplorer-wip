#!/usr/bin/env python3
"""gen_cw.py (E0590 p11_collA): collector-window value scaffold, kernel cw(cfgs, ncfg, out, tim, simg).
Derived from x_masks/gen_msk.py (msk). 1 CTA x 128 threads, 512 TMEM columns, 96 KiB smem image per cfg.
cfg row = 16 hdr + 4 steps x 32 u32 (CW = 144):
  hdr [0] image index [1] out word offset [2] D sentinel (TMEM cols [0,512) all lanes) [3] nsteps (1..4)
      [4..7] rewrite1 (after step, dst, src, len bytes; src = offset in the same global image) [8..11] rewrite2 [12] dump mode
  step P (32 u32): [0] var bit (1 << (block id - 1); bit tests, no jump table) [1] nw (warps running the block: warp < nw) [2] idesc [3] astride [4] bstride [5] dstride (per warp)
      [6] a1 off [7] b1 off [8] d1 rel [9] a2 off [10] d2 rel [11] a3 off [12] d3 rel [13] g (guard UVP4 = g != 0)
      [14] f flags [15] dly (cy spin after MMA1) [16] q (queued plain MMAs before MMA1) [17] nk (A_REUSE.A_KEEP fillers)
      [18] in-window rewrite A region byte off [19] rewrite u16 value [20] bsel base [21] bsel += warp if 1
      [22] desc lo template [23] desc hi [24] meta (runtime 0)
  var 1 W   (warp 0): q x plain(a3->d3); tx; MMA1 .A_KEEP(a1->d1); delay; [f&2: @UVP4 plain(a3->d3)]; [f&8: @UVP4 .WS plain(a3->d3)];
                      [f&1: 4x STS.U16 rewrite + FENCE.VIEW.ASYNC.S]; MMA2 = f&4 ? plain(a2->d2) : .A_REUSE.A_KEEP(a2->d2); t1; commit+wait
  var 2 PWA (warps 0,1; per-warp branch inside ONE region, flag handshake through smem):
            warp 0: t0; .A_KEEP(a1->d1); nk x .A_REUSE.A_KEEP(a1->d3); [f&4: plain(a3->d3)]; flagX=tag; [!(f&8): wait flagY==tag];
                    tx; .A_REUSE.A_KEEP(a2->d2); t1
            warp 1: wait flagX; t0; [f&1: plain(a1'->d1')]; [f&2: .A_KEEP(a1'->d1')]; [f&16: .A_REUSE.A_KEEP(a2'->d2')]; tx; flagY=tag; t1
  var 3 BK  : .WS B_KEEP.BUFFER<bsel>(a1, b1 -> d1)          var 4 BR : .WS B_REUSE.BUFFER<bsel>(a1, b1 -> d1)
  var 5 GX  : bsel 0..3: @UVP4 .WS plain .BUFFER<bsel>(a1,b1->d1); bsel 4: @UVP4 non-ws plain (a1,b1->d1)
  every block: UTCBAR [own mbar]; parity wait (bit 31); t2.   tim[64c + 16s + 4warp + (t0,t1,t2,tx)]
  dump mode 0: out[off + lane*512 + col] (cols 0..511); mode 1: out[off + k*128 + lane], col = 64*(k>>1) + 63*(k&1), k < 16
"""
import sys

SETUP = ['R2UR UV0, $d1', 'R2UR UV1, $bar', 'R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV1.x, $blo', 'R2UR UDV1.y, $bhi',
         'R2UR UDV2.x, $meta', 'R2UR UDV2.y, $idesc', 'R2UR UV4, $d2', 'R2UR UDV3.x, $a2lo', 'R2UR UDV3.y, $a2hi',
         'R2UR UV5, $d3', 'R2UR UDV6.x, $a3lo', 'R2UR UDV6.y, $a3hi', 'R2UR UV9, $g', 'NOP', 'NOP',
         'UISETP.NE.U32.AND UVP4, UPT, UV9, URZ, UPT']
BCOM = 'in(d1), in(bar), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc), in(d2), in(a2lo), in(a2hi), in(d3), in(a3lo), in(a3hi), in(g), in(ph31)'

def mma(op='UTCHMMA', a='UDV0', amod='', bmod='', d='UV0', guard=''):
    return f'{guard}{op} gdesc[{a}]{amod}, gdesc[UDV1]{bmod}, tmem[{d}], tmem[UDV2.x], idesc[UDV2.y], !UPT'

def flagskip(bit, label, on_set=False):
    # branch to label when flag bit is clear (on_set=False) or set (on_set=True)
    return [f'LOP3.LUT V5, $f, 0x{bit:x}, RZ, 0xc0, !PT', 'ISETP.NE.U32.AND VP4, PT, V5, RZ, PT',
            f'@{"" if on_set else "!"}VP4 BRA {label}']

TAIL = ['UTCBAR [UV1], URZ', 'spin:', 'SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31', '@!VP0 BRA spin', 'CS2R.32 $t2, SR_CLOCKLO']

def blk(tag, binders, lines):
    body = '\n            '.join(['UMOV UV7, 0x%x' % tag] + SETUP + ['MOV $t0, RZ', 'MOV $t1, RZ', 'MOV $tx, RZ'] + lines + TAIL)
    return f'''__sass__({BCOM}, {binders}, out(t0), out(t1), out(t2), out(tx)) {{
            {body}
                }}'''

def blk_W():
    L = ['MOV V3, $q', 'CS2R.32 $t0, SR_CLOCKLO', 'ISETP.EQ.U32.AND VP2, PT, V3, RZ, PT', '@VP2 BRA qdone', 'qloop:',
         mma(a='UDV6', d='UV5'), 'IADD3 V3, PT, PT, V3, -0x1, RZ', 'ISETP.NE.U32.AND VP2, PT, V3, RZ, PT', '@VP2 BRA qloop', 'qdone:',
         'CS2R.32 $tx, SR_CLOCKLO',
         mma(amod='.A_KEEP'),
         'CS2R.32 V9, SR_CLOCKLO', 'dl:', 'CS2R.32 V10, SR_CLOCKLO', 'IADD3 V11, PT, PT, V10, -V9, RZ',
         'ISETP.LT.U32.AND VP3, PT, V11, $dly, PT', '@VP3 BRA dl']
    L += flagskip(2, 'gskip') + [mma(a='UDV6', d='UV5', guard='@UVP4 '), 'gskip:']
    L += flagskip(8, 'wskip') + [mma(op='UTCHMMA.WS', a='UDV6', d='UV5', guard='@UVP4 '), 'wskip:']
    L += flagskip(1, 'rskip') + ['STS.U16 [$ra], $rv', 'STS.U16 [$ra+0x400], $rv', 'STS.U16 [$ra+0x800], $rv',
                                 'STS.U16 [$ra+0xc00], $rv', 'FENCE.VIEW.ASYNC.S', 'rskip:']
    L += flagskip(4, 'm2plain', on_set=True) + [mma(a='UDV3', amod='.A_REUSE.A_KEEP', d='UV4'), 'BRA m2done', 'm2plain:',
                                                mma(a='UDV3', d='UV4'), 'm2done:', 'CS2R.32 $t1, SR_CLOCKLO']
    return blk(0x7b001, 'in(q), in(dly), in(f), in(ra), in(rv)', L)

def blk_PWA():
    L = ['ISETP.NE.U32.AND VP2, PT, $wi, RZ, PT', '@VP2 BRA other',
         'CS2R.32 $t0, SR_CLOCKLO', mma(amod='.A_KEEP'),
         'MOV V3, $nk', 'ISETP.EQ.U32.AND VP2, PT, V3, RZ, PT', '@VP2 BRA kdone', 'kloop:',
         mma(amod='.A_REUSE.A_KEEP', d='UV5'), 'IADD3 V3, PT, PT, V3, -0x1, RZ', 'ISETP.NE.U32.AND VP2, PT, V3, RZ, PT',
         '@VP2 BRA kloop', 'kdone:']
    L += flagskip(4, 'spskip') + [mma(a='UDV6', d='UV5'), 'spskip:']
    L += ['STS [$fx], $tag'] + flagskip(8, 'pydone', on_set=True) + ['pollY:', 'LDS V12, [$fy]',
          'ISETP.NE.U32.AND VP2, PT, V12, $tag, PT', '@VP2 BRA pollY', 'pydone:',
          'CS2R.32 $tx, SR_CLOCKLO', mma(a='UDV3', amod='.A_REUSE.A_KEEP', d='UV4'), 'CS2R.32 $t1, SR_CLOCKLO', 'BRA done',
          'other:', 'pollX:', 'LDS V12, [$fx]', 'ISETP.NE.U32.AND VP2, PT, V12, $tag, PT', '@VP2 BRA pollX',
          'CS2R.32 $t0, SR_CLOCKLO']
    L += flagskip(1, 'o1skip') + [mma(), 'o1skip:']
    L += flagskip(2, 'o2skip') + [mma(amod='.A_KEEP'), 'o2skip:']
    L += flagskip(0x10, 'o3skip') + [mma(a='UDV3', amod='.A_REUSE.A_KEEP', d='UV4'), 'o3skip:']
    L += ['CS2R.32 $tx, SR_CLOCKLO', 'STS [$fy], $tag', 'CS2R.32 $t1, SR_CLOCKLO', 'done:']
    return blk(0x7b002, 'in(nk), in(f), in(fx), in(fy), in(tag), in(wi)', L)

def blk_disp(tag, mods, guard=''):
    """dispatch on $bsel: path k uses mods[k] (op, bmod)."""
    L = ['CS2R.32 $t0, SR_CLOCKLO']
    for k in range(1, len(mods)):
        L += [f'ISETP.EQ.U32.AND VP2, PT, $bsel, 0x{k:x}, PT', f'@VP2 BRA p{k}']
    op, bm = mods[0]
    L += [mma(op=op, bmod=bm, guard=guard), 'BRA pd']
    for k in range(1, len(mods)):
        op, bm = mods[k]
        L += [f'p{k}:', mma(op=op, bmod=bm, guard=guard), 'BRA pd']
    L += ['pd:', 'CS2R.32 $t1, SR_CLOCKLO']
    return blk(tag, 'in(bsel)', L)

def buf(k): return '.BUFFER%d' % k if k else ''
BLOCKS = [(1, blk_W), (2, blk_PWA),
          (3, lambda: blk_disp(0x7b003, [('UTCHMMA.WS', '.B_KEEP' + buf(k)) for k in range(4)])),
          (4, lambda: blk_disp(0x7b004, [('UTCHMMA.WS', '.B_REUSE' + buf(k)) for k in range(4)])),
          (5, lambda: blk_disp(0x7b005, [('UTCHMMA.WS', buf(k)) for k in range(4)] + [('UTCHMMA', '')], guard='@UVP4 '))]

def kernel():
    chain = '\n                else '.join(f'''if (var & {1 << (v - 1)}u) {{
                {fn()}
                }}''' for v, fn in BLOCKS)
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
cw(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ out, unsigned* __restrict__ tim,
   const unsigned* __restrict__ simg)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar[4];
    __shared__ unsigned tbase_s;
    __shared__ __align__(16) volatile unsigned flg[4];
    __shared__ volatile unsigned pad_s[4];
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    if (tid < 4) {{
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar[tid])) : "memory");
        flg[tid] = 0;
    }}
    if (tid == 0) asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, bar = smem_u32(&mbar[warp]), abase = smem_u32(arena);
    const unsigned fx = smem_u32((const void*)&flg[0]), fy = smem_u32((const void*)&flg[1]);
    const unsigned lrow = (warp * 32) << 16;
    const unsigned rowoff = (lane >> 3) * 256 + (lane & 7) * 16 + 4;
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 144 * c;
        const unsigned img = C[0];
        #pragma unroll 1
        for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[img * (96 * 1024 / 4) + i];
        {{
            unsigned v[32];
            for (int i = 0; i < 32; ++i) v[i] = C[2];
            #pragma unroll 1
            for (unsigned cb = 0; cb < 512; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned nsteps = C[3];
        #pragma unroll 1
        for (unsigned s = 0; s < nsteps; ++s) {{
            const unsigned* P = C + 16 + 32 * s;
            const unsigned var = P[0], nw = P[1], idesc = P[2];
            const unsigned wa = warp * P[3], wb = warp * P[4], wd = warp * P[5];
            const unsigned LO = P[22], ahi = P[23], bhi = P[23], a2hi = P[23], a3hi = P[23], meta = P[24];
            const unsigned alo = LO | (((abase + P[6] + wa) >> 4) & 0x3fff);
            const unsigned blo = LO | (((abase + P[7] + wb) >> 4) & 0x3fff);
            const unsigned a2lo = LO | (((abase + P[9] + wa) >> 4) & 0x3fff);
            const unsigned a3lo = LO | (((abase + P[11] + wa) >> 4) & 0x3fff);
            const unsigned d1 = tbase + P[8] + wd, d2 = tbase + P[10] + wd, d3 = tbase + P[12] + wd;
            const unsigned g = P[13], f = P[14], dly = P[15], q = P[16], nk = P[17];
            const unsigned ra = abase + P[18] + rowoff, rv = P[19];
            const unsigned bsel = P[20] + (P[21] ? warp : 0u);
            const unsigned tag = ((c + 1) << 4) + s + 1, wi = warp;
            if (warp < nw) {{
                unsigned t0 = 0, t1 = 0, t2 = 0, tx = 0;
                __syncwarp();
                {chain}
                phase ^= 1; ph31 = phase << 31;
                if (lane == 0) {{ unsigned* T = tim + 64 * c + 16 * s + 4 * warp; T[0] = t0; T[1] = t1; T[2] = t2; T[3] = tx; }}
            }}
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncthreads();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            #pragma unroll 1
            for (int r = 0; r < 2; ++r) {{
                if (C[4 + 4 * r] == s) {{
                    const unsigned dst = C[5 + 4 * r], src = C[6 + 4 * r], len = C[7 + 4 * r];
                    #pragma unroll 1
                    for (unsigned i = tid; i < len / 4; i += 128)
                        ((unsigned*)(arena + dst))[i] = simg[img * (96 * 1024 / 4) + src / 4 + i];
                    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                    __syncthreads();
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                }}
            }}
        }}
        {{
            unsigned* O = out + C[1];
            const unsigned mode = C[12];
            #pragma unroll 1
            for (unsigned cb = 0; cb < 512; cb += 32) {{
                unsigned v[32];
                tmem_ld32(tbase + lrow + cb, v);
                if (mode == 0) {{
                    for (int i = 0; i < 32; ++i) O[tid * 512 + cb + i] = v[i];
                }} else {{
                    const unsigned k0 = (cb / 64) * 2;
                    if ((cb & 63) == 0) O[k0 * 128 + tid] = v[0];
                    else O[(k0 + 1) * 128 + tid] = v[31];
                }}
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

HEADER = open(__file__.replace('gen_cw.py', 'gen_cw_header.cu')).read() if False else r'''// cw.cu (generated by gen_cw.py, E0590 p11_collA)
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
    sys.stdout.write(HEADER + kernel())
