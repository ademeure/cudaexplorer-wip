#!/usr/bin/env python3
"""gen_mma.py: emit tcmma.cu, one kernel per SASS MMA form, each a CUDA scaffold around
__sass__ timed blocks. Runtime: idesc, descriptors, TMEM addresses, ladder come from a cfg table.

cfg row (16 x u32):
 0 idesc            1 a_off (smem byte offset of A) | 0x80000000 => A from TMEM (a_tmem rel addr in word 8)
 2 a_desc_lo_tmpl   3 a_desc_hi        4 b_off   5 b_desc_lo_tmpl  6 b_desc_hi
 7 d_rel (lane<<16|col)  8 a_tmem_rel  9 sfa_rel  10 sfb_rel  11 meta_rel (0xffffffff = none)
 12 expect (f32 or s32 bits per MMA increment)  13 ladder (4 x u8 iterations of 16 MMAs)
 14 flags: bit0 d_is_int, bit1 skip value check, bits 8..15 nreps, bits 16..23 check col (N-1)
 15 single (u8 count for the 'short' ladder: n single MMAs, 0 = skip)
res row (64 x u32) per (cta, cfg):
 [0..47]  ladder: for point p (0..3), rep r (0..nreps-1 <=3): slot 2*(p*4+r) = t1-t0 (issue), +1 = t2-t0 (done)
 [48..55] short: for rep r (0..3): 2*r = issue, +1 = done, n single MMAs (1-by-1 loop)
 [56..59] commit-only: rep r = done
 [60] mismatches  [61] value lane0 col0  [62] value lane0 colN-1 [63] smid
"""
import sys

FORMS = {
 # name: (opcode text, a_is_tmem, has_scale, extra modifiers)
 'h_ss':   ('UTCHMMA', False, False, ''),
 'h_ts':   ('UTCHMMA', True,  False, ''),
 'i_ss':   ('UTCIMMA', False, False, ''),
 'i_ts':   ('UTCIMMA', True,  False, ''),
 'q_ss':   ('UTCQMMA', False, False, ''),
 'q_ts':   ('UTCQMMA', True,  False, ''),
 'qs_ss':  ('UTCQMMA', False, True,  ''),
 'qs_ts':  ('UTCQMMA', True,  True,  ''),
 'o2_ss':  ('UTCOMMA', False, True,  ''),
 'o2_ts':  ('UTCOMMA', True,  True,  ''),
 'o4_ss':  ('UTCOMMA.4X', False, True, ''),
 'o4_ts':  ('UTCOMMA.4X', True,  True, ''),
 'hws_ss': ('UTCHMMA.WS', False, False, ''),
 'hws_ts': ('UTCHMMA.WS', True,  False, ''),
 'qws_ss': ('UTCQMMA.WS', False, False, ''),
 'iws_ss': ('UTCIMMA.WS', False, False, ''),
}

def mma_line(form, acc='UPT', amod='', bmod='', d='UV0'):
    op, ats, sc, _ = FORMS[form.replace('_rot', '')]
    a = (('tmem[UDV4]' if (op.startswith('UTCOMMA') or sc) else 'tmem[UV2]') if ats else 'gdesc[UDV0]') + amod
    b = 'gdesc[UDV1]' + bmod
    s = ', tmem[UDV3]' if sc else ''
    return f"{op} {a}, {b}, tmem[{d}], tmem[UDV2.x], idesc[UDV2.y]{s}, {acc}"

def setup_lines(form):
    _, ats, sc, _ = FORMS[form.replace('_rot', '')]
    L = ["R2UR UV0, $dt", "R2UR UV1, $bar", "R2UR UDV0.x, $alo", "R2UR UDV0.y, $ahi",
         "R2UR UDV1.x, $blo", "R2UR UDV1.y, $bhi", "R2UR UDV2.x, $meta", "R2UR UDV2.y, $idesc"]
    if ats: L += (["R2UR UDV4.x, $at", "UMOV UDV4.y, URZ"] if (FORMS[form.replace('_rot', '')][0].startswith('UTCOMMA') or sc) else ["R2UR UV2, $at"])
    if sc: L += ["R2UR UDV3.x, $sfa", "R2UR UDV3.y, $sfb"]
    if form.endswith('_rot'): L += ["R2UR UV4, $d1", "R2UR UV5, $d2", "R2UR UV6, $d3"]
    L += ["NOP", "NOP"]
    return L

BINDERS = "in(dt), in(d1), in(d2), in(d3), in(bar), in(alo), in(ahi), in(blo), in(bhi), in(meta), in(idesc), in(at), in(sfa), in(sfb), in(ph31)"

def kernel(form, unroll=16):
    _, ats, sc, _ = FORMS[form.replace('_rot', '')]
    setup = '\n            '.join(setup_lines(form))
    if form.endswith('_rot'):
        body = '\n            '.join(mma_line(form, d=['UV0', 'UV4', 'UV5', 'UV6'][i % 4]) for i in range(unroll))
    else:
        body = '\n            '.join([mma_line(form)] * unroll)
    one = mma_line(form)
    clr = mma_line(form, acc='!UPT')
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
mma_{form}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    SCAFFOLD_PROLOGUE
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        CFG_LOAD
        if (warp == 0) {{
            // clear D: one overwrite MMA, then commit+wait (untimed)
            {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                __syncwarp();
                __sass__({BINDERS}, out(t0), out(t1), out(t2)) {{
            {setup}
            CS2R.32 $t0, SR_CLOCKLO
            {clr}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
            }}
            // ladder: iters x {unroll} MMAs
            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {{
                const unsigned iters = (ladder >> (8 * p)) & 0xff;
                if (!iters) continue;
                #pragma unroll 1
                for (unsigned r = 0; r < nreps; ++r) {{
                    unsigned t0 = 0, t1 = 0, t2 = 0;
                    __syncwarp();
                    __sass__({BINDERS}, in(iters), out(t0), out(t1), out(t2)) {{
            {setup}
            MOV V0, $iters
            CS2R.32 $t0, SR_CLOCKLO
        loop:
            {body}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                    }}
                    phase ^= 1; ph31 = phase << 31;
                    nmma += iters * {unroll};
                    if (lane == 0) {{ R[2 * (p * 4 + r)] = (unsigned)(t1 - t0); R[2 * (p * 4 + r) + 1] = (unsigned)(t2 - t0); }}
                }}
            }}
            // short: n single MMAs one by one
            #pragma unroll 1
            for (unsigned r = 0; single && r < 4; ++r) {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                __syncwarp();
                __sass__({BINDERS}, in(single), out(t0), out(t1), out(t2)) {{
            {setup}
            MOV V0, $single
            CS2R.32 $t0, SR_CLOCKLO
        loop:
            {one}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}
                phase ^= 1; ph31 = phase << 31;
                nmma += single;
                if (lane == 0) {{ R[48 + 2 * r] = (unsigned)(t1 - t0); R[48 + 2 * r + 1] = (unsigned)(t2 - t0); }}
            }}
        }}
        SCAFFOLD_CHECK
    }}
    SCAFFOLD_EPILOGUE
}}
'''

PRO = r'''
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    __shared__ unsigned nmma_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // operand arena: 96 KiB of fill_a then fill_b halves
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x)
        ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s;
    const unsigned bar = smem_u32(&mbar);
    const unsigned abase = smem_u32(arena);
    unsigned phase = 0, ph31 = 0;
    // scale-factor / A-in-TMEM staging region: columns 256..511, every lane, filled with fill_sf (scales)
    // and columns 384..511 with fill_a (TS A operands); D lives in columns 0..255.
    {
        const unsigned lrow = (warp * 32) << 16;
        unsigned v[32];
        for (int i = 0; i < 32; ++i) v[i] = fill_sf;
        for (int cb = 256; cb < 384; cb += 32) tmem_st32(tbase + lrow + cb, v);
        for (int i = 0; i < 32; ++i) v[i] = fill_a;
        for (int cb = 384; cb < 512; cb += 32) tmem_st32(tbase + lrow + cb, v);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
'''

CFG = r'''
        const unsigned* C = cfgs + 16 * c;
        unsigned* R = res + 64 * (blockIdx.x * ncfg + c);
        const unsigned idesc = C[0];
        const unsigned aoff = C[1] & 0x7fffffffu;
        const unsigned alo = C[2] | (((abase + aoff) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned ladder = C[13], flags = C[14], single = C[15] & 0xff;
        const unsigned dstr = C[15] >> 16, d1 = dt + dstr, d2 = dt + 2 * dstr, d3 = dt + 3 * dstr;
        const unsigned nreps = (flags >> 8) & 0xff ? ((flags >> 8) & 0xff) : 3;
        unsigned nmma = 1;   // the clear MMA
'''

CHECK = r'''
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        if (warp == 0 && lane == 0) nmma_s = nmma;
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {
            const unsigned n = nmma_s;
            const unsigned colN = (flags >> 16) & 0xff;
            const unsigned lrow = (warp * 32) << 16;
            unsigned v0, v1;
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v0) : "r"(dt + lrow) : "memory");
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v1) : "r"(dt + lrow + colN) : "memory");
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            unsigned want;
            if (flags & 1) want = (unsigned)((int)C[12] * (int)n);
            else want = __float_as_uint(__uint_as_float(C[12]) * (float)n);
            const bool live = !(flags & 4) || (lane < 16);
            const unsigned bad = live ? (v0 != want) + (v1 != want) : 0;
            const unsigned nbad = __reduce_add_sync(0xffffffffu, bad);
            if (blockIdx.x == 0) { dump[(c * 128 + tid) * 2] = v0; dump[(c * 128 + tid) * 2 + 1] = v1; }
            __shared__ unsigned badw[4];
            if (lane == 0) badw[warp] = nbad;
            __syncthreads();
            if (tid == 0) {
                R[60] = (flags & 2) ? 0xffffffffu : badw[0] + badw[1] + badw[2] + badw[3];
                R[61] = v0; R[62] = v1;
                unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); R[63] = smid;
            }
            __syncthreads();
        }
'''

EPI = r'''
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
'''

HEADER = r'''// tcmma.cu (generated by gen_mma.py): tcgen05 MMA throughput / latency, timed regions in inline SASS.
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
'''

def emit(forms, unroll=16):
    out = HEADER
    for f in forms:
        k = kernel(f, unroll)
        k = k.replace('SCAFFOLD_PROLOGUE', PRO).replace('CFG_LOAD', CFG).replace('SCAFFOLD_CHECK', CHECK).replace('SCAFFOLD_EPILOGUE', EPI)
        out += k
    return out

if __name__ == '__main__':
    forms = sys.argv[1].split(',') if len(sys.argv) > 1 else ['h_ss']
    sys.stdout.write(emit(forms))
