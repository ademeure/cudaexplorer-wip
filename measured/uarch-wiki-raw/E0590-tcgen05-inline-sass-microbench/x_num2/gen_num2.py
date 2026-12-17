#!/usr/bin/env python3
"""gen_num2.py (copy of x_scaled/gen_sem2.py with plain h/q/i SS+TS forms for D-init numerics): semantics instrument for scale_d imm / .ASHIFT written in SASS (extends gen_sem.py).
Per cfg: smem image -> arena; TMEM image -> cols [256,512); D cols [0,256) <- sentinel, or <- dimg (D-init image) when cfg[14]==0xffffffff;
then one of 4 MMA sequences (cfg[12] = mode):
  1: MOD(UPT)               2: PLAIN(!UPT); MOD(UPT)        3: MOD(!UPT)             4: MOD(!UPT); MOD(UPT)
MOD = the form's MMA with its extra modifiers (.ASHIFT / imm), PLAIN = same MMA without them.
Dump: TMEM cols [c0, c0+ncols) (cfg[13] = c0 << 16 | ncols, ncols <= 256) of lanes 0..127 -> out[cfg][lane][0..ncols).
"""
import sys
sys.path.insert(0, '<scratch>/tc5/x_num2')
_src = open('<scratch>/tc5/x_num2/gen_mma.py').read().replace("if __name__ == '__main__':", 'if False:')
exec(_src)   # FORMS, mma_line, setup_lines, BINDERS, HEADER
FORMS['i_ts'] = ('UTCIMMA', True, False, '')
FORMS['hws_ts'] = ('UTCHMMA.WS', True, False, '')
# name: (base form, opcode suffix, imm)
FORMS2 = {
 'h_ss': ('h_ss', '', 0), 'h_ts': ('h_ts', '', 0),
 'q_ss': ('q_ss', '', 0), 'q_ts': ('q_ts', '', 0),
 'i_ss': ('i_ss', '', 0), 'i_ts': ('i_ts', '', 0),
}
def mma_line2(name, acc, mod=True):
    bf, suf, imm = FORMS2[name]
    line = mma_line(bf, acc=acc)
    if not mod: return line
    op = FORMS[bf][0]
    line = line.replace(op, op + suf, 1)
    if imm: line += ', 0x%x' % imm
    return line

def kernel(name):
    bf = FORMS2[name][0]
    setup = '\n            '.join(setup_lines(bf))
    seqs = {1: [mma_line2(name, 'UPT')],
            2: [mma_line2(name, '!UPT', mod=False), mma_line2(name, 'UPT')],
            3: [mma_line2(name, '!UPT')],
            4: [mma_line2(name, '!UPT'), mma_line2(name, 'UPT')]}
    def blk(lines):
        body = '\n            '.join(lines)
        return f'''__sass__({BINDERS}, out(t0), out(t1), out(t2)) {{
            {setup}
            CS2R.32 $t0, SR_CLOCKLO
            {body}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}'''
    branches = '\n            '.join(f'''{'if' if k == 1 else 'else if'} (mode == {k}) {{
                {blk(v)}
            }}''' for k, v in seqs.items())
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
sem2_{name}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ out, unsigned* __restrict__ tim,
           const unsigned* __restrict__ simg, const unsigned* __restrict__ timg, const unsigned* __restrict__ dimg)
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
        const unsigned* C = cfgs + 16 * c;
        const unsigned img = C[15];
        for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[img * (96 * 1024 / 4) + i];
        {{
            unsigned v[32];
            const unsigned* T = timg + (size_t)img * 128 * 256 + (size_t)tid * 256;
            for (int cb = 0; cb < 256; cb += 32) {{
                for (int i = 0; i < 32; ++i) v[i] = T[cb + i];
                tmem_st32(tbase + lrow + 256 + cb, v);
            }}
            const unsigned* Di = dimg + (size_t)img * 128 * 256 + (size_t)tid * 256;
            for (unsigned cb = 0; cb < 256; cb += 32) {{
                for (int i = 0; i < 32; ++i) v[i] = C[14] == 0xffffffffu ? Di[cb + i] : C[14];
                tmem_st32(tbase + lrow + cb, v);
            }}
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }}
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned idesc = C[0], aoff = C[1] & 0x7fffffffu;
        const unsigned alo = C[2] | (((abase + aoff) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
        const unsigned d1 = dt, d2 = dt, d3 = dt;
        const unsigned mode = C[12];
        unsigned t0 = 0, t1 = 0, t2 = 0;
        if (warp == 0) {{
            __syncwarp();
            {branches}
            phase ^= 1; ph31 = phase << 31;
            if (lane == 0) {{ tim[3 * c] = t1 - t0; tim[3 * c + 1] = t2 - t0; tim[3 * c + 2] = 0x5e5e0000u | c; }}
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {{
            const unsigned ncols = C[13] & 0xffff, c0 = C[13] >> 16;
            unsigned* O = out + (size_t)c * 128 * 256 + (size_t)tid * 256;
            for (unsigned cb = 0; cb < ncols; cb += 32) {{
                unsigned v[32];
                tmem_ld32(tbase + lrow + c0 + cb, v);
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

HDR = HEADER + r'''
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

def emit(names):
    return HDR + ''.join(kernel(n) for n in names)

if __name__ == '__main__':
    sys.stdout.write(emit(sys.argv[1].split(',') if len(sys.argv) > 1 else list(FORMS2)))
