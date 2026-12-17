#!/usr/bin/env python3
"""gen_cp.py: UTCCP (tcgen05.cp) and UTCSHIFT semantics + timing.
cfg row: 0 desc_lo_tmpl 1 desc_hi 2 smem src off 3 dst tmem rel 4 ladder (4 x u8 iterations of 8 copies) 5 nreps 6 ncols dump 7 sentinel
out per cfg: dump [128][256] (semantic single copy), res [64]: ladder t1/t2 per point/rep + single copy latency."""
import sys
SHAPES = {'128x256b': 'UTCCP.T.S', '4x256b': 'UTCCP.T.S.4dp256bit', '128x128b': 'UTCCP.T.S.128dp128bit',
          '64x128b_0213': 'UTCCP.T.S.2x64dp128bit_lw02_lw13', '64x128b_0123': 'UTCCP.T.S.2x64dp128bit_lw01_lw23',
          '32x128b_x4': 'UTCCP.T.S.4x32dp128bit', '128x256b_u4': 'UTCCP.T.S.U4x16P64', '128x256b_u6': 'UTCCP.T.S.U6x16P32'}
def cp_kernel(sh):
    op = SHAPES[sh]
    one = f'{op} tmem[UV0], gdesc[UDV0]'
    body = '\n            '.join([one] * 8)
    blk = lambda core: f'''__sass__(in(dt), in(dlo), in(dhi), in(bar), in(ph31), in(iters), out(t0), out(t1), out(t2)) {{
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $dlo
            R2UR UDV0.y, $dhi
            NOP
            NOP
            MOV V0, $iters
            CS2R.32 $t0, SR_CLOCKLO
        {core}
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }}'''
    loop = f'''loop:
            {body}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop'''
    single = f'''loop:
            {one}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop'''
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
cp_{sh}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
        const unsigned* __restrict__ simg)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[i];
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
    const unsigned lrow = (warp * 32) << 16;
    unsigned phase = 0, ph31 = 0;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 16 * c;
        unsigned* R = res + 64 * (blockIdx.x * ncfg + c);
        {{   unsigned v[32];
            for (int i = 0; i < 32; ++i) v[i] = C[7];
            for (int cb = 0; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned dlo = C[0] | (((abase + C[2]) >> 4) & 0x3fff), dhi = C[1], dt = tbase + C[3];
        // single copy (semantic + latency), iters = C[8] (= 1)
        if (warp == 0) {{
            unsigned t0 = 0, t1 = 0, t2 = 0, iters = C[8];
            __syncwarp();
            {blk(single)}
            if (lane == 0) {{ R[56] = t1 - t0; R[57] = t2 - t0; }}
        }}
        phase ^= 1; ph31 = phase << 31;
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if (blockIdx.x == 0) {{
            unsigned* O = dump + (size_t)c * 128 * 256 + (size_t)tid * 256;
            for (unsigned cb = 0; cb < C[6]; cb += 32) {{
                unsigned v[32]; tmem_ld32(tbase + lrow + cb, v);
                for (int i = 0; i < 32; ++i) O[cb + i] = v[i];
            }}
        }}
        __syncthreads();
        const unsigned ladder = C[4], nreps = C[5];
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) {{
            const unsigned iters = (ladder >> (8 * p)) & 0xff;
            if (!iters) continue;
            #pragma unroll 1
            for (unsigned r = 0; r < nreps; ++r) {{
                unsigned t0 = 0, t1 = 0, t2 = 0;
                __syncthreads();
                if (warp == 0) {{
                    __syncwarp();
                    {blk(loop)}
                    if (lane == 0) {{ R[2 * (p * 4 + r)] = t1 - t0; R[2 * (p * 4 + r) + 1] = t2 - t0; }}
                }}
                phase ^= 1; ph31 = phase << 31;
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
if __name__ == '__main__':
    exec(open('gen_sem.py').read().split("def emit(forms)")[0].replace("exec(_src)", "exec(_src)"))
    sys.stdout.write(HDR + ''.join(cp_kernel(s) for s in SHAPES))
