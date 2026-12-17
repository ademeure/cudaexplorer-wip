#!/usr/bin/env python3
"""gen_cm.py (x_p14_cp_mma_maps): UTCCP || MMA scaffold. Kernels cm_<form>_<cp>, 128 threads, one CTA per SM.
Built on gen_mma.py's prologue / value check (D == nmma * expect at col 0 and N-1, all 128 lanes) with 32-word cfg rows.
cfg row (32 x u32): words 0..15 = gen_mma/cfglib row (idesc, A/B descriptors, d_rel, a_tmem_rel=A buffer 0, expect, flags);
 16 mode  17 mi (MMA ladder iterations of 16)  18 ci (UTCCP ladder iterations of 8)  19 kc (copies, seq)  20 mm (single MMAs, seq)
 21 cp desc lo template  22 cp desc hi  23 cp smem src offset  24 cp dst tmem rel  25..27 A buffers 1..3 tmem rel  28 hiters (hand-off
 iterations of 4 steps)  29 nreps (<=4)
modes: 0 MMA ladder alone (warp 0)   1 UTCCP ladder alone (warp 1)   2 both at once (warp 0 MMA, warp 1 UTCCP, after one __syncthreads)
       3 seq (warp 0): kc copies (to the disjoint cp dst) then mm single MMAs, one commit
       5 hand-off h0: per step UTCCP next A tile -> buffer (s+1)%4, TS MMA on buffer s          (only the _c256 TS kernel)
       6 h1: as h0 + UTCBAR to a never-completing sink mbarrier after each copy
       7 h2: as h0 + UTCBAR + wait (count-1 mbarrier) after each copy, then the MMA
       8 hm: the h0 loop without the copies    9 hc: the h0 loop without the MMAs
res row (64 u32) per (cta, cfg): rep r<4: [8r+0] w0 t0 [8r+1] w0 tm [8r+2] w0 t1 [8r+3] w0 t2 [8r+4] w1 t0 [8r+5] w1 t1 [8r+6] w1 t2
 (absolute SR_CLOCKLO; tm = after the copies in mode 3); [60] mismatches [61] v lane0 col0 [62] v lane0 col N-1 [63] smid"""
import sys
sys.path.insert(0, '.')
import gen_mma as G

CPOPS = {'c256': 'UTCCP.T.S', 'c32x4': 'UTCCP.T.S.4x32dp128bit'}

def cm_kernel(form, cps, handoff):
    cpop = CPOPS[cps]
    setup = '\n            '.join(G.setup_lines(form))
    one = G.mma_line(form)
    clr = G.mma_line(form, acc='!UPT')
    body16 = '\n            '.join([one] * 16)
    cp8 = '\n            '.join([f'{cpop} tmem[UV0], gdesc[UDV0]'] * 8)
    B = G.BINDERS
    wait = '''UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO'''
    mma_lad = f'''__sass__({B}, in(mi), out(t0), out(t1), out(t2)) {{
            {setup}
            MOV V0, $mi
            CS2R.32 $t0, SR_CLOCKLO
        loop:
            {body16}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
            CS2R.32 $t1, SR_CLOCKLO
            {wait}
                }}'''
    cp_lad = f'''__sass__(in(cdt), in(bar), in(clo), in(chi), in(ph31), in(ci), out(t0), out(t1), out(t2)) {{
            R2UR UV0, $cdt
            R2UR UV1, $bar
            R2UR UDV0.x, $clo
            R2UR UDV0.y, $chi
            NOP
            NOP
            MOV V0, $ci
            CS2R.32 $t0, SR_CLOCKLO
        loop:
            {cp8}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
            CS2R.32 $t1, SR_CLOCKLO
            {wait}
                }}'''
    setup_cp = G.setup_lines(form)[:-2] + ['R2UR UV3, $cdt', 'R2UR UDV5.x, $clo', 'R2UR UDV5.y, $chi', 'NOP', 'NOP']
    setup_cp = '\n            '.join(setup_cp)
    seq = f'''__sass__({B}, in(cdt), in(clo), in(chi), in(kc), in(mm), out(t0), out(tm), out(t1), out(t2)) {{
            {setup_cp}
            MOV V0, $kc
            MOV V1, $mm
            CS2R.32 $t0, SR_CLOCKLO
            ISETP.EQ.AND VP2, PT, V0, RZ, PT
            @VP2 BRA cpdone
        cploop:
            {cpop} tmem[UV3], gdesc[UDV5]
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA cploop
        cpdone:
            CS2R.32 $tm, SR_CLOCKLO
            ISETP.EQ.AND VP2, PT, V1, RZ, PT
            @VP2 BRA mmdone
        mmloop:
            {one}
            IADD3 V1, PT, PT, V1, -0x1, RZ
            ISETP.NE.AND VP1, PT, V1, RZ, PT
            @VP1 BRA mmloop
        mmdone:
            CS2R.32 $t1, SR_CLOCKLO
            {wait}
                }}'''
    hblocks = {}
    if handoff:
        bufs = ['UV2', 'UV7', 'UV8', 'UV9']
        setup_h = G.setup_lines(form)[:-2] + ['R2UR UV7, $a1', 'R2UR UV8, $a2', 'R2UR UV9, $a3', 'R2UR UV10, $sink', 'R2UR UV11, $bar2',
                                             'R2UR UDV5.x, $clo', 'R2UR UDV5.y, $chi', 'NOP', 'NOP']
        setup_h = '\n            '.join(setup_h)
        for fl in ('h0', 'h1', 'h2', 'hm', 'hc'):
            steps = []
            for s in range(4):
                if fl != 'hm': steps.append(f'{cpop} tmem[{bufs[(s + 1) % 4]}], gdesc[UDV5]')
                if fl == 'h1': steps.append('UTCBAR [UV10], URZ')
                if fl == 'h2':
                    steps += ['UTCBAR [UV11], URZ', f'hspin{s}:', 'SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar2], V2', f'@!VP0 BRA hspin{s}',
                              'LOP3.LUT V2, V2, 0x80000000, RZ, 0x3c, !PT']
                if fl != 'hc': steps.append(one.replace('tmem[UV2]', f'tmem[{bufs[s]}]'))
            st = '\n            '.join(steps)
            hblocks[fl] = f'''__sass__({B}, in(a1), in(a2), in(a3), in(sink), in(bar2), in(ph2), in(clo), in(chi), in(hiters), out(t0), out(t1), out(t2)) {{
            {setup_h}
            MOV V0, $hiters
            MOV V2, $ph2
            CS2R.32 $t0, SR_CLOCKLO
        loop:
            {st}
            IADD3 V0, PT, PT, V0, -0x1, RZ
            ISETP.NE.AND VP1, PT, V0, RZ, PT
            @VP1 BRA loop
            CS2R.32 $t1, SR_CLOCKLO
            {wait}
                }}'''
    hcode = ''
    for mode, fl in zip((5, 6, 7, 8, 9), ('h0', 'h1', 'h2', 'hm', 'hc')):
        if fl in hblocks:
            hcode += f'''
                else if (warp == 0 && mode == {mode}) {{
                    __syncwarp();
                    {hblocks[fl]}
                    phase ^= 1; ph31 = phase << 31;
                    nmma += {'0' if fl == 'hc' else 'hiters * 4'};
                    w0 = 1;
                }}'''
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
cm_{form}_{cps}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
           unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{{
    SCAFFOLD_PROLOGUE
    const unsigned bar2 = smem_u32(&mbar2), sink = smem_u32(&msink);
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        CFG_LOAD
        const unsigned mode = C[16], mi = C[17], ci = C[18], kc = C[19], mm = C[20];
        const unsigned clo = C[21] | (((abase + C[23]) >> 4) & 0x3fff), chi = C[22];
        const unsigned cdt = tbase + C[24], a1 = tbase + C[25], a2 = tbase + C[26], a3 = tbase + C[27];
        const unsigned hiters = C[28], creps = C[29] ? C[29] : 3u, ph2 = C[30];
        if (warp == 0) {{
            unsigned t0 = 0, t1 = 0, t2 = 0;
            __syncwarp();
            __sass__({B}, out(t0), out(t1), out(t2)) {{
            {setup}
            CS2R.32 $t0, SR_CLOCKLO
            {clr}
            CS2R.32 $t1, SR_CLOCKLO
            {wait}
                }}
            phase ^= 1; ph31 = phase << 31;
        }}
        #pragma unroll 1
        for (unsigned r = 0; r < creps; ++r) {{
            unsigned t0 = 0, tm = 0, t1 = 0, t2 = 0, w0 = 0, w1 = 0;
            __syncthreads();
            if (warp == 0 && (mode == 0 || mode == 2)) {{
                __syncwarp();
                {mma_lad}
                phase ^= 1; ph31 = phase << 31;
                nmma += mi * 16; w0 = 1;
            }}
            else if (warp == 1 && (mode == 1 || mode == 2)) {{
                __syncwarp();
                {cp_lad}
                phase ^= 1; ph31 = phase << 31;
                w1 = 1;
            }}
            else if (warp == 0 && mode == 3) {{
                __syncwarp();
                {seq}
                phase ^= 1; ph31 = phase << 31;
                nmma += mm; w0 = 1;
            }}{hcode}
            if (lane == 0 && r < 4) {{
                if (w0) {{ R[8 * r] = t0; R[8 * r + 1] = tm; R[8 * r + 2] = t1; R[8 * r + 3] = t2; }}
                if (w1) {{ R[8 * r + 4] = t0; R[8 * r + 5] = t1; R[8 * r + 6] = t2; }}
            }}
        }}
        __syncthreads();
        SCAFFOLD_CHECK
    }}
    SCAFFOLD_EPILOGUE
}}
'''

def emit_kernels():
    out = ''
    for form in ('h_ts', 'h_ss'):
        for cps in ('c256', 'c32x4'):
            k = cm_kernel(form, cps, handoff=(form == 'h_ts' and cps == 'c256'))
            cfg = G.CFG.replace('cfgs + 16 * c', 'cfgs + 32 * c')
            pro = G.PRO
            a = '    __shared__ __align__(8) unsigned long long mbar;\n'
            assert a in pro
            pro = pro.replace(a, a + '    __shared__ __align__(8) unsigned long long mbar1, mbar2, msink;\n')
            b = '        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");\n'
            assert b in pro
            pro = pro.replace(b, b + '        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar1)) : "memory");\n'
                                   '        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar2)) : "memory");\n'
                                   '        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1048575;" :: "r"(smem_u32(&msink)) : "memory");\n')
            c = '    const unsigned bar = smem_u32(&mbar);\n'
            assert c in pro
            pro = pro.replace(c, '    const unsigned bar = (warp == 1) ? smem_u32(&mbar1) : smem_u32(&mbar);\n')
            k = k.replace('SCAFFOLD_PROLOGUE', pro).replace('CFG_LOAD', cfg).replace('SCAFFOLD_CHECK', G.CHECK).replace('SCAFFOLD_EPILOGUE', G.EPI)
            out += k
    return out

if __name__ == '__main__':
    sys.stdout.write(G.HEADER + emit_kernels())
