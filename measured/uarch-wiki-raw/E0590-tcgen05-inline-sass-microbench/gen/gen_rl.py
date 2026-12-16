#!/usr/bin/env python3
"""gen_rl.py: minimum producer->consumer distance for a uniform register read by a tcgen05 op.
Kernel rl_<consumer>(mode, out, ...): leaf (producer p, distance index d) selected by a binary tree on mode.
Every block: preload UV0 = OLD (TMEM col 0 address, long before), then producer writes UV0 = NEW (col 128)
with a PINNED stall, then the consumer reads UV0 immediately. The consumer's side effect says which value it used."""
import sys
DIST = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 24, 28, 32, 40]
BINPATCH = False
PRODS = ['r2ur', 'umov', 'uiadd3']

def span(s):
    s = max(1, s)
    return '{S%d%s W- R- B-}' % (s, ' Y' if s >= 12 else '')

def producer_lines(p, d):
    """producer writes UV0 = $dnew (r2ur) / 0x80 (umov) / UV0+0x80 (uiadd3), then pads so the consumer issues d cycles later."""
    first = min(d, 15); rest = d - first
    ins = {'r2ur': 'R2UR UV0, $dnew', 'umov': 'UMOV UV0, 0x80', 'uiadd3': 'UIADD3 UV0, UPT, UPT, UV0, 0x80, URZ'}[p]
    L = [f'{span(first)} {ins}']
    while rest > 0:
        k = min(rest, 15); L.append(f'{span(k)} NOP'); rest -= k
    return L

CONSUMERS = {
 # name: (setup lines, consumer line, needs commit+wait)
 'hmma': (['R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV2.y, $idesc', 'UMOV UDV2.x, URZ'],
          '{S1 W- R5 B-} UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT', True),
 'imma': (['R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV2.y, $idesc', 'UMOV UDV2.x, URZ'],
          '{S1 W- R5 B-} UTCIMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT', True),
 'qmma': (['R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV2.y, $idesc', 'UMOV UDV2.x, URZ'],
          '{S1 W- R5 B-} UTCQMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT', True),
 'ldtm': ([], '{S1 W5 R- B-} LDTM $v, tmem[UV0]', False),
 'sttm': ([], '{S1 W- R5 B-} STTM tmem[UV0], $marker', False),
 'utccp': (['R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi'], '{S1 W- R5 B-} UTCCP.T.S.4dp256bit tmem[UV0], gdesc[UDV0]', True),
}

def leaf(cons, p, d):
    setup, line, commit = CONSUMERS[cons]
    L = ['R2UR UV1, $bar', 'R2UR UV0, $dold'] + setup
    L += ['{S15 Y} NOP', '{S15 Y} NOP', '{S15 Y} NOP']           # OLD value long settled
    if BINPATCH:
        L += ['UMOV UV7, 0x%x' % (0x7700 | (PRODS.index(p) << 6) | d), '{S15 Y} NOP']
        ins = {'r2ur': 'R2UR UV0, $dnew', 'umov': 'UMOV UV0, 0x80', 'uiadd3': 'UIADD3 UV0, UPT, UPT, UV0, 0x80, URZ'}[p]
        L += ['{S13 Y W- R- B-} ' + ins]
    else:
        L += producer_lines(p, d)
    L.append(line)
    if commit:
        L += ['UTCBAR [UV1], URZ', 'spin:', 'SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31', '@!VP0 BRA spin']
    elif cons == 'ldtm' and BINPATCH:
        L[-1] = 'LDTM $v, tmem[UV0]'
        L += ['IADD3 $w, PT, PT, $v, RZ, RZ']
    elif cons == 'ldtm':
        L += ['IADD3 $w, PT, PT, $v, RZ, RZ']
    else:
        L += ['FENCE.VIEW.ASYNC.T']
    body = '\n            '.join(x if x.endswith(':') else x for x in L)
    binders = 'in(bar = bar_), in(dold = dold_), in(dnew = dnew_), in(alo = alo_), in(ahi = ahi_), in(idesc = idesc_), in(ph31), in(marker = marker_), ' + ('out(v), out(w)' if cons == 'ldtm' else 'inout(v)')
    return f'''__sass__({binders}) {{
            {body}
            }}'''

def tree(cons, leaves, lo, hi, ind):
    if hi - lo == 1:
        p, d = leaves[lo]
        return ' ' * ind + leaf(cons, p, d) + '\n'
    mid = (lo + hi) // 2
    return (' ' * ind + f'if (mode < {mid}u) {{\n' + tree(cons, leaves, lo, mid, ind + 4) + ' ' * ind + '} else {\n' +
            tree(cons, leaves, mid, hi, ind + 4) + ' ' * ind + '}\n')

def rl_kernel(cons):
    leaves = [(p, d) for p in PRODS for d in DIST]
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
rl_{cons}(unsigned mode, unsigned* out, const unsigned* __restrict__ prm)
{{
    __shared__ __align__(1024) unsigned arena[4096];
    __shared__ __align__(8) unsigned long long mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32;
    const unsigned* Pp = prm + 16 * (tid % 32);
    const unsigned fill = Pp[0], lbo_t = Pp[1], ahi = Pp[2], idesc = Pp[3], sentinel = Pp[4], marker = Pp[5], zero = Pp[6];
    for (unsigned i = tid; i < 4096; i += 128) arena[i] = fill;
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
    const unsigned tb = tbase_s, bar = smem_u32(&mbar);
    const unsigned lrow = (warp * 32) << 16;
    {{   // sentinel everywhere in cols 0..255, and a distinct value per column in cols 256..511 (for LDTM)
        unsigned v[32];
        for (int i = 0; i < 32; ++i) v[i] = sentinel;
        for (int cb = 0; cb < 256; cb += 32) tmem_st32(tb + lrow + cb, v);
        for (int cb = 256; cb < 512; cb += 32) {{ for (int i = 0; i < 32; ++i) v[i] = 0xc0de0000u | (cb + i); tmem_st32(tb + lrow + cb, v); }}
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned a = smem_u32(arena);
    const unsigned alo = ((a >> 4) & 0x3fff) | lbo_t;
    // LDTM reads cols 256/384 (OLD/NEW); everyone else targets cols 0/128.
    const unsigned dold = tb + zero + {256 if cons == 'ldtm' else 0}, dnew = dold + 0x80;
    unsigned ph31 = zero, v = zero, w = 0;
    const unsigned bar_ = bar + zero, dold_ = dold, dnew_ = dnew, alo_ = alo + zero, ahi_ = ahi, idesc_ = idesc, marker_ = marker;
    if (warp == 0) {{
        __syncwarp();
{tree(cons, [(p, d) for p in PRODS for d in DIST], 0, len(PRODS) * len(DIST), 8)}
        if (tid == 0) out[200] = v + w * 0;
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (warp == 0) {{
        unsigned c0, c1;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(c0) : "r"(tb) : "memory");
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {{%0}}, [%1];" : "=r"(c1) : "r"(tb + 128) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (tid == 0) {{ out[201] = c0; out[202] = c1; out[203] = tb; }}
    }}
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tb) : "memory");
}}
'''

VR = '__device__ __forceinline__ unsigned vr(unsigned x) { unsigned y; asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x)); return y; }\n'
if __name__ == '__main__':
    exec(open('gen_mma.py').read().replace("if __name__ == '__main__':", 'if False:'))
    sys.stdout.write(HEADER + VR + ''.join(rl_kernel(c) for c in sys.argv[1].split(',')))
