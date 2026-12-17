#!/usr/bin/env python3
"""gen_p13.py (x_p13_order_war, E0590): one scaffold, kernels = binary trees of __sass__ leaves selected by cfg word 13 (mode).
Scaffold (from x_utccp/gen_x2.ord2_kernel): per cfg row (24 u32) re-init 2 mbarriers, fill TMEM cols [0,256)=tfill_d,
[256,384)=tfill_a, [384,512)=tfill_a2, warp 0 runs leaf <mode>, tcgen05.wait::st, optional mbarrier poll (bar UR test), dump TMEM
lanes 0..127 x cols [0,dcols). res row (64 u32): 0 t1-t0, 1 t2-t0, 2 tag, 3 poll mask (bit0 bar, bit1 bar2), 4 poll iterations,
32..63 = lv of lanes 0..31 (LDTM read-back where a leaf has one).
cfg: 0 idesc 1 a_off 2 desc lo tmpl 3 desc hi 4 b_off 5 bdesc lo tmpl 6 bdesc hi 7 d rel 8 at rel 9 sfa rel 10 sfb rel 11 tag
     12 c1 src off (UTCCP source) 13 mode 14 c1 dst rel 15 cp desc hi 16 nv raw 17 nv kind (0 raw,1 tmem rel,2 smem desc lo off,3 bar2)
     18 sv (STTM data) 19 nv2 (data overwrite) 20 zero 21 poll flag
Families:
  sA_hts / sD_hts / sD_hss : STTM -> MMA ordering (item 1a). warp 0 STTM.x8 writes lanes 0-31 only; lanes 32-127 are the in-cell
                             stale reference.  leaves LEAVES_S.
  cD_<form>                : UTCCP(128x256b) -> accumulator D of TS forms hts (control), hws_ts, qs_ts, o2_ts (item 1b). LEAVES_C.
  w_<consumer>             : UR write-after-read (item 2). consumer reads UR X, UMOV overwrites X d cy after the consumer issued.
  lawm                     : STTM -> FENCE.VIEW.ASYNC.T -> LDTM with pinned / removed fence barrier (Law M)."""
import sys
sys.path.insert(0, '.')
HDR = open('hdr.cu').read()

def span(s, w=None, r=None, b=None, full=False):
    """stall-only span (scheduler keeps W/R/B: tcgen05 rows carry rule waits) unless full=True (writer rows: W- R- B-)."""
    s = max(1, s)
    if not full: return '{S%d%s}' % (s, ' Y' if s >= 12 else '')
    return '{S%d%s W%s R%s B%s}' % (s, ' Y' if s >= 12 else '', w or '-', r or '-', b or '-')

def pad(first_line, d):
    """first_line UNPINNED (tcgen05 rows carry rule waits the scheduler must place; a span pins every control bit), then pinned
    NOPs adding d-1 cycles. The real distance = scheduler's stall on first_line + d - 1 (read back in dis_p13.json)."""
    L = [first_line]; rest = d - 1
    while rest > 0:
        k = min(rest, 15); L.append(f'{span(k)} NOP'); rest -= k
    return L

WAIT0 = ['UTCBAR [UV1], URZ', 'spin0:', 'SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31', '@!VP0 BRA spin0']
WAIT1 = ['UTCBAR [UV1], URZ', 'spin1:', 'SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $ph31b', '@!VP0 BRA spin1']

MMA = {  # D = UV0, A tmem = UV2 (bf16 TS) or UDV4 (scaled / UTCOMMA TS), A gdesc = UDV0, B gdesc = UDV1, sf = UDV3
 'hts':    'UTCHMMA tmem[UV2], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], {acc}',
 'hss':    'UTCHMMA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], {acc}',
 'hws_ts': 'UTCHMMA.WS tmem[UV2], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], {acc}',
 'qs_ts':  'UTCQMMA tmem[UDV4], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], tmem[UDV3], {acc}',
 'o2_ts':  'UTCOMMA tmem[UDV4], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], tmem[UDV3], {acc}',
}
def mma(form, acc): return MMA[form].format(acc=acc)

def setup(form):
    L = ['R2UR UV0, $dt', 'R2UR UV1, $bar', 'R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV1.x, $blo', 'R2UR UDV1.y, $bhi',
         'UMOV UDV2.x, URZ', 'R2UR UDV2.y, $idesc']
    if form in ('hts', 'hws_ts'): L += ['R2UR UV2, $at']
    if form in ('qs_ts', 'o2_ts'): L += ['R2UR UDV4.x, $at', 'UMOV UDV4.y, URZ', 'R2UR UDV3.x, $sfa', 'R2UR UDV3.y, $sfb']
    return L

# ---------------- item 1a: STTM -> MMA ----------------
DIST_S = [1, 2, 4, 8, 16, 32, 64]
LEAVES_S = [('none', d) for d in DIST_S] + [('fv', 1), ('ld', 1), ('cw', 1), ('q4', 1)]

def leaf_s(var, form, mech, d):
    """var A: STTM.x8 -> A slot (UV3 = at) then MMA !UPT; var D: STTM.x8 -> D cols 0..7 (UV3 = dt) then MMA UPT."""
    acc = '!UPT' if var == 'A' else 'UPT'
    L = setup(form) + ['R2UR UV3, $cdst'] + ['MOV XV0.%d, $sv' % i for i in range(8)] + ['NOP', 'NOP', 'CS2R.32 $t0, SR_CLOCKLO']
    st = 'STTM.x8 tmem[UV3], XV0'
    M = mma(form, acc)
    if mech == 'none':
        L += pad(st, d) + [M]
    elif mech == 'fv':      # fence and MMA scheduled by the tool (its own waits)
        L += [st, 'FENCE.VIEW.ASYNC.T', M]
    elif mech == 'ld':      # fence + dependent LDTM of the stored address + consume, then MMA (tool-scheduled waits)
        L += [st, 'FENCE.VIEW.ASYNC.T', 'LDTM V5, tmem[UV3]', 'IADD3 $lv, PT, PT, V5, RZ, RZ', M]
    elif mech == 'cw':      # commit + mbarrier wait between STTM and MMA
        L += [st] + WAIT0 + [M]
    elif mech == 'q4':      # 4 queued STTM.x8 to unused columns (+0x40..+0x58 from the target), then the target STTM, then MMA
        L += ['STTM.x8 tmem[UV3+0x%x], XV0' % o for o in (0x40, 0x48, 0x50, 0x58)] + [st, M]
    L += ['CS2R.32 $t1, SR_CLOCKLO'] + (WAIT1 if mech == 'cw' else WAIT0) + ['CS2R.32 $t2, SR_CLOCKLO']
    return L

# ---------------- item 1b: UTCCP -> D (TS forms) ----------------
LEAVES_C = [('none', 1), ('fv', 1), ('ld', 1), ('cw', 1)]
def leaf_c(form, mech, d):
    L = setup(form) + ['R2UR UDV5.x, $c1lo', 'R2UR UDV5.y, $chi', 'R2UR UV3, $cdst', 'NOP', 'NOP', 'CS2R.32 $t0, SR_CLOCKLO']
    cp = 'UTCCP.T.S tmem[UV3], gdesc[UDV5]'
    M = mma(form, 'UPT')
    if mech == 'none':
        L += [cp, M]
    elif mech == 'fv':
        L += [cp, 'FENCE.VIEW.ASYNC.T', M]
    elif mech == 'ld':
        L += [cp, 'FENCE.VIEW.ASYNC.T', 'LDTM V5, tmem[UV3]', 'IADD3 $lv, PT, PT, V5, RZ, RZ', M]
    elif mech == 'cw':
        L += [cp] + WAIT0 + [M]
    L += ['CS2R.32 $t1, SR_CLOCKLO'] + (WAIT1 if mech == 'cw' else WAIT0) + ['CS2R.32 $t2, SR_CLOCKLO']
    return L

# ---------------- item 2: UR write-after-read ----------------
DIST_W = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 32, 40]
LEAVES_W = [('d', d) for d in DIST_W] + [('ctl', 1), ('pre', 1)]
# consumer: (setup lines, consumer line, writer line, tail lines)
HM = 'UTCHMMA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT'
CP = 'UTCCP.T.S tmem[UV0], gdesc[UDV0]'
SETM = ['R2UR UV0, $dt', 'R2UR UV1, $bar', 'R2UR UDV0.x, $alo', 'R2UR UDV0.y, $ahi', 'R2UR UDV1.x, $blo', 'R2UR UDV1.y, $bhi',
        'UMOV UDV2.x, URZ', 'R2UR UDV2.y, $idesc', 'R2UR UV5, $nv']
TAILW = WAIT0 + ['CS2R.32 $t2, SR_CLOCKLO']
WCONS = {
 'mma_d':     (SETM, HM, 'UMOV UV0, UV5', TAILW),
 'mma_idesc': (SETM, HM, 'UMOV UDV2.y, UV5', TAILW),
 'mma_adesc': (SETM, HM, 'UMOV UDV0.x, UV5', TAILW),
 'mma_bdesc': (SETM, HM, 'UMOV UDV1.x, UV5', TAILW),
 'cp_d':      (['R2UR UV0, $dt', 'R2UR UV1, $bar', 'R2UR UDV0.x, $c1lo', 'R2UR UDV0.y, $chi', 'R2UR UV5, $nv'], CP, 'UMOV UV0, UV5', TAILW),
 'cp_desc':   (['R2UR UV0, $dt', 'R2UR UV1, $bar', 'R2UR UDV0.x, $c1lo', 'R2UR UDV0.y, $chi', 'R2UR UV5, $nv'], CP, 'UMOV UDV0.x, UV5', TAILW),
 'bar':       (['R2UR UV1, $bar', 'R2UR UV5, $nv'], 'UTCBAR [UV1], URZ', 'UMOV UV1, UV5', ['CS2R.32 $t2, SR_CLOCKLO']),
 'bar_mma':   (SETM, 'UTCBAR [UV1], URZ', 'UMOV UV1, UV5', ['CS2R.32 $t2, SR_CLOCKLO']),
 'ldtm':      (['R2UR UV0, $dt', 'R2UR UV5, $nv'], 'LDTM V6, tmem[UV0]', 'UMOV UV0, UV5', None),
 'sttm':      (['R2UR UV0, $dt', 'R2UR UV5, $nv', 'MOV V7, $sv'], 'STTM tmem[UV0], V7', 'UMOV UV0, UV5', ['FENCE.VIEW.ASYNC.T', 'CS2R.32 $t2, SR_CLOCKLO']),
 'sttm_data': (['R2UR UV0, $dt', 'MOV V7, $sv'], 'STTM tmem[UV0], V7', 'MOV V7, $nv2', ['FENCE.VIEW.ASYNC.T', 'CS2R.32 $t2, SR_CLOCKLO']),
}
def leaf_w(cons, mech, d):
    su, cl, wr, tail = WCONS[cons]
    L = list(su) + ['{S15 Y} NOP', '{S15 Y} NOP', '{S15 Y} NOP']
    if cons == 'bar_mma':   # an N=256 MMA outstanding when the commit issues (the commit arrives after it completes)
        L += [HM]
    L += ['CS2R.32 $t0, SR_CLOCKLO']
    W = f'{span(1, full=True)} {wr}'   # writer: W- R- B- (never waits on the consumer)
    if mech == 'd':
        L += pad(cl, d) + [W]
    elif mech == 'ctl':     # tool-scheduled consumer and writer (whatever WAR protection the scheduler model inserts)
        L += [cl, wr]
    elif mech == 'pre':     # writer first: consumer must use NEW (detection control)
        L += [f'{span(15, full=True)} {wr}', '{S15 Y} NOP', cl]
    L += ['CS2R.32 $t1, SR_CLOCKLO']
    if cons == 'ldtm':
        L += ['IADD3 $lv, PT, PT, V6, RZ, RZ', 'CS2R.32 $t2, SR_CLOCKLO']
    else:
        L += tail
    return L

# ---------------- Law M ----------------
DIST_M = [1, 2, 4, 8, 12, 16, 24, 32]
LEAVES_M = [('nf', d) for d in DIST_M] + [('u', 1), ('u2', 1), ('u3', 1)]
def leaf_m(mech, d):
    """nf: STTM.x1, d cy, LDTM.x1 same address, no fence. u/u2/u3: STTM; FENCE.VIEW.ASYNC.T; LDTM; consume, tool-scheduled
    (u2/u3 are byte-identical leaves meant for a binary edit that clears the LDTM's / the fence-dependent waits)."""
    L = ['R2UR UV0, $dt', 'MOV V7, $sv', '{S15 Y} NOP', '{S15 Y} NOP', 'CS2R.32 $t0, SR_CLOCKLO']
    st, ld, use = 'STTM tmem[UV0], V7', 'LDTM V6, tmem[UV0]', 'IADD3 $lv, PT, PT, V6, RZ, RZ'
    if mech == 'nf':
        L += pad(st, d) + [ld, use]
    else:
        L += [st, 'FENCE.VIEW.ASYNC.T', ld, use]
    L += ['CS2R.32 $t1, SR_CLOCKLO']
    return L

ALLB = ['dt', 'bar', 'alo', 'ahi', 'blo', 'bhi', 'idesc', 'at', 'sfa', 'sfb', 'c1lo', 'chi', 'cdst', 'sv', 'nv', 'nv2', 'ph31', 'ph31b']
OUTB = ['t0', 't1', 't2', 'lv']
def block(lines):
    body = '\n            '.join(lines)
    # exact-token match
    import re
    toks = set(re.findall(r'\$([A-Za-z_][A-Za-z0-9_]*)', body))
    ins = [b for b in ALLB if b in toks]
    outs = [b for b in OUTB if b in toks]
    binders = ', '.join(['in(%s)' % b for b in ins] + ['out(%s)' % b for b in outs])
    return f'''__sass__({binders}) {{
            {body}
            }}'''

def tree(leaves, lo, hi, ind):
    if hi - lo == 1:   # unique asm after each block: blocks cross-jumping (REFUSED_MATCH multi_entry_region) + leaf-id check
        return (' ' * ind + '{ asm volatile("mov.u32 %%0, %d;" : "=r"(leafpre)); ' % (lo + 1) + leaves[lo] +
                ' asm volatile("mov.u32 %%0, %d;" : "=r"(leafid)); }\n' % (lo + 1))
    mid = (lo + hi) // 2
    return (' ' * ind + f'if (mode < {mid}u) {{\n' + tree(leaves, lo, mid, ind + 4) + ' ' * ind + '} else {\n' +
            tree(leaves, mid, hi, ind + 4) + ' ' * ind + '}\n')

PRE = r'''
__device__ __forceinline__ unsigned mb_test(unsigned addr, unsigned par) {
    unsigned r;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}" : "=r"(r) : "r"(addr), "r"(par) : "memory");
    return r;
}
'''

def kernel(kname, leaf_blocks):
    T = tree([block(b) for b in leaf_blocks], 0, len(leaf_blocks), 12)
    return f'''
extern "C" __global__ void __launch_bounds__(128, 1)
{kname}(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
       const unsigned* __restrict__ simg, unsigned tfill_d, unsigned tfill_a, unsigned tfill_a2, unsigned dcols)
{{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar[2];
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (unsigned i = tid; i < 96 * 1024 / 4; i += 128) ((unsigned*)arena)[i] = simg[i];
    if (warp == 0) {{
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }}
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena), bar = smem_u32(&mbar[0]), bar2 = smem_u32(&mbar[1]);
    const unsigned lrow = (warp * 32) << 16;
    #pragma unroll 1
    for (unsigned c = 0; c < ncfg; ++c) {{
        const unsigned* C = cfgs + 24 * c;
        if (tid == 0) {{
            if (c) {{
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar2) : "memory");
            }}
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar2) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }}
        {{   unsigned v[32];
            for (int i = 0; i < 32; ++i) v[i] = tfill_d;
            for (int cb = 0; cb < 256; cb += 32) tmem_st32(tbase + lrow + cb, v);
            for (int i = 0; i < 32; ++i) v[i] = tfill_a;
            for (int cb = 256; cb < 384; cb += 32) tmem_st32(tbase + lrow + cb, v);
            for (int i = 0; i < 32; ++i) v[i] = tfill_a2;
            for (int cb = 384; cb < 512; cb += 32) tmem_st32(tbase + lrow + cb, v);
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const unsigned idesc = C[0];
        const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
        const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
        const unsigned dt = tbase + C[7], at = tbase + C[8], sfa = tbase + C[9], sfb = tbase + C[10];
        const unsigned c1lo = C[2] | (((abase + C[12]) >> 4) & 0x3fff);
        const unsigned chi = C[15], cdst = tbase + C[14];
        const unsigned mode = C[13], nk = C[17];
        const unsigned nv = nk == 1 ? tbase + C[16] : nk == 2 ? (C[2] | (((abase + C[16]) >> 4) & 0x3fff)) : nk == 3 ? bar2 : C[16];
        const unsigned sv = C[18], nv2 = C[19], ph31 = C[20], ph31b = C[20] ^ 0x80000000u;
        if (warp == 0) {{
            unsigned t0 = 0, t1 = 0, t2 = 0, lv = 0, leafid = 0, leafpre = 0;
            __syncwarp();   // one warp sync before the tree (gen_rl style): a per-leaf __syncwarp's BRA.DIV slow path re-entered the region (REFUSED_MATCH)
{T}
            asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
            res[64 * c + 32 + lane] = lv;
            if (lane == 0) {{
                res[64 * c] = t1 - t0; res[64 * c + 1] = t2 - t0; res[64 * c + 2] = 0x0dd30000u | (C[11] & 0xffffu);
                unsigned got = 0, it = 0;
                if (C[21]) {{
                    for (it = 0; it < 400000u && got == 0; ++it) got = mb_test(bar, 0) | (mb_test(bar2, 0) << 1);
                }}
                res[64 * c + 3] = got; res[64 * c + 4] = it; res[64 * c + 5] = leafid; res[64 * c + 6] = leafpre;
            }}
            __syncwarp();
        }}
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncthreads();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        {{
            unsigned* O = dump + (size_t)c * 128 * dcols + (size_t)tid * dcols;
            for (unsigned cb = 0; cb < dcols; cb += 32) {{
                unsigned v[32]; tmem_ld32(tbase + lrow + cb, v);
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

K1 = [('sA_hts', [leaf_s('A', 'hts', m, d) for m, d in LEAVES_S]),
      ('sD_hts', [leaf_s('D', 'hts', m, d) for m, d in LEAVES_S]),
      ('sD_hss', [leaf_s('D', 'hss', m, d) for m, d in LEAVES_S])]
K1 += [('cD_' + f, [leaf_c(f, m, d) for m, d in LEAVES_C]) for f in ('hts', 'hws_ts', 'qs_ts', 'o2_ts')]
K2 = [('w_' + c, [leaf_w(c, m, d) for m, d in LEAVES_W]) for c in WCONS if c != 'bar_mma']   # w_bar_mma: REFUSED_MATCH multi_entry_region (3 builds), dropped
K2 += [('lawm', [leaf_m(m, d) for m, d in LEAVES_M])]

if __name__ == '__main__' and sys.argv[1] in ('1', '2'):
    which = sys.argv[1]
    KS = K1 if which == '1' else K2
    sys.stdout.write(HDR + PRE + ''.join(kernel(n, b) for n, b in KS))
    sys.stderr.write('%d kernels, %d leaves\n' % (len(KS), sum(len(b) for _, b in KS)))

# ---------------- follow-up (artifact 3): STTM queue -> TS-A race ----------------
QOFF = [0x40, 0x48, 0x50, 0x58, 0x60, 0x68, 0x70, 0x78]
LEAVES_Q = [('q', 0), ('q', 1), ('q', 2), ('q', 3), ('q', 4), ('q', 8), ('t1q', 4), ('q4fv', 4), ('q4ld', 4), ('q4cw', 4),
            ('q4d', 8), ('q4d', 16), ('q4d', 32), ('q4d', 64)]
def leaf_q(mech, n):
    """A var, TS UTCHMMA !UPT: n queued STTM.x8 to unused cols (+0x40..), then the target STTM.x8 (A slot), then MMA.
    t1q: target STTM first, then 4 queued, then MMA. q4fv/q4ld/q4cw: 4 queued + target + fence / fence+LDTM+use / commit+wait.
    q4d: 4 queued + target + pinned NOPs of n-1 cy, then MMA."""
    form = 'hts'; M = mma(form, '!UPT')
    L = setup(form) + ['R2UR UV3, $cdst'] + ['MOV XV0.%d, $sv' % i for i in range(8)] + ['NOP', 'NOP', 'CS2R.32 $t0, SR_CLOCKLO']
    st = 'STTM.x8 tmem[UV3], XV0'
    qn = 4 if mech != 'q' else n
    Q = ['STTM.x8 tmem[UV3+0x%x], XV0' % o for o in QOFF[:qn]]
    if mech == 'q': L += Q + [st, M]
    elif mech == 't1q': L += [st] + Q + [M]
    elif mech == 'q4fv': L += Q + [st, 'FENCE.VIEW.ASYNC.T', M]
    elif mech == 'q4ld': L += Q + [st, 'FENCE.VIEW.ASYNC.T', 'LDTM V5, tmem[UV3]', 'IADD3 $lv, PT, PT, V5, RZ, RZ', M]
    elif mech == 'q4cw': L += Q + [st] + WAIT0 + [M]
    elif mech == 'q4d': L += Q + pad(st, n) + [M]
    L += ['CS2R.32 $t1, SR_CLOCKLO'] + (WAIT1 if mech == 'q4cw' else WAIT0) + ['CS2R.32 $t2, SR_CLOCKLO']
    return L
K3 = [('sAq_hts', [leaf_q(m, n) for m, n in LEAVES_Q])]
if __name__ == '__main__' and sys.argv[1] == '3':
    sys.stdout.write(HDR + PRE + ''.join(kernel(n, b) for n, b in K3))
