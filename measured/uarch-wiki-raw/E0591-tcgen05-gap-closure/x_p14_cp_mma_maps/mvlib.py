"""mvlib.py: laws, expected values and decoders for the mv_* value-map kernels (gen_mv.py)."""
import numpy as np
from gen_mv import STRIDE, LDLIST, STLIST, LDMAX, STMAX, MV
SENT = lambda i: 0xeeee0000 | i
def F(l, c): code = (l << 9) | c; return (((code ^ 0x5555) << 16) | code) & 0xffffffff
def S(tid, i): lo = 0x4000 | (tid << 7) | i; return (((lo ^ 0xA5A5) << 16) | lo) & 0xffffffff

def parse_vid(vid):
    p = vid.split('_'); sid = p[0]; n = int(p[1][1:]); return sid, n, ('pk' in p), (0x100 if vid.endswith('i0x100') else 0)

def law(vid, j, stride_alt=False, rev=False):
    m = _law(vid, j, stride_alt)
    if not rev or not m: return m
    ks = sorted(m); return {k: m[ks[len(ks) - 1 - i]] for i, k in enumerate(ks)}

def _law(vid, j, stride_alt=False):
    """{reg r: (lane_rel, col_rel)} for warp-thread j under the x1/x2 law of E0589 §5.6a extended to .xN
    (register block p of an .xN op at column p * (columns of one x1 op)). stride_alt: negative-control law with
    block p at column p (stride 1) instead."""
    sid, n, pk, imm = parse_vid(vid)
    assert not pk
    out = {}
    if sid == 's32':
        for r in range(n): out[r] = (j, r)
    elif sid in ('t0', 't16'):
        if (sid == 't0') == (j < 16):
            for r in range(n): out[r] = (j - (0 if sid == 't0' else 16), r)
    elif sid == 'd64':
        a, b, q, h = j & 1, (j >> 1) & 1, (j >> 2) & 3, j >> 4
        for r in range(n): out[r] = (8 * a + 4 * h + q, (r if stride_alt else 2 * r) + b)
    elif sid == 'd128':
        for r in range(2 * n):
            p_, s = r // 2, r % 2; out[r] = (j // 4 + 8 * s, (p_ if stride_alt else 4 * p_) + j % 4)
    elif sid == 'd256':
        for r in range(4 * n):
            p_, s, e = r // 4, (r // 2) % 2, r % 2; out[r] = (j // 4 + 8 * s, (p_ if stride_alt else 8 * p_) + 2 * (j % 4) + e)
    return out

def expected(vid, rel, stride_alt=False, rev=False):
    """LD: exp_regs[tid][i] ; ST: exp_cells {(lane,col): value}. rel = lane<<16 | col (relative to the warp quadrant)."""
    sid, n, pk, imm = parse_vid(vid)
    loff, coff = rel >> 16, (rel & 0xffff) + imm
    exp_regs = np.zeros((128, 128), dtype=np.uint64); cells = {}
    for tid in range(128):
        w, j = tid // 32, tid % 32
        for i in range(128): exp_regs[tid, i] = SENT(i)
        for r, (l, c) in law(vid, j, stride_alt, rev).items():
            L, C = 32 * w + loff + l, coff + c
            exp_regs[tid, r] = F(L, C); cells[(L, C)] = S(tid, r)
    return exp_regs.astype(np.uint32), cells

def decode(words, slot):
    O = np.asarray(words[slot * STRIDE:(slot + 1) * STRIDE], dtype=np.uint32)
    regs = O[:16384].reshape(128, 128)
    nld, nst = int(O[16384]), int(O[16385])
    ldl = O[LDLIST:LDLIST + 2 * min(nld, LDMAX)].reshape(-1, 2)
    stl = O[STLIST:STLIST + 2 * min(nst, STMAX)].reshape(-1, 2)
    ldch = {(int(a) >> 16, int(a) & 0xffff): int(v) for a, v in ldl}
    stch = {(int(a) >> 16, int(a) & 0xffff): int(v) for a, v in stl}
    return regs, nld, ldch, nst, stch

def check(vid, rel, mode, words, slot, stride_alt=False, rev=False):
    regs, nld, ldch, nst, stch = decode(words, slot)
    exp_regs, cells = expected(vid, rel, stride_alt, rev)
    r = dict(variant=vid, rel=rel, mode=mode)
    if mode & 1:
        mm = regs != exp_regs
        r.update(ld_mismatch=int(mm.sum()), ld_written_regs=int((regs != np.array([SENT(i) for i in range(128)], dtype=np.uint32)[None, :]).any(axis=0).sum()),
                 ld_tmem_changed=nld, ld_first_mismatch=[(int(t), int(i), hex(int(regs[t, i])), hex(int(exp_regs[t, i]))) for t, i in zip(*np.where(mm))][:4])
    if mode & 2:
        miss = sum(1 for k, v in cells.items() if stch.get(k) != v)
        extra = sum(1 for k in stch if k not in cells)
        r.update(st_expected_cells=len(cells), st_changed=nst, st_mismatch=miss, st_unexpected=extra,
                 st_cols=[min(c for _, c in stch) if stch else None, max(c for _, c in stch) if stch else None],
                 st_lanes=[min(l for l, _ in stch) if stch else None, max(l for l, _ in stch) if stch else None])
    return r

if __name__ == '__main__':
    # CPU self-check: laws reproduce the E0589 x1/x2 table and are injective (unique cells); alt law differs for n>=2
    for vid in MV:
        sid, n, pk, imm = parse_vid(vid)
        if pk: continue
        e, cells = expected(vid, 0)
        nexp = {'s32': 128 * n, 't0': 64 * n, 't16': 64 * n, 'd64': 128 * n, 'd128': 256 * n, 'd256': 512 * n}[sid]
        assert len(cells) == nexp, (vid, len(cells), nexp)
        e2, c2 = expected(vid, 0, stride_alt=True); e3, c3 = expected(vid, 0, rev=True)
        print(vid, 'cells', len(cells), 'alt(stride1) differs in', int((e != e2).sum()), 'regs; alt(reversed regs) differs in', int((e != e3).sum()))
