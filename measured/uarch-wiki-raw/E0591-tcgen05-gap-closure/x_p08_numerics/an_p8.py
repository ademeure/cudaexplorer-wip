"""an_p8.py: score batch1 (hw_batch1.pkl) against the a-priori law (pred_pre.pkl, computed before submit) and named rivals.
Writes result_core3.json, result_core5.json, result_core4.json, verdicts.json."""
import sys, os, json, pickle
X = '<scratch>/tc5/x_p08_numerics'
sys.path.insert(0, X); os.chdir(X)
from p8lib import *
from run_p8 import predict_law
import p8bs
from multiprocessing import Pool

hw = pickle.load(open(f'{X}/hw_batch1.pkl', 'rb'))
CS = pickle.load(open(f'{X}/cases.pkl', 'rb'))['cases']
PRE = pickle.load(open(f'{X}/pred_pre.pkl', 'rb'))
byname = {c['name']: c for c in CS}

def alt_layout_case(c):
    """rival: the hardware read the same image under K-major no-swizzle (for swizzled / MN-major operands)."""
    from run_p8 import build_img
    img, la, lb = build_img(c)
    c2 = dict(c)
    if (c['lay'][0], c['lay'][1]) != ('K', 0):
        c2['A'] = read_codes(img.s, 0, 'K', 0, c['M'], c['A'].shape[1], c['afmt']) if c['afmt'] not in ('e2m1', 'e2m3', 'e3m2') or True else c['A']
    if (c['lay'][2], c['lay'][3]) != ('K', 0):
        c2['B'] = read_codes(img.s, 48 * 1024, 'K', 0, c['N'], c['B'].shape[1], c['bfmt'])
    return c2

def rivals(c):
    R = {}
    f16 = c['f16acc']
    R['F24'] = dict(F=24); R['F26'] = dict(F=26)
    R['exact_same_rounding'] = dict(F=10 ** 6, xmin=None)
    if f16: R['RZ_f16_output'] = dict(omode='rz')
    else: R['RNE_f32_output'] = dict(omode='rne')
    R['C_exact'] = dict(c_trunc=False)
    return R

def job(args):
    name, rname, over, alt = args
    c = byname[name]
    if alt: c = alt_layout_case(c)
    return name, rname, predict_law(c, **over)

def negjob(args):
    name, rname = args
    c = dict(byname[name])
    if rname == 'negate_ignored':
        c['neg'] = (0, 0); return name, rname, predict_law(c)
    if rname == 'negate_result':        # D = -(AB + C)
        c['neg'] = (0, 0); P = predict_law(c)
        sb = 0x8000 if c['f16acc'] else 0x80000000
        nz = (P & (sb - 1)) != 0
        nan = (P == (0x7fff if c['f16acc'] else 0x7fffffff))
        return name, rname, np.where(nz & ~nan, P ^ sb, P).astype(np.uint32)
    if rname == 'negate_A_and_C':       # -(A)B + (-C): = law(-A, B, -C)
        P = predict_law(dict(c, C=None if c['C'] is None else (c['C'] ^ (0x8000 if c['f16acc'] else 0x80000000)).astype(np.uint32)))
        return name, rname, P

if __name__ == '__main__':
    safe = [c for c in CS if not c['risky'] and hw[c['name']][0] == 'ok']
    jobs = []
    for c in safe:
        if c['item'] == 'core3':
            for rn, ov in rivals(c).items(): jobs.append((c['name'], rn, ov, False))
            if c['lay'] != ('K', 0, 'K', 0): jobs.append((c['name'], 'layout_read_as_Kmajor_noswizzle', {}, True))
        else:
            jobs.append((c['name'], 'exact_same_rounding', dict(F=10 ** 6, xmin=None), False))
    njobs = [(c['name'], r) for c in safe if c['item'] != 'core3' for r in ('negate_ignored', 'negate_result', 'negate_A_and_C')]
    with Pool(4) as p:
        out = p.map(job, jobs) + p.map(negjob, njobs)
    RV = {}
    for name, rn, P in out: RV.setdefault(name, {})[rn] = P
    res = {}
    for c in safe:
        st, D, T = hw[c['name']]
        M, N = c['M'], c['N']
        lanes = [lane_of_row(M, m) for m in range(M)]
        Dmn = D[lanes, :N]
        L = PRE['law'][c['name']]
        hits = int((Dmn == L).sum())
        r = dict(file='hw_batch1.pkl (raw/batch1.json)', cell=c['name'], idesc=hex(c['idesc']), M=M, N=N, layout=c['lay'],
                 afmt=c['afmt'], bfmt=c['bfmt'], f16acc=c['f16acc'], mode=c['mode'], law_hits=hits, cells=int(L.size))
        miss = np.argwhere(Dmn != L)
        r['law_misses_first20'] = [(int(i), int(j), hex(int(Dmn[i, j])), hex(int(L[i, j]))) for i, j in miss[:20]]
        E = RV[c['name']]['exact_same_rounding']
        disc = (L != E)
        r['commit'] = dict(discriminating=int(disc.sum()), law_hits_on_discriminating=int((Dmn == L)[disc].sum()))
        r['rivals'] = {k: int((Dmn == v).sum()) for k, v in RV[c['name']].items()}
        # untouched region: columns >= N on written lanes, and (M=64) unwritten lanes keep D-init / sentinel
        init = (c['C'] if c['C'] is not None else np.full((128, 256), SENT, np.uint32))
        mask = np.ones((128, 256), bool); mask[np.ix_(lanes, range(N))] = False
        r['untouched_kept'] = [int((D[mask] == init[mask]).sum()), int(mask.sum())]
        if c['name'] == 'tf32_M128_N64_MNnone_mode3':
            r['tf32_MN_D_zero_cells'] = int((Dmn == 0).sum()); r['tf32_MN_D_sentinel_cells'] = int((Dmn == SENT).sum())
        res[c['name']] = r
        print(f"{c['name']:30s} law {hits}/{L.size} commit {r['commit']['law_hits_on_discriminating']}/{r['commit']['discriminating']} "
              f"untouched {r['untouched_kept']} rivals {r['rivals']}")
    json.dump({k: v for k, v in res.items() if byname[k]['item'] == 'core3'}, open(f'{X}/result_core3.json', 'w'), indent=1, default=str)
    core5 = {k: v for k, v in res.items() if byname[k]['item'] != 'core3'}
    core5['legality_cells'] = {c['name']: dict(idesc=hex(c['idesc']), status=hw[c['name']][0], error=None if hw[c['name']][0] == 'ok' else hw[c['name']][1][:160])
                               for c in CS if c['risky']}
    json.dump(core5, open(f'{X}/result_core5.json', 'w'), indent=1, default=str)
    # ---------- block-scaled ----------
    bsp = {var: {k: p8bs.predict(var, **kw) for k, kw in p8bs.MODELS.items()} for var in p8bs.VARS}
    core4 = {}
    for nm, var in (('nvf4_lawO_pow2', 'pow2'), ('nvf4_lawO_npow2', 'npow2'), ('nvf4_bit6', 'pow2')):
        st, D, T = hw[nm]
        if st != 'ok': core4[nm] = dict(status=st, err=D); continue
        f = D[:, :256].view(np.float32).astype(np.float64)
        L = bsp[var]['law_sumfloor_F35']
        sc = {k: int((f == v).sum()) for k, v in bsp[var].items()}
        disc = {k: int((v != L).sum()) for k, v in bsp[var].items()}
        dh = {k: int(((f == L) & (v != L)).sum()) for k, v in bsp[var].items()}
        miss = np.argwhere(f != L)
        core4[nm] = dict(file='hw_batch1.pkl (raw/batch1.json)', cell=nm, scores=sc, discriminating_vs_law=disc, law_hits_on_those=dh,
                         cells=128 * 256, law_misses_first20=[(int(i), int(j), float(f[i, j]), float(L[i, j])) for i, j in miss[:20]],
                         hi_half_nonzero_cells=int(((D[:, :256] >> 16) != 0).sum()))
        print(nm, sc)
    for nm in ('mxf8_bit6', 'mxf8_control', 'mxf8_bit3', 'nvf4_bit3'):
        st, D, T = hw[nm]
        if st != 'ok': core4[nm] = dict(status=st, err=D[:160]); continue
        f = D[:, :64].view(np.float32)
        core4[nm] = dict(file='hw_batch1.pkl', cell=nm, D_eq_256f32=int((f == 256.0).sum()), cells=128 * 64,
                         sentinel_beyond_N=int((D[:, 64:] == SENT).sum()), distinct=[hex(int(x)) for x in np.unique(D[:, :64])[:5]])
        print(nm, core4[nm])
    json.dump(core4, open(f'{X}/result_core4.json', 'w'), indent=1, default=str)
