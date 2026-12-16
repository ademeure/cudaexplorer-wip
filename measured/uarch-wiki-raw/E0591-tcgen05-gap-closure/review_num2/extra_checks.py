import sys, json, pickle, hashlib
sys.path.insert(0, '/tmp/review2_num2')
from load import load_tag, X
from score import *
import mylaw
R = {}
T = {t: load_tag(t, check_inputs=False) for t in ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']}
def get(tag, name):
    cs, out, _ = T[tag]; c = [x for x in cs if x['name'] == name][0]; return c, out[name]
# cubin sha
R['cubin_sha'] = hashlib.sha256(open(f'{X}/cub/tc5x_num2_1.cubin', 'rb').read()).hexdigest()
# ---- int8 ----
i8 = {}
for tag in ['e1', 'e5']:
    cs, out, _ = T[tag]
    for c in cs:
        if not c.get('int_case'): continue
        st = out[c['name']]
        A = np.asarray(c['A'], np.int64) & 0xff; B = np.asarray(c['B'], np.int64) & 0xff
        if c['afmt'] == 's8': A = np.where(A >= 128, A - 256, A)
        if c['bfmt'] == 's8': B = np.where(B >= 128, B - 256, B)
        Cc = np.asarray(c['C'], np.int64) & 0xffffffff; Cc = np.where(Cc >= 2**31, Cc - 2**32, Cc)
        ex = A @ B.T + Cc
        wrap = (ex & 0xffffffff).astype(np.uint32); sat = (np.clip(ex, -2**31, 2**31 - 1) & 0xffffffff).astype(np.uint32)
        D = st[1]
        # wrong-signedness alternatives
        Au = np.asarray(c['A'], np.int64) & 0xff; Bu = np.asarray(c['B'], np.int64) & 0xff
        As = np.where(Au >= 128, Au - 256, Au); Bs = np.where(Bu >= 128, Bu - 256, Bu)
        alt = {}
        for an, (AA, BB) in {'ss': (As, Bs), 'uu': (Au, Bu), 'su': (As, Bu), 'us': (Au, Bs)}.items():
            e2 = AA @ BB.T + Cc
            p = (e2 & 0xffffffff).astype(np.uint32) if not c['sat'] else (np.clip(e2, -2**31, 2**31 - 1) & 0xffffffff).astype(np.uint32)
            alt[an] = int((D == p).sum())
        i8[c['name']] = dict(idesc=hex(c['idesc']), sat=c['sat'], wrap=int((D == wrap).sum()), sat_hits=int((D == sat).sum()),
                            ovf_pos=int((ex > 2**31 - 1).sum()), ovf_neg=int((ex < -2**31).sum()), signedness_alts=alt,
                            C_near=[int(Cc.min()), int(Cc.max())])
R['i8'] = i8
# ---- tf32 NaN detection after truncation (A-only, B-only cells) ----
c, (st, D) = get('e1', 'special_tf32')
law = predict(c, P_(c))
A2 = np.where(c['A'] == 0x7f800001, 0x7fc00000, c['A']); B2 = np.where(c['B'] == 0x7f800001, 0x7fc00000, c['B'])
alt = predict(c, P_(c), A=A2, B=B2)
disc = law != alt
ina = np.array([(c['A'][m] == 0x7f800001).any() for m in range(128)]); inb = np.array([(c['B'][n] == 0x7f800001).any() for n in range(64)])
onlyA = disc & ina[:, None] & ~inb[None, :]; onlyB = disc & ~ina[:, None] & inb[None, :]
R['tf32nan'] = dict(disc=int(disc.sum()), hw_eq_law=int((D[disc] == law[disc]).sum()), hw_eq_nan=int((D[disc] == alt[disc]).sum()),
                    disc_onlyA=int(onlyA.sum()), law_onlyA=int((D[onlyA] == law[onlyA]).sum()), disc_onlyB=int(onlyB.sum()), law_onlyB=int((D[onlyB] == law[onlyB]).sum()),
                    hw_values_on_disc=sorted(set(hex(int(v)) for v in D[disc]))[:6])
# ---- f16acc high half / C low half ----
c, (st, D) = get('e1', 'f16acc_f16in_C')
odd = (np.arange(128) % 2 == 1)
law = predict(c, P_(c))
Cf = dict(c); Cf['C'] = np.asarray(c['C']) & 0xffff0000   # alternative: C read from high half (shifted)
Chi = dict(c); Chi['C'] = (np.asarray(c['C']) >> 16) & 0xffff
p_hi = predict(Chi, P_(Chi)); p0 = predict(dict(c, mode=3), P_(c))
init_hi = (np.asarray(c['C'], np.int64) >> 16)
R['f16acc_C'] = dict(odd_hits=int((D[odd] == law[odd]).sum()), odd_cells=int(odd.sum() * 64), hi_zero_all=int(((D >> 16) == 0).sum()),
                     odd_init_hi_nonzero=int((init_hi[odd] != 0).sum()), alt_C_from_high_hits_odd=int((D[odd] == p_hi[odd]).sum()),
                     alt_C_ignored_hits_odd=int((D[odd] == p0[odd]).sum()))
# ---- -0 census over all float dumps ----
neg0 = {}
for tag, (cs, out, _) in T.items():
    for c in cs:
        st = out[c['name']]
        if st[0] != 'ok' or c.get('int_case'): continue
        D = st[1]; f16 = ((c['idesc'] >> 4) & 3) == 0
        n = int((D == (0x8000 if f16 else 0x80000000)).sum())
        if n: neg0[f'{tag}:{c["name"]}'] = n
R['neg0_outputs_anywhere'] = neg0
# IEEE -0 predicted cells per dump (all finite products are zeros with sign -, C -0 or absent)
SB = {'tf32': 31, 'bf16': 15, 'f16': 15, 'e4m3': 7, 'e5m2': 7, 'e3m4': 7, 'e2m3': 5, 'e3m2': 5, 'e2m1': 3}
ieee_neg0 = {}
for tag, (cs, out, _) in T.items():
    for c in cs:
        st = out[c['name']]
        if st[0] != 'ok' or c.get('int_case') or c['name'].startswith('major'): continue
        D = st[1]; f16 = ((c['idesc'] >> 4) & 3) == 0
        A = np.asarray(c['A']); B = np.asarray(c['B'])
        if (c['idesc'] >> 13) & 1: A = A ^ (1 << SB[c['afmt']])
        if (c['idesc'] >> 14) & 1: B = B ^ (1 << SB[c['bfmt']])
        cnt = 0; hwpos = 0
        for m in range(128):
            da = [mylaw.dec(int(a), c['afmt']) for a in A[m]]
            if any(d[0] != 'n' or d[2] != 0 for d in da): continue
            for n in range(64):
                db = [mylaw.dec(int(b), c['bfmt']) for b in B[n]]
                if any(d[0] != 'n' for d in db): continue
                if not all(x[1] ^ y[1] for x, y in zip(da, db)): continue
                if c['mode'] == 1 and c['C'] is not None:
                    cb = int(c['C'][m, n]) & (0xffff if f16 else 0xffffffff)
                    if cb != (0x8000 if f16 else 0x80000000): continue
                cnt += 1; hwpos += int(D[m, n] == 0)
        if cnt: ieee_neg0[f'{tag}:{c["name"]}'] = dict(cells=cnt, hw_pos0=hwpos, mode=c['mode'], f16acc=f16)
R['ieee_neg0_cells'] = ieee_neg0
# ---- TS vs SS ----
ts = {}
cs5, out5, _ = T['e5']
for c in cs5:
    if not c['name'].endswith('_TS'): continue
    b = c['name'][:-3]
    for tag in ['e1', 'e3', 'e4']:
        cs, out, _ = T[tag]
        if b in out: Dss = out[b][1]; break
    ts[c['name']] = dict(identical=int((out5[c['name']][1] == Dss).sum()), func=c['func'],
                         smem_A_also_present=True)
R['ts'] = ts
# ---- subnormal outputs: RZ vs RNE on subnormal results, zero C in anchor ----
c, (st, D) = get('e1', 'subnormal_out_bf16')
law = predict(c, P_(c)); rne = predict(c, P_(c, rmode='rne'))
subout = ((D & 0x7f800000) == 0) & ((D & 0x7fffff) != 0)
d = rne != law
R['subnormal_out'] = dict(hw_subnormal_cells=int(subout.sum()), rne_hits=int((D == rne).sum()), rne_disc=int(d.sum()), rne_disc_subnormal=int((d & subout).sum()),
                          law_hits_on_rne_disc=int((D[d] == law[d]).sum()), C_nonzero_rows=int((np.asarray(c['C']) != 0).any(axis=1).sum()))
# zero C entering anchor at -126 (rows with C == 0) alternative
Cz = np.asarray(c['C'])
p_z = predict(c, P_(c, xmin=-126))
rowsz = (Cz == 0)
R['subnormal_out']['zeroC_in_anchor(-126)_hits_on_C0_cells'] = int((D[rowsz] == p_z[rowsz]).sum()); R['subnormal_out']['C0_cells'] = int(rowsz.sum())
R['subnormal_out']['law_hits_on_C0_cells'] = int((D[rowsz] == law[rowsz]).sum())
json.dump(R, open('/tmp/review2_num2/extra_checks.json', 'w'), indent=1, default=str)
print(json.dumps(R, indent=1, default=str)[:6000])
