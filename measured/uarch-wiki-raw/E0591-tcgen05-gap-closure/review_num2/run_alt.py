import sys, json, pickle, time
sys.path.insert(0, '/tmp/review2_num2')
from load import load_tag
from score import *
from multiprocessing import Pool
import mylaw

def rev16(Cd, fmt):
    if fmt not in ('e2m3', 'e3m2', 'e2m1'): return np.asarray(Cd)
    R = np.asarray(Cd).copy()
    for c0 in range(0, R.shape[1], 16): R[:, c0:c0 + 16] = np.asarray(Cd)[:, c0:c0 + 16][:, ::-1]
    return R

def alts(name, c):
    f16 = ((c['idesc'] >> 4) & 3) == 0
    A = {}
    if name.startswith('c_small') or name.startswith('c_dom'):
        A.update(c_exact=dict(c_mode='exact'), c_rne=dict(c_mode='rne'), c_floor=dict(c_mode='floor'), F24=dict(F=24), F26=dict(F=26),
                 c_not_in_anchor=dict(c_anchor=False), term_rne=dict(term='rne'))
    if name.startswith('zero_anchor') or name.startswith('anchor_e5m2'):
        A.update(zero_den=dict(zero='den'), zero_mbias=dict(zero='mbias'), sub_act=dict(sub='act'))
    if name.startswith('sub_anchor'):
        A.update(sub_act=dict(sub='act'), F24=dict(F=24), F26=dict(F=26), noclamp=dict(xmin=None))
    if name.startswith('sub_floor'):
        A.update(noclamp=dict(xmin=None), x132=dict(xmin=-132), x134=dict(xmin=-134), x126=dict(xmin=-126), csub_act=dict(csub='act'),
                 c_not_in_anchor=dict(c_anchor=False), c_exact=dict(c_mode='exact'))
    if name.startswith('subnormal_out'):
        A.update(noclamp=dict(xmin=None), ftz=dict(ftz_out=True), x132=dict(xmin=-132), x134=dict(xmin=-134), csub_act=dict(csub='act'))
    if name.startswith('tf32_'):
        A.update(tf32_rne=dict(tf32='rne'), tf32_full=dict(tf32='full'))
    if f16:
        A.update(rz=dict(rmode='rz'), away=dict(rmode='away'), F24=dict(F=24), F26=dict(F=26), exact_rne=dict(F=400, c_mode='exact'),
                 ovf_max_rz=dict(rmode='rz', ovf='max'), nan7e00=dict(nan_f16=0x7e00), rz32_rne='RZ32')
    if name.startswith('gridF'):
        for F in range(20, 31): A[f'F{F}'] = dict(F=F)
        A['exact'] = dict(F=400, c_mode='exact')
    if name.startswith('special') or name.startswith('cfmt0') or name.startswith('f16acc'):
        A.update(ovf_max=dict(ovf='max'), nan7fc0=dict(nan_f32=0x7fc00000, nan_f16=0x7e00), fp8_no_nan=dict(fp8nan=False))
    if name == 'e4m3_subnormal_negzero':
        A.update(ftz_in='FTZIN')
    if name.startswith('mixed') or name.startswith('neg'):
        A['msb_first'] = 'REV'
    if name.startswith('neg'):
        A['ignored'] = 'NONEG'
    return A

def rz32_rne(c):
    """double rounding alternative: grid sum -> f32 RZ -> f16 RNE."""
    P = P_(c); P2 = dict(P); P2.update(ofmt='f32', rmode='rz')
    p32 = predict(c, P2)
    out = np.zeros_like(p32)
    for m in range(128):
        for n in range(64):
            b = int(p32[m, n])
            if (b & 0x7f800000) == 0x7f800000:
                out[m, n] = 0x7fff if b & 0x7fffff else (0xfc00 if b >> 31 else 0x7c00); continue
            d = mylaw.dec(b, 'f32')
            out[m, n] = mylaw.to_bits((-1 if d[1] else 1) * d[2], d[3], 'f16', 'rne', 'inf')
    return out

def job(args):
    tag, name, c, D = args
    law = predict(c, P_(c))
    r = dict(law_hits=int((law == D).sum()), cells=int(D.size), alts={})
    for an, kw in alts(name, c).items():
        if kw == 'RZ32': p = rz32_rne(c)
        elif kw == 'REV':
            if c['afmt'] not in ('e2m3', 'e3m2', 'e2m1') and c['bfmt'] not in ('e2m3', 'e3m2', 'e2m1'): continue
            p = predict(c, P_(c), A=rev16(c['A'], c['afmt']), B=rev16(c['B'], c['bfmt']))
        elif kw == 'NONEG':
            cc = dict(c); cc['idesc'] = c['idesc'] & ~(3 << 13); p = predict(cc, P_(cc))
        elif kw == 'FTZIN':
            def ftz(Cd, fmt):
                Cd = np.asarray(Cd).copy(); eb, mb = mylaw.FM[fmt][0], mylaw.FM[fmt][1]
                sub = ((Cd >> mb) & ((1 << eb) - 1)) == 0
                return np.where(sub, Cd & (1 << (eb + mb)), Cd)
            p = predict(c, P_(c), A=ftz(c['A'], c['afmt']), B=ftz(c['B'], c['bfmt']))
        else:
            p = predict(c, P_(c, **kw))
        disc = p != law
        r['alts'][an] = dict(hits=int((p == D).sum()), disc=int(disc.sum()), hw_eq_law_on_disc=int((disc & (D == law)).sum()),
                             hw_eq_alt_on_disc=int((disc & (D == p)).sum()))
    return tag, name, r

if __name__ == '__main__':
    jobs = []
    for tag in ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']:
        cs, out, meta = load_tag(tag, check_inputs=False)
        for c in cs:
            st = out[c['name']]
            if st[0] != 'ok' or c.get('int_case') or c['name'].startswith('major'): continue
            jobs.append((tag, c['name'], c, st[1]))
    t = time.time()
    with Pool(4) as pool: res = pool.map(job, jobs, chunksize=1)
    R = {f'{a}:{b}': r for a, b, r in res}
    json.dump(R, open('/tmp/review2_num2/my_alts.json', 'w'), indent=1)
    for k, r in R.items():
        print(k, r['law_hits'], '|', ', '.join(f"{an}:{v['hits']}/d{v['disc']}" for an, v in r['alts'].items()))
    print('time', time.time() - t)
