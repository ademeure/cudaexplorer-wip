# p10_an: score every cell of p10_batch1 (D dumps in p10_batch1_res.pkl; raw in raw/p10_batch1.json) -> p10_result.json
import sys, os, json, pickle, re
HERE_P = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_P)
from p10_cells import *
from p10_run import m1fp4_preds
from dlib import dec_digit, combine_digits

R = pickle.load(open(f'{HERE_P}/p10_batch1_res.pkl', 'rb'))
meta, outs = R['meta'], R['outs']
byname = {c['name']: c for c in CELLS}
D_of = {}; ST = {}
for m, (st, D, T) in zip(meta, outs):
    for j, nm in enumerate(m['cells']):
        ST[nm] = (st, m['item']) if st == 'ok' else (st + ': ' + str(D), m['item'])
        if st == 'ok': D_of[nm] = D[j]

def errcode(s):
    mm = re.search(r'\b(7\d\d)\b', s)
    return mm.group(1) if mm else s[:200]

def written(D):
    w = D != SENT
    cols = np.where(w.any(axis=0))[0]; lanes = np.where(w.any(axis=1))[0]
    return dict(n_written=int(w.sum()), cols=[int(cols.min()), int(cols.max())] if len(cols) else None,
                lanes=[int(lanes.min()), int(lanes.max()), int(len(lanes))] if len(lanes) else None)

rows = []
for c in CELLS:
    nm = c['name']; st, item = ST[nm]; e = c['extra']
    r = dict(name=nm, item=item, status='ok' if st == 'ok' else 'ERR', ana=c['ana'], cfg=[hex(x) for x in c['cfg']])
    if st != 'ok':
        r['error'] = st; r['code'] = errcode(st); rows.append(r); continue
    D = D_of[nm]; r['written'] = written(D)
    a = c['ana']
    if a == 'trap_only':
        pass
    elif a == 'dcol_mask':
        model = kmaj(0, 128, 16, 2, 128, 256)
        lo = e['low']; obs = dec16(D[:, lo:lo + 16])
        r['masked_law_match'] = int((obs == model).sum()); r['n'] = int(obs.size)
        outside = np.ones(256, bool); outside[lo:lo + e['N']] = False
        r['outside_all_sentinel'] = bool((D[:, outside] == SENT).all())
    elif a == 'f16tag':
        dc = e['dc']; model = kmaj(0, 128, 16, 2, 128, 256)
        obs = dec16f(D[:, dc:dc + 16]); r['law_match'] = int((obs == model).sum()); r['n'] = int(obs.size)
        r['cols_below_sentinel'] = bool((D[:, :dc] == SENT).all()) if dc else None
        r['high_half_zero'] = bool(((D[:, dc:dc + 32] >> 16) == 0).all())
        r['rival_col0_match'] = int((dec16f(D[:, 0:16]) == model).sum()) if dc else None
    elif a == 'shift_eq':
        dc, N = e['dc'], e['N']
        if dc == 0:
            Dref = D
            r['negctl_shift2_equal'] = int((Dref[:, 2:N] == Dref[:, 0:N - 2]).sum()); r['negctl_n'] = int(Dref[:, 2:N].size)
            r['n_nonsent'] = int((Dref[:, :N] != SENT).sum()); r['n_nan'] = int(np.isnan(Dref[:, :N].view(np.float32)).sum())
        else:
            ref = e['ref']
            if ref in D_of:
                Dref = D_of[ref]
                r['law_match'] = int((D[:, dc:dc + N] == Dref[:, :N]).sum()); r['n'] = int(Dref[:, :N].size)
                r['rival_unshifted_match'] = int((D[:, :N] == Dref[:, :N]).sum())
                r['cols_below_sentinel'] = bool((D[:, :dc] == SENT).all())
                r['cols_after_sentinel'] = bool((D[:, dc + N:] == SENT).all())
            else:
                r['law_match'] = None; r['note'] = 'reference cell lost'
    elif a in ('eq', 'eq_test'):
        r['n_nonsent'] = int((D[:, :64] != SENT).sum()); r['n_nan'] = int(np.isnan(D[:, :64].view(np.float32)).sum())
        if a == 'eq_test':
            N = 64 if c['form'] == 'hws_ss' else 32
            L = e['law']
            if L in D_of:
                r['law_ref'] = L; r['law_match'] = int((D[:, :N] == D_of[L][:, :N]).sum()); r['n'] = int(D[:, :N].size)
            r['rivals'] = {}
            for rv in e['rivals']:
                if rv in D_of:
                    r['rivals'][rv] = int((D[:, :N] == D_of[rv][:, :N]).sum())
                    if L in D_of: r.setdefault('law_vs_rival_refs_equal', {})[rv] = int((D_of[L][:, :N] == D_of[rv][:, :N]).sum())
    elif a == 'tstag':
        if e['digit'] == e['ndig'] - 1:
            base = e['base']; kind = e['kind']; M = e['M']
            lanes = np.array([lane_of_row(M, m) for m in range(M)])
            alane = (e['a_rel'] >> 16) & 0xffff
            if kind == 'tf32':
                K = 8; v = dec32(D[lanes][:, :K]); idx = np.where(v >= 0, v // 4, -1)
                ol, oc, ob = idx // 64, idx % 64, np.zeros_like(idx)
                wantc = np.arange(K)[None, :]; wantb = 0
            else:
                K = 32
                nm0 = base + ' [digit 0]'; nm1 = base + ' [digit 1]'
                if nm0 not in D_of or nm1 not in D_of:
                    r['note'] = 'digit cell lost'; rows.append(r); continue
                t = combine_digits(e['dec'], dec_digit(e['dec'], D_of[nm0][lanes][:, :K]), dec_digit(e['dec'], D_of[nm1][lanes][:, :K]))
                ol, oc, ob = t // 256, (t // 4) % 64, t % 4
                wantc = (np.arange(K) // 4)[None, :]; wantb = (np.arange(K) % 4)[None, :]
            colok = (oc == wantc + ((e['a_rel'] & 0xffff) - 256)) & (ob == wantb)
            law = (ol == lanes[:, None]) & colok
            riv = (ol == ((lanes + alane) % 128)[:, None]) & colok
            r.update(base=base, n=int(law.size), law_ignored_match=int(law.sum()), rival_honoured_match=int(riv.sum()),
                     lanes_seen=sorted(set(int(x) for x in np.unique(ol - lanes[:, None]) if True))[:8])
        else:
            r['note'] = 'digit 0 of a 2-digit tag pair (scored on digit 1 row)'
    elif a == 'tstag1':
        kind = e['kind']; K = 32; lanes = np.arange(128); ac = (e['a_rel'] & 0xffff) - 256
        d0 = dec_digit(e['dec'], D[lanes][:, :K])
        if kind == 'u8':     # digit0 = (col*4+byte) & 0xff (lane cancels: lane*256)
            want = (ac * 4 + np.arange(K))[None, :] & 0xff
            r['law_exact_offset'] = int((d0 == want).sum())
            r['rival_round4'] = int((d0 == ((((ac // 4) * 4) * 4 + np.arange(K)) & 0xff)[None, :]).sum())
        else:
            t = (lanes[:, None] * 256 + ac * 4 + np.arange(K)[None, :]); want = t % 251
            r['law_exact_offset'] = int((d0 == want).sum())
            tr = (lanes[:, None] * 256 + ((ac // 4) * 4) * 4 + np.arange(K)[None, :]) % 251
            r['rival_round4'] = int((d0 == tr).sum())
        r['n'] = int(d0.size)
    elif a == 'fp6ts':
        M = e['M']; lanes = np.array([lane_of_row(M, m) for m in range(M)]); K = 32
        got = D[lanes][:, :K].view(np.float32).astype(np.float64)
        H = {'byte_low6': np.arange(K) * 8, 'packed6': np.arange(K) * 6, 'chunk16': (np.arange(K) // 16) * 128 + (np.arange(K) % 16) * 6}
        res = {}
        for hn, bp in H.items():
            pred = np.array([fp_val(bits_at(RT[l], bp, 6), 'e3m2') for l in lanes]); res[hn] = int((pred == got).sum())
        r.update(n=int(got.size), hyps=res, law_match=res['byte_low6'])
        r['other_lanes_sentinel'] = bool((D[np.array([l for l in range(128) if l not in set(lanes.tolist())])][:, :K] == SENT).all())
    elif a == 'tagcell':
        cell = e['cell']; sc, obs = score(cell, D)
        r.update(n=sc['n'], law_match=sc['match'], rivals=sc['rivals'], consistent=sc['consistent'], nontag=sc['nontag'], first_bad=sc['first_bad'],
                 nondisc_rivals=[k for k, vv in cell.rivals.items() if (np.asarray(vv) == np.asarray(cell.model)).all()])
    elif a == 'm1fp4':
        P, RV = m1fp4_preds(); got = D[:, :32].view(np.float32).astype(np.float64)
        r.update(n=int(P.size), law_match=int((P == got).sum()), rivals={k: int((v == got).sum()) for k, v in RV.items()})
    rows.append(r)

json.dump(rows, open(f'{HERE_P}/p10_result.json', 'w'), indent=1, default=int)
for r in rows:
    if r['status'] != 'ok':
        print(f"{r['name']:56s} ERR code={r['code']}"); continue
    keys = [k for k in ('law_match', 'masked_law_match', 'law_ignored_match', 'law_exact_offset', 'n', 'rivals', 'rival_honoured_match',
                        'rival_round4', 'rival_unshifted_match', 'negctl_shift2_equal', 'negctl_n', 'hyps', 'outside_all_sentinel',
                        'cols_below_sentinel', 'high_half_zero', 'other_lanes_sentinel', 'nondisc_rivals', 'rival_col0_match', 'law_vs_rival_refs_equal', 'n_nan', 'lanes_seen', 'note') if k in r]
    print(f"{r['name']:56s} ok written={r['written']} " + ' '.join(f'{k}={r[k]}' for k in keys))
