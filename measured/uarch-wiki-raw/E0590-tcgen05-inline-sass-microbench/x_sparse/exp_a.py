# EXP-A: per kind, metadata = one nibble code replicated in every nibble of every column/lane (code * 0x11111111),
# codes 0..15; plus a dense control. M=128, N=K (one-hot B). One cfg per item (invalid codes may trap).
import sys; sys.path.insert(0, '<scratch>/tc5/x_sparse')
from sp_lib import *
kinds = sys.argv[1].split(',') if len(sys.argv) > 1 else list(KIND)
tests = []
for kind in kinds:
    c, img, info = build(kind, sp=0, N=KIND[kind]['K'] // 2)
    tests.append(dict(cfg=c, img=img, form=info['form'], info=info, name=f'{kind} dense control'))
    for code in range(16):
        meta = np.full((128, 128), code * 0x11111111, dtype=np.uint32)
        c, img, info = build(kind, meta_img=meta, meta_rel=256)
        tests.append(dict(cfg=c, img=img, form=info['form'], info=info, name=f'{kind} code {code:x}', code=code))
tag = '_'.join(kinds) if len(kinds) < 8 else 'all'
res = run_tests(tests, 'spA', per_item=1, timeout=4.0, cache=f'{HERE}/expA_{tag}.pkl')
out = []
for t, (st, D, T) in zip(tests, res):
    info = t['info']
    if st != 'ok':
        print(f"{t['name']:28s} {st} {D[:300]}"); out.append(dict(name=t['name'], status=st, err=D)); continue
    dec = decode(info['kind'], D, info)
    # summarise per row: list of selected logical k per j (sorted by j)
    P = KIND[info['kind']]['P']; W = nwin(info['kind'])
    # combine rows with different windows: rows m, m+1, .., m+W-1 share metadata (uniform) -> merge
    comb = {}
    for m in range(W):
        for j, ns in dec[m]['sel'].items(): comb[j] = sorted(ns)
    junk = [d['junk'] for d in dec[:W] if d['junk']]
    # check all rows agree with row-class pattern
    agree = all(dec[m]['sel'] == dec[m % W]['sel'] for m in range(info['M']))
    s = ' '.join(f"{j}:{','.join(map(str, comb[j]))}" for j in sorted(comb))
    print(f"{t['name']:28s} rows_agree={agree} sel(j:k)= {s} junk={junk[:2]}")
    out.append(dict(name=t['name'], status=st, sel={int(j): comb[j] for j in comb}, rows_agree=agree, junk=str(junk[:4]), t=T))
json.dump(out, open(f'{HERE}/expA_{tag}.json', 'w'), indent=1)
