"""mkres.py: res1.json -> result_p11_collA.json (W3 per-rung sweep + thresholds, gpu total)."""
import json, sys, os
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import kbrun
r = json.load(open('res1.json'))
sweep = {}
for x in r:
    m = x['meta']
    if m['grp'] != 'W3': continue
    t = x['tim'][0][0]
    sweep.setdefault(f"N{m['N']}_q{m['q']}", []).append(dict(dly=m['dly'], gap=(t[1]-t[3]) & 0xffffffff, qissue=(t[3]-t[0]) & 0xffffffff,
        done=(t[2]-t[3]) & 0xffffffff, D1=x['regions']['D1']['tags'], D2=x['regions']['D2']['tags'], cell=x['name']))
thr = {}
for k, L in sweep.items():
    keep = [z['gap'] for z in L if z['D2'] == [[1, 1]]]; drop = [z['gap'] for z in L if z['D2'] == [[1, 3]]]
    thr[k] = dict(last_keep_gap=max(keep) if keep else None, first_drop_gap=min(drop) if drop else None,
                  monotone=(max(keep) < min(drop)) if keep and drop else None, n=len(L), n_keep=len(keep), n_drop=len(drop),
                  n_other=len(L) - len(keep) - len(drop), distinct_gaps=sorted(set(z['gap'] for z in L)),
                  qissue=sorted(set(z['qissue'] for z in L)), n_D1_not_11=sum(z['D1'] != [[1, 1]] for z in L))
# batch 3 fine sweep (artifact tc5x_p11_collA_2, block WF: counted loop + NOP pads)
fine = {}
for x in json.load(open('res3.json')):
    m = x['meta']
    if m['grp'] != 'W3': continue
    t = x['tim'][0][0]
    fine.setdefault(f"N{m['N']}_q{m['q']}", []).append(dict(loop=m['dly'], nopbits=m['f'], gap=(t[1]-t[3]) & 0xffffffff, qissue=(t[3]-t[0]) & 0xffffffff,
        done=(t[2]-t[3]) & 0xffffffff, D1=x['regions']['D1']['tags'], D2=x['regions']['D2']['tags'], cell=x['name']))
fthr = {}
for k, Lf in fine.items():
    keep = [z['gap'] for z in Lf if z['D2'] == [[1, 1]]]; drop = [z['gap'] for z in Lf if z['D2'] == [[1, 3]]]
    fthr[k] = dict(last_keep_gap=max(keep) if keep else None, first_drop_gap=min(drop) if drop else None,
                   monotone=(max(keep) < min(drop)) if keep and drop else None, n=len(Lf), n_keep=len(keep), n_drop=len(drop),
                   n_other=len(Lf) - len(keep) - len(drop), qissue=sorted(set(z['qissue'] for z in Lf)))
res = dict(record='E0590 p11_collA (follow-up of E0589)',
           artifact='tc5x_p11_collA_1 (patch 2, sha ccd6942023999bc1a3a90ec2569eb232f264f31e53d6d7a7b0e60d05c0ddc8c8)',
           gpu='B200', raw='raw/batch1.json', cells='cells1.json', decoded='res1.json',
           encoding='D = (m+1) + 512(n+1) + v*2^18 + (u*w)*2^20; tag [v, u*w]: A slot u (v=1; in-window STS rewrite -> v=2), B slot w',
           W3_window_thresholds=thr, W3_sweep=sweep, WF_fine_thresholds=fthr, WF_fine_sweep=fine,
           artifact2='tc5x_p11_collA_2 (patch 2, sha 844b1fa1af37d21db06a843890a16b4e94a286fe3b75f1f2dd9ac013492333d3)', raw_more=['raw/batch2.json', 'raw/batch3.json'], gpu_spent_s=kbrun.gpu_spent())
json.dump(res, open('result_p11_collA.json', 'w'), indent=1)
print('fine', json.dumps(fthr))
for k, v in thr.items(): print(k, {kk: v[kk] for kk in ('last_keep_gap', 'first_drop_gap', 'monotone', 'n_other', 'qissue', 'n_D1_not_11')}, v['distinct_gaps'][:5])
print('gpu', kbrun.gpu_spent())
