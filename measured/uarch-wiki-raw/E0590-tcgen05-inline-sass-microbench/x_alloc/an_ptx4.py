"""an_ptx4.py: decode res_ptx4.json -> an_ptx4.json + printed summary."""
import json, statistics as st
from collections import Counter, defaultdict
R = json.load(open('res_ptx4.json'))
out = {}
def q(v): 
    v = sorted(v); n = len(v)
    return dict(n=n, min=v[0], p50=v[n // 2], max=v[-1]) if n else None
for c in R['cells']:
    tag = c['tag']; o = dict(status=c['status'], prm=c['prm'], grid=c['grid'], smem=c['smem'])
    W = c.get('words') or (c['salvage'][-1]['words'] if c.get('salvage') else None)
    if W is None: out[tag] = o; continue
    if c['func'] == 'p_two':
        recs = [W[16 * i:16 * i + 16] for i in range(c['grid'])]
        done = [r for r in recs if r[15] == 0x600d]
        o['done'] = len(done)
        persm = defaultdict(list)
        for r in recs: persm[r[0]].append(r)
        o['ctas_per_sm'] = dict(Counter(len(v) for v in persm.values()))
        waits, wake, first, addrs = [], [], [], Counter()
        for sm, rs in persm.items():
            rs = sorted(rs, key=lambda r: (r[3] - r[2]) & 0xffffffff)
            for k, r in enumerate(rs):
                w = (r[3] - r[2]) & 0xffffffff
                (first if k == 0 else waits).append(w)
                addrs[hex(r[6])] += 1
                if k > 0:
                    # wake latency: this CTA's alloc return minus the earliest dealloc end of a CTA on the same SM that ended before it
                    prev = [p for p in rs[:k] if ((r[3] - p[5]) & 0xffffffff) < 0x80000000]
                    if prev: wake.append(min((r[3] - p[5]) & 0xffffffff for p in prev))
        o['alloc_cy_first_per_sm'] = q(first); o['alloc_cy_others'] = q(waits); o['wake_after_dealloc_cy'] = q(wake)
        o['tmem_addr_hist'] = dict(addrs)
        o['dealloc_cy'] = q([(r[5] - r[4]) & 0xffffffff for r in done])
        o['hold_cy'] = q([(r[4] - r[3]) & 0xffffffff for r in done])
    elif c['func'] == 'p_second':
        recs = [W[16 * i:16 * i + 16] for i in range(c['grid'])]
        o['first_done'] = sum(r[3] == 1 for r in recs); o['second_done'] = sum(r[6] == 2 for r in recs)
        o['finished'] = sum(r[15] == 0x600d for r in recs)
        o['alloc1_cy'] = q([r[1] for r in recs if r[3] == 1]); o['addr1'] = dict(Counter(hex(r[2]) for r in recs if r[3] == 1))
        o['alloc2_cy'] = q([r[4] for r in recs if r[6] == 2]); o['addr2'] = dict(Counter(hex(r[5]) for r in recs if r[6] == 2))
        o['smids_distinct'] = len(set(r[0] for r in recs if r[3] == 1))
        if c.get('salvage'): o['salvage_phases'] = [(s['phase'], s['t_s']) for s in c['salvage']]
        o['error'] = c.get('error', '')[:200]
    elif c['func'] == 'p_cost':
        recs = [W[64 * i:64 * i + 64] for i in range(c['grid'])]
        names = ['alloc', 'relinquish', 'fence_before', 'fence_after', 'empty_asm', 'dealloc', 'clk_clk', 'wait_ld_alone']
        per = {}
        for j, nm in enumerate(names):
            per[nm] = {f'rep{r}': q([x[8 * r + j] for x in recs]) for r in range(6)}
        o['per_rep'] = per; o['addr'] = dict(Counter(hex(x[56]) for x in recs)); o['smids'] = len(set(x[63] for x in recs))
    out[tag] = o
json.dump(out, open('an_ptx4.json', 'w'), indent=1)
for k, v in out.items():
    print('==', k, json.dumps({a: b for a, b in v.items() if a != 'per_rep'}))
    if 'per_rep' in v:
        for nm, reps in v['per_rep'].items():
            print('   %-14s' % nm, ' '.join('%s:%s/%s/%s' % (r, d['min'], d['p50'], d['max']) for r, d in reps.items()))
