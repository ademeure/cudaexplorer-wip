"""ana_grid.py: law check of res_grid.json against the ana_cg2 laws, comparison with gen/res_cg2.json, gate summary, stamps,
per-cluster spread. Writes ana_grid.json and prints a table."""
import json, statistics, collections
X = '<scratch>/tc5/x_cg2b'
G = '<scratch>/tc5/gen'
R = json.load(open(f'{X}/res_grid.json'))['summ']
old = {(o['kind'], o['M'], o['N'], o['form'].replace('cg2_', '')): o for o in json.load(open(f'{G}/res_cg2.json'))['summ'] if 'cy' in o}

def law(ts, M, N):
    if not ts and M == 256: return max(39, 35 + N / 8, N / 2)
    if not ts and M == 128: return max(17 + N / 8, N / 4)
    if ts and M == 256: return max(12, N / 2)
    return max(13, 10 + N / 8, N / 4)

rows, hits, miss = [], 0, []
gate_bad = []
for o in R:
    if 'error' in o:
        rows.append(dict(kind=o['kind'], M=o['M'], N=o['N'], ts=o['ts'], error=o['error'])); miss.append(('ERR', o['kind'], o['M'], o['N'], o['ts'])); continue
    form = o['form'].replace('cg2b_', '')
    L = law(o['ts'], o['M'], o['N'])
    ok = abs(o['cy'] - L) < 0.01
    hits += ok
    if not ok: miss.append((o['kind'], o['M'], o['N'], 'TS' if o['ts'] else 'SS', round(o['cy'], 3), L))
    g = [o['bad_val_r0'], o['bad_val_r1'], o['bad_sent_r0'], o['bad_sent_r1']]
    if any(g) or not o['nmma_ok'] or not o['tag_ok']: gate_bad.append((o['kind'], o['M'], o['N'], o['ts'], g, o['nmma_ok'], o['tag_ok']))
    ol = old.get((o['kind'], o['M'], o['N'], form))
    sl = [c['slope'] for c in o['per_cluster']]
    slow = sorted(set(c['k'] for c in o['per_cluster'] if c['slope'] > min(sl) + 0.5))
    ic = [c['icpt'] for c in o['per_cluster']]
    hi_ic = sorted(set(c['k'] for c in o['per_cluster'] if c['icpt'] > min(ic) + 0.5))
    st = o.get('stamp_iv_med', [])
    rows.append(dict(kind=o['kind'], M=o['M'], N=o['N'], ts=o['ts'], cy=o['cy'], cy_min=o['cy_min'], cy_max=o['cy_max'], issue_cy=o['issue_cy'],
                     cy_r1=o['cy_r1'], r1_minus_r0=o['r1_minus_r0'], icpt=o['icpt'], law=L, law_hit=ok, old_cy=ol and ol['cy'],
                     d_old=ol and round(o['cy'] - ol['cy'], 4), ladder=o['ladder_mma'], rung_done=o['rung_done_med'], rung_issue=o['rung_issue_med'],
                     rung_done_r1=o['rung_done_r1_med'], single_done_r0=o['short_done_med'][0], single_done_r1=o['short_done_r1_med'][0],
                     commit_arr_r0=o['short_commit_arr0_med'][0], commit_arr_r1=o['short_commit_arr1_med'][0], clear_done=o['clear_done_med'],
                     gate=g, nmma=o['nmma_host'], stamps_steady=sorted(collections.Counter(st[2:]).items()), stamps_first=st[:3],
                     slow_slope_clusters=slow, high_icpt_clusters=hi_ic,
                     smid_pairs_slow=[(c['smid0'], c['smid1']) for c in o['per_cluster'] if c['k'] in slow]))
out = dict(n=len(R), law_hits=hits, misses=miss, gate_failures=gate_bad, rows=rows)
json.dump(out, open(f'{X}/ana_grid.json', 'w'), indent=1)
print('cells', len(R), 'law hits', hits, 'misses', len(miss))
for m in miss: print('  MISS', m)
print('gate failures', gate_bad)
for r in rows:
    if 'error' in r: print(r); continue
    print(f"{'TS' if r['ts'] else 'SS'} {r['kind']:5s} M{r['M']:3d} N{r['N']:3d} cy {r['cy']:7.3f} [{r['cy_min']:.3f},{r['cy_max']:.3f}] law {r['law']:6.2f} {'ok ' if r['law_hit'] else 'MISS'} old {r['old_cy']} "
          f"r1 {r['cy_r1']:.3f} r1-r0 {r['r1_minus_r0']:+.1f} 1x {r['single_done_r0']:.0f}/{r['single_done_r1']:.0f} c->a {r['commit_arr_r0']:.0f}/{r['commit_arr_r1']:.0f} "
          f"st {r['stamps_steady']} slow {r['slow_slope_clusters']} hiic {len(r['high_icpt_clusters'])}")
