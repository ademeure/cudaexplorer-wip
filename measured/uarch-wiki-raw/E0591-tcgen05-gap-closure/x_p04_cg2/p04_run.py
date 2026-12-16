"""p04_run.py <A|B|check> : build the items of batch A or B (p04_cells.PLAN), validate on CPU, submit ONE batch (split only if > 34 MB),
save every raw return to raw/<batch>_<k>.json (volume outputs inlined by kbrun), then decode into res_<batch>.json.
'check' validates both batches and writes predictions.json without submitting.
Run with cwd = the package dir so gpu_ledger.jsonl is this package's."""
import sys, json, os, time
D = '<scratch>/tc5/x_p04_cg2'
sys.path.insert(0, D)
import cg2blib as L
from p04_cells import PLAN
from sweep import summarise as summ1
from cfglib import decode_res
from kbrun import item, run_batch, fetch, u32s, gpu_spent

CUB = {k: open(f'{D}/cub/{k}.b64').read() for k in ('tc5x_cg2b_1', 'tc5x_cg2b_4', 'tc5_mma_all', 'tc5x_cg2b_1_skip1')}
CUB['skip1'] = CUB.pop('tc5x_cg2b_1_skip1')
NCL = L.NCL

def m_n_of(idw): return ((idw >> 24) & 0x1f) << 4, ((idw >> 17) & 0x3f) << 3

def predict(e, meta, row):
    """CPU validation + predicted gate for one cell."""
    p = {}
    if e['cg'] == 2:
        assert len(row) == 32, len(row)
        M, N = m_n_of(row[0])
        if not meta['tag'].startswith('ctl_dev_footprint'): assert (M, N) == (meta['M'], meta['N']), (M, N, meta)
        assert bool(row[0] & 4) == bool(meta['sparse']) and (row[11] == 256) == bool(meta['sparse'])
        W = row[16]; assert W == meta['W'] and W <= 256
        n0, n1 = L.host_nmma(meta)
        p['nmma_host'] = n0
        live_lanes = 64 if meta['half'] else 128
        cells = NCL * live_lanes * W
        p['bad_val'] = 0; p['bad_sent'] = 0
        if meta['tag'] == 'ctl_expect': p['bad_val'] = cells
        if meta['tag'].startswith('ctl_dev_footprint'): p['bad_sent'] = NCL * 128 * 16
        if meta['tag'] in ('skip1_M256', 'skip1_M128'): p['bad_val'] = cells
        if meta['half']: p['note'] = 'half lanes: lanes%32>=16 of cols<W must keep the sentinel'
        p['W'] = W; p['live_cells_per_rank'] = cells
        if meta['tag'] in ('skip1_M256', 'skip1_M128'):
            p['v_lane0_col0'] = (n0 - 1) * meta['exp']
        else:
            p['v_lane0_col0'] = n0 * meta['exp'] if meta['tag'] != 'ctl_expect' else n0 * 16.0
    else:
        assert len(row) == 16
        M, N = m_n_of(row[0]); assert (M, N) == (meta['M'], meta['N'])
        assert bool(row[0] & 4) == bool(meta.get('sparse'))
        p['bad'] = 0
    return p

def build(batch):
    items, metas = [], []
    for e in PLAN[batch]:
        rows = [c[3] for c in e['cells']]; ms = [c[2] for c in e['cells']]
        fills = list(e['cells'][0][1]); n = len(rows)
        to = 5.0 if e['iso'] else 20.0
        if e['cg'] == 2:
            it = item(CUB[e['cub']], e['func'], [w for r in rows for w in r], n, fills, grid=148, timeout=to,
                      res_words=256 * n * NCL, dump_words=128 * n * NCL)
        else:
            it = item(CUB[e['cub']], e['func'], [w for r in rows for w in r], n, fills, grid=148, timeout=to)
        for m, r in zip(ms, rows): m['pred'] = predict(e, m, r)
        items.append(it); metas.append(dict(e=e, grp=list(zip(ms, rows))))
    return items, metas

def collect(batch, metas, results, fn):
    out = []
    for M, r in zip(metas, results):
        e = M['e']; grp = M['grp']
        base = dict(grp_name=e['grp'], cub=e['cub'], func=e['func'], iso=e['iso'], raw=os.path.basename(fn))
        if not r.get('ok') or not r.get('outputs'):
            for meta, _ in grp:
                o = dict(meta); o.update(base); o['error'] = str(r.get('error'))[:300]; o['error_type'] = r.get('error_type'); out.append(o)
            continue
        gpu = r.get('gpu') or {}
        if e['cg'] == 2:
            for o in L.collect([(grp, r, fn)]):
                o.update(base); o['gpu_uuid'] = gpu.get('uuid'); out.append(o)
        else:
            rows = [x for _, x in grp]
            Dd = decode_res(u32s(fetch(r['outputs'][1])), len(rows), 148, rows)
            ss = summ1([m for m, _ in grp], rows, Dd, 148)
            for c, o in enumerate(ss):
                per = []
                for b in range(148):
                    p = Dd[c][b]
                    xs = [pt[0] for pt in p['points']]
                    import statistics
                    done = [statistics.median([q[1] for q in pt[1]]) for pt in p['points']]
                    s, a, res = L.lsq(xs, done)
                    per.append(dict(cta=b, smid=p['smid'], slope=round(s, 4), icpt=round(a, 2), done=done, bad=p['bad']))
                o['per_cta'] = per; o.update(base); o['gpu_uuid'] = gpu.get('uuid'); o['gpu'] = gpu.get('device_name')
                out.append(o)
    return out

if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'check':
        allp = {}
        for b in ('A', 'B'):
            items, metas = build(b)
            sz = [len(json.dumps(it)) for it in items]
            print(b, 'items', len(items), 'MB', round(sum(sz) / 1e6, 2), 'max item MB', round(max(sz) / 1e6, 2))
            allp[b] = [dict(grp=M['e']['grp'], func=M['e']['func'], cub=M['e']['cub'], iso=M['e']['iso'],
                            cells=[{k: v for k, v in m.items()} for m, _ in M['grp']]) for M in metas]
        json.dump(allp, open(f'{D}/predictions.json', 'w'), indent=1)
        sys.exit(0)
    assert os.getcwd() == D, 'run with cwd = package dir'
    items, metas = build(which)
    sz = sum(len(json.dumps(it)) for it in items)
    chunks = [(0, len(items))] if sz < 34e6 else [(0, len(items) // 2), (len(items) // 2, len(items))]
    allres = []
    for k, (a, b) in enumerate(chunks):
        t0 = time.time()
        raw = run_batch(items[a:b], label=f'p04_{which}_{k}')
        fn = f'{D}/raw/{which}_{k}.json'
        json.dump(raw, open(fn, 'w'))
        res = raw.get('results')
        if not res:
            sys.stderr.write(f'[{which}] chunk {k} returned no results: {json.dumps(raw)[:400]}\n')
            res = [{'ok': False, 'error': 'NO_RESULTS ' + json.dumps(raw)[:200]}] * (b - a)
        allres += collect(which, metas[a:b], res, fn)
        sys.stderr.write(f'[{which}] chunk {k}: {len(res)} results in {time.time() - t0:.0f}s; spent {gpu_spent():.1f}\n')
    json.dump(dict(batch=which, summ=allres, gpu_spent_after=gpu_spent()), open(f'{D}/res_{which}.json', 'w'), indent=1)
    for o in allres:
        print(L.line(o) if o.get('cg') != 1 and 'form' in o and str(o.get('form', '')).startswith('cg2b') else
              (f"cg1 {o.get('form')} {o['kind']} M{o['M']} N{o['N']} sp{int(bool(o.get('sparse')))} {o.get('tag')} " +
               (('ERROR ' + o['error'][:100]) if 'error' in o else f"cy {o['cy']:.3f} [{o['cy_min']:.3f},{o['cy_max']:.3f}] bad {o['bad']}")))
