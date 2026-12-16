"""swlib: run gen_mma-style cfg cells on B200 (tc5_mma_all) or B300 (tc5x_b300_2) and keep raw + per-rung data."""
import sys, json, time
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import *
from cfglib import *
from sweep import summarise, show
from kinds import KINDS
from k103 import get_patched_cubin_gt
from collections import OrderedDict

def cubin_for(gpu):
    if gpu == 'B200':
        P = json.load(open('tc5_mma_all.patches.json'))['all']
        return get_patched_cubin_gt('tc5_mma_all', 'mma_h_ss', P['patch_id'], P['sha'], gpu_type='B200')
    P = json.load(open('tc5x_b300_2.patches.json'))['all']
    return get_patched_cubin_gt('tc5x_b300_2', 'mma_h_ss', P['patch_id'], P['sha'], gpu_type='B300')

def mkcell(kind, M, N, ts=False, ws=False, k96=False, fills=None, expect=None, tag='', **kw):
    base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
    form = base + ('ws' if ws else '') + ('_ts' if ts else '_ss')
    ccol = (N * M // 128 - 1) if (ws and M < 128) else N - 1
    idesc = idf(M, N) | ((1 << 31) if k96 else 0)
    if k96 and expect is None: exp = exp * 96 / 64
    if expect is not None: exp = expect
    row = cfg(idesc, expect=exp, expect_int=isint, check_col=ccol, half_lanes=(M == 64 and not ws), **kw)
    meta = dict(kind=kind, M=M, N=N, form=form, k96=k96, idesc='0x%08x' % idesc, expect=exp, tag=tag)
    fl = tuple(fills) if fills else (fill, fill, fsf)
    meta['fills'] = ['0x%08x' % x for x in fl]
    return form, fl, meta, row

def run(cells, gpu, label, risky=(), per_item=12, timeout=20.0, risky_timeout=4.0, cub=None, sha=None, out=None):
    """cells/risky: lists of mkcell tuples. risky ones run one per item with a short timeout."""
    if cub is None: cub, sha = cubin_for(gpu)
    items, metas = [], []
    groups = OrderedDict()
    for form, fills, meta, row in cells: groups.setdefault((form, fills), []).append((meta, row))
    for (form, fills), cl in groups.items():
        for i in range(0, len(cl), per_item):
            grp = cl[i:i + per_item]
            items.append(item(cub, 'mma_' + form, [w for _, r in grp for w in r], len(grp), list(fills), grid=148, timeout=timeout))
            metas.append(grp)
    for form, fills, meta, row in risky:
        items.append(item(cub, 'mma_' + form, row, 1, list(fills), grid=148, timeout=risky_timeout)); metas.append([(meta, row)])
    sys.stderr.write(f'[{label}] items {len(items)} cells {sum(len(m) for m in metas)}\n')
    summ = []
    raws = []
    for b0 in range(0, len(items), 40):
        raw = run_batch(items[b0:b0 + 40], gpu_type=gpu, label=label)
        fn = f'raw_{label}_{b0}.json'
        json.dump(raw, open(fn, 'w')); raws.append(fn)
        if not raw.get('results'):
            sys.stderr.write(f'[{label}] BATCH FAILED: {json.dumps(raw)[:800]}\n')
            for grp in metas[b0:b0 + 40]:
                for meta, _ in grp:
                    o = dict(meta); o['error'] = 'batch failed: ' + json.dumps(raw)[:200]; summ.append(o)
            continue
        for grp, res in zip(metas[b0:b0 + 40], raw.get('results', [])):
            rows = [r for _, r in grp]
            gpuinfo = res.get('gpu') or {}
            if not res.get('ok') or not res.get('outputs'):
                for meta, _ in grp:
                    o = dict(meta); o['error'] = str(res.get('error'))[:300]
                    o['error_envelope'] = json.dumps(res.get('error_envelope'))[:600] if res.get('error_envelope') else None
                    o['gpu'] = gpuinfo.get('device_name'); summ.append(o)
                continue
            D = decode_res(u32s(fetch(res['outputs'][1])), len(rows), 148, rows)
            s = summarise([m for m, _ in grp], rows, D, 148)
            for o in s:
                o['gpu'] = gpuinfo.get('device_name'); o['gpu_uuid'] = gpuinfo.get('uuid')
                o['v0_hex'] = '0x%08x' % D[[m for m, _ in grp].index(o) if False else 0][0]['v0'] if False else None
            # keep per-cell first-CTA value words
            dump = u32s(fetch(res['outputs'][2]))
            for k, o in enumerate(s):
                o['v0_hex'] = '0x%08x' % D[k][0]['v0']; o['v1_hex'] = '0x%08x' % D[k][0]['v1']
                lanes = [(dump[(k * 128 + t) * 2], dump[(k * 128 + t) * 2 + 1]) for t in range(128)]
                o['cta0_distinct_col0'] = sorted({'0x%08x' % a for a, _ in lanes}); o['cta0_distinct_colN'] = sorted({'0x%08x' % b for _, b in lanes})
                o['short_cta0'] = D[k][0]['short']; o['commit_cta0'] = D[k][0]['commit']
            summ += s
    res = dict(summ=summ, sha=sha, gpu=gpu, raw_files=raws, when=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    if out: json.dump(res, open(out, 'w'), indent=1)
    return res

def table(summ):
    for o in summ:
        k = f"{o['form']:7s} {o['kind']:5s} M={o['M']:3d} N={o['N']:3d} k96={int(o.get('k96', False))} {o.get('tag', '')}"
        if 'error' in o: print(k, 'ERROR', o['error'][:200]); continue
        print(f"{k:40s} cy {o['cy']:8.3f} [{o['cy_min']:.3f},{o['cy_max']:.3f}] icpt {o['icpt']:7.1f} res {o['resid']:5.1f} "
              f"single {o['single_done']} (min {o['single_min']}) bad {o['bad']} v0 {o['v0']} exp {o.get('expect')} | {o.get('gpu')}")
