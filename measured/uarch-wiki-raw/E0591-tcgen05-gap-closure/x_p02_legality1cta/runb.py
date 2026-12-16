"""runb.py <plan module> <tag>: submit the plan's items as ONE batch (cwd = package dir for the GPU ledger), inline every volume
output INCLUDING salvage snapshots (parallel, before the 300-s expiry), save raw_<tag>.json, then decode -> res_<tag>.json."""
import sys, json, os, time, base64, zlib, importlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbrun
from p02lib import *

def _vol_entries(x, acc):
    if isinstance(x, dict):
        if x.get('encoding') == 'volume' and x.get('file'): acc.append(x)
        for v in x.values(): _vol_entries(v, acc)
    elif isinstance(x, list):
        for v in x: _vol_entries(v, acc)
    return acc

def inline_all(res):
    ents = _vol_entries(res.get('results', []), [])
    def one(e):
        try:
            b = kbrun.fetch(e)
            e['data'] = base64.b64encode(zlib.compress(b, 6)).decode(); e['encoding'] = 'zlib+b64'; e['inlined_from'] = e.pop('file')
        except Exception as ex:
            e['inline_error'] = str(ex)[:200]
    t0 = time.time()
    with ThreadPoolExecutor(12) as ex: list(ex.map(one, ents))
    sys.stderr.write(f'inlined {len(ents)} volume entries in {time.time() - t0:.0f}s\n')
kbrun.inline_volume_outputs = inline_all

def _run_batch_once_safe(items, gpu_type='B200', poll=True, label=''):
    """kbrun._run_batch_once, but abort when batch_status says the submission is unknown (KernelBox restart lost it at
    23:40:06Z on 2026-10-12: the stock loop then spins forever) or after 20 min."""
    sub = kbrun.call('kbox', 'submit_cubin_batch', {'items': items, 'gpu_type': gpu_type, 'compact': True})
    if not sub.get('submission_id'):
        return sub
    sid = sub['submission_id']; t0 = time.time(); nnone = 0
    sys.stderr.write(f'[{label}] submitted {sid}\n')
    while True:
        st = kbrun.call('kbox', 'batch_status', {'submission_id': sid, 'wait_s': 30, 'until': 'end'})
        s = st.get('status')
        if s in ('finished', 'failed', 'timed_out', 'cancelled'):
            break
        txt = json.dumps(st)[:600]
        if s is None:
            nnone += 1
            if 'Unknown or inaccessible' in txt or nnone > 40:
                sys.stderr.write(f'[{label}] {sid} LOST: {txt}\n')
                return {'lost_submission': sid, 'status_reply': st}
        if time.time() - t0 > 1200:
            return {'lost_submission': sid, 'status_reply': st, 'why': 'poll > 1200 s'}
        sys.stderr.write(f'[{label}] {sid} {s} {time.time() - t0:.0f}s\n')
    res = kbrun.call('kbox', 'batch_result', {'submission_id': sid, 'compact': False})
    res['_submission_id'] = sid
    inline_all(res)
    return res
kbrun._run_batch_once = _run_batch_once_safe

def entry_bytes(e):
    raw = base64.b64decode(e['data'])
    return zlib.decompress(raw) if e.get('encoding', '').startswith('zlib') else raw

def item_words(r, idx):
    """(status, words) of output idx: normal outputs, else the after_error / after_kill salvage snapshot."""
    if r.get('ok') and r.get('outputs'):
        return 'ok', u32s(entry_bytes(r['outputs'][idx]))
    sv = r.get('salvage') or (r.get('error_envelope') or {}).get('salvage')
    if sv and sv.get('snapshots'):
        snap = sv['snapshots'][-1]
        for o in snap['outputs']:
            if o.get('index') == idx and 'data' in o:
                return 'salvage:' + str(snap.get('phase')), u32s(entry_bytes(o))
    return 'none', []

def u32s(b): return list(struct.unpack('<%dI' % (len(b) // 4), b))

def decode(plan, raw):
    out = []
    results = raw.get('results') or []
    for p in plan['items']:
        ii = p['item']
        r = results[ii] if ii < len(results) else {}
        err = None if r.get('ok') else str(r.get('error'))[:300]
        st, words = item_words(r, 1)
        ncell = len(p['cells'])
        first_dead = None
        for ci, (m, row) in enumerate(zip(p['cells'], p['rows'])):
            o = dict(m); o['item_status'] = st; o['item_error'] = err
            o['gpu_uuid'] = (r.get('gpu') or {}).get('uuid')
            if words:
                o.update(decode_cell(words, ci, ncell, row, layout=p['layout']))
            else:
                o['n_complete'] = None
            if o.get('n_complete'):
                o['outcome'] = 'ran'
            elif o.get('n_complete') == 0 and first_dead is None and err:
                first_dead = ci
                o['outcome'] = 'TRAP' if '715' in err or 'ILLEGAL_INSTRUCTION' in err else ('HANG' if 'timeout' in err.lower() or 'watchdog' in err.lower() else 'FAIL')
                o['outcome_code'] = err
            elif o.get('n_complete') == 0 and not err:
                o['outcome'] = 'NO_DATA_OK_ITEM'
            else:
                o['outcome'] = 'NOT_RUN'     # after the trapping cell, or item lost
            out.append(o)
    return out

if __name__ == '__main__':
    mod, tag = sys.argv[1], sys.argv[2]
    P = importlib.import_module(mod)
    plan = json.load(open(f'{P.PLAN_JSON}'))
    if len(sys.argv) > 3 and sys.argv[3] == 'redecode':
        raw = json.load(open(f'raw_{tag}.json')); cub = json.load(open('cub_mma_all_p3.json')); import kbrun as K
        res = decode(plan, raw)
        json.dump(dict(summ=res, cubin_sha=cub['sha'], patch=cub['patch'], plan=P.PLAN_JSON, raw=f'raw_{tag}.json', modal_wait_s=raw.get('modal_wait_s'),
                       gpu_spent_pkg=K.gpu_spent(), decoder='step-local (fixed)'), open(f'res_{tag}.json', 'w'), indent=1)
        from collections import Counter; print('outcomes', Counter(o['outcome'] for o in res)); sys.exit(0)
    cub = json.load(open('cub_mma_all_p3.json'))
    items = P.make_items(plan, cub['cubin_b64'])
    print('items', len(items), 'payload MB %.1f' % (len(json.dumps(items)) / 1e6), file=sys.stderr)
    t0 = time.time()
    raw = kbrun.run_batch(items, label=tag, expect_traps=getattr(P, 'EXPECT_TRAPS', None))
    json.dump(raw, open(f'raw_{tag}.json', 'w'))
    print('batch done in %.0f s; modal_wait_s %s; results %s' % (time.time() - t0, raw.get('modal_wait_s'), len(raw.get('results') or [])), file=sys.stderr)
    if 'results' not in raw:
        print('BATCH FAILED', json.dumps(raw)[:1500]); sys.exit(1)
    res = decode(plan, raw)
    json.dump(dict(summ=res, cubin_sha=cub['sha'], patch=cub['patch'], plan=P.PLAN_JSON, raw=f'raw_{tag}.json',
                   modal_wait_s=raw.get('modal_wait_s'), gpu_spent_pkg=kbrun.gpu_spent()), open(f'res_{tag}.json', 'w'), indent=1)
    from collections import Counter
    print('outcomes', Counter(o['outcome'] for o in res))
    print('package GPU spent', kbrun.gpu_spent())
