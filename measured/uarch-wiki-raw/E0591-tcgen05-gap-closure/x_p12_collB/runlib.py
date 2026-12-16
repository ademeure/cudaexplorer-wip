"""runlib.py: copied from x_p02_legality1cta/runb.py (no p02 code): inline every volume output INCLUDING salvage snapshots before
the 300-s expiry, and a batch poll that aborts on a lost submission. Importing it patches kbrun."""
import sys, json, os, time, base64, zlib
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '<scratch>/mcp')
import kbrun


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

