"""myrun: kbrun.run_batch with the same budget checks and ledger logging, but a poll loop that exits when the KernelBox server
forgets the submission (server restart: 'Unknown or inaccessible submission_id'), resubmitting up to `resubmits` times.
Every submission id and status line goes to subs.log."""
import sys, json, time, os
sys.path.insert(0, '<scratch>/mcp')
import kbrun
from kbrun import call, inline_volume_outputs, gpu_spent, _budget, _scope, _log, GLOBAL_BUDGET_FILE, GLOBAL_LEDGER

def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    sys.stderr.write(line + '\n'); sys.stderr.flush()
    with open('subs.log', 'a') as f: f.write(line + '\n')

def once(items, gpu_type, label):
    sub = call('kbox', 'submit_cubin_batch', {'items': items, 'gpu_type': gpu_type, 'compact': True})
    if not sub.get('submission_id'):
        log(f'[{label}] submit refused: {json.dumps(sub)[:400]}'); return sub
    sid = sub['submission_id']; log(f'[{label}] submitted {sid}')
    t0 = time.time()
    while True:
        st = call('kbox', 'batch_status', {'submission_id': sid, 'wait_s': 30, 'until': 'end'})
        s = st.get('status')
        txt = json.dumps(st)[:300]
        if s in ('finished', 'failed', 'timed_out', 'cancelled'): break
        if 'Unknown or inaccessible' in txt or (s is None and ('error' in st or 'raw' in st)):
            log(f'[{label}] {sid} LOST after {time.time() - t0:.0f}s: {txt}'); return {'lost': True, 'submission_id': sid, 'status': st}
        log(f'[{label}] {sid} {s} {time.time() - t0:.0f}s')
    res = call('kbox', 'batch_result', {'submission_id': sid, 'compact': False})
    res['_submission_id'] = sid
    inline_volume_outputs(res)
    log(f'[{label}] {sid} {s} modal_wait_s={res.get("modal_wait_s")} results={len(res.get("results") or [])}')
    return res

def run(items, gpu_type='B200', label='', resubmits=2, tries=40):
    if _scope() is None: raise RuntimeError('no gpu_budget_s in cwd or any parent')
    spent, budget = gpu_spent(), _budget()
    if spent > budget: raise RuntimeError(f'GPU budget exhausted: {spent:.0f} of {budget:.0f}')
    if os.path.exists(GLOBAL_BUDGET_FILE):
        g, gb = gpu_spent(GLOBAL_LEDGER), float(open(GLOBAL_BUDGET_FILE).read().strip())
        if g > gb: raise RuntimeError(f'SESSION GPU budget exhausted: {g:.0f} of {gb:.0f}')
    lost = 0
    for t in range(tries):
        r = once(items, gpu_type, label)
        if r.get('modal_wait_s'): _log(r, items, gpu_type, label)
        if r.get('lost'):
            lost += 1
            if lost > resubmits: return r
            time.sleep(10); continue
        txt = json.dumps(r)[:4000] if not r.get('results') else ''
        if 'cap exceeded' in txt or 'parallel-operation limit' in txt or 'queue' in txt.lower() and 'full' in txt.lower():
            log(f'[{label}] cap busy, retry {t + 1} in 30s: {txt[:200]}'); time.sleep(30); continue
        if txt and t < 6 and any(k in txt for k in ('retry the run', 'not visible here', 'ConnectionReset', 'RemoteDisconnected',
                                                     'ws_closed', 'timed out', 'Bad Gateway', '502', '503')):
            log(f'[{label}] transient failure, retry {t + 1} in 20s: {txt[:200]}'); time.sleep(20); continue
        log(f'[{label}] GPU {r.get("modal_wait_s")} s this batch ({len(items)} items); package total {gpu_spent():.1f} of {budget:.0f}')
        return r
    return r
