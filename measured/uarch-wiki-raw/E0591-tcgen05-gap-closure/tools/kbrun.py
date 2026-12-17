"""kbrun: build KernelBox run_cubin items for the tc5 harnesses and submit them as one batch."""
import json, base64, zlib, struct, subprocess, sys, os, time
HERE = os.path.dirname(os.path.abspath(__file__))

def _call_once(srv, tool, args, timeout=1200):
    import tempfile
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, dir=HERE + '/tmp') as f:
        json.dump(args, f); fn = f.name
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, 'mcpc.py'), srv, 'call', tool, '@' + fn],
                           capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(fn)
    try:
        return json.loads(p.stdout)
    except Exception:
        return {'ok': False, 'raw': p.stdout[-4000:], 'stderr': p.stderr[-2000:]}

def call(srv, tool, args, timeout=1200, tries=60):
    for t in range(tries):
        d = _call_once(srv, tool, args, timeout)
        txt = (str(d.get('error')) + str(d.get('raw', ''))) if isinstance(d, dict) else ''
        if 'parallel-operation limit' in txt or 'queued for capacity' in txt and not d.get('id'):
            time.sleep(15); continue
        return d
    return d

def seed_u32(words):
    raw = struct.pack('<%dI' % len(words), *[w & 0xffffffff for w in words])
    return {'data_b64': base64.b64encode(zlib.compress(raw)).decode(), 'encoding': 'zlib+b64'}

def get_cubin(version_or_name):
    d = call('studio', 'get_version', {'id': version_or_name, 'include': ['cubin'], 'max_bytes': 4194304})
    c = d['cubin_b64']
    assert isinstance(c, str), json.dumps(c)[:500]
    return c

def item(cubin_b64, func, cfg_words, ncfg, scalars, grid=1, block=128, smem=98304, res_words=None, dump_words=None,
         timeout=10.0, extra_outputs=()):
    """params: cfgs(ptr out0), ncfg, res(ptr out1), dump(ptr out2), *scalars(u32)."""
    res_words = res_words or 64 * ncfg * grid
    dump_words = dump_words or 256 * ncfg
    outs = [{'spec': 'uint32;n=%d' % len(cfg_words), 'seed': seed_u32(cfg_words), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % res_words, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % dump_words, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': ncfg}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}] + [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in scalars]
    return {'cubins': [cubin_b64], 'func_names': [func], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [grid, 1, 1], 'block': [block, 1, 1], 'smem': smem,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

def fetch(entry):
    """bytes of an output entry (inline zlib+b64 or volume blob)."""
    if entry.get('encoding') == 'volume':
        f = entry['file']; data = b''; off = 0
        while True:
            for _try in range(8):
                d = call('kbox', 'fetch_blob', {'path': f, 'offset': off, 'max_bytes': 8 * 1024 * 1024})
                if isinstance(d, dict) and 'data_b64' in d: break
                time.sleep(5 * (_try + 1))
            chunk = base64.b64decode(d['data_b64'])
            if d.get('encoding') == 'zlib+b64' or d.get('compressed'):
                chunk = zlib.decompress(chunk)
            data += chunk; off += len(chunk)
            if not d.get('more') and (d.get('eof', True) or len(chunk) == 0): break
            if d.get('total_bytes') and off >= d['total_bytes']: break
        return data
    if 'data' in entry:
        raw = base64.b64decode(entry['data'])
        return zlib.decompress(raw) if entry.get('encoding', '').startswith('zlib') else raw
    raise ValueError('no data in entry: %s' % json.dumps(entry)[:500])

def _run_batch_once(items, gpu_type='B200', poll=True, label=''):
    sub = call('kbox', 'submit_cubin_batch', {'items': items, 'gpu_type': gpu_type, 'compact': True})
    if not sub.get('submission_id'):
        return sub
    sid = sub['submission_id']
    t0 = time.time()
    while True:
        st = call('kbox', 'batch_status', {'submission_id': sid, 'wait_s': 30, 'until': 'end'})
        s = st.get('status')
        if s in ('finished', 'failed', 'timed_out', 'cancelled'):
            break
        txt = json.dumps(st)[:2000]
        if 'Unknown or inaccessible submission' in txt or 'unknown submission' in txt.lower():
            # the KernelBox server restarted and forgot this job (x_p03_ws hung 11 min on this): report it as lost
            sys.stderr.write(f'[{label}] {sid} LOST after server restart: {txt[:200]}\n')
            return {'error': f'lost submission {sid} (server restart; retry the run)', '_submission_id': sid, 'status_reply': st}
        if time.time() - t0 > 2400:
            return {'error': f'poll timeout for {sid} after 2400 s (retry the run)', '_submission_id': sid, 'status_reply': st}
        sys.stderr.write(f'[{label}] {sid} {s} {time.time() - t0:.0f}s\n')
    res = call('kbox', 'batch_result', {'submission_id': sid, 'compact': False})
    res['_submission_id'] = sid
    inline_volume_outputs(res)
    return res

def inline_volume_outputs(res):
    """volume returns expire after 300 s: fetch them now and keep the bytes inline (zlib+b64) so raw JSON stays re-derivable."""
    for r in res.get('results', []) or []:
        for e in r.get('outputs', []) or []:
            if isinstance(e, dict) and e.get('encoding') == 'volume':
                try:
                    b = fetch(e)
                    e['data'] = base64.b64encode(zlib.compress(b, 6)).decode(); e['encoding'] = 'zlib+b64'; e['inlined_from'] = e.pop('file')
                except Exception as ex:
                    e['inline_error'] = str(ex)[:200]

def u32s(b): return list(struct.unpack('<%dI' % (len(b) // 4), b))

def get_patched_cubin(name, function, patch_id, want_sha=None):
    """the cubin KernelScope would run for (name, function, patch_id): from its dry_run submit item."""
    import hashlib
    for attempt in range(60):
        d = call('studio', 'run', {'name': name, 'function': function, 'patch_id': patch_id, 'dry_run': 'submit',
                                   'max_bytes': 0, 'gpu_type': 'B200'})
        if 'submit' in d: break
        if d.get('code') == 'verification':
            time.sleep(10); continue
        if d.get('pending') and d.get('id'):
            rid = d['id']
            for k in range(120):
                time.sleep(5)
                d = call('studio', 'run_result', {'id': rid, 'max_bytes': 0})
                if not d.get('pending'): break
            if 'submit' in d: break
            if d.get('code') == 'verification':
                time.sleep(10); continue
        raise RuntimeError(json.dumps(d)[:1500])
    it = d['submit']['items'][0]
    c = it['cubins'][0]
    assert isinstance(c, str), json.dumps(c)[:300]
    sha = hashlib.sha256(base64.b64decode(c)).hexdigest()
    if want_sha: assert sha == want_sha, (sha, want_sha)
    return c, sha

def simple_item(cubin_b64, func, scalars_before, out_words, scalars_after, grid=1, block=128, smem=0, timeout=3.0, salvage=True):
    """params: scalars_before (u32), out (ptr output 0), scalars_after (u32)."""
    params = [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in scalars_before] + [{'ptr': 'output', 'idx': 0}] + \
             [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in scalars_after]
    it = {'cubins': [cubin_b64], 'func_names': [func], 'n': 1,
          'plan': {'steps': [{'kernel': 0, 'grid': [grid, 1, 1], 'block': [block, 1, 1], 'smem': smem,
                              'params': params, 'clear_outputs': False}]},
          'outputs': [{'spec': 'uint32;n=%d' % out_words, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}}],
          'eval_timeout_s': timeout}
    if salvage: it['salvage'] = {'outputs': [0], 'snapshots': 1, 'interval_s': 0.2}
    return it

def out_words(result, idx=0):
    """u32 list of output idx of an item result; on a hang, the salvage snapshot (tagged)."""
    if result.get('outputs'):
        return 'ok', u32s(fetch(result['outputs'][idx]))
    sv = result.get('salvage') or (result.get('error_envelope') or {}).get('salvage')
    if sv:
        o = sv['snapshots'][0]['outputs'][0]
        return 'HANG', u32s(fetch(o))
    return 'ERR ' + str(result.get('error'))[:200], []


_MCPDIR = os.path.dirname(os.path.abspath(__file__))
GLOBAL_LEDGER = os.path.join(_MCPDIR, 'gpu_ledger_all.jsonl')   # every batch of every agent (session total)
GLOBAL_BUDGET_FILE = os.path.join(_MCPDIR, 'gpu_global_budget_s')

def _scope():
    """package scope = nearest directory (cwd or a parent) holding a gpu_budget_s file; ledger lives next to it."""
    d = os.path.abspath(os.getcwd())
    while True:
        if os.path.exists(os.path.join(d, 'gpu_budget_s')): return d
        p = os.path.dirname(d)
        if p == d: return None
        d = p

def _budget():
    if os.environ.get('KB_BUDGET_S'): return float(os.environ['KB_BUDGET_S'])
    s = _scope()
    return float(open(os.path.join(s, 'gpu_budget_s')).read().strip()) if s else None

def _ledger():
    if os.environ.get('KB_LEDGER'): return os.environ['KB_LEDGER']
    s = _scope()
    return os.path.join(s, 'gpu_ledger.jsonl') if s else None

LEDGER = _ledger()
BUDGET_S = _budget()

def gpu_spent(path=None):
    """Modal GPU seconds spent so far by this package (ledger next to the nearest gpu_budget_s)."""
    path = path or _ledger()
    if not path or not os.path.exists(path): return 0.0
    tot = 0.0
    for l in open(path):
        if not l.strip(): continue
        x = json.loads(l)
        tot += x['gpu_s'] if x.get('gpu_s') is not None else (x.get('modal_wait_s') or 0)
    return tot

def _log(r, items, gpu_type, label):
    rec = json.dumps(dict(t=time.time(), label=label, gpu=gpu_type, items=len(items), gpu_s=round(billed_s(r), 2), modal_wait_s=r.get('modal_wait_s'),
                          sid=r.get('submission_id') or r.get('_submission_id'),
                          worker_s=r.get('worker_s'), total_s=((r.get('batch') or {}).get('timeline') or {}).get('total_s'),
                          scope=_scope(), ok=bool(r.get('results')))) + '\n'
    for p in (_ledger(), GLOBAL_LEDGER):
        try:
            with open(p, 'a') as fh: fh.write(rec)
        except Exception:
            pass

def _risky(it):
    """an item whose eval_timeout_s is <= 5 s is a declared risky (may trap/hang) probe, per HARNESS.md."""
    t = it.get('eval_timeout_s') if isinstance(it, dict) else None
    return t is not None and t <= 5

BOOT_ALLOW_S = 15.0   # billed container boot allowance inside submit_to_placed_s

def billed_s(r):
    """Billed-GPU estimate for one batch result. Modal bills the GPU only while the machine is up; the wait for a cold machine (minutes on
    B200 under load) is not billed (kbox_help submit_cubin_batch / overview). The batch timeline splits submit_to_placed_s (waiting, plus the
    container boot) from placed_to_finished_s (machine running our items). Audit 2026-10-12 (gpu_audit.py): of 9,530 s modal_wait_s over 229
    earlier batches, 4,832 s was placement wait. Placed: run + min(wait, 15 s boot allowance). Not placed (the 'running' state was not
    observed): sum of per-item container_total_s + 3 s per trapped item + 1 s + boot allowance, capped by modal_wait_s."""
    tl = ((r.get('batch') or {}).get('timeline') or {})
    mw = r.get('modal_wait_s') or 0
    if tl.get('placed') and tl.get('placed_to_finished_s') is not None:
        return float(tl['placed_to_finished_s']) + min(float(tl.get('submit_to_placed_s') or 0), BOOT_ALLOW_S)
    res = r.get('results') or []
    ct = sum(((x.get('timings') or {}).get('container_total_s') or 0) for x in res)
    ne = sum(1 for x in res if x.get('error'))
    return min(mw, ct + 3.0 * ne + 1.0 + BOOT_ALLOW_S) if res else mw

def estimate_cost(items, expect_traps=None, gpu_type='B200'):
    """Billed-GPU estimate before submitting: ~15 s per batch (boot) + ~1.2 s per item (worker spawn, layout, teardown; up to ~4 s with
    large buffers) + ~3 s per item that traps or hangs (worker restart; from placed batches 2026-10-12: x_p06_commit 6 traps, x_p15 9,
    x_p16 3 -> 2-3 s each). Without expect_traps, every item with eval_timeout_s <= 5 (declared risky) is assumed to trap."""
    nt = sum(1 for it in items if _risky(it)) if expect_traps is None else expect_traps
    return 15 + 1.2 * len(items) + 3.0 * nt

def run_batch(items, gpu_type='B200', poll=True, label='', tries=40, expect_traps=None):
    """submit with retry while the shared per-agent GPU cap is exceeded. Every attempt that reached a GPU appends its Modal GPU time
    (modal_wait_s = time the GPU machine was busy for this call) to the package ledger and the session ledger; submits are refused
    unless cwd (or a parent) holds a gpu_budget_s file, and once the package ledger exceeds that budget."""
    if _scope() is None and not os.environ.get('KB_BUDGET_S'):
        raise RuntimeError('no gpu_budget_s in cwd or any parent: run your script with cwd = your package directory')
    spent, budget = gpu_spent(), _budget()
    if spent > budget:
        raise RuntimeError(f'GPU budget exhausted: {spent:.0f} s of {budget:.0f} s used (ledger {_ledger()}); pack more cells per item instead')
    if os.path.exists(GLOBAL_BUDGET_FILE):
        g, gb = gpu_spent(GLOBAL_LEDGER), float(open(GLOBAL_BUDGET_FILE).read().strip())
        if g > gb:
            raise RuntimeError(f'SESSION GPU budget exhausted: {g:.0f} s of {gb:.0f} s used by all packages; stop GPU work and report')
    est = estimate_cost(items, expect_traps, gpu_type)
    if spent + est > budget * 1.1:
        nr = sum(1 for it in items if _risky(it))
        raise RuntimeError(f'batch refused: estimated {est:.0f} GPU-s ({len(items)} items; {nr} declared risky by eval_timeout_s<=5, '
                           f'expect_traps={expect_traps}; every trap/hang costs ~3 GPU-s because the worker restarts) but only {budget - spent:.0f} '
                           f'of {budget:.0f} s remain. Probe only cells whose outcome is not already predicted, or pass expect_traps=<your '
                           f'predicted number of trapping/hanging items> if most risky items should run cleanly.')
    r = _run_batch_retry(items, gpu_type, poll, label, tries)
    sys.stderr.write(f'[{label}] billed GPU ~{billed_s(r):.0f} s this batch (modal_wait {r.get("modal_wait_s")} s incl. unbilled placement) ({len(items)} items); package total {gpu_spent():.0f} s of {budget:.0f}\n')
    return r

def _run_batch_retry(items, gpu_type='B200', poll=True, label='', tries=40):
    for t in range(tries):
        r = _run_batch_once(items, gpu_type=gpu_type, poll=poll, label=label)
        if r.get('modal_wait_s'): _log(r, items, gpu_type, label)
        txt = json.dumps(r)[:4000] if not r.get('results') else ''
        if 'GPU cap exceeded' in txt or 'cap exceeded' in txt:
            sys.stderr.write(f'[{label}] GPU cap busy, retry {t + 1} in 30s\n'); time.sleep(30); continue
        if txt and t < 6 and any(k in txt for k in ('retry the run', 'not visible here', 'ConnectionReset', 'RemoteDisconnected',
                                                     'ws_closed', 'timed out', 'Bad Gateway', '502', '503')):
            sys.stderr.write(f'[{label}] transient failure, retry {t + 1} in 20s: {txt[:160]}\n'); time.sleep(20); continue
        return r
    return r
