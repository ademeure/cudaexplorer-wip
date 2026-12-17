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
            d = call('kbox', 'fetch_blob', {'path': f, 'offset': off, 'max_bytes': 8 * 1024 * 1024})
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
        sys.stderr.write(f'[{label}] {sid} {s} {time.time() - t0:.0f}s\n')
    res = call('kbox', 'batch_result', {'submission_id': sid, 'compact': False})
    res['_submission_id'] = sid
    return res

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


def run_batch(items, gpu_type='B200', poll=True, label='', tries=40):
    """submit with retry while the shared per-agent GPU cap is exceeded."""
    for t in range(tries):
        r = _run_batch_once(items, gpu_type=gpu_type, poll=poll, label=label)
        txt = json.dumps(r)[:4000] if not r.get('results') else ''
        if 'GPU cap exceeded' in txt or 'cap exceeded' in txt:
            sys.stderr.write(f'[{label}] GPU cap busy, retry {t + 1} in 30s\n'); time.sleep(30); continue
        return r
    return r
