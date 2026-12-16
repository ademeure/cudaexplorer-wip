"""analyze2.py: decode raw/batch2.json (packed items of plan2.py) -> result2.json. Every msk cfg region decoded (D = (m+1) + 512(n+1)
+ v 2^18 + w 2^20); every ladder cell with per-rung data (sweep.summarise) and per-CTA smid/values. Trapped items are decoded from the
salvage after_error snapshot (the cfgs before the trap)."""
import sys, os, json, struct, base64, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0]]
exec(open(os.path.join(HERE, 'plan2.py')).read().rsplit("if __name__ == '__main__':", 1)[0])
from kbrun import u32s
from cfglib import decode_res
from sweep import summarise

def ebytes(e):
    raw = base64.b64decode(e['data'])
    return zlib.decompress(raw) if e.get('encoding', '').startswith('zlib') else raw

def new_outputs(r):
    """(status, {new_idx: bytes})"""
    if r.get('ok') and r.get('outputs'):
        return 'ok', {i: ebytes(e) for i, e in enumerate(r['outputs']) if isinstance(e, dict) and 'data' in e}
    sv = r.get('salvage') or (r.get('error_envelope') or {}).get('salvage')
    if sv and sv.get('snapshots'):
        snap = sv['snapshots'][-1]
        return 'salvage:' + str(snap.get('phase')), {o['index']: ebytes(o) for o in snap['outputs'] if 'data' in o}
    return 'none', {}

def runs(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]: j += 1
        out.append(f'{i}..{j-1}:{s[i]}'); i = j
    return ' '.join(out)

def region(D, k, N=64):
    sub = D[:, 64 * k: 64 * k + N]
    if (sub == SENT).all(): return dict(state='sentinel')
    if (sub == 0).all(): return dict(state='zero (not written)')
    ok, m, n, v, w = decode(sub)
    wcol = []
    for c in range(N):
        q = set(int(x) for x in w[:, c][ok[:, c]])
        wcol.append(str(q.pop()) if len(q) == 1 else ('?' if not q else 'x'))
    vs = sorted(set(int(x) for x in v[ok])); dn = sorted(set(int(x) for x in (n - np.arange(N)[None, :])[ok]))
    mok = bool((m == np.arange(128)[:, None])[ok].all())
    return dict(state='ok', frac_ok=float(ok.mean()), v=vs, w_runs=runs(wcol), w=sorted(set(wcol)), dn=dn, m_ok=mok,
                n_sent=int((sub == SENT).sum()))

def main():
    raw = json.load(open(os.path.join(HERE, 'raw', 'batch2.json')))
    items, meta = build2()
    res = dict(batch=dict(modal_wait_s=raw.get('modal_wait_s'), worker_s=raw.get('worker_s'), sid=raw.get('_submission_id'),
                          timeline=(raw.get('batch') or {}).get('timeline')), items=[])
    for ii, (it, m, r) in enumerate(zip(items, meta, raw.get('results', []))):
        ni, lay = pack(it)
        status, nb = new_outputs(r)
        o = dict(item=m['item'], index=ii, ok=r.get('ok'), status=status, error=str(r.get('error'))[:400] if not r.get('ok') else None,
                 error_type=r.get('error_type'), gpu=(r.get('gpu') or {}).get('device_name'), timings={k: (r.get('timings') or {}).get(k)
                 for k in ('session_s', 'layout_s', 'run_s', 'container_total_s', 'teardown_s')}, warnings=r.get('warnings'), steps=[])
        def oldbytes(j):
            role, k, off, n = lay[str(j)]
            if k not in nb: return None
            return nb[k][off: off + n]
        for si, ((kind, x), st) in enumerate(zip(m['steps'], it['plan']['steps'])):
            ptrs = [p['idx'] for p in st['params'] if 'ptr' in p]
            if kind == 'msk':
                bo, bt = oldbytes(ptrs[1]), oldbytes(ptrs[2])
                if bo is None: o['steps'].append(dict(kind='msk', lost=True)); continue
                Dall = np.frombuffer(bo, '<u4').reshape(-1, 128, 256)
                tim = u32s(bt) if bt is not None else []
                cf = []
                for c, (name, expect, note) in enumerate(x):
                    regs = {k: region(Dall[c], k) for k in range(3)}
                    cf.append(dict(cfg=c, name=name, expect=expect, note=note, tim=tim[6 * c: 6 * c + 6],
                                   regions={k: v for k, v in regs.items() if v['state'] != 'sentinel'}))
                o['steps'].append(dict(kind='msk', cfgs=cf))
            else:
                cn, fn, tag, nrow = x
                flat = u32s(_seed_bytes(it['outputs'][ptrs[0]]['seed'])); w = len(flat) // nrow
                rows = [flat[i * w:(i + 1) * w] for i in range(nrow)]
                fills = [p['value'] for p in st['params'] if 'scalar' in p][1:]
                bw = oldbytes(ptrs[1])
                if bw is None: o['steps'].append(dict(kind='lad', tag=tag, lost=True)); continue
                words = u32s(bw)
                grid = st['grid'][0]
                Dd = decode_res(words, len(rows), grid, rows)
                smids = [Dd[0][b]['smid'] for b in range(grid)]
                step = dict(kind='lad', cubin=cn, func=fn, tag=tag, fills=['%08x' % f for f in fills], written=any(words),
                            smid_unique=len(set(smids)), smid_minmax=[min(smids), max(smids)], cells=[])
                for c, row in enumerate(rows):
                    per = Dd[c]
                    v0s = [struct.unpack('<f', struct.pack('<I', p['v0']))[0] for p in per]
                    v1s = [struct.unpack('<f', struct.pack('<I', p['v1']))[0] for p in per]
                    cell = dict(row=row, idesc='%08x' % row[0], bad_total=sum(p['bad'] for p in per),
                                v0_values=sorted(set(v0s)), v1_values=sorted(set(v1s)),
                                v0_count={str(v): v0s.count(v) for v in set(v0s)})
                    if per[0]['points']:
                        try:
                            s = summarise([dict(tag=tag)], [row], [per], grid)[0]
                            cell.update({k: s.get(k) for k in ('cy', 'cy_min', 'cy_max', 'issue_cy', 'icpt', 'resid', 'single_done', 'single_min',
                                                               'ladder_mma', 'rung_done_med', 'rung_issue_med', 'rung_done_cta0_reps', 'bad', 'v0')})
                        except Exception as ex:
                            cell['summarise_error'] = str(ex)[:200]
                        cell['cta0_points'] = per[0]['points']; cell['cta0_short'] = per[0]['short']
                    else:
                        cell['cta0_short'] = per[0]['short']
                    step['cells'].append(cell)
                o['steps'].append(step)
        res['items'].append(o)
    json.dump(res, open(os.path.join(HERE, 'result2.json'), 'w'), indent=1, default=str)
    return res

if __name__ == '__main__':
    res = main()
    for o in res['items']:
        print(o['item'], o['ok'], o['status'], (o['error'] or '')[:120])
    print('result2.json written')
