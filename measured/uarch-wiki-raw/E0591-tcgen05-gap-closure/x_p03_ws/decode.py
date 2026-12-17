"""decode raw/raw_<tag>.json with plan_<plan>.json (item range from range_<tag>.json) -> res_<tag>.json.
Per item: status ok / error (exact error string) and, from outputs or the after_error salvage, per-row results.
Layout per item: either per-step (cfg,res,dump) triples (b0 risky items) or one shared triple with per-step offsets
(items built with build_item_packed: plan step meta carries 'res_off'/'dump_off' in words)."""
import sys, json, os, base64, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p03lib import *

def ebytes(e):
    if e.get('inline_zlib_b64'): return zlib.decompress(base64.b64decode(e['inline_zlib_b64']))
    if e.get('encoding') == 'zlib+b64' and 'data' in e: return zlib.decompress(base64.b64decode(e['data']))
    return fetch(e)

def decode(tag, plan_file):
    raw = json.load(open(f'raw/raw_{tag}.json'))
    pm_all = json.load(open(plan_file))['plan_meta']
    a, b = json.load(open(f'range_{tag}.json'))['item_range']
    out = []
    for i, (pm, res) in enumerate(zip(pm_all[a:b], raw['results'])):
        rec = dict(item=a + i, name=pm['name'], ok=bool(res.get('ok')), error=res.get('error'),
                   gpu_uuid=(res.get('gpu') or {}).get('uuid') if isinstance(res.get('gpu'), dict) else None)
        bufs, src = None, None
        if res.get('ok') and res.get('outputs'):
            bufs = {k: e for k, e in enumerate(res['outputs'])}; src = 'outputs'
        else:
            sv = res.get('salvage') or (res.get('error_envelope') or {}).get('salvage')
            if sv and sv.get('snapshots'):
                bufs = {o['index']: o for o in sv['snapshots'][-1]['outputs']}; src = 'salvage:' + sv['snapshots'][-1].get('phase', '')
        rec['src'] = src; rec['rows'] = []
        if bufs is not None:
            packed = pm.get('packed', False)
            for si, (kind, metas, rows) in enumerate(pm['steps']):
                if packed:
                    st = pm['offs'][si]
                    w_all = u32s(ebytes(bufs[1])); d_all = u32s(ebytes(bufs[2]))
                    rpr = 64 if kind == 'mma' else 256; dpr = 256 if kind == 'mma' else 4
                    words = w_all[st['res_off']: st['res_off'] + rpr * len(rows) * G]
                    dump = d_all[st['dump_off']: st['dump_off'] + dpr * len(rows)]
                else:
                    if 3 * si + 1 not in bufs: continue
                    words = u32s(ebytes(bufs[3 * si + 1])); dump = u32s(ebytes(bufs[3 * si + 2]))
                rs = dec_mma(words, metas, rows) if kind == 'mma' else dec_mm2(words, dump, metas, rows)
                for o in rs: o['step'] = si
                rec['rows'] += rs
        out.append(rec)
    json.dump(dict(tag=tag, submission_id=raw.get('_submission_id'), modal_wait_s=raw.get('modal_wait_s'), items=out),
              open(f'res_{tag}.json', 'w'), indent=1)
    return out

def show(out):
    for rec in out:
        print(f"item {rec['item']:3d} {rec['name']:22s} ok={rec['ok']} src={rec['src']} err={str(rec['error'])[:90]}")
        for o in rec['rows']:
            if o.get('status') == 'ran':
                if 'mod' in o:
                    print(f"     s{o['step']} {o['grp']:20s} {o['form']} {o['mod']} M{o['M']} N{o['N']} cy {o['cy']:.2f} rng {o['cy_rng']} v0 {o['v0_f']}")
                else:
                    print(f"     s{o['step']} {o['grp']:20s} {o['form']} M{o['M']} N{o['N']} cy {o['cy']:.2f} [{o['cy_min']:.2f},{o['cy_max']:.2f}] single {o['single_done']} bad {o['bad']} v0 {o['v0']}")
            else:
                print(f"     s{o['step']} {o['grp']:20s} {o['form']} M{o['M']} N{o['N']} {o['status']} ctas_done {o['ctas_done']}")

if __name__ == '__main__':
    tag = sys.argv[1]; plan = sys.argv[2] if len(sys.argv) > 2 else 'plan_b1.json'
    show(decode(tag, plan))
