# p10_run: CPU validation of every cell, then ONE batch (all items), raw saved, D dumps pickled.
# usage: python3 p10_run.py check | submit      (cwd = package dir, so ./gpu_ledger.jsonl is this package's)
import sys, os, json, pickle, base64, zlib
HERE_P = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE_P)
from p10_cells import *

def build_items():
    plan = items_plan(); items = []; meta = []
    for iid, form, cells in plan:
        imgs = []; ids = {}; cfgs = []
        for c in cells:
            if id(c['img']) not in ids: ids[id(c['img'])] = len(imgs); imgs.append(c['img'])
            cf = list(c['cfg']); cf[15] = ids[id(c['img'])]; cfgs.append(cf)
        risky = iid.startswith('iso_')
        assert not risky or len(cells) == 1, iid
        items.append(sem_item(form, cfgs, imgs, timeout=3.0 if risky else 5.0))
        meta.append(dict(item=iid, form=form, cells=[c['name'] for c in cells], nimg=len(imgs)))
    return items, meta

def cpu_check():
    ok = True
    names = [c['name'] for c in CELLS]
    assert len(names) == len(set(names)), 'duplicate names'
    for c in CELLS:
        cf = c['cfg']; assert len(cf) == 16
        if c['ana'] == 'tagcell':
            cell = c['extra']['cell']; m = np.asarray(cell.model)
            inr = bool((m >= 0).all() and (m < SMEM).all())
            # tags at the model addresses must be tags (not inside the identity operand region)
            if cell.tagged == 'A':
                bad_region = ((m >= B_OFF) & (m < B_OFF + 256 * 32)).sum()
            else:
                bad_region = (m < 128 * 32).sum()
            riv = {k: int((np.asarray(v) == m).sum()) for k, v in cell.rivals.items()}
            print(f"{c['name']:52s} model in range {inr} in-identity {int(bad_region)} n={m.size} rivals==law {riv}")
            ok &= inr and bad_region == 0
        elif c['ana'] == 'eq_test':
            pass
        elif c['ana'] == 'm1fp4':
            P, R = m1fp4_preds(); print(f"{c['name']:52s} rivals==law " + str({k: int((v == P).sum()) for k, v in R.items()}) + f" n={P.size}")
    # eq_test: law ref and rival refs must have different inputs
    byname = {c['name']: c for c in CELLS}
    for c in CELLS:
        if c['ana'] != 'eq_test': continue
        L = byname[c['extra']['law']]
        for rn in c['extra']['rivals']:
            Rv = byname[rn]
            dt = int((L['img'].t != Rv['img'].t).sum()); dcfg = [i for i in range(15) if L['cfg'][i] != Rv['cfg'][i]]
            print(f"{c['name']:52s} law-ref vs rival-ref: TMEM words differ {dt}, cfg words differ {dcfg}")
            ok &= (dt > 0 or len(dcfg) > 0)
    items, meta = build_items()
    sz = len(json.dumps(items))
    print(f'{len(CELLS)} cells, {len(items)} items, payload {sz / 1e6:.1f} MB')
    for m in meta: print('  ', m['item'], m['form'], len(m['cells']), 'cfgs', m['nimg'], 'imgs')
    return ok, items, meta

def m1fp4_preds():
    """predicted D[m, n] (= A[m, n], identity B) for the mode-1 e2m1 cell under the law and rivals."""
    img = [c for c in CELLS if c['ana'] == 'm1fp4'][0]['img']
    S = np.frombuffer(bytes(img.s), dtype=np.uint8).astype(np.int64)
    m = np.arange(128)[:, None]; k = np.arange(32)[None, :]
    def val(addr_byte, nib):
        return fp_val((S[addr_byte] >> (4 * nib)) & 0xf, 'e2m1')
    kb16 = (k // 16) * 16 + (k % 16) // 2; nib16 = k % 2           # chunk16
    kbp = k // 2; nibp = k % 2                                      # packed 32-B row
    def m1(kb, sbo=1024):
        a = (m // 4) * sbo + (m % 4) * 128 + kb
        return a ^ ((((a >> 7)) & 3) << 5)
    def sw128(kb, sbo=1024):
        a = (m // 8) * sbo + (m % 8) * 128 + kb
        return a ^ (((a >> 7) & 7) << 4)
    def m1_16(kb, sbo=1024):
        a = (m // 4) * sbo + (m % 4) * 128 + kb
        return a ^ (((a >> 7) & 3) << 4)
    P = val(m1(kb16), nib16)
    R = {'m1_packed32B': val(m1(kbp), nibp), 'sw128_chunk16': val(sw128(kb16), nib16), 'm1_16Bgranule_chunk16': val(m1_16(kb16), nib16),
         'm1_byte_container': fp_val(S[m1(k)] & 0xf, 'e2m1')}
    return P, R

if __name__ == '__main__':
    ok, items, meta = cpu_check()
    print('CPU check', 'OK' if ok else 'FAILED')
    if len(sys.argv) > 1 and sys.argv[1] == 'submit':
        assert ok
        json.dump(meta, open(f'{HERE_P}/p10_items_meta.json', 'w'), indent=1)
        r = run_batch(items, label='p10_addr_desc')
        json.dump(r, open(f'{HERE_P}/raw/p10_batch1.json', 'w'))
        if 'results' not in r: raise SystemExit('batch without results: ' + json.dumps(r)[:600])
        outs = []
        for res in r['results']:
            if not res.get('ok') or not res.get('outputs'):
                outs.append(('ERR', str(res.get('error'))[:400], None)); continue
            D = np.array(u32s(fetch(res['outputs'][1])), dtype=np.uint32)
            T = u32s(fetch(res['outputs'][2]))
            outs.append(('ok', D.reshape(-1, 128, 256), T))
        pickle.dump(dict(meta=meta, outs=outs), open(f'{HERE_P}/p10_batch1_res.pkl', 'wb'))
        print('GPU spent (package):', gpu_spent())
