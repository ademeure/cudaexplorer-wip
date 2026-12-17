"""an_mv.py raw_main.json [raw_probe.json ...]: value maps (M1), references / col 272 / 510-511 (M2), alignment probes (P)
-> res_mv.json. Law = E0589 §5.6a x1/x2 law extended (block p of .xN at p * x1 width); negative controls: the same data
scored against (a) the stride-1 law and (b) the register-reversed law (both must mismatch). PACK and probe cells are compared
with the rel-0 reference of the same kernel shifted by the offset."""
import sys, json
import numpy as np
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import fetch, u32s
from mvlib import check, decode, parse_vid, SENT
out = []; refs = {}
for path in sys.argv[1:]:
    raw = json.load(open(path))
    for key, r in zip(raw['keys'], raw['raw'].get('results', [])):
        if key['item'] not in ('M1', 'M2', 'P'): continue
        if not r.get('ok'):
            err = str(r.get('error'))
            for c in key['cells']: out.append(dict(item=key['item'], variant=c[0], mode=c[1], rel=c[2], status='error', error=err[:400]))
            continue
        W = u32s(fetch(r['outputs'][0]))
        for s, (v, mode, rel) in enumerate(key['cells']):
            row = dict(item=key['item'], variant=v, mode=mode, rel=rel, status='ok', file=path)
            regs, nld, ldch, nst, stch = decode(W, s)
            row.update(ld_tmem_changed=nld, st_changed=nst)
            if not parse_vid(v)[2]:
                row['law'] = check(v, rel, mode, W, s)
                n = parse_vid(v)[1]
                if n >= 2:
                    row['neg_stride1'] = {k: x for k, x in check(v, rel, mode, W, s, stride_alt=True).items() if k in ('ld_mismatch', 'st_mismatch')}
                    row['neg_reversed'] = {k: x for k, x in check(v, rel, mode, W, s, rev=True).items() if k in ('ld_mismatch', 'st_mismatch')}
            if rel == 0 and key['item'] != 'P': refs[v] = (regs.copy(), dict(stch))
            row['_regs'] = regs; row['_stch'] = stch
            out.append(row)
# compare offset cells with the rel-0 reference shifted (lane offset rel>>16, column offset rel&0xffff)
for row in out:
    if row['status'] != 'ok' or row['rel'] == 0 or row['variant'] not in refs: continue
    rr, rs = refs[row['variant']]; lo, co = row['rel'] >> 16, row['rel'] & 0xffff
    if row['mode'] & 1:
        # LD: a register that read F(l,c) in the reference must read F(l+lo, c+co) here
        pk = '_pk' in row['variant']
        def shc(code): l, c = code >> 9, code & 0x1ff; return ((l + lo) << 9) | (c + co)
        def sh(x):
            if pk:   # PACK16BIT register = lo16(F(l,2c)) | lo16(F(l,2c+1)) << 16 = code | code' << 16: shift both codes
                if (x >> 16) == 0xeeee: return x
                return shc(x & 0xffff) | (shc(x >> 16) << 16)
            if (x >> 16) ^ (x & 0xffff) != 0x5555: return x
            code = x & 0xffff; l, c = code >> 9, code & 0x1ff; l2, c2 = l + lo, c + co
            code2 = (l2 << 9) | c2; return ((code2 ^ 0x5555) << 16) | code2
        exp = np.vectorize(sh, otypes=[np.uint32])(rr)
        row['ld_vs_shifted_ref_mismatch'] = int((row['_regs'] != exp).sum())
    if row['mode'] & 2:
        exp = {(l + lo, c + co): v for (l, c), v in rs.items()}
        row['st_vs_shifted_ref_mismatch'] = sum(1 for k, v in exp.items() if row['_stch'].get(k) != v) + sum(1 for k in row['_stch'] if k not in exp)
for row in out: row.pop('_regs', None); row.pop('_stch', None)
json.dump(out, open('res_mv.json', 'w'), indent=0)
for row in out:
    L = row.get('law', {})
    print(row['item'], row['variant'], row['mode'], hex(row['rel']), row['status'], row.get('error', '')[:80],
          {k: L.get(k) for k in ('ld_mismatch', 'ld_written_regs', 'ld_tmem_changed', 'st_expected_cells', 'st_changed', 'st_mismatch', 'st_unexpected', 'st_cols') if k in L},
          row.get('neg_stride1', ''), row.get('neg_reversed', ''), row.get('ld_vs_shifted_ref_mismatch', ''), row.get('st_vs_shifted_ref_mismatch', ''))
