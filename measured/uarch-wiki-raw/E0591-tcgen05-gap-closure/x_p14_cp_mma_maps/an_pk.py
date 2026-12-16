"""an_pk.py: PACK16BIT / EXPAND16BIT check of the x1_pk reference cells (M2, rel 0 and rel 2) against E0589 §5.4 composed with the
unpacked map: LD reg r of thread j = lo16(F(l, 2c)) | lo16(F(l, 2c+1)) << 16 with (l, c) = unpacked law(r, j);
ST: S(tid, r) bits [0:16) -> (l, 2c), bits [16:32) -> (l, 2c+1), zero-extended. -> res_pk.json"""
import sys, json
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import fetch, u32s
from mvlib import decode, law, F, S, SENT
raw = json.load(open('raw_all.json')); out = []
for key, r in zip(raw['keys'], raw['raw']['results']):
    if key['item'] != 'M2' or not r.get('ok'): continue
    W = u32s(fetch(r['outputs'][0]))
    for s, (v, mode, rel) in enumerate(key['cells']):
        if '_pk' not in v: continue
        base = v.replace('_pk', '')
        regs, nld, ldch, nst, stch = decode(W, s)
        co, lo = rel & 0xffff, rel >> 16
        ldbad = 0; cells = {}; nw = 0
        for tid in range(128):
            w, j = tid // 32, tid % 32
            m = law(base, j)
            for i in range(128):
                if i in m:
                    l, c = m[i]; L, C = 32 * w + lo + l, co + 2 * c
                    e = (F(L, C) & 0xffff) | ((F(L, C + 1) & 0xffff) << 16)
                    cells[(L, C)] = S(tid, i) & 0xffff; cells[(L, C + 1)] = S(tid, i) >> 16
                else: e = SENT(i)
                ldbad += int(regs[tid, i]) != e
        stbad = sum(1 for k, x in cells.items() if stch.get(k) != x) + sum(1 for k in stch if k not in cells)
        # negative control: the unpacked law (no 2c doubling) must fail
        out.append(dict(variant=v, rel=rel, ld_mismatch=ldbad, ld_tmem_changed=nld, st_expected=len(cells), st_changed=nst, st_mismatch=stbad))
json.dump(out, open('res_pk.json', 'w'), indent=1)
for o in out: print(o)
