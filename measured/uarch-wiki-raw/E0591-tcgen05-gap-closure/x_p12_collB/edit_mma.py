"""edit_mma.py: CORE 6 instrument = E0589 artifact tc5_mma_all (gen_mma.py ladders, patch 3), binary-edited:
in mma_qs_ss, mma_o2_ss, mma_o4_ss (block-scaled SS) and mma_h_ss (dense bf16 SS, positive control of the edit: E0589 akeep
= TS law 8/9/16/32/64) the clear MMA gets .A_KEEP (bit 84) and every ladder-body and short MMA gets .A_REUSE.A_KEEP (84+86),
the mm2 'akeep' pattern. UTCQMMA .A_KEEP is not in the assembler schema, hence the binary edit. Writes cub/cB_mma.cubin."""
import sys
sys.path.insert(0, '<scratch>/tc5/x_p12_collB')
from xedit import *

KERN = ['mma_qs_ss', 'mma_o2_ss', 'mma_o4_ss', 'mma_h_ss']
def main():
    data = open(os.path.join(HERE, 'cub', 'tc5_mma_all.cubin'), 'rb').read()
    c = Cubin(data)
    rep = {}
    for fn in KERN:
        rows = analyze(data, fn)
        by = {r['idx']: r['disasm'] for r in rows}
        mm = mma_rows(rows)
        assert len(mm) == 18, (fn, len(mm))
        assert '!UPT' in by[mm[0]] and all('!UPT' not in by[i] for i in mm[1:]), fn
        W = c.words(fn)
        edits = []
        for k, i in enumerate(mm):
            lo, hi = W[i]
            v = w128(lo, hi)
            nv = v | (1 << AK) | ((1 << AR) if k > 0 else 0)
            c.set_word(fn, i, *split128(nv))
            edits.append(dict(k=k, row=i, before=by[i].split('}')[-1].strip()))
        rep[fn] = edits
    out = bytes(c.data)
    for fn in KERN:
        by2 = {r['idx']: r['disasm'] for r in analyze(out, fn)}
        for e in rep[fn]: e['after'] = by2[e['row']].split('}')[-1].strip()
        for e in (rep[fn][0], rep[fn][1], rep[fn][17]): print(fn, e['k'], e['after'][:150])
    save('cB_mma', out, dict(source='tc5_mma_all patch 3 sha 4058496f...', kernels=rep))

if __name__ == '__main__':
    main()
