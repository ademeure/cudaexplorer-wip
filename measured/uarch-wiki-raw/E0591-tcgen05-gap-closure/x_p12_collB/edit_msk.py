"""edit_msk.py: value instrument = E0589 artifact tc5x_masks_1 (kernel msk, gen_msk.py), binary-edited.
All slots keep their x_masks spec (gen_msk.V / PAIRS) except four repurposed slots:
  VID 15 (was h_ts_ak)  -> tws_d2 : TS .WS BUFFER2, no collector bits (discard on b2), no zero-col operand
  VID 16 (was h_ts_ar)  -> tws_d3 : TS .WS BUFFER3 discard
  VID 17 (was h_ts_ark) -> tws_d1 : TS .WS BUFFER1 discard
  VID 36 (was h_ss_b1)  -> h_ss_brk : non-.ws SS B_REUSE.B_KEEP BUFFER0
writes cub/cB_msk.cubin + edit_report_cB_msk.json"""
import sys
sys.path.insert(0, '<scratch>/tc5/x_p12_collB')
from xedit import *
import gen_msk as G

OVR = {15: ('tws_d2', None, (WS,), 2), 16: ('tws_d3', None, (WS,), 3), 17: ('tws_d1', None, (WS,), 1),
       36: ('h_ss_brk', None, (BK, BR), 0)}
NAMES = {i: v[0] for i, v in enumerate(G.V)}
for k, o in OVR.items(): NAMES[k] = o[0]

def spec_of(vid):
    if vid in OVR: return OVR[vid][1:]
    name, base, mask, bits, buf = G.V[vid]
    return mask, bits, buf

def main():
    data = open(os.path.join(HERE, 'cub', 'tc5x_masks_1.cubin'), 'rb').read()
    rows = analyze(data, 'msk')
    c = Cubin(data); W = c.words('msk')
    rep = []
    for tag, blk in tagged_blocks(rows, '7a0'):
        base, ok = octet_base(blk)
        mm = [i for i, t in blk if re.search(r'UTC[HIQO]MMA', t)]
        if tag >= 100:
            p = G.PAIRS[tag - 100]; specs = [spec_of(G.VID[p[1]]), spec_of(G.VID[p[2]])]; nm = p[0]
        else:
            specs = [spec_of(tag)]; nm = NAMES[tag]
        assert len(mm) == len(specs), (nm, mm)
        for i, (mask, bits, buf) in zip(mm, specs):
            lo, hi = W[i]
            nv = set_fields(w128(lo, hi), None if mask is None else base + mask, bits, buf)
            c.set_word('msk', i, *split128(nv))
        rep.append(dict(tag=tag, slot=nm, rows=mm, octet_base=base, octet_ok=ok))
    out = bytes(c.data)
    by2 = {r['idx']: r['disasm'] for r in analyze(out, 'msk')}
    for r in rep: r['after'] = [by2[i] for i in r['rows']]
    save('cB_msk', out, dict(source='tc5x_masks_1 patch 1 sha eb9386f7...', names=NAMES, report=rep))
    for r in sorted(rep, key=lambda r: r['tag']): print(r['tag'], r['slot'], r['octet_base'], r['octet_ok'], ' | '.join(a.split('}')[-1].strip()[:120] for a in r['after']))

if __name__ == '__main__':
    main()
