"""edit_mt.py: timing instrument = E0589 artifact tc5x_masks_2 (kernels mt_<slot>, gen_mskt.py = gen_mma ladder scaffold with an
8-word UR octet), binary-edited PER MMA WORD: block 0 = clear MMA (1 word), block 1 = ladder body (16 words, looped), block 2 = short (1).
Word codes: F = B_KEEP (fill), R = B_REUSE.B_KEEP (use), L = B_REUSE (lastuse), P = plain .ws, AK = A_KEEP, AR = A_REUSE;
suffix s = zero-column operand UR = octet member 0 (cfg zdesc shift 8), suffix 2 = operand member 2 (cfg zdesc 0, no shift);
no suffix = no operand ([48:56) = 0xff). A trailing digit after ':' = BUFFER index (F:1 = B_KEEP.BUFFER1).
Variants: cB_mtA / cB_mtB (CORE 5 fill/reuse decode patterns), cB_mtC (CORE 4(6) cross-launch, 148 CTAs with smid)."""
import sys
sys.path.insert(0, '<scratch>/tc5/x_p12_collB')
from xedit import *
import gen_mskt as G

def code(c):
    buf = 0
    if ':' in c: c, b = c.split(':'); buf = int(b)
    mask = None
    if c.endswith('s'): mask, c = 0, c[:-1]
    elif c.endswith('2'): mask, c = 2, c[:-1]
    bits = {'F': (BK,), 'R': (BK, BR), 'L': (BR,), 'P': (), 'AK': (AK,), 'AR': (AR,), 'ARK': (AK, AR)}[c]
    return mask, bits, buf

def pat(s, n=16):
    w = s.split()
    assert len(w) == n, (s, len(w))
    return w

VARIANTS = {
 'cB_mtA': {
  'hws_ss':    ('allF',  'F', pat(' '.join(['F'] * 16)), 'F'),
  'hws_z':     ('r1',    'F', pat(' '.join(['F', 'R'] * 8)), 'R'),
  'hws_rk0':   ('r2',    'F', pat(' '.join(['F', 'R', 'R'] * 5 + ['R'])), 'R'),
  'hws_rk1':   ('r3',    'F', pat(' '.join(['F', 'R', 'R', 'R'] * 4)), 'R'),
  'hws_rk2':   ('r4',    'F', pat(' '.join(['F', 'R', 'R', 'R', 'R'] * 3 + ['R'])), 'R'),
  'hws_rk3':   ('allR',  'F', pat(' '.join(['R'] * 16)), 'R'),
  'hws_rk0_z': ('plain', 'P', pat(' '.join(['P'] * 16)), 'P'),
 },
 'cB_mtB': {
  'hws_ss':    ('sh_r1',   'F2', pat(' '.join(['F2', 'Rs'] * 8)), 'Rs'),
  'hws_z':     ('sh_r3',   'F2', pat(' '.join(['F2', 'Rs', 'Rs', 'Rs'] * 4)), 'Rs'),
  'hws_rk0':   ('sh_allR', 'F2', pat(' '.join(['Rs'] * 16)), 'Rs'),
  'hws_rk1':   ('u_r1',    'F2', pat(' '.join(['F2', 'R2'] * 8)), 'R2'),
  'hws_rk2':   ('u_r3',    'F2', pat(' '.join(['F2', 'R2', 'R2', 'R2'] * 4)), 'R2'),
  'hws_rk3':   ('r1L',     'F', pat(' '.join(['F', 'L'] * 8)), 'L'),
  'hws_rk0_z': ('r3L',     'F', pat(' '.join(['F', 'R', 'R', 'L'] * 4)), 'L'),
 },
 'cB_mtC': {
  'hws_ss':    ('X_fill4', 'F:0', pat(' '.join(['F:0', 'F:1', 'F:2', 'F:3'] * 4)), 'P'),
  'hws_z':     ('X_r0',    'L:0', pat(' '.join(['P'] * 16)), 'P'),
  'hws_rk0':   ('X_r1',    'L:1', pat(' '.join(['P'] * 16)), 'P'),
  'hws_rk1':   ('X_r2',    'L:2', pat(' '.join(['P'] * 16)), 'P'),
  'hws_rk2':   ('X_r3',    'L:3', pat(' '.join(['P'] * 16)), 'P'),
  'hws_rk3':   ('X_plain', 'P',   pat(' '.join(['P'] * 16)), 'P'),
  'h_ss':      ('X_akeep', 'AK',  pat(' '.join(['P'] * 16)), 'P'),
  'h_ss_m':    ('X_areuse', 'AR', pat(' '.join(['P'] * 16)), 'P'),
 },
}

def main(vname):
    V = VARIANTS[vname]
    data = open(os.path.join(HERE, 'cub', 'tc5x_masks_2.cubin'), 'rb').read()
    c = Cubin(data)
    rep = {}
    for slot, (pname, clr, body, short) in V.items():
        fn = 'mt_' + slot
        rows = analyze(data, fn)
        W = c.words(fn)
        blocks = tagged_blocks(rows, '7b0')
        assert len(blocks) == 3, (fn, len(blocks))
        edits = []
        for tag, blk in blocks:
            bno = tag & 3
            base, ok = octet_base(blk)
            mm = [i for i, t in blk if re.search(r'UTC[HIQO]MMA', t)]
            codes = [clr] if bno == 0 else (body if bno == 1 else [short])
            assert len(mm) == len(codes), (fn, bno, len(mm))
            for i, cd in zip(mm, codes):
                mask, bits, buf = code(cd)
                lo, hi = W[i]
                c.set_word(fn, i, *split128(set_fields(w128(lo, hi), None if mask is None else base + mask, bits, buf)))
                edits.append(dict(block=bno, row=i, code=cd, octet_base=base, octet_ok=ok))
        rep[fn] = dict(pattern=pname, clear=clr, body=' '.join(body), short=short, edits=edits)
    out = bytes(c.data)
    for fn in rep:
        by2 = {r['idx']: r['disasm'] for r in analyze(out, fn)}
        for e in rep[fn]['edits']: e['after'] = by2[e['row']].split('}')[-1].strip()
        print(vname, fn, rep[fn]['pattern'])
        for e in rep[fn]['edits'][:6]: print('    ', e['block'], e['code'], e['after'][:140])
    save(vname, out, dict(source='tc5x_masks_2 patch 2 sha 61f3b2bb...', kernels=rep))

if __name__ == '__main__':
    for v in (sys.argv[1:] or list(VARIANTS)): main(v)
