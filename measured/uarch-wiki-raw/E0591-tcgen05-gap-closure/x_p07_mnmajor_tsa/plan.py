"""plan.py: build every cell of package p07 (CORE 1 MN-major sentinel/C cells + K-major controls; CORE 2 TS-A by value),
group them into ONE batch of items, compute the expected D for the law and for every rival on CPU, check that the rivals are
discriminable, and pickle the plan (plan.pkl). run.py submits it."""
import sys
sys.path.insert(0, '<scratch>/tc5/x_p07_mnmajor_tsa')
from p7lib import *

SEEDS = {k: 7000 + i for i, k in enumerate(KD)}
KB = {k: build_kind(k, SEEDS[k]) for k in KD}
CU = 1000.0           # uniform C of the edited block-scaled path (sentinel word)

def law_D(kind, kb, a_key, b_key, ts=False):
    Ac = kb['At'] if ts else kb['mats'][a_key]
    return dot(kind, Ac, kb['mats'][b_key])

def kmaj_rival(kind, kb, key):
    """logical matrix obtained by reading the MN region with the K-major no-swizzle law (LBO 128, SBO 256)."""
    op, major, lay = key; R = M if op == 'A' else N
    start = kb['geo'][key][0]
    a, nib = addr(kind, R, 'K', 'none', start, 128, 256)
    return read_op(kb['img'].s, kind, a, nib)

def other_rivals(kind, kb, key):
    """same layout, swapped LBO/SBO roles; nibble-swapped (4-bit)."""
    op, major, lay = key; R = M if op == 'A' else N
    start, lbo, sbo = kb['geo'][key]; out = {}
    a, nib = addr(kind, R, major, lay, start, sbo, lbo)
    if a.min() >= 0 and a.max() < SMEM: out['swapped_lbo_sbo'] = read_op(kb['img'].s, kind, a, nib)
    if KD[kind]['eb'] == 4:
        a, nib = addr(kind, R, major, lay, start, lbo, sbo, nib_swap=True); out['nibble_swapped'] = read_op(kb['img'].s, kind, a, nib)
    return out

cells = []     # each: dict(name, kind, item, cfg, arm, expect{name: bits[128,64]})
def add_cell(kind, a_major, a_lay, b_major, b_lay, arm, ts=False):
    kb = KD[kind]; K = KB[kind]; fam = kb['fam']
    a_key = ('A', a_major, a_lay); b_key = ('B', b_major, b_lay)
    AB = law_D(kind, K, a_key, b_key, ts)
    ex = {}
    if fam in ('h', 'q', 'i'):
        mode = 3 if arm == 'sent' else 1
        C = K['C']; sentinel = SENT if arm == 'sent' else DINIT
        base = 0.0 if arm == 'sent' else C
        ex['law'] = to_bits(kind, base + AB)
        ex['contrib0'] = to_bits(kind, base + 0 * AB)
        ex['sentinel_kept'] = np.full((M, N), SENT, np.uint32) if arm == 'sent' else to_bits(kind, C)
        if ts: ex['smemA_rival'] = to_bits(kind, base + law_D(kind, K, ('A', 'K', 'none'), b_key))
        for side, key in (('A', a_key), ('B', b_key)):
            if key[1] == 'MN':
                Rk = kmaj_rival(kind, K, key)
                Ar = Rk if side == 'A' else K['mats'][a_key]; Br = Rk if side == 'B' else K['mats'][b_key]
                ex['kmajor_read_rival'] = to_bits(kind, base + dot(kind, Ar, Br))
                for rn, Rm in other_rivals(kind, K, key).items():
                    Ar = Rm if side == 'A' else K['mats'][a_key]; Br = Rm if side == 'B' else K['mats'][b_key]
                    ex[rn] = to_bits(kind, base + dot(kind, Ar, Br))
        cfg = cfg_row(kind, K, a_major, a_lay, b_major, b_lay, mode, sentinel)
        func = f'sem2_{fam}_{"ts" if ts else "ss"}'; cub = 'tc5x_num2_1'; dimg = True
    else:
        # block-scaled: SS on the k0-UPT edited tc5_sem: arm 'sent' = nmma 2 (!UPT;UPT on sentinel D -> 2AB), arm 'C' = nmma 1
        # (one UPT MMA, C = uniform 1000.0 in the sentinel word). TS on the unedited cubins: nmma 1 (!UPT) and nmma 2.
        if ts:
            nmma = 1 if arm == 'sent' else 2
            mult = nmma; base = 0.0; sentinel = SENT
            cub = 'tc5x_blockscale_1' if fam == 'o2' else 'tc5_sem'
            ex['law'] = to_bits(kind, mult * AB); ex['contrib0'] = to_bits(kind, 0 * AB)
            ex['sentinel_kept'] = np.full((M, N), SENT, np.uint32)
            ex['smemA_rival'] = to_bits(kind, mult * law_D(kind, K, ('A', 'K', 'none'), b_key))
        else:
            nmma = 2 if arm == 'sent' else 1
            cub = 'tc5_sem_k0upt'
            if arm == 'sent':
                mult, base, sentinel = 2, 0.0, SENT
                ex['sentinel_kept'] = np.full((M, N), SENT, np.uint32)
            else:
                mult, base, sentinel = 1, CU, f32b(CU)
                ex['sentinel_kept'] = to_bits(kind, np.full((M, N), CU))
            ex['law'] = to_bits(kind, base + mult * AB); ex['contrib0'] = to_bits(kind, base + 0 * AB)
            ex['edit_wrong_rival'] = to_bits(kind, (CU + 2 * AB) if arm == 'sent' else AB)   # k0 not the single path
            for side, key in (('A', a_key), ('B', b_key)):
                if key[1] == 'MN':
                    Rk = kmaj_rival(kind, K, key)
                    Ar = Rk if side == 'A' else K['mats'][a_key]; Br = Rk if side == 'B' else K['mats'][b_key]
                    ex['kmajor_read_rival'] = to_bits(kind, base + mult * dot(kind, Ar, Br))
                    for rn, Rm in other_rivals(kind, K, key).items():
                        Ar = Rm if side == 'A' else K['mats'][a_key]; Br = Rm if side == 'B' else K['mats'][b_key]
                        ex[rn] = to_bits(kind, base + mult * dot(kind, Ar, Br))
        cfg = cfg_row(kind, K, a_major, a_lay, b_major, b_lay, nmma, sentinel)
        func = f'sem_{fam}_{"ts" if ts else "ss"}'; dimg = False
    nm = f'{kind} {"TS" if ts else "SS"} A:{a_major}{"" if a_major == "K" else "/" + a_lay} B:{b_major}{"" if b_major == "K" else "/" + b_lay} arm={arm}'
    cells.append(dict(name=nm, kind=kind, cub=cub, func=func, cfg=cfg, dimg=dimg, arm=arm, ts=ts,
                      a=(a_major, a_lay), b=(b_major, b_lay), expect=ex))
    return cells[-1]

def ss_set(kind, which=None):
    out = []
    lst = [('K', 'none', 'K', 'none')] + [('MN', l, 'K', 'none') for l in LAYOUTS] + [('K', 'none', 'MN', l) for l in LAYOUTS]
    for c in lst:
        if which is not None and c not in which: continue
        for arm in ('sent', 'C'): out.append(add_cell(kind, *c, arm))
    return out

# ---------------- items (grouping = isolation plan) ----------------
groups = []   # (label, cub, func, [cells])
groups.append(('N1 h_ss bf16+tf32', ss_set('bf16') + ss_set('tf32')))
groups.append(('N2 h_ss f16', ss_set('f16')))
groups.append(('N3 q_ss e4m3', ss_set('e4m3')))
groups.append(('N4 i_ss u8+s8', ss_set('u8') + ss_set('s8')))
groups.append(('N5 h_ts bf16+f16+tf32', [add_cell(k, 'K', 'none', 'K', 'none', arm, ts=True) for k in ('bf16', 'f16', 'tf32') for arm in ('sent', 'C')]))
groups.append(('N6 q_ts e4m3', [add_cell('e4m3', 'K', 'none', 'K', 'none', arm, ts=True) for arm in ('sent', 'C')]))
groups.append(('N7 i_ts u8+s8', [add_cell(k, 'K', 'none', 'K', 'none', arm, ts=True) for k in ('u8', 's8') for arm in ('sent', 'C')]))
S1 = [('K', 'none', 'K', 'none'), ('MN', 'none', 'K', 'none'), ('MN', 'sw128', 'K', 'none'), ('K', 'none', 'MN', 'sw64'),
      ('MN', 'sw64', 'K', 'none'), ('K', 'none', 'MN', 'none'), ('K', 'none', 'MN', 'sw128')]
groups.append(('S1 qs_ss mxf8 Kctrl+none/128/64', ss_set('mxf8', S1)))
groups.append(('S2 qs_ss mxf8 32B+mode1 (risky group)', ss_set('mxf8', [('MN', 'sw32', 'K', 'none'), ('MN', 'mode1', 'K', 'none'),
                                                                       ('K', 'none', 'MN', 'sw32'), ('K', 'none', 'MN', 'mode1')])))
for kind, s in (('mxf4', 'S3'), ('nvf4', 'S4')):
    groups.append((f'{s} {KD[kind]["fam"]}_ss {kind} Kctrl', ss_set(kind, [('K', 'none', 'K', 'none')])))
for kind, s in (('mxf4', 'S5'), ('nvf4', 'S8')):
    # one risky item per kind, 'none' first: a trap on the B major bit itself is reported by the first cfg (b2 regrouping)
    groups.append((f'{s} {kind} B MN none/sw128/sw64/sw32/mode1 (risky group)', ss_set(kind, [('K', 'none', 'MN', l) for l in LAYOUTS])))
for kind, s in (('mxf8', 'T1'), ('nvf4', 'T2'), ('mxf4', 'T3')):
    groups.append((f'{s} {KD[kind]["fam"]}_ts {kind}', [add_cell(kind, 'K', 'none', 'K', 'none', arm, ts=True) for arm in ('sent', 'C')]))

items, meta = [], []
for label, cs in groups:
    cub, func = cs[0]['cub'], cs[0]['func']
    assert all(c['cub'] == cub and c['func'] == func for c in cs), label
    kinds = []
    for c in cs:
        if c['kind'] not in kinds: kinds.append(c['kind'])
    cfgs = []
    for c in cs:
        r = list(c['cfg']); r[15] = kinds.index(c['kind']); cfgs.append(r); c['item'] = len(items); c['row'] = len(cfgs) - 1
    imgs = [KB[k]['img'] for k in kinds]
    dimgs = [dimg_of(KB[k]) for k in kinds] if cs[0]['dimg'] else None
    risky = 'risky' in label or 'isolated' in label
    items.append(make_item(cub, func, cfgs, imgs, dimgs, timeout=4.0 if risky else 8.0))
    meta.append(dict(label=label, cub=cub, cub_sha=SHA[cub], func=func, ncfg=len(cfgs), cells=[c['name'] for c in cs]))

if __name__ == '__main__':
    # discriminability: law vs every rival, per cell (fraction of cells where they differ)
    disc = {}
    for c in cells:
        L = c['expect']['law']
        disc[c['name']] = {k: int((v != L).sum()) for k, v in c['expect'].items() if k != 'law'}
        weak = {k: v for k, v in disc[c['name']].items() if v < 4000}
        if weak: print('WEAK discrimination', c['name'], weak)
    size = sum(len(json.dumps(it)) for it in items)
    print('items', len(items), 'cells', len(cells), 'cfgs', sum(m['ncfg'] for m in meta), 'payload MB %.1f' % (size / 1e6))
    for m in meta: print(' ', m['label'], m['func'], m['ncfg'])
    print('edit log', {k: v['edits'] for k, v in EDIT_LOG.items()}, 'edited sha', SHA['tc5_sem_k0upt'])
    pickle.dump(dict(cells=cells, meta=meta, disc=disc, seeds=SEEDS, CU=CU, edit_log=EDIT_LOG, sha=SHA), open(f'{X}/plan.pkl', 'wb'))
    json.dump(dict(meta=meta, disc=disc, seeds=SEEDS, sha=SHA, edit_log=EDIT_LOG,
                   cells=[{k: v for k, v in c.items() if k != 'expect'} for c in cells]), open(f'{X}/plan.json', 'w'), indent=1, default=str)
