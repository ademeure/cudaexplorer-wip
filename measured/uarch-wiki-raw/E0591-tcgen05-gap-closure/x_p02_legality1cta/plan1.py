"""plan1.py: build batch 1 of p02_legality1cta (all items, CPU-validated) and write plan1.json (cells + a-priori predictions)
and items1.json (KernelBox items without the cubin). No GPU here."""
import sys, json, os, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p02lib import *

SP = '<scratch>/tc5'
# ---- prior cells (what E0589 already ran / trapped), for the 'new' label ----
PRIOR = {}
for f in ['gen/res_bf16_ss.json', 'gen/res_fmt_ss.json', 'gen/res_fmt_ts.json', 'gen/res_sp_ss.json', 'gen/res_sp_ts.json',
          'x_misc2/res_item2.json', 'x_misc2/res_item2b.json']:
    for o in json.load(open(os.path.join(SP, f)))['summ']:
        k = (o.get('form', 'h_ss'), o['kind'], o['M'], o['N'], int(o.get('sparse', 0)))
        PRIOR[k] = 'trap' if 'error' in o else 'ran'

def tag(c):
    m = c['meta']; m['prior'] = PRIOR.get((m['form'], m['kind'], m['M'], m['N'], m['sparse']), 'never')
    return c

def chunks(lst, k):
    return [lst[i::k] for i in range(k)]

DENSE_KINDS = {'h': ['f16', 'tf32'], 'q': ['e5m2', 'e2m3', 'e3m2', 'e2m1', 'e4m3'], 'i': ['u8']}
SP_KINDS = {'h': ['bf16', 'tf32'], 'q': ['e4m3', 'e5m2', 'e2m1'], 'i': ['s8']}

def dense_cells(base, ts):
    """part (a): every multiple of 8 at M64/M128 for the listed kinds, classed by confidence."""
    out = []
    for k in DENSE_KINDS[base]:
        for M in (64, 128):
            for N in NALL:
                if k == 'e4m3' and not (M == 64 and N % 16 == 8 and N >= 40): continue      # e4m3: only the M64 N%16==8 gap
                if k in I8 and N % 16 == 8 and N >= 40: continue                              # predicted traps: terminals only
                if not ts and k == 'tf32' and False: pass
                n16 = (N % 16 == 0) or (M == 64 and N in (8, 24))
                if k == 'f16': cls = 'conf'
                elif k in I8: cls = 'conf' if (N % 16 == 0 or M == 64) else 'med'
                elif k == 'e5m2': cls = 'conf' if n16 or M == 128 else 'med'
                else: cls = 'conf' if (n16 and (not ts or M == 128)) else 'med'
                out.append(tag(mk(k, M, N, ts=ts, cls=cls, part='a')))
    return out

def sparse_cells(base, ts):
    """part (b): sparse at every multiple of 8 (M64 and M128). N%16==8 (not in the prior M64 set) = uncertain family."""
    conf, fam = [], {}
    for k in SP_KINDS[base]:
        for M in (64, 128):
            for N in NALL:
                if k in I8 and N % 16 == 8 and N >= 40: continue      # predicted traps: terminals only
                c = tag(mk(k, M, N, ts=ts, sparse=True, part='b'))
                prior = c['meta']['prior'] == 'ran'
                if N % 16 == 8 and not prior:
                    c['meta']['cls'] = 'unc'; fam.setdefault((k, M), []).append(c)
                else:
                    c['meta']['cls'] = 'known' if prior else ('conf' if (k not in ('e5m2', 'e2m1') or not ts) else 'med')
                    conf.append(c)
    return conf, fam

def bs_cells(kind, ts):
    """block-scaled at M128: sparse every N (b), metadata column 264/448 vs 256 (c), dense mxf4 TS N%16==8 (a)."""
    conf, fam, med = [], [], []
    for N in NALL:
        c = tag(mk(kind, 128, N, ts=ts, sparse=True, part='b'))
        prior = c['meta']['prior'] == 'ran'
        if N % 16 == 8:
            c['meta']['cls'] = 'unc'; fam.append(c)
        else:
            c['meta']['cls'] = 'known' if prior else 'conf'; conf.append(c)
    for N in (16, 64, 256):
        for mr in (264, 448):
            conf.append(tag(mk(kind, 128, N, ts=ts, sparse=True, meta_rel=mr, cls='conf', part='c', note='meta_col')))
    # negative control: SFA pointed at column 448 (fill_a bytes, not the 1.0 scale) -> the value gate must fail
    neg = tag(mk(kind, 128, 64, ts=ts, sparse=True, meta_rel=264, sfa_rel=448, cls='conf', part='c', note='NEG_sfa448'))
    neg['meta']['pred_bad'] = GRID * 128 * 2
    conf.append(neg)
    if kind == 'mxf4' and ts:
        for N in NALL:
            c = tag(mk(kind, 128, N, ts=True, part='a'))
            c['meta']['cls'] = 'known' if c['meta']['prior'] == 'ran' else 'med'
            (conf if c['meta']['cls'] == 'known' else med).append(c)
    return conf, med, fam

def neg_expect(kind, ts):
    """value-gate negative control: a known-legal cell (M128 N64 dense) with expect x2 -> bad = 148*128*2 predicted."""
    return tag(mk(kind, 128, 64, ts=ts, expect_mul=2.0, cls='known', part='ctl', note='NEG_expect_x2'))

def ref(kind, ts, sparse=False):
    return tag(mk(kind, 128, 64, ts=ts, sparse=sparse, cls='known', part='ctl', note='REF'))

TERM = {
 'h_ss': [mk('bf16', 32, 64, note='M32_control_known_trap'), mk('tf32', 32, 64), mk('f16', 32, 64), mk('bf16', 32, 64, sparse=True)],
 'h_ts': [mk('bf16', 32, 64, ts=True), mk('tf32', 32, 64, ts=True), mk('f16', 32, 64, ts=True), mk('bf16', 32, 64, ts=True, sparse=True)],
 'q_ss': [mk(k, 32, 64) for k in ('e4m3', 'e5m2', 'e2m3', 'e3m2', 'e2m1')] + [mk('e4m3', 32, 64, sparse=True)],
 'q_ts': [mk(k, 32, 64, ts=True) for k in ('e4m3', 'e5m2', 'e2m3', 'e3m2', 'e2m1')] + [mk('e4m3', 32, 64, ts=True, sparse=True)],
 'i_ss': [mk('u8', 64, 40), mk('u8', 128, 136), mk('u8', 64, 248), mk('s8', 128, 40, sparse=True), mk('s8', 64, 56, sparse=True), mk('s8', 32, 64)],
 'i_ts': [mk('u8', 64, 40, ts=True), mk('u8', 128, 104, ts=True), mk('u8', 64, 200, ts=True), mk('s8', 128, 40, ts=True, sparse=True),
          mk('s8', 64, 248, ts=True, sparse=True), mk('s8', 32, 64, ts=True)],
 'qs_ss': [mk('mxf8', 32, 64, sparse=True)], 'qs_ts': [mk('mxf8', 32, 64, ts=True)],
 'o2_ss': [mk('mxf4', 32, 64, sparse=True)], 'o2_ts': [mk('mxf4', 32, 64, ts=True)],
 'o4_ss': [mk('nvf4', 32, 64, sparse=True)], 'o4_ts': [mk('nvf4', 32, 64, ts=True)],
}
for f, l in TERM.items():
    for c in l: c['meta']['cls'] = 'trap'; c['meta']['part'] = 'd' if c['meta']['M'] == 32 else ('a' if not c['meta']['sparse'] else 'b'); tag(c)

def steps_of(cells):
    """consecutive cells with equal fills -> one plan step (order preserved)."""
    st = []
    for c in cells:
        if st and st[-1][0] == c['fills']: st[-1][1].append(c)
        else: st.append((c['fills'], [c]))
    return st

ITEMS = []      # (form, ordered cells)
for base in ('h', 'q', 'i'):
    for ts in (False, True):
        form = base + ('_ts' if ts else '_ss')
        dn = dense_cells(base, ts)
        spc, fam = sparse_cells(base, ts)
        terms = TERM[form]
        if base == 'i':
            # i8: no N%16==8 families except s8 sparse N8/N24; they go right before the s8-sparse terminals
            unc = {}
            for (k, M), l in fam.items(): unc.setdefault(M, []).extend(l)
            fams = [[], [], [], sorted(unc.get(128, []), key=lambda c: c['meta']['N']), sorted(unc.get(64, []), key=lambda c: c['meta']['N']), []]
        else:
            fams = [fam[k] for k in sorted(fam)]
        nit = len(terms); assert len(fams) == nit, (form, len(fams), nit)
        kinds = DENSE_KINDS[base] + SP_KINDS[base]
        ctl = [neg_expect(SP_KINDS[base][0], ts), ref(SP_KINDS[base][0], ts)]
        if base == 'h':   # metadata-column positive check: tf32 sparse with metadata at 448 (fill 0x3f800000) -> 6/8 rows, bad 18944
            t = tag(mk('tf32', 128, 64, ts=ts, sparse=True, meta_rel=448, cls='known', part='ctl', note='CHK_tf32_meta448'))
            t['meta']['pred_bad'] = GRID * 64 * 2; ctl.append(t)
        conf = [c for c in dn + spc if c['meta']['cls'] in ('known', 'conf')]
        med = [c for c in dn + spc if c['meta']['cls'] == 'med']
        cc, mc = chunks(conf, nit), chunks(med, nit)
        for j in range(nit):
            order = lambda cl: sorted(cl, key=lambda c: (kinds.index(c['meta']['kind']), c['meta']['sparse'], c['meta']['M'], c['meta']['N']))
            cells = (ctl if j == 0 else []) + order(cc[j]) + order(mc[j]) + sorted(fams[j], key=lambda c: c['meta']['N']) + [terms[j]]
            ITEMS.append((form, cells))
for kind, b in (('mxf8', 'qs'), ('mxf4', 'o2'), ('nvf4', 'o4')):
    for ts in (False, True):
        form = b + ('_ts' if ts else '_ss')
        conf, med, fam = bs_cells(kind, ts)
        cells = [ref(kind, ts, sparse=True), neg_expect(kind, ts)] + conf + med + sorted(fam, key=lambda c: c['meta']['N']) + TERM[form]
        ITEMS.append((form, cells))

if __name__ == '__main__':
    cub = json.load(open('cub_mma_all_p3.json'))
    allc = []
    items, plan = [], []
    for ii, (form, cells) in enumerate(ITEMS):
        for ci, c in enumerate(cells):
            check_idesc(c); c['meta']['item'] = ii; c['meta']['pos'] = ci; allc.append(c)
        # exactly one predicted-trap cell per item, and it is last
        pl = [c['meta']['pred_legal'] for c in cells]
        assert pl[-1] is False and all(pl[:-1]), (ii, form, [c['meta'] for c in cells if not c['meta']['pred_legal']])
        it, layout = build_item(cub['cubin_b64'], form, steps_of(cells))
        items.append(it)
        plan.append(dict(item=ii, form=form, layout=layout, cells=[c['meta'] for c in cells], rows=[c['row'] for c in cells]))
    # uniqueness of (form, kind, M, N, sparse, meta, sfa, expect_mul) across the whole batch (replicates flagged)
    keys = [(m['form'], m['kind'], m['M'], m['N'], m['sparse'], m['meta_rel'], m['sfa_rel'], m['expect_mul']) for m in (c['meta'] for c in allc)]
    dup = len(keys) - len(set(keys))
    size = len(json.dumps(items))
    from collections import Counter
    print('items', len(items), 'cells', len(allc), 'dup keys', dup, 'payload MB %.1f' % (size / 1e6))
    print('by cls', Counter(c['meta']['cls'] for c in allc), 'by part', Counter(c['meta']['part'] for c in allc))
    print('by prior', Counter(c['meta']['prior'] for c in allc))
    for p in plan:
        cl = p['cells']
        print(p['item'], p['form'], 'cells', len(cl), 'steps', len(p['layout']), 'unc', sum(c['cls'] == 'unc' for c in cl),
              'term', cl[-1]['kind'], cl[-1]['M'], cl[-1]['N'], 'sp' if cl[-1]['sparse'] else '')
    json.dump(dict(created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), cubin_sha=cub['sha'], patch=cub['patch'], grid=GRID,
                   nmma=NMMA, items=plan), open('plan1.json', 'w'))
    print('plan1.json sha256', hashlib.sha256(open('plan1.json', 'rb').read()).hexdigest())

PLAN_JSON = 'plan1.json'
def make_items(plan, cub):
    """rebuild the KernelBox items from plan1.json (rows + layout), asserting they match the ITEMS built in this module."""
    items = []
    for p, (form, cells) in zip(plan['items'], ITEMS):
        assert p['form'] == form and [c['row'] for c in cells] == p['rows']
        it, layout = build_item(cub, form, steps_of(cells))
        assert layout == p['layout'], (p['item'], layout, p['layout'])
        items.append(it)
    return items
