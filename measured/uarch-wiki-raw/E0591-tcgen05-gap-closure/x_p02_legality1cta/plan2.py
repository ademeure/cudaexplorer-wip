"""plan2.py: the batch actually run (plan1's 38 one-terminal items were refused by kbrun's cost estimator: 175 GPU-s).
16 chained items, one per (form, slot); every item can trap at most once (a trap ends its chain), so the worst case is
15 + 16 * (1.2 + 3) = 82 GPU-s. Order inside an item: controls -> confident -> medium (part a first) -> uncertain sparse
N%16==8 families -> ONE predicted-trap terminal (none on block-scaled items). Cells and a-priori predictions are built by plan1's
builders (p02lib.pred_legal / pred_cy). No GPU here; `python3 plan2.py` writes plan2.json."""
import sys, json, os, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p02lib import *
import plan1 as P1
from plan1 import dense_cells, sparse_cells, bs_cells, neg_expect, ref, tag, steps_of, DENSE_KINDS, SP_KINDS

def term(c):
    c['meta']['cls'] = 'trap'; c['meta']['part'] = 'd' if c['meta']['M'] == 32 else ('a' if not c['meta']['sparse'] else 'b')
    return tag(c)

TERMS = {  # (item slot 1, item slot 2)
 'h_ss': (mk('tf32', 32, 64), mk('f16', 32, 64)),
 'h_ts': (mk('bf16', 32, 64, ts=True), mk('tf32', 32, 64, ts=True)),
 'q_ss': (mk('e4m3', 32, 64), mk('e2m1', 32, 64)),
 'q_ts': (mk('e4m3', 32, 64, ts=True), mk('e2m1', 32, 64, ts=True)),
 'i_ss': (mk('s8', 128, 40, sparse=True),),
 'i_ts': (mk('s8', 32, 64, ts=True),),
}
ITEMS = []
for base in ('h', 'q', 'i'):
    for ts in (False, True):
        form = base + ('_ts' if ts else '_ss')
        kinds = DENSE_KINDS[base] + SP_KINDS[base]
        order = lambda cl: sorted(cl, key=lambda c: (c['meta']['sparse'], kinds.index(c['meta']['kind']), c['meta']['M'], c['meta']['N']))
        dn = dense_cells(base, ts)
        spc, fam = sparse_cells(base, ts)
        ctl = [neg_expect(SP_KINDS[base][0], ts), ref(SP_KINDS[base][0], ts), ref(SP_KINDS[base][0], ts, sparse=True)]
        if base == 'h':   # metadata-column positive check: tf32 sparse, metadata at 448 (fill 0x3f800000) -> rows (m/8) odd get 6 not 8
            t = tag(mk('tf32', 128, 64, ts=ts, sparse=True, meta_rel=448, cls='known', part='ctl', note='CHK_tf32_meta448'))
            t['meta']['pred_bad'] = GRID * 64 * 2; ctl.append(t)
        conf = order([c for c in dn + spc if c['meta']['cls'] in ('known', 'conf')])
        SUB = ('e2m3', 'e3m2', 'e2m1')   # medium cells: 8-bit before sub-byte, N%16==0 before N%16==8 (an unexpected trap loses less)
        med = sorted([c for c in dn + spc if c['meta']['cls'] == 'med'], key=lambda c: (c['meta']['sparse'], c['meta']['kind'] in SUB,
                     c['meta']['N'] % 16 == 8, kinds.index(c['meta']['kind']), c['meta']['M'], c['meta']['N']))
        T = [term(c) for c in TERMS[form]]
        if base == 'i':
            u = sorted([c for l in fam.values() for c in l], key=lambda c: (c['meta']['M'] != 64, c['meta']['N']))   # M64 N24, M128 N8, N24
            ITEMS.append((form, ctl + conf + med + u + T))
        else:
            spk = SP_KINDS[base]
            f128 = [c for k in spk for c in sorted(fam[(k, 128)], key=lambda c: c['meta']['N'])]
            f64 = [c for k in spk for c in sorted(fam[(k, 64)], key=lambda c: c['meta']['N'])]
            ITEMS.append((form, ctl + conf + f128 + [T[0]]))
            ITEMS.append((form, med + f64 + [T[1]]))
for kind, b in (('mxf8', 'qs'), ('mxf4', 'o2'), ('nvf4', 'o4')):
    for ts in (False, True):
        form = b + ('_ts' if ts else '_ss')
        conf, med, fam = bs_cells(kind, ts)
        ITEMS.append((form, [ref(kind, ts, sparse=True), neg_expect(kind, ts)] + conf + med + sorted(fam, key=lambda c: c['meta']['N'])))

PLAN_JSON = 'plan2.json'
EXPECT_TRAPS = len(ITEMS)   # worst case: every item ends in one trap (a trap ends its chain) -> estimate 15 + 4.2 * 16 = 82.2 GPU-s
def make_items(plan, cub):
    items = []
    for p, (form, cells) in zip(plan['items'], ITEMS):
        assert p['form'] == form and [c['row'] for c in cells] == p['rows']
        it, layout = build_item(cub, form, steps_of(cells), timeout=3.0)
        assert layout == p['layout'], (p['item'], layout, p['layout'])
        items.append(it)
    assert len(items) == len(plan['items'])
    return items

if __name__ == '__main__':
    from collections import Counter
    cub = json.load(open('cub_mma_all_p3.json'))
    allc, plan, items = [], [], []
    for ii, (form, cells) in enumerate(ITEMS):
        for ci, c in enumerate(cells):
            check_idesc(c); c['meta']['item'] = ii; c['meta']['pos'] = ci; allc.append(c)
        pl = [c['meta']['pred_legal'] for c in cells]
        assert all(pl[:-1]) and (pl[-1] or cells[-1]['meta']['cls'] == 'trap'), (ii, form)
        it, layout = build_item(cub['cubin_b64'], form, steps_of(cells), timeout=3.0)
        items.append(it)
        plan.append(dict(item=ii, form=form, layout=layout, cells=[c['meta'] for c in cells], rows=[c['row'] for c in cells]))
    nterm = sum(1 for _, cl in ITEMS if not cl[-1]['meta']['pred_legal'])
    print('items', len(items), 'cells', len(allc), 'predicted-trap terminals', nterm, 'payload MB %.1f' % (len(json.dumps(items)) / 1e6))
    print('estimate expected', 15 + 1.2 * len(items) + 3 * nterm, 'worst', 15 + 4.2 * len(items))
    print('by cls', Counter(c['meta']['cls'] for c in allc), 'by part', Counter(c['meta']['part'] for c in allc), 'by prior', Counter(c['meta']['prior'] for c in allc))
    for p in plan:
        cl = p['cells']
        print(p['item'], p['form'], 'cells', len(cl), 'steps', len(p['layout']), 'med', sum(c['cls'] == 'med' for c in cl), 'unc', sum(c['cls'] == 'unc' for c in cl),
              'last', cl[-1]['kind'], cl[-1]['M'], cl[-1]['N'], 'sp' if cl[-1]['sparse'] else '', cl[-1]['cls'], 'res MB %.1f' % (len(cl) * 64 * GRID * 4 / 1e6))
    json.dump(dict(created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), cubin_sha=cub['sha'], patch=cub['patch'], grid=GRID,
                   nmma=NMMA, items=plan), open(PLAN_JSON, 'w'))
    print(PLAN_JSON, 'sha256', hashlib.sha256(open(PLAN_JSON, 'rb').read()).hexdigest())
