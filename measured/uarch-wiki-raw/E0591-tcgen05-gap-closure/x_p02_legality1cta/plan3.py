"""plan3.py: gap batch after res_b2.json. 9 chained items, each = replicate carriers (the 6 block-scaled sparse rate misses and
their N<=48 neighbours, plus REF/NEG controls) + ONE predicted-trap terminal for a cell plan2 could not afford:
s8 M32 SS (d), s8 sparse TS M128 N40 (b, i8 sparse TS), u8 M64 N40/N248 (a), block-scaled TS M32 x3 and sparse SS M32 (d-extension),
bf16 sparse non-ws M32. Worst case 15 + 9 * 4.2 = 52.8 GPU-s. A-priori predictions: p02lib.pred_legal / pred_cy (laws unchanged;
the block-scaled sparse misses are expected to REPEAT, i.e. the law is expected to miss again at SS N8 and TS N24)."""
import sys, json, os, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p02lib import *
from plan1 import tag, steps_of, neg_expect, ref

def T(c):
    c['meta']['cls'] = 'trap'; c['meta']['part'] = 'd' if c['meta']['M'] == 32 else ('a' if not c['meta']['sparse'] else 'b'); return tag(c)
def rep(kind, ts, Ns, sparse=True, M=128):
    return [tag(mk(kind, M, N, ts=ts, sparse=sparse, cls='known', part='rep')) for N in Ns]
LOW = [8, 16, 24, 32, 40, 48]
ITEMS = [
 ('i_ss', [neg_expect('s8', False), ref('s8', False)] + rep('s8', False, LOW[:4], M=128) + rep('u8', False, [8, 16, 24, 32], sparse=False, M=64) + [T(mk('s8', 32, 64))]),
 ('i_ts', [ref('s8', True, sparse=True)] + rep('s8', True, [8, 16, 24, 32], M=128) + [T(mk('s8', 128, 40, ts=True, sparse=True))]),
 ('i_ss', rep('u8', False, [16, 24, 32, 48], sparse=False, M=64) + [T(mk('u8', 64, 40))]),
 ('i_ts', rep('u8', True, [16, 24, 32, 48], sparse=False, M=64) + [T(mk('u8', 64, 248, ts=True))]),
 ('qs_ss', [ref('mxf8', False, sparse=True)] + rep('mxf8', False, LOW) + [T(mk('mxf8', 32, 64, sparse=True))]),
 ('qs_ts', [ref('mxf8', True, sparse=True)] + rep('mxf8', True, LOW) + rep('mxf8', True, [8, 16, 24, 32], sparse=False) + [T(mk('mxf8', 32, 64, ts=True))]),
 ('o2_ts', [ref('mxf4', True, sparse=True)] + rep('mxf4', True, LOW) + [T(mk('mxf4', 32, 64, ts=True))]),
 ('o4_ts', [ref('nvf4', True, sparse=True)] + rep('nvf4', True, LOW) + rep('nvf4', True, [8, 16, 24, 32], sparse=False) + [T(mk('nvf4', 32, 64, ts=True))]),
 ('o4_ss', [ref('nvf4', False, sparse=True)] + rep('nvf4', False, LOW) + rep('nvf4', False, [8, 16, 24], sparse=False) + [T(mk('nvf4', 32, 64, sparse=True))]),
]
# expected-to-repeat misses (named before the run): block-scaled sparse SS N8 = 40 (law 39), TS N24 = 14 (law 12)
EXPECT_REPEAT = {('qs_ss', 8): 40, ('o4_ss', 8): 40, ('qs_ts', 24): 14, ('o2_ts', 24): 14, ('o4_ts', 24): 14}
PLAN_JSON = 'plan3.json'
EXPECT_TRAPS = len(ITEMS)
def make_items(plan, cub):
    items = []
    for p, (form, cells) in zip(plan['items'], ITEMS):
        assert p['form'] == form and [c['row'] for c in cells] == p['rows']
        it, layout = build_item(cub, form, steps_of(cells), timeout=3.0)
        assert layout == p['layout']; items.append(it)
    return items
if __name__ == '__main__':
    cub = json.load(open('cub_mma_all_p3.json'))
    plan = []
    for ii, (form, cells) in enumerate(ITEMS):
        for ci, c in enumerate(cells):
            check_idesc(c); c['meta']['item'] = ii; c['meta']['pos'] = ci
            if c['meta']['sparse'] and (form, c['meta']['N']) in EXPECT_REPEAT: c['meta']['expect_repeat_cy'] = EXPECT_REPEAT[(form, c['meta']['N'])]
        pl = [c['meta']['pred_legal'] for c in cells]
        assert all(pl[:-1]) and not pl[-1], (ii, form)
        it, layout = build_item(cub['cubin_b64'], form, steps_of(cells), timeout=3.0)
        plan.append(dict(item=ii, form=form, layout=layout, cells=[c['meta'] for c in cells], rows=[c['row'] for c in cells]))
        print(ii, form, len(cells), 'steps', len(layout), 'term', cells[-1]['meta']['kind'], cells[-1]['meta']['M'], cells[-1]['meta']['N'], 'sp' if cells[-1]['meta']['sparse'] else '')
    json.dump(dict(created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), cubin_sha=cub['sha'], patch=cub['patch'], grid=GRID, nmma=NMMA,
                   items=plan, expect_repeat=[[k[0], k[1], v] for k, v in EXPECT_REPEAT.items()]), open(PLAN_JSON, 'w'))
    print(PLAN_JSON, hashlib.sha256(open(PLAN_JSON, 'rb').read()).hexdigest(), 'worst est', 15 + 4.2 * len(ITEMS))
