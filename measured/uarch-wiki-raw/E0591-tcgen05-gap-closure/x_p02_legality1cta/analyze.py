"""analyze.py res_b1.json [res_b2.json ...]: score every cell against the a-priori laws written in plan*.json before the run
(legality: p02lib.pred_legal; rate: p02lib.pred_cy = gen/laws.py law_dense / law_sparse), name every miss, write scores.json and
verdicts.json. A cell counts once per (form, kind, M, N, sparse, meta_rel, sfa_rel, expect_mul); later batches fill cells that
earlier ones lost (NOT_RUN), they never overwrite a measured cell."""
import sys, json, os
from collections import defaultdict, Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p02lib import pred_legal, pred_cy, GRID

files = sys.argv[1:] or ['res_b1.json']
cells, src = {}, {}
for fn in files:
    for o in json.load(open(fn))['summ']:
        k = (o['form'], o['kind'], o['M'], o['N'], o['sparse'], o.get('meta_rel'), o.get('sfa_rel'), o.get('expect_mul'))
        if k in cells and cells[k]['outcome'] in ('ran', 'TRAP', 'HANG'):
            if o['outcome'] in ('ran', 'TRAP', 'HANG'):
                cells[k].setdefault('replicates', []).append(dict(file=fn, item=o['item'], pos=o['pos'], outcome=o['outcome'], cy=o.get('cy'), bad=o.get('bad')))
            continue
        o = dict(o); o['file'] = fn; cells[k] = o

def cellref(o): return f"{o['file']} item {o['item']} pos {o['pos']}"
def name(o):
    s = f"{o['form']} {o['kind']} M{o['M']} N{o['N']}" + (' sp' if o['sparse'] else '')
    if o['sparse'] and o.get('meta_rel') not in (256, None): s += f" meta{o['meta_rel']}"
    if o.get('sfa_rel') not in (256, None): s += f" sfa{o['sfa_rel']}"
    if o.get('expect_mul') not in (1.0, None): s += f" expect_x{o['expect_mul']}"
    return s

score = dict(legality=dict(hits=0, misses=[]), rate=dict(hits=0, misses=[]), value=dict(hits=0, misses=[]),
             not_evaluated=[], determinism=dict(cells=0, nonint_or_spread=[]))
for k, o in cells.items():
    oc = o['outcome']
    if oc not in ('ran', 'TRAP', 'HANG'):
        score['not_evaluated'].append(dict(cell=name(o), ref=cellref(o), outcome=oc)); continue
    legal = oc == 'ran'
    if legal == o['pred_legal']: score['legality']['hits'] += 1
    else: score['legality']['misses'].append(dict(cell=name(o), ref=cellref(o), measured=oc, code=o.get('outcome_code'), predicted='legal' if o['pred_legal'] else 'trap'))
    if not legal: continue
    if o.get('pred_cy') is not None:
        if abs(o['cy'] - o['pred_cy']) < 0.01: score['rate']['hits'] += 1
        else: score['rate']['misses'].append(dict(cell=name(o), ref=cellref(o), measured=o['cy'], predicted=o['pred_cy'],
                                                  rung_done_med=o.get('rung_done_med'), ladder=o.get('ladder_mma')))
    score['determinism']['cells'] += 1
    if not (o['cy_min'] == o['cy_max'] and o['resid'] == 0 and float(o['cy']).is_integer() and o['n_complete'] == GRID):
        score['determinism']['nonint_or_spread'].append(dict(cell=name(o), ref=cellref(o), cy=o['cy'], cy_min=o['cy_min'], cy_max=o['cy_max'],
                                                              resid=o['resid'], n_complete=o['n_complete']))
    if 'bad' in o:
        if o['bad'] == o['pred_bad'] and o.get('n_checked') == GRID: score['value']['hits'] += 1
        else: score['value']['misses'].append(dict(cell=name(o), ref=cellref(o), bad=o['bad'], pred_bad=o['pred_bad'], v0=o.get('v0'),
                                                   v1=o.get('v1'), n_checked=o.get('n_checked'), expect=o['expect']))
    else:
        score['value']['misses'].append(dict(cell=name(o), ref=cellref(o), bad=None, note='value check not observed'))

print('cells', len(cells), Counter(o['outcome'] for o in cells.values()))
for f in ('legality', 'rate', 'value'):
    print(f'== {f}: hits {score[f]["hits"]}, misses {len(score[f]["misses"])}')
    for m in score[f]['misses'][:80]: print('   MISS', json.dumps({x: m[x] for x in m if x not in ('rung_done_med', 'ladder')}))
print('== determinism: cells', score['determinism']['cells'], 'exceptions', len(score['determinism']['nonint_or_spread']))
for m in score['determinism']['nonint_or_spread'][:30]: print('   ', m)
print('== not evaluated', len(score['not_evaluated']))
json.dump(dict(files=files, score=score, cells=list(cells.values())), open('scores.json', 'w'), indent=1)
