# p10_verdicts: claims -> verdicts.json (claim, verdict CONFIRMED/REFUTED/NOT-EVALUATED, file, cell, evidence)
import json, os
HERE_P = os.path.dirname(os.path.abspath(__file__))
R = {r['name']: r for r in json.load(open(f'{HERE_P}/p10_result.json'))}
F = 'x_p10_addr_desc/p10_result.json'
V = []
def v(claim, verdict, cells, evidence):
    V.append(dict(claim=claim, verdict=verdict, file=F, cell=cells, evidence=evidence))
def st(n): return R[n]['status'] if n in R else 'missing'
def code(n): return R[n].get('code')
def full(n, key='law_match'):
    r = R[n]; return r['status'] == 'ok' and r.get(key) is not None and r.get(key) == r.get('n')

def trapv(claim_trap, n, want):
    """claim: cell n traps with code want."""
    s = st(n)
    if s == 'missing': v(claim_trap, 'NOT-EVALUATED', n, 'cell missing'); return
    if s == 'ok': v(claim_trap, 'REFUTED', n, f"ran without trap; written={R[n].get('written')}"); return
    c = code(n)
    v(claim_trap, 'CONFIRMED' if c == want else 'REFUTED', n, f'error code {c}')

exec(open(f'{HERE_P}/p10_claims.py').read())
json.dump(V, open(f'{HERE_P}/verdicts.json', 'w'), indent=1)
for x in V: print(f"{x['verdict']:14s} {x['claim'][:110]}  [{x['cell']}] {str(x['evidence'])[:140]}")
