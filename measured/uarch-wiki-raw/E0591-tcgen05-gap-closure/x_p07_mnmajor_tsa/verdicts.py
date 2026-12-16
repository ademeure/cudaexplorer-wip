"""verdicts.py: turn result.json into verdicts.json (claim, CONFIRMED/REFUTED/NOT-EVALUATED, file, cell)."""
import sys, json
sys.path.insert(0, '<scratch>/tc5/x_p07_mnmajor_tsa')
from p7lib import X, Verdicts, LAYOUTS
R = json.load(open(f'{X}/result.json'))
V = Verdicts(); V.v = []
F = 'x_p07_mnmajor_tsa/result.json'
def nm(kind, ts, a, b, arm):
    s = lambda p: p[0] if p[0] == 'K' else f'{p[0]}/{p[1]}'
    return f'{kind} {"TS" if ts else "SS"} A:{s(a)} B:{s(b)} arm={arm}'
def full(r, key): return r.get('status') == 'ok' and r['match'].get(key, -1) == r['n']
def desc(r):
    if r is None: return 'absent'
    if r['status'] != 'ok': return 'ERR: ' + str(r.get('error'))[:160]
    return f"best={r['best']} law={r['match']['law']}/{r['n']}"
KINDS_SS = ['bf16', 'f16', 'tf32', 'e4m3', 'u8', 's8', 'mxf8', 'mxf4', 'nvf4']
ctrl_ok = {}
for k in KINDS_SS:
    cs = [nm(k, False, ('K', 'none'), ('K', 'none'), arm) for arm in ('sent', 'C')]
    rs = [R.get(c) for c in cs]
    if any(r is None or r['status'] != 'ok' for r in rs):
        V.add(f'{k}: K-major SS positive control on the p07 image (sentinel arm = A.B, C arm = C + A.B)', 'NOT-EVALUATED', F, cs, detail=[desc(r) for r in rs]); continue
    ok = all(full(r, 'law') for r in rs); ctrl_ok[k] = ok
    V.add(f'{k}: K-major SS positive control on the p07 image (sentinel arm = A.B, C arm = C + A.B)', 'CONFIRMED' if ok else 'REFUTED', F, cs,
          detail=[desc(r) for r in rs])
for k in KINDS_SS:
    for op in ('A', 'B'):
        for lay in LAYOUTS:
            a = ('MN', lay) if op == 'A' else ('K', 'none'); b = ('K', 'none') if op == 'A' else ('MN', lay)
            cs = [nm(k, False, a, b, arm) for arm in ('sent', 'C')]
            rs = [R.get(c) for c in cs]
            if all(r is None for r in rs): continue
            base = f'{k} {op} MN-major {lay} (M128 N64, idesc bit {15 if op == "A" else 16})'
            if any(r is None or r['status'] != 'ok' for r in rs):
                errs = [desc(r) for r in rs]
                V.add(base + ': value (its item trapped; the trapping cfg inside the item is not identified)', 'NOT-EVALUATED', F, cs, detail=errs)
                continue
            if not ctrl_ok.get(k):
                V.add(base + ': value (K-major control on the same image failed or missing)', 'NOT-EVALUATED', F, cs, detail=[desc(r) for r in rs]); continue
            law = all(full(r, 'law') for r in rs)
            z = all(full(r, 'contrib0') for r in rs)
            V.add(base + ': reads the MN-major address law by value (sentinel replaced by A.B, C + A.B under accumulate)',
                  'CONFIRMED' if law else 'REFUTED', F, cs, detail=[desc(r) for r in rs])
            if not law:
                V.add(base + ': A.B contributes exactly 0 while D is written (!UPT: 0 over the sentinel; UPT: C returned bit-exact)',
                      'CONFIRMED' if z else 'REFUTED', F, cs, detail=[desc(r) for r in rs])
for k in ('mxf4', 'nvf4'):
    cs = [nm(k, False, ('K', 'none'), ('MN', l), arm) for l in LAYOUTS for arm in ('sent', 'C')]
    rs = [R.get(c) for c in cs]
    if all(r is not None and r['status'] != 'ok' for r in rs):
        V.add(f'{k} B MN-major (idesc bit 16): an item running the 10 cfgs none/sw128/sw64/sw32/mode1 x (nmma2 sentinel, nmma1 UPT C), none first, runs without trap',
              'REFUTED', F, cs, detail=sorted(set(desc(r) for r in rs)), note='item-level: CUDA_ERROR_ILLEGAL_INSTRUCTION (715); per-layout attribution NOT-EVALUATED (cells were not isolated)')
TSK = ['bf16', 'f16', 'tf32', 'e4m3', 'u8', 's8', 'mxf8', 'mxf4', 'nvf4']
for k in TSK:
    cs = [nm(k, True, ('K', 'none'), ('K', 'none'), arm) for arm in ('sent', 'C')]
    rs = [R.get(c) for c in cs]
    if any(r is None or r['status'] != 'ok' for r in rs):
        V.add(f'{k} TS: A is read from TMEM (D = TMEM-A reference, != smem-A reference; smem A poisoned with a distinct matrix)', 'NOT-EVALUATED', F, cs,
              detail=[desc(r) for r in rs]); continue
    ok = all(full(r, 'law') for r in rs) and all(r['match']['smemA_rival'] < r['n'] // 2 for r in rs)
    V.add(f'{k} TS: A is read from TMEM (D = TMEM-A reference, != smem-A reference; smem A poisoned with a distinct matrix)', 'CONFIRMED' if ok else 'REFUTED', F, cs,
          detail=[desc(r) + f" smemA_rival={r['match']['smemA_rival']}" for r in rs],
          smem_ref_on_silicon=[nm(k, False, ('K', 'none'), ('K', 'none'), arm) for arm in ('sent', 'C')])
json.dump(V.v, open(V.path, 'w'), indent=1)
for v in V.v: print(v['verdict'], '|', v['claim'], '|', v.get('detail'))
