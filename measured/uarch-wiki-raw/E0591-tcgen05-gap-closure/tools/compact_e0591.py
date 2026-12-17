"""compact_e0591.py : for every JSON > 1 MB under x_p*/ (raw batch returns and decoded results), write <name>.compact.json that keeps
scalars and short lists (<= 16 elements) to depth 4, so ids, verdict inputs, timings, errors and per-rung ladders stay in the record when
the full file is too large to commit. The full file is listed with its sha256 in LARGE_ARTIFACTS.sha256 (E0590 convention)."""
import json, glob, os, sys
def compact(o, depth=0):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if k in ('data',) and isinstance(v, str) and len(v) > 256: continue
            if isinstance(v, (int, float, str, bool)) or v is None:
                out[k] = v if not (isinstance(v, str) and len(v) > 2000) else v[:2000]
            elif isinstance(v, list) and len(v) <= 16 and all(not isinstance(x, (dict, list)) or (isinstance(x, list) and len(x) <= 16) for x in v): out[k] = v
            elif isinstance(v, (dict, list)) and depth < 4:
                c = compact(v, depth + 1)
                if c not in ({}, []): out[k] = c
        return out
    if isinstance(o, list):
        return [compact(x, depth + 1) for x in o if isinstance(x, (dict, list))] or [x for x in o[:16] if not isinstance(x, (dict, list))]
    return o
dirs = sys.argv[1:] or sorted(glob.glob('x_p*'))
for d in dirs:
    for fn in sorted(glob.glob(f'{d}/**/*.json', recursive=True)):
        if os.path.getsize(fn) <= 1_000_000 or fn.endswith('.compact.json'): continue
        try: o = json.load(open(fn))
        except Exception as e: print('skip', fn, e); continue
        out = fn[:-5] + '.compact.json'
        json.dump(compact(o), open(out, 'w'), separators=(',', ':'))
        print(f'{fn} {os.path.getsize(fn)} -> {os.path.getsize(out)}')
