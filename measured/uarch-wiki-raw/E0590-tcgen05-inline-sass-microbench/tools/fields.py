#!/usr/bin/env python3
"""fields.py flips/*.json : compact per-bit effect (token diff vs base), runs of 'same' collapsed."""
import json, sys, re, difflib
def toks(t): return re.findall(r'[^\s,]+', t)
def diff(a, b):
    ta, tb = toks(a), toks(b)
    sm = difflib.SequenceMatcher(a=ta, b=tb)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == 'equal': continue
        out.append(f"{' '.join(ta[i1:i2]) or '+'}->{' '.join(tb[j1:j2]) or '-'}")
    return '; '.join(out)
for f in sys.argv[1:]:
    d = json.load(open(f))
    print(f"=== {f.split('/')[-1]}  {d['base']}  {d['base_text']}  {d['base_control']}")
    run = None
    lines = []
    for x in d['flips']:
        b = x['bit']
        if x['text'] == 'ILLEGAL': eff = 'ILLEGAL'
        elif x['text'] == d['base_text'] and x['control'] == d['base_control']: eff = '.'
        elif x['text'] == d['base_text']: eff = 'ctl ' + str(x['control'])
        else: eff = diff(d['base_text'], x['text'])
        lines.append((b, eff))
    i = 0
    while i < len(lines):
        j = i
        while j + 1 < len(lines) and lines[j+1][1] in ('.', 'ILLEGAL') and lines[j+1][1] == lines[i][1] and lines[j+1][0] == lines[j][0] + 1: j += 1
        if j > i: print(f"  {lines[i][0]:3d}-{lines[j][0]:3d}: {lines[i][1]}")
        else: print(f"  {lines[i][0]:3d}    : {lines[i][1]}")
        i = j + 1
