"""assemble_e0591.py <final_task_output.json> : write the E0591 README, the E0590 erratum (banner + appended section),
the two wiki pages and E0591 rates.json from the checked outputs of wf_sec.js (8 sections) and wf_final.js."""
import json, os, re, shutil, sys
SP = '<scratch>/tc5'
WIKI = '<records>/wiki'
R90 = f'{WIKI}/experiments/E0590-tcgen05-inline-sass-microbench'
R91 = f'{WIKI}/experiments/E0591-tcgen05-gap-closure'

d = json.loads(open(sys.argv[1]).read())
res = d.get('result', d)
if isinstance(res, str): res = json.loads(res)
F = {x['key']: (x.get('checked') or x.get('draft')) for x in res if x}
missing = [k for k in ('head', 'erratum', 'page_isa', 'page_perf', 'rates') if k not in F or not F[k]]
assert not missing, missing

# 1. E0591 README = head + sections A..H + still open
secs = []
for k in 'ABCDEFGH':
    s = json.load(open(f'{SP}/wf/e0591_sec_{k}.json'))
    md = (s.get('checked') or s['draft'])['section_md'].strip()
    secs.append(md)
head = F['head']['md'].strip()
still = (F['head']['notes'] or [''])[0].strip()
if not still.startswith('## '): still = '## 9. Still open\n\n' + still
readme = head + '\n\n' + '\n\n'.join(secs) + '\n\n' + still + '\n'
open(f'{R91}/README.md', 'w').write(readme)
print('E0591 README', len(readme), 'chars,', readme.count('\n'), 'lines')

# 2. E0590: banner directly under the H1 (pure insertion) + erratum appended at the end
er = F['erratum']['md'].strip()
banner = (F['erratum']['notes'] or [''])[0].strip()
src = open(f'{R90}/README.md').read()
if '## ERRATUM 2026-10-13' not in src:
    lines = src.split('\n')
    assert lines[0].startswith('# E0590'), lines[0][:80]
    new = '\n'.join([lines[0], '', banner] + lines[1:]).rstrip('\n') + '\n\n' + er + '\n'
    old_lines = src.split('\n'); new_lines = new.split('\n')
    it = iter(new_lines)
    assert all(any(l == m for m in it) for l in old_lines), 'not a pure insertion'
    open(f'{R90}/README.md', 'w').write(new)
    print('E0590 README: banner + erratum appended,', len(er), 'chars')

# 3. wiki pages
for k, page in (('page_isa', 'tcgen05-sass-isa.md'), ('page_perf', 'tcgen05-and-hmma-b200.md')):
    md = F[k]['md'].rstrip('\n') + '\n'
    old = open(f'{WIKI}/{page}').read()
    open(f'{WIKI}/{page}', 'w').write(md)
    print(page, len(old), '->', len(md))

# 4. rates.json + producer
for f in ('rates.json', 'build_rates.py'):
    p = f'{SP}/final/e0591/{f}'
    if os.path.exists(p): shutil.copy2(p, f'{R91}/{f}')
print('rates report:', F['rates']['md'][:600])
json.dump({k: F[k].get('notes') for k in F}, open(f'{SP}/final/e0591/final_notes.json', 'w'), indent=1)
