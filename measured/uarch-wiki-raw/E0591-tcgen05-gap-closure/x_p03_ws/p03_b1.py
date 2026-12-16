"""batch 1 of p03_ws: hws_ss (bf16 SS .ws) at M32/64/128 x the 20 untried N (one risky cell per item, with an in-launch
N=64 control row first and salvage on_error), speculative B_KEEP ladder step (mm2_hws_ss_bkeep) on M32/M64 items, 3 extra
risky cells of other forms, and one all-legal controls item (8 steps: 6 timing kernels at N64/128/256 x M32/64/128, a gate
negative control, mm2 bkeep + plain at the 9 legal shapes).
usage: python3 p03_b1.py dry|run   (cwd = this package dir)"""
import sys, json, os, struct, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p03lib import *

mode = sys.argv[1] if len(sys.argv) > 1 else 'dry'
TAG = 'b1'
items, plan_meta = [], []   # plan_meta[i] = list of steps: (kind 'mma'|'mm2', metas, rows)

# ---- item 0: controls (all shapes known legal in E0589)
steps, smeta = [], []
for form in ('hws_ss', 'hws_ts', 'qws_ss', 'iws_ss', 'qws_ts', 'iws_ts'):
    metas, rows, fills = [], [], None
    for M in (32, 64, 128):
        for N in (64, 128, 256):
            fl, meta, row = ws_cell(form, M, N); fills = fl
            meta['grp'] = 'ctl'; metas.append(meta); rows.append(row)
    if form == 'hws_ss':   # gate negative control: wrong expect (15 instead of 16 per MMA) must give bad > 0
        fl, meta, row = ws_cell(form, 64, 128); row = list(row); row[12] = f32bits(15.0)
        meta['grp'] = 'gate_neg'; metas.append(meta); rows.append(row)
    steps.append((FORM_ART[form], 'mma_' + form, rows, list(fills), 64, 256)); smeta.append(('mma', metas, rows))
for mod in ('bkeep', 'plain'):
    metas, rows = [], []
    for M in (32, 64, 128):
        for N in (64, 128, 256):
            metas.append(dict(form='hws_ss', kind='bf16', mod=mod, M=M, N=N, grp='ctl_mm2')); rows.append(mm2_row(M, N))
    steps.append(('tc5_mm2', 'mm2_hws_ss_' + mod, rows, list(BF), 256, 4)); smeta.append(('mm2', metas, rows))
it, offs = build_item_packed(steps, timeout=20.0, ret='volume')
items.append(it); plan_meta.append(dict(name='controls', steps=smeta, packed=True, offs=offs))

# ---- risky items
def risky(form, M, N, bkeep):
    fl, m0, r0 = ws_cell(form, M, 64); m0['grp'] = 'inlaunch_ctl'
    fl, m1, r1 = ws_cell(form, M, N); m1['grp'] = 'untried'
    steps = [(FORM_ART[form], 'mma_' + form, [r0, r1], list(fl), 64, 256)]
    smeta = [('mma', [m0, m1], [r0, r1])]
    if bkeep:
        mm = [dict(form='hws_ss', kind='bf16', mod='bkeep', M=M, N=64, grp='inlaunch_ctl_bkeep'),
              dict(form='hws_ss', kind='bf16', mod='bkeep', M=M, N=N, grp='untried_bkeep')]
        rr = [mm2_row(M, 64), mm2_row(M, N)]
        steps.append(('tc5_mm2', 'mm2_hws_ss_bkeep', rr, list(BF), 256, 4)); smeta.append(('mm2', mm, rr))
    items.append(build_item(steps, timeout=4.0, ret='full')); plan_meta.append(dict(name=f'{form}_M{M}_N{N}', form=form, M=M, N=N, steps=smeta))

for M in (32, 64, 128):
    for N in UNTRIED:
        risky('hws_ss', M, N, bkeep=(M in (32, 64)))
for form, M, N in (('hws_ts', 64, 8), ('qws_ss', 32, 48), ('iws_ss', 128, 24), ('qws_ts', 64, 8)):
    risky(form, M, N, bkeep=False)

# ---- CPU validation
def check_row(meta, row):
    idesc = row[0]
    N = ((idesc >> 17) & 0x3f) << 3; M = ((idesc >> 24) & 0x1f) << 4
    assert (M, N) == (meta['M'], meta['N']), (meta, M, N)
    if 'mod' in meta: return
    flags = row[14]; cc = (flags >> 16) & 0xff
    want_cc = (N * M // 128 - 1) if M < 128 else N - 1
    assert cc == want_cc, (meta, cc, want_cc)
    cols = {32: N // 4, 64: N // 2, 128: N}[M]
    assert cc < cols <= 256
    kind = meta['kind']
    if kind == 's8': assert row[12] == 32 and flags & 1
    else:
        e = struct.unpack('<f', struct.pack('<I', row[12]))[0]
        assert e == (15.0 if meta.get('grp') == 'gate_neg' else {'bf16': 16.0, 'e4m3': 32.0}[kind]), (meta, e)
    assert not (flags & 4)   # .ws: full-lane gate
for pm in plan_meta:
    for k, metas, rows in pm['steps']:
        for m, r in zip(metas, rows): check_row(m, r)
# probe batch b0 = items 0 (controls) and 1 (hws_ss M32 N8 + bkeep step); main batch b1 = the rest
# b0 (probe, 23:40) ran items 0..1 of the first version: controls (refused: 24 buffers > 16) and hws_ss M32 N8.
# b1 = the packed controls item + every risky item except hws_ss M32 N8 (done in b0)
keep = [i for i, pm in enumerate(plan_meta) if pm['name'] != 'hws_ss_M32_N8']
items = [items[i] for i in keep]; plan_meta = [plan_meta[i] for i in keep]
SPLIT = {'run': (0, len(items))}
assert len(items) <= 64, len(items)
sz = len(json.dumps(items))
nr = sum(1 for pm in plan_meta if pm['name'] != 'controls')
print(f'items {len(items)} (risky {nr}), payload {sz/1e6:.2f} MB, cells', sum(len(s[1]) for pm in plan_meta for s in pm['steps']), file=sys.stderr)
json.dump(dict(plan_meta=plan_meta, refs=REFS), open(f'plan_{TAG}.json', 'w'), indent=0)
if mode not in ('run', 'probe'): sys.exit(0)

a, b = SPLIT[mode]; TAG = 'b0' if mode == 'probe' else 'b1'
json.dump(dict(item_range=[a, b]), open(f'range_{TAG}.json', 'w'))
print('GPU spent before', gpu_spent(), 'submitting items', a, b, file=sys.stderr)
t0 = time.time()
import myrun; raw = myrun.run(items[a:b], label="p03_" + TAG)
inline_salvage(raw)
json.dump(raw, open(f'raw/raw_{TAG}.json', 'w'))
print('batch wall', time.time() - t0, 'modal_wait_s', raw.get('modal_wait_s'), 'GPU spent after', gpu_spent(), file=sys.stderr)
if 'results' not in raw:
    print('BATCH FAILED', json.dumps(raw)[:800], file=sys.stderr); sys.exit(1)
