"""sw_run.py <set> : run one cell set of the x_cg2b instrument; writes res_<set>.json and <set>.log, raw/<set>_*.json.
sets: grid (part 1), ctl (negative controls), odd (part 2), legal_* (part 3), conc (part 4)."""
import sys, json
sys.path.insert(0, '<scratch>/tc5/x_cg2b')
from cg2blib import *

which = sys.argv[1]
art = sys.argv[2] if len(sys.argv) > 2 else 'tc5x_cg2b_1'
P = json.load(open(f'{X}/{art}.patches.json'))['all']
first_func = {'tc5x_cg2b_1': 'cg2b_h_ss', 'tc5x_cg2b_2': 'cg2b_hws_ss', 'tc5x_cg2b_3': 'cg2b_h_ss', 'tc5x_cg2b_4': 'cg2b_q_ts'}[art]
cub = get_patched_cubin(art, first_func, P['patch_id'], P['sha'])[0]
NS = [16, 32, 48, 64, 96, 128, 192, 256]
cells, iso = [], []
if which == 'grid':
    for kind in ('bf16', 'e4m3', 's8', 'mxf8', 'mxf4', 'nvf4'):
        for M in (128, 256):
            for N in NS: cells.append(cell(kind, M, N))
    for kind in ('bf16', 'nvf4'):
        for M in (128, 256):
            for N in NS: cells.append(cell(kind, M, N, ts=True))
elif which == 'ctl':
    # negative controls: the gate must fail by a predictable count
    cells += [cell('bf16', 256, 64, expect=32.0, tag='ctl_expect_x2'),          # bad_val = 128*64 per rank per cluster
              cell('bf16', 128, 64, W=64, tag='ctl_W_eq_N'),                     # cols 32..63 hold sentinel -> bad_val = 128*32
              cell('bf16', 128, 64, W=16, tag='ctl_W_eq_N4'),                    # cols 16..31 hold values -> bad_sent = 128*16
              cell('bf16', 256, 64, sparse=False, W=64, tag='ctl_pos'),          # positive control
              cell('nvf4', 128, 128, expect=63.0, tag='ctl_nvf4_expect'),        # bad_val = 128*64
              cell('s8', 256, 32, expect=33, tag='ctl_s8_expect')]               # bad_val = 128*32
elif which == 'grid2':
    # complete N coverage (multiples of 16) for TS bf16/nvf4 and the other SS kinds near the law crossovers
    for kind in ('bf16', 'nvf4'):
        for M in (128, 256):
            for N in (80, 112, 144, 160, 176, 208, 224, 240): cells.append(cell(kind, M, N, ts=True, tag='grid2'))
    for kind in ('e4m3', 's8', 'mxf8', 'mxf4'):
        for M in (128, 256):
            for N in (80, 112): cells.append(cell(kind, M, N, tag='grid2'))
elif which == 'layout':
    # does the shared-memory layout (swizzle / SBO) change the law-missing rates? uniform fills -> D unchanged, gate stays valid
    from cfglib import sdesc
    V = {'none': None, 'sbo512': sdesc(128, 512), 'sw32': sdesc(16, 256, swizzle=6), 'sw64': sdesc(16, 512, swizzle=4), 'sw128': sdesc(16, 1024, swizzle=2)}
    for kind, M, N in (('bf16', 256, 96), ('nvf4', 256, 64), ('bf16', 256, 80), ('bf16', 128, 112), ('bf16', 128, 128), ('bf16', 256, 64), ('bf16', 128, 96), ('nvf4', 256, 80)):
        for v, d in V.items(): cells.append(cell(kind, M, N, desc=d, tag='layout_' + v))
elif which == 'legal_m64':
    for kind, ts, sp in (('bf16', False, False), ('bf16', True, False), ('nvf4', False, False), ('bf16', False, True), ('e4m3', False, False)):
        for N in (64, 128): iso.append(cell(kind, 64, N, ts=ts, sparse=sp, W=N // 2, tag='legal_m64'))
elif which == 'ts4':
    for kind in ('e4m3', 's8', 'mxf8', 'mxf4'):
        for M in (128, 256):
            for N in (16, 32, 64, 96, 128, 256): cells.append(cell(kind, M, N, ts=True, tag='ts4'))
elif which == 'odd':
    # odd-length ladders (single-MMA loop counts) and per-MMA stamps at different prefill depths
    for kind, M, N in (('bf16', 256, 96), ('mxf8', 256, 64), ('nvf4', 256, 64), ('bf16', 256, 64), ('bf16', 256, 128), ('e4m3', 256, 96),
                       ('bf16', 128, 96), ('h_ts', 128, 16)):
        ts = kind == 'h_ts'; k = 'bf16' if ts else kind
        for sh in ((96, 97, 98, 99), (100, 101, 102, 103), (25, 50, 100, 200), (31, 62, 124, 248)):
            for spre in (0, 2, 8):
                if sh != (96, 97, 98, 99) and spre != 2: continue
                cells.append(cell(k, M, N, ts=ts, short=sh, spre=spre, ladder=(2, 3, 5, 7), tag=f'odd_{sh[0]}_{spre}'))
elif which == 'legal_n':
    for kind in ('bf16', 'nvf4'):
        for M in (128, 256):
            for N in (40, 56, 80, 112, 144, 160, 176, 208, 224, 240): iso.append(cell(kind, M, N, tag='legal_n'))
elif which == 'legal_ts':
    for kind in ('bf16', 'nvf4'):
        for M in (128, 256):
            for N in (8, 24): iso.append(cell(kind, M, N, ts=True, tag='legal_ts'))
elif which == 'legal_kind':
    for kind in ('f16', 'tf32', 'e5m2', 'e2m3', 'e3m2', 'e2m1', 'u8'):
        for M in (128, 256):
            for N in (64, 256): iso.append(cell(kind, M, N, tag='legal_kind'))
elif which == 'legal_sp':
    for kind in ('bf16', 'e4m3', 's8', 'mxf8', 'nvf4', 'tf32'):
        for M in (128, 256):
            for N in (64, 256): iso.append(cell(kind, M, N, sparse=True, tag='legal_sp'))
    for M in (128, 256):
        for N in (64, 256): iso.append(cell('bf16', M, N, ts=True, sparse=True, tag='legal_sp_ts'))
elif which == 'legal_ws':
    for form in ('hws_ss', 'hws_ts'):
        for M in (32, 64, 128):
            for N in (64, 128, 256):
                iso.append(cell('bf16', M, N, form=form, W=N, skip_check=True, ts=form.endswith('ts'), tag='legal_ws'))
elif which == 'conc':
    for (M, N, N1) in ((256, 128, 128), (256, 64, 64), (128, 256, 128), (256, 16, 16), (128, 64, 64), (256, 32, 32)):
        for mode in (0, 1, 2):
            c = cell('bf16', M, N, mode=mode, N1=N1, d1=128, spre=0xff, short=(1, 1, 1, 1), tag=f'conc_m{mode}')
            (cells if mode == 0 else iso).append(c)
else:
    raise SystemExit('unknown set')
items, metas = make_items(cub, cells, per_item=8, timeout=20.0)
i2, m2 = make_items(cub, iso, isolate=True, timeout=5.0)
items += i2; metas += m2
print(which, 'items', len(items), 'cells', len(cells) + len(iso), file=sys.stderr)
pairs = run_items(items, metas, which)
summ = collect(pairs)
json.dump(dict(summ=summ, artifact=art, patch=P, set=which), open(f'{X}/res_{which}.json', 'w'), indent=1)
with open(f'{X}/{which}.log', 'w') as f:
    for o in summ:
        f.write(line(o) + '\n')
for o in summ: print(line(o))
