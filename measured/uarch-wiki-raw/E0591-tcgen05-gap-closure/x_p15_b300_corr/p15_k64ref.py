"""p15_k64ref.py: same-day K=64 reference for the cta_group::2 K=96 single-MMA latency deltas (C1), ONE item with 4 plan steps
(cg2b_o4_ss, cg2b_o2_ss, cg2b_o4_ts, cg2b_o2_ts on tc5x_p15_b300_corr_1), K=64 M=256: SS N 64/128/256, TS N 16/32/48/64/128/256.
Usage: python3 p15_k64ref.py build   (CPU only: writes items_k64ref.pkl)  |  submit  |  anal"""
import sys, json, pickle, base64, struct
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import seed_u32, run_batch, gpu_spent, fetch, u32s
import cg2blib as CB
from kinds import KINDS
mode = sys.argv[1]
if mode == 'build':
    cub = base64.b64encode(open('tc5x_p15_b300_corr_1_patched.cubin', 'rb').read()).decode()
    steps = []
    for kind in ('nvf4', 'mxf4'):
        steps.append([CB.cell(kind, 256, N, tag='k64ref') for N in (64, 128, 256)])
    for kind in ('nvf4', 'mxf4'):
        steps.append([CB.cell(kind, 256, N, ts=True, tag='k64ref') for N in (64, 128, 256, 48, 32, 16)])
    fnames, outs, plan, metas = [], [], [], []
    for cells in steps:
        form, fills = cells[0][0], cells[0][1]; assert all(c[0] == form and c[1] == fills for c in cells)
        fnames.append('cg2b_' + form); o0 = len(outs); n = len(cells)
        words = [w for c in cells for w in c[3]]
        outs += [{'spec': 'uint32;n=%d' % len(words), 'seed': seed_u32(words), 'role': 'input', 'return': {'mode': 'none'}},
                 {'spec': 'uint32;n=%d' % (256 * n * CB.NCL), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                 {'spec': 'uint32;n=%d' % (128 * n * CB.NCL), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
        params = [{'ptr': 'output', 'idx': o0}, {'scalar': 'uint32', 'value': n}, {'ptr': 'output', 'idx': o0 + 1},
                  {'ptr': 'output', 'idx': o0 + 2}] + [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in fills]
        plan.append({'kernel': len(fnames) - 1, 'grid': [148, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params, 'clear_outputs': False})
        metas.append([(c[2], c[3]) for c in cells])
    it = {'cubins': [cub] * len(fnames), 'func_names': fnames, 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': 20.0}
    for cells in metas:
        for m, row in cells: assert struct.unpack('<f', struct.pack('<I', row[12]))[0] == 64.0 and row[16] == m['N'] and (row[0] >> 31) == 0
    pickle.dump(dict(item=it, metas=metas), open('items_k64ref.pkl', 'wb'))
    print('steps', len(plan), 'cells', sum(len(c) for c in metas), 'item MB %.2f' % (len(json.dumps(it)) / 1e6))
elif mode == 'submit':
    P = pickle.load(open('items_k64ref.pkl', 'rb'))
    raw = run_batch([P['item']], gpu_type='B300', label='p15_k64ref')
    json.dump(raw, open('raw/p15_k64ref_0.json', 'w'))
    print('modal_wait_s', raw.get('modal_wait_s'), 'package gpu_spent %.1f' % gpu_spent(), 'ok', [(r.get('ok'), str(r.get('error'))[:200]) for r in raw.get('results') or []])
else:
    P = pickle.load(open('items_k64ref.pkl', 'rb')); raw = json.load(open('raw/p15_k64ref_0.json'))
    r = raw['results'][0]; out = []
    for si, cells in enumerate(P['metas']):
        if not r.get('ok') or not r.get('outputs'):
            for m, _ in cells: o = dict(m); o['error'] = str(r.get('error'))[:300]; out.append(o)
            continue
        rw = u32s(fetch(r['outputs'][3 * si + 1])); dw = u32s(fetch(r['outputs'][3 * si + 2]))
        Dd = CB.decode(rw, dw, len(cells))
        for i, (m, row) in enumerate(cells):
            o = CB.summarise_cell(m, Dd[i]); o.pop('per_cluster', None); o['gpu'] = (r.get('gpu') or {}).get('device_name'); out.append(o)
            print(f"{o['form']:12s} {o['kind']} K64 M256 N{o['N']:3d} cy {o['cy']:.3f} [{o['cy_min']:.2f},{o['cy_max']:.2f}] rungs {o['rung_done_med']} short {o['short_done_med']} "
                  f"r1 {[round(x) for x in o['short_done_r1_med']]} gate v{o['bad_val_r0']}/{o['bad_val_r1']} s{o['bad_sent_r0']}/{o['bad_sent_r1']} nmma_ok {o['nmma_ok']}")
    json.dump(dict(raw='raw/p15_k64ref_0.json', cells=out), open('res_c1_k64ref.json', 'w'), indent=1, default=str)
