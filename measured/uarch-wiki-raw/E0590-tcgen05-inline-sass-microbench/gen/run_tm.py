import sys, json, statistics; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *
from gen_tm import combos, kid, SHAPES, ncols
name = sys.argv[1]; shapes = sys.argv[2].split(',')
P = json.load(open(name + '.patches.json'))['all']
cub = None
sel = [c for c in combos() if c[0] in shapes]
items, keys = [], []
for sh, n, pk in sel:
    f = 'tm_' + kid(sh, n, pk)
    if cub is None: cub = get_patched_cubin(name, f, P['patch_id'], P['sha'])[0]
    for nw in (4, 8, 16):
        if ncols(sh, n, pk) > 512 // max(1, nw // 4): continue   # op wider than the warp group's column budget
        prm = [0] * 32
        it = {'cubins': [cub], 'func_names': [f], 'n': 1,
              'plan': {'steps': [{'kernel': 0, 'grid': [148, 1, 1], 'block': [32 * nw, 1, 1], 'smem': 0,
                                  'params': [{'ptr': 'output', 'idx': 0}, {'ptr': 'output', 'idx': 1}, {'scalar': 'uint32', 'value': 8}],
                                  'clear_outputs': False}]},
              'outputs': [{'spec': 'uint32;n=%d' % (148 * nw * 64), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
                          {'spec': 'uint32;n=32', 'seed': seed_u32(prm), 'role': 'input', 'return': {'mode': 'none'}}],
              'eval_timeout_s': 10.0}
        items.append(it); keys.append((sh, n, pk, nw))
rows = []
for b0 in range(0, len(items), 24):
    for attempt in range(4):
        r = run_batch(items[b0:b0 + 24], label='tm')
        if r.get('results'): break
        sys.stderr.write('[tm] batch %d failed (attempt %d): %s\n' % (b0, attempt, json.dumps(r)[:600]))
    if not r.get('results'):
        for key in keys[b0:b0 + 24]:
            sh, n, pk, nw = key; rows.append(dict(shape=sh, num=n, pack=pk, nw=nw, error='batch failed: ' + json.dumps(r)[:150]))
    for key, res in zip(keys[b0:b0 + 24], r.get('results', [])):
        sh, n, pk, nw = key
        if not res.get('ok'): rows.append(dict(shape=sh, num=n, pack=pk, nw=nw, error=str(res.get('error'))[:150])); continue
        w = u32s(fetch(res['outputs'][0]))
        per = {b: [] for b in range(6)}
        for cta in range(148):
            for wp in range(nw):
                O = w[(cta * nw + wp) * 64:(cta * nw + wp) * 64 + 64]
                for rep in range(1, 8):
                    for b in range(6): per[b].append(O[rep * 8 + b])
        med = {b: statistics.median(per[b]) for b in range(6)}
        bpo = SHAPES[sh][2] * n
        ld_cy = (med[2] - med[1]) / 4; st_cy = (med[5] - med[4]) / 4
        rows.append(dict(shape=sh, num=n, pack=pk, nw=nw, bytes_per_op=bpo, tmem_cols=ncols(sh, n, pk), tmem_bytes_per_op=ncols(sh, n, pk) * 4 * (32 if sh == '32x32b' else 16), ld_lat=med[0], ld4=med[1], ld8=med[2], st_lat=med[3], st4=med[4], st8=med[5],
                         ld_cy_per_op=ld_cy, st_cy_per_op=st_cy,
                         ld_B_per_cy_SM=nw * bpo / ld_cy if ld_cy > 0 else None, st_B_per_cy_SM=nw * bpo / st_cy if st_cy > 0 else None,
                         ld_lat_p10_p90=(sorted(per[0])[len(per[0]) // 10], sorted(per[0])[9 * len(per[0]) // 10])))
json.dump(rows, open(f'res_tm_{"_".join(shapes)}{sys.argv[3] if len(sys.argv) > 3 else ""}.json', 'w'), indent=1)
for o in rows:
    if 'error' in o: print(o); continue
    print(f"{o['shape']:9s} x{o['num']:<3d}{' pk' if o['pack'] else '   '} nw={o['nw']:2d} B/op={o['bytes_per_op']:6d} | LD lat {o['ld_lat']:6.0f} {o['ld_lat_p10_p90']} cy/op {o['ld_cy_per_op']:7.2f} -> {o['ld_B_per_cy_SM'] or 0:7.1f} B/cy/SM | ST lat {o['st_lat']:6.0f} cy/op {o['st_cy_per_op']:7.2f} -> {o['st_B_per_cy_SM'] or 0:7.1f} B/cy/SM")
