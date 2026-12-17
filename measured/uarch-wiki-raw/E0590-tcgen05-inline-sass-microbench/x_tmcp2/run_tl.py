"""run_tl.py [kernels] : TMEM LD/ST ladders under selectable active-warp sets (artifact tc5x_tmcp2_1).
One item per kernel, one plan step per warp configuration. Saves raw_tl<tag>.json (run_batch return, outputs inlined) and
res_tl<tag>.json (per kernel x config: per-rung medians of per-warp elapsed and of the SM window, slopes over rungs n=4..32)."""
import sys, json, statistics
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import *
from gen_t2 import TSH
ART = 'tc5x_tmcp2_1'
GRID = 16
CONFIGS = [  # name, block warps, active mask
    ('nw1', 4, 0x1), ('nw2_diffSP', 4, 0x3), ('nw2_sameSP', 8, 0x11), ('nw3_sameSP', 16, 0x111), ('nw4_1perSP', 4, 0xf),
    ('nw4_sameSP', 16, 0x1111), ('nw8_2perSP', 8, 0xff), ('nw16_4perSP', 16, 0xffff)]
LAD = [1, 2, 4, 8, 16, 32]
BLKN = ['empty', 'consume'] + [f'ld{n}' for n in LAD] + [f'st{n}' for n in LAD]

def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - s * mx; r = max(abs(y - (a + s * x)) for x, y in zip(xs, ys))
    return s, a, r

def items_for(kernels, cub):
    items = []
    for k in kernels:
        steps, outs = [], [{'spec': 'uint32;n=%d' % (len(CONFIGS) * GRID * 16 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
        for si, (nm, B, mask) in enumerate(CONFIGS):
            prm = [0] * 96; prm[32] = mask
            for w in range(16): prm[64 + w] = (w // 4) * 128
            outs.append({'spec': 'uint32;n=96', 'seed': seed_u32(prm), 'role': 'input', 'return': {'mode': 'none'}})
            steps.append({'kernel': 0, 'grid': [GRID, 1, 1], 'block': [32 * B, 1, 1], 'smem': 0,
                          'params': [{'ptr': 'output', 'idx': 0}, {'ptr': 'output', 'idx': 1 + si}, {'scalar': 'uint32', 'value': si}],
                          'clear_outputs': False})
        items.append({'cubins': [cub], 'func_names': ['tl_' + k], 'n': 1, 'plan': {'steps': steps}, 'outputs': outs, 'eval_timeout_s': 20.0})
    return items

def analyse(k, w):
    spec = TSH[k]; suf, n, pk, regs, cols, kk = spec
    U = cols  # 32x32b column units per op: s32 xN -> N, d64 -> 2N, d256 -> 8N (16N cost units per the U law), see notes
    out = []
    for si, (nm, B, mask) in enumerate(CONFIGS):
        act = [wp for wp in range(16) if (mask >> wp) & 1]
        per_blk, win_blk = {}, {}
        for b in range(14):
            el, win = [], []
            for cta in range(GRID):
                for rep in range(1, 8):
                    t0s, t1s = [], []
                    for wp in act:
                        O = (si * GRID + cta) * 16 * 256 + wp * 256
                        t0, t1 = w[O + (b * 8 + rep) * 2], w[O + (b * 8 + rep) * 2 + 1]
                        el.append((t1 - t0) & 0xffffffff); t0s.append(t0); t1s.append(t1)
                    win.append((max(t1s) - min(t0s)) & 0xffffffff)
            per_blk[BLKN[b]] = statistics.median(el); win_blk[BLKN[b]] = statistics.median(win)
            if b == 0: per_blk['empty_p10_p90'] = (sorted(el)[len(el) // 10], sorted(el)[9 * len(el) // 10])
        row = dict(kernel=k, config=nm, block_warps=B, mask=mask, nw=len(act), regs_per_op=regs, cols_per_op=cols, sets=kk,
                   ladder_ops=LAD, rung_elapsed_med={x: per_blk[x] for x in BLKN}, rung_window_med={x: win_blk[x] for x in BLKN},
                   empty_p10_p90=per_blk['empty_p10_p90'], samples_per_rung=GRID * 7 * len(act))
        for kind in ('ld', 'st'):
            xs = [4, 8, 16, 32]
            ys = [per_blk[f'{kind}{x}'] for x in xs]; s, a, r = lsq(xs, ys)
            yw = [win_blk[f'{kind}{x}'] for x in xs]; sw, aw, rw = lsq(xs, yw)
            row[f'{kind}_cy_per_op_warp'] = s; row[f'{kind}_icpt_warp'] = a; row[f'{kind}_resid_warp'] = r
            row[f'{kind}_cy_per_op_window'] = sw; row[f'{kind}_icpt_window'] = aw; row[f'{kind}_resid_window'] = rw
            row[f'{kind}_SM_cols_per_cy_window'] = len(act) * cols / sw if sw > 0 else None
            row[f'{kind}_SM_B_per_cy_window'] = len(act) * cols * 4 * (32 if suf == '' else 16) * (1 if not pk else 1) / sw if sw > 0 else None
            row[f'{kind}_slope_2pt_4_8_warp'] = (per_blk[f'{kind}8'] - per_blk[f'{kind}4']) / 4
        out.append(row)
    return out

if __name__ == '__main__':
    kernels = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] != 'all' else list(TSH)
    tag = sys.argv[2] if len(sys.argv) > 2 else ''
    if len(sys.argv) > 3: ART = sys.argv[3]
    P = json.load(open(ART + '.patches.json'))['all']
    cub, sha = get_patched_cubin(ART, 'tl_' + kernels[0], P['patch_id'], P['sha'])
    items = items_for(kernels, cub)
    from xrun import run_split
    raw = run_split(items, label='tl', chunk=6, par=2)
    json.dump(dict(artifact=ART, kernels=kernels, configs=CONFIGS, grid=GRID, cubin_sha=sha, patch=P, raw=raw), open(f'raw_tl{tag}.json', 'w'))
    rows = []
    for k, res in zip(kernels, raw['results']):
        if not res.get('ok') or not res.get('outputs'):
            rows.append(dict(kernel=k, error=str(res.get('error'))[:400])); print(rows[-1]); continue
        rows += analyse(k, u32s(fetch(res['outputs'][0])))
    json.dump(rows, open(f'res_tl{tag}.json', 'w'), indent=1)
    for o in rows:
        if 'error' in o: continue
        e = o['rung_elapsed_med']; wi = o['rung_window_med']
        print(f"{o['kernel']:14s} {o['config']:12s} empty {e['empty']:4.0f} cons {e['consume']:4.0f} | LD " +
              ' '.join(f"{e['ld%d' % x]:5.0f}" for x in LAD) + f" | slope/warp {o['ld_cy_per_op_warp']:6.3f} win {o['ld_cy_per_op_window']:6.3f} "
              f"SMcols/cy {o['ld_SM_cols_per_cy_window'] or 0:6.2f} || ST " + ' '.join(f"{e['st%d' % x]:5.0f}" for x in LAD) +
              f" | slope/warp {o['st_cy_per_op_warp']:6.3f} win {o['st_cy_per_op_window']:6.3f} SMcols/cy {o['st_SM_cols_per_cy_window'] or 0:6.2f}")
