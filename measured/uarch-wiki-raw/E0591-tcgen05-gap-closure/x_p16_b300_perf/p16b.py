"""p16b.py (third-board repeat: TMEM 32x32b x1/x32 nw4/8/16 x3 + clock, ONE item, two cubins) -- derived from p16.py.\n <plan|run> <B300|B200> [label] : package p16_b300_perf (E0590), every GPU cell of the package in ONE batch per GPU.
Multi-step items: each plan step = one launch (one kernel, one cfg list, its own outputs); steps of an item share one worker session.
Step types: 'tcmma' (gen_mma harness: tc5x_b300_2 on B300, tc5_mma_all on B200), 'mm2' (collector / multi-issuer ladders, tc5x_b300_8),
'clk' (clk.cu: SR_CLOCK vs globaltimer, tc5x_p16_b300_perf_1/_2), 'tm' (gen_tm 32x32b TMEM LD/ST, tc5x_b300_4 / tc5_tm3).
plan: builds and validates every item on CPU, writes plan_<gpu>.json (cells, expected values, sizes). run: submits, saves raw_<label>.json,
decodes into res_<label>.json."""
import sys, json, os, time, statistics, struct, base64, hashlib
MCP = '<scratch>/mcp'
sys.path.insert(0, MCP); sys.path.insert(0, '.')
from kbrun import *
from cfglib import *
from kinds import KINDS, cell
from sweep import summarise, lsq
from k103 import get_patched_cubin_gt

MODE, GPU = sys.argv[1], sys.argv[2]
LABEL = sys.argv[3] if len(sys.argv) > 3 else f'p16_{GPU}'
G = 148

# ---------------------------------------------------------------- cubins
def cub_patched(name, func, pj, gt):
    P = json.load(open(pj))['all']
    cache = f'cub_{name}.b64'
    if os.path.exists(cache):
        c = open(cache).read(); sha = hashlib.sha256(base64.b64decode(c)).hexdigest()
        assert sha == P['sha'], (name, sha)
        return c, sha
    c, sha = get_patched_cubin_gt(name, func, P['patch_id'], P['sha'], gpu_type=gt)
    open(cache, 'w').write(c)
    return c, sha
def cub_file(fn):
    raw = open(fn, 'rb').read(); return base64.b64encode(raw).decode(), hashlib.sha256(raw).hexdigest()


G = 148
def mitem(cub, steps, timeout=20.0):
    # cub: dict name -> cubin b64; each step names its cubin in s['cub']
    """<= 32 outputs per item: every step's buffers are packed into 3 outputs (inputs, res, dump), addressed with byte offsets."""
    funcs, plan = [], []
    inw, resn, dumpn = [], 0, 0
    for s in steps:
        key = (s['cub'], s['func'])
        if key not in funcs: funcs.append(key)
        k = funcs.index(key)
        t = s['type']
        if t in ('tcmma', 'mm2'):
            words = [w for _, r in s['cells'] for w in r]; n = len(s['cells'])
            rw = 64 * n * G if t == 'tcmma' else 256 * n * G
            dw = 256 * n if t == 'tcmma' else 4 * n
            ioff = 4 * len(inw); inw += words
            s['res_off'], s['res_words'], s['dump_off'], s['dump_words'] = 4 * resn, rw, 4 * dumpn, dw
            resn += rw; dumpn += dw
            params = [{'ptr': 'output', 'idx': 0, 'offset': ioff}, {'scalar': 'uint32', 'value': n},
                      {'ptr': 'output', 'idx': 1, 'offset': s['res_off']}, {'ptr': 'output', 'idx': 2, 'offset': s['dump_off']}] + \
                     [{'scalar': 'uint32', 'value': x & 0xffffffff} for x in s['fills']]
            grid, block, smem = G, 128, 98304
        elif t == 'clk':
            prm = s['prm'] + [0] * (8 - len(s['prm']))
            ioff = 4 * len(inw); inw += prm
            s['res_off'], s['res_words'] = 4 * resn, 64 * G; resn += 64 * G
            params = [{'ptr': 'output', 'idx': 1, 'offset': s['res_off']}, {'ptr': 'output', 'idx': 0, 'offset': ioff}]
            grid, block, smem = G, 128, 98304
        elif t == 'tm':
            nw = s['nw']
            ioff = 4 * len(inw); inw += [0] * 32
            s['res_off'], s['res_words'] = 4 * resn, G * nw * 64; resn += G * nw * 64
            params = [{'ptr': 'output', 'idx': 1, 'offset': s['res_off']}, {'ptr': 'output', 'idx': 0, 'offset': ioff}, {'scalar': 'uint32', 'value': 8}]
            grid, block, smem = G, 32 * nw, 0
        assert all(p.get('offset', 0) % 16 == 0 for p in params), (s.get('tag'), params)
        plan.append({'kernel': k, 'grid': [grid, 1, 1], 'block': [block, 1, 1], 'smem': smem, 'params': params, 'clear_outputs': False})
    outs = [{'spec': 'uint32;n=%d' % len(inw), 'seed': seed_u32(inw), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % max(resn, 4), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % max(dumpn, 4), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}}]
    # func_names must match cubins one-to-one: the same cubin is listed once per kernel entry
    return {'cubins': [cub[c] for c, _ in funcs], 'func_names': [f for _, f in funcs], 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}


assert GPU == 'B300'
tmc, tmsha = cub_patched('tc5x_b300_4', 'tm_32x32b_x32', 'tc5x_b300_4.patches.json', 'B300')
ck, cksha = cub_file('tc5x_p16_b300_perf_1.cubin')
IDESC_BF16_256 = idesc_dense(128, 256, 1, 1, 1)
steps = [dict(type='clk', cub='clk', func='clkmma', tag=f'clk_{nm}', prm=[mode, 200000, 10, IDESC_BF16_256, 32, 255])
         for nm, mode in (('idle0', 0), ('mma', 1), ('idle1', 0))]
for rep in range(3):
    for n in (1, 32):
        for nw in (4, 8, 16):
            steps.append(dict(type='tm', cub='tm', func=f'tm_32x32b_x{n}', nw=nw, num=n, rep=rep, tag=f'tm_x{n}_nw{nw}_r{rep}'))
it = mitem({'clk': ck, 'tm': tmc}, steps, 20.0)
print('funcs', it['func_names'], 'steps', len(it['plan']['steps']), 'MB', len(json.dumps(it)) / 1e6, file=sys.stderr)
# plan json in the p16 format (dec16.py reads items[].steps); the clk and tm steps are split into two pseudo-items over the same result
P = dict(gpu=GPU, shas=dict(tm=tmsha, clk=cksha), items=[dict(item='clktm', timeout=20.0, steps=steps)])
json.dump(P, open(f'plan_{LABEL}.json', 'w'), indent=1, default=str)
if MODE == 'plan': sys.exit(0)
raw = run_batch([it], gpu_type=GPU, label=LABEL)
json.dump(raw, open(f'raw_{LABEL}.json', 'w'))
print('saved', f'raw_{LABEL}.json', 'gpu spent', gpu_spent(), file=sys.stderr)
