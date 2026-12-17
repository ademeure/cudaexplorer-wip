"""semrun: build images + cfgs for the sem_<form> instrument, run them, return D dumps."""
import sys, json, base64, zlib, struct
import numpy as np
sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *
from cfglib import *
from semlib import *
P = json.load(open('tc5_sem.patches.json'))['all']
_CUB = {}
def cubin():
    if 'c' not in _CUB:
        _CUB['c'] = get_patched_cubin('tc5_sem', 'sem_h_ss', P['patch_id'], P['sha'])[0]
    return _CUB['c']
SIMG_W = 96 * 1024 // 4
TIMG_W = 128 * 256

class Img:
    def __init__(self):
        self.s = bytearray(96 * 1024)
        self.t = np.zeros((128, 256), dtype=np.uint32)   # TMEM columns 256..511

def sem_item(form, cfgs, imgs, timeout=3.0, grid=1):
    """cfgs: list of 16-word rows (word 15 = image index), imgs: list of Img."""
    flat = [w for r in cfgs for w in r]
    simg = b''.join(bytes(im.s) for im in imgs)
    timg = b''.join(im.t.astype('<u4').tobytes() for im in imgs)
    def seedb(b): return {'data_b64': base64.b64encode(zlib.compress(b)).decode(), 'encoding': 'zlib+b64'}
    outs = [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(cfgs) * 128 * 256), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'volume'}},
            {'spec': 'uint32;n=%d' % (3 * len(cfgs)), 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full'}},
            {'spec': 'uint32;n=%d' % (len(simg) // 4), 'seed': seedb(simg), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % (len(timg) // 4), 'seed': seedb(timg), 'role': 'input', 'return': {'mode': 'none'}}]
    params = [{'ptr': 'output', 'idx': 0}, {'scalar': 'uint32', 'value': len(cfgs)}, {'ptr': 'output', 'idx': 1},
              {'ptr': 'output', 'idx': 2}, {'ptr': 'output', 'idx': 3}, {'ptr': 'output', 'idx': 4}]
    return {'cubins': [cubin()], 'func_names': ['sem_' + form], 'n': 1,
            'plan': {'steps': [{'kernel': 0, 'grid': [grid, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                                'params': params, 'clear_outputs': False}]},
            'outputs': outs, 'eval_timeout_s': timeout}

def sem_cfg(idesc, a_off=0, a_desc=(0, 0), b_off=48 * 1024, b_desc=(0, 0), d_rel=0, a_tmem_rel=256, sfa_rel=384,
            sfb_rel=448, meta_rel=0xffffffff, nmma=1, ncols=256, sentinel=0x7fc0dead, img=0):
    return [idesc & 0xffffffff, a_off, a_desc[0], a_desc[1], b_off, b_desc[0], b_desc[1], d_rel, a_tmem_rel,
            sfa_rel, sfb_rel, meta_rel & 0xffffffff, nmma, ncols, sentinel, img]

def run_items(items, label='sem'):
    r = run_batch(items, label=label)
    outs = []
    for res in r.get('results', []):
        if not res.get('ok') or not res.get('outputs'):
            outs.append(('ERR', str(res.get('error'))[:200], None)); continue
        D = np.array(u32s(fetch(res['outputs'][1])), dtype=np.uint32)
        T = u32s(fetch(res['outputs'][2]))
        outs.append(('ok', D.reshape(-1, 128, 256), T))
    return outs, r
