"""p1lib: images, cfgs and item builders for the binary-edited tc5_sem cubin experiments (scale imm / ASHIFT)."""
import sys, json, base64, zlib, struct, os, pickle
import numpy as np
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, '<scratch>/tc5/x_scaled')
from kbrun import *
from cfglib import *
from semlib import *
from kinds import ONE, KINDS
from variants import variant, kernels, disasm_mma

SENT = 0x7fc0dead
LO, HI = sdesc(128, 256)
class Img:
    def __init__(self):
        self.s = bytearray(96 * 1024)
        self.t = np.zeros((128, 256), dtype=np.uint32)

SFPAT = {'mxf8': 0x7f7f7f7f, 'mxf4': 0x7f7f7f7f, 'nvf4': 0x38383838}
PAT = {'bf16': ONE['bf16'], 'f16': ONE['f16'], 'tf32': ONE['tf32'], 'e4m3': ONE['e4m3'], 's8': ONE['i8'], 'u8': ONE['i8'],
       'mxf8': ONE['e4m3'], 'mxf4': ONE['e2m1x4'], 'nvf4': ONE['e2m1x4'], 'zero': 0}
def ones_img(kind):
    img = Img(); p = PAT[kind]
    img.s[:] = struct.pack('<I', p) * (96 * 1024 // 4)
    img.t[:, :128] = p
    img.t[:, 128:] = SFPAT.get(kind, 0x7f7f7f7f)
    return img

def bf(x): return pack_elems(np.vectorize(bf16_code)(x).astype(np.int64), 16)
def tf(x): return pack_elems(np.vectorize(tf32_code)(x).astype(np.int64), 32)
def ts_bf16(img, A, lane_of=None):
    codes = np.vectorize(bf16_code)(A).astype(np.uint32)
    R, K = A.shape
    for m in range(R):
        ln = m if lane_of is None else lane_of[m]
        for c in range(K // 2): img.t[ln, c] = codes[m, 2 * c] | (codes[m, 2 * c + 1] << 16)
def ts_tf32(img, A, lane_of=None):
    codes = np.vectorize(tf32_code)(A).astype(np.uint32)
    for m in range(A.shape[0]):
        ln = m if lane_of is None else lane_of[m]
        img.t[ln, :A.shape[1]] = codes[m]

def rand_img(rng, K=16):
    A = rng.integers(-3, 4, size=(128, K)).astype(np.float32); B = rng.integers(-3, 4, size=(256, K)).astype(np.float32)
    img = Img(); place(img.s, 0, bf(A), 128, 256); place(img.s, 48 * 1024, bf(B), 128, 256); ts_bf16(img, A)
    img.t[:, 128:] = 0x7f7f7f7f
    return img, A, B

def cfg(idesc, nmma=1, ncols=64, sentinel=SENT, img=0, **kw):
    a = dict(a_off=0, a_desc=(LO, HI), b_off=48 * 1024, b_desc=(LO, HI), d_rel=0, a_tmem_rel=256, sfa_rel=384, sfb_rel=448,
             meta_rel=0xffffffff)
    a.update(kw)
    return [idesc & 0xffffffff, a['a_off'], a['a_desc'][0], a['a_desc'][1], a['b_off'], a['b_desc'][0], a['b_desc'][1],
            a['d_rel'], a['a_tmem_rel'], a['sfa_rel'], a['sfb_rel'], a['meta_rel'] & 0xffffffff, nmma, ncols, sentinel & 0xffffffff, img]

def sem_item_c(cub_b64, func, cfgs, imgs, timeout=3.0):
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
    it = {'cubins': [cub_b64], 'func_names': [func], 'n': 1,
          'plan': {'steps': [{'kernel': 0, 'grid': [1, 1, 1], 'block': [128, 1, 1], 'smem': 98304,
                              'params': params, 'clear_outputs': False}]},
          'outputs': outs, 'eval_timeout_s': timeout}
    return it

def run_sem(items, metas, tag, chunk=40):
    """items with metas (list of per-cfg dicts). Returns list of (status, D[ncfg,128,256] or err, T). Saves raw json + npz."""
    res = []
    for b0 in range(0, len(items), chunk):
        r = run_batch(items[b0:b0 + chunk], label=tag)
        json.dump({k: v for k, v in r.items() if k != 'results'} | {'results': [{k: v for k, v in x.items() if k != 'outputs'} for x in r.get('results', [])]},
                  open(f'raw/{tag}_{b0}.json', 'w'), indent=0, default=str)
        rr = r.get('results', [])
        if len(rr) < len(items[b0:b0 + chunk]): rr = rr + [{'ok': False, 'error': 'missing result: ' + json.dumps(r)[:300]}] * (len(items[b0:b0 + chunk]) - len(rr))
        for x in rr:
            if not x.get('ok') or not x.get('outputs'):
                res.append(('ERR', str(x.get('error'))[:400] + ' | ' + str(x.get('error_envelope'))[:600], None)); continue
            ncfg = len(metas[len(res)])
            D = np.array(u32s(fetch(x['outputs'][1])), dtype=np.uint32).reshape(ncfg, 128, 256)
            T = u32s(fetch(x['outputs'][2]))
            res.append(('ok', D, T))
    open(f'raw/{tag}_outs.pkl.z', 'wb').write(zlib.compress(pickle.dumps(res), 6))
    return res
