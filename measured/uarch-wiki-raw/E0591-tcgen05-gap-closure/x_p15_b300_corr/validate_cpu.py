"""validate_cpu.py: independent CPU re-derivation from the ITEM BYTES (seeds) of items.pkl: decode cfg rows, smem/TMEM images and
re-compute the FF expectations through the descriptor (LBO/SBO from the cfg words), check C1 cfg fields and C5 edited cubins."""
import sys, json, pickle, base64, zlib, struct, hashlib
import numpy as np
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
P = pickle.load(open('items.pkl', 'rb')); FF = pickle.load(open('ff_expect.pkl', 'rb'))
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
def seedwords(o):
    s = o['seed']
    if 'data_b64' in s: return np.frombuffer(zlib.decompress(base64.b64decode(s['data_b64'])), '<u4')
    raise ValueError(list(s))
def u32seed(o):
    s = o['seed']
    if 'data_b64' in s:
        b = base64.b64decode(s['data_b64']); b = zlib.decompress(b) if s.get('encoding', '').startswith('zlib') else b
        return np.frombuffer(b, '<u4')
    if 'values' in s: return np.array(s['values'], np.uint32)
    raise ValueError(json.dumps(s)[:200])
def rows_from_smem(sm, base, lo, hi, R, nbytes):
    lbo = ((lo >> 16) & 0x3fff) << 4; sbo = (hi & 0x3fff) << 4
    out = np.zeros((R, nbytes), np.uint8)
    for r in range(R):
        for kb in range(nbytes):
            out[r, kb] = sm[base + (r // 8) * sbo + (kb // 16) * lbo + (r % 8) * 16 + kb % 16]
    return out
def el(b):
    o = np.empty((b.shape[0], b.shape[1] * 2)); o[:, 0::2] = E2M1[b & 15]; o[:, 1::2] = E2M1[b >> 4]; return o
nff = 0; c1 = 0
for it, (sec, meta) in zip(P['items'], P['metas']):
    if sec == 'C3':
        cf = u32seed(it['outputs'][0]).reshape(-1, 16); simg = u32seed(it['outputs'][3]).view(np.uint8); timg = u32seed(it['outputs'][4]).reshape(-1, 128, 256)
        assert len(cf) == len(meta) == len(timg)
        for i, t in enumerate(meta):
            c = cf[i]; assert c[15] == i and c[13] == 256 and c[14] == 0x7fc0dead
            if t['exp'] != 'FF': continue
            sm = simg[i * 98304:(i + 1) * 98304]
            N, K, ts = t['N'], t['K'], t['ts']
            idesc = int(c[0]); assert ((idesc >> 17) & 0x3f) * 8 == N and ((idesc >> 24) & 0x1f) * 16 == 128 and (idesc >> 31) == (K == 96)
            B = rows_from_smem(sm, int(c[4]), int(c[5]), int(c[6]), N, 48)
            if ts:
                assert c[8] == 256 and c[1] == 0x80000000
                tw = timg[i][:, 0:12]
                A = np.stack([(tw >> (8 * b)) & 0xff for b in range(4)], -1).reshape(128, 48).astype(np.uint8)
            else:
                A = rows_from_smem(sm, int(c[1]) & 0x7fffffff, int(c[2]), int(c[3]), 128, 48)
            exp = (el(A)[:, :K] @ el(B)[:, :K].T).astype(np.float32)
            assert np.array_equal(exp, FF[t['name']]['exp']), t['name']
            sf = timg[i][:, 128:256]; assert len(np.unique(sf)) == 1, t['name']
            nff += 1
    elif sec == 'C1':
        cf = u32seed(it['outputs'][0]).reshape(-1, 32)
        for (m, row), c in zip(meta, cf):
            assert list(c) == [x & 0xffffffff for x in row]
            idesc = int(c[0]); assert (idesc >> 31) == int(m['k96']) and ((idesc >> 24) & 0x1f) * 16 == m['M'] and ((idesc >> 17) & 0x3f) * 8 == m['N']
            assert struct.unpack('<f', struct.pack('<I', int(c[12])))[0] == (96.0 if m['k96'] else 64.0)
            assert c[16] == m['W']; c1 += 1
print('FF cells re-derived from item bytes:', nff, ' C1 cfg rows checked:', c1)
ed = json.load(open('core5_edits.json'))
for k, v in ed['edits'].items():
    assert hashlib.sha256(open(f'edit_{k}.cubin', 'rb').read()).hexdigest() == v['sha']
    for idx, a, b, dis in v['edits']: assert int(b, 16) - int(a, 16) == 1 << v['bit']
print('C5 edits verified: each word differs from the original by exactly one bit:', {k: (v['n_edits'], v['bit']) for k, v in ed['edits'].items()})
