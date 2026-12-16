"""Independent loader: decode hw dumps straight from raw/eN_*.json and rebuild input images with my own packer."""
import json, base64, zlib, pickle, hashlib, glob, os, sys
import numpy as np
X = '<scratch>/tc5/x_num2'
NB = {'e4m3': 8, 'e5m2': 8, 'e3m4': 8, 'e2m3': 6, 'e3m2': 6, 'e2m1': 4, 'bf16': 16, 'f16': 16, 'tf32': 32, 's8': 8, 'u8': 8}

def out_bytes(e):
    raw = base64.b64decode(e['data'])
    return zlib.decompress(raw) if e.get('encoding', '').startswith('zlib') else raw

def raw_results(tag):
    files = sorted(glob.glob(f'{X}/raw/{tag}_*.json'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
    res = []
    for f in files:
        r = json.load(open(f))
        assert 'results' in r, f
        res += r['results']
    return res

def my_pack_row(codes, fmt):
    nb = NB[fmt]
    if nb in (8, 16, 32):
        return b''.join((int(c) & ((1 << nb) - 1)).to_bytes(nb // 8, 'little') for c in codes)
    out = b''
    for c0 in range(0, len(codes), 16):
        v = 0
        for i in range(16): v |= (int(codes[c0 + i]) & ((1 << nb) - 1)) << (i * nb)
        out += v.to_bytes(16, 'little')   # 16*nb/8 bytes of data then zero pad to 16
    return out

def my_place(buf, base, rows):
    for r, row in enumerate(rows):
        assert len(row) == 32
        for kb, byte in enumerate(row):
            off = (r // 8) * 256 + (kb // 16) * 128 + (r % 8) * 16 + kb % 16
            buf[base + off] = byte

def my_img(c):
    af = c['afmt'] if c['afmt'] not in ('u8',) else 'u8'
    s = bytearray(96 * 1024)
    my_place(s, 0, [my_pack_row(r, c['afmt']) for r in c['A']])
    my_place(s, 48 * 1024, [my_pack_row(r, c['bfmt']) for r in c['B']])
    t = np.zeros((128, 256), np.uint32)
    if c.get('ts'):
        nb = NB[c['afmt']]; per = 32 // nb
        Acd = np.asarray(c['A'], np.int64)
        for m in range(128):
            for col in range(Acd.shape[1] // per):
                v = 0
                for i in range(per): v |= (int(Acd[m, col * per + i]) & ((1 << nb) - 1)) << (i * nb)
                t[m, col] = v
    d = np.zeros((128, 256), np.uint32)
    if c['C'] is not None: d[:, :64] = np.asarray(c['C'], np.int64).astype(np.uint32)
    return bytes(s), t, d

def groups_for(tag, cs):
    """replicate run_eN grouping. returns list of lists of case indices per item."""
    if tag == 'e2':
        return [[i] for i in range(len(cs))]
    if tag == 'e5':
        safe = [i for i, c in enumerate(cs) if not c['name'].startswith('sat_')]
        risky = [i for i, c in enumerate(cs) if c['name'].startswith('sat_')]
    else:
        safe = list(range(len(cs))); risky = []
    by = {}
    for i in safe: by.setdefault(cs[i]['func'], []).append(i)
    g = []
    for func, idx in by.items():
        for g0 in range(0, len(idx), 3): g.append(idx[g0:g0 + 3])
    return g + [[i] for i in risky]

def load_tag(tag, check_inputs=True):
    cs = pickle.load(open(f'{X}/{tag}_cases.pkl', 'rb'))
    G = groups_for(tag, cs)
    R = raw_results(tag)
    assert len(R) == len(G), (tag, len(R), len(G))
    out = {}; meta = []
    for g, r in zip(G, R):
        names = [cs[i]['name'] for i in g]
        if not r.get('ok'):
            for nm in names: out[nm] = ('ERR', json.dumps({k: r.get(k) for k in ('error', 'error_envelope')}, default=str)[:600])
            meta.append(dict(names=names, ok=False, gpu=r.get('gpu'), kernels=r.get('kernels')))
            continue
        D = np.frombuffer(out_bytes(r['outputs'][1]), '<u4').reshape(len(g), 128, 256)
        assert hashlib.sha256(out_bytes(r['outputs'][1])).hexdigest() == r['outputs'][1]['sha256']
        chk = None
        if check_inputs:
            imgs = [my_img(cs[i]) for i in g]
            simg = b''.join(x[0] for x in imgs); timg = b''.join(x[1].astype('<u4').tobytes() for x in imgs)
            dimg = b''.join(x[2].astype('<u4').tobytes() for x in imgs)
            chk = (hashlib.sha256(simg).hexdigest() == r['outputs'][3]['sha256'],
                   hashlib.sha256(timg).hexdigest() == r['outputs'][4]['sha256'],
                   hashlib.sha256(dimg).hexdigest() == r['outputs'][5]['sha256'])
        for j, nm in enumerate(names): out[nm] = ('ok', D[j, :, :64].copy())
        meta.append(dict(names=names, ok=True, input_sha_match=chk, gpu=r['gpu'].get('uuid'), sm=r['gpu'].get('sm_arch'),
                         clocks=r['gpu'].get('clocks_mhz'), kern=[k['function'] for k in r['kernels']], sha=[k['cubin_sha256'] for k in r['kernels']]))
    return cs, out, meta
