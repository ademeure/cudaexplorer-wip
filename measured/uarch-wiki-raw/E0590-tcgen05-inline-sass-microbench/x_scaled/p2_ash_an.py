# analyse p2 ash: TMEM A region after ASHIFT MMAs (which source lane does each lane now hold, per column block) + D row sources.
import sys, json, pickle, zlib
import numpy as np
sys.path.insert(0, '<scratch>/tc5/x_scaled')
exec(open('p2.py').read().split("rng = np.random.default_rng(5802)")[0].split("P = json.load")[0])
meta = json.load(open('p2_ash_meta.json')); res = pickle.loads(zlib.decompress(open('raw/p2_ash_outs.pkl.z', 'rb').read()))
# rebuild input images exactly as p2.py did
src = open('p2.py').read()
ns = {}
exec(src.split("    IM = [aimg('bf16')")[0].split("if which == 'ash':")[1].replace('\n    ', '\n'), globals(), ns)
aimg = ns['aimg']
IM = [aimg('bf16'), aimg('tf32'), aimg('e4m3'), aimg('s8')]
im2 = aimg('bf16'); im2.t[:, 32:40] = im2.t[:, 0:8]; im2.t[:, 0:8] = 0x11110000 | np.arange(128, dtype=np.uint32)[:, None]
IM.append(im2)
IX = {'bf16': 0, 'tf32': 1, 'e4m3': 2, 's8': 3}
out = []
def lane_src(after, before, cols):
    """for each lane: list of source lanes whose 'before' row (restricted to cols) equals 'after' row."""
    res = []
    for l in range(128):
        hits = [k for k in range(128) if np.array_equal(after[l, cols], before[k, cols])]
        res.append(hits[0] if len(hits) == 1 else (hits if hits else None))
    return res
def summarize(srcs):
    sh = {i: s for i, s in enumerate(srcs)}
    plus1 = [i for i in range(128) if sh[i] == i + 1]; same = [i for i in range(128) if sh[i] == i]; other = {i: sh[i] for i in range(128) if sh[i] not in (i, i + 1)}
    return dict(n_plus1=len(plus1), n_same=len(same), same_lanes=same if len(same) <= 8 else f'{len(same)} lanes', other=dict(list(other.items())[:8]), n_other=len(other))
for lab, ms, (st, D, T) in zip(meta['labels'], meta['metas'], res):
    if st != 'ok':
        print(lab, [m.get('mode') for m in ms], 'ERR', str(D)[:160]); out.append(dict(lab=lab, metas=ms, err=str(D)[:300])); continue
    for c, m in enumerate(ms):
        d = D[c]
        imgi = 4 if m.get('arel') == 288 else IX[m['kind']]
        if m['t'] == 'Adump':
            before = IM[imgi].t[:, :64]; after = d[:, :64]
            unchanged = np.array_equal(after, before)
            blocks = {}
            for name, cols in (('c0-7', list(range(0, 8))), ('c8-15', list(range(8, 16))), ('c16-31', list(range(16, 32))), ('c32-39', list(range(32, 40))), ('c40-63', list(range(40, 64)))):
                blocks[name] = summarize(lane_src(after, before, cols))
            rec = dict(lab=lab, meta=m, unchanged=bool(unchanged), blocks=blocks, T=T[3 * c:3 * c + 2])
            print(lab['func'], m, 'A-region unchanged' if unchanged else 'A-region CHANGED', {k: (v['n_plus1'], v['n_same'], v['n_other']) for k, v in blocks.items()}, 'same:', blocks['c0-7']['same_lanes'] if not unchanged else '')
        else:
            f = d[:, :64].view(np.float32).astype(np.float64); nn = np.arange(1, 65)
            rec = dict(lab=lab, meta=m, d00=hex(int(d[0, 0])), d10=hex(int(d[1, 0])), d31=hex(int(d[31, 0])))
            if m['kind'] in ('bf16', 'tf32'):
                k = 2 if m['mode'] in (2, 4) else 1
                tot = f - k * 512 * nn
                rec['rowsum'] = [float(x) for x in tot[:, 0]]; rec['const_over_n'] = bool(np.all(tot == tot[:, :1]))
                print(lab['func'], m, 'D: sum of A-row values used per lane (lanes 0,1,30,31,32,127):', [rec['rowsum'][i] for i in (0, 1, 30, 31, 32, 127)], 'const', rec['const_over_n'])
            else:
                vals = [float(x) if m['kind'] != 's8' else int(d[i, 0].view(np.int32)) for i, x in enumerate(f[:, 0])]
                rec['col0'] = vals
                print(lab['func'], m, 'D col0 lanes 0,1,30,31,32,127:', [vals[i] for i in (0, 1, 30, 31, 32, 127)])
        out.append(rec)
json.dump(out, open('p2_ash_result.json', 'w'), indent=0, default=str)
