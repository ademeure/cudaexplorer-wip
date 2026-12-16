"""an_p13.py: classify every cell of raw_p13.json -> res_p13.json (per cell) and print summaries.
D-variant classes (STTM or UTCCP writes C into D cols, MMA accumulates; m = MMA term with the operands in place):
  ok (C+m) | stale_read (100+m: MMA read D before the producer's write landed) | lost (C: producer's write landed after the MMA's) | other
  ctrl (cells the producer does not touch, cols < N) must be 100+m in every cell: the in-cell stale reference.
A-variant (STTM -> TS A slot, warp 0 lanes 0-31): ok 16 (new A 1.0) | stale 32 (old A 2.0); lanes 32-127 must be 32 (control).
UR WAR: OLD / NEW / MIX / NONE per cell from the consumer's side effect."""
import sys, json, struct
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import u32s, fetch
def f2u(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def lane_ranges(ls):
    ls = sorted(ls); out = []
    for L in ls:
        if out and L == out[-1][1] + 1: out[-1][1] = L
        else: out.append([L, L])
    return [a if a == b else '%d-%d' % (a, b) for a, b in out]
TD = 100.0
MTERM = {'sAq_hts': 16.0, 'sA_hts': 16.0, 'sD_hts': 32.0, 'sD_hss': 16.0, 'cD_hts': 32.0, 'cD_hws_ts': 32.0, 'cD_qs_ts': 32.0, 'cD_o2_ts': 64.0}

def cls_D(k, meta, D):
    f = D.view(np.float32)[:, :256]; N = meta['N']; m = MTERM[k]; C = 5.0
    cov = np.zeros((128, 256), bool)
    if k.startswith('sD'):
        cov[0:32, 0:8] = True
        if meta['leaf'][0] == 'q4': cov[0:32, 64:96] = True
    else:
        cov[:, 0:8] = True
    colN = np.zeros((128, 256), bool); colN[:, :N] = True
    out = {}
    def add(name, mask):
        n = int(mask.sum())
        if n: out[name] = dict(n=n, lanes=lane_ranges(np.where(mask.any(axis=1))[0].tolist())[:10])
    c = cov & colN
    add('ok', c & (f == C + m)); add('stale_read', c & (f == TD + m)); add('lost', c & (f == C))
    add('other', c & (f != C + m) & (f != TD + m) & (f != C))
    add('ctrl_ok', ~cov & colN & (f == TD + m)); add('ctrl_bad', ~cov & colN & (f != TD + m))
    add('covhi_bad', cov & ~colN & (f != C)); add('untouched_bad', ~cov & ~colN & (f != TD))
    return out

def cls_A(k, meta, D):
    f = D.view(np.float32)[:, :256]; N = meta['N']
    out = {}
    def add(name, mask, rows):
        n = int(mask.sum())
        if n: out[name] = dict(n=n, lanes=lane_ranges([int(rows[i]) for i in np.where(mask.any(axis=1))[0]])[:10])
    s = f[0:32, :N]; r0 = np.arange(32)
    add('ok', s == 16.0, r0); add('stale', s == 32.0, r0); add('other', (s != 16.0) & (s != 32.0), r0)
    s2 = f[32:128, :N]; r1 = np.arange(32, 128)
    add('ctrl_ok', s2 == 32.0, r1); add('ctrl_bad', s2 != 32.0, r1)
    add('untouched_bad', f[:, N:] != TD, np.arange(128))
    return out

def tag3(o, n):
    o = int(o); n = int(n)
    return 'OLD' if o and not n else 'NEW' if n and not o else 'MIX' if (o and n) else 'NONE'

def cls_W(k, meta, D, R, sc):
    u = D; f = D.view(np.float32); c = meta['cons']
    if c == 'mma_d':
        o = (f[:, 0:8] == 16.0).sum(); n = (f[:, 128:136] == 16.0).sum(); ex = dict(old_cells=int(o), new_cells=int(n))
    elif c == 'mma_idesc':
        base = int((f[:, 0:8] == 16.0).sum()); o = (f[:, 8:16] == TD).sum(); n = (f[:, 8:16] == 16.0).sum()
        ex = dict(base_ok=base, old_cells=int(o), new_cells=int(n))
    elif c in ('mma_adesc', 'mma_bdesc'):
        o = (f[:, 0:8] == 16.0).sum(); n = (f[:, 0:8] == 32.0).sum(); ex = dict(old_cells=int(o), new_cells=int(n))
    elif c == 'cp_d':
        o = (f[:, 0:8] == 5.0).sum(); n = (f[:, 128:136] == 5.0).sum(); ex = dict(old_cells=int(o), new_cells=int(n))
    elif c == 'cp_desc':
        o = (f[:, 0:8] == 5.0).sum(); n = (f[:, 0:8] == 7.0).sum(); ex = dict(old_cells=int(o), new_cells=int(n))
    elif c in ('bar', 'bar_mma'):
        g = R[3]; o = g & 1; n = (g >> 1) & 1; ex = dict(poll=int(g), iters=int(R[4]))
    elif c == 'ldtm':
        lv = np.array(R[32:64], dtype=np.uint32); o = (lv == sc[1]).sum(); n = (lv == sc[2]).sum(); ex = dict(old_lanes=int(o), new_lanes=int(n))
    elif c == 'sttm':
        o = (u[0:32, 0] == 0x5EED0001).sum(); n = (u[0:32, 128] == 0x5EED0001).sum(); ex = dict(old_lanes=int(o), new_lanes=int(n))
    elif c == 'sttm_data':
        o = (u[0:32, 0] == 0x5EED0001).sum(); n = (u[0:32, 0] == 0x5EED0002).sum(); ex = dict(old_lanes=int(o), new_lanes=int(n))
    elif c in ('lawm', 'lawm_e'):
        lv = np.array(R[32:64], dtype=np.uint32); o = (lv == 0x5EED0003).sum(); n = (lv == f2u(TD)).sum()
        ex = dict(fresh_lanes=int(o), stale_lanes=int(n), other=int(32 - o - n))
        return dict(ex, verdict='FRESH' if o == 32 else 'STALE' if n == 32 else 'MIX')
    return dict(ex, verdict=tag3(o, n))

if __name__ == '__main__':
    raw = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'raw_p13.json'))
    R_ = raw['raw']; res_all = R_.get('results', [])
    if len(res_all) != len(raw['items']): print('WARNING results', len(res_all), 'items', len(raw['items']), list(R_.keys()))
    out = []
    for ks, sm, res in zip(raw['items'], raw['metas'], res_all):
        if not res.get('ok') or not res.get('outputs'):
            for k in ks: out.append(dict(kernel=k, error=str(res.get('error'))[:400]))
            print('ITEM ERROR', ks, str(res.get('error'))[:400]); continue
        for k, s in zip(ks, sm):
            kt = raw['kt'][k]; n = len(kt['meta']); dc = kt['sc'][3]
            Rw = np.array(u32s(fetch(res['outputs'][s['out_idx'][1]])), dtype=np.uint32).reshape(n, 64)
            Dw = np.array(u32s(fetch(res['outputs'][s['out_idx'][2]])), dtype=np.uint32).reshape(n, 128, dc)
            for j, meta in enumerate(kt['meta']):
                R = Rw[j]; D = Dw[j]
                assert (R[2] & 0xffff) == meta['tag'] and (R[2] >> 16) == 0x0dd3, (k, j, hex(R[2]))
                assert R[5] == 0 or R[5] == meta['mode'] + 1, (k, j, int(R[5]), meta['mode'])
                o = dict(kernel=k, **{x: meta[x] for x in meta if x != 'leaf'}, leaf=meta['leaf'], t_issue=int(R[0]), t_done=int(R[1]))
                if k.startswith('sA'): o['classes'] = cls_A(k, meta, D)
                elif k.startswith('sD') or k.startswith('cD'): o['classes'] = cls_D(k, meta, D)
                else: o.update(cls_W(k, meta, D, R, kt['sc']))
                if meta['leaf'][0] == 'ld': o['lv_lane0'] = hex(int(R[32])); o['lv_lanes_eq0'] = int((R[32:64] == R[32]).sum())
                out.append(o)
    json.dump(out, open(sys.argv[2] if len(sys.argv) > 2 else 'res_p13.json', 'w'), indent=1)
    # summaries
    for o in out:
        if 'error' in o: continue
        if 'classes' in o:
            print('%-10s %-6s d%-3s N%-3s r%d  t %4d %5d  %s' % (o['kernel'], o['leaf'][0], o['leaf'][1], o['N'], o['rep'], o['t_issue'], o['t_done'],
                  {kk: (v['n'], v['lanes'][:4]) for kk, v in o['classes'].items() if kk not in ('ctrl_ok',)}))
        else:
            print('%-12s %-5s d%-3s r%d  t %4d %5d  %s %s' % (o['kernel'], o['leaf'][0], o['leaf'][1], o['rep'], o['t_issue'], o['t_done'], o['verdict'],
                  {kk: v for kk, v in o.items() if kk.endswith('cells') or kk.endswith('lanes') or kk in ('poll', 'iters', 'base_ok', 'other')}))
