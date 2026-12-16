"""plan3.py (E0590 p11_collA batch 3, artifact tc5x_p11_collA_2 = cw + blocks 6-11 of gen_cw2.py):
  WM : minimal-path in-window rewrite (N64/N128/N256) -> does A_REUSE skip smem at N64/N128 too?
  WG : guard-false MMA that carries .A_REUSE.A_KEEP (9) or .A_KEEP (10) between fill and reuse (g=0 false, g=1 true)
  WF : finer reuse-window sweep: counted loop (dly>=1) + NOP pads (f bits) -> gaps between the 32-cy rungs of batch 1
python3 plan3.py check | run"""
import sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cwlib as L
from cwlib import step, AO, BO, SCRATCH, Group
L.ART = 'tc5x_p11_collA_2'
DR = {64: dict(d1=0, d2=64, d3=128), 128: dict(d1=0, d2=128, d3=256), 256: dict(d1=0, d2=256, d3=0)}
def S(var, N, **kw):
    d = dict(DR[N]); d.update(kw)
    return step(var, N=N, b256=(N != 64), **d)

def groups():
    G = []
    g = Group('WM')
    for rep in range(3):
        for N in (64, 128, 256):
            for vn, var, kw in (('mn_other', 8, dict(a2=3)), ('m_rw_same', 6, dict(a2=1)), ('m_rw_other', 6, dict(a2=3)),
                                ('m_dummy_other', 6, dict(a2=3, ra=SCRATCH)), ('m_dummy_same', 6, dict(a2=1, ra=SCRATCH)),
                                ('mp_rw_same', 7, dict(a2=1))):
                g.add(f'WM_N{N}_{vn}_r{rep}', [S(var, N, a3=4, **kw)], grp='W1', N=N, var=vn, rep=rep)
    G.append(g)
    g = Group('WG')
    for rep in range(3):
        for N in (64, 128, 256):
            for vn, var in (('gark', 9), ('gak', 10)):
                for gg in (0, 1):
                    g.add(f'WG_N{N}_{vn}_g{gg}_r{rep}', [S(var, N, a2=3, a3=4, g=gg)], grp='W2', N=N, var=f'{vn}_g{gg}', rep=rep)
    G.append(g)
    g = Group('WF')
    for N, q in ((256, 0), (64, 0), (256, 1)):
        for dly in range(1, 11):
            for f in (0, 1, 3, 5, 7, 9, 11, 13, 15):
                g.add(f'WF_N{N}_q{q}_l{dly}_f{f}', [S(11, N, a2=3, a3=4, q=q, dly=dly, f=f)], grp='W3', N=N, q=q, dly=dly, f=f)
    G.append(g)
    return G

def check(G):
    img = L.std_img()
    for g in G:
        for c in g.cells:
            r = c['row']; assert len(r) == L.CW and all(0 <= x < 2 ** 32 for x in r)
            for s in c['steps']:
                var = s[0].bit_length(); assert s[0] == 1 << (var - 1) and 6 <= var <= 11 and s[1] == 1
                N = ((s[2] >> 17) & 0x3f) * 8
                for off in (s[6], s[9], s[11]): assert 0 <= off and off + 4096 <= 32768
                assert s[7] in (L.BO256,) or (N == 64 and s[7] == BO(1))
                for d in (s[8], s[10], s[12]): assert d + N <= 512
                if var == 11: assert s[15] >= 1 and s[14] < 16
                if var in (6, 7): assert s[18] in (AO(1), SCRATCH)
        print(g.name, len(g.cells), 'cfgs', g.off * 4 / 1e6, 'MB')
    return img

if __name__ == '__main__':
    G = groups(); img = check(G)
    json.dump([dict(item=gi, **{k: v for k, v in c.items() if k != 'row'}) for gi, g in enumerate(G) for c in g.cells], open('cells3.json', 'w'))
    if len(sys.argv) > 1 and sys.argv[1] == 'run':
        import kbrun
        items = [g.build(img, timeout=6.0) for g in G]
        print('spent before', kbrun.gpu_spent())
        raw = L.run_batch(items, label='p11_collA_b3')
        json.dump(raw, open('raw/batch3.json', 'w'))
        if 'results' in raw:
            for i, res in enumerate(raw['results']): print(i, G[i].name, res.get('ok'), str(res.get('error'))[:300])
        else: print('NO RESULTS', json.dumps(raw)[:800])
        print('spent after', kbrun.gpu_spent())
