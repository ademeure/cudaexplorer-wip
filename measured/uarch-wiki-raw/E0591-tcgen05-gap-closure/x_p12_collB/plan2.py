"""plan2.py (p12_collB, round 2): the plan.py cells repacked for KernelBox limits, plus restored cells.
Fixes vs plan.py (whose batch was refused, never ran):
  - KernelBox allows <= 16 buffers per item (HARNESS 'Limits'; x_p13_order_war raw_p13.json item 4 'worker layout has 22 buffers > 16'):
    plan.py's X_crosslaunch (38) and T_patterns (42) would fail. Every item here packs all steps into ONE buffer per role
    (cfg / msk out / msk tim / ladder res / ladder dump) addressed with {"ptr": "output", "idx": k, "offset": bytes} (x_p03_ws pattern).
  - one cubin slot per distinct (cubin, function) (kbox_help run_cubin: 'kernel': i in a plan step is func_names[i]; multi-cubin items
    ran in x_p13_order_war raw_p13b.json item 2: 3 kernels, 3 distinct cubin sha).
  - risky cells: each in its own item, after a known-legal control cfg in the same launch, with salvage on_error (pins the trap).
Restored cells (cut when the budget was 35 s): R_tws split into d2/d3/d1 items (one risky slot per item); R_nonws_brk (h_ss_brk slot,
edited but unused); CORE 4(6) cross-SESSION items XS_* (fill in one worker session, read in the next); C_controls gains plain mxf4 SS,
TS controls (mxf8/mxf4/nvf4/bf16) and plain bf16 SS."""
import sys, os, json, base64, zlib, struct, copy
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, 'plan.py')).read().split("if __name__ == '__main__':")[0])

def _seed_bytes(sd):
    b = base64.b64decode(sd['data_b64'])
    return zlib.decompress(b) if sd.get('encoding') == 'zlib+b64' else b

ALIGN = 256
def pack(it, salvage=True):
    """repack a plan.py-style item (outputs [simg, timg?, per-step triples]) into <= 7 buffers. Returns (item, layout) where
    layout[old_idx] = (role, new_idx, byte_off, nbytes)."""
    outs = it['outputs']; steps = it['plan']['steps']
    # classify outputs by the role they play in each step's params
    role = {}
    for st in steps:
        f = it['func_names'][st['kernel']]
        ptrs = [p['idx'] for p in st['params'] if 'ptr' in p]
        if f == 'msk':
            c, o, t, s, ti = ptrs
            role[c] = 'cfg'; role[o] = 'mout'; role[t] = 'mtim'; role[s] = 'simg'; role[ti] = 'timg'
        else:
            c, r, d = ptrs
            role[c] = 'cfg'; role[r] = 'lres'; role[d] = 'ldump'
    order = ['simg', 'timg', 'cfg', 'mout', 'mtim', 'lres', 'ldump']
    present = [r for r in order if r in role.values()]
    newidx = {r: i for i, r in enumerate(present)}
    acc = {r: 0 for r in present}; data = {r: b'' for r in present}; layout = {}
    def nbytes(o): return 4 * int(o['spec'].split('n=')[1])
    for j, o in enumerate(outs):
        if j not in role: continue          # unreferenced (simg/timg of a ladder-only item): dropped
        r = role[j]
        n = nbytes(o)
        if r in ('simg', 'timg'):
            assert acc[r] == 0 or layout.get(j); data[r] = _seed_bytes(o['seed']); layout[j] = (r, newidx[r], 0, n); acc[r] = n; continue
        off = acc[r]
        layout[j] = (r, newidx[r], off, n)
        if r == 'cfg':
            b = _seed_bytes(o['seed']); assert len(b) == n
            data[r] += b + b'\0' * ((-n) % ALIGN)
        acc[r] = off + n + ((-n) % ALIGN)
    nouts = []
    for r in present:
        n = acc[r] // 4
        if r in ('simg', 'timg', 'cfg'):
            assert len(data[r]) == acc[r], (r, len(data[r]), acc[r])
            nouts.append({'spec': 'uint32;n=%d' % n, 'seed': {'data_b64': base64.b64encode(zlib.compress(data[r])).decode(), 'encoding': 'zlib+b64'},
                          'role': 'input', 'return': {'mode': 'none'}})
        else:
            nouts.append({'spec': 'uint32;n=%d' % n, 'seed': {'fill': 'zeros'}, 'return': {'mode': 'full' if r == 'mtim' else 'volume'}})
    # cubin slots: dedup by (cubin bytes, function)
    slots, cubs, fns = {}, [], []
    nsteps = []
    for st in steps:
        key = (it['cubins'][st['kernel']], it['func_names'][st['kernel']])
        if key not in slots:
            slots[key] = len(cubs); cubs.append(key[0]); fns.append(key[1])
        ns = copy.deepcopy(st); ns['kernel'] = slots[key]
        for p in ns['params']:
            if 'ptr' in p:
                r, k, off, _ = layout[p['idx']]
                p['idx'] = k
                if off: p['offset'] = off
        nsteps.append(ns)
    ni = {'cubins': cubs, 'func_names': fns, 'n': 1, 'plan': {'steps': nsteps}, 'outputs': nouts, 'eval_timeout_s': it['eval_timeout_s']}
    if salvage:
        ni['salvage'] = {'outputs': [newidx[r] for r in present if r in ('mout', 'mtim', 'lres', 'ldump')], 'snapshots': 1, 'interval_s': 0.2,
                         'on_error': True}
    assert len(nouts) <= 16
    return ni, {str(k): v for k, v in layout.items()}

CTL_H = lambda tag: T(f'ctl_h_ss_{tag}', [S('h_ss', a=1, b=1, k=0)], expect={0: 'v1 w1'}, note='known-legal control before the risky cfg')
CTL_TS = lambda tag: T(f'ctl_tsws_d0_{tag}', [S('hws_k2', b=1, k=0), S('hws_ts_z0', a=3, b=3, k=1), S('hws_r2', b=1, k=2)], rw=[RW(1, 1, 5)],
                       expect={0: 1, 2: (1, 5)}, note='known-legal TS .ws discard on b0 (control) before the risky cfgs')

def build2():
    items, meta = [], []
    def add(name, steps, timeout, risky=False):
        items.append(gen_item(steps, timeout))
        meta.append(dict(item=name, risky=risky, steps=[(k, [(t['name'], t['expect'], t['note']) for t in x]) if k == 'msk' else
                                                        (k, (x[0], x[1], x[4], len(x[2]))) for k, x in steps]))
    # ---- S: CORE 4 (1),(2),(3),(5) value tests (unchanged from plan.py) ----
    s1 = chain4('A_') + chain3('A_') + chain4('B_') + chain3('B_')
    s2 = pairs() + effects() + rw2()
    s2 = s2 + [dict(t, name=t['name'] + '#rep') for t in s2]
    add('S_value', [('msk', s1), ('msk', s2)], 8.0)
    # ---- risky: TS .ws discard on BUFFER2 / BUFFER3 / BUFFER1, one slot per item, control cfg first ----
    add('R_tws_d2', [('msk', [CTL_TS('d2'),
        T('k2_tws_d2_r2', [S('hws_k2', b=1, k=0), S('tws_d2', a=3, b=3, k=1), S('hws_r2', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (5, 1)}),
        T('k3_tws_d2_r3', [S('hws_k3', b=1, k=0), S('tws_d2', a=3, b=3, k=1), S('hws_r3', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (1, 5)}),
        T('k0_tws_d2_r0', [S('hws_k0', b=1, k=0), S('tws_d2', a=3, b=3, k=1), S('hws_r0', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (1, 5)})])],
        3.0, True)
    add('R_tws_d3', [('msk', [CTL_TS('d3'),
        T('k3_tws_d3_r3', [S('hws_k3', b=1, k=0), S('tws_d3', a=3, b=3, k=1), S('hws_r3', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (5, 1)}),
        T('k2_tws_d3_r2', [S('hws_k2', b=1, k=0), S('tws_d3', a=3, b=3, k=1), S('hws_r2', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (1, 5)})])],
        3.0, True)
    add('R_tws_d1', [('msk', [CTL_TS('d1'),
        T('k1_tws_d1_r1', [S('hws_k1', b=1, k=0), S('tws_d1', a=3, b=3, k=1), S('hws_r1', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (5, 1)}),
        T('k2_tws_d1_r2', [S('hws_k2', b=1, k=0), S('tws_d1', a=3, b=3, k=1), S('hws_r2', b=1, k=2)], rw=[RW(1, 1, 5)], expect={0: 1, 2: (1, 5)})])],
        3.0, True)
    # ---- risky: CORE 4 (4) non-.ws B_KEEP alone / B_REUSE alone / B_REUSE.B_KEEP alone (BUFFER0), control cfg first ----
    add('R_nonws_bk', [('msk', [CTL_H('bk'), T('nonws_bk_alone', [S('h_ss_bk', a=1, b=1, k=0)], expect={0: 'v1 w1'})])], 3.0, True)
    add('R_nonws_br', [('msk', [CTL_H('br'), T('nonws_br_alone', [S('h_ss_br', a=1, b=1, k=0)], expect={0: 'v1 w1'})])], 3.0, True)
    add('R_nonws_brk', [('msk', [CTL_H('brk'), T('nonws_brk_alone', [S('h_ss_brk', a=1, b=1, k=0)], expect={0: 'v1 w1'})])], 3.0, True)
    # ---- X: CORE 4 (6) cross-launch within one session (unchanged cells from plan.py) ----
    xl1 = [T('L1_fill012', [S('hws_k0', b=1, k=0), S('hws_k1', b=2, k=1), S('hws_k2', b=3, k=2)], expect={0: 1, 1: 2, 2: 3}),
           T('L1_fill3', [S('hws_k3', b=4, k=0)], expect={0: 4})]
    xl2 = [T('L2_last012', [S('hws_r0', b=1, k=0), S('hws_r1', b=2, k=1), S('hws_r2', b=3, k=2)], img=1, expect={0: (5, 1), 1: (6, 2), 2: (7, 3)},
             note='smem (no stale state) w5,6,7 / stale w1,2,3'),
           T('L2_last3_plainctl', [S('hws_r3', b=4, k=0), S('hws_d0', b=1, k=1)], img=1, expect={0: (8, 4), 1: (5,)})]
    xl3 = [T('L3_akeep', [S('h_ss_ak', a=1, b=1, k=0)], expect={0: 'v1 w1'})]
    xl4 = [T('L4_areuse', [S('h_ss_ar', a=1, b=1, k=0)], img=1, expect={0: 'v3 (smem img1) / v1 stale'})]
    r0 = lambda: [ws_row(128, 64, ladder=(0, 0, 0, 0), nreps=1, single=0, expect=32.0)]
    hrow = lambda e: [mcfg(idesc_dense(128, 64), expect=e, check_col=63, ladder=(0, 0, 0, 0), nreps=1, single=0) + [0] * 8]
    fill4 = lambda tag: ('lad', ('cB_mtC', 'mt_hws_ss', [ws_row(128, 64, ladder=(1, 0, 0, 0), nreps=1, single=0, expect=16.0)], (BF1, BF1, 0), tag))
    rd = lambda fn, tag: ('lad', ('cB_mtC', fn, r0(), (BF1, BF2, 0), tag))
    akeep = lambda tag: ('lad', ('cB_mtC', 'mt_h_ss', hrow(16.0), (BF1, BF1, 0), tag))
    areuse = lambda tag: ('lad', ('cB_mtC', 'mt_h_ss_m', hrow(32.0), (BF2, BF1, 0), tag))
    xs = [('msk', xl1), ('msk', xl2), rd('mt_hws_z', 'X_r0_before_fill'), fill4('X_fill4'),
          rd('mt_hws_z', 'X_r0'), rd('mt_hws_rk0', 'X_r1'), rd('mt_hws_rk1', 'X_r2'), rd('mt_hws_rk2', 'X_r3'),
          ('msk', xl3), ('msk', xl4), akeep('X_akeep'), areuse('X_areuse')]
    add('X_crosslaunch', xs, 6.0)
    # ---- XS: CORE 4 (6) cross-SESSION (separate worker sessions, consecutive items): fill B -> read B + fill A -> read A ----
    add('XS_fillB', [fill4('XS_fill4')], 6.0)
    add('XS_readB_fillA', [rd('mt_hws_z', 'XS_r0'), rd('mt_hws_rk0', 'XS_r1'), rd('mt_hws_rk1', 'XS_r2'), rd('mt_hws_rk2', 'XS_r3'),
                           akeep('XS_akeep')], 6.0)
    add('XS_readA', [areuse('XS_areuse')], 6.0)
    # ---- T: CORE 5 timing (unchanged) ----
    ts = []
    for cn, lst in (('cB_mtA', MTA), ('cB_mtB', MTB)):
        for fn, pname in lst:
            sh = pname.startswith('sh_') or pname.startswith('u_')
            rows = [ws_row(M, N, ms=1 if sh else 0, shift=pname.startswith('sh_')) for M, N in SHAPES]
            ts.append(('lad', (cn, fn, rows, (BF1, BF1, 0x7f7f7f7f), pname)))
    add('T_patterns', ts, 10.0)
    # ---- C: CORE 6 block-scaled A_KEEP (risky edits, one per item) + controls ----
    NS = [8, 16, 32, 64, 128, 256]
    def kl(cn, kind, ts_, Ns, tag):
        rows, fills = [], None
        for N in Ns:
            form, fills, mt, row = K.cell(kind, 128, N, ts=ts_)
            rows.append(row)
        return ('lad', (cn, 'mma_' + form, rows, fills, tag))
    for kind in ('mxf8', 'mxf4', 'nvf4'):
        add(f'C_akeep_{kind}', [kl('cB_mma', kind, False, NS, f'akeep_{kind}_ss')], 5.0, True)
    add('C_controls', [kl('cB_mma', 'bf16', False, NS[:5], 'akeep_bf16_ss_posctl'),
                       kl('tc5_mma_all', 'bf16', False, NS[:5], 'plain_bf16_ss'), kl('tc5_mma_all', 'bf16', True, NS[1:5], 'plain_bf16_ts'),
                       kl('tc5_mma_all', 'mxf8', False, NS, 'plain_mxf8_ss'), kl('tc5_mma_all', 'mxf4', False, NS, 'plain_mxf4_ss'),
                       kl('tc5_mma_all', 'nvf4', False, NS, 'plain_nvf4_ss'),
                       kl('tc5_mma_all', 'mxf8', True, NS[1:], 'plain_mxf8_ts'), kl('tc5_mma_all', 'mxf4', True, NS[1:], 'plain_mxf4_ts'),
                       kl('tc5_mma_all', 'nvf4', True, NS[1:], 'plain_nvf4_ts')], 8.0)
    return items, meta

def build_packed():
    items, meta = build2()
    packed = []
    for it, m in zip(items, meta):
        ni, lay = pack(it)
        m['layout'] = lay
        m['old_nout'] = len(it['outputs'])
        m['steps_kernel'] = [(ni['func_names'][s['kernel']], s['kernel']) for s in ni['plan']['steps']]
        packed.append(ni)
    return items, packed, meta

def validate2(items, packed, meta):
    imgchk = cpu_check_images()
    for ii, a, b, v, w in imgchk:
        vexp = {0: {1: 1, 2: 2, 3: 3}, 1: {1: 3, 2: 1, 3: 2}}[ii][a]
        wexp = {0: {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6}, 1: {1: 5, 2: 6, 3: 7, 4: 8, 5: 9, 6: 10}}[ii][b]
        assert (v, w) == (vexp, wexp), (ii, a, b, v, w)
    spans = sorted([(off, off + 4096, 'A%d' % s) for s, off in L.A_OFF.items()] + [(off, off + 9216, 'B%d' % s) for s, off in L.B_OFF.items()])
    for x, y in zip(spans, spans[1:]): assert x[1] <= y[0], (x, y)
    assert spans[-1][1] <= 96 * 1024
    funcs_ok = {'cB_msk': {'msk'}, 'cB_mtA': {f for f, _ in MTA}, 'cB_mtB': {f for f, _ in MTB},
                'cB_mtC': {'mt_hws_ss', 'mt_hws_z', 'mt_hws_rk0', 'mt_hws_rk1', 'mt_hws_rk2', 'mt_h_ss', 'mt_h_ss_m'},
                'cB_mma': {'mma_qs_ss', 'mma_o2_ss', 'mma_o4_ss', 'mma_h_ss'},
                'tc5_mma_all': {'mma_h_ss', 'mma_h_ts', 'mma_qs_ss', 'mma_o2_ss', 'mma_o4_ss', 'mma_qs_ts', 'mma_o2_ts', 'mma_o4_ts'}}
    inv = {cub64(k): k for k in funcs_ok}
    tot = 0
    for it, ni, m in zip(items, packed, meta):
        # every msk cfg: header / step count sane; every slot is a function of its cubin
        for c, f in zip(ni['cubins'], ni['func_names']): assert f in funcs_ok[inv[c]], (m['item'], inv[c], f)
        assert len(ni['outputs']) <= 16
        # the packed params must address exactly the bytes of the old per-step buffers
        for so, sn in zip(it['plan']['steps'], ni['plan']['steps']):
            po = [p for p in so['params'] if 'ptr' in p]; pn = [p for p in sn['params'] if 'ptr' in p]
            for a, b in zip(po, pn):
                r, k, off, nb = m['layout'][str(a['idx'])]
                assert b['idx'] == k and b.get('offset', 0) == off
                if r == 'cfg':
                    old = _seed_bytes(it['outputs'][a['idx']]['seed']); new = _seed_bytes(ni['outputs'][k]['seed'])[off:off + nb]
                    assert old == new
            assert [p for p in so['params'] if 'ptr' not in p] == [p for p in sn['params'] if 'ptr' not in p]
            assert it['func_names'][so['kernel']] == ni['func_names'][sn['kernel']] and it['cubins'][so['kernel']] == ni['cubins'][sn['kernel']]
            assert all(p.get('offset', 0) % ALIGN == 0 for p in sn['params'] if 'ptr' in p)
        sz = len(json.dumps(ni)); tot += sz
        print('  %-16s risky=%-5s steps %2d slots %d bufs %2d timeout %4.1f  %.2f MB' % (m['item'], m['risky'], len(ni['plan']['steps']), len(ni['cubins']),
              len(ni['outputs']), ni['eval_timeout_s'], sz / 1e6))
    print('images OK (%d CPU MMAs decode); items %d; payload %.1f MB' % (len(imgchk), len(packed), tot / 1e6))
    return tot

if __name__ == '__main__':
    items, packed, meta = build_packed()
    tot = validate2(items, packed, meta)
    assert tot < 38e6
    json.dump(meta, open(os.path.join(HERE, 'plan2_meta.json'), 'w'), indent=1, default=str)
    sys.path.insert(0, '<scratch>/mcp')
    import kbrun
    ET = int(os.environ.get('EXPECT_TRAPS', '5'))
    print('estimate (expect_traps=%d): %.1f s; default (all risky trap): %.1f s; package spent %.1f of %.0f' % (
        ET, kbrun.estimate_cost(packed, ET), kbrun.estimate_cost(packed), kbrun.gpu_spent(), kbrun._budget()))
    if len(sys.argv) > 1 and sys.argv[1] == 'run':
        assert os.getcwd() == HERE, 'run with cwd = package dir'
        import runlib   # inline_all (volume + salvage snapshots) + safe poll, copied from x_p02_legality1cta/runb.py
        raw = kbrun.run_batch(packed, gpu_type='B200', label='p12_collB_b2', expect_traps=ET)
        os.makedirs(os.path.join(HERE, 'raw'), exist_ok=True)
        json.dump(raw, open(os.path.join(HERE, 'raw', 'batch2.json'), 'w'))
        print('results' in raw, raw.get('modal_wait_s'), 'package GPU s', kbrun.gpu_spent())
        if 'results' in raw:
            for m, r in zip(meta, raw['results']): print(m['item'], r.get('ok'), str(r.get('error'))[:150])
        else:
            print(json.dumps(raw)[:2000])
