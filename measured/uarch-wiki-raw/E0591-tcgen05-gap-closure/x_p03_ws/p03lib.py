"""p03lib: .ws legality/rate at the 20 untried multiples of 8 (E0590 package p03_ws).
Instruments (no rebuild): tc5_mma_all patch 3 (mma_hws_ss / mma_hws_ts / mma_qws_ss / mma_iws_ss), tc5x_misc2_3 patch 2
(mma_qws_ts / mma_iws_ts), tc5_mm2 patch 6 (mm2_hws_ss_bkeep / mm2_hws_ss_plain). Cubins travel as KernelBox staged refs
(refs.json, from KernelScope run {dry_run: 'submit', cubins: 'ref'}; sha256 == the patched cubin sha of each patches.json).
Risky items: ONE launch per item with rows [control row (same form, same M, N=64, known legal), risky row]; salvage on_error
reads the outputs after a 715, so the control row's data survive and pin the trap to the risky row."""
import sys, json, os, statistics, struct
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, HERE)
from kbrun import seed_u32, fetch, u32s, run_batch, gpu_spent
from cfglib import cfg, idesc_dense, decode_res, f32bits
from kinds import KINDS, cell
from sweep import summarise, lsq

REFS = json.load(open(os.path.join(HERE, 'refs.json')))
G = 148
UNTRIED = [8, 24, 40, 48, 56, 88, 104, 120, 136, 152, 160, 168, 176, 184, 200, 208, 216, 232, 240, 248]
FORM_KIND = {'hws_ss': ('bf16', False), 'hws_ts': ('bf16', True), 'qws_ss': ('e4m3', False), 'qws_ts': ('e4m3', True),
             'iws_ss': ('s8', False), 'iws_ts': ('s8', True)}
FORM_ART = {'hws_ss': 'tc5_mma_all', 'hws_ts': 'tc5_mma_all', 'qws_ss': 'tc5_mma_all', 'iws_ss': 'tc5_mma_all',
            'qws_ts': 'tc5x_misc2_3', 'iws_ts': 'tc5x_misc2_3'}

def ws_cell(form, M, N, **kw):
    kind, ts = FORM_KIND[form]
    f, fills, meta, row = cell(kind, M, N, ts=ts, ws=True, **kw)
    assert f == form, (f, form)
    return fills, meta, row

# ---- mm2 (collector) rows, as gen/sw_mm2.py 'coll'
LO, HI = 8 << 16, (256 >> 4) | (1 << 14)
def mm2_row(M, N, ladder=(2, 4, 8, 16), nreps=3):
    lad = sum((x & 0xff) << (8 * i) for i, x in enumerate(ladder))
    return [idesc_dense(M, N), 0, LO, HI, 48 * 1024, LO, HI, 0, 384, 256, 320, 0, 1, lad, nreps, 1]
BF = (0x3f803f80, 0x3f803f80, 0x7f7f7f7f)

# ---- item builder: steps = [(art, func, rows, fills, res_per_row)], each step its own (cfg, res, dump) outputs
def build_item(steps, timeout, ret='full', salvage=True):
    cubins, fnames, kidx = [], [], {}
    outs, plan = [], []
    for art, func, rows, fills, rpr, dpr in steps:
        key = (art, func)
        if key not in kidx:
            kidx[key] = len(cubins); cubins.append(REFS[art]['ref']); fnames.append(func)
        flat = [w for r in rows for w in r]
        o0 = len(outs)
        outs += [{'spec': 'uint32;n=%d' % len(flat), 'seed': seed_u32(flat), 'role': 'input', 'return': {'mode': 'none'}},
                 {'spec': 'uint32;n=%d' % (rpr * len(rows) * G), 'seed': {'fill': 'zeros'}, 'return': {'mode': ret}},
                 {'spec': 'uint32;n=%d' % (dpr * len(rows)), 'seed': {'fill': 'zeros'}, 'return': {'mode': ret}}]
        params = [{'ptr': 'output', 'idx': o0}, {'scalar': 'uint32', 'value': len(rows)}, {'ptr': 'output', 'idx': o0 + 1},
                  {'ptr': 'output', 'idx': o0 + 2}] + [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in fills]
        plan.append({'kernel': kidx[key], 'grid': [G, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params,
                     'clear_outputs': False})
    it = {'cubins': cubins, 'func_names': fnames, 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}
    if salvage:
        it['salvage'] = {'outputs': [i for i in range(len(outs)) if i % 3 != 0], 'snapshots': 1, 'interval_s': 0.2, 'on_error': True}
    return it

# ---- decoding
def row_done(words, ncfg, c, rpr=64, ladder_slot=1):
    """number of CTAs whose row c wrote its first ladder 'done' stamp (gen_mma: slot 1; mm2: slot 1 of warp 0)."""
    return sum(1 for b in range(G) if words[rpr * (b * ncfg + c) + ladder_slot] != 0)

def dec_mma(words, metas, rows):
    """gen_mma rows: summaries for rows complete in all CTAs; status per row."""
    n = len(rows); out = []
    D = decode_res(words, n, G, rows)
    for c, (meta, row) in enumerate(zip(metas, rows)):
        nd = row_done(words, n, c)
        o = dict(meta); o['ctas_done'] = nd
        if nd == G and all(words[64 * (b * n + c) + 61] != 0 for b in range(G)):
            o.update(summarise([meta], [row], [D[c]], G)[0]); o['status'] = 'ran'
        else:
            o['status'] = 'not_run' if nd == 0 else 'partial'
        out.append(o)
    return out

def dec_mm2(words, dump, metas, rows):
    n = len(rows); out = []
    for c, (meta, r) in enumerate(zip(metas, rows)):
        o = dict(meta)
        nd = row_done(words, n, c, rpr=256)
        o['ctas_done'] = nd
        if nd != G:
            o['status'] = 'not_run' if nd == 0 else 'partial'; out.append(o); continue
        lad = [(r[13] >> (8 * p)) & 0xff for p in range(4)]
        per_cta, ymeds = [], []
        for b in range(G):
            R = words[256 * (b * n + c): 256 * (b * n + c) + 64]
            ys = [statistics.median([R[2 * (p * 4 + rr) + 1] for rr in range(3)]) for p in range(4)]
            s, a, res_ = lsq([16 * l for l in lad], ys); per_cta.append(s); ymeds.append(ys)
        o.update(status='ran', cy=statistics.median(per_cta), cy_rng=(min(per_cta), max(per_cta)), v0=dump[c * 4],
                 v0_f=struct.unpack('<f', struct.pack('<I', dump[c * 4]))[0],
                 ladder_mma=[16 * l for l in lad], rung_done_med=[statistics.median(y[p] for y in ymeds) for p in range(4)],
                 rung_done_cta0_reps=[[words[256 * c + 2 * (p * 4 + rr) + 1] for rr in range(3)] for p in range(4)])
        out.append(o)
    return out

def entry_bytes(e):
    return fetch(e)

def salvage_outputs(res):
    sv = res.get('salvage') or (res.get('error_envelope') or {}).get('salvage')
    if not sv: return None, None
    snaps = sv.get('snapshots') or []
    if not snaps: return None, sv
    s = snaps[-1]
    return {o['index']: o for o in s.get('outputs', [])}, sv

def inline_salvage(raw):
    """salvage entries may be volume files (expire after 300 s): fetch them now and store inline (zlib+b64)."""
    import base64, zlib
    for r in raw.get('results', []) or []:
        sv = r.get('salvage') or (r.get('error_envelope') or {}).get('salvage')
        if not sv: continue
        for s in sv.get('snapshots') or []:
            for e in s.get('outputs') or []:
                if isinstance(e, dict) and e.get('encoding') == 'volume':
                    try:
                        b = fetch(e); e['inline_zlib_b64'] = base64.b64encode(zlib.compress(b)).decode(); e['inlined'] = True
                    except Exception as ex:
                        e['inline_error'] = str(ex)[:200]

def out_bytes(e):
    import base64, zlib
    if e.get('inline_zlib_b64'): return zlib.decompress(base64.b64decode(e['inline_zlib_b64']))
    return fetch(e)

# ---- laws (pre-registered from E0589 §3.2/§3.3/§3.6/§3.11a)
def law_rate(form, M, N):
    ts = form.endswith('_ts')
    if ts: return (12 + N / 4) if M <= 64 else max(42, 10 + N / 2)
    return {32: 12 + N / 4, 64: 16 + N / 4}.get(M, max(48, 10 + N / 2))
def law_rate_alt(form, M, N):
    """the max(12+N/4, (M+N)/4 [SS only], 10+N/2 [M128 only]) reading (§3.3/§3.2 round-3 row)."""
    ts = form.endswith('_ts')
    t = [12 + N / 4]
    if not ts: t.append((M + N) / 4)
    if M == 128: t.append(10 + N / 2)
    return max(t)
LAT_SS = {'hws_ss': {32: 82, 64: 90, 128: 104}, 'qws_ss': {32: 79, 64: 87, 128: 101}, 'iws_ss': {32: 85, 64: 93, 128: 107}}
LAT_TS = {'hws_ts': (72, 70), 'qws_ts': (70, 68), 'iws_ts': (77, 75)}
def law_lat(form, M, N):
    if form in LAT_SS: return LAT_SS[form][M] + (N / 2 if M == 128 else N / 4)
    a, b = LAT_TS[form]
    return (a + N / 4) if M <= 64 else (b + N / 2)
def law_bkeep(M, N): return max(7 + M / 4, M * N / 256)

def build_item_packed(steps, timeout, ret='volume', salvage=True):
    """like build_item but ONE (cfg, res, dump) triple shared by all steps at per-step offsets (KernelBox: <= 16 buffers/item).
    Returns (item, offs) with offs[i] = {cfg_off, res_off, dump_off} in u32 words."""
    cubins, fnames, kidx = [], [], {}
    cfgw, plan, offs = [], [], []
    res_n = dump_n = 0
    for art, func, rows, fills, rpr, dpr in steps:
        key = (art, func)
        if key not in kidx:
            kidx[key] = len(cubins); cubins.append(REFS[art]['ref']); fnames.append(func)
        o = dict(cfg_off=len(cfgw), res_off=res_n, dump_off=dump_n); offs.append(o)
        cfgw += [w for r in rows for w in r]
        res_n += rpr * len(rows) * G; dump_n += dpr * len(rows)
        params = [{'ptr': 'output', 'idx': 0, 'offset': 4 * o['cfg_off']}, {'scalar': 'uint32', 'value': len(rows)},
                  {'ptr': 'output', 'idx': 1, 'offset': 4 * o['res_off']}, {'ptr': 'output', 'idx': 2, 'offset': 4 * o['dump_off']}] + \
                 [{'scalar': 'uint32', 'value': s & 0xffffffff} for s in fills]
        plan.append({'kernel': kidx[key], 'grid': [G, 1, 1], 'block': [128, 1, 1], 'smem': 98304, 'params': params,
                     'clear_outputs': False})
    outs = [{'spec': 'uint32;n=%d' % len(cfgw), 'seed': seed_u32(cfgw), 'role': 'input', 'return': {'mode': 'none'}},
            {'spec': 'uint32;n=%d' % res_n, 'seed': {'fill': 'zeros'}, 'return': {'mode': ret}},
            {'spec': 'uint32;n=%d' % dump_n, 'seed': {'fill': 'zeros'}, 'return': {'mode': ret}}]
    it = {'cubins': cubins, 'func_names': fnames, 'n': 1, 'plan': {'steps': plan}, 'outputs': outs, 'eval_timeout_s': timeout}
    if salvage: it['salvage'] = {'outputs': [1, 2], 'snapshots': 1, 'interval_s': 0.2, 'on_error': True}
    return it, offs
