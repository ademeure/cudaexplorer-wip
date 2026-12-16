"""check_item1.py <sealed record dir> <out.json>

Item (1) of the E0590 maintenance list: re-check the five README statements that still_open (misc2) flagged
against the committed round-3 stores. Read-only. Every number printed comes from a named file of the record
(or, for the pre-replication LDTM-poll file, from git commit 3dab2855; pass --git <repo> to enable that part)."""
import json, os, subprocess, sys

REC, OUT = sys.argv[1], sys.argv[2]
GIT = sys.argv[sys.argv.index('--git') + 1] if '--git' in sys.argv else None
J = lambda p: json.load(open(os.path.join(REC, p)))
item2 = J('x_misc2/res_item2.json')['summ']; item2b = J('x_misc2/res_item2b.json')['summ']; b3 = J('x_misc2/res_b3.json')['summ']
fmt_ws = J('gen/res_fmt_ws.json')['summ']; fmt_ts = J('gen/res_fmt_ts.json')['summ']; fmt_ss = J('gen/res_fmt_ss.json')['summ']
bf16_ss = J('gen/res_bf16_ss.json')['summ']
R = {}
err = lambda o: 'error' in o
trap = lambda o: err(o) and '715' in o['error']

# ---------- (1a) .ws law, M64 row 16+N/4 --------------------------------------------------------------------
def ws_old(M, N):            # README/checkpoint row: M32 12+N/4, M64 16+N/4, M128 48/74/138
    return {32: 12 + N / 4, 64: 16 + N / 4}.get(M, {64: 48, 128: 74, 256: 138}.get(N))
def ws_new(form, M, N):      # max(12+N/4, (M+N)/4 [SS only], N/2+10 [M128 only])
    t = [12 + N / 4]
    if form.endswith('_ss'): t.append((M + N) / 4)
    if M == 128: t.append(N / 2 + 10)
    return max(t)
ts3 = [o for o in item2 if o.get('grp') == 'hws_ts_256' and not err(o)] + [o for o in b3 if not err(o)]
old_miss = [(o['form'], o['M'], o['N'], o['cy'], ws_old(o['M'], o['N'])) for o in ts3 if o['cy'] != ws_old(o['M'], o['N'])]
new_miss = [(o['form'], o['M'], o['N'], o['cy'], ws_new(o['form'], o['M'], o['N'])) for o in ts3 if o['cy'] != ws_new(o['form'], o['M'], o['N'])]
gen_ws = [o for o in fmt_ws if not err(o)]
R['1a_ws'] = dict(round3_ts_cells=len(ts3), old_law_hits=len(ts3) - len(old_miss), old_law_misses=old_miss,
                  new_law_hits=len(ts3) - len(new_miss), new_law_misses=new_miss,
                  m64_ts_cells=[(o['form'], o['N'], o['cy']) for o in ts3 if o['M'] == 64],
                  gen_ws_old_hits=sum(o['cy'] == ws_old(o['M'], o['N']) for o in gen_ws), gen_ws_cells=len(gen_ws),
                  gen_ws_old_misses=[(o['form'], o['M'], o['N'], o['cy'], ws_old(o['M'], o['N'])) for o in gen_ws if o['cy'] != ws_old(o['M'], o['N'])],
                  gen_ws_new_hits=sum(o['cy'] == ws_new(o['form'], o['M'], o['N']) for o in gen_ws),
                  ss_m64_cells=[(o['form'], o['N'], o['cy'], 16 + o['N'] / 4) for o in gen_ws if o['M'] == 64 and o['form'].endswith('_ss')])

# ---------- (1b) i8 at N%16 == 8 ------------------------------------------------------------------------------
i8 = [o for o in item2 + item2b if o.get('kind') in ('s8', 'u8')]
i8_n8 = [o for o in i8 if o['N'] % 16 == 8]
R['1b_i8'] = dict(
    traps_N_ge_40=sorted((o['form'], o['kind'], o['M'], o['N']) for o in i8_n8 if o['N'] >= 40 and trap(o)),
    ran_N_ge_40=sorted((o['form'], o['kind'], o['M'], o['N']) for o in i8_n8 if o['N'] >= 40 and not err(o)),
    n_traps_N_ge_40=sum(1 for o in i8_n8 if o['N'] >= 40 and trap(o)),
    ran_N8_N24_round3=sorted((o['form'], o['kind'], o['M'], o['N'], o['cy'], o['bad']) for o in i8_n8 if o['N'] < 40 and not err(o)),
    gen_i8_N8_N24=sorted((o['form'], o['kind'], o['M'], o['N'], o['cy'], o['bad']) for o in fmt_ss + fmt_ts
                          if o.get('kind') in ('s8', 'u8') and o['N'] in (8, 24) and not err(o)),
    u8_M64_N_ge_40_tried=[(o['form'], o['N']) for o in i8 if o['kind'] == 'u8' and o['M'] == 64 and o['N'] >= 40],
    other_kinds_N16_8_N_ge_40=sorted((o['form'], o['kind'], o['M'], o['N'], o['cy'], o['bad']) for o in item2b
                                     if o.get('kind') not in ('s8', 'u8') and o['N'] % 16 == 8 and not err(o)))

# ---------- (1c) .ws N tried per (form, kind, M) ----------------------------------------------------------------
ws_all = [o for o in fmt_ws + item2 + b3 if 'ws' in o.get('form', '')]
tried = {}
for o in ws_all:
    k = f"{o['form']}/{o['kind']}/M{o['M']}"
    t = tried.setdefault(k, dict(legal=set(), trap=set()))
    (t['trap'] if trap(o) else t['legal'] if not err(o) else set()).add(o['N'])
mult8 = set(range(8, 257, 8))
R['1c_ws_tried'] = {k: dict(legal=sorted(v['legal']), trap=sorted(v['trap']), n_untried_mult8=len(mult8 - v['legal'] - v['trap']))
                    for k, v in sorted(tried.items())}
union_trap = sorted(set().union(*[v['trap'] for v in tried.values()]))
union_legal = sorted(set().union(*[v['legal'] for v in tried.values()]))
R['1c_union'] = dict(trap=union_trap, legal=union_legal, untried=sorted(mult8 - set(union_trap) - set(union_legal)))

# ---------- (1d) TS single_done law ----------------------------------------------------------------------------
def ts_law(kind, N):
    if kind in ('bf16', 'tf32', 'f16'): return 78 if N <= 24 else 70 + N / 2
    if kind == 'e4m3': return 77 if N <= 24 else 69 + N / 2
    if kind == 's8': return 84 if N <= 24 else 75 + N / 2
    if kind in ('mxf8', 'mxf4', 'nvf4'): return 77 if N <= 16 else (72 + N / 2 if N <= 128 else 74 + N / 2)
def ts_old(kind, N):        # max(F, a + 8*floor(N/16))
    F, a = {'bf16': (78, 70), 'tf32': (78, 70), 'f16': (78, 70), 'e4m3': (77, 69), 's8': (84, 75), 'mxf8': (77, 72), 'mxf4': (77, 72), 'nvf4': (77, 72)}[kind]
    return max(F, a + 8 * (N // 16))
ts_r3 = [o for o in item2 if o.get('grp') in ('ts_step8', 'ts_step8_M64') and not err(o)] + \
        [o for o in item2b if o['form'].endswith('_ts') and not err(o)]
ts_gen = [o for o in fmt_ts if not err(o)]
def score(cells, law):
    miss = [(o['form'], o['kind'], o['M'], o['N'], o['single_done'], law(o['kind'], o['N'])) for o in cells if o['single_done'] != law(o['kind'], o['N'])]
    return dict(cells=len(cells), hits=len(cells) - len(miss), misses=miss)
HQI = ('bf16', 'tf32', 'f16', 'e4m3', 's8')   # the old rule was stated for h/q/i TS cells only (74/74 in wf/ana_latency_verified.md)
ts_r3_hqi = [o for o in ts_r3 if o['kind'] in HQI]; ts_gen_hqi = [o for o in ts_gen if o['kind'] in HQI]
old_r3 = score(ts_r3_hqi, ts_old)
by = {}
for m in old_r3['misses']: by.setdefault(f'{m[1]} M{m[2]}', []).append(m[3])
R['1d_ts_single'] = dict(step_law_round3=score(ts_r3, ts_law), step_law_gen=score(ts_gen, ts_law),
                         old_rule_round3=dict(cells=old_r3['cells'], hits=old_r3['hits'], n_misses=len(old_r3['misses']),
                                              misses_by_group={k: sorted(v) for k, v in by.items()}),
                         old_rule_gen_hqi=score(ts_gen_hqi, ts_old),
                         round3_hqi_N16_8_ge40=len([o for o in ts_r3_hqi if o['N'] % 16 == 8 and o['N'] >= 40]))
ss = {(o['M'], o['N']): o['single_done'] for o in bf16_ss if not err(o)}
ts = {(o['M'], o['N']): o['single_done'] for o in item2 if o.get('kind') == 'bf16' and o.get('grp') in ('ts_step8', 'ts_step8_M64') and not err(o)}
R['1d_ss_minus_ts_bf16'] = {f'M{M}': {N: ss[(M, N)] - ts[(M, N)] for N in sorted({n for (m, n) in ts if m == M}) if (M, N) in ss}
                            for M in (64, 128)}

# ---------- (1e) LDTM-poll ---------------------------------------------------------------------------------------
lat = J('gen/res_mm2_lat.json')
pick = lambda L: {o['probe']: (o['first_visible'], o['polls']) for o in L if o['kind'] == 'nvf4' and o['M'] == 128 and o['N'] == 256}
an = J('x_misc2/an_lat4b.json')
law = {tuple(l['key']): l for l in an['laws']}
R['1e_ldtm'] = dict(current_nvf4_M128_N256=pick(lat),
                    lat4b_nvf4_M128_N256=dict(cols=law[('o4_ss', 'nvf4', 128, 256)]['cols'], t0frame=law[('o4_ss', 'nvf4', 128, 256)]['t0frame'],
                                              b_range=law[('o4_ss', 'nvf4', 128, 256)]['b_range']),
                    lat4b_bf16_M128_N256=dict(n_cols=len(law[('h_ss', 'bf16', 128, 256)]['cols']), b_range=law[('h_ss', 'bf16', 128, 256)]['b_range']))
if GIT:
    old = json.loads(subprocess.check_output(['git', '-C', GIT, 'show',
                                              '3dab2855:wiki/experiments/E0580-tcgen05-inline-sass-microbench/gen/res_mm2_lat.json']))
    p = pick(old)
    R['1e_ldtm']['prereplication_3dab2855_nvf4_M128_N256'] = p
    R['1e_ldtm']['prereplication_poll_period'] = (p[255][0] - p[0][0]) / (p[255][1] - p[0][1])
    R['1e_ldtm']['prereplication_slope_107_242'] = (p[255][0] - p[0][0]) / 255

json.dump(R, open(OUT, 'w'), indent=1, default=lambda x: sorted(x) if isinstance(x, set) else str(x))
print(json.dumps(R, indent=1, default=lambda x: sorted(x) if isinstance(x, set) else str(x))[:20000])
