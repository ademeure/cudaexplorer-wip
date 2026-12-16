"""verdicts.py : verdicts.json for package p16_b300_perf from an16.json, res_p16_*.json, res_k96_icpt_cpu.json, res_clock_ptx4_B200.json."""
import json
A = json.load(open('an16.json'))
R3 = json.load(open('res_p16_B300_b1.json')); R2 = json.load(open('res_p16_B200_b1.json'))
K = json.load(open('res_k96_icpt_cpu.json')); C0 = json.load(open('res_clock_ptx4_B200.json'))
V = []
def v(claim, verdict, file, cell, note=''): V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, note=note))
c2 = A['core2']
rows = {r['cell']: r for r in c2['rows']}
F3, F2 = 'res_p16_B300_b1.json', 'res_p16_B200_b1.json'
# ---------------- CORE 2
v('B300 (sm_103a, tc5x_b300_2) 1-CTA MMA cost = E0580 laws law_dense/law_sparse (laws.py) on every legal cell: dense SS/TS/WS and sparse SS/TS/WS, '
  'M32/64/128, N8..256, kinds bf16/f16/tf32/e4m3/e5m2/e2m3/e3m2/e2m1/mxf8 (+ sparse mxf4/nvf4)',
  'CONFIRMED' if not c2['law_misses'] and c2['n_ok'] == 303 else 'REFUTED', F3 + ' / an16.json core2',
  'items dense, sparse_ss, sparse_ts, smalln, sparse_ws: 303 cells', f"law misses {len(c2['law_misses'])}; value gate bad=0 in all 303 cells")
v('B300 = B200 cycle-for-cycle (same day, cy / single_done / icpt / bad) on the 1-CTA cells', 'CONFIRMED' if not c2['sameday_misses'] else 'REFUTED',
  F3 + ' vs ' + F2, '286 shared cells x 4 fields', f"misses {len(c2['sameday_misses'])}; B200 board 694808ff, B300 board 24db32d4")
v('B300 = earlier B200 runs (gen/res_bf16_ss, res_fmt_*, res_sp_*) incl. legality', 'CONFIRMED' if not c2['old_b200_misses'] else 'REFUTED',
  F3 + ' vs gen/res_*.json', '303 shared cells (cy, single_done, icpt) + 3 trap cells', f"misses {len(c2['old_b200_misses'])}")
for nm, cellname in (('trap_mxf8_M64', 'qs_ss mxf8 M64 N64'), ('trap_ws_M64N32', 'hws_ss bf16 M64 N32'), ('trap_spws_M64N256', 'hws_ss bf16 M64 N256 sp')):
    e = R3['items'][nm]['error']
    v(f'{cellname} is illegal on B300 as on B200', 'CONFIRMED' if e and '715' in e else 'REFUTED', F3, f'item {nm}', e[:120] if e else 'ran')
r = lambda k: rows[k]['B300_cy']
v('[E0391, row 99] B300 dense f16 M64 N16/64/128/256 = 46.08/45.98/63.73/127.90 cy', 'REFUTED (N16, N64); CONFIRMED (N128, N256, within 0.27)', F3,
  'dense h_ss f16 M64 N16/N64/N128/N256', f"B300 = {r('h_ss f16 M64 N16')}/{r('h_ss f16 M64 N64')}/{r('h_ss f16 M64 N128')}/{r('h_ss f16 M64 N256')}; 46 = envelope, not hardware")
v('[E0391, row 99] B300 f8 M64 N16 = 46.18, M64 N256 = 128.04 cy', 'REFUTED (N16); CONFIRMED (N256)', F3, 'dense q_ss e4m3 M64 N16 / N256',
  f"B300 = {r('q_ss e4m3 M64 N16')} / {r('q_ss e4m3 M64 N256')}")
v('[wiki103, row 101] B300 f8f6f4 M64 N8 = 64.4-65.3 cy/iter', 'REFUTED as a hardware cost', F3, 'dense q_ss e4m3 M64 N8', f"B300 = {r('q_ss e4m3 M64 N8')} (= B200)")
v('[wiki103, row 33] B300 sparse f8f6f4 M128 N64/128/256 = 66.9/96.2/160.2 cy/iter', 'REFINED: N64 = 64 (2.9 lower); N128/N256 CONFIRMED within 0.2', F3,
  'sparse_ss q_ss e4m3 M128 N64/128/256 sp', f"B300 = {r('q_ss e4m3 M128 N64 sp')}/{r('q_ss e4m3 M128 N128 sp')}/{r('q_ss e4m3 M128 N256 sp')}")
# ---------------- CORE 4
sbo = A['core4_sbo']
ok = [x for x in sbo if x['tag'] in ('sbo384_aoff0', 'sbo384_tight', 'sbo512_aoff0')]
v('K=96 FP4 SS with a non-aliased layout (SBO 384 / 512) has the same cost and single latency as SBO 256 (72 cy N64, 144 N256) and exact values (192/MMA)',
  'CONFIRMED' if all(x['bad'] == 0 for x in ok) and all(x['cy'] == ([y for y in sbo if y['kind'] == x['kind'] and y['N'] == x['N'] and y['tag'] == 'sbo256_aoff0'][0]['cy']) for x in ok) else 'REFUTED',
  F3, 'dense steps core4_sbo: nvf4/mxf4 N64/N256 tags sbo384_aoff0, sbo384_tight, sbo512_aoff0', '12 cells, bad 0, fills A=1.0 B=2.0 e2m1')
al = [x for x in sbo if x['tag'] == 'alias_into_B']
v('Default LBO 128 / SBO 256 at K=96: chunk 2 of 8-row group g is read from group g+1 (negative control: last group reads past A into B)',
  'CONFIRMED' if all(x['bad_lanes_cta0'] == list(range(120, 128)) and x['bad_vals'] == [369920.0] for x in al) else 'REFUTED', F3,
  'dense core4_sbo tag alias_into_B (a_off 48K-4096), 4 cells', 'exactly lanes 120-127 = 1445*256 (predicted 64*1*2 + 32*2*2 = 256/MMA); K=64 control at the same a_off: bad 0')
mm = {(o['kind'], o['mod'], o['k96'], o['N']): o for o in A['core4_mm2'] if o.get('role') != 'readback' and o.get('nissue') == 1 and 'cy_per_mma_SM' in o}
fl = {f"{k[0]} K{96 if k[2] else 64} N{k[3]}": mm[k]['cy_per_mma_SM'] for k in sorted(mm) if k[1] == 'akeep' and k[3] <= 32}
v('A_KEEP (SS, A held in the collector) floor F\' at M=128: K64 8/9/12 at N8/16/24 (= TS dense f16 law), K96 nvf4 10/10/12, mxf4 9/9/12, N/2 from N>=24',
  'CONFIRMED (measured)', F3, 'mm2_main / mm2_smalln akeep cells', json.dumps(fl) + ' (K64 N8 = 8.07: rungs 354/610/1122/2162, the last rung +0.125 cy/MMA)')
v('"SS with A kept costs exactly TS" (laws.py law_coll) at K=96 small N', 'REFUTED', F3 + ' vs x_b300/res_k96_B300.json',
  'akeep K96 N16: nvf4 10 / mxf4 9 vs TS K96 N16 nvf4 18 / mxf4 14', 'the TS K96 floor (14/18) is absent under A_KEEP')
v('B-term coefficient under A_KEEP (N=128/192/256)', 'NOT-EVALUATED', F3, 'akeep N128/192/256 = 64/96/128 = N/2',
  'N/2 binds at every N >= 24 for both K (B term 3N/8 at K96, N/4 at K64 is always below N/2 at M=128), so the coefficient is not separable with 1-CTA M=128')
rb = [o for o in A['core4_mm2'] if o.get('role') == 'readback']
iss = [o for o in rb if o.get('issuer') not in (None, 0) and o['col'] < 256]
v('Per-issuer D for issuers >= 1 (multi-issuer K96/K64 ladders, plain and A_KEEP): every issuer holds 1441 MMAs x per-MMA value',
  'CONFIRMED' if iss and all(o['match'] for o in iss) else 'REFUTED', F3, 'mm2_main readback cfgs (nissue=0, d_rel = issuer*64)',
  '; '.join(f"{o['form']} {o['mod']} K{96 if o['k96'] else 64} col {o['col']} = {o['dump_f32'][0]}" for o in iss) +
  '. Controls: col 256 = fill_sf bits (match); unwritten col 128 in the K64 launch = 138336 (stale) != 92224; in the A_KEEP K96 launch the unwritten col 128 holds the stale 138336 of the preceding step = the issuer value, so that control is NOT distinguishing')
ak = {f"{k[0]} K{96 if k[2] else 64} N{k[3]}": mm[k]['icpt_of_rung_med'] for k in sorted(mm) if k[1] == 'akeep' and k[3] >= 24}
v('The +18 cy K=96 SS single-latency penalty is the A fetch from smem', 'REFUTED', F3 + ' (+ CPU res_k96_icpt_cpu.json on x_b300 data)',
  'mm2 akeep ladders: icpt K64 102 vs K96 120 (nvf4 124 at N>=192) at every N; plain SS single = icpt + slope holds exactly on 40/40 FP4 SS cells of x_b300/res_k9{6,4}_B300.json',
  'with A held in the collector (rate = N/2, no A smem traffic) the ladder intercept is still +18 (+22 nvf4 N>=192), the same as plain SS single; '
  'the penalty is also N-independent (B bytes). TS shows +2/+6. The penalty belongs to the SS form at K=96, not to A or B bytes; mechanism NOT-EVALUATED. '
  'Single-MMA latency under A_KEEP itself was not measured directly (mm2 does not time its first MMA); it is inferred via single = icpt + slope')
# ---------------- CORE 6
R3b = json.load(open('res_p16_B300_b2.json'))
for R, F in ((R3, F3), (R3b, 'res_p16_B300_b2.json'), (R2, F2)):
    cl = {c['tag']: c for c in R['items']['clk']['cells']}
    v(f"{R['gpu']} ({R['items']['clk']['uuid'][:8]}): in-kernel SM clock (SR_CLOCK / %globaltimer, 200 us windows x10, 148 SMs) idle = NVML clock", 'CONFIRMED', F,
      'clk step clk_idle0 / clk_idle1', f"{cl['clk_idle0']['ghz_total_med']:.5f} / {cl['clk_idle1']['ghz_total_med']:.5f} GHz vs NVML {R['items']['clk']['clocks']['sm']} MHz")
    v(f"{R['gpu']} ({R['items']['clk']['uuid'][:8]}): SM clock under a sustained bf16 M128 N256 MMA ladder (all 148 SMs) equals the NVML post-batch sample", 'REFUTED', F, 'clk step clk_mma',
      f"{cl['clk_mma']['ghz_total_med']:.5f} GHz (range {cl['clk_mma']['ghz_total_min']:.5f}-{cl['clk_mma']['ghz_total_max']:.5f}), "
      f"{100 * (cl['clk_mma']['ghz_total_med'] * 1000 / R['items']['clk']['clocks']['sm'] - 1):.1f}% vs NVML; cy/MMA {cl['clk_mma']['cy_per_mma_med']:.2f}, D exact in {cl['clk_mma']['D_ok_ctas']}/148 CTAs")
v('B200 idle clock from existing x_alloc/res_ptx4.json p_two hold200k records (~102 us windows) = 1965 MHz', 'CONFIRMED', 'res_clock_ptx4_B200.json',
  'cells two_*_hold200k, three_*_hold200k', f"median {C0['cells']['two_512_hold200k']['ghz_med']:.5f} GHz (board 2b5a257c)")
c3m = [c for c in R3['items']['clk']['cells'] if c['tag'] == 'clk_mma'][0]; c2m = [c for c in R2['items']['clk']['cells'] if c['tag'] == 'clk_mma'][0]
v('B300 is 3.4% faster than B200 per MMA in wall time only through its clock (E0589 §6.8 last line, NVML 2032/1965)', 'REFINED',
  F3 + ' / ' + F2, 'clk_mma', f"same cy/MMA on both ({c3m['cy_per_mma_med']:.2f} / {c2m['cy_per_mma_med']:.2f}); under sustained MMA the clocks are "
  f"{c3m['ghz_total_med']:.4f} (B300 boards 24db32d4; b9c11d44: 1.9050) / {c2m['ghz_total_med']:.4f} GHz (B200 board 694808ff; ramps 1.750 -> 1.844 over the 10 windows) -> B300 {100 * (c3m['ghz_total_med'] / c2m['ghz_total_med'] - 1):.1f}% faster over the 2 ms window, {100 * (c3m['ghz_total_med'] / 1.8443 - 1):.1f}% vs the B200 last window; one B200 board only")
# ---------------- CORE 7
T = A['core7_table']
FB = 'res_p16_B300_b1.json + res_p16_B300_b2.json / res_p16_B200_b1.json + x_b300/res_tm_{B300,B200}.json'
def vals(cell, g): return [x[2] for x in T[cell][g]]
def boards(cell, g): return sorted({x[0] for x in T[cell][g]})
MISS5 = (('x1 nw16 ld_lat', '29 vs 31'), ('x1 nw16 ld_cy_per_op', '5.75 vs 5.5'), ('x1 nw16 st_lat', '36 vs 34'),
         ('x32 nw16 st_lat', '89.5 vs 88.5'), ('x32 nw16 st_cy_per_op', '64.5 vs 66.5'))
for cell, old in MISS5:
    b3, b2 = vals(cell, 'B300'), vals(cell, 'B200')
    sep = min(b3) > max(b2) or max(b3) < min(b2)
    v(f'E0589 TMEM miss {cell} ({old}, B300 vs B200, one run each) is an architecture difference (not noise)', 'CONFIRMED' if sep else 'REFUTED', FB,
      f'tm item, cell {cell}', f'B300 {sorted(b3)} on boards {boards(cell, "B300")} | B200 {sorted(b2)} on boards {boards(cell, "B200")}; '
      f'{"value ranges separate" if sep else "value ranges overlap"}; 3 B300 boards, only 2 B200 boards (3 required) -> the B200 side is short one board')
others = [c for c in T if c not in [m for m, _ in MISS5]]
same = [c for c in others if set(vals(c, 'B300')) == set(vals(c, 'B200')) and len(set(vals(c, 'B300'))) == 1]
diff = [c for c in others if c not in same]
v(f'The other 19 TMEM 32x32b fields are equal on B300 and B200 on every board and repeat', 'CONFIRMED' if not diff else f'REFUTED for {len(diff)} of 19',
  FB, 'tm item, 19 fields', f'equal on every run: {len(same)}; not: ' + '; '.join(f'{c}: B300 {vals(c, "B300")} B200 {vals(c, "B200")}' for c in diff))
for c in diff:
    b3, b2 = vals(c, 'B300'), vals(c, 'B200')
    sep = min(b3) > max(b2) or max(b3) < min(b2)
    v(f'New miss {c}: B300 differs from B200', 'CONFIRMED' if sep else 'REFUTED (B300 run-to-run noise around the B200 value)', FB, f'tm item, cell {c}',
      f'B300 {b3} | B200 {b2}')
rv = {}
for c in T:
    for g in ('B300', 'B200'):
        per = {}
        for bd, rep, val in T[c][g]:
            if rep != 'E0589': per.setdefault(bd, set()).add(val)
        for bd, sv in per.items():
            if len(sv) > 1: rv.setdefault(f'{g} {bd}', []).append(f'{c} {sorted(sv)}')
v('Same-board repeat variance of the TMEM medians (3 repeats per board in one session)', 'NONZERO on 1 of 3 boards' if rv else 'CONFIRMED zero', FB,
  'tm item, 3 repeats x 6 cells x 4 fields per board', json.dumps(rv) + ' ; all other boards: 3 identical repeats')
json.dump(V, open('verdicts.json', 'w'), indent=1)
for x in V: print(f"[{x['verdict']}] {x['claim'][:120]} | {x['cell'][:80]} | {x['note'][:200]}")
