"""an_tl.py: laws + retrodiction over res_tl.json (TMEM LD/ST ladders, artifact tc5x_tmcp2_1). Writes laws_tl.json.
Cost units U per op (32x32b column-equivalents, prior law): 32x32b.xN = N, 16dp64bit.xN = 2N, 16dp256bit.xN = 16N.
Measured quantity: per-warp marginal interval between the last two rungs, (e(32) - e(16)) / 16, of
  (a) per-warp elapsed medians ('warp') and (b) the SM window (max t1 - min t0 over the active warps of a CTA; 'window').
Laws (m = active warps in the busiest sub-partition (SP = warp % 4); k = register sets):
  LD single-warp interval  T1 = max(L / k, U / 2) with L = max(11, 10 + U/2)  (k <= 4; k = 8 is scoreboard-limited, excluded)
  LD per-warp interval     T  = max(T1, m * max(1, U / 2))       (per-SP pipe: max(1, U/2) cy per op, shared by the SP's warps)
  ST per-warp interval     T  = m * max(1, U / 2)
Hit if |measured - T| <= 0.05 T + 0.3 (window marginal)."""
import json
from run_tl import CONFIGS
from gen_t2 import TSH
UNITS = {'s32': 1, 'd64': 2, 'd256': 16}
rows = [r for r in json.load(open('res_tl.json')) if 'error' not in r]
out, hits, misses, excluded = [], 0, [], []
for r in rows:
    k = r['kernel']; fam = k.split('_')[0]; n = TSH[k][1]; sets = TSH[k][5]
    U = UNITS[fam] * n
    act = [w for w in range(16) if (r['mask'] >> w) & 1]
    m = max(sum(1 for w in act if w % 4 == q) for q in range(4))
    e, wi = r['rung_elapsed_med'], r['rung_window_med']
    L = max(11, 10 + U / 2)
    pred = {}
    pred['ld'] = None if sets > 4 else max(max(L / sets, U / 2), m * max(1, U / 2))
    pred['st'] = m * max(1, U / 2)
    row = dict(kernel=k, config=r['config'], U=U, sets=sets, m_per_SP=m, nw=len(act))
    for kind in ('ld', 'st'):
        mw = (e[f'{kind}32'] - e[f'{kind}16']) / 16; mwin = (wi[f'{kind}32'] - wi[f'{kind}16']) / 16
        row[f'{kind}_marg_warp'] = mw; row[f'{kind}_marg_window'] = mwin; row[f'{kind}_lsq_window'] = r[f'{kind}_cy_per_op_window']
        row[f'{kind}_lsq_resid_window'] = r[f'{kind}_resid_window']
        row[f'{kind}_pred'] = pred[kind]
        row[f'{kind}_SM_cols_per_cy_marg'] = len(act) * (r['cols_per_op']) / mwin if mwin > 0 else None
        if pred[kind] is None:
            excluded.append((k, r['config'], kind)); row[f'{kind}_verdict'] = 'excluded (k=8, scoreboard-limited)'; continue
        ok = abs(mwin - pred[kind]) <= 0.05 * pred[kind] + 0.3
        row[f'{kind}_verdict'] = 'hit' if ok else 'MISS'
        if ok: hits += 1
        else: misses.append((k, r['config'], kind, round(mwin, 3), pred[kind]))
    out.append(row)
summary = dict(hits=hits, misses=len(misses), missed=misses, excluded=len(excluded),
               note='window marginal slope between rungs 16 and 32 ops; tolerance 5% + 0.3 cy')
json.dump(dict(summary=summary, cells=out), open('laws_tl.json', 'w'), indent=1)
print(json.dumps(summary, indent=1))
for row in out:
    print(f"{row['kernel']:12s} {row['config']:12s} U={row['U']:3d} k={row['sets']} m={row['m_per_SP']} | LD marg win {row['ld_marg_window']:7.3f} pred {row['ld_pred']} {row['ld_verdict'][:4]} | "
          f"ST marg win {row['st_marg_window']:7.3f} warp {row['st_marg_warp']:7.3f} pred {row['st_pred']} {row['st_verdict'][:4]} SMcols/cy {row['st_SM_cols_per_cy_marg']:.2f}")
