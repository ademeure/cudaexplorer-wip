"""recompute_hm3.py <E0589 record dir> <out.json>

H-M3 maintenance (follow-up E0591): the 14 rates.json cells of the sealed E0590 (sealed as E0589 on its branch) whose published per-SM cy is
median-over-CTAs(per-CTA OLS slope) / 2 instead of the record's rule (rates.json note + README §0.3):
    per-SM cy = OLS slope of (M = ladder_mma, elapsed = CTA-median per-rung done time) / divisor.

Three independent derivations per cell, all read-only on the sealed record:
  A. from rates.json alone: OLS(M, per_warp[0].elapsed) / divisor            -> cy_rule (the corrected value)
  B. from x_misc2/raw/raw_two_0.json, raw_two_ak_0.json (inline zlib+b64 KernelBox outputs), decoded with
     the producer's own layout (x_misc2/sw_coll2.py 'two' branch, x_misc2/sw_two_ak.py):
       per CTA b, cell c: R = words[64*(b*n + c) : +64]; rung p done = median_q R[2*(p*4+q)+1] (3 reps);
       rung medians over CTAs -> must equal stored rung_done_med; OLS of them / 2 -> must equal A;
       median of per-CTA slopes / 2 -> must equal the published cy (reproduces the old value).
  C. diagnostics: per-CTA slope range, mean of per-CTA slopes / 2, OLS intercept and max |resid| on the
     rung medians, and the 3-rung OLS (rungs 64..256 MMAs) / 2 for cells whose first rung did not overlap.
Pure python (no numpy) so the arithmetic is closed-form OLS as in x_misc2/sweep.py:lsq.
"""
import base64, json, os, statistics, struct, sys, zlib

REC = sys.argv[1]
OUT = sys.argv[2]


def ols(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))


def words(entry):
    raw = base64.b64decode(entry['data'])
    if entry.get('encoding', '').startswith('zlib'):
        raw = zlib.decompress(raw)
    return list(struct.unpack('<%dI' % (len(raw) // 4), raw))


# ---- A: rates.json -------------------------------------------------------------------------------
rates = json.load(open(os.path.join(REC, 'rates.json')))['records']
summary = {'n_records': len(rates), 'exact_1e-9': 0, 'misses': []}
for i, r in enumerate(rates):
    k = r.get('divisor') or 1
    s = ols(r['M'], r['per_warp'][0]['elapsed'])[0] / k
    if abs(s - r['cy']) < 1e-9:
        summary['exact_1e-9'] += 1
    else:
        summary['misses'].append(r['id'])

# ---- B: raw re-derivation ------------------------------------------------------------------------
# cell order exactly as the producers build items: groups keyed (function, grid), 6 cells per item, in insertion order.
TWO = []   # (meta, function)
for want, grid in ((1, 148), (2, 296)):
    for N in (16, 64, 128, 256): TWO.append((dict(form='h_ss', M=128, N=N, want=want, grid=grid), 'two_h_ss'))
    for N in (64, 256): TWO.append((dict(form='h_ss', M=64, N=N, want=want, grid=grid), 'two_h_ss'))
    for N in (16, 64, 128): TWO.append((dict(form='h_ts', M=128, N=N, want=want, grid=grid), 'two_h_ts'))
TWO_AK = []
for want, grid in ((1, 148), (2, 296)):
    for N in (16, 32, 64): TWO_AK.append((dict(form='h_ss_ak', M=128, N=N, want=want, grid=grid), 'two_h_ss_ak'))
    for N in (16, 64): TWO_AK.append((dict(form='h_ss_ak', M=64, N=N, want=want, grid=grid), 'two_h_ss_ak'))

LAD = (2, 4, 8, 16); XS = [16 * l for l in LAD]


def rederive(cells, rawfile, resfile, src):
    groups = {}
    order = []
    for meta, func in cells:
        key = (func, meta['grid'])
        if key not in groups: groups[key] = []; order.append(key)
        groups[key].append(meta)
    items = []
    for key in order:
        cl = groups[key]
        for i in range(0, len(cl), 6): items.append((cl[i:i + 6], key[1]))
    raw = json.load(open(os.path.join(REC, 'x_misc2', 'raw', rawfile)))
    res = json.load(open(os.path.join(REC, 'x_misc2', resfile)))['cells']
    assert len(raw['results']) == len(items), (rawfile, len(raw['results']), len(items))
    out = []; idx = 0
    for (grp, G), rr in zip(items, raw['results']):
        assert rr.get('ok'), rawfile
        assert rr['kernels'][0]['cubin_sha256'] == json.load(open(os.path.join(REC, 'x_misc2', resfile)))['sha']
        w = words(rr['outputs'][1]); n = len(grp)
        assert len(w) == 64 * n * G, (len(w), n, G)
        for c, meta in enumerate(grp):
            per = []
            for b in range(G):
                R = w[64 * (b * n + c): 64 * (b * n + c) + 64]
                per.append([statistics.median([R[2 * (p * 4 + q) + 1] for q in range(3)]) for p in range(4)])
            slopes = [ols(XS, ys)[0] for ys in per]
            med = [statistics.median(ys[p] for ys in per) for p in range(4)]
            pub = res[idx]
            assert all(pub[k] == meta[k] for k in ('form', 'M', 'N', 'want', 'grid')), (pub, meta)
            if meta['want'] == 2:
                k = 2
                b4, a4, r4 = ols(XS, med)
                b3 = ols(XS[1:], med[1:])[0]
                rid = f"{src}:cells/{idx}[form={meta['form']},M={meta['M']},N={meta['N']}]"
                rrec = next(r for r in rates if r['id'] == rid)
                cy_rates_rule = ols(rrec['M'], rrec['per_warp'][0]['elapsed'])[0] / rrec['divisor']
                out.append(dict(
                    id=rid, form=meta['form'], M=meta['M'], N=meta['N'], ctas=G,
                    ladder_mma=XS, rung_done_med_raw=med, rung_done_med_stored=pub['rung_done_med'],
                    rungs_match=[float(x) for x in med] == [float(x) for x in pub['rung_done_med']],
                    old_cy_published=pub['cy_per_mma_SM'],
                    old_cy_reproduced_from_raw=statistics.median(slopes) / k,
                    old_reproduces=abs(statistics.median(slopes) / k - pub['cy_per_mma_SM']) < 1e-9,
                    new_cy_rule=b4 / k,
                    new_cy_rule_from_rates_json=cy_rates_rule,
                    new_matches_rates_json=abs(b4 / k - cy_rates_rule) < 1e-9,
                    delta_new_minus_old=b4 / k - pub['cy_per_mma_SM'],
                    new_per_cta_slope=b4, ols_intercept=a4, ols_max_abs_resid=r4,
                    diag_per_cta_slope_min=min(slopes), diag_per_cta_slope_max=max(slopes),
                    diag_mean_per_cta_slope_div2=statistics.mean(slopes) / k,
                    diag_ols_rungs_64_256_div2=b3 / k,
                    rates_json_note=rrec.get('note')))
            idx += 1
    return out


cells = rederive(TWO, 'raw_two_0.json', 'res_two.json', 'x_misc2/res_two.json')
cells += rederive(TWO_AK, 'raw_two_ak_0.json', 'res_two_ak.json', 'x_misc2/res_two_ak.json')
summary['n_recomputed'] = len(cells)
summary['all_rungs_match_raw'] = all(c['rungs_match'] for c in cells)
summary['all_old_reproduced_from_raw'] = all(c['old_reproduces'] for c in cells)
summary['all_new_match_rates_json_rule'] = all(c['new_matches_rates_json'] for c in cells)
summary['recomputed_ids_equal_misses'] = sorted(c['id'] for c in cells) == sorted(summary['misses'])
summary['max_abs_delta'] = max(abs(c['delta_new_minus_old']) for c in cells)
summary['notes_misstating_estimator'] = [c['id'] for c in cells if c['rates_json_note'] and c['rates_json_note'].startswith('per-SM cy = OLS')]
json.dump(dict(rule='per-SM cy = OLS slope of (ladder_mma, CTA-median rung_done_med) / divisor (rates.json note; README §0.3 line 182)',
               record=os.path.abspath(REC), summary=summary, cells=cells), open(OUT, 'w'), indent=1)
print(json.dumps(summary, indent=1))
print(f"{'id':62s} {'old':>10s} {'new':>10s} {'delta':>8s} {'3-rung':>9s}")
for c in cells:
    print(f"{c['id']:62s} {c['old_cy_published']:10.3f} {c['new_cy_rule']:10.3f} {c['delta_new_minus_old']:+8.3f} {c['diag_ols_rungs_64_256_div2']:9.3f}")
