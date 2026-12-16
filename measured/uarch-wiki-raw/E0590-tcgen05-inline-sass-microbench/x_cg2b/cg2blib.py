"""cg2blib: cfg rows, items, decode and summaries for the x_cg2b instrument (gen_cg2b.py)."""
import sys, json, statistics, struct, os, time
X = '<scratch>/tc5/x_cg2b'
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, X)
from kbrun import *
from cfglib import cfg as cfg16, f32bits, idesc_dense, idesc_bs
from kinds import KINDS

NCL = 74
SENT = 0xdeadbeef
U8 = lambda xs: sum((x & 0xff) << (8 * i) for i, x in enumerate(xs))

def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs); sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx; a = my - b * mx
    return b, a, max(abs(y - (a + b * x)) for x, y in zip(xs, ys))

def s32(x):
    x &= 0xffffffff
    return x - (1 << 32) if x >= (1 << 31) else x

def cell(kind, M, N, ts=False, sparse=False, ladder=(2, 4, 8, 16), nreps=3, short=(1, 1, 1, 1), spre=2, mode=0,
         M1=128, N1=None, d1=128, W=None, expect=None, skip_check=False, form=None, idesc=None, tag='', desc=None):
    """returns (form, fills, meta, row32)"""
    base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
    form = form or (base + ('_ts' if ts else '_ss'))
    idw = idesc if idesc is not None else idf(M, N)
    if sparse: idw |= 4
    if W is None: W = N if (sparse or M == 256) else N // 2
    half = sparse and M == 128
    e = exp if expect is None else expect
    row = cfg16(idw, expect=e, expect_int=isint, ladder=ladder, nreps=nreps, half_lanes=half, skip_check=skip_check,
                meta_rel=256 if sparse else 0xffffffff, single=0, **({'a_desc': desc, 'b_desc': desc} if desc else {}))
    N1 = N1 or N
    id1 = idf(M1, N1)
    e1 = (exp & 0xffffffff) if isint else f32bits(exp)
    ext = [W, SENT, mode, id1, d1, N1 if mode else 0, e1, spre, U8(short), 3] + [0] * 6
    meta = dict(kind=kind, M=M, N=N, form='cg2b_' + form, ts=ts, sparse=sparse, W=W, mode=mode, ladder=list(ladder), nreps=nreps,
                short=list(short), spre=spre, half=half, isint=isint, exp=e, tag=tag)
    if mode: meta.update(M1=M1, N1=N1, d1=d1)
    return form, (fill, fill, fsf), meta, row + ext

def host_nmma(meta):
    n = 1
    if not (meta['mode'] & 2):
        n += sum(x * 16 for x in meta['ladder']) * meta['nreps'] + sum(meta['short'])
        if meta['spre'] != 0xff: n += meta['spre'] * 16 + 32
    n1 = 0
    if meta['mode'] & 3: n1 = 1 + sum(x * 16 for x in meta['ladder']) * meta['nreps']
    return n, n1

def make_items(cub, cells, per_item=8, timeout=20.0, isolate=False):
    """cells: list of (form, fills, meta, row). Groups cells by (form, fills) in chunks of per_item (1 if isolate)."""
    from collections import OrderedDict
    groups = OrderedDict()
    for form, fills, meta, row in cells: groups.setdefault((form, fills), []).append((meta, row))
    items, metas = [], []
    step = 1 if isolate else per_item
    for (form, fills), cl in groups.items():
        for i in range(0, len(cl), step):
            grp = cl[i:i + step]
            items.append(item(cub, 'cg2b_' + form, [w for _, r in grp for w in r], len(grp), list(fills), grid=148,
                              timeout=timeout, res_words=256 * len(grp) * NCL, dump_words=128 * len(grp) * NCL))
            metas.append(grp)
    return items, metas

def inline_salvage(raw):
    """salvage snapshot outputs are volume blobs that expire after 300 s: fetch and inline them now (zlib+b64)."""
    import base64, zlib
    for r in raw.get('results') or []:
        sv = r.get('salvage') or (r.get('error_envelope') or {}).get('salvage')
        if not sv: continue
        for snap in sv.get('snapshots') or []:
            for e in snap.get('outputs') or []:
                if isinstance(e, dict) and e.get('encoding') == 'volume':
                    try:
                        b = fetch(e); e['data'] = base64.b64encode(zlib.compress(b, 6)).decode(); e['encoding'] = 'zlib+b64'; e['inlined_from'] = e.pop('file')
                    except Exception as ex:
                        e['inline_error'] = str(ex)[:200]

def run_items(items, metas, tag, maxbytes=34e6):
    """submit in chunks under the 40-MB batch limit; save every raw batch result; returns list of (grp, result)."""
    out = []
    sz = max(len(json.dumps(it)) for it in items)
    chunk = max(1, min(48, int(maxbytes // sz)))
    for b0 in range(0, len(items), chunk):
        t0 = time.time()
        raw = run_batch(items[b0:b0 + chunk], label=f'{tag}_{b0}')
        inline_salvage(raw)
        fn = f'{X}/raw/{tag}_{b0}.json'
        json.dump(raw, open(fn, 'w'))
        res = raw.get('results')
        if not res:
            sys.stderr.write(f'[{tag}] batch {b0} returned no results: {json.dumps(raw)[:300]}\n')
            for grp in metas[b0:b0 + chunk]: out.append((grp, {'ok': False, 'error': 'NO_RESULTS ' + json.dumps(raw)[:200]}, fn))
            continue
        for grp, r in zip(metas[b0:b0 + chunk], res): out.append((grp, r, fn))
        sys.stderr.write(f'[{tag}] batch {b0}: {len(res)} results in {time.time() - t0:.0f}s\n')
    return out

def decode(res_words, dump_words, ncfg):
    """-> [cfg][cluster] = dict(r0=128 words, r1=128 words, d0=64, d1=64)"""
    D = []
    for c in range(ncfg):
        per = []
        for k in range(NCL):
            b = 256 * (k * ncfg + c); d = 128 * (k * ncfg + c)
            per.append(dict(r0=res_words[b:b + 128], r1=res_words[b + 128:b + 256], d0=dump_words[d:d + 64], d1=dump_words[d + 64:d + 128]))
        D.append(per)
    return D

def ping_offset(d0, d1):
    """rank1 - rank0 clock offset from the min-RTT ping round; returns (offset, rtt)"""
    best = None
    for k in range(8):
        T0, T2, T1 = d0[40 + k], d0[48 + k], d1[40 + k]
        rtt = (T2 - T0) & 0xffffffff
        off = s32(T1 - T0) - rtt / 2.0
        if best is None or rtt < best[1]: best = (off, rtt)
    return best

def med(xs): return statistics.median(xs)

def summarise_cell(meta, per):
    o = dict(meta)
    n_host, n1_host = host_nmma(meta)
    lad = [x for x in meta['ladder'] if x]
    xs = [x * 16 for x in lad]
    nreps = meta['nreps']
    cl = []
    for k, P in enumerate(per):
        r0, r1, d0, d1 = P['r0'], P['r1'], P['d0'], P['d1']
        off, rtt = ping_offset(d0, d1)
        if meta['mode'] & 4:   # roles swapped: rank 1 issued; express everything as (issuer, peer) in the issuer clock
            r0, r1, d0, d1 = r1, r0, d1, d0; off = -off
        c = dict(cluster=k, smid0=r0[115], smid1=r1[115], off=off, rtt=rtt,
                 bad=[r0[108], r0[109], r1[108], r1[109], r1[110]], nmma=[r0[111], r1[111], r1[112]], v=[r0[113], r0[114], r1[113], r1[114], r1[119]],
                 tag=[r0[117], r1[117], r0[118], r1[118], r0[116], r1[116]])
        done, iss, d1o, d1b, own_done, own_iss = [], [], [], [], [], []
        pi = 0
        for p in range(4):
            if not meta['ladder'][p]: continue
            dd, ii, rr, rb, od, oi = [], [], [], [], [], []
            for r in range(nreps):
                i = p * 4 + r
                t0 = r0[4 * i]; t1 = r0[4 * i + 1]; t2 = r0[4 * i + 2]
                tb0 = r0[64 + i]; tb1 = r1[64 + i]
                dd.append(s32(t2 - t0)); ii.append(s32(t1 - t0))
                # rank 1 2-CTA arrival, in rank-0 clock, relative to rank-0 t0
                rr.append(s32((tb1 + r1[4 * i + 2]) - tb0 - t0) - off)
                rb.append(s32(r1[4 * i + 2] - t0))
                od.append(s32(r1[4 * i + 3] - r1[4 * i])); oi.append(s32(r1[4 * i + 1] - r1[4 * i]))
            done.append(med(dd)); iss.append(med(ii)); d1o.append(med(rr)); d1b.append(med(rb)); own_done.append(med(od)); own_iss.append(med(oi))
            if k == 0: c.setdefault('reps_done', []).append(dd); c.setdefault('reps_r1', []).append(rr)
        c.update(done=done, iss=iss, done_r1=d1o, done_r1_bar=d1b, own_done=own_done, own_iss=own_iss)
        if len(set(xs)) >= 2 and not (meta['mode'] & 2):
            c['slope'], c['icpt'], c['resid'] = lsq(xs, done)
            c['slope_iss'] = lsq(xs, iss)[0]
            c['slope_r1'], c['icpt_r1'], _ = lsq(xs, d1o)
        if len(set(xs)) >= 2 and (meta['mode'] & 3):
            c['own_slope'], c['own_icpt'], c['own_resid'] = lsq(xs, own_done)
            c['own_slope_iss'] = lsq(xs, own_iss)[0]
        # short section
        sh = []
        for r in range(4):
            n = meta['short'][r]
            if not n or (meta['mode'] & 2): continue
            t0, t1, t2, tc = r0[80 + 4 * r], r0[81 + 4 * r], r0[82 + 4 * r], r0[83 + 4 * r]
            tb0, tb1 = r0[96 + r], r1[96 + r]
            a1 = s32((tb1 + r1[82 + 4 * r]) - tb0 - t0) - off
            sh.append(dict(n=n, done=s32(t2 - t0), iss=s32(t1 - t0), commit_arr0=s32(t2 - tc), done_r1=a1, commit_arr1=a1 - s32(tc - t0)))
        c['short'] = sh
        # clear
        c['clear'] = dict(done=s32(r0[102] - r0[100]), commit_arr0=s32(r0[102] - r0[103]))
        # stamps
        if meta['spre'] != 0xff and not (meta['mode'] & 2):
            s = d0[0:33]
            c['stamp_iv'] = [s32(s[j + 1] - s[j]) for j in range(32)]
            c['stamp_pre'] = s32(s[0] - d0[36])
            c['stamp_t2'] = s32(d0[35] - s[0])
            c['stamp_r1_t2'] = s32((d1[33] + s32(d1[35] - d1[33])) - d0[33]) - off - s32(s[0] - d0[33])
        cl.append(c)
    # aggregates
    o['nmma_host'] = [n_host, n1_host]
    o['nmma_ok'] = all(c['nmma'][0] == n_host and c['nmma'][1] == n_host and c['nmma'][2] == n1_host for c in cl)
    o['tag_ok'] = all(c['tag'][2] == c['cluster'] and c['tag'][3] == c['cluster'] and c['tag'][4] == ((meta['mode'] >> 2) & 1) and c['tag'][5] == 1 - ((meta['mode'] >> 2) & 1) for c in cl)
    o['bad_val_r0'] = sum(c['bad'][0] for c in cl); o['bad_sent_r0'] = sum(c['bad'][1] for c in cl)
    o['bad_val_r1'] = sum(c['bad'][2] for c in cl); o['bad_sent_r1'] = sum(c['bad'][3] for c in cl); o['bad_own_r1'] = sum(c['bad'][4] for c in cl)
    o['gate_cells_per_rank'] = 128 * 256 * NCL
    o['v_cl0'] = cl[0]['v']
    o['ladder_mma'] = xs
    if xs:
        o['rung_done_med'] = [med([c['done'][i] for c in cl]) for i in range(len(xs))]
        o['rung_issue_med'] = [med([c['iss'][i] for c in cl]) for i in range(len(xs))]
        o['rung_done_r1_med'] = [med([c['done_r1'][i] for c in cl]) for i in range(len(xs))]
        o['rung_done_r1_bar_med'] = [med([c['done_r1_bar'][i] for c in cl]) for i in range(len(xs))]
        o['rung_done_cl0_reps'] = cl[0].get('reps_done')
        if meta['mode'] & 3:
            o['rung_own_done_med'] = [med([c['own_done'][i] for c in cl]) for i in range(len(xs))]
            o['rung_own_issue_med'] = [med([c['own_iss'][i] for c in cl]) for i in range(len(xs))]
    if cl and 'slope' in cl[0]:
        sl = [c['slope'] for c in cl]
        o.update(cy=med(sl), cy_min=min(sl), cy_max=max(sl), issue_cy=med([c['slope_iss'] for c in cl]),
                 icpt=med([c['icpt'] for c in cl]), resid=max(c['resid'] for c in cl),
                 cy_r1=med([c['slope_r1'] for c in cl]), icpt_r1=med([c['icpt_r1'] for c in cl]),
                 r1_minus_r0=med([med([a - b for a, b in zip(c['done_r1'], c['done'])]) for c in cl]))
    if cl and 'own_slope' in cl[0]:
        sl = [c['own_slope'] for c in cl]
        o.update(own_cy=med(sl), own_cy_min=min(sl), own_cy_max=max(sl), own_issue_cy=med([c['own_slope_iss'] for c in cl]),
                 own_icpt=med([c['own_icpt'] for c in cl]))
    if cl and cl[0]['short']:
        o['short_n'] = [s['n'] for s in cl[0]['short']]
        for key in ('done', 'iss', 'commit_arr0', 'done_r1', 'commit_arr1'):
            o['short_' + key + '_med'] = [med([c['short'][j][key] for c in cl]) for j in range(len(cl[0]['short']))]
    o['clear_done_med'] = med([c['clear']['done'] for c in cl])
    if cl and 'stamp_iv' in cl[0]:
        o['stamp_iv_med'] = [med([c['stamp_iv'][j] for c in cl]) for j in range(32)]
        o['stamp_iv_cl0'] = cl[0]['stamp_iv']
        o['stamp_pre_med'] = med([c['stamp_pre'] for c in cl])
        o['stamp_t2_med'] = med([c['stamp_t2'] for c in cl]); o['stamp_r1_t2_med'] = med([c['stamp_r1_t2'] for c in cl])
    o['ping_off'] = [round(c['off'], 1) for c in cl]; o['ping_rtt'] = [c['rtt'] for c in cl]
    o['per_cluster'] = [dict(k=c['cluster'], smid0=c['smid0'], smid1=c['smid1'], slope=round(c.get('slope', 0), 4),
                             icpt=round(c.get('icpt', 0), 2), slope_r1=round(c.get('slope_r1', 0), 4), own_slope=round(c.get('own_slope', 0), 4),
                             done=c['done'], done_r1=[round(x, 1) for x in c['done_r1']], bad=c['bad'],
                             short_done=[s['done'] for s in c['short']], short_r1=[round(s['done_r1'], 1) for s in c['short']])
                        for c in cl]
    return o

def collect(pairs):
    summ = []
    for grp, r, fn in pairs:
        rows = [row for _, row in grp]
        if not r.get('ok') or not r.get('outputs'):
            for meta, _ in grp:
                o = dict(meta); o['error'] = str(r.get('error'))[:300]; o['raw'] = os.path.basename(fn); summ.append(o)
            continue
        rw = u32s(fetch(r['outputs'][1])); dw = u32s(fetch(r['outputs'][2]))
        D = decode(rw, dw, len(rows))
        for i, (meta, _) in enumerate(grp):
            o = summarise_cell(meta, D[i]); o['raw'] = os.path.basename(fn); o['gpu'] = (r.get('gpu') or {}).get('device_name')
            summ.append(o)
    return summ

def line(o):
    k = f"{o['form']:12s} {o['kind']:5s} M={o['M']:3d} N={o['N']:3d}{' sp' if o.get('sparse') else ''}{' m%d' % o['mode'] if o.get('mode') else ''} {o.get('tag', '')}"
    if 'error' in o: return k + ' ERROR ' + o['error'][:120]
    s = k
    if 'cy' in o:
        s += f" cy {o['cy']:8.3f} [{o['cy_min']:.3f},{o['cy_max']:.3f}] iss {o['issue_cy']:.3f} r1 {o['cy_r1']:.3f} r1-r0 {o['r1_minus_r0']:+.1f}"
    if 'own_cy' in o: s += f" own {o['own_cy']:.3f} [{o['own_cy_min']:.2f},{o['own_cy_max']:.2f}]"
    if 'short_done_med' in o: s += f" short {o['short_n']} d0 {o['short_done_med']} d1 {[round(x) for x in o['short_done_r1_med']]}"
    s += f" gate v{o['bad_val_r0']}/{o['bad_val_r1']} s{o['bad_sent_r0']}/{o['bad_sent_r1']} own{o['bad_own_r1']} nmma_ok {o['nmma_ok']} tag_ok {o['tag_ok']}"
    return s
