"""an_k96_icpt.py (CORE 4 item 4, CPU only on existing x_b300 data): does the +18 cy K=96 SS penalty live in the A fetch?
Ladder intercept icpt = done(n) - slope*n from a least-squares fit over the 32/64/128/256-MMA rungs (per-rung data kept).
Sources: x_b300/res_k96_B300.json, res_k64_B300.json (tcmma103 harness: icpt + single_done), x_b300/res_mm2_coll103.json (plain vs A_KEEP)."""
import json
X = '<scratch>/tc5/x_b300/'
def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    s = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return s, my - s * mx
out = dict(tcmma={}, coll={})
k96 = {(o['kind'], o['form'], o['N']): o for o in json.load(open(X + 'res_k96_B300.json'))['summ'] if 'error' not in o}
k64 = {(o['kind'], o['form'], o['N']): o for o in json.load(open(X + 'res_k64_B300.json'))['summ'] if 'error' not in o}
print('tcmma harness: delta(K96-K64) of single_done and of ladder icpt')
for key in sorted(k96):
    if key not in k64: continue
    a, b = k96[key], k64[key]
    r = dict(single96=a['single_done'], single64=b['single_done'], d_single=a['single_done'] - b['single_done'],
             icpt96=a['icpt'], icpt64=b['icpt'], d_icpt=a['icpt'] - b['icpt'], cy96=a['cy'], cy64=b['cy'],
             rungs96=a['rung_done_med'], rungs64=b['rung_done_med'])
    out['tcmma']['%s %s N=%d' % key] = r
    print('%-18s' % ('%s %s N=%d' % key), 'single %d-%d=%+d' % (r['single96'], r['single64'], r['d_single']), ' icpt %.1f-%.1f=%+.1f' % (r['icpt96'], r['icpt64'], r['d_icpt']))
C = json.load(open(X + 'res_mm2_coll103.json'))
cc = {}
for o in C:
    if 'error' in o or 'rung_ymax_med' not in o: continue
    s, i = lsq(o['ladder_mma'], o['rung_ymax_med'])
    cc[(o['kind'], o['mod'], o['k96'], o['N'])] = (s, i, o['rung_ymax_med'])
print('mm2 collector harness (one issuer): ladder slope / icpt, delta K96-K64')
for (kind, mod, k96_, N), (s, i, ys) in sorted(cc.items()):
    if k96_: continue
    if (kind, mod, True, N) not in cc: continue
    s9, i9, ys9 = cc[(kind, mod, True, N)]
    r = dict(slope64=s, icpt64=i, slope96=s9, icpt96=i9, d_icpt=i9 - i, rungs64=ys, rungs96=ys9)
    out['coll']['%s %s N=%d' % (kind, mod, N)] = r
    print('%-5s %-6s N=%3d slope %.2f/%.2f icpt %.1f/%.1f  d_icpt %+.1f' % (kind, mod, N, s, s9, i, i9, i9 - i))
json.dump(out, open('res_k96_icpt_cpu.json', 'w'), indent=1)
