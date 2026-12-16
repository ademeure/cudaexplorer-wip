"""an_clock_ptx4.py (CORE 6, CPU only): in-kernel SM clock from existing B200 x_alloc/res_ptx4.json p_two records.
Per CTA record O (16 u32): O[1]=t_start (%clock), O[3]=ta1 (%clock), O[5]=td1 (%clock), O[7]=g_start, O[8]=g1, O[9]=g_end (%globaltimer_lo, ns).
Window A: ta1 -> td1 (clock) vs g1 -> g_end (globaltimer), ~hold cycles. Ratio = d_clock / d_ns = SM clock in GHz."""
import json, statistics
SRC = '<scratch>/tc5/x_alloc/res_ptx4.json'
R = json.load(open(SRC))
out = dict(source=SRC, cubin_sha=R.get('cubin_sha'), submission=R.get('submission'), cells={})
for c in R['cells']:
    if c['func'] != 'p_two' or not c.get('words'): continue
    W = c['words']; recs = [W[16 * i:16 * i + 16] for i in range(c['grid'])]
    rat, rat_full, dns_l, dcy_l = [], [], [], []
    for O in recs:
        if O[15] != 0x600d: continue
        dcy = (O[5] - O[3]) & 0xffffffff; dns = (O[9] - O[8]) & 0xffffffff
        dcyf = (O[5] - O[1]) & 0xffffffff; dnsf = (O[9] - O[7]) & 0xffffffff
        if dns > 0: rat.append(dcy / dns); dns_l.append(dns); dcy_l.append(dcy)
        if dnsf > 0: rat_full.append(dcyf / dnsf)
    if not rat: continue
    rat.sort(); rat_full.sort()
    o = dict(prm=c['prm'], grid=c['grid'], n=len(rat), window_ns_med=statistics.median(dns_l), window_cy_med=statistics.median(dcy_l),
             ghz_med=statistics.median(rat), ghz_min=rat[0], ghz_max=rat[-1], ghz_p10=rat[len(rat) // 10], ghz_p90=rat[9 * len(rat) // 10],
             ghz_full_med=statistics.median(rat_full), windows_ge_100us=sum(1 for x in dns_l if x >= 100000))
    out['cells'][c['tag']] = o
    print(c['tag'], json.dumps(o))
json.dump(out, open('res_clock_ptx4_B200.json', 'w'), indent=1)
