"""an_tm3.py: static control-word bookkeeping of the 6 timed windows of every tc5_tm3 kernel (dis/tc5_tm3_dis.json),
joined with the v2 measurements (gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json) and the register counts
(dis/tc5_tm3_regcount.json). Window = CS2R t0 .. CS2R t1. For each window: R2UR->first-TMEM-op scheduler distance, stall on the
opening CS2R (in-window part of the forwarding stall), static stalls of the ops after the last TMEM op (consumer), and for LD-lat:
L_implied = measured ld_lat - CS2R stall - consumer stalls, vs the x_tmcp2 law L = max(11, 10 + U/2)."""
import json, re
dis = json.load(open('dis/tc5_tm3_dis.json'))['dis']
rc = json.load(open('dis/tc5_tm3_regcount.json'))
v2 = json.load(open('../gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json'))
def S(r): return int(re.search(r'\{S(\d+)', r['control']).group(1))
UPX = {'32x32b': 1, '16x64b': 2, '16x128b': 4, '16x256b': 16, '16x32bx2': 1}
out = {}
for k, d in dis.items():
    rows = d['rows']
    cs = [i for i, r in enumerate(rows) if r['disasm'].startswith('CS2R.32') and 'SR_CLOCKLO' in r['disasm']]
    wins = []
    for a, b in zip(cs[0::2], cs[1::2]):
        w = rows[a:b + 1]
        # walk back to the R2URs that set the UV regs for this window
        j = a; r2 = []
        while j > 0 and len(r2) < 2:
            j -= 1
            if rows[j]['disasm'].startswith('R2UR'): r2.append(j)
            if rows[j]['disasm'].startswith('BAR.SYNC'): break
        first_r2 = min(r2) if r2 else None
        ops = [i for i in range(a, b + 1) if rows[i]['disasm'].startswith(('LDTM', 'STTM'))]
        first_tm = ops[0] if ops else None
        dist = sum(S(rows[i]) for i in range(first_r2, first_tm)) if (first_r2 is not None and first_tm) else None
        last_tm = ops[-1]
        consumer = sum(S(rows[i]) for i in range(last_tm + 1, b))   # ops after the last TMEM op, before CS2R t1
        wins.append(dict(rows=[a, b], cs2r_stall=S(rows[a]), r2ur_to_first_tmem=dist, n_tmem_ops=len(ops),
                         stalls=[S(rows[i]) for i in range(a, b)], ops=[rows[i]['disasm'].split(' ')[0] for i in range(a, b + 1)],
                         consumer_stalls=consumer, control=[rows[i]['control'] for i in range(a, b + 1)]))
    out[k] = dict(regs=rc.get(k, {}).get('regs'), windows=wins)
rows_out = []
for o in v2:
    k = f"tm_{o['shape']}_x{o['num']}{'_pk' if o['pack'] else ''}"
    if k not in out: continue
    e = dict(kernel=k, nw=o['nw'], regs=out[k]['regs'], threads=32 * o['nw'], regs_x_threads=(out[k]['regs'] or 0) * 32 * o['nw'],
             alloc_regs_x_threads=((out[k]['regs'] + 7) // 8 * 8) * 32 * o['nw'] if out[k]['regs'] else None)
    if 'error' in o: e['error'] = o['error'][:90]
    else:
        w0 = out[k]['windows'][0]; w3 = out[k]['windows'][3]
        U = UPX[o['shape']] * o['num'] * (2 if o['pack'] else 1)
        e.update(U=U, ld_lat=o['ld_lat'], st_lat=o['st_lat'], cs2r_stall_ld=w0['cs2r_stall'], consumer_ld=w0['consumer_stalls'],
                 r2ur_to_ldtm=w0['r2ur_to_first_tmem'], L_implied=o['ld_lat'] - w0['cs2r_stall'] - w0['consumer_stalls'],
                 L_law=max(11, 10 + U / 2), cs2r_stall_st=w3['cs2r_stall'], r2ur_to_sttm=w3['r2ur_to_first_tmem'], st_window_stalls=w3['stalls'])
    rows_out.append(e)
json.dump(dict(per_kernel=out, cells=rows_out), open('an_tm3.json', 'w'), indent=0)
ok = [e for e in rows_out if 'L_implied' in e and e['nw'] == 4]
hit = sum(e['L_implied'] == e['L_law'] for e in ok)
print('nw4 cells', len(ok), 'L_implied == law', hit)
for e in ok:
    print(f"{e['kernel']:22s} U={e['U']:4} regs={e['regs']:3} ld_lat={e['ld_lat']:5} CS2R S{e['cs2r_stall_ld']} cons={e['consumer_ld']} R2UR->LDTM={e['r2ur_to_ldtm']} L_impl={e['L_implied']} law={e['L_law']} | st CS2R S{e['cs2r_stall_st']} R2UR->STTM={e['r2ur_to_sttm']}")
print('--- launch failures vs regs')
for e in rows_out:
    if e['nw'] == 16: print(e['kernel'], e['regs'], e['alloc_regs_x_threads'], 'FAIL' if 'error' in e else 'ok')
