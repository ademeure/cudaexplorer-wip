# p09_verdicts.py: p09_result.json -> verdicts.json (claim, CONFIRMED / REFUTED / NOT-EVALUATED, file, cell, evidence).
import json, sys
HERE = '<scratch>/tc5/x_p09_cg2desc_sparse'
R = json.load(open(HERE + '/p09_result.json'))
by = {r['cell']: r for r in R}
F = 'x_p09_cg2desc_sparse/p09_result.json'
V = []
def trapcode(r):
    e = r.get('err', '')
    for code in ('715', '716', '700', '719', '717', '718', 'timeout', 'Timeout', 'HANG', 'hang'):
        if code in e: return code
    return e[:120]
def full(r):
    if r.get('status') != 'ok': return None
    if 'match' in r: return r['match'] == r['cells'] and r.get('stray_outside_footprint', 0) == 0
    if 'mismatches' in r: return r['mismatches'] == 0 and r.get('stray_outside_footprint', 0) == 0
    return None
def ev(r):
    if r.get('status') != 'ok': return f"{r.get('status')} {trapcode(r)}"
    if 'match' in r: return f"match {r['match']}/{r['cells']}, rivals {r['rivals']}, stray {r['stray_outside_footprint']}"
    if 'mismatches' in r: return f"mismatches {r['mismatches']}/{r['cells']}, rivals {r.get('rivals')}, stray {r['stray_outside_footprint']}, sentinel-in-footprint {r.get('sentinel_in_footprint')}"
    if 'models' in r: return f"decoded {r['decoded']}/{r['cells']}, models {r['models']}"
    return ''
def law(claim, cells, expect_trap=False):
    rs = [by[c] for c in cells if c in by]
    if not rs or len(rs) < len(cells): V.append(dict(claim=claim, verdict='NOT-EVALUATED', file=F, cell=cells, evidence='cell missing')); return
    if expect_trap:
        oks = [r for r in rs if r['status'] == 'ok']
        if not oks: V.append(dict(claim=claim, verdict='CONFIRMED', file=F, cell=cells, evidence='; '.join(ev(r) for r in rs)))
        else: V.append(dict(claim=claim, verdict='REFUTED', file=F, cell=cells, evidence='; '.join(f"{r['cell']}: runs, " + ev(r) for r in rs)))
        return
    if any(r['status'] != 'ok' for r in rs):
        V.append(dict(claim=claim, verdict='NOT-EVALUATED', file=F, cell=cells, evidence='; '.join(f"{r['cell']}: " + ev(r) for r in rs))); return
    ok = all(full(r) for r in rs)
    V.append(dict(claim=claim, verdict='CONFIRMED' if ok else 'REFUTED', file=F, cell=cells, evidence='; '.join(f"{r['cell']}: " + ev(r) for r in rs)))
def cells_like(prefix): return [r['cell'] for r in R if r['cell'].startswith(prefix)]

# ---- CORE 1 ----
A256 = [c for c in cells_like('cg2 M256 N64 A-tag') if 'D col' not in c and 'D lane' not in c]
A128 = [c for c in cells_like('cg2 M128 N64 A-tag') if 'D col' not in c]
law('cg2 M=256: smem A-descriptor laws (K-major none with non-dense LBO/SBO incl. start+400, 128B SBO 1152, 128B bo5, 64B bo3, 32B bo1, MN-major none/128B/32B) hold per CTA: global row m is read from CTA m//128 smem as local row m%128 under the 1-CTA law', A256)
law('cg2 M=128: the same A-descriptor laws hold per CTA with local row m%64 in CTA m//64', A128)
law('cg2 M=256: smem B-descriptor laws (K none (2048,128), 128B bo5, MN none, 32B bo1, N=256 split) hold per CTA: B row n read from CTA n//(N/2) as local row n%(N/2)', [c for c in cells_like('cg2 M256 N') if 'B-tag' in c])
law('cg2 M=128: the same B-descriptor laws hold per CTA (local row n%(N/2) in CTA n//(N/2)), incl. N=128', [c for c in cells_like('cg2 M128 N') if 'B-tag' in c])
law('cg2 D column offset (+2, +100) is honoured exactly on both CTAs at M=256 and M=128 (no 32-column alignment)', [c for c in cells_like('cg2 M') if 'D col +2' in c or 'D col +100' in c])
law('cg2 M=256 odd D column (+1) traps (as 1-CTA 716)', ['cg2 M256 N64 A-tag D col +1 (odd)'], expect_trap=True)
law('cg2 M=256 D lane field +32 is ignored (same map as no offset)', ['cg2 M256 N64 A-tag D lane +32'])
law('cg2 M=256 TS-A: A row m is read from CTA m//128 TMEM lane m%128, column a + k//2 (bf16 halves), incl. a col +4 and N=128', ['cg2 TS M256 N64 a+0', 'cg2 TS M256 N64 a col +4', 'cg2 TS M256 N128 a+0'])
law('cg2 M=128 TS-A: A for D element (m,n) is read at the D lane of (m,n) (CTA m//64, lane 64*(n//(N/2)) + m%64), col a + k//2 (incl. a col +8)', ['cg2 TS M128 N64 a+0', 'cg2 TS M128 N64 a col +8'])
law('cg2 M=256 TS-A column +2 traps (1-CTA bf16: multiple of 4 required)', ['cg2 TS M256 N64 a col +2'], expect_trap=True)
law('cg2 M=256 TS-A lane field +32 is ignored', ['cg2 TS M256 N64 a lane +32'])
law('cg2 sparse metadata column offset +2 (258) is honoured (bf16 16-bit law and e4m3 8-bit law, M=256 per-CTA M128 law, M=128 per-CTA M64 law)', [c for c in cells_like('cg2 sparse') if 'meta col +2' in c])
law('cg2 M=256 sparse metadata lane field +32 is ignored', ['cg2 sparse bf16 M256 N64 meta lane +32'])
for M in (256, 128):
    for w in ('SA1', 'SA2', 'SB1', 'SB2'):
        c = f'cg2 mxf8 M{M} N64 SF map {w}'
        r = by.get(c)
        if not r or r['status'] != 'ok': V.append(dict(claim=f'cg2 M={M} SF map {w}', verdict='NOT-EVALUATED', file=F, cell=c, evidence=ev(r) if r else 'missing')); continue
        for model, sc in r['models'].items():
            if model.startswith('col offset ignored'): continue
            a_, b_ = sc.split('/')
            V.append(dict(claim=f'cg2 M={M} mxf8 N=64 {"SFA" if w.startswith("SA") else "SFB"} location model: {model}', verdict='CONFIRMED' if a_ == b_ and r['decoded'] == r['cells'] else 'REFUTED',
                          file=F, cell=c, evidence=f'{sc} cells (decoded {r["decoded"]}/{r["cells"]}, non-power-of-2 {r["nonpow"]}); all models {r["models"]}'))
for c, claim in (('cg2 mxf8 M256 N64 SFA col +2', 'cg2 SFA column offset +2 is used as given'), ('cg2 mxf8 M256 N64 SFB col +2', 'cg2 SFB column offset +2 is used as given'),
                 ('cg2 mxf8 M256 N64 SFA lane +32', 'cg2 SFA lane field +32 is ignored'), ('cg2 mxf8 M256 N64 SFB lane +32', 'cg2 SFB lane field +32 is ignored')):
    r = by.get(c)
    if not r or r['status'] != 'ok': V.append(dict(claim=claim, verdict='NOT-EVALUATED', file=F, cell=c, evidence=ev(r) if r else 'missing')); continue
    first = list(r['models'].items())[0]; a, b = first[1].split('/')
    V.append(dict(claim=claim, verdict='CONFIRMED' if a == b else 'REFUTED', file=F, cell=c, evidence=ev(r)))
# ---- CORE 2 ----
law('cg2 sparse values exact for tf32 and f16 (M=256 and M=128) under the per-CTA metadata laws', ['cg2 sparse tf32 M256 N64', 'cg2 sparse tf32 M128 N64', 'cg2 sparse f16 M256 N64', 'cg2 sparse f16 M128 N64'])
law('cg2 sparse values exact for u8 (M=256, M=128) and s8 (M=256) on UTCIMMA.2CTA', ['cg2 sparse u8 M256 N64', 'cg2 sparse u8 M128 N64', 'cg2 sparse s8 M256 N64'])
law('cg2 sparse e5m2 M=256 values exact', ['cg2 sparse e5m2 M256 N64'])
law('cg2 selector 1 reads column meta+1 for tf32 (M256) and f16 (M128)', ['cg2 sparse tf32 M256 N64 sel1', 'cg2 sparse f16 M128 N64 sel1'])
law('cg2 selector 2 traps (bf16 M256)', ['cg2 sparse bf16 M256 N64 sel2'], expect_trap=True)
law('cg2 selector 3 traps (bf16 M256)', ['cg2 sparse bf16 M256 N64 sel3'], expect_trap=True)
law('block-scaled sparse at cg2 M=256: mxf8 values exact (uniform SF, per-CTA 8-bit metadata law)', ['cg2 sparse mxf8 M256 N64 (block-scaled sparse values)'])
law('block-scaled sparse at cg2 M=256: mxf4 values exact (uniform SF, per-CTA fp4 metadata law), dense control exact', ['cg2 sparse mxf4 M256 N64 (block-scaled sparse values)', 'cg2 dense mxf4 M256 N64 (control)'])
law('mxf4 TS (o2_ts) sparse M=128: compressed A in 8 columns (nibble j%8 of column a + j//8) at the D lane, values exact; dense TS control exact', ['1CTA sparse mxf4 TS M128 N64', '1CTA dense mxf4 TS M128 N64 (control)'])
law('8-bit .ws TS dense (UTCQMMA.WS / UTCIMMA.WS with A in TMEM) runs and is exact (controls)', ['1CTA .ws TS dense e4m3 M128 N64 (control)', '1CTA .ws TS dense e4m3 M64 N64 (control)', '1CTA .ws TS dense u8 M128 N64 (control)'])
law('8-bit .ws TS sparse exact (e4m3 M128/M64/M32, u8 M64) with A and metadata replicated per lane block', ['1CTA .ws TS sparse e4m3 M128 N64', '1CTA .ws TS sparse e4m3 M64 N64', '1CTA .ws TS sparse e4m3 M32 N64', '1CTA .ws TS sparse u8 M64 N64'])
law('sparse 64B swizzle (bf16, e4m3): values exact, A K-block advance +32 B', [c for c in cells_like('1CTA sparse') if ' 64B ' in c])
law('sparse 32B swizzle (bf16, e4m3): B reads 64 B of K per row as two 32-B atom rows, the second at +LBO (K-major swizzled LBO honoured), incl. bo=1', [c for c in cells_like('1CTA sparse') if ' 32B ' in c])
for kind in ('e5m2', 's8', 'e2m1', 'e3m2'):
    law(f'sparse selector 1 traps on {kind} (1-CTA M128)', [f'1CTA sparse {kind} M128 N64 sel1'], expect_trap=True)
law('odd metadata column 259 traps (bf16)', ['1CTA sparse bf16 M128 N64 meta col 259'], expect_trap=True)
law('odd metadata column 259 traps (e4m3)', ['1CTA sparse e4m3 M128 N64 meta col 259'], expect_trap=True)
law('selector 1 with an offset (even) metadata column reads meta+1: bf16 meta 258 -> 259', ['1CTA sparse bf16 M128 N64 meta col 258 sel1 (reads 259)'])
law('metadata column parity applies to the base column only: base 258 (even) + selector 1 reads odd column 259 exactly, while base 259 traps 716 (bf16, e4m3)', ['1CTA sparse bf16 M128 N64 meta col 258 sel1 (reads 259)', '1CTA sparse bf16 M128 N64 meta col 259', '1CTA sparse e4m3 M128 N64 meta col 259'])
V[-1]['verdict'] = 'CONFIRMED' if (by['1CTA sparse bf16 M128 N64 meta col 258 sel1 (reads 259)'].get('mismatches') == 0 and all('716' in by[c].get('err', '') for c in ('1CTA sparse bf16 M128 N64 meta col 259', '1CTA sparse e4m3 M128 N64 meta col 259'))) else 'REFUTED'
V.append(dict(claim='E0589 4.5 hypothesis: selector legality (8-bit kinds sel>=1 illegal) is explained by an even-column / column-pair alignment of the metadata', verdict='REFUTED' if all('715' in by[f'1CTA sparse {k} M128 N64 sel1'].get('err', '') for k in ('e5m2', 's8', 'e2m1', 'e3m2')) and by['1CTA sparse bf16 M128 N64 meta col 258 sel1 (reads 259)'].get('mismatches') == 0 else 'NOT-EVALUATED',
              file=F, cell=['1CTA sparse e5m2/s8/e2m1/e3m2 M128 N64 sel1', '1CTA sparse bf16 M128 N64 meta col 259', '1CTA sparse e4m3 M128 N64 meta col 259', '1CTA sparse bf16 M128 N64 meta col 258 sel1 (reads 259)'],
              evidence='8-bit sel1 traps 715 (CUDA_ERROR_ILLEGAL_INSTRUCTION), whereas a misaligned (odd base) metadata column traps 716 (CUDA_ERROR_MISALIGNED_ADDRESS) for both bf16 and e4m3; and a 16-bit selector-1 read of an odd effective column (258+1) is legal and exact. The 8-bit selector rule is an instruction-legality check, not a metadata-alignment check.'))
law('selector 1 with an offset metadata column reads meta+1: f16 meta 260, tf32 meta 262', ['1CTA sparse f16 M128 N64 meta col 260 sel1', '1CTA sparse tf32 M128 N64 meta col 262 sel1'])
# ---- CORE 5 ----
for kind in ('tf32', 'f16', 'e4m3', 'u8'):
    for b in (6, 23, 29):
        law(f'dense idesc bit {b} is ignored on {kind} (D equals the reference and the bit-off control)', [f'1CTA dense {kind} M128 N64 control', f'1CTA dense {kind} M128 N64 idesc bit {b}'])
for kind in ('mxf8', 'mxf4', 'nvf4'):
    r = by.get(f'1CTA {kind} M128 N64 random SF control')
    if r and r['status'] != 'ok':
        for b in (3, 6):
            V.append(dict(claim=f'block-scaled idesc bit {b} is ignored on {kind}', verdict='NOT-EVALUATED', file=F, cell=[f'1CTA {kind} M128 N64 random SF control', f'1CTA {kind} M128 N64 random SF idesc bit 3', f'1CTA {kind} M128 N64 random SF idesc bit 6'],
                          evidence=f'the grouped item (control, bit 3, bit 6 in one launch) trapped {trapcode(r)}; the control is the standard legal cfg, so bit 3 and/or bit 6 traps on {kind}, but which one is not isolated'))
        continue
    for b in (3, 6):
        law(f'block-scaled idesc bit {b} is ignored on {kind} (random SF; D equals the reference and the control)', [f'1CTA {kind} M128 N64 random SF control', f'1CTA {kind} M128 N64 random SF idesc bit {b}'])
json.dump(V, open(HERE + '/verdicts.json', 'w'), indent=1)
from collections import Counter
print(Counter(v['verdict'] for v in V))
for v in V: print(v['verdict'], '|', v['claim'][:150], '|', str(v['evidence'])[:300])
