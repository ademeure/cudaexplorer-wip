# claims for p10 (exec'd by p10_verdicts.py; helpers v, trapv, st, code, full, R)
# ---- CORE 3 (1) D column bits >= 9
for bit, d in ((9, 0x240), (15, 0x8040)):
    n = f'C3.1 D col bit{bit} (d_rel {d:#x}) SS bf16 M128 N64'
    if st(n) == 'ok':
        r = R[n]
        masked = r.get('masked_law_match') == r.get('n') and r.get('outside_all_sentinel')
        v(f'D column bit {bit} is masked (D at col {d} writes cols {d & 511}..)', 'CONFIRMED' if masked else 'REFUTED', n,
          f"masked-law {r.get('masked_law_match')}/{r.get('n')}, outside sentinel {r.get('outside_all_sentinel')}, written {r.get('written')}")
        v(f'D column bit {bit} traps (bounds-checked)', 'REFUTED', n, 'ran')
    elif st(n) != 'missing':
        v(f'D column bit {bit} traps (bounds-checked) with 700', 'CONFIRMED' if code(n) == '700' else 'REFUTED', n, f'error code {code(n)}')
        v(f'D column bit {bit} is masked (wraps mod 512)', 'REFUTED', n, f'error code {code(n)}')
# ---- (2) crossing 512 vs start >= 480
n = 'C3.2 D cols 480..511 SS bf16 M128 N32'
if st(n) == 'ok':
    v("D footprint rule: a D that starts at col 480 and ends at col 511 runs, so the 700 of 480..543 / 496..527 is the 'crossing 512' rule, not 'start >= 480'",
      'CONFIRMED', n, f"no trap; dumped cols 0..255 written: {R[n].get('written')}")
else:
    v("D footprint rule 'crossing 512' (start 480, end 511 runs)", 'REFUTED', n, f'error code {code(n)}: start >= 480 traps even inside 512')
# ---- (3) D alignment for c_format 0 / sparse / block-scaled
for kind, n1, n0, n2 in (('c_format 0 (f16 in, F16 acc)', 'C3.3 D col+1 c_format0 f16 SS M128 N32', 'C3.3 D col+0 c_format0 f16 SS M128 N32 (f16 tags)',
                          'C3.3 D col+2 c_format0 f16 SS M128 N32 (f16 tags)'),
                         ('sparse bf16', 'C3.3 D col+1 sparse bf16 SS M128 N32', 'C3.3 D col+0 sparse bf16 SS M128 N32', 'C3.3 D col+2 sparse bf16 SS M128 N32'),
                         ('block-scaled mxf8', 'C3.3 D col+1 mxf8 SS M128 N32', 'C3.3 D col+0 mxf8 SS M128 N32', 'C3.3 D col+2 mxf8 SS M128 N32')):
    trapv(f'{kind}: odd D column (+1) traps 716', n1, '716')
    if st(n2) == 'ok' and R[n2].get('law_match') is not None:
        r = R[n2]
        good = r['law_match'] == r['n'] and r.get('cols_below_sentinel')
        ev = f"law {r['law_match']}/{r['n']}, cols below sentinel {r.get('cols_below_sentinel')}"
        if 'rival_unshifted_match' in r: ev += f", unshifted rival {r['rival_unshifted_match']}, neg-control (ref shifted by 2 equal) {R[n0].get('negctl_shift2_equal')}/{R[n0].get('negctl_n')}"
        if 'rival_col0_match' in r: ev += f", rounded-to-col-0 rival {r['rival_col0_match']}, high half 0 {r.get('high_half_zero')}"
        v(f'{kind}: D column +2 runs and D lands exactly at col+2', 'CONFIRMED' if good else 'REFUTED', [n2, n0], ev)
    else:
        v(f'{kind}: D column +2 runs and D lands exactly at col+2', 'NOT-EVALUATED' if st(n2) == 'missing' else 'REFUTED', n2, R.get(n2, {}).get('error', 'reference lost'))
n = 'C3.3 D col+0 c_format0 f16 SS M128 N32 (f16 tags)'
if st(n) == 'ok':
    v('c_format 0 control: f16 tags read back at col 0 (law), high half 0', 'CONFIRMED' if full(n) and R[n].get('high_half_zero') else 'REFUTED', n,
      f"{R[n].get('law_match')}/{R[n].get('n')}")
# ---- (4) TS-A lane offsets
for kind in ('tf32', 'e4m3', 'u8', 'mxf8'):
    base = f'C3.4 TS {kind} M128 a_lane+32'; ctl = f'C3.4 TS {kind} M128 a_lane+0 (ctrl)'
    nb = base if kind == 'tf32' else base + ' [digit 1]'; nc = ctl if kind == 'tf32' else ctl + ' [digit 1]'
    if st(nb) == 'ok' and 'law_ignored_match' in R[nb]:
        r = R[nb]
        v(f'TS-A {kind} M128: A lane field +32 is ignored (A read from the D lane)', 'CONFIRMED' if r['law_ignored_match'] == r['n'] else 'REFUTED',
          [nb, nc], f"ignored-law {r['law_ignored_match']}/{r['n']}, honoured rival {r['rival_honoured_match']}; ctrl {R.get(nc, {}).get('law_ignored_match')}/{R.get(nc, {}).get('n')}")
    else:
        v(f'TS-A {kind} M128: A lane field +32 is ignored', 'NOT-EVALUATED' if st(nb) == 'missing' else 'REFUTED', nb, R.get(nb, {}).get('error', R.get(nb, {}).get('note')))
for kind in ('tf32', 'e4m3', 'mxf8'):
    trapv(f'TS-A {kind} M128: A lane +16 traps 716 (as bf16)', f'C3.4 TS {kind} M128 a_lane+16', '716')
# ---- (5) TS-A col +2 for u8 / mxf8
for kind in ('u8', 'mxf8'):
    trapv(f'TS-A {kind}: column +2 traps 716 (TS-A column must be a multiple of 4)', f'C3.5 TS {kind} M128 a_col+2', '716')
# ---- (6) metadata / SF offsets under TS and .ws
for n, claim in (('C3.6 TSsp meta 290 img X (test col+2)', 'sparse TS (bf16 M128): metadata column 290 (+2) is used as given'),
                 ('C3.6 TSsp meta 288|lane32 img X (test lane+32)', 'sparse TS (bf16 M128): metadata lane field +32 is ignored'),
                 ('C3.6 WSsp meta 290 img X (test col+2)', 'sparse .ws SS (bf16 M128 N64): metadata column 290 (+2) is used as given'),
                 ('C3.6 WSsp meta 288|lane32 img X (test lane+32)', 'sparse .ws SS (bf16 M128 N64): metadata lane field +32 is ignored'),
                 ('C3.6 TSsf test SFA col+2', 'block-scaled TS (mxf8 M128): SFA column +2 is used as given'),
                 ('C3.6 TSsf test SFA lane+32', 'block-scaled TS (mxf8 M128): SFA lane field +32 is ignored'),
                 ('C3.6 TSsf test SFB col+2', 'block-scaled TS (mxf8 M128): SFB column +2 is used as given'),
                 ('C3.6 TSsf test SFB lane+32', 'block-scaled TS (mxf8 M128): SFB lane field +32 is ignored')):
    r = R.get(n)
    if r is None or r['status'] != 'ok' or r.get('law_match') is None:
        v(claim, 'NOT-EVALUATED' if r is None or r['status'] == 'ok' else 'REFUTED', n, (r or {}).get('error', 'ref lost')); continue
    disc = min(r.get('law_vs_rival_refs_equal', {0: 0}).values()) < r['n']
    good = r['law_match'] == r['n'] and all(x < r['n'] for x in r['rivals'].values()) and disc
    v(claim, 'CONFIRMED' if good else ('REFUTED' if disc else 'NOT-EVALUATED'), [n, r.get('law_ref')] + list(r['rivals']),
      f"law {r['law_match']}/{r['n']}, rivals {r['rivals']}, law-ref vs rival-ref equal words {r.get('law_vs_rival_refs_equal')}")
# ---- (7) SF alignment under TS
trapv('block-scaled TS (mxf8): odd SFA column (+1) traps 716 (granularity 2 columns, as SS)', 'C3.7 TSsf SFA col+1 (mxf8 qs_ts)', '716')
# ---- (8) fp6 TS-A at M=64
n = 'C3.8 TS e3m2 (q_ts) M64'
if st(n) == 'ok':
    r = R[n]
    v('fp6 (e3m2) TS-A at M=64: one element per byte, low 6 bits, read from the M=64 D lane (32*(m//16)+m%16)',
      'CONFIRMED' if r['law_match'] == r['n'] and r.get('other_lanes_sentinel') else 'REFUTED', n, f"hyps {r['hyps']} n={r['n']}, unused lanes sentinel {r.get('other_lanes_sentinel')}")
else:
    v('fp6 (e3m2) TS-A at M=64 runs', 'REFUTED' if st(n) != 'missing' else 'NOT-EVALUATED', n, code(n))
# ---- CORE 4
def tagv(claim, n, extra=''):
    r = R.get(n)
    if r is None: v(claim, 'NOT-EVALUATED', n, 'missing'); return
    if r['status'] != 'ok': v(claim, 'REFUTED', n, f"error code {r['code']}"); return
    disc = {k: x for k, x in r['rivals'].items() if k not in r.get('nondisc_rivals', [])}
    good = r['law_match'] == r['n'] and len(disc) > 0 and all(x < r['n'] for x in disc.values())
    v(claim, 'CONFIRMED' if good else ('REFUTED' if r['law_match'] < r['n'] else 'NOT-EVALUATED'), n,
      f"law {r['law_match']}/{r['n']}, rivals {r['rivals']} (identical to the law on CPU, not discriminating: {r.get('nondisc_rivals')}), nontag {r.get('nontag')} {extra}")
for lbo in (36880, 65536, 81920):
    tagv(f'smem desc: LBO {lbo} B (> 32768) is used as given (no wrap at 32 KiB / 64 KiB)', f'C4.1 A K none LBO={lbo} SBO=256')
for sbo in (12304, 32768, 65536):
    tagv(f'smem desc: SBO {sbo} B (> 6144) is used as given', f'C4.1 B K none N16 LBO=128 SBO={sbo}')
n = 'C4.1 A K none LBO=0x3fff0 start=1024 (wrap)'
tagv('smem desc: start + LBO wraps modulo 2^18 (LBO field max 0x3fff0 reads start-16)', n)
tagv('mode 1 (128B/32B-atom) K-major at M=64 (tf32) follows the mode-1 K-major law on the M=64 D lanes', 'C4.2 M1 A K tf32 M64 (128,1024)')
n = 'C4.2 M1 A K e2m1 (q_ss f8f6f4) M128 N32 (128,1024)'
if st(n) == 'ok':
    r = R[n]
    v('mode 1 with sub-byte K-major (e2m1 chunk16 under kind::f8f6f4) follows the mode-1 law with chunk16 packing',
      'CONFIRMED' if r['law_match'] == r['n'] else 'REFUTED', n, f"law {r['law_match']}/{r['n']}, rivals {r['rivals']}")
else:
    v('mode 1 with sub-byte K-major (e2m1) runs', 'REFUTED' if st(n) != 'missing' else 'NOT-EVALUATED', n, f'error code {code(n)}')
for sbo in (48, 80):
    n = f'C4.3 M1 A K tf32 (128,{sbo})'
    if st(n) == 'ok':
        tagv(f"mode-1 SBO={sbo} runs and is used as given (rule is 'SBO < 32 -> 716', not 'SBO = 16 mod 32 -> 716')", n)
    else:
        v(f"mode-1 SBO alignment rule is 'SBO = 16 mod 32 -> 716' (SBO={sbo} traps)", 'CONFIRMED' if code(n) == '716' else 'REFUTED', n, f'error code {code(n)}')
tagv('mode-1 SBO=64 (32-B aligned, < atom) control runs with the law', 'C4.3 M1 A K tf32 (128,64)')
for tag in ('64B K bf16 (0,512)', '32B K bf16 (0,256)', 'none MN bf16 (2048,128)', '128B K tf32 (0,1024)', '64B MN bf16 (4096,512)'):
    tagv(f'{tag}: clean descriptor follows the address law (control)', f'C4.4 {tag} clean')
    tagv(f'{tag}: reserved bits 14,15,30,31,46,47,48,53..60 set jointly on A have no effect', f'C4.4 {tag} reserved')
    tagv(f'{tag}: lbo_mode (bit 52) = 1 has no effect', f'C4.4 {tag} lbo_mode1')
for j in (1, 2, 3):
    tagv(f'K-major no-swizzle K-block {j} is read at start + 2*LBO*j (distinct tags per K-block; rival start+LBO*j)', f'C4.5 K none (2048,128) Kblk j={j} start=+{4096*j}')
    tagv(f'MN-major no-swizzle K-block {j} is read at start + 2*LBO*j (LBO = 8-k group stride)', f'C4.5 MN none (2048,128) Kblk j={j} start=+{4096*j}')
    tagv(f'MN-major 128B K-block {j} is read at start + 2*SBO*j (SBO = 8-k group stride; XOR after the add)', f'C4.5 MN 128B (8192,1024) Kblk j={j} start=+{2048*j}')
