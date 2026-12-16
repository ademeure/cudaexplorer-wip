# EXP-VAL: end-to-end prediction test of the derived sparse model. Random compressed A, random B, random VALID metadata
# per (row, K-group) placed by the derived layout formula; every metadata bit NOT used by the formula is filled with random
# garbage (other columns, other lanes, unused halves). Reference = numpy gather-GEMM. Exact small-integer data.
import sys; sys.path.insert(0, '<scratch>/tc5/x_sparse')
from sp_lib import *
rng = np.random.default_rng(580)
GK = lambda kind: {'tf32': 2, 'mxf4': 8, 'nvf4': 8}.get(kind, 4)
def place(kind, M, m, g, sp):
    """(column offset, lane, nibble) of metadata (row m, group g) - the derived law."""
    if kind in ('bf16', 'f16', 'tf32'):
        dl = m if M == 128 else (m // 16) * 32 + m % 16
        return sp, (dl & ~15) | (m & 7) | ((g // 4) << 3), 4 * ((m >> 3) & 1) + g % 4
    dl = m if M == 128 else (m // 16) * 32 + m % 16
    return g // 8, dl, g % 8
VALS = {'bf16': [-3, -2, -1, 0, 1, 2, 3], 'f16': [-3, -2, -1, 0, 1, 2, 3], 'tf32': [-3, -2, -1, 0, 1, 2, 3],
        'e4m3': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], 'u8': list(range(0, 16)), 'mxf8': [-3, -2, -1, 0, 1, 2, 3],
        'mxf4': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], 'nvf4': [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]}
tests = []
def mk(kind, M, N, sp=0, ts=False, seed_tag=''):
    k = KIND[kind]; K = k['K']; Kc = K // 2; G = GK(kind); NG = K // G
    av = rng.choice(VALS[kind], size=(128, Kc)).astype(np.float64)
    bv = rng.choice(VALS[kind], size=(max(N, 8), K)).astype(np.float64)
    ac = np.vectorize(k['enc'])(av).astype(np.int64); bc = np.vectorize(k['enc'])(bv).astype(np.int64)
    meta = rng.integers(0, 2 ** 32, size=(128, 128), dtype=np.uint64).astype(np.uint32)   # garbage everywhere
    valid = [0x4, 0x8, 0xc, 0x9, 0xd, 0xe] if kind != 'tf32' else [0x4, 0xe]
    codes = rng.choice(valid, size=(M, NG))
    for m in range(M):
        for g in range(NG):
            c, lane, nib = place(kind, M, m, g, sp)
            w = int(meta[lane, c]); w = (w & ~(0xf << 4 * nib)) | (int(codes[m, g]) << 4 * nib); meta[lane, c] = w
    # reference
    ref = np.zeros((M, N))
    per = Kc // NG     # compressed elements per group (2 for 2:4, 1 for tf32, 4 for 4:8 pairs)
    for m in range(M):
        for g in range(NG):
            cd = int(codes[m, g]); i0 = min(cd & 3, 2); i1 = max(cd >> 2, 1)
            for s in range(per):
                j = g * per + s
                if kind == 'tf32': kk = 2 * g + (1 if cd == 0xe else 0)
                elif kind in ('mxf4', 'nvf4'): kk = 8 * g + 2 * (i0 if s < 2 else i1) + (s % 2)
                else: kk = 4 * g + (i0 if s == 0 else i1)
                ref[m, :] += av[m, j] * bv[:N, kk]
    form = None
    if ts: form = {'bf16': 'h_ts', 'tf32': 'h_ts', 'e4m3': 'q_ts', 'mxf8': 'qs_ts', 'nvf4': 'o4_ts'}[kind]
    c, img, info = build(kind, M=M, N=N, meta_img=meta, sp_id2=sp, meta_rel=256, form=form, a_override=(av, ac), b_override=(bv, bc))
    if ts:
        per32 = 32 // k['bits']; words = np.zeros((128, Kc // per32), dtype=np.uint64)
        for e in range(per32): words |= (ac[:, e::per32].astype(np.uint64) & ((1 << k['bits']) - 1)) << np.uint64(e * k['bits'])
        lanes = d_lane_rows(M)
        for m in range(M): img.t[lanes[m], 100:100 + words.shape[1]] = words[m].astype(np.uint32)
        c[8] = 256 + 100
    tests.append(dict(cfg=c, img=img, form=info['form'], info=info, ref=ref, kind=kind, M=M, N=N, name=f'{kind} M{M} N{N} sp{sp}{" TS" if ts else ""}{seed_tag}'))
for kind in ['bf16', 'f16', 'tf32', 'e4m3', 'u8', 'mxf8', 'mxf4', 'nvf4']:
    for rep in range(2):
        mk(kind, 128, KIND[kind]['K'] if kind != 'tf32' else 64, seed_tag=f' r{rep}')
for kind in ['bf16', 'tf32', 'e4m3', 'u8']:
    mk(kind, 64, 64)
for kind in ['bf16', 'f16', 'tf32']:
    mk(kind, 128, 64, sp=1); mk(kind, 64, 64, sp=1)
for kind in ['bf16', 'tf32', 'e4m3', 'mxf8', 'nvf4']:
    mk(kind, 128, 128 if kind != 'nvf4' else 128, ts=True)
mk('bf16', 64, 64, ts=True); mk('e4m3', 64, 64, ts=True)
mk('bf16', 128, 256); mk('e4m3', 128, 256); mk('nvf4', 128, 256)
res = run_tests(tests, 'spVAL', per_item=4, timeout=4.0, cache=f'{HERE}/expVAL.pkl')
out = []
for t, (st, D, Tm) in zip(tests, res):
    if st != 'ok': print(f"{t['name']:28s} {st} {str(D)[:150]}"); out.append(dict(name=t['name'], status=st, err=str(D)[:300])); continue
    k = KIND[t['kind']]; lanes = d_lane_rows(t['M'])
    F = D.view(np.int32).astype(np.float64) if k['isint'] else D.view(np.float32).astype(np.float64)
    got = F[lanes][:, :t['N']]
    nbad = int((got != t['ref']).sum())
    outside = int(sum(1 for l in range(128) for c in range(256) if D[l, c] != SENT and not (l in set(lanes) and c < t['N'])))
    print(f"{t['name']:28s} mismatches {nbad}/{t['M'] * t['N']}  stray writes {outside}")
    out.append(dict(name=t['name'], status=st, mismatches=nbad, cells=t['M'] * t['N'], stray=outside))
json.dump(out, open(f'{HERE}/expVAL.json', 'w'), indent=1)
