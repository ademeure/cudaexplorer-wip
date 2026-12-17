"""kinds: per tcgen05 kind -> (form prefix, idesc builder, fill_a, fill_sf, expect per MMA, int?)"""
from cfglib import *
ONE = {'bf16': 0x3f803f80, 'f16': 0x3c003c00, 'tf32': 0x3f800000, 'e4m3': 0x38383838, 'e5m2': 0x3c3c3c3c,
       'e2m3': 0x08080808, 'e3m2': 0x0c0c0c0c, 'e2m1x8': 0x02020202, 'i8': 0x01010101, 'e2m1x4': 0x22222222}
KINDS = {
 # name: (form base, idesc(M,N), fill, fill_sf, expect, is_int, blockscaled)
 'bf16':  ('h', lambda M, N: idesc_dense(M, N, 1, 1, 1), ONE['bf16'], 0, 16.0, False, False),
 'f16':   ('h', lambda M, N: idesc_dense(M, N, 1, 0, 0), ONE['f16'], 0, 16.0, False, False),
 'tf32':  ('h', lambda M, N: idesc_dense(M, N, 1, 2, 2), ONE['tf32'], 0, 8.0, False, False),
 'e4m3':  ('q', lambda M, N: idesc_dense(M, N, 1, 0, 0), ONE['e4m3'], 0, 32.0, False, False),
 'e5m2':  ('q', lambda M, N: idesc_dense(M, N, 1, 1, 1), ONE['e5m2'], 0, 32.0, False, False),
 # fp6/fp4 in f8f6f4 use the chunk16 container (16 elements in the first 12/8 B of each 16-B chunk, E0580 sem3); the uniform byte
 # fills decode to [1,-0,0,.25]x4 (e2m3), [1,-2,0,.1875]x4 (e3m2), [1,0]x8 (e2m1) per chunk -> dot over K=32 = 8.5 / 40.28125 / 16
 'e2m3':  ('q', lambda M, N: idesc_dense(M, N, 1, 3, 3), ONE['e2m3'], 0, 8.5, False, False),
 'e3m2':  ('q', lambda M, N: idesc_dense(M, N, 1, 4, 4), ONE['e3m2'], 0, 40.28125, False, False),
 'e2m1':  ('q', lambda M, N: idesc_dense(M, N, 1, 5, 5), ONE['e2m1x8'], 0, 16.0, False, False),
 's8':    ('i', lambda M, N: idesc_dense(M, N, 2, 1, 1), ONE['i8'], 0, 32, True, False),
 'u8':    ('i', lambda M, N: idesc_dense(M, N, 2, 0, 0), ONE['i8'], 0, 32, True, False),
 'mxf8':  ('qs', lambda M, N: idesc_bs(M, N, 0, 0, 1), ONE['e4m3'], 0x7f7f7f7f, 32.0, False, True),
 'mxf4':  ('o2', lambda M, N: idesc_bs(M, N, 1, 1, 1), ONE['e2m1x4'], 0x7f7f7f7f, 64.0, False, True),
 'nvf4':  ('o4', lambda M, N: idesc_bs(M, N, 1, 1, 0), ONE['e2m1x4'], 0x38383838, 64.0, False, True),
}
def cell(kind, M, N, ts=False, ws=False, **kw):
    base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
    form = base + ('ws' if ws else '') + ('_ts' if ts else '_ss')
    # .ws D footprint (E0580 sem4): M=32 -> N/4 columns x 128 lanes, M=64 -> N/2 columns x 128 lanes
    ccol = (N * M // 128 - 1) if (ws and M < 128) else N - 1
    row = cfg(idf(M, N), expect=exp, expect_int=isint, check_col=ccol, half_lanes=(M == 64 and not ws), **kw)
    meta = dict(kind=kind, M=M, N=N, form=form)
    return form, (fill, fill, fsf), meta, row
