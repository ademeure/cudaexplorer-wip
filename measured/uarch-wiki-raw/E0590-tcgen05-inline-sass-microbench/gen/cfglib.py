"""cfglib: build tcmma cfg rows (16 x u32) and decode res rows."""
import struct

def f32bits(x): return struct.unpack('<I', struct.pack('<f', x))[0]

# kind::f16 / tf32 / f8f6f4 / i8 dense idesc (CUTLASS UMMA::InstrDescriptor layout)
def idesc_dense(M, N, cfmt=1, afmt=1, bfmt=1, a_major=0, b_major=0, neg_a=0, neg_b=0, sat=0,
                sparse=0, sp_id2=0, max_shift=0):
    return (sp_id2 & 3) | (sparse << 2) | (sat << 3) | ((cfmt & 3) << 4) | ((afmt & 7) << 7) | ((bfmt & 7) << 10) | \
           (neg_a << 13) | (neg_b << 14) | (a_major << 15) | (b_major << 16) | (((N >> 3) & 0x3f) << 17) | \
           (((M >> 4) & 0x1f) << 24) | ((max_shift & 3) << 30)

# block-scaled idesc (UMMA::InstrDescriptorBlockScaled)
def idesc_bs(M, N, afmt, bfmt, sf_fmt, a_sf_id=0, b_sf_id=0, k_size=0, a_major=0, b_major=0, neg_a=0, neg_b=0,
             sparse=0, sp_id2=0):
    return (sp_id2 & 3) | (sparse << 2) | ((b_sf_id & 3) << 4) | ((afmt & 7) << 7) | ((bfmt & 3) << 10) | \
           (neg_a << 13) | (neg_b << 14) | (a_major << 15) | (b_major << 16) | (((N >> 3) & 0x3f) << 17) | \
           (sf_fmt << 23) | (((M >> 4) & 0x1f) << 24) | ((a_sf_id & 3) << 29) | (k_size << 31)

def sdesc(lbo, sbo, version=1, base_off=0, lbo_mode=0, swizzle=0):
    """returns (lo_template_without_addr, hi) of a shared-memory matrix descriptor."""
    lo = ((lbo >> 4) & 0x3fff) << 16
    hi = ((sbo >> 4) & 0x3fff) | ((version & 3) << 14) | ((base_off & 7) << 17) | (lbo_mode << 20) | ((swizzle & 7) << 29)
    return lo, hi

def cfg(idesc, a_off=0, a_desc=(8 << 16, (256 >> 4) | (1 << 14)), b_off=48 * 1024, b_desc=(8 << 16, (256 >> 4) | (1 << 14)),
        d_rel=0, a_tmem_rel=384, sfa_rel=256, sfb_rel=320, meta_rel=0xffffffff, expect=0.0, expect_int=False,
        ladder=(2, 4, 8, 16), nreps=3, check_col=0, single=1, skip_check=False, half_lanes=False, dstride=0):
    e = (expect & 0xffffffff) if expect_int else f32bits(expect)
    lad = sum((x & 0xff) << (8 * i) for i, x in enumerate(ladder))
    flags = (1 if expect_int else 0) | (2 if skip_check else 0) | (4 if half_lanes else 0) | ((nreps & 0xff) << 8) | ((check_col & 0xff) << 16)
    return [idesc & 0xffffffff, a_off, a_desc[0], a_desc[1], b_off, b_desc[0], b_desc[1], d_rel, a_tmem_rel,
            sfa_rel, sfb_rel, meta_rel & 0xffffffff, e, lad, flags, single | (dstride << 16)]

def decode_res(words, ncfg, nctas, cfgs):
    """words: flat u32 list. returns per cfg list of per-cta dicts."""
    out = []
    for c in range(ncfg):
        lad = [(cfgs[c][13] >> (8 * p)) & 0xff for p in range(4)]
        nreps = (cfgs[c][14] >> 8) & 0xff or 3
        per = []
        for b in range(nctas):
            R = words[64 * (b * ncfg + c): 64 * (b * ncfg + c) + 64]
            pts = []
            for p in range(4):
                if not lad[p]: continue
                reps = [(R[2 * (p * 4 + r)], R[2 * (p * 4 + r) + 1]) for r in range(nreps)]
                pts.append((lad[p] * 16, reps))
            short = [(R[48 + 2 * r], R[49 + 2 * r]) for r in range(4)]
            commit = R[56:60]
            per.append(dict(points=pts, short=short, commit=commit, bad=R[60], v0=R[61], v1=R[62], smid=R[63]))
        out.append(per)
    return out
