"""Reference: one decode step of KernelBench-Mega's Kimi-Linear W4A16
block, in float64, with upstream's bf16 rounding points (Model.step).

hidden[2304] bf16 -> hidden, over four layers [KDA, KDA, KDA, MLA]; each
is RMSNorm -> attention -> residual -> RMSNorm -> MoE -> residual
(Block.step), the RMSNorm weights upstream's ones. The state is updated
in place: S [3, 32, 128, 128] f32 (the KDA layers) and the bf16 state
buffer (the three KDA layers' conv windows, then the MLA cache of ctx + 1
rows; the step writes row ctx). The packing (offsets in elements) is
LAYOUT below and in README.md.

The math of each piece is the component tasks' (kbm_kda_decode_step,
kbm_mla_decode, kbm_moe_decode), copied here so this file alone judges
the task. A W4A16 weight is upstream's bf16(bf16(code - zero) *
scale); a kernel that dequantizes exactly is just as right, and the
tolerances admit both. The MoE's tie guard runs at every layer: a later layer's
routing depends on the earlier ones', so the admissible answers are a
tree, walked depth first; every leaf (hidden, S, state) is one
alternative of {"any_of": [...]} (at most MAX_ROUTINGS leaves).

Adapted from KernelBench-Mega benchmarks/mega/problems/
02_kimi_linear_decode (reference.py), rewritten in numpy.
github.com/Infatoshi/kernelbench.com at a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
from itertools import combinations
from math import comb

import numpy as np

D, H, DK, C = 2304, 32, 128, 4096               # hidden; KDA heads x dim
NOPE, ROPE, VH, LORA = 128, 64, 128, 512        # MLA
NQA = H * (NOPE + ROPE) + LORA + ROPE           # 6720: MLA q | kv_a
NKVB = H * (NOPE + VH)                          # 8192
INTER, TOP, SCALE = 1024, 8, 2.446              # MoE
GROUP, EPS, THETA = 128, 1e-6, 10000.0
#: rows of the latent cache the reference projects through kv_b at once
BLOCK = 2048
#: the tie guard: a correct kernel's bf16 router logit may sit this many
#: bf16 steps from the reference's (its own f32 sums, and a residual stream
#: one bf16 rounding apart after earlier layers)
STEPS = 2
#: the most admissible answers (leaves of the routing tree)
MAX_ROUTINGS = 64


def layout(E):
    """Element offsets of every packed tensor, by n_experts E."""
    kn_moe = 3 * 4 * C                          # after the three KDA q|k|v|g blocks
    kn_kvb = kn_moe + 4 * (E + 1) * 2 * INTER
    kn_mla = kn_kvb + NKVB
    nk_moe = 4 * C
    return {
        # kn triple (K = 2304) columns
        "kn_kda": [L * 4 * C for L in range(3)],                  # q | k | v | g, 4 x 4096
        "kn_moe": [kn_moe + m * (E + 1) * 2 * INTER for m in range(4)],  # expert e at + 2048 e
        "kn_kvb": kn_kvb,                                         # 8192 wide, rows 0..511
        "kn_mla": kn_mla,                                         # q | kv_a, 6720 wide
        "kn_n": kn_mla + NQA,
        # nk triple (N = 2304) rows
        "nk_kda": [L * C for L in range(3)],                      # o_proj, 4096 rows
        "nk_mla": 3 * C,                                          # o_proj, 4096 rows
        "nk_moe": [nk_moe + m * (E + 1) * INTER for m in range(4)],  # expert e at + 1024 e
        "nk_k": nk_moe + 4 * (E + 1) * INTER,
        # small bf16 weights
        "router": [m * D * E for m in range(4)],                  # [2304, E]
        "beta": [4 * D * E + L * D * H for L in range(3)],        # [2304, 32]
        "small_n": 4 * D * E + 3 * D * H,
        # bf16 state: conv windows [3 layers][3 (q, k, v)][3 rows][4096], then the cache
        "conv": [L * 9 * C for L in range(3)],
        "cache": 27 * C,
    }


def bf16(x):
    """Round to the nearest bf16 (ties to even), exactly from float64."""
    x = np.asarray(x, dtype=np.float64)
    m, e = np.frexp(x)
    with np.errstate(invalid="ignore"):
        r = np.ldexp(np.rint(m * 256.0), e - 8)
    return np.where(np.isfinite(x), r, x)


class Triple:
    """A W4A16 triple [k, n] (codes along K, per-128 bf16 scales and zeros);
    blocks of it dequantized on demand as upstream's dequant makes them:
    bf16(bf16(code - zero) * scale)."""

    def __init__(self, w_q, scales, zeros, n):
        self.b = np.asarray(w_q, dtype=np.uint8).reshape(-1, n)
        self.s = np.asarray(scales, dtype=np.float64).reshape(-1, n)
        self.z = np.asarray(zeros, dtype=np.float64).reshape(-1, n)

    def block(self, r0, r1, c0, c1):
        q = np.empty((r1 - r0, c1 - c0))
        b = self.b[r0 // 2:r1 // 2, c0:c1]
        q[0::2] = b & 15
        q[1::2] = b >> 4
        g0, g1 = r0 // GROUP, r1 // GROUP
        return bf16(bf16(q - np.repeat(self.z[g0:g1, c0:c1], GROUP, 0))
                    * np.repeat(self.s[g0:g1, c0:c1], GROUP, 0))


def rmsnorm(x):
    return bf16(x / np.sqrt(np.mean(x * x) + EPS))


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def kda(x, w, L, S, conv):
    """KDA layer L on the normed x; returns (o, S, conv) (new arrays)."""
    lay = w["lay"]
    c0 = lay["kn_kda"][L]
    proj = bf16(x @ w["kn"].block(0, D, c0, c0 + 4 * C))
    qkv = proj[:3 * C].reshape(3, C)
    win = np.concatenate([conv, qkv[:, None, :]], axis=1)
    taps = np.transpose(w["conv_w"][L], (0, 2, 1))
    act = bf16(silu((win * taps).sum(axis=1)))
    q = act[0].reshape(H, DK) * DK ** -0.5
    k, v = act[1].reshape(H, DK), act[2].reshape(H, DK)
    g = -softplus(proj[3 * C:]).reshape(H, DK)
    b0 = lay["beta"][L]
    beta = 1.0 / (1.0 + np.exp(-bf16(x @ w["small"][b0:b0 + D * H].reshape(D, H))))
    S = S * np.exp(g)[:, :, None]
    pred = np.einsum("hij,hi->hj", S, k)
    S = S + beta[:, None, None] * k[:, :, None] * (v - pred)[:, None, :]
    o = np.einsum("hij,hi->hj", S, q).reshape(H * DK)
    r0 = lay["nk_kda"][L]
    out = bf16(bf16(o) @ w["nk"].block(r0, r0 + C, 0, D))
    return out, S, win[:, 1:, :]


def rope(v, pos):
    """Interleaved pairs rotated to position pos, angles in f32 (upstream)."""
    inv = 1.0 / (np.float32(THETA) ** (np.arange(0, ROPE, 2, dtype=np.float32)
                                      / np.float32(ROPE)))
    ang = (np.float32(pos) * inv).astype(np.float32)
    cos, sin = np.cos(ang).astype(np.float64), np.sin(ang).astype(np.float64)
    ev, od = v[..., 0::2], v[..., 1::2]
    out = np.empty_like(v)
    out[..., 0::2] = ev * cos - od * sin
    out[..., 1::2] = od * cos + ev * sin
    return out


def mla(x, w, cache, ctx):
    """The MLA layer on the normed x; cache [ctx + 1, 576] (row ctx is
    written). Returns (o, cache)."""
    lay = w["lay"]
    c0 = lay["kn_mla"]
    proj = bf16(x @ w["kn"].block(0, D, c0, c0 + NQA))
    q = proj[:H * (NOPE + ROPE)].reshape(H, NOPE + ROPE)
    kv = proj[H * (NOPE + ROPE):]
    q_nope = q[:, :NOPE]
    q_rope = bf16(rope(q[:, NOPE:], ctx))
    cache = cache.copy()
    cache[ctx, :LORA] = kv[:LORA]
    cache[ctx, LORA:] = bf16(rope(kv[LORA:], ctx))
    L = ctx + 1
    kb = lay["kn_kvb"]
    wkvb = w["kn"].block(0, LORA, kb, kb + NKVB).reshape(LORA, H, NOPE + VH)
    wk = np.ascontiguousarray(wkvb[:, :, :NOPE]).reshape(LORA, H * NOPE)
    wv = np.ascontiguousarray(wkvb[:, :, NOPE:]).reshape(LORA, H * VH)
    s = np.empty((L, H))
    for b in range(0, L, BLOCK):
        k_nope = bf16(cache[b:b + BLOCK, :LORA] @ wk).reshape(-1, H, NOPE)
        s[b:b + BLOCK] = ((k_nope * q_nope[None]).sum(axis=2)
                          + cache[b:b + BLOCK, LORA:] @ q_rope.T) * (NOPE + ROPE) ** -0.5
    p = np.exp(s - s.max(axis=0))
    p /= p.sum(axis=0)
    o = np.zeros((H, VH))
    for b in range(0, L, BLOCK):
        v = bf16(cache[b:b + BLOCK, :LORA] @ wv).reshape(-1, H, VH)
        o += (p[b:b + BLOCK, :, None] * v).sum(axis=0)
    r0 = lay["nk_mla"]
    return bf16(bf16(o.reshape(H * VH)) @ w["nk"].block(r0, r0 + C, 0, D)), cache


def bf16_neighbour(v, k):
    """Each bf16 value of ``v`` moved ``k`` bf16 steps (k < 0: down) along
    the representable values: below a power of two the step halves, and
    zero steps to the smallest subnormal of the other sign."""
    b = (np.asarray(v, dtype=np.float32).view(np.uint32) >> 16).astype(np.int64)
    neg = (b & 0x8000) != 0
    o = np.where(neg, -(b & 0x7FFF), b) + int(k)       # ordered: -0 and +0 meet
    bits = np.where(o < 0, 0x8000 | (-o), o).astype(np.uint32) << 16
    return bits.view(np.float32).astype(np.float64)


def routings(logits, steps=STEPS):
    """Every admissible top-8 (a sorted tuple of expert ids) when each
    logit may sit ``steps`` bf16 steps either side of ``logits``."""
    lo = bf16_neighbour(logits, -steps)
    hi = bf16_neighbour(logits, steps)
    reach = (hi[None, :] >= lo[:, None]).sum(axis=1) - 1     # others that can tie or pass e
    above = (lo[None, :] > hi[:, None]).sum(axis=1)          # others surely above e
    sure = [int(e) for e in np.flatnonzero(reach <= TOP - 1)]
    maybe = [int(e) for e in np.flatnonzero((above <= TOP - 1) & (reach > TOP - 1))]
    need = TOP - len(sure)
    if comb(len(maybe), need) > 16 * MAX_ROUTINGS:
        raise ValueError(f"{comb(len(maybe), need)} candidate routings (experts "
                         f"{maybe} for {need} places); at most {16 * MAX_ROUTINGS}")
    out = []
    for c in combinations(maybe, need):
        # a kernel produces this top 8 only if one threshold sits at or
        # below every chosen logit's highest value and at or above every
        # other's lowest (dropping a surely higher expert is impossible)
        rest = [e for e in maybe if e not in c]
        if not rest or min(hi[sure + list(c)]) >= max(lo[rest]):
            out.append(tuple(sorted(sure + list(c))))
    if len(out) > MAX_ROUTINGS:
        raise ValueError(f"{len(out)} admissible routings (experts {maybe} for "
                         f"{need} places); at most {MAX_ROUTINGS}")
    return out


def moe(x, w, m):
    """MoE layer m on the normed x: one output per admissible routing."""
    lay, E = w["lay"], w["E"]
    r0 = lay["router"][m]
    logits = bf16(x @ w["small"][r0:r0 + D * E].reshape(D, E))
    p = np.exp(logits - logits.max())
    p /= p.sum()
    g0, d0 = lay["kn_moe"][m], lay["nk_moe"][m]

    def ffn(e):
        gu = x @ w["kn"].block(0, D, g0 + 2 * INTER * e, g0 + 2 * INTER * (e + 1))
        h = silu(gu[:INTER]) * gu[INTER:]
        return h @ w["nk"].block(d0 + INTER * e, d0 + INTER * (e + 1), 0, D)

    shared, cache, outs = ffn(E), {}, []
    for sel in routings(logits):
        we = p[list(sel)]
        we = we / (we.sum() + 1e-9) * SCALE
        acc = shared.copy()
        for e, wj in zip(sel, we):
            if e not in cache:
                cache[e] = ffn(e)
            acc += wj * cache[e]
        outs.append(bf16(acc))
    return outs


def block_step(hidden, w, S, conv, cache, ctx):
    """Every admissible (hidden, S, conv, cache) after the four layers."""
    leaves = []

    def walk(layer, x, S, conv, cache):
        if layer == 4:
            leaves.append((x, S, conv, cache))
            if len(leaves) > MAX_ROUTINGS:
                raise ValueError(f"more than {MAX_ROUTINGS} admissible answers")
            return
        xn = rmsnorm(x)
        if layer < 3:
            o, s2, c2 = kda(xn, w, layer, S[layer], conv[layer])
            S = [s2 if i == layer else s for i, s in enumerate(S)]
            conv = [c2 if i == layer else c for i, c in enumerate(conv)]
        else:
            o, cache = mla(xn, w, cache, ctx)
        h = bf16(x + o)
        for mo in moe(rmsnorm(h), w, layer):
            walk(layer + 1, bf16(h + mo), S, conv, cache)

    walk(0, hidden, S, conv, cache)
    return leaves


def kbm02_kimi_linear_decode(args, p):
    (hidden, kn_w_q, kn_scales, kn_zeros, nk_w_q, nk_scales, nk_zeros, small, conv_w,
     S, state, _ws, ctx, n_exp) = args
    ctx, E = int(ctx), int(n_exp)
    lay = layout(E)
    f = lambda a: np.asarray(a, dtype=np.float64)
    w = {"lay": lay, "E": E, "kn": Triple(kn_w_q, kn_scales, kn_zeros, lay["kn_n"]),
         "nk": Triple(nk_w_q, nk_scales, nk_zeros, D), "small": f(small).reshape(-1),
         "conv_w": f(conv_w).reshape(3, 3, C, 4)}
    st = f(state).reshape(-1)
    conv = [st[lay["conv"][L]:lay["conv"][L] + 9 * C].reshape(3, 3, C) for L in range(3)]
    cache = st[lay["cache"]:].reshape(ctx + 1, LORA + ROPE)
    leaves = block_step(f(hidden).reshape(D), w, list(f(S).reshape(3, H, DK, DK)), conv,
                        cache, ctx)
    outs = [[x, np.stack(S2).reshape(-1),
             np.concatenate([c.reshape(-1) for c in conv2] + [cache2.reshape(-1)])]
            for x, S2, conv2, cache2 in leaves]
    return outs[0] if len(outs) == 1 else {"any_of": outs}


def router_tie(args, p, rng):
    """A builder variant: layer 0's router column of its 9th-ranked expert
    made a copy of the 8th's (after layer 0's attention, which the router
    does not touch), so the two tie exactly at that layer's top-8
    boundary and the tie guard's tree is exercised on every run."""
    (hidden, kn_w_q, kn_scales, kn_zeros, nk_w_q, nk_scales, nk_zeros, small, conv_w,
     S, state, _ws, ctx, n_exp) = args
    E = int(p["E"])
    lay = layout(E)
    f = lambda a: np.asarray(a, dtype=np.float64)
    w = {"lay": lay, "E": E, "kn": Triple(kn_w_q, kn_scales, kn_zeros, lay["kn_n"]),
         "nk": Triple(nk_w_q, nk_scales, nk_zeros, D), "small": f(small).reshape(-1),
         "conv_w": f(conv_w).reshape(3, 3, C, 4)}
    x = f(hidden).reshape(D)
    st = f(state).reshape(-1)
    o, _s, _c = kda(rmsnorm(x), w, 0, f(S).reshape(3, H, DK, DK)[0],
                    st[lay["conv"][0]:lay["conv"][0] + 9 * C].reshape(3, 3, C))
    xn = rmsnorm(bf16(x + o))
    out = np.asarray(small, dtype=np.float32).reshape(-1).copy()
    r0 = lay["router"][0]
    router = out[r0:r0 + D * E].reshape(D, E)
    order = np.argsort(-bf16(xn @ router.astype(np.float64)), kind="stable")
    router[:, order[TOP]] = router[:, order[TOP - 1]]
    return {"small": out}
