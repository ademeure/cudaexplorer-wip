"""Reference: the MoE of one Kimi-Linear block for one token, in float64,
with upstream's bf16 rounding points (MoE.step), and a tie guard.

x[2304] (the RMS-normed hidden) -> out[2304]:

    logits = bf16(x @ router_w) [E];  p = softmax(logits)
    the 8 experts of largest p;  w = p / (sum of their p + 1e-9) * 2.446
    out = bf16(sum_j w_j ffn_j(x) + ffn_shared(x))
    ffn(x) = (silu(x @ G) * (x @ U)) @ Dn     (no rounding inside)

Expert e (e = E: the shared one) is columns [2048 e, 2048 e + 1024) (G)
and [2048 e + 1024, 2048 (e + 1)) (U) of the gate/up triple (K = 2304),
and rows [1024 e, 1024 (e + 1)) of the down triple (N = 2304). A W4A16
weight is upstream's bf16(bf16(code - zero) * scale); a kernel that
dequantizes exactly ((code - zero) * scale in f32) is just as right, and
the tolerances admit both.

The tie guard. A kernel forms the logits in f32 and rounds them to bf16,
so each can land one bf16 step (ulp) either side of the reference's, and
equal ones are ordered by the kernel's own tie rule. With every logit
anywhere from STEPS bf16 values below l to STEPS above (bf16_neighbour:
below a power of two the step halves), an expert is in every routing when
at most 7 others can reach its lowest value, and can be in one when at
most 7 others are surely above its highest; the 8 are filled from the
possible ones in every way one threshold allows (no chosen expert's
highest value below an unchosen one's lowest). Where that gives more
than one routing, the
reference returns {"any_of": [one output per routing]}
(refcheck.reference_alternatives) and a kernel passes on any one. At most
MAX_ROUTINGS; more is refused, not guessed.

Adapted from KernelBench-Mega benchmarks/mega/problems/
02_kimi_linear_decode (reference.py: MoE, QuantExperts), rewritten in
numpy. github.com/Infatoshi/kernelbench.com at
a575863d095c90ac8850866c2a4ae82c7ec80118.
MIT License, Copyright (c) 2026 Elliot Arledge (full text: bench/NOTICE).
"""
from itertools import combinations
from math import comb

import numpy as np

D, INTER, TOP, SCALE = 2304, 1024, 8, 2.446
GROUP = 128
#: how many bf16 steps a correct kernel's logit may sit from the
#: reference's (its f32 sum rounds to the neighbour across a midpoint)
STEPS = 1
#: the most routings the guard admits
MAX_ROUTINGS = 64


def bf16(x):
    """Round to the nearest bf16 (ties to even), exactly from float64."""
    x = np.asarray(x, dtype=np.float64)
    m, e = np.frexp(x)
    with np.errstate(invalid="ignore"):
        r = np.ldexp(np.rint(m * 256.0), e - 8)
    return np.where(np.isfinite(x), r, x)


def dequant_cols(w_q, scales, zeros, k, n, c0, c1):
    """Columns [c0, c1) of a W4A16 triple [k, n] as upstream's dequant
    makes them: bf16(bf16(code - zero) * scale)."""
    b = np.asarray(w_q, dtype=np.uint8).reshape(k // 2, n)[:, c0:c1]
    q = np.empty((k, c1 - c0))
    q[0::2] = b & 15
    q[1::2] = b >> 4
    s = np.asarray(scales, dtype=np.float64).reshape(k // GROUP, n)[:, c0:c1]
    z = np.asarray(zeros, dtype=np.float64).reshape(k // GROUP, n)[:, c0:c1]
    return bf16(bf16(q - np.repeat(z, GROUP, 0)) * np.repeat(s, GROUP, 0))


def dequant_rows(w_q, scales, zeros, n, r0, r1):
    """Rows [r0, r1) of a W4A16 triple with n columns, bf16(bf16(code -
    zero) * scale) as upstream's dequant (r0, r1
    multiples of the group)."""
    b = np.asarray(w_q, dtype=np.uint8).reshape(-1, n)[r0 // 2:r1 // 2]
    q = np.empty((r1 - r0, n))
    q[0::2] = b & 15
    q[1::2] = b >> 4
    s = np.asarray(scales, dtype=np.float64).reshape(-1, n)[r0 // GROUP:r1 // GROUP]
    z = np.asarray(zeros, dtype=np.float64).reshape(-1, n)[r0 // GROUP:r1 // GROUP]
    return bf16(bf16(q - np.repeat(z, GROUP, 0)) * np.repeat(s, GROUP, 0))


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


def moe_step(x, router_w, ffn, n_exp):
    """The MoE output(s) for x: a list with one bf16 vector per admissible
    routing. ``ffn(e, x)`` is expert e's f64 output (e = n_exp: shared)."""
    logits = bf16(x @ router_w)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    shared = ffn(n_exp, x)
    cache = {}
    outs = []
    for sel in routings(logits):
        w = p[list(sel)]
        w = w / (w.sum() + 1e-9) * SCALE
        acc = shared.copy()
        for e, we in zip(sel, w):
            if e not in cache:
                cache[e] = ffn(e, x)
            acc += we * cache[e]
        outs.append(bf16(acc))
    return outs


def kbm_moe_decode(args, p):
    (x, router_w, gu_w_q, gu_scales, gu_zeros, dn_w_q, dn_scales, dn_zeros,
     _out, _ws, n_exp) = args
    n_exp = int(n_exp)
    x = np.asarray(x, dtype=np.float64).reshape(D)
    ngu = (n_exp + 1) * 2 * INTER

    def ffn(e, v):
        gu = v @ dequant_cols(gu_w_q, gu_scales, gu_zeros, D, ngu,
                              2 * INTER * e, 2 * INTER * (e + 1))
        g, u = gu[:INTER], gu[INTER:]
        h = g / (1.0 + np.exp(-g)) * u
        return h @ dequant_rows(dn_w_q, dn_scales, dn_zeros, D, INTER * e, INTER * (e + 1))

    outs = moe_step(x, np.asarray(router_w, dtype=np.float64).reshape(D, n_exp), ffn, n_exp)
    return [outs[0]] if len(outs) == 1 else {"any_of": [[o] for o in outs]}


def router_tie(args, p, rng):
    """A builder variant: the router column of the 9th-ranked expert made
    a copy of the 8th's, so their logits tie exactly at the top-8 boundary
    and the tie guard's alternatives are exercised on every run (upstream
    met exact ties at seeds 2 and 10). Which of the two a kernel keeps is
    its own tie rule: both pass."""
    x = np.asarray(args[0], dtype=np.float64).reshape(D)
    w = np.asarray(args[1], dtype=np.float32).reshape(D, int(p["E"])).copy()
    order = np.argsort(-bf16(x @ w.astype(np.float64)), kind="stable")
    w[:, order[TOP]] = w[:, order[TOP - 1]]
    return {"router_w": w}
