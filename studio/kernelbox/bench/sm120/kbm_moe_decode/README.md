# kbm_moe_decode

## Problem

The MoE of one block of KernelBench-Mega's Kimi-Linear model
(`02_kimi_linear_decode`) for one token: upstream's `MoE.step`, without
the block's RMSNorm and residual. A component of the megakernel
(`kbm02_kimi_linear_decode`).

```
x         [2304]              bf16    the RMS-normed hidden (N(0, 1))
router_w  [2304, E]           bf16    N(0, 0.02)
gu_w_q, gu_scales, gu_zeros   W4A16   gate|up of E + 1 experts: K = 2304, N = (E + 1) x 2048
dn_w_q, dn_scales, dn_zeros   W4A16   down of E + 1 experts: K = (E + 1) x 1024, N = 2304
out       [2304]              bf16    out
ws                            f32     the kernel's workspace (never checked)
n_exp                         i32     E
```

```
logits = bf16(x @ router_w);  p = softmax(logits)
the 8 experts of largest p;  w = p / (their sum + 1e-9) * 2.446
out = bf16(ffn_shared(x) + sum_j w_j ffn_j(x))
ffn(x) = (silu(x @ G) * (x @ U)) @ Dn                 (f32 inside, no rounding)
```

Expert e is columns [2048 e, 2048 e + 1024) (gate) and [2048 e + 1024,
2048 (e + 1)) (up) of the gate|up triple and rows [1024 e, 1024 (e + 1))
of the down triple; e = E is the shared expert. AWQ quantizes each column
in groups of 128 rows, so these stacks are exactly upstream's 2 x (E + 1)
separate triples (`seed_patterns` `u4_awq`, N(0, 0.02) like upstream's
`QuantExperts.init_random`).

**The tie guard.** The top 8 of E is a hard decision on bf16 logits, and
upstream met exact ties (its DEVLOG: seeds 2 and 10, and a correct kernel
at cosine 0.977 at seed 5). A kernel forms each logit in f32 and rounds it
to bf16, so it can sit one bf16 step either side of the reference's, and
equal logits are ordered by the kernel's own tie rule. With every logit
anywhere from the bf16 value below l to the one above (below a power of
two the step halves), the reference (`ref.routings`) puts an
expert in every routing when at most 7 others can reach its lowest value,
lets it into some when at most 7 others are surely above its highest,
and fills the 8 from those in every way a single threshold allows (never
keeping an expert whose highest value is below a dropped one's lowest).
Where that gives more than one routing it returns `{"any_of": [the
output of each]}` and a kernel passes on any one (at most 64; more is
refused). About one token in five at E = 64 has a second admissible
routing; a correct kernel's routing is always among them. The guard
covers which experts are picked; a logit one step off also moves the
picked experts' weights a little, which the tolerance covers (Checks).

## Why it matters

The MoE is most of the block's weights: E + 1 experts of 7 MB (bf16:
28 MB) each, of which a token reads nine (34 MB in W4A16). The routed
eight change with every token, so they cannot stay in L2 across tokens;
the shared one and the router can.

## Speed of light

`bytes` = the router (2304 x E x 2) and the nine experts a token runs:
gate|up 2.36 + 0.15 MB and down 1.18 + 0.07 MB each (codes, then scales
and zeros), plus x and out: 34.2 MB at E = 64, on the read curve. The routed experts change from token to token; their
byte count does not.

## Baseline

`baseline.cu`: one cooperative launch, `2 * num_sms` CTAs of 256 threads,
four phases split by `grid.sync()`: the router logits and the shared
expert's gate|up (partial sums over three K-chunks); every CTA then routes
alike (top 8, ties to the lower id) and the routed experts' gate|up run;
per (expert, 128 output columns, K-chunk of 512) `h = silu(g) * u`, then
down's partial sums; then out. Every sum has one owner and a fixed order
(deterministic).

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| e64 | E=64 | 88.90 | 90.35 | 26.23 (read) | 30% | 384 | 24% |

Checks: 6 of 6 passed, every target shape included (0 on a sampled output; most bad elements in one check: output 8: 0), inputs reseeded with salt 1989893330. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

On the args and on every variant at E = 16 (top 8 of 16; the target's
E = 64 is checked on its args): x x8, `router_tie` (a builder: the
9th-ranked expert's router column made a copy of the 8th's, so the two
tie exactly at the boundary and the guard's alternatives are exercised on
every run), and `frac_zeros` (both triples with fractional zero-points,
which a kernel that rounds them fails). out is compared element by
element against each admissible routing's output, within 0.02 + 2% (x8:
1.5); the emulations' worst was 4.8e-3 (x8: 0.5), the median 0.31 (x8:
33). The routing alternatives cover which experts a correct kernel picks;
the atol covers a router logit that lands one bf16 step from the
reference's without changing the pick, which still moves the experts'
weights a little (test_bench_kbm checks each such step).

The reference dequantizes like upstream, `bf16(bf16(code - zero) *
scale)`; a kernel that dequantizes exactly (in f32) is just as right, and
the tolerances admit both: they come from float32 emulations of both
kinds of kernel (other summation order, bf16 at upstream's other points)
against the float64 reference, three salts on every check shape and
variant. Each atol is about twice the emulations' worst and under the
output's median |value| at the target, so an all-zero or wrong-scale
output fails; that is stricter than upstream's cosine >= 0.98, which a
wrong state element or cache row barely moves.

## KernelBench-Mega

Upstream: `benchmarks/mega/problems/02_kimi_linear_decode` at `a575863d`
of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026 Elliot
Arledge; bench/NOTICE): the math, the 2.446 scaling and the weight
distributions come from its `MoE` and `QuantExperts`; E = 64 is its
`n_experts`. The real Kimi-Linear-48B-A3B's 256 (upstream's "bump it once
the problem is calibrated") is left out for now: its 0.95 GB of weights
pass the 900 s a bench call may take while the worker draws each AWQ part
from its own pass over the sample. x is N(0, 1), what upstream's RMSNorm (weight
ones) hands the MoE. Upstream checks only the whole block's hidden; it
has no MoE score. This task is ours, a graded step toward the megakernel.

## Ideas

- Route earlier: the router is 2304 x E; finish it in the first phase
  with a few CTAs while the rest stream the shared expert.
- One CTA per 128 output columns over the whole K for gate|up (16 tiles
  an expert, 144 for nine): no partial sums.
- Fuse silu * up into the down projection's load of h: each down CTA
  needs only its K-chunk of h.
- 16-byte loads of codes; dequantize with the `(q | 0x4300)` bf16 trick.
