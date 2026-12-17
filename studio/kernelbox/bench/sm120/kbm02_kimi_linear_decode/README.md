# kbm02_kimi_linear_decode

## Problem

KernelBench-Mega's `02_kimi_linear_decode`: one decode step of a
Kimi-Linear W4A16 hybrid block in ONE launch. A holdout task: it is kept
out of the suite index, and this README carries no ideas.

`step(hidden, state) -> (hidden, state)` over four layers `[KDA, KDA,
KDA, MLA]`; each is RMSNorm -> attention -> residual -> RMSNorm -> MoE ->
residual (upstream's `Block.step`), every activation rounded to bf16
where upstream's rounds it:

- **KDA** (layers 0-2): kbm_kda_decode_step's math. W4A16 q, k, v and g
  projections (2304 -> 4096 each), a width-4 causal conv with SiLU on q,
  k and v, decay `g = -softplus(g)`, `beta = sigmoid(bf16 x @ beta_w)`,
  the delta-rule update of S[32, 128, 128] f32, o_proj 4096 -> 2304.
- **MLA** (layer 3): kbm_mla_decode's math. q (2304 -> 32 x 192) and
  kv_a (2304 -> 576), RoPE (theta 1e4) on 64 dims at position ctx, the
  latent row appended to the cache, kv_b (512 -> 32 x 256) applied to the
  cache in the reference (absorbing it is allowed: the check is on the
  outputs), softmax over ctx + 1 rows, o_proj.
- **MoE** (every layer): kbm_moe_decode's math. A bf16 router over E
  experts, softmax, the top 8 renormalized x 2.446, 8 routed SwiGLU
  experts plus 1 shared (2304 -> 1024 -> 2304), all W4A16.

The RMSNorm weights are upstream's ones (its `Model.reset_parameters`
never touches them), so they are left out: `rmsnorm(x) = bf16(x /
sqrt(mean(x^2) + 1e-6))`.

### The buffers

The worker takes 16 buffers an item, and two more for each output a
check samples (a cache past 8 MiB, an S past the batch budget), so the
~150 tensors are packed into 12. Offsets are in elements; E = n_exp.

| Buffer | Elem | What, at which offset |
|---|---|---|
| `hidden` | bf16 [2304] in-out | the residual stream, N(0, 0.25) |
| `kn_w_q`, `kn_scales`, `kn_zeros` | AWQ triple, K = 2304, N = 64064 + 8192 (E + 1) | columns: KDA layer L q, k, v, g at 16384 L (4 x 4096); MoE layer m expert e gate, up at 49152 + 2048 ((E + 1) m + e) (1024 each; e = E is the shared expert); kv_b at 49152 + 8192 (E + 1), 8192 wide, rows 0..511 only (the rest of those columns is padding no kernel reads); MLA q, kv_a at 57344 + 8192 (E + 1) (6144 + 576) |
| `nk_w_q`, `nk_scales`, `nk_zeros` | AWQ triple, K = 16384 + 4096 (E + 1), N = 2304 | rows: KDA layer L o_proj at 4096 L; MLA o_proj at 12288; MoE layer m expert e down at 16384 + 1024 ((E + 1) m + e) |
| `small` | bf16 | router m [2304, E] at 2304 E m; beta_w L [2304, 32] at 9216 E + 73728 L; N(0, 0.02) |
| `conv_w` | bf16 [3 L][3 q, k, v][4096][4] | N(0, 0.1) |
| `S` | f32 [3 L][32][128][128] in-out | N(0, 0.05) |
| `state` | bf16 in-out | the conv windows [3 L][3 q, k, v][3 rows, oldest first][4096] at 0; the MLA cache [ctx + 1][576] (c_kv[512] then k_rope[64] a row) at 110592; N(0, 0.1). The step writes cache row ctx |
| `ws` | f32 | the kernel's workspace (never checked) |
| `ctx`, `n_exp` | i32 | history rows; E |

AWQ quantizes each column in groups of 128 rows on its own, so a stack
along N, or along K at whole groups, is exactly the separate triples
(`seed_patterns` `u4_awq`, N(0, 0.02) like upstream's `init_random`).

## Why it matters

The whole decode step of a production hybrid architecture (linear
attention, latent attention, a 64-expert MoE) as one kernel: the weight
streams of ~120 projections, a serial chain of 8 dependent sub-layers,
and routing decided mid-kernel. Upstream's leader (Opus 5.5, 35.46x over
its PyTorch baseline) decodes a token in 158.6 us at ctx 2048, faster
than our cold read roof for its bytes: it keeps the step-invariant
weights in L2 across tokens.

## Speed of light

Per step at E = 64: 114.1 MB `resident` (the three KDA layers' 25.3 MB of
weights each, the MLA's 15.5 MB, the four shared experts' 3.76 MB, the
routers, S and the windows read: what is the same every step and fits
the 128 MiB L2), `streamed` 120.3 MB of routed experts (8 x 3.76 MB per
MoE layer: they change with the token; their byte count does not) plus
the cache's ctx history rows (1152 B a row) and hidden, and 6.5 MB
`written` (S, the windows, the new cache row, hidden): 243, 251 and 260
MB at ctx 2048, 8192 and 16384.

| ctx | SOL cold (full-clean, every byte on DRAM) | SOL warm (resident bytes in L2) |
|---|---|---|
| 2048 | 160.9 us | 83.4 us |
| 8192 | 165.4 us | 88.0 us |
| 16384 | 171.5 us | 94.1 us |

The task is timed warm (`l2_start = "warm"`), as KernelBench-Mega times
it: each step right after the one before, no flush. Its % of SOL is against
the warm SOL: the resident bytes priced on the warm L2 read curve, the rest
on DRAM's cold curve (bench README, "Speed of light"; `resident_args` names
the buffers they live in). Timed full-clean (every byte from DRAM), the
baseline ran 656 / 658 / 718 us, 24.5 / 25.1 / 23.9% of the cold SOL
(RTX PRO 6000, 2026-10-01). `convert.py kbm` sets this baseline beside the
published KernelBench-Mega cells.

## Baseline

`baseline.cu`: the three component baselines back to back in one
cooperative launch (`2 * num_sms` CTAs of 256 threads), 26 `grid.sync()`
a step. Every CTA keeps the residual stream in shared memory and updates
it from the last phase's partial sums in the same order as every other
CTA, so the stream costs no sync of its own. Deterministic.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| ctx2048 | E=64, ctx=2048 | 654.37 | 654.07 | 83.42 (read) | 13% | 372 | 23% |
| ctx8192 | E=64, ctx=8192 | 662.88 | 663.12 | 88.02 (read) | 13% | 378 | 24% |
| ctx16384 | E=64, ctx=16384 | 721.49 | 721.85 | 94.11 (read) | 13% | 360 | 23% |

Checks: 7 of 7 passed, every target shape included (3 on a sampled output; most bad elements in one check: output 0: 0, output 9: 0, output 10: 0), inputs reseeded with salt 1683443937. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

## Checks

Stricter than KernelBench-Mega's cosine >= 0.98 on hidden, layer 0's S
and c_kv (a cosine misses a wrong new cache row, a skipped layer's S
update, or a scale error): every element of hidden, S (all three KDA
layers) and the state buffer (the windows and the whole cache), within
0.08 + 2%, 2e-3 + 2% and 0.06 + 2%. Each atol sits under its output's
median |value| (0.66, 0.015, 0.067), so an all-zero or a wrong-scale
output fails. The reference dequantizes like upstream, `bf16(bf16(code -
zero) * scale)`; a kernel that dequantizes exactly is just as right. The
bounds are about twice what float32 emulations of both kinds of kernel
(other summation order, the absorbed MLA, routing ties to the lower id)
reached against the float64 reference over 3 salts and every variant:
hidden within 0.034 + 2% (bf16 flips compound over 8 sub-layers), S
within 7e-4 + 2%, state within 0.028 + 2%; every cosine >= 0.9999.
Checked on the args and on every variant at E = 16, ctx 100:
`big_hidden_tie` (hidden at std 2, 8x upstream's, then a builder makes
layer 0's router column of its 9th-ranked expert a copy of the 8th's, so
the two tie exactly at the top-8 boundary) and `frac_zeros` (both triples
with fractional zero-points). E = 64 at ctx 100 is checked on its args,
every output whole; so are the targets, except what one batch's 32 MiB
of returned outputs cannot hold (state at ctx 2048, S and state at ctx
8192 and 16384), which is checked on a sample of 512 chunks. A sample
can miss most of the new cache row, which the ctx 100 shapes check
whole.

The tie guard (kbm_moe_decode's) runs at every MoE layer, with a margin
of two bf16 steps per logit: a correct kernel forms its logits in f32
from a residual stream that may sit a bf16 rounding away from the
reference's after earlier layers. A later layer's routing depends on the
earlier ones', so the reference walks the tree of admissible routings
and returns every leaf as one alternative of `{"any_of": [...]}`; the
kernel passes when its hidden, S and state all match one leaf. The guard
covers which experts are picked; a logit a step off also moves the picked
experts' weights a little, which the tolerances cover.

## KernelBench-Mega

Upstream: `benchmarks/mega/problems/02_kimi_linear_decode` at `a575863d`
of github.com/Infatoshi/kernelbench.com (MIT, Copyright (c) 2026 Elliot
Arledge; bench/NOTICE): `reference.py` (the math, `init_state`'s state
distributions, `init_token`'s hidden at std 0.25, the weight
distributions), `shapes.py` (ctx 2048, 8192, 16384 at n_experts 64),
`check.py` (cosine >= 0.98 from an identical fed state, one step) and
`problem.yaml` (one launch per step). Upstream scores a speedup over its
own PyTorch baseline, which cannot run through our boundary; `convert.py
kbm` sets its published cells beside this task's SOL. n_experts 256 (the
real model's) does not fit: its packed weights alone pass the 2 GiB a
checked item may hold.
