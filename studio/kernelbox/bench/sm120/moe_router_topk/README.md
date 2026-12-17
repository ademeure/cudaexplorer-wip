# moe_router_topk

## Problem

DeepSeek-V3's MoE gate (`noaux_tc`) for each token's 256 router logits:

```
s      = sigmoid(logits)                    (fp32)
sb     = s + bias                           bias: e_score_correction_bias
group  = 8 groups of 32 experts; score = sum of its 2 largest sb
keep   = the 4 groups with the largest scores (ties: lower group)
ids    = the 8 experts with the largest sb in the kept groups,
         in descending sb order (ties: lower expert index)
w      = s[ids] / (sum s[ids] + 1e-20) * 2.5
```

Outputs: `ids[T, 8]` (i32) and `w[T, 8]` (f32).

## Why it matters

Every DeepSeek-V3 layer after the first three routes each token this way
(`n_routed_experts = 256`, `n_group = 8`, `topk_group = 4`,
`num_experts_per_tok = 8`, `routed_scaling_factor = 2.5`). At decode T is
the batch; at prefill it is the chunk. vLLM's `grouped_topk` runs it as
several PyTorch ops; SGLang and TensorRT-LLM fuse it into one kernel.

## Speed of light

`bytes = 1024*T (logits) + 1024 (bias) + 64*T (outputs)`, judged against
the read curve. Only T = 65536 (64 MB) is bandwidth bound; below it a
token's selection latency and the launch are the time.

## Baseline

`baseline.cu`: one warp per token, four tokens per CTA. Lane `l` owns
experts `8l..8l+7`, so a group spans four lanes: the group's top-2 merge
over two shuffle steps, every lane ranks the eight group scores, then eight
rounds of a warp-wide argmax (value, then lower index; five shuffles each)
pick the experts in order.

<!-- result:begin -->
| Shape | Params | Median us | Mean us | SOL us (curve) | % of SOL | GB/s | % of gddr7 |
|---|---|---|---|---|---|---|---|
| t1 | T=1 | 4.93 | 4.95 | 2.88 (read) | 58% | 0 | 0% |
| t128 | T=128 | 4.96 | 5.17 | 2.89 (read) | 58% | 28 | 2% |
| t4096 | T=4096 | 9.01 | 9.33 | 7.12 (read) | 79% | 495 | 31% |
| t65536 | T=65536 | 53.02 | 53.75 | 50.02 (read) | 94% | 1345 | 84% |

Checks: 14 of 14 passed, every target shape included (1 on a sampled output; most bad elements in one check: output 2: 0, output 3: 0), inputs reseeded with salt 1472258417. GPU `board-22cae059` (NVIDIA RTX PRO 6000 Blackwell Server Edition), 2026-10-01, `bench.py run` with `benchtime` 0.2 s, the server's L2 preparation, two interleaved reps.
<!-- result:end -->

Checks: ids exact and in order; weights to 1e-5. Scores and group sums are
fp32 in the reference, as in the kernel, so a correct kernel matches ids
exactly; `sigmoid` must be `1 / (1 + expf(-x))` to about one ulp.
`bias` has `vary = false`: spread over [0, 1) it keeps most gaps between
experts far above the sigmoid's rounding in every variant (`randn*1000`,
`randn*0.001`, `neg`, `zeros`: all ties, broken by index, `randn*4`). Not
all: every run draws fresh inputs, and at T = 65536 about one token a run
has two experts within an ulp, which a correct kernel may swap. So
`max_bad_frac` allows 0.01% of elements (52 at T = 65536, none at
T <= 1024); an unwritten element still fails.

## Ideas

- The 8 serial argmax rounds (40 dependent shuffles) are the critical path:
  sort once instead. A 32-lane bitonic sort of each lane's best candidate,
  or a per-lane sorted top-8 and a warp merge.
- Threshold selection: find the 8th largest sb with a radix select on the
  float bits (ballot + popc per bit), then one pass collects the winners.
- More tokens per warp at large T (a half-warp per token) to keep the
  loads in flight; `ld.global.nc` of 16-byte logits.
- Fuse the routing into what follows: count tokens per expert and write
  the permutation the MoE GEMM consumes.
