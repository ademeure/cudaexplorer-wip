/*
nanochat transformer-block primitives, hand-ported from karpathy/nanochat
(MIT) for KernelScope: the three ops that give the architecture its
character — the weightless RMSNorm, the half-split rotary embedding
(base 100000), and the squared-ReLU MLP activation.

Each kernel ships bound to REAL captured activations (capture_block.py:
seeded weights, real architecture and math, a real tokenized prompt), so
run/trace show the actual numbers a nanochat block computes.
*/
#include "rmsnorm.cuh"
#include "rotary.cuh"
#include "relu2.cuh"
