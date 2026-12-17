// Baseline: one warp per token, 4 tokens per CTA. Lane l owns experts
// 8l..8l+7 (a group of 32 spans 4 lanes). Group top-2 sums merge over 4
// lanes; every lane ranks the 8 group sums; then 8 rounds of a warp-wide
// argmax (value, then lower index) pick the experts in order.
#include <cstdint>

extern "C" __global__ void __launch_bounds__(128)
moe_router_topk(const float* __restrict__ logits, const float* __restrict__ bias,
                int* __restrict__ ids, float* __restrict__ wts, int T, float rsf) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tok = blockIdx.x * 4 + warp;
    if (tok >= T) return;
    const float4* lp = reinterpret_cast<const float4*>(logits + (size_t)tok * 256 + lane * 8);
    const float4* bp = reinterpret_cast<const float4*>(bias + lane * 8);
    const float4 a = lp[0], b = lp[1], c = bp[0], d = bp[1];
    const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    const float bb[8] = {c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
    float s[8], cv[8];
    float t1 = -INFINITY, t2 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = 1.f / (1.f + expf(-x[j]));
        cv[j] = s[j] + bb[j];
        if (cv[j] > t1) { t2 = t1; t1 = cv[j]; } else if (cv[j] > t2) t2 = cv[j];
    }
#pragma unroll
    for (int o = 1; o <= 2; o <<= 1) {
        const float o1 = __shfl_xor_sync(0xffffffffu, t1, o);
        const float o2 = __shfl_xor_sync(0xffffffffu, t2, o);
        const float n1 = fmaxf(t1, o1), n2 = fmaxf(fminf(t1, o1), fmaxf(t2, o2));
        t1 = n1; t2 = n2;
    }
    const float gscore = t1 + t2;
    const int g = lane >> 2;
    int rank = 0;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float gh = __shfl_sync(0xffffffffu, gscore, h * 4);
        rank += (gh > gscore) || (gh == gscore && h < g);
    }
    if (rank >= 4) {
#pragma unroll
        for (int j = 0; j < 8; ++j) cv[j] = -INFINITY;
    }
    int my_id = 0;
    float my_w = 0.f, wsum = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (cv[j] > bv) { bv = cv[j]; bi = lane * 8 + j; }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        float mys = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (lane * 8 + j == bi) { mys = s[j]; cv[j] = -INFINITY; }
        const float ws = __shfl_sync(0xffffffffu, mys, bi >> 3);
        wsum += ws;
        if (lane == r) { my_id = bi; my_w = ws; }
    }
    if (lane < 8) {
        ids[(size_t)tok * 8 + lane] = my_id;
        wts[(size_t)tok * 8 + lane] = my_w / (wsum + 1e-20f) * rsf;
    }
}
