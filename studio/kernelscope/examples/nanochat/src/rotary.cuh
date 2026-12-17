// nanochat apply_rotary_emb(): half-split rotation (NOT interleaved) —
//   x1, x2 = x[..., :D/2], x[..., D/2:]
//   y1 =  x1*cos + x2*sin
//   y2 = -x1*sin + x2*cos
// x is (B,T,H,D); cos/sin are (T, D/2), base=100000.  One thread per
// rotation pair.  (karpathy/nanochat gpt.py:57)
#pragma once

extern "C" __global__ void rotary_forward_kernel(
        float* out, const float* inp, const float* cos_t, const float* sin_t,
        int B, int T, int H, int D) {
    int d2 = D / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;   // over B*T*H*(D/2)
    int total = B * T * H * d2;
    if (idx >= total) return;
    int p = idx % d2;
    int h = (idx / d2) % H;
    int t = (idx / (d2 * H)) % T;
    int b = idx / (d2 * H * T);
    size_t base = (((size_t)b * T + t) * H + h) * D;
    float c = cos_t[t * d2 + p], s = sin_t[t * d2 + p];
    float x1 = inp[base + p], x2 = inp[base + d2 + p];
    out[base + p]      =  x1 * c + x2 * s;
    out[base + d2 + p] = -x1 * s + x2 * c;
}
