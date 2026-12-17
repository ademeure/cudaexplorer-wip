// nanochat norm(): weightless RMSNorm — F.rms_norm(x, (C,)) with torch's
// default eps = finfo(f32).eps.  One block per row, shared-memory tree
// reduction of the sum of squares.  (karpathy/nanochat gpt.py:42)
#pragma once

extern "C" __global__ void rmsnorm_forward_kernel(
        float* out, const float* inp, int N, int C) {
    extern __shared__ float red[];
    int row = blockIdx.x;
    if (row >= N) return;
    const float* x = inp + (size_t)row * C;
    float acc = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        acc += x[i] * x[i];
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            red[threadIdx.x] += red[threadIdx.x + stride];
        __syncthreads();
    }
    float r = rsqrtf(red[0] / C + 1.19209290e-7f);   // torch f32 finfo eps
    for (int i = threadIdx.x; i < C; i += blockDim.x)
        out[(size_t)row * C + i] = x[i] * r;
}
