// nanochat MLP activation: relu(x)^2 — F.relu(x).square(), the squared-ReLU
// nonlinearity between c_fc and c_proj.  (karpathy/nanochat gpt.py:139)
#pragma once

extern "C" __global__ void relu2_forward_kernel(
        float* out, const float* inp, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fmaxf(inp[i], 0.f);
    out[i] = v * v;
}
