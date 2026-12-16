extern "C" __global__ void k(
    const float *grad_out, const float *input, const float *mean, const float *rstd,
    float *grad_weight, float *grad_bias,
    unsigned int N, unsigned int C, unsigned int HW, unsigned int G,
    int do_grad_weight, int do_grad_bias
) {
    unsigned int c = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (c >= C) return;
    if (!do_grad_weight && !do_grad_bias) return;
    unsigned int D = C / G;
    unsigned int g = c / D;
    __shared__ float s_dw[256], s_db[256];
    float local_dw = 0.0f;
    float local_db = 0.0f;
    for (unsigned int linear = tid; linear < N * HW; linear += blockDim.x) {
        unsigned int n = linear / HW;
        unsigned int hw = linear % HW;
        unsigned int idx = (n * C + c) * HW + hw;
        unsigned int ng = n * G + g;
        float dy = grad_out[idx];
        if (do_grad_weight) {
            float xhat = (input[idx] - mean[ng]) * rstd[ng];
            local_dw += dy * xhat;
        }
        if (do_grad_bias) {
            local_db += dy;
        }
    }
    s_dw[tid] = local_dw;
    s_db[tid] = local_db;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_dw[tid] += s_dw[tid + s];
            s_db[tid] += s_db[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (do_grad_weight) grad_weight[c] = s_dw[0];
        if (do_grad_bias) grad_bias[c] = s_db[0];
    }
}
