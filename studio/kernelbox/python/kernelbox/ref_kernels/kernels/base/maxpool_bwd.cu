extern "C" __global__ void k(
    const float *grad_output, const long *indices, float *grad_input,
    unsigned int total_in, unsigned int total_out,
    unsigned int C, unsigned int H, unsigned int W, unsigned int outH, unsigned int outW
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_in) return;
    unsigned int spatial = idx % (H * W);
    unsigned int c = (idx / (H * W)) % C;
    unsigned int n = idx / (C * H * W);
    float sum = 0.0f;
    for (unsigned int oh = 0; oh < outH; ++oh) {
        for (unsigned int ow = 0; ow < outW; ++ow) {
            unsigned int out_idx = ((n * C + c) * outH + oh) * outW + ow;
            if (out_idx < total_out && (unsigned int)indices[out_idx] == spatial)
                sum += grad_output[out_idx];
        }
    }
    grad_input[idx] = sum;
}
