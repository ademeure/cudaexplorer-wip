extern "C" __global__ void k(
    const float *grad_out, float *grad_bias,
    unsigned int N, unsigned int Co, unsigned int outH, unsigned int outW,
    int do_grad_bias
) {
    if (!do_grad_bias) return;
    unsigned int oc = blockIdx.x * blockDim.x + threadIdx.x;
    if (oc >= Co) return;
    float sum = 0.0f;
    for (unsigned int n = 0; n < N; ++n) {
        for (unsigned int oh = 0; oh < outH; ++oh) {
            for (unsigned int ow = 0; ow < outW; ++ow) {
                sum += grad_out[n*Co*outH*outW + oc*outH*outW + oh*outW + ow];
            }
        }
    }
    grad_bias[oc] = sum;
}
