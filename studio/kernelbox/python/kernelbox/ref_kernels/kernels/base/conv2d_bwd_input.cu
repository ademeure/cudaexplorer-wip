extern "C" __global__ void k(
    const float *grad_out, const float *weight, float *grad_input,
    unsigned int N, unsigned int Ci, unsigned int H, unsigned int W,
    unsigned int Co, unsigned int kH, unsigned int kW,
    unsigned int padH, unsigned int padW, unsigned int strideH, unsigned int strideW,
    unsigned int dilH, unsigned int dilW, unsigned int outH, unsigned int outW,
    unsigned int groups, int transposed, int do_grad_input
) {
    if (!do_grad_input) return;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * Ci * H * W;
    if (idx >= total) return;
    unsigned int iw = idx % W;
    unsigned int ih = (idx / W) % H;
    unsigned int ic = (idx / (W * H)) % Ci;
    unsigned int n = idx / (W * H * Ci);
    unsigned int in_per_group = Ci / groups;
    unsigned int out_per_group = Co / groups;
    unsigned int g = ic / in_per_group;
    unsigned int ic_local = ic - g * in_per_group;
    float sum = 0.0f;

    if (!transposed) {
        for (unsigned int ocg = 0; ocg < out_per_group; ++ocg) {
            unsigned int oc = g * out_per_group + ocg;
            for (unsigned int kh = 0; kh < kH; ++kh) {
                int oh_num = (int)ih + (int)padH - (int)(kh * dilH);
                if (oh_num < 0 || oh_num % (int)strideH != 0) continue;
                unsigned int oh = (unsigned int)(oh_num / (int)strideH);
                if (oh >= outH) continue;
                for (unsigned int kw = 0; kw < kW; ++kw) {
                    int ow_num = (int)iw + (int)padW - (int)(kw * dilW);
                    if (ow_num < 0 || ow_num % (int)strideW != 0) continue;
                    unsigned int ow = (unsigned int)(ow_num / (int)strideW);
                    if (ow >= outW) continue;
                    float go = grad_out[n*Co*outH*outW + oc*outH*outW + oh*outW + ow];
                    float wt = weight[oc*in_per_group*kH*kW + ic_local*kH*kW + kh*kW + kw];
                    sum += go * wt;
                }
            }
        }
    } else {
        for (unsigned int ocg = 0; ocg < out_per_group; ++ocg) {
            unsigned int oc = g * out_per_group + ocg;
            for (unsigned int kh = 0; kh < kH; ++kh) {
                int oh = (int)(ih * strideH) - (int)padH + (int)(kh * dilH);
                if (oh < 0 || oh >= (int)outH) continue;
                for (unsigned int kw = 0; kw < kW; ++kw) {
                    int ow = (int)(iw * strideW) - (int)padW + (int)(kw * dilW);
                    if (ow < 0 || ow >= (int)outW) continue;
                    float go = grad_out[n*Co*outH*outW + oc*outH*outW
                                        + (unsigned int)oh*outW + (unsigned int)ow];
                    float wt = weight[ic*out_per_group*kH*kW + ocg*kH*kW + kh*kW + kw];
                    sum += go * wt;
                }
            }
        }
    }
    grad_input[idx] = sum;
}
