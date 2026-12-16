extern "C" __global__ void k(
    const float *grad_out, const float *input, float *grad_weight,
    unsigned int N, unsigned int Ci, unsigned int H, unsigned int W,
    unsigned int Co, unsigned int kH, unsigned int kW,
    unsigned int padH, unsigned int padW, unsigned int strideH, unsigned int strideW,
    unsigned int dilH, unsigned int dilW, unsigned int outH, unsigned int outW,
    unsigned int groups, int transposed, int do_grad_weight
) {
    if (!do_grad_weight) return;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = Ci * (Co / groups) * kH * kW;
    if (idx >= total) return;
    unsigned int kw = idx % kW;
    unsigned int kh = (idx / kW) % kH;
    unsigned int oc_or_ocg = (idx / (kW * kH)) % (Co / groups);
    unsigned int major = idx / (kW * kH * (Co / groups));
    unsigned int in_per_group = Ci / groups;
    unsigned int out_per_group = Co / groups;
    unsigned int ic, oc, ic_local;
    if (!transposed) {
        oc = major;
        unsigned int g = oc / out_per_group;
        ic_local = oc_or_ocg;
        ic = g * in_per_group + ic_local;
    } else {
        ic = major;
        unsigned int g = ic / in_per_group;
        oc = g * out_per_group + oc_or_ocg;
    }

    float sum = 0.0f;
    if (!transposed) {
        for (unsigned int n = 0; n < N; ++n) {
            for (unsigned int oh = 0; oh < outH; ++oh) {
                int ih = (int)(oh * strideH) - (int)padH + (int)(kh * dilH);
                if (ih < 0 || ih >= (int)H) continue;
                for (unsigned int ow = 0; ow < outW; ++ow) {
                    int iw = (int)(ow * strideW) - (int)padW + (int)(kw * dilW);
                    if (iw < 0 || iw >= (int)W) continue;
                    float go = grad_out[n*Co*outH*outW + oc*outH*outW + oh*outW + ow];
                    float x = input[n*Ci*H*W + ic*H*W + (unsigned int)ih*W + (unsigned int)iw];
                    sum += x * go;
                }
            }
        }
    } else {
        for (unsigned int n = 0; n < N; ++n) {
            for (unsigned int ih = 0; ih < H; ++ih) {
                int oh = (int)(ih * strideH) - (int)padH + (int)(kh * dilH);
                if (oh < 0 || oh >= (int)outH) continue;
                for (unsigned int iw = 0; iw < W; ++iw) {
                    int ow = (int)(iw * strideW) - (int)padW + (int)(kw * dilW);
                    if (ow < 0 || ow >= (int)outW) continue;
                    float go = grad_out[n*Co*outH*outW + oc*outH*outW
                                        + (unsigned int)oh*outW + (unsigned int)ow];
                    float x = input[n*Ci*H*W + ic*H*W + ih*W + iw];
                    sum += x * go;
                }
            }
        }
    }
    grad_weight[idx] = sum;
}
