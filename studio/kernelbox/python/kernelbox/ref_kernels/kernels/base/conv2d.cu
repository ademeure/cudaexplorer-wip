extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias, float *output,
    unsigned int N, unsigned int C_in, unsigned int H, unsigned int W,
    unsigned int C_out, unsigned int kH, unsigned int kW,
    unsigned int padH, unsigned int padW, unsigned int strideH, unsigned int strideW,
    unsigned int dilH, unsigned int dilW, unsigned int outH, unsigned int outW,
    unsigned int groups, int transposed, int has_bias
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C_out * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int oc = (idx / (outW * outH)) % C_out;
    unsigned int n = idx / (outW * outH * C_out);
    float sum = has_bias ? bias[oc] : 0.0f;
    unsigned int in_per_group = C_in / groups;
    unsigned int out_per_group = C_out / groups;
    unsigned int g = oc / out_per_group;
    unsigned int oc_local = oc - g * out_per_group;

    if (!transposed) {
        for (unsigned int icg = 0; icg < in_per_group; ++icg) {
            unsigned int ic = g * in_per_group + icg;
            for (unsigned int kh = 0; kh < kH; kh++) {
                for (unsigned int kw = 0; kw < kW; kw++) {
                    int ih = (int)(oh * strideH + kh * dilH) - (int)padH;
                    int iw = (int)(ow * strideW + kw * dilW) - (int)padW;
                    if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                        float x = input[n*C_in*H*W + ic*H*W + ih*W + iw];
                        float wt = weight[oc*in_per_group*kH*kW + icg*kH*kW + kh*kW + kw];
                        sum += x * wt;
                    }
                }
            }
        }
    } else {
        for (unsigned int icg = 0; icg < in_per_group; ++icg) {
            unsigned int ic = g * in_per_group + icg;
            for (unsigned int kh = 0; kh < kH; kh++) {
                int ih_num = (int)oh + (int)padH - (int)(kh * dilH);
                if (ih_num < 0 || ih_num % (int)strideH != 0) continue;
                unsigned int ih = (unsigned int)(ih_num / (int)strideH);
                if (ih >= H) continue;
                for (unsigned int kw = 0; kw < kW; kw++) {
                    int iw_num = (int)ow + (int)padW - (int)(kw * dilW);
                    if (iw_num < 0 || iw_num % (int)strideW != 0) continue;
                    unsigned int iw = (unsigned int)(iw_num / (int)strideW);
                    if (iw >= W) continue;
                    float x = input[n*C_in*H*W + ic*H*W + ih*W + iw];
                    float wt = weight[ic*out_per_group*kH*kW + oc_local*kH*kW + kh*kW + kw];
                    sum += x * wt;
                }
            }
        }
    }
    output[idx] = sum;
}
