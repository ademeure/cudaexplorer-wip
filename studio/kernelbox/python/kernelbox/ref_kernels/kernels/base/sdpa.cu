
__device__ __forceinline__ float kbox_tf32(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned int abs_bits = bits & 0x7fffffffu;
    if (abs_bits < 0x00800000u || abs_bits >= 0x7f800000u) return x;
    unsigned int lsb = (bits >> 13) & 1u;
    bits += 0x00001000u + lsb;
    bits &= 0xffffe000u;
    return __uint_as_float(bits);
}

extern "C" __global__ void k(
    const float *Q, const float *K, const float *V,
    const float *M, const bool *Dmask, float *output,
    unsigned int B, unsigned int H, unsigned int S, unsigned int D,
    int has_mask, int is_causal, float scale_override, int enable_gqa,
    float dropout_p, int has_dropout_mask
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = B * H * S * D;
    if (idx >= total) return;
    unsigned int d = idx % D, s = (idx / D) % S;
    unsigned int h = (idx / (D * S)) % H, b = idx / (D * S * H);
    float scale = scale_override > 0.0f ? scale_override : rsqrtf((float)D);
    float max_qk = -1.0f / 0.0f;
    bool nan_logits = false;
    bool posinf_logits = false;
    for (unsigned int j = 0; j < S; j++) {
        if (is_causal && j > s) continue;
        float qk = 0.0f;
        for (unsigned int kk = 0; kk < D; kk++)
            qk += kbox_tf32(Q[b*H*S*D + h*S*D + s*D + kk])
                * kbox_tf32(K[b*H*S*D + h*S*D + j*D + kk]);
        qk *= scale;
        if (has_mask) qk += M[s*S + j];
        if (isnan(qk)) nan_logits = true;
        else if (isinf(qk) && qk > 0.0f) posinf_logits = true;
        else if (qk > max_qk) max_qk = qk;
    }
    if (nan_logits || posinf_logits) { output[idx] = 0.0f / 0.0f; return; }
    if (dropout_p >= 1.0f) { output[idx] = 0.0f; return; }
    float sum_exp = 0.0f, weighted_v = 0.0f;
    for (unsigned int j = 0; j < S; j++) {
        if (is_causal && j > s) continue;
        float qk = 0.0f;
        for (unsigned int kk = 0; kk < D; kk++)
            qk += kbox_tf32(Q[b*H*S*D + h*S*D + s*D + kk])
                * kbox_tf32(K[b*H*S*D + h*S*D + j*D + kk]);
        qk *= scale;
        if (has_mask) qk += M[s*S + j];
        float w = expf(qk - max_qk);
        sum_exp += w;
        bool keep = true;
        if (dropout_p > 0.0f && has_dropout_mask)
            keep = Dmask[((b * H + h) * S + s) * S + j];
        weighted_v += (keep ? w : 0.0f) * V[b*H*S*D + h*S*D + j*D + d];
    }
    if (sum_exp == 0.0f) { output[idx] = 0.0f; return; }
    float denom = sum_exp * (dropout_p > 0.0f ? (1.0f - dropout_p) : 1.0f);
    output[idx] = denom == 0.0f ? 0.0f : weighted_v / denom;
}
