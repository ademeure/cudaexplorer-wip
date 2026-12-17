extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int L, unsigned int kL,
    unsigned int stride, unsigned int pad, unsigned int outL_max,
    int ceil_mode, int count_include_pad
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int floorL = ((L + (2u * pad) - kL) / stride) + 1u;
    unsigned int ceilL = ((L + (2u * pad) - kL + stride - 1u) / stride) + 1u;
    if (ceilL > 0u && (ceilL - 1u) * stride >= L + pad) ceilL--;
    unsigned int outL = ceil_mode ? ceilL : floorL;
    unsigned int total = N * C * outL;
    if (idx >= total) return;
    unsigned int ol = idx % outL;
    unsigned int c = (idx / outL) % C;
    unsigned int n = idx / (outL * C);
    int rawL = (int)(ol * stride) - (int)pad;
    int poolEnd = rawL + (int)kL;
    int countEnd = poolEnd < (int)(L + pad) ? poolEnd : (int)(L + pad);
    unsigned int padded_count = (unsigned int)(countEnd - rawL);
    float sum = 0.0f;
    unsigned int count = 0;
    for (unsigned int k = 0; k < kL; k++) {
        int il = rawL + (int)k;
        if (il >= 0 && il < (int)L) {
            sum += input[n*C*L + c*L + il];
            count++;
        }
    }
    unsigned int denom = count_include_pad ? padded_count : count;
    output[idx] = denom ? sum / (float)denom : 0.0f;
}
