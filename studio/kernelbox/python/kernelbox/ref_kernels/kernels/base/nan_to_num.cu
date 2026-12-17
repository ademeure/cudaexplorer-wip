extern "C" __global__ void k(
    const float *in0, float *out0, float nan_val, float posinf_val, float neginf_val, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in0[i];
        out0[i] = isnan(x) ? nan_val : (x == (1.0f/0.0f) ? posinf_val : (x == (-1.0f/0.0f) ? neginf_val : x));
    }
}
