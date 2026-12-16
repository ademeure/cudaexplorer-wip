extern "C" __global__ void k(
    const float *in0, const float *min_tensor, const float *max_tensor,
    float *out0, float lo, float hi, int has_min, int has_max,
    int min_is_tensor, int max_is_tensor, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = in0[i];
        if (has_min) {
            float mn = min_is_tensor ? min_tensor[i] : lo;
            if (x < mn) x = mn;
        }
        if (has_max) {
            float mx = max_is_tensor ? max_tensor[i] : hi;
            if (x > mx) x = mx;
        }
        out0[i] = x;
    }
}
