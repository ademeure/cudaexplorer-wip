// No CUDA variable receives the result of this block.
// The load and store use two addresses and one data register. Follow V0
// from the load to the multiply and find the wait for the load.
extern "C" __global__ void demo_desc_zero(const float* a, float* out,
                                          float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* src = a + i;
    float* dst = out + i;
    __sass__(in_64(src), in_64(dst), in(s)) {
        LDG.E V0, desc[AUTO][$src.64]
        FMUL.FTZ V0, V0, $s
        STG.E desc[AUTO][$dst.64], V0
    } else {
        *dst = *src * s;
    }
}
