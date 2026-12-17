// Which elements change when a multiply and an add round separately?
// Run, open y in H5 Explorer, then replace FMUL and FADD with the FFMA below.
extern "C" __global__ void saxpy(int n, float a, const float* x, float* y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    __sass__(in(a), in(input = x[i]), inout(output = y[i])) {
        FMUL.FTZ V_ax, $a, $input
        FADD.FTZ $output, $output, V_ax
        // FFMA.FTZ $output, $a, $input, $output
    } else {
        y[i] = fmaf(a, x[i], y[i]);
    }
}
