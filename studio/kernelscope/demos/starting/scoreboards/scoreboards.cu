// Save a scaled input and its sum with a second input. In Warp Timeline,
// look for two loads in flight and one register doing two jobs.
extern "C" __global__ void weighted_sum(const float* a, const float* b,
                                       float* scaled, float* out, float scale, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float value;
    __sass__(in_64(pa = a + i), in_64(pb = b + i),
             in_64(dst = scaled + i), in(scale), out(value)) {
        .begin loads
        {S4 W0 R- B-} LDG.E V_left,  desc[AUTO][$pa.64]
        {S4 W1 R- B-} LDG.E V_right, desc[AUTO][$pb.64]
        .end loads
        // W0 marks the first result pending. Only the multiply needs it.
        {S8 W- R- B0} FMUL.FTZ V_tmp, V_left, $scale
        // Let another warp issue (Y). R2 tracks the store's read of V_tmp.
        {S4 Y W- R2 B-} STG.E desc[AUTO][$dst.64], V_tmp
        // Wait for the second load and for the store to finish reading V_tmp.
        {S6 W- R- B1,2} FADD.FTZ V_tmp, V_tmp, V_right
        {S4 W- R- B-} MOV $value, V_tmp
    } else {
        const float product = __fmul_rn(a[i], scale);
        scaled[i] = product;
        value = __fadd_rn(product, b[i]);
    }
    out[i] = value;
}

// Replace S4, S6, S8 and S4 Y with S- to let the scheduler pick the stalls.
// Remove the control words entirely to delegate the scoreboards too.
