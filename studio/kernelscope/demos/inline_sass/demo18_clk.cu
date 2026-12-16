// How many cycles does a reciprocal cost in plain CUDA?
// __clk__ reads the clock before and after its body and stores the cycles
// between, with no SASS to write. ticks[0] times five dependent fused
// multiply-adds and ticks[1] five fast reciprocals. Run, then replace
// __fdividef(1.0f, w) with __frcp_rn(w), the IEEE reciprocal, and run again.
// Find the instructions the slower chain adds in the SASS. That build is
// labelled unverified, because the schedule check does not yet cover the
// IEEE reciprocal's slow path, and the Logs tab gives the reason. An
// unverified schedule is not proven safe, so treat its count with care.
extern "C" __global__ void demo_clk(const float* in, float* out, unsigned* ticks) {
    const int i = threadIdx.x;
    float v = in[i], w = in[i] + 2.0f;
    unsigned fma_cycles, rcp_cycles;
    __clk__(fma_cycles, v) {
        v = fmaf(v, 0.999f, 0.5f);
        v = fmaf(v, 0.999f, 0.5f);
        v = fmaf(v, 0.999f, 0.5f);
        v = fmaf(v, 0.999f, 0.5f);
        v = fmaf(v, 0.999f, 0.5f);
    }
    __clk__(rcp_cycles, w) {
        w = __fdividef(1.0f, w) + 2.0f;
        w = __fdividef(1.0f, w) + 2.0f;
        w = __fdividef(1.0f, w) + 2.0f;
        w = __fdividef(1.0f, w) + 2.0f;
        w = __fdividef(1.0f, w) + 2.0f;
    }
    out[i] = v + w;
    if (i == 0) {
        ticks[0] = fma_cycles;
        ticks[1] = rcp_cycles;
    }
}
