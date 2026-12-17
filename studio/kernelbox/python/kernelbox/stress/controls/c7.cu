// Positive control C7: an FADD reads an MMA accumulator straight after the
// chain. Ported from probes.cu's c7_pin (rebuilt in-tree). Two F32 HMMAs
// (the accumulate D->C is interlocked, so the chain itself is safe), then an
// FADD reads the accumulator D pinned at stall 1 — the D -> ALU read is NOT
// interlocked (it needs ~20-29 cycles), so it reads stale: 32/32 wrong. The
// validator must FAIL it. `out` is written per global thread so CTAs do not
// race on the same slots; the reference is the same block, spans dropped.
extern "C" __global__ void c7_pin(const float* a, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; float r;
    __sass__(out(r)) {
        MOV QV1.x, 0x3c003c00
        MOV QV1.y, 0x3c003c00
        MOV QV1.z, 0x3c003c00
        MOV QV1.w, 0x3c003c00
        MOV DV0.x, 0x3c003c00
        MOV DV0.y, 0x3c003c00
        MOV QV0.x, RZ
        MOV QV0.y, RZ
        MOV QV0.z, RZ
        MOV QV0.w, RZ
        HMMA.16816.F32 QV0, QV1, DV0, QV0
        HMMA.16816.F32 QV0, QV1, DV0, QV0
        {S1 W- R- B-} FADD $r, QV0.x, QV0.w
    }
    out[i] = r;
}
