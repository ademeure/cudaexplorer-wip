// Positive control: an interlock-free MMA chain at stall 1 that really races.
// F16 accumulate needs 23 cycles (CONFIRMED, D147), NOT interlocked, so an
// HMMA.16816.F16 accumulate chain pinned at S1 reads a stale accumulator (the
// next HMMA's D->C read at spacing 1 < 23). Built c7-style from constant A/B
// matrices (no memory loads, so the inline-SASS marker framing is not tripped)
// with a 2-register F16 accumulator. The validator must FAIL it; if it does
// not race on silicon the controls runner reports the numbers honestly rather
// than tuning it. The reference is the same block, spans dropped (the fill
// pads each F16 chain pair to 29).
#include <cstdint>
extern "C" __global__ void chainf16(const float* a, uint2* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint2 r;
    __sass__(out(r)) {
        MOV QV1.x, 0x3c003c00
        MOV QV1.y, 0x3c003c00
        MOV QV1.z, 0x3c003c00
        MOV QV1.w, 0x3c003c00
        MOV DV0.x, 0x3c003c00
        MOV DV0.y, 0x3c003c00
        MOV $r.0, RZ
        MOV $r.1, RZ
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
        {S1 W- R- B-} HMMA.16816.F16 $r, QV1, DV0, $r
    }
    out[i] = r;
}
