// Positive control C6: STG.E.128 store-data overwrite under load.
// Ported from an out-of-tree hazard audit's c6k.cu (rebuilt in-tree).
// 1024-thread CTAs; each thread issues 16 stores first (LSU backpressure),
// then the probe's STG.E.128 whose data registers are overwritten by MOVs
// pinned at stall 1 right after. Inline SASS refuses the missing read
// scoreboard in every mode (force too), so the runner builds this with
// --mode exact and then drops the STG's read scoreboard and sets it to S1 with
// `kbox sass control --rd-barrier 7 --stall 1 --allow-hazard`: the result is
// bit-identical to the audit's g/c6k_auto__g_c6k.cubin. Correct at one warp (12/12), 94% of words
// wrong under load: the validator must FAIL it. The reference is the same
// kernel with the spans dropped (the scheduler gives the MOVs their WAR
// spacing), so the load-generating `junk` stores match and only `out`
// differs when the hazard corrupts it.
extern "C" __global__ void c6k_auto(const float* a, float* out, float* junk) {
    int i = blockIdx.x * blockDim.x + threadIdx.x; int n = gridDim.x * blockDim.x;
    float x = a[i]; float* p = out + 4 * i;
#pragma unroll
    for (int k = 0; k < 16; ++k) junk[(size_t)k * n + i] = x + (float)k;
    __sass__(in(x), in_64(p)) {
        FADD QV0.x, $x, 1
        FADD QV0.y, $x, 2
        FADD QV0.z, $x, 3
        FADD QV0.w, $x, 4
        STG.E.128 desc[AUTO][$p.64], QV0
        {S1 W- R- B-} MOV QV0.x, RZ
        {S1 W- R- B-} MOV QV0.y, RZ
        {S1 W- R- B-} MOV QV0.z, RZ
        {S1 W- R- B-} MOV QV0.w, RZ
    }
}
