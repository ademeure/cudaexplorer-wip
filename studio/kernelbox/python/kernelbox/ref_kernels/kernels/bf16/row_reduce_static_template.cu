

#ifndef COLS_STATIC
#define COLS_STATIC 4096
#endif
#define PACKED_COLS_THRESHOLD 4096
#define ROWS_PER_BLOCK 8
#define BLOCK_THREADS 256

extern "C" __global__ void k(const __nv_bfloat16 *input,
                              __nv_bfloat16 *output,
                              unsigned int rows, unsigned int cols) {
    if (cols != COLS_STATIC) return;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    float acc = (float)({ACC_IDENT});

#if COLS_STATIC <= PACKED_COLS_THRESHOLD
    // Packed mode: ROWS_PER_BLOCK warps × 1 row each.
    unsigned int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS_STATIC;

    constexpr unsigned int STRIDE = 32u * ELEMS_PER_LOAD;
    constexpr int ITERS = COLS_STATIC / STRIDE;
    #pragma unroll
    for (int it = 0; it < ITERS; it++) {
        unsigned int base = (unsigned int)it * STRIDE + lane * ELEMS_PER_LOAD;
        float x[ELEMS_PER_LOAD];
        vec_load_bf16<WORDS_PER_LOAD>(ri + base, x);
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_LOAD; k++) {
            float xk = x[k];
            {ACC_STEP}
        }
    }
    {WARP_REDUCE};
    if (lane == 0) {
        float final_ = {FINAL_EXPR};
        output[row] = __float2bfloat16_rn(final_);
    }
#else
    // Block-per-row mode: BLOCK_THREADS threads collaborate on one row.
    __shared__ float s_warp[32];
    unsigned int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS_STATIC;

    constexpr unsigned int STRIDE = BLOCK_THREADS * ELEMS_PER_LOAD;
    constexpr int ITERS = COLS_STATIC / STRIDE;
    #pragma unroll
    for (int it = 0; it < ITERS; it++) {
        unsigned int base = (unsigned int)it * STRIDE + tid * ELEMS_PER_LOAD;
        float x[ELEMS_PER_LOAD];
        vec_load_bf16<WORDS_PER_LOAD>(ri + base, x);
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_LOAD; k++) {
            float xk = x[k];
            {ACC_STEP}
        }
    }
    {WARP_REDUCE};
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        constexpr unsigned int nw = BLOCK_THREADS >> 5;
        acc = (lane < nw) ? s_warp[lane] : (float)({ACC_IDENT});
        {WARP_REDUCE};
        // tid==0 (= warp 0 lane 0) owns the reduced register; no second
        // sync, no s_warp[0] round-trip.
        if (lane == 0) {
            float final_ = {FINAL_EXPR};
            output[row] = __float2bfloat16_rn(final_);
        }
    }
#endif
}
