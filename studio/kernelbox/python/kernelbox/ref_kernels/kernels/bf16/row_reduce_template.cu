

// Dual-mode row reduction. When `cols ≤ PACKED_COLS_THRESHOLD`, each warp
// owns one full row (no shared memory, warp reduce is the only
// communication — ideal for tall-narrow layouts where block-launch cost
// per row dominates). Otherwise each block owns one row and all its
// warps collaborate via warp reduce + shared-mem cross-warp combine
// (ideal for wide-short layouts with small `rows`).
//
// The launch picker (`_row_block` / `_row_grid`) sets block/grid to match
// the mode: `(W*32,)` threads with `rows/W` blocks in packed mode, or
// `(target_threads,)` threads with `rows` blocks in block-per-row mode.

#define PACKED_COLS_THRESHOLD 4096

extern "C" __global__ void k(const __nv_bfloat16 *input,
                              __nv_bfloat16 *output,
                              unsigned int rows, unsigned int cols) {
    __shared__ float s_warp[32];
    unsigned int tid = threadIdx.x, bdim = blockDim.x;
    unsigned int lane = tid & 31u, warp = tid >> 5u;

    bool packed = (cols <= PACKED_COLS_THRESHOLD);
    unsigned int row = packed ? blockIdx.x * (bdim >> 5) + warp : blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;

    // Tile slice: in packed mode each warp owns one row (32 lanes
    // collaborate); otherwise the whole block does. The access pattern
    // — lane 0 reads bytes [0..15], lane 1 reads [16..31], ... — is
    // identical in both cases, just with `tile_threads` set differently.
    unsigned int tile_tid     = packed ? lane : tid;
    unsigned int tile_threads = packed ? 32u  : bdim;
    unsigned int stride       = tile_threads * ELEMS_PER_LOAD;

    float acc = (float)({ACC_IDENT});
    for (unsigned int base = tile_tid * ELEMS_PER_LOAD;
                     base < cols;
                     base += stride) {
        float x[ELEMS_PER_LOAD];
        if ({BOUNDED_GUARD}) {
            vec_load_bf16<WORDS_PER_LOAD>(ri + base, x);
        } else {
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_LOAD; k++) x[k] = (float)({ACC_IDENT});
        }
        #pragma unroll
        for (int k = 0; k < ELEMS_PER_LOAD; k++) {
            float xk = x[k];
            {ACC_STEP}
        }
    }

    {WARP_REDUCE};
    if (packed) {
        if (lane == 0) {
            float final_ = {FINAL_EXPR};
            output[row] = __float2bfloat16_rn(final_);
        }
        return;
    }
    // Block-per-row tail. Cross-warp combine in warp 0; tid==0 (= warp 0
    // lane 0) already owns the reduced register after the second
    // WARP_REDUCE — no s_warp[0] round-trip, no second __syncthreads.
    unsigned int nw = bdim >> 5;
    if (nw > 1) {
        if (lane == 0) s_warp[warp] = acc;
        __syncthreads();
        if (warp == 0) {
            acc = (lane < nw) ? s_warp[lane] : (float)({ACC_IDENT});
            {WARP_REDUCE};
            if (lane == 0) {
                float final_ = {FINAL_EXPR};
                output[row] = __float2bfloat16_rn(final_);
            }
        }
    } else if (tid == 0) {
        float final_ = {FINAL_EXPR};
        output[row] = __float2bfloat16_rn(final_);
    }
}
