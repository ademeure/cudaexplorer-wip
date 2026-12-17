extern "C" __global__ void k(
    const float *x, const float *w, const float *bias, float *out,
    unsigned int M, unsigned int K, unsigned int N, int has_bias
) {
    unsigned int row0 = (blockIdx.y * blockDim.y + threadIdx.y) * MM_TILE_M;
    unsigned int col0 = (blockIdx.x * blockDim.x + threadIdx.x) * MM_TILE_N;
    if (row0 >= M || col0 >= N) return;
    float brow[MM_TILE_N];
    if (!has_bias) {
        #pragma unroll
        for (int c = 0; c < MM_TILE_N; c++) brow[c] = 0.0f;
    } else if (col0 + MM_TILE_N <= N) {
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(brow[0]), "=f"(brow[1]), "=f"(brow[2]), "=f"(brow[3])
                     : "l"(bias + col0));
    } else {
        #pragma unroll
        for (int c = 0; c < MM_TILE_N; c++) brow[c] = (col0 + c < N) ? bias[col0 + c] : 0.0f;
    }
    float acc[MM_TILE_M][MM_TILE_N];
    #pragma unroll
    for (int r = 0; r < MM_TILE_M; r++)
        #pragma unroll
        for (int c = 0; c < MM_TILE_N; c++)
            acc[r][c] = brow[c];
    for (unsigned int kk = 0; kk < K; kk += MM_TILE_K) {
        float Xtile[MM_TILE_M][MM_TILE_K];
        #pragma unroll
        for (int r = 0; r < MM_TILE_M; r++) {
            unsigned int rr = row0 + r;
            if (rr < M) {
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(Xtile[r][0]), "=f"(Xtile[r][1]),
                               "=f"(Xtile[r][2]), "=f"(Xtile[r][3])
                             : "l"(x + rr * K + kk));
            } else { Xtile[r][0]=Xtile[r][1]=Xtile[r][2]=Xtile[r][3]=0.0f; }
        }
        // W rows: one vec load per tile column c, covering K-step kk..kk+3.
        float Wtile[MM_TILE_N][MM_TILE_K];
        #pragma unroll
        for (int c = 0; c < MM_TILE_N; c++) {
            unsigned int cc = col0 + c;
            if (cc < N) {
                asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(Wtile[c][0]), "=f"(Wtile[c][1]),
                               "=f"(Wtile[c][2]), "=f"(Wtile[c][3])
                             : "l"(w + cc * K + kk));
            } else { Wtile[c][0]=Wtile[c][1]=Wtile[c][2]=Wtile[c][3]=0.0f; }
        }
        // MM_TILE_M × MM_TILE_N × MM_TILE_K FMAs
        #pragma unroll
        for (int r = 0; r < MM_TILE_M; r++) {
            #pragma unroll
            for (int c = 0; c < MM_TILE_N; c++) {
                #pragma unroll
                for (int kr = 0; kr < MM_TILE_K; kr++)
                    asm("fma.rn.f32 %0, %1, %2, %0;"
                        : "+f"(acc[r][c]) : "f"(Xtile[r][kr]), "f"(Wtile[c][kr]));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MM_TILE_M; r++) {
        unsigned int rr = row0 + r;
        if (rr >= M) break;
        if (col0 + MM_TILE_N <= N) {
            asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                         :: "l"(out + rr * N + col0),
                            "f"(acc[r][0]), "f"(acc[r][1]), "f"(acc[r][2]), "f"(acc[r][3]));
        } else {
            #pragma unroll
            for (int c = 0; c < MM_TILE_N; c++)
                if (col0 + c < N) out[rr * N + col0 + c] = acc[r][c];
        }
    }
}
