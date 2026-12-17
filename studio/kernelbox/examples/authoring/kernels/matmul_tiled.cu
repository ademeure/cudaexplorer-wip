// matmul_tiled: shared-memory tiled SGEMM, C[M,N] = A[M,K] @ B[K,N]
// (row-major, TILE x TILE thread blocks, classic two-buffer inner product).
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* A [M*K] row-major
//   const float* B [K*N] row-major
//   float*       C [M*N] row-major
//   unsigned     n element count of C (M*N)
//
// Compile-time defines: M, N, K (matrix dims), TILE (tile edge; block must be
// [TILE, TILE, 1]).
// Launch: grid = [ceil(N/TILE), ceil(M/TILE), 1], block = [TILE, TILE, 1].
// Loads are guarded so M/N/K need not be TILE multiples.
#ifndef M
#define M 64
#endif
#ifndef N
#define N 64
#endif
#ifndef K
#define K 64
#endif
#ifndef TILE
#define TILE 16
#endif

extern "C" __global__ void matmul_tiled(const float* A, const float* B,
                                        float* C, unsigned n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    unsigned row = blockIdx.y * TILE + threadIdx.y;  // into M
    unsigned col = blockIdx.x * TILE + threadIdx.x;  // into N
    float acc = 0.0f;

    for (unsigned t = 0; t < (K + TILE - 1) / TILE; ++t) {
        unsigned a_col = t * TILE + threadIdx.x;  // into K
        unsigned b_row = t * TILE + threadIdx.y;  // into K
        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < TILE; ++k)
            acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }

    unsigned idx = row * N + col;
    if (row < M && col < N && idx < n)
        C[idx] = acc;
}
