// TUTORIAL: transpose_banks. One extra column in shared memory.
// These kernels transpose the same matrix. Compare their shared loads
// in the SASS pane and time both with Perf. The plans start each timed
// launch with the matrix in L2, so the time is mostly shared memory's.

#define TILE 32      // a CTA moves one 32 x 32 tile
#define ROWS 8       // 32 x 8 threads, so each thread moves 4 elements
#define N 2048       // the matrix is N x N floats, a compile-time constant

// A column has a stride of 32 floats. Every lane reads a different word
// from the same bank.
extern "C" __global__ void __launch_bounds__(TILE * ROWS)
transpose_conflicted(const float* __restrict__ in, float* __restrict__ out) {
    __shared__ float tile[TILE][TILE];             // columns conflict 32 ways
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS)
        tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * N + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;           // the transposed block
    y = blockIdx.x * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS)
        out[(size_t)(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
}

// A stride of 33 floats advances one bank per lane.
extern "C" __global__ void __launch_bounds__(TILE * ROWS)
transpose_padded(const float* __restrict__ in, float* __restrict__ out) {
    __shared__ float tile[TILE][TILE + 1];         // rows start a bank apart
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS)
        tile[threadIdx.y + j][threadIdx.x] = in[(size_t)(y + j) * N + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
#pragma unroll
    for (int j = 0; j < TILE; j += ROWS)
        out[(size_t)(y + j) * N + x] = tile[threadIdx.x][threadIdx.y + j];
}

// Try a stride of 34. How many different banks does a warp use?
