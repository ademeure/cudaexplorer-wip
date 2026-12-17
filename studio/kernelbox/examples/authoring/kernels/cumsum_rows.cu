// cumsum_rows: inclusive prefix sum along each row of x[ROWS, COLS] using a
// Hillis-Steele scan in shared memory (double-buffered).
//   out[r,c] = sum_{j<=c} x[r,j]
// Matches torch.cumsum(x, dim=1).
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x   [ROWS*COLS] row-major
//   float*       out [ROWS*COLS]
//   unsigned     n   total element count (ROWS*COLS)
//
// Compile-time define: COLS (row width; power of two, <= 1024).
// Launch: grid = [ROWS,1,1], block = [COLS,1,1] — blockDim.x MUST equal COLS,
// each thread owns exactly one element of its row.
#ifndef COLS
#define COLS 256
#endif

extern "C" __global__ void cumsum_rows(const float* x, float* out,
                                       unsigned n) {
    __shared__ float buf[2][COLS];
    unsigned row = blockIdx.x;
    unsigned base = row * COLS;
    unsigned tid = threadIdx.x;
    if (base >= n) return;

    buf[0][tid] = x[base + tid];
    __syncthreads();

    int src = 0;
    for (unsigned off = 1; off < COLS; off <<= 1) {
        int dst = 1 - src;
        float v = buf[src][tid];
        if (tid >= off) v += buf[src][tid - off];
        buf[dst][tid] = v;
        __syncthreads();
        src = dst;
    }
    out[base + tid] = buf[src][tid];
}
