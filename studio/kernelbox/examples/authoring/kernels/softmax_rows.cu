// softmax_rows: numerically-stable softmax over each row of an
// x[ROWS, COLS] matrix: out[r,c] = exp(x[r,c]-max_r) / sum_c exp(x[r,c]-max_r).
// Matches torch.softmax(x, dim=1).
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x   [ROWS*COLS] row-major
//   float*       out [ROWS*COLS]
//   unsigned     n   total element count (ROWS*COLS)
//
// Compile-time defines: COLS (row width), BLOCK (threads per block; must be a
// power of two and equal blockDim.x — the shared reduction buffer is sized
// with it).
// Launch: grid = [ROWS,1,1], block = [BLOCK,1,1]; one block owns one row and
// strides across its COLS elements.
#ifndef COLS
#define COLS 256
#endif
#ifndef BLOCK
#define BLOCK 128
#endif

extern "C" __global__ void softmax_rows(const float* x, float* out,
                                        unsigned n) {
    __shared__ float red[BLOCK];
    unsigned row = blockIdx.x;
    unsigned base = row * COLS;
    unsigned tid = threadIdx.x;
    if (base >= n) return;  // extra blocks past the data: nothing to do

    // 1) row max (for numerical stability)
    float m = -3.402823466e38f;  // -FLT_MAX
    for (unsigned c = tid; c < COLS; c += BLOCK)
        m = fmaxf(m, x[base + c]);
    red[tid] = m;
    __syncthreads();
    for (unsigned s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    float row_max = red[0];
    __syncthreads();  // everyone has read red[0] before the buffer is reused

    // 2) row sum of exp(x - max)
    float acc = 0.0f;
    for (unsigned c = tid; c < COLS; c += BLOCK)
        acc += expf(x[base + c] - row_max);
    red[tid] = acc;
    __syncthreads();
    for (unsigned s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float inv_sum = 1.0f / red[0];

    // 3) normalize
    for (unsigned c = tid; c < COLS; c += BLOCK)
        out[base + c] = expf(x[base + c] - row_max) * inv_sum;
}
