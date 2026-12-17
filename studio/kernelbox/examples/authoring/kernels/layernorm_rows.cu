// layernorm_rows: LayerNorm over each row of x[ROWS, COLS] with per-column
// affine parameters:
//   out[r,c] = (x[r,c] - mean_r) / sqrt(var_r + EPS) * gamma[c] + beta[c]
// where mean/var are the biased row statistics (divide by COLS).
// Matches torch.nn.functional.layer_norm(x, (COLS,), gamma, beta, eps=1e-5).
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x     [ROWS*COLS] row-major
//   const float* gamma [COLS]
//   const float* beta  [COLS]
//   float*       out   [ROWS*COLS]
//   unsigned     n     total element count (ROWS*COLS)
//
// Compile-time defines: COLS (row width), BLOCK (threads per block; power of
// two, equal to blockDim.x), EPS (defaults to torch's 1e-5).
// Launch: grid = [ROWS,1,1], block = [BLOCK,1,1].
#ifndef COLS
#define COLS 256
#endif
#ifndef BLOCK
#define BLOCK 128
#endif
#ifndef EPS
#define EPS 1e-5f
#endif

extern "C" __global__ void layernorm_rows(const float* x, const float* gamma,
                                          const float* beta, float* out,
                                          unsigned n) {
    __shared__ float s_sum[BLOCK];
    __shared__ float s_sq[BLOCK];
    unsigned row = blockIdx.x;
    unsigned base = row * COLS;
    unsigned tid = threadIdx.x;
    if (base >= n) return;

    // one pass: per-thread partial sum and sum-of-squares over the row
    float lsum = 0.0f, lsq = 0.0f;
    for (unsigned c = tid; c < COLS; c += BLOCK) {
        float v = x[base + c];
        lsum += v;
        lsq += v * v;
    }
    s_sum[tid] = lsum;
    s_sq[tid] = lsq;
    __syncthreads();
    for (unsigned s = BLOCK / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    float mean = s_sum[0] / (float)COLS;
    float var = s_sq[0] / (float)COLS - mean * mean;  // biased, like torch
    float rstd = rsqrtf(var + EPS);

    for (unsigned c = tid; c < COLS; c += BLOCK)
        out[base + c] = (x[base + c] - mean) * rstd * gamma[c] + beta[c];
}
