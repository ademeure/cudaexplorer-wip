// gelu: elementwise tanh-approximation GELU,
//   out[i] = 0.5*x*(1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))
// Matches torch.nn.functional.gelu(x, approximate="tanh").
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x   [n]
//   float*       out [n]
//   unsigned     n   element count of out
//
// Launch: 1-D grid covering n threads (grid = ceil(n/block.x)).
extern "C" __global__ void gelu(const float* x, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        const float k = 0.7978845608028654f;  // sqrt(2/pi)
        float t = tanhf(k * (v + 0.044715f * v * v * v));
        out[i] = 0.5f * v * (1.0f + t);
    }
}
