// gelu_erf: exact GELU (erf definition), scalar — the reference-grade kernel.
//   out[i] = 0.5*x*(1 + erf(x / sqrt(2)))
// Matches torch.nn.functional.gelu(x) (approximate="none", PyTorch's default)
// and the aten registry's erf branch (kernelbox.ref_kernels.registry "gelu"
// with GELU_APPROXIMATE=0). erff() is CUDA libdevice — accurate to ~2 ulp, so
// against a float32 host-torch reference this lands within a few ulp.
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x   [n]
//   float*       out [n]
//   unsigned     n   element count of out
//
// Launch: 1-D grid covering n threads (grid = ceil(n/block.x)).
extern "C" __global__ void gelu_erf(const float* x, float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        out[i] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    }
}
