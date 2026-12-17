extern "C" __global__ void k(
    const float *weight, const long *indices, float *output,
    unsigned int n_idx, unsigned int embed_dim
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_idx * embed_dim) return;  // _NO_ALIGN dims: block-rounded launch has a tail
    unsigned int r = idx / embed_dim, c = idx % embed_dim;
    long row;
    asm volatile("ld.global.b64 %0, [%1];" : "=l"(row) : "l"(indices + r));
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(weight + row * embed_dim + c));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
