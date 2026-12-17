extern "C" __global__ void ciq_acceptance(unsigned* out) {
    unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = idx + 12345u;
    #pragma unroll 32
    for (int k=0; k<32; ++k) {
        x = (x ^ (x >> 13)) * 1664525u + 1013904223u;
    }
    out[idx] = x;
}
