extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int S0, unsigned int S1, unsigned int S2,
    unsigned int perm0, unsigned int perm1, unsigned int perm2
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = S0 * S1 * S2;
    unsigned int i0 = idx / (S1 * S2), i1 = (idx / S2) % S1, i2 = idx % S2;
    unsigned int in_idx[3] = {i0, i1, i2};
    unsigned int sizes[3] = {S0, S1, S2};
    unsigned int out_sizes[3] = {sizes[perm0], sizes[perm1], sizes[perm2]};
    unsigned int o0 = in_idx[perm0], o1 = in_idx[perm1], o2 = in_idx[perm2];
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + idx));
    asm volatile("st.global.b32 [%0], %1;"
                 :: "l"(output + o0*out_sizes[1]*out_sizes[2] + o1*out_sizes[2] + o2), "f"(v));
}
