// Non-persistent dual-side reader: 256-bit nc loads from EACH buffer.
// Every thread reads both sides; no SM map or persistent residency required.
// Every loaded lane feeds the runtime-magic conditional store.
// a0/a1 are 32-byte aligned; n_vec counts 32-byte vectors PER buffer.
extern "C" __global__ void dram_read_dual256_rare(const unsigned char* __restrict__ a0,
    const unsigned char* __restrict__ a1,
    unsigned int* __restrict__ out, unsigned long long n_vec,
    unsigned long long magic) {
    unsigned int tid = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned int stride = blockDim.x*gridDim.x;
    unsigned int s0=0, s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0;
    #pragma unroll 4
    for (unsigned long long i = tid; i < n_vec; i += stride) {
        unsigned int v0, v1, v2, v3, v4, v5, v6, v7;
        asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3), "=r"(v4), "=r"(v5), "=r"(v6), "=r"(v7) : "l"(a0 + i*32) : "memory");
        s0 ^= v0;
        s1 ^= v1;
        s2 ^= v2;
        s3 ^= v3;
        s4 ^= v4;
        s5 ^= v5;
        s6 ^= v6;
        s7 ^= v7;

        asm volatile("ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
            : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3), "=r"(v4), "=r"(v5), "=r"(v6), "=r"(v7) : "l"(a1 + i*32) : "memory");
        s0 ^= v0;
        s1 ^= v1;
        s2 ^= v2;
        s3 ^= v3;
        s4 ^= v4;
        s5 ^= v5;
        s6 ^= v6;
        s7 ^= v7;
    }
    unsigned long long signature = (static_cast<unsigned long long>(s1 ^ s3 ^ s5 ^ s7) << 32) | (s0 ^ s2 ^ s4 ^ s6);
    if (signature == magic) out[tid] = 1;
}
