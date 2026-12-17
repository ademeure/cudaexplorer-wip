typedef unsigned long long u64;
extern "C" __global__ void donor3(unsigned* out, unsigned par)
{
    __shared__ __align__(8) u64 bar;
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar)) : "memory");
    __syncthreads();
    unsigned ok, ok2;
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"((unsigned)__cvta_generic_to_shared(&bar)), "r"(par) : "memory");
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(ok2) : "r"((unsigned)__cvta_generic_to_shared(&bar)), "r"(par ^ 1) : "memory");
    out[threadIdx.x] = ok + 2 * ok2;
}
