
static __device__ __forceinline__ void add8_mse_packed(
    const __nv_bfloat16 *a, const __nv_bfloat16 *b,
    unsigned int base, __nv_bfloat162 &acc2
) {
    unsigned int ax0, ax1, ax2, ax3, bx0, bx1, bx2, bx3;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ax0), "=r"(ax1), "=r"(ax2), "=r"(ax3)
                 : "l"(a + base));
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(bx0), "=r"(bx1), "=r"(bx2), "=r"(bx3)
                 : "l"(b + base));
    __nv_bfloat162 av0 = *reinterpret_cast<__nv_bfloat162*>(&ax0);
    __nv_bfloat162 av1 = *reinterpret_cast<__nv_bfloat162*>(&ax1);
    __nv_bfloat162 av2 = *reinterpret_cast<__nv_bfloat162*>(&ax2);
    __nv_bfloat162 av3 = *reinterpret_cast<__nv_bfloat162*>(&ax3);
    __nv_bfloat162 bv0 = *reinterpret_cast<__nv_bfloat162*>(&bx0);
    __nv_bfloat162 bv1 = *reinterpret_cast<__nv_bfloat162*>(&bx1);
    __nv_bfloat162 bv2 = *reinterpret_cast<__nv_bfloat162*>(&bx2);
    __nv_bfloat162 bv3 = *reinterpret_cast<__nv_bfloat162*>(&bx3);
    __nv_bfloat162 d0 = __hsub2(av0, bv0);
    __nv_bfloat162 d1 = __hsub2(av1, bv1);
    __nv_bfloat162 d2 = __hsub2(av2, bv2);
    __nv_bfloat162 d3 = __hsub2(av3, bv3);
    acc2 = __hfma2(d0, d0, acc2);
    acc2 = __hfma2(d1, d1, acc2);
    acc2 = __hfma2(d2, d2, acc2);
    acc2 = __hfma2(d3, d3, acc2);
}
extern "C" __global__ void k(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                             __nv_bfloat16 *out, unsigned int n) {
    float *sum = reinterpret_cast<float*>(out + 2);
    unsigned int *counter = reinterpret_cast<unsigned int*>(out + 4);
    unsigned int base = (blockIdx.x * blockDim.x * 4u + threadIdx.x) * 8u;
    __nv_bfloat162 acc2 = __float2bfloat162_rn(0.0f);
    add8_mse_packed(a, b, base, acc2);
    add8_mse_packed(a, b, base + blockDim.x * 8u, acc2);
    add8_mse_packed(a, b, base + 2u * blockDim.x * 8u, acc2);
    add8_mse_packed(a, b, base + 3u * blockDim.x * 8u, acc2);
    float acc = __low2float(acc2) + __high2float(acc2);
    acc = block_sum(acc);
    if (threadIdx.x == 0) {
        atomicAdd(sum, acc);
        __threadfence();
        unsigned int ticket = atomicAdd(counter, 1u);
        if (ticket == gridDim.x - 1u) {
            out[0] = __float2bfloat16_rn(*sum / (float)n);
        }
    }
}
