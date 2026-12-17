#if __CUDA_ARCH__ >= 800
#define KBOX_L2_POLICY 1
#endif
extern "C" __global__ void l2_read(unsigned int *buf, unsigned int n) {
    unsigned int n4 = n >> 2;
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 *buf4 = (const uint4 *)buf;
    uint4 v = {0, 0, 0, 0};
#ifdef KBOX_L2_POLICY
    unsigned long long pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    for (; i < n4; i += stride) {
        uint4 t;
#ifdef KBOX_L2_POLICY
        asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                     : "=r"(t.x), "=r"(t.y), "=r"(t.z), "=r"(t.w)
                     : "l"(__cvta_generic_to_global(buf4 + i)), "l"(pol));
#else
        t = buf4[i];
#endif
        v.x ^= t.x; v.y ^= t.y; v.z ^= t.z; v.w ^= t.w;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0)
        buf[0] = v.x ^ v.y ^ v.z ^ v.w;
}
extern "C" __global__ void l2_demote(unsigned int *buf, unsigned int n) {
#ifdef KBOX_L2_POLICY
    unsigned int lines = n >> 5;  /* 128-byte lines */
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += stride)
        asm volatile("applypriority.global.L2::evict_normal [%0], 128;"
                     :: "l"(__cvta_generic_to_global(buf + ((unsigned long long)i << 5))) : "memory");
#endif
}
extern "C" __global__ void kbox_marker(unsigned long long *slot) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *slot = t;
}
