
// Vectorized bf16 load primitive, parameterized on word count.
//
//   WORDS_PER_LOAD = 4  → 128-bit  → 8 bf16/thread  (Hopper LDG.E.128)
//   WORDS_PER_LOAD = 8  → 256-bit  → 16 bf16/thread (Blackwell:
//                                     2× LDG.E.128 → cp.async.bulk/TMA)
//
// ELEMS_PER_LOAD is the number of bf16 elements one thread fetches per
// iteration; the warp/block tile width follows mechanically.
#ifndef WORDS_PER_LOAD
#define WORDS_PER_LOAD 4
#endif
#define ELEMS_PER_LOAD (WORDS_PER_LOAD * 2)

template <int W>
__device__ __forceinline__ void vec_load_bf16(const __nv_bfloat16 *p,
                                              float (&x)[W * 2]);

template <>
__device__ __forceinline__ void vec_load_bf16<4>(const __nv_bfloat16 *p,
                                                 float (&x)[8]) {
    unsigned int v0, v1, v2, v3;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3) : "l"(p));
    __nv_bfloat162 p0 = *reinterpret_cast<__nv_bfloat162*>(&v0);
    __nv_bfloat162 p1 = *reinterpret_cast<__nv_bfloat162*>(&v1);
    __nv_bfloat162 p2 = *reinterpret_cast<__nv_bfloat162*>(&v2);
    __nv_bfloat162 p3 = *reinterpret_cast<__nv_bfloat162*>(&v3);
    x[0] = __low2float(p0); x[1] = __high2float(p0);
    x[2] = __low2float(p1); x[3] = __high2float(p1);
    x[4] = __low2float(p2); x[5] = __high2float(p2);
    x[6] = __low2float(p3); x[7] = __high2float(p3);
}

template <>
__device__ __forceinline__ void vec_load_bf16<8>(const __nv_bfloat16 *p,
                                                 float (&x)[16]) {
    // 256-bit load = 2× LDG.E.128 today; ptxas pipelines them. Future
    // drop-in: replace with cp.async.bulk + TMA on Blackwell.
    unsigned int v[8];
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
                 : "l"(p));
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4 + 16];"
                 : "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                 : "l"(p));
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        __nv_bfloat162 pp = *reinterpret_cast<__nv_bfloat162*>(&v[i]);
        x[i*2 + 0] = __low2float(pp);
        x[i*2 + 1] = __high2float(pp);
    }
}

