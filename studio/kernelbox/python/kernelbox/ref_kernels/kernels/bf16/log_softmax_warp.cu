
#ifndef COLS
#define COLS 1024
#endif
#ifndef ITERS
#define ITERS 4
#endif
#define ROWS_PER_BLOCK 4
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols) {
    (void)cols;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned int row = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS;
    __nv_bfloat16 *ro = output + row * COLS;

    float reg[ITERS * 8];
    float m;
    asm("mov.b32 %0, 0xff800000;" : "=f"(m));

    #pragma unroll
    for (int it = 0; it < ITERS; it++) {
        unsigned int base = ((unsigned int)it * 32u + lane) * 8u;
        unsigned int p0, p1, p2, p3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
                     : "l"(ri + base));
        __nv_bfloat162 pp0 = *(__nv_bfloat162*)&p0;
        __nv_bfloat162 pp1 = *(__nv_bfloat162*)&p1;
        __nv_bfloat162 pp2 = *(__nv_bfloat162*)&p2;
        __nv_bfloat162 pp3 = *(__nv_bfloat162*)&p3;
        reg[it*8+0] = __low2float(pp0);  reg[it*8+1] = __high2float(pp0);
        reg[it*8+2] = __low2float(pp1);  reg[it*8+3] = __high2float(pp1);
        reg[it*8+4] = __low2float(pp2);  reg[it*8+5] = __high2float(pp2);
        reg[it*8+6] = __low2float(pp3);  reg[it*8+7] = __high2float(pp3);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(reg[it*8+k]));
        }
    }
    MAX_WARP_REDUCE(m);

    float s = 0.0f;
    #pragma unroll
    for (int it = 0; it < ITERS; it++) {
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float d = reg[it*8+k] - m;
            float e;
            asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d));
            asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(d));
            asm("add.rn.f32 %0, %0, %1;" : "+f"(s) : "f"(e));
        }
    }
    SUM_WARP_REDUCE(s);
    float lg;
    asm("lg2.approx.f32 %0, %1;" : "=f"(lg) : "f"(s));
    asm("mul.f32 %0, %0, 0f3F317218;" : "+f"(lg));

    #pragma unroll
    for (int it = 0; it < ITERS; it++) {
        unsigned int base = ((unsigned int)it * 32u + lane) * 8u;
        __nv_bfloat162 q0 = __floats2bfloat162_rn((reg[it*8+0] - m) - lg, (reg[it*8+1] - m) - lg);
        __nv_bfloat162 q1 = __floats2bfloat162_rn((reg[it*8+2] - m) - lg, (reg[it*8+3] - m) - lg);
        __nv_bfloat162 q2 = __floats2bfloat162_rn((reg[it*8+4] - m) - lg, (reg[it*8+5] - m) - lg);
        __nv_bfloat162 q3 = __floats2bfloat162_rn((reg[it*8+6] - m) - lg, (reg[it*8+7] - m) - lg);
        unsigned int o0 = *(unsigned int*)&q0, o1 = *(unsigned int*)&q1;
        unsigned int o2 = *(unsigned int*)&q2, o3 = *(unsigned int*)&q3;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ro + base), "r"(o0), "r"(o1), "r"(o2), "r"(o3));
    }
}
