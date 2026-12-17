
#ifndef COLS_STATIC
#define COLS_STATIC 4096
#endif
#ifndef BDIM_STATIC
#define BDIM_STATIC 256
#endif
#define EPL 8
#define ITERS_STATIC (COLS_STATIC / (BDIM_STATIC * EPL))

extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             float *rstd_out,
                             unsigned int rows, unsigned int cols,
                             float eps) {
    (void)cols;
    __shared__ float sm_sumsq[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS_STATIC;
    __nv_bfloat16 *ro = output + row * COLS_STATIC;

#if COLS_STATIC <= 8192
    unsigned int reg_pack[ITERS_STATIC * 4];
#endif
    float sumsq = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
        unsigned int p0, p1, p2, p3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
                     : "l"(ri + base));
        __nv_bfloat162 pp0 = *(__nv_bfloat162*)&p0;
        __nv_bfloat162 pp1 = *(__nv_bfloat162*)&p1;
        __nv_bfloat162 pp2 = *(__nv_bfloat162*)&p2;
        __nv_bfloat162 pp3 = *(__nv_bfloat162*)&p3;
        float f0 = __low2float(pp0), f1 = __high2float(pp0);
        float f2 = __low2float(pp1), f3 = __high2float(pp1);
        float f4 = __low2float(pp2), f5 = __high2float(pp2);
        float f6 = __low2float(pp3), f7 = __high2float(pp3);
#if COLS_STATIC <= 8192
        reg_pack[it*4+0] = p0;
        reg_pack[it*4+1] = p1;
        reg_pack[it*4+2] = p2;
        reg_pack[it*4+3] = p3;
#endif
        sumsq = fmaf(f0, f0, sumsq);
        sumsq = fmaf(f1, f1, sumsq);
        sumsq = fmaf(f2, f2, sumsq);
        sumsq = fmaf(f3, f3, sumsq);
        sumsq = fmaf(f4, f4, sumsq);
        sumsq = fmaf(f5, f5, sumsq);
        sumsq = fmaf(f6, f6, sumsq);
        sumsq = fmaf(f7, f7, sumsq);
    }

    unsigned int lane = tid & 31u, warp = tid >> 5u, nw = BDIM_STATIC >> 5u;
    SUM_WARP_REDUCE(sumsq);
    float row_sumsq;
    if (nw > 1u) {
        if (lane == 0u) sm_sumsq[warp] = sumsq;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < nw) ? sm_sumsq[lane] : 0.0f;
            SUM_WARP_REDUCE(v);
            if (lane == 0u) sm_sumsq[0] = v;
        }
        __syncthreads();
        row_sumsq = sm_sumsq[0];
    } else {
        row_sumsq = sumsq;
    }

    float rstd_arg = row_sumsq * (1.0f / (float)COLS_STATIC) + eps;
    float rstd;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(rstd_arg));
    if (tid == 0u) rstd_out[row] = rstd;
#if COLS_STATIC <= 8192
    __nv_bfloat16 rstd_bf16 = __float2bfloat16_rn(rstd);
    __nv_bfloat162 rstd2 = __halves2bfloat162(rstd_bf16, rstd_bf16);
#endif

    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
#if COLS_STATIC <= 8192
        __nv_bfloat162 q0 = __hmul2(*(__nv_bfloat162*)&reg_pack[it*4+0], rstd2);
        __nv_bfloat162 q1 = __hmul2(*(__nv_bfloat162*)&reg_pack[it*4+1], rstd2);
        __nv_bfloat162 q2 = __hmul2(*(__nv_bfloat162*)&reg_pack[it*4+2], rstd2);
        __nv_bfloat162 q3 = __hmul2(*(__nv_bfloat162*)&reg_pack[it*4+3], rstd2);
#else
        unsigned int p0, p1, p2, p3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
                     : "l"(ri + base));
        __nv_bfloat162 pp0 = *(__nv_bfloat162*)&p0;
        __nv_bfloat162 pp1 = *(__nv_bfloat162*)&p1;
        __nv_bfloat162 pp2 = *(__nv_bfloat162*)&p2;
        __nv_bfloat162 pp3 = *(__nv_bfloat162*)&p3;
        float y0 = __low2float(pp0) * rstd;
        float y1 = __high2float(pp0) * rstd;
        float y2 = __low2float(pp1) * rstd;
        float y3 = __high2float(pp1) * rstd;
        float y4 = __low2float(pp2) * rstd;
        float y5 = __high2float(pp2) * rstd;
        float y6 = __low2float(pp3) * rstd;
        float y7 = __high2float(pp3) * rstd;
        __nv_bfloat162 q0 = __floats2bfloat162_rn(y0, y1);
        __nv_bfloat162 q1 = __floats2bfloat162_rn(y2, y3);
        __nv_bfloat162 q2 = __floats2bfloat162_rn(y4, y5);
        __nv_bfloat162 q3 = __floats2bfloat162_rn(y6, y7);
#endif
        unsigned int o0 = *(unsigned int*)&q0;
        unsigned int o1 = *(unsigned int*)&q1;
        unsigned int o2 = *(unsigned int*)&q2;
        unsigned int o3 = *(unsigned int*)&q3;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ro + base), "r"(o0), "r"(o1), "r"(o2), "r"(o3));
    }
}
