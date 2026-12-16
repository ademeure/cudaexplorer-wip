
#ifndef COLS_STATIC
#define COLS_STATIC 4096
#endif
#ifndef BDIM_STATIC
#define BDIM_STATIC 256
#endif
#define EPL 8
#define ITERS_STATIC (COLS_STATIC / (BDIM_STATIC * EPL))

extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *weight,
                             const __nv_bfloat16 *bias,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols,
                             float eps) {
    (void)cols;
    __shared__ float sm_sum[32], sm_sumsq[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS_STATIC;
    __nv_bfloat16 *ro = output + row * COLS_STATIC;

    float reg[ITERS_STATIC * EPL];
    float sum = 0.0f;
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
        reg[it*8+0] = __low2float(pp0);  reg[it*8+1] = __high2float(pp0);
        reg[it*8+2] = __low2float(pp1);  reg[it*8+3] = __high2float(pp1);
        reg[it*8+4] = __low2float(pp2);  reg[it*8+5] = __high2float(pp2);
        reg[it*8+6] = __low2float(pp3);  reg[it*8+7] = __high2float(pp3);
        #pragma unroll
        for (int k = 0; k < EPL; k++) {
            float x = reg[it*8+k];
            sum += x;
            sumsq = fmaf(x, x, sumsq);
        }
    }

    unsigned int lane = tid & 31u, warp = tid >> 5u, nw = BDIM_STATIC >> 5u;
    SUM_WARP_REDUCE(sum);
    SUM_WARP_REDUCE(sumsq);
    float row_sum, row_sumsq;
    if (nw > 1u) {
        if (lane == 0u) {
            sm_sum[warp] = sum;
            sm_sumsq[warp] = sumsq;
        }
        __syncthreads();
        if (warp == 0u) {
            float v0 = (lane < nw) ? sm_sum[lane] : 0.0f;
            float v1 = (lane < nw) ? sm_sumsq[lane] : 0.0f;
            SUM_WARP_REDUCE(v0);
            SUM_WARP_REDUCE(v1);
            if (lane == 0u) {
                sm_sum[0] = v0;
                sm_sumsq[0] = v1;
            }
        }
        __syncthreads();
        row_sum = sm_sum[0];
        row_sumsq = sm_sumsq[0];
    } else {
        row_sum = sum;
        row_sumsq = sumsq;
    }

    float inv_cols = 1.0f / (float)COLS_STATIC;
    float mean = row_sum * inv_cols;
    float var = fmaf(-mean, mean, row_sumsq * inv_cols);
    asm("max.f32 %0, %0, 0f00000000;" : "+f"(var));
    float rstd_arg = var + eps;
    float rstd;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(rstd_arg));
    float shift = -mean * rstd;

    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
        unsigned int w0, w1, w2, w3;
        unsigned int b0, b1, b2, b3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
                     : "l"(weight + base));
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                     : "l"(bias + base));
        __nv_bfloat162 ww0 = *(__nv_bfloat162*)&w0;
        __nv_bfloat162 ww1 = *(__nv_bfloat162*)&w1;
        __nv_bfloat162 ww2 = *(__nv_bfloat162*)&w2;
        __nv_bfloat162 ww3 = *(__nv_bfloat162*)&w3;
        __nv_bfloat162 bb0 = *(__nv_bfloat162*)&b0;
        __nv_bfloat162 bb1 = *(__nv_bfloat162*)&b1;
        __nv_bfloat162 bb2 = *(__nv_bfloat162*)&b2;
        __nv_bfloat162 bb3 = *(__nv_bfloat162*)&b3;
        float y0 = fmaf(fmaf(reg[it*8+0], rstd, shift), __low2float(ww0), __low2float(bb0));
        float y1 = fmaf(fmaf(reg[it*8+1], rstd, shift), __high2float(ww0), __high2float(bb0));
        float y2 = fmaf(fmaf(reg[it*8+2], rstd, shift), __low2float(ww1), __low2float(bb1));
        float y3 = fmaf(fmaf(reg[it*8+3], rstd, shift), __high2float(ww1), __high2float(bb1));
        float y4 = fmaf(fmaf(reg[it*8+4], rstd, shift), __low2float(ww2), __low2float(bb2));
        float y5 = fmaf(fmaf(reg[it*8+5], rstd, shift), __high2float(ww2), __high2float(bb2));
        float y6 = fmaf(fmaf(reg[it*8+6], rstd, shift), __low2float(ww3), __low2float(bb3));
        float y7 = fmaf(fmaf(reg[it*8+7], rstd, shift), __high2float(ww3), __high2float(bb3));
        __nv_bfloat162 q0 = __floats2bfloat162_rn(y0, y1);
        __nv_bfloat162 q1 = __floats2bfloat162_rn(y2, y3);
        __nv_bfloat162 q2 = __floats2bfloat162_rn(y4, y5);
        __nv_bfloat162 q3 = __floats2bfloat162_rn(y6, y7);
        unsigned int o0 = *(unsigned int*)&q0;
        unsigned int o1 = *(unsigned int*)&q1;
        unsigned int o2 = *(unsigned int*)&q2;
        unsigned int o3 = *(unsigned int*)&q3;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(ro + base), "r"(o0), "r"(o1), "r"(o2), "r"(o3));
    }
}
