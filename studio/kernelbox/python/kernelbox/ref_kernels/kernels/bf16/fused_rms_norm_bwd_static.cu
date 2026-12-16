
#define EPL 8
#define ITERS_STATIC (COLS_STATIC / (BDIM_STATIC * EPL))

extern "C" __global__ void k(const __nv_bfloat16 *grad_out,
                             const __nv_bfloat16 *input,
                             const __nv_bfloat16 *rstd,
                             __nv_bfloat16 *grad_input) {
#if COLS_STATIC >= (BDIM_STATIC * EPL) && COLS_STATIC <= 4096 && (COLS_STATIC % (BDIM_STATIC * EPL) == 0)
    __shared__ float sm_dot[32];
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base_row = row * COLS_STATIC;
    const __nv_bfloat16 *rg = grad_out + base_row;
    const __nv_bfloat16 *rx = input + base_row;
    __nv_bfloat16 *ro = grad_input + base_row;
    float rs = __bfloat162float(rstd[row]);

    float g_reg[ITERS_STATIC * EPL];
    float x_reg[ITERS_STATIC * EPL];
    float dot = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
        unsigned int g0, g1, g2, g3, x0, x1, x2, x3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(g0), "=r"(g1), "=r"(g2), "=r"(g3)
                     : "l"(rg + base));
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                     : "l"(rx + base));
        __nv_bfloat162 gg0 = *(__nv_bfloat162*)&g0;
        __nv_bfloat162 gg1 = *(__nv_bfloat162*)&g1;
        __nv_bfloat162 gg2 = *(__nv_bfloat162*)&g2;
        __nv_bfloat162 gg3 = *(__nv_bfloat162*)&g3;
        __nv_bfloat162 xx0 = *(__nv_bfloat162*)&x0;
        __nv_bfloat162 xx1 = *(__nv_bfloat162*)&x1;
        __nv_bfloat162 xx2 = *(__nv_bfloat162*)&x2;
        __nv_bfloat162 xx3 = *(__nv_bfloat162*)&x3;
        float gf0 = __low2float(gg0), gf1 = __high2float(gg0);
        float gf2 = __low2float(gg1), gf3 = __high2float(gg1);
        float gf4 = __low2float(gg2), gf5 = __high2float(gg2);
        float gf6 = __low2float(gg3), gf7 = __high2float(gg3);
        float xf0 = __low2float(xx0), xf1 = __high2float(xx0);
        float xf2 = __low2float(xx1), xf3 = __high2float(xx1);
        float xf4 = __low2float(xx2), xf5 = __high2float(xx2);
        float xf6 = __low2float(xx3), xf7 = __high2float(xx3);
        g_reg[it*8+0] = gf0;  g_reg[it*8+1] = gf1;
        g_reg[it*8+2] = gf2;  g_reg[it*8+3] = gf3;
        g_reg[it*8+4] = gf4;  g_reg[it*8+5] = gf5;
        g_reg[it*8+6] = gf6;  g_reg[it*8+7] = gf7;
        x_reg[it*8+0] = xf0;  x_reg[it*8+1] = xf1;
        x_reg[it*8+2] = xf2;  x_reg[it*8+3] = xf3;
        x_reg[it*8+4] = xf4;  x_reg[it*8+5] = xf5;
        x_reg[it*8+6] = xf6;  x_reg[it*8+7] = xf7;
        dot = fmaf(gf0, xf0, dot);
        dot = fmaf(gf1, xf1, dot);
        dot = fmaf(gf2, xf2, dot);
        dot = fmaf(gf3, xf3, dot);
        dot = fmaf(gf4, xf4, dot);
        dot = fmaf(gf5, xf5, dot);
        dot = fmaf(gf6, xf6, dot);
        dot = fmaf(gf7, xf7, dot);
    }

    unsigned int lane = tid & 31u, warp = tid >> 5u, nw = BDIM_STATIC >> 5u;
    SUM_WARP_REDUCE(dot);
    float row_dot;
    if (nw > 1u) {
        if (lane == 0u) sm_dot[warp] = dot;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < nw) ? sm_dot[lane] : 0.0f;
            SUM_WARP_REDUCE(v);
            if (lane == 0u) sm_dot[0] = v;
        }
        __syncthreads();
        row_dot = sm_dot[0];
    } else {
        row_dot = dot;
    }
    float coeff = (rs * rs * rs) * row_dot * (1.0f / (float)COLS_STATIC);

    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int base = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
        float y0 = rs * g_reg[it*8+0] - x_reg[it*8+0] * coeff;
        float y1 = rs * g_reg[it*8+1] - x_reg[it*8+1] * coeff;
        float y2 = rs * g_reg[it*8+2] - x_reg[it*8+2] * coeff;
        float y3 = rs * g_reg[it*8+3] - x_reg[it*8+3] * coeff;
        float y4 = rs * g_reg[it*8+4] - x_reg[it*8+4] * coeff;
        float y5 = rs * g_reg[it*8+5] - x_reg[it*8+5] * coeff;
        float y6 = rs * g_reg[it*8+6] - x_reg[it*8+6] * coeff;
        float y7 = rs * g_reg[it*8+7] - x_reg[it*8+7] * coeff;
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
#else
    __shared__ float sm[BDIM_STATIC];
    __shared__ float sm_coeff;
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = row * COLS_STATIC;
    float rs = __bfloat162float(rstd[row]);
    float dot = 0.0f;
    for (unsigned int k = tid; k < COLS_STATIC; k += BDIM_STATIC) {
        dot += __bfloat162float(grad_out[base + k]) * __bfloat162float(input[base + k]);
    }
    sm[tid] = dot;
    __syncthreads();
#pragma unroll
    for (unsigned int s = BDIM_STATIC >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        sm_coeff = (rs * rs * rs) * sm[0] / (float)COLS_STATIC;
    }
    __syncthreads();
    float coeff = sm_coeff;
    for (unsigned int k = tid; k < COLS_STATIC; k += BDIM_STATIC) {
        float x = __bfloat162float(input[base + k]);
        float g = __bfloat162float(grad_out[base + k]);
        grad_input[base + k] = __float2bfloat16_rn(rs * g - x * coeff);
    }
#endif
}
