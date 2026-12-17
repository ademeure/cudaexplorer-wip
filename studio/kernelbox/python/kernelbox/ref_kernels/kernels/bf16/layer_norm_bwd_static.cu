
#ifndef COLS_STATIC
#define COLS_STATIC 4096
#endif
#ifndef BDIM_STATIC
#define BDIM_STATIC 256
#endif
#define EPL 8
#define ITERS_STATIC (COLS_STATIC / (BDIM_STATIC * EPL))

extern "C" __global__ void k(const __nv_bfloat16 *grad_out,
                             const __nv_bfloat16 *input,
                             const __nv_bfloat16 *mean,
                             const __nv_bfloat16 *rstd,
                             const __nv_bfloat16 *weight,
                             __nv_bfloat16 *grad_input) {
    __shared__ float sm_sum[32];
    __shared__ float sm_xhat[32];
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = row * COLS_STATIC;
    float m = __bfloat162float(mean[row]);
    float rs = __bfloat162float(rstd[row]);
    float sum_dxhat = 0.0f;
    float sum_dxhat_xhat = 0.0f;
    float xhat_reg[ITERS_STATIC * EPL];
    float dxh_reg[ITERS_STATIC * EPL];

    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int off = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
        unsigned int g0, g1, g2, g3;
        unsigned int x0, x1, x2, x3;
        unsigned int w0, w1, w2, w3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(g0), "=r"(g1), "=r"(g2), "=r"(g3)
                     : "l"(grad_out + base + off));
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                     : "l"(input + base + off));
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
                     : "l"(weight + off));
        __nv_bfloat162 gg0 = *(__nv_bfloat162*)&g0;
        __nv_bfloat162 gg1 = *(__nv_bfloat162*)&g1;
        __nv_bfloat162 gg2 = *(__nv_bfloat162*)&g2;
        __nv_bfloat162 gg3 = *(__nv_bfloat162*)&g3;
        __nv_bfloat162 xx0 = *(__nv_bfloat162*)&x0;
        __nv_bfloat162 xx1 = *(__nv_bfloat162*)&x1;
        __nv_bfloat162 xx2 = *(__nv_bfloat162*)&x2;
        __nv_bfloat162 xx3 = *(__nv_bfloat162*)&x3;
        __nv_bfloat162 ww0 = *(__nv_bfloat162*)&w0;
        __nv_bfloat162 ww1 = *(__nv_bfloat162*)&w1;
        __nv_bfloat162 ww2 = *(__nv_bfloat162*)&w2;
        __nv_bfloat162 ww3 = *(__nv_bfloat162*)&w3;
        float gv[8] = {
            __low2float(gg0), __high2float(gg0),
            __low2float(gg1), __high2float(gg1),
            __low2float(gg2), __high2float(gg2),
            __low2float(gg3), __high2float(gg3),
        };
        float xv[8] = {
            __low2float(xx0), __high2float(xx0),
            __low2float(xx1), __high2float(xx1),
            __low2float(xx2), __high2float(xx2),
            __low2float(xx3), __high2float(xx3),
        };
        float wv[8] = {
            __low2float(ww0), __high2float(ww0),
            __low2float(ww1), __high2float(ww1),
            __low2float(ww2), __high2float(ww2),
            __low2float(ww3), __high2float(ww3),
        };
        #pragma unroll
        for (int k = 0; k < EPL; k++) {
            float xh = (xv[k] - m) * rs;
            float dxh = gv[k] * wv[k];
            xhat_reg[it*8+k] = xh;
            dxh_reg[it*8+k] = dxh;
            sum_dxhat += dxh;
            sum_dxhat_xhat = fmaf(dxh, xh, sum_dxhat_xhat);
        }
    }

    unsigned int lane = tid & 31u, warp = tid >> 5u, nw = BDIM_STATIC >> 5u;
    SUM_WARP_REDUCE(sum_dxhat);
    SUM_WARP_REDUCE(sum_dxhat_xhat);
    float a, b;
    if (nw > 1u) {
        if (lane == 0u) {
            sm_sum[warp] = sum_dxhat;
            sm_xhat[warp] = sum_dxhat_xhat;
        }
        __syncthreads();
        if (warp == 0u) {
            float v0 = (lane < nw) ? sm_sum[lane] : 0.0f;
            float v1 = (lane < nw) ? sm_xhat[lane] : 0.0f;
            SUM_WARP_REDUCE(v0);
            SUM_WARP_REDUCE(v1);
            if (lane == 0u) {
                sm_sum[0] = v0;
                sm_xhat[0] = v1;
            }
        }
        __syncthreads();
        a = sm_sum[0];
        b = sm_xhat[0];
    } else {
        a = sum_dxhat;
        b = sum_dxhat_xhat;
    }

    float inv_cols = 1.0f / (float)COLS_STATIC;
    #pragma unroll
    for (int it = 0; it < ITERS_STATIC; it++) {
        unsigned int off = ((unsigned int)it * BDIM_STATIC + tid) * EPL;
        float y0 = rs * (dxh_reg[it*8+0] - (a + xhat_reg[it*8+0] * b) * inv_cols);
        float y1 = rs * (dxh_reg[it*8+1] - (a + xhat_reg[it*8+1] * b) * inv_cols);
        float y2 = rs * (dxh_reg[it*8+2] - (a + xhat_reg[it*8+2] * b) * inv_cols);
        float y3 = rs * (dxh_reg[it*8+3] - (a + xhat_reg[it*8+3] * b) * inv_cols);
        float y4 = rs * (dxh_reg[it*8+4] - (a + xhat_reg[it*8+4] * b) * inv_cols);
        float y5 = rs * (dxh_reg[it*8+5] - (a + xhat_reg[it*8+5] * b) * inv_cols);
        float y6 = rs * (dxh_reg[it*8+6] - (a + xhat_reg[it*8+6] * b) * inv_cols);
        float y7 = rs * (dxh_reg[it*8+7] - (a + xhat_reg[it*8+7] * b) * inv_cols);
        __nv_bfloat162 q0 = __floats2bfloat162_rn(y0, y1);
        __nv_bfloat162 q1 = __floats2bfloat162_rn(y2, y3);
        __nv_bfloat162 q2 = __floats2bfloat162_rn(y4, y5);
        __nv_bfloat162 q3 = __floats2bfloat162_rn(y6, y7);
        unsigned int o0 = *(unsigned int*)&q0;
        unsigned int o1 = *(unsigned int*)&q1;
        unsigned int o2 = *(unsigned int*)&q2;
        unsigned int o3 = *(unsigned int*)&q3;
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                     :: "l"(grad_input + base + off), "r"(o0), "r"(o1), "r"(o2), "r"(o3));
    }
}
