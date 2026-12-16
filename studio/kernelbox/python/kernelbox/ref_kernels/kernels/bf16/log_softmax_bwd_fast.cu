
#ifndef COLS
#define COLS 1024
#endif
#ifndef BDIM
#define BDIM 128
#endif
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             const __nv_bfloat16 *output,
                             float *grad_input,
                             unsigned int rows, unsigned int cols) {
    (void)cols;
    __shared__ float ss[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *go = grad_output + row * COLS;
    const __nv_bfloat16 *out = output + row * COLS;
    float *gi = grad_input + row * COLS;

    unsigned int base = tid * 8u;
    unsigned int g0p, g1p, g2p, g3p;
    unsigned int o0p, o1p, o2p, o3p;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(g0p), "=r"(g1p), "=r"(g2p), "=r"(g3p)
                 : "l"(go + base));
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(o0p), "=r"(o1p), "=r"(o2p), "=r"(o3p)
                 : "l"(out + base));
    __nv_bfloat162 gg0 = *(__nv_bfloat162*)&g0p;
    __nv_bfloat162 gg1 = *(__nv_bfloat162*)&g1p;
    __nv_bfloat162 gg2 = *(__nv_bfloat162*)&g2p;
    __nv_bfloat162 gg3 = *(__nv_bfloat162*)&g3p;
    __nv_bfloat162 oo0 = *(__nv_bfloat162*)&o0p;
    __nv_bfloat162 oo1 = *(__nv_bfloat162*)&o1p;
    __nv_bfloat162 oo2 = *(__nv_bfloat162*)&o2p;
    __nv_bfloat162 oo3 = *(__nv_bfloat162*)&o3p;
    float g0 = __low2float(gg0), g1 = __high2float(gg0);
    float g2 = __low2float(gg1), g3 = __high2float(gg1);
    float g4 = __low2float(gg2), g5 = __high2float(gg2);
    float g6 = __low2float(gg3), g7 = __high2float(gg3);
    float x0 = __low2float(oo0), x1 = __high2float(oo0);
    float x2 = __low2float(oo1), x3 = __high2float(oo1);
    float x4 = __low2float(oo2), x5 = __high2float(oo2);
    float x6 = __low2float(oo3), x7 = __high2float(oo3);

    float s = g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7;
    unsigned int lane = tid & 31u, warp = tid >> 5u, nw = BDIM >> 5u;
    SUM_WARP_REDUCE(s);
    float S;
    if (nw > 1u) {
        if (lane == 0u) ss[warp] = s;
        __syncthreads();
        if (warp == 0u) {
            float v = (lane < nw) ? ss[lane] : 0.0f;
            SUM_WARP_REDUCE(v);
            if (lane == 0u) ss[0] = v;
        }
        __syncthreads();
        S = ss[0];
    } else {
        S = s;
    }

    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x0));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x1));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x2));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x3));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x4));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x5));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x6));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(x7));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x0));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x1));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x2));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x3));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x4));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x5));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x6));
    asm("ex2.approx.ftz.f32 %0, %0;" : "+f"(x7));

    float4 v0 = make_float4(g0 - x0*S, g1 - x1*S, g2 - x2*S, g3 - x3*S);
    float4 v1 = make_float4(g4 - x4*S, g5 - x5*S, g6 - x6*S, g7 - x7*S);
    reinterpret_cast<float4*>(gi + base)[0] = v0;
    reinterpret_cast<float4*>(gi + base)[1] = v1;
}
