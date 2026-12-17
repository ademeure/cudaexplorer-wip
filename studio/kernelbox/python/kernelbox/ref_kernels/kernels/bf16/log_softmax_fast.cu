
#ifndef COLS
#define COLS 256
#endif
#ifndef BDIM
#define BDIM 32
#endif
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols) {
    (void)cols;
    __shared__ float sm[32], ss[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * COLS;
    __nv_bfloat16 *ro = output + row * COLS;

    unsigned int base = tid * 8u;
    unsigned int p0, p1, p2, p3;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3)
                 : "l"(ri + base));
    __nv_bfloat162 pp0 = *(__nv_bfloat162*)&p0;
    __nv_bfloat162 pp1 = *(__nv_bfloat162*)&p1;
    __nv_bfloat162 pp2 = *(__nv_bfloat162*)&p2;
    __nv_bfloat162 pp3 = *(__nv_bfloat162*)&p3;
    float r0 = __low2float(pp0), r1 = __high2float(pp0);
    float r2 = __low2float(pp1), r3 = __high2float(pp1);
    float r4 = __low2float(pp2), r5 = __high2float(pp2);
    float r6 = __low2float(pp3), r7 = __high2float(pp3);
    float m = r0;
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r1));
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r2));
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r3));
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r4));
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r5));
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r6));
    asm("max.f32 %0, %0, %1;" : "+f"(m) : "f"(r7));

    unsigned int lane = tid & 31u, warp = tid >> 5u, nw = BDIM >> 5u;
    MAX_WARP_REDUCE(m);
    float M;
    if (nw > 1u) {
        if (lane == 0u) sm[warp] = m;
        __syncthreads();
        if (warp == 0u) {
            float v;
            asm("mov.b32 %0, 0xff800000;" : "=f"(v));
            if (lane < nw) v = sm[lane];
            MAX_WARP_REDUCE(v);
            if (lane == 0u) sm[0] = v;
        }
        __syncthreads();
        M = sm[0];
    } else {
        M = m;
    }

    float d0 = (r0 - M), d1 = (r1 - M), d2 = (r2 - M), d3 = (r3 - M);
    float d4 = (r4 - M), d5 = (r5 - M), d6 = (r6 - M), d7 = (r7 - M);
    float e0, e1, e2, e3, e4, e5, e6, e7;
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d0));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d1));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d2));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d3));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d4));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d5));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d6));
    asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d7));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(d0));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(d1));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e2) : "f"(d2));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e3) : "f"(d3));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e4) : "f"(d4));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e5) : "f"(d5));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e6) : "f"(d6));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e7) : "f"(d7));
    float s = e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7;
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
    float lg;
    asm("lg2.approx.f32 %0, %1;" : "=f"(lg) : "f"(S));
    asm("mul.f32 %0, %0, 0f3F317218;" : "+f"(lg));

    __nv_bfloat162 q0 = __floats2bfloat162_rn((r0 - M) - lg, (r1 - M) - lg);
    __nv_bfloat162 q1 = __floats2bfloat162_rn((r2 - M) - lg, (r3 - M) - lg);
    __nv_bfloat162 q2 = __floats2bfloat162_rn((r4 - M) - lg, (r5 - M) - lg);
    __nv_bfloat162 q3 = __floats2bfloat162_rn((r6 - M) - lg, (r7 - M) - lg);
    unsigned int o0 = *(unsigned int*)&q0, o1 = *(unsigned int*)&q1;
    unsigned int o2 = *(unsigned int*)&q2, o3 = *(unsigned int*)&q3;
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ro + base), "r"(o0), "r"(o1), "r"(o2), "r"(o3));
}
