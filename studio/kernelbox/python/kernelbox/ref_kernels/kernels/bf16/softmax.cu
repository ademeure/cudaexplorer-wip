
extern "C" __global__ void k(const __nv_bfloat16 *input,
                              __nv_bfloat16 *output,
                              unsigned int rows, unsigned int cols) {
    // Block-per-row register-resident softmax.
    // Each thread holds `cpt = cols / blockDim.x` bf16 elements (f32 in
    // registers) across the max and sum reductions, so row is read once
    // and written once. Loads/stores use `ld/st.global.v4.b32` for 8 bf16
    // per instruction; threads within a warp stride by EPL=8 so each
    // warp's 32 lanes cover 256 contiguous bf16 per iteration (a fully
    // coalesced 512-byte transaction).
    __shared__ float sm[32], ss[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;

    int cpt = cols / bdim;          // runtime, multiple of EPL, ≤ MAX_ELEMS
    int niter = cpt / EPL;          // ≤ MAX_ELEMS/EPL = 4
    float reg[MAX_ELEMS];

    // ── Pass 1: vec load + per-thread max ──
    float pt_m;
    asm("mov.b32 %0, 0xff800000;" : "=f"(pt_m));
    #pragma unroll
    for (int it = 0; it < MAX_ELEMS / EPL; it++) {
        if (it < niter) {
            unsigned int base = (it * bdim + tid) * EPL;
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
                asm("max.f32 %0, %0, %1;" : "+f"(pt_m) : "f"(reg[it*8+k]));
            }
        }
    }

    // ── Block max reduce → M ──
    unsigned int lane = tid & 31, warp = tid >> 5, nw = bdim >> 5;
    MAX_WARP_REDUCE(pt_m);
    float M;
    if (nw > 1) {
        if (lane == 0) sm[warp] = pt_m;
        __syncthreads();
        if (warp == 0) {
            float v;
            asm("mov.b32 %0, 0xff800000;" : "=f"(v));
            if (lane < nw) v = sm[lane];
            MAX_WARP_REDUCE(v);
            if (lane == 0) sm[0] = v;
        }
        __syncthreads();
        M = sm[0];
    } else {
        M = pt_m;
    }

    // ── Exp in place + per-thread sum ──
    float pt_s = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_ELEMS / EPL; it++) {
        if (it < niter) {
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float d, e;
                asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(reg[it*8+k]), "f"(M));
                asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d));
                asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(d));
                reg[it*8+k] = e;
                asm("add.rn.f32 %0, %0, %1;" : "+f"(pt_s) : "f"(e));
            }
        }
    }

    // ── Block sum reduce → S → inv ──
    SUM_WARP_REDUCE(pt_s);
    float S;
    if (nw > 1) {
        if (lane == 0) ss[warp] = pt_s;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nw) ? ss[lane] : 0.0f;
            SUM_WARP_REDUCE(v);
            if (lane == 0) ss[0] = v;
        }
        __syncthreads();
        S = ss[0];
    } else {
        S = pt_s;
    }
    float inv;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(S));

    // ── Pass 2: scale, pack, vec-store ──
    #pragma unroll
    for (int it = 0; it < MAX_ELEMS / EPL; it++) {
        if (it < niter) {
            unsigned int base = (it * bdim + tid) * EPL;
            __nv_bfloat162 pp0 = __floats2bfloat162_rn(reg[it*8+0]*inv, reg[it*8+1]*inv);
            __nv_bfloat162 pp1 = __floats2bfloat162_rn(reg[it*8+2]*inv, reg[it*8+3]*inv);
            __nv_bfloat162 pp2 = __floats2bfloat162_rn(reg[it*8+4]*inv, reg[it*8+5]*inv);
            __nv_bfloat162 pp3 = __floats2bfloat162_rn(reg[it*8+6]*inv, reg[it*8+7]*inv);
            unsigned int q0 = *(unsigned int*)&pp0;
            unsigned int q1 = *(unsigned int*)&pp1;
            unsigned int q2 = *(unsigned int*)&pp2;
            unsigned int q3 = *(unsigned int*)&pp3;
            asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};"
                         :: "l"(ro + base), "r"(q0), "r"(q1), "r"(q2), "r"(q3));
        }
    }
}
