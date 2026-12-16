
extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    // Register-resident softmax. Each thread owns `cpt = cols / blockDim.x`
    // elements (≤ MAX_ELEMS) via a strided layout (`ri[k*bdim + tid]`).
    // The strided pattern gives warp-coalesced loads regardless of `cpt`
    // and lets the row be read once and written once (2-pass DRAM).
    //
    // Launch contract:  blockDim.x × cpt == cols, cpt ≤ MAX_ELEMS,
    //                   cols % blockDim.x == 0 (enforced by `_softmax_block`).
    __shared__ float sm[32], ss[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    int cpt = cols / bdim;   // runtime ∈ [1, MAX_ELEMS]
    float reg[MAX_ELEMS];

    // ── Load (predicated unroll) + per-thread max ──
    float pt_m;
    asm("mov.b32 %0, 0xff800000;" : "=f"(pt_m));
    #pragma unroll MAX_ELEMS
    for (int k = 0; k < MAX_ELEMS; k++) {
        if (k < cpt) {
            reg[k] = ri[k * bdim + tid];
            asm("max.f32 %0, %0, %1;" : "+f"(pt_m) : "f"(reg[k]));
        }
    }

    // ── Block max reduce → M ──
    unsigned int lane = tid & 31, warp = tid >> 5, nw = bdim >> 5;
    WARP_RED_MAX(pt_m);
    float M;
    if (nw > 1) {
        if (lane == 0) sm[warp] = pt_m;
        __syncthreads();
        if (warp == 0) {
            float v;
            asm("mov.b32 %0, 0xff800000;" : "=f"(v));
            if (lane < nw) v = sm[lane];
            WARP_RED_MAX(v);
            if (lane == 0) sm[0] = v;
        }
        __syncthreads();
        M = sm[0];
    } else {
        M = pt_m;
    }

    // ── Per-thread sum in M-frame; reg[] ← exp values ──
    float pt_s = 0.0f;
    #pragma unroll MAX_ELEMS
    for (int k = 0; k < MAX_ELEMS; k++) {
        if (k < cpt) {
            float d, e;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(reg[k]), "f"(M));
            asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(d));
            asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(d));
            reg[k] = e;
            asm("add.rn.f32 %0, %0, %1;" : "+f"(pt_s) : "f"(e));
        }
    }

    // ── Block sum reduce → S → inv ──
    WARP_RED_SUM(pt_s);
    float S;
    if (nw > 1) {
        if (lane == 0) ss[warp] = pt_s;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nw) ? ss[lane] : 0.0f;
            WARP_RED_SUM(v);
            if (lane == 0) ss[0] = v;
        }
        __syncthreads();
        S = ss[0];
    } else {
        S = pt_s;
    }
    float inv;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(S));

    // ── Scale and store ──
    #pragma unroll MAX_ELEMS
    for (int k = 0; k < MAX_ELEMS; k++) {
        if (k < cpt) {
            float y;
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(reg[k]), "f"(inv));
            ro[k * bdim + tid] = y;
        }
    }
}
