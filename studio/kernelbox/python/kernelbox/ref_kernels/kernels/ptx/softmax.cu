extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    // Phase 1: row max (non-NaN-propagating, matches softmax semantics).
    float v;
    asm("mov.b32 %0, 0xff800000;" : "=f"(v));
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("max.f32 %0, %0, %1;" : "+f"(v) : "f"(x));
    }
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u;
            asm("max.f32 %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }
        __syncthreads();
    }
    float row_max = sdata[0];

    // Phase 2: exp(x - max) and local sum.
    __syncthreads();
    float lsum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x, d;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(x), "f"(row_max));
        float e = expf(d);  // libdevice
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + j), "f"(e));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(lsum) : "f"(e));
    }
    sdata[tid] = lsum; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }
        __syncthreads();
    }

    // Phase 3: normalize.
    float inv;
    asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(inv) : "f"(sdata[0]));
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float e, out;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(e) : "l"(ro + j));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(e), "f"(inv));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + j), "f"(out));
    }
}
