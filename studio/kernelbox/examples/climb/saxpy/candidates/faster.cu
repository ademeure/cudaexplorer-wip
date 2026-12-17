// Two float4 per thread (32 bytes of each input in flight), evict-first
// hints, and a scalar tail for n % 8.
// climb-launch: grid = cdiv(n, 128 * 8); block = 128
extern "C" __global__ void saxpy(const float* __restrict__ x,
                                 const float* __restrict__ y,
                                 float* __restrict__ out, float a, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int i = t * 8;
    if (i + 8 <= n) {
        float4 x0 = __ldcs(reinterpret_cast<const float4*>(x + i));
        float4 x1 = __ldcs(reinterpret_cast<const float4*>(x + i + 4));
        float4 y0 = __ldcs(reinterpret_cast<const float4*>(y + i));
        float4 y1 = __ldcs(reinterpret_cast<const float4*>(y + i + 4));
        float4 o0 = make_float4(a * x0.x + y0.x, a * x0.y + y0.y,
                                a * x0.z + y0.z, a * x0.w + y0.w);
        float4 o1 = make_float4(a * x1.x + y1.x, a * x1.y + y1.y,
                                a * x1.z + y1.z, a * x1.w + y1.w);
        __stcs(reinterpret_cast<float4*>(out + i), o0);
        __stcs(reinterpret_cast<float4*>(out + i + 4), o1);
    } else {
        for (; i < n; ++i)
            out[i] = a * x[i] + y[i];
    }
}
