// float4 without a tail: the last n % 4 elements are never written.
// climb-launch: grid = cdiv(n / 4, 128); block = 128
extern "C" __global__ void saxpy(const float* __restrict__ x,
                                 const float* __restrict__ y,
                                 float* __restrict__ out, float a, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 4 <= n) {
        float4 xv = *reinterpret_cast<const float4*>(x + i);
        float4 yv = *reinterpret_cast<const float4*>(y + i);
        *reinterpret_cast<float4*>(out + i) =
            make_float4(a * xv.x + yv.x, a * xv.y + yv.y, a * xv.z + yv.z, a * xv.w + yv.w);
    }
}
