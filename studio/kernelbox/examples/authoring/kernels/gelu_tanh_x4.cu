// gelu_tanh_x4: vectorized tanh-approximation GELU, llm.c-style optimized.
//   - float4 loads/stores -> LDG.E.128 / STG.E.128 (4 elements per thread)
//   - #pragma unroll over the 4 lanes
//   - tanh via the exp2 identity instead of libdevice tanhf:
//       tanh(u) = 1 - 2/(exp(2u) + 1),  exp(2u) = exp2f(2u * log2(e))
//     exp2f maps to the hardware EX2 path, so this trades the last couple of
//     ulp (vs tanhf) for a shorter dependent chain — the "tiny bit less
//     accurate, faster" variant. The dominant error is still the tanh
//     APPROXIMATION itself (~4.7e-4 max abs vs exact erf GELU, peaking near
//     |x|~2); the exp2 trick only adds ulp-level noise on top of the
//     gelu_tanh scalar curve.
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x   [n]
//   float*       out [n]
//   unsigned     n   element count of out
//
// Launch: 1-D grid of ceil(n / (4*block.x)) blocks — each thread owns 4
// consecutive elements; a scalar in-kernel tail handles n % 4 != 0.
extern "C" __global__ void gelu_tanh_x4(const float* __restrict__ x,
                                        float* __restrict__ out, unsigned n) {
    const float K = 0.7978845608028654f;     // sqrt(2/pi)
    const float C = 0.044715f;
    const float L2E2 = 2.8853900817779268f;  // 2 * log2(e)
    unsigned i4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
    if (i4 + 3u < n) {
        float4 v4 = *reinterpret_cast<const float4*>(x + i4);
        float r[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = r[k];
            float u = K * fmaf(C * v, v * v, v);        // K*(v + C*v^3)
            float e = exp2f(u * L2E2);                  // exp(2u)
            float t = 1.0f - 2.0f / (e + 1.0f);         // tanh(u)
            r[k] = 0.5f * v * (1.0f + t);
        }
        *reinterpret_cast<float4*>(out + i4) =
            make_float4(r[0], r[1], r[2], r[3]);
    } else {
        for (unsigned i = i4; i < n; ++i) {             // scalar tail
            float v = x[i];
            float u = K * fmaf(C * v, v * v, v);
            float e = exp2f(u * L2E2);
            out[i] = 0.5f * v * (1.0f + (1.0f - 2.0f / (e + 1.0f)));
        }
    }
}
