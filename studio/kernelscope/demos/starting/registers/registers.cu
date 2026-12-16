// Compare the register map with the SASS pane. The two products use
// opposite banks. The four outputs share one aligned group of registers.
extern "C" __global__ void mix_pairs(const float4* input, float4* output, float k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 p = input[i];
    float4 q;
    __sass__(in(p), in(k), out(q)) {
        .mark products
        FMUL.FTZ E0, $k.reuse, $p.0
        FMUL.FTZ O0, !k, $p.2
        .mark butterfly
        FADD.FTZ Q0.x, E0,  $p.1
        FADD.FTZ Q0.y, E0, -$p.1
        FADD.FTZ Q0.z, O0,  $p.3
        FADD.FTZ Q0.w, O0, -$p.3
        MOV $q.0, Q0.x
        MOV $q.1, Q0.y
        MOV $q.2, Q0.z
        MOV $q.3, Q0.w
    } else {
        float x = __fmul_rn(k, p.x);
        float z = __fmul_rn(k, p.z);
        q = make_float4(x + p.y, x - p.y, z + p.w, z - p.w);
    }
    output[i] = q;
}

// Try V0 and V1 in place of E0 and O0. Does the allocator pick the same
// registers? The ! on k is a checked promise that it has no later use.
