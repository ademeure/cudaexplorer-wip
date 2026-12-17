// saxpy baseline: out[i] = a * x[i] + y[i] in a persistent grid-stride
// loop, one 256-thread CTA per SM (task.toml [launch]). Correct and simple,
// and short of bytes in flight: 48 K threads with 8 bytes of loads each
// cannot cover GDDR7's latency at full bandwidth.
extern "C" __global__ void saxpy(const float* x, const float* y, float* out,
                                 float a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        out[i] = a * x[i] + y[i];
}
