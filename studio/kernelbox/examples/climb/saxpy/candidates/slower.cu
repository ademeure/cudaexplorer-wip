// The baseline's loop with a quarter of its threads: 64 per SM. Even
// fewer bytes in flight.
// climb-launch: grid = num_sms; block = 64
extern "C" __global__ void saxpy(const float* x, const float* y, float* out,
                                 float a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += gridDim.x * blockDim.x)
        out[i] = a * x[i] + y[i];
}
