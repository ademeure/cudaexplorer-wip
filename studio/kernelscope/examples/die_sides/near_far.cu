// Near vs far DRAM/L2 side, from a KernelScope plan.
//
// A two-die Blackwell GPU (B200/B300) has two memory sides. A buffer pinned
// to one side is fast for the SMs on that side and slow for the others. This
// kernel does nothing clever: it streams one big buffer and writes a checksum,
// so the only thing that varies between the runs below is WHERE the buffer
// physically lives — which the plan states, not the code.
//
// Run the three plans and compare their bench times:
//
//   near.toml    both buffers on side 0
//   far.toml     source on side 0, destination on side 1
//   stripe.toml  both spread across the sides
//
// Expected on a B300 (measured on a B300 SXM6, driver 595.71.05, with the
// equivalent kernelbox probe): a single-side stream runs at about 3.5 TB/s
// against about 6.3 TB/s striped — a ratio near 0.56. KernelScope refuses a run
// whose placement KernelBox cannot confirm from the driver's read-back, so if
// you get numbers at all, they mean something.

extern "C" __global__ void stream_sum(const float* __restrict__ src,
                                      float* __restrict__ dst,
                                      unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (unsigned int k = i; k < n; k += stride) acc += src[k];
    // one store per thread: the read is the measurement, the write keeps the
    // loop from being optimized away and gives the run something to compare
    if (i < n) dst[i] = acc;
}
