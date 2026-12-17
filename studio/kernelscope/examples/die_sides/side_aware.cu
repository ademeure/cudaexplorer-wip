// A kernel that knows which die side it is on, and reads the near buffer.
//
// The plan pins one buffer to each side and hands the kernel the measured
// SM -> side map. Each block reads its own %smid, looks its side up, and
// streams from the buffer that is LOCAL to it. On a B200 or B300 every
// block is then reading near memory; the same kernel given a fixed buffer
// has half its blocks reading across the die.
//
// That is the whole point of the feature: the placement and the map are
// stated in the plan, and the kernel is ordinary CUDA.

extern "C" __global__ void side_local_sum(const float* __restrict__ side0,
                                          const float* __restrict__ side1,
                                          const unsigned char* __restrict__ sm_side,
                                          float* __restrict__ out,
                                          unsigned int n) {
    unsigned int smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));

    // 0xFF is the map's "not an SM on this chip" sentinel: bit 7 set with
    // rank 127, a combination no real SM has. Reading it means the map was
    // never measured for this chip, so say so loudly instead of picking a
    // side at random.
    unsigned char e = sm_side[smid];
    if (e == 0xFF) {
        if (threadIdx.x == 0) out[blockIdx.x] = -1.0f;   // detectable
        return;
    }

    const float* near = (e >> 7) ? side1 : side0;

    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (unsigned int k = i; k < n; k += stride) acc += near[k];
    if (i < n) out[i] = acc;
}
