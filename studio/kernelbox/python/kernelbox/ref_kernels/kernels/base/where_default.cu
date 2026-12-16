extern "C" __global__ void k(
    const bool *cond, long *out0, long *out1,
    unsigned int rows, unsigned int cols, unsigned int total
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned int write = 0;
    for (unsigned int i = 0; i < total; ++i) {
        if (!cond[i]) continue;
        out0[write] = (long)(i / cols);
        out1[write] = (long)(i % cols);
        ++write;
    }
}
