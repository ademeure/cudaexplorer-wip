extern "C" __global__ void k(
    const float *input, float *output, unsigned int n, unsigned int limit
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    unsigned int stop = n < limit ? n : limit;
    unsigned int count = 0;
    for (unsigned int i = 0; i < stop; ++i) {
        if (input[i] > 0.0f) {
            output[count] = (float)i;
            count++;
        }
    }
}
