extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int n,
    int offset, int dim1, int dim2
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int coord1 = offset >= 0 ? (int)i : (int)i - offset;
    int coord2 = offset >= 0 ? (int)i + offset : (int)i;
    int row = dim1 == 0 ? coord1 : coord2;
    int col = dim1 == 0 ? coord2 : coord1;
    output[i] = input[row * (int)cols + col];
}
