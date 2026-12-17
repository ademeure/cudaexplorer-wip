extern "C" __global__ void k(
    const float *grad_out, float *grad_in,
    unsigned int rows, unsigned int cols, unsigned int start,
    unsigned int length, unsigned int step, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_in = rows * cols;
    if (idx >= total_in) return;
    unsigned int row = idx / cols, c = idx % cols;
    if (axis == 0) {
        unsigned int rel = row - start;
        bool inside = row >= start && (rel % step) == 0 && (rel / step) < length;
        unsigned int src = (rel / step) * cols + c;
        grad_in[idx] = inside ? grad_out[src] : 0.0f;
    } else {
        unsigned int rel = c - start;
        bool inside = c >= start && (rel % step) == 0 && (rel / step) < length;
        unsigned int src = row * length + (rel / step);
        grad_in[idx] = inside ? grad_out[src] : 0.0f;
    }
}
