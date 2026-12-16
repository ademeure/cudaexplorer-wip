extern "C" __global__ void k(
    const float *grad_out, float *grad_in,
    unsigned int rows, unsigned int cols, unsigned int index,
    unsigned int axis
) {
    /* Per-output-cell algorithm: each thread computes ITS own
     * grad_in[idx]. Pre-fix the kernel did a zero-fill phase + a
     * conditional gradient-write phase separated by ``__syncthreads()``,
     * but ``__syncthreads`` is intra-block only — across blocks the
     * zero-fill and gradient-write would race when ``index * cols``
     * crossed a block boundary. The new form has each thread write
     * exactly once. (BUGS_CUDA_KERNELS Section 2.3 sibling pattern.) */
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_in = rows * cols;
    if (idx >= total_in) return;
    unsigned int row = idx / cols, c = idx % cols;
    grad_in[idx] = axis == 0
        ? ((row == index) ? grad_out[c] : 0.0f)
        : ((c == index) ? grad_out[row] : 0.0f);
}
