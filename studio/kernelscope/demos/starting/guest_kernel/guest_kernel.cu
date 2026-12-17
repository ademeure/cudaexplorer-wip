// This is an example kernel you can modify and compile for yourself.
// Registered users can also run their kernels on the server's GPU for free
// and use advanced profiling tools!
//
// saxpy computes y[i] = a * x[i] + y[i] for every i < n.
// - Each line is split into sub-expressions. Click one to highlight its own
//   SASS, the GPU's assembly, in the SASS pane.
// - Edit the code and press Build to see how its SASS changes.
// - The Execution pane shows results that were recorded on a real GPU.
__global__ void saxpy(int n, float a, const float* x, float* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // A __sass__ block is SASS you write by hand. The "?" in this pane's
    // header documents its syntax, and the ISA Atlas pane documents each
    // instruction. The block's in() and inout() bind C++ values to registers,
    // and here they generate the loads of x[i] and y[i] and the store to y[i].
    __sass__(in(i), in(n), in(a),
             in(input = x[i < n ? i : 0]), inout(output = y[i < n ? i : 0])) {
        ISETP.GE.AND VP_past_n, PT, $i, $n, PT
        @VP_past_n EXIT
        FMUL V_ax, $a, $input
        FADD $output, $output, V_ax
        //FFMA $output, $a, $input, $output
    } else {
        // The reference: the block's results are checked against this code.
        // It compiles to one FFMA, which rounds once, while FMUL then FADD
        // round twice, so the results differ slightly, within the run's 1e-5
        // tolerance. Try the commented FFMA in their place, then press Build.
        if (i < n) {
            y[i] = a * x[i] + y[i];
        }
    }
}
