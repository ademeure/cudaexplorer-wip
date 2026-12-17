// TUTORIAL: bug_hunt. Two kernels that are broken on purpose.
//
// A crash gives you "CUDA error 700" (an illegal address) and nothing else,
// and a hang gives you nothing at all. histogram_crash writes far past the
// end of its array, and flag_hang deadlocks its own thread block. Every pane
// already holds a capture recorded on a real GPU, so no step needs a GPU. The
// MCP call for each step, with what each recording found, is in help
// {topic: "tutorials", name: "bug_hunt"}.
//
// Steps:
//   1. histogram_crash: where each warp stopped, and the bad address
//   2. flag_hang: the wait each warp never left
//   3. Try it: find the faulting thread, then fix both bugs

#define BINS 64

// ==== Step 1. histogram_crash, an illegal address ===========================
// Each thread counts its input in one of 64 bins of width 1/16, with bin 32 at
// zero. The bin is unsigned, so an input at -2.0625 and below wraps to a bin
// near 2^32, and the atomic add lands 16 GiB past the histogram and faults.
// An input of 2 or more overruns by a few bins and corrupts memory silently.
// The plan runs one CTA of 8 warps on 256 normal random inputs.
// 1a. The SASS trace's headline starts CRASH (CUDA_ERROR_ILLEGAL_ADDRESS). It
//     names warp 0's last write, the IMAD.WIDE that forms the address, and
//     then the REDG after it as "the fault if this warp faulted". A fault
//     stops every warp at once and the error names none, so this crash-mode
//     trace shows where each warp was but not which one faulted.
// 1b. Pick warps 1, 2 and 6 in the warp selector and read R5, the address's
//     high word, on the IMAD.WIDE.U32 row. Two lanes in each hold 4 more than
//     the rest, and one step is 4 GiB, so their addresses are 16 GiB too far
//     and only those warps can have faulted. In warp 0 every lane's R5 is the
//     same.
extern "C" __global__ void histogram_crash(const float* __restrict__ x,
                                           unsigned int* __restrict__ hist) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // BUG: no clamp, so x < -2 makes the unsigned bin a number near 2^32.
    unsigned int bin = (unsigned int)(int)(x[i] * 16.0f) + BINS / 2;
    atomicAdd(&hist[bin], 1u);
}

// ==== Step 2. flag_hang, a deadlock =========================================
// Warp 0 spins until warp 7 sets a shared flag, but warp 7 sets it only after
// the second __syncthreads, which warp 0 never reaches. The plan runs one CTA
// of 256 threads, and only under a capture that expects a hang.
// 2a. The Warp Timeline's headline is DEADLOCK+LIVELOCK. Seven warps wait at
//     the BAR.SYNC for warp 0 (the deadlock), and warp 0 keeps rereading the
//     flag (the livelock). Hang mode stores each clock stamp as it is taken,
//     so the stamps survive the watchdog that stops the kernel.
// 2b. The CUDA trace of warp 0 gives the verdict livelock, with its threads
//     stuck on `flag == 0`, which names the buggy source line itself.
// 2c. The SASS trace's headline is HANG past the watchdog, with one warp
//     moving and seven stuck. Warp 0 last wrote with the LDS that reads the
//     flag, and the seven others have the BAR.SYNC as their next row.
extern "C" __global__ void flag_hang(int* __restrict__ out) {
    __shared__ volatile int flag;
    const int warp = threadIdx.x >> 5;
    if (threadIdx.x == 0) flag = 0;
    __syncthreads();
    if (warp == 0) {
        while (flag == 0) { }          // BUG: waits for warp 7...
    }
    __syncthreads();                   // ...which waits here for warp 0
    if (threadIdx.x == 224) flag = 1;  // warp 7 sets the flag too late
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = flag;
}

// ==== Step 3. Try it ========================================================
// These need a GPU, except building the fixed copy. The fixes go into a copy,
// so the recordings above stay as they are.
// - Run histogram_crash, and the faulted run offers "debug the fault" under
//   compute-sanitizer, which names the access, the thread and the address.
// - histogram_crash. The fix: clamp `bin` to 0..BINS-1, and compute it as a
//   signed int first, because the unsigned bin of an input below -2 would
//   clamp to bin 63. Under compute-sanitizer it then reports no error, and
//   every input lands in a bin.
// - flag_hang. The fix: set the flag before the second barrier, between the
//   two __syncthreads, because before the first it races with thread 0's
//   flag = 0. The kernel then returns at once with 1 in every slot of out.
// Next: mma_tile, a tensor-core matrix multiply.
