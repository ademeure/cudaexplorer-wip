// TUTORIAL: crash_hang_debug. Crashes and hangs: a histogram and a grid-wide variance.
// Find where expert_counts faults on the padding id -1 and where tensor_variance hangs.
// Start at chapter 1. When you are done, "Restore original" under the header undoes your edits.
// 1 look 2 crash 3 trace 4 fix 5 hang 6 waits 7 spin 8 fix hang 9 limits

#define NUM_EXPERTS 64

// A padding slot holds -1, the id that faults in chapter 2.
extern "C" __global__ void expert_counts(const int* __restrict__ expert_ids,
                                         unsigned* __restrict__ counts,
                                         int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned e = expert_ids[i];
    atomicAdd(&counts[e], 1u);
}

// The CTA's sum, returned to every thread.
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    __syncthreads();                         // red may still be in use
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    v = red[threadIdx.x & 7];                // the 8 warp sums
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    return v;
}

// bar[0] counts arrivals and bar[1] the barriers passed.
__device__ void grid_barrier(unsigned* bar) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* passed = bar + 1;
        const unsigned now = *passed;
        __threadfence();
        if (atomicAdd(&bar[0], 1u) == gridDim.x - 1) {
            atomicExch(&bar[0], 0u);         // the last CTA in releases the rest
            __threadfence();
            atomicAdd(&bar[1], 1u);
        } else {
            while (*passed == now) { }       // spin until the last arrives
        }
        __threadfence();
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(256)
tensor_variance(const float* __restrict__ x, float* partial, unsigned* bar,
                float* __restrict__ stats, int n) {
    __shared__ float red[8];
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    // Pass 1. Grid-stride loops, so chapter 8's smaller grid still covers n.
    float s = 0.f;
    for (int i = first; i < n; i += stride) s += x[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) partial[blockIdx.x] = s;
    grid_barrier(bar);

    // The same order in every CTA, so all get the same mean.
    float t = 0.f;
    for (int c = threadIdx.x; c < gridDim.x; c += blockDim.x)
        t += partial[c];
    const float mean = block_sum(t, red) / n;

    // Pass 2
    float q = 0.f;
    for (int i = first; i < n; i += stride) {
        const float d = x[i] - mean;
        q = fmaf(d, d, q);
    }
    q = block_sum(q, red);
    if (threadIdx.x == 0) partial[gridDim.x + blockIdx.x] = q;
    grid_barrier(bar);

    if (blockIdx.x == 0) {
        float u = 0.f;
        for (int c = threadIdx.x; c < gridDim.x; c += blockDim.x)
            u += partial[gridDim.x + c];
        u = block_sum(u, red);
        if (threadIdx.x == 0) {
            stats[0] = mean;
            stats[1] = u / n;
        }
    }
}

/* Chapter 1. Look first

   1a. In expert_counts, hover expert_ids[i]: the LDG loads the id. Hover counts[e]: its row is
       IMAD.WIDE.U32, so the id -1 is read as 4294967295 and the address lands 16 GiB past counts.
   1b. Hover atomicAdd. Its REDG (RED on sm_75 to sm_89) uses that address, so it is where the
       fault happens.
   1c. Click expert_counts in the header's path and pick tensor_variance. In Execution > Plan the
       grid is "ceil_div(n, 4096)", 2048 CTAs of 256 threads. Chapter 6 needs that number.
*/

/* Chapter 2. The crash [GPU]

   2a. Switch back to expert_counts. In Execution > Overview, press run. The verdict line reads
       run failed with CUDA_ERROR_ILLEGAL_ADDRESS (700), and names no thread and no address.
   2b. Press "debug the fault". The same launch runs again under compute-sanitizer, which names
       the access, its thread, block and address, and the SASS row: the REDG of 1b.
*/

/* Chapter 3. Where the warps stopped: the SASS trace's crash mode [GPU]

   3a. Open Settings (the gear, or Ctrl+,) and choose Traces under Run & results. In its SASS trace
       section set Capture mode to "crash: read even if the kernel faults or hangs", Block to 0
       and Warp in block to 4. The first padding id sits in slot 133, lane 5 of warp 4.
   3b. Open the SASS trace tab of the Execution pane (the "…" at the end of its tab row) and press
       Capture SASS trace. A ⊘ line says "the kernel faulted: CUDA_ERROR_ILLEGAL_ADDRESS".
   3c. On the LDG row, lane 5 loaded 4294967295. On the IMAD.WIDE.U32 row its high word is 4 more
       than the other lanes', so its address is 16 GiB past theirs.
*/

/* Chapter 4. Fix the crash [GPU]

   4a. Add this line just above the atomicAdd, then build with Ctrl+Enter (Cmd+Enter on a Mac):

           if (e >= NUM_EXPERTS) return;

       One unsigned compare, ISETP.GT.U32 against 0x3f, catches -1 and any id past the last.
   4b. Press run: PASS vs expected, with max |Δ| 0. Keep the fix, because chapter 7's CUDA trace
       runs every kernel in this file.
*/

/* Chapter 5. The hang [GPU]

   Pick tensor_variance in the header's path and press run. The verdict reads WorkerTimeoutError:
   Kernel execution timed out after 2.0s, the plan's timeout. The GPU starts only the CTAs that fit
   at once, and the rest as running ones exit. The started CTAs wait in grid_barrier for CTAs that
   cannot start, so none ever exits.
*/

/* Chapter 6. Who waits for whom: the Warp timeline's hang mode [GPU]

   6a. Open Execution > Warp timeline, open Capture settings and choose Hang. With Waits on
       "Every wait", press Check capture plan (no GPU needed): the records of 16,384 warps are
       too big to read back. Set Waits to "Barriers only" and check again.
   6b. Press Capture Warp timeline. The headline reads DEADLOCK, and the WARPS row counts the warps
       that are stuck and the warps that never started.
   6c. Click the card's HANG row. The SASS pane jumps to the BAR.SYNC that opens grid_barrier.
*/

/* Chapter 7. The line it spins on: the CUDA trace [GPU]

   7a. In Execution > Overview, press CUDA trace. The trace survives the hang.
   7b. The red ⊘ livelock badge (⊘ live… when short of room) names the while loop in grid_barrier.
       Click it: the SASS pane jumps to an LDG.E.STRONG.SYS, a YIELD, a compare and a branch back.
   7c. Maximise the Execution pane (the square button at its top right) and scroll to the end.
       Lane 0 reads *passed, now and *passed == now as 0, 0 and true, over and over, until
       "trace ends here — warp spinning at *passed". The other 31 lanes wait at the
       __syncthreads below.
*/

/* Chapter 8. Fix the hang with a cooperative launch [GPU]

   8a. In Execution > Plan, add cooperative = true under smem = 0, and press run. The verdict is
       CUDA_ERROR_COOPERATIVE_LAUNCH_TOO_LARGE (720), "Nothing ran": a refusal instead of a hang.
   8b. Change the grid line to grid = "num_sms" and press run: PASS vs expected. The loops stride
       by the whole grid, so only the launch was wrong. Press "Restore original" when you finish.
*/

/* Chapter 9. What these tools cannot see

   Without chapter 4's fix, an id of 64 would write one slot past counts. That usually does
   not fault, [expected] may still pass, and compute-sanitizer can miss it too, because a run's
   buffers share one allocation. A canary catches it: a longer counts whose last slots must keep a
   known value.
   A kernel slower than its watchdog looks like a livelock, and a longer timeout tells them apart.
*/
