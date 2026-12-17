// bench.py's output sampler. A target shape whose outputs are too big to
// bring back is checked on a sample: after the task's kernel, this kernel
// copies `n` chunks of SAMPLE_CHUNK bytes, at the byte offsets bench.py
// chose at random for this run, from the output into a small buffer that
// comes back. One CTA per chunk, one byte per thread.
#define SAMPLE_CHUNK 256

extern "C" __global__ void __launch_bounds__(SAMPLE_CHUNK)
bench_sample(const unsigned char* __restrict__ src, unsigned char* __restrict__ dst,
             const unsigned long long* __restrict__ offs, int n) {
    const int c = blockIdx.x;
    if (c >= n) return;
    dst[(size_t)c * SAMPLE_CHUNK + threadIdx.x] = src[offs[c] + threadIdx.x];
}
