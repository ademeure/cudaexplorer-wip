// The benchmark's byte checks on the GPU, for kernelbox._bytes_check: the byte fingerprint of
// kernelbox._run_bench._bytes_fingerprint and the probe-row gather of _run_bench._probe_rows.
// kernelbox/_fatbins.py builds this file into bytes_check.fatbin, the generated file KernelBox
// loads: machine code (SASS) for each architecture it names and no PTX, so no driver ever compiles
// these kernels at their first use. Never edit the fatbin; change this file and run the producer.

typedef unsigned long long u64;

// _run_bench._fp_coefs' coefficient of byte position p: splitmix64(p + key) | 1, where add is the
// splitmix increment plus the process's key, in the same wrapping 64-bit arithmetic.
__device__ __forceinline__ u64 coef(u64 p, u64 add, u64 mul1, u64 mul2)
{
    u64 z = p + add;
    z = (z ^ (z >> 30)) * mul1;
    z = (z ^ (z >> 27)) * mul2;
    return (z ^ (z >> 31)) | 1ull;
}

// One byte's term of the fingerprint: its value times its coefficient within its chunk of 2^shift
// bytes times its chunk's factor, the coefficient of position 2^shift + its chunk's index.
__device__ __forceinline__ u64 term(u64 byte, u64 q, u64 add, u64 mul1, u64 mul2, u64 shift)
{
    const u64 mask = (1ull << shift) - 1;
    return byte * coef(q & mask, add, mul1, mul2) * coef((1ull << shift) + (q >> shift), add, mul1, mul2);
}

// The fingerprint of the n bytes at b: the sum of every byte's term mod 2^64, which is
// _bytes_fingerprint's sum of each chunk's sum times that chunk's factor. Each thread reads whole
// 16-byte words from the first 16-byte boundary on, and thread 0 of block 0 adds the bytes before
// that boundary and after the last whole word. Block x writes its part of the sum to partials[x],
// and the caller adds the gridDim.x parts mod 2^64, so the result does not depend on the order of
// the additions. blockDim.x must be a multiple of 32 and at most 1024.
extern "C" __global__ void bytes_fingerprint(const unsigned char *b, u64 n, u64 add, u64 mul1,
                                             u64 mul2, u64 shift, u64 *partials)
{
    u64 head = (16 - ((u64)b & 15)) & 15;
    if (head > n)
        head = n;
    const u64 words = (n - head) >> 4, tail = head + (words << 4);
    const uint4 *w16 = reinterpret_cast<const uint4 *>(b + head);
    u64 acc = 0;
    for (u64 k = blockIdx.x * (u64)blockDim.x + threadIdx.x; k < words; k += (u64)gridDim.x * blockDim.x) {
        const uint4 w = w16[k];
        const unsigned lanes[4] = {w.x, w.y, w.z, w.w};
        const u64 p = head + (k << 4);
        if ((p >> shift) == ((p + 15) >> shift)) {
            // the word lies in one chunk: its bytes share one chunk factor
            const u64 mask = (1ull << shift) - 1;
            u64 s = 0;
            #pragma unroll
            for (int t = 0; t < 16; ++t)
                s += (u64)((lanes[t >> 2] >> (8 * (t & 3))) & 255u) * coef((p + t) & mask, add, mul1, mul2);
            acc += s * coef((1ull << shift) + (p >> shift), add, mul1, mul2);
        } else {
            #pragma unroll
            for (int t = 0; t < 16; ++t)
                acc += term((lanes[t >> 2] >> (8 * (t & 3))) & 255u, p + t, add, mul1, mul2, shift);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (u64 q = 0; q < head; ++q)
            acc += term(b[q], q, add, mul1, mul2, shift);
        for (u64 q = tail; q < n; ++q)
            acc += term(b[q], q, add, mul1, mul2, shift);
    }
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ u64 warp_sums[32];
    if ((threadIdx.x & 31) == 0)
        warp_sums[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        u64 s = 0;
        for (unsigned i = 0; i < blockDim.x / 32; ++i)
            s += warp_sums[i];
        partials[blockIdx.x] = s;
    }
}

// The k rows of es bytes at out: row r is element idx[r]'s es bytes in the buffer of nelem elements
// at b, as index_select(0, idx) of the buffer viewed as rows of es bytes gives them. An index that is
// negative or not below nelem reads nothing and sets *bad to 1, and the caller raises as
// index_select would; *bad must be 0 before the launch.
extern "C" __global__ void gather_rows(const unsigned char *b, u64 es, u64 nelem, const long long *idx,
                                       u64 k, unsigned char *out, unsigned *bad)
{
    for (u64 t = blockIdx.x * (u64)blockDim.x + threadIdx.x; t < k * es; t += (u64)gridDim.x * blockDim.x) {
        const u64 r = t / es;
        const long long i = idx[r];
        if (i < 0 || (u64)i >= nelem)
            *bad = 1u;
        else
            out[t] = b[(u64)i * es + (t - r * es)];
    }
}
