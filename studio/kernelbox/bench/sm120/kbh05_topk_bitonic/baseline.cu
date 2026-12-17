// kbh05_topk_bitonic baseline: top-k over the last dim of x[B, N] (f32),
// values sorted descending (f32) and their indices (i64).
//
// One CTA of 1024 threads per row, three steps, every read from global
// memory (the row stays in L2 after the first pass):
//   1. radix select: four 8-bit passes over the row's order-preserving
//      keys find the k-th largest key K* and how many elements equal to it
//      the answer needs;
//   2. collect: every key above K* goes to shared memory (atomic slots: the
//      set is fixed, its order is sorted out in step 3); then the elements
//      equal to K*, lowest index first, through an ordered block scan, so a
//      second launch picks the same tied elements;
//   3. rank sort: candidate i's rank is the number of candidates with a
//      larger key, or the same key and a lower index.
// The row loops are unrolled 8 deep, so a thread has 8 loads in flight:
// at B = 1 one SM's load latency is the time. k <= 64.

#include <stdint.h>

#define NT 1024
#define KMAX 64

__device__ __forceinline__ unsigned key_of(float v)
{
    unsigned b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

extern "C" __global__ void __launch_bounds__(NT)
kbh05_topk_bitonic(const float* __restrict__ x, float* __restrict__ vals,
                   long long* __restrict__ idx, int batch, int n, int k)
{
    __shared__ unsigned hist[256];
    __shared__ unsigned suf[257];
    __shared__ unsigned wsum[NT / 32];
    __shared__ unsigned ckey[KMAX];
    __shared__ int cidx[KMAX];
    __shared__ unsigned s_digit, s_cnt, s_taken;

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    if (row >= batch || k < 1 || k > KMAX || k > n)
        return;
    const float* xr = x + (size_t)row * n;

    // 1. radix select, most significant byte first
    unsigned prefix = 0, mask = 0, remaining = (unsigned)k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (t < 256)
            hist[t] = 0;
        __syncthreads();
#pragma unroll 8
        for (int i = t; i < n; i += NT) {
            unsigned key = key_of(xr[i]);
            if ((key & mask) == prefix)
                atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        // suffix sums: suf[b] = hist[b] + ... + hist[255]; thread t owns
        // bin 255 - t, so an inclusive scan over t is the suffix sum
        if (t < 256) {
            unsigned v = hist[255 - t];
            for (int o = 1; o < 32; o <<= 1) {
                unsigned u = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o)
                    v += u;
            }
            if (lane == 31)
                wsum[warp] = v;
            __syncwarp();
            suf[255 - t] = v;
        }
        __syncthreads();
        if (t < 256) {
            unsigned add = 0;
            for (int w = 0; w < warp; ++w)
                add += wsum[w];
            suf[255 - t] += add;
        }
        if (t == 0)
            suf[256] = 0;
        __syncthreads();
        if (t < 256) {
            if (suf[t] >= remaining && suf[t + 1] < remaining)
                s_digit = (unsigned)t;
        }
        __syncthreads();
        unsigned d = s_digit;
        remaining -= suf[d + 1];
        prefix |= d << shift;
        mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned kstar = prefix;
    const unsigned need = remaining;              // >= 1 elements equal to K*
    const unsigned greater = (unsigned)k - need;  // elements above K*

    // 2a. every key above K*
    if (t == 0) {
        s_cnt = 0;
        s_taken = 0;
    }
    __syncthreads();
#pragma unroll 8
    for (int i = t; i < n; i += NT) {
        unsigned key = key_of(xr[i]);
        if (key > kstar) {
            unsigned slot = atomicAdd(&s_cnt, 1u);
            ckey[slot] = key;
            cidx[slot] = i;
        }
    }
    __syncthreads();
    // 2b. the elements equal to K*, lowest index first
    for (int base = 0; base < n; base += NT) {
        int i = base + t;
        bool eq = i < n && key_of(xr[i]) == kstar;
        unsigned bal = __ballot_sync(0xffffffffu, eq);
        if (lane == 0)
            wsum[warp] = __popc(bal);
        __syncthreads();
        unsigned before = s_taken + __popc(bal & ((1u << lane) - 1u));
        for (int w = 0; w < warp; ++w)
            before += wsum[w];
        if (eq && before < need) {
            ckey[greater + before] = kstar;
            cidx[greater + before] = i;
        }
        __syncthreads();
        if (t == 0) {
            unsigned tot = 0;
            for (int w = 0; w < NT / 32; ++w)
                tot += wsum[w];
            s_taken += tot;
        }
        __syncthreads();
        if (s_taken >= need)
            break;
    }

    // 3. rank sort: larger key first, then lower index
    if (t < k) {
        unsigned mk = ckey[t];
        int mi = cidx[t];
        int rank = 0;
        for (int j = 0; j < k; ++j) {
            unsigned ok = ckey[j];
            int oi = cidx[j];
            rank += (ok > mk) || (ok == mk && oi < mi);
        }
        vals[(size_t)row * k + rank] = xr[mi];
        idx[(size_t)row * k + rank] = (long long)mi;
    }
}
