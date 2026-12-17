// ptx4.cu (x_alloc, artifact tc5x_alloc_4): PTX-level tcgen05.alloc behaviour, no inline SASS.
//  p_two   : 2 CTAs per SM contend for TMEM. Per CTA record (16 u32 at out[16*blockIdx.x]).
//  p_second: a second alloc in the same CTA (and alloc after relinquish).
//  p_cost  : PTX-level cost of the full alloc / relinquish / dealloc sequences and of the fences (clock around each).
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c) :: "memory"); return c; }
__device__ __forceinline__ unsigned smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ unsigned gt_lo() { unsigned g; asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(g) :: "memory"); return g; }
__device__ __forceinline__ void tm_alloc(unsigned* dst, unsigned n) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(dst)), "r"(n) : "memory"); }
__device__ __forceinline__ void tm_relinq() { asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void tm_dealloc(unsigned t, unsigned n) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(t), "r"(n) : "memory"); }
__device__ __forceinline__ void vst(unsigned* p, unsigned v) { asm volatile("st.volatile.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }

// prm: [0] ncols  [1] hold cycles (after alloc, before dealloc)  [2] relinquish (0/1)  [3] use_alloc (0 => no alloc at all)
extern "C" __global__ void __launch_bounds__(128, 2)
p_two(unsigned* __restrict__ out, const unsigned* __restrict__ prm)
{
    __shared__ unsigned tb;
    const unsigned t_start = clk(), g_start = gt_lo();
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned ncols = prm[0], hold = prm[1], relq = prm[2], use = prm[3];
    unsigned* O = out + 16 * blockIdx.x;
    unsigned ta0 = 0, ta1 = 0, td0 = 0, td1 = 0, th = 0, g1 = 0;
    if (warp == 0) {
        ta0 = clk();
        if (use) tm_alloc(&tb, ncols);
        ta1 = clk(); g1 = gt_lo();
        if (relq) tm_relinq();
        if (lane == 0) { vst(O + 0, smid()); vst(O + 1, t_start); vst(O + 2, ta0); vst(O + 3, ta1); }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned t = tb;
    if (warp == 0) {
        while ((th = clk()) - ta1 < hold) { }
        td0 = clk();
        if (use) tm_dealloc(t, ncols);
        td1 = clk();
        if (lane == 0) { vst(O + 4, td0); vst(O + 5, td1); vst(O + 6, use ? t : 0xffffffffu); vst(O + 7, g_start); vst(O + 8, g1);
                         vst(O + 9, gt_lo()); vst(O + 15, 0x600d); }
    }
}

// prm: [0] n1  [1] n2  [2] mode: 0 = alloc n1, alloc n2, dealloc both; 1 = alloc n1, relinquish, alloc n2;
//      2 = alloc n1, dealloc n1, alloc n2 (reuse)
extern "C" __global__ void __launch_bounds__(128, 1)
p_second(unsigned* __restrict__ out, const unsigned* __restrict__ prm)
{
    __shared__ unsigned tb[2];
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned n1 = prm[0], n2 = prm[1], mode = prm[2];
    unsigned* O = out + 16 * blockIdx.x;
    if (warp == 0) {
        const unsigned t0 = clk();
        tm_alloc(&tb[0], n1);
        const unsigned t1 = clk();
        __syncwarp();
        if (lane == 0) { vst(O + 0, smid()); vst(O + 1, t1 - t0); vst(O + 2, tb[0]); vst(O + 3, 1); }
        __threadfence_system();
        if (mode == 1) tm_relinq();
        if (mode == 2) tm_dealloc(tb[0], n1);
        const unsigned t2 = clk();
        tm_alloc(&tb[1], n2);
        const unsigned t3 = clk();
        __syncwarp();
        if (lane == 0) { vst(O + 4, t3 - t2); vst(O + 5, tb[1]); vst(O + 6, 2); }
        if (mode != 2) tm_dealloc(tb[0], n1);
        tm_dealloc(tb[1], n2);
        if (lane == 0) vst(O + 15, 0x600d);
    }
}

// PTX-level costs. prm: [0] ncols [1] reps. out row per CTA: 64 u32: per rep r (<6): 8 u32:
//  0 alloc  1 relinquish  2 fence::before  3 fence::after  4 empty asm (control)  5 dealloc  6 clk;clk  7 wait::ld alone
extern "C" __global__ void __launch_bounds__(128, 1)
p_cost(unsigned* __restrict__ out, const unsigned* __restrict__ prm)
{
    __shared__ unsigned tb;
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned ncols = prm[0], reps = prm[1];
    unsigned* O = out + 64 * blockIdx.x;
    if (warp != 0) return;
    #pragma unroll 1
    for (unsigned r = 0; r < reps; ++r) {
        unsigned a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p;
        a = clk(); tm_alloc(&tb, ncols); b = clk();
        __syncwarp();
        const unsigned t = tb;
        c = clk(); if (r == reps - 1) tm_relinq(); d = clk();
        e = clk(); asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); f = clk();
        g = clk(); asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); h = clk();
        i = clk(); asm volatile("" ::: "memory"); j = clk();
        k = clk(); tm_dealloc(t, ncols); l = clk();
        m = clk(); n = clk();
        o = clk(); asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); p = clk();
        if (lane == 0 && r < 6) {
            O[8 * r + 0] = b - a; O[8 * r + 1] = d - c; O[8 * r + 2] = f - e; O[8 * r + 3] = h - g;
            O[8 * r + 4] = j - i; O[8 * r + 5] = l - k; O[8 * r + 6] = n - m; O[8 * r + 7] = p - o;
        }
        if (lane == 0 && r == 0) { O[56] = t; O[63] = smid(); }
    }
}
