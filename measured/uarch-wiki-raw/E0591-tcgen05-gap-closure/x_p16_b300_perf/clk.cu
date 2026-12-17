// clk.cu (x_p16_b300_perf, CORE 6): in-kernel SM clock (%clock64) vs %globaltimer over >= 100 us windows,
// idle (thread 0 only polls globaltimer) or under a sustained tcgen05 MMA ladder (thread 0 issues nb MMAs, commit, wait, repeat).
// One CTA per SM (96 KiB dynamic smem). Per-CTA record: out[64*blockIdx.x + ...]:
//  [0] smid [1] nmma lo [2] nmma hi [3] mode [4..7] c0 lo/hi, g0 lo/hi
//  [8 + 4w ..] window w end: clock lo/hi, globaltimer lo/hi (w < nwin <= 13)
//  [60] D lane0 col0 (f32 bits)  [61] D lane 0 col N-1  [62] D lane 96 col 0 [63] 0x600d
// prm: [0] mode (0 idle, 1 mma) [1] window_ns [2] nwin [3] idesc [4] nb (MMAs per commit) [5] colN-1
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g) :: "memory"); return g; }
__device__ __forceinline__ unsigned long long ck64() { unsigned long long c; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c) :: "memory"); return c; }

extern "C" __global__ void __launch_bounds__(128, 1)
clkmma(unsigned* __restrict__ out, const unsigned* __restrict__ prm)
{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ unsigned tb;
    __shared__ __align__(8) unsigned long long mbar;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const unsigned mode = prm[0], win = prm[1], nwin = prm[2] > 13 ? 13 : prm[2], idesc = prm[3], nb = prm[4], colN = prm[5];
    for (unsigned i = tid; i < 98304 / 4; i += blockDim.x) ((unsigned*)arena)[i] = 0x3f803f80u;   // bf16 1.0 pairs
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(smem_u32(&tb)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tb;
    unsigned* O = out + 64 * blockIdx.x;
    if (tid == 0) {
        const unsigned abase = smem_u32(arena);
        const unsigned long long hi = (unsigned long long)((256u >> 4) | (1u << 14)) << 32;
        const unsigned long long adesc = hi | ((8u << 16) | ((abase >> 4) & 0x3fffu));
        const unsigned long long bdesc = hi | ((8u << 16) | (((abase + 49152u) >> 4) & 0x3fffu));
        const unsigned bar = smem_u32(&mbar);
        unsigned phase = 0;
        unsigned long long nmma = 0;
        unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        O[0] = smid; O[3] = mode;
        const unsigned long long g0 = gtime(), c0 = ck64();
        O[4] = (unsigned)c0; O[5] = (unsigned)(c0 >> 32); O[6] = (unsigned)g0; O[7] = (unsigned)(g0 >> 32);
        #pragma unroll 1
        for (unsigned w = 0; w < nwin; ++w) {
            const unsigned long long gend = g0 + (unsigned long long)win * (w + 1);
            unsigned long long g;
            do {
                if (mode == 1) {
                    #pragma unroll 1
                    for (unsigned k = 0; k < nb; ++k) {
                        const unsigned acc = (nmma + k) != 0ull;
                        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                                     "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                                     :: "r"(tbase), "l"(adesc), "l"(bdesc), "r"(idesc), "r"(acc) : "memory");
                    }
                    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(bar) : "memory");
                    unsigned ok = 0;
                    while (!ok) {
                        asm volatile("{\n.reg .pred q;\nmbarrier.try_wait.parity.shared::cta.b64 q, [%1], %2;\nselp.u32 %0, 1, 0, q;\n}"
                                     : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
                    }
                    phase ^= 1; nmma += nb;
                }
                g = gtime();
            } while (g < gend);
            const unsigned long long c = ck64();
            O[8 + 4 * w] = (unsigned)c; O[9 + 4 * w] = (unsigned)(c >> 32); O[10 + 4 * w] = (unsigned)g; O[11 + 4 * w] = (unsigned)(g >> 32);
        }
        O[1] = (unsigned)nmma; O[2] = (unsigned)(nmma >> 32);
    }
    __syncwarp();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    {
        unsigned v0, v1;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v0) : "r"(tbase + ((warp * 32) << 16)) : "memory");
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v1) : "r"(tbase + ((warp * 32) << 16) + colN) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (warp == 0 && lane == 0) { O[60] = v0; O[61] = v1; }
        if (warp == 3 && lane == 0) { O[62] = v0; }
        if (tid == 0) O[63] = 0x600d;
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(tbase) : "memory");
}
