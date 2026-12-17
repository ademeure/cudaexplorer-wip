typedef unsigned long long u64;
__device__ __forceinline__ unsigned smem(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
extern "C" __global__ void __launch_bounds__(128, 1)
isa1(const unsigned* in, unsigned* out, u64 da, u64 db, unsigned idesc)
{
    __shared__ __align__(8) u64 bar;
    __shared__ unsigned tbase;
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem(&tbase)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem(&bar)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned t = tbase;
    const unsigned b = smem(&bar);
    const unsigned alo = (unsigned)da, ahi = (unsigned)(da >> 32), blo = (unsigned)db, bhi = (unsigned)(db >> 32);
    u64 c0 = 0, c1 = 0, c2 = 0; unsigned v = 0;
    if (threadIdx.x < 32) {
        __sass__(in(t), in(b), in(alo), in(ahi), in(blo), in(bhi), in(idesc), out(c0), out(c1), out(c2)) {
            R2UR UV0, $t
            R2UR UV1, $b
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV1.x, $blo
            R2UR UDV1.y, $bhi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R $c0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCHMMA gdesc[UDV0], gdesc[UDV1], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], UPT
            CS2R $c1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$b], RZ
            @!VP0 BRA spin
            CS2R $c2, SR_CLOCKLO
        }
    }
    __syncwarp();
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(v) : "r"(t + ((threadIdx.x / 32 * 32) << 16)) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    out[threadIdx.x] = v;
    if (threadIdx.x == 0) { out[128] = (unsigned)c0; out[129] = (unsigned)c1; out[130] = (unsigned)c2; }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (threadIdx.x < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(t) : "memory");
}
