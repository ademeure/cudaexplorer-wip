// wt: cost of waiting for an MMA's commit, by awaited parity and wait instruction.
// For 8 rounds r: MMA(!UPT) -> UTCBAR -> spin on parity (r&1) counting polls. mode 0 = TRYWAIT, 1 = PHASECHK (test_wait).
typedef unsigned long long u64;
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
extern "C" __global__ void __launch_bounds__(128, 1)
wt(unsigned mode, unsigned* out, unsigned fill, unsigned lbo_t, unsigned ahi, unsigned idesc, unsigned nrounds)
{
    __shared__ __align__(1024) unsigned arena[2048];
    __shared__ __align__(8) u64 mbar;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32;
    for (unsigned i = tid; i < 2048; i += 128) arena[i] = fill;
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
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
    const unsigned dt = tbase_s, bar = smem_u32(&mbar);
    const unsigned a = smem_u32(arena);
    const unsigned alo = ((a >> 4) & 0x3fff) | lbo_t;
    unsigned phase = 0;
    if (warp == 0) {
        #pragma unroll 1
        for (unsigned r = 0; r < nrounds; ++r) {
            unsigned t0 = 0, t1 = 0, t2 = 0, polls = 0;
            __syncwarp();
            if (mode == 0) {
                __sass__(in(dt), in(bar), in(alo), in(ahi), in(idesc), in(phase), out(t0), out(t1), out(t2), out(polls)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            MOV $polls, RZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            IADD3 $polls, PT, PT, $polls, 0x1, RZ
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $phase
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }
            } else {
                __sass__(in(dt), in(bar), in(alo), in(ahi), in(idesc), in(phase), out(t0), out(t1), out(t2), out(polls)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            MOV $polls, RZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            IADD3 $polls, PT, PT, $polls, 0x1, RZ
            SYNCS.PHASECHK.TRANS64 VP0, [$bar], $phase
            @!VP0 BRA spin
            CS2R.32 $t2, SR_CLOCKLO
                }
            }
            phase ^= 1;
            if (tid == 0) { out[4 * r] = t1 - t0; out[4 * r + 1] = t2 - t0; out[4 * r + 2] = polls; out[4 * r + 3] = phase; }
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(dt) : "memory");
}
