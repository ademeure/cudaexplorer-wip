// cbt: does a UTCBAR with no tcgen05 work outstanding ever arrive? Modes:
//  0: fresh kernel, UTCBAR, wait          1: MMA, UTCBAR, wait, UTCBAR, wait
//  2: MMA, UTCBAR, UTCBAR, wait p0, wait p1   3: STTM, UTCBAR, wait (st is tcgen05 too)
//  4: UTCCP-free control: MMA, UTCBAR, wait (only)
typedef unsigned long long u64;
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
extern "C" __global__ void __launch_bounds__(128, 1)
cbt(unsigned mode, unsigned* out, unsigned fill, unsigned lbo_t, unsigned ahi, unsigned idesc, unsigned zero, unsigned one)
{
    __shared__ __align__(1024) unsigned arena[2048];
    __shared__ __align__(8) u64 mbar, mbar2;
    __shared__ unsigned tbase_s;
    const unsigned tid = threadIdx.x, warp = tid / 32;
    for (unsigned i = tid; i < 2048; i += 128) arena[i] = fill;
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar2)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned dt = tbase_s, bar = smem_u32(&mbar), bar2 = smem_u32(&mbar2);
    const unsigned a = smem_u32(arena);
    const unsigned alo = ((a >> 4) & 0x3fff) | lbo_t;
    unsigned t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if (warp == 0) {
        __syncwarp();
        if (mode == 0) {
            __sass__(in(bar), in(zero), out(t0), out(t1)) {
            R2UR UV1, $bar
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA spin
            CS2R.32 $t1, SR_CLOCKLO
            }
        } else if (mode == 1) {
            __sass__(in(dt), in(bar), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA spin
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        spin2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA spin2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 2) {
            __sass__(in(dt), in(bar), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA spin
            CS2R.32 $t1, SR_CLOCKLO
        spin2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA spin2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 3) {
            __sass__(in(dt), in(bar), in(zero), out(t0), out(t1)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            CS2R.32 $t0, SR_CLOCKLO
            STTM tmem[UV0+0x100], $zero
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA spin
            CS2R.32 $t1, SR_CLOCKLO
            }
        } else if (mode == 5) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 6) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 7) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            STTM tmem[UV0+0x100], $zero
            UTCBAR [UV1], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 8) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV2], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar2], $zero
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 9) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
            UTCBAR [UV2], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar2], $zero
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 10) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            STTM tmem[UV0+0x100], $zero
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            STTM tmem[UV0+0x100], $zero
            UTCBAR [UV1], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 11) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 12) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            UTCBAR [UV2], URZ
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar2], $zero
            @!VP0 BRA w2
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR [UV1], URZ
        w3:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w3
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 13) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
            UTCBAR [UV2], URZ
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar2], $zero
            @!VP0 BRA w2
            CS2R.32 $t1, SR_CLOCKLO
        w3:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w3
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 14) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCBAR [UV1], URZ
            UTCBAR [UV2], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar2], $zero
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else if (mode == 15) {
            __sass__(in(dt), in(bar), in(bar2), in(alo), in(ahi), in(idesc), in(zero), in(one), out(t0), out(t1), out(t2)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UV2, $bar2
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            R2UR UV3, $one
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        w1:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA w1
            CS2R.32 $t1, SR_CLOCKLO
            UTCBAR.MULTICAST [UV1], URZ, UV3
        w2:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $one
            @!VP0 BRA w2
            CS2R.32 $t2, SR_CLOCKLO
            }
        } else {
            __sass__(in(dt), in(bar), in(alo), in(ahi), in(idesc), in(zero), out(t0), out(t1)) {
            R2UR UV0, $dt
            R2UR UV1, $bar
            R2UR UDV0.x, $alo
            R2UR UDV0.y, $ahi
            R2UR UDV2.y, $idesc
            UMOV UDV2.x, URZ
            CS2R.32 $t0, SR_CLOCKLO
            UTCHMMA gdesc[UDV0], gdesc[UDV0], tmem[UV0], tmem[UDV2.x], idesc[UDV2.y], !UPT
            UTCBAR [UV1], URZ
        spin:
            SYNCS.PHASECHK.TRANS64.TRYWAIT VP0, [$bar], $zero
            @!VP0 BRA spin
            CS2R.32 $t1, SR_CLOCKLO
            }
        }
        if (tid == 0) { out[0] = 1; out[1] = t1 - t0; out[2] = t2 - t0; out[3] = t3; }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(dt) : "memory");
}
