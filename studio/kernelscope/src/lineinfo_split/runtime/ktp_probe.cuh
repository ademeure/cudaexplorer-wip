// ktp_probe.cuh — source-level timeline probes for ktime's capture_mode "probe".
//
//   __mark__("name");   ->   ktp_event(__ktp_c, ID);    in the kernel body
//                       ->   ktp_mark(ID);              anywhere else (__device__ helpers)
//   (ktime/probe_source.py)
//
// A PERTURBED build: each mark is a real atomic and store the compiler schedules
// and allocates registers for, so this works on kernels the SASS-level capture
// cannot instrument (register-capped persistent kernels, jump tables, calls).
// The numbers describe THIS recompiled kernel, not the original SASS.
//
// Layout of the probe buffer, in u64 words:
//   [0] magic  [1] KTP_EVENTS | KTP_WARPS_PER_BLOCK << 32  [2] [3] reserved
//   then one slice per recorded warp, slice = block * KTP_WARPS_PER_BLOCK + warp:
//     word 0   SM id + 1 (low 31 bits), bit 31: an event was taken with a partial
//              lane mask (lanes of the warp recorded apart)
//     word 1   low u32: the number of events the warp took; past KTP_EVENTS the
//              rest were dropped. KTP3 (KTP_SHARED_COUNT 0): the count itself.
//              KTP4 (KTP_SHARED_COUNT 1): the count lives in shared memory
//              (ktp_counts), and each exit, and each event the slice drops, copies
//              it here with atomicMax, the high u32 set to 1; 0 there means
//              nothing of the warp copied it.
//     words 2..KTP_EVENTS+1   events, in the order the warp took their slots:
//        low  u32  %globaltimer_lo (ns, wraps at 2^32)
//        high u32  (event id + 1) << 24 | %clock & 0xffffff
//   event id 0 = kernel entry, 1 = kernel exit (a scope object's destructor:
//   every return), 2.. = the marks in source order (ktime/probe_source.py).
// An event word is valid when its high u32 is not 0, and only the first
// min(word 1, KTP_EVENTS) words of a slice are this launch's: the entry sets the
// count to 1, so a KTP3 buffer that a launch before this one filled reads right
// too. A KTP4 buffer is read zeroed (ktime/probe.py probe_arg): a warp that left
// without its exit (a PTX exit, a trap) copied no count, so the reader takes the
// slice's nonzero prefix and says so. A slice that fills keeps its first
// KTP_EVENTS events.
//
// Each recorded warp owns its slice. Its entry (every launched lane, converged)
// restarts the count, and the first active lane of every later event takes the
// event's slot from the count with one atomicAdd, which waits for its answer
// before the warp goes on: in shared memory (KTP4) that is one CTA-local atomic,
// not a round trip to global memory, so less of each mark lands in the interval
// to the next. Lanes of one warp
// that record apart (a producer lane that marks alone while its warp-mates
// return, or two lane groups that reach different marks) therefore never share
// a slot. Two lane groups that record at the same moment can take their slots
// in the opposite order to their timer reads, so the reader orders a slice by
// the timer. An event taken with a partial lane mask sets bit 31 of slice word 0
// (every writer stores the same constant): each lane group that reaches a mark
// records its own firing. The context is not copyable: a lambda must capture it
// by reference ([&]), and the compiler says so when it does not.
//
// A mark outside the kernel body (a __device__ helper the kernel calls) cannot see
// the context. The prologue of every recorded thread publishes the buffer and its
// launch's %gridid in ktp_published, and such a mark records only
// under the launch that published them: it finds its warp's slice from its own
// thread and block indices, then takes a slot from the same count. Each recorded
// thread publishes before it can call a helper, so a helper's mark never reads
// another launch's buffer, and under any other kernel of the build (a child grid
// the probed kernel launches included) it records nothing.
#pragma once

#ifndef KTP_EVENTS
#define KTP_EVENTS 1024u
#endif
#ifndef KTP_WARPS_PER_BLOCK
#define KTP_WARPS_PER_BLOCK 1u
#endif
#ifndef KTP_MAX_BLOCKS
#define KTP_MAX_BLOCKS 0xffffffffu
#endif
// 1: each recorded warp counts its events in shared memory (ktp_counts), and every exit copies
// the count to slice word 1. 0: the count is slice word 1 itself, in global memory.
#ifndef KTP_SHARED_COUNT
#define KTP_SHARED_COUNT 0
#endif

#if KTP_SHARED_COUNT == 0
#define KTP_MAGIC 0x3350544bull        /* "KTP3": the slot count taken by atomicAdd */
#else
#define KTP_MAGIC 0x3450544bull        /* "KTP4": counts in shared memory, copied at each exit */
#endif
#define KTP_HEADER_WORDS 4u
#define KTP_SLICE_HEADER 2u
// 1 KiB, so the dynamic base and every static object keep their address modulo 1024
#define KTP_COUNT_WORDS 256u

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "ktime capture_mode probe needs sm_80 or newer (the probe runtime is built and tested there)"
#endif

#if KTP_SHARED_COUNT
static_assert(KTP_WARPS_PER_BLOCK <= KTP_COUNT_WORDS, "one count word per recorded warp");
// Word w counts recorded warp w's events. Shared memory is not zeroed: it holds what an earlier
// CTA on the SM left. Warp w's entry event sets word w to 1 before any other event of the warp
// can read it (KtpCtx: the entry, then __syncwarp), and a mark in a helper records only under
// the launch whose entries ran (ktp_published), in a thread whose entry ran first.
__shared__ __align__(16) unsigned ktp_counts[KTP_COUNT_WORDS];
#endif

struct KtpCtx {
    unsigned long long* slice;   // this warp's slice, or null (not recorded)
    unsigned full;               // the mask of this warp's launched lanes
    __device__ __forceinline__ KtpCtx(unsigned long long* buf);
    __device__ KtpCtx(const KtpCtx&) = delete;
    __device__ KtpCtx& operator=(const KtpCtx&) = delete;
};

// The buffer and the %gridid of the launch that published it, stored and loaded as one
// 16-byte word, so a helper's mark costs one load. Every writer of one launch stores the
// same pair, and a thread of that launch reads it only after its own store.
struct __align__(16) KtpPublished {
    unsigned long long* buf;
    unsigned long long grid;
};
static __device__ KtpPublished ktp_published;

__device__ __forceinline__ unsigned long long ktp_gridid() {
    unsigned long long g;
    asm volatile("mov.u64 %0, %%gridid;" : "=l"(g));
    return g;
}

__device__ __forceinline__ unsigned ktp_lane() {
    unsigned l;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}

// The count of the recorded warp whose slice is `slice`: the low half of slice word 1, or with
// KTP_SHARED_COUNT word w of ktp_counts for the CTA's recorded warp w.
__device__ __forceinline__ unsigned* ktp_count_of(unsigned long long* slice) {
#if KTP_SHARED_COUNT
    if (KTP_WARPS_PER_BLOCK == 1u) {
        return &ktp_counts[0];
    }
    const unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    return &ktp_counts[tid >> 5];
#else
    return reinterpret_cast<unsigned*>(slice + 1);
#endif
}

// One event of the warp whose slice is `slice` (warp-uniform: null when the warp is not
// recorded), `full` its launched lanes. The entry (id 0) restarts the warp's count. With
// KTP_SHARED_COUNT the exit (id 1), and an event the slice drops, copies the count to slice
// word 1 (see the layout above).
__device__ __forceinline__ void ktp_record(unsigned long long* slice, unsigned full,
                                           unsigned id) {
    if (slice != nullptr) {
        unsigned gt, ck;
        asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(gt));
        asm volatile("mov.u32 %0, %%clock;" : "=r"(ck));
        const unsigned m = __activemask();
        if (ktp_lane() == (__ffs(m) - 1u)) {
            unsigned* count = ktp_count_of(slice);
            unsigned n = 0u;
            if (id == 0u) {
                atomicExch(count, 1u);
            } else {
                n = atomicAdd(count, 1u);
            }
            if (n < KTP_EVENTS) {
                if (n == 0u || m != full) {
                    // the SM id (once), and the partial-mask flag (bit 31)
                    unsigned sm;
                    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
                    slice[0] = (unsigned long long)(sm + 1u)
                               | (m != full ? 0x80000000ull : 0ull);
                }
                slice[KTP_SLICE_HEADER + n] =
                    ((unsigned long long)(((id + 1u) << 24) | (ck & 0xffffffu)) << 32) | gt;
            }
#if KTP_SHARED_COUNT
            if (id == 1u || n >= KTP_EVENTS) {
                // Each lane group's last event is its exit, so the largest copy is the warp's
                // total; the high half 1 says it was copied. An event the slice drops copies
                // too, so a slice that filled reads as filled even when a lane group that
                // dropped events left without its exit. The result is unused.
                atomicMax(slice + 1, (1ull << 32) | (unsigned long long)(n + 1u));
            }
#endif
        }
    }
}

__device__ __forceinline__ void ktp_event(KtpCtx& c, unsigned id) {
    ktp_record(c.slice, c.full, id);
}

// The calling thread's warp's slice of `buf` (null when the warp is not recorded), and in
// `full` the warp's launched lanes.
__device__ __forceinline__ unsigned long long* ktp_slice_of(unsigned long long* buf,
                                                            unsigned& full) {
    const unsigned block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    const unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const unsigned warp = tid >> 5;
    const unsigned rem = blockDim.x * blockDim.y * blockDim.z - (warp << 5);
    full = rem >= 32u ? 0xffffffffu : ((1u << rem) - 1u);
    if (buf == nullptr || block >= KTP_MAX_BLOCKS || warp >= KTP_WARPS_PER_BLOCK) {
        return nullptr;
    }
    return buf + KTP_HEADER_WORDS
           + (unsigned long long)(block * KTP_WARPS_PER_BLOCK + warp) * (KTP_SLICE_HEADER + KTP_EVENTS);
}

// A mark outside the kernel body. Host code compiles it to nothing (a __host__ __device__
// helper's host pass).
__host__ __device__ __forceinline__ void ktp_mark(unsigned id) {
#if defined(__CUDA_ARCH__)
    const KtpPublished pub = ktp_published;
    if (pub.grid != ktp_gridid()) {
        return;                                // not the probed launch
    }
    unsigned full;
    unsigned long long* slice = ktp_slice_of(pub.buf, full);
    ktp_record(slice, full, id);
#else
    (void)id;
#endif
}

__device__ __forceinline__ KtpCtx::KtpCtx(unsigned long long* buf)
    : slice(nullptr), full(0xffffffffu) {
    slice = ktp_slice_of(buf, full);
    if (slice != nullptr) {
        ktp_published = KtpPublished{buf, ktp_gridid()};   // for marks in helpers
        if (slice == buf + KTP_HEADER_WORDS && ktp_lane() == 0u) {
            buf[0] = KTP_MAGIC;
            buf[1] = (unsigned long long)KTP_EVENTS
                     | ((unsigned long long)KTP_WARPS_PER_BLOCK << 32);
        }
        ktp_event(*this, 0u);                  // the kernel's entry
        __syncwarp(full);                      // the restarted count before any other event
    }
}

// The exit event: the destructor runs at every return of the kernel body.
struct KtpScope {
    KtpCtx* c;
    __device__ __forceinline__ KtpScope(KtpCtx* p) : c(p) {}
    __device__ __forceinline__ ~KtpScope() { ktp_event(*c, 1u); }
};
