// lis_probe.cuh — runtime value-trace probes for lineinfo-split instrumentation.
//
//   T t = __lis_probe(SUB_ID, <rhs>);   // transparent: returns <rhs> unchanged
//
// The trace buffer lives in ZERO-COPY mapped host memory, so the host can read it
// LIVE while the kernel runs — including when the kernel never returns (deadlock):
// the driver launches async and polls until the stream completes OR a timeout fires,
// then dumps whatever was captured. The atomic slot is a global temporal sequence #.
#pragma once
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>

// ---- capture bounds (livelock protection) -----------------------------------------
// LIS_TRACE_CAPACITY: the GLOBAL record cap. A spinning warp with probed loop-body
// sub-expressions fires probes every iteration; the counter keeps counting (so the
// host can report `total` fires) but records past the cap are DROPPED, so capture is
// bounded at ~CAPACITY*24 bytes no matter how long a livelock runs. The host driver
// additionally stops polling as soon as the cap is hit. Override with
// -DLIS_TRACE_CAPACITY=<n>u (or #define before including this header).
#ifndef LIS_TRACE_CAPACITY
#define LIS_TRACE_CAPACITY (1u << 22)   // 4M records (~96 MB)
#endif

// LIS_DEVICE_ITER_CAP (optional, default off): a DEVICE-side first-K cap so an insane
// loop never floods the buffer in the first place. Each (warp, sub_id) counts its
// probe firings in a small fixed counter array; after K firings that (warp, sub_id)
// stops recording entirely (records are dropped WITHOUT bumping the global counter,
// so `total` counts buffer fires, not suppressed ones). Exact per (warp, sub_id) —
// no hashing/collisions — but only within the table bounds below; out-of-range
// warps/sub_ids record nothing and count as suppressed (__lis_under_cap). The trace
// build sizes the table to the trace (mcp_trace._cap_table: one row a traced warp
// (__lis_row), by one column a probe point), so the defaults below serve only a build that does not. Under intra-
// warp divergence each divergent subset elects its own leader, so K counts probe
// FIRINGS (>= iterations); it is a capture bound, not an iteration measurement.
#ifndef LIS_DEVICE_ITER_CAP
#define LIS_DEVICE_ITER_CAP 0           // 0 = disabled; -DLIS_DEVICE_ITER_CAP=<K>
#endif
#ifndef LIS_CAP_MAX_WARPS
#define LIS_CAP_MAX_WARPS 64
#endif
#ifndef LIS_CAP_MAX_SUBS
#define LIS_CAP_MAX_SUBS 256
#endif

// LIS_LIVE_READBACK: emit a __threadfence_system() after every record store so
// a HOST POLLING LIVE (the removed local stopgap driver / lis_trace_init path)
// sees records promptly. The MCP executor reads the buffer only AFTER stream
// completion, which makes all writes visible with no fence — so the default is
// off: a per-record system fence was the single most expensive instruction in
// the probe.
#ifndef LIS_LIVE_READBACK
#define LIS_LIVE_READBACK 0
#endif

// LIS_F16 and LIS_BF16 also type a scalar; the 8- and 16-bit integers only a vector's
// lanes (a narrow scalar is recorded as LIS_I32 / LIS_U32, below)
enum LisType { LIS_I32 = 0, LIS_U32, LIS_I64, LIS_U64, LIS_F32, LIS_F64, LIS_BOOL, LIS_OTHER,
               LIS_F16, LIS_BF16, LIS_I8, LIS_U8, LIS_I16, LIS_U16,
               // a pointer, by the memory space it points into (__lis_meta)
               LIS_PTR_GLOBAL, LIS_PTR_SHARED, LIS_PTR_LOCAL, LIS_PTR_OTHER };

struct LisRecord {
    uint32_t seq;     // global atomic sequence = temporal order across all threads
    uint32_t tid;     // linear global thread id
    int32_t  sub_id;  // sub-expression id -> provenance map
    int32_t  type;    // type word (__lis_word): how to interpret bits
    uint64_t bits;    // raw value bits (reinterpret per type)
};

// set by the host to device pointers into mapped host memory (see lis_trace_init)
__device__ LisRecord *__lis_buf;
__device__ uint32_t  *__lis_count;
// suppressed-fire counter (device first-K cap): one count per warp-group
// firing dropped by the cap or by falling outside the counter table.  Bound
// by the runner (MCP attach: header word 1 of the probe buffer); may be
// null (legacy init path) — always null-checked.
__device__ uint32_t  *__lis_supp;

// declared as cuda_fp16.h / cuda_bf16.h declare them, so neither header is needed here
struct __half;
struct __nv_bfloat16;

// __host__ as well, so a host program can check the type and bit rules
// without a GPU (tests/test_trace_model.py compiles one)
template <typename T> __host__ __device__ __forceinline__ int __lis_type_of() { return LIS_OTHER; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<__half>() { return LIS_F16; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<__nv_bfloat16>() { return LIS_BF16; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<int>() { return LIS_I32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<unsigned int>() { return LIS_U32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<short>() { return LIS_I32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<unsigned short>() { return LIS_U32; }
// char, signed char and unsigned char are three distinct types
template <> __host__ __device__ __forceinline__ int __lis_type_of<char>() { return LIS_I32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<signed char>() { return LIS_I32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<unsigned char>() { return LIS_U32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<long long>() { return LIS_I64; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<long>() { return LIS_I64; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<unsigned long long>() { return LIS_U64; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<unsigned long>() { return LIS_U64; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<float>() { return LIS_F32; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<double>() { return LIS_F64; }
template <> __host__ __device__ __forceinline__ int __lis_type_of<bool>() { return LIS_BOOL; }

// The record's raw bits: the value's bytes, zero-filled to 64 bits.  A
// signed integer NARROWER than 32 bits is the exception: it is recorded as
// LIS_I32, the host reads the low 32 bits as an int32, and zero-filled
// bytes turned short(-1) into 65535.  So those convert by VALUE, which
// sign-extends a signed char or short (and zero-extends a char where char
// is unsigned).  Every other type keeps its bytes.
template <typename T> __host__ __device__ __forceinline__ uint64_t __lis_bits(T value) {
    uint64_t bits = 0;
    const int n = (int)(sizeof(T) < 8 ? sizeof(T) : 8);
    for (int i = 0; i < n; i++)
        reinterpret_cast<char *>(&bits)[i] = reinterpret_cast<const char *>(&value)[i];
    return bits;
}
template <> __host__ __device__ __forceinline__ uint64_t __lis_bits<short>(short value) {
    return (uint64_t)(int64_t)value;
}
template <> __host__ __device__ __forceinline__ uint64_t __lis_bits<signed char>(signed char value) {
    return (uint64_t)(int64_t)value;
}
template <> __host__ __device__ __forceinline__ uint64_t __lis_bits<char>(char value) {
    return (uint64_t)(int64_t)value;
}

// ---- a vector, or a value wider than 8 bytes: one record per 8-byte part --------------
// One record holds 8 bytes, which kept .x and .y of a float4 as one integer.
// Such a value is k = ceil(sizeof / 8) records in consecutive slots, part j holding bytes
// [8j, 8j + 8) zero-filled, and trace.py joins them back.  Their type word is
//   lane | n << 8 | j << 16 | k << 24      (bit 31: the value was wider than its k parts)
// for n lanes of one LisType (a float4 is LIS_F32 x 4), or n = k raw 8-byte words
// (LIS_OTHER).  A scalar of 8 bytes or fewer keeps its bare LisType, as older traces do.
#ifndef LIS_MAX_PARTS
#define LIS_MAX_PARTS 32u       // records per value (256 bytes): the rest is cut, and said so
#endif

// the lane types a vector may have, as (LisType, bytes); code -1 for any other type
template <typename E> struct __lis_lane { enum { code = -1, bytes = 0 }; };
#define __LIS_LANE(E, C, B) template <> struct __lis_lane<E> { enum { code = C, bytes = B }; };
__LIS_LANE(bool, LIS_BOOL, 1)
__LIS_LANE(char, (char)-1 < 0 ? LIS_I8 : LIS_U8, 1)
__LIS_LANE(signed char, LIS_I8, 1)
__LIS_LANE(unsigned char, LIS_U8, 1)
__LIS_LANE(short, LIS_I16, 2)
__LIS_LANE(unsigned short, LIS_U16, 2)
__LIS_LANE(int, LIS_I32, 4)
__LIS_LANE(unsigned int, LIS_U32, 4)
__LIS_LANE(long, sizeof(long) == 8 ? LIS_I64 : LIS_I32, sizeof(long))
__LIS_LANE(unsigned long, sizeof(long) == 8 ? LIS_U64 : LIS_U32, sizeof(long))
__LIS_LANE(long long, LIS_I64, 8)
__LIS_LANE(unsigned long long, LIS_U64, 8)
__LIS_LANE(float, LIS_F32, 4)
__LIS_LANE(double, LIS_F64, 8)
__LIS_LANE(__half, LIS_F16, 2)
__LIS_LANE(__nv_bfloat16, LIS_BF16, 2)
#undef __LIS_LANE

// Two shapes of vector, both checked to be exactly their lanes' bytes: members x, y, z,
// w of one lane type (float4, int2, __half2, ...), or a pack with a constant `size` whose
// const operator[] gives a const lane reference, so it holds its lanes and is no view of
// them (llm.c's Packed128: an x128 of halves is 8 f16 lanes).  C++11, since a traced
// build keeps the user's -std.
template <typename...> struct __lis_void { typedef void type; };
// (lanes are non-static data members: a bit-field has no address, a static one no
// member pointer)
template <typename T, typename = void> struct __lis_vx { typedef void E; };
template <typename T> struct __lis_vx<T, typename __lis_void<decltype(&T::x), decltype(T::x)>::type> {
    typedef typename std::conditional<std::is_member_object_pointer<decltype(&T::x)>::value,
                                      decltype(T::x), void>::type E;
};
#define __LIS_HAS(m)                                                                    \
    template <typename T, typename E, typename = void> struct __lis_has_##m {          \
        static const bool v = false; };                                                 \
    template <typename T, typename E>                                                   \
    struct __lis_has_##m<T, E, typename __lis_void<decltype(&T::m), decltype(T::m)>::type> { \
        static const bool v = std::is_member_object_pointer<decltype(&T::m)>::value     \
                              && std::is_same<decltype(T::m), E>::value;                \
    };
__LIS_HAS(y) __LIS_HAS(z) __LIS_HAS(w)
#undef __LIS_HAS
template <typename T, typename = void> struct __lis_pk { typedef void E; static const int n = 0; };
template <typename T> struct __lis_pk<T, typename __lis_void<
        decltype(std::declval<const T &>()[0]), std::integral_constant<int, (int)T::size> >::type> {
    typedef decltype(std::declval<const T &>()[0]) R;
    typedef typename std::remove_reference<R>::type C;
    typedef typename std::conditional<std::is_lvalue_reference<R>::value && std::is_const<C>::value,
                                      typename std::remove_cv<C>::type, void>::type E;
    static const int n = (int)T::size;
};
// T as n lanes of LisType `lane`; n == 0: not a vector
template <typename T> struct __lis_vec {
    typedef typename __lis_vx<T>::E X;
    typedef typename __lis_pk<T>::E P;
    static const int nx = (int)__lis_lane<X>::code < 0 ? 0 : 1 + (int)__lis_has_y<T, X>::v
        * (1 + (int)__lis_has_z<T, X>::v * (1 + (int)__lis_has_w<T, X>::v));
    static const bool xs = nx > 0 && nx * (int)__lis_lane<X>::bytes == (int)sizeof(T);
    static const bool ps = (int)__lis_lane<P>::code >= 0 && __lis_pk<T>::n < 256
        && __lis_pk<T>::n * (int)__lis_lane<P>::bytes == (int)sizeof(T);
    static const int n = sizeof(T) > 8 * LIS_MAX_PARTS ? 0 : xs ? nx : ps ? __lis_pk<T>::n : 0;
    static const int lane = xs ? (int)__lis_lane<X>::code : (int)__lis_lane<P>::code;
};

// the records a value takes
template <typename T> __host__ __device__ constexpr uint32_t __lis_nparts() {
    return sizeof(T) <= 8 ? 1u : (sizeof(T) + 7) / 8 < LIS_MAX_PARTS
                                 ? (uint32_t)((sizeof(T) + 7) / 8) : LIS_MAX_PARTS;
}

// the type word of part j of the k a probe records
template <typename T> __host__ __device__ __forceinline__ int __lis_word(uint32_t j, uint32_t k) {
    return __lis_vec<T>::n > 0 && 8u * k >= sizeof(T)
        ? (int)((uint32_t)__lis_vec<T>::lane | (uint32_t)__lis_vec<T>::n << 8 | j << 16 | k << 24)
        : sizeof(T) > 8
        ? (int)((uint32_t)LIS_OTHER | k << 8 | j << 16 | k << 24
                | (8u * k < sizeof(T) ? 1u << 31 : 0u))
        : __lis_type_of<T>();
}

// bytes [8j, 8j + 8) of the value, zero-filled; a value of 8 bytes or fewer is __lis_bits
template <typename T> __host__ __device__ __forceinline__ uint64_t __lis_part(const T &value,
                                                                            uint32_t j) {
    if (sizeof(T) <= 8)
        return __lis_bits(value);
    uint64_t bits = 0;
    for (uint32_t i = 0; i < 8u && 8u * j + i < sizeof(T); i++)
        reinterpret_cast<char *>(&bits)[i] = reinterpret_cast<const char *>(&value)[8u * j + i];
    return bits;
}

// The type word a probe records for part j of k: __lis_word's, except that a pointer on the device names the space
// it points into. A generic shared or local address moves from one launch to the next, so a trace comparison
// matches those by their offset in the window and a global one exactly (trace.py same_value). A peer block's shared
// memory in a cluster (sm_90 and later) is shared too. On the host (the probe test's program) a pointer stays
// LIS_OTHER.
template <typename T> __host__ __device__ __forceinline__ int __lis_meta(const T &, uint32_t j, uint32_t k) {
    return __lis_word<T>(j, k);
}
template <typename T, typename std::enable_if<!std::is_function<T>::value, int>::type = 0>
__host__ __device__ __forceinline__ int __lis_meta(T *const &p, uint32_t, uint32_t) {
#ifdef __CUDA_ARCH__
    const void *v = (const void *)p;
#if __CUDA_ARCH__ >= 900
    const bool shared = __isClusterShared(v);
#else
    const bool shared = __isShared(v);
#endif
    return __isGlobal(v) ? LIS_PTR_GLOBAL : shared ? LIS_PTR_SHARED : __isLocal(v) ? LIS_PTR_LOCAL : LIS_PTR_OTHER;
#else
    (void)p;
    return LIS_OTHER;
#endif
}

// One firing's records at buf[s], buf[s + 1], ...; the slots at or past `cap` are
// dropped -> the slots the value takes.  __host__ too, so a host program stores exactly
// what a probe stores (tests/test_trace_probe.py).
template <typename T> __host__ __device__ __forceinline__ uint32_t __lis_put(
        LisRecord *buf, uint32_t s, uint32_t cap, uint32_t tid, int sub_id, const T &value) {
    const uint32_t k = __lis_nparts<T>();
    for (uint32_t j = 0; j < k && s + j < cap; j++) {
        LisRecord r = {s + j, tid, sub_id, __lis_meta(value, j, k), __lis_part(value, j)};
        buf[s + j] = r;
    }
    return k;
}

__device__ __forceinline__ uint32_t __lis_tid() {
    uint32_t block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    uint32_t inblk = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    return block * (blockDim.x * blockDim.y * blockDim.z) + inblk;
}

// PHYSICAL warp id: block_linear * warps_per_block + intra-block warp.
// (__lis_tid() >> 5 would MERGE the tail warp of one block with the head
// warp of the next whenever block_threads % 32 != 0 — two hardware warps
// sharing one budget.)
__device__ __forceinline__ uint32_t __lis_warp() {
    uint32_t block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    uint32_t inblk = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    uint32_t bt = blockDim.x * blockDim.y * blockDim.z;
    return block * ((bt + 31u) >> 5) + (inblk >> 5);
}

// Warp-scoped capture: when >= 0, ONLY that physical warp's probes record —
// the budget buys DEPTH (one complete warp) instead of breadth (an arbitrary
// prefix of many warps).  Unselected warps skip even the counter atomic, so
// they also run near native speed.  -1 = all warps (legacy breadth).  The
// check is warp-uniform, so it can never diverge within a warp.  Set by the
// MCP attach kernel (mcp_trace._ATTACH_SRC); static init covers the legacy
// lis_trace_init() path.
__device__ int32_t __lis_warp_sel = -1;

// A SET of warps (the trace's `warps`, warp_select.py): some blocks crossed with
// some warps of each.  Null means no set, and __lis_warp_sel decides.  Else it
// is a host-written table of u32 words, bound by __lis_kbox_select:
//   [0]      the in-block warp mask (bit w: warp w of a traced block records)
//   [1]      the grid's block count
//   [2 + b]  block b's 1-based rank among the traced blocks, 0 when not traced
// A traced warp's ROW is rank * popc(mask) + its rank in the mask: dense, so the
// first-K table (__lis_iter_ct) holds exactly one row a traced warp.
__device__ const uint32_t *__lis_sel = nullptr;

// A set of warps BY SM (the trace's `warps` with `smids`, warp_select.py): the
// blocks that run on some SMs, crossed with some warps of each.  The driver
// places a block at launch, so the run resolves the set: a traced block CLAIMS
// a place on its SM the first time one of its traced warps reaches a probe.
// The table is host-written, bound by __lis_kbox_select_sm, and read back:
//   [0]      the in-block warp mask
//   [1]      entries E (the highest chosen smid + 1)
//   [2]      N, the blocks an SM keeps
//   [3]      spare
//   [4 + s]  smid s's 1-based rank among the chosen SMs, 0 when not chosen
//   then per chosen SM: N owner words, each 0 or a block's linear id + 1, and
//   one witness word: the id + 1 of the first block that found every place taken.
// An owner word is written once, by a compare-and-swap from 0, so every lane
// and every warp of a block reads the same place, and a block that finds no
// place records nothing: the rows of two blocks never mix.
__device__ uint32_t *__lis_sel_sm = nullptr;

__device__ __forceinline__ int32_t __lis_row_sm(uint32_t *sel) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    uint32_t block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    uint32_t w = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) >> 5;
    uint32_t mask = sel[0];
    if (!((mask >> w) & 1u) || smid >= sel[1]) return -1;
    uint32_t rank = sel[4 + smid];
    if (!rank) return -1;
    const uint32_t n = sel[2], me = block + 1u;
    uint32_t *own = sel + 4 + sel[1] + (rank - 1u) * (n + 1u);
    for (uint32_t j = 0; j < n; j++) {
        uint32_t cur = own[j];
        if (cur == 0u) {
            cur = atomicCAS(&own[j], 0u, me);
            if (cur == 0u) cur = me;        // this thread took the place
        }
        if (cur == me)
            return (int32_t)(((rank - 1u) * n + j) * (uint32_t)__popc(mask)
                             + (uint32_t)__popc(mask & ((1u << w) - 1u)));
    }
    if (own[n] == 0u) own[n] = me;          // every place is another block's: the first such
    return -1;                              // block says so, and no later firing stores again
}

// The warp's row under the selection, or -1 when its probes record nothing.
// Row 0 is the single selected warp's; under -1 = all, a warp's row is its
// physical id.  Warp-uniform, so it can never diverge within a warp.
__device__ __forceinline__ int32_t __lis_row() {
    if (__lis_sel_sm) return __lis_row_sm(__lis_sel_sm);
    const uint32_t *sel = __lis_sel;
    if (!sel) {
        if (__lis_warp_sel < 0) return (int32_t)__lis_warp();
        return __lis_warp() == (uint32_t)__lis_warp_sel ? 0 : -1;
    }
    uint32_t block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    uint32_t w = (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) >> 5;
    uint32_t mask = sel[0];
    if (!((mask >> w) & 1u) || block >= sel[1]) return -1;
    uint32_t rank = sel[2 + block];
    if (!rank) return -1;
    return (int32_t)((rank - 1u) * (uint32_t)__popc(mask)
                     + (uint32_t)__popc(mask & ((1u << w) - 1u)));
}

// ---- every probe counter is a reservation that SATURATES at 2^31 ---------------
// The counters are u32 and every reservation used to add, so a launch that
// fired 2^32 times wrapped them.  The slot counter restarted inside the valid
// prefix and OVERWROTE real records, and the host then read a small count as
// a complete capture; a (warp, sub_id) first-K counter restarted under K and
// recorded again, as if those were early firings; the suppressed counter
// could read back as none.  A leader that finds the counter at or past
// LIS_COUNT_SAT now hands its slots straight back.  Once one reservation
// crosses the threshold every later one sees it (the counter never drops
// below it), so the counter stays within one in-flight reservation per
// resident warp of 2^31, far from the wrap, and the host reads a count at
// or past the threshold as "saturated": overflowed, true total unknown.
// Nothing changes below the threshold, which is where every capture that
// fits its capacity lives.
//
// __host__ too, over plain arithmetic in one thread, so a host program can
// check the rule without a GPU; the logic is shared, only the atomic is not.
#define LIS_COUNT_SAT 0x80000000u
#ifdef __CUDA_ARCH__
#define __LIS_FETCH_ADD(p, v) atomicAdd((p), (v))
#define __LIS_FETCH_SUB(p, v) atomicSub((p), (v))
#else
#define __LIS_FETCH_ADD(p, v) ((*(p) += (v)) - (v))
#define __LIS_FETCH_SUB(p, v) ((*(p) -= (v)) + (v))
#endif
__host__ __device__ __forceinline__ uint32_t __lis_reserve(uint32_t *count, uint32_t k) {
    uint32_t base = __LIS_FETCH_ADD(count, k);
    if (base >= LIS_COUNT_SAT)
        __LIS_FETCH_SUB(count, k);
    return base;
}

#if LIS_DEVICE_ITER_CAP > 0
// per-(warp, sub_id) probe-firing counters; zero-initialized on module load
// AND explicitly reset by the runner's attach step (a reused module must
// never inherit a previous launch's counts)
__device__ uint32_t __lis_iter_ct[LIS_CAP_MAX_WARPS * LIS_CAP_MAX_SUBS];

// true if this (warp, sub_id) is still under its first-K firing budget.
// Out-of-table warps/sub_ids are DROPPED (not left uncapped: the cap's
// whole promise is a bounded capture) and counted in __lis_supp, as is
// every beyond-K firing — the host reports the truncation, it is never
// silent.  `warp`/`sub_id`/`in` are uniform across the active subset, so
// the branches below cannot diverge within `mask`.
__device__ __forceinline__ bool __lis_under_cap(int sub_id, uint32_t warp) {
    // `warp` is the traced warp's row (__lis_row)
    bool in = warp < (uint32_t)LIS_CAP_MAX_WARPS
              && sub_id >= 0 && sub_id < LIS_CAP_MAX_SUBS;
    unsigned mask = __activemask();
    unsigned leader = __ffs(mask) - 1u;
    unsigned laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    uint32_t fires = 0;
    if (laneid == leader) {
        // saturating (__lis_reserve): past 2^31 a firing count stays past
        // every K, and the suppressed count reads as "at least 2^31"
        if (in)
            fires = __lis_reserve(&__lis_iter_ct[warp * LIS_CAP_MAX_SUBS + (uint32_t)sub_id], 1u);
        else if (__lis_supp)
            __lis_reserve(__lis_supp, 1u);
    }
    if (!in)
        return false;
    fires = __shfl_sync(mask, fires, (int)leader);
    if (fires >= (uint32_t)LIS_DEVICE_ITER_CAP) {
        if (laneid == leader && __lis_supp)
            __lis_reserve(__lis_supp, 1u);
        return false;
    }
    return true;
}
#endif

// ---- the record sequence, ONE copy ------------------------------------------------
// __lis_record is the whole probe: warp gate, first-K cap, warp-aggregated
// slot reservation, record store.  Both public spellings below call it, so
// there is exactly one implementation of what a record means.
template <typename T>
__device__ __forceinline__ T __lis_record(int sub_id, T value) {
    const int32_t row = __lis_row();
    if (row < 0)
        return value;   // out-of-scope warp: no atomics, no records, no cost
#if LIS_DEVICE_ITER_CAP > 0
    if (!__lis_under_cap(sub_id, (uint32_t)row)) return value; // beyond first-K: drop, stay silent
#endif
    // Warp-aggregated reservation: the LEADER of the converged subset
    // reserves popc(mask) slots with ONE atomic and lanes write at
    // base+rank — vs one atomic (and, before LIS_LIVE_READBACK, one system
    // fence) PER LANE. Reservation is exact, so the counter still equals
    // records-written (no gaps: the truncation-safe [u32 n][records] blob
    // and the overflow accounting both depend on that). Within a warp,
    // blocks of consecutive firings stay in program order, which is all the
    // per-warp iteration indexing reads from seq. Same opportunistic-subset
    // pattern as __lis_under_cap above.
    unsigned mask = __activemask();
    unsigned leader = __ffs(mask) - 1u;
    unsigned laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    uint32_t base = 0;
    const uint32_t k = __lis_nparts<T>();     // slots per lane: one per 8-byte part
    if (laneid == leader)
        base = __lis_reserve(__lis_count, k * (uint32_t)__popc(mask));
    base = __shfl_sync(mask, base, (int)leader);
    if (base >= LIS_COUNT_SAT)
        return value;   // saturated (__lis_reserve): capacity long exhausted,
                        // and the slots were handed back, so no record
    const uint32_t s = base + k * (uint32_t)__popc(mask & ((1u << laneid) - 1u));
    __lis_put(__lis_buf, s, LIS_TRACE_CAPACITY, __lis_tid(), sub_id, value);
#if LIS_LIVE_READBACK
    if (s < LIS_TRACE_CAPACITY)
        __threadfence_system();   // live host polling only: prompt visibility
#endif
    return value;
}

// __noinline__: inlining multiplies the full record sequence (warp gate +
// atomic + record store + fence, ~30 SASS instructions) into EVERY probe
// site — measured 6.7x text bloat on a probe-dense lab TU, enough to blow
// the MCP transport ceiling. A call site is a few instructions, probe cost
// is atomic-dominated either way, and value semantics are identical.
// This is the spelling the SPLITTER's instrument mode uses: hundreds of
// sites per kernel.
template <typename T>
__device__ __noinline__ T __lis_probe(int sub_id, T value) {
    return __lis_record(sub_id, value);
}

// ---- the copy a probe takes of a floating-point product ----------------------------
// A probe is a use of the value it takes, and nvcc fuses a product into the add that
// consumes it (one FFMA, one rounding) only while the product has no other use. So the
// splitter never probes a product itself: `vz += (GZ - k * vz) * DT` becomes
//
//   float t7 = t6 * DT; __lis_probe(11, __lis_rn_mul(t6, DT)); vz += t7;
//
// (t6 holding the sum GZ - k * vz), and the probe records the product rounded once, as the
// C++ sub-expression means it, while the kernel keeps the plain build's arithmetic
// (split_xform.Splitter._probe_product).
//
// The copy reads the product's operands again, so the splitter takes it only when neither
// operand may hold a product itself and both are float, double or integer values: literals,
// built-in variables, loads through a kernel's pointer parameter, sums. Every other product
// is left unprobed (a variable's, `vx * DT`, since vx may hold a product the compiler could
// still fuse; a template's; a half's; a long double's). __lis_rn_mul takes its operands by
// value, because a reference may not bind to a built-in variable (`threadIdx.x * 0.5f`), and
// multiplies them in the type `a * b` has, converting them as the usual arithmetic
// conversions do (`pa[i] * pd[i]` with a float and a double is a double product). Two plain
// overloads would make that call ambiguous.
//
// The copy must be a multiply the compiler can neither fuse into an add nor merge with the
// product. Upstream LLVM's NVPTX combining can turn both nvvm.mul.rn.f (behind __fmul_rn)
// and nvvm.mul.rn.d (behind __dmul_rn) back into a plain fmul, which CSE could then merge
// with the product (that table is LLVM's, not this repository's). nvcc kept __fmul_rn's
// multiply apart in case study 01-01's step_soa traced with 19d3fe6848's split: the trees
// that compute its six stored values held the same 7 FFMAs in the plain and the traced build
// (tests/test_trace_keeps_fma.py), though the whole traced kernel held 11, since ptxas may
// compute a fused value a second time for a probe that takes it. So float keeps __fmul_rn,
// which also rounds with .ftz under -ftz=true as the product does. No build has shown that for
// double, so double uses an inline mul.rn.f64, which no pass folds, and
// test_the_traced_build_keeps_a_double_product_fused_beside_its_copy checks it.
__device__ __forceinline__ float __lis_rn_mul_as(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double __lis_rn_mul_as(double a, double b) {
    double product;
    asm("mul.rn.f64 %0, %1, %2;" : "=d"(product) : "d"(a), "d"(b));
    return product;
}
template <typename A, typename B>
__device__ __forceinline__ auto __lis_rn_mul(A a, B b) -> decltype(a * b) {
    typedef decltype(a * b) P;
    return __lis_rn_mul_as((P)a, (P)b);
}

// ---- the INLINE probe, for the block-scoped trace --------------------------------
// inline_sass/tracepoints.py puts a handful of these around each __sass__
// block and at each __trace__ call.  It MUST inline: the inline-SASS engine
// refuses any function that contains a CALL, so the __noinline__ spelling
// above is simply not available in a patched kernel.
//
// Inlining makes SCOREBOARD PRESSURE the whole design.  The probe shares a
// function with a patched __sass__ block, and after the patch the
// scheduler-of-record must find legal control words for the WHOLE function.
// There are six barrier indices; a probe that spends four of them is a probe
// you can only afford one of.
//
// Measured on demo7_else (sm_120a, two blocks, five points):
//
//   __lis_probe inlined      ~110 rows/site, 7 memory ops.  Schedule failed
//                            with TWO probes in the kernel, at every tier.
//   one atomic + one store    ~29 rows/site.  Better, but ptxas expands EVERY
//                            spelling of an atomic -- C++, generic PTX asm,
//                            and explicit atom.global -- into its own
//                            warp-aggregated prefix scan: VOTEU + FLO + two
//                            POPCs + S2R LANEID + S2R LTMASK + SHFL.IDX.  The
//                            uniform-register consumers in that block are
//                            exactly what the schedule then failed on.
//   THIS                     no atomic at all.
//
// No atomic is possible because the slot is STATIC: every (point, iteration,
// thread) owns one, so no two lanes ever contend and there is nothing to
// serialise.  Per site that is one plain load, two plain stores, and the
// record store is a single 128-bit write.
//
// The cost of a static slot is that the buffer no longer records the order
// the probes fired in.  So the record carries SR_CLOCKLO instead -- one
// fixed-latency instruction, no memory.  Clocks are per-SM, and the capture
// is one warp by default, so the order is exact where a viewer reads it (a
// warp's rows) and never compared across SMs.  fired[] says how many times
// each point actually ran, so a truncated loop is reported, never silent.
//
// Value semantics are identical to __lis_probe: the argument comes back
// unchanged.

//: Threads captured. The slot index is `tid - LIS_TID_LO`, so this is also
//: the gate: a thread outside the window writes nothing. The host sets both
//: from the launch it chose (inline_sass/blocktrace.py).
#ifndef LIS_TID_LO
#define LIS_TID_LO 0u
#endif
#ifndef LIS_STRIDE
#define LIS_STRIDE 32u          // one warp
#endif
//: Firings kept per (point, thread). A point in a loop keeps its first
//: LIS_ITERS passes; fired[] still counts them all, so the host reports the
//: truncation.
#ifndef LIS_ITERS
#define LIS_ITERS 8u
#endif
//: Trace points in the plan. Sizes the fired[] table.
#ifndef LIS_POINTS
#define LIS_POINTS 64u
#endif
//: Slots per (point, iteration, thread): one per 8-byte part of a value. A
//: value with more parts than the build has refuses at compile time, naming
//: how many it needs, and the host builds again with them (blocktrace.py).
#ifndef LIS_PARTS
#define LIS_PARTS 1u
#endif

//: Buffer layout, all compile-time:
//:   [0, 16)                     header (u32 count, written by the attach
//:                               kernel; the rest reserved)
//:   [LIS_FIRED_OFF, ...)        u32 fired[LIS_POINTS][LIS_STRIDE]
//:   [LIS_REC_OFF, ...)          LisSlot rec[LIS_POINTS][LIS_ITERS][LIS_PARTS][LIS_STRIDE]
#define LIS_FIRED_OFF 16u
#define LIS_REC_OFF (LIS_FIRED_OFF + \
    ((4u * (LIS_POINTS) * (LIS_STRIDE) + 15u) / 16u) * 16u)
//: Total 16-byte slots after the header. The attach kernel writes this into
//: the header's count word, so the whole buffer comes back: with a static
//: layout there is no running count to read it from.
#define LIS_TOTAL_SLOTS ((LIS_REC_OFF - LIS_FIRED_OFF) / 16u + \
    (LIS_POINTS) * (LIS_ITERS) * (LIS_PARTS) * (LIS_STRIDE))

//: One block-trace record. 16 bytes, 16-aligned: ONE ST.E.128.
//: The slot POSITION carries the point, the iteration and the thread, which
//: is what leaves room for the clock.
struct __align__(16) LisSlot {
    uint32_t clk;      // SR_CLOCKLO at the probe
    uint32_t meta;     // the type word (__lis_word)
    uint64_t bits;     // raw value bits
};

//: Base of the block-trace buffer. ONE symbol, read through __ldg -- true
//: read-only for the whole launch (the attach kernel writes it in an earlier
//: one), so ptxas hoists a single load out of every probe in the kernel.
__device__ void *__lis_slots;

//: How to spell the linear thread id in the PROBE. The host knows the exact
//: launch, so it asks for the narrowest form that is correct for it — and a
//: narrower form is not a micro-optimisation here: the general one costs
//: three S2R, three S2UR, three LDCU and five IMAD, and the S2Rs are
//: variable-latency, so they eat the scoreboard indices the patched block
//: needs. Mode 1 and 2 reuse registers the kernel itself already computed.
//:   0  every launch shape (blockIdx/blockDim/gridDim, all three axes)
//:   1  1-D grid and block:  blockIdx.x * blockDim.x + threadIdx.x
//:   2  one block:           threadIdx.x
#ifndef LIS_TID_MODE
#define LIS_TID_MODE 0
#endif
//: 0 = every thread of the launch is inside the capture window, so the
//: range test (and its reconvergence block) compiles out entirely.
#ifndef LIS_GATE
#define LIS_GATE 1
#endif

__device__ __forceinline__ uint32_t __lis_ptid() {
#if LIS_TID_MODE == 2
    return threadIdx.x;
#elif LIS_TID_MODE == 1
    return blockIdx.x * blockDim.x + threadIdx.x;
#else
    return __lis_tid();
#endif
}

template <typename T>
__device__ __forceinline__ T __lis_probe_i(int sub_id, T value) {
    uint32_t t = __lis_ptid() - (uint32_t)(LIS_TID_LO);
#if LIS_GATE
    if (t < (uint32_t)(LIS_STRIDE)) {          // unsigned: also rejects tid < LO
#else
    {
#endif
        char *b = (char *)(unsigned long long)__ldg(
            reinterpret_cast<const unsigned long long *>(&__lis_slots));
        uint32_t *fired = (uint32_t *)(b + LIS_FIRED_OFF)
                          + (uint32_t)sub_id * (uint32_t)(LIS_STRIDE) + t;
#if LIS_ITERS > 1
        // FULL per-iteration capture: the slot index needs the count, so
        // the count has to be READ. That load is the single most expensive
        // thing a probe can do -- not in cycles, in SCHEDULABILITY: it is a
        // scoreboard dependency the patched function's schedule must cover,
        // and it is what made 9 of 15 demo kernels unschedulable (measured,
        // sm_120a). So it is opt-in, and a refusal says exactly this.
        uint32_t it = *fired;
        *fired = it + 1u;
        if (it < (uint32_t)(LIS_ITERS)) {
#else
        // The DEFAULT: one record slot per (point, thread), holding the
        // LAST firing, plus a fire-and-forget RED that counts every firing.
        // RED returns nothing, so nothing waits on it -- the probe still
        // costs no scoreboard read, and the host can still report exactly
        // how many times each point ran.
        const uint32_t it = 0u;
        asm volatile("red.add.u32 [%0], %1;" :: "l"(fired), "r"(1u) : "memory");
        {
#endif
            // a value of k 8-byte parts takes k slots; a build with too few
            // refuses, naming the slots it needs (up to 4: a wider value keeps
            // its first 32 bytes and says so)
            static_assert(__lis_nparts<T>() <= LIS_PARTS || LIS_PARTS >= 4u
                          || __lis_nparts<T>() > 2u,
                          "LIS_WIDE_VALUE LIS_PARTS=2: a traced value wider than one "
                          "probe slot; the block trace builds again with 2 per value");
            static_assert(__lis_nparts<T>() <= LIS_PARTS || LIS_PARTS >= 4u
                          || __lis_nparts<T>() <= 2u,
                          "LIS_WIDE_VALUE LIS_PARTS=4: a traced value wider than 16 "
                          "bytes; the block trace builds again with 4 slots per value");
            const uint32_t k = __lis_nparts<T>() < LIS_PARTS ? __lis_nparts<T>() : LIS_PARTS;
            const uint32_t clk = (uint32_t)clock();
            for (uint32_t j = 0; j < k; j++) {
                LisSlot r;
                r.clk = clk;
                r.meta = (uint32_t)__lis_meta(value, j, k);
                r.bits = __lis_part(value, j);
                *reinterpret_cast<LisSlot *>(
                    b + LIS_REC_OFF + 16ull *
                    (((((unsigned long long)(unsigned)sub_id * (LIS_ITERS) + it)
                       * (LIS_PARTS) + j) * (LIS_STRIDE)) + t)) = r;
            }
        }
    }
    return value;
}

// ---- host side (no __CUDA_ARCH__ guard: nvcc parses the whole TU in both passes) --
#include <cuda_runtime.h>
#include <cstdlib>

static LisRecord *__lis_h_buf = nullptr;     // mapped host buffer (host reads directly)
static uint32_t  *__lis_h_count = nullptr;   // mapped host counter

inline void lis_trace_init() {
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaHostAlloc((void **)&__lis_h_buf, (size_t)LIS_TRACE_CAPACITY * sizeof(LisRecord),
                  cudaHostAllocMapped);
    cudaHostAlloc((void **)&__lis_h_count, sizeof(uint32_t), cudaHostAllocMapped);
    *__lis_h_count = 0u;
    LisRecord *d_buf = nullptr; uint32_t *d_count = nullptr;
    cudaHostGetDevicePointer((void **)&d_buf, __lis_h_buf, 0);
    cudaHostGetDevicePointer((void **)&d_count, __lis_h_count, 0);
    cudaMemcpyToSymbol(__lis_buf, &d_buf, sizeof(d_buf));
    cudaMemcpyToSymbol(__lis_count, &d_count, sizeof(d_count));
    uint32_t *d_null = nullptr;      // legacy path: no suppressed counter
    cudaMemcpyToSymbol(__lis_supp, &d_null, sizeof(d_null));
}

inline uint32_t lis_trace_count() { return *(volatile uint32_t *)__lis_h_count; }

// Write the trace captured SO FAR to a flat binary file: [uint32 n][n * LisRecord].
// Safe to call while the kernel is still running (e.g. on deadlock). Returns total
// fires (may exceed n on overflow).
inline uint32_t lis_trace_dump(const char *path) {
    uint32_t count = lis_trace_count();
    uint32_t n = count < LIS_TRACE_CAPACITY ? count : LIS_TRACE_CAPACITY;
    FILE *f = fopen(path, "wb");
    fwrite(&n, sizeof(n), 1, f);
    fwrite(__lis_h_buf, sizeof(LisRecord), n, f);
    fclose(f);
    return count;
}
