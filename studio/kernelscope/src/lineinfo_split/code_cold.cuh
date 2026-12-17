// KernelScope's code-cold prologue, record version 1 (help {topic: "code_cold"}). Paste it above
// the kernel unchanged: its __sass__ block must be in the file KernelScope builds.
//
// ks_code_cold(rec, rec_words, flush, flush_bytes, code_bytes, level), called first by every
// thread of every CTA of a cooperative launch, sets where the kernel's code from the prologue's
// LEPC row on (code_bytes of it) is fetched from, inside this launch, then meets every CTA at a
// grid barrier and returns, so the code after the call starts from that state. The levels:
//
//   KS_COLD_OFF      0  nothing is prepared: only the probe and the barriers run
//   KS_COLD_NEAR_L2  1  the code in L2 near every SM that runs it, the instruction caches cold
//   KS_COLD_FAR_L2   2  the code in L2 by bulk prefetch, which a B200 reads at the far rate
//   KS_COLD_DRAM     3  the code in no cache
//
// Every level but OFF first runs an evictor of KS_CC_EVICT_PARTS x 16 KB of other code, split
// over the CTA's warps (a B200 has about 32 KB of instruction cache per TPC and 128 KB per GPC),
// then reads flush_bytes of `flush` (L2: give two L2 sizes or more), then warms the code. NEAR
// loads each 32-byte sector from every CTA, so each die that runs the code loaded it itself;
// FAR bulk-prefetches it and waits 4 us for the lines to land. A grid barrier (cooperative_groups'
// grid sync, which traps in a launch that is not cooperative) follows each step. The flush
// evicts the kernel's data from L2 too.
//
// The probe: thread 0 of every CTA then runs 9 KB of code inside the prepared range for the
// first time and times its last 8 KB (the first KB is skipped, since a branch landing
// prefetches about 1 KB). The probe ends 12 to 13 KB after the LEPC row, so code_bytes must reach
// past it. A run's
// reply turns the times into the level each CTA's probe found the code at (`code_cold`), when
// the plan lists the record buffer under `probes`.
//
// The record, rec_words >= KS_CC_HEAD + 2 per CTA of u64:
//   0  KS_CC_MAGIC, written last, by CTA 0       1  unused (0)
//   2  level | flags << 32                       3  the address of the LEPC row
//   4  code bytes prepared   5  flush bytes   6  evictor bytes   7  probe bytes | lead-in << 32
//   8  CTAs                  9..13  CTA 0's %globaltimer at entry and after each barrier
//   14 0 (a sink that keeps the evictor and probe code live)   15  unused
//   16 + 2c      CTA c's probe: cycles | smid << 32 | locality domain << 48 | 1 << 63
//   16 + 2c + 1  CTA c's probe: wall ns | lead-in cycles << 32
#ifndef KS_CODE_COLD_CUH
#define KS_CODE_COLD_CUH

#include <cooperative_groups.h>

#define KS_COLD_OFF 0
#define KS_COLD_NEAR_L2 1
#define KS_COLD_FAR_L2 2
#define KS_COLD_DRAM 3
#ifndef KS_CC_EVICT_PARTS
#define KS_CC_EVICT_PARTS 12
#endif
#define KS_CC_MAGIC 0x4b53434f4c440001ull  // "KSCOLD", version 1
#define KS_CC_HEAD 16
#define KS_CC_FLAG_RECORD_SHORT 2u
#define KS_CC_FLAG_NO_CODE_BYTES 4u
#define KS_CC_FLAG_NO_FLUSH 8u

typedef unsigned long long ks_u64;

__device__ __forceinline__ ks_u64 ks_cc_gtime() {
  ks_u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
  return t;
}

// 8 FFMAs over 8 accumulators: 128 bytes of code, which one warp issues at one a cycle when hot
#define KS_CC_F8                                                                         \
  "fma.rn.f32 %0, %0, %8, %9;\n\tfma.rn.f32 %1, %1, %8, %9;\n\t"                         \
  "fma.rn.f32 %2, %2, %8, %9;\n\tfma.rn.f32 %3, %3, %8, %9;\n\t"                         \
  "fma.rn.f32 %4, %4, %8, %9;\n\tfma.rn.f32 %5, %5, %8, %9;\n\t"                         \
  "fma.rn.f32 %6, %6, %8, %9;\n\tfma.rn.f32 %7, %7, %8, %9;\n\t"
#define KS_CC_1K KS_CC_F8 KS_CC_F8 KS_CC_F8 KS_CC_F8 KS_CC_F8 KS_CC_F8 KS_CC_F8 KS_CC_F8
#define KS_CC_8K KS_CC_1K KS_CC_1K KS_CC_1K KS_CC_1K KS_CC_1K KS_CC_1K KS_CC_1K KS_CC_1K
#define KS_CC_16K KS_CC_8K KS_CC_8K
#define KS_CC_ACC(a)                                                                     \
  "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]),    \
      "+f"(a[7])

__device__ __forceinline__ void ks_code_cold(ks_u64* rec, ks_u64 rec_words, const void* flush,
                                             ks_u64 flush_bytes, ks_u64 code_bytes, int level) {
  if (rec_words < KS_CC_HEAD) __trap();
  cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  const ks_u64 ncta = (ks_u64)gridDim.x * gridDim.y * gridDim.z;
  const ks_u64 cta = blockIdx.x + (ks_u64)gridDim.x * (blockIdx.y + (ks_u64)gridDim.y * blockIdx.z);
  const unsigned tid = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const unsigned nthr = blockDim.x * blockDim.y * blockDim.z;
  const unsigned warp = tid >> 5, nwarps = (nthr + 31) >> 5;
  const bool lead = tid == 0;
  ks_u64 when[5];
  when[0] = ks_cc_gtime();
  // runtime values, so ptxas cannot fold the FFMAs; the sink keeps them live
  float m = __int_as_float(0x3f800001 + level), b = __int_as_float(0x3c000001 + level);
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = m * (float)i;
  unsigned sink = 0;

  if (level != KS_COLD_OFF) {
    // the evictor: part p runs on warp p % nwarps, so every SM fetches all of it
#pragma unroll
    for (int p = 0; p < KS_CC_EVICT_PARTS; ++p) {
      if ((unsigned)p % nwarps == warp) {
        asm volatile(KS_CC_16K : KS_CC_ACC(acc), "+f"(m), "+f"(b)::"memory");
      }
    }
  }
  grid.sync();
  when[1] = ks_cc_gtime();

  // the prepared range starts at this row
  ks_u64 pc;
  __sass__(out_64(pc)) {
    LEPC $pc, 0x0
  }
  // the code after the barrier reads the address back from shared memory, so nothing ptxas
  // keeps from the block's marker code reaches it
  __shared__ ks_u64 ks_cc_pc;
  if (lead) ks_cc_pc = pc;
  if (level != KS_COLD_OFF && flush != nullptr) {
    // each thread reads 128-byte chunks of the flush buffer (one base address, 8 loads in
    // flight), the grid's threads taking every chunk in turn
    const uint4* f = (const uint4*)flush;
    const ks_u64 chunks = flush_bytes / 128, stride = ncta * nthr;
    uint4 x = make_uint4(0, 0, 0, 0);
    for (ks_u64 c = cta * nthr + tid; c < chunks; c += stride) {
      const uint4* p = f + 8 * c;
      uint4 v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = __ldcg(p + j);
#pragma unroll
      for (int j = 0; j < 8; ++j) x.x ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
      // a use of p after the loads keeps its register live past them, so no load is given it
      // as a destination while the others read it as their address
      x.y += (unsigned)(size_t)p ^ x.x;
    }
    sink ^= x.x ^ x.y;
  }
  grid.sync();
  when[2] = ks_cc_gtime();
  pc = *(volatile ks_u64*)&ks_cc_pc;

  const ks_u64 bytes = code_bytes & ~15ull;
  if (level == KS_COLD_NEAR_L2) {
    // one load per 32-byte sector, from the sector the LEPC row is in (which can start 16 bytes
    // before it) to the range's end, by every CTA, so each die that runs the code loads it
    // itself. An RTX PRO 6000 fills only the sector a load misses: one load per 128-byte line
    // left its code at the DRAM rate. One load at a time (#pragma unroll 1 and the sink's wait
    // on it), since a load given another in-flight load's address register refused on sm_120a
    //
    const ks_u64 end = pc + bytes;
#pragma unroll 1
    for (ks_u64 a = (pc & ~31ull) + (ks_u64)tid * 32; a < end; a += (ks_u64)nthr * 32) {
      unsigned v;
      asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
      sink ^= v;
    }
  } else if (level == KS_COLD_FAR_L2 && cta == 0) {
    for (ks_u64 off = (ks_u64)tid * 4096; off < bytes; off += (ks_u64)nthr * 4096) {
      const unsigned n = (unsigned)(bytes - off < 4096 ? bytes - off : 4096);
#if __CUDA_ARCH__ >= 900
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(pc + off), "r"(n) : "memory");
#else
      for (unsigned k = 0; k < n; k += 32)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pc + off + k) : "memory");
#endif
    }
    // a prefetch says nothing when it lands: give the lines 4 us before the probe
    const ks_u64 t = ks_cc_gtime();
    while (ks_cc_gtime() - t < 4000) {
    }
  }
  grid.sync();
  when[3] = ks_cc_gtime();

  ks_u64 c0 = 0, c1 = 0, c2 = 0, g1 = 0, g2 = 0;
  if (lead) {
    // the probe: 1 KB lead-in, then 8 KB timed, code this launch has not run. One thread runs
    // it: a fetch costs a warp what it costs one thread, and a warp the grid sync left diverged
    // would run it twice over, the second time from a warm cache
    asm volatile(
        "mov.u64 %10, %%clock64;\n\t" KS_CC_1K
        "mov.u64 %11, %%clock64;\n\tmov.u64 %13, %%globaltimer;\n\t" KS_CC_8K
        "mov.u64 %12, %%clock64;\n\tmov.u64 %14, %%globaltimer;"
        : KS_CC_ACC(acc), "+f"(m), "+f"(b), "=l"(c0), "=l"(c1), "=l"(c2), "=l"(g1), "=l"(g2)::"memory");
  }
  grid.sync();
  when[4] = ks_cc_gtime();

  if (lead && KS_CC_HEAD + 2 * cta + 1 < rec_words) {
    unsigned smid, domain = 0x7f;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
#if __CUDA_ARCH__ >= 1000 && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm volatile("mov.u32 %0, %%locality_domain_id;" : "=r"(domain));
#endif
    rec[KS_CC_HEAD + 2 * cta] = (c2 - c1) & 0xffffffffull | (ks_u64)(smid & 0xffff) << 32 |
                                (ks_u64)(domain & 0x7f) << 48 | 1ull << 63;
    rec[KS_CC_HEAD + 2 * cta + 1] = (g2 - g1) & 0xffffffffull | (c1 - c0) << 32;
  }
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s += acc[i];
  if (cta == 0 && lead) {
    unsigned flags = 0;
    if (KS_CC_HEAD + 2 * ncta > rec_words) flags |= KS_CC_FLAG_RECORD_SHORT;
    if (bytes == 0 && (level == KS_COLD_NEAR_L2 || level == KS_COLD_FAR_L2))
      flags |= KS_CC_FLAG_NO_CODE_BYTES;
    if (level != KS_COLD_OFF && (flush == nullptr || flush_bytes < 128))
      flags |= KS_CC_FLAG_NO_FLUSH;
    rec[1] = 0;
    rec[2] = (ks_u64)(unsigned)level | (ks_u64)flags << 32;
    rec[3] = pc;
    rec[4] = bytes;
    rec[5] = flush_bytes;
    rec[6] = (level != KS_COLD_OFF ? KS_CC_EVICT_PARTS : 0) * 16384ull;
    rec[7] = 8192ull | 1024ull << 32;
    rec[8] = ncta;
#pragma unroll
    for (int i = 0; i < 5; ++i) rec[9 + i] = when[i];
    rec[14] = (__float_as_uint(s) == 0x7fc00001u && sink == 0x12345u) ? 1 : 0;
    __threadfence();
    rec[0] = KS_CC_MAGIC;
  }
  __syncwarp();  // converge before returning; the code after the call should still start with its own
}
#endif  // KS_CODE_COLD_CUH
