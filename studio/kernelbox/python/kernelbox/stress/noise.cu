// Stress-validator device kernels: proven co-resident noise, its gate, and an
// occupancy census. Built by noise_build.py (`nvcc -arch=<sm> -cubin -O3
// noise.cu`, sha256 of source and cubin pinned). The `noise` and `gate`
// bodies are ported verbatim from analysis/stall_fuzz/generalize/pnoise.cu
// (product code may not import analysis/ code, root CLAUDE.md AGENTS rule):
// the co-resident noise plus a per-launch proof that it ran beside the cell.
// `occ_probe` is new: it measures the max CTAs of a given (block, dynamic
// smem) the driver keeps resident per SM, so a shape's CTAs/SM is MEASURED,
// not only modelled (the driver picks the L1/shared carveout).
//
// The proof state `st` (STATE_WORDS words, zeroed each run by the repeat
// path) is a JUDGED output compared on the GPU against a stamped reference:
//   st[0]  noise CTAs started      st[1]  noise CTAs that left their loop
//   st[2]  GATE_IN magic           st[3]  expected noise CTAs (param)
//   st[4]  SMs (param)             st[5]  started, seen by gate(0)
//   st[6]  left, seen by gate(0)   st[7]  SMs in [0, nsm) hosting >= 1 noise CTA
//   st[8]  census entries >= nsm that are nonzero (0: %smid is dense)
//   st[9]  gate(0) timed out       st[10] GATE_OUT magic
//   st[11] started, seen by gate(1) st[12] left, seen by gate(1)
//   st[13] SMs in [0, nsm) whose noise-CTA count is not expect/nsm (0: exactly
//          noise_k on every SM, so the cell's residency beside it is the planned one)
#define GATE_IN_MAGIC 0x9A7E0001u
#define GATE_OUT_MAGIC 0x9A7E0002u

extern "C" __global__ void noise(unsigned* buf, volatile unsigned* flag, unsigned words, unsigned* census,
                                 unsigned* st) {
  __shared__ unsigned s[1024];
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  if (threadIdx.x == 0) {
    unsigned smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
    atomicAdd(&census[smid & 1023u], 1u);
    __threadfence();
    atomicAdd(&st[0], 1u);
  }
  unsigned x = threadIdx.x * 2654435761u + blockIdx.x * 40503u + 1u;
  s[threadIdx.x] = x; s[threadIdx.x + 256] = x >> 3; s[threadIdx.x + 512] = x * 3u; s[threadIdx.x + 768] = x ^ 0x55u;
  __syncthreads();
  for (;;) {
    for (int i = 0; i < 64; ++i) {
      x = x * 1664525u + 1013904223u;
      unsigned idx = (x ^ (unsigned)i) & (words - 1u);
      atomicAdd(&buf[idx], 1u);
      s[(threadIdx.x + x) & 1023u] ^= buf[(idx * 7u) & (words - 1u)];
      if (x & 0x100u) __nanosleep(x & 0x3ffu);
      if ((i & 7) == 0) __syncthreads();
      x += s[(x >> 5) & 1023u];
    }
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    if (__syncthreads_or(*flag != 0u || (t - t0) > 100000000ull)) break;
  }
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(&st[1], 1u);
  }
  buf[blockIdx.x & (words - 1u)] = s[threadIdx.x];
}

// phase 0 (before the cell) / 1 (after it) / 2 (the arm: nothing); one thread works
extern "C" __global__ void gate(volatile unsigned* st, const volatile unsigned* census, unsigned phase,
                                unsigned expect, unsigned nsm, unsigned timeout_ns) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (phase == 0u) {
    unsigned long long t0, t;
    unsigned timed_out = 0u;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    while (st[0] < expect) {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      if (t - t0 > (unsigned long long)timeout_ns) { timed_out = 1u; break; }
      __nanosleep(200);
    }
    __threadfence();
    unsigned started = st[0], left = st[1];
    unsigned hosted = 0u, beyond = 0u, uneven = 0u;
    unsigned per = (nsm != 0u && expect % nsm == 0u) ? expect / nsm : 0xFFFFFFFFu;
    for (unsigned i = 0; i < 1024u; ++i) {
      unsigned c = census[i];
      if (i < nsm) { hosted += (c != 0u) ? 1u : 0u; uneven += (c != per) ? 1u : 0u; }
      else beyond += (c != 0u) ? 1u : 0u;
    }
    st[3] = expect; st[4] = nsm; st[5] = started; st[6] = left;
    st[7] = hosted; st[8] = beyond; st[9] = timed_out;
    st[13] = uneven;
    __threadfence();
    st[2] = GATE_IN_MAGIC;
  } else if (phase == 1u) {
    __threadfence();
    unsigned started = st[0], left = st[1];
    st[11] = started; st[12] = left;
    __threadfence();
    st[10] = GATE_OUT_MAGIC;
  }
}

// Occupancy census: launched with the SAME block and dynamic shared memory
// as a shape (so the driver's L1/shared carveout and per-CTA budget match),
// it records the max number of its CTAs concurrently resident per SM.
// Thread 0 of each CTA bumps a live counter on its %smid, records the peak
// with atomicMax, spins on %globaltimer so CTAs overlap, then decrements.
// `peak[smid]` is then the most CTAs seen resident together on that SM.
// `live` must be zeroed by the caller; `peak` too. Limitation: this probe's
// own registers and STATIC shared memory are its own, not the cell's, so it
// reflects the dynamic-smem carveout and the block, not a cell whose
// registers or static smem would limit it lower; the model covers those.
extern "C" __global__ void occ_probe(unsigned* live, unsigned* peak, unsigned spin_ns) {
  // every thread stays until thread 0 is done: a warp that exits early frees
  // its slot and the SM seats more CTAs than it could hold (13 of 12 seen)
  if (threadIdx.x == 0) {
    unsigned smid; asm("mov.u32 %0, %%smid;" : "=r"(smid));
    smid &= 1023u;
    unsigned cur = atomicAdd(&live[smid], 1u) + 1u;
    atomicMax(&peak[smid], cur);
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < (unsigned long long)spin_ns);
    __threadfence();
    atomicSub(&live[smid], 1u);
  }
  __syncthreads();
}
