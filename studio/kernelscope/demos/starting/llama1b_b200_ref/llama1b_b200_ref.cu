// =====================================================================================================================
// Llama 3.2 1B decode in CUDA — Standalone Pure-CUDA Reference for Llama-3.2-1B Dual-Die Single-GPU (1x B200) Decode
// =====================================================================================================================
//
// Independent, readable reference implementation of the exact 22-parameter `llama1b_b200_mk` ABI shared with
// the SASS megakernel (uncompressed 16.0 bpw BF16 weights on a SINGLE NVIDIA B200 dual-die GPU).
//
// Design:
//   - No inline SASS, tcgen05/TMEM, TMA, cluster DSMEM or L2 prefetching — plain CUDA C++ with FP32
//     dot-product accumulation and BF16 activation/KV boundaries matching the Llama-3.2-1B specification.
//   - Launches with the exact same grid/cluster/block/smem configuration as the SASS megakernel (148 persistent CTAs x
//     512 threads, cluster=[2,1,1]), enabling direct `ref_compare`.
//   - Uses L2-coherent (`ld.global.cg` / `st.global.cg`) scratch & KV accesses, `st.release.gpu` grid barriers,
//     cooperative SMEM `s_x[1024]` staging with 128-bit `uint4` weight loads, and fixed-order SMEM reductions (zero
//     floating-point `atomicAdd`), so repeated runs give identical results.
//   - Supports `mode & 1` (2x periodic layer weight reuse: `w_l = l % (n_layers / 2)` for even `n_layers`, spaced 8
//     layers / 464 MiB per die apart so every layer still streams cold from HBM3e while keeping total default plan
//     buffers well below the 2 GiB cap).
// =====================================================================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1000 && __CUDA_ARCH__ != 1030
#error "The Llama CUDA reference requires sm_100a/sm_103a (1x B200/B300); sm_120a lacks tcgen05/TMEM."
#endif

using bf16 = __nv_bfloat16;

constexpr uint32_t kMTile = 16;
constexpr uint32_t kStageBodyBytes = 32768;  // 16 rows x 1024 K x 2 B (BF16)
constexpr uint32_t kHidden = 2048;
constexpr float kRmsEps = 1e-5f;
constexpr float kAttnScale = 0.125f;         // 1 / sqrt(64)

constexpr uint32_t kStagesQkv = 192;
constexpr uint32_t kStagesO = 128;
constexpr uint32_t kStagesGu = 1024;
constexpr uint32_t kStagesDown = 512;
constexpr uint32_t kStagesPerLayer = kStagesQkv + kStagesO + kStagesGu + kStagesDown;  // 1,856

struct alignas(256) RefScratch {
  uint32_t bar_cnt;
  uint32_t bar_gen;
  uint32_t teardown_cnt;
  uint32_t best_tok;
  uint64_t best_key;
  uint32_t pad[58];
  bf16 h[kHidden];
  bf16 x_norm[kHidden];
  bf16 q[kHidden];
  bf16 attn_o[kHidden];
  bf16 mlp_h[8192];
};

__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_rel_gpu_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ bf16 ld_cg_bf16(const bf16* p) {
  uint16_t u;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(u) : "l"(p));
  return __ushort_as_bfloat16(u);
}

__device__ __forceinline__ void st_cg_bf16(bf16* p, bf16 v) {
  const uint16_t u = __bfloat16_as_ushort(v);
  asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(p), "h"(u) : "memory");
}

__device__ __forceinline__ uint32_t atom_acqrel_gpu_add(uint32_t* p, uint32_t v) {
  uint32_t prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev) : "l"(p), "r"(v) : "memory");
  return prev;
}

__device__ __forceinline__ uint64_t ld_acq_gpu_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void atom_rel_gpu_max_u64(uint64_t* p, uint64_t v) {
  asm volatile("atom.relaxed.gpu.global.max.u64 _, [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// Order-preserving total-order key for (logit, -token_id) argmax tie-breaking.
__device__ __forceinline__ uint64_t pack_argmax_key(float v, uint32_t tok) {
  v = v + 0.0f;  // canonicalize -0.0 to +0.0
  const uint32_t fu = __float_as_uint(v);
  const uint32_t ord = (fu & 0x80000000u) ? ~fu : (fu ^ 0x80000000u);
  return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - tok);
}

// Persistent GPU-coherent grid barrier across all 148 CTAs.
__device__ __forceinline__ void ref_grid_barrier(RefScratch* rs) {
  __syncthreads();
  if (threadIdx.x == 0u) {
    fence_acq_rel_gpu();
    const uint32_t gen = ld_acq_gpu_u32(&rs->bar_gen);
    if (atom_acqrel_gpu_add(&rs->bar_cnt, 1u) + 1u == gridDim.x) {
      st_rel_gpu_u32(&rs->bar_cnt, 0u);
      fence_acq_rel_gpu();
      st_release_gpu_u32(&rs->bar_gen, gen + 1u);
    } else {
      while (ld_acq_gpu_u32(&rs->bar_gen) == gen) {}
    }
  }
  __syncthreads();
}

__device__ __forceinline__ float ref_warp_sum(float v) {
#pragma unroll
  for (uint32_t off = 16u; off > 0u; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// Deterministic fixed-order reduction of 512 thread partial dots (32 threads per row r16 in 0..15).
__device__ __forceinline__ void ref_reduce_dot16(
    float s_dot[16][32], float s_acc[16], uint32_t tid, uint32_t r16, float acc, bool accum) {
  const uint32_t slot32 = ((tid >> 7) << 3) | ((tid >> 2) & 7u);
  s_dot[r16][slot32] = acc;
  __syncthreads();
  const uint32_t w = tid >> 5;
  const uint32_t l = tid & 31u;
  const float row_sum = ref_warp_sum(s_dot[w][l]);
  if (l == 0u) s_acc[w] = accum ? (s_acc[w] + row_sum) : row_sum;
  __syncthreads();
}

__device__ __forceinline__ float u16_bf16_to_f32(uint16_t u) {
  return __bfloat162float(__ushort_as_bfloat16(u));
}

// Dot product over one 16-row x 1024-K F=8 stage packed as [8(s), 4(q), 8(j), 4(r4), 2(half), 8(e)] BF16 (32 KiB).
// Stages x_stage[1024] once into SMEM via L2-coherent loads and reads weights via aligned 128-bit uint4 loads while
// preserving exact FP32 accumulation order.
__device__ __forceinline__ float ref_dot_stage_tile16(
    const uint8_t* __restrict__ w_die, uint32_t stage_idx,
    const bf16* __restrict__ x_stage, float s_x[1024], uint32_t tid, uint32_t& out_r16) {
  __syncthreads();
  s_x[tid] = __bfloat162float(ld_cg_bf16(&x_stage[tid]));
  s_x[tid + 512u] = __bfloat162float(ld_cg_bf16(&x_stage[tid + 512u]));
  __syncthreads();

  const uint32_t s_grp = tid >> 7;      // 0..3 -> handles s = s_grp*2 and s_grp*2+1
  const uint32_t t128 = tid & 127u;     // q*32 + j*4 + r4
  const uint32_t q = t128 >> 5;
  const uint32_t j = (t128 >> 2) & 7u;
  const uint32_t r4 = t128 & 3u;
  out_r16 = q * 4u + r4;

  const uint8_t* const body = w_die + static_cast<size_t>(stage_idx) * kStageBodyBytes;
  float acc = 0.0f;
#pragma unroll
  for (uint32_t ds = 0u; ds < 2u; ++ds) {
    const uint32_t s = s_grp * 2u + ds;
    const uint4* const wp4 = reinterpret_cast<const uint4*>(body + s * 4096u + t128 * 32u);
    const uint4 wlo = wp4[0];
    const uint4 whi = wp4[1];
    const uint32_t lo_w[4] = {wlo.x, wlo.y, wlo.z, wlo.w};
    const uint32_t hi_w[4] = {whi.x, whi.y, whi.z, whi.w};
    const uint32_t k0 = s * 128u + j * 8u;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t e = p * 2u;
      acc = fmaf(u16_bf16_to_f32(static_cast<uint16_t>(lo_w[p] & 0xFFFFu)), s_x[k0 + e], acc);
      acc = fmaf(u16_bf16_to_f32(static_cast<uint16_t>(hi_w[p] & 0xFFFFu)), s_x[k0 + 64u + e], acc);
      acc = fmaf(u16_bf16_to_f32(static_cast<uint16_t>(lo_w[p] >> 16)), s_x[k0 + e + 1u], acc);
      acc = fmaf(u16_bf16_to_f32(static_cast<uint16_t>(hi_w[p] >> 16)), s_x[k0 + 64u + e + 1u], acc);
    }
  }
  return acc;
}

// Decode one BF16 weight element (row r16 in 0..15, col k10 in 0..1023) from an F=8 weight stage for tied-embedding
// lookup from LM head weights.
__device__ __forceinline__ bf16 ref_decode_one_bf16(
    const uint8_t* __restrict__ w_die, uint32_t stage_idx, uint32_t r16, uint32_t k10) {
  const uint32_t q = r16 >> 2;
  const uint32_t r4 = r16 & 3u;
  const uint32_t s = k10 >> 7;
  const uint32_t half = (k10 >> 6) & 1u;
  const uint32_t j = (k10 >> 3) & 7u;
  const uint32_t e = k10 & 7u;
  const uint32_t t128 = (q << 5) | (j << 2) | r4;
  const bf16* const wp = reinterpret_cast<const bf16*>(
      w_die + static_cast<size_t>(stage_idx) * kStageBodyBytes + s * 4096u + t128 * 32u);
  return wp[half * 8u + e];
}

__device__ __forceinline__ void ref_rms_norm(
    const bf16* __restrict__ h_in, const bf16* __restrict__ nw_row,
    bf16* __restrict__ out, uint32_t tid) {
  __shared__ float s_part[16];
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  float sq = 0.0f;
  for (uint32_t k = tid; k < kHidden; k += blockDim.x) {
    const float v = __bfloat162float(ld_cg_bf16(&h_in[k]));
    sq = fmaf(v, v, sq);
  }
  sq = ref_warp_sum(sq);
  if (lane == 0u) s_part[warp] = sq;
  __syncthreads();
  if (warp == 0u) {
    float tot = (lane < 16u) ? s_part[lane] : 0.0f;
    tot = ref_warp_sum(tot);
    if (lane == 0u) s_part[0] = rsqrtf(tot * (1.0f / static_cast<float>(kHidden)) + kRmsEps);
  }
  __syncthreads();
  const float inv_rms = s_part[0];
  for (uint32_t k = tid; k < kHidden; k += blockDim.x) {
    const float v = __bfloat162float(ld_cg_bf16(&h_in[k])) * inv_rms * __bfloat162float(nw_row[k]);
    st_cg_bf16(&out[k], __float2bfloat16(v));
  }
}

extern "C" __global__ void __launch_bounds__(512, 1, 8)
llama1b_b200_mk(
    const __grid_constant__ CUtensorMap mw0,
    const __grid_constant__ CUtensorMap mw1,
    const __grid_constant__ CUtensorMap mkv0,
    const __grid_constant__ CUtensorMap mkv1,
    const bf16* __restrict__ w0, const bf16* __restrict__ w1,
    const bf16* __restrict__ norm_w, const bf16* __restrict__ rope,
    uint8_t* __restrict__ rw0, uint8_t* __restrict__ rw1,
    const uint8_t* __restrict__ sm_side,
    float* __restrict__ logits_out,
    uint32_t* __restrict__ out_tokens,
    uint32_t n_layers, uint32_t lm_tiles16,
    uint32_t off_act,
    uint32_t max_ctx, uint32_t pos, uint32_t token_id,
    uint32_t pf_window_units, uint32_t mode, uint32_t num_steps) {
  (void)mw0; (void)mw1; (void)mkv0; (void)mkv1;
  (void)sm_side; (void)pf_window_units;
  const uint32_t w_layers = ((mode & 1u) && ((n_layers & 1u) == 0u)) ? (n_layers >> 1) : n_layers;

  __shared__ float s_acc[16];
  __shared__ float s_dot[16][32];
  __shared__ union {
    float x[1024];
    float o_part[16][64];
  } s_shared;
  float* const s_x = s_shared.x;
  auto& s_o_part = s_shared.o_part;
  const uint32_t tid = threadIdx.x;
  const uint32_t cta = blockIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint8_t* const w0_u8 = reinterpret_cast<const uint8_t*>(w0);
  const uint8_t* const w1_u8 = reinterpret_cast<const uint8_t*>(w1);
  RefScratch* const rs = reinterpret_cast<RefScratch*>(rw0 + off_act);
  const uint32_t n_steps = (num_steps > 0u) ? num_steps : 1u;
  const uint32_t vocab_half = lm_tiles16 * kMTile;
  const uint32_t vocab = vocab_half * 2u;

  uint32_t cur_tok = token_id;
  for (uint32_t step = 0u; step < n_steps; ++step) {
    const uint32_t cur_pos = pos + step;

    // 1. Tied embedding lookup from LM head weights
    if (cta == 0u) {
      const uint32_t tok_owner = (cur_tok >= vocab_half) ? 1u : 0u;
      const uint8_t* const w_tok = tok_owner ? w1_u8 : w0_u8;
      const uint32_t local_row = cur_tok - tok_owner * vocab_half;
      const uint32_t tile_idx = local_row >> 4;
      const uint32_t r16 = local_row & 15u;
      for (uint32_t k = tid; k < kHidden; k += blockDim.x) {
        const uint32_t ks = k >> 10;
        const uint32_t k10 = k & 1023u;
        const uint32_t st = w_layers * kStagesPerLayer + tile_idx * 2u + ks;
        st_cg_bf16(&rs->h[k], ref_decode_one_bf16(w_tok, st, r16, k10));
      }
      if (tid == 0u) st_rel_gpu_u64(&rs->best_key, 0ull);
    }
    ref_grid_barrier(rs);

    // 2. Transformer layers (RMSNorm -> QKV -> RoPE -> GQA -> O -> RMSNorm -> SwiGLU -> Down)
    for (uint32_t l = 0u; l < n_layers; ++l) {
      if (cta == 0u) {
        ref_rms_norm(rs->h, norm_w + (2u * l) * kHidden, rs->x_norm, tid);
      }
      ref_grid_barrier(rs);

      // QKV projection (192 tiles: 0..95 on die 0 -> w0, 96..191 on die 1 -> w1)
      const uint32_t w_l = (l >= w_layers) ? (l - w_layers) : l;
      const uint32_t stg_l = w_l * kStagesPerLayer;
      for (uint32_t tile = cta; tile < 192u; tile += gridDim.x) {
        const uint32_t d = (tile >= 96u) ? 1u : 0u;
        const uint32_t t_loc = d ? (tile - 96u) : tile;
        const uint8_t* const wd = d ? w1_u8 : w0_u8;
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
          uint32_t r16 = 0u;
          const float acc = ref_dot_stage_tile16(
              wd, stg_l + t_loc * 2u + ks, rs->x_norm + ks * 1024u, s_x, tid, r16);
          ref_reduce_dot16(s_dot, s_acc, tid, r16, acc, ks > 0u);
        }
        if (tid < 16u) {
          const bf16 out_bf = __float2bfloat16(s_acc[tid]);
          const uint32_t r_glo = t_loc * 16u + tid;
          if (t_loc < 64u) {
            st_cg_bf16(&rs->q[d * 1024u + r_glo], out_bf);
          } else {
            const uint32_t is_v = (t_loc >= 80u) ? 1u : 0u;
            const uint32_t head_row = r_glo - (is_v ? 1280u : 1024u);
            const uint32_t kh_l = head_row >> 6;
            const uint32_t hd = head_row & 63u;
            const size_t l_off = static_cast<size_t>(l) * (2u * 4u * max_ctx * 64u * 2u);
            bf16* const kv_base = reinterpret_cast<bf16*>((d ? rw1 : rw0) + l_off);
            bf16* const dst = kv_base + ((is_v ? 4u : 0u) + kh_l) * (max_ctx * 64u) + cur_pos * 64u + hd;
            st_cg_bf16(dst, out_bf);
          }
        }
        __syncthreads();
      }
      ref_grid_barrier(rs);

      // RoPE on K[cur_pos] and Q across all 32 Q heads
      if (cta < 32u) {
        const uint32_t qh = cta;
        const uint32_t kv_h = qh >> 2;
        const uint32_t d_side = kv_h >> 2;
        const uint32_t kh_l = kv_h & 3u;
        const uint32_t kv_stride = max_ctx * 64u;
        bf16* const kv_base = reinterpret_cast<bf16*>(
            (d_side ? rw1 : rw0) + static_cast<size_t>(l) * (2u * 4u * kv_stride * 2u));
        bf16* const k_head = kv_base + kh_l * kv_stride;
        if (tid < 32u) {
          const float q0 = __bfloat162float(ld_cg_bf16(&rs->q[qh * 64u + tid]));
          const float q1 = __bfloat162float(ld_cg_bf16(&rs->q[qh * 64u + tid + 32u]));
          const float c = __bfloat162float(rope[cur_pos * 64u + tid]);
          const float s = __bfloat162float(rope[cur_pos * 64u + tid + 32u]);
          st_cg_bf16(&rs->q[qh * 64u + tid], __float2bfloat16(q0 * c - q1 * s));
          st_cg_bf16(&rs->q[qh * 64u + tid + 32u], __float2bfloat16(q1 * c + q0 * s));
          if ((qh & 3u) == 0u) {
            const float k0 = __bfloat162float(ld_cg_bf16(&k_head[cur_pos * 64u + tid]));
            const float k1 = __bfloat162float(ld_cg_bf16(&k_head[cur_pos * 64u + tid + 32u]));
            st_cg_bf16(&k_head[cur_pos * 64u + tid], __float2bfloat16(k0 * c - k1 * s));
            st_cg_bf16(&k_head[cur_pos * 64u + tid + 32u], __float2bfloat16(k1 * c + k0 * s));
          }
        }
      }
      ref_grid_barrier(rs);

      // GQA Attention across 32 Q heads (8 KV heads, 4 Q heads per KV head)
      if (cta < 32u) {
        const uint32_t qh = cta;
        const uint32_t kv_h = qh >> 2;
        const uint32_t d_side = kv_h >> 2;
        const uint32_t kh_l = kv_h & 3u;
        const uint32_t kv_stride = max_ctx * 64u;
        bf16* const kv_base = reinterpret_cast<bf16*>(
            (d_side ? rw1 : rw0) + static_cast<size_t>(l) * (2u * 4u * kv_stride * 2u));
        bf16* const k_head = kv_base + kh_l * kv_stride;
        bf16* const v_head = kv_base + (4u + kh_l) * kv_stride;
        if (cur_pos == 0u) {
          if (tid < 64u) st_cg_bf16(&rs->attn_o[qh * 64u + tid], ld_cg_bf16(&v_head[tid]));
        } else {
          __shared__ float s_max[16];
          __shared__ float s_sum[16];
          const float qv0 = __bfloat162float(ld_cg_bf16(&rs->q[qh * 64u + lane]));
          const float qv1 = __bfloat162float(ld_cg_bf16(&rs->q[qh * 64u + lane + 32u]));
          float loc_m = -1e30f;
          for (uint32_t t_step = warp; t_step <= cur_pos; t_step += 16u) {
            const float kd0 = __bfloat162float(ld_cg_bf16(&k_head[t_step * 64u + lane]));
            const float kd1 = __bfloat162float(ld_cg_bf16(&k_head[t_step * 64u + lane + 32u]));
            float dot = fmaf(qv0, kd0, qv1 * kd1);
            dot = ref_warp_sum(dot) * kAttnScale;
            loc_m = fmaxf(loc_m, dot);
          }
          if (lane == 0u) s_max[warp] = loc_m;
          __syncthreads();
          if (warp == 0u) {
            float m = (lane < 16u) ? s_max[lane] : -1e30f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            s_max[0] = m;
          }
          __syncthreads();
          const float m_all = s_max[0];
          float loc_l = 0.0f;
          float o0 = 0.0f;
          float o1 = 0.0f;
          for (uint32_t t_step = warp; t_step <= cur_pos; t_step += 16u) {
            const float kd0 = __bfloat162float(ld_cg_bf16(&k_head[t_step * 64u + lane]));
            const float kd1 = __bfloat162float(ld_cg_bf16(&k_head[t_step * 64u + lane + 32u]));
            float dot = fmaf(qv0, kd0, qv1 * kd1);
            dot = ref_warp_sum(dot) * kAttnScale;
            const float w = expf(dot - m_all);
            loc_l += w;
            const float vd0 = __bfloat162float(ld_cg_bf16(&v_head[t_step * 64u + lane]));
            const float vd1 = __bfloat162float(ld_cg_bf16(&v_head[t_step * 64u + lane + 32u]));
            o0 = fmaf(w, vd0, o0);
            o1 = fmaf(w, vd1, o1);
          }
          s_o_part[warp][lane] = o0;
          s_o_part[warp][lane + 32u] = o1;
          if (lane == 0u) s_sum[warp] = loc_l;
          __syncthreads();
          if (warp == 0u) {
            float ls = (lane < 16u) ? s_sum[lane] : 0.0f;
            ls = ref_warp_sum(ls);
            if (lane == 0u) s_sum[0] = 1.0f / ls;
          }
          __syncthreads();
          if (tid < 64u) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_o_part[w][tid];
            st_cg_bf16(&rs->attn_o[qh * 64u + tid], __float2bfloat16(sum * s_sum[0]));
          }
        }
      }
      ref_grid_barrier(rs);

      // O projection + residual (128 tiles, split-K across die 0 and die 1)
      for (uint32_t t = cta; t < 128u; t += gridDim.x) {
        uint32_t r0 = 0u, r1 = 0u;
        const float a0 = ref_dot_stage_tile16(w0_u8, stg_l + kStagesQkv + t, rs->attn_o, s_x, tid, r0);
        const float a1 = ref_dot_stage_tile16(w1_u8, stg_l + kStagesQkv + t, rs->attn_o + 1024u, s_x, tid, r1);
        ref_reduce_dot16(s_dot, s_acc, tid, r0, a0 + a1, false);
        if (tid < 16u) {
          const uint32_t r = t * 16u + tid;
          st_cg_bf16(&rs->h[r], __float2bfloat16(__bfloat162float(ld_cg_bf16(&rs->h[r])) + s_acc[tid]));
        }
        __syncthreads();
      }
      ref_grid_barrier(rs);

      // Post-attention RMSNorm
      if (cta == 0u) {
        ref_rms_norm(rs->h, norm_w + (2u * l + 1u) * kHidden, rs->x_norm, tid);
      }
      ref_grid_barrier(rs);

      // Gate + Up + SwiGLU (512 pairs: 0..255 on die 0, 256..511 on die 1)
      for (uint32_t p = cta; p < 512u; p += gridDim.x) {
        const uint32_t d = (p >= 256u) ? 1u : 0u;
        const uint32_t p_loc = d ? (p - 256u) : p;
        const uint8_t* const wd = d ? w1_u8 : w0_u8;
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
          uint32_t r16 = 0u;
          const float ag = ref_dot_stage_tile16(
              wd, stg_l + kStagesQkv + kStagesO + p_loc * 4u + ks, rs->x_norm + ks * 1024u, s_x, tid, r16);
          ref_reduce_dot16(s_dot, s_acc, tid, r16, ag, ks > 0u);
        }
        const float gate_v = (tid < 16u) ? s_acc[tid] : 0.0f;
        __syncthreads();
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
          uint32_t r16 = 0u;
          const float au = ref_dot_stage_tile16(
              wd, stg_l + kStagesQkv + kStagesO + p_loc * 4u + 2u + ks, rs->x_norm + ks * 1024u, s_x, tid, r16);
          ref_reduce_dot16(s_dot, s_acc, tid, r16, au, ks > 0u);
        }
        if (tid < 16u) {
          const float up_v = s_acc[tid];
          const float silu = gate_v / (1.0f + expf(-gate_v));
          st_cg_bf16(&rs->mlp_h[p * 16u + tid], __float2bfloat16(silu * up_v));
        }
        __syncthreads();
      }
      ref_grid_barrier(rs);

      // Down projection + residual (128 tiles, split-K across die 0 and die 1)
      for (uint32_t t = cta; t < 128u; t += gridDim.x) {
        const uint32_t d_base = stg_l + kStagesQkv + kStagesO + kStagesGu + t * 4u;
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
          uint32_t r0 = 0u, r1 = 0u;
          const float a0 = ref_dot_stage_tile16(w0_u8, d_base + ks, rs->mlp_h + ks * 1024u, s_x, tid, r0);
          const float a1 = ref_dot_stage_tile16(
              w1_u8, d_base + ks, rs->mlp_h + 4096u + ks * 1024u, s_x, tid, r1);
          ref_reduce_dot16(s_dot, s_acc, tid, r0, a0 + a1, ks > 0u);
        }
        if (tid < 16u) {
          const uint32_t r = t * 16u + tid;
          st_cg_bf16(&rs->h[r], __float2bfloat16(__bfloat162float(ld_cg_bf16(&rs->h[r])) + s_acc[tid]));
        }
        __syncthreads();
      }
      ref_grid_barrier(rs);
    }

    // 3. Final RMSNorm
    if (cta == 0u) {
      ref_rms_norm(rs->h, norm_w + (2u * n_layers) * kHidden, rs->x_norm, tid);
    }
    ref_grid_barrier(rs);

    // 4. Tied LM Head + greedy argmax (+ logits_out on the final step)
    float my_v = -1e30f;
    uint32_t my_t = 0u;
    const uint32_t tot_lm_tiles = lm_tiles16 * 2u;
    for (uint32_t tile = cta; tile < tot_lm_tiles; tile += gridDim.x) {
      const uint32_t d = (tile >= lm_tiles16) ? 1u : 0u;
      const uint32_t t_loc = d ? (tile - lm_tiles16) : tile;
      const uint8_t* const wd = d ? w1_u8 : w0_u8;
      for (uint32_t ks = 0u; ks < 2u; ++ks) {
        uint32_t r16 = 0u;
        const float al = ref_dot_stage_tile16(
            wd, w_layers * kStagesPerLayer + t_loc * 2u + ks, rs->x_norm + ks * 1024u, s_x, tid, r16);
        ref_reduce_dot16(s_dot, s_acc, tid, r16, al, ks > 0u);
      }
      if (tid < 16u) {
        const float lg = s_acc[tid];
        const uint32_t tok_id = d * vocab_half + t_loc * 16u + tid;
        if (step + 1u == n_steps && tok_id < vocab) logits_out[tok_id] = lg;
        if (lg > my_v || (lg == my_v && tok_id < my_t)) {
          my_v = lg;
          my_t = tok_id;
        }
      }
      __syncthreads();
    }
    if (tid < 32u) {
      for (uint32_t off = 16u; off > 0u; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, my_v, off);
        const uint32_t ot = __shfl_xor_sync(0xffffffffu, my_t, off);
        if (ov > my_v || (ov == my_v && ot < my_t)) {
          my_v = ov;
          my_t = ot;
        }
      }
      if (tid == 0u) atom_rel_gpu_max_u64(&rs->best_key, pack_argmax_key(my_v, my_t));
    }
    ref_grid_barrier(rs);
    const uint64_t kw = ld_acq_gpu_u64(&rs->best_key);
    cur_tok = 0xFFFFFFFFu - static_cast<uint32_t>(kw);
    if (cta == 0u && tid == 0u && step < 256u) {
      out_tokens[step] = cur_tok;
    }
    ref_grid_barrier(rs);
  }

  // Clean scratch state for repeated runs
  __syncthreads();
  if (tid == 0u) {
    fence_acq_rel_gpu();
    if (atom_acqrel_gpu_add(&rs->teardown_cnt, 1u) + 1u == gridDim.x) {
      st_rel_gpu_u32(&rs->bar_cnt, 0u);
      st_rel_gpu_u32(&rs->bar_gen, 0u);
      st_rel_gpu_u32(&rs->teardown_cnt, 0u);
      st_rel_gpu_u64(&rs->best_key, 0ull);
      fence_acq_rel_gpu();
    }
  }
}
