// TUTORIAL: scheduling. Scheduling: an RNN step on the tensor cores.
// U h as two HMMA chains: why NOPs sit between dependent HMMAs, and three ways to win the
// cycles back. Chapter 1 needs no GPU; the version chip resets to "original".
// 1 look  2 twin  3 order  4 below NVIDIA  5 cycles  6 spans

#include <cuda_fp16.h>

#define H 64    // hidden units
#define NS 16   // sequences per four-warp group

// The twin's HMMA, through mma.sync.
__device__ __forceinline__ float4 mma(uint4 a, uint2 b, float4 c) {
    float4 d;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y),
          "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
    return d;
}

// tanh.approx: one MUFU.TANH row.
__device__ __forceinline__ float tanh_fast(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// This lane's A fragment of U's 16 x 16 tile at (m0, k0).
__device__ __forceinline__ uint4 u_tile(const __half* U, int m0, int k0, int g, int q) {
    const unsigned* r = reinterpret_cast<const unsigned*>(U + (m0 + g) * H + k0) + q;
    return make_uint4(r[0], r[4 * H], r[4], r[4 * H + 4]);
}

// This lane's B fragment of h's 16 x 8 tile at unit k0.
__device__ __forceinline__ uint2 h_tile(const unsigned* r, int k0) {
    return make_uint2(r[k0 / 2], r[k0 / 2 + 4]);
}

// h = tanh(U h + c) for T steps; y gets every step's h.
extern "C" __global__ void __launch_bounds__(256)
rnn_steps(const __half* __restrict__ U, const float* __restrict__ c,
          const float* __restrict__ h0, float* __restrict__ y, int B, int T) {
    __shared__ __align__(16) __half hs[2][2][NS][H + 8];  // [group][t & 1], padded
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int grp = warp / 4, m0 = 16 * (warp % 4);
    const int g = lane / 4, q = lane % 4;
    const int s0 = (blockIdx.x * (blockDim.x / 128) + grp) * NS;
    // sa holds sequences 0-7, sb 8-15.
    const int at = (s0 + 2 * q) * H + m0 + g;
    const uint4 u0 = u_tile(U, m0, 0, g, q), u1 = u_tile(U, m0, 16, g, q),
                u2 = u_tile(U, m0, 32, g, q), u3 = u_tile(U, m0, 48, g, q);
    const float* cp = c + at;
    const float4 ca = make_float4(cp[0], cp[H], cp[8], cp[H + 8]);
    cp += 8 * H;
    const float4 cb = make_float4(cp[0], cp[H], cp[8], cp[H + 8]);
    for (int i = threadIdx.x % 128; i < NS * H; i += 128)
        hs[grp][0][i / H][i % H] = __float2half_rn(h0[s0 * H + i]);
    __syncthreads();

#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const unsigned* ra = reinterpret_cast<const unsigned*>(hs[grp][t & 1][g]) + q;
        const unsigned* rb = ra + 8 * (H + 8) / 2;   // sequence g + 8
        const uint2 ha0 = h_tile(ra, 0), ha1 = h_tile(ra, 16),
                    ha2 = h_tile(ra, 32), ha3 = h_tile(ra, 48);
        const uint2 hb0 = h_tile(rb, 0), hb1 = h_tile(rb, 16),
                    hb2 = h_tile(rb, 32), hb3 = h_tile(rb, 48);
        float4 sa = ca, sb = cb;
        __ref__ {
            sa = mma(u0, ha0, sa);
            sa = mma(u1, ha1, sa);
            sa = mma(u2, ha2, sa);
            sa = mma(u3, ha3, sa);
            sb = mma(u0, hb0, sb);
            sb = mma(u1, hb1, sb);
            sb = mma(u2, hb2, sb);
            sb = mma(u3, hb3, sb);
        } else {
            __sass__(in_128(u0), in_128(u1), in_128(u2), in_128(u3),
                     in_64(ha0), in_64(ha1), in_64(ha2), in_64(ha3),
                     in_64(hb0), in_64(hb1), in_64(hb2), in_64(hb3),
                     inout_128(sa), inout_128(sb)) {
                HMMA.16816.F32 $sa, $u0, $ha0, $sa
                HMMA.16816.F32 $sa, $u1, $ha1, $sa
                HMMA.16816.F32 $sa, $u2, $ha2, $sa
                HMMA.16816.F32 $sa, $u3, $ha3, $sa
                HMMA.16816.F32 $sb, $u0, $hb0, $sb
                HMMA.16816.F32 $sb, $u1, $hb1, $sb
                HMMA.16816.F32 $sb, $u2, $hb2, $sb
                HMMA.16816.F32 $sb, $u3, $hb3, $sb
            }
        }
        const float4 va = make_float4(tanh_fast(sa.x), tanh_fast(sa.y),
                                      tanh_fast(sa.z), tanh_fast(sa.w));
        const float4 vb = make_float4(tanh_fast(sb.x), tanh_fast(sb.y),
                                      tanh_fast(sb.z), tanh_fast(sb.w));
        float* yt = y + (size_t)t * B * H + at;
        yt[0] = va.x;  yt[H] = va.y;  yt[8] = va.z;  yt[H + 8] = va.w;
        yt += 8 * H;
        yt[0] = vb.x;  yt[H] = vb.y;  yt[8] = vb.z;  yt[H + 8] = vb.w;
        __half (*hn)[H + 8] = hs[grp][(t + 1) & 1];
        hn[2 * q][m0 + g] = __float2half_rn(va.x);
        hn[2 * q + 1][m0 + g] = __float2half_rn(va.y);
        hn[2 * q][m0 + g + 8] = __float2half_rn(va.z);
        hn[2 * q + 1][m0 + g + 8] = __float2half_rn(va.w);
        hn[2 * q + 8][m0 + g] = __float2half_rn(vb.x);
        hn[2 * q + 9][m0 + g] = __float2half_rn(vb.y);
        hn[2 * q + 8][m0 + g + 8] = __float2half_rn(vb.z);
        hn[2 * q + 9][m0 + g + 8] = __float2half_rn(vb.w);
        __syncthreads();
    }
}

// clk gets the cycles of one step's eight HMMAs: your block's here, nvcc's in the twin.
extern "C" __global__ void chain_clock(const __half* __restrict__ U, const __half* __restrict__ h,
                                       float* __restrict__ d, unsigned* __restrict__ clk) {
    const int lane = threadIdx.x % 32, g = lane / 4, q = lane % 4;
    const uint4 u0 = u_tile(U, 0, 0, g, q), u1 = u_tile(U, 0, 16, g, q),
                u2 = u_tile(U, 0, 32, g, q), u3 = u_tile(U, 0, 48, g, q);
    const unsigned* ra = reinterpret_cast<const unsigned*>(h + g * H) + q;
    const unsigned* rb = ra + 8 * H / 2;
    const uint2 ha0 = h_tile(ra, 0), ha1 = h_tile(ra, 16),
                ha2 = h_tile(ra, 32), ha3 = h_tile(ra, 48);
    const uint2 hb0 = h_tile(rb, 0), hb1 = h_tile(rb, 16),
                hb2 = h_tile(rb, 32), hb3 = h_tile(rb, 48);
    float4 sa = make_float4(0.f, 0.f, 0.f, 0.f), sb = sa;
    unsigned t = 0;
    __ref__ {
        __clk__(t, sa, sb) {
            sa = mma(u0, ha0, sa);
            sa = mma(u1, ha1, sa);
            sa = mma(u2, ha2, sa);
            sa = mma(u3, ha3, sa);
            sb = mma(u0, hb0, sb);
            sb = mma(u1, hb1, sb);
            sb = mma(u2, hb2, sb);
            sb = mma(u3, hb3, sb);
        }
    } else {
        __sass__(cycles(t), in_128(u0), in_128(u1), in_128(u2), in_128(u3),
                 in_64(ha0), in_64(ha1), in_64(ha2), in_64(ha3),
                 in_64(hb0), in_64(hb1), in_64(hb2), in_64(hb3),
                 inout_128(sa), inout_128(sb)) {
            HMMA.16816.F32 $sa, $u0, $ha0, $sa
            HMMA.16816.F32 $sa, $u1, $ha1, $sa
            HMMA.16816.F32 $sa, $u2, $ha2, $sa
            HMMA.16816.F32 $sa, $u3, $ha3, $sa
            HMMA.16816.F32 $sb, $u0, $hb0, $sb
            HMMA.16816.F32 $sb, $u1, $hb1, $sb
            HMMA.16816.F32 $sb, $u2, $hb2, $sb
            HMMA.16816.F32 $sb, $u3, $hb3, $sb
            {S2} NOP                    // the count stops as this issues
        }
    }
    float4* dv = reinterpret_cast<float4*>(d);
    dv[lane] = sa;
    dv[32 + lane] = sb;
    clk[lane] = t;
}

/* Chapter 1. Look first: stalls, and rows you did not write

   Block 0 is rnn_steps' step, and block 1 times the same rows (chapter 5). Each holds two
   chains, sa and sb, in which every HMMA reads the sum the one before it wrote.

   1a. Hover the third row of block 0, "HMMA.16816.F32 $sa, $u2, $ha2, $sa". Two SASS rows light
       up: your HMMA, and a NOP just above it that you did not write.
   1b. The S/Y column holds each row's stall, the cycles the warp waits before its next row. On
       sm_120a two dependent HMMAs need 29 cycles, and one stall holds at most 15, so the HMMA
       reads 14 and the NOP 15. The default preset keeps NVIDIA's spacing, so block 0 gets six
       NOPs. Other floors: 16 cycles on sm_90a, 20 on sm_103a and 24 on sm_100a.
*/

/* Chapter 2. Against nvcc's own chain [GPU: sm_90 or newer; without one, 1, 3a and 6 work]

   2a. Build: Ctrl+Enter (Cmd+Enter on a Mac). Execution reads "floor-checked · inline SASS
       patched 2 blocks · 2 instances". Read the HMMA warnings in Logs before comparing.
   2b. With nothing pinned, "Compare vs ref" compares against the twin: this file with each
       __ref__ { A } else { B } taken as A, the same products through mma.sync and nvcc. Press
       it: the outputs chip reads "identical". Expect the perf chip to read SLOWER.
   2c. Why: in the kernel picker (the magnifier left of the path), pick "└ ref variant" and look
       at its HMMA rows. ptxas fills each chain's gaps with the LDS rows of later h tiles and the
       first chain's tanh (MUFU.TANH). Your block is a wall to ptxas, so in your kernel they all
       sit outside it. Pick this tutorial's own row again.
*/

/* Chapter 3. Fill the gaps yourself: the order of your rows

   3a. In block 0, move each $sb row up to just after the $sa row with the same $u, so the chains
       take turns, and build. The NOPs are gone: the stalls read 14 Y and 15 Y in turn, as the
       other chain's HMMA issues in each gap. Each chain adds in the same order, so its bits
       are unchanged.
   3b. [GPU] "Compare vs ref": still "identical". Expect SLOWER still, by less than in 2b.
*/

/* Chapter 4. Below NVIDIA's spacing, and more warps [GPU: sm_120a only]

   Only sm_120a has a measured HMMA pair today; elsewhere 4b builds the default rows.

   4a. Reset to "original": the ▾ right of the version name in the header, then "reset" on the
       "original" row. Note the version name now shown, v_ and four characters.
   4b. Put sched(nvidia_mimicry+rows) first in both blocks' lists (all blocks must name the same
       preset) and build. The NOPs are gone with the rows in their first order, the first three
       HMMAs of each chain reading 15 Y. Execution shows an amber "aggressive" chip and a red
       "UNVERIFIED schedule: below the scheduling floor".
   4c. Execution > Timing, "Time against…", pick 4a's version, tick "A's outputs must equal B's"
       and press "Time both in one dispatch". Expect outputs PASS and this build FASTER (the
       verdict line swaps A and B today). The outputs match because this tensor core holds an
       HMMA until the sum it adds to is ready, which is measured on silicon but not promised by
       NVIDIA, so such a build is never marked verified.
   4d. In Execution > Plan set G = 2 under [dims], so each SMSP holds two warps, and time against
       4a again. Expect PARITY or a much smaller gap: one warp issues while the other waits.
       Set G back to 1 and reset to "original".
*/

/* Chapter 5. Counting cycles: cycles(t) and __clk__ [GPU]

   5a. Click "make active" above chain_clock, build and press "run". The card reads
       "d identical" and "clk beyond tol · 32 differ", yet passes: clk is a probe, shown but
       never judged. clk's table puts nvcc's count (ref) beside yours (p).
   5b. cycles(t) times block 1 from its first row's issue to its last's. The last row must be
       pinned at {S2}, and the scheduler adds no NOP before a pinned row, so the block ends in a
       NOP rather than an HMMA that needs one. The twin's __clk__(t, sa, sb) also waits for the
       sums, so compare your counts with each other.
   5c. Make 3a's change in block 1, build and run: your count drops a long way. On sm_120a,
       reset and add 4b's preset to both blocks instead: it drops about as far.
   5d. On sm_120a with the preset, replace cycles(t) with print_cycles("chain"), and the twin's
       __clk__(t, sa, sb) with __clk__("nvcc chain", sa, sb). Build and run: the card's Console
       lists "chain" and your count for each of the 32 threads. Reset to "original".
*/

/* Chapter 6. Presets, and pinning a stall yourself

   6a. sched(...) names a block's preset. nvidia_mimicry, the default, keeps NVIDIA's spacing;
       exact copies ptxas with no floor; conservative never goes tighter than ptxas ever did;
       nvidia_mimicry+rows and hardware go below NVIDIA's spacing, and only a block may ask
       (hardware builds only on sm_120a).
   6b. Reset to "original" if block 0 still has 3a's order. Put {S1} in front of block 0's
       first HMMA and build. A span pins a stall, and this one is
       refused: "Line 84: `{S1} HMMA.16816.F32 $sa` lets `HMMA.16816.F32 $sa, $u1, $ha1, $sa`
       (line 85) read $sa 1 cycle after it is written; HMMA's result needs 29." The 29 is
       sm_120a's floor. Undo.

   Next: inline_sass_tour writes a matrix multiply's parts in SASS, warp_timeline shows where
   cycles go warp by warp, and raw_sass ships an instruction word exactly as written.
*/
