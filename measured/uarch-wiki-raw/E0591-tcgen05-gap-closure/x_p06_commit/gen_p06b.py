#!/usr/bin/env python3
"""gen_p06b.py (x_p06_commit follow-up): mbarrier state after UTCBAR arrivals, read through the PTX arrive TOKEN
(mbarrier.arrive returns the barrier state before its own arrival; mbarrier.pending_count decodes it), because generic
ld.volatile.shared of the 8-byte word returned the init encoding after every arrival in tc5x_p06_commit_1 (res_p06_b1.json C).
Kernel mbs (1 CTA/SM, warp 0). Per test t (fresh mbarrier mb[t], init count from cfg word 16+t):
  sequence (compile time, see TESTS), then a 4000-cy clock spin (all MMAs/commits long complete), then
  w1 = ld.volatile word, tok = mbarrier.arrive (lane 0) state token, pc = pending_count(tok), w2 = ld.volatile word,
  ok0/ok1 = mbarrier.test_wait.parity 0/1 (non-blocking, after the token arrive), w3 = word after a fence.proxy.async.
res row 256 u32 per (cta, cfg): test t at 16t: [0] tok lo [1] tok hi [2] pc [3] ok0 [4] ok1 [5] w1 lo [6] w1 hi [7] w2 lo [8] w2 hi
  [9] w3 lo [10] w3 hi [11] tok2 lo [12] tok2 hi [13] pc2 (second PTX arrive, tests 8/9 only) [15] 0xb0+t;  [255] smid
"""
import sys
sys.path.insert(0, '.')
from gen_p06 import SETUPC, BC, CLRC, J
import gen_mma as GM

# (name, mma?, number of UTCBARs, count word index)
TESTS = [('fresh_c1', False, 0), ('fresh_c3', False, 0), ('MMA_CB_c1', True, 1), ('MMA_CB_CB_c1', True, 2),
         ('MMA_CB_CB_c3', True, 2), ('MMA_CB_CB_c5', True, 2), ('CB_CB_c1_noMMA', False, 2), ('CB_c3_noMMA', False, 1),
         ('ptx_arrive_x2_c1', False, 0), ('ptx_arrive_x2_c3', False, 0), ('MMA_CB_CB_CB_c1', True, 3), ('MMA_CB_CB_CB_c5', True, 3)]

def test_block(t, name, mma, ncb):
    body = (CLRC + J if mma else '') + J.join(['UTCBAR [UV3], URZ'] * ncb)
    sass = ''
    if mma or ncb:
        sass = f'''
                __syncwarp(); pad_s = {t};
                __sass__({BC}, in(b)) {{
            {SETUPC}
            R2UR UV3, $b
            NOP
            NOP
            {body}
                }}'''
    two = name.startswith('ptx_arrive_x2')
    return f'''
            {{
                const unsigned b = smem_u32(&mb[{t}]);{sass}
                {{ const unsigned c0 = clk(); while (clk() - c0 < 4000u) {{ }} }}
                __syncwarp();
                const unsigned long long w1 = ldb(b);
                unsigned long long tok = 0, tok2 = 0; unsigned pc = 0, pc2 = 0;
                if (lane == 0) {{
                    asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(tok) : "r"(b) : "memory");
                    asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(pc) : "l"(tok) : "memory");
                    {'asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(tok2) : "r"(b) : "memory"); asm volatile("mbarrier.pending_count.b64 %0, %1;" : "=r"(pc2) : "l"(tok2) : "memory");' if two else ''}
                }}
                __syncwarp();
                const unsigned long long w2 = ldb(b);
                unsigned ok0 = 0, ok1 = 0;
                asm volatile("{{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }}" : "=r"(ok0) : "r"(b) : "memory");
                asm volatile("{{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 1; selp.u32 %0, 1, 0, p; }}" : "=r"(ok1) : "r"(b) : "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                const unsigned long long w3 = ldb(b);
                if (lane == 0) {{
                    unsigned* Q = R + {16 * t};
                    Q[0] = (unsigned)tok; Q[1] = (unsigned)(tok >> 32); Q[2] = pc; Q[3] = ok0; Q[4] = ok1;
                    Q[5] = (unsigned)w1; Q[6] = (unsigned)(w1 >> 32); Q[7] = (unsigned)w2; Q[8] = (unsigned)(w2 >> 32);
                    Q[9] = (unsigned)w3; Q[10] = (unsigned)(w3 >> 32); Q[11] = (unsigned)tok2; Q[12] = (unsigned)(tok2 >> 32); Q[13] = pc2; Q[15] = 0xb0 + {t};
                }}
            }}'''

def kernel():
    blocks = ''.join(test_block(t, *x) for t, x in enumerate(TESTS))
    n = len(TESTS)
    return GM.HEADER + '#define NT %d\n' % n + r'''
__device__ __forceinline__ unsigned long long ldb(unsigned a) {
    unsigned long long w; asm volatile("ld.volatile.shared.u64 %0, [%1];" : "=l"(w) : "r"(a) : "memory"); return w; }
__device__ __forceinline__ unsigned clk() { unsigned c; asm volatile("mov.u32 %0, %%clock;" : "=r"(c) :: "memory"); return c; }
extern "C" __global__ void __launch_bounds__(128, 1)
mbs(const unsigned* __restrict__ cfgs, unsigned ncfg, unsigned* __restrict__ res, unsigned* __restrict__ dump,
    unsigned fill_a, unsigned fill_b, unsigned fill_sf)
{
    extern __shared__ __align__(1024) unsigned char arena[];
    __shared__ __align__(8) unsigned long long mbar, msink, mb[NT];
    __shared__ unsigned tbase_s;
    __shared__ volatile unsigned pad_s;
    const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    for (unsigned i = tid; i < ARENA_WORDS; i += blockDim.x) ((unsigned*)arena)[i] = i < ARENA_WORDS / 2 ? fill_a : fill_b;
    if (warp == 0) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(smem_u32(&tbase_s)) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    const unsigned* C = cfgs;
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&mbar)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1048575;" :: "r"(smem_u32(&msink)) : "memory");
        for (int i = 0; i < NT; ++i) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&mb[i])), "r"(C[16 + i]) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tbase = tbase_s, abase = smem_u32(arena);
    const unsigned bar = smem_u32(&mbar), sink = smem_u32(&msink);
    const unsigned ph31 = C[31];
    unsigned* R = res + 256 * blockIdx.x;
    const unsigned idesc = C[0];
    const unsigned alo = C[2] | (((abase + C[1]) >> 4) & 0x3fff), ahi = C[3];
    const unsigned blo = C[5] | (((abase + C[4]) >> 4) & 0x3fff), bhi = C[6];
    const unsigned dt = tbase + C[7];
    const unsigned meta = C[11] == 0xffffffffu ? 0u : tbase + C[11];
    if (warp == 0) {''' + blocks + r'''
        if (lane == 0) { unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); R[255] = smid; R[254] = 0xb0b0; }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tbase) : "memory");
}
'''

COUNTS = [1, 3, 1, 1, 3, 5, 1, 3, 1, 3, 1, 5]
if __name__ == '__main__':
    assert len(COUNTS) == len(TESTS)
    sys.stdout.write(kernel())
