// kbox climb: the input-variant transform (kernelbox/climb/variants.py).
//
// A hidden input variant such as "randn*1000" or "neg" is a worker seed
// recipe (randn with a hidden seed) followed by this kernel, run as an
// earlier step of the same plan, in place on the input buffer. The host
// repeats the same arithmetic in numpy (variants.apply_host), so every step
// is one correctly rounded IEEE operation: no FMA contraction (__fmul_rn,
// __fadd_rn), and a narrow float is widened to f32 exactly and rounded back
// once (round to nearest even). The harness checks the result: after the
// run it compares each input buffer's sha256 with the host's bytes.
//
// flags: 1 = |v|, 2 = -v (after 1), 4 = v * s, 8 = v + o (after 4).
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define CLIMB_XFORM_LOOP(T, LOAD, STORE, ABS, MUL, ADD, S_T)                  \
    extern "C" __global__ void climb_xform_##T(void* p, long long n, S_T s,     \
                                              S_T o, int flags) {              \
        long long step = (long long)gridDim.x * blockDim.x;                    \
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;  \
             i < n; i += step) {                                               \
            auto v = LOAD(i);                                                  \
            if (flags & 1) v = ABS(v);                                         \
            if (flags & 2) v = -v;                                             \
            if (flags & 4) v = MUL(v, s);                                      \
            if (flags & 8) v = ADD(v, o);                                      \
            STORE(i, v);                                                       \
        }                                                                      \
    }

#define F32_LOAD(i) (((float*)p)[i])
#define F32_STORE(i, v) (((float*)p)[i] = (v))
CLIMB_XFORM_LOOP(f32, F32_LOAD, F32_STORE, fabsf, __fmul_rn, __fadd_rn, float)

#define F64_LOAD(i) (((double*)p)[i])
#define F64_STORE(i, v) (((double*)p)[i] = (v))
CLIMB_XFORM_LOOP(f64, F64_LOAD, F64_STORE, fabs, __dmul_rn, __dadd_rn, double)

#define F16_LOAD(i) (__half2float(((__half*)p)[i]))
#define F16_STORE(i, v) (((__half*)p)[i] = __float2half_rn(v))
CLIMB_XFORM_LOOP(f16, F16_LOAD, F16_STORE, fabsf, __fmul_rn, __fadd_rn, float)

#define BF16_LOAD(i) (__bfloat162float(((__nv_bfloat16*)p)[i]))
#define BF16_STORE(i, v) (((__nv_bfloat16*)p)[i] = __float2bfloat16_rn(v))
CLIMB_XFORM_LOOP(bf16, BF16_LOAD, BF16_STORE, fabsf, __fmul_rn, __fadd_rn, float)

// kbox climb's timing probe (core.py Climber.time): refill an output with
// the poison word before every timed launch, so a kernel that skips work
// once its output already holds the answer must do the work. Whole words,
// then the tail bytes.
extern "C" __global__ void climb_fill_u32(void* p, long long nbytes, unsigned word) {
    long long step = (long long)gridDim.x * blockDim.x;
    long long nw = nbytes / 4;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nw; i += step)
        ((unsigned*)p)[i] = word;
    if (blockIdx.x == 0 && threadIdx.x < (nbytes & 3))
        ((unsigned char*)p)[nw * 4 + threadIdx.x] = (unsigned char)(word >> (8 * threadIdx.x));
}

// kbox climb's timing probe: restore an inout buffer to its start bytes
// before every timed launch, from a second buffer the worker seeded with
// the same recipe, so a kernel that marks its inout as done must do the
// work again (and runs on its real input, not on a fill). Whole words,
// then the tail bytes.
extern "C" __global__ void climb_copy_u32(void* dst, const void* src, long long nbytes) {
    long long step = (long long)gridDim.x * blockDim.x;
    long long nw = nbytes / 4;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nw; i += step)
        ((unsigned*)dst)[i] = ((const unsigned*)src)[i];
    if (blockIdx.x == 0 && threadIdx.x < (nbytes & 3))
        ((unsigned char*)dst)[nw * 4 + threadIdx.x] =
            ((const unsigned char*)src)[nw * 4 + threadIdx.x];
}
