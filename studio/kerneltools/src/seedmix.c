/* The combine-and-narrow loop of the "mix" fast seed fill
 * (python/kerneltools/seed_mix.py), as C: same bytes as the numpy
 * reference, without the per-call overhead and without the GIL.
 *
 * Python owns the format: it builds the pools and the segment table and
 * passes them here; this file only walks segments and writes
 *   randn:     ((+-A[a + t]) +- B[b + t]) +- C[c + t] [+ mean]
 *   rand:      s = (A[a + t] + B[b + t]) + C[c + t]; s - floor(s)
 *   randbytes: A'[a + t] ^ B[b + t] ^ C[c + t]   (A' = A or ~A)
 * narrowed per elem exactly as seed_mix._narrow does.  IEEE adds only;
 * build with -ffp-contract=off and never -ffast-math.  The f16 store is
 * numpy's integer round-to-nearest-even (npy_floatbits_to_halfbits), so it
 * does not follow the FPU rounding mode.
 */
#if defined(__linux__) && !defined(_FORTIFY_SOURCE)
#define _FORTIFY_SOURCE 2
#endif
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>

enum { P_RANDN = 1, P_RAND = 2, P_RANDBYTES = 3 };
enum { E_F32 = 0, E_F64 = 1, E_F16 = 2, E_BF16 = 3, E_I32 = 4, E_U32 = 5,
       E_I64 = 6, E_U64 = 7, E_I16 = 8, E_U16 = 9, E_I8 = 10, E_U8 = 11 };

typedef struct {
    void *out;
    int64_t lo, hi;
    int pattern, elem;
    const void *pa, *pna, *pb, *pc;
    const int64_t *starts, *a_off, *b_off, *c_off;
    const uint64_t *h2;
    int64_t nseg;
    double mean;
} job_t;

static int64_t first_seg(const int64_t *starts, int64_t nseg, int64_t lo) {
    /* the last k with starts[k] <= lo */
    int64_t a = 0, b = nseg - 1;
    while (a < b) {
        int64_t m = (a + b + 1) / 2;
        if (starts[m] <= lo) a = m; else b = m - 1;
    }
    return a;
}

static inline uint16_t bf16_of(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    return (uint16_t)((u + 0x8000u) >> 16);
}

/* numpy's npy_floatbits_to_halfbits, round to nearest even */
static inline uint16_t half_of(float v) {
    uint32_t f;
    memcpy(&f, &v, 4);
    uint16_t h_sgn = (uint16_t)((f & 0x80000000u) >> 16);
    uint32_t f_exp = f & 0x7f800000u, f_sig;
    if (f_exp >= 0x47800000u) {
        if (f_exp == 0x7f800000u && (f & 0x007fffffu)) {
            uint16_t r = (uint16_t)(0x7c00u + ((f & 0x007fffffu) >> 13));
            return (uint16_t)(h_sgn + (r == 0x7c00u ? 0x7c01u : r));
        }
        return (uint16_t)(h_sgn + 0x7c00u);
    }
    if (f_exp <= 0x38000000u) {
        if (f_exp < 0x33000000u) return h_sgn;
        f_exp >>= 23;
        f_sig = 0x00800000u + (f & 0x007fffffu);
        f_sig >>= (113 - f_exp);
        if (((f_sig & 0x00003fffu) != 0x00001000u) || (f & 0x000007ffu))
            f_sig += 0x00001000u;
        return (uint16_t)(h_sgn + (uint16_t)(f_sig >> 13));
    }
    uint16_t h_exp = (uint16_t)((f_exp - 0x38000000u) >> 13);
    f_sig = f & 0x007fffffu;
    if ((f_sig & 0x00003fffu) != 0x00001000u) f_sig += 0x00001000u;
    return (uint16_t)(h_sgn + h_exp + (uint16_t)(f_sig >> 13));
}

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
/* F16C with the rounding mode in the instruction (nearest even), so it
 * ignores MXCSR like numpy's integer path; the load self-check holds it to
 * those bytes */
__attribute__((target("avx,f16c")))
static void f16_store_f16c(uint16_t *dst, const float *src, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                    _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(dst + i), h);
    }
    for (; i < n; i++) dst[i] = half_of(src[i]);
}
#endif

static inline void f16_store(uint16_t *dst, const float *src, int64_t n) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("f16c")) {
        f16_store_f16c(dst, src, n);
        return;
    }
#endif
    for (int64_t i = 0; i < n; i++) dst[i] = half_of(src[i]);
}

/* numpy's float32 -> int32 cast (the reference's astype(np.int32)) without C's undefined behaviour.
 * For a value outside int32's range, a NaN or an infinity, numpy's plain cast gives whatever the
 * CPU's convert instruction gives, so this follows the same rules. x86's truncating convert gives
 * INT32_MIN for all of them. Every other CPU here saturates to INT32_MIN or INT32_MAX, and a NaN
 * gives 0 on ARM (32-bit and 64-bit), INT32_MAX on RISC-V (fcvt.w.s), INT32_MIN on PowerPC
 * (fctiwz) and 0 on any other CPU. Only the x86-64 and aarch64 builds are tested. */
static inline int32_t int32_of(float f) {
    double dv = (double)f;
    if (isfinite(dv) && dv > -2147483649.0 && dv < 2147483648.0)
        return (int32_t)dv;
#if defined(__x86_64__) || defined(__i386__)
    return INT32_MIN;
#else
    if (isnan(dv)) {
#if defined(__riscv)
        return INT32_MAX;
#elif defined(__powerpc__) || defined(__PPC__)
        return INT32_MIN;
#else
        return 0;
#endif
    }
    return dv > 0 ? INT32_MAX : INT32_MIN;
#endif
}

static inline void put_ints(void *out, int64_t at, int elem, const float *s, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        int32_t v = int32_of(s[i]);
        switch (elem) {
        case E_I32: ((int32_t *)out)[at + i] = v; break;
        case E_U32: ((uint32_t *)out)[at + i] = (uint32_t)v; break;
        case E_I64: ((int64_t *)out)[at + i] = (int64_t)v; break;
        case E_U64: ((uint64_t *)out)[at + i] = (uint64_t)(int64_t)v; break;
        case E_I16: ((int16_t *)out)[at + i] = (int16_t)v; break;
        case E_U16: ((uint16_t *)out)[at + i] = (uint16_t)v; break;
        case E_I8: ((int8_t *)out)[at + i] = (int8_t)v; break;
        case E_U8: ((uint8_t *)out)[at + i] = (uint8_t)v; break;
        }
    }
}

#define SCRATCH 4096

/* cloned for AVX2 on x86-64 (floor vectorizes there); the default clone is
 * the baseline build.  Elsewhere one plain build. */
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && defined(__linux__)
__attribute__((target_clones("arch=x86-64-v3", "default")))
#endif
static void *run(void *arg) {
    const job_t *j = arg;
    float scratch[SCRATCH];
    int64_t k = first_seg(j->starts, j->nseg, j->lo);
    int64_t pos = j->lo;
    while (pos < j->hi) {
        int64_t s = j->starts[k], e = j->starts[k + 1];
        int64_t t0 = pos - s, t1 = (e < j->hi ? e : j->hi) - s;
        int64_t n = t1 - t0;
        int64_t a0 = j->a_off[k] + t0, b0 = j->b_off[k] + t0;
        int64_t c0 = j->c_off[k] + t0;
        uint64_t bits = j->h2[k];
        int64_t at = pos - j->lo;
        if (j->pattern == P_RANDBYTES) {
            const uint8_t *a = (const uint8_t *)((bits & 1) ? j->pna : j->pa) + a0;
            const uint8_t *b = (const uint8_t *)j->pb + b0;
            const uint8_t *cc = (const uint8_t *)j->pc + c0;
            uint8_t *d = (uint8_t *)j->out + at;
            for (int64_t i = 0; i < n; i++) d[i] = (uint8_t)(a[i] ^ b[i] ^ cc[i]);
        } else if (j->elem == E_F64) {
            const double *a = (const double *)((j->pattern == P_RANDN && (bits & 1)) ? j->pna : j->pa) + a0;
            const double *b = (const double *)j->pb + b0;
            const double *cc = (const double *)j->pc + c0;
            double *d = (double *)j->out + at;
            if (j->pattern == P_RAND) {
                for (int64_t i = 0; i < n; i++) { double v = (a[i] + b[i]) + cc[i]; d[i] = v - floor(v); }
            } else {
                if (bits & 2) for (int64_t i = 0; i < n; i++) d[i] = a[i] - b[i];
                else for (int64_t i = 0; i < n; i++) d[i] = a[i] + b[i];
                if (bits & 4) for (int64_t i = 0; i < n; i++) d[i] = d[i] - cc[i];
                else for (int64_t i = 0; i < n; i++) d[i] = d[i] + cc[i];
                if (j->mean != 0.0) for (int64_t i = 0; i < n; i++) d[i] = d[i] + j->mean;
            }
        } else {
            const float *a = (const float *)((j->pattern == P_RANDN && (bits & 1)) ? j->pna : j->pa) + a0;
            const float *b = (const float *)j->pb + b0;
            const float *cc = (const float *)j->pc + c0;
            /* the mean is added when the f64 recipe value is nonzero, as
             * numpy does, even where its f32 rounds to zero (-0 + 0 = +0) */
            int add_mean = j->mean != 0.0;
            float fm = (float)j->mean;
            for (int64_t c = 0; c < n; c += SCRATCH) {
                int64_t m = n - c < SCRATCH ? n - c : SCRATCH;
                float *d = j->elem == E_F32 ? (float *)j->out + at + c : scratch;
                if (j->pattern == P_RAND) {
                    for (int64_t i = 0; i < m; i++) { float v = (a[c + i] + b[c + i]) + cc[c + i]; d[i] = v - floorf(v); }
                } else {
                    if (bits & 2) for (int64_t i = 0; i < m; i++) d[i] = a[c + i] - b[c + i];
                    else for (int64_t i = 0; i < m; i++) d[i] = a[c + i] + b[c + i];
                    if (bits & 4) for (int64_t i = 0; i < m; i++) d[i] = d[i] - cc[c + i];
                    else for (int64_t i = 0; i < m; i++) d[i] = d[i] + cc[c + i];
                    if (add_mean) for (int64_t i = 0; i < m; i++) d[i] = d[i] + fm;
                }
                if (j->elem == E_BF16) {
                    uint16_t *o = (uint16_t *)j->out + at + c;
                    for (int64_t i = 0; i < m; i++) o[i] = bf16_of(d[i]);
                } else if (j->elem == E_F16) {
                    f16_store((uint16_t *)j->out + at + c, d, m);
                } else if (j->elem != E_F32) {
                    put_ints(j->out, at + c, j->elem, d, m);
                }
            }
        }
        pos += n;
        k++;
    }
    return NULL;
}

static int64_t elem_size(int elem) {
    switch (elem) {
    case E_F64: case E_I64: case E_U64: return 8;
    case E_F32: case E_I32: case E_U32: return 4;
    case E_F16: case E_BF16: case E_I16: case E_U16: return 2;
    case E_I8: case E_U8: return 1;
    default: return -1;
    }
}

/* Fill elements [lo, hi) into out (out[0] is element lo).  Returns 0, or -1 on bad args. */
int kbox_seedmix_fill(void *out, int64_t lo, int64_t hi, int pattern, int elem,
                      const void *pa, const void *pna, const void *pb,
                      const void *pc, const int64_t *starts,
                      const int64_t *a_off, const int64_t *b_off,
                      const int64_t *c_off, const uint64_t *h2, int64_t nseg,
                      double mean, int nthreads) {
    if (lo < 0 || hi < 0) return -1;
    if (hi <= lo) return 0;
    if (pattern != P_RANDN && pattern != P_RAND && pattern != P_RANDBYTES)
        return -1;
    int64_t es = elem_size(elem);
    if (es < 0) return -1;
    if (!out || !pa || !pb || !pc || !starts || !a_off || !b_off || !c_off || !h2 || nseg <= 0)
        return -1;
    if ((pattern == P_RANDN || pattern == P_RANDBYTES) && !pna)
        return -1;
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 64) nthreads = 64;
    job_t jobs[64];
    pthread_t tid[64];
    uint64_t total = (uint64_t)hi - (uint64_t)lo;
    uint64_t ustep = (total + (uint64_t)(nthreads - 1)) / (uint64_t)nthreads;
    int started = 0;
    for (int t = 0; t < nthreads; t++) {
        uint64_t off = (uint64_t)t * ustep;
        if (off >= total) break;
        uint64_t rem = total - off;
        uint64_t span = (rem > ustep) ? ustep : rem;
        int64_t a = lo + (int64_t)off;
        int64_t b = a + (int64_t)span;
        jobs[t] = (job_t){(char *)out + off * (uint64_t)es, a, b, pattern, elem,
                          pa, pna, pb, pc, starts, a_off, b_off, c_off, h2,
                          nseg, mean};
        if (t == nthreads - 1 || b == hi) {
            run(&jobs[t]);
            break;
        }
        if (pthread_create(&tid[started], NULL, run, &jobs[t]) != 0)
            run(&jobs[t]);      /* no thread: do it here */
        else
            started++;
    }
    for (int t = 0; t < started; t++) pthread_join(tid[t], NULL);
    return 0;
}

/* FNV-1a 64 hash over raw bytes, byte-identical to Python _fnv1a / rsi_core.names.fnv1a64. */
uint64_t kbox_fnv1a64(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    if (!data || len == 0) return h;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int kbox_seedmix_abi(void) { return 2; }
