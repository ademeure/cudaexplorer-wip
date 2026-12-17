"""Make a minimal shim so libclang parses ``.cu`` files without the CUDA toolkit."""
# The shim defines the execution-space qualifiers as annotate attributes (the splitter finds
# device code by them; object-like macros keep source offsets), the builtin variables, the
# standard headers cuda_runtime.h pulls in, and enough intrinsics for call sites to type-check
# as with the real headers; stand-in headers cover the usual CUDA includes. Parsing as CUDA
# (``-x cuda --cuda-device-only -nocudainc``) validates inline-PTX constraints instead of
# dropping the statement; ``__syncthreads`` is then a clang builtin, so the shim must not
# declare it. Structure only: nvcc gives the semantics. The "cuda" parse mode uses the real
# headers (clang_setup).
from __future__ import annotations

import os
import sys
from functools import lru_cache
from typing import List

from rsi_core import io as _rio

from . import libraries

_SHIM_HEADER = r"""
#ifndef __LINEINFO_SPLIT_SHIM__
#define __LINEINFO_SPLIT_SHIM__
// --- execution space qualifiers ---
// __global__/__device__ expand to an annotate attribute (offsets preserved) so the
// splitter can tell DEVICE functions apart from host code and only transform those.
#define __global__ __attribute__((annotate("__lis_global__")))
#define __device__ __attribute__((annotate("__lis_cuda__")))
#define __host__
#define __forceinline__ inline
#define __noinline__
#define __restrict__
#define __launch_bounds__(...)
#define __cluster_dims__(...)
#define __shared__
#define __constant__
#define __managed__
#define __grid_constant__
#define __align__(n) __attribute__((aligned(n)))
// --- the standard headers the REAL cuda_runtime.h pulls in ---
// crt/common_functions.h and crt/math_functions.h include <string.h>,
// <stdio.h>, <stdlib.h>, <math.h>, <assert.h>, <new>, <cmath>; real corpora
// (llm.c) rely on that: sqrtf / fmaxf / INFINITY / M_PI / memcpy / uintptr_t
// appear with no include of their own.  Measured on llm.c dev/cuda under the
// shim (2026-08-19): 300+ statements were left unsplit for exactly these
// "undeclared identifier" errors.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include <float.h>
#include <limits.h>
// __LIS_VECTOR_TYPES__
// --- reduced-precision types (cuda_fp16.h / cuda_bf16.h stand-ins) ---
// Real declarations (not just stubs): if these stay unknown, clang error-recovers
// template arguments (Packed128<floatX> -> Packed128<int>) and _decl_type then
// spells the WRONG type into the split output. Conversions declared so common
// float<->half expressions type-check; no definitions needed for parsing.
struct __half            { unsigned short __x; __half() = default; __device__ __half(float); __device__ operator float() const; };
struct __nv_bfloat16     { unsigned short __x; __nv_bfloat16() = default; __device__ __nv_bfloat16(float); __device__ operator float() const; };
struct __half2           { __half x, y; };
struct __nv_bfloat162    { __nv_bfloat16 x, y; };
typedef __half half; typedef __half2 half2;
typedef __nv_bfloat16 nv_bfloat16; typedef __nv_bfloat162 nv_bfloat162;
__device__ float __half2float(__half); __device__ __half __float2half(float);
__device__ float __bfloat162float(__nv_bfloat16); __device__ __nv_bfloat16 __float2bfloat16(float);
__device__ __nv_bfloat16 __float2bfloat16_rn(float); __device__ __half __float2half_rn(float);
// the double and rounding-mode conversions (first-run study r5: a reference
// kernel's __double2half statements were left unsplit as "parse errors")
__device__ __half __double2half(double); __device__ __nv_bfloat16 __double2bfloat16(double);
__device__ __half __float2half_rz(float); __device__ __half __float2half_rd(float);
__device__ __half __float2half_ru(float); __device__ __nv_bfloat16 __float2bfloat16_rz(float);
// raw bit-pattern types (public cuda_fp16.h/cuda_bf16.h API — reinterpret
// targets in real kernels, e.g. *reinterpret_cast<__half*>(&raw))
struct __half_raw         { unsigned short x; };
struct __half2_raw        { unsigned short x, y; };
struct __nv_bfloat16_raw  { unsigned short x; };
struct __nv_bfloat162_raw { unsigned short x, y; };
// half/half2 arithmetic + lane access (the __hfma2-family surface)
__device__ __half2 __hmul2(__half2, __half2); __device__ __half2 __hadd2(__half2, __half2);
__device__ __half2 __hsub2(__half2, __half2); __device__ __half2 __hfma2(__half2, __half2, __half2);
__device__ __half __hmul(__half, __half); __device__ __half __hadd(__half, __half);
__device__ __half __hsub(__half, __half); __device__ __half __hfma(__half, __half, __half);
__device__ float __low2float(__half2); __device__ float __high2float(__half2);
__device__ __half __low2half(__half2); __device__ __half __high2half(__half2);
__device__ __half2 __float2half2_rn(float); __device__ __half2 __halves2half2(__half, __half);
__device__ __half2 __half2half2(__half); __device__ __half2 __lowhigh2highlow(__half2);
__device__ __nv_bfloat162 __float2bfloat162_rn(float);
__device__ __nv_bfloat162 __halves2bfloat162(__nv_bfloat16, __nv_bfloat16);
// --- cuda_fp8.h stand-in surface (storage codes + conversions). WITHOUT
// this the real toolkit chain gets included, whose host_defines.h REDEFINES
// __global__ over the annotate macro — every kernel then vanishes from
// list_kernels/split (observed live on the sm_120a GEMV lab, 2026-08-07)
typedef unsigned char  __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
typedef unsigned int   __nv_fp8x4_storage_t;
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
__device__ __half_raw   __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t, __nv_fp8_interpretation_t);
__device__ __half2_raw  __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t, __nv_fp8_interpretation_t);
__device__ __nv_fp8_storage_t   __nv_cvt_halfraw_to_fp8(__half_raw, __nv_saturation_t, __nv_fp8_interpretation_t);
__device__ __nv_fp8x2_storage_t __nv_cvt_halfraw2_to_fp8x2(__half2_raw, __nv_saturation_t, __nv_fp8_interpretation_t);
__device__ __nv_fp8_storage_t   __nv_cvt_float_to_fp8(float, __nv_saturation_t, __nv_fp8_interpretation_t);
__device__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2, __nv_saturation_t, __nv_fp8_interpretation_t);
__device__ __nv_fp8_storage_t   __nv_cvt_double_to_fp8(double, __nv_saturation_t, __nv_fp8_interpretation_t);
__device__ __nv_fp8_storage_t   __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw, __nv_saturation_t, __nv_fp8_interpretation_t);
struct __nv_fp8_e4m3   { __nv_fp8_storage_t   __x; };
struct __nv_fp8_e5m2   { __nv_fp8_storage_t   __x; };
struct __nv_fp8x2_e4m3 { __nv_fp8x2_storage_t __x; };
struct __nv_fp8x2_e5m2 { __nv_fp8x2_storage_t __x; };
struct __nv_fp8x4_e4m3 { __nv_fp8x4_storage_t __x; };
struct __nv_fp8x4_e5m2 { __nv_fp8x4_storage_t __x; };
// --- driver tensor maps (cuda.h / cudaTypedefs.h stand-in) ---
// A TMA kernel takes `const __grid_constant__ CUtensorMap` parameters. Left
// undeclared, the parameter's type error-recovers to int and the kernel's
// signature loses its spelling; CUDA 13's cuda.h aligns it to 128 bytes, and
// a kernel may static_assert that layout.
typedef unsigned long long cuuint64_t;
typedef unsigned int cuuint32_t;
typedef struct CUtensorMap_st { alignas(128) cuuint64_t opaque[16]; } CUtensorMap;
// --- CUDA runtime API (cuda_runtime.h stand-in) ---
// Parse-only: types so host code type-checks, variadic decls so any call
// shape resolves.  Host-code residual errors would not break device
// splitting directly, but every error offset inside a FILE gates the
// statements it overlaps (splitter error-proximity rule) and one FATAL
// (missing include) silences diagnostics AND makes clang drop initializers
// referencing class statics — so the runtime surface real corpora (llm.c)
// touch must resolve.
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
struct cudaMemLocation { int type; int id; };
enum { cudaMemLocationTypeDevice = 1, cudaMemLocationTypeHost = 2,
       cudaMemAdviseSetReadMostly = 1,
       cudaMemAdviseSetPreferredLocation = 3, cudaMemAdviseSetAccessedBy = 5 };
typedef struct CUstream_st* cudaStream_t;
typedef struct CUevent_st*  cudaEvent_t;
struct cudaDeviceProp {
    char name[256];
    int major, minor, multiProcessorCount, maxThreadsPerMultiProcessor;
    int memoryBusWidth, memoryClockRate, warpSize, maxThreadsPerBlock;
    unsigned long totalGlobalMem, sharedMemPerBlock, sharedMemPerBlockOptin;
};
enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice,
                      cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice,
                      cudaMemcpyDefault };
enum { cudaHostAllocDefault = 0, cudaHostAllocPortable = 1,
       cudaHostAllocMapped = 2, cudaHostAllocWriteCombined = 4 };
enum { cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
       cudaFuncAttributePreferredSharedMemoryCarveout = 9 };
enum { cudaStreamDefault = 0, cudaStreamNonBlocking = 1 };
enum { cudaEventDefault = 0, cudaEventDisableTiming = 2 };
extern "C" {
const char* cudaGetErrorString(...);
cudaError_t cudaGetLastError(...);      cudaError_t cudaPeekAtLastError(...);
cudaError_t cudaMalloc(...);            cudaError_t cudaFree(...);
cudaError_t cudaMallocHost(...);        cudaError_t cudaFreeHost(...);
cudaError_t cudaHostAlloc(...);         cudaError_t cudaMallocManaged(...);
cudaError_t cudaMemcpy(...);            cudaError_t cudaMemcpyAsync(...);
cudaError_t cudaMemset(...);            cudaError_t cudaMemsetAsync(...);
cudaError_t cudaMemGetInfo(...);
cudaError_t cudaDeviceSynchronize(...); cudaError_t cudaStreamSynchronize(...);
cudaError_t cudaGetDeviceProperties(...);
cudaError_t cudaSetDevice(...);         cudaError_t cudaGetDevice(...);
cudaError_t cudaGetDeviceCount(...);    cudaError_t cudaDeviceGetAttribute(...);
cudaError_t cudaFuncSetAttribute(...);
cudaError_t cudaStreamCreate(...);      cudaError_t cudaStreamDestroy(...);
cudaError_t cudaStreamCreateWithFlags(...);
cudaError_t cudaEventCreate(...);       cudaError_t cudaEventDestroy(...);
cudaError_t cudaEventCreateWithFlags(...);
cudaError_t cudaEventRecord(...);       cudaError_t cudaEventSynchronize(...);
cudaError_t cudaEventElapsedTime(...);
cudaError_t cudaStreamWaitEvent(...);
cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(...);
cudaError_t cudaMemAdvise(...);
}
// atomics (parse-only; nvcc's real overload set is wider — templates match any;
// the value parameter is deduced separately so `atomicAdd(unsigned*, 1)` and
// `atomicAdd(float*, double_expr)` resolve the way nvcc's overloads do)
template <class T, class U> T atomicAdd(T*, U);  template <class T, class U> T atomicSub(T*, U);
template <class T, class U> T atomicExch(T*, U); template <class T, class U> T atomicMin(T*, U);
template <class T, class U> T atomicMax(T*, U);  template <class T, class U> T atomicAnd(T*, U);
template <class T, class U> T atomicOr(T*, U);   template <class T, class U> T atomicXor(T*, U);
template <class T, class U, class V> T atomicCAS(T*, U, V);
unsigned atomicInc(unsigned*, unsigned); unsigned atomicDec(unsigned*, unsigned);
// --- cuBLAS / cuBLASLt (cublas_v2.h / cublasLt.h stand-ins), host-only ---
typedef int cudaDataType_t; typedef int cublasDataType_t;
typedef int cublasComputeType_t; typedef int cublasOperation_t;
typedef int cublasStatus_t;
typedef struct { int _; } *cublasHandle_t, *cublasLtHandle_t,
    *cublasLtMatmulDesc_t, *cublasLtMatrixLayout_t, *cublasLtMatmulPreference_t;
enum { CUDA_R_32F = 0, CUDA_R_64F = 1, CUDA_R_16F = 2, CUDA_R_16BF = 14,
       CUDA_R_8F_E4M3 = 28, CUDA_R_8F_E5M2 = 29 };
enum { CUBLAS_COMPUTE_16F = 64, CUBLAS_COMPUTE_32F = 68,
       CUBLAS_COMPUTE_32F_FAST_16F = 74, CUBLAS_COMPUTE_32F_FAST_16BF = 75,
       CUBLAS_COMPUTE_32F_FAST_TF32 = 77 };
enum { CUBLAS_STATUS_SUCCESS = 0 };
enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2 };
typedef int cublasLtMatrixLayoutAttribute_t;
typedef int cublasLtEpilogue_t;
typedef int cublasLtMatmulDescAttributes_t;
typedef int cublasLtMatmulPreferenceAttributes_t;
struct cublasLtMatmulHeuristicResult_t { int algo; unsigned long workspaceSize;
                                         int state; float wavesCount; };
enum { CUBLASLT_MATRIX_LAYOUT_TYPE = 0, CUBLASLT_MATRIX_LAYOUT_ORDER = 1,
       CUBLASLT_MATRIX_LAYOUT_ROWS = 2, CUBLASLT_MATRIX_LAYOUT_COLS = 3,
       CUBLASLT_MATRIX_LAYOUT_LD = 4,
       CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
       CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6 };
enum { CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1,
       CUBLASLT_MATMUL_DESC_TRANSA = 3, CUBLASLT_MATMUL_DESC_TRANSB = 4,
       CUBLASLT_MATMUL_DESC_EPILOGUE = 7,
       CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8,
       CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 11,
       CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 12,
       CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26 };
enum { CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1 };
enum { CUBLASLT_EPILOGUE_DEFAULT = 1, CUBLASLT_EPILOGUE_BIAS = 4,
       CUBLASLT_EPILOGUE_GELU_AUX = 160, CUBLASLT_EPILOGUE_GELU_AUX_BIAS = 164,
       CUBLASLT_EPILOGUE_DGELU = 192, CUBLASLT_EPILOGUE_BGRADB = 512 };
extern "C" {
cublasStatus_t cublasLtCreate(...);              cublasStatus_t cublasLtDestroy(...);
cublasStatus_t cublasLtMatmul(...);
cublasStatus_t cublasLtMatmulDescCreate(...);    cublasStatus_t cublasLtMatmulDescDestroy(...);
cublasStatus_t cublasLtMatmulDescSetAttribute(...);
cublasStatus_t cublasLtMatrixLayoutCreate(...);  cublasStatus_t cublasLtMatrixLayoutDestroy(...);
cublasStatus_t cublasLtMatrixLayoutSetAttribute(...);
cublasStatus_t cublasLtMatmulPreferenceCreate(...);
cublasStatus_t cublasLtMatmulPreferenceDestroy(...);
cublasStatus_t cublasLtMatmulPreferenceSetAttribute(...);
cublasStatus_t cublasLtMatmulAlgoGetHeuristic(...);
}
// llm.c touches many cublasLt attribute/epilogue enums in HOST wrappers; any
// residual undeclared identifier there stays host-side and cannot gate a
// device statement in another function (offset-overlap rule).
// --- NVTX + profiler (nvtx3/*, cuda_profiler_api.h stand-ins) ---
// A MISSING include is a FATAL clang error: diagnostics go silent after it and
// semantic recovery starts silently DROPPING initializers that reference class
// statics (observed: `int idx = (blockIdx.x*blockDim.x+threadIdx.x)*x128::size;`
// lost its whole init across llm.c while `* 8` survived). Every header the
// corpus includes must therefore exist as a stub, and the symbols its callers
// use must be declared here.
typedef int nvtxRangeId_t;
extern "C" {
int  nvtxRangePush(const char*); int nvtxRangePushA(const char*);
int  nvtxRangePop(void);
void nvtxNameCudaStreamA(...);   // llm.c passes its own (possibly error-
void nvtxNameCudaEventA(...);    // recovered) stream/event types — accept any
int  cudaProfilerStart(void); int cudaProfilerStop(void);
}
// --- builtin variables (uint3/dim3 come from the generated vector types) ---
struct dim3 { unsigned x, y, z; dim3(unsigned a=1, unsigned b=1, unsigned c=1){} };
static uint3 threadIdx, blockIdx;
static dim3  blockDim, gridDim;
static int warpSize = 32;
// --- CUDA-specific intrinsics only (declarations) ---
// We deliberately do NOT redeclare standard math (sqrtf, fabsf, fminf, abs,
// min, max, ...): those come from the file's own <math.h>/<cmath>/<algorithm>
// includes, and redeclaring them here would clash. Only __-prefixed CUDA
// builtins (and the CUDA-only rsqrt family) are provided.
extern "C" {
float  rsqrtf(float); double rsqrt(double);
float  __fdividef(float, float); float __frcp_rn(float);
float  __expf(float); float __logf(float); float __log2f(float);
float  __sinf(float); float __cosf(float); float __tanf(float);
float  __powf(float, float); float __saturatef(float);
float  __fmaf_rn(float, float, float); double __fma_rn(double, double, double);
float  __fadd_rn(float, float); float __fmul_rn(float, float);
int    __float_as_int(float); float __int_as_float(int);
unsigned __float_as_uint(float); float __uint_as_float(unsigned);
int    __popc(unsigned); int __popcll(unsigned long long);
int    __clz(int); int __ffs(int); unsigned __brev(unsigned);
int    __mul24(int, int); unsigned __umul24(unsigned, unsigned);
float  __shfl_sync(unsigned, float, int);
float  __shfl_down_sync(unsigned, float, int, int);
float  __shfl_up_sync(unsigned, float, int, int);
float  __shfl_xor_sync(unsigned, float, int, int);
}
// width defaults to warpSize in CUDA, so 3-arg calls must resolve; templates
// (outside the extern "C" block) cover non-float payloads too
template <class T> T __shfl_sync(unsigned, T, int, int = 32);
template <class T> T __shfl_down_sync(unsigned, T, unsigned, int = 32);
template <class T> T __shfl_up_sync(unsigned, T, unsigned, int = 32);
template <class T> T __shfl_xor_sync(unsigned, T, int, int = 32);
// warp reductions (sm_80+), sm_80_rt.h's overload set: add/min/max take
// int or unsigned, and/or/xor unsigned only
unsigned __reduce_add_sync(unsigned, unsigned); int __reduce_add_sync(unsigned, int);
unsigned __reduce_min_sync(unsigned, unsigned); int __reduce_min_sync(unsigned, int);
unsigned __reduce_max_sync(unsigned, unsigned); int __reduce_max_sync(unsigned, int);
unsigned __reduce_and_sync(unsigned, unsigned); unsigned __reduce_or_sync(unsigned, unsigned);
unsigned __reduce_xor_sync(unsigned, unsigned);
// cache-hint load/store intrinsics (llm.c device code uses them directly;
// real corpora also OVERLOAD them for their own types — parse-only decls)
template <class T> T __ldcs(const T*);  template <class T> T __ldcg(const T*);
template <class T> T __ldlu(const T*);  template <class T> T __ldca(const T*);
template <class T> void __stcs(T*, T);  template <class T> void __stcg(T*, T);
template <class T> void __stwb(T*, T);  template <class T> void __stwt(T*, T);
// device min/max: the EXACT overload set of crt/math_functions.h, because the
// RESULT TYPE is what a hoisted temp is declared with — `min(int, unsigned)`
// is unsigned there; a generic template that returned `int` declared the temp
// wrong and the index arithmetic in softmax_forward_kernel7 compiled to
// different SASS (the shim-only divergence the llm.c gate carried for weeks)
int min(int, int); unsigned int min(unsigned int, unsigned int);
unsigned int min(int, unsigned int); unsigned int min(unsigned int, int);
long min(long, long); unsigned long min(unsigned long, unsigned long);
unsigned long min(long, unsigned long); unsigned long min(unsigned long, long);
long long min(long long, long long); unsigned long long min(unsigned long long, unsigned long long);
unsigned long long min(long long, unsigned long long); unsigned long long min(unsigned long long, long long);
float min(float, float); double min(double, double); double min(float, double); double min(double, float);
int max(int, int); unsigned int max(unsigned int, unsigned int);
unsigned int max(int, unsigned int); unsigned int max(unsigned int, int);
long max(long, long); unsigned long max(unsigned long, unsigned long);
unsigned long max(long, unsigned long); unsigned long max(unsigned long, long);
long long max(long long, long long); unsigned long long max(unsigned long long, unsigned long long);
unsigned long long max(long long, unsigned long long); unsigned long long max(unsigned long long, long long);
float max(float, float); double max(double, double); double max(float, double); double max(double, float);
unsigned int umin(unsigned int, unsigned int); unsigned int umax(unsigned int, unsigned int);
long long llmin(long long, long long); long long llmax(long long, long long);
unsigned long long ullmin(unsigned long long, unsigned long long);
unsigned long long ullmax(unsigned long long, unsigned long long);
extern "C" {
int    __syncthreads_count(int); int __syncthreads_and(int); int __syncthreads_or(int);
#if !(defined(__clang__) && defined(__CUDA__))
void __syncthreads();      // a clang TARGET BUILTIN under the CUDA-language parse: declaring
#endif                     // it there makes every call "no matching function" (host->device)
void __threadfence(); void __threadfence_block(); void __threadfence_system();
unsigned __ballot_sync(unsigned, int); int __any_sync(unsigned, int); int __all_sync(unsigned, int);
unsigned __activemask(void); unsigned __match_any_sync(unsigned, unsigned);
void __trap(void); void __nanosleep(unsigned);
}
void __syncwarp(unsigned = 0xffffffffu);         // mask defaults to full warp
// --- device timers, __ldg, conversions and the SIMD video intrinsics ---
// Every one of these is a DEVICE BUILTIN with no header of its own: nvcc
// declares them, the shim has to as well, and an undeclared one is an ERROR
// diagnostic that makes the whole parse uncacheable (entries.py: an
// error-recovered parse is never memoised).  kernelscope's OWN inline-SASS
// marker loop calls clock(), so 30 of 67 live artifacts paid a fresh
// 170-200 ms libclang parse on every op for want of these lines.
// <time.h> gives clock() and clock_t exactly as the real chain does: a
// re-declaration here would clash with libc's own (its nothrow spelling).
// C++ linkage, not extern "C": several of these names OVERLOAD (__dp4a on
// int and unsigned, __hadd on int and __half), which C linkage forbids.
#include <time.h>
long long clock64(void);
void __prof_trigger(int);
unsigned __funnelshift_l(unsigned, unsigned, unsigned);
unsigned __funnelshift_lc(unsigned, unsigned, unsigned);
unsigned __funnelshift_r(unsigned, unsigned, unsigned);
unsigned __funnelshift_rc(unsigned, unsigned, unsigned);
unsigned __byte_perm(unsigned, unsigned, unsigned);
int __dp4a(int, int, int); unsigned __dp4a(unsigned, unsigned, unsigned);
int __dp2a_lo(int, int, int); int __dp2a_hi(int, int, int);
int __mulhi(int, int); unsigned __umulhi(unsigned, unsigned);
long long __mul64hi(long long, long long);
unsigned long long __umul64hi(unsigned long long, unsigned long long);
int __clzll(long long); int __ffsll(long long);
unsigned long long __brevll(unsigned long long);
int __sad(int, int, int); unsigned __usad(unsigned, unsigned, unsigned);
int __hadd(int, int); int __rhadd(int, int);
unsigned __uhadd(unsigned, unsigned); unsigned __urhadd(unsigned, unsigned);
int __double2hiint(double); int __double2loint(double);
double __hiloint2double(int, int);
// conversion intrinsics: one line per (result, argument) family, all four
// rounding modes, exactly as crt/device_functions.h spells them
#define __LIS_CVT4(ret, name, arg) \
    ret name##_rn(arg); ret name##_rz(arg); ret name##_ru(arg); ret name##_rd(arg);
__LIS_CVT4(float, __int2float, int)
__LIS_CVT4(float, __uint2float, unsigned)
__LIS_CVT4(float, __ll2float, long long)
__LIS_CVT4(float, __ull2float, unsigned long long)
__LIS_CVT4(int, __float2int, float)
__LIS_CVT4(unsigned, __float2uint, float)
__LIS_CVT4(long long, __float2ll, float)
__LIS_CVT4(unsigned long long, __float2ull, float)
__LIS_CVT4(int, __double2int, double)
__LIS_CVT4(unsigned, __double2uint, double)
__LIS_CVT4(long long, __double2ll, double)
__LIS_CVT4(unsigned long long, __double2ull, double)
__LIS_CVT4(float, __double2float, double)
__LIS_CVT4(double, __ll2double, long long)
__LIS_CVT4(double, __ull2double, unsigned long long)
double __int2double_rn(int); double __uint2double_rn(unsigned);
#undef __LIS_CVT4
// SIMD (video) intrinsics: unsigned in, unsigned out, 2x16-bit and 4x8-bit
#define __LIS_V(name) unsigned name(unsigned, unsigned);
#define __LIS_V2_V4(op) __LIS_V(__v##op##2) __LIS_V(__v##op##4)
__LIS_V2_V4(add) __LIS_V2_V4(addss) __LIS_V2_V4(addus)
__LIS_V2_V4(sub) __LIS_V2_V4(subss) __LIS_V2_V4(subus)
__LIS_V2_V4(avgs) __LIS_V2_V4(avgu) __LIS_V2_V4(hadds) __LIS_V2_V4(haddu)
__LIS_V2_V4(absdiffs) __LIS_V2_V4(absdiffu)
__LIS_V2_V4(maxs) __LIS_V2_V4(maxu) __LIS_V2_V4(mins) __LIS_V2_V4(minu)
__LIS_V2_V4(cmpeq) __LIS_V2_V4(cmpne)
__LIS_V2_V4(cmpges) __LIS_V2_V4(cmpgeu) __LIS_V2_V4(cmpgts) __LIS_V2_V4(cmpgtu)
__LIS_V2_V4(cmples) __LIS_V2_V4(cmpleu) __LIS_V2_V4(cmplts) __LIS_V2_V4(cmpltu)
__LIS_V2_V4(seteq) __LIS_V2_V4(setne)
__LIS_V2_V4(setges) __LIS_V2_V4(setgeu) __LIS_V2_V4(setgts) __LIS_V2_V4(setgtu)
__LIS_V2_V4(setles) __LIS_V2_V4(setleu) __LIS_V2_V4(setlts) __LIS_V2_V4(setltu)
__LIS_V(__vsads2) __LIS_V(__vsads4) __LIS_V(__vsadu2) __LIS_V(__vsadu4)
unsigned __vabs2(unsigned); unsigned __vabs4(unsigned);
unsigned __vneg2(unsigned); unsigned __vneg4(unsigned);
unsigned __vnegss2(unsigned); unsigned __vnegss4(unsigned);
unsigned __vabsss2(unsigned); unsigned __vabsss4(unsigned);
#undef __LIS_V2_V4
#undef __LIS_V
// __ldg: a TEMPLATE like the other cache-hint loads — real corpora call it on
// their own types as well as the vector ones
template <class T> T __ldg(const T*);
// packed halves from two floats (cuda_bf16.h / cuda_fp16.h)
__device__ __nv_bfloat162 __floats2bfloat162_rn(float, float);
__device__ __half2 __floats2half2_rn(float, float);
// address-space helpers (inline-PTX code feeds their results to "r"/"l" operands)
size_t __cvta_generic_to_shared(const void*); size_t __cvta_generic_to_global(const void*);
size_t __cvta_generic_to_local(const void*); size_t __cvta_generic_to_constant(const void*);
void* __cvta_shared_to_generic(size_t); void* __cvta_global_to_generic(size_t);
unsigned __isShared(const void*); unsigned __isGlobal(const void*);
unsigned __isLocal(const void*); unsigned __isConstant(const void*);
// half / bfloat16 arithmetic operators (cuda_fp16.hpp / cuda_bf16.hpp declare
// them as device overloads) — parse-only, so `a * b` on __nv_bfloat162 and
// comparisons on __half type-check instead of gating the whole statement
__device__ __half operator+(__half, __half); __device__ __half operator-(__half, __half);
__device__ __half operator*(__half, __half); __device__ __half operator/(__half, __half);
__device__ __half operator-(__half);
__device__ bool operator<(__half, __half); __device__ bool operator>(__half, __half);
__device__ bool operator<=(__half, __half); __device__ bool operator>=(__half, __half);
__device__ bool operator==(__half, __half); __device__ bool operator!=(__half, __half);
__device__ __half2 operator+(__half2, __half2); __device__ __half2 operator-(__half2, __half2);
__device__ __half2 operator*(__half2, __half2); __device__ __half2 operator/(__half2, __half2);
// vector comparisons return bool (all-lanes: __hbeq2 etc.), as in cuda_fp16.hpp
__device__ bool operator==(__half2, __half2); __device__ bool operator!=(__half2, __half2);
__device__ bool operator<(__half2, __half2); __device__ bool operator>(__half2, __half2);
__device__ bool operator<=(__half2, __half2); __device__ bool operator>=(__half2, __half2);
__device__ __nv_bfloat16 operator+(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 operator-(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 operator*(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 operator/(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 operator-(__nv_bfloat16);
__device__ bool operator<(__nv_bfloat16, __nv_bfloat16); __device__ bool operator>(__nv_bfloat16, __nv_bfloat16);
__device__ bool operator<=(__nv_bfloat16, __nv_bfloat16); __device__ bool operator>=(__nv_bfloat16, __nv_bfloat16);
__device__ bool operator==(__nv_bfloat16, __nv_bfloat16); __device__ bool operator!=(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat162 operator+(__nv_bfloat162, __nv_bfloat162);
__device__ __nv_bfloat162 operator-(__nv_bfloat162, __nv_bfloat162);
__device__ __nv_bfloat162 operator*(__nv_bfloat162, __nv_bfloat162);
__device__ __nv_bfloat162 operator/(__nv_bfloat162, __nv_bfloat162);
__device__ bool operator==(__nv_bfloat162, __nv_bfloat162); __device__ bool operator!=(__nv_bfloat162, __nv_bfloat162);
__device__ bool operator<(__nv_bfloat162, __nv_bfloat162); __device__ bool operator>(__nv_bfloat162, __nv_bfloat162);
__device__ bool operator<=(__nv_bfloat162, __nv_bfloat162); __device__ bool operator>=(__nv_bfloat162, __nv_bfloat162);
__device__ __nv_bfloat162 __hmul2(__nv_bfloat162, __nv_bfloat162); __device__ __nv_bfloat162 __hadd2(__nv_bfloat162, __nv_bfloat162);
__device__ __nv_bfloat162 __hsub2(__nv_bfloat162, __nv_bfloat162); __device__ __nv_bfloat162 __hfma2(__nv_bfloat162, __nv_bfloat162, __nv_bfloat162);
__device__ __nv_bfloat16 __hmul(__nv_bfloat16, __nv_bfloat16); __device__ __nv_bfloat16 __hadd(__nv_bfloat16, __nv_bfloat16);
__device__ __nv_bfloat16 __hsub(__nv_bfloat16, __nv_bfloat16); __device__ __nv_bfloat16 __hfma(__nv_bfloat16, __nv_bfloat16, __nv_bfloat16);
__device__ float __low2float(__nv_bfloat162); __device__ float __high2float(__nv_bfloat162);
__device__ __nv_bfloat16 __low2bfloat16(__nv_bfloat162); __device__ __nv_bfloat16 __high2bfloat16(__nv_bfloat162);
__device__ __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16);
__device__ unsigned short __bfloat16_as_ushort(__nv_bfloat16); __device__ __nv_bfloat16 __ushort_as_bfloat16(unsigned short);
__device__ unsigned short __half_as_ushort(__half); __device__ __half __ushort_as_half(unsigned short);
__device__ float2 __bfloat1622float2(__nv_bfloat162); __device__ __nv_bfloat162 __float22bfloat162_rn(float2);
__device__ float2 __half22float2(__half2); __device__ __half2 __float22half2_rn(float2);
// --- cooperative_groups stand-in (parse-only) ---
// Member RESULT TYPES match the real header on purpose: a hoisted temp is
// declared with the type clang deduces here and then compiled by nvcc against
// the real header — thread_rank()/size()/meta_group_*() are unsigned int on
// blocks, tiles and coalesced groups, unsigned long long on the grid;
// reduce()/scans return decltype(op(v, v)) exactly as the real template does.
namespace cooperative_groups {
// the GENERIC base is unsigned long long (a `thread_group g = this_thread_block()`
// erases to it); the concrete groups below override with their own widths
struct thread_group {
  unsigned long long thread_rank() const; unsigned long long size() const;
  unsigned long long num_threads() const;
  void sync() const; bool is_valid() const;
};
struct thread_block : thread_group {
  static unsigned int thread_rank(); static unsigned int size(); static unsigned int num_threads();
  static dim3 group_index(); static dim3 thread_index(); static dim3 group_dim(); static dim3 dim_threads();
};
thread_block this_thread_block();
struct cluster_group : thread_group {
  static unsigned int thread_rank(); static unsigned int size(); static unsigned int num_threads();
  static unsigned int block_rank(); static unsigned int num_blocks();
  static dim3 block_index(); static dim3 thread_index(); static dim3 dim_blocks(); static dim3 dim_threads();
  template <class T> T* map_shared_rank(T*, unsigned int) const;
};
cluster_group this_cluster();
struct grid_group : thread_group {
  static unsigned long long thread_rank(); static unsigned long long size(); static unsigned long long num_threads();
  static unsigned long long block_rank(); static unsigned long long num_blocks();
  static dim3 group_dim(); static dim3 dim_threads(); static dim3 thread_index(); static dim3 dim_blocks(); static dim3 block_index();
  void sync() const; bool is_valid() const;
};
grid_group this_grid();
struct coalesced_group {
  unsigned int thread_rank() const; unsigned int size() const; unsigned int num_threads() const;
  unsigned int meta_group_rank() const; unsigned int meta_group_size() const; void sync() const;
  template <class T> T shfl(T, int) const; template <class T> T shfl_down(T, unsigned int) const;
  template <class T> T shfl_up(T, int) const; template <class T> T shfl_xor(T, unsigned int) const;
  int any(int) const; int all(int) const; unsigned int ballot(int) const;
  template <class T> unsigned int match_any(T) const; template <class T> unsigned int match_all(T, int&) const;
};
coalesced_group coalesced_threads();
template <unsigned int N, class Parent = void> struct thread_block_tile {
  thread_block_tile(); thread_block_tile(const thread_block_tile&);
  template <class P> thread_block_tile(const thread_block_tile<N, P>&);   // tile<N, G> -> tile<N>
  static unsigned int thread_rank(); static constexpr unsigned int size() { return N; }
  static constexpr unsigned int num_threads() { return N; }
  unsigned int meta_group_rank() const; unsigned int meta_group_size() const; void sync() const;
  template <class T> T shfl(T, int) const; template <class T> T shfl_down(T, unsigned int) const;
  template <class T> T shfl_up(T, int) const; template <class T> T shfl_xor(T, unsigned int) const;
  int any(int) const; int all(int) const; unsigned int ballot(int) const;
  template <class T> unsigned int match_any(T) const; template <class T> unsigned int match_all(T, int&) const;
};
template <unsigned int N, class G> thread_block_tile<N, G> tiled_partition(const G&);
template <class G> coalesced_group tiled_partition(const G&, unsigned int);
template <class G> coalesced_group binary_partition(const G&, bool);
template <class G> coalesced_group labeled_partition(const G&, int);
template <class T> struct plus { T operator()(T, T) const; };
template <class T> struct less { T operator()(T, T) const; };
template <class T> struct greater { T operator()(T, T) const; };
template <class T> struct bit_and { T operator()(T, T) const; };
template <class T> struct bit_xor { T operator()(T, T) const; };
template <class T> struct bit_or { T operator()(T, T) const; };
template <class G, class T, class Op> auto reduce(const G&, T&& v, Op&& op) -> decltype(op(v, v));
template <class G, class T, class Op> auto inclusive_scan(const G&, T&& v, Op&& op) -> decltype(op(v, v));
template <class G, class T, class Op> auto exclusive_scan(const G&, T&& v, Op&& op) -> decltype(op(v, v));
template <class G, class T> T inclusive_scan(const G&, T v);
template <class G, class T> T exclusive_scan(const G&, T v);
template <class G, class T, class Op> void reduce_update_async(const G&, T*, T&&, Op&&);
template <class G, class T, class Op> void reduce_store_async(const G&, T*, T&&, Op&&);
template <class G> void sync(const G&);
template <class G> auto thread_rank(const G& g) -> decltype(g.thread_rank());   // follows the group
template <class G> auto group_size(const G& g) -> decltype(g.num_threads());
template <class G, class T> void memcpy_async(const G&, T*, const T*, unsigned long);
template <class G> void wait(const G&);
}
#endif
"""

# CUDA headers replaced with stand-ins so includes resolve to the shim; one real header would
# pull in host_defines.h, which redefines __global__ and breaks annotate-based detection.
_STUB_HEADERS = [
    "cuda_runtime.h",
    "cuda_runtime_api.h",
    "device_launch_parameters.h",
    "cuda.h",
    "cudaTypedefs.h",
    "device_functions.h",
    "cuda_fp16.h",
    "cuda_bf16.h",
    "cuda_fp8.h",
    "sm_61_intrinsics.h",
    "cublas_v2.h",
    "cublas_api.h",
    "cublasLt.h",
    "cusparse.h",
    "cusolverDn.h",
    "curand.h",
    "curand_kernel.h",
    "cudnn.h",
    "cudnn_frontend.h",
    "cufft.h",
    "nccl.h",
    "mma.h",
    "cuda_pipeline.h",
    "cooperative_groups.h",
    "cooperative_groups/reduce.h",
    "cooperative_groups/scan.h",
    "cooperative_groups/details/reduce.h",
    "cooperative_groups/details/scan.h",
    "cooperative_groups/memcpy_async.h",
    "nvtx3/nvToolsExt.h",
    "nvtx3/nvToolsExtCudaRt.h",
    "nvToolsExt.h",
    "cuda_profiler_api.h",
    "thrust/device_vector.h",
    "cub/cub.cuh",
]


#: each stand-in header's text: it includes the shim by its absolute path
_STUB_TEXT = "#pragma once\n#include \"%s\"\n"


def shim_fingerprint() -> str:
    """Content hash of every file the shim's directory holds: the header with its vector types, and
    the stand-in headers' names and text (key any salvage-verdict cache on it). It names that
    directory, so two code versions on one temp dir never rewrite each other's files."""
    import hashlib
    h = hashlib.sha256()
    for part in (_SHIM_HEADER, _vector_types(), _STUB_TEXT, *_STUB_HEADERS):
        h.update(part.encode() + b"\0")
    return h.hexdigest()[:12]


def _vector_types() -> str:
    """The standard CUDA vector types (float4, int2, uint3, ...) and make_* (structure only)."""
    bases = [("char", "signed char"), ("uchar", "unsigned char"),
             ("short", "short"), ("ushort", "unsigned short"),
             ("int", "int"), ("uint", "unsigned int"),
             ("long", "long"), ("ulong", "unsigned long"),
             ("longlong", "long long"), ("ulonglong", "unsigned long long"),
             ("float", "float"), ("double", "double")]
    comps = ["x", "y", "z", "w"]
    out = []
    for name, ctype in bases:
        for n in (1, 2, 3, 4):
            members = ", ".join(comps[:n])
            args = ", ".join(f"{ctype} {comps[i]}" for i in range(n))
            out.append(f"struct {name}{n} {{ {ctype} {members}; }};")
            out.append(f"static inline {name}{n} make_{name}{n}({args}) "
                       f"{{ {name}{n} __r{{}}; return __r; }}")
    return "\n".join(out)


@lru_cache(maxsize=1)
def _builtin_include_dirs() -> List[str]:
    """A directory of freestanding builtin headers (stddef.h, ...): the pip libclang wheel ships
    none, so borrow GCC's."""
    import glob as _glob
    dirs: List[str] = []
    pats = ["/usr/lib/gcc/*/*/include", "/usr/lib/gcc/*/*/include-fixed"]
    if sys.platform == "darwin":
        # macOS: the CLT/Xcode clang resource dir
        pats += ["/Library/Developer/CommandLineTools/usr/lib/clang/*/include",
                 "/Applications/Xcode.app/Contents/Developer/Toolchains/"
                 "XcodeDefault.xctoolchain/usr/lib/clang/*/include"]
    for pat in pats:
        for d in sorted(_glob.glob(pat)):
            if os.path.exists(os.path.join(d, "stddef.h")):
                dirs.append(d)
    return dirs[:2]


def _holds(path: str, content: str) -> "bool | None":
    """Does ``path`` hold ``content``? None when there is no file there."""
    try:
        with open(path, encoding="utf-8") as f:     # the encoding it is written in (and clang reads)
            return f.read() == content
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return False


def _write_if_changed(path: str, content: str) -> None:
    """Write ``path`` whole unless it holds ``content`` already: a half-written shared header
    silently drops split statements. 0600 in the private directory; derived, so no fsync.

    An absent file is linked into place (``overwrite=False``), which fails when another writer
    published it first, so a writer that found it missing and was delayed never replaces the same
    bytes again: that would move a settled shim's inode and ctime, and the AST memo would refuse a
    parse through it (entries._CLOSURE_SETTLE_NS). Only a file with other bytes is replaced."""
    held = _holds(path, content)
    if held:
        return
    if held is None:
        # the link's source name is unlinked after it, which moves the published file's ctime once
        # more: a parse spanning that unlink is not kept
        try:
            _rio.atomic_write_text(path, content, fsync=False, create_mode=0o600, overwrite=False)
            return
        except FileExistsError:
            if _holds(path, content):
                return                      # another writer published the same bytes first
    _rio.atomic_write_text(path, content, fsync=False, create_mode=0o600)


@lru_cache(maxsize=1)
def _shim_built(tempdir: str) -> str:
    # Keyed by content hash, so two package versions on one host never fight over one path, and by
    # the effective uid in a private 0700 directory, so a second Unix user neither fails to write it
    # nor parses headers another user planted there (the original report; private_tmp refuses anything else).
    # ``tempdir`` is the process's lasting temp dir, where private_tmp_dir makes it, and only keys this
    # cache: a fork that moved its temp dir makes its own shim there. A person's serve is one
    # (personal_backend._bootstrap). Its warm parent made the shim in the box's /tmp as it started
    # (serve.load_server), and in the serve's view of the filesystem /tmp's owner, root, reads as
    # uid 65534, so private_tmp refuses that shim there.
    from rsi_core.private_tmp import private_tmp_dir
    d = private_tmp_dir(f"lineinfo_split_shim_{shim_fingerprint()}")
    for p, text in _shim_contents(d).items():
        os.makedirs(os.path.dirname(p), exist_ok=True)   # nested (cooperative_groups/...)
        _write_if_changed(p, text)
    return d


def _shim_contents(d: str) -> dict:
    """``{path: text}`` of every file the shim's directory ``d`` holds: the header with its vector
    types, and the stand-in headers, which include it by its absolute path."""
    shim_path = os.path.join(d, "shim.h")
    out = {shim_path: _SHIM_HEADER.replace("// __LIS_VECTOR_TYPES__", _vector_types())}
    for h in _STUB_HEADERS:
        out[os.path.join(d, "include", h)] = _STUB_TEXT % shim_path
    return out


def write_early() -> None:
    """Make the shim now, outside any parse, where this process's temp dir lacks it: at a serve's,
    a worker's or the zygote's start (serve.load_server, after a worker enters its jail) and at a
    build's start (serve/recompile.py:build). The AST memo keeps no parse whose closure was written
    within its settle window (entries._CLOSURE_SETTLE_NS), so a parse that had to write the shim
    itself is not kept. Advisory: a parse makes it anyway, or says why it cannot.

    Each of the shim's files is confirmed here, and only a missing one is made again, so the files
    still there keep their inode and ctime. Each use checks shim.h alone (_shim_readable), which every
    parse reads, so a stand-in header a temp cleaner took one by one, and kept shim.h, is made again
    only here: a kernel that includes it would otherwise hit clang's fatal "file not found" for the
    rest of the serve's life."""
    try:
        for p, text in _shim_contents(_shim_dir()).items():
            if not os.path.lexists(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                _write_if_changed(p, text)
    except Exception:                       # noqa: BLE001 - the first parse makes it, or refuses
        pass


def _shim_dir() -> str:
    """The shim's private directory, written once and checked again on every use (an lstat and
    a stat): a temp cleaner may remove it, and another user may then make the same name and
    plant a shim.h. Gone, it is made and written again; there but not private, it is refused
    (rsi_core.private_tmp.PrivateDirRefused)."""
    from rsi_core.private_tmp import lasting_tempdir, still_private
    d = _shim_built(lasting_tempdir())
    if not still_private(d) or not _shim_readable(d):
        # gone, or held from before a read jail this process entered (a fork of a process that had
        # made it, as tests/test_first_open_split_ui.py's op worker is): made again where this
        # process's temp dir is now
        _shim_built.cache_clear()
        d = _shim_built(lasting_tempdir())
    return d


def _shim_readable(d: str) -> bool:
    """Can this process open the shim's header? A Landlock read jail lets a stat through and refuses
    the open, so still_private alone passes a directory every parse then fails to read."""
    try:
        with open(os.path.join(d, "shim.h"), "rb"):
            return True
    except OSError:
        return False                  # gone (a temp cleaner took the file and kept its directory) or refused


_shim_dir.cache_clear = _shim_built.cache_clear      # type: ignore[attr-defined]


def clang_args(extra_include_dirs: List[str] | None = None,
               arch: int = 890,
               defines: List[str] | None = None) -> List[str]:
    """The clang args that parse a ``.cu`` against the shim (CUDA device pass, ``-nocudainc``:
    the shim is the whole CUDA surface). ``defines`` become ``-D`` after the includes so the
    parse sees nvcc's preprocessor branches."""
    from . import clang_setup          # local: clang_setup imports nothing from here
    d = _shim_dir()
    shim = os.path.join(d, "shim.h")
    inc = os.path.join(d, "include")
    args = [
        "-x", "cuda", "-std=c++17",
        "--cuda-device-only",
        *clang_setup.gpu_arch_args(arch),
        "-nocudainc", "-nocudalib",
        "-Wno-unknown-cuda-version",
        "-include", shim,
        "-I", inc,
        "-D__CUDACC__",
        "-D__NVCC__",
        "-Wno-everything",
        "-ferror-limit=0",
    ]
    for d in _builtin_include_dirs():
        args += ["-isystem", d]
    for extra in (extra_include_dirs or []):
        args += ["-I", extra]
    args += libraries.system_flags()
    args += clang_setup.defines_to_flags(defines)
    return args
