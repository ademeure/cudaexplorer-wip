"use strict";
// window.CudaHelp — the CUDA help table for the source editor (docs/SOURCE_IDE.md).
//
// One row per builtin, qualifier, intrinsic, runtime call or PTX instruction:
// a one-line description and a link into the NVIDIA docs. srcide.js turns
// the rows into Monaco completions; only the `kernelscope` rows (the tool's
// own syntax) also answer a HOVER — CUDA and PTX rows never do. The table is
// data; it has no DOM and loads in node (tests/js_srcide_logic.mjs).
//
// INLINE holds the inline SASS words that mean something only in one place:
// a binder list (`ctx` "binders"), the mode inside sched(...) ("sched"), a
// block body ("body"), a control span ("span") or the `else` after a block
// ("else", named by the block's token). They stay out of TABLE, so a variable
// named `out` gets no help and keeps its rename; srcide.js answers them by
// where the cursor is. tests/test_inline_sass_help_coverage.py fails when a
// word the inline SASS parser reads has no row here.
//
// Keep every `doc` to one plain sentence (two for an inline SASS row, which
// also carries a one-line `example`). The link goes to the page that
// documents the item; an anchor is used only where the docs have a stable one.
(function () {
  const PG = "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html";
  const PTX = "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html";
  const RT = "https://docs.nvidia.com/cuda/cuda-runtime-api/index.html";
  const MATH = "https://docs.nvidia.com/cuda/cuda-math-api/index.html";
  const CG = PG + "#cooperative-groups";
  // the inline SASS reference page, one anchor per word (the ids of inline_sass/reference.py's entries)
  const KS_REF = "sassref.html#";

  // kind: builtin | qualifier | sync | warp | memory | atomic | math | type |
  //       cg | runtime | ptx | kernelscope
  const T = [];
  const add = (kind, name, sig, doc, url, example) => T.push(example
    ? { kind, name, sig, doc, url, example } : { kind, name, sig, doc, url });

  // ---- built-in variables
  const dims = PG + "#built-in-variables";
  add("builtin", "threadIdx", "uint3 threadIdx", "Index of this thread inside its block (.x .y .z).", dims);
  add("builtin", "blockIdx", "uint3 blockIdx", "Index of this block inside the grid (.x .y .z).", dims);
  add("builtin", "blockDim", "dim3 blockDim", "Number of threads per block in each dimension.", dims);
  add("builtin", "gridDim", "dim3 gridDim", "Number of blocks in the grid in each dimension.", dims);
  add("builtin", "warpSize", "int warpSize", "Threads per warp; 32 on every current GPU.", dims);
  add("builtin", "threadIdx.x", "unsigned threadIdx.x", "Thread index along x inside the block; warps are cut from the linear thread index (x fastest, then y, then z), so in a 1-D block a warp is 32 consecutive x values.", dims);
  add("builtin", "threadIdx.y", "unsigned threadIdx.y", "Thread index along y inside the block.", dims);
  add("builtin", "threadIdx.z", "unsigned threadIdx.z", "Thread index along z inside the block.", dims);
  add("builtin", "blockIdx.x", "unsigned blockIdx.x", "Block index along x inside the grid.", dims);
  add("builtin", "blockIdx.y", "unsigned blockIdx.y", "Block index along y inside the grid.", dims);
  add("builtin", "blockIdx.z", "unsigned blockIdx.z", "Block index along z inside the grid.", dims);
  add("builtin", "blockDim.x", "unsigned blockDim.x", "Threads per block along x.", dims);
  add("builtin", "blockDim.y", "unsigned blockDim.y", "Threads per block along y.", dims);
  add("builtin", "blockDim.z", "unsigned blockDim.z", "Threads per block along z.", dims);
  add("builtin", "gridDim.x", "unsigned gridDim.x", "Blocks in the grid along x.", dims);
  add("builtin", "gridDim.y", "unsigned gridDim.y", "Blocks in the grid along y.", dims);
  add("builtin", "gridDim.z", "unsigned gridDim.z", "Blocks in the grid along z.", dims);

  // ---- qualifiers
  const q = PG + "#function-execution-space-specifiers";
  const vq = PG + "#variable-memory-space-specifiers";
  add("qualifier", "__global__", /* not a wait: a code example or abbreviated explanation. */ "__global__ void kernel(...)", "A kernel: runs on the GPU, launched from the host with <<<grid, block>>>.", q);
  add("qualifier", "__device__", "__device__", "Runs on the GPU and is called from GPU code only.", q);
  add("qualifier", "__host__", "__host__", "Runs on the CPU; combine with __device__ to compile for both.", q);
  add("qualifier", "__shared__", "__shared__ T name[N]", "Per-block shared memory: fast, visible to every thread of the block.", vq);
  add("qualifier", "__constant__", "__constant__ T name", "Constant memory: read-only on the GPU, cached, best when every thread reads the same address.", vq);
  add("qualifier", "__managed__", "__managed__ T name", "Unified memory variable reachable from host and device.", vq);
  add("qualifier", "__restrict__", "T* __restrict__ p", "Promise that pointers do not alias; lets the compiler keep values in registers and use LDG.", PG + "#restrict");
  add("qualifier", "__launch_bounds__", "__launch_bounds__(maxThreads, minBlocks)", "Caps threads per block and asks for a register budget that fits minBlocks per SM.", PG + "#launch-bounds");
  add("qualifier", "__grid_constant__", "const __grid_constant__ T p", "Kernel parameter that stays in parameter memory, so its address is legal.", PG + "#grid-constant");
  add("qualifier", "__cluster_dims__", "__cluster_dims__(x, y, z)", "Compile-time thread block cluster shape (sm_90+).", PG + "#thread-block-clusters");
  add("qualifier", "__forceinline__", "__forceinline__", "Always inline this device function.", PG + "#noinline-and-forceinline");
  add("qualifier", "__noinline__", "__noinline__", "Never inline this device function; it becomes a CALL in SASS.", PG + "#noinline-and-forceinline");
  add("qualifier", "__align__", "__align__(N)", "Align a type or variable to N bytes.", PG + "#size-and-alignment-requirement");

  // ---- synchronization and fences
  const sy = PG + "#synchronization-functions";
  const mf = PG + "#memory-fence-functions";
  add("sync", "__syncthreads", "void __syncthreads()", "Block-wide barrier; every thread of the block must reach it (BAR.SYNC).", sy);
  add("sync", "__syncthreads_count", "int __syncthreads_count(int pred)", "Barrier that also counts the threads whose pred is non-zero.", sy);
  add("sync", "__syncthreads_and", "int __syncthreads_and(int pred)", "Barrier that also ANDs pred across the block.", sy);
  add("sync", "__syncthreads_or", "int __syncthreads_or(int pred)", "Barrier that also ORs pred across the block.", sy);
  add("sync", "__syncwarp", "void __syncwarp(unsigned mask = 0xffffffff)", "Warp-level barrier for the lanes in mask; required before reading another lane's shared-memory write.", sy);
  add("sync", "__threadfence", "void __threadfence()", "Device-wide memory fence: earlier writes are visible to every thread before later ones.", mf);
  add("sync", "__threadfence_block", "void __threadfence_block()", "Block-scope memory fence.", mf);
  add("sync", "__threadfence_system", "void __threadfence_system()", "System-scope memory fence (host and peer devices too).", mf);
  add("sync", "__nanosleep", "void __nanosleep(unsigned ns)", "Sleep this thread about ns nanoseconds; use in spin loops.", PG + "#nanosleep-function");
  add("sync", "__trap", "void __trap()", "Abort the kernel with an error.", PG + "#trap-function");

  // ---- warp intrinsics
  const sh = PG + "#warp-shuffle-functions";
  const wv = PG + "#warp-vote-functions";
  const wr = PG + "#warp-reduce-functions";
  add("warp", "__shfl_sync", "T __shfl_sync(mask, T v, int srcLane, int width = 32)", "Read v from lane srcLane (SHFL.IDX).", sh);
  add("warp", "__shfl_up_sync", "T __shfl_up_sync(mask, T v, unsigned delta, int width = 32)", "Read v from the lane delta below this one; low lanes keep their own value (SHFL.UP).", sh);
  add("warp", "__shfl_down_sync", "T __shfl_down_sync(mask, T v, unsigned delta, int width = 32)", "Read v from the lane delta above this one; high lanes keep their own value (SHFL.DOWN).", sh);
  add("warp", "__shfl_xor_sync", "T __shfl_xor_sync(mask, T v, int laneMask, int width = 32)", "Read v from lane (lane ^ laneMask); the butterfly step of a warp reduce (SHFL.BFLY).", sh);
  add("warp", "__ballot_sync", "unsigned __ballot_sync(mask, int pred)", "One bit per lane: pred was non-zero (VOTE.BALLOT).", wv);
  add("warp", "__any_sync", "int __any_sync(mask, int pred)", "1 when any lane in mask has pred non-zero.", wv);
  add("warp", "__all_sync", "int __all_sync(mask, int pred)", "1 when every lane in mask has pred non-zero.", wv);
  add("warp", "__activemask", "unsigned __activemask()", "Bit mask of the lanes that are active right now; not a sync point.", wv);
  add("warp", "__match_any_sync", "unsigned __match_any_sync(mask, T v)", "Mask of the lanes that hold the same v as this lane.", PG + "#warp-match-functions");
  add("warp", "__match_all_sync", "unsigned __match_all_sync(mask, T v, int* pred)", "Full mask when every lane holds the same v, else 0.", PG + "#warp-match-functions");
  add("warp", "__reduce_add_sync", "T __reduce_add_sync(mask, T v)", "Warp-wide add of v (REDUX on sm_80+).", wr);
  add("warp", "__reduce_min_sync", "T __reduce_min_sync(mask, T v)", "Warp-wide minimum (REDUX on sm_80+).", wr);
  add("warp", "__reduce_max_sync", "T __reduce_max_sync(mask, T v)", "Warp-wide maximum (REDUX on sm_80+).", wr);
  add("warp", "__reduce_and_sync", "T __reduce_and_sync(mask, T v)", "Warp-wide bitwise AND.", wr);
  add("warp", "__reduce_or_sync", "T __reduce_or_sync(mask, T v)", "Warp-wide bitwise OR.", wr);
  add("warp", "__reduce_xor_sync", "T __reduce_xor_sync(mask, T v)", "Warp-wide bitwise XOR.", wr);
  add("warp", "__popc", "int __popc(unsigned v)", "Number of set bits (POPC).", MATH);
  add("warp", "__clz", "int __clz(int v)", "Leading zero count (FLO based).", MATH);
  add("warp", "__ffs", "int __ffs(int v)", "1-based index of the lowest set bit, 0 when none.", MATH);
  add("warp", "__brev", "unsigned __brev(unsigned v)", "Reverse the bit order (BREV).", MATH);
  add("warp", "__byte_perm", "unsigned __byte_perm(unsigned a, unsigned b, unsigned sel)", "Pick 4 bytes from the 8 bytes of a and b (PRMT).", MATH);
  add("warp", "__funnelshift_l", "unsigned __funnelshift_l(lo, hi, shift)", "Shift the 64-bit pair hi:lo left and keep the high word (SHF.L).", MATH);
  add("warp", "__funnelshift_r", "unsigned __funnelshift_r(lo, hi, shift)", "Shift the 64-bit pair hi:lo right and keep the low word (SHF.R).", MATH);

  // ---- memory
  const ldg = PG + "#read-only-data-cache-load-function";
  const ch = PG + "#load-functions-using-cache-hints";
  add("memory", "__ldg", "T __ldg(const T* p)", "Load through the read-only data cache (LDG.CONSTANT); the data must not change during the kernel.", ldg);
  add("memory", "__ldcg", "T __ldcg(const T* p)", "Load cached in L2 only, skip L1 (.cg).", ch);
  add("memory", "__ldca", "T __ldca(const T* p)", "Load cached at all levels (.ca).", ch);
  add("memory", "__ldcs", "T __ldcs(const T* p)", "Streaming load, evict-first (.cs).", ch);
  add("memory", "__ldlu", "T __ldlu(const T* p)", "Last-use load: the line may be dropped after (.lu).", ch);
  add("memory", "__ldcv", "T __ldcv(const T* p)", "Load with the .cv cache hint: a matching cached line is fetched again (meant for system memory that changes underneath); a cache operator, not a memory fence.", ch);
  add("memory", "__stcg", "void __stcg(T* p, T v)", "Store cached in L2 only (.cg).", PG + "#store-functions-using-cache-hints");
  add("memory", "__stcs", "void __stcs(T* p, T v)", "Streaming store, evict-first (.cs).", PG + "#store-functions-using-cache-hints");
  add("memory", "__stwb", "void __stwb(T* p, T v)", "Write-back store (.wb).", PG + "#store-functions-using-cache-hints");
  add("memory", "__stwt", "void __stwt(T* p, T v)", "Write-through store (.wt).", PG + "#store-functions-using-cache-hints");
  add("memory", "memcpy_async", "cuda::memcpy_async(group, dst, src, size, pipeline)", "Asynchronous global-to-shared copy (cp.async / bulk copies), completed through a pipeline or barrier.", PG + "#asynchronous-data-copies");
  add("memory", "cuda::pipeline", "cuda::pipeline<scope>", "Stages for memcpy_async: producer_acquire / commit / consumer_wait / release.", PG + "#asynchronous-data-copies-using-cuda-pipeline");
  add("memory", "cuda::barrier", "cuda::barrier<cuda::thread_scope_block>", "Arrive/wait barrier in shared memory; backs mbarrier on sm_80+.", PG + "#asynchronous-barrier");

  // ---- atomics
  const at = PG + "#atomic-functions";
  const ATOMS = [["atomicAdd", "old = *p; *p += v"], ["atomicSub", "old = *p; *p -= v"],
    ["atomicExch", "old = *p; *p = v"], ["atomicMin", "old = *p; *p = min(old, v)"],
    ["atomicMax", "old = *p; *p = max(old, v)"], ["atomicInc", "old = *p; *p = (old >= v) ? 0 : old + 1"],
    ["atomicDec", "old = *p; *p = (old == 0 || old > v) ? v : old - 1"],
    ["atomicCAS", "old = *p; if (old == cmp) *p = v"], ["atomicAnd", "old = *p; *p &= v"],
    ["atomicOr", "old = *p; *p |= v"], ["atomicXor", "old = *p; *p ^= v"]];
  ATOMS.forEach(([n, what]) => add("atomic", n, "T " + n + "(T* p, " + (n === "atomicCAS" ? "T cmp, " : "") + "T v)",
    "Atomic read-modify-write in global or shared memory: " + what + "; returns old (ATOM / RED when unused).", at));
  add("atomic", "atomicAdd_block", "T atomicAdd_block(T* p, T v)", "atomicAdd with block scope: cheaper, only ordered against this block.", at);
  add("atomic", "atomicAdd_system", "T atomicAdd_system(T* p, T v)", "atomicAdd with system scope: ordered against the host and peers.", at);

  // ---- math intrinsics
  const im = PG + "#intrinsic-functions";
  add("math", "__fdividef", "float __fdividef(float a, float b)", "Fast approximate a / b (MUFU.RCP + FMUL); no division-by-zero care.", im);
  add("math", "__expf", "float __expf(float x)", "Fast approximate exp (MUFU.EX2 based).", im);
  add("math", "__exp10f", "float __exp10f(float x)", "Fast approximate 10^x.", im);
  add("math", "__logf", "float __logf(float x)", "Fast approximate natural log (MUFU.LG2 based).", im);
  add("math", "__log2f", "float __log2f(float x)", "Fast approximate log2 (MUFU.LG2).", im);
  add("math", "__powf", "float __powf(float x, float y)", "Fast approximate power.", im);
  add("math", "__sinf", "float __sinf(float x)", "Fast approximate sin (MUFU.SIN); range-reduced input only.", im);
  add("math", "__cosf", "float __cosf(float x)", "Fast approximate cos (MUFU.COS).", im);
  add("math", "__tanf", "float __tanf(float x)", "Fast approximate tan.", im);
  add("math", "__sincosf", "void __sincosf(float x, float* s, float* c)", "Fast approximate sin and cos in one call.", im);
  add("math", "__fmaf_rn", "float __fmaf_rn(float a, float b, float c)", "Fused multiply-add, round to nearest (one FFMA).", im);
  add("math", "__fmul_rn", "float __fmul_rn(float a, float b)", "Multiply that is never fused into an FMA.", im);
  add("math", "__fadd_rn", "float __fadd_rn(float a, float b)", "Add that is never fused into an FMA.", im);
  add("math", "__fsqrt_rn", "float __fsqrt_rn(float x)", "IEEE sqrt, round to nearest.", im);
  add("math", "__frsqrt_rn", "float __frsqrt_rn(float x)", "IEEE 1/sqrt, round to nearest.", im);
  add("math", "__frcp_rn", "float __frcp_rn(float x)", "IEEE reciprocal, round to nearest.", im);
  add("math", "__saturatef", "float __saturatef(float x)", "Clamp to [0, 1] (the .SAT modifier).", im);
  add("math", "rsqrtf", "float rsqrtf(float x)", "1/sqrt(x); one MUFU.RSQ under fast math.", MATH);
  add("math", "fmaf", "float fmaf(float a, float b, float c)", "Fused multiply-add (FFMA).", MATH);
  add("math", "__float2half", "__half __float2half(float x)", "Convert float to half, round to nearest (F2FP).", MATH);
  add("math", "__half2float", "float __half2float(__half x)", "Convert half to float (HADD2.F32 or PRMT based).", MATH);
  add("math", "__float2bfloat16", "__nv_bfloat16 __float2bfloat16(float x)", "Convert float to bfloat16, round to nearest.", MATH);
  add("math", "__bfloat162float", "float __bfloat162float(__nv_bfloat16 x)", "Convert bfloat16 to float (a shift).", MATH);
  add("math", "__float22half2_rn", "__half2 __float22half2_rn(float2 v)", "Pack two floats into a half2.", MATH);
  add("math", "__floats2half2_rn", "__half2 __floats2half2_rn(float a, float b)", "Pack two floats into a half2 (F2FP.PACK_AB).", MATH);
  add("math", "__float2int_rn", "int __float2int_rn(float x)", "Float to int, round to nearest even (F2I).", MATH);
  add("math", "__float2int_rz", "int __float2int_rz(float x)", "Float to int, truncate (F2I.TRUNC).", MATH);
  add("math", "__int_as_float", "float __int_as_float(int x)", "Reinterpret the bits; no instruction.", MATH);
  add("math", "__float_as_int", "int __float_as_int(float x)", "Reinterpret the bits; no instruction.", MATH);
  add("math", "__float_as_uint", "unsigned __float_as_uint(float x)", "Reinterpret the bits; no instruction.", MATH);
  add("math", "__uint_as_float", "float __uint_as_float(unsigned x)", "Reinterpret the bits; no instruction.", MATH);
  add("math", "__double_as_longlong", "long long __double_as_longlong(double x)", "Reinterpret the bits; no instruction.", MATH);
  add("math", "__longlong_as_double", "double __longlong_as_double(long long x)", "Reinterpret the bits; no instruction.", MATH);
  add("math", "__hfma2", "__half2 __hfma2(__half2 a, __half2 b, __half2 c)", "Two half FMAs in one HFMA2.", MATH);
  add("math", "__hadd2", "__half2 __hadd2(__half2 a, __half2 b)", "Two half adds in one HADD2.", MATH);
  add("math", "__hmul2", "__half2 __hmul2(__half2 a, __half2 b)", "Two half multiplies in one HMUL2.", MATH);
  add("math", "__hmax2", "__half2 __hmax2(__half2 a, __half2 b)", "Two half maximums in one HMNMX2.", MATH);

  // ---- types
  const vt = PG + "#built-in-vector-types";
  add("type", "dim3", "dim3(x = 1, y = 1, z = 1)", "Grid or block shape for a launch; missing dims are 1.", PG + "#dim3");
  ["char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "longlong", "ulonglong", "float", "double"].forEach(b => {
    [1, 2, 3, 4].forEach(n => add("type", b + n, b + n, "Vector of " + n + " " + b + "; aligned so a 2- or 4-wide load or store is ONE wide LDG/STG.", vt));
  });
  add("type", "half", "half", "16-bit float (cuda_fp16.h); math is fastest on __half2 pairs.", MATH);
  add("type", "__half", "__half", "16-bit float (cuda_fp16.h); math is fastest on __half2 pairs.", MATH);
  add("type", "__half2", "__half2", "Two halves in 32 bits; the natural unit of HFMA2 / HADD2.", MATH);
  add("type", "half2", "half2", "Two halves in 32 bits; the natural unit of HFMA2 / HADD2.", MATH);
  add("type", "__nv_bfloat16", "__nv_bfloat16", "16-bit brain float (cuda_bf16.h): float's exponent, 7 mantissa bits.", MATH);
  add("type", "__nv_bfloat162", "__nv_bfloat162", "Two bfloat16 in 32 bits.", MATH);
  add("type", "__nv_fp8_e4m3", "__nv_fp8_e4m3", "8-bit float e4m3 (cuda_fp8.h), sm_89+.", MATH);
  add("type", "__nv_fp8_e5m2", "__nv_fp8_e5m2", "8-bit float e5m2 (cuda_fp8.h), sm_89+.", MATH);
  add("type", "cudaStream_t", "cudaStream_t", "A stream: work in one stream runs in order.", RT);
  add("type", "cudaEvent_t", "cudaEvent_t", "An event: records a point in a stream, used for timing and waits.", RT);
  add("type", "cudaError_t", "cudaError_t", "Runtime error code; cudaSuccess is 0.", RT);

  // ---- cooperative groups
  add("cg", "cooperative_groups", "namespace cooperative_groups", "Groups of threads (block, tile, warp, grid, cluster) with sync and collectives.", CG);
  add("cg", "this_thread_block", "cg::thread_block this_thread_block()", "The current block as a group; .sync() is __syncthreads.", CG);
  add("cg", "tiled_partition", "cg::tiled_partition<N>(group)", "Split a group into tiles of N threads (N = 32 gives a warp; sm_80+ allows larger).", CG);
  add("cg", "coalesced_threads", "cg::coalesced_group coalesced_threads()", "The lanes that are active now, as a group.", CG);
  add("cg", "this_grid", "cg::grid_group this_grid()", "The whole grid; grid.sync() needs a cooperative launch.", CG);
  add("cg", "this_cluster", "cg::cluster_group this_cluster()", "The thread block cluster (sm_90+): sync and distributed shared memory.", CG);
  add("cg", "reduce", "cg::reduce(group, v, op)", /* not a wait: a code example or abbreviated explanation. */ "Group-wide reduction (cg::plus, cg::less, ...); REDUX on sm_80+.", CG);
  add("cg", "inclusive_scan", "cg::inclusive_scan(group, v, op)", "Group-wide inclusive scan.", CG);

  // ---- runtime API
  add("runtime", "cudaMalloc", "cudaError_t cudaMalloc(void** p, size_t bytes)", "Allocate device memory.", RT);
  add("runtime", "cudaFree", "cudaError_t cudaFree(void* p)", "Free device memory.", RT);
  add("runtime", "cudaMemcpy", "cudaError_t cudaMemcpy(dst, src, bytes, kind)", "Synchronous copy; kind is cudaMemcpyHostToDevice etc.", RT);
  add("runtime", "cudaMemcpyAsync", "cudaError_t cudaMemcpyAsync(dst, src, bytes, kind, stream)", "Copy in a stream; pinned host memory makes it truly async.", RT);
  add("runtime", "cudaMemset", "cudaError_t cudaMemset(void* p, int byte, size_t n)", "Fill device memory byte-wise.", RT);
  add("runtime", "cudaDeviceSynchronize", "cudaError_t cudaDeviceSynchronize()", "Wait for every stream on the device.", RT);
  add("runtime", "cudaStreamSynchronize", "cudaError_t cudaStreamSynchronize(cudaStream_t s)", "Wait for one stream.", RT);
  add("runtime", "cudaGetLastError", "cudaError_t cudaGetLastError()", "Read and clear the last runtime error; check it after a launch.", RT);
  add("runtime", "cudaPeekAtLastError", "cudaError_t cudaPeekAtLastError()", "Read the last runtime error without clearing it.", RT);
  add("runtime", "cudaGetErrorString", "const char* cudaGetErrorString(cudaError_t e)", "Text for an error code.", RT);
  add("runtime", "cudaEventRecord", "cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s)", "Mark a point in a stream.", RT);
  add("runtime", "cudaEventElapsedTime", "cudaError_t cudaEventElapsedTime(float* ms, start, stop)", "Milliseconds between two recorded events.", RT);
  add("runtime", "cudaFuncSetAttribute", "cudaError_t cudaFuncSetAttribute(fn, attr, value)", "Per-kernel attribute, e.g. cudaFuncAttributeMaxDynamicSharedMemorySize above 48 KB.", RT);
  add("runtime", "cudaLaunchKernelEx", /* not a wait: a code example or abbreviated explanation. */ "cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, fn, args...)", "Launch with attributes: cluster shape, programmatic dependent launch, priority.", RT);
  add("runtime", "cudaOccupancyMaxActiveBlocksPerMultiprocessor", "cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* n, fn, blockSize, smemBytes)", "Blocks per SM the kernel can keep resident.", RT);
  add("runtime", "cudaMemcpyHostToDevice", "cudaMemcpyHostToDevice", "Copy direction: host to device.", RT);
  add("runtime", "cudaMemcpyDeviceToHost", "cudaMemcpyDeviceToHost", "Copy direction: device to host.", RT);
  add("runtime", "cudaSuccess", "cudaSuccess", "The zero error code.", RT);

  // ---- PTX (inside asm strings). Names are dotted; lookup strips trailing
  // segments, so `cp.async.cg.shared.global` finds `cp.async`.
  const p = (a) => PTX + "#" + a;
  add("ptx", "asm", /* not a wait: a code example or abbreviated explanation. */ 'asm volatile("..." : outputs : inputs : "memory")', "Inline PTX; `volatile` keeps it in place, the memory clobber orders it against loads and stores.", "https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html");
  add("ptx", "cp.async", "cp.async.{ca,cg}.shared.global [smem], [gmem], bytes", "Asynchronous 4/8/16-byte global-to-shared copy (LDGSTS); commit_group then wait_group.", p("data-movement-and-conversion-instructions-cp-async"));
  add("ptx", "cp.async.commit_group", "cp.async.commit_group", "Close the current group of cp.async copies.", p("data-movement-and-conversion-instructions-cp-async-commit-group"));
  add("ptx", "cp.async.wait_group", "cp.async.wait_group N", "Wait until at most N groups are still in flight (LDGDEPBAR / DEPBAR).", p("data-movement-and-conversion-instructions-cp-async-wait-group"));
  add("ptx", "cp.async.wait_all", "cp.async.wait_all", "Wait for every cp.async copy.", p("data-movement-and-conversion-instructions-cp-async-wait-all"));
  add("ptx", "cp.async.bulk", "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes", "Bulk (TMA) copy of a contiguous block, completed on an mbarrier (UBLKCP), sm_90+.", p("data-movement-and-conversion-instructions-cp-async-bulk"));
  add("ptx", "cp.async.bulk.tensor", "cp.async.bulk.tensor.Nd.shared::cluster.global.mbarrier::complete_tx::bytes", "Tensor-map (TMA) tile copy driven by a CUtensorMap (UTMALDG), sm_90+.", p("data-movement-and-conversion-instructions-cp-async-bulk-tensor"));
  add("ptx", "cp.async.bulk.commit_group", "cp.async.bulk.commit_group", "Close the current bulk-copy group.", p("data-movement-and-conversion-instructions-cp-async-bulk-commit-group"));
  add("ptx", "cp.async.bulk.wait_group", "cp.async.bulk.wait_group N", "Wait until at most N bulk groups are in flight.", p("data-movement-and-conversion-instructions-cp-async-bulk-wait-group"));
  add("ptx", "cp.reduce.async.bulk", "cp.reduce.async.bulk", "Bulk reduction into global or cluster shared memory (sm_90+).", p("data-movement-and-conversion-instructions-cp-reduce-async-bulk"));
  add("ptx", "mbarrier", /* not a wait: a code example or abbreviated explanation. */ "mbarrier.{init,arrive,try_wait,expect_tx,...}", "Arrive/wait barrier object in shared memory; the completion target of TMA copies (SYNCS ops), sm_80+.", p("parallel-synchronization-and-communication-instructions-mbarrier"));
  add("ptx", "mbarrier.init", "mbarrier.init.shared.b64 [addr], count", "Initialise the barrier with the expected arrival count.", p("parallel-synchronization-and-communication-instructions-mbarrier-init"));
  add("ptx", "mbarrier.arrive", "mbarrier.arrive.shared.b64 state, [addr]", "Arrive once; returns the phase token.", p("parallel-synchronization-and-communication-instructions-mbarrier-arrive"));
  add("ptx", "mbarrier.arrive.expect_tx", "mbarrier.arrive.expect_tx.shared.b64 state, [addr], bytes", "Arrive and add bytes to the transaction count a TMA copy will complete.", p("parallel-synchronization-and-communication-instructions-mbarrier-arrive"));
  add("ptx", "mbarrier.try_wait", "mbarrier.try_wait.parity.shared.b64 done, [addr], phase", "Test-and-wait for the phase to flip; loop on `done`.", p("parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait"));
  add("ptx", "mbarrier.test_wait", "mbarrier.test_wait.parity.shared.b64 done, [addr], phase", "Non-blocking test of the phase.", p("parallel-synchronization-and-communication-instructions-mbarrier-test-wait-try-wait"));
  add("ptx", "mbarrier.inval", "mbarrier.inval.shared.b64 [addr]", "Invalidate the barrier before reusing its memory.", p("parallel-synchronization-and-communication-instructions-mbarrier-inval"));
  add("ptx", "fence.proxy.async", "fence.proxy.async.shared::cta", "Order generic-proxy shared writes before async-proxy (TMA / wgmma) reads.", p("parallel-synchronization-and-communication-instructions-membar"));
  add("ptx", "fence.mbarrier_init", "fence.mbarrier_init.release.cluster", "Make an mbarrier.init visible to the cluster.", p("parallel-synchronization-and-communication-instructions-membar"));
  add("ptx", "wgmma", "wgmma.mma_async / fence / commit_group / wait_group", "Warpgroup (4 warps) asynchronous MMA on sm_90a: A from registers or smem, B from smem, D in registers (HGMMA).", p("asynchronous-warpgroup-level-matrix-instructions"));
  add("ptx", "wgmma.mma_async", /* not a wait: a code example or abbreviated explanation. */ "wgmma.mma_async.sync.aligned.m64nNk16.f32.bf16.bf16 d, a-desc, b-desc, ...", "Issue one warpgroup MMA; results arrive after wait_group.", p("asynchronous-warpgroup-level-matrix-instructions-wgmma-mma-async"));
  add("ptx", "wgmma.fence", "wgmma.fence.sync.aligned", "Order register writes before the first wgmma that reads them.", p("asynchronous-warpgroup-level-matrix-instructions-wgmma-fence"));
  add("ptx", "wgmma.commit_group", "wgmma.commit_group.sync.aligned", "Close the current wgmma group.", p("asynchronous-warpgroup-level-matrix-instructions-wgmma-commit-group"));
  add("ptx", "wgmma.wait_group", "wgmma.wait_group.sync.aligned N", "Wait until at most N wgmma groups are pending (WARPGROUP.DEPBAR).", p("asynchronous-warpgroup-level-matrix-instructions-wgmma-wait-group"));
  add("ptx", "mma", "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 d, a, b, c", "Warp-level tensor core MMA from registers (HMMA / IMMA).", p("warp-level-matrix-instructions-mma"));
  add("ptx", "mma.sync", /* not a wait: a code example or abbreviated explanation. */ "mma.sync.aligned.mMnNkK...", "Warp-level tensor core MMA from registers (HMMA / IMMA).", p("warp-level-matrix-instructions-mma"));
  add("ptx", "ldmatrix", "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {r0..r3}, [addr]", "Load 8x8 b16 tiles from shared memory in the mma fragment layout (LDSM).", p("warp-level-matrix-instructions-ldmatrix"));
  add("ptx", "stmatrix", "stmatrix.sync.aligned.m8n8.x4.shared.b16 [addr], {r0..r3}", "Store mma fragments as 8x8 tiles to shared memory (STSM), sm_90+.", p("warp-level-matrix-instructions-stmatrix"));
  add("ptx", "tcgen05", /* not a wait: a code example or abbreviated explanation. */ "tcgen05.{alloc,ld,st,mma,commit,wait,...}", "5th-generation tensor core ops on sm_100+: tensor memory (TMEM) and single-thread MMA issue.", p("tensorcore-5th-generation-instructions"));
  add("ptx", "tcgen05.mma", "tcgen05.mma.cta_group::1.kind::f16 [d-tmem], a-desc, b-desc, idesc, enable", "Issue an MMA that accumulates into tensor memory (UTCMMA).", p("tensorcore-5th-generation-instructions-tcgen05-mma"));
  add("ptx", "tcgen05.ld", /* not a wait: a code example or abbreviated explanation. */ "tcgen05.ld.sync.aligned.32x32b.xN.b32 {r...}, [tmem]", "Read tensor memory into registers.", p("tensorcore-5th-generation-instructions-tcgen05-ld"));
  add("ptx", "tcgen05.st", /* not a wait: a code example or abbreviated explanation. */ "tcgen05.st.sync.aligned.32x32b.xN.b32 [tmem], {r...}", "Write registers into tensor memory.", p("tensorcore-5th-generation-instructions-tcgen05-st"));
  add("ptx", "tcgen05.alloc", "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [addr], ncols", "Allocate tensor memory columns; pair with tcgen05.dealloc.", p("tensorcore-5th-generation-instructions-tcgen05-alloc-dealloc-relinquish-alloc-permit"));
  add("ptx", "tcgen05.commit", "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [mbar]", "Signal an mbarrier when the issued tcgen05 ops complete.", p("tensorcore-5th-generation-instructions-tcgen05-commit"));
  add("ptx", "tcgen05.wait", "tcgen05.wait::{ld,st}.sync.aligned", "Wait for tensor-memory loads or stores.", p("tensorcore-5th-generation-instructions-tcgen05-wait"));
  add("ptx", "setmaxnreg", "setmaxnreg.{inc,dec}.sync.aligned.u32 N", "Move registers between warpgroups (producer gives, consumer takes), sm_90a.", p("miscellaneous-instructions-setmaxnreg"));
  add("ptx", "bar.sync", "bar.sync id[, count]", "Named barrier (BAR.SYNC); `bar.sync 0` is __syncthreads.", p("parallel-synchronization-and-communication-instructions-bar-barrier"));
  add("ptx", "bar.arrive", "bar.arrive id, count", "Arrive at a named barrier without waiting (BAR.ARV).", p("parallel-synchronization-and-communication-instructions-bar-barrier"));
  add("ptx", "barrier.cluster", "barrier.cluster.{arrive,wait}", "Cluster-wide barrier (sm_90+).", p("parallel-synchronization-and-communication-instructions-barrier-cluster"));
  add("ptx", "elect.sync", "elect.sync d|p, mask", "Pick one lane of the mask as leader (ELECT), sm_90+.", p("parallel-synchronization-and-communication-instructions-elect-sync"));
  add("ptx", "redux.sync", "redux.sync.op.b32 d, a, mask", "Warp-wide integer reduction (REDUX), sm_80+.", p("parallel-synchronization-and-communication-instructions-redux-sync"));
  add("ptx", "shfl.sync", "shfl.sync.{idx,up,down,bfly}.b32 d, a, b, c, mask", "Warp shuffle (SHFL).", p("data-movement-and-conversion-instructions-shfl-sync"));
  add("ptx", "vote.sync", "vote.sync.{all,any,uni,ballot}", "Warp vote (VOTE).", p("parallel-synchronization-and-communication-instructions-vote-sync"));
  add("ptx", "nanosleep", "nanosleep.u32 ns", "Sleep about ns nanoseconds.", p("miscellaneous-instructions-nanosleep"));
  add("ptx", "griddepcontrol", "griddepcontrol.{launch_dependents,wait}", "Programmatic dependent launch: let the next grid start early, or wait for the previous one.", p("parallel-synchronization-and-communication-instructions-griddepcontrol"));
  add("ptx", "ld.global", "ld.global{.cache}.type d, [addr]", "Global load; .nc = read-only cache (LDG.CONSTANT), .cg = L2 only.", p("data-movement-and-conversion-instructions-ld"));
  add("ptx", "ld.global.nc", "ld.global.nc.type d, [addr]", "Read-only (non-coherent) global load, the PTX behind __ldg.", p("data-movement-and-conversion-instructions-ld-global-nc"));
  add("ptx", "ld.shared", "ld.shared.type d, [addr]", "Shared memory load (LDS).", p("data-movement-and-conversion-instructions-ld"));
  add("ptx", "st.global", "st.global{.cache}.type [addr], a", "Global store (STG).", p("data-movement-and-conversion-instructions-st"));
  add("ptx", "st.shared", "st.shared.type [addr], a", "Shared memory store (STS).", p("data-movement-and-conversion-instructions-st"));
  add("ptx", "st.async", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes [addr], a, [mbar]", "Store into another CTA's shared memory in the cluster, signalling an mbarrier.", p("data-movement-and-conversion-instructions-st-async"));
  add("ptx", "prefetch", "prefetch.global.L2 [addr]", "Bring a line into L2 (or L1) without a register result.", p("data-movement-and-conversion-instructions-prefetch-prefetchu"));
  add("ptx", "membar", "membar.{cta,gl,sys}", "Memory fence at block, GPU or system scope (MEMBAR).", p("parallel-synchronization-and-communication-instructions-membar"));
  add("ptx", "fence", "fence.{sc,acq_rel}.{cta,gpu,sys}", "Scoped memory fence with sc or acq_rel semantics.", p("parallel-synchronization-and-communication-instructions-membar"));
  add("ptx", "atom", "atom.{scope}.op.type d, [addr], b", "Atomic with a result (ATOM).", p("parallel-synchronization-and-communication-instructions-atom"));
  add("ptx", "red", "red.{scope}.op.type [addr], b", "Atomic without a result (RED); cheaper than atom.", p("parallel-synchronization-and-communication-instructions-red"));
  add("ptx", "cvt", "cvt.{rnd}.dst.src d, a", "Type conversion, including packed f16x2 / bf16x2 / e4m3x2 forms (F2FP, I2F, F2I).", p("data-movement-and-conversion-instructions-cvt"));
  add("ptx", "mapa", "mapa.shared::cluster.u32 d, a, rank", "Map a shared address to the same variable in another CTA of the cluster.", p("data-movement-and-conversion-instructions-mapa"));
  add("ptx", "getctarank", "getctarank.shared::cluster.u32 d, a", "Rank of the CTA that owns a cluster shared address.", p("data-movement-and-conversion-instructions-getctarank"));
  add("ptx", "cluster_ctarank", "%cluster_ctarank", "This CTA's rank inside its cluster.", p("special-registers-cluster-ctarank"));
  add("ptx", "laneid", "%laneid", "Lane index 0-31 inside the warp (S2R SR_LANEID).", p("special-registers-laneid"));
  add("ptx", "warpid", "%warpid", "Warp slot on the SM; can change across a kernel, do not use as an index.", p("special-registers-warpid"));
  add("ptx", "smid", "%smid", "The SM this warp runs on (S2R SR_SMID).", p("special-registers-smid"));
  add("ptx", "clock", "%clock / %clock64", "SM cycle counter (S2R SR_CLOCKLO / CS2R).", p("special-registers-clock-clock-hi"));
  add("ptx", "globaltimer", "%globaltimer", "Nanosecond wall clock shared by every SM.", p("special-registers-globaltimer-globaltimer-lo-globaltimer-hi"));
  add("ptx", "pragma", "#pragma unroll N", "Unroll the next loop N times (or fully with no N); `#pragma unroll 1` keeps it rolled.", PG + "#pragma-unroll");

  // ---- KernelScope's own constructs
  add("kernelscope", "__sass__", /* not a wait: a code example or abbreviated explanation. */ "__sass__(in(a), inout(x), out_64(p = expr), ...) { SASS rows } else { C++ }",
    "An inline SASS block: hand-written SASS rows that go into the compiled kernel at this spot, using the registers that hold the variables its binders name (`$a` in a row). The optional `else` body is plain CUDA the block is checked against.",
    KS_REF + "constructs-__sass__", "__sass__(inout(x), in(y)) { FADD $x, $x, $y } else { x = x + y; }");
  add("kernelscope", "__trace__", /* not a wait: a code example or abbreviated explanation. */ "__trace__(a, b, ...)",
    "Records the named values into a CUDA trace at this point. A normal build turns it into nothing, so it can stay in the file.",
    KS_REF + "constructs-__trace__", "__trace__(acc, i);");
  add("kernelscope", "__trace_diff__", "__trace_diff__(in(x), out(y)) { CUDA path A } else { CUDA path B }",
    "Two plain CUDA versions of one step: a build ships the first, and the else is the reference it is checked against. A block trace runs both on the same inputs and compares the bound values. Nothing is patched, so it works on every arch.",
    KS_REF + "constructs-__trace_diff__", "__trace_diff__(in(x), out(y)) { y = rsqrtf(x); } else { y = 1.0f / sqrtf(x); }");
  add("kernelscope", "__mark__", "__mark__(\"name\");",
    "Names an instant for the Warp timeline, just before the first SASS row of the next source line. It builds to nothing; inside a __sass__ body write .mark instead.",
    KS_REF + "constructs-__mark__", "__mark__(\"loop start\");");
  add("kernelscope", "__clk__", /* not a wait: a code example or abbreviated explanation. */ "__clk__ { CUDA }  ·  __clk__(\"text\", x, ...) { CUDA }  ·  __clk__(lvalue) { CUDA }",
    "Times the plain CUDA body in GPU clock cycles. With no arguments or a string first it prints the count after the body, one line per warp; with an lvalue first it stores the count there and prints nothing.",
    KS_REF + "constructs-__clk__", "__clk__(\"FFMA x4\", x) { x = x * b + b; }");
  add("kernelscope", "__print_cycles__", /* not a wait: a code example or abbreviated explanation. */ "__print_cycles__(\"text\", x, ...) { CUDA }",
    "The older name of __clk__, which builds the same way.",
    KS_REF + "constructs-__print_cycles__", "__print_cycles__(\"step\", x) { x = x * b + b; }");
  add("kernelscope", "__ref__", "__ref__ { reference code } else { new code }",
    "Keeps a reference and a new version in one file: the kernel you build uses the else branch, and a build also builds the first branch as the kernel's reference and pins it while the kernel's compare switch is on. An empty else { } holds code only the reference runs.",
    KS_REF + "constructs-__ref__", "__ref__ { y = gelu_exact(v); } else { y = gelu_tanh(v); }");

  // ---- inline SASS words that mean something only where they are written (see the header)
  // `insert`: a Monaco snippet for completion when it differs from the name.
  const INLINE = [];
  // A word's entry on the reference page: its section by where it is written, then its name.
  function refAnchor(ctx, name, more) {
    if (ctx === "binders") return (name.startsWith("_") ? "width-" : more.role ? "binder-" : "option-") + name;
    if (ctx === "sched") return "preset-" + (more.means || name);
    if (ctx === "span") return "span-" + name;
    if (ctx === "else") return name === "__sass__" ? "references" : "constructs-" + name;
    if (name.startsWith(".")) return "directive-" + name;
    if (more.vreg) return "reg-" + name;
    return name === "{span}" ? "spans" : "operand-" + name;
  }
  const inl = (ctx, name, sig, doc, example, more) => INLINE.push(Object.assign(
    { kind: "kernelscope", ctx, name, sig, doc, example, url: KS_REF + refAnchor(ctx, name, more || {}) }, more || {}));

  // binder roles and widths
  inl("binders", "in", "in(name) · in(name = expr)",
    "An input: the block reads the variable's register and must not write it. With `= expr` it declares the name from any expression.",
    "__sass__(in(y), inout(x)) { FADD $x, $x, $y }", { insert: "in(${1:name})", role: true });
  inl("binders", "out", "out(name) · out(name = lvalue)",
    "An output: the block must write every 32-bit unit of it, and nothing is read in. With `= lvalue` it declares the name and writes the value to the lvalue after the block.",
    "__sass__(out(x), in(y)) { FMUL $x, $y, $y }", { insert: "out(${1:name})", role: true });
  inl("binders", "inout", "inout(name) · inout(name = lvalue)",
    "Read and write: the block reads the variable's register and may write it. With `= lvalue` it declares the name, reads the lvalue in and writes it back after the block.",
    "__sass__(inout(acc = a[i]), in(b)) { FADD $acc, $acc, $b }", { insert: "inout(${1:name})", role: true });
  inl("binders", "_32", "in_32(x) · out_32(x) · inout_32(x)",
    "Asserts the binder is 32 bits (4 bytes), checked when the kernel compiles. Without a width suffix the width comes from sizeof.",
    "__sass__(in_32(n), out(x)) { I2F $x, $n }");
  inl("binders", "_64", "in_64(p) · out_64(p) · inout_64(p)",
    "Asserts the binder is 64 bits (8 bytes), checked when the kernel compiles. Bind a pointer this way and address it as `[$p.64]`.",
    "__sass__(in_64(p), out(x)) { LDG.E $x, desc[AUTO][$p.64] }");
  inl("binders", "_128", "in_128(v) · out_128(v) · inout_128(v)",
    "Asserts the binder is 128 bits (16 bytes), such as a float4, checked when the kernel compiles. Its 32-bit units are `$v.0` to `$v.3`, or `$v.x` to `$v.w`.",
    "__sass__(in_128(v), out(s)) { FADD $s, $v.x, $v.y }");
  inl("binders", "_2x32", "in_2x32(v) · out_2x32(v) · inout_2x32(v)",
    "Asserts the binder is 8 bytes held as two 32-bit units, such as a float2, checked when the kernel compiles. `$v.x` and `$v.y` name the units.",
    "__sass__(in_2x32(v), out(s)) { FADD $s, $v.x, $v.y }");
  inl("binders", "_4x32", "in_4x32(v) · out_4x32(v) · inout_4x32(v)",
    "Asserts the binder is 16 bytes held as four 32-bit units, checked when the kernel compiles. `$v.0` to `$v.3` name the units.",
    "__sass__(in_4x32(v), out(s)) { FADD $s, $v.0, $v.3 }");
  inl("binders", "_2x128", "in_2x128(w) · out_2x128(w) · inout_2x128(w)",
    "Asserts the binder is 32 bytes, bound as two 128-bit halves that a row names `$w.lo` and `$w.hi`, or `$w.q0` and `$w.q1`.",
    "__sass__(in_2x128(w), in_64(p)) { STG.E.128 desc[AUTO][$p.64], $w.lo }");
  inl("binders", "_x128", "in_x128(v[]) · out_x128(v[]) · inout_x128(v[N] = p)",
    "Holds an array binder as aligned 128-bit groups, so one LDG.E.128 or STG.E.128 moves four 32-bit elements: `$v.q0` is elements 0 to 3 of a float array, `$v.d1` its second 64-bit pair. Only an array whose size is a multiple of 16 bytes takes it.",
    "__sass__(out_x128(acc[]), in_64(p)) { LDG.E.128 $acc.q0, desc[AUTO][$p.64] }");
  inl("binders", "_array", "in_array(N, v) · out_64_array(N, v) · inout_128_array(N, v)",
    "Binds the C++ array `v[N]`, with its count written first: `out_128_array(4, c)` binds `float4 c[4]` and is the same binder as `out_128(c[4])`. A row writes `$c[0]` to `$c[3]`, and the compile refuses unless `c` has exactly N elements. It never binds separate variables `c0` to `c3`.",
    "__sass__(in_128_array(2, rows), in_64(p)) { STG.E.128 desc[AUTO][$p.64], $rows[1] }", { insert: "_array(${1:N}, ${2:name})" });

  // block options
  inl("binders", "sched", "sched(nvidia_mimicry | conservative | exact | hardware | nvidia_mimicry+rows)",
    "Picks how the block's unpinned rows get their stalls and scoreboards; the default is nvidia_mimicry. Every block in one build must name the same mode.",
    "__sass__(sched(conservative), inout(x)) { FADD $x, $x, $x }", { insert: "sched(${1:nvidia_mimicry})" });
  inl("binders", "fence", "fence",
    "Puts a membar.cta fence at both ends of the block, ordering its memory work against nearby memory work it shares no variable with. Off by default; it costs nothing at run time.",
    "__sass__(fence, in(y), out(x)) { MOV $x, $y }");
  inl("binders", "force", "force",
    "Builds past refusals that still leave a runnable cubin: each allowed refusal becomes a forced warning and the build is marked unverified. Meant for synthetic microbenchmarks.",
    "__sass__(force, in(y), out(x)) { MOV $x, $y }");
  inl("binders", "no_ldgsts_guard", "no_ldgsts_guard",
    "Ships the block's LDGSTS rows without the three guard rows the build otherwise puts before the first one. It is refused unless the block also says force.",
    "__sass__(force, no_ldgsts_guard, in(y), out(x)) { MOV $x, $y }");
  inl("binders", "auto_reuse", "auto_reuse",
    "The build sets the block's .reuse flags itself, on the rows the scheduler fills: only where the next read of the same slot is the same register and no later row can see a stale value. It adds nothing to a row where you wrote .reuse. Off by default.",
    "__sass__(auto_reuse, inout(x), in(y)) { FFMA $x, $x, $y, $y }");
  inl("binders", "arch", "arch(sm_120a)",
    "Names the arch the block's raw .word rows are written for. A block with a .word row needs it.",
    "__sass__(arch(sm_120a), sched(exact)) { .word 0x000fca00000000000000002828297221 }", { insert: "arch(${1:sm_120a})" });
  inl("binders", "clobber", "clobber(R10, R11, UR4, P0-P6)",
    "Lists every register and predicate a raw .word row may read or write, ranges allowed, for a word the tool cannot work out alone. The tool keeps them free around the block.",
    "__sass__(arch(sm_120a), sched(exact), clobber(R10, R11, P0-P6)) { .word 0x000fca00000000000000002828297221 }", { insert: "clobber(${1:R10})" });
  inl("binders", "cycles", "cycles(t) · cycles(t = lvalue)",
    "Counts the block's own GPU clock cycles, from the issue of its first row to the issue of its last, into the 32-bit variable t. The body never names t.",
    "__sass__(cycles(t), inout(x)) { FFMA $x, $x, $x, $x }", { insert: "cycles(${1:t})" });
  inl("binders", "print_cycles", "print_cycles(\"text\")",
    "Prints `text <count>` with printf right after the block, where the count is the block's GPU clock cycles. The text is printable ASCII without quotes or backslashes, at most 120 characters.",
    "__sass__(print_cycles(\"fma\"), inout(x)) { FFMA $x, $x, $x, $x }", { insert: "print_cycles(\"${1:text}\")" });

  // the modes sched(...) takes
  inl("sched", "nvidia_mimicry", "sched(nvidia_mimicry)",
    "The default: the spacing NVIDIA's compiler would pick, raised wherever measured silicon limits need more. It only ever raises a stall.",
    "__sass__(sched(nvidia_mimicry), inout(x)) { FADD $x, $x, $x }");
  inl("sched", "conservative", "sched(conservative)",
    "Never spaces a register dependency tighter than the tightest spacing NVIDIA's compiler was seen to emit for that pair. A pair it never saw waits for the full result latency.",
    "__sass__(sched(conservative), inout(x)) { FADD $x, $x, $x }");
  inl("sched", "conservative_edits", "sched(conservative_edits)",
    "The mixed mode: it schedules exactly as conservative. On a kernel still word for word as NVIDIA's compiler wrote it, the check sets aside the findings on the compiler's own spacing, and a refused fill says for each finding whether it is yours or the compiler's.",
    "__sass__(sched(conservative_edits), inout(x)) { FADD $x, $x, $x }");
  inl("sched", "exact", "sched(exact)",
    "Copies the spacing NVIDIA's compiler would emit, with no floor check, so a new hand-written pair can stall too little. A block with raw .word rows needs it.",
    "__sass__(sched(exact), inout(x)) { FADD $x, $x, $x }");
  inl("sched", "hardware", "sched(hardware)",
    "Fills like nvidia_mimicry, then lowers each filled row's stall to the measured silicon floor where that is lower. It goes below NVIDIA's spacing, so the build is marked unverified, and only arches with those measurements take it.",
    "__sass__(sched(hardware), inout(x)) { FADD $x, $x, $x }");
  inl("sched", "nvidia_mimicry+rows", "sched(nvidia_mimicry+rows)",
    "Like nvidia_mimicry, except a short list of rows runs at the spacing silicon was observed to need, below NVIDIA's own. The build is marked unverified.",
    "__sass__(sched(nvidia_mimicry+rows), inout(x)) { FADD $x, $x, $x }");
  // older names the parser still reads; completion leaves them out, and `means` is the mode each one is
  const alias = (name, means) => inl("sched", name, "sched(" + name + ")",
    "An older name for sched(" + means + "). It schedules exactly as " + means + " does, and the build records the mode as " + means + ".",
    "__sass__(sched(" + name + "), inout(x)) { FADD $x, $x, $x }", { means });
  alias("exact_safe", "nvidia_mimicry");
  alias("nvidia_safe", "nvidia_mimicry");
  alias("unsafe_measured", "nvidia_mimicry+rows");

  // body rows: directives and operands
  inl("body", ".mark", ".mark name · .mark \"name\"",
    "A Warp timeline mark just before the next SASS row; it emits no SASS. The name is an identifier or a quoted string of at most 80 characters, used once per block.",
    ".mark after_fma", { insert: ".mark ${1:name}" });
  inl("body", ".begin", ".begin name · .begin \"name\"",
    "Opens a named bracket that a Warp timeline capture times as one span, up to the .end of the same name. Brackets nest, hold at least one row and close inside their block.",
    ".begin fma", { insert: ".begin ${1:name}" });
  inl("body", ".end", ".end name",
    "Closes the bracket that the .begin of the same name opened in this block.",
    ".end fma", { insert: ".end ${1:name}" });
  inl("body", ".word", ".word 0x<32 hex digits> · .word lo, hi",
    /* not a wait: a code example or abbreviated explanation. */ "A raw 128-bit instruction word, shipped exactly as written with its own control bits. The block needs arch(...) and sched(exact), and every other row needs a control span.",
    ".word 0x000fca00000000000000002828297221", { insert: ".word 0x${1:0}" });
  inl("body", "#if", "#if cond · #ifdef NAME · #ifndef NAME · #elif cond · #else · #endif",
    "Chooses which rows the block assembles, as the compiler's preprocessor decides for this kernel's build. Each directive is alone on its line, and a conditional opens and closes inside the block. A dropped row is never assembled.",
    "#if __CUDA_ARCH__ >= 1200", { url: KS_REF + "directive-conditional" });
  inl("body", "$name", /* not a wait: a code example or abbreviated explanation. */ "$x · $x.0 … $x.7 · $x.x … $x.w · $x.d0 … $x.d3 · $w.q0 · $w.q1 · $x.lo · $x.hi",
    "The register that holds binder x. It must match the operand's width: a 64-bit binder goes bare into DADD, and FADD takes $x.0 or $x.1. .0 to .7 and .x to .w are 32-bit parts only; .d0 to .d3 (or .dx to .dw) are 64-bit parts; .q0 and .q1 are the 128-bit parts of a 256-bit binder; .lo and .hi are the bottom and top halves of the binder's width. Scratch registers follow the same rule. With force, a mismatch takes the bits starting at that register, with a note.",
    "FADD $x, $x, $y.y");
  inl("body", "$name[i]", "$v[0] · $v[0x7] · $v[2].y · $v.q1 · !v[3]",
    "Element i of an array binder such as inout(v[]), exactly as wide as the element, with a wide element's parts after it. i is a decimal or hex literal, never a macro, because the rows never pass through the C preprocessor; an index past the end refuses. `$v.q<k>` and `$v.d<k>` name the groups of an _x128 array.",
    "FMUL $v[3], $v[3], $k");
  inl("body", "!name", "!x · !x.0 · !$x",
    "The same register as $x, plus a claim that this is its last use, so the tool may reuse it as scratch afterwards. The tool checks the claim and refuses when x is still needed.",
    "FADD $x, !y, $x");
  // Named without its dot, because a body name that starts with one is a directive of its own line (.mark).
  inl("body", "reuse", "$x.reuse · R4.reuse · $x.r · R4.r",
    "The operand reuse flag, as nvdisasm prints it: the next read of the same register in the same slot may take the value from the operand cache. The build clears a flag whose register is written before the cache drops it, and names each one it cleared. .r is a shorter spelling of the same flag.",
    "FFMA $x, $x.reuse, $y, $x", { url: KS_REF + "operand-.reuse" });
  inl("body", "desc[AUTO]", "desc[AUTO][$p.64]",
    "The function's global-memory descriptor for a load or store. The tool reuses the one the function already loaded, or loads its own copy.",
    "LDG.E $x, desc[AUTO][$p.64]");
  inl("body", "label:", "name:",
    "A label for a branch inside the block: a lowercase-initial identifier, defined once. A branch may only target its own block's labels.",
    "loop:");
  inl("body", "{span}", /* not a wait: a code example or abbreviated explanation. */ "{S<0-15> [Y] W<0-5|-> R<0-5|-> B<0-5,…|->}",
    "Pins this row's control bits instead of letting the scheduler fill them; write it at the start of the row or just before the `;`. S is required, and W, R and B left out mean none.",
    "FADD $x, $x, $y {S1 W- R- B-}");
  // scratch registers: one name is one register (or group) for the whole block
  const vreg = (name, sig, doc, example) => inl("body", name, sig, doc, example, { vreg: true });
  vreg("V", /* not a wait: a code example or abbreviated explanation. */ "V0, V1, …", "A scratch R register: the tool picks a free 32-bit register. One name is one register for the whole block.",
    "FMUL V0, $x, $x");
  vreg("E", /* not a wait: a static register example. */ "E0, E1, …", "A scratch R register with an even number, picked by the tool.", "IADD3 E0, $a, 0x1, RZ");
  vreg("O", /* not a wait: a static register example. */ "O0, O1, …", "A scratch R register with an odd number, picked by the tool.", "IADD3 O0, $a, 0x1, RZ");
  vreg("D", "D0 · D0.x D0.y", "A scratch pair of R registers on an even base. Bare only in a 64-bit operand; .x and .y (or .0 and .1, or .lo and .hi) are its 32-bit parts.",
    "LDG.E.64 D0, desc[AUTO][$p.64]");
  vreg("Q", /* not a wait: a static register example. */ "Q0 · Q0.x … Q0.w", "A scratch quad of R registers on a base divisible by 4. Bare only in a 128-bit operand; .x to .w (or .0 to .3) are its 32-bit parts, and .d0 and .d1 (or .lo and .hi) its 64-bit parts.",
    "LDG.E.128 Q0, desc[AUTO][$p.64]");
  vreg("X", /* not a wait: a static register example. */ "X0 · X0.0 … X0.7", "A scratch octet of 8 R registers on a base divisible by 8. .0 to .7 are its 32-bit parts, .d0 to .d3 its 64-bit parts, and .q0 and .q1 (or .lo and .hi) its 128-bit parts.",
    "IADD3 $o, X0.5, X0.7, RZ");
  vreg("UV", /* not a wait: a static register example. */ "UV0, UV1, …", "A scratch uniform register (UR): one 32-bit value shared by the whole warp, picked by the tool.",
    "UMOV UV0, 0x10");
  vreg("UD", "UD0 · UD0.x UD0.y", "A scratch pair of uniform registers (UR) on an even base, and .x and .y name one of them.",
    "LDCU.64 UD0, c[0x0][0x380]");
  vreg("UQ", /* not a wait: a static register example. */ "UQ0 · UQ0.x … UQ0.w", "A scratch quad of uniform registers (UR) on a base divisible by 4, and .x to .w name one of them.",
    "R2UR UQ0.y, $mbar");
  vreg("UX", /* not a wait: a static register example. */ "UX0 · UX0.0 … UX0.7", "A scratch octet of 8 uniform registers (UR) on a base divisible by 8, and .0 to .7 name one of them.",
    "UTMALDG.4D [UX0], [UD2]");
  vreg("VP", /* not a wait: a static register example. */ "VP0, VP1, …", "A scratch predicate (one of P0 to P6), picked by the tool. It works as a guard too: `@VP0`.",
    "ISETP.GT.AND VP0, PT, $x, RZ, PT");
  vreg("UVP", /* not a wait: a code example or abbreviated explanation. */ "UVP0, UVP1, …", "A scratch uniform predicate (one of UP0 to UP6), picked by the tool.",
    "UISETP.NE.AND UVP0, UPT, UV0, URZ, UPT");

  // the fields of a control span
  inl("span", "S", "S<0-15>",
    "Stall: cycles before the warp's next instruction may issue, 0 to 15, and every span needs one. Stall 0 is legal only on NOP, and stalls 0 and 12 to 15 need Y.",
    "{S4 W- R- B-} FFMA $x, $x, $y, $x");
  inl("span", "Y", "Y",
    "Yield: lets the scheduler switch to another warp after this row. Without it the warp keeps issuing.",
    "{S12 Y} NOP");
  inl("span", "W", "W<0-5|->",
    "Write scoreboard: the scoreboard, 0 to 5, that this row's result releases when it is written; - means none.",
    "{S1 W0} LDG.E $x, desc[AUTO][$p.64]");
  inl("span", "R", "R<0-5|->",
    "Read scoreboard: the scoreboard, 0 to 5, that this row releases once its source registers are read; - means none.",
    "{S1 R1} STG.E desc[AUTO][$p.64], $x");
  inl("span", "B", /* not a wait: a code example or abbreviated explanation. */ "B<0,1,…|->",
    "Wait mask: the scoreboards, a comma list of 0 to 5, that must be released before this row issues; - means none.",
    "{S1 B0} FADD $x, $x, $y");

  // the else after a block, by the block's token
  inl("else", "__sass__", /* not a wait: a code example or abbreviated explanation. */ "__sass__(...) { SASS rows } else { CUDA }",
    "The reference: plain CUDA you claim does what the SASS body does. The SASS build drops it. When every block has one, a build of an edit also builds the kernel's reference from them and pins it while the kernel's compare switch is on or the SASS pane shows its vs plain CUDA view, so vs ref tests the claim.",
    "} else { x = x + y; }");
  inl("else", "__trace_diff__", /* not a wait: a code example or abbreviated explanation. */ "__trace_diff__(...) { path A } else { path B }",
    "Path B, the reference that path A is checked against, which is required. A normal build drops it, and a block trace runs it beside the first body. When every block has an else and the file has no __ref__ block, a build of an edit also builds the kernel's reference from them while the kernel's compare switch is on or the SASS pane shows its vs plain CUDA view, and pins it unless a version is pinned by hand.",
    "} else { y = 1.0f / sqrtf(x); }");
  inl("else", "__ref__", "__ref__ { reference code } else { new code }",
    "The new code, which the kernel you build uses; the first branch builds as the kernel's reference. An empty else { } means code only the reference runs.",
    "} else { y = gelu_tanh(v); }");

  const BY_CTX = new Map(INLINE.map(e => [e.ctx + "\u0000" + e.name, e]));
  // The row for an inline SASS word in one context, or null.
  const inline = (ctx, name) => BY_CTX.get(ctx + "\u0000" + name) || null;

  const BY_NAME = new Map(T.map(e => [e.name, e]));
  const IDENT = /^[A-Za-z_$%][A-Za-z0-9_$%.:]*$/;

  // Longest-prefix lookup on dotted names: `cp.async.cg.shared.global` finds
  // `cp.async`; `threadIdx.x` finds itself; `mbarrier.arrive.expect_tx`
  // finds itself before `mbarrier.arrive`. Returns the row or null.
  function lookup(name) {
    let n = String(name || "");
    if (!n || !IDENT.test(n)) return null;
    n = n.replace(/^%/, "");
    while (n) {
      const hit = BY_NAME.get(n);
      if (hit) return hit;
      const i = n.lastIndexOf(".");
      if (i < 0) break;
      n = n.slice(0, i);
    }
    return null;
  }

  // ---- snippets (Monaco snippet syntax: ${1:placeholder}, $0 = final cursor)
  const SNIPPETS = [
    { label: "kernel", detail: "__global__ kernel skeleton",
      body: "__global__ void ${1:kernel}(${2:const float* __restrict__ in, float* __restrict__ out, int n}) {\n\tint i = blockIdx.x * blockDim.x + threadIdx.x;\n\tif (i >= n) return;\n\t$0\n}" },
    { label: "gtid", detail: "global thread index",
      body: "int ${1:i} = blockIdx.x * blockDim.x + threadIdx.x;$0" },
    { label: "gridstride", detail: "grid-stride loop",
      body: "for (int ${1:i} = blockIdx.x * blockDim.x + threadIdx.x; $1 < ${2:n}; $1 += gridDim.x * blockDim.x) {\n\t$0\n}" },
    { label: "smem", detail: "shared memory array",
      body: "__shared__ ${1:float} ${2:tile}[${3:256}];$0" },
    { label: "dsmem", detail: "dynamic shared memory",
      body: "extern __shared__ ${1:float} ${2:smem}[];$0" },
    { label: "sync", detail: "__syncthreads()", body: "__syncthreads();$0" },
    { label: "lane", detail: "lane and warp ids (any block shape)",
      body: "int ${1:tid} = threadIdx.x + threadIdx.y * blockDim.x + threadIdx.z * blockDim.x * blockDim.y;\nint ${2:lane} = $1 & 31;\nint ${3:warp} = $1 >> 5;$0" },
    { label: "warpreduce", detail: "warp sum with __shfl_xor_sync",
      body: "for (int off = 16; off > 0; off >>= 1)\n\t${1:v} += __shfl_xor_sync(0xffffffffu, $1, off);$0" },
    { label: "unroll", detail: "#pragma unroll", body: "#pragma unroll${1: 4}\n$0" },
    { label: "launchbounds", detail: "__launch_bounds__",
      body: "__launch_bounds__(${1:256}, ${2:2})$0" },
    { label: "asm", detail: "inline PTX skeleton",
      body: "asm volatile(\"${1:mov.u32 %0, %laneid;}\" : \"=r\"(${2:out}) : ${3:} : \"memory\");$0" },
    { label: "cpasync", detail: "cp.async 16-byte copy",
      body: "asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(${1:smem_u32}), \"l\"(${2:gptr}) : \"memory\");$0" },
    { label: "cpasyncwait", detail: "cp.async commit + wait",
      body: "asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\nasm volatile(\"cp.async.wait_group ${1:0};\" ::: \"memory\");$0" },
    { label: "mbarinit", detail: "mbarrier init",
      body: "asm volatile(\"mbarrier.init.shared.b64 [%0], %1;\" :: \"r\"(${1:bar_u32}), \"r\"(${2:count}) : \"memory\");$0" },
    { label: "mbarwait", detail: "mbarrier try_wait loop",
      body: "{\n\tunsigned done = 0;\n\tdo {\n\t\tasm volatile(\"{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\"\n\t\t\t: \"=r\"(done) : \"r\"(${1:bar_u32}), \"r\"(${2:phase}) : \"memory\");\n\t} while (!done);\n}$0" },
    { label: "cgtile", detail: "cooperative groups warp tile",
      body: "namespace cg = cooperative_groups;\ncg::thread_block_tile<32> ${1:warp} = cg::tiled_partition<32>(cg::this_thread_block());$0" },
    { label: "sassblock", detail: "inline __sass__ block",
      body: "__sass__(${1:inout(x), in(y)}) {\n\t${2:FADD \\$x, \\$x, \\$y}\n} else {\n\t${3:x = x + y;}\n}$0" },
    { label: "checkerr", detail: "runtime error check",
      body: "{\n\tcudaError_t e = ${1:cudaGetLastError()};\n\tif (e != cudaSuccess) { fprintf(stderr, \"%s\\\\n\", cudaGetErrorString(e)); ${2:return;} }\n}$0" },
  ];

  const API = { TABLE: T, lookup, SNIPPETS, INLINE, inline,
    kinds: () => Array.from(new Set(T.map(e => e.kind))) };
  if (typeof window !== "undefined") window.CudaHelp = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
