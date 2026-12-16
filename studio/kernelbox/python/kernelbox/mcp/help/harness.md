run_harness test files: the contract, an example, and what the benchmark times.

A harness is a Python file (test_source) that builds inputs and the
expected answer with PyTorch, launches your CUDA kernel, and lets the
server check and time it. It runs in a fresh single-use GPU container
that has torch and a GPU ("cuda" device). Files you pass in files=
sit next to it, so open("data.bin") works. The container has the CUDA
toolkit (nvcc, headers, the shared math libraries). To launch your
own CUDA kernel on torch tensors, put it in the state's kernel_source
(NVRTC, well under a second; see LOAD_INLINE below); a torch extension
(load_inline) builds too, slowly and on billed GPU time. When linking,
use the
shared math libraries (-lcublas, -lcufft, ...): the static archives
(-lcublas_static and the like) are not shipped; libcudart_static,
libcudadevrt and libculibos are. Build SASS for the GPU's arch
(-arch=sm_90a), not PTX only: the driver cannot JIT this toolkit's PTX.

THE FILE
  init() or init_once() (one, not both) returns the STATE dict
  (keys below). Here both run once: the container runs one check.
  Then one of:
    run(inputs)            you launch everything yourself; return the
                           output tensor(s).
    run(inputs, kernel)    kernel is a kernelbox.dev.KernelSession
                           built from the state's kernel_source (or
                           kernel / triton_kernel). Call it, return
                           what it returns.
    run(inputs, kernels)   a list of per-kernel handles (also what
                           kernel is when the state has several
                           kernels); calling kernels[i] with the kernel arguments launches kernel i.
    run(inputs, kernel, scratch_ptr) also gets the session's scratch.
  The server picks the form by parameter name: the second parameter
  must be named kernel or kernels (scratch_ptr is passed only then).
  def run(inputs, k) is called as run(inputs) and fails.
    kernel_mode(...)       instead of run: return a list of launch
                           steps; it wins over run when both exist.
                           See KERNEL_MODE below.
  inputs is the state's inputs list, as given.

THE STATE (what init returns)
  inputs: list of tensors (make them on "cuda").
  expected: list of tensors, one per output, or a callable
    expected(inputs) -> list.
  kernel_source: CUDA source string, or a list of them (one session,
    several kernels). Or kernel: a staged .cu/.cubin file name, or
    triton_kernel. func_name picks the entry when it is ambiguous;
    defines adds -D macros.
  outputs: an int (how many outputs, each sized as below; default 1),
    or a list of specs "float32", "float16;n=1", "int32;n=4k" that
    set each output's dtype and element count.
  out_dtype, grid, block, smem: session defaults for every launch.
  atol, rtol: comparison tolerances (default 1e-5 each).
  benchmark: false skips timing. warmup, iters, benchtime: timing
    knobs; these state keys win over the tool's benchmark argument.
  bench_replay: false times the whole run() call instead of
    replaying its launches (see THE BENCHMARK).
  l2_flush, l2_flush_per_iter, l2_dirty: L2 preparation knobs.
  restore_inputs (default true): inputs are restored after each run,
    so a kernel that writes its inputs is still checked fairly.
  suite / h5 / h5_suite: several cases instead of inputs+expected.

CALLING THE KERNEL: kernel(*inputs, n=None, grid=None, block=None,
smem=None, out_dtype=None, params=None, extra_params=None, sync=True,
clear_outputs=True, cooperative=False)
  It returns the output tensor (a tuple when there are several). Each
  output is a 1-D view of the session's own output buffer, cleared to
  zero before the launch (clear_outputs=False keeps it). The next
  launch reuses the buffer: clone() an output you keep across launches.
  Default argument layout, when you pass no params:
    (in0, in1, ..., out0, out1, ..., unsigned int n)
  extra_params=[...] appends scalars after n; params=[...] replaces
  the whole list (kernel.in_ptr(i), kernel.out_ptr(i), numpy scalars).
  grid omitted: ceil(n / block) blocks in x. block omitted: 256.

WHAT n MEANS. n is ONE number used twice: it is the kernel's n
argument AND the element count of every output whose size the
outputs spec does not set. It defaults to the first input's numel().
So n=4096 as a row length for a 4096 x 4096 result gives a
4096-element output buffer. The kernel writes past it; that may not
fault, and the check then fails with a size mismatch. When the kernel
needs n to mean something else, size the outputs in the state:
"outputs": ["float32;n=16777216"]. The comparison compares an output
with an expected of the same element count in element order (outputs
are 1-D). An expected that broadcasts onto the output (a scalar, a
row) is compared with every output element: a reduction whose output
was left at n elements fails unless every element matches. Any other
count fails. Both failures name both sizes.

EXAMPLE (a 1024 x 1024 transpose; n is the row length, the outputs
spec sizes the buffer):

```python
import torch

N = 1024
SRC = r'''
extern "C" __global__ void transpose(const float* in, float* out, unsigned n) {
    unsigned x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
    if (x < n && y < n) out[x * n + y] = in[y * n + x];
}
'''

def init_once():
    x = torch.randn(N, N, device="cuda")
    return {"kernel_source": SRC, "inputs": [x],
            "expected": [x.t().contiguous().flatten()],
            "outputs": [f"float32;n={N * N}"], "atol": 0.0, "rtol": 0.0}

def run(inputs, kernel):
    return kernel(*inputs, n=N, grid=(N // 32, N // 32), block=(32, 32))
```

KERNEL_MODE. kernel_mode(kernel | kernels, input_ptrs, output_ptrs,
scratch_ptr, n, inputs_meta, outputs_meta) takes any of these names
and returns steps: [{"kernel": kernels[0], "grid": ..., "block": ...,
"params": [input_ptrs[0], output_ptrs[0], numpy.uint32(n)]}, ...]
(also smem, n, extra_params, clear_outputs, sync, cooperative). It
plans in a separate process without the GPU: it sees pointers and
metadata (dtype, shape, numel), never tensors. want_plan=true returns
the plan as a run_cubin template (plan_bundle).

FILES BACK. return_files=["bundle.tar.gz"] (at most 8 names) sends
back files the harness wrote into its own directory (its working
directory), read after the run even when the check failed (not when the
container died or ran out of time): result.files {name: {data_b64,
sha256, bytes}}, files_missing for a name not found, files_refused
{name: why} for one that is not a plain file there or is past the 2 MiB
total. The bytes come back inline, so they pass through your context:
return a small capture (one kernel's bundle), not a program's outputs.
A KernelScope capture (KSCOPE_SINK=<dir>, tarred) goes on to
KernelScope's import_binary {bundle_b64}.

THE RESULT. Three keys say how it went:
  ok: true when the harness ran and nothing failed: the check, and
    the benchmark after it. ok alone does not say outputs were
    compared; read passed.
  passed: did the outputs match expected? In a suite, every case
    counts.
    true   every output run() returned, in every case, was compared
           and matched.
    false  a case the check compares (its expected is tensors, a
           non-empty dict or a callable) failed: an output did not
           match, or the run (run() or the kernel_mode() plan) raised
           before the compare.
    null   no compared case failed, but some output was not compared.
           Either a case's expected is none of those (None, say, an
           empty list, or a list of plain lists or numpy arrays), so
           the check skips it; or run() returned an output the
           expected does not cover: a dict key that the expected dict
           (or the dict a callable expected returns) does not have,
           an empty such dict included. The check names such a key
           "not compared". It is null, not false: nothing failed, but
           nothing vouches for that output. Also null when the
           harness stopped before the check (init() raised, a bad
           payload). But false, not null, when the outputs and the
           expected do not line up: a callable expected returns an
           empty list while run() returned outputs, or a dict from a
           callable expected (or a non-empty expected dict) meets a
           list from run().
    passed stays true when the check passed and the benchmark then
    failed; ok is then false and error says why.
  console: what the harness's Python code wrote to sys.stdout and
    sys.stderr (print() and the like, in order, colors removed) from
    loading the file through the check, with the check's own [kbox]
    lines (PASS or FAIL per output). Text written straight to the
    process's stdout or stderr is not kept: CUDA device printf, C
    extension output, child processes. text is the last 3 KiB; bytes
    is the full size; truncated is true when text holds only that
    tail. Text printed during the benchmark is not kept (run() may
    run hundreds of times there), nor print() in kernel_mode() (it
    plans in a separate process).

THE BENCHMARK (result.benchmark) runs only after the check passes.
Its "timed" key says what was timed; read it before quoting a time.
  "kernel launches only: ..." for kernel_mode, and for run(inputs,
    kernel) when the launches run() made during the check can be
    replayed: they are re-launched and timed with worker CUDA events,
    from a clean L2 each time (l2_prep 2, l2_start full-clean). Other
    work inside run() (torch ops, host code) is not in this time.
    The inputs are staged again before each replay (each launch of a
    kernel_mode plan), outside the timed window, so a kernel that
    writes an input is timed from the bytes it was checked on. A
    replay of several launches stages them once for all of them, while
    run() staged them before each call: the text then says so. If one
    of those launches writes an input the next one reads, set
    bench_replay: false.
  "run() call round trip, not the kernel alone: ..." otherwise (no
    KernelSession, bench_replay: false, a suite, or launches that
    cannot replay; the text says which). It times the whole Python
    run() call: worker IPC, input staging, the output clear and the
    launch. Expect hundreds of microseconds on top of the kernel.
    Never report it as the kernel's time.
  l2_prep "fallback" marks that round-trip path's L2 preparation: a
  torch read sweep before each timed call, outside the timed window.
  It never leaves a cold L2 (lines a kernel marked evict_last survive
  it), so its times do not compare with l2_prep 2 times. For a kernel
  time with a stated L2 state, use the kernel_mode or replay path, or
  run the cubin through run_cubin.

LOAD_INLINE OR kernel_source. A kernel you launch on torch tensors
needs no torch extension: put its CUDA in the state's kernel_source
and call kernel(...) from run(inputs, kernel); NVRTC compiles it in
well under a second. That saves time AND money: a load_inline build
runs inside the GPU container, so its CPU work is billed as GPU time,
about 75 s a run on an L4 (about $0.02 there, $0.08 on an H100, $0.13
on a B200). Use load_inline only for torch's C++ API (ATen calls,
torch::Tensor glue, a pybind module).
A server whose operator turned on the build cache
(KBOX_HARNESS_EXT_CACHE=on; off by default) keeps each extension you
built, for your token (or its sub-client) only. A later run with
exactly the same sources, flags, names and files, on the same image
and GPU type, loads it instead of building; the result's ext_cache
{hits, misses, stored, ...} says what happened. Any change to the
extension rebuilds it, so the cache helps a harness that reruns an
unchanged extension, not one that edits it every run.
Keep torch out of cuda_sources: put the kernel and a launcher taking
raw pointers there (#include <cuda_fp16.h>, not <torch/extension.h>),
and the torch::Tensor glue in cpp_sources. nvcc then skips the torch
headers; a measured fp16 op built in about half the time. The
result's ext_builds {count, seconds}, timings.ext_build_s and
ext_build_usd (at the catalog's rate for the GPU) say what the
builds cost (a cache hit is not a build).

WAITING. A cold harness container takes a minute or more (a
load_inline build adds its compile). A call still running after
wait_s (default 45 s; above 50 is cut to 50) answers {pending: true,
submission_id}: poll batch_result {submission_id, wait_s: 30}. Most
MCP clients give up at 60 s, and a client that leaves before that
pending reply cancels the run and never gets its submission_id.
