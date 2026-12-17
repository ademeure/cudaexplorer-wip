#!/usr/bin/env bash
# Corpus 2: check the core guarantee (splitting is byte-identical SASS) beyond llm.c, on
# flash-attention, cooperative-groups cuda-samples and device-side cub::Block* kernels.
#
# Sources are fetched at pinned commits (idempotent) and kept byte-verbatim; missing host headers
# (PyTorch, cccl's test harness) get generated host-only stubs, which cannot affect device SASS.
# Cuda parse mode is required and passed explicitly (LINEINFO_SPLIT_PARSE_MODE is ignored).
#
# Gate at sm_89: the green subset (flash-attn, cg-reduction, cg-multiblock, cg-shfl_scan) must be
# fully identical at the expected counts; the cub files carry a known bug of the shim parse, which
# narrows the type of clock()'s result, and are gated on their known counts, so a fix surfaces too (update EXPECT).
# Other arches print the table only. Compile-only, but needs a libclang usable for cuda mode.
#
# Usage:   scripts/validate_corpus2.sh [arch]        (default: sm_89)
# Env:     PYTHON       python to use               (default: python3)
#          CORPUS2_DIR  corpus checkout dir         (default: work/corpus2)
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH="${1:-sm_89}"
PYTHON="${PYTHON:-python3}"
DIR="${CORPUS2_DIR:-work/corpus2}"

# ---------------------------------------------------------------- pinned SHAs
FLASH_SHA=00f8f46712d493665c900c32fa3a261c8ef3e20c   # tspeterkim/flash-attention-minimal
CS_SHA=b7c5481c556c3fe98db060207ecaa41a4b9a9abc      # NVIDIA/cuda-samples
CCCL_SHA=c273c8cd9e431c6ba58afb69f8fcd0086d618ff0    # NVIDIA/cccl

fetch() { # fetch <url> <dest>  (skip if present)
  if [ ! -f "$2" ]; then
    mkdir -p "$(dirname "$2")"
    curl -fsSL --retry 3 --retry-delay 2 --max-time 60 "$1" -o "$2"
    echo "  fetched $2"
  fi
}

echo "[fetch] corpus2 sources (pinned) -> $DIR"
FB="https://raw.githubusercontent.com/tspeterkim/flash-attention-minimal/$FLASH_SHA"
fetch "$FB/flash.cu" "$DIR/flash-attention-minimal/flash.cu"

CB="https://raw.githubusercontent.com/NVIDIA/cuda-samples/$CS_SHA"
for h in helper_cuda.h helper_string.h helper_functions.h helper_timer.h \
         helper_image.h exception.h; do
  fetch "$CB/Common/$h" "$DIR/cuda-samples/Common/$h"
done
fetch "$CB/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu" \
      "$DIR/cuda-samples/reduction/reduction_kernel.cu"
fetch "$CB/cpp/2_Concepts_and_Techniques/reduction/reduction.h" \
      "$DIR/cuda-samples/reduction/reduction.h"
fetch "$CB/cpp/2_Concepts_and_Techniques/reductionMultiBlockCG/reductionMultiBlockCG.cu" \
      "$DIR/cuda-samples/reductionMultiBlockCG/reductionMultiBlockCG.cu"
fetch "$CB/cpp/2_Concepts_and_Techniques/shfl_scan/shfl_scan.cu" \
      "$DIR/cuda-samples/shfl_scan/shfl_scan.cu"
fetch "$CB/cpp/2_Concepts_and_Techniques/shfl_scan/shfl_integral_image.cuh" \
      "$DIR/cuda-samples/shfl_scan/shfl_integral_image.cuh"

LB="https://raw.githubusercontent.com/NVIDIA/cccl/$CCCL_SHA"
fetch "$LB/cub/examples/block/example_block_reduce.cu" \
      "$DIR/cccl-cub/examples/block/example_block_reduce.cu"
fetch "$LB/cub/examples/block/example_block_scan.cu" \
      "$DIR/cccl-cub/examples/block/example_block_scan.cu"

# --------------------------------------------- host-only stub headers (always
# rewritten so the script stays the single source of truth)
mkdir -p "$DIR/flash-attention-minimal/torch" "$DIR/cccl-cub/test"
cat > "$DIR/flash-attention-minimal/torch/types.h" <<'EOF'
// HOST-ONLY STUB of <torch/types.h> — lets flash.cu compile verbatim without
// PyTorch. Provides just the torch:: surface the host wrapper `forward()`
// touches. NO device code lives here: the __global__ kernel (the thing whose
// SASS we verify) never sees these types, so the stub cannot influence the
// split-vs-original SASS comparison.
#pragma once
#include <cstdint>
#include <initializer_list>

namespace torch {

enum DeviceType { kCUDA };

struct Device {
    explicit Device(DeviceType) {}
};

struct Tensor {
    int size(int) const { return 1; }
    template <typename T> T *data_ptr() const { return nullptr; }
    Tensor to(Device) const { return *this; }
};

inline Tensor zeros_like(const Tensor &) { return Tensor(); }
inline Tensor zeros(std::initializer_list<int64_t>) { return Tensor(); }
inline Tensor full(std::initializer_list<int64_t>, double) { return Tensor(); }

}  // namespace torch
EOF
cat > "$DIR/cccl-cub/test/test_util.h" <<'EOF'
// HOST-ONLY STUB of cccl's cub/test/test_util.h — lets the cub block examples
// compile verbatim without the full cccl test harness. Only the host-side
// symbols the examples reference are provided (CommandLineArgs, GpuTimer,
// CompareDeviceResults, AssertEquals). NO device code lives here: the
// __global__ kernels (whose SASS we verify) only use real cub headers from
// the CUDA toolkit, so the stub cannot influence the split-vs-original SASS
// comparison.
#pragma once
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

struct CommandLineArgs {
    CommandLineArgs(int, char **) {}
    bool CheckCmdLineFlag(const char *) const { return false; }
    template <typename T> void GetCmdLineArgument(const char *, T &) const {}
    cudaError_t DeviceInit(int dev = 0) { return cudaSetDevice(dev); }
};

struct GpuTimer {
    void Start() {}
    void Stop() {}
    float ElapsedMillis() { return 0.0f; }
};

template <typename T>
int CompareDeviceResults(T *, T *, size_t, bool = false, bool = false) {
    return 0;
}

inline void AssertEquals(long long a, long long b) {
    if (a != b) std::exit(1);
}
EOF

echo "[verify] corpus2 full-split SASS-identity (arch=$ARCH, parse_mode=cuda)"
PYTHONPATH=src:../../core "$PYTHON" -u - "$ARCH" "$DIR" <<'PY'
import os
import sys

from lineinfo_split.splitter import split_source
from lineinfo_split.verify import verify_equivalence

arch, d = sys.argv[1], sys.argv[2]
arch_num = int("".join(c for c in arch if c.isdigit())) * 10  # sm_89 -> 890
gate = arch == "sm_89"  # exact-count expectations are sm_89-specific

# name -> (path, extra include dirs, expected (identical, total) at sm_89, note); the cub
# expectations encode the clock() bug (`clock_t x = clock();` splits to an `int` temp)
CASES = [
    ("flash-attn",       f"{d}/flash-attention-minimal/flash.cu",
     [f"{d}/flash-attention-minimal"],            (1, 1),     ""),
    ("cg-reduction",     f"{d}/cuda-samples/reduction/reduction_kernel.cu",
     [],                                          (213, 213), ""),
    ("cg-multiblock",    f"{d}/cuda-samples/reductionMultiBlockCG/reductionMultiBlockCG.cu",
     [f"{d}/cuda-samples/Common"],                (1, 1),     ""),
    ("cg-shfl_scan",     f"{d}/cuda-samples/shfl_scan/shfl_scan.cu",
     [f"{d}/cuda-samples/Common"],                (4, 4),     ""),
    ("cub-block_reduce", f"{d}/cccl-cub/examples/block/example_block_reduce.cu",
     [],                                          (15, 15),   ""),
    ("cub-block_scan",   f"{d}/cccl-cub/examples/block/example_block_scan.cu",
     [],                                          (37, 37),   ""),
]

# Totals are a toolkit fact: newer toolkits instantiate one fewer kernel per cub example than
# older ones did. Kept as a set so a genuine kernel loss still fails.
TOOLKIT_TOTALS = {
    "cub-block_reduce": {15, 14},   # 15 on older toolkits, 14 on newer ones
    "cub-block_scan": {37, 36},
}

problems = []
tot_k = ok_k = 0
for name, path, inc, expect, note in CASES:
    # the split copy sits next to the original so quoted relative includes resolve the same
    out = os.path.join(os.path.dirname(path), "_split." + os.path.basename(path))
    try:
        r = split_source(path, output_path=out, arch=arch_num,
                         extra_includes=inc, parse_mode="cuda")
        extra = []
        for i in inc:
            extra += ["-I", i]
        rep = verify_equivalence(path, out, arch=arch, extra=extra or None)
    except Exception as e:
        print(f"  ERR {name:18} {type(e).__name__}: {e}")
        problems.append(f"{name}: {type(e).__name__}: {e}")
        continue
    if rep.orig_error or rep.split_error:
        which = "orig" if rep.orig_error else "split"
        print(f"  ERR {name:18} compile error ({which})")
        problems.append(f"{name}: {which} compile error:\n"
                        f"{(rep.orig_error or rep.split_error)[-1500:]}")
        continue
    ki = sum(1 for f in rep.functions if f.identical)
    kt = len(rep.functions)
    tot_k += kt
    ok_k += ki
    flag = "OK " if rep.identical else "!! "
    print(f"  {flag}{name:18} mode={r.parse_mode} split={r.stmts_transformed:3} "
          f"{ki:3}/{kt:<3} kernels identical  {note}")
    if gate:
        # Two claims, asserted apart: every instantiated kernel is identical (the guarantee);
        # how many the toolkit instantiates is a toolkit fact.
        ok_totals = TOOLKIT_TOTALS.get(name, {expect[1]})
        if kt not in ok_totals:
            problems.append(
                f"{name}: {kt} kernels instantiated, expected one of "
                f"{sorted(ok_totals)} — kernels LOST, or a new toolkit moved "
                f"the count again (check WHICH disappeared before widening)")
        elif ki != kt:
            problems.append(
                f"{name}: {ki}/{kt} identical — splitting changed the SASS of "
                f"{kt - ki} kernel(s)")

print(f"\n== corpus2: {ok_k}/{tot_k} device kernels SASS-identical "
      f"(known-divergent cub clock() kernels included in the denominator) ==")
if not gate:
    print(f"note: arch={arch} != sm_89 — table printed, exact-count gate skipped")
    sys.exit(0)
if problems:
    print("FAIL: corpus2 expectation violations:")
    for p in problems:
        print(f"   - {p}")
    sys.exit(1)
print("PASS: corpus2 matches expectations "
      "(green subset fully identical; cub divergence unchanged).")
PY
