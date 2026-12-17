#!/usr/bin/env python3
"""Build and import a torch CUDA extension while building harness images (needs ninja and
headers, launches nothing; cuBLAS linked where present)."""
from __future__ import annotations

import sys

# The studio venv's pin (tests check they match).
NINJA = "ninja==1.13.2"

# No GPU at build time, so torch cannot detect one.
ARCH_LIST = "9.0"

CHECK = "python -m kernelbox._harness_ext_check"

_CPP = "#include <torch/extension.h>\nvoid fill_one(torch::Tensor t);\n"
_CPP_CUBLAS = "int cublas_links();\n"

_CUDA = r"""
#include <torch/extension.h>
__global__ void k(float *p) { p[0] = 1.f; }
void fill_one(torch::Tensor t) { k<<<1, 1>>>(t.data_ptr<float>()); }
"""
_CUDA_CUBLAS = r"""
#include <cublas_v2.h>
int cublas_links() { cublasHandle_t h; return cublasCreate(&h) == CUBLAS_STATUS_SUCCESS; }
"""


def has_cublas(cuda_home=None) -> bool:
    """Does the toolkit ship the cuBLAS header?"""
    import os
    home = cuda_home or os.environ.get("CUDA_HOME") or "/usr/local/cuda"
    return os.path.isfile(os.path.join(home, "include", "cublas_v2.h"))


def check() -> list:
    """Build and import the extension -> problems."""
    import os
    import shutil
    import tempfile
    probs = []
    if shutil.which("ninja") is None:  # torch runs ``ninja --version``
        probs.append("ninja is not on PATH: torch extensions (load_inline) cannot build")
        return probs
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ARCH_LIST)
    os.environ.setdefault("MAX_JOBS", "4")
    build = tempfile.mkdtemp(prefix="kbox_ext_check_")
    try:
        from torch.utils.cpp_extension import load_inline
        cublas = has_cublas()
        fns = ["fill_one"] + (["cublas_links"] if cublas else [])
        mod = load_inline("kbox_ext_check", cpp_sources=_CPP + (_CPP_CUBLAS if cublas else ""),
                          cuda_sources=_CUDA + (_CUDA_CUBLAS if cublas else ""), functions=fns,
                          extra_ldflags=["-lcublas"] if cublas else [],
                          build_directory=build, verbose=False)
        for fn in fns:
            if not callable(getattr(mod, fn, None)):
                probs.append(f"the built extension has no {fn}")
    except Exception as exc:                           # noqa: BLE001 — every failure is the answer
        probs.append(f"load_inline: {type(exc).__name__}: {str(exc).strip()[-600:]}")
    finally:
        shutil.rmtree(build, ignore_errors=True)
    return probs


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        print("usage: python -m kernelbox._harness_ext_check", file=sys.stderr)
        return 2
    probs = check()
    for p in probs:
        print(f"[harness_ext_check] {p}", file=sys.stderr)
    print("[harness_ext_check] OK" if not probs else f"[harness_ext_check] {len(probs)} problem(s)")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
