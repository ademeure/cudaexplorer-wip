#!/usr/bin/env python3
"""The fast package's GPU image diet: files the JSON-only GPU workers never load.

The fast package has no ``HarnessGpuEvaluator``, so the parts of torch and its dependencies only
posted torch code, ``torch.compile``, distributed, ONNX or the profiler would load are dead
weight: about 390 MiB raw. The list was measured on an L4 with an audit hook over 12 payload
kinds on both worker paths, each group removed alone and together, with positive controls.
:data:`CHECK` and the stub check run after removal, so a breaking removal fails the build.
``KBOX_PACKAGE=fast`` only; pip goes too, so nothing installs afterwards."""
from __future__ import annotations

import shlex
import sys

# Relative to site-packages.
REMOVE = (
    "torch/include", "torch/share",
    "torch/bin/ptxas", "torch/bin/protoc", "torch/bin/protoc-3.13.0.0",
    "torch/_inductor", "torch/_dynamo",
    "torch/onnx", "torch/_numpy", "torch/utils/benchmark", "torch/utils/hipify", "torch/utils/tensorboard",
    "torch/distributed/checkpoint", "torch/distributed/elastic", "torch/distributed/fsdp",
    "torch/distributed/pipelining", "torch/distributed/tensor", "torch/distributed/_shard",
    "torch/distributed/_tools", "torch/distributed/optim", "torch/distributed/_local_tensor",
    "torch/distributed/_symmetric_memory", "torch/ao/ns", "torch/ao/pruning", "torchgen/packaged",
    "torch/lib/libtorch_cuda_linalg.so",
    "nvidia/cu13/lib/libnvperf_host.so", "nvidia/cu13/lib/libnvperf_target.so",
    "nvidia/cu13/lib/libpcsamplingutil.so", "nvidia/cu13/lib/libcheckpoint.so",
    "nvidia/cu13/lib/libcudart_static.a", "nvidia/cu13/lib/libcudadevrt.a",
    "sympy", "mpmath", "networkx", "jinja2", "markupsafe", "fsspec", "filelock", "isympy.py",
    "cuda/core", "h5py", "h5py.libs",
    "numpy/f2py", "numpy/typing", "numpy/_pyinstaller", "numpy/doc", "numpy/conftest.py",
)

# The uncached NVRTC path imports these.
KEEP_TESTING_INTERNAL = ("__init__.py", "common_dtype.py", "logging_tensor.py")

# Removed last: nothing may pip install afterwards.
REMOVE_LAST = ("pip", "setuptools", "pkg_resources", "_distutils_hack", "distutils-precedence.pth")

CHECK = "python -m kernelbox._gpu_diet verify"


def script(site_packages: str | None = None) -> str:
    """The shell step, ``set -eu`` on one line (a RUN with newlines splits into instructions);
    ``site_packages`` for tests, else the image's purelib."""
    keep = " ".join(f"! -name {n}" for n in KEEP_TESTING_INTERNAL)
    keep_compiled = " ".join(f"! -name '{n.rsplit('.', 1)[0]}.*'" for n in KEEP_TESTING_INTERNAL[1:])
    return "; ".join([
        "set -eu",
        (f"cd {shlex.quote(site_packages)}" if site_packages else
         "cd \"$(python -c 'import sysconfig; print(sysconfig.get_paths()[\"purelib\"])')\""),
        "rm -rf " + " ".join(REMOVE),
        # Absent packages are skipped: ``if``, never ``&&``, under set -e.
        "if [ -d numpy ]; then find numpy -type d -name tests -prune -exec rm -rf {} +; fi",
        "for d in torch numpy functorch torchgen; do if [ -d \"$d\" ]; then find \"$d\" -name '*.pyi' -delete; fi; done",
        f"if [ -d torch/testing/_internal ]; then find torch/testing/_internal -mindepth 1 -maxdepth 1 ! -name __pycache__ {keep} -exec rm -rf {{}} +; fi",
        # The cache dir may be absent: find over the parent.
        "if [ -d torch/testing/_internal ]; then find torch/testing/_internal -path '*/__pycache__/*' -type f ! -name '__init__.*' " + keep_compiled + " -delete; fi",
        "rm -rf " + " ".join(REMOVE_LAST),
    ])


def image_commands() -> list:
    return [script(), CHECK]


def verify(site_packages=None) -> list:
    """What the workers need still imports and works (CPU only) -> problems."""
    import importlib
    import sysconfig
    from pathlib import Path
    probs = []
    sp = Path(site_packages or sysconfig.get_paths()["purelib"])
    for rel in REMOVE + REMOVE_LAST:
        if (sp / rel).exists():
            probs.append(f"{rel} is still there")
    # What the find lines remove.
    for pkg in ("torch", "numpy", "functorch", "torchgen"):
        for f in (sp / pkg).rglob("*.pyi") if (sp / pkg).is_dir() else ():
            probs.append(f"{f.relative_to(sp)} is still there (a .pyi)")
    for d in (sp / "numpy").rglob("tests") if (sp / "numpy").is_dir() else ():
        if d.is_dir():
            probs.append(f"{d.relative_to(sp)} is still there (numpy tests)")
    ti = sp / "torch" / "testing" / "_internal"
    for f in ti.iterdir() if ti.is_dir() else ():
        if f.name not in KEEP_TESTING_INTERNAL and f.name != "__pycache__":
            probs.append(f"{f.relative_to(sp)} is still there (torch.testing._internal keeps only "
                         f"{', '.join(KEEP_TESTING_INTERNAL[1:])})")
    for f in (ti / "__pycache__").iterdir() if (ti / "__pycache__").is_dir() else ():
        if not f.name.startswith(("__init__.", "common_dtype.", "logging_tensor.")):
            probs.append(f"{f.relative_to(sp)} is still there (compiled)")
    for need in ("torch/testing/_internal/common_dtype.py", "torch/testing/_internal/logging_tensor.py"):
        if site_packages is None and not (sp / need).is_file():
            probs.append(f"{need} was removed (the uncached NVRTC path imports it)")
    if site_packages is not None:      # a test tree: the structural checks only
        return probs
    for mod in ("torch", "torch.testing._internal.common_dtype", "torch.testing._internal.logging_tensor",
                "numpy", "cuda.bindings.driver", "cuda.bindings.nvrtc", "kernelbox.one_off_run",
                "kernelbox.result_spill"):
        try:
            importlib.import_module(mod)
        except Exception as exc:                       # noqa: BLE001 — every failure is the answer
            probs.append(f"import {mod}: {type(exc).__name__}: {exc}")
    try:
        import torch
        x = torch.arange(10.0)
        assert torch.equal(x + 1 - 1, x) and torch.allclose(x, x + 1e-9)
        assert torch.topk(x, 3).values.tolist() == [9.0, 8.0, 7.0]
        g = torch.Generator().manual_seed(1)
        assert torch.randn(4, generator=g).shape == (4,)
    except Exception as exc:                           # noqa: BLE001
        probs.append(f"torch CPU ops: {type(exc).__name__}: {exc}")
    return probs


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["verify"]:
        print("usage: python -m kernelbox._gpu_diet verify", file=sys.stderr)
        return 2
    probs = verify()
    for p in probs:
        print(f"[gpu_diet] {p}", file=sys.stderr)
    print("[gpu_diet] OK" if not probs else f"[gpu_diet] {len(probs)} problem(s)")
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
