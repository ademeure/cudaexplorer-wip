"""Single source of truth for registry variant name -> (module path, OPS attr).

Callers import the modules LAZILY on purpose: importing registry_f64 is
side-effecting (clones/rewrites base plans; pinned by
tests/test_registry_f64_import.py) and must not run at map-import time.
"""
from __future__ import annotations

REGISTRY_VARIANT_MODULES: dict[str, tuple[str, str]] = {
    "base": ("kernelbox.ref_kernels.registry", "OPS"),
    "ptx": ("kernelbox.ref_kernels._registry_ptx", "OPS_PTX"),
    "fast": ("kernelbox.ref_kernels._registry_ptx_fast", "OPS_FAST"),
    "bf16": ("kernelbox.ref_kernels._registry_ptx_bf16_safe", "OPS_BF16"),
    "f64": ("kernelbox.ref_kernels.registry_f64", "OPS_F64"),
}

