"""The two release packages (``KBOX_PACKAGE``); the module itself imports only the stdlib, so the
MCP router may load it early (importing it still runs kernelbox/__init__.py). FAST: the
slim GPU base without ncu, stub CUDA math libraries, no run_harness. FULL: the devel
base, full torch, the harness. Unset: each switch at its default.
``modal_shared.switch_value`` applies the presets."""
from __future__ import annotations

import os

# Package -> the base switches it sets.
PACKAGES = {
    "fast": {"KBOX_GPU_BASE": "slim", "KBOX_GPU_TORCH_STUBS": "1",
             "KBOX_GPU_TORCH_STUBS_KEEP_TRITON": "0", "KBOX_CPU_NVRTC_BASE": "slim"},
    "full": {"KBOX_GPU_BASE": "devel", "KBOX_GPU_TORCH_STUBS": "0",
             "KBOX_GPU_TORCH_STUBS_KEEP_TRITON": "0", "KBOX_CPU_NVRTC_BASE": "slim"},
}

# run_harness's answer without the harness class.
NO_HARNESS_REFUSAL = ("run_harness is not supported in the fast package (it runs posted torch code, which "
                      "needs the full torch image); deploy the full package (KBOX_PACKAGE=full) for it")

# profile_cubin's refusal in the fast package. No quotes: it lands in a Dockerfile ENV line.
FAST_PROFILING_UNAVAILABLE = ("profiling needs Nsight Compute, which the fast package does not ship; "
                              "deploy the full package (KBOX_PACKAGE=full) for it")


def package(environ=None) -> str:
    """``KBOX_PACKAGE`` under ``environ`` (default ``os.environ``): ``fast``, ``full`` or ``""`` (unset)."""
    env = os.environ if environ is None else environ
    value = (env.get("KBOX_PACKAGE") or "").strip().lower()
    if value and value not in PACKAGES:
        raise ValueError(f"KBOX_PACKAGE={value!r}: expected one of {', '.join(PACKAGES)} (or unset)")
    return value


def package_has_harness(environ=None) -> bool:
    """Does the deploy register ``HarnessGpuEvaluator`` (run_harness)? Every package but fast."""
    return package(environ) != "fast"


# The fast package's arches (Modal GPUs in the quick-install audience); the overlay, deploy check,
# router and SASS refusals all read this.
FAST_ARCHES = ("sm_89", "sm_90a", "sm_100a", "sm_103a", "sm_120a")


def shipped_arches(environ=None):
    """The arches this package ships, or None (every fleet arch: full and unset)."""
    return FAST_ARCHES if package(environ) == "fast" else None


def open_gpu_types(catalog_types, environ=None):
    """The catalog GPU types the router opens: all, or in the fast package those whose arches it
    ships. The MCP image and the installer's ``--gpu`` check read it."""
    shipped = shipped_arches(environ)
    if catalog_types is None or shipped is None:
        return catalog_types
    from kerneltools.gpu_arch import fleet_arch, modal_gpu_to_sm_arches
    return [t for t in catalog_types
            if all(fleet_arch(a) in shipped for a in modal_gpu_to_sm_arches(t))]


def arch_refusal(arch: str) -> str:
    return (f"{arch} is not in the fast package (shipped: {', '.join(FAST_ARCHES)}); "
            "deploy the full package (KBOX_PACKAGE=full) for every arch")


def require_shipped(arch, environ=None) -> None:
    """``ValueError`` when ``arch`` is a fleet arch the package does not ship; non-fleet
    names are left to the tool."""
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(arch):
        raise ValueError(why)
    shipped = shipped_arches(environ)
    if shipped is None:
        return
    from kerneltools.gpu_arch import fleet_arch
    fleet = fleet_arch(arch)
    if fleet is not None and fleet not in shipped:
        raise ValueError(arch_refusal(fleet))
