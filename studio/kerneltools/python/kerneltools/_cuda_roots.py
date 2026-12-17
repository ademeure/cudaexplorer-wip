"""The pinned CUDA toolkit version and where its install may live, re-exported from
``rsi_core.toolkit`` (the one place the pin lives). The pin is verified, and NVRTC loaded, by
``kerneltools.cuda_toolchain``, which re-exports these names; they are here so the ptxas lookup in
``ptx_build`` reads the same pin."""
from __future__ import annotations

from rsi_core.toolkit import VERSION as TOOLKIT_VERSION, numeric_version, system_cuda_roots

__all__ = ["TOOLKIT_VERSION", "numeric_version", "system_cuda_roots"]
