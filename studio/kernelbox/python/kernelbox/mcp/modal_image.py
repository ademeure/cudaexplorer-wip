"""Torch-free MCP image definition, shared without registering the mcp_server function."""
from __future__ import annotations

from pathlib import Path

import modal

from kernelbox import _modal_prebuilt
from kernelbox.release_package import open_gpu_types as _package_open_gpu_types
from kernelbox.modal_shared import (
    _add_kernelbox_python,
    _add_nvdisasm,
    _add_sass_assembler,
    _add_sched_data,
    _aten_task_files,
    _bake_identity,
    _bake_sched_tables,
    _stamp_sched_data,
    _CUDA_TOOLKIT_VERSION,
    _CUDA_WHEEL_INDEX,
)
from kernelbox.mcp import settings as _settings


open_gpu_types = _package_open_gpu_types


def _mcp_image_env() -> dict[str, str]:
    try:
        from kerneltools.gpu_catalog import catalog_gpu_types
        catalog = open_gpu_types(catalog_gpu_types())
    except Exception:
        catalog = None
    return _settings.modal_image_env(catalog)


_DEPLOY_MCP_IMAGE_ENV = _mcp_image_env()


# Optional, and never published in release images.
_COMPILEIQ_ENABLED = _settings.env_value("compileiq")


# An old cached FastMCP lacked max_request_body_size.
_MCP_PIN = "mcp==1.30.0"


# Its glibc is new enough for the pinned native tools; a base change updates modal_bins.IMAGE_BASES.
MCP_BASE_REGISTRY = "python:3.12.14-slim-trixie"

_MCP_PACKAGES = (_MCP_PIN, "numpy==2.5.3", "fastapi==0.141.1", "starlette==1.7.0",
                 "uvicorn==0.54.0", "pydantic==2.13.5",
                 "blake3==1.0.10")      # run_cubin_seed_digests lists it only where it imports
_MCP_CONSTRAINTS = Path(__file__).with_name("image_constraints.txt")
_REMOTE_MCP_CONSTRAINTS = "/opt/kbox-mcp-constraints.txt"


def _mcp_base_image():
    from rsi_core import distribution

    image = (modal.Image.from_registry(MCP_BASE_REGISTRY)
             .add_local_file(_MCP_CONSTRAINTS, _REMOTE_MCP_CONSTRAINTS, copy=True))
    options = f"--constraint {_REMOTE_MCP_CONSTRAINTS}"
    if distribution.SOURCE_DISTRIBUTION:
        # Modal's uv_pip_install already passes --compile-bytecode. A second
        # copy of that option makes uv reject the entire image build.
        image = image.uv_pip_install(*_MCP_PACKAGES, uv_version="0.13.5",
                                     extra_options=options + " --no-cache")
    else:
        image = image.pip_install(*_MCP_PACKAGES, extra_options=options)
    if not _COMPILEIQ_ENABLED:
        return image
    return (image
            .apt_install("libstdc++6")
            .pip_install("compileiq==1.0.0")
            .run_commands(
                "python -c \"import ctypes, compileiq; from pathlib import Path; "
                "ctypes.CDLL(str(next(Path(next(iter(compileiq.__path__)))"
                ".rglob('libciq.so'))))\"")
            .run_commands(
                "pip install --no-cache-dir --target=/opt/kbox-ptxas "
                f"--extra-index-url {_CUDA_WHEEL_INDEX} "
                f"nvidia-cuda-nvcc=={_CUDA_TOOLKIT_VERSION}")
            .env({"KBOX_PTXAS": "/opt/kbox-ptxas/nvidia/cu13/bin/ptxas"}))


def _build_mcp_image():
    """Stable data/tool layers first; sources with their bytecode, scheduler caches and identity last."""
    image = _add_sched_data(_add_nvdisasm(_mcp_base_image()))
    image = _stamp_sched_data(_add_sass_assembler(image, "mcp"))
    image = _add_kernelbox_python(image, include_tools=True, repo_overlay=False,
                                  extra=(_aten_task_files,), assembler_label="mcp")
    return _bake_identity(_bake_sched_tables(image))


mcp_image = _modal_prebuilt.attach_env("mcp", _modal_prebuilt.image(
    "mcp", _build_mcp_image, blockers=(
        _COMPILEIQ_ENABLED and "KBOX_MCP_COMPILEIQ=1 (CompileIQ is never published)",
        *_modal_prebuilt.set_knobs("KBOX_SASS_ASSEMBLER_DIR"))),
    _DEPLOY_MCP_IMAGE_ENV, always=True)
