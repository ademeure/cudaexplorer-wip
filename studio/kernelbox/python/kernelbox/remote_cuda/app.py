"""The Modal app behind the remote CUDA shims (``kernelgod-cudatools``). CPU only; its toolkit is
the same bytes the KernelBox images run (13.3 devel with the pinned CUDA wheels overlaid). Deploy from
``studio/kernelbox`` with the studio venv::

    PYTHONPATH=python:../kerneltools/python:../../core ../.venv/bin/modal deploy -e <env> -m kernelbox.remote_cuda.app

The environment must be named (``main`` needs ``-e main``) and a dirty checkout refuses, and so does a
name (``KG_REMOTE_CUDA_APP``) that is KernelBox's router's, ``kernelbox``. A container stops
``SCALEDOWN_S`` after the last call; it reserves 1 CPU and 2 GiB and may burst to 8 CPUs and 32 GiB
(nvdisasm on large cubins)."""
from __future__ import annotations

import os

import modal

from .. import modal_shared as _shared
from . import APP_NAME, PROTOCOL, TOOLS
from ._remote import execute, execute_readonly, tool_sha256

# The CUDA tools' app name is configurable, and a `modal deploy` of this module under the router's name would
# replace KernelBox's router, which deploys only by python -m kernelbox.deploy deploy: such a deploy refuses at
# once (rsi_core.deploy_guard.unsupported_deploy; one with --name another app goes on)
if modal.is_local() and APP_NAME == _shared.APP_NAME:
    from rsi_core import deploy_guard as _deploy_guard
    _ROUTER_NAMED = _deploy_guard.unsupported_deploy(router=True)
    if _ROUTER_NAMED:
        raise SystemExit(f"[deploy] {_ROUTER_NAMED}.")

SCALEDOWN_S = int(os.environ.get("KG_REMOTE_CUDA_SCALEDOWN_S", "300"))
BASE_IMAGE = os.environ.get("KG_REMOTE_CUDA_BASE_IMAGE",
                            "nvidia/cuda:13.3.0-devel-ubuntu24.04")

app = modal.App(APP_NAME)

image = (
    _shared.add_cuda_toolkit(
        modal.Image.from_registry(BASE_IMAGE, add_python="3.12"))
    .run_commands("nvcc --version", "nvdisasm --version", "cuobjdump --version")
    # kernelbox imports kerneltools, its sibling library, when the package loads (sass_verbs
    # and _cuda_roots), and kerneltools reads the toolkit pin from rsi_core.toolkit, so the
    # container needs all three packages to import this module
    .add_local_python_source("kernelbox", "kerneltools", "rsi_core", copy=False)
)


@app.function(image=image, cpu=(1.0, 8.0), memory=(2048, 32768),
              timeout=1800, scaledown_window=SCALEDOWN_S,
              region=_shared.DEFAULT_REGION)
def run_tool(req: dict) -> dict:
    return execute(req)


@app.function(image=image, cpu=(1.0, 8.0), memory=(2048, 32768),
              timeout=1800, scaledown_window=SCALEDOWN_S,
              region=_shared.DEFAULT_REGION)
@modal.concurrent(max_inputs=8)  # 32 GiB shared: big cubins disassemble side by side
def run_readonly(req: dict) -> dict:
    """Read-only tools, many per warm container, so a build's parallel passes do not queue."""
    return execute_readonly(req)


@app.function(image=image, cpu=1.0, memory=1024, timeout=60,
              scaledown_window=SCALEDOWN_S, region=_shared.DEFAULT_REGION)
def ping() -> dict:
    """The tools' versions and sha256s (``install`` pins shims to them)."""
    import os
    import subprocess
    versions, shas = {}, {}
    for tool in TOOLS:
        exe = f"/usr/local/cuda/bin/{tool}"
        if not os.path.exists(exe):
            continue
        shas[tool] = tool_sha256(exe)
        r = subprocess.run([exe, "--version"], capture_output=True, text=True)
        versions[tool] = (r.stdout.strip().splitlines() or [r.stderr.strip()])[-1]
    return {"protocol": PROTOCOL, "versions": versions, "sha256": shas}

