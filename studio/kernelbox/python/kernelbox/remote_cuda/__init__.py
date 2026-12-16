"""Remote CUDA tools: the pinned toolkit's command-line tools, run on Modal, for hosts with no
toolkit (macOS). ``install`` builds a CUDA home of shims (``nvcc``, ``nvdisasm``, ``ptxas``, ...)
beside the real headers. A shim sends its argv, cwd and the files it names to the Modal app
``kernelgod-cudatools`` (``app.py``), which runs the real tool at the same absolute paths, since
outputs embed them, and returns stdout, stderr, the exit code and every file written. The toolkit
is the KernelBox images' (13.3 devel with the pinned CUDA wheels overlaid). Deploy once per workspace::

    modal deploy -e <env> -m kernelbox.remote_cuda.app

then ``python -m kernelbox.remote_cuda install <dir>`` and put ``<dir>/bin`` on PATH
(docs/macos/SETUP.md)."""
from __future__ import annotations

import os

# ``KG_REMOTE_CUDA_APP`` names another deployment.
APP_NAME = os.environ.get("KG_REMOTE_CUDA_APP", "kernelgod-cudatools")
FUNCTION_NAME = "run_tool"
READONLY_FUNCTION_NAME = "run_readonly"

# Anything else is refused on both ends. ``ncu`` only reads reports;
# profiling goes through the MCP.
TOOLS = (
    "nvcc", "nvdisasm", "cuobjdump", "ptxas", "cu++filt", "nvlink",
    "fatbinary", "nvprune", "bin2c", "ncu",
)

# Both ends refuse another version.
PROTOCOL = "remote-cuda@1"
