"""Remote CUDA tools: the pinned toolkit's command-line tools, run on Modal, for hosts with no
toolkit (macOS). ``install`` builds a CUDA home of shims (``nvcc``, ``nvdisasm``, ``ptxas``, ...)
beside the real headers. A shim sends its argv, cwd and the files it names to the Modal app
``cudaexplorer-cudatools`` (``app.py``), which runs the real tool at the same absolute paths, since
outputs embed them, and returns stdout, stderr, the exit code and every file written. The toolkit
is the KernelBox devel images' own, their CUDA base's (``modal_shared.CUDA_BASE``). On a Mac,
``uv run local.py`` deploys the app into its own Modal environment and installs the shims in
``.local/cuda`` (docs/local.md). By hand::

    MODAL_ENVIRONMENT=<env> modal deploy -m kernelbox.remote_cuda.app
    MODAL_ENVIRONMENT=<env> python -m kernelbox.remote_cuda install <dir>

and put ``<dir>/bin`` on PATH."""
from __future__ import annotations

import os

# ``KG_REMOTE_CUDA_APP`` names another deployment.
APP_NAME = os.environ.get("KG_REMOTE_CUDA_APP", "cudaexplorer-cudatools")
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
