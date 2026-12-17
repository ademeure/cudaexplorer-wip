"""Source-tree paths for the operator scripts, computed once so no entrypoint rebuilds the
retired ``<repo>/kernelbox`` layout."""

from pathlib import Path


SCRIPTS_ROOT = Path(__file__).resolve().parent
KERNELBOX_ROOT = SCRIPTS_ROOT.parent
STUDIO_ROOT = KERNELBOX_ROOT.parent
MONOREPO_ROOT = STUDIO_ROOT.parent

KERNELBOX_PYTHON_ROOT = KERNELBOX_ROOT / "python"
KERNELBOX_TOOLS_ROOT = KERNELBOX_ROOT / "tools"
NUMSCOPE_ROOT = STUDIO_ROOT / "numscope"
TORCHGRAPH_ROOT = MONOREPO_ROOT / "torchgraph"
TORCHGRAPH_PACKAGE_ROOT = TORCHGRAPH_ROOT / "torch_graph"
