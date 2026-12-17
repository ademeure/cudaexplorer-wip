"""Small structural checks for the CUDA reference registry."""

import importlib
import importlib.util

import pytest

# torch_graph.cuda_ref_kernels is kernelbox's registry (the kbox extra). Outside this repository
# (no rsi_core) a missing kernelbox skips this module; inside it the import must work.
if importlib.util.find_spec("rsi_core") is None:
    pytest.importorskip("kernelbox")

from torch_graph.cuda_ref_kernels.registry import OPS  # noqa: E402


def test_copy_body_placeholder_scan_has_no_remaining_ops():
    copy_body = "out0[i] = in0[i]"
    skipped = {
        name
        for name, entry in OPS.items()
        if isinstance(entry.get("kernel"), str)
        and copy_body in entry.get("kernel", "")
    }

    assert skipped == set()


def test_permanent_kernelbox_registry_alias_has_single_module_identity():
    """The legacy torch_graph path and kernelbox owner must never fork state."""
    legacy = importlib.import_module("torch_graph.cuda_ref_kernels.registry")
    owner = importlib.import_module("kernelbox.ref_kernels.registry")

    assert legacy is owner
    assert legacy.OPS is owner.OPS
    assert OPS is owner.OPS


def test_permanent_kernelbox_registry_alias_covers_nested_modules():
    legacy = importlib.import_module("torch_graph.cuda_ref_kernels.registry_dsl")
    owner = importlib.import_module("kernelbox.ref_kernels.registry_dsl")

    assert legacy is owner
    assert legacy.TensorSpec is owner.TensorSpec
