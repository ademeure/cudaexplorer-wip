"""Single source of truth for aten reference kernels.

Each op is defined by ``op(...)`` across ``_ops_elementwise``, ``_ops_nn``, and
``_ops_extra`` using declarative ``tensors=...`` / ``expected=...`` definitions
from ``_registry_core`` and ``registry_dsl``.
"""
import torch

from ._assets import load_plan_table
# The registry was one module before its split, and torchgraph's variant audit
# (torchgraph/tests/test_aten_variant_audit.py) still reads these helpers from it.
from ._variant_builders import _merge_semantic_variant, _merge_specialization, _variant_product  # noqa: F401
from ._registry_core import (  # noqa: F401
    UNSUPPORTED_SUBMIT_PLAN,
    _DIV_FLOOR_HELPER,
    _PlanDispatch,
    _broadcast_context_from_inputs,
    _plan_dispatch,
    _plan_output_vars,
    _plan_with_output_vars,
    make_op_registrar,
)
from . import _ops_elementwise, _ops_nn, _ops_extra

_BASE_PLANS = load_plan_table("base")
OPS = {}
op = make_op_registrar(OPS)
_ops_elementwise.register(OPS, _BASE_PLANS, op)
_ops_nn.register(OPS, _BASE_PLANS, op)
_ops_extra.register(OPS, _BASE_PLANS, op)

REGISTRY_SOURCE_NAMES = (
    "_registry_core.py",
    "_ops_elementwise.py",
    "_ops_nn.py",
    "_ops_extra.py",
)


# ═════════════════════════════════════════════════════════════════════════════
#  PUBLIC API — used by generated files and batch runner
# ═════════════════════════════════════════════════════════════════════════════

def make_inputs(name, seed=1, dims=None):
    """Generate inputs for an op. seed=0 → special values."""
    op = OPS[name]
    d = dict(op["dims"])
    if dims:
        d.update(dims)
    return op["inputs"](d, seed)

def expected(name, inputs):
    """Compute expected output via aten op."""
    return OPS[name]["aten"](inputs)

def get_kbox_state(name, dims=None, ops=None):
    """Build a kbox-compatible state dict for an op.

    ``ops`` defaults to the base OPS, but sibling registries (f64/ptx/...) pass
    their own mapping so `kbox batch --registry <sibling>` works.
    """
    op = (OPS if ops is None else ops)[name]
    d = dict(op["dims"])
    if dims:
        d.update(dims)
    inputs = op["inputs"](d, 1)
    exp = op["aten"](inputs)
    state = {
        "kernel_source": op["kernel"],
        "inputs": inputs,
        "expected": exp,
        "atol": op["atol"],
    }
    if op.get("defines") is not None:
        state["defines"] = op["defines"]
    if op["outputs"]:
        state["outputs"] = op["outputs"](d)
    if op["grid"]:
        state["grid"] = op["grid"](d)
    if op["block"]:
        state["block"] = op["block"]
    return state

def dispatch(name, inputs, kernel, dims=None, ops=None):
    """Run the CUDA kernel via kbox. ``ops`` lets sibling registries reuse this."""
    op = (OPS if ops is None else ops)[name]
    d = dict(op["dims"])
    if dims:
        d.update(dims)
    return op["dispatch"](inputs, kernel, d)
