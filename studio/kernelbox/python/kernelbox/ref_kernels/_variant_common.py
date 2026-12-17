"""Construct precision entries from the base problem and explicit tier policy."""
import copy

from .registry import _PlanDispatch


def variant_entry(base, *, kernel, **changes):
    """The final plan and binding. A scalar source override replaces source 0 only; multi-source
    entries keep their sibling indices and custom dispatchers their callbacks."""
    if isinstance(kernel, str) and isinstance(base["kernel"], (list, tuple)):
        kernel = [kernel, *base["kernel"][1:]]
    entry = {**base, "kernel": kernel, **changes}
    if isinstance(entry.get("plan"), dict):
        entry["plan"] = copy.deepcopy(entry["plan"])
    entry.pop("path_specs", None)
    if "defines" not in changes:
        entry.pop("defines", None)
    if isinstance(base.get("dispatch"), _PlanDispatch):
        entry["dispatch"] = _PlanDispatch(entry)
    return entry


# Shape keys only: rounding any other ``dims`` entry would change op semantics.
_SHAPE_KEYS = frozenset([
    "n", "d0", "d1", "d2", "d3",
    "N", "C", "H", "W", "D", "L", "M", "K", "B", "S", "G",
    "V", "I", "Co", "Ci", "oH", "oW", "outL",
])


def _round_up(x, mul):
    return ((int(x) + mul - 1) // mul) * mul


def aligned_dims(dims, mul):
    """Round shape extents only; scalar parameters retain their semantics."""
    return {
        key: _round_up(value, mul)
        if key in _SHAPE_KEYS and isinstance(value, int) and value > 0
        else value
        for key, value in dims.items()
    }


def batch_tail(ops):
    """``(get_kbox_state, dispatch)`` for a variant module, which ``kbox batch --registry``
    expects beside OPS; both delegate to the base with ``ops=``."""
    def get_kbox_state(name, dims=None):
        from . import registry as _base
        return _base.get_kbox_state(name, dims, ops=ops)

    def dispatch(name, inputs, kernel, dims=None):
        from . import registry as _base
        return _base.dispatch(name, inputs, kernel, dims, ops=ops)

    return get_kbox_state, dispatch
