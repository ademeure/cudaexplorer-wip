"""Per-kernel list cardinality for KernelSession and the torch-free MCP validator (stdlib only)."""
from __future__ import annotations


def expand_per_kernel(value, count: int, name: str, split: type | tuple = list) -> list:
    """``value`` as ``count`` entries: a ``split`` value (a list; iterate's premises also split a
    tuple) must have exactly ``count``; anything else (a tuple grid included) repeats."""
    if isinstance(value, split):
        if len(value) != count:
            raise ValueError(
                f"{name} list length mismatch: expected {count}, got {len(value)}")
        return list(value)
    return [value] * count


def kernel_source_count(kernel_source) -> int:
    """One kernel per source string."""
    return len(kernel_source) if isinstance(kernel_source, (list, tuple)) else 1


def check_source_func_names(kernel_source, func_names, *, label: str = "") -> None:
    """Refuse ``func_names`` that do not name one kernel per source, in KernelSession's words."""
    if func_names is None:
        return
    count = kernel_source_count(kernel_source)
    try:
        expand_per_kernel(func_names, count, "func_name")
    except ValueError as exc:
        if isinstance(kernel_source, (list, tuple)):
            why = (f"kernel_source holds {count} sources and each compiles to "
                   f"one kernel; func_names must have exactly {count} names, "
                   "one per source")
        else:
            why = ("kernel_source compiles to one kernel; func_names must "
                   "have exactly one name (use cubins for several kernels)")
        prefix = f"{label}: " if label else ""
        raise ValueError(f"{prefix}{exc}: {why}") from None
