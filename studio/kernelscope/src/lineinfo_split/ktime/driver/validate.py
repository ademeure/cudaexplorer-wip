"""Request option checks: a value outside its vocabulary is a bad request, never a verifier failure."""
from __future__ import annotations

from typing import Optional

from .. import epilogue as epi_mod
from .. import regcount as regcount_mod
from .. import reghome as reghome_mod
from ..model import (GLOBAL_RING_MAX_BYTES, LOOP_IMMEDIATE, LOOP_MODES, LOOP_REMOVED,
                     LOOP_REMOVED_CODE, RING_LOOP_MODES, RING_MAX_BYTES, RING_SCOPES,
                     RING_SCOPE_DEFAULT, RING_STORAGES, RING_STORAGE_DEFAULT, DIRECT_UR_MEASURED,
                     loop_removed_text, direct_ur_capture, RING_MIN_BYTES, KtimeError,
                     LATENCY_MODES, STORE_CACHES, STORE_WIDTHS, UR_CAPTURE_MODES, WAIT_SHAPES)
from ..timebase import TIMEBASE_MODES


def validate_register_mode(value):
    return _one_of("register_mode", value, regcount_mod.REGISTER_MODES, "D3")


def _one_of(option, value, modes, doc):
    """A request option outside its vocabulary is a bad request (HTTP 400), not a verifier failure."""
    if value not in modes:
        raise KtimeError("ktime_selection",
            f"{option} must be one of {', '.join(map(repr, modes))}; got "
            f"{value!r} (help {{topic: \"keys\", tool: \"ktime\"}})", {"option": option, "value": value})
    return value


def validate_store_width(value):
    return _one_of("store_width", value, STORE_WIDTHS, "D5")


def validate_store_cache(value):
    return _one_of("store_cache", value, STORE_CACHES, "D5")


def validate_wait_shape(value):
    return _one_of("wait_shape", value, WAIT_SHAPES, "D4")


def validate_exit_yield(value):
    return _one_of("exit_yield", value, epi_mod.EXIT_YIELD_MODES, "D5")


def validate_loops(value):
    if value in LOOP_REMOVED:
        # An explicit request for a removed mode refuses by name; a saved choice is the
        # caller's to map to 'last' before it asks.
        raise KtimeError(LOOP_REMOVED_CODE, loop_removed_text(value),
                         {"option": "loops", "value": value, "use": "last"})
    return _one_of("loops", value, LOOP_MODES, "D8")


def validate_ur_capture(value):
    return _one_of("ur_capture", value, UR_CAPTURE_MODES, "D3")


def direct_ur_for(arch: str, ur_capture: str, warnings: list) -> bool:
    """Home stamps by CS2UR? Only for ``auto`` on an arch whose schema has the opcode; an arch
    without measured laws borrows the measured floors and says so."""
    if ur_capture != "auto" or not direct_ur_capture(arch):
        return False
    if arch not in DIRECT_UR_MEASURED:
        warnings.append(f"direct UR capture (CS2UR) on {arch}: the schema has the opcode, but its "
                        f"floors are measured on {', '.join(DIRECT_UR_MEASURED)} only; "
                        f"the pins take those values")
    return True


def validate_homes(value):
    return _one_of("homes", value, reghome_mod.HOMES_MODES, "D3")


def validate_timebase(value):
    return _one_of("timebase", value, TIMEBASE_MODES, "D5")


def validate_readback_bytes(value):
    """A request's result-leg budget, or None for the env's. Capped by the transport's
    volume cap: a bigger read-back would pass every plan gate and fail in result encoding."""
    if value is None:
        return None
    from ... import mcp_exec as _mx
    cap = int(_mx._HEAD_FULL_MAX_BYTES)
    if type(value) is not int or value < 1 or value > cap:
        raise KtimeError("ktime_selection",
            f"readback_bytes must be an integer from 1 to {cap} (the "
            f"transport's volume cap; KSCOPE_HEAD_FULL_MAX_BYTES); got "
            f"{value!r}", {"option": "readback_bytes", "value": value})
    return value


def validate_log_overflow(value, capture_mode: Optional[str] = None,
                          loops: Optional[str] = None) -> str:
    """The firing log's overflow: 'ring' or 'cap'; 'cap' only for direct capture with loops 'immediate'."""
    if value not in ("ring", "cap"):
        raise KtimeError("ktime_selection", f"log_overflow must be 'ring' or 'cap', not {value!r}",
                         {"log_overflow": value})
    if (capture_mode is not None and value != "ring"
            and not (capture_mode == "direct" and loops == LOOP_IMMEDIATE)):
        raise KtimeError("ktime_selection",
                         f"log_overflow {value!r} applies to capture_mode 'direct' with loops "
                         f"'immediate' only (asked capture_mode {capture_mode!r}, loops "
                         f"{loops!r})", {"log_overflow": value})
    return value


def validate_log_k(value, capture_mode: Optional[str] = None,
                   loops: Optional[str] = None) -> Optional[int]:
    """The firing log's K the request names instead of the budget's: None,
    or a power of two from 16 to 4096; capture_mode 'direct' with loops 'immediate' only."""
    if value is None:
        return None
    from .. import direct as direct_mod
    why = direct_mod.log_k_why(value)
    if why is not None:
        raise KtimeError("ktime_selection", why, {"option": "log_k", "value": value})
    if (capture_mode is not None
            and not (capture_mode == "direct" and loops == LOOP_IMMEDIATE)):
        raise KtimeError("ktime_selection",
                         f"log_k {value} sizes the firing log of capture_mode 'direct' with "
                         f"loops 'immediate' only (asked capture_mode {capture_mode!r}, loops "
                         f"{loops!r})", {"option": "log_k", "value": value})
    return value


def validate_ring_storage(value, loops: Optional[str] = None) -> str:
    """Ring backing store: shared memory (default) or global memory."""
    v = RING_STORAGE_DEFAULT if value is None else value
    _one_of("ring_storage", v, RING_STORAGES, "D14")
    if loops is not None and v != RING_STORAGE_DEFAULT and loops not in RING_LOOP_MODES:
        raise KtimeError("ktime_selection",
                         f"ring_storage {v!r} applies to ring loop modes ('ring' or 'early') only "
                         f"(got loops {loops!r})", {"option": "ring_storage", "value": v})
    return v


def validate_ring_scope(value, loops: Optional[str] = None) -> str:
    """Which points write to the ring: 'loops' (default) or 'all' (outside loops too)."""
    v = RING_SCOPE_DEFAULT if value is None else value
    _one_of("ring_scope", v, RING_SCOPES, "D14")
    if loops is not None and v != RING_SCOPE_DEFAULT and loops not in RING_LOOP_MODES:
        raise KtimeError("ktime_selection",
                         f"ring_scope {v!r} applies to ring loop modes ('ring' or 'early') only "
                         f"(got loops {loops!r})", {"option": "ring_scope", "value": v})
    return v


def validate_ring_bytes(value, ring_storage: str = RING_STORAGE_DEFAULT):
    """Ring bytes per warp, a power of two in range. Typed, never coerced."""
    if value is None:
        return None  # The plan sizes the ring
    max_b = GLOBAL_RING_MAX_BYTES if ring_storage == "global" else RING_MAX_BYTES
    if (type(value) is not int or value < RING_MIN_BYTES
            or value > max_b or value & (value - 1)):
        raise KtimeError("ktime_selection",
            f"ring_bytes must be a power of two from {RING_MIN_BYTES} to "
            f"{max_b}, or absent (the plan sizes it); got {value!r}",
            {"option": "ring_bytes", "value": value})
    return value


def validate_latency(value):
    return _one_of("latency", value, LATENCY_MODES, "D4.6")


def validate_max_registers(value):
    """Typed request boundary: total declared registers, never a coercion."""
    if value is not None and (type(value) is not int or not 3 <= value <= regcount_mod.REG_MAX):
        raise KtimeError("ktime_selection",
                         f"max_registers must be null or an integer from 3 through "
                         f"{regcount_mod.REG_MAX}; got {value!r}",
                         {"option": "max_registers", "value": value})
    return value
