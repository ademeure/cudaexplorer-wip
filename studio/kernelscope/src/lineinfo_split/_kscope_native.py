"""The ctypes bridge to KernelScope's native acceleration entry points in ``libtracedec``
(``studio/kernelscope/native/tracedec``) and the ``KSCOPE_FAST_NATIVE`` switch.

- ``1`` (default when unset or empty): use native entry points; raises ``LibraryError`` if missing/stale.
- ``0``: run the pure-Python paths.
- ``shadow``: run both, log a warning on difference, return native.
- ``shadow-strict``: run both, raise ``AssertionError`` on difference, return native.

``KSCOPE_FAST_NATIVE_LIB`` overrides the shared library path (otherwise ``SASSTRACE_NATIVE_LIB`` or the
crate's ``target/release/libtracedec.so`` is used).
"""
from __future__ import annotations

import ctypes
import logging
import os
import threading
from typing import Callable, Dict, Optional, Set, TypeVar

from rsi_core import forksafe

from .sasstrace import LibraryError, native_library, open_native_path

MODES = ("0", "1", "shadow", "shadow-strict")

_LOG = logging.getLogger("kernelscope.native")
_LOAD_LOCK = forksafe.fresh(threading.Lock())
_LIBS: Dict[str, ctypes.CDLL] = forksafe.fresh({})
_MAPPED: Set[str] = forksafe.fresh(set())
_CONFIGURED: Set[int] = forksafe.fresh(set())
#: The configured library by the two names that choose its path, so every call after the first skips the lookup.
#: The lookup resolves this checkout's real path each time (about 60 us on the host), which is more than a
#: small port's whole work; the library it finds for a path never changes in a process, so keeping it changes
#: nothing else. A failure is never kept, and neither is a library chosen by a relative path.
_READY: Dict[tuple, ctypes.CDLL] = forksafe.fresh({})

T = TypeVar("T")


def mode() -> str:
    """``KSCOPE_FAST_NATIVE`` as one of MODES: unset or empty is '1', anything else refuses."""
    raw = os.environ.get("KSCOPE_FAST_NATIVE")
    v = (raw or "").strip().lower()
    if not v:
        return "1"
    if v not in MODES:
        raise ValueError(
            f"KSCOPE_FAST_NATIVE={raw!r} is not one of {', '.join(MODES)} (unset means 1)"
        )
    return v


def is_enabled() -> bool:
    return mode() != "0"


# ---- C struct definitions ------------------------------------------------------------------

class CKsPlrMark(ctypes.Structure):
    _fields_ = [
        ("col", ctypes.c_uint32),
        ("kind", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class CKsPlrTableHeader(ctypes.Structure):
    _fields_ = [
        ("func_off", ctypes.c_uint32),
        ("func_len", ctypes.c_uint32),
        ("regs_off", ctypes.c_uint32),
        ("regs_len", ctypes.c_uint32),
        ("rows_off", ctypes.c_uint32),
        ("rows_len", ctypes.c_uint32),
        ("marks_off", ctypes.c_uint32),
        ("marks_len", ctypes.c_uint32),
    ]


class CKsPlrErrorHeader(ctypes.Structure):
    _fields_ = [
        ("func_off", ctypes.c_uint32),
        ("func_len", ctypes.c_uint32),
        ("msg_off", ctypes.c_uint32),
        ("msg_len", ctypes.c_uint32),
    ]


class CKsPlrStrSpan(ctypes.Structure):
    _fields_ = [("off", ctypes.c_uint32), ("len", ctypes.c_uint32)]


class CKsPlrSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("tables_ptr", ctypes.POINTER(CKsPlrTableHeader)),
        ("tables_len", ctypes.c_size_t),
        ("errors_ptr", ctypes.POINTER(CKsPlrErrorHeader)),
        ("errors_len", ctypes.c_size_t),
        ("regs_ptr", ctypes.POINTER(CKsPlrStrSpan)),
        ("regs_len", ctypes.c_size_t),
        ("addrs_ptr", ctypes.POINTER(ctypes.c_uint64)),
        ("addrs_len", ctypes.c_size_t),
        ("counts_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("row_mark_offs_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("row_mark_offs_len", ctypes.c_size_t),
        ("marks_ptr", ctypes.POINTER(CKsPlrMark)),
        ("marks_len", ctypes.c_size_t),
        ("arena_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("arena_len", ctypes.c_size_t),
    ]


class CKsRawDep(ctypes.Structure):
    _fields_ = [
        ("use_row", ctypes.c_uint32),
        ("def_row", ctypes.c_uint32),
        ("reg", ctypes.c_uint32),
        ("xcall", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class CKsNoDef(ctypes.Structure):
    _fields_ = [("row", ctypes.c_uint32), ("reg", ctypes.c_uint32)]


class CKsCnEx(ctypes.Structure):
    _fields_ = [("row", ctypes.c_uint32), ("reg", ctypes.c_uint32), ("side", ctypes.c_uint32)]


class CKsSuspEx(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_uint32),
        ("reg", ctypes.c_uint32),
        ("read_row", ctypes.c_uint32),
        ("confirmed", ctypes.c_uint32),
    ]


class CKsFlowSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("cn", ctypes.c_uint64),
        ("occ", ctypes.c_uint64),
        ("susp", ctypes.c_uint64),
        ("confirmed", ctypes.c_uint64),
        ("raw_deps_ptr", ctypes.POINTER(CKsRawDep)),
        ("raw_deps_len", ctypes.c_size_t),
        ("no_def_ptr", ctypes.POINTER(CKsNoDef)),
        ("no_def_len", ctypes.c_size_t),
        ("cn_ex_ptr", ctypes.POINTER(CKsCnEx)),
        ("cn_ex_len", ctypes.c_size_t),
        ("susp_ex_ptr", ctypes.POINTER(CKsSuspEx)),
        ("susp_ex_len", ctypes.c_size_t),
    ]


class CKsQueueSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("t_end", ctypes.c_int64),
        ("unsettled", ctypes.c_uint64),
        ("waits_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("waits_len", ctypes.c_size_t),
        ("costs_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("costs_len", ctypes.c_size_t),
        ("edge_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("edge_len", ctypes.c_size_t),
    ]


class CKsPrefetchCost(ctypes.Structure):
    _fields_ = [("row", ctypes.c_int64), ("val", ctypes.c_int64)]


class CKsPrefetchSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("t_end", ctypes.c_int64),
        ("unsettled", ctypes.c_uint64),
        ("waits_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("waits_len", ctypes.c_size_t),
        ("costs_ptr", ctypes.POINTER(CKsPrefetchCost)),
        ("costs_len", ctypes.c_size_t),
        ("pf_out_ptr", ctypes.POINTER(CKsPrefetchCost)),
        ("pf_out_len", ctypes.c_size_t),
        ("edge_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("edge_len", ctypes.c_size_t),
    ]


class CKsWalkPortIn(ctypes.Structure):
    _fields_ = [
        ("port", ctypes.c_uint32),
        ("reg", ctypes.c_uint32),
        ("half", ctypes.c_uint8),
        ("flagged", ctypes.c_uint8),
        ("mark", ctypes.c_uint32),
    ]


class CKsWalkRowIn(ctypes.Structure):
    _fields_ = [
        ("has_ic", ctypes.c_uint8),
        ("kind", ctypes.c_uint8),
        ("stall", ctypes.c_uint32),
        ("yld", ctypes.c_uint32),
        ("nib", ctypes.c_uint32),
        ("pred", ctypes.c_uint8),
        ("split", ctypes.c_uint8),
        ("unmeasured", ctypes.c_uint8),
        ("either", ctypes.c_uint8),
        ("ports_off", ctypes.c_uint32),
        ("ports_len", ctypes.c_uint32),
        ("unported_off", ctypes.c_uint32),
        ("unported_len", ctypes.c_uint32),
        ("late_off", ctypes.c_uint32),
        ("late_len", ctypes.c_uint32),
        ("reads_off", ctypes.c_uint32),
        ("reads_len", ctypes.c_uint32),
        ("writes_off", ctypes.c_uint32),
        ("writes_len", ctypes.c_uint32),
        ("reset", ctypes.c_uint8),
        ("reason_id", ctypes.c_int32),
        ("form_id", ctypes.c_int32),
    ]


class CKsHazardOut(ctypes.Structure):
    _fields_ = [
        ("is_maybe", ctypes.c_uint8),
        ("row", ctypes.c_uint32),
        ("reg", ctypes.c_uint32),
        ("port", ctypes.c_uint32),
        ("set_at", ctypes.c_int32),
        ("written_at", ctypes.c_int32),
    ]


class CKsWalkRefuseReason(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_uint32),
        ("reg", ctypes.c_uint32),
        ("port", ctypes.c_uint32),
        ("bank", ctypes.c_uint32),
        ("form_id", ctypes.c_int32),
    ]


class CKsWalkSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("n", ctypes.c_size_t),
        ("nb", ctypes.c_size_t),
        ("counts", ctypes.c_uint64 * 4),
        ("n_items", ctypes.c_size_t),
        ("kind_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("why_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("flags_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("unm_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("reads_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("at_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("ops_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("ops_len", ctypes.c_size_t),
        ("hset_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("q1_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("q0_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("x1_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("x0_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("gt_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("region_break_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("hazards_ptr", ctypes.POINTER(CKsHazardOut)),
        ("hazards_len", ctypes.c_size_t),
        ("refuse_reasons_ptr", ctypes.POINTER(CKsWalkRefuseReason)),
        ("refuse_reasons_len", ctypes.c_size_t),
        ("held_at_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("held_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("held_len", ctypes.c_size_t),
        ("entries_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("entries_len", ctypes.c_size_t),
        ("item_row_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("item_r1_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("item_r0_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("item_e1_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("item_e0_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("item_l1_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("item_l0_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("item_gap_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("item_positioned_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("item_positioned0_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("item_ops1_off_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("item_ops1_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("item_ops1_len", ctypes.c_size_t),
        ("item_ops0_off_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("item_ops0_ptr", ctypes.POINTER(ctypes.c_int32)),
        ("item_ops0_len", ctypes.c_size_t),
        ("live_rows_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("live_rows_len", ctypes.c_size_t),
    ]


class CKsCurveSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("len", ctypes.c_size_t),
        ("peak", ctypes.c_int64),
        ("end", ctypes.c_double),
        ("ts_ptr", ctypes.POINTER(ctypes.c_double)),
        ("act_ptr", ctypes.POINTER(ctypes.c_int64)),
    ]


class CKsScanScopeMeta(ctypes.Structure):
    _fields_ = [
        ("scope_id", ctypes.c_int64),
        ("warp_off", ctypes.c_uint32),
        ("warp_len", ctypes.c_uint32),
        ("warp_peak", ctypes.c_int64),
        ("warp_end", ctypes.c_double),
        ("cta_off", ctypes.c_uint32),
        ("cta_len", ctypes.c_uint32),
        ("cta_peak", ctypes.c_int64),
        ("cta_end", ctypes.c_double),
        ("start", ctypes.c_double),
        ("end", ctypes.c_double),
        ("n_warps", ctypes.c_uint64),
        ("n_ctas", ctypes.c_uint64),
    ]


class CKsScanStallMeta(ctypes.Structure):
    _fields_ = [
        ("scope_id", ctypes.c_int64),
        ("typ_id", ctypes.c_uint32),
        ("off", ctypes.c_uint32),
        ("len", ctypes.c_uint32),
        ("peak", ctypes.c_int64),
        ("end", ctypes.c_double),
    ]


class CKsScanSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("scopes_ptr", ctypes.POINTER(CKsScanScopeMeta)),
        ("scopes_len", ctypes.c_size_t),
        ("stalls_ptr", ctypes.POINTER(CKsScanStallMeta)),
        ("stalls_len", ctypes.c_size_t),
        ("ts_ptr", ctypes.POINTER(ctypes.c_double)),
        ("ts_len", ctypes.c_size_t),
        ("act_ptr", ctypes.POINTER(ctypes.c_int64)),
        ("act_len", ctypes.c_size_t),
    ]


class CKsWarpSelectReq(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_uint32), ("arg", ctypes.c_uint32)]


class CKsWarpSelectSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("offs_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("offs_len", ctypes.c_size_t),
        ("idx_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("idx_len", ctypes.c_size_t),
    ]


class CKsAlignPair(ctypes.Structure):
    _fields_ = [("a_idx", ctypes.c_uint32), ("b_idx", ctypes.c_uint32)]


class CKsAlignSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("pairs_ptr", ctypes.POINTER(CKsAlignPair)),
        ("pairs_len", ctypes.c_size_t),
    ]


class CKsDiffHunk(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("truncated", ctypes.c_uint8),
        ("is_head_tail", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("a0", ctypes.c_uint32),
        ("a1", ctypes.c_uint32),
        ("b0", ctypes.c_uint32),
        ("b1", ctypes.c_uint32),
        ("renamed", ctypes.c_uint32),
        ("encoding_only", ctypes.c_uint32),
        ("eq_off", ctypes.c_uint32),
        ("eq_len", ctypes.c_uint32),
        ("tail_off", ctypes.c_uint32),
        ("tail_len", ctypes.c_uint32),
    ]


class CKsEqLine(ctypes.Structure):
    _fields_ = [
        ("a_idx", ctypes.c_uint32),
        ("b_idx", ctypes.c_uint32),
        ("kind", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class CKsSassDiffSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("same", ctypes.c_uint64),
        ("renamed_only", ctypes.c_uint64),
        ("encoding_only", ctypes.c_uint64),
        ("changed", ctypes.c_uint64),
        ("added", ctypes.c_uint64),
        ("removed", ctypes.c_uint64),
        ("identical", ctypes.c_uint8),
        ("identical_modulo_regs", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 6),
        ("hunks_ptr", ctypes.POINTER(CKsDiffHunk)),
        ("hunks_len", ctypes.c_size_t),
        ("eq_lines_ptr", ctypes.POINTER(CKsEqLine)),
        ("eq_lines_len", ctypes.c_size_t),
    ]


class CKsFmtSummary(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_uint32),
        ("offs_ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("offs_len", ctypes.c_size_t),
        ("data_ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("data_len", ctypes.c_size_t),
    ]


def _configure_ks(lib: ctypes.CDLL) -> None:
    c_vp = ctypes.c_void_p
    c_vpp = ctypes.POINTER(ctypes.c_void_p)
    c_u8p = ctypes.POINTER(ctypes.c_uint8)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_u32p = ctypes.POINTER(ctypes.c_uint32)
    c_u64p = ctypes.POINTER(ctypes.c_uint64)
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_f64p = ctypes.POINTER(ctypes.c_double)
    c_sz = ctypes.c_size_t
    c_u32 = ctypes.c_uint32
    c_i64 = ctypes.c_int64

    def bind_handle(summary_name, free_name, summary_type):
        sfn = getattr(lib, summary_name)
        sfn.argtypes = (c_vp,)
        sfn.restype = ctypes.POINTER(summary_type)
        ffn = getattr(lib, free_name)
        ffn.argtypes = (c_vpp,)
        ffn.restype = None

    bind_handle("ks_plr_summary", "ks_plr_free", CKsPlrSummary)
    lib.ks_parse_plr.argtypes = (ctypes.c_char_p, c_sz, c_vpp)
    lib.ks_parse_plr.restype = None

    bind_handle("ks_flow_summary", "ks_flow_free", CKsFlowSummary)
    lib.ks_compute_flow.argtypes = (
        c_sz, c_sz, c_sz,
        c_u32p, c_u32p, c_u32p,
        c_u32p, c_u32p, c_sz,
        c_u32p, c_u32p, c_sz,
        c_u32p, c_u32p, c_sz,
        c_u8p, c_u8p, c_u8p,
        c_u32p, c_u32p, c_u8p, c_sz,
        c_u32, c_u32, c_vpp,
    )
    lib.ks_compute_flow.restype = None

    lib.ks_flow_arrays_json_len.argtypes = (
        c_sz, c_sz, c_u32p,
        c_u32p, c_u32p, c_u8p, c_sz,
        c_u32p, c_u8p, c_u32p,
        ctypes.POINTER(CKsRawDep), c_sz,
        c_u32p, c_sz,
        c_u64p, c_u64p,
    )
    lib.ks_flow_arrays_json_len.restype = ctypes.c_int

    bind_handle("ks_bank_queue_summary", "ks_bank_queue_free", CKsQueueSummary)
    lib.ks_bank_queue_region.argtypes = (
        c_i64p, c_i64p, c_u8p, c_sz, c_sz, c_sz, c_i64, c_sz, c_i64, c_vpp,
    )
    lib.ks_bank_queue_region.restype = None

    bind_handle("ks_bank_prefetch_summary", "ks_bank_prefetch_free", CKsPrefetchSummary)
    lib.ks_bank_prefetch_region.argtypes = (
        c_i64p, c_u8p, c_i64p, c_i64p, c_i64p, c_u8p, c_u8p,
        c_sz, c_sz, c_i64, c_i64, c_i64, c_sz, c_u32, c_u32, c_u32, c_i64, c_vpp,
    )
    lib.ks_bank_prefetch_region.restype = None

    bind_handle("ks_bank_walk_summary", "ks_bank_walk_free", CKsWalkSummary)
    lib.ks_bank_walk_rows.argtypes = (
        ctypes.POINTER(CKsWalkRowIn), c_sz,
        ctypes.POINTER(CKsWalkPortIn), c_sz,
        c_u32p, c_u32p, c_sz,
        c_u32p, c_sz,
        c_u32p, c_sz,
        c_u32p, c_sz,
        c_sz, c_i64, c_i64, c_i64, c_i64, c_u32, c_vpp,
    )
    lib.ks_bank_walk_rows.restype = None

    bind_handle("ks_ktime_curve_summary", "ks_ktime_curve_free", CKsCurveSummary)
    lib.ks_ktime_step_curve.argtypes = (c_f64p, c_i8p, c_sz, c_vpp)
    lib.ks_ktime_step_curve.restype = None

    bind_handle("ks_ktime_scan_summary", "ks_ktime_scan_free", CKsScanSummary)
    lib.ks_ktime_scan.argtypes = (
        c_f64p, c_f64p, c_i64p, c_i64p, c_sz,
        c_u32p, c_u32p, c_f64p, c_f64p, c_sz,
        c_u32, c_u32, c_vpp,
    )
    lib.ks_ktime_scan.restype = None

    lib.ks_ktime_median.argtypes = (c_f64p, c_sz, c_f64p)
    lib.ks_ktime_median.restype = ctypes.c_int

    bind_handle("ks_ktime_warp_select_summary", "ks_ktime_warp_select_free", CKsWarpSelectSummary)
    lib.ks_ktime_warp_select.argtypes = (
        c_f64p, c_u8p, c_f64p, c_u8p, c_f64p, c_u8p, c_sz,
        ctypes.POINTER(CKsWarpSelectReq), c_sz, c_vpp,
    )
    lib.ks_ktime_warp_select.restype = None

    bind_handle("ks_align_summary", "ks_align_free", CKsAlignSummary)
    lib.ks_align_rows.argtypes = (
        ctypes.c_char_p, c_sz, c_u32p, c_sz,
        ctypes.c_char_p, c_sz, c_u32p, c_sz,
        c_u32, c_vpp,
    )
    lib.ks_align_rows.restype = None

    bind_handle("ks_sass_diff_summary", "ks_sass_diff_free", CKsSassDiffSummary)
    lib.ks_sass_diff.argtypes = (
        ctypes.c_char_p, c_sz, c_u32p, c_u64p, c_u64p, c_u8p, c_sz,
        ctypes.c_char_p, c_sz, c_u32p, c_u64p, c_u64p, c_u8p, c_sz,
        c_sz, c_sz, c_vpp,
    )
    lib.ks_sass_diff.restype = None

    bind_handle("ks_fmt_summary", "ks_fmt_free", CKsFmtSummary)
    lib.ks_format_lanes.argtypes = (c_u32p, c_sz, c_u32, c_vpp)
    lib.ks_format_lanes.restype = None


def library() -> ctypes.CDLL:
    """Return the validated ``libtracedec`` CDLL with all ``ks_*`` signatures bound."""
    key = (os.environ.get("KSCOPE_FAST_NATIVE_LIB") or "", os.environ.get("SASSTRACE_NATIVE_LIB") or "")
    ready = _READY.get(key)
    if ready is not None:
        return ready
    override = (os.environ.get("KSCOPE_FAST_NATIVE_LIB") or "").strip()
    if override:
        path = os.path.abspath(override)
        with _LOAD_LOCK:
            lib = _LIBS.get(path)
            if lib is None:
                _MAPPED.add(path)
                lib, why = open_native_path(path)
                if lib is not None:
                    _LIBS[path] = lib
        if lib is None:
            restart = " and then restart the process" if path in _MAPPED else ""
            raise LibraryError(
                f"KSCOPE_FAST_NATIVE_LIB={override!r} refused: {why}"
                + (f"; replace it{restart}" if restart else "")
            )
    else:
        try:
            lib = native_library()
        except LibraryError as e:
            # its text names SASSTRACE_NATIVE=0, which turns off only the trace decoder's twins, not these paths
            raise LibraryError(f"{e}; KernelScope's other native paths turn off with KSCOPE_FAST_NATIVE=0") from None
    lid = id(lib)
    if lid not in _CONFIGURED:
        with _LOAD_LOCK:
            if lid not in _CONFIGURED:
                _configure_ks(lib)
                _CONFIGURED.add(lid)
    # a relative override names another file after a chdir, so only an absolute or unset one is kept
    if all(not v or os.path.isabs(v) for v in (override, key[1])):
        _READY[key] = lib
    return lib


class Handle:
    """RAII handle for any ``ks_*`` heap result freed via ``free_fn(&ptr)``."""

    __slots__ = ("_free_fn", "ptr", "ref")

    def __init__(self, free_fn):
        self._free_fn = free_fn
        self.ptr = ctypes.c_void_p()
        self.ref = ctypes.byref(self.ptr)

    def free(self) -> None:
        self._free_fn(self.ref)

    __del__ = free


class _Outcome:
    __slots__ = ("value", "error")

    def __init__(self, value=None, error: Optional[BaseException] = None):
        self.value = value
        self.error = error

    @classmethod
    def of(cls, fn: Callable[[], T]) -> "_Outcome":
        try:
            return cls(value=fn())
        except LibraryError:
            raise
        except Exception as e:  # noqa: BLE001
            return cls(error=e)

    def result(self):
        if self.error is not None:
            raise self.error
        return self.value

    def differs(self, other: "_Outcome", differ: Callable) -> Optional[str]:
        a, b = self.error, other.error
        if a is None and b is None:
            return differ(self.value, other.value)
        if a is None or b is None:
            return (
                f"Python {'raised ' + repr(a) if a else 'returned'}, "
                f"native {'raised ' + repr(b) if b else 'returned'}"
            )
        if (type(a), str(a)) != (type(b), str(b)):
            return f"Python raised {a!r}, native raised {b!r}"
        return None


def run(
    op: str,
    python: Callable[[], T],
    native: Callable[[], T],
    differ: Callable[[T, T], Optional[str]],
) -> T:
    """Execute ``op`` according to ``KSCOPE_FAST_NATIVE`` (1 | 0 | shadow | shadow-strict)."""
    m = mode()
    if m == "0":
        return python()
    if m == "1":
        return native()
    py_out, nat_out = _Outcome.of(python), _Outcome.of(native)
    why = py_out.differs(nat_out, differ)
    if why is not None:
        if m == "shadow-strict":
            raise AssertionError(
                f"KSCOPE_FAST_NATIVE=shadow-strict: {op}: native result differs from Python: {why}"
            )
        _LOG.warning("kscope native shadow: %s: native result differs from Python: %s", op, why)
    return nat_out.result()
