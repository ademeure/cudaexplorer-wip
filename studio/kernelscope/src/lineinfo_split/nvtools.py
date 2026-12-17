"""Compile CUDA and parse PTX or cached nvdisasm records on the host.

Provider selection, argv and cancellation remain explicit. nvdisasm runs through the one door,
rsi_core.nvdisasm: its store, process memo and single-flight serve every pass, and it reads the
descriptor it hashed. Malformed records refuse.

The code lives in five modules, and this one re-exports every name the other four define, so
``nvtools.<name>`` and ``from .nvtools import <name>`` work as before:

- nvtools_compile.py: compiling on the host (:func:`compile_cubin`, :func:`compile_ptx`), the toolchain's
  paths and environment, the scratch directories, the ptxas step, the inline PTX line edit and NVRTC;
- nvtools_deps.py: a compile's dependencies (:func:`scan_dependencies`), the arch's feature macros, the
  reading of a failed compile's stderr and cuobjdump's resource usage;
- nvtools_disasm.py: every nvdisasm pass through the door (:func:`nvdisasm_raw`, :func:`disasm`), its
  bounds, the derived and rendered listings, and the memo of parsed -gi listings;
- nvtools_parse.py: the nvdisasm and PTX parsers and their records (:class:`Insn`, :class:`PtxInsn`);
- this module: the seed of $NVDISASM when it is imported, the record of ptxas's output in kerneltools'
  verdict store (_record_compiled) and the look-up of kerneltools.sassedit (_sassedit), since
  tests/test_no_bypass.py allows those reaches in this file only, and the refusals a bounded pass keeps on
  disk (refusal_key, refused_before, remember_refusal), because tests patch open and time here for them.

Tests patch names here. So the other modules read each name a test patches, and each name this module
keeps, through their own ``_nv()``, which looks this module up when the code runs, and a patch here
reaches the code there. A new test that patches a name here needs the same for each use of that name, or
it should patch the module that reads the name. The imports below that this module's own code does not
use are re-exported too, because callers and tests reach them through it.
"""
from __future__ import annotations

from . import libraries  # noqa: F401 - re-exported
from . import library_sources  # noqa: F401 - re-exported
from . import operation_budget as budget_clock  # noqa: F401 - re-exported
from . import twin_listing  # noqa: F401 - re-exported

import collections  # noqa: F401 - re-exported
import concurrent.futures as _cf  # noqa: F401 - re-exported
import contextlib  # noqa: F401 - re-exported
import contextvars  # noqa: F401 - re-exported
import hashlib
import json
import os
import time
import re  # noqa: F401 - re-exported
import shlex  # noqa: F401 - re-exported
import shutil  # noqa: F401 - re-exported
import sys
import stat  # noqa: F401 - re-exported
import subprocess  # noqa: F401 - re-exported
import tempfile  # noqa: F401 - re-exported
import threading  # noqa: F401 - re-exported
from dataclasses import dataclass  # noqa: F401 - re-exported
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple  # noqa: F401 - re-exported

from rsi_core import cudaparsers_native as _cp_native  # noqa: F401 - re-exported
from rsi_core import forksafe  # noqa: F401 - re-exported
from rsi_core import io as _rio
from rsi_core import nvdisasm as _nvd
from rsi_core import nvinfo_notes  # noqa: F401 - re-exported
from rsi_core import toolkit
from rsi_core.elf_sections import sections as elf_sections  # noqa: F401 - re-exported
from rsi_core.proc import data_capped_argv, descendants, tool_env  # noqa: F401 - re-exported

from . import box_level, depscache, stages, toolbox  # noqa: F401 - re-exported
from .nvtools_parse import (  # noqa: F401 - re-exported: nvtools is the seam callers and tests use
    DisasmError, DisasmParseError, Insn, PtxInsn, _FILE_LINE_RE, _HEX_ONLY_RE, _HEX_TAIL_RE, _INSN_PREFIX,
    _LOCAL_LABEL_RE, _NVDISASM_ANNOT_RE, _NVINFO_ATTR_ROW, _NVINFO_NOTES, _PTX_FILE_RE,
    _PTX_LABEL_RE, _PTX_LOC_RE, _SASS_LABEL_RE, _insns_of, _note_labels_py, _parse_disasm_native,
    _parse_disasm_py, by_function, functions, note_labels, parse_disasm, parse_ptx, ptx_file_tables,
)
from .nvtools_compile import (  # noqa: F401 - re-exported: nvtools is the seam callers and tests use
    CUDA_BIN, FRONT_END_VERIFIED_RELEASES, GCC_NO_QUOTED_LINE, HEADER_SEARCH, NO_QUOTED_LINE, NVCC_ENV_FLAGS,
    NVCC_SCRATCH_PREFIX, SCRATCH_DEPTH, SCRATCH_PREFIXES, SHELL_LIVE, header_value_problem, nvcc_argv_refusal,
    shell_live_path, split_search_lists, _ANY_INCLUDE, _ASM_READ_MAX, _ASM_SCAN_FILES,
    _FLAGS_FROM_FILES, _FORCED_INCLUDE, _FrontEndWatch, _INCLUDE, _NVCC_RELEASE, _NVRTC_RELEASE_SEEN,
    _NVRTC_RELEASE_TTL, _PAST_FRONT_END, _PTXAS_STEP, _PTXAS_STEP_LOCK, _RELEASES, _SHOWS_NVCC_STEPS,
    _TOOLS_RELEASE, _WRAPS_NEXT, _asm_reader, _asm_roots, _compile_cubin_host, _compile_cubin_lined,
    _compile_cubin_nvrtc, _define_values, _device_debug, _keeps_nvvm_asm_lines, _lined_asm_ptx,
    _lined_ptx, _never, _nvcc_own_flags, _nvrtc_attempt, _nvrtc_builds, _nvrtc_lined, _nvrtc_ptxas,
    _nvrtc_ptxas_options, _nvrtc_ptxas_plan, _nvrtc_release_matches, _out_err, _past_front_end,
    _project_has_asm, _ptxas_step, _read_project_file, _record_nvcc_tool_times, _release_line, _reopen_dir,
    _repo_tool_env, _run_group_cancellable, _run_group_in, _run_tool, _stopped, _takes_two_steps,
    _tool_env, _without_keep_and_time, applied_flags, can_retain_ptx, can_watch_front_end, compile_cubin,
    compile_parse_ptx, compile_ptx, compile_status, empty_dir, env_flags, have_toolchain, host_argv,
    line_ptx_file, nvcc_release, ptx_argv, scratch_dir, server_flags, tool_path,
)
from .nvtools_deps import (  # noqa: F401 - re-exported: nvtools is the seam callers and tests use
    DEP_TARGET, STDERR_HEAD, STDERR_KEEP, VERBOSE_MARK, _ARCH_FLAGS, _ARCH_FLOOR, _ARCH_LACKS,
    _ARCH_MISSING_CAP, _CLIPPED, _DEP_FLAGS, _DEP_VALUED, _DIAG_LINE, _ERROR_LINE, _FEATURE_DEFINES, _LOC,
    _PASS_ON, _RESOURCE, _RESOURCE_KEYS, _SOURCE_DIAG, _TMPXFT, _TOOL_DIED, _gcc_rule_names, _nvcc_rule_names,
    _probe_feature_defines, arch_feature_defines, arch_refusal, clip_stderr, compile_error_summary, dep_argv,
    dependency_spellings, device_dependencies, failed_on_the_source, located_diagnostics, parse_dep_rule,
    resource_usage, scan_dependencies, split_verbose, without_dependency_flags,
)
from .nvtools_disasm import (  # noqa: F401 - re-exported: nvtools is the seam callers and tests use
    ALLOC_FAILED_RE, DOOR_WHY, GI_MELT_WORDS, ListingCache, PLR_FLAGS, TWIN_CHECK_THREAD,
    TIMEOUT_ENV, VARIANT_ENV, variant_listing_on,
    VCAP_ENV, _ADMISSION_WAIT_S, _CTRL_PASSES, _DERIVED, _DERIVED_LOCK, _DERIVED_MAX_BYTES,
    _DERIVE_MAX_CUBIN_BYTES, _FILE_ROW_PATH, _FROM_GI_HEX, _GI_HEX, _HEX_COMMENT_ONLY_RE, _HEX_COMMENT_TAIL_RE,
    _LINE_ROW, _OpKept, _PARSED, _PARSED_CACHE, _PARSED_FLIGHT, _PARSED_LOCK, _PARSED_MAX_ROWS, _PLAIN_OF_HEX,
    _PLAIN_OF_INLINE, _PROCESS, _TIGHTER, _TWIN_CHECKS, _TIMEOUT_BASE_S, _TIMEOUT_S_PER_MIB, _TWINS, _TWINS_LOCK,
    _TWINS_MAX, _VCAP_MB_FLOOR, _VCAP_MB_MAX, _VCAP_RAM_SHARE, _ask_of, _bound_words, _count_run,
    _counterpart, _ctrl_maker, _ctrl_rendered, _derive_listing_py, _derived_get, _derived_key,
    _derived_put, _derived_table, _from_inline, _from_stored, _held_gi_hex, _join_flight, _judge,
    _memory_breach, _note_pass, _op_stopped, _open_regular, _oracle_tag, _parsed_listing, _parsed_state,
    _read_regular, _regular_bytes, _rendered_from_original, _rendered_from_split, _row_copy, _scope,
    _stamp, _stop_if_stopped, _strip_hex, _twin_table, bounded_pass, code_twins,
    content_and_stamp, declare_twins, derive_listing, disasm, disasm_flags, has_line_table, line_table_paths,
    lists_clean, may_have_twin, nvdisasm_bounds, nvdisasm_raw, nvdisasm_timeout_s, nvdisasm_vcap_mb,
    plain_of_inline, prefetch_disasm, renders_split, same_file, text_sections, tighter_bounds, warm_disasm,
    warm_original_listing, provisional_twin_listings, settle_twin_listings, start_twin_checks,
    owned_twin_checks,
)


# $CUDA_BIN only seeds $NVDISASM when that is unset: the door resolves the one nvdisasm every
# unit in this process runs (kernelbox's edits and these passes read the same binary)
try:
    _seed = tool_path("nvdisasm") if os.environ.get("CUDA_BIN") and not os.environ.get("NVDISASM") else None
except ValueError:      # a refused epoch root: the door refuses later, by name
    _seed = None
if _seed and _seed != "nvdisasm":
    os.environ["NVDISASM"] = _seed
# Otherwise an oracle install the door resolves seeds it, so the engines this process starts (the
# Rust `sass` tools fall back to PATH's nvdisasm) run the oracle the door runs, even once
# /usr/local/cuda points at a newer toolkit. A test's fake on PATH is no CUDA install and seeds nothing.
if not os.environ.get("NVDISASM"):
    try:
        _oracle = _nvd.path()
    except _nvd.Unavailable:
        _oracle = None
    if _oracle and toolkit.oracle_tool("nvdisasm") == _oracle:
        os.environ["NVDISASM"] = _oracle


def _record_compiled(data: bytes, arch: str, compiler: str = "nvcc") -> None:
    """Record ptxas's own output as verified in the verdict store (kerneltools.sassedit
    record_compiled); without kerneltools every cubin reads unverified."""
    try:
        import kerneltools.sassedit as se
    except ImportError:
        return
    try:
        se.record_compiled(data, arch=arch, compiler=compiler)
    except OSError:
        pass


# A pass that hit its bound on some bytes hits it again (CUDA 13.4's -gi grows without bound on
# a SASS-patched cubin's rewritten line table), so a refusal is kept on disk, where the next
# worker and process see it: one small file per (nvdisasm, input, flags, bounds), for good after
# a memory bound, for a while after a time bound (it may have been the box's load).
_REFUSAL_TIME_TTL_S = 600.0


def refusal_key(data_sha256: str, flags: Tuple[str, ...], vcap_mb: int,
                limit_s: float) -> Optional[str]:
    """Where a refusal of this pass is kept: named by the nvdisasm that runs it (read before the
    pass, so a binary replaced meanwhile never takes another's refusal), the input and the exact
    bounds. None when refusals are not kept."""
    where = os.environ.get("KSCOPE_NVDISASM_REFUSALS", "").strip()
    if where == "0":
        return None
    from rsi_core import serve_mode
    if serve_mode.owned_memos():
        where = serve_mode.session_memo_dir("nvdisasm-refused")
    if not where:
        root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
        where = os.path.join(root, "kernelscope", "nvdisasm_refused")
    try:
        tag = _nvd.identity().tag
    except Exception:  # noqa: BLE001 - the pass itself will say what is wrong
        return None
    key = hashlib.sha256(json.dumps([tag, data_sha256, list(flags), int(vcap_mb),
                                     repr(float(limit_s))]).encode()).hexdigest()[:40]
    return os.path.join(where, key)


def refused_before(key: Optional[str]) -> Optional[str]:
    """The bound ("memory" or "time") the pass at ``key`` hit before, while that answer stands,
    else None; a record it cannot read is no record."""
    if key is None:
        return None
    try:
        with open(key) as f:
            rec = json.load(f)
        bound = rec.get("bound")
        if bound == "memory":
            return bound
        if bound == "time" and time.time() - float(rec["t"]) < _REFUSAL_TIME_TTL_S:
            return bound
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def remember_refusal(key: Optional[str], bound: Optional[str]) -> None:
    """Keep a bound the pass at ``key`` hit (advisory: a failure to write it costs the next pass
    only)."""
    if key is None or bound not in ("memory", "time"):
        return
    try:
        _rio.atomic_write_json(key, {"bound": bound, "t": time.time()}, fsync=False, mkdir=True)
    except OSError:
        pass


def _sassedit():
    """kerneltools.sassedit, or None where no oracle gate can have run in this process, since the
    gate imports ctrl_delta: nothing is then rendered, and nothing is imported for a rendering."""
    se = sys.modules.get("kerneltools.sassedit")
    # a package still importing has no gate_ran yet, and no gate has run through it
    gate_ran = getattr(se, "gate_ran", None)
    return se if gate_ran is not None and gate_ran() else None
