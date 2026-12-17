"""Build artifact@1 from a source: the split, its identity proof, and each function's views.
Phase A (build_artifact_unsplit) is the unverified source-as-written view; phase B (build_artifact)
may adopt its compiled original only after re-reading every input.  A PTX reader started on the
shadow tree is owned by the build until it is proven stopped (ptxjob.py)."""
from __future__ import annotations

import concurrent.futures as _cf
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import json
import os
import pickle
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from typing import Dict, List, Optional

from rsi_core.mathmode import with_default_math
from rsi_core import forksafe, identity, io as _rio, plain_pickle
from rsi_core import serve_mode

from . import code_identity, items as _items, library_sources, nvrtc_preview, nvtools, product_cache, regmap
from . import sassflow, toolbox
from . import source_text
from . import stages as _stages
from . import verify
from .pipeline_rows import (
    _attribution_note, _attribution_stats, _collect_library_files, _insns_json, _latency_calibration,
    _latency_json, _ptx_insns_json, _resolve_inline_project, _validated_trace_for, build_line_src,
    depth_mark, drop_library_frames,
    build_line_to_part, crosscheck_line_map, extend_multiline_parts, mark_plain, orig_logical_to_phys_maps,
    mark_unplaceable, project_file_label, project_path_index, quick_counts, quick_rows, split_lines_of,
    unplaceable_bases, unplaceable_note)
from .proof_link import original_ptx
from .ptxjob import _PtxReader
from .splitter import split_reverted_record as _split_reverted_record
from .verify import _check_cancel, shadow_include_flags, split_tree_verified


def __getattr__(name: str):
    # pipeline.<name> still finds the row builders and the PTX job (serve kills orphans through it)
    for mod in () if name.startswith("__") else ("pipeline_rows", "ptxjob"):
        found = vars(importlib.import_module("." + mod, __package__))
        if name in found:
            return found[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_PRODUCT_MEMO: "OrderedDict[tuple, bytes]" = forksafe.fresh(OrderedDict())
_PRODUCT_MEMO_LOCK = forksafe.fresh(threading.Lock())
_PRODUCT_EPOCH = 0
_PRODUCT_MEMO_BYTES = int(os.environ.get("KSCOPE_FN_PRODUCT_MEMO_MB", "96")) * 1024 * 1024
# under $XDG_CACHE_HOME like the serve's other caches, so a private serve with a cache of its own
# does not share live's memo (and its sweeps); an override names a directory of the memo's own,
# because a sweep deletes whatever else its directory holds
_PRODUCT_DIR = os.environ.get("KSCOPE_FN_PRODUCT_MEMO_DIR") or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"),
    "kernelscope", "prodmemo")
_PRODUCT_DISK_BYTES = int(os.environ.get("KSCOPE_FN_PRODUCT_MEMO_DISK_MB", "512")) * 1024 * 1024


def _product_decoder() -> str:
    """The nvdisasm the products' rows come from, by its bytes (rsi_core.nvdisasm's tag): a key
    names the tool its inputs were decoded by."""
    from rsi_core import nvdisasm as _nvd
    try:
        return _nvd.identity().tag
    except _nvd.Unavailable:
        return "no nvdisasm"


#: a kernel's own directory of the memo, inside its ``.products`` beside ``clang-pch`` and
#: ``sass-pipe``, because a sweep takes the whole tree it is given
_PRODUCT_SUBDIR = "prodmemo"
#: what the memo kept directly in ``.products`` before 11-04: its entries, its trim's stamp and lock,
#: and its code maps (no other tier records code at ``.products``)
_PRODUCT_OLD_LAYOUT = re.compile(r"[0-9a-f]{40}\.pkl|\.trimmed|\.trim\.lock")
_PRODUCT_OLD_CODE = "_code"
#: how often a put may start a sweep of its directory (rsi_core.identity.sweep, in a process of its
#: own), so the directory may overrun _PRODUCT_DISK_BYTES by what is put in between
_PRODUCT_SWEEP_EVERY_S = 3600.0


def _product_dir() -> Optional[str]:
    """The memo's directory: _PRODUCT_DIR outside a serve op, its kernel's
    ``.products/prodmemo`` inside one, and None for an op with no kernel of its own or a
    planted link there, which is refused, never followed."""
    owner = product_cache.current()
    if owner is None:
        return _PRODUCT_DIR
    if owner.directory is None:
        return None
    directory = os.path.join(owner.directory, _PRODUCT_SUBDIR)
    return None if os.path.islink(directory) else directory


#: an entry's first line, "<format> <sha256 of the key> <code>", which a read checks before it
#: decodes anything; the value's pickle follows. An entry of another format is a miss and is dropped.
_PRODUCT_FORMAT = "kscope-prodmemo@2"


def _product_digest(key: tuple) -> str:
    return hashlib.sha256(repr(key).encode()).hexdigest()


def _product_path(key: tuple) -> Optional[str]:
    directory = _product_dir()
    if directory is None:
        return None
    return os.path.join(directory, _product_digest(key)[:40] + ".pkl")


def _product_disk_get(key: tuple) -> Optional[bytes]:
    """The blob kept under ``key`` while the code that made it is the code this process runs
    (code_identity.holds); an entry another code made is a miss and stays for that code."""
    if _PRODUCT_DISK_BYTES <= 0 or serve_mode.keep_nothing():
        return None
    path = _product_path(key)
    if path is None:
        return None
    directory = os.path.dirname(path)
    try:
        with open(path, "rb") as fh:
            opened = os.fstat(fh.fileno())
            head, _, blob = fh.read().partition(b"\n")
        form, digest, code = head.decode().split(" ")
        if form != _PRODUCT_FORMAT or digest != _product_digest(key):
            raise ValueError("another format or key")
    except FileNotFoundError:
        return None
    except Exception:
        with contextlib.suppress(OSError, UnboundLocalError):
            if os.stat(path).st_ino == opened.st_ino:
                os.unlink(path)
        return None
    if not code_identity.holds(directory, code):
        return None
    identity.mark_used(path)
    return blob


def _product_disk_put(key: tuple, blob: bytes) -> None:
    if _PRODUCT_DISK_BYTES <= 0 or serve_mode.keep_nothing():
        return
    path = _product_path(key)
    if path is None:
        return
    directory = os.path.dirname(path)
    try:
        made = not os.path.isdir(directory)
        os.makedirs(directory, exist_ok=True)
        # the code that computed the blob; unknown code (a module edited under this process)
        # keeps nothing on disk
        code = code_identity.record(directory)
        if code is None:
            return
        # a derived entry on every put: no fsync, and 0600 as the cache always wrote them
        with _rio.atomic_open(path, fsync=False, create_mode=0o600) as fh:
            fh.write(f"{_PRODUCT_FORMAT} {_product_digest(key)} {code}\n".encode() + blob)
        if (identity.sweep(directory, max_bytes=_PRODUCT_DISK_BYTES, every_s=_PRODUCT_SWEEP_EVERY_S)
                or made) and product_cache.current() is not None:
            _drop_old_layout(os.path.dirname(directory))
    except Exception:
        pass


def _drop_old_layout(products: str) -> None:
    """Delete what the memo kept directly in a kernel's ``.products`` before it moved to
    ``prodmemo``, when that is made and with each sweep of it (at most hourly, so an older serve
    still writing there during a release is caught too), because no sweep reaches it there and it still counts
    against the kernel's space."""
    with contextlib.suppress(OSError), os.scandir(products) as it:
        for e in it:
            if _PRODUCT_OLD_LAYOUT.fullmatch(e.name) and e.is_file(follow_symlinks=False):
                with contextlib.suppress(OSError):
                    os.unlink(e.path)
            elif e.name == _PRODUCT_OLD_CODE and e.is_dir(follow_symlinks=False):
                shutil.rmtree(e.path, ignore_errors=True)


def _product_memo_put(key: tuple, blob: bytes, epoch=None) -> bool:
    if len(blob) > _PRODUCT_MEMO_BYTES:
        return False
    memo = serve_mode.memo("pipeline.products", _PRODUCT_MEMO)
    key = product_cache.memory_key(key)
    if memo is None or key is None:
        return False
    with _PRODUCT_MEMO_LOCK:
        if epoch is not None and epoch != _PRODUCT_EPOCH:
            return False
        memo[key] = blob
        memo.move_to_end(key)
        total = sum(len(b) for b in memo.values())
        while total > _PRODUCT_MEMO_BYTES and memo:
            _, dropped = memo.popitem(last=False)
            total -= len(dropped)
    return True


def _product_pair(key: Optional[tuple]):
    """The kept ``(value, notes)`` of ``key``, or None: a file of any other shape under a valid
    header is a miss, never an unpacking error in the build that reads it."""
    hit = _product_get(key)
    return hit if isinstance(hit, tuple) and len(hit) == 2 else None


def _product_get(key: Optional[tuple]):
    if key is None or os.environ.get("KSCOPE_FN_PRODUCT_MEMO", "1") == "0":
        return None
    memo = serve_mode.memo("pipeline.products", _PRODUCT_MEMO)
    memory_key = product_cache.memory_key(key)
    with _PRODUCT_MEMO_LOCK:
        epoch = _PRODUCT_EPOCH
        blob = memo.get(memory_key) if memo is not None and memory_key is not None else None
        if blob is not None:
            memo.move_to_end(memory_key)
    if blob is None:
        blob = _product_disk_get(key)
        if blob is None:
            return None
        _product_memo_put(key, blob, epoch)
    try:
        # flow and latency are plain data, so a blob that names any class is refused unmade
        return plain_pickle.loads(blob)
    except Exception:
        with _PRODUCT_MEMO_LOCK:
            if memo is not None:
                memo.pop(memory_key, None)
        if not serve_mode.keep_nothing():
            with contextlib.suppress(OSError):
                path = _product_path(key)
                if path is not None:
                    os.unlink(path)
        return None


def _product_put(key: Optional[tuple], value, epoch=None) -> None:
    if key is None or os.environ.get("KSCOPE_FN_PRODUCT_MEMO", "1") == "0":
        return
    try:
        blob = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return
    if _product_memo_put(key, blob, epoch):
        _product_disk_put(key, blob)


def _flow_cached(code_key: Optional[str], fn: str, split_ins, plr_table, plr_error):
    with _PRODUCT_MEMO_LOCK:
        epoch = _PRODUCT_EPOCH
    key = ("flow", _product_decoder(), code_key, fn) if code_key else None
    if (hit := _product_pair(key)) is not None:
        return hit
    flow, notes = sassflow.compute_flow(split_ins, plr_table, plr_error, func=fn)
    if flow is not None:
        _product_put(key, (flow, notes), epoch)
    return flow, notes


def _latency_cached(code_key: Optional[str], fn: str, split_json, flow,
                    ftrace, parts, arch, calibration=None, verbatim: bool = False,
                    main_file: Optional[str] = None):
    with _PRODUCT_MEMO_LOCK:
        epoch = _PRODUCT_EPOCH
    if flow is None:
        return None, ["no static timing, because this function has no flow (the sassflow note "
                      "says why)"]
    from rsi_core.distribution import advanced_refusal
    if why := advanced_refusal(arch):
        return None, ["no static timing. " + why]
    calibration = calibration or _latency_calibration(arch)
    key = (("latency", _product_decoder(), code_key, fn, arch, calibration.fingerprint)
           if code_key and ftrace is None else None)
    if (hit := _product_pair(key)) is not None:
        return hit
    lat, notes = _latency_json(split_json, flow, trace=ftrace, parts=parts,
                               arch=arch, calibration=calibration, verbatim=verbatim,
                               main_file=main_file)
    if key is not None and lat is not None:
        _product_put(key, (lat, notes), epoch)
    return lat, notes


# the -g pass the source paths read, served from the split's -gi -hex listing (from_inline)
# every frame of the split's -gi listing, which the artifact runs anyway
_SOURCE_PATH_FLAGS = nvtools.disasm_flags(encodings=True, inline_info=True)


def _artifact_disasm_jobs(oc: str, sc: str, twins: bool = False, split_rendered: bool = False):
    if twins:
        # two runs: the original's listings are rendered from the split's -gi listing, and the
        # split's liveness pass is the original's (nvtools.declare_twins). When the door already
        # holds the original's -gi listing (nvtools.renders_split), the split's listings are
        # rendered from it, and only the liveness pass is left to start.
        jobs = [(sc, nvtools.disasm_flags(encodings=True, inline_info=True)),
                (oc, nvtools.PLR_FLAGS)]
        return jobs[1:] if split_rendered else jobs
    # three runs: each side's -g records and the source paths come from that side's -gi listing
    return [(oc, nvtools.disasm_flags(inline_info=True)),
            (sc, nvtools.disasm_flags(encodings=True, inline_info=True)), (sc, nvtools.PLR_FLAGS)]


ADOPT_NOTE_PREFIX = "phase B, original side of the identity proof: "

# every pass a build may start before the view asks, on each side; the verify wave keeps those its
# pair needs, by whether they are twins (verify._wave_jobs)
_ARTIFACT_PREFETCH = {side: list(dict.fromkeys(fl for twins in (False, True)
                                               for c, fl in _artifact_disasm_jobs("o", "s", twins)
                                               if c == side[0]))
                      for side in ("orig", "split")}


def _disassemble_pair(oc: str, sc: str, file_key=None, cancel=None):
    same = os.path.realpath(oc) == os.path.realpath(sc)
    twins = not same and nvtools.declare_twins(oc, sc)
    with toolbox.op_cancel(cancel):             # a twin check renders_split starts stops with the build
        jobs = _artifact_disasm_jobs(oc, sc, twins, twins and nvtools.renders_split(oc))
    if same:
        jobs = [j for j in jobs if j[1] != nvtools.disasm_flags(inline_info=True)]
    liveness = None
    # The passes on threads of their own stop at the build's cancel (toolbox.op_cancel), and this
    # thread checks it before it reads their listings, which it would otherwise run again from the
    # start, one after another (2.39 s and 5 runs after a
    # cancel at 0.3 s). Its own reads never take the cancel, so a killed listing never fails the
    # build as nvdisasm's failure.
    with _stages.span(_stages.DISASM), toolbox.op_cancel(cancel):
        if len(jobs) == 1:
            # the liveness pass alone (the split's listings are rendered): it runs beside the parses
            # below, and its reader joins it in the door. Carried, so a build's phase B, which runs
            # after its op, lists its own cubin with its own op's tool roots
            liveness = threading.Thread(target=toolbox.carry_op(nvtools.warm_disasm), args=jobs[0],
                                        daemon=True, name="lis-liveness")
            liveness.start()
        else:
            nvtools.prefetch_disasm(jobs)
        try:
            _check_cancel(toolbox.op_cancelled, "its disassembly")
            srows = nvtools.disasm(sc, include_labels=True, encodings=True, inline_info=True,
                                   file_key=file_key)
            if same:
                obf = nvtools.by_function([dataclasses.replace(r, ic=None) for r in srows])
            else:
                obf = nvtools.by_function(nvtools.disasm(oc, include_labels=True, inline_info=True,
                                                         file_key=file_key))
            sbf = nvtools.by_function(srows)
            if liveness is not None:
                liveness.join()             # its listing is the one disasm_plr reads next
            _check_cancel(toolbox.op_cancelled, "its liveness tables")
            plr_tables, plr_errors = sassflow.disasm_plr(sc)
            path_map = _sass_source_paths(sc)
        finally:
            if liveness is not None:            # still running only on an error path
                # The pass writes the kernel's own store (rsi_core.nvdisasm.session_tree_store), so it
                # ends inside the build, as prefetch_disasm's passes do: a thread that started late, or
                # was still writing when its reader took the listing, wrote that store after the build
                # had returned, and after the kernel's delete would make the store again.
                liveness.join()
    return obf, sbf, plr_tables, plr_errors, path_map


def _project_first_bases(sbf: Dict[str, list], obf: Dict[str, list], project_bases: set, path_map: dict,
                         project_paths, *, ambiguous_bases=frozenset(), lineinfo_mode: str = "project-first",
                         lineinfo_files: Optional[List[str]] = None, notes: Optional[List[str]] = None,
                         detail: bool = True) -> set:
    notes = notes if notes is not None else []
    unlinkable = set(ambiguous_bases) | {base for base in project_bases
                                         if any(project_file_label(p, project_paths) is None
                                                for p in path_map.get(base, ()))}
    if lineinfo_mode != "project-first":
        return unlinkable
    tiers, lock_note = [], ""
    if lineinfo_files:
        lock_bases = {os.path.basename(f) for f in lineinfo_files}
        if (unknown_locks := lock_bases - project_bases) and detail:
            notes.append("lineinfo_files: no project file matches " + ", ".join(sorted(unknown_locks))
                         + " — those entries are ignored")
        lock_bases &= project_bases
        if lock_bases:
            tiers.append(lock_bases)
            if detail:
                lock_note = (" (locked to " + ", ".join(sorted(lock_bases))
                             + "; other frames only when no locked frame exists)")
    tiers.append(project_bases)
    n_res = (_resolve_inline_project(sbf, tiers, unlinkable)
             + _resolve_inline_project(obf, tiers, unlinkable))
    if n_res:
        notes.append(f"inline lineinfo: {n_res} instruction(s) re-attributed via their inline chains "
                     f"(nvdisasm -gi; mode=project-first"
                     + (lock_note + " — the deepest frame is preserved per instruction and shown on hover)"
                        if detail else ")"))
    return unlinkable


def _spelled_root(src_path: str, root: str) -> Optional[str]:
    """The ancestor of ``src_path`` as spelled whose realpath is ``root``: the prefix nvcc writes
    in the PTX's file names when a symlink leads to the project. None when none is."""
    d = os.path.dirname(os.path.abspath(src_path))
    while os.path.realpath(d) != root:
        up = os.path.dirname(d)
        if up == d:
            return None
        d = up
    return d


def _ptx_display(text: Optional[str], *roots: Optional[str]) -> Optional[str]:
    """The PTX with each root's prefix stripped from its file names, in order (the shadow before
    the project root it may sit under)."""
    if not text:
        return text
    for root in roots:
        if root:
            text = text.replace('"' + root.rstrip("/") + "/", '"')
    return text


def _function_register_map(split_ins, parts, main_rel, unlinkable, checkpoint=None):
    spans = {}
    for insn in split_ins:
        if insn.line is not None and insn.line < 500000 and insn.file:
            lo, hi = spans.get(insn.file, (insn.line, insn.line))
            spans[insn.file] = min(lo, insn.line), max(hi, insn.line)
    selected = [part for part in parts for base in [os.path.basename(part.get("file") or main_rel)]
                if base not in unlinkable and base in spans
                and spans[base][0] <= part["start_line"] <= spans[base][1]]
    if checkpoint is not None:
        checkpoint()
    result = regmap.build_register_map(selected, split_ins)
    for binding in result["bindings"]:
        if binding.get("fused_into") is not None and binding.get("part") is not None:
            parts[binding["part"]]["fused_into"] = binding["fused_into"]
        if binding.get("fused_from") and binding.get("part") is not None:
            parts[binding["part"]]["fused_from"] = binding["fused_from"]
    return result


def _parts_view_artifact(r_emit, sc_path: str, oc_path: str, *, kernel: str, arch: str, ptxas_opt: str,
                         ptx_path=None, ptx_link=None, roots=None, max_library_files: int = 64,
                         max_library_bytes: int = 2_000_000, lineinfo_mode: str = "project-first",
                         lineinfo_files: Optional[List[str]] = None, first_function: Optional[str] = None,
                         on_partial=None, embed_roots: Optional[List[str]] = None, library_policy=None,
                         same_tree_note: Optional[str] = None, rows_only: bool = False):
    """The early parts view, or None. With ``first_function`` naming one of several functions,
    ``on_partial`` first gets a view holding that function alone, without its latency, and with a
    ``partial`` key naming what is missing; the whole view returned after it is unchanged. A same tree's
    view, which no proof follows, says ``same_tree`` and has its final note (``same_tree_note``).
    ``rows_only`` leaves out the liveness flow and the latency model, which cost as much as the listing
    (the NVRTC preview's view)."""
    try:
        files = mark_unplaceable([{"path": f.path, "orig_source": f.orig_src, "split_source": f.output_src,
                                   "line_map": getattr(f, "line_map", None)} for f in r_emit.files])
        part_dicts = [p.to_dict() for p in r_emit.parts]
        main_rel = files[0]["path"]
        regmap.compute_part_deps(part_dicts, files[0]["split_source"],
                                 sources_by_file={f["path"]: f["split_source"] for f in files})
        base_count: Dict[str, List[str]] = {}
        for f in files:
            base_count.setdefault(os.path.basename(f["path"]), []).append(f["path"])
        project_bases = {os.path.basename(f["path"]) for f in files}
        with _stages.span("parts_view:disasm"):
            sbf = nvtools.by_function(nvtools.disasm(sc_path, include_labels=True, encodings=True,
                                                     inline_info=True))
            obf = nvtools.by_function(nvtools.disasm(oc_path, include_labels=True,
                                                     inline_info=True)) if os.path.isfile(oc_path) else {}
            path_map = _sass_source_paths(sc_path)
        project_paths = (project_path_index(roots, files) if roots is not None else None)
        unlinkable = _project_first_bases(sbf, obf, project_bases, path_map, project_paths,
                                          ambiguous_bases={b for b, ps in base_count.items() if len(ps) > 1},
                                          lineinfo_mode=lineinfo_mode, lineinfo_files=lineinfo_files)
        drop_library_frames(library_policy, (sbf, obf), project_bases)
        # a file whose line numbers are unknown places no row by line; its inline frames still
        # resolve as before (pipeline_rows.unplaceable_bases)
        unknown = unplaceable_bases(files)
        unplaced = frozenset(unlinkable) | unknown
        line_to_part, line_to_parts = build_line_to_part(part_dicts, main_rel, unplaced)
        extend_multiline_parts(line_to_part, part_dicts, files, unplaced, main_rel)
        line_src = build_line_src(files, unplaced)
        ptx_source = None
        if ptx_path and os.path.isfile(ptx_path):
            with open(ptx_path) as fh:
                ptx_source = fh.read()
        pbf = nvtools.by_function(nvtools.parse_ptx(ptx_source or "", include_labels=True))
        code_key, plr_tables, plr_errors = None, {}, {"*": "liveness pass unavailable"}
        if not rows_only:
            with contextlib.suppress(Exception), _stages.span("parts_view:plr"):
                code_key = sassflow._nondebug_sha(sc_path)
                plr_tables, plr_errors = sassflow.disasm_plr(sc_path)
        order = list(dict.fromkeys(list(obf) + list(sbf)))
        first = first_function if on_partial is not None and len(order) > 1 and first_function in order \
            else None
        regmaps: Dict[str, dict] = {}
        if first is not None:
            # A register map writes its fused parts into part_dicts, the last function's write
            # winning, so every map runs first in artifact order: the partial view then carries the
            # whole view's parts.
            for fn in order:
                with contextlib.suppress(Exception), _stages.span("parts_view:regmap"):
                    regmaps[fn] = _function_register_map(sbf.get(fn, []), part_dicts, main_rel, unplaced)
        calibration = [None]

        def _row(fn):
            split_ins = sbf.get(fn, [])
            split_json = _insns_json(split_ins, line_to_part, line_src, line_to_parts)
            row = {"orig_insns": _insns_json(obf.get(fn, [])), "split_insns": split_json,
                   "ptx_insns": _ptx_insns_json(pbf.get(fn, []), line_to_part, line_src)}
            flow = None
            if not rows_only:
                with contextlib.suppress(Exception):
                    with _stages.span("parts_view:flow"):
                        flow, _fnotes = _flow_cached(code_key, fn, split_ins, plr_tables.get(fn),
                                                     plr_errors.get(fn, plr_errors.get("*")))
                    row["flow"] = flow
            with contextlib.suppress(Exception), _stages.span("parts_view:regmap"):
                row["register_map"] = (regmaps[fn] if first is not None else
                                       _function_register_map(split_ins, part_dicts, main_rel, unplaced))
                row["attribution"] = _attribution_stats(split_json, project_bases, unplaced,
                                                        unknown_bases=unknown)
            return row, flow

        def _add_latency(fn, row, flow):
            if flow is not None:
                with contextlib.suppress(Exception), _stages.span("parts_view:latency"):
                    if calibration[0] is None:
                        calibration[0] = _latency_calibration(arch)
                    row["latency"], _lnotes = _latency_cached(code_key, fn, row["split_insns"], flow, None,
                                                              part_dicts, arch, calibration[0])

        library_files, library_index = [], []
        with contextlib.suppress(Exception), _stages.span("parts_view:library"):
            library_files, library_index, _lib_notes = _collect_library_files(
                sbf, path_map, project_bases, max_files=max_library_files,
                max_bytes=max_library_bytes, project_paths=project_paths, embed_roots=embed_roots, library_policy=library_policy)

        def _view(funcs, **extra):
            return {"library_files": library_files, "library_files_index": library_index,
                    **depth_mark(library_policy),
                    "schema": "lineinfo-split/artifact@1", "kernel": kernel, "arch": arch,
                    "ptxas_opt": ptxas_opt, "compiled": True, "verified": False, "equivalence": None,
                    "parts": part_dicts, "files": files,
                    "orig_source": files[0]["orig_source"], "split_source": files[0]["split_source"],
                    "ptx_source": _ptx_display(ptx_source, *(ptx_link or (None, None))),
                    "stmts_transformed": r_emit.stmts_transformed, "parse_mode": r_emit.parse_mode,
                    "functions": funcs, "parts_preview": True,
                    **({"same_tree": True} if same_tree_note else {}),
                    "notes": [same_tree_note or "EARLY PARTS VIEW: the split compiled and its sub-expression "
                              "mapping is real, but the machine-code identity proof has not finished — "
                              "nothing here is verified yet.  The finished artifact replaces this view when "
                              "the proof lands (or reports its failure honestly)."], **extra}

        rows = {}
        if first is not None:
            row, flow = _row(first)
            # The row is copied because its latency lands after the view is handed over. A later
            # row that raises leaves this view in place until the upgrade, which ends the build
            # either way, where without a partial view phase A would have shown the unsplit one.
            with contextlib.suppress(Exception):
                on_partial(_view({first: dict(row)},
                                 partial={"functions": order, "sections_omitted": ["latency"]}))
            _add_latency(first, row, flow)
            rows[first] = row
        for fn in order:
            if fn not in rows:
                row, flow = _row(fn)
                _add_latency(fn, row, flow)
                rows[fn] = row
        return _view({fn: rows[fn] for fn in order})
    except Exception:
        return None


def build_artifact(src_path: str, arch: str = "sm_89", opt_ptxas: str = "-O3", workdir: str = "work",
                   tree_form: bool = False, project_root: Optional[str] = None, includes: Optional[List[str]] = None,
                   max_library_files: int = 64, max_library_bytes: int = 2_000_000,
                   trace_dir: Optional[str] = None, split_salvage: str = "files",
                   split_focus: Optional[List[str]] = None, verify_kernels: Optional[List[str]] = None,
                   nvcc_flags: Optional[List[str]] = None, defines: Optional[List[str]] = None,
                   lineinfo_mode: str = "project-first", lineinfo_files: Optional[List[str]] = None,
                   split_builtins: bool = True, adopt_original: Optional["UnsplitOriginal"] = None,
                   cancel=None, verify_identity: bool = True, on_parts_view=None,
                   proof_link: Optional[str] = None, on_orig_cubin=None,
                   parts_first: Optional[str] = None, on_orig_failed=None, on_verdict=None,
                   linked_split: Optional["verify.LinkedSplit"] = None,
                   embed_roots: Optional[List[str]] = None, library_policy=None, verbatim: bool = False,
                   quick: bool = False, phase_a: Optional[tuple] = None, original_ready=None,
                   original_listed=None, preview: bool = False) -> dict:
    """Phase B: the split, verified artifact@1 of one source (the build owns its PTX readers).
    ``verbatim`` (verify "off", with ``verify_identity=False``): no split, the source as written
    compiled once (verify._split_tree_verified). ``quick`` (verify "quick", with
    ``verify_identity=False``): that compile is the SASS shown, and one compile of the all-split
    tree beside it places each row (pipeline_rows.quick_rows). ``phase_a``: (cubin, PTX text or
    None) of phase A's compile of this source with these flags, which a quick build serves instead
    of compiling the source again (quick_split), once ``original_ready()``, when given, has returned.
    ``original_listed()``: called once the proof has asked for ``adopt_original`` and compiled the
    split, before it reads their listings (PhasedBuild._original_listed). ``preview``: show NVRTC's
    view of the first split tree before nvcc's, when the kernel may take one and the serve turned the
    preview on (nvrtc_preview.wanted).

    ``parts_first`` names the function ``on_parts_view`` gets alone first (a partial view).
    ``on_orig_failed(result)`` hears that the proof's early original-side compile failed.
    ``on_verdict(verdict)`` hears the identity proof's answer the moment it returns, before the
    artifact stage. ``embed_roots``, which a serve passes, bounds the cited files the artifact
    embeds (pipeline_rows._collect_library_files)."""
    with contextlib.ExitStack() as _stack:
        # entered first, so left last: no twin check this build starts runs on after it
        _stack.enter_context(nvtools.owned_twin_checks())
        _check_cancel(cancel, "the build started")
        name = _kernel_name(src_path)
        # the build's own flags enter its command lines here, each comma list of theirs one option per path
        # (nvtools.split_search_lists); the artifact records them as the build gave them
        recorded = verify._apply_defines(with_default_math(None) if nvcc_flags is None else nvcc_flags, defines)
        xf: List[str] = nvtools.split_search_lists(recorded)
        _root = os.path.realpath(project_root or os.path.dirname(os.path.abspath(src_path)))
        # phase A's search (verify.search_dirs): its adoption argv and both proof sides match it
        includes = verify.search_dirs(includes, _root)
        inc_flags = [x for d in includes for x in ("-I", d)]
        kdir = build_dir(workdir, src_path, tree_form)
        os.makedirs(kdir, exist_ok=True)
        shadow, links = build_copies(kdir)
        sflags = shadow_include_flags(shadow, _root, includes)
        _ptx = _PtxReader(os.path.join(kdir, "split.ptx"), arch=arch, extra=sflags + xf)
        retained_ptx = (os.path.join(kdir, "split.ptx") if nvtools.can_retain_ptx(xf) else None)
        # From here a compile may be reading the shadow tree: anything that raises unwinds through the
        # reader and proves it stopped, or the next build rewrites the tree underneath a live nvcc.
        _stack.push(_ptx)
        _adopt = {"why": None, "adopted": False}
        # Adoption compares the link-spelled argv, so a cubin compiled through another link never adopts.
        if proof_link is None:
            proof_link = verify.mint_proof_link(links)
            _stack.callback(verify.release_proof_link, proof_link)

        def _adopt_orig(until=None):
            # until(): the caller stopped waiting (a manual side build's cancel,
            # verify._take_phase_a_original). Only a build without the proof passes it, so nothing is
            # recorded for the proof's note; a caller without until is asked, and recorded, as before
            rec = adopt_original(until=until) if callable(adopt_original) else adopt_original
            if rec is None:
                cubin, why = None, "no phase-A compile of the original was available to adopt"
            else:
                cubin, why = rec.adoptable(arch, "-O3", verify.linked_search_flags(
                    inc_flags + ["-Xptxas", opt_ptxas] + xf, _root, proof_link, includes))
            if until is None:
                _adopt["why"], _adopt["adopted"] = why, bool(cubin)
            return cubin, why
        nv_preview = None
        if preview and on_parts_view is not None and verify_identity and not (verbatim or quick) \
                and nvrtc_preview.wanted(src_path):
            def _preview_view(r_emit, cubin):
                # nvcc alone compiles the original and the PTX, so the preview lists neither
                return _parts_view_artifact(
                    r_emit, cubin, "", kernel=name, arch=arch, ptxas_opt=opt_ptxas, ptx_path=None,
                    ptx_link=(proof_link, shadow), roots=(shadow, _root, proof_link),
                    lineinfo_mode=lineinfo_mode, lineinfo_files=lineinfo_files,
                    max_library_files=max_library_files, max_library_bytes=max_library_bytes,
                    embed_roots=embed_roots, library_policy=library_policy, rows_only=True)
            nv_preview = nvrtc_preview.Preview(
                src_path, kdir, arch=arch,
                extra=sflags + ["-Xptxas", opt_ptxas] + xf, cancel=cancel, make_view=_preview_view,
                publish=on_parts_view)
            # however the build ends, no preview shows after it and NVRTC's cubin goes
            _stack.callback(nv_preview.close)

        def _parts_cb(r_emit, sc_path, oc_path, same_tree_note=None):
            published = [False]

            def _publish(view):
                # The cubin a phase-A run reads goes out with the first view, never without one. It
                # is the build's first original (PhasedBuild._fire_orig_cubin), never the split: the
                # pending marker hashes it, and a split there failed every phase-A run after the view.
                if not published[0]:
                    published[0] = True
                    if on_orig_cubin is not None and os.path.isfile(oc_path):
                        on_orig_cubin(oc_path)
                on_parts_view(view)
            # the first view, which the page shows as pending, may read a twin's rendered listing
            # before nvdisasm's own pass checked it; the final artifact below waits for that check
            # the checks the view's renderings start stop with the build (toolbox.op_cancel)
            with toolbox.op_cancel(cancel), nvtools.provisional_twin_listings():
                art_i = _parts_view_artifact(
                    r_emit, sc_path, oc_path, kernel=name, arch=arch, ptxas_opt=opt_ptxas, ptx_path=retained_ptx,
                    ptx_link=(proof_link, shadow), roots=(shadow, _root, proof_link), lineinfo_mode=lineinfo_mode,
                    lineinfo_files=lineinfo_files, max_library_files=max_library_files,
                    max_library_bytes=max_library_bytes, first_function=parts_first,
                    on_partial=_publish if parts_first else None, embed_roots=embed_roots,
                    library_policy=library_policy, same_tree_note=same_tree_note)
            if art_i is None:
                return
            if nv_preview is not None:
                nv_preview.check(r_emit, art_i, sc_path)
            _publish(art_i)
            with toolbox.op_cancel(cancel):          # the view is out: check its renderings now
                nvtools.start_twin_checks(sc_path, oc_path)
        # a build that proves nothing: the source as written is the SASS shown, compiled once
        no_proof = verbatim or quick
        if no_proof:
            # the verify span below is then the one compile of the source as written (and quick's
            # one split compile beside it): the stage table says so (webui/stagebar.js labelIn),
            # never that a proof ran
            _stages.note_first(verbatim=True, **({"quick": True} if quick else {}))
        with _stages.span(_stages.VERIFY):
            vs = split_tree_verified(src_path, project_root=project_root, shadow_dir=shadow, arch=arch,
                                     opt="-O3", extra_flags=["-Xptxas", opt_ptxas] + xf, defines=defines,
                                     adopt_orig=(_adopt_orig if adopt_original is not None else None),
                                     cancel=cancel, skip_identity=not verify_identity,
                                     on_parts_ready=_parts_cb if on_parts_view is not None else None,
                                     on_orig_cubin=on_orig_cubin, on_orig_failed=on_orig_failed,
                                     proof_link=proof_link, workdir=kdir, includes=includes, comments=True,
                                     salvage=split_salvage, focus_files=split_focus,
                                     only_kernels=verify_kernels, prefetch_also=_ARTIFACT_PREFETCH,
                                     on_shadow_ready=None if retained_ptx else _ptx.start,
                                     split_ptx=retained_ptx, split_builtin_reads=split_builtins,
                                     linked_split=linked_split,
                                     verbatim=verbatim, quick=quick,
                                     compiled_original=phase_a[0] if phase_a else None,
                                     original_ready=original_ready, original_listed=original_listed,
                                     **({"preview": nv_preview} if nv_preview is not None else {}))
        if on_verdict is not None and verify_identity and not (cancel is not None and cancel()):
            # the same three facts the artifact below carries; a cancelled build tells none
            with contextlib.suppress(Exception):
                on_verdict({"verified": vs.verified, "identical": vs.verified,
                            "verify_scope": (list(vs.scope) if getattr(vs, "scope", None) else "all")})
        files = mark_unplaceable(vs.files)
        main_rel, orig_src, split_src = files[0]["path"], files[0]["orig_source"], files[0]["split_source"]
        split_main = os.path.join(shadow, main_rel)
        _check_cancel(cancel, "the artifact stage")
        part_dicts = vs.parts
        notes = list(vs.notes) + [vs.note]
        if (unplaced_note := unplaceable_note(files)):
            notes.append(unplaced_note)
        # a view without the proof, or a same tree, which runs none, has no proof side
        if adopt_original is not None and verify_identity and not vs.same_tree:
            notes.append(ADOPT_NOTE_PREFIX
                         + ("ADOPTED phase A's compiled original as the proof's original side, so no compile "
                            "of the original was run for this proof — " + _adopt["why"] if _adopt["adopted"]
                            else "RECOMPILED it — "
                            + (_adopt["why"] or "no identity proof ran, so no original side was needed")))
        regmap.compute_part_deps(part_dicts, split_src,
                                 sources_by_file={f["path"]: f["split_source"] for f in files})
        base_count: Dict[str, List[str]] = {}
        for f in files:
            base_count.setdefault(os.path.basename(f["path"]), []).append(f["path"])
        ambiguous_bases = {b for b, ps in base_count.items() if len(ps) > 1}
        for b in sorted(ambiguous_bases):
            notes.append("ambiguous basename %s: files %s — SASS/PTX rows and register bindings for this "
                         "basename are NOT linked to parts (a basename-only match could cross-link to the "
                         "wrong file)" % (b, sorted(base_count[b])))
        if (_sflags_final := shadow_include_flags(shadow, vs.project_root, includes)) != sflags:
            notes.append("shadow include flags were resolved differently by the verifier (%r vs %r) — the "
                         "concurrently compiled PTX was discarded and rebuilt" % (sflags, _sflags_final))
            _ptx.discard_concurrent()
            sflags = _sflags_final
            _ptx.set_extra(sflags + xf)
        oc, sc = os.path.join(kdir, "orig.cubin"), os.path.join(kdir, "split.cubin")
        if (vs.orig_cubin and vs.split_cubin
                and os.path.isfile(vs.orig_cubin) and os.path.isfile(vs.split_cubin)):
            for src_c, dst_c in ((vs.orig_cubin, oc), (vs.split_cubin, sc)):
                if os.path.realpath(src_c) != os.path.realpath(dst_c):
                    shutil.copyfile(src_c, dst_c)
            compiled, compile_stderr = True, ""
        elif isinstance(getattr(vs, "orig_stderr", None), str):
            # The proof's original side already failed twice with the same flags: that stderr is
            # the answer. Compiling the original and the verbatim split again, and nvcc -ptx after
            # them, would repeat the same front-end error three times over.
            compiled = False
            compile_stderr = nvtools.clip_stderr(_real_tree_spelling(vs.orig_stderr, proof_link, _root))
            vs.split_ptx = None
        else:
            r1 = nvtools.compile_cubin(src_path, oc, arch=arch, opt="-O3",
                                       extra=inc_flags + ["-Xptxas", opt_ptxas] + xf)
            r2 = nvtools.compile_cubin(split_main, sc, arch=arch, opt="-O3", extra=sflags + ["-Xptxas", opt_ptxas]
                                       + xf, **({"ptx_path": retained_ptx} if retained_ptx else {}))
            vs.split_ptx = retained_ptx if r2.returncode == 0 else None
            compiled = (r1.returncode == 0 and r2.returncode == 0)
            compile_stderr = "" if compiled else nvtools.clip_stderr(r1.stderr + "\n" + r2.stderr)
        if not compiled and isinstance(getattr(vs, "orig_stderr", None), str):
            # a source that does not compile has no PTX to show, whatever a reader still runs
            ptx_fut = _finished((None, []))
        elif phase_a is not None:
            ptx_fut = _finished((phase_a[1], nvtools.parse_ptx(phase_a[1] or "", include_labels=True)))
        elif (ptx_path := getattr(vs, "split_ptx", None)) and os.path.isfile(ptx_path):
            with open(ptx_path) as fh:
                ptx_text = fh.read()
            ptx_fut = _finished((ptx_text, nvtools.parse_ptx(ptx_text, include_labels=True)))
        elif no_proof:
            # verify "off" and "quick" served the posted file's own compile, so its PTX is that file's too
            # (with the caller's own --keep no PTX is retained)
            ptx_fut = _finished(nvtools.compile_parse_ptx(
                src_path, os.path.join(kdir, "orig.ptx"), arch=arch, opt="-O3", extra=inc_flags + xf,
                include_labels=True, cancel=cancel))
        elif _ptx.fut is not None and vs.shadow_reader_valid:
            ptx_fut = _ptx.fut
        else:
            if _ptx.fut is not None:
                notes.append("PTX recompiled: the concurrent nvcc -ptx no longer describes the tree that was "
                             "returned (salvage re-emit, or it was killed to let a write proceed)")
            ptx_fut = _ptx.submit(split_main)

        @functools.cache
        def _pbf() -> Dict[str, list]:
            return nvtools.by_function(ptx_fut.result()[1])
        funcs, equiv, library_files, library_index = {}, None, [], []
        if compiled:
            # a twin listing rendered for the first view becomes final here: nvdisasm's own pass must
            # have checked it, and one it replaced or could not check is said
            with toolbox.op_cancel(cancel):         # a check started here stops with the build
                notes.extend(nvtools.settle_twin_listings(oc, sc))
            # verbatim and quick: split.cubin is a byte copy of orig.cubin, so one listing serves
            # both sides (over 1 MiB nothing derives the second listing from the first, and nvdisasm
            # would list the same bytes again)
            obf, sbf, plr_tables, plr_errors, path_map = _disassemble_pair(
                sc if no_proof else oc, sc, cancel=cancel)
            quick_fns, to_split = {}, {}
            if quick:
                # each function's rows of the original, placed by the split's listing where the
                # split made the same code (pipeline_rows.quick_rows); a split that did not
                # compile lists nothing, so every row is plain. The split's thread listed it
                # already (verify.py), so this reads that listing.
                with _stages.span(_stages.DISASM), toolbox.op_cancel(cancel):
                    abf = nvtools.by_function(nvtools.disasm(
                        vs.attr_cubin, include_labels=True, encodings=True, inline_info=True)) \
                        if vs.attr_cubin else {}
                quick_src = build_line_src(files, ambiguous_bases)
                to_split = split_lines_of(quick_src)
                misread = frozenset(os.path.basename(p) for p in vs.attr_misread)
                if misread:
                    notes.append("quick split: the split compile read %s from the original rather than "
                                 "from its split copy (an absolute #include, a forced include or an "
                                 "include dir outside the root), so their rows are on nvcc's lines"
                                 % ", ".join(sorted(vs.attr_misread)))
                for fn in list(sbf):
                    sbf[fn], plain, same = quick_rows(sbf[fn], abf.get(fn, []), quick_src, to_split,
                                                      misread)
                    quick_fns[fn] = (plain, same)
            _code_key = sassflow._nondebug_sha(sc)
            with _stages.span("artifact"):
                project_bases = {os.path.basename(f["path"]) for f in files}
                project_paths = project_path_index((shadow, _root, proof_link), files)
                unlinkable_bases = _project_first_bases(
                    sbf, obf, project_bases, path_map, project_paths,
                    ambiguous_bases=ambiguous_bases, lineinfo_mode=lineinfo_mode,
                    lineinfo_files=lineinfo_files, notes=notes)
                drop_library_frames(library_policy, (sbf, obf), project_bases)
                # a file whose line numbers are unknown places no row by line; its inline frames
                # still resolve as before (pipeline_rows.unplaceable_bases)
                unknown = unplaceable_bases(files)
                unplaced = frozenset(unlinkable_bases) | unknown
                line_to_part, line_to_parts = build_line_to_part(part_dicts, main_rel, unplaced)
                n_cont = extend_multiline_parts(line_to_part, part_dicts, files, unplaced, main_rel)
                if n_cont:
                    notes.append("multi-line parts: %d continuation line(s) linked to the statement that "
                                 "emits them (a statement keeps its original line breaks, so its SASS "
                                 "reports more than one line)" % n_cont)
                # a quick build's map already skips the ambiguous basenames, which unplaced holds
                # (_project_first_bases), so it only loses the rest of unplaced
                line_src = ({k: v for k, v in quick_src.items() if k[0] not in unplaced} if quick
                            else build_line_src(files, unplaced))
                orig_line_maps = orig_logical_to_phys_maps(files)
                lm_check = {"checked": 0, "disagree": 0, "skipped": 0, "first": None}
                calibration = None
                for fn in dict.fromkeys(list(obf) + list(sbf)):
                    _check_cancel(cancel, "assembling function %r" % fn)
                    split_ins = sbf.get(fn, [])
                    plain, same = quick_fns.get(fn, (set(), True))
                    # a plain row binds no sub-expression's registers
                    rmap = _function_register_map([dataclasses.replace(i, line=None) if i.idx in plain
                                                   else i for i in split_ins] if plain else split_ins,
                                                  part_dicts, main_rel, unplaced,
                                                  checkpoint=lambda: _check_cancel(
                                                      cancel, "the register map of %r" % fn))
                    _check_cancel(cancel, "the dataflow of %r" % fn)
                    flow, flow_notes = _flow_cached(_code_key, fn, split_ins, plr_tables.get(fn),
                                                    plr_errors.get(fn, plr_errors.get("*")))
                    notes += flow_notes
                    _check_cancel(cancel, "the instruction json of %r" % fn)
                    split_json = _insns_json(split_ins, line_to_part, line_src, line_to_parts)
                    mark_plain(split_json, plain)
                    orig_json = _insns_json(obf.get(fn, []))
                    # verbatim and quick: one cubin, nothing to cross-check (quick_rows checks its own)
                    ck = vs.verified and not no_proof and crosscheck_line_map(
                        split_json, orig_json, project_bases, orig_line_maps)
                    if ck:
                        for k in ("checked", "disagree", "skipped"):
                            lm_check[k] += ck[k]
                        if lm_check["first"] is None and ck["first_disagreement"]:
                            lm_check["first"] = dict(ck["first_disagreement"], fn=fn)
                    _check_cancel(cancel, "the latency model of %r" % fn)
                    ftrace = _validated_trace_for(fn, trace_dir, orig_src, notes)
                    if flow is not None and calibration is None:
                        calibration = _latency_calibration(arch)
                    lat, lat_notes = _latency_cached(_code_key, fn, split_json, flow, ftrace, part_dicts,
                                                     arch, calibration, verbatim=verbatim,
                                                     main_file=main_rel)
                    notes += ["latency[%s]: %s" % (fn, n) for n in lat_notes]
                    attribution = _attribution_stats(split_json, project_bases, unplaced,
                                                     unknown_bases=unknown)
                    # a quick build's plain rows are counted by its own note below, not as unlinked
                    if not quick and (anote := _attribution_note(fn, attribution, verbatim)):
                        notes.append(anote)
                    ptx_ins = _pbf().get(fn, [])
                    if quick:
                        # the original compile's PTX, its lines moved into split numbering, so its
                        # rows link to their statements and to no sub-expression
                        ptx_ins = [dataclasses.replace(p, line=to_split.get((p.file, p.line), p.line))
                                   for p in ptx_ins]
                    funcs[fn] = {"orig_insns": orig_json, "split_insns": split_json,
                                 "ptx_insns": _ptx_insns_json(ptx_ins, {} if quick else line_to_part,
                                                              line_src),
                                 "register_map": rmap, "flow": flow, "latency": lat,
                                 "attribution": attribution}
                    if quick:
                        funcs[fn]["quick"] = quick_counts(split_json, same)
                if quick:
                    rows = [f["quick"] for f in funcs.values()]
                    notes.append("quick split: %d of %d SASS rows are placed on the sub-expression the split "
                                 "compile put the same instruction on, and %d on nvcc's statement line; %d of "
                                 "%d functions compiled to the same code split as unsplit" % (
                                     sum(q["split"] for q in rows), sum(q["rows"] for q in rows),
                                     sum(q["plain"] for q in rows), sum(q["identical"] for q in rows),
                                     len(rows)))
                if lm_check["checked"]:
                    sk = (" (%d row(s) skipped: the source's own #line directives "
                          "made the original compile's number untranslatable)"
                          % lm_check["skipped"]) if lm_check["skipped"] else ""
                    if lm_check["disagree"] == 0:
                        notes.append("line map: %d part-less project row(s) cross-checked against the "
                                     "original compile's lineinfo — all agree (statement-level anchors are "
                                     "exact)%s" % (lm_check["checked"], sk))
                    else:
                        notes.append("line map: %d of %d part-less project row(s) DISAGREE with the original "
                                     "compile's lineinfo — first: "
                                     "%r" % (lm_check["disagree"], lm_check["checked"], lm_check["first"]))
                equiv = {"identical": vs.verified, "note": vs.note, "functions": [
                    {"func": fn, "orig_count": sum(1 for i in obf.get(fn, []) if i.label is None),
                     "split_count": sum(1 for i in sbf.get(fn, []) if i.label is None)}
                    for fn in dict.fromkeys(list(obf) + list(sbf))]}
                library_files, library_index, lib_notes = _collect_library_files(
                    sbf, path_map, project_bases,
                    max_files=max_library_files, max_bytes=max_library_bytes,
                    project_paths=project_paths, embed_roots=embed_roots, library_policy=library_policy)
                notes += lib_notes
        art = {"schema": "lineinfo-split/artifact@1", "kernel": name, "arch": arch, "ptxas_opt": opt_ptxas,
                "nvcc_flags": recorded, "lineinfo_mode": lineinfo_mode,
                **({"lineinfo_files": list(lineinfo_files)} if lineinfo_files else {}), "compiled": compiled,
                "verified": vs.verified,
                "verify_scope": (list(vs.scope) if getattr(vs, "scope", None) else "all"),
                # verify "off": the source as written, nvcc's own compile, no split map
                **({"verbatim": True} if verbatim else {}),
                # verify "quick": nvcc's compile, its rows placed by one split compile (quick_rows), and
                # quick_fallback when that split did not compile or list, so every row is on nvcc's lines
                **({"quick": True} if quick else {}),
                **({"quick_fallback": True} if quick and not vs.attr_cubin else {}),
                # the split tree was the source's own bytes, so no identity proof ran (VERIFY_MODES.md)
                **({"same_tree": True} if vs.same_tree else {}),
                "compile_stderr": compile_stderr, "orig_source": orig_src, "split_source": split_src,
                # no project_root: a host-absolute root would fork the version id between hosts
                "files": files, "parse_mode": vs.parse_mode,
                "ptx_source": _ptx_display(ptx_fut.result()[0], proof_link, shadow,
                                           # verify "off" compiled the posted file where it stands,
                                           # as spelled, maybe through a symlink
                                           *((_spelled_root(src_path, _root), _root)
                                             if no_proof else ())) or "",
                "parts": part_dicts, "split_builtin_reads": bool(split_builtins),
                # the trace instrument replays both, or its identity join fails
                "split_inline_helpers": False,
                "split_reverted": _split_reverted_record(vs.reverted, vs.reverted_sha256),
                "deps_method": regmap.DEPS_METHOD, "stmts_transformed": vs.stmts_split,
                "stmts_skipped": vs.num_targets - vs.stmts_split, "notes": notes, "functions": funcs,
                "equivalence": equiv, "library_files": library_files, "library_files_index": library_index,
                **depth_mark(library_policy)}
        # what the split search left whole and whether a background refine may narrow it; its positions
        # are project-relative, so the record may be stored. Its seconds ("wave_s") are left out, or two
        # builds of the same source would differ in bytes by their timing alone.
        # A verbatim build split nothing: every statement is whole and nothing is left to search,
        # which "verbatim" says to every reader (none of them refines it or blocks its replay).
        if verbatim:
            search = {"state": "verbatim", "whole": vs.num_targets, "targets": vs.num_targets}
        elif quick:
            # one split compile: nothing searched, kept whole or left to refine
            search = {"state": "quick", "whole": 0, "targets": vs.num_targets}
        elif isinstance(vs.search, dict):
            search = {k: v for k, v in vs.search.items() if not k.endswith("_s")}
        else:
            search = {"state": "exact", "whole": 0, "targets": vs.num_targets}
        art["split_search"] = search
        if verify_identity and search.get("state") in ("refining", "searching") \
                and search.get("refine_from") is not None:
            # The serve's background refine (serve/split_refine.py) repeats this build's trial compiles
            # from this recipe. It names host paths, so persist_artifact takes it out before anything
            # is written or replied, and a CLI writer drops it (_build_one).
            art["_split_refine"] = {
                "path": src_path, "project_root": _root, "arch": arch, "opt": "-O3",
                "extra_flags": ["-Xptxas", opt_ptxas] + xf, "defines": defines, "includes": includes,
                "workdir": kdir, "orig_cubin": os.path.join(kdir, "orig.cubin"),
                "only_kernels": verify_kernels, "split_builtin_reads": split_builtins,
                # the nvcc-only headers the proof mirrored into the split tree, linked into every trial
                "mirrors": list(getattr(vs, "mirrors", None) or []),
                "whole": search.get("refine_from") or {},
                # what stays whole in every trial, what to prove first, and whose build this is
                "keep_whole": search.get("keep_whole"), "first_proof": search.get("first_proof"),
                "expect_files": search.get("files"), "expect_key": search.get("memory_key")}
        return art


def _finished(value):
    fut: "_cf.Future" = _cf.Future()
    fut.set_result(value)
    return fut


def _settle_wave(wave: list, ptx_tmp: str, pending: Optional[list], joined: list) -> None:
    """Phase A's wave as it exits (``wave[0]`` is its PTX compile): the request-unique PTX temp is
    removed once that compile is done, since only the joined path renames it and has done so by
    now; a wave left unjoined puts its siblings that still run in ``pending``."""
    f_ptx = wave[0] if wave else None
    if f_ptx is not None:
        f_ptx.add_done_callback(lambda _f: _unlink_quietly(ptx_tmp))
    if not joined[0] and pending is not None:
        pending.extend(f for f in wave if f is not None and not f.done())


def _unlink_quietly(path: str) -> None:
    with contextlib.suppress(OSError):
        os.unlink(path)


def _deps_from_hint(hint, arch: str, opt: str, extra) -> Optional[List[str]]:
    try:
        h_arch, h_opt, h_extra, paths = hint
    except (TypeError, ValueError):
        return None
    if (h_arch, h_opt, tuple(h_extra or ())) != (arch, opt, tuple(extra or ())):
        return None
    return list(paths) if paths is not None else None


def unsplit_compile_flags(nvcc_flags: Optional[List[str]] = None, opt_ptxas: str = "-O3",
                          includes: Optional[List[str]] = None) -> List[str]:
    """The extra nvcc flags phase A compiles and scans with: the include dirs, then the build's own flags as they
    entered its command lines, each comma list of theirs already one option per path (nvtools.split_search_lists,
    which the caller ran where the flags entered, before any path of the server's joined them)."""
    return [x for d in includes or [] for x in ("-I", d)] + ["-Xptxas", opt_ptxas] + list(nvcc_flags or [])


def _ms_since(t0: float) -> int:
    return int(round((time.monotonic() - t0) * 1000))


def _unsplit_original(rc, cubin, arch, compile_extra, deps, hashes, unreadable, recheck, gone,
                      src_path, main_before, compile_started) -> Optional["UnsplitOriginal"]:
    """Phase A's adoption record of its compiled original, or None when the compile failed: complete
    only when every input it read was hashed and none moved during the compile."""
    if rc.returncode != 0:
        return None
    main_key = toolbox.spelled_path(src_path)          # the key _hash_input_set gave it
    moved = sorted([p for p, d in hashes.items() if recheck.get(p) != d] + gone)
    late = sorted(_modified_after([p for p in hashes if p != main_key], compile_started))
    if deps is None:
        cap_ok, cap_why = False, ("phase A's dependency scan (nvcc -M) failed, so the input set of the "
                                  "translation unit is unknown — an unknown input cannot be proven unchanged")
    elif unreadable:
        cap_ok, cap_why = False, ("phase A could not read %s to record its content" % _name_list(unreadable))
    elif moved:
        cap_ok, cap_why = False, ("%s changed while phase A was compiling, so its cubin describes a "
                                  "translation unit that was already superseded" % _name_list(moved))
    elif main_before is None or hashes.get(main_key) != main_before:
        cap_ok, cap_why = False, ("the main source changed while phase A was compiling it"
                                  if main_before is not None
                                  else "the main source could not be read before the compile started")
    elif late:
        cap_ok, cap_why = False, ("%s was written after phase A's compile started, so what the compiler read "
                                  "and what was hashed may be different bytes" % _name_list(late))
    else:
        cap_ok, cap_why = True, ""
    return UnsplitOriginal(cubin=cubin, arch=arch, opt="-O3", flags=tuple(compile_extra), hashes=hashes,
                           complete=cap_ok, reason=cap_why, cubin_sha=_content_sha256(cubin))


def _adopt_wait_s() -> float:
    try:
        return float(os.environ.get("KSCOPE_ADOPT_WAIT_S", "900"))
    except ValueError:
        return 900.0


def _timed(box: dict, key: str, fn, *a, **kw):
    t = time.monotonic()
    try:
        return fn(*a, **kw)
    finally:
        box[key] = _ms_since(t)


def _content_sha256(path: str) -> Optional[str]:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _hash_input_set(paths) -> tuple:
    """{path: sha256} of each input, and the inputs that do not read, each keyed and opened by
    its spelling (toolbox.spelled_path), as _unsplit_original looks the main source up."""
    out: Dict[str, str] = {}
    unreadable: List[str] = []
    for ap in dict.fromkeys(map(toolbox.spelled_path, paths)):
        if (d := _content_sha256(ap)) is None:
            unreadable.append(ap)
        else:
            out[ap] = d
    return out, unreadable


def _modified_after(paths, when: float) -> List[str]:
    def touched(p):
        try:
            st = os.stat(p)
        except OSError:
            return True
        return max(st.st_mtime, st.st_ctime) > when
    return [p for p in paths if touched(p)]


def _name_list(paths: List[str], limit: int = 3) -> str:
    shown = [os.path.basename(p) for p in sorted(paths)[:limit]]
    extra = len(paths) - len(shown)
    return ", ".join(shown) + (" and %d more" % extra if extra > 0 else "")


class UnsplitOriginal:
    """Phase A's compiled original and the content record phase B adopts it on."""
    __slots__ = ("cubin", "cubin_sha", "arch", "opt", "flags", "hashes", "complete", "reason")

    def __init__(self, cubin: str, arch: str, opt: str, flags, hashes: Dict[str, str], complete: bool,
                 reason: str = "", cubin_sha: Optional[str] = None):
        self.cubin, self.cubin_sha, self.arch, self.opt = cubin, cubin_sha, arch, opt
        self.flags, self.hashes, self.complete = tuple(flags), dict(hashes), bool(complete)
        self.reason = reason

    def unchanged(self) -> tuple:
        if not self.hashes:
            return False, ("phase A recorded no input content, so there is nothing to check the tree against")
        changed, gone = [], []
        for path, digest in self.hashes.items():
            if (now := _content_sha256(path)) is None:
                gone.append(path)
            elif now != digest:
                changed.append(path)
        if not (changed or gone):
            return True, ("all %d recorded input file(s) re-read and "
                          "byte-identical (sha256)" % len(self.hashes))
        what = []
        if changed:
            what.append("%s changed on disk (sha256 mismatch)" % _name_list(changed))
        if gone:
            what.append("%s could not be re-read" % _name_list(gone))
        return False, ("the translation unit is not what phase A compiled: " + "; ".join(what))

    def adoptable(self, arch: str, opt: str, flags) -> tuple:
        if not self.complete:
            return None, (self.reason or "phase A did not record a complete input set for its compile")
        if (arch, opt, tuple(flags)) != (self.arch, self.opt, self.flags):
            return None, ("phase B compiles the original with different flags than phase A did (%s %s %r vs "
                          "%s %s %r)" % (arch, opt, list(flags), self.arch, self.opt, list(self.flags)))
        if not os.path.isfile(self.cubin):
            return None, ("phase A's compiled original is no longer on disk (%s)" % self.cubin)
        if self.cubin_sha is not None and _content_sha256(self.cubin) != self.cubin_sha:
            return None, ("phase A's compiled original was replaced or "
                          "truncated on disk since it was compiled")
        ok, why = self.unchanged()
        if not ok:
            return None, why
        # No counts in this note: it is hashed into the version id, and the -M closure varies by host.
        return self.cubin, ("every input file of the translation unit (main source + the nvcc -M closure) "
                            "re-read and byte-identical to what phase A compiled (sha256)")


def _unsplit_file_set(main_rel: str, main_src: str, deps: Optional[List[str]], root: str,
                      notes: List[str]) -> List[dict]:
    files = [{"path": main_rel, "orig_source": main_src, "split_source": main_src}]
    if deps is None:
        notes.append("phase A: the dependency scan (nvcc -M) failed, so this artifact lists only the main "
                     "file; the full artifact will list every project file of the translation unit")
        return files
    main_real = os.path.realpath(os.path.join(root, main_rel))
    root_pfx = root.rstrip(os.sep) + os.sep
    from rsi_core.serve_mode import local_memo_path
    unread = []
    for dep in deps:
        real = os.path.realpath(dep)
        if real == main_real or not real.startswith(root_pfx) or local_memo_path(real):
            continue
        try:
            # one that is not UTF-8 is refused by name (source_text.py), as phase B's split refuses it
            text = source_text.read_text(real, os.path.relpath(real, root))
        except OSError:
            unread.append(os.path.relpath(real, root))
            continue
        files.append({"path": os.path.relpath(real, root), "orig_source": text, "split_source": text})
    if unread:
        notes.append("phase A: could not read project file(s) " + ", ".join(sorted(unread))
                     + " named by the dependency scan — they are omitted from files[]")
    return files


#: the most compilers a build's wave runs at once: the cubin, the PTX and the dependency scan. A shared
#: serve counts a recompile at its fork gate as this many CPUs (serve/fair_forks.py:op_demand)
COMPILE_WAVE_JOBS = 3


def build_artifact_unsplit(src_path: str, **kw) -> dict:
    """Phase A: the source compiled as written; nothing split, nothing verified."""
    return _build_artifact_unsplit(src_path, **kw)[0]


def quick_split(src_path: str, cubin: str, ptx: Optional[str] = None, **kw) -> dict:
    """Quick Split Mode on top of a phase A that already compiled the source: the artifact@1 whose
    SASS is ``cubin``, phase A's compile of ``src_path`` (build_artifact_unsplit's ``out_cubin``),
    with ``ptx`` its PTX text (phase A's ``ptx_source``; None shows none), and whose rows are placed
    by one compile of the all-split tree (docs/VERIFY_MODES.md "What a quick build runs"). Only the
    parse, that compile, its listing and the row alignment run: the source is not compiled again.

    ``kw`` are build_artifact's keywords: its ``workdir``, and the flags phase A compiled with
    (``arch``, ``opt_ptxas``, ``nvcc_flags``, ``defines``, ``includes``, ``project_root``), which
    the caller keeps the same. With ``original_ready``, the parse and the split's compile start at
    once, beside the phase A that is still writing ``cubin``, which is read once it returns
    (serve/guest_build.py). Under serve_mode.request_scope(True) it keeps nothing outside the
    workdir; run it in phase A's serve_mode.batch_memo(), so the listing and dataflow of the same
    cubin come from that batch's memos rather than being made again."""
    return build_artifact(src_path, verify_identity=False, quick=True, phase_a=(cubin, ptx), **kw)


def _build_artifact_unsplit(src_path: str, arch: str = "sm_89", opt_ptxas: str = "-O3", workdir: str = "work",
                            tree_form: bool = False, project_root: Optional[str] = None, includes: Optional[List[str]] = None,
                            max_library_files: int = 64, max_library_bytes: int = 2_000_000,
                            trace_dir: Optional[str] = None, nvcc_flags: Optional[List[str]] = None,
                            defines: Optional[List[str]] = None, lineinfo_mode: str = "project-first",
                            lineinfo_files: Optional[List[str]] = None, out_cubin: Optional[str] = None,
                            deps_hint: Optional[tuple] = None, want_ptx: Optional[bool] = True,
                            proof_link: Optional[str] = None, cancel=None,
                            pending: Optional[list] = None, on_original=None,
                            embed_roots: Optional[List[str]] = None, library_policy=None) -> tuple:
    # pending: where a wave left unjoined puts its siblings that still run (PhasedBuild.join_pending)
    # on_original(record or None): the original's adoption record, the moment the compile and the
    # input hashes are done, before the PTX and the disassembly (PhasedBuild._original_compiled)
    stages: Dict[str, int] = {}
    t_all = time.monotonic()
    want_ptx = want_ptx is not False            # only a literal False skips PTX, as the serve reads it
    name = _kernel_name(src_path)
    nvcc_flags = verify._apply_defines(
        with_default_math(None) if nvcc_flags is None else nvcc_flags, defines)
    xf: List[str] = nvtools.split_search_lists(nvcc_flags)     # on the command lines; the artifact keeps nvcc_flags
    root = os.path.realpath(project_root or os.path.dirname(os.path.abspath(src_path)))
    # the compile, the PTX and the dependency scan search what phase B's parse and proof search
    includes = verify.search_dirs(includes, root)
    inc_flags = [x for d in includes for x in ("-I", d)]
    orig_extra = unsplit_compile_flags(xf, opt_ptxas, includes)
    kdir = build_dir(workdir, src_path, tree_form)
    os.makedirs(kdir, exist_ok=True)
    cubin = out_cubin or os.path.join(kdir, "unsplit.cubin")
    # Phase A's cubin is the proof's original side, so it compiles through the link phase B will use; the
    # dependency scan stays on real paths, which the content record re-reads later.
    compile_src, compile_extra = src_path, orig_extra
    if proof_link is not None:
        try:
            verify.point_proof_link(proof_link, root)
            try:
                _rel = os.path.relpath(os.path.realpath(src_path), root)
            except ValueError:
                _rel = os.path.basename(src_path)
            compile_src = os.path.join(proof_link, _rel)
            compile_extra = verify.linked_search_flags(orig_extra, root, proof_link, includes)
        except OSError:
            compile_src, compile_extra = src_path, orig_extra
    try:
        main_rel = os.path.relpath(os.path.realpath(src_path), root)
    except ValueError:
        main_rel = os.path.basename(src_path)
    # The main file is refused by name here when it is not UTF-8 (source_text.py), though the proof
    # root's compile of the original bytes may already have run beside this. A header that is not UTF-8
    # is refused once a compile fails on it (not_utf8_in_failure), or else by _unsplit_file_set.
    orig_src = source_text.read_text(src_path, main_rel)
    notes = ["phase A (unsplit fast path): the source was compiled exactly as written — this %s is real, but "
             "lineinfo is at nvcc's STATEMENT granularity, no sub-expression parts exist yet and NOTHING has "
             "been verified.  The split + sub-expression mapping + split-vs-unsplit machine-code identity "
             "proof (phase B) replaces this artifact when it "
             "finishes." % ("SASS/PTX" if want_ptx else "SASS")]
    # A digest before and after the compile proves the server did not rewrite the source mid-read.
    main_before = _content_sha256(src_path)
    stages["setup_ms"] = _ms_since(t_all)
    # A request-unique PTX temp, renamed only on the joined path: an abandoned late nvcc -ptx must not
    # overwrite what a later request wrote.
    ptx_final = os.path.join(kdir, "unsplit.ptx")
    with contextlib.suppress(OSError):
        for _st in os.listdir(kdir):
            if _st.startswith("unsplit.ptx.") and _st.endswith(".tmp"):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(kdir, _st))
    ptx_tmp = "%s.%s.tmp" % (ptx_final, uuid.uuid4().hex[:12])
    # The compile through phase B's link keeps its PTX (proof_link.original_ptx): phase B takes it for a
    # split tree that is the original's bytes, and phase A shows it, so no nvcc -ptx runs beside it.
    kept_ptx = (original_ptx(cubin) if proof_link is not None and nvtools.can_retain_ptx(compile_extra)
                else None)
    t_wave, compile_started = time.monotonic(), time.time()
    ex, joined, wave = _cf.ThreadPoolExecutor(
        max_workers=COMPILE_WAVE_JOBS if want_ptx else COMPILE_WAVE_JOBS - 1), [False], []
    with _stages.span("wave"), contextlib.ExitStack() as _pool_guard:
        # A cancelled wave waits for its siblings, whose own cancel polls kill their compilers
        # within 50 ms. One left unjoined (the first error answers at once) hands the siblings that
        # still run to ``pending``. Either way the PTX temp goes once its compile is done, so no
        # compile or file of the wave outlives it. The callbacks run last first: the shutdown,
        # then the settle.
        _pool_guard.callback(_settle_wave, wave, ptx_tmp, pending, joined)
        _pool_guard.callback(lambda: ex.shutdown(wait=bool(cancel is not None and cancel()),
                                                 cancel_futures=not joined[0]))
        # carried, so ptxas's record of this cubin lands in the kernel's own verdict store: phase B can
        # serve these very bytes (a same tree), and a memo hit then reads them verified there
        f_cubin = ex.submit(_timed, stages, "compile_ms", product_cache.carry(nvtools.compile_cubin),
                            compile_src, cubin, arch=arch, opt="-O3", extra=compile_extra, cancel=cancel,
                            **({"ptx_path": kept_ptx} if kept_ptx else {}))
        f_ptx = (ex.submit(_timed, stages, "ptx_ms", nvtools.compile_parse_ptx, src_path, ptx_tmp, arch=arch,
                           include_labels=True, extra=inc_flags + xf, cancel=cancel)
                 if want_ptx and not kept_ptx else None)
        wave[:] = [f_ptx, f_cubin]
        if callable(deps_hint):
            def _join_or_scan(fn=deps_hint):
                h = _deps_from_hint(fn(), arch, "-O3", orig_extra)
                return h if h is not None else nvtools.scan_dependencies(src_path, arch=arch, opt="-O3",
                                                                         extra=orig_extra, cancel=cancel)
            hinted = None
            f_deps = ex.submit(_timed, stages, "deps_ms", _join_or_scan)
        else:
            hinted = _deps_from_hint(deps_hint, arch, "-O3", orig_extra)
            f_deps = (_finished(hinted) if hinted is not None
                      else ex.submit(_timed, stages, "deps_ms", nvtools.scan_dependencies, src_path,
                                     arch=arch, opt="-O3", extra=orig_extra, cancel=cancel))
        if hinted is not None:
            stages["deps_ms"] = 0
        def _deps_then_hash():
            d = f_deps.result()
            t_h = time.monotonic()
            h, unr = _hash_input_set([src_path] + list(d or []))
            return d, h, unr, _ms_since(t_h)
        f_pre = ex.submit(_deps_then_hash)
        wave += [f_deps, f_pre]
        # First error wins: a failed compile answers now and abandons its siblings unjoined.
        rc = f_cubin.result()
        if cancel is not None and (rc.returncode == -9 or cancel()):
            from .verify import BuildCancelled
            raise BuildCancelled("phase A cancelled at the compile wave")
        if rc.returncode != 0:
            not_utf8_in_failure(rc.stderr, root, [os.path.dirname(os.path.abspath(compile_src))])
            deps, hashes, unreadable = None, {}, []
            recheck, gone = {}, []
            ptx_src, ptx_insns = None, []
            notes.append("phase A: the compile failed — first error wins: the concurrent dependency scan%s "
                         "abandoned unjoined rather than making the error wait, so this artifact lists only "
                         "the main file and its ptx_source is null (result not read, not \"ran and produced "
                         "nothing\")" % (" and nvcc -ptx were" if f_ptx is not None else " was"))
            files = [{"path": main_rel, "orig_source": orig_src, "split_source": orig_src}]
        else:
            deps, hashes, unreadable, h_ms = f_pre.result()
            stages["hash_ms"] = h_ms
            t_hash = time.monotonic()
            recheck, gone = _hash_input_set(list(hashes))
            stages["hash_ms"] += _ms_since(t_hash)
            files = _unsplit_file_set(main_rel, orig_src, deps, root, notes)
            original = _unsplit_original(rc, cubin, arch, compile_extra, deps, hashes, unreadable,
                                         recheck, gone, src_path, main_before, compile_started)
            kept = None
            if want_ptx and kept_ptx:
                # read before the offer below, after which phase B may move the file
                with contextlib.suppress(OSError), open(kept_ptx) as fh:
                    kept = _real_tree_spelling(fh.read(), proof_link, root)
            if on_original is not None:
                with contextlib.suppress(Exception):
                    on_original(original)
            if not want_ptx:
                ptx_src, ptx_insns = None, []
                notes.append("phase A: nvcc -ptx was NOT run — the caller said nothing is displaying PTX "
                             "(want_ptx=False), so phase A skipped that compile.  Phase B compiles PTX "
                             "unconditionally; it arrives with the full artifact.")
            else:
                try:
                    if f_ptx is None:
                        ptx_src, ptx_insns = kept, nvtools.parse_ptx(kept or "", include_labels=True)
                    else:
                        ptx_src, ptx_insns = f_ptx.result()
                        if os.path.exists(ptx_tmp):
                            os.replace(ptx_tmp, ptx_final)
                except Exception as e:
                    ptx_src, ptx_insns = None, []
                    notes.append("phase A: nvcc -ptx raised (%s) — the PTX pane is empty until phase B" % e)
                if ptx_src is None:
                    ptx_insns = []
                    if not any("nvcc -ptx" in n for n in notes):
                        notes.append("phase A: nvcc -ptx produced no output — the PTX pane is empty until "
                                     "phase B fills it")
            joined[0] = True
    stages["wave_ms"] = _ms_since(t_wave)
    compiled = rc.returncode == 0
    if not compiled:
        stages = dict(stages)
        original = None
        if on_original is not None:
            with contextlib.suppress(Exception):
                on_original(None)
    funcs, library_files, library_index = {}, [], []
    if compiled:
        t_dis = time.monotonic()
        obf, sbf, plr_tables, plr_errors, path_map = _disassemble_pair(cubin, cubin, cancel=cancel)
        if proof_link is not None:
            # This cubin was compiled from the original tree, so its sources are read there, never
            # through the link, which a manual side build may point at the split tree once this
            # compile has returned (verify.LinkedSplit).
            under_link = os.path.abspath(proof_link) + os.sep

            def _in_tree(p: str) -> str:
                a = os.path.abspath(p)
                return os.path.join(root, a[len(under_link):]) if a.startswith(under_link) else p
            path_map = {base: {_in_tree(p) for p in paths} for base, paths in path_map.items()}
        stages["disasm_ms"] = _ms_since(t_dis)
        _code_key = sassflow._nondebug_sha(cubin)
        with _stages.span("artifact"):
            t_art = time.monotonic()
            pbf = nvtools.by_function(ptx_insns)
            project_bases = {os.path.basename(f["path"]) for f in files}
            project_paths = project_path_index((root, proof_link), files)
            unlinkable_bases = _project_first_bases(sbf, obf, project_bases, path_map, project_paths,
                                                    lineinfo_mode=lineinfo_mode,
                                                    lineinfo_files=lineinfo_files, notes=notes, detail=False)
            drop_library_frames(library_policy, (sbf, obf), project_bases)
            unknown = unplaceable_bases(mark_unplaceable(files))
            if (unplaced_note := unplaceable_note(files)):
                notes.append(unplaced_note)
            calibration = None
            for fn in dict.fromkeys(list(obf) + list(sbf)):
                split_ins = sbf.get(fn, [])
                flow, flow_notes = _flow_cached(_code_key, fn, split_ins, plr_tables.get(fn),
                                                plr_errors.get(fn, plr_errors.get("*")))
                notes += flow_notes
                split_json = _insns_json(split_ins, {})
                _check_cancel(cancel, "the latency model of %r" % fn)
                ftrace = _validated_trace_for(fn, trace_dir, orig_src, notes)
                if flow is not None and calibration is None:
                    calibration = _latency_calibration(arch)
                lat, lat_notes = _latency_cached(_code_key, fn, split_json,
                                                 flow, ftrace, [], arch, calibration)
                notes += ["latency[%s]: %s" % (fn, n) for n in lat_notes]
                funcs[fn] = {"orig_insns": _insns_json(obf.get(fn, [])), "split_insns": split_json,
                             "ptx_insns": _ptx_insns_json(pbf.get(fn, []), {}),
                             "register_map": regmap.build_register_map([], split_ins), "flow": flow,
                             "latency": lat, "attribution": _attribution_stats(
                                 split_json, project_bases, frozenset(unlinkable_bases) | unknown,
                                 unknown_bases=unknown)}
            library_files, library_index, lib_notes = _collect_library_files(
                sbf, path_map, project_bases, max_files=max_library_files,
                max_bytes=max_library_bytes, project_paths=project_paths, embed_roots=embed_roots, library_policy=library_policy)
            notes += lib_notes
            stages["artifact_ms"] = _ms_since(t_art)
    stages["total_ms"] = _ms_since(t_all)
    return {**_unsplit_record(
        name=name, arch=arch, opt_ptxas=opt_ptxas, xf=list(nvcc_flags), lineinfo_mode=lineinfo_mode,
        lineinfo_files=lineinfo_files, compiled=compiled,
        compile_stderr="" if compiled else nvtools.clip_stderr(rc.stderr), orig_src=orig_src,
        files=files, ptx_source=((ptx_src or "") if (want_ptx and compiled) else None), notes=notes,
        funcs=funcs, library_files=library_files, library_index=library_index),
        **depth_mark(library_policy)}, original, stages


def _unsplit_record(*, name: str, arch: str, opt_ptxas: str, xf: List[str], lineinfo_mode: str,
                    lineinfo_files: Optional[List[str]], compiled: bool, compile_stderr: str,
                    orig_src: str, files: List[dict], ptx_source: Optional[str], notes: List[str],
                    funcs: dict, library_files: list, library_index: list) -> dict:
    """Phase A's artifact@1, one shape whether phase A compiled it or the proof's original side
    failed first (``unsplit_failure_artifact``)."""
    return {"schema": "lineinfo-split/artifact@1", "phase": "unsplit", "upgrade_pending": True,
            "kernel": name, "arch": arch, "ptxas_opt": opt_ptxas, "nvcc_flags": xf,
            "lineinfo_mode": lineinfo_mode,
            **({"lineinfo_files": list(lineinfo_files)} if lineinfo_files else {}), "compiled": compiled,
            "verified": False, "compile_stderr": compile_stderr,
            "orig_source": orig_src, "split_source": orig_src, "files": files,
            "parse_mode": "",
            "ptx_source": ptx_source, "parts": [],
            "split_builtin_reads": False, "split_inline_helpers": False,
            "split_reverted": _split_reverted_record([]), "deps_method": regmap.DEPS_METHOD,
            "stmts_transformed": 0, "stmts_skipped": 0, "notes": notes, "functions": funcs,
            "equivalence": None, "library_files": library_files,
            "library_files_index": library_index}


def _real_tree_spelling(text: str, link: str, root: str) -> str:
    """nvcc's text with the proof link spelled as the tree it pointed at: the link is gone once the
    build returns, and a CLI or MCP reader of build_artifact's stderr reads the paths raw. Only the
    link root and its "/" change, so every path, the main file's included, becomes the real path of
    the same file, whatever follows it."""
    if not text or not link:
        return text or ""
    return text.replace(link.rstrip(os.sep) + os.sep, root.rstrip(os.sep) + os.sep)


# nvcc's "file(line): error ..." and "file(line): warning ..." lines
_COMPILER_NAMES_FILE = re.compile(r"^(.+?)\(\d+\): (?:error|warning|catastrophic error)", re.M)


def not_utf8_in_failure(stderr: str, root: str, bases: List[str]) -> None:
    """Raise source_text.SourceNotUtf8 for the first project file under ``root`` that a failed
    compile's ``stderr`` names and that is not UTF-8, so the person hears that file's name, line and
    byte rather than nvcc's "invalid multibyte character sequence". A relative name is taken
    from each of ``bases``; a file outside the project, or one that cannot be read, is passed over."""
    root_pfx = os.path.realpath(root).rstrip(os.sep) + os.sep
    if root_pfx == os.sep:
        return                                # every file is under "/": no project to tell apart
    seen = set()
    for m in _COMPILER_NAMES_FILE.finditer(stderr or ""):
        named = m.group(1).strip()
        # nvcc names a file as it reached it: from the including file's directory, an include
        # directory, or its own working directory (a relative main file or -I)
        for base in ([""] if os.path.isabs(named) else list(bases) + [os.getcwd()]):
            real = os.path.realpath(os.path.join(base, named))
            if real in seen or not real.startswith(root_pfx) or not os.path.isfile(real):
                continue
            seen.add(real)
            try:
                with open(real, "rb") as f:
                    source_text.utf8_text(f.read(), os.path.relpath(real, root_pfx))
            except OSError:
                pass


def unsplit_failure_artifact(src_path: str, stderr: str, orig_src: str, arch: str = "sm_89",
                             opt_ptxas: str = "-O3",
                             project_root: Optional[str] = None, nvcc_flags: Optional[List[str]] = None,
                             defines: Optional[List[str]] = None, lineinfo_mode: str = "project-first",
                             lineinfo_files: Optional[List[str]] = None) -> dict:
    """Phase A's failed artifact, built from the stderr of the proof's original-side compile and the
    source text that compile read.

    That compile runs phase A's own argv through the same link (adoption depends on it), so its
    stderr is the text phase A would return, and phase A need not compile the source again."""
    xf = list(verify._apply_defines(with_default_math(None) if nvcc_flags is None else nvcc_flags,
                                    defines))
    root = os.path.realpath(project_root or os.path.dirname(os.path.abspath(src_path)))
    try:
        main_rel = os.path.relpath(os.path.realpath(src_path), root)
    except ValueError:
        main_rel = os.path.basename(src_path)
    notes = ["phase A: no compile of its own ran — the identity proof's original-side compile, which "
             "runs phase A's argv through the same link, failed first, so its stderr is this answer"]
    return _unsplit_record(
        name=_kernel_name(src_path), arch=arch, opt_ptxas=opt_ptxas, xf=xf,
        lineinfo_mode=lineinfo_mode, lineinfo_files=lineinfo_files, compiled=False,
        compile_stderr=nvtools.clip_stderr(stderr), orig_src=orig_src,
        files=[{"path": main_rel, "orig_source": orig_src, "split_source": orig_src}],
        ptx_source=None, notes=notes, funcs={}, library_files=[], library_index=[])


_BUILD_ARTIFACT_PARAMS = frozenset(
    n for n, p in __import__("inspect").signature(build_artifact).parameters.items()
    if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY))


def phase_a_cubin_path(src_path: str, workdir: Optional[str], tree_form: bool = False) -> str:
    """Where a phased build of ``src_path`` in ``workdir`` writes its phase-A (unsplit) cubin,
    which a pending run runs: under the directory named for its main source, so a tree build's
    (a project target's) is one level down (serve/run/gates.py)."""
    return os.path.join(build_dir(workdir, src_path, tree_form), "phase_a.orig.cubin")


class PhasedBuild:
    """Phase A and phase B of one source, sharing one proof link and the adoption record."""
    _OWN_KWARGS = frozenset(("adopt_original", "cancel", "on_parts_view", "on_orig_cubin", "verify_identity",
                             "proof_link", "parts_first", "on_orig_failed", "on_verdict",
                             "linked_split", "original_listed", "preview"))
    _PHASE_A_KWARGS = frozenset(("want_ptx",))
    # the build keywords phase A's compile and its failure artifact read; the rest (the split's and
    # the proof's) are phase B's alone
    _UNSPLIT_KWARGS = frozenset(("arch", "opt_ptxas", "workdir", "tree_form", "project_root", "includes",
                                 "max_library_files", "max_library_bytes", "trace_dir", "nvcc_flags",
                                 "defines", "lineinfo_mode", "lineinfo_files", "embed_roots", "library_policy"))
    _FAILURE_KWARGS = frozenset(("arch", "opt_ptxas", "project_root", "nvcc_flags", "defines",
                                 "lineinfo_mode", "lineinfo_files"))
    deps_hint = on_parts_view = on_orig_cubin = original = external_cancel = parts_first = None
    # build_artifact's preview: the serve sets it for a split-first build the page shows whole
    preview = False
    # on_verdict(verdict): phase B's identity proof returned (build_artifact)
    on_verdict = None
    # on_orig_failed(): phase B's original-side compile failed by nvcc's own exit (split-first)
    on_orig_failed = _orig_failure = _orig_failure_src = None
    _orig_fired = _closed = _expect_a = _a_started = _a_copied = False
    _release_link = True

    @classmethod
    def supported_kwargs(cls) -> frozenset:
        # read from build_artifact's real signature: a test's (src_path, **kw) fake must not shrink it
        return frozenset(n for n in _BUILD_ARTIFACT_PARAMS if n != "src_path"
                         and n not in cls._OWN_KWARGS) | cls._PHASE_A_KWARGS

    def __init__(self, src_path: str, **kw):
        if unknown := set(kw) - self.supported_kwargs():
            raise TypeError("PhasedBuild() got unexpected keyword argument(s) %s; supported: "
                            "%s" % (", ".join(sorted(unknown)), ", ".join(sorted(self.supported_kwargs()))))
        self.src_path = src_path
        self.a_kw = {k: kw.pop(k) for k in list(kw) if k in self._PHASE_A_KWARGS}
        self.kw = dict(kw)
        self._stack = contextlib.ExitStack()
        kdir = build_dir(self.kw.get("workdir"), src_path, self.kw.get("tree_form", False))
        self._cubin = phase_a_cubin_path(src_path, self.kw.get("workdir"), self.kw.get("tree_form", False))
        # one link for both phases: phase B's adoption vector matches only the link phase A compiled through
        self._proof_link = verify.mint_proof_link(kdir)
        self._stack.callback(self._release_proof_link)
        self.phase_a_stages: Dict[str, int] = {}
        self._cancel, self._original_ready = threading.Event(), threading.Event()
        # phase A's original once compiled and hashed (_original_recorded), before its disassembly
        self._a_recorded, self._a_original = threading.Event(), None
        # when the proof's waits for phase A give up (_original_when_ready sets it, _original_listed reads it)
        self._adopt_deadline: Optional[float] = None
        # only once phase A's compile has returned (_original_recorded), never from its finally,
        # which a phase A that raised with its compile still running also reaches
        self._a_compiled = threading.Event()
        # a manual side build's split through the link, once phase A has recorded its compile
        self._linked_split = verify.LinkedSplit(self._a_compiled.is_set)
        self._orig_lock = threading.Lock()
        # the compiles a phase A that answered its first error at once left running
        self._pending: List[_cf.Future] = []

    @property
    def closed(self) -> bool:
        return self._closed

    def usable(self) -> bool:
        return not self._closed

    def _check_usable(self, what: str) -> None:
        if self._closed:
            raise RuntimeError("PhasedBuild.%s() on a closed build: its disassembly-memo scope was already "
                               "released.  Ask usable() first, and start a new PhasedBuild for a new "
                               "request." % what)

    def phase_a(self) -> dict:
        self._check_usable("phase_a")
        # from here phase A's own compile writes the phase-A cubin, so phase B's original never does
        with self._orig_lock:
            self._a_started = True
        try:
            art, self.original, self.phase_a_stages = _build_artifact_unsplit(
                self.src_path, out_cubin=self._cubin, deps_hint=self.deps_hint,
                proof_link=self._proof_link, cancel=self._cancel.is_set, pending=self._pending,
                on_original=self._original_recorded, **self.a_kw, **self._kw_of(self._UNSPLIT_KWARGS))
            if isinstance(art, dict) and art.get("compiled") and os.path.isfile(self._cubin):
                self._fire_orig_cubin(self._cubin)
            return art
        finally:
            self._a_recorded.set()
            self._original_ready.set()

    def _original_recorded(self, rec) -> None:
        self._a_original = rec
        self._a_compiled.set()
        self._a_recorded.set()

    def _original_compiled(self, until=None) -> Optional["UnsplitOriginal"]:
        """Phase A's original as soon as phase A has compiled it and hashed its inputs, before its
        PTX and disassembly, for a build that shows no proof (the manual side build), or None:
        phase A recorded none, the build was cancelled, or ``until()`` says the caller stopped
        waiting. That caller compiles nothing until this returns (verify._take_phase_a_original),
        so it compiles no original of its own when phase A's can be taken, and its split compiles
        through the link only once phase A has recorded its compile (verify.LinkedSplit)."""
        return self._a_original if self._wait_for(self._a_recorded, until) else None

    def _wait_for(self, event: threading.Event, give_up=None) -> bool:
        """Wait for ``event`` -> whether it came before a cancel or ``give_up()``."""
        while not event.wait(0.02):
            if self._phase_b_cancel() or (give_up is not None and give_up()):
                return False
        return True

    def _fire_orig_cubin(self, path: str) -> None:
        """The build's first original cubin compiled: phase A's, or phase B's original side. Where
        phase A does not compile (split-first), phase B's becomes the phase-A cubin; then the armed
        early run starts on it."""
        with self._orig_lock:
            if self._cancel.is_set():
                return
            if path != self._cubin and not self._a_started and not self._a_copied:
                # the previous build's file goes first, so a copy that fails leaves none (a phase-A
                # run then refuses) rather than another program the marker would vouch for; the
                # first view calls again, so a failed copy is retried once
                with contextlib.suppress(OSError):
                    os.unlink(self._cubin)
                with contextlib.suppress(OSError):
                    _replace_with_copy(path, self._cubin)
                    self._a_copied = True
            if self._orig_fired:
                return
            self._orig_fired = True
        cb = self.on_orig_cubin
        if cb is not None:
            with contextlib.suppress(Exception):
                cb(path)

    def _fire_orig_failed(self, result) -> None:
        if self._cancel.is_set() or self._orig_failure is not None:
            return
        # The text that compile read: the verifier took it right after the first compile and
        # found it unchanged after the probe. Without it (a caller that did not take it), it is
        # read now, on the compile thread; a read that fails fires nothing, so phase A's own
        # compile answers and its read reports the error.
        text = getattr(result, "lis_source_text", None)
        if not isinstance(text, str):
            try:
                with open(self.src_path) as fh:
                    text = fh.read()
            except (OSError, UnicodeDecodeError):
                return
        self._orig_failure_src = text
        self._orig_failure = result
        cb = self.on_orig_failed
        if cb is not None:
            with contextlib.suppress(Exception):
                cb()

    def original_failure(self) -> Optional[dict]:
        """Phase A's failed artifact from phase B's failed original-side compile, or None."""
        r = self._orig_failure
        if r is None:
            return None
        # a project file that is not UTF-8 is the answer by name, never nvcc's words for it
        root = self.kw.get("project_root") or os.path.dirname(os.path.abspath(self.src_path))
        not_utf8_in_failure(r.stderr, root, [os.path.dirname(os.path.abspath(self.src_path)), root])
        return unsplit_failure_artifact(self.src_path, r.stderr or "", self._orig_failure_src,
                                        **self._kw_of(self._FAILURE_KWARGS))

    def _kw_of(self, names: frozenset) -> dict:
        return {k: v for k, v in self.kw.items() if k in names}

    def no_phase_a(self) -> None:
        self._expect_a = False
        self._original_ready.set()

    def expect_phase_a(self) -> None:
        self._expect_a = True

    def _original_when_ready(self, until=None) -> Optional["UnsplitOriginal"]:
        """Phase A's original for the proof, or None. It is taken once phase A has compiled it and
        recorded its inputs (_original_recorded), so the split compiles beside the rest of phase A,
        which reads nothing through the link after its compile (LinkedSplit's flip rule); a 7 MB
        megakernel's view held a synchronous build's split compile back by 49 s on a loaded box,
        and a small twin's by 0.46 s of phase A's disassembly. The proof's listings wait for that
        disassembly instead (_original_listed). ``until()`` says the caller stopped waiting, as for
        _original_compiled."""
        if self.original is None and self._expect_a:
            # one deadline for this wait and the twin's (_original_listed), so the two together wait no
            # longer than _adopt_wait_s(), as the one wait they replace did
            self._adopt_deadline = deadline = time.monotonic() + _adopt_wait_s()
            self._wait_for(self._a_recorded,
                           lambda: time.monotonic() >= deadline or (until is not None and until()))
        return self._a_original

    def _original_listed(self) -> None:
        """Called by the proof after it asked to adopt phase A's original and compiled the split,
        before it reads either side's listing (proof_link.compile_linked_pair). An original whose split
        may be its twin (nvtools.may_have_twin) waits here for phase A to end, so the split's
        listings render from the -gi -hex listing phase A's view ran (nvtools.renders_split)
        rather than run a pass of their own."""
        if self._a_original is not None and nvtools.may_have_twin(self._a_original.cubin):
            deadline = self._adopt_deadline or time.monotonic() + _adopt_wait_s()
            self._wait_for(self._original_ready, lambda: time.monotonic() >= deadline)

    def _phase_b_cancel(self) -> bool:
        if self._cancel.is_set():
            return True
        ext = self.external_cancel
        if ext is None:
            return False
        try:
            return bool(ext())
        except Exception:
            return False

    def phase_b(self) -> dict:
        """The full split, verified artifact: build_artifact's, plus the note on the original side.

        A verbatim or quick build (verify "off" or "quick", ``verbatim`` or ``quick`` among the build
        keywords) is nvcc's compile of the source as written, with nothing to prove, so its finished
        artifact is also its one view: it goes to ``on_parts_view`` once assembled, as split-first's
        parts view does, and the build's collect only saves it."""
        self._check_usable("phase_b")
        if not (self.kw.get("verbatim") or self.kw.get("quick")):
            return self._split_build(self._phase_b_cancel)
        art = self._split_build(self._phase_b_cancel, verify_identity=False)
        if self.on_parts_view is not None and isinstance(art, dict) and art.get("compiled"):
            self.on_parts_view(art)
        return art

    def phase_b_view(self, cancel=None) -> dict:
        """The split view without the identity proof; never the artifact of record. Beside a phase A
        (a manual build), it compiles nothing until phase A has recorded its compile of the
        original or ended. Then its original side is phase A's when that passes the adoption's
        checks (_original_compiled), and its split compiles through the proof link when the link
        is free, for the upgrade's proof to take when it can (verify.LinkedSplit). A newer edit's
        stamp (``external_cancel``, where the serve sets one) stops it as it stops phase B, so a wait
        for phase A that the stamp ended is never followed by compiles beside phase A's."""
        self._check_usable("phase_b_view")
        own = self._phase_b_cancel
        return self._split_build((lambda: own() or cancel()) if cancel is not None else own,
                                 verify_identity=False,
                                 adopt=self._original_compiled if self._expect_a else None,
                                 linked_split=self._linked_split if self._expect_a else None)

    def _split_build(self, cancel, adopt=None, **extra) -> dict:
        # The verifier still compiles the original unless every recorded input re-reads identical.
        if adopt is None:
            adopt = (self._original_when_ready if (self.original is not None or self._expect_a)
                     else None)
            extra["original_listed"] = self._original_listed
        extra.setdefault("linked_split", self._linked_split)
        return build_artifact(self.src_path, adopt_original=adopt, cancel=cancel, **extra,
                              on_parts_view=self.on_parts_view, on_orig_cubin=self._fire_orig_cubin,
                              on_orig_failed=self._fire_orig_failed, on_verdict=self.on_verdict,
                              proof_link=self._proof_link, parts_first=self.parts_first,
                              preview=self.preview, **self.kw)

    def claim_linked_split(self, until) -> bool:
        """The upgrade's, before it cancels the manual side build: wait for a split compile
        through the link that runs now to end rather than be killed by that cancel, and have the
        side build stop right after it (verify.LinkedSplit.claim) -> whether none runs now. False
        means the wait ended first, on ``until()``, this build's cancel or a newer edit of its
        source (``external_cancel``, where the serve sets one)."""
        return self._linked_split.claim(lambda: self._phase_b_cancel() or until())

    def release_linked_split(self) -> None:
        """The upgrade's end of its claim, on its every exit (verify.LinkedSplit.release)."""
        self._linked_split.release()

    def request_cancel(self) -> None:
        self._cancel.set()

    def join_pending(self, timeout: float) -> bool:
        """Wait for the compiles phase A left running when it answered its first error at once
        -> whether they all ended (a cancel makes them end within 50 ms)."""
        _done, left = _cf.wait(list(self._pending), timeout=max(0.0, timeout))
        return not left

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def defer_link_release(self) -> None:
        self._release_link = False

    def _release_proof_link(self) -> None:
        if self._release_link:
            verify.release_proof_link(self._proof_link)

    def release_deferred_link(self) -> None:
        """Release the link :meth:`defer_link_release` kept, once no thread compiles under it."""
        if not self._release_link:
            self._release_link = True
            verify.release_proof_link(self._proof_link)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cancel.set()
            self._stack.close()

    def __enter__(self) -> "PhasedBuild":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _replace_with_copy(src: str, dst: str) -> None:
    """``dst`` becomes a copy of ``src`` in one rename, so a reader sees one file or the other
    (a derived build file: 0600 as before, and no fsync)."""
    with open(src, "rb") as inp, _rio.atomic_open(dst, fsync=False, create_mode=0o600) as out:
        shutil.copyfileobj(inp, out)


def _kernel_name(src_path: str) -> str:
    from .names import kernel_name_of_source
    return kernel_name_of_source(src_path)


def build_dir(workdir: Optional[str], src_path: str, tree_form: bool = False) -> str:
    """The folder a build of ``src_path`` writes its products in: a ``tree_form`` build's workdir
    is its kernel's own work directory (serve/recompile_prepare.py), so it names the folder through
    names.py:target_dir_name, and any other build's is its kernel's work directory itself."""
    from .names import target_dir_name
    name = _kernel_name(src_path)
    return os.path.join(workdir or "work", target_dir_name(name) if tree_form else name)


def build_copies(kdir: str) -> tuple:
    """Where a build in ``kdir`` (:func:`build_dir`) compiles its source tree other than in place:
    ``(the proof's shadow tree, the directory its proof links are minted in)``."""
    return os.path.join(kdir, "shadow"), kdir


def compiled_trees(workdir: Optional[str], src_path: str, tree_form: bool = False,
                   project_root: Optional[str] = None) -> tuple:
    """The directories a build's compiles read its source tree under, as their messages name it: the
    tree's root (``project_root``, else the source's directory), the shadow tree, and the proof links
    as a name ending in ``*`` (requote.QuoteContext.trees)."""
    shadow, links = build_copies(build_dir(workdir, src_path, tree_form))
    return (os.path.realpath(project_root or os.path.dirname(os.path.abspath(src_path))),
            shadow, os.path.join(links, verify.PROOF_LINK_PREFIX + "*"))


def _refuse_reserved(name: str, out_dir: Optional[str] = None) -> None:
    """Refuse a name the data dir keeps, and, with ``out_dir``, a build's scratch name for a kernel ``out_dir``
    does not hold yet. The batch pipeline's own build folder holds no ``<kernel>.cubin``, but a kernel it
    makes is one a serve build may make again, so it refuses where every other way to make a kernel does."""
    from . import items
    from .launch.records import new_kernel_scratch_error
    from .names import RESERVED_NAME_CODE, reserved_name_error
    why = reserved_name_error(name)
    if why is None and out_dir is not None:
        why = new_kernel_scratch_error(out_dir, name)
    if why is not None:
        raise items.ItemError(RESERVED_NAME_CODE, why)


def _refuse_sourceless(kernel: str, src_path: str, taken: Dict[str, str]) -> None:
    """Refuse a kernel name that a kernel without a source holds. The build writes
    ``<workdir>/<kernel>/`` under that name before an artifact name is chosen, so a
    ``<parent>__`` artifact name would still write into that kernel's work dir."""
    from . import items
    if taken.get(f"{kernel}.json") == "":
        raise items.ItemError(
            "name_taken", f"kernel {kernel!r} exists here and no batch build made it (an import or "
                          f"a kernel the serve built), so {src_path!r} will not overwrite it")


def _artifact_filename(kernel: str, src_path: str, used: Dict[str, str]) -> str:
    base = f"{kernel}.json"
    if base not in used:
        return base
    from .names import _sanitize_name
    parent = os.path.basename(os.path.dirname(os.path.abspath(src_path)))
    parent = _sanitize_name(parent) if parent else ""      # a kernel name, as _kernel_name's
    cand = f"{parent}__{kernel}.json" if parent else base
    if cand not in used:
        return cand
    i = 2
    while f"{parent}__{kernel}__{i}.json" in used:
        i += 1
    return f"{parent}__{kernel}__{i}.json"


def _taken_names(out_dir: str, sources, replace_index: bool) -> Dict[str, str]:
    """The artifact files this run must not overwrite, ``{file: source or ""}``: every picker
    row's file except a row this run's own sources made. A row without a source (an import, a
    kernel the serve built) is never this run's, so even ``replace_index`` keeps clear of it; a row
    of another source is taken only when the run merges into the index."""
    from . import catalog_heads
    try:
        rows = catalog_heads.picker_rows(out_dir)
    except Exception:                               # no item store here yet: nothing is taken
        return {}
    taken: Dict[str, str] = {}
    for e in rows:
        if not isinstance(e, dict) or not isinstance(e.get("file"), str):
            continue
        src = e.get("source")
        if not isinstance(src, str) or not src:
            taken[e["file"]] = ""
        elif src not in sources and not replace_index:
            taken[e["file"]] = src
    return taken


def run_pipeline(src_paths: List[str], arch: str = "sm_89", opt_ptxas: str = "-O3",
                 out_dir: str = "webui/data", workdir: str = "work", project_root: Optional[str] = None,
                 includes: Optional[List[str]] = None, trace_dir: Optional[str] = None, on_phase_a=None,
                 replace_index: bool = False, nvcc_flags: Optional[List[str]] = None) -> dict:
    """Build every source's artifact into out_dir and merge the catalog. A source whose kernel
    name the data dir keeps for itself (names.RESERVED_NAMES) refuses the whole run before anything
    is built or written, with ``items.ItemError`` code ``reserved_name``, and so does one whose
    kernel already exists without a source (an import, a kernel the serve built), with code
    ``name_taken``. A kernel of another source keeps its artifact: this source's goes in as
    ``<parent>__<kernel>.json`` (``_taken_names``, ``_artifact_filename``).

    Every selected kernel's family remains held from selection through its final write.
    Busy families are named in the result's refused list while the remaining sources build."""
    from . import items
    items.ensure_layout(out_dir)         # only a fresh or current authority is writable
    used: Dict[str, str] = _taken_names(out_dir, {os.path.relpath(sp) for sp in src_paths},
                                        replace_index)
    for sp in src_paths:
        _refuse_reserved(_kernel_name(sp), out_dir)
        _refuse_sourceless(_kernel_name(sp), sp, used)
    items.open_build_work(workdir)
    os.makedirs(out_dir, exist_ok=True)
    # index.json is the view of the kernels' picker heads (catalog_heads.py), in a static output dir
    # as in a serve's data dir, so the rows go into those heads
    from . import catalog_heads
    trace_dir, index = out_dir if trace_dir is None else trace_dir, []
    plan = []
    for sp in src_paths:
        fname = _artifact_filename(_kernel_name(sp), sp, used)
        used[fname] = sp
        _refuse_reserved(os.path.splitext(fname)[0])
        plan.append((sp, fname))
    refused: List[dict] = []
    with contextlib.ExitStack() as st:
        held = []
        for sp, fname in plan:
            k = os.path.splitext(fname)[0]
            try:
                st.enter_context(items.family.hold(out_dir, [k], what="the pipeline", blocking=False))
                held.append((sp, fname))
            except items.family.FamilyBusy as exc:
                refused.append({"kernel": k, "file": fname, "code": exc.code, "error": str(exc)})
        plan = held
        for sp, fname in plan:
            k = os.path.splitext(fname)[0]
            try:
                # a source that is not UTF-8 is refused by name before any compile reads it, rather
                # than once phase A's own read meets it
                source_text.refuse_if_not_utf8(sp, fname)
                # every write of one kernel (its work dir, artifact and picker row) under its
                # write lock, as its maker (items.heads.kernel_write)
                with items.heads.kernel_write(out_dir, k, maker=True):
                    index.append(_build_one(sp, fname, arch=arch, out_dir=out_dir,
                                            on_phase_a=on_phase_a,
                                            kw=dict(arch=arch, opt_ptxas=opt_ptxas,
                                                    workdir=workdir, project_root=project_root,
                                                    includes=includes, trace_dir=trace_dir,
                                                    nvcc_flags=nvcc_flags)))
            except items.ItemError as e:
                if e.code not in ("kernel_gone", "kernel_busy"):
                    raise
                refused.append({"kernel": k, "file": fname, "code": e.code, "error": str(e)})
            except source_text.SourceNotUtf8 as e:
                # a project file that is not UTF-8 refuses this source by name, and the rest still build
                refused.append({"kernel": k, "file": fname, "code": e.code, "error": str(e)})
    # a refused kernel's row is not this run's to drop
    mine = {e["file"] for e in index} | {r["file"] for r in refused}
    if replace_index:
        for row in catalog_heads.picker_rows(out_dir):
            if row.get("file") not in mine:
                catalog_heads.drop_picker_row(out_dir, catalog_heads.kernel_of_file(row["file"]))
    items.flush(out_dir)
    return {"kernels": index, "out_dir": out_dir, **({"refused": refused} if refused else {})}


def _build_one(sp: str, fname: str, *, arch: str, out_dir: str, on_phase_a, kw: dict) -> dict:
    """Build one source, write its artifact and its picker row -> its index row (run_pipeline,
    under the kernel's write lock)."""
    from . import catalog_heads
    source_name = _kernel_name(sp)
    if fname != source_name + ".json":
        kw = dict(kw, workdir=os.path.join(kw["workdir"], os.path.splitext(fname)[0]))
    if on_phase_a is None:
        art = build_artifact(sp, **kw)
    else:
        with PhasedBuild(sp, **kw) as pb:
            on_phase_a(sp, pb.phase_a())
            art = pb.phase_b()
    # the serve's refine recipe names host paths, and the CLI runs no refine
    art.pop("_split_refine", None)
    art["kernel"] = _kernel_name(sp)
    out_path = os.path.join(out_dir, fname)
    from .nofollow import atomic_output
    with atomic_output(out_path, "w") as f:
        json.dump(art, f)
    eq = art.get("equivalence")
    # kernelbox's source_sha16: a cross-tool join key, exact or none
    src_sha16 = hashlib.sha256(art["orig_source"].encode("utf-8")).hexdigest()[:16]
    row = {"kernel": art["kernel"], "arch": arch, "file": fname, "source": os.path.relpath(sp),
           "source_sha16": src_sha16, "compiled": art["compiled"],
           "identical": (eq["identical"] if eq else None),
           "stmts_transformed": art["stmts_transformed"], "bytes": os.path.getsize(out_path)}
    from . import versions
    versions.snapshot_version(out_dir, art, artifact_file=fname, index_entry=row,
                              cubin_path=os.path.join(build_dir(kw["workdir"], sp), "orig.cubin"))
    catalog_heads.put_picker_row(out_dir, row)
    return row


# A "//## File" line's first quoted path; the -g pass's -hex twin carries the same lines, so the
# listing is read raw, without stripping hex from every instruction row.
def _sass_source_paths(cubin: str) -> Dict[str, set]:
    """Every path the cubin's line table names, by what a row calls it (a library header's label,
    else the file name). An "inlined at" frame counts, or a same-named header outside the project
    seen only there would pass for the project's own."""
    table: Dict[str, set] = defaultdict(set)
    try:
        text = nvtools.nvdisasm_raw(cubin, _SOURCE_PATH_FLAGS)
    except nvtools.DisasmError:
        text = ""                          # a pass that failed names no paths, as it always did
    key = library_sources.file_key()
    for path in nvtools.line_table_paths(text):
        table[key(path)].add(path)
    return table


def _forget_products(data_dir) -> None:
    global _PRODUCT_EPOCH
    with _PRODUCT_MEMO_LOCK:
        _PRODUCT_EPOCH += 1
        if data_dir is None:
            _PRODUCT_MEMO.clear()
        else:
            root = os.path.realpath(data_dir)
            for key in list(_PRODUCT_MEMO):
                if len(key) == 4 and key[0] == "workspace" and key[1] == root:
                    _PRODUCT_MEMO.pop(key, None)


_items.on_forget_scope(_forget_products)
