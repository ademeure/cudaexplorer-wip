"""Versioned edited-cubin snapshots shared by textedit, reschedule and inline SASS."""
from __future__ import annotations

import concurrent.futures as _cf
import contextvars
import copy
import dataclasses
import functools
import json
import os
import re
import time
from typing import Optional

from .. import stages
from .validate import _OpConfig


def _artifact_addr(value):
    """Artifact/patch JSON address -> int, rejecting bool and malformed text."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return None
    return None


def _bounded_gi_disasm(cubin_path: str, file_key=None):
    """The base artifact's -gi -hex pass under KernelScope's nvdisasm bounds
    (nvtools.bounded_pass), through the door (a re-snapshot of the same bytes is a store hit). A
    pathological inline table refuses on the run's time bound or an allocation breach, never
    falling back to -g; other failures keep nvdisasm's rc and stderr."""
    from rsi_core import nvdisasm as nvd

    from .. import nvtools
    flags = nvtools.disasm_flags(encodings=True, inline_info=True)
    cmd = ("nvdisasm", *flags, cubin_path)
    try:
        o, bound, vcap_mb, timeout_s = nvtools.bounded_pass(cubin_path, flags)
    except nvd.Unavailable as e:
        raise nvtools.DisasmError(cubin_path, None, str(e), cmd) from e
    rc, stderr = o.returncode, str(o.stderr or "")
    if o.error not in (None, "error-lines"):
        if bound == "time":
            why = "exceeded %g s" % timeout_s
        elif bound == "memory":
            why = ("failed under the %d MB address-space cap (rc=%s)"
                   % (vcap_mb, rc))
        else:
            # a crash or a signal without nvdisasm's allocation words is no proof of a melt
            why = stderr or nvtools.DOOR_WHY.get(o.error, o.error)
            raise nvtools.DisasmError(cubin_path, rc, why, cmd)
        raise ValueError(
            "cannot snapshot variant: nvdisasm -gi %s on this cubin — "
            "its rewritten line table is pathological for nvdisasm: %s. "
            "cuda-edit line-map's auto probe drops such markers only from a "
            "table of 32 or more (CUDA_EDIT_LINEMAP_PROBE_MIN), so re-applying "
            "the patch to a smaller one writes the same table (%s)"
            % (why, nvtools.GI_MELT_WORDS, stderr.strip()[:200]))
    return nvtools.parse_disasm(o.text, include_labels=True,
                                encodings=True, file_key=file_key)


def snapshot_warms() -> tuple:
    """The snapshot's liveness pass, as a call that an inline-SASS apply makes on its output's path as soon
    as the bytes are final (kerneltools.sassedit.beside_verify). The snapshot that follows the apply then
    finds it in the door, or waits on its run. The snapshot's -gi -hex pass needs no warm, because the
    apply's oracle gate runs it (nvtools.lists_clean). None where the door keeps no listing for a later call
    in this process. On a box with a single nvdisasm slot, which the oracle gate would then wait for, the call
    runs nothing (_warm_with_room)."""
    from rsi_core import nvdisasm as nvd
    if not nvd.cache_on():
        return ()
    from .. import nvtools
    # the op's generation, read here on its own thread: the warm's thread is never joined, so a count it notes
    # after this op ended must not land in the next one
    return (functools.partial(_warm_with_room, flags=nvtools.PLR_FLAGS, gen=stages.generation()),)


def _warm_with_room(cubin: str, flags, gen=None) -> None:
    """nvtools.warm_disasm, on a box with at least two nvdisasm slots: one for the oracle gate's -gi -hex pass
    and one for this pass beside it. Two is every box's least (a Modal container's, a person's serve under
    a small cap), where waiting for four ran the liveness pass after the apply and cost a later patch about
    230 ms (docs/perf/EDIT_LOOP.md, section 13). The slot count reads the cgroup's
    memory files, whose open waited 0.06 to 3 s on a busy host, so it is asked here, on the warm's own
    thread beside the apply, and not on the op's thread before the engine starts. The count goes into the op's
    counters, so a build's STAGE lines say what slots its serve had (a person's serve pins the box's count at its
    start, personal_backend.pin_nvdisasm_slots), with no read of the box."""
    from rsi_core import nvdisasm as nvd
    slots = nvd.slots()
    stages.note_first(gen, nvdisasm_slots=slots)
    if slots < 2:
        return
    from .. import nvtools
    nvtools.warm_disasm(cubin, flags)


class Superseded(RuntimeError):
    """A replacement patch cancelled the snapshot at a lap boundary; nothing published."""


# nvdisasm numbers a function's labels in the order its branches first name them (.L_x_0, .L_x_1, ...), so an edit
# that adds, deletes or moves a branch can rename every later label, and a renamed branch can then read as another
# branch of its edit base. No way of pairing the labels again holds up: an edit that
# carries its edit base's line table by address, such as a text edit or a reschedule, and changed its branch rows
# leaves every row that names a label with no source line, since its line by address may be a neighbour's. Its rows
# are aligned with the label names masked, so the rows around a branch stay anchored, but no branch takes a place. An
# edit that keeps its branch rows as they were renamed no label, so its rows pair by their text as they are.
_LABEL_NAME = re.compile(r"\.L_x_\d+")


def _label_rows(texts: list) -> list:
    """The instruction texts that name a label, in order: two listings hold the same ones exactly when the edit between
    them made nvdisasm rename no label."""
    return [s for s in texts if s and _LABEL_NAME.search(s)]


def _edit_pairs(old_text: list, new_text: list) -> tuple:
    """``(pairs, renamed)``: the (i, j) pairs of an edit's rows ``new_text`` with its edit base's ``old_text``, for an
    edit that carries its edit base's line table by address, and whether the edit changed its branch rows. Then the
    rows are aligned with the label names masked and no row that names a label is in a pair; else by their text."""
    from ..pipeline_rows import aligned_rows
    renamed = _label_rows(old_text) != _label_rows(new_text)
    if not renamed:
        return aligned_rows(old_text, new_text), False
    masked = lambda texts: [_LABEL_NAME.sub(".L_x", s or "") for s in texts]     # noqa: E731
    return [(i, j) for i, j in aligned_rows(masked(old_text), masked(new_text))
            if not _LABEL_NAME.search(new_text[j] or "")], True


def _nvcc_place(row: dict) -> tuple:
    """Where nvcc's own line table puts a row, in the source as written: each frame of its inline chain, or its file and
    line when it has none. The frame the row shows is left out, because the build and a snapshot pick it from the same
    chain with different files left out (pipeline._project_first_bases)."""
    return tuple((f.get("file"), f.get("src_line", f.get("line"))) for f in row.get("inline_frames") or (row,))

def _check_wanted(still_wanted, where: str) -> None:
    if still_wanted is not None and not still_wanted():
        raise Superseded(f"superseded before {where}: a newer patch replaced "
                         "this one while its version was being frozen")


def reused_version(cfg: _OpConfig, name: str, record: dict):
    """``(descriptor, attribution)`` of the version a reused state already has: the record
    patches._record_prebuilt_patch returned with ``reused`` set, for bytes the kernel held
   . It saves nothing, and raises when that version is gone since the match."""
    from ..versions import descriptor_of
    version = descriptor_of(cfg.data_dir, record.get("version_id"), kernel=name)
    if version is None:
        raise ValueError(f"the version {record.get('version_id')} of p{record.get('id')} is gone")
    return version, record.get("version_attribution")


#: a SASS row's place in the source: what a row of a version derived from a quick build takes back
#: from its edit base's row its instruction aligns with (_snapshot_cubin_variant)
_PLACE_KEYS = ("file", "line", "src_line", "split_line", "part", "part_all", "inline_frames",
               "deep_file", "deep_line", "plain")


def _base_artifact(cfg: _OpConfig, name: str, base_id: Optional[str]) -> tuple:
    """A fresh parse of the artifact a snapshot of edited bytes derives from, its edit base -> (artifact, the version
    id read, or None for the build): the version ``base_id`` the bytes were edited from (lineage base_version_id),
    else, or when that version cannot be read, the kernel's build (data/<name>.json, which no derived snapshot
    replaces)."""
    from .. import items, versions
    base = versions.resolve_snapshot(cfg.data_dir, base_id, require_cubin=False, kernel=name)[1] if base_id else None
    if not isinstance(base, dict):
        base_id = None
        data_root = os.path.realpath(cfg.data_dir)
        try:
            source_path = os.path.realpath(versions.artifact_path(cfg.data_dir, name))
            confined = os.path.commonpath((data_root, source_path)) == data_root
        except (OSError, ValueError):
            confined = False
        if not confined:
            raise ValueError(
                f"cannot snapshot variant: data/{name}.json is missing or unsafe")
        base = json.loads(items.read_payload(source_path))
    if base.get("schema") != "lineinfo-split/artifact@1":
        raise ValueError(
            f"cannot snapshot variant: data/{name}.json is not artifact@1")
    return base, base_id


def _snapshot_cubin_variant(cfg: _OpConfig, name: str, cubin_path: str, *,
                            label: str, alias, lineage: dict,
                            origin_lines: Optional[dict] = None,
                            on_analysis=None, timings: Optional[dict] = None,
                            still_wanted=None, created_ns: Optional[int] = None,
                            analysis_only: bool = False, base: Optional[dict] = None):
    """Freeze and partially recertify persisted edited bytes: re-disassemble
    inline tables, rejoin project source, recompute flow and latency, and clear
    register bindings of changed functions. ``origin_lines`` (function -> addr ->
    (file, line)) is checked against the cubin's own table, never trusted.
    ``still_wanted`` cancels at each publication boundary. The version carries the
    patch history slice that re-adopts its ``patch:<name>:p<n>`` patch, and
    A snapshot that outlives its request carries a continuous family lease and the request's
    creation clock. ``analysis_only`` returns ``(art, evidence)`` once the analysis is made and writes
    nothing (latency_ops._rejudged). ``base``, the artifact the bytes derive from, is read from data/<name>.json
    (_base_artifact) unless given, as a visitor's guest build gives the one it built and keeps nowhere
    (serve/guest_build.py); it becomes the derived artifact in place."""
    _tm = time.monotonic
    _mark = [_tm()]

    def _lap(key: str) -> None:
        now = _tm()
        if timings is not None:
            timings[key] = round((now - _mark[0]) * 1000, 1)
        _mark[0] = now

    # asked before the -plr pass starts, so a patch already replaced spends no nvdisasm run, and again after the
    # base's parse
    _check_wanted(still_wanted, "disassembly")
    from .. import nvtools, sassflow
    # the -plr pass reads only the cubin, so it starts before the base is parsed and runs beside that parse:
    # a 6-kernel artifact's parse took 0.75 s on the host, longer than its -plr pass
    ex = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot-plr")
    detached_parent = stages.detached_here()

    def _plr():
        if detached_parent:
            with stages.detached():
                return sassflow.disasm_plr(cubin_path)
        return sassflow.disasm_plr(cubin_path)
    # in this thread's context, so a tool sandbox's roots carried to it (toolbox.carry) reach -plr
    plr_fut = ex.submit(contextvars.copy_context().run, _plr)
    ex.shutdown(wait=False)

    base_id = None                      # a given base (a visitor's guest build) is no saved version
    if base is None:
        base, base_id = _base_artifact(cfg, name, lineage.get("base_version_id"))
    _lap("load_base")
    _check_wanted(still_wanted, "disassembly")

    from ..pipeline import (_attribution_stats, _insns_json, _latency_calibration,
                            _latency_json, _resolve_inline_project, build_line_src,
                            build_line_to_part, extend_multiline_parts, mark_unplaceable,
                            unplaceable_bases)
    from ..pipeline_rows import (LibraryPolicy, aligned_rows, cubin_lines_are_nvccs, drop_library_frames,
                                 in_split_numbering, quick_counts, split_lines_of)
    # imported DSL line tables use the base artifact's display-path map
    from .. import import_artifact as _ia
    imported = _ia.is_import(base)
    decoded = (_bounded_gi_disasm(cubin_path,
                                  file_key=_ia.display_key_for(base))
               if imported else _bounded_gi_disasm(cubin_path))
    _lap("disasm_gi")
    by_function = nvtools.by_function(decoded)
    if not by_function:
        raise ValueError("cannot snapshot variant: cubin has no decoded SASS")
    plr_tables, plr_errors = plr_fut.result()
    _lap("disasm_plr")
    _check_wanted(still_wanted, "analysis")

    # base is this call's own parse, and no field read from it below is one that art changes,
    # so the derived artifact is built on it in place
    art = base
    # the build digest names other bytes; the derived version owns its hashes
    art.pop("cubin_sha256", None)
    if isinstance(art.get("import"), dict):
        art["import"].pop("cubin_sha256", None)
    functions = art.setdefault("functions", {})
    missing = sorted(set(functions) - set(by_function))
    if missing:
        raise ValueError(
            "cannot snapshot variant: disassembly omitted artifact functions "
            f"{missing}")
    project_files = [
        (f.get("path", "") if imported
         else os.path.basename(f.get("path", "")))
        for f in (base.get("files") or [])
        if isinstance(f, dict) and f.get("path")
    ]
    if not project_files and base.get("kernel") and not imported:
        project_files = [os.path.basename(str(base["kernel"]) + ".cu")]
    project_bases = set(project_files)
    duplicate_bases = frozenset(
        item for item in project_bases if project_files.count(item) > 1)
    # and a file whose line numbers are unknown places no row by line either; the stamp tells the
    # page so, as a fresh build's does
    unknown = unplaceable_bases(mark_unplaceable(base.get("files") or []))
    unplaced = duplicate_bases | unknown
    line_src = build_line_src(base.get("files") or [], duplicate_bases)
    # A quick build's cubin, and so this one, carries nvcc's lines of the source as written
    # (pipeline_rows.cubin_lines_are_nvccs): each row moves onto its statement line in the split's
    # numbering, with no sub-expression, and a row aligned with its edit base's row of the same
    # instruction takes that row's place back below, as the build's own rows were placed
    # (pipeline_rows.quick_rows), so a row the edit inserted or deleted moves no other row's place.
    quick = cubin_lines_are_nvccs(base)
    nvcc_rows = {}
    if quick:
        # this cubin's own nvcc rows, its orig_insns below, as a quick build keeps its own (plain mode reads them)
        nvcc_rows = {fn: [dataclasses.replace(i, ic=None) for i in insns] for fn, insns in by_function.items()}
        to_split = split_lines_of(line_src)
        by_function = {fn: in_split_numbering(insns, to_split) for fn, insns in by_function.items()}
    # rejoin the cubin's line table; base parts fill in identical rows only
    if base.get("lineinfo_mode", "project-first") == "project-first":
        tiers = []
        lock_bases = ({os.path.basename(str(f))
                       for f in (base.get("lineinfo_files") or [])}
                      & project_bases)
        if lock_bases:
            tiers.append(lock_bases)
        tiers.append(project_bases)
        for listing in (by_function, nvcc_rows):
            _resolve_inline_project(listing, tiers, duplicate_bases)
    # a build made with library frames off dropped them from every row, and so does its snapshot
    drop_library_frames(LibraryPolicy(depth=base.get("library_depth") is not False), (by_function, nvcc_rows),
                        project_bases)
    main_rel = ""
    if base.get("files"):
        main_rel = str((base["files"][0] or {}).get("path") or "")
    if not main_rel and base.get("kernel"):
        main_rel = str(base["kernel"]) + ".cu"
    base_parts = base.get("parts") or []
    inline_sass = base.get("inline_sass") or {}
    glue_keys = frozenset((str(b), int(ln)) for b, ln in inline_sass.get("glue_keys") or [])
    # a binder's glue lines join its owner Part (serve/inline_sass_build.py _binder_owner_parts)
    owner_keys = {(str(b), int(ln)): int(i) for b, ln, i in inline_sass.get("binder_keys") or []}
    if quick:
        line_to_part, line_to_parts = {}, None
    else:
        line_to_part, line_to_parts = build_line_to_part(
            base_parts, main_rel, unplaced,
            glue_keys=glue_keys, owner_keys=owner_keys)
        extend_multiline_parts(line_to_part, base_parts,
                               base.get("files") or [], duplicate_bases,
                               main_rel)
    preserved = total = 0
    rows_with_line = rows_with_src_line = 0
    project_line_without_src_line = 0
    exact_flow = exact_latency = 0
    derived_notes = []
    # one calibration for every function, loaded at the first flow as the build's pipeline does
    calibration = None
    for function, insns in sorted(by_function.items()):
        fdata = functions.setdefault(function, {})
        old_rows = [
            row for row in (fdata.get("split_insns") or [])
            if "label" not in row
        ]
        rows = (_insns_json(insns) if imported else
                _insns_json(insns, line_to_part, line_src, line_to_parts))
        real_rows = [row for row in rows if "label" not in row]
        # each row's base rows: a quick base's by alignment (by index here), any other's by address
        # and instruction
        renamed = False
        if quick:
            # The edit base's own line table (its orig_insns) against this cubin's. A text edit or a reschedule keeps
            # that table by address, so where the two agree at every shared address each aligned row keeps its edit
            # base's place, though a row the edit moved sits on its neighbour's line. A cubin with a table of its own
            # (a CompileIQ compile, an inline-SASS apply) keeps a place only where its table puts the row where the
            # edit base's puts the same instruction, so the split may refine nvcc's line but never contradict it. A
            # version saved before the reported case lists its build's orig_insns, not its own rows: no table judges it, and each
            # aligned row keeps its place, as the text edit or reschedule made on it carries its table by address.
            base_nvcc = [row for row in fdata.get("orig_insns") or [] if "label" not in row]
            fdata["orig_insns"] = _insns_json(nvcc_rows[function])
            own_nvcc = [row for row in fdata["orig_insns"] if "label" not in row]
            at = ({row.get("addr"): _nvcc_place(row) for row in base_nvcc}
                  if [r.get("sass") for r in base_nvcc] == [r.get("sass") for r in old_rows] else {})
            own_table = any(_nvcc_place(row) != at[row.get("addr")] for row in own_nvcc if row.get("addr") in at)
            old_text, new_text = [r.get("sass") for r in old_rows], [r.get("sass") for r in real_rows]
            if own_table:
                pairs = [(i, j) for i, j in aligned_rows(old_text, new_text)
                         if _nvcc_place(base_nvcc[i]) == _nvcc_place(own_nvcc[j])]
            else:
                pairs, renamed = _edit_pairs(old_text, new_text)
            exact = {j: [old_rows[i]] for i, j in pairs}
        else:
            exact = {}
            for row in old_rows:
                exact.setdefault(
                    (_artifact_addr(row.get("addr")), row.get("sass")), []).append(row)
        changed = False
        for j, row in enumerate(real_rows):
            matches = exact.get(j if quick else (_artifact_addr(row.get("addr")), row.get("sass")), [])
            if len(matches) == 1:
                old = matches[0]
                # glue's None verdict must not resurrect a synthetic base part
                old_part = old.get("part")
                if quick:
                    for k in _PLACE_KEYS:
                        if k in old:
                            row[k] = old[k]
                        else:
                            row.pop(k, None)
                elif row.get("part") is None and old_part is not None \
                        and not (isinstance(old_part, int)
                                 and 0 <= old_part < len(base_parts)
                                 and base_parts[old_part].get("synthetic")):
                    row["part"] = old_part
                preserved += 1
            else:
                changed = True
                if quick:
                    row["plain"] = True
                if renamed and _LABEL_NAME.search(row.get("sass") or ""):
                    # its line by address may be a neighbour's, so it shows none
                    for k in _PLACE_KEYS:
                        if k != "plain":
                            row.pop(k, None)
            total += 1
            line = row.get("line")
            if line is not None:
                rows_with_line += 1
            if row.get("src_line") is not None:
                rows_with_src_line += 1
            fbase = ((row["file"] if imported
                      else os.path.basename(row["file"]))
                     if row.get("file") else None)
            if (not imported and line is not None and fbase in project_bases
                    and fbase not in unplaced
                    and row.get("src_line") is None):
                project_line_without_src_line += 1
        # the alignment pairs every row a deletion left, so a shorter function is changed too
        changed = changed or (quick and len(real_rows) != len(old_rows))

        flow, flow_notes = sassflow.compute_flow(
            insns, plr_tables.get(function),
            plr_errors.get(function, plr_errors.get("*")), func=function)
        derived_notes.extend(flow_notes)
        if flow is not None:
            exact_flow += 1
        if flow is not None and calibration is None:
            calibration = _latency_calibration(base.get("arch"))
        latency, latency_notes = _latency_json(
            rows, flow, arch=base.get("arch"), calibration=calibration)
        derived_notes.extend(
            f"latency[{function}]: {note}" for note in latency_notes)
        if latency is not None:
            exact_latency += 1

        fdata["split_insns"] = rows
        if quick:
            fdata["quick"] = quick_counts(rows, bool((fdata.get("quick") or {}).get("identical"))
                                          and not changed)
        fdata["flow"] = flow
        fdata["latency"] = latency
        fdata["attribution"] = _attribution_stats(
            rows, project_bases, unplaced, unknown_bases=unknown,
            origin_lines=(origin_lines or {}).get(function),
            by_path=imported)
        fdata["derived_analysis"] = {
            "schema": "lineinfo-split/derived-analysis@1",
            "cubin": "exact",
            "sass_rows": "exact-disassembly",
            "flow": "exact-active-cubin" if flow is not None else "unavailable",
            "latency": ("exact-active-schedule-model"
                        if latency is not None else "unavailable"),
            "source_parts": (
                "line-table-join-plus-identical-row-fallback"),
            "register_map": (
                "inherited-exact-unchanged-function"
                if not changed else "unavailable-after-derived-edit"),
        }
        if changed:
            # changed functions cannot inherit the original compile's register bindings
            fdata["register_map"] = {"bindings": [], "by_register": {}}

    from .inline_sass_build import null_synthetic_part_rows, refuse_synthetic_part_rows
    repaired = null_synthetic_part_rows(art)
    if repaired:
        derived_notes.append(
            "%d SASS row(s) pointed at generated glue and now use "
            "statement-level attribution" % repaired)

    from .latency_ops import analysis_code
    code = analysis_code()
    evidence = {
        "schema": "lineinfo-split/cubin-variant@1",
        "kind": lineage.get("kind"), "base_artifact": base_id or name + ".json",
        "cubin": os.path.basename(cubin_path),
        "sass_rows": "exact-disassembly", "rows": total,
        "source_rows_preserved_exactly": preserved,
        "source_rows_without_exact_attribution": total - preserved,
        "rows_with_line": rows_with_line,
        "rows_with_src_line": rows_with_src_line,
        "rows_project_line_without_src_line": project_line_without_src_line,
        # absent: no origin map, so disagreement detection did not run
        "origin_verification": ("active" if origin_lines else "absent"),
        "flow_functions_exact": exact_flow,
        "latency_functions_exact": exact_latency,
        "analysis_functions": len(by_function),
        **({"analysis_notes": derived_notes} if derived_notes else {}),
        # the class table the latency was timed with: a reader on another table recomputes it
        **({"latency_calibration": calibration.fingerprint}
           if calibration is not None else {}),
        # the code and disassembler the rows, flow and latency came from: a reader running
        # other code recomputes the patch from its cubin (latency_ops.analysis_code)
        **({"analysis_code": code} if code else {}),
    }
    if imported:
        # PTX/IR tables are address keyed: reread the derived cubin
        evidence["import_tables"] = _ia.restamp_rows(art, cubin_path)
    art["cubin_variant"] = evidence
    derived_lineage = copy.deepcopy(lineage)
    derived_lineage["cubin_derived"] = True
    attribution = derived_lineage.setdefault("attribution", {})
    attribution.update({
        "source": "line-table-join-plus-identical-row-fallback",
        "sass_rows": "exact-disassembly", "cubin": "exact",
        "flow": "recomputed-exact-from-derived-cubin",
        "latency": "recomputed-from-derived-flow-and-control",
        "register_map": "cleared-for-changed-functions",
        "derived_fields": "partially-recertified-see-cubin_variant",
        "origin_verification": ("active" if origin_lines else "absent"),
    })
    from ..versions import snapshot_version
    refuse_synthetic_part_rows(art)          # write-time, fail closed
    _lap("analysis")
    if analysis_only:
        return art, evidence
    from ..versions import _canonical
    art_canonical = _canonical(art)
    _lap("canonical")
    _check_wanted(still_wanted, "publishing the analysis")
    if on_analysis is not None:
        on_analysis(art, evidence)
    _check_wanted(still_wanted, "the version write")
    alias_list = [alias] if isinstance(alias, str) else list(alias)
    from ..patch_stack import version_slice
    pids = [int(a[len(f"patch:{name}:p"):]) for a in alias_list
            if a.startswith(f"patch:{name}:p") and a[len(f"patch:{name}:p"):].isdigit()]
    version = snapshot_version(
        cfg.data_dir, art, artifact_file=name + ".json", label=label,
        cubin_path=cubin_path, lineage=derived_lineage, aliases=alias_list,
        art_canonical=art_canonical,
        patch=version_slice(cfg.workdir, name, pids[0]) if len(pids) == 1 else None,
        created_ns=created_ns)
    _lap("persist")
    return version, evidence


