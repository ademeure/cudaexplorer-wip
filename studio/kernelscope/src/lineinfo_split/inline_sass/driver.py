"""The inline-SASS pipeline driver (contract §9): rewrite -> nvcc (overlapped with prewarm) -> match ->
bind -> patch -> mode_diff. Entry points: :func:`compile_and_patch` (a source text) and
:func:`match_and_patch` (an already-compiled cubin). Every stage refusal becomes one ``InlineSassResult``
with a ``REFUSED_*`` code and the engine's own words. kernelbox is reached only through ``patch.py``
(contract D8)."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from rsi_core import serve_mode

from .errors import InlineSassError, arch_supported, exact_refusal
from .manifest import Manifest
from . import patch as patch_mod
from . import bracket, defuse_notes, pin_notes
from . import locality_table, resident
from .srcdir import SRC_ROOT_ENV, _quote_dir, src_root, stable_source
from .syntax import EXACT_SCHED_MODE, canonical_mode
from . import force as _force
from .. import toolbox
from .. import vsass as _vsass
# Re-exported: driver is the import path callers and tests use for these.
from .mode_diff import (BesideFills, DeferredModeDiff, GateWaitDiff, _md_guard, _md_is_current,  # noqa: F401
                        _md_new_generation, _mode_diff, after_reply_wanted)
from .modes import (ModeLevel, _check_mode_arch, _effective_mode, _force_blocks,  # noqa: F401
                    _lenient_mode, _raw_build_checks, _selected_blocks, mode_diff_partner, override_note,
                    raw_blocks, request_mode, sched_source)
from .result import (InlineSassResult, below_contract_marker, raw_unverified, refusal_result,  # noqa: F401
                     stamp_verdict, verification_scope)

__all__ = ["InlineSassResult", "compile_and_patch", "match_and_patch", "refusal_result", "reference_twin"]

# Body-only fast path (contract §9): a match depends only on the cubin, the manifest's structure and its
# barrier declarations, so an ordinary body edit reuses the MatchResult. Stored results are never mutated. In a
# guest build's worker an entry goes once unused for serve_mode.LAST_USE_S (serve_mode.sweep).
MATCH_CACHE_MAX = 8            # entries; 0 disables the cache (benchmarks)
_MATCH_CACHE_LOCK = threading.Lock()
_MATCH_CACHE: "OrderedDict[Tuple[Any, ...], Any]" = serve_mode.LastUse(lock=_MATCH_CACHE_LOCK)


def manifest_structure_sha(manifest: Manifest) -> str:
    """Hash the matcher's inputs. ``source_sha256``/``marked_sha256`` hash the bodies, so they are dropped
    (the matcher never reads them); ``cubin_sha256`` stays, since the matcher refuses on it."""
    d = manifest.to_json()
    d.pop("source_sha256", None)
    d.pop("marked_sha256", None)
    from .syntax import strip_comments
    for b in d.get("blocks", []):
        body = b.pop("body", [])
        # moving a /* or */ can activate a BAR row without changing its text
        b["barrier_rows"] = [text for _, text in strip_comments(
            [(row["line"], row["text"]) for row in body])
            if re.search(r"\bBAR\b", text, re.IGNORECASE)]
    return hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _match_cache_key(arch: str, sha_a: str, manifest: Manifest,
                     functions: Optional[List[str]],
                     line_translation: Any = None,
                     pred_live_out: str = "warn") -> Tuple[Any, ...]:
    # the lineinfo cross-check runs at match time: another translation is another match question
    xl = None
    if line_translation is not None:
        xl = hashlib.sha256(json.dumps(
            {str(k): (v if v is None else sorted(v.items()))
             for k, v in line_translation.items()},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # pred_live_out decides refuse vs warn, so it is part of the question too
    from ..sassflow import _decoder_tag
    return (arch, sha_a, manifest_structure_sha(manifest),
            None if functions is None else tuple(functions), xl, pred_live_out, _decoder_tag())


def _match_cache_get(key: Tuple[Any, ...]) -> Any:
    if MATCH_CACHE_MAX <= 0:
        return None
    with _MATCH_CACHE_LOCK:
        hit = _MATCH_CACHE.get(key)
        if hit is not None:
            _MATCH_CACHE.move_to_end(key)
        return hit


def _match_cache_put(key: Tuple[Any, ...], match: Any) -> None:
    if MATCH_CACHE_MAX <= 0:
        return
    with _MATCH_CACHE_LOCK:
        _MATCH_CACHE[key] = match
        _MATCH_CACHE.move_to_end(key)
        while len(_MATCH_CACHE) > MATCH_CACHE_MAX:
            _MATCH_CACHE.popitem(last=False)


def match_cache_clear() -> None:
    with _MATCH_CACHE_LOCK:
        _MATCH_CACHE.clear()


def warm_caches(cubin: bytes, *, arch: str,
                manifest: Any = None, manifests: Optional[List[Any]] = None,
                functions: Optional[List[str]] = None,
                line_translation: Optional[Dict[str, Any]] = None,
                pred_live_out: str = "warn",
                before_match: Optional[Callable[[], bool]] = None
                ) -> Dict[str, Any]:
    """Build-time warmer: fill the content-keyed dump-bundle and MatchResult caches for a just-built cubin
    (a dump costs 0.7-3 s, 28 s on a 44-kernel cubin). Fail-open: failures come back as words. The keys
    come from the op path's own helpers, so warmer and op never disagree. ``before_match`` runs between
    the dump and the match, and a False from it skips the match."""
    report: Dict[str, Any] = {"bundle": "skipped", "match": "skipped"}
    data = bytes(cubin)
    try:
        report["bundle"] = patch_mod.warm_bundle(data)
    except Exception as e:
        report["bundle"] = f"failed: {e}"
    if before_match is not None and not before_match():
        return report
    try:
        m, block_files = _resolve_manifests(manifest, manifests)
        block_xl = _block_translation(m, block_files, line_translation)
        sha_a = patch_mod._sha(data)
        key = _match_cache_key(arch, sha_a, m, functions, block_xl, pred_live_out)
        if _match_cache_get(key) is not None:
            report["match"] = "hit"
        else:
            from .matcher import match_cubin
            match = match_cubin(data, m, arch=arch, functions=functions,
                                line_translation=block_xl,
                                pred_live_out=pred_live_out)
            if match.instances:
                _match_cache_put(key, match)
                report["match"] = "warmed"
            else:
                report["match"] = "no-instances"
    except Exception as e:
        report["match"] = f"failed: {e}"
    return report


def _assembler_check(arch: str):
    """The binder's assembler seam (contract §7 step 9): the result dict for a row that assembles (bind may
    adopt its canonical spelling), else the error text."""
    asm = resident.assembler(arch)

    def check(texts: List[str]) -> List[Any]:
        # unrolled blocks repeat rows: assemble each distinct one once, keep the row alignment
        unique = list(dict.fromkeys(texts))
        try:
            results = asm.assemble_batch(unique)
        except Exception as e:      # the schema changed under the bind
            if resident.is_schema_change(e):
                raise resident.schema_changed_refusal(arch, e) from e
            raise
        if len(results) != len(unique):
            raise RuntimeError("assembler batch returned an incomplete result")
        by_text = dict(zip(unique, results))
        # a refusal keeps the assembler's per-form reasons, which bind words through asm_rule
        return [dict(by_text[t]) if isinstance(by_text[t], dict) else resident._refusal(by_text[t])
                for t in texts]

    # bind keys a reused bind on the assembler it ran (bind._reuse_parts)
    check.assembler = asm
    return check


def _raw_row(r: Any, report: Dict[str, Any]) -> Dict[str, Any]:
    info = next((w for w in report.get("raw_words") or []
                 if w.get("line") == getattr(r, "source_line", None)), {})
    return {"word": f"{int(r.word):032x}", "decoded": r.text,
            "footprint": list(info.get("footprint") or []),
            "footprint_source": info.get("footprint_source", "derived")}


def _instance_report(inst: Any, bind: Any) -> Dict[str, Any]:
    def g(name: str, default: Any = None) -> Any:
        return getattr(bind, name, default)
    report = g("report", {}) or {}
    return {
        "function": inst.function, "block": inst.block_id,
        "index": inst.index, "region": list(inst.region),
        "region_origins": list(inst.region_origins),
        "binders": {"$" + name: {"role": bv.role, "width": bv.width,
                           "regs": list(bv.regs),
                           "entry_regs": (None if bv.entry_regs is None
                                          else list(bv.entry_regs))}
                    for name, bv in inst.binders.items()},
        # scratch names as the author wrote them (Q1.y), not flat member tokens
        "mapping": {(_vsass.show(k) if isinstance(k, str) else k): v
                    for k, v in dict(g("mapping", {}) or {}).items()},
        "released": dict(g("released", {}) or {}),
        "auto_released": dict(report.get("auto_released") or {}),
        # bind's own BSSY/BSYNC around a block that may split the warp: barrier, rows and why, or None
        "reconverge": report.get("reconverge"),
        "scratch_reuse": bool(report.get("scratch_reuse")),
        "async_holds": report.get("async_holds", "none"),
        "rows": [{"sass": r.text,
                  "control": None if r.control is None else dict(r.control),
                  **({"stall_only": True} if getattr(r, "stall_only", False) else {}),
                  **({"sb_only": True} if getattr(r, "sb_only", False) else {}),
                  "source_line": getattr(r, "source_line", None),
                  "note": getattr(r, "note", None),
                  "source_sass": getattr(r, "source_text", None),  # the user's spelling
                  # a raw word: the IC that ships, its decode and its footprint (INLINE_SASS_RAW.md §8)
                  **(_raw_row(r, report)
                     if getattr(r, "word", None) is not None else {})}
                 for r in g("rows", [])],
        "regcount_after": g("regcount_after"),
        "desc_ur": g("desc_ur"),
        "desc_materialized": bool(g("desc_materialized", False)),
        "pool_source": {(_vsass.show(k) if isinstance(k, str) else k): v
                        for k, v in dict(g("pool_source", {}) or {}).items()},
        # each array's length, element width and the binders it was bound as (docs/INLINE_SASS.md §26)
        **({"arrays": report["arrays"]} if report.get("arrays") else {}),
        # the block's free, bound and live-across units per register file (bind._register_counts)
        **({"registers": report["registers"]} if report.get("registers") else {}),
        # the [first, last] lines the preprocessor dropped from this copy of the block (docs/INLINE_SASS.md §27)
        **({"dropped_lines": [list(span) for span in inst.dropped]} if getattr(inst, "dropped", ()) else {}),
    }


def _instance_reports(match: Any, binds: Dict[Tuple[str, int, int], Any],
                      instance_notes: Optional[Dict[Tuple[str, int, int], List[str]]] = None,
                      pins: Any = None) -> List[Dict[str, Any]]:
    """Each instance's report. Its ``warnings`` are everything said about its block, which a build's reply
    carries (serve/catalog_ops.py:block_warnings): the matcher's and region's for the instance, bind's, and
    ``instance_notes``, the patch's notes keyed (function, block, index) (_patch_notes). ``pins``: what
    pin_notes.pin_overrides found, ``(overrides, unaligned)``, or None when it could not run; each report then
    says which of its pins did not ship as written (``pins``, absent when nobody checked)."""
    reports = []
    for inst in match.instances:
        key = (inst.function, inst.block_id, inst.index)
        bind = binds[key]
        rep = _instance_report(inst, bind)
        said = list(dict.fromkeys(list(getattr(inst, "warnings", None) or [])
                                  + list((getattr(bind, "report", None) or {}).get("warnings") or [])
                                  + list((instance_notes or {}).get(key) or [])))
        if said:
            rep["warnings"] = said
        if pins is not None:
            rep["pins"] = _shipped_pins(key, *pins)
        reports.append(rep)
    return reports


def _shipped_pins(key: Tuple[str, int, int], overrides: List[Dict[str, Any]],
                  unaligned: List[Dict[str, Any]]) -> Dict[str, Any]:
    """One instance's pins that did not ship as written: each overridden field (its row, field, and for a wait
    mask the bits the build added and dropped), and each pinned row the check could not find in the shipped
    program. A block trace's exact twin compares them with the author's apply (blocktrace.twin_refusal)."""
    def mine(d: Dict[str, Any]) -> bool:
        return (d.get("function"), d.get("block"), d.get("instance")) == key
    return {"overridden": [{"row": o["row"], "field": o["field"],
                            **({"added": o.get("added", 0), "dropped": o.get("dropped", 0)}
                               if o["field"] == "wait_mask" else {})}
                           for o in overrides if mine(o)],
            "unplaced": [u["row"] for u in unaligned if mine(u)]}


def _markers_warning(line_map: Optional[Dict[str, Any]]) -> Optional[str]:
    """The warnings-channel copy of a dropped inlined-call-marker stream (``line_map.markers``): the serve
    forwards warnings, not the line_map report."""
    if (line_map or {}).get("markers") != "dropped-melt":
        return None
    why = "; ".join((line_map or {}).get("markers_dropped") or [])
    return ("line map: cuda-edit dropped the inlined-call markers while "
            "rewriting the line table (nvdisasm melts on this marker stream). Rows keep their "
            "file and line; SASS rows lose inline resolution until the next clean rewrite."
            + (f" cuda-edit said: {why}" if why else ""))


def proven_compiled_out(cubin: "bytes | str", manifests: Any, line_translation: Optional[Dict[str, Any]],
                        arch: str) -> bool:
    """matcher.proven_compiled_out of the build's stored per-file manifests."""
    from .matcher import proven_compiled_out as proven
    m, block_files = _resolve_manifests(None, manifests)
    return proven(cubin, m, arch=arch, line_translation=_block_translation(m, block_files, line_translation))


def stored_manifest(manifests: Any) -> Manifest:
    """The build's stored per-file manifests merged into one, as a match reads them."""
    return _resolve_manifests(None, manifests)[0]


def _as_manifest(m: "Manifest | Dict[str, Any]") -> Manifest:
    if isinstance(m, Manifest):
        return m
    try:
        return Manifest.from_json(m)
    except ValueError as e:
        raise InlineSassError("match", str(e))


def _file_tag(label: str) -> Optional[str]:
    """The line-map ``file`` tag of a manifest label: its basename, or None for a placeholder or merged
    label."""
    base = os.path.basename(str(label).replace("\\", "/"))
    if not base or "<" in base or ">" in base or "+" in base:
        return None
    return base


def _resolve_manifests(manifest: Any, manifests: Any
                       ) -> Tuple[Manifest, Dict[int, Optional[str]]]:
    """Exactly one of ``manifest``/``manifests``; a list merges into one (counter_base keeps ids and offsets
    disjoint, and ``validate()`` proves it). Also returns each block's file tag, read before the merge."""
    if (manifest is None) == (manifests is None):
        raise InlineSassError(
            "match", "pass exactly one of manifest= (one manifest) or "
            "manifests= (the stored per-file list); got "
            + ("both" if manifest is not None else "neither"))
    if manifest is not None:
        m = _as_manifest(manifest)
        tag = _file_tag(m.file)
        return m, {b.id: tag for b in m.blocks}
    items = [_as_manifest(m) for m in manifests]
    if not items:
        raise InlineSassError(
            "match", "manifests= is an empty list; nothing to match — "
            "rebuild the artifact so the pre-pass stores its manifests")
    block_files: Dict[int, Optional[str]] = {}
    for m in items:
        tag = _file_tag(m.file)
        for b in m.blocks:
            block_files[b.id] = tag
    if len(items) == 1:
        return items[0], block_files
    shas = {m.cubin_sha256 for m in items if m.cubin_sha256}
    if len(shas) > 1:
        raise InlineSassError(
            "match", "the manifests pin different cubin sha256 values "
            f"({sorted(x[:12] for x in shas)}); they cannot describe one "
            "cubin — regenerate the store in one build")
    merged = Manifest(
        file="+".join(m.file for m in items),
        counter_base=min(m.counter_base for m in items),
        next_counter=max(m.next_counter for m in items),
        blocks=[b for m in items for b in m.blocks],
        cubin_sha256=next(iter(shas)) if shas else "")
    merged.rewriter_version = merged.version_of_content()
    try:
        merged.validate()
    except ValueError as e:
        raise InlineSassError("match", f"the merged manifests are inconsistent: {e}")
    return merged, block_files


def _line_tags_of(manifest: Manifest,
                  block_files: Dict[int, Optional[str]],
                  file_override: Optional[str] = None,
                  block_translation: Optional[Dict[int, Optional[Dict[int, Tuple[int, ...]]]]] = None
                  ) -> Dict[int, Dict[str, Any]]:
    """Per-block tag context for patch_cubin (contract §13): file, block and brace lines, binder lines and
    the §13.1 ``xlate`` map. ``file_override`` beats the manifest label."""
    tags: Dict[int, Dict[str, Any]] = {}
    for b in manifest.blocks:
        tags[b.id] = {
            "file": file_override or block_files.get(b.id),
            "line": int(b.line),
            "end_line": int(b.end_line),
            "brace_line": int(b.brace_line if b.brace_line is not None else b.line),
            "binders": {bd.name: int(bd.line) for bd in b.binders
                        if getattr(bd, "line", None) is not None},
        }
        if block_translation is not None:
            tags[b.id]["xlate"] = block_translation.get(b.id)
    return tags


def _block_translation(manifest: Manifest,
                       block_files: Dict[int, Optional[str]],
                       line_translation: Optional[Dict[str, Optional[Dict[int, Any]]]]
                       ) -> Optional[Dict[int, Optional[Dict[int, Tuple[int, ...]]]]]:
    """The per-file ``line_translation`` as a per-block map of non-empty int tuples (contract §13.1). A block
    whose file the mapping does not name refuses; a None value is identity. None when none was given."""
    if line_translation is None:
        return None
    if not isinstance(line_translation, dict):
        raise InlineSassError(
            "line_untranslatable",
            f"line_translation must be a dict of file basename -> line map "
            f"(or None), got {type(line_translation).__name__}")
    out: Dict[int, Optional[Dict[int, Tuple[int, ...]]]] = {}
    covered = sorted(f for f, xl in line_translation.items() if xl is not False)
    for b in manifest.blocks:
        tag = block_files.get(b.id)
        # False: a basename two files share, which the map cannot tell apart
        if tag is None or line_translation.get(tag, False) is False:
            raise InlineSassError(
                "line_untranslatable",
                f"block {b.id} comes from file {tag!r}, which the line translation "
                f"does not cover (files: {covered}); the marked file "
                "and the compiled file cannot be aligned without guessing. The fix: "
                "rebuild the artifact so its split line map names every marked file",
                detail={"block": b.id, "file": tag,
                        "translated_files": covered})
        xl = line_translation[tag]
        if xl is not None and not isinstance(xl, dict):
            raise InlineSassError(
                "line_untranslatable",
                f"the line translation for file {tag!r} must be a dict of marked line -> "
                f"compiled line image(s), or None for identity; got {type(xl).__name__}")
        if xl is None:
            out[b.id] = None
            continue
        norm: Dict[int, Tuple[int, ...]] = {}
        for k, v in xl.items():
            images = (v,) if isinstance(v, int) else tuple(v)
            if not images or not all(isinstance(i, int) for i in images):
                raise InlineSassError(
                    "line_untranslatable",
                    f"the line translation for file {tag!r} line {k} must "
                    f"be an int or a non-empty list of ints; got {v!r}")
            norm[int(k)] = images
        out[b.id] = norm
    return out


def _bracket_passes(cubin: "bytes | str", kw: Dict[str, Any]) -> InlineSassResult:
    """A build with ``__clk__`` patches twice (bracket.py): the first pass, a probe, reads from the
    scheduled rows how many cycles each close block must subtract so its count runs from the body's first issue
    to its last; the second is the caller's build, with those. The probe's bytes are thrown away, so it works
    in a directory of its own that it removes, with no mode diff and a deferred verify it never runs. When it
    refuses or places no pair (a build scoped to other functions), the second pass still runs as asked, so the
    result always carries the caller's options. An immediate moves no row, so the second schedule keeps each D,
    and its proof says so if it did not."""
    t0 = time.perf_counter()
    if kw.get("workdir"):
        os.makedirs(kw["workdir"], exist_ok=True)
    probe_dir = tempfile.mkdtemp(prefix="bracket_probe_", dir=kw.get("workdir") or None)
    try:
        # adjusted with no D gives a stored close block today's rows (its wait on every scoreboard), so the probe
        # measures the schedule the second pass builds
        first = match_and_patch(cubin, **dict(
            kw, manifest=bracket.adjusted(kw.get("manifest"), {}),
            manifests=None if kw.get("manifests") is None else [bracket.adjusted(m, {}) for m in kw["manifests"]],
            workdir=probe_dir, report_mode_diff=False, keep=False, verify="deferred", _bracket_pass=1))
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)
    subs = (getattr(first, "bracket_subs", None) or {}) if first.ok else {}
    # copies of one block share its rows, so they take the smallest D any of them wants: a copy's D is at most
    # its own elapsed time, so a larger one would wrap that copy's count to near 4294967296.
    # The copies that read high are named in one note (bracket.basis_notes)
    # a close block the probe gave no D for, because it refused or placed no pair, subtracts 0, which no lane's
    # count can go below, rather than the D the manifest stored (a stored 1000 wrapped)
    want = dict.fromkeys(bracket.close_ids(kw.get("manifest"), *(kw.get("manifests") or [])), 0)
    want.update({cid: min(c[2] for c in ds) for cid, ds in subs.items() if ds})
    probe_ms = round((time.perf_counter() - t0) * 1e3, 1)
    second = match_and_patch(cubin, **dict(
        kw, manifest=bracket.adjusted(kw.get("manifest"), want),
        manifests=None if kw.get("manifests") is None else [bracket.adjusted(m, want) for m in kw["manifests"]],
        _bracket_pass=2))
    timings = getattr(second, "timings_ms", None)
    if isinstance(timings, dict):
        timings["bracket_probe"] = probe_ms
        if isinstance(timings.get("total"), (int, float)):
            timings["total"] = round(timings["total"] + probe_ms, 1)
    return second


def _remove_work_files(workdir: str) -> None:
    """Remove the engine's work files from ``workdir`` and only those: the caller may own the directory."""
    for d in ("dump", "redump"):
        shutil.rmtree(os.path.join(workdir, d), ignore_errors=True)
    try:
        rounds = [n for n in os.listdir(workdir) if re.fullmatch(r"exit_drain_\d+|lane_glue_kept", n)]
    except OSError:
        rounds = []
    for n in rounds:
        # each EXIT drain round (D21) patches in a subdir, and so does a round built again without its lane
        # glue NOPs (patch.patch_cubin); each is dropped only when that leaves it empty
        sub = os.path.join(workdir, n)
        if os.path.isdir(sub) and not os.path.islink(sub):
            _remove_work_files(sub)
            try:
                os.rmdir(sub)
            except OSError:
                pass
    names = ["base.cubin", "recipe.json", "applied.cubin", "patched.cubin"]
    try:
        names += [n for n in os.listdir(workdir)
                  if (n.startswith("prefill_") and n.endswith(".sass.jsonl"))
                  or n.startswith("applied.cubin.linemap")]
    except OSError:
        pass
    for n in names:
        try:
            os.unlink(os.path.join(workdir, n))
        except OSError:
            pass


def run_forced(run: Callable[[], Any], *, rerun_exact: Callable[[], Any],
               build: bool, mode: str, manifests: Any = None,
               dry_run: bool = False) -> Any:
    """One build under a force context (force.py): ``run()``; a forceable floor refusal re-runs once via
    ``rerun_exact()``; then the bypass warnings and the ``forced`` marker."""
    with _force.forcing(build=build) as ctx, _force.running_scope():
        mark = len(ctx.records)
        res = run()
        if not getattr(res, "ok", False) and not dry_run:
            res = _forced_floor(res, ctx, mode, manifests, rerun_exact, mark)
        if getattr(res, "ok", False) and ctx.records \
                and not getattr(res, "_forced", False):
            recs = list(ctx.records)
            warns = getattr(res, "warnings", None)
            if warns is None:
                res.warnings = warns = []
            # in place: a deferred mode_diff thread appends to this list
            warns.extend(w for w in _force.warnings_of(recs) if w not in warns)
            floors = [r.get("detail", {}) for r in recs if r["code"] == "sched_floor"]
            res.unverified_schedule = _force.marker(
                recs, deps=[d for fd in floors for d in fd.get("deps") or []],
                refused_mode=floors[0].get("refused_mode") if floors else None,
                shipped_mode="exact" if floors else None,
                base=getattr(res, "unverified_schedule", None))
            if dry_run:
                # a dry run stops after bind, so floors are not previewed
                res.unverified_schedule["preview"] = True
                res.unverified_schedule["note"] = (
                    "preview: a dry run stops after bind, so the schedule "
                    "floors are not judged; the build may bypass more")
            res._forced = True
            stamp_verdict(res)
        return res


def _mark_detail(res: Any, key: str, value: Any) -> None:
    try:
        res.detail = dict(getattr(res, "detail", None) or {})
        res.detail[key] = value
    except Exception:
        pass


def _forced_floor(res: Any, ctx: Any, mode: str, manifests: Any,
                  rerun_exact: Callable[[], Any], mark: int = 0) -> Any:
    """The ``sched_floor`` bypass: a REFUSED_SCHED whose every record is a spacing record (a timing floor,
    NVIDIA's contract, the guard law) re-runs once in exact, ignoring the blocks' ``sched(...)``: exact
    has no floor layer, so the spans ship as written. Each dependency becomes its own ``forced:`` warning
    and marker entry. Any other refusal, or exact's own, stands. On sm_80 and sm_89, where exact has no
    measured laws, the re-run records ``exact_without_laws`` too (modes.exact_forced)."""
    if getattr(res, "code", None) != "REFUSED_SCHED":
        return res
    forcing = ctx.covers(None)
    ex = None
    if forcing:
        # is every record a spacing record force ships past?
        from .sched_explain import explain_refusal
        ex = explain_refusal(getattr(res, "detail", None),
                             str(getattr(res, "reason", "") or ""), mode=mode,
                             manifests=manifests)
    if not ex or not ex.get("forceable"):
        return res
    refused = str(canonical_mode(ex.get("mode") or mode))
    from .sched_explain import structured
    if not ctx.build and (structured(getattr(res, "detail", None)) or {}).get("mapped") is False:
        # every pair of an unmapped refusal reads as compiler rows, which any block's force would cover
        _mark_detail(res, "forced_floor", {
            "refused_mode": refused, "reran": False,
            "note": ("force did not apply: the refusal's rows could not be placed in your blocks, so a block's "
                     "own force cannot tell whose pairs they are. Force the whole build; the "
                     f"{refused} refusal stands")})
        return res
    deps = list(ex.get("deps") or [])
    # a block's own force covers its own pairs only: every block holding a row of the pair must be forced (a
    # pair of compiler rows, in no block, is covered by any force, as the build-wide checks are)
    blocks = [sorted({e["block"] for e in (d.get("producer") or {}, d.get("consumer") or {})
                      if e.get("in_block") and e.get("block") is not None}) for d in deps]
    unforced = [d for d, bs in zip(deps, blocks) if not all(ctx.covers(b) for b in bs)]
    if unforced:
        where = "; ".join(f"{d.get('pair')} (line {_pair_line(d)})" for d in unforced[:4])
        _mark_detail(res, "forced_floor", {
            "refused_mode": refused, "reran": False,
            "note": (f"force did not apply: {len(unforced)} refused pair(s) sit in a block whose own force is "
                     f"off: {where}. Add force to that block's options too, or force the whole build; the "
                     f"{refused} refusal stands")})
        return res
    # the re-run records its own bypasses
    del ctx.records[mark:]
    # exact satisfies raw_needs_exact, whichever stage recorded it
    ctx.records[:] = [r for r in ctx.records if r["code"] != "raw_needs_exact"]
    # one bypass per dependency, so every pair that ships below its spacing is named in the warnings (two
    # dependencies the words cannot tell apart share one, and the marker keeps both)
    by_words: Dict[str, List[Tuple[Dict[str, Any], List[Any]]]] = {}
    for d, bs in zip(deps, blocks):
        by_words.setdefault(str(d.get("sentence") or d.get("pair") or ""), []).append((d, bs))
    for words, pairs in by_words.items():
        d, bs = pairs[0]
        _force.allow("sched_floor", f"{words} Shipped as written, in exact ({refused} refused it).",
                     line=(d.get("consumer") or {}).get("line"), block=bs[0] if bs else None,
                     deps=[p for p, _bs in pairs], refused_mode=refused)
    res2 = rerun_exact()
    if not getattr(res2, "ok", False):
        # the floor WAS forced; the refusal shown is exact's own
        _mark_detail(res2, "forced_floor", {
            "refused_mode": refused,
            "note": f"forced: the {refused} floor refusal was re-run in "
                    "exact, and exact refused too; that refusal stands"})
    return res2


class _Refused(Exception):
    """A stage refusal raised by a match_and_patch helper; the op turns it into its result."""

    def __init__(self, stage: str, err: BaseException):
        super().__init__(stage)
        self.stage, self.err = stage, err


def _bind_all(match: Any, manifest: Manifest, *, arch: str, mode: str, on_pressure: str,
              timings: Dict[str, Any], warnings: List[str],
              sass_values: Optional[Dict[str, Dict[str, Optional[str]]]] = None
              ) -> Tuple[Dict[Tuple[str, int, int], Any], Dict[str, Dict[str, str]]]:
    """Bind every matched instance -> ``(binds, read)``: the binds keyed (function, block, index), and
    ``{function: {NAME: value}}`` of each define a function's ``#NAME`` rows read. The binder's warnings (a
    pasted word that disagrees with its decode, an EXIT before a barrier) join ``warnings`` once each.
    ``sass_values`` gives each kernel symbol the defines its rows may read (sass_defines.py,
    docs/PLAN_DEFINES.md §4), and its ``None`` entry, when there is one, every kernel it does not name (the
    CLI's one plan file)."""
    from . import conditionals, sass_defines
    try:
        from . import bind as bind_mod
    except ImportError as e:
        raise _Refused("unavailable", InlineSassError(
            "unavailable", f"inline_sass.bind is not available ({e})"))
    try:
        check = _assembler_check(arch)
    except InlineSassError as e:
        raise _Refused("unavailable", e)
    # bind_instance loads the rw tiers per instance, and a tier another arch evicted reloads in 7-10 s:
    # sync it once here so that time gets its own ledger row instead of hiding in "bind".
    t0 = time.perf_counter()
    try:
        resident.rw_tiers(arch)
    except InlineSassError as e:
        raise _Refused("unavailable", e)
    timings["rw_tiers"] = round((time.perf_counter() - t0) * 1e3, 1)
    binds: Dict[Tuple[str, int, int], Any] = {}
    read: Dict[str, Dict[str, str]] = {}
    # per function: each block bound so far (its facts as bound, its uniform units, its name), and each block whose
    # own branch may split the warp, bound yet or not. A later block beside an earlier one keeps off the uniform
    # units it took (the reported case; bind.hold_beside)
    earlier: Dict[str, List[Tuple[Any, Set[str], str]]] = {}
    split_blocks: Dict[str, List[Tuple[Any, str]]] = {}
    name = lambda inst: f"block {inst.block_id} instance {inst.index}"  # noqa: E731
    values_of = lambda inst: (sass_values or {}).get(inst.function, (sass_values or {}).get(None))  # noqa: E731
    t0 = time.perf_counter()
    try:
        bodies: List[Any] = []              # each instance's block, with the rows the preprocessor kept in it
        for inst in match.instances:
            blk = manifest.block(inst.block_id)
            if blk is None:
                raise _Refused("bind", InlineSassError(
                    "bind", f"matched block id {inst.block_id} is not in the "
                    "manifest"))
            if blk.segments:
                blk = conditionals.live_block(blk, inst.dropped)
            bodies.append(blk)
            if getattr(inst, "facts", None) is not None and bind_mod.block_splits_warp(blk):
                split_blocks.setdefault(inst.function, []).append((inst.facts, name(inst)))
        # the functions any of whose blocks spells a raw register in the rows the preprocessor kept, where growth keeps
        # the old reserve (bind_instance's ``raw_in_function``). A block that does not parse here refuses when it
        # binds, and counts.
        raw_fns: Set[str] = set()
        for inst, blk in zip(match.instances, bodies):
            try:
                substituted = sass_defines.substitute_block(blk, values_of(inst), kernel=inst.function)[0]
                raw = bind_mod.spells_raw(substituted)
            except InlineSassError:
                raw = True
            if raw:
                raw_fns.add(inst.function)
        for inst, blk in zip(match.instances, bodies):
            # each kernel's copy of the block reads that kernel's own values
            blk, mine = sass_defines.substitute_block(blk, values_of(inst), kernel=inst.function)
            if mine:
                read.setdefault(inst.function, {}).update(mine)
            facts = getattr(inst, "facts", None)
            if facts is not None:
                held = bind_mod.hold_beside(facts, earlier.get(inst.function, []),
                                            split_blocks.get(inst.function, []))
                if held is not facts:
                    # the match is cached across patches (match_cache_clear): bind a copy, never the cached instance
                    inst = copy.copy(inst)
                    inst.facts = held
            result = bind_mod.bind_instance(blk, inst, arch=arch, mode=mode, on_pressure=on_pressure,
                                            assembler_check=check, raw_in_function=inst.function in raw_fns)
            binds[(inst.function, inst.block_id, inst.index)] = result
            if facts is not None:
                earlier.setdefault(inst.function, []).append(
                    (inst.facts, bind_mod.uniform_units(result), name(inst)))
            # the driver-owned constants a block must not start reading (locality_table.py)
            fn_rows = (getattr(match, "functions", None) or {}).get(inst.function)
            why = locality_table.refusal(
                arch, inst.function, fn_rows.texts if fn_rows is not None else (),
                [r.text for r in binds[(inst.function, inst.block_id, inst.index)].rows])
            if why is not None:
                _force.check(why, block=inst.block_id)
    except InlineSassError as e:
        raise _Refused("bind", e)
    timings["bind"] = round((time.perf_counter() - t0) * 1e3, 1)
    for b in binds.values():
        for w in (getattr(b, "report", None) or {}).get("warnings") or []:
            if w not in warnings:
                warnings.append(w)
    return binds, read


def _patch_notes(pres: Any, binds: Dict[Any, Any], warnings: List[str],
                 by_instance: Dict[Tuple[str, int, int], List[str]]) -> Tuple[Dict[str, Any], Any]:
    """What the patch owes its author, once each and never blocking: a pin the scheduler had to override
    (note 2.1b) and the wide-write def-use findings (notes 2.14/2.19). They join ``warnings``, and each
    instance's own join ``by_instance`` under its (function, block, index), the key of ``binds`` (its report
    carries them). Returns the block spans and what pin_notes.pin_overrides found (None when the check could
    not run)."""
    def add(notes) -> None:
        for n in notes:
            if n not in warnings:
                warnings.append(n)

    def per_instance(notes_of, *lists) -> None:
        """``notes_of(its items of each list)`` for each instance, its items found by their (function, block,
        instance) in one pass, so the stored notes and the work grow with the instances, not their square."""
        mine: Dict[Tuple[Any, Any, Any], Tuple[List[Any], ...]] = {}
        for k, items in enumerate(lists):
            for d in items:
                key = (d.get("function"), d.get("block"), d.get("instance"))
                mine.setdefault(key, tuple([] for _ in lists))[k].append(d)
        for key, items in mine.items():
            notes = notes_of(*items)
            if notes:
                by_instance.setdefault(key, []).extend(notes)
    spans: Dict[str, Any] = {}
    found = None
    try:
        progs = {fn: pin_notes.applied_rows(ws["jsonl"])
                 for fn, ws in pres.workspace.items() if ws.get("jsonl")}
        added = (getattr(pres, "sched", None) or {}).get("reuse_added")
        applied = {fn: pin_notes.without_added_marks(rows, fn, added) for fn, (rows, _o) in progs.items()}
        origins = {fn: o for fn, (_r, o) in progs.items()}
        found = pin_notes.pin_overrides(pres.ops, binds, applied, origins)
        add(pin_notes.pin_override_notes(pres.ops, binds, applied, found=found))
        overrides, unaligned = found
        per_instance(lambda over, unal: pin_notes.pin_override_notes(pres.ops, binds, applied, found=(over, unal)),
                     overrides, unaligned)
        spans = pin_notes.block_spans(pres.ops, binds, applied, origins)
    except Exception as e:
        warnings.append(f"pin override notes skipped: {type(e).__name__}: {e}")
    try:
        f = _force.current()
        forced = f is not None and bool(f.build or f.blocks)
        benign, real = defuse_notes.classify(pres.ops, binds, forced=forced)
        add(benign + real)
        per_instance(lambda ops: sum(defuse_notes.classify(ops, binds, forced=forced), []),
                     [o for o in pres.ops if o.get("defuse_warnings")])
    except Exception as e:
        warnings.append(f"def-use notes skipped: {type(e).__name__}: {e}")
    return spans, found


def _changed_spans(found: Any) -> Optional[InlineSassError]:
    """The forced re-run's refusal when it changed the timing of a span the author wrote: its stall, yield,
    W or R, or a wait bit it dropped. A wait it added is no refusal (the "pin overridden" warning says which
    result it waits for), because a wait the row needs is about correctness, not spacing, and force does not
    skip scoreboards yet. A check that could not run, or could not find a span in the applied
    program, refuses too: force ships spans as written. ``found``: pin_notes.pin_overrides's result."""
    if found is None:
        return InlineSassError(
            "forced_span_changed", "force ships your spans as written, and the check that they shipped "
                                   "unchanged could not run, so the forced build refuses")
    overrides, unaligned = found
    mine = [o for o in overrides if o.get("authored")
            and not (o.get("field") == "wait_mask" and not o.get("dropped"))]
    mine += [dict(u, diff="it fits two places in the applied program equally, so not checked"
                  if u.get("ambiguous") else "not found in the applied program, so not checked")
             for u in unaligned if u.get("authored")]
    if not mine:
        return None
    rows = "; ".join(f"line {o['line']} (`{o['text']}`): {o['diff']}" for o in mine[:8])
    more = f" (and {len(mine) - 8} more)" if len(mine) > 8 else ""
    return InlineSassError(
        "forced_span_changed",
        f"force ships the stall, yield and scoreboards of your spans as written, adding only a wait a row "
        f"needs, but the exact re-run changed {len(mine)} field(s) of them, or could not check them: "
        f"{rows}{more}. The forced build refuses rather than ship timing you did not write; leave the row "
        "without a span to let the scheduler place it",
        detail={"rows": [{k: o.get(k) for k in ("block", "row", "line", "text", "diff", "reason")}
                         for o in mine]})


def _pair_line(d: Dict[str, Any]) -> Any:
    """The source line a refused pair is named by: its consumer's, else its producer's (a compiler row has
    none)."""
    c, p = (d.get("consumer") or {}).get("line"), (d.get("producer") or {}).get("line")
    return c if c is not None else p


def _forced_scope(marker: Optional[Dict[str, Any]], audit: Optional[Dict[str, Any]] = None) -> None:
    """Raise when a block-only force would ship a row below the scheduler's floor that no forced block
    covers. The re-run schedules the whole cubin in exact, while the refusal it answers named only the first
    kernel's pairs, so another block's or kernel's pairs would ship unchecked. A pair
    ships only when each of its rows in a block sits in a forced block and at least one does, and a row the
    audit would change (a raised stall, an added wait) only when it sits in a forced block. A pair with no
    row in a block, a change outside the forced blocks, a floor audit that could not map its records to
    source lines or did not complete (``audit``: the build's ``sched["audit"]``), or an audit marker with
    findings but no pair or change cannot be tied to a forced block, so each refuses too, unless the whole
    build is forced."""
    f = _force.current()
    if f is None or f.build or not marker:
        return

    def blocks(d: Dict[str, Any]) -> Set[Any]:
        return {e["block"] for e in (d.get("producer") or {}, d.get("consumer") or {})
                if e.get("in_block") and e.get("block") is not None}

    def named(ds: List[Dict[str, Any]]) -> str:
        return "; ".join(str(d.get("pair")) + (f" (line {_pair_line(d)})" if _pair_line(d) is not None else "")
                         for d in ds[:4]) + (f"; and {len(ds) - 4} more" if len(ds) > 4 else "")

    def change(c: Dict[str, Any]) -> str:
        """``b_plain row 1 (stall 1 -> 5)``: the row counted from 1, as the marker's note counts it."""
        what = ", ".join(f"{k} {v[0]} -> {v[1]}" for k, v in c.items() if isinstance(v, list) and len(v) == 2)
        row = c.get("row")
        return (f"{c.get('function') or 'a kernel'} row {row + 1 if isinstance(row, int) else '?'}"
                + (f" in block {c['block']}" if c.get("block") is not None else "")
                + (f" ({what})" if what else ""))

    deps = list(marker.get("deps") or [])
    other = [d for d in deps if blocks(d) and not all(f.covers(b) for b in blocks(d))]
    loose = [d for d in deps if not blocks(d)]
    changes = list(marker.get("changes") or [])
    moved = [c for c in changes if c.get("block") is None or not f.covers(c["block"])]
    unmapped = [str(u) for u in (audit or {}).get("unmapped") or []]
    unexplained = not unmapped and (
        (bool((audit or {}).get("records")) and (audit or {}).get("mapped") is False)
        or bool((audit or {}).get("error"))
        or (marker.get("kind") == "exact_pinned_audit" and not deps and not changes))
    parts = []
    if other:
        parts.append(f"{len(other)} pair(s) in a block whose own force is off: {named(other)}")
    if loose:
        parts.append(f"{len(loose)} pair(s) with no row in any block: {named(loose)}")
    if moved:
        parts.append(f"{len(moved)} row(s) outside the forced blocks that pass the floor only if they change: "
                     + "; ".join(change(c) for c in moved[:4])
                     + (f"; and {len(moved) - 4} more" if len(moved) > 4 else ""))
    if unmapped:
        parts.append(f"{len(unmapped)} record(s) the floor audit could not map to your source lines: "
                     + "; ".join(unmapped[:4]) + (f"; and {len(unmapped) - 4} more" if len(unmapped) > 4 else ""))
    elif unexplained:
        parts.append("findings it could not tie to your source lines"
                     + (f" ({str(marker.get('note'))[:400]})" if marker.get("note") else ""))
    if parts:
        raise InlineSassError(
            "forced_block_scope",
            "force covers only the blocks that ask for it, and the forced re-run in exact would also ship rows "
            "below the scheduler's floor that it could not tie to a forced block: " + "; and ".join(parts)
            + ". Add force to the options of the block that holds them, or force the whole build if you mean "
            "every row to ship as written",
            detail={"pairs": [{k: d.get(k) for k in ("pair", "rule", "need", "pinned")} for d in other + loose],
                    **({"changes": moved} if moved else {}),
                    **({"unmapped": unmapped} if unmapped else {}),
                    **({"unexplained": True} if unexplained else {})})


def _mark_unverified(result: InlineSassResult, manifest: Manifest, sched: Dict[str, Any]) -> None:
    """The build's ``unverified_schedule``, set once: a raw-word build's audit, else an exact build's floor
    audit findings (UNVERIFIED_SCHEDULE.md, D145); a ``sched(unsafe_measured)`` label joins either, never
    replacing it. Raises InlineSassError when a raw-word audit is incomplete."""
    manifests = [result.manifest] if result.manifest else None
    if raw_blocks(manifest):
        result.unverified_schedule = raw_unverified(sched, manifests)
    if result.unverified_schedule is None:
        try:
            from .sched_explain import audit_unverified
            result.unverified_schedule = audit_unverified(sched, manifests)
        except Exception as e:           # fail closed: a finding, not silence
            if (sched.get("audit") or None) is not None:
                result.unverified_schedule = {
                    "kind": "exact_pinned_audit", "shipped_mode": "exact",
                    "reason": "exact has no floor layer, and the floor "
                              "audit could not be read",
                    "deps": [], "note": f"{type(e).__name__}: {e}"}
    if (sched or {}).get("below_contract"):
        result.unverified_schedule = below_contract_marker(
            sched["below_contract"], base=result.unverified_schedule)


def _left_words(left: Dict[str, List[int]], functions: List[str]) -> str:
    """The scoped build's loud warning: which kernels keep marker loops and what to do."""
    def one(fn: str, ids: List[int]) -> str:
        if not ids:
            return f"{fn} (a marker-shaped row the matcher could not read)"
        return f"{fn} (block{'s' if len(ids) > 1 else ''} {', '.join(map(str, ids))})"
    names = "; ".join(one(fn, ids) for fn, ids in sorted(left.items()))
    return (f"this build patches only {', '.join(functions)}: {names} still hold their "
            "__sass__ blocks as the marker loops the pre-pass compiled, whose misaligned "
            "shared stores fault the GPU, so a run of those kernels on this cubin refuses. "
            "Build without a function to patch every kernel, or run them on an apply that "
            "patched them")


def match_and_patch(cubin: "bytes | str",
                    manifest: "Manifest | Dict[str, Any] | None" = None, *,
                    manifests: Optional[List[Any]] = None,
                    arch: str, workdir: Optional[str] = None,
                    mode: Optional[str] = None,
                    mode_level: Optional[ModeLevel] = None,
                    functions: Optional[List[str]] = None,
                    dry_run: bool = False,
                    report_mode_diff: bool = True, keep: bool = False,
                    line_map: bool = True,
                    line_translation: Optional[Dict[str, Optional[Dict[int, int]]]] = None,
                    verify: str = "inline",
                    sb_scope: str = patch_mod.DEFAULT_SB_SCOPE,
                    on_pressure: str = "auto",
                    pred_live_out: str = "warn",
                    _pre: Optional[Dict[str, Any]] = None,
                    force: bool = False,
                    _forced_mode: Optional[str] = None,
                    _bracket_pass: int = 0,
                    sass_values: Optional[Dict[str, Dict[str, Optional[str]]]] = None
                    ) -> InlineSassResult:
    """Match + bind + patch an already-compiled cubin: the stable seam of
    ``serve/inline_sass_ops.py::_engine_patch``, which compiles itself and passes the cubin path and the
    stored ``manifests``.

    ``workdir=None`` uses a private temp dir; ``keep=False`` removes every engine work file. ``dry_run``
    stops after bind. ``line_translation`` (contract §13.1): per marked-file basename, marked -> compiled
    lines for a split twin (a None value = identity; an uncovered block or line refuses).
    ``verify="deferred"`` stages the redump byte-verify and oracle gate for ``result.verify_cb()``. ``_pre``
    is driver-internal.

    ``mode`` is a scheduling preset (an old name resolves); None reads the global default
    (``KG_SCHED_DEFAULT``), then the built-in one. ``mode_level`` says where the caller's mode came from
    (request by default, or a global setting it resolved), for the result's ``sched.source``.
    ``sass_values``: ``{kernel symbol: {NAME: value}}``, the defines each kernel's ``#NAME`` rows may read
    (sass_defines.py); the names they did read come back as ``result.sass_defines``."""
    try:
        mode, mode_level = request_mode(mode, mode_level)
    except InlineSassError as e:
        return refusal_result("syntax", e)
    if _bracket_pass == 0 and not dry_run and bracket.has_pairs(manifest, manifests):
        return _bracket_passes(cubin, dict(
            manifest=manifest, manifests=manifests, arch=arch, workdir=workdir, mode=mode,
            mode_level=mode_level, functions=functions, dry_run=dry_run, report_mode_diff=report_mode_diff,
            keep=keep, line_map=line_map, line_translation=line_translation, verify=verify, sb_scope=sb_scope,
            on_pressure=on_pressure, pred_live_out=pred_live_out, _pre=_pre, force=force,
            _forced_mode=_forced_mode, sass_values=sass_values))
    if not _force.running():
        # force (force.py, docs/INLINE_SASS.md §20): this call re-enters inside run_forced
        kw = dict(manifest=manifest, manifests=manifests, arch=arch,
                  workdir=workdir, mode=mode, mode_level=mode_level, functions=functions,
                  dry_run=dry_run, report_mode_diff=report_mode_diff,
                  keep=keep, line_map=line_map,
                  line_translation=line_translation, verify=verify,
                  sb_scope=sb_scope, on_pressure=on_pressure,
                  pred_live_out=pred_live_out, _pre=_pre, _bracket_pass=_bracket_pass,
                  sass_values=sass_values)
        mans = manifests if manifests is not None else (
            [manifest.to_json() if hasattr(manifest, "to_json") else manifest]
            if manifest is not None else None)
        forced_kw = dict(kw, _forced_mode=EXACT_SCHED_MODE, workdir=(
            os.path.join(workdir, "forced") if workdir else None))
        return run_forced(lambda: match_and_patch(cubin, **kw),
                          rerun_exact=lambda: match_and_patch(cubin, **forced_kw),
                          build=force, mode=mode, manifests=mans,
                          dry_run=bool(dry_run))
    t_all = time.perf_counter()
    # claimed here, so a mode_diff thread this op leaves behind stops once a later op starts
    md_gen = _md_new_generation()
    pre = dict(_pre or {})
    timings: Dict[str, Any] = dict(pre.get("timings", {}))
    warnings: List[str] = list(pre.get("warnings", []))

    # validated here too: the dry-run path never reaches patch_cubin
    ok_arch, why_arch = arch_supported(arch)
    if not ok_arch:
        return refusal_result("arch", InlineSassError("arch_unsupported", why_arch))
    if sb_scope not in patch_mod.SB_SCOPES:
        return refusal_result("sb_scope", InlineSassError(
            "sb_scope",
            f"unknown scoreboard scope {sb_scope!r}; want one of "
            + ", ".join(sorted(patch_mod.SB_SCOPES))))
    try:
        manifest, block_files = _resolve_manifests(manifest, manifests)
        block_xl = _block_translation(manifest, block_files, line_translation)
    except InlineSassError as e:
        return refusal_result("match", e)
    if isinstance(cubin, str):
        try:
            with open(cubin, "rb") as f:
                cubin = f.read()
        except OSError as e:
            return refusal_result("match", InlineSassError("match", f"cannot read the cubin file: {e}"))

    auto_workdir = workdir is None
    if auto_workdir:
        workdir = tempfile.mkdtemp(prefix="inline_sass_")
    manifest_json = manifest.to_json()
    marked_source = pre.get("marked_source")

    # The one dump runs on a helper thread under match + bind (both dump-independent).
    dump_box: Dict[str, Any] = {}
    dump_thread: Optional[threading.Thread] = None
    # the pristine waiver's pre-edit side, computed beside bind, dump and edit; stopped once the apply returns
    ahead: Dict[str, Any] = {}

    def stop_ahead() -> None:
        h = ahead.pop("h", None)
        if h is not None:
            h.cancel()

    def join_dump() -> None:
        if dump_thread is not None:
            dump_thread.join()

    def cleanup() -> None:
        if keep:
            return
        if auto_workdir:
            shutil.rmtree(workdir, ignore_errors=True)
        else:
            _remove_work_files(workdir)

    def stamp_total() -> None:
        timings["total"] = round((time.perf_counter() - t_all) * 1e3 + pre.get("elapsed_ms", 0.0), 1)

    # the preset the build resolved, once it has (a refusal after that point reports it too)
    resolved: Dict[str, Any] = {}

    def refuse(stage: str, err: BaseException, **ctx: Any) -> InlineSassResult:
        stop_ahead()
        join_dump()
        cleanup()
        if isinstance(getattr(err, "timings_ms", None), dict):
            timings.setdefault("patch", dict(err.timings_ms))     # how far the patch stage got
        r = refusal_result(stage, err, **ctx)
        r.sched = dict(resolved)
        r.manifest = manifest_json
        r.marked_source = marked_source
        r.warnings = warnings
        stamp_total()
        r.timings_ms = timings
        return r

    # a functions=[...] build checks the build-wide rules on its selected blocks, after the match
    scoped = functions is not None
    try:
        if not scoped:
            _force_blocks(manifest)
        if _forced_mode is not None:
            # the forced floor re-run ships exact, whatever a block asked
            eff_mode, mode_why = _forced_mode, "forced"
        elif scoped:
            eff_mode, mode_why = _lenient_mode(manifest, mode), "default"
        else:
            eff_mode, mode_why = _effective_mode(manifest, mode)
        if not scoped:
            _raw_build_checks(manifest, eff_mode, sb_scope, arch)
            resolved.update(sched_source(manifest, eff_mode, mode_why, mode_level))
        _check_mode_arch(eff_mode, arch)
    except InlineSassError as e:
        return refuse("syntax", e)

    # Idempotent: free when compile_and_patch already did it.
    try:
        warm = resident.prewarm(arch, eff_mode)
    except InlineSassError as e:
        return refuse("unavailable", e)
    timings.setdefault("prewarm", warm["total_ms"])
    if "prewarm_parts" not in timings:
        _note_prewarm_parts(timings, warm)

    cubin = bytes(cubin)
    sha_a = patch_mod._sha(cubin)

    if not dry_run:
        def run_predump() -> None:
            try:
                dump_box["res"] = patch_mod.predump(cubin, workdir)
            except BaseException as e:    # surfaces at the patch stage
                dump_box["error"] = e
        from .. import items
        dump_thread = threading.Thread(target=items.heads.carried(toolbox.carry(run_predump),
                                       "the inline source predump"), name="inline-sass-predump")
        dump_thread.start()

    # match, reused when only block bodies changed
    from .matcher import left_marker_functions, match_cubin
    cache_key = _match_cache_key(arch, sha_a, manifest, functions, block_xl, pred_live_out)
    match = _match_cache_get(cache_key)
    if match is not None:
        timings["match"] = "cached"
        timings["decode"] = "cached"
    else:
        t0 = time.perf_counter()
        try:
            match = match_cubin(cubin, manifest, arch=arch, functions=functions,
                                line_translation=block_xl,
                                pred_live_out=pred_live_out)
        except InlineSassError as e:
            return refuse("match", bracket.in_loop(manifest, e) or e, sha_a=sha_a)
        timings["match"] = round((time.perf_counter() - t0) * 1e3, 1)
        timings["decode"] = round(match.timings_ms.get("decode", 0.0), 1)
        if match.instances:
            _match_cache_put(cache_key, match)
    match.cubin_sha256 = sha_a                    # the pin patch_cubin checks
    warnings.extend(match.warnings)
    if not match.instances:
        return refuse("match", InlineSassError(
            "match", "no __sass__ instance survived compilation (every "
            "block compiled out), so there is nothing to patch: a block in a preprocessor branch that is off, or "
            "in code ptxas removed, compiles to nothing. The fix: build the source again, because a build whose "
            "blocks all compiled out ships as a plain build that runs as it is"), sha_a=sha_a)

    # a scoped build leaves every other function's blocks as their marker loops: say so first
    left = left_marker_functions(match, manifest, functions)
    if left:
        warnings.insert(0, _left_words(left, functions))
    sel = manifest                    # the blocks this build patches
    try:
        if scoped:
            # the build-wide checks, on the selected functions' blocks only
            sel = _selected_blocks(manifest, {i.block_id for i in match.instances})
            _force_blocks(sel)
            try:
                if _forced_mode is None:
                    eff_mode, mode_why = _effective_mode(sel, mode)
                _raw_build_checks(sel, eff_mode, sb_scope, arch)
                resolved.update(sched_source(sel, eff_mode, mode_why, mode_level))
                _check_mode_arch(eff_mode, arch)
            except InlineSassError as e:
                raise _Refused("syntax", e)
            try:
                resident.prewarm(arch, eff_mode)            # free when warm
            except InlineSassError as e:
                raise _Refused("unavailable", e)
        if not dry_run:
            ahead["h"] = _warm_pristine(cubin, match, eff_mode)
        binds, defines_read = _bind_all(match, manifest, arch=arch, mode=eff_mode, on_pressure=on_pressure,
                                        timings=timings, warnings=warnings, sass_values=sass_values)
    except _Refused as r:
        return refuse(r.stage, r.err, sha_a=sha_a)
    except BaseException:
        stop_ahead()
        raise

    if dry_run:
        instances = _instance_reports(match, binds)
        regc = patch_mod.grown_regcounts(match, binds)
        _sbmin, _sbmax = patch_mod.SB_SCOPES[sb_scope]
        sched = {"mode": eff_mode, "mode_why": mode_why, "dry_run": True,
                 "sb_scope": sb_scope,
                 "min_tier": _sbmin, "max_tier": _sbmax, "tier": None,
                 "filled_rows": None, "mode_diff": None,
                 **sched_source(sel, eff_mode, mode_why, mode_level)}
        if mode_why == "block override":
            sched["mode_note"] = override_note(eff_mode, mode, mode_level)
        cleanup()
        timings["prep_overlapped"] = pre.get("prep_overlapped", timings.get("prewarm", 0.0))
        stamp_total()
        return InlineSassResult(
            ok=True, code="PASS", reason="", manifest=manifest_json,
            instances=instances, marked_source=marked_source,
            cubin_a=cubin, cubin_b=None, sha_a=sha_a, sha_b=None,
            regcount=regc, sched=sched, timings_ms=timings,
            warnings=warnings, unpatched_functions=left)

    join_dump()
    if "error" in dump_box:
        return refuse("patch", dump_box["error"], sha_a=sha_a)
    predumped = dump_box.get("res")
    if predumped is not None:
        timings["dump_overlapped"] = predumped["ms"]
        timings["dump_source"] = predumped.get("source", "kernelbox")
    line_tags = _line_tags_of(manifest, block_files,
                              file_override=pre.get("file_tag"),
                              block_translation=block_xl)
    # mode_diff's partner fill reads only the pre-fill snapshot, so it starts beside the apply, and the
    # inline diff runs while the apply waits for its oracle gate
    beside = (BesideFills(arch, eff_mode, (i.function for i in match.instances))
              if report_mode_diff else None)
    instances_by_fn: Dict[str, int] = {}
    for inst in match.instances:
        instances_by_fn[inst.function] = instances_by_fn.get(inst.function, 0) + 1
    # inside mode_diff.after_reply, a caller that owns the work files (keep) settles the diff after its reply
    md_after_reply = report_mode_diff and keep and after_reply_wanted()
    gate_wait_diff = (GateWaitDiff(instances_by_fn, arch=arch, mode=eff_mode, beside=beside)
                      if report_mode_diff and not md_after_reply else None)
    t0 = time.perf_counter()
    try:
        # __clk__: ptxas's windows, read before the patch so a row that is not the body's can move
        # ahead of the start capture (bracket.hoist_plan)
        brackets = (bracket.windows(cubin, manifest, match, workdir=workdir, translation=block_xl)
                    if bracket.has_pairs(manifest) else None)
        pres = patch_mod.patch_cubin(cubin, match, binds, arch=arch,
                                     mode=eff_mode, workdir=workdir,
                                     predump=predumped, line_map=line_map,
                                     line_tags=line_tags, verify=verify,
                                     sb_scope=sb_scope, line_translation=line_translation,
                                     on_prefill=beside.start if beside is not None else None,
                                     brackets=brackets, while_gate=gate_wait_diff)
    except BaseException as e:
        stop_ahead()
        if beside is not None:
            beside.cancel()
        if isinstance(e, InlineSassError):
            return refuse("patch", e, sha_a=sha_a)
        raise
    stop_ahead()
    t_prove = time.perf_counter()
    try:
        # __clk__: nothing crosses either capture (bracket.py), in each function the match placed
        # its blocks in, read through the split file's line map when there is one
        held: Dict[int, Set[str]] = {}
        for inst in match.instances:
            held.setdefault(inst.block_id, set()).add(inst.function)
        notes, bracket_subs = bracket.prove(pres.cubin, manifest, workdir=workdir, held=held,
                                            translation=block_xl,
                                            rw=patch_mod._bracket_rw(arch) if patch_mod._moves_allowed(arch)
                                            else None)
        warnings.extend(bracket.hoist_notes(getattr(pres, "hoisted", None) or [], block_xl) + notes)
        if _bracket_pass == 2:
            warnings.extend(bracket.basis_notes(manifest, bracket_subs))
    except InlineSassError as e:
        if beside is not None:
            beside.cancel()
        return refuse("patch", e, sha_a=sha_a)
    timings["patch"] = dict(pres.timings_ms)
    timings["patch"]["prove"] = round((time.perf_counter() - t_prove) * 1e3, 1)     # the __clk__ proof
    timings["patch"]["total"] = round((time.perf_counter() - t0) * 1e3, 1)
    # the DWARF rewrite's own wall time (0.0 when nothing was rewritten)
    timings["line_map"] = pres.timings_ms.get("line_map", 0.0)
    markers = _markers_warning(pres.line_map)
    if markers:
        warnings.append(markers)
    instance_notes: Dict[Tuple[str, int, int], List[str]] = {}
    spans, found = _patch_notes(pres, binds, warnings, instance_notes)
    if _forced_mode is not None:
        changed = _changed_spans(found)
        if changed is not None:
            if beside is not None:
                beside.cancel()
            return refuse("patch", changed, sha_a=sha_a)

    sched = dict(pres.sched)
    sched["mode_why"] = mode_why
    if mode_why == "block override":
        # the page shows this sentence in place of the bare reason
        sched["mode_note"] = override_note(eff_mode, mode, mode_level)
    # what ran and where the setting came from (rsi_core.sched_presets.Sched.report)
    sched.update(sched_source(sel, eff_mode, mode_why, mode_level))
    # mode_diff is report-only. With a deferred verify, or inside mode_diff.after_reply, the work files outlive
    # this call, so it runs on a thread the caller joins; otherwise cleanup() would remove its inputs, and it
    # ran while the apply waited for its oracle gate, or runs here when it did not.
    waited = gate_wait_diff.answer(pres) if gate_wait_diff is not None else None
    deferred_md = None
    verify_pending = (getattr(pres, "verification", None) or {}).get("status") == "pending"
    if report_mode_diff and (verify_pending or md_after_reply):
        deferred_md = DeferredModeDiff(pres, instances_by_fn, arch=arch, mode=eff_mode,
                                       warnings=warnings, sched=sched, timings=timings, gen=md_gen,
                                       beside=beside)
    elif waited is not None:
        sched["mode_diff"], said, timings["mode_diff"] = waited
        warnings.extend(said)
    elif report_mode_diff:
        t0 = time.perf_counter()
        sched["mode_diff"] = _mode_diff(pres, instances_by_fn, arch=arch, mode=eff_mode, warnings=warnings,
                                        beside=beside)
        timings["mode_diff"] = round((time.perf_counter() - t0) * 1e3, 1)
    else:
        sched["mode_diff"] = None

    instances = _instance_reports(match, binds, instance_notes, pins=found)
    if keep and auto_workdir:
        warnings.append(f"inline-sass work files kept in {workdir}")
    verification = dict(getattr(pres, "verification", None) or {"status": "verified"})
    verification.update(verification_scope(verification["status"], sched))
    deferred_cb = (getattr(pres, "deferred_verify", None)
                   if verification.get("status") == "pending" else None)
    if deferred_cb is None:
        cleanup()
    # else the deferred verification needs the work files; verify_cb removes them

    timings["prep_overlapped"] = pre.get("prep_overlapped",
                                         timings.get("prewarm", 0.0))
    stamp_total()
    result = InlineSassResult(
        ok=True, code="PASS",
        reason="", manifest=manifest_json, instances=instances,
        marked_source=marked_source, cubin_a=cubin, cubin_b=pres.cubin,
        sha_a=sha_a, sha_b=pres.sha256,
        regcount=pres.regcount, sched=sched, line_map=dict(pres.line_map),
        timings_ms=timings, warnings=warnings, verification=verification,
        unpatched_functions=left, sass_defines=defines_read)
    result.spans = spans
    t0 = time.perf_counter()
    try:
        _mark_unverified(result, sel, sched)
        if _forced_mode is not None:
            _forced_scope(result.unverified_schedule, (sched or {}).get("audit"))
    except InlineSassError as e:
        if deferred_md is not None:
            deferred_md.reap()            # never started: its fills beside are stopped
        if deferred_cb is not None:
            cleanup()
        return refusal_result("patch", e)
    stamp_verdict(result)
    # the verdict store's word on the patched bytes (a lookup, and a record when it holds markers)
    timings["verdict_stamp"] = round((time.perf_counter() - t0) * 1e3, 1)
    stamp_total()
    if deferred_cb is not None:
        def _verify_and_cleanup() -> Dict[str, Any]:
            try:
                return _verify_then_stamp(result, deferred_cb)
            finally:
                cleanup()
        result.verify_cb = _verify_and_cleanup
    if deferred_md is not None:
        deferred_md.attach(result)
    if _bracket_pass == 1:
        result.bracket_subs = bracket_subs
    return result


def _verify_then_stamp(result: Any, deferred_cb: Callable[[], Any]) -> Any:
    """Run the staged check, then stamp ``result.verdict`` with the store's word on its bytes.

    The check's record of the bytes, the verb's read of the store after it and the stamp's read are one
    judgement, so they share one walk of the verifier's trees (kerneltools ``shared_walk``), where each
    read walked the trees twice. The record's own re-check of the identity still walks them fresh. When
    a verifier input moved inside the block, the stamp reads the store again outside it, as each read
    did on its own. This block wraps verifier code, so verify-applied must make no non-capture
    identity read before its record's fresh re-check (kerneltools ``shared_walk`` says why)."""
    settled: Dict[str, Any] = {}
    with patch_mod._kbox().shared_walk() as walk:
        got = deferred_cb()
        settled = got if isinstance(got, dict) else {}
        # verify-applied may have recorded the bytes: read the store again
        stamp_verdict(result, record=False, settled=settled)
    if walk.moved:
        stamp_verdict(result, record=False, settled=settled)
    return got


def _note_prewarm_parts(timings: Dict[str, Any], warm: Optional[Dict[str, Any]]) -> None:
    """Which loads a cold prewarm paid for (the scheduler alone is tens of seconds on a busy box)."""
    if warm and not warm.get("was_warm", True):
        timings["prewarm_parts"] = {k: warm[k + "_ms"] for k in ("assembler", "scheduler", "rw")
                                    if isinstance(warm.get(k + "_ms"), (int, float))}


def _nvcc_beside_prewarm(rw: Any, marked_path: str, cubin_path: str, *, arch: str, eff_mode: str,
                         lineinfo: bool, nvcc_opt: str, extra: Optional[List[str]], workdir: str,
                         compile_scanned, report_mode_diff: bool, warnings: List[str]):
    """nvcc on a thread while this one prewarms the build's scheduler (and mode_diff's partner). Returns
    (box, prep_err, prep_ms): box holds proc, refusal, error and ms from the compile."""
    from .. import nvrtc_path, nvtools
    box: Dict[str, Any] = {}

    def run_nvcc() -> None:
        t1 = time.perf_counter()
        # the marked copy is this tool's rewrite: a kernel's "nvrtc" builds it with auto
        derived = nvrtc_path.derived()
        try:
            if compile_scanned is None:
                with derived:
                    box["proc"] = nvtools.compile_cubin(
                        marked_path, cubin_path, arch=arch, lineinfo=lineinfo,
                        opt=nvcc_opt, extra=list(extra or []) + _quote_dir(workdir) or None)
            else:
                # the scan allows this rewrite's own marker loops and refuses any other
                own = frozenset(int(b.id_marker["off"])
                                for b in rw.manifest.blocks
                                if "off" in b.id_marker)
                with derived:
                    box["proc"], box["refusal"] = compile_scanned(
                        marked_path, cubin_path, own_marker_offsets=own,
                        arch=arch, lineinfo=lineinfo, opt=nvcc_opt,
                        extra=list(extra or []))
        except Exception as e:                       # missing nvcc, OSError
            box["error"] = e
        box["ms"] = round((time.perf_counter() - t1) * 1e3, 1)

    th = threading.Thread(target=toolbox.carry(run_nvcc), name="inline-sass-nvcc")
    th.start()
    t0 = time.perf_counter()
    prep_err: Optional[InlineSassError] = None
    try:
        box["prewarm"] = resident.prewarm(arch, eff_mode)
        other = mode_diff_partner(eff_mode)
        if report_mode_diff and not (other == "exact" and exact_refusal(arch)):
            try:
                resident.scheduler(arch, other)
            except InlineSassError as e:
                warnings.append(f"mode_diff will be skipped: {e}")
    except InlineSassError as e:
        prep_err = e                                  # reported after the join
    prep_ms = round((time.perf_counter() - t0) * 1e3, 1)
    th.join()
    return box, prep_err, prep_ms


def _warm_pristine(cubin: bytes, match: Any, mode: str) -> Any:
    """The patched kernels' pre-edit side of the pristine waiver, started in forked children beside the
    bind, dump and edit (kerneltools.sassedit.warm_pristine), so the first patch of a new base or a new
    verifier finds it computed. Report-only: None when nothing could start."""
    try:
        return patch_mod._kbox().warm_pristine(
            cubin, sorted({i.function for i in match.instances}), mode=mode)
    except Exception:                                   # noqa: BLE001 - the waiver computes it
        return None


class _given_source:
    """``stable_source``'s interface over a caller's path: the marked file written there."""

    def __init__(self, path: str, text: bytes):
        self.path, self.text = path, text

    def __enter__(self) -> str:
        with open(self.path, "wb") as f:
            f.write(self.text)
        return self.path

    def __exit__(self, *exc) -> None:
        return None


def compile_and_patch(source: "bytes | str", *, arch: str, workdir: str,
                      mode: Optional[str] = None, mode_level: Optional[ModeLevel] = None,
                      nvcc_opt: str = "-O3",
                      lineinfo: bool = True,
                      functions: Optional[List[str]] = None,
                      report_mode_diff: bool = True,
                      keep: bool = False,
                      file_label: str = "<src>",
                      line_map: bool = True,
                      sb_scope: str = patch_mod.DEFAULT_SB_SCOPE,
                      on_pressure: str = "auto",
                      pred_live_out: str = "warn",
                      extra: Optional[List[str]] = None,
                      append: str = "",
                      trace=None,
                      counter_base: int = 0,
                      compile_scanned=None,
                      force: bool = False,
                      source_dir: Optional[str] = None,
                      sass_values: Optional[Dict[str, Dict[str, Optional[str]]]] = None,
                      ) -> InlineSassResult:
    """Rewrite, compile, match, bind and patch one source text (contract §9); nvcc runs on a thread while
    this one prewarms (``prep_overlapped``). ``source_dir``: the caller's directory to write and compile
    the marked file in (a project tree's copy, so its quoted includes resolve beside it); None = a
    directory keyed by name and text (``stable_source``).

    ``file_label`` names the marked file so cubin A's DWARF and the line map use the user's name (§13).
    ``extra``: extra nvcc arguments, as the command line takes them: a caller splits a person's comma lists of
    folders where those flags enter (nvtools.split_search_lists, as the CLI and the ktime probe do), since ``extra``
    may hold the caller's own paths, each of which must stay one argument. ``append``: text after the last line, so
    no manifest line moves.
    ``trace`` (a tracepoints.TracePlan), ``counter_base`` (must match the plan's, or every binder probe
    silently drops) and ``compile_scanned`` (the block trace's compile seam, which refuses text the scan did
    not allow) serve the block-trace twin; a normal patch passes none of them. ``mode``, ``mode_level`` and
    ``sass_values`` (each kernel symbol's defines for its ``#NAME`` rows) as ``match_and_patch``'s."""
    try:
        mode, mode_level = request_mode(mode, mode_level)
    except InlineSassError as e:
        return refusal_result("syntax", e)
    if _force.current() is None:
        # the force context spans the rewrite checks before nvcc and match/bind/patch after it
        with _force.forcing(build=force):
            return compile_and_patch(
                source, arch=arch, workdir=workdir, mode=mode, mode_level=mode_level,
                nvcc_opt=nvcc_opt, lineinfo=lineinfo, functions=functions,
                report_mode_diff=report_mode_diff, keep=keep,
                file_label=file_label, line_map=line_map, sb_scope=sb_scope,
                on_pressure=on_pressure, pred_live_out=pred_live_out,
                extra=extra, append=append, trace=trace,
                counter_base=counter_base, compile_scanned=compile_scanned,
                force=force, source_dir=source_dir, sass_values=sass_values)
    t_all = time.perf_counter()
    src = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    timings: Dict[str, Any] = {}
    warnings: List[str] = []

    ok_arch, why_arch = arch_supported(arch)
    if not ok_arch:
        # before nvcc and the scheduler warm-up: the caller should not pay 11 s to learn this
        return refusal_result("arch", InlineSassError("arch_unsupported",
                                                      why_arch))
    if "-G" in nvcc_opt.split():
        return refusal_result("compile", InlineSassError(
            "compile", "-G builds are refused in v1: debug codegen reorders "
            "and duplicates the marker loops; build without -G"))

    from .rewrite import rewrite_source
    t0 = time.perf_counter()
    try:
        rw = rewrite_source(src, file_label=file_label, trace=trace, counter_base=counter_base)
    except InlineSassError as e:
        r = refusal_result("syntax", e)
        r.timings_ms = {"rewrite": round((time.perf_counter() - t0) * 1e3, 1)}
        return r
    timings["rewrite"] = round((time.perf_counter() - t0) * 1e3, 1)

    # the preset the build resolved, once it has: a refusal after that point reports it too
    resolved: Dict[str, Any] = {}

    def early_refusal(err: InlineSassError) -> InlineSassResult:
        r = refusal_result("syntax", err)
        r.sched = dict(resolved)
        r.timings_ms = timings
        return r
    if not rw.manifest.blocks:
        return early_refusal(InlineSassError(
            "syntax", "no __sass__ block found in the source; inline-sass "
            "compiles sources that contain __sass__ blocks — compile plain CUDA with nvcc directly"))
    try:
        if functions is None:
            _force_blocks(rw.manifest)
            eff_mode, _why = _effective_mode(rw.manifest, mode)
            resolved.update(sched_source(rw.manifest, eff_mode, _why, mode_level))
            _raw_build_checks(rw.manifest, eff_mode, sb_scope, arch)
        else:
            # the selected functions' blocks are known only after the match, which checks them
            eff_mode = _lenient_mode(rw.manifest, mode)
        _check_mode_arch(eff_mode, arch)
    except InlineSassError as e:
        return early_refusal(e)

    os.makedirs(workdir, exist_ok=True)
    # contract §13: the marked file carries the user's name for nvcc's DWARF file table
    marked_name = getattr(rw, "marked_filename", None) or "marked.cu"
    text = bytes(rw.marked)
    if append:
        # after the last line, so every line the manifest names keeps its number
        text += b"\n" + (append.encode("utf-8") if isinstance(append, str) else append)
    # compiled from a path fixed by name and text, never the work dir (stable_source)
    src_file = stable_source(marked_name, text) if source_dir is None else \
        _given_source(os.path.join(source_dir, marked_name), text)
    try:
        marked_path = src_file.__enter__()
    except (OSError, InlineSassError) as e:
        r = refusal_result("compile", InlineSassError(
            "unavailable", f"cannot write the source nvcc compiles under {source_dir or src_root()} "
            f"({e})" + ("" if source_dir else f"; point {SRC_ROOT_ENV} at a writable dir")))
        r.timings_ms = timings
        return r
    cubin_path = os.path.join(workdir, "a.cubin")
    try:
        if keep:   # the kept work files still show what nvcc compiled
            with open(os.path.join(workdir, marked_name), "wb") as f:
                f.write(text)
        box, prep_err, prep_ms = _nvcc_beside_prewarm(
            rw, marked_path, cubin_path, arch=arch, eff_mode=eff_mode, lineinfo=lineinfo,
            nvcc_opt=nvcc_opt, extra=extra, workdir=workdir, compile_scanned=compile_scanned,
            report_mode_diff=report_mode_diff, warnings=warnings)
    finally:
        src_file.__exit__()   # nvcc is done with the source file (or never ran)
    timings["prep_overlapped"] = prep_ms
    timings["nvcc"] = box.get("ms", 0.0)
    _note_prewarm_parts(timings, box.get("prewarm"))

    def compile_refusal(stage: str, err: InlineSassError) -> InlineSassResult:
        r = refusal_result(stage, err)
        r.sched = dict(resolved)
        r.marked_source = rw.marked
        r.manifest = rw.manifest.to_json()
        r.timings_ms = timings
        r.warnings = warnings
        return r

    # precedence: the scan's refusal, then readiness, then the compiler outcome
    bad = box.get("refusal")
    if bad is not None:
        return compile_refusal("compile", InlineSassError(
            str(bad.get("code") or "compile"),
            str(bad.get("reason") or "the scanned compile refused")))
    if prep_err is not None:
        return compile_refusal("unavailable", prep_err)
    if "error" in box:
        e = box["error"]
        code = "unavailable" if isinstance(e, FileNotFoundError) else "compile"
        return compile_refusal("compile", InlineSassError(code, f"nvcc failed: {e}"))
    proc = box["proc"]
    if getattr(proc, "returncode", 1) != 0:
        from .. import nvtools
        stderr = nvtools.clip_stderr(getattr(proc, "stderr", "") or "")
        return compile_refusal("compile", InlineSassError(
            "compile", f"nvcc exited {proc.returncode}:\n{stderr.strip()}"))

    with open(cubin_path, "rb") as f:
        cubin = f.read()

    elapsed = round((time.perf_counter() - t_all) * 1e3, 1)
    result = match_and_patch(
        cubin, rw.manifest, arch=arch, workdir=workdir,
        # a scoped build hands on the asked mode; its blocks' sched(...) are judged after the match
        mode=eff_mode if functions is None else mode, mode_level=mode_level,
        functions=functions, report_mode_diff=report_mode_diff, keep=keep,
        line_map=line_map, sb_scope=sb_scope, on_pressure=on_pressure,
        pred_live_out=pred_live_out, force=force, sass_values=sass_values,
        _pre={"timings": timings, "warnings": warnings,
              "marked_source": rw.marked, "elapsed_ms": elapsed,
              "prep_overlapped": prep_ms,
              # the file nvcc saw, so the line map's tags exist in cubin A's file table
              "file_tag": marked_name})
    if result.ok:
        # a row that keeps FP32 denormals while these flags flush them; without extra, nvcc's IEEE math
        from .. import nvtools
        from .ftz_notes import add_notes
        add_notes(result, [result.manifest], arch, list(extra or []), nvtools.env_flags())
    if not keep:
        # the engine files are gone; the cubin is ours (the source is shared via stable_source)
        try:
            os.unlink(cubin_path)
        except OSError:
            pass
    return result


# The no-SASS reference twin (docs/INLINE_SASS.md §14).
# A text heuristic for the eligibility report, never a gate: a macro-hidden kernel reports "<unknown>".
# Attributes with arguments, such as __launch_bounds__((256), 2) or __attribute__((noinline)), sit between
# __global__ and the name, so the scan steps over each one's argument list by balanced parentheses. A dunder
# name (or __declspec) whose argument list is followed by another name is an attribute; any other name with an
# argument list, __k__(int a) included, is the kernel's own.
_GLOBAL_RE = re.compile(r"\b__global__\b")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


def _close_paren(text: str, i: int) -> int:
    """The offset just past the parenthesis that closes the one at ``i``, or -1 when a ``;`` or ``{`` or
    the end of the text comes first."""
    depth = 0
    for j in range(i, len(text)):
        c = text[j]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return j + 1
        elif c in ";{":
            return -1
    return -1


def _kernel_heads(text: str) -> List[Tuple[int, str]]:
    """``(offset of __global__, kernel name)`` for each kernel head the scan can name."""
    heads: List[Tuple[int, str]] = []
    for m in _GLOBAL_RE.finditer(text):
        i = m.end()
        while i < len(text):
            c = text[i]
            if c in ";{(":
                break                     # no name before the body, or a head this scan cannot read
            ident = _IDENT_RE.match(text, i)
            if not ident or (i > 0 and (text[i - 1].isalnum() or text[i - 1] == "_")):
                i += 1
                continue
            word, i = ident.group(0), ident.end()
            k = i
            while k < len(text) and text[k].isspace():
                k += 1
            if k >= len(text) or text[k] != "(":
                continue                  # a type or a qualifier
            attr = word == "__declspec" or (len(word) > 4 and word.startswith("__") and word.endswith("__"))
            close = _close_paren(text, k)
            if close < 0:
                break
            n = close
            while n < len(text) and text[n].isspace():
                n += 1
            if attr and _IDENT_RE.match(text, n):
                i = close                 # an attribute: the name follows
                continue
            heads.append((m.start(), word))
            break
    return heads


def reference_twin(source: "bytes | str", *,
                   file_label: str = "<src>") -> Dict[str, Any]:
    """The reference twin of ``source`` and its per-kernel eligibility: ``eligible`` (every block has an
    ``else`` reference), ``reference`` (the twin's bytes, or None), ``blocks``, ``kernels`` (only those
    holding blocks) and ``why``. Grammar refusals raise like ``rewrite_source``."""
    from .rewrite import rewrite_reference
    src = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    rr = rewrite_reference(src, file_label=file_label, strict=False)
    text = src.decode("latin-1")
    kernel_heads = _kernel_heads(text)
    # blocks report lines: map them to offsets
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    blocks: List[Dict[str, Any]] = []
    kernels: Dict[str, Dict[str, Any]] = {}
    for row in rr.blocks:
        off = line_starts[min(row["line"], len(line_starts)) - 1]
        name = "<unknown>"
        for head_off, head_name in kernel_heads:
            if head_off < off:
                name = head_name
            else:
                break
        blocks.append({**row, "kernel": name})
        k = kernels.setdefault(name, {"blocks": 0, "with_ref": 0})
        k["blocks"] += 1
        k["with_ref"] += int(bool(row["has_ref"]))
    for k in kernels.values():
        k["eligible"] = k["with_ref"] == k["blocks"]
    why = None
    if not rr.eligible:
        bad = [f"block {b['id']} (line {b['line']}, kernel {b['kernel']})"
               for b in blocks if not b["has_ref"]]
        why = ("no reference twin: " + ", ".join(bad)
               + (" lacks" if len(bad) == 1 else " lack") + " an 'else { ... }' reference body")
    return {"eligible": rr.eligible, "reference": rr.reference,
            "blocks": blocks, "kernels": kernels, "why": why,
            "file": file_label}
