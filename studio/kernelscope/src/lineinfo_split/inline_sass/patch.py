"""kernelbox lanes for inline SASS: replace_region, apply, regcount, oracle (contract §9).

The one kernelbox importer of the inline-SASS engine (contract D8), lazy and allowlisted in
``scripts/api_check.py`` and ``tests/test_no_bypass.py``. The chain is dump -> edit --no-report (one
replace_region op per instance) -> apply-project with minimal-pin, the line map and the oracle gate, which
judges the final bytes (regcounts are stamped inside apply-project), so no second gate runs.
"""
from __future__ import annotations

import atexit
import contextlib
import contextvars
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from rsi_core import io as _rio
from rsi_core import names as _names
from rsi_core import serve_mode

from ..sasstext import base_opcode as _root_of, strip_guard as _strip_guard
from . import arrays as _arrays
from . import hidden_desc as _hd
from . import jumptables as _jt
from .errors import InlineSassError, exact_refusal, hardware_refusal
from .sched_refusal import (GLUE_NOTE_RE, SHIPPED_REFUSAL_WORDS, block_anchor_line, shipped_hint,
                            shipped_map)
from .sched_diagnosis import (_refusal_context, _sched_diagnosis, _unmapped_records,
                              diagnose_sched_refusal, floor_shortfall_hint, lowered_report,
                              raised_report)
from .sweep import (_block_effect, _call_keep_rows, _end_branch_rows, _lane_glue_dead,
                    _region_tail_control, _sweep_dead_producers, _sweep_deleted)
from .syntax import (BELOW_CONTRACT_MODES, BLOCK_SCHED_MODES, EXACT_SCHED_MODE, HARDWARE_SCHED_MODE,
                     canonical_mode)


__all__ = ["PatchResult", "patch_cubin", "predump", "available",
           "prefill_program", "applied_controls", "workspace_rows",
           "diagnose_sched_refusal", "setmaxreg_row_ceilings", "setmaxreg_path_reasons"]

def _gate_of(res) -> Any:
    """The step's oracle-gate verdict; never read from the narration (a pathname could spell a verdict)."""
    return res.facts.get("gate")


def _gate_accepts(verdict: Any, sha256: str) -> bool:
    """True only for an accepting oracle-gate verdict on exactly the bytes hashing to ``sha256``."""
    return (isinstance(verdict, dict) and verdict.get("accepts") is True
            and isinstance(verdict.get("sha256"), str)
            and verdict["sha256"] == sha256)


def _report_phase_ms(timings):
    """A --json report's ``timings`` block, as {name: ms}, or None. A repeated name keeps its last run, except
    an apply's assemble-kernels.<step> (kerneltools sassedit/plan.py), which runs for every kernel and every
    NOP-pad round of a fill: its row is the total of those runs, rounded once."""
    if not isinstance(timings, dict):
        return None
    seconds = {"total": float(timings.get("total_seconds", 0))}
    for ph in timings.get("phases") or []:
        if isinstance(ph, dict) and "name" in ph and "seconds" in ph:
            name = str(ph["name"])
            before = seconds.get(name, 0.0) if name.startswith("assemble-kernels.") else 0.0
            seconds[name] = before + float(ph["seconds"])
    return {name: round(s * 1e3, 1) for name, s in seconds.items()}

# Labels stay on: a labels-off dump only moves the nvdisasm passes into apply-project's status IR (measured
# 1364 ms on vs 1522 ms off), and ops select rows by origin, so the bytes are identical either way.
_DUMP_FLAGS: Tuple[str, ...] = ()


@dataclass
class PatchResult:
    """The patched cubin plus the evidence trail (contract §9)."""
    cubin: bytes = field(repr=False)                 # final, oracle-gated bytes
    sha256: str = ""
    base_sha256: str = ""
    ops: List[Dict[str, Any]] = field(default_factory=list)   # per-instance op reports
    sched: Dict[str, Any] = field(default_factory=dict)       # tier/mode narration
    regcount: Dict[str, Dict[str, Optional[int]]] = field(default_factory=dict)
    timings_ms: Dict[str, float] = field(default_factory=dict)
    dump_dir: str = ""
    redump_dir: str = ""
    out_path: str = ""
    workspace: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # fn -> paths + sm
    line_map: Dict[str, Any] = field(default_factory=dict)
    dead_producers: List[Dict[str, Any]] = field(default_factory=list)  # D20 sweep
    lane_glue: List[Dict[str, Any]] = field(default_factory=list)  # dead lane glue removed by proof
    sweep_warnings: List[str] = field(default_factory=list)
    # __clk__ rows moved out of a window to the front of the open block (bracket.hoist_plan)
    hoisted: List[Dict[str, Any]] = field(default_factory=list)
    # "verified", or "pending" under verify="deferred": ``deferred_verify`` is then a plain attribute,
    # not a field, so the result stays JSON-safe.
    verification: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GateWait:
    """What a round's mode diff reads while the round's oracle gate runs (patch_cubin's ``while_gate``), as
    the round's :class:`PatchResult` will hold it: the workspace with its applied bins, and the dump and
    re-dump directories, which name the round."""
    workspace: Dict[str, Dict[str, Any]]
    dump_dir: str
    redump_dir: str


def _applied_bins(ws: Dict[str, Any], dump_dir: str, redump_dir: str) -> Dict[str, str]:
    """The files mode_diff reads a function's applied control words from: the re-dump's <kernel>.bin, and the
    dump bundle's own bin, which carries the same words under a deferred verify (refreshed in place, proven
    equal before the stamp)."""
    found = {}
    for key, root in (("redump_bin", redump_dir), ("applied_bin", dump_dir)):
        path = os.path.join(root, ws["bin_rel"])
        if os.path.isfile(path):
            found[key] = path
    return found


def _kbox():
    """``kerneltools.sassedit`` (lazy), or a refusal in words."""
    try:
        import kerneltools.sassedit as se
    except ImportError as e:
        raise InlineSassError(
            "unavailable",
            f"kerneltools is not importable ({e}). Fix: put studio/kerneltools/python on PYTHONPATH")
    return se


def verifier_identity(arch: Optional[str] = None) -> Optional[dict]:
    """The inline SASS verifier's identity (kerneltools.sassedit.verifier_identity: its code, the silicon rules and
    the bundle, as they are on disk now), or None when a part cannot be read. Unlike share_identity it answers in a
    process whose own code went stale too, as a key of what a new child will verify with needs (the starting
    kernels' bake: starting_kernels.bake_inputs)."""
    return _kbox().verifier_identity(arch)


def _accept_pair_flags() -> List[str]:
    """The apply flag of the accept rule, inline SASS's default route (core/README.md, "Accepting the
    compiler's own pairs"; the pairs are listed in sched.accepted). No request of an agent reaches it."""
    return ["--sched-accept-pristine-pairs"]


def _step(argv: List[str], *, unsafe_measured: bool = False):
    """One workflow step in-process on the resident Session; thread-safe. ``unsafe_measured``: the apply
    of a below-contract build (``sched(nvidia_mimicry+rows)`` or ``sched(hardware)``), the one door KernelBox
    opens to those postures. Its grant is KernelBox's one key for both: the door, not the mode, needs it."""
    se = _kbox()
    from .. import nvtools
    from . import force as _force
    f = _force.current()
    # a forced build may have bypassed its bind checks, so KernelBox never records it verified
    with (se.relaxed("inline SASS force") if f is not None and (f.build or f.blocks)
          else contextlib.nullcontext()), se.gate_listing(nvtools.lists_clean):
        if unsafe_measured:
            return se.run([str(a) for a in argv], unsafe_measured=se.unsafe_grant(
                "inline SASS apply (lineinfo_split.inline_sass.patch): writes the "
                "below_contract label into the report"))
        return se.run([str(a) for a in argv])


def beside_apply(*fns):
    """A context: an apply-project inside it hands each of ``fns`` its output's path as soon as the bytes
    are final, beside the oracle gate (kerneltools.sassedit.beside_verify)."""
    try:
        se = _kbox()
    except InlineSassError:
        return contextlib.nullcontext()     # the apply refuses on its own
    return se.beside_verify(*fns)


def _refusal(res, code: str = "patch") -> "InlineSassError":
    """The InlineSassError for a failed step, keeping the engine's words verbatim."""
    try:
        res.check()
    except ValueError as e:
        text = str(e)
    else:                                   # not a failure: nothing to map
        text = f"workflow step {res.argv[0]!r} did not fail"
    kind = res.error_kind if res.error_kind in ("sched", "oracle") else code
    raw = _RAW_CODE_RE.search(text)
    if raw is not None:
        # kernelbox's raw-word refusals name their code first (docs/INLINE_SASS_RAW.md §6), as does its refusal
        # of a stale .reuse flag on a row that ships as written, of a set reuse bit no port names, and of a
        # .reuse check that could not load
        kind = raw.group(1)
    elif kind == code and _CALL_RETURN_RE.search(text):
        # sassedit's return-address guard: a row the edit adds may break where a CALL returns
        kind = "call_return_at_risk"
    return InlineSassError(kind, text)


_RAW_CODE_RE = re.compile(
    r"\b(raw_word_changed|raw_word_needs_wait|raw_seam_waits|raw_decode_disagrees"
    r"|raw_word_neighbour|stale_reuse|reuse_unnamed_bit|reuse_check_unavailable):")
#: the shape of every refusal of sassedit's return-address guard (kerneltools' sassedit/edits.py,
#: _proven_return): it names the CALL and the row that bakes its return address, says where that address is,
#: and ends its cause with the words that a row the edit adds could, or would, break the CALL's return. It
#: starts a line of the message, after the failed step's own prefix at most, so a sentence quoted inside another
#: message is not the guard's
_CALL_RETURN_RE = re.compile(r"(?m)^(?:workflow step '[^'\n]*' failed: )?(?:error: )?"
                             r"inserted row (?:'[^']*'|\"[^\"]*\") at pc 0x[0-9a-f]+ [^\"\n]*?"
                             r"\bof the CALL at origin=\S+ \(baked by (?:'[^']*'|\"[^\"]*\")\)[^:'\"]*: "
                             r"the edit (?:could|would) break that CALL's return\b")


def warm_edit_assembler(arch: str) -> str:
    """Warm the assembler the ``edit`` verb uses -> "warmed", "hit" or "skipped: ...". Never raises.

    KernelScope's resident engine and kernelbox key their assembler caches differently, so one schema has
    two assemblers, each with its own ``sass serve`` child and a ~1.9 s first batch (measured 1915.9 ms
    for the edit verb's first batch after the resident one was warm)."""
    try:
        se = _kbox()
    except InlineSassError as e:
        return f"skipped: {e}"
    try:
        from pathlib import Path
        root = se.locate_nv_root(require_freeform=True)
        schema_file = Path(str(root)) / "schemas" / str(arch) / "schema.json"
        if not schema_file.is_file():
            return f"skipped: no schema for {arch} under {root}"
        # the same object the edit verb uses (keyed by realpath); a lookalike would warm nothing
        key = os.path.realpath(str(schema_file))
        already = key in se.current_session().assemblers
        asm = se.assembler_for_schema(schema_file)
        if already:
            return "hit"
        # one dummy row pays the whole per-object first-batch warm-up
        from .resident import WARM_ROWS
        asm.assemble_batch(list(WARM_ROWS))
        return "warmed"
    except (Exception, SystemExit) as e:  # fail open, in words
        # kernelbox's locators raise SystemExit when a schema or tool is missing
        return f"skipped: {type(e).__name__}: {e}"


def edit_assembler(root: str, arch: str):
    """The edit verbs' assembler for the schema, so the resident engine shares it; None when unavailable.
    SchemaChangedError passes through: a fresh assembler would disagree with the edit verbs."""
    schema_file = os.path.join(str(root), "schemas", str(arch), "schema.json")
    if not os.path.isfile(schema_file):
        return None
    try:
        return _kbox().assembler_for_schema(schema_file)
    except (Exception, SystemExit) as e:
        from .resident import is_schema_change
        if is_schema_change(e):
            raise
        return None


def setmaxreg_row_ceilings(texts: List[str], declared: int, *, absolute: bool = False,
                           why: bool = False, kernel: str = "kernel",
                           base: Optional[List[str]] = None) -> tuple:
    """``([registers per row], followed)``: what apply-project's register-budget check holds each
    row of a USETMAXREG kernel to on either path, and whether it followed the control flow
    (``kerneltools.sassedit.setmaxreg_row_ceilings``). ktime keeps its registers under this answer,
    so apply never refuses them. ``absolute``: the texts name absolute branch targets (nvdisasm's).
    ``why``: a third value, the check's own refusal of an edit of ``base`` to these rows (None: an
    edit that changes none of them), or None; ``kernel`` names the kernel in it."""
    return _kbox().setmaxreg_row_ceilings(list(texts), int(declared), absolute=absolute, why=why,
                                          kernel=kernel, base=None if base is None else list(base))


def setmaxreg_path_reasons(texts: List[str]) -> Tuple[str, ...]:
    """Why these rows, read as an edit's, send apply-project's register-budget check to path 2
   , or () (``kerneltools.sassedit.setmaxreg_path_reasons``)."""
    return tuple(_kbox().setmaxreg_path_reasons(list(texts)))


def brx_index_tails(texts: List[str]) -> Dict[int, int]:
    """``{BRX row: clamp row}``, each register BRX's jump-table index tail (``clamp; scale; LDC;
    [sign]; BRX``) as kerneltools proves its landings from it, which an edit must leave untouched
    (``kerneltools.sassedit.brx_index_tails``). ktime plans no stamp inside one."""
    return dict(_kbox().brx_index_tails(list(texts)))


def unavailable() -> Optional[Tuple[str, str]]:
    """The first part of the patch chain that is missing, as (part, why-not), or None: "kernelbox", "cuda_edit",
    "assembler", "nvdisasm" or "scheduler_engine" (sass_sched as the engine sees it). The part holds no path, so a
    guest's refusal may name it (serve/guest_build.py _inline_off)."""
    try:
        se = _kbox()
    except InlineSassError as e:
        return "kernelbox", str(e)
    av = se.availability()
    if not av["cuda_edit"]:
        return "cuda_edit", f"cuda-edit unavailable: {av['cuda_edit_why']}"
    if not av["assembler"]:
        return "assembler", av["assembler_why"]
    if not av["nvdisasm_path"]:
        return "nvdisasm", "nvdisasm not found (install CUDA or set NVDISASM)"
    if not av["sched"]:
        return "scheduler_engine", av["sched_why"]
    return None


def available() -> Tuple[bool, str]:
    """(ok, why-not) for the whole patch chain (unavailable)."""
    off = unavailable()
    return (True, "") if off is None else (False, off[1])


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


#: attrs items are separated by `,` or `+` (kernelbox _attr_items)
_EXIT_ATTR_SPLIT = re.compile(r"[,+]")
# the attr a raw word's row carries in the applied program: kerneltools' edit step writes it
# (common.QRC_RAW_ATTR_PREFIX, INLINE_SASS_RAW.md), apply-project keeps it
_RAW_ATTR = "RAW="
# the attr of a row whose .reuse flags apply-project sets itself once the row is filled (kerneltools'
# common.QRC_REUSE_AUTO_ATTR): the rows of an auto_reuse block that the scheduler fills
_REUSE_AUTO_ATTR = "REUSEAUTO"


def _word_is_exit(text: str) -> bool:
    """Whether a raw word's decode is an EXIT, whatever its guard. base_opcode reads a never-taken
    ``@!PT EXIT`` as NOP, but kerneltools (workspace._decoded_exit_pcs) and the table check
    (nvinfo_tables.is_exit_kind) count it, so its entry must be there too."""
    t = _strip_guard(text)
    return (t.split(None, 1)[0] if t else "").split(".", 1)[0].rstrip(";") == "EXIT"


def _rows_of(bind: Any, tags: Optional[Dict[str, Any]] = None,
             pins: Optional[Dict[int, Dict[str, int]]] = None,
             encodings: Optional[Dict[int, Tuple[int, str]]] = None
             ) -> List[Dict[str, Any]]:
    """BindResult.rows -> recipe rows (duck-typed: .text/.control or dict).

    ``tags`` (contract §13) adds source tags: the row's own line, else a glue row's binder line, else the
    block's anchor (its brace line, see sched_refusal.block_anchor_line), plus ``file`` (without one
    apply-project skips the kernel's line map, fail closed) and ``xlate`` (§13.1, the split file's line
    map; an unmapped line refuses). EXIT rows carry attrs ``EXIT`` (D21); ``pins`` overrides those rows'
    controls (the EXIT drain rounds). ``encodings`` (row index
    -> (word, plain text), ``hidden_desc.encode_binds`` on sm_80/89) ship as recipe ``encoding`` rows: the
    bits given, the control the row's own, the text the word's decode (docs/INLINE_SASS.md §22)."""
    out: List[Dict[str, Any]] = []
    xlate = tags.get("xlate") if tags is not None else None
    rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
    # a binder's own compiled line (its marker lambda's, bind_core.BindResult.binder_lines): one marked
    # header line holds every binder of a one-line header, and its split images are theirs in turn, so
    # the first image would hand all of them to the first binder
    own = (getattr(bind, "binder_lines", None) if hasattr(bind, "rows")
           else bind.get("binder_lines")) or {}
    binders = (tags.get("binders") or {}) if tags is not None else {}
    # the block's auto_reuse option (docs/INLINE_SASS.md §28), which bind's report carries
    auto_reuse = bool(((getattr(bind, "report", None) if hasattr(bind, "rows") else bind.get("report"))
                       or {}).get("auto_reuse"))
    # a row that is no binder's (the reconvergence, a descriptor's materialisation) takes the block's
    # anchor, whose first image no binder owns at the restore
    block_line = None if tags is None else block_anchor_line(tags)
    for k, r in enumerate(rows):
        is_obj = hasattr(r, "text")
        text = r.text if is_obj else r["text"]
        control = r.control if is_obj else r.get("control")
        if pins and k in pins:
            control = pins[k]
        word = getattr(r, "word", None) if is_obj else r.get("word")
        stall_only = bool(getattr(r, "stall_only", False) if is_obj else r.get("stall_only"))
        sb_only = bool(getattr(r, "sb_only", False) if is_obj else r.get("sb_only"))
        row: Dict[str, Any] = {"sass": str(text), "control": None if control is None else dict(control)}
        if word is not None:
            # a raw word ships exactly; kernelbox takes its control from the word (INLINE_SASS_RAW.md §6)
            row["word"] = f"{int(word):032x}"
            row["control"] = None
        elif encodings and k in encodings:
            enc_word, plain = encodings[k]
            row["sass"] = str(plain)
            row["encoding"] = f"{int(enc_word):032x}"
        if stall_only and row["control"] is not None and not (pins and k in pins):
            row["stall_only"] = True
        if sb_only and row["control"] is not None and not (pins and k in pins):
            # the recipe takes only the pinned fields: its fill gives the stall and yield
            row["sb_only"] = True
            row["control"] = {f: row["control"][f] for f in ("wr_barrier", "rd_barrier", "wait_mask")}
        if (_word_is_exit(str(text)) if word is not None else _root_of(str(text)) == "EXIT"):
            # every EXIT is listed in EIATTR_EXIT_INSTR_OFFSETS, a raw EXIT word too
            # (INLINE_SASS_RAW.md §0a item 2): the entry is all it gets, its bytes, drain
            # and warnings stay those of an opaque word
            row["attrs"] = "EXIT"
        if auto_reuse and word is None and (row["control"] is None or row.get("stall_only") or row.get("sb_only")):
            # a pinned control word and a raw word ship as written, so only a row the scheduler fills asks
            row["attrs"] = ",".join(filter(None, (row.get("attrs"), _REUSE_AUTO_ATTR)))
        line = getattr(r, "source_line", None) if is_obj else r.get("source_line")
        binder_image = None
        binder_row = False
        if line is None and tags is not None:
            note = getattr(r, "note", None) if is_obj else r.get("note")
            m = GLUE_NOTE_RE.match(str(note or ""))
            if m:
                line = (tags.get("binders") or {}).get(_arrays.array_of(m.group("binder")))
                binder_image = own.get(m.group("binder"))
                images = xlate.get(int(line)) if line is not None and xlate is not None else None
                if (isinstance(images, (list, tuple)) and len(images) > 1 and binder_image not in images
                        and sum(v == line for v in binders.values()) > 1):
                    # no line of its own among them (256 bits or wider, or its marker rows
                    # disagree) on a line whose split images are other binders' glue too: no
                    # image is surely its, so the block's
                    line = None
                binder_row = line is not None
            if line is None:
                line = block_line
        if line is not None and xlate is not None:
            got = xlate.get(int(line))
            if isinstance(got, int):
                got = (got,)
            if not got:
                raise InlineSassError(
                    "line_untranslatable",
                    f"row {str(text)!r} carries marked-file line {line}, but the line "
                    "translation for the compiled file has no image for that line; tagging it "
                    "untranslated would put a foreign coordinate in the split cubin's table. The "
                    "fix: rebuild the artifact so its split line map covers every block line",
                    detail={"sass": str(text), "marked_line": int(line)})
            # any image renders the same user line, and the first is deterministic; a binder's own
            # image, one of them, keeps it apart from the other binders on that line. A binder with
            # none (256 bits or wider) alone on the first line of a block of several lines has its
            # glue after the block's '{' and any user code before `__sass__`, and nothing after it,
            # so on the line's last image. In a one-line block its rows keep the first image, at
            # statement level. A line-sensitive file puts the pieces of what it splits on
            # high lines, so when it splits user code there but not the glue, those pieces are the
            # line's last images and the rows light that user code.
            if binder_image in got:
                line = binder_image
            elif (binder_row and int(line) == tags.get("line")
                    and tags.get("end_line", tags["line"]) > tags["line"]):
                line = got[-1]
            else:
                line = got[0]
        if line is not None:
            row["line"] = int(line)
            file = tags.get("file") if tags is not None else None
            if file:
                row["file"] = str(file)
        out.append(row)
    return out


def _new_rows(jsonl_path: str) -> Set[int]:
    """The rows of an applied workspace kernel (``<kernel>.sass.jsonl``, rewritten by apply-project in the
    shipped order) whose ``old_pc`` is null or ``new``: what the patch inserted. Unreadable: a refusal."""
    out: Set[int] = set()
    k = 0
    try:
        with open(jsonl_path) as f:
            for ln in f:
                d = json.loads(ln)
                if "s" not in d or "c" not in d:
                    continue                    # the header row
                if "old_pc" not in d:
                    raise ValueError(f"row {k} has no old_pc")
                # null is a new row (kernelbox jsonl._normalize_jsonl_old_pc)
                if d["old_pc"] is None or d["old_pc"] == "new":
                    out.add(k)
                k += 1
    except (OSError, ValueError) as e:
        raise InlineSassError(
            "hidden_desc_spacing",
            f"the applied program {jsonl_path} cannot be read ({e}), so the block's rows cannot be told "
            "from the kernel's")
    return out


def _hidden_desc_report(patched: bytes, hidden_enc: Dict[Tuple[str, int, int], Dict[int, Tuple[int, str]]],
                        match: Any, kept_rows: Dict[str, List[int]], workspace: Dict[str, Dict[str, Any]],
                        arch: str, functions: List[str]) -> Dict[str, Any]:
    """After apply on sm_80/89 (docs/INLINE_SASS.md §22): every encoded word shipped as encoded
    (``hidden_desc.check_shipped``), and in every patched function (``functions``; a compute-only block can
    move the kernel's own descriptor load closer to its readers too) every descriptor read sits far enough
    from the writes of its pair (``hidden_desc.check_spacing``: the scheduler of record reads only the
    text). Returns the sched report keys ``hidden_desc_words`` and ``hidden_desc_min_gap``; refuses
    otherwise."""
    from rsi_core.edit_suspension import text_sections
    try:
        secs = text_sections(patched)
    except ValueError as e:
        raise InlineSassError("hidden_desc_encoding",
                              f"the patched cubin's sections do not read ({e}); the shipped global-memory "
                              "words cannot be checked")
    sent: Dict[str, List[int]] = {}
    for (fn, _b, _i), by_row in hidden_enc.items():
        sent.setdefault(fn, []).extend(w for w, _t in by_row.values())
    missing = [fn for fn in functions if secs.get(".text." + fn) is None]
    if missing:
        raise InlineSassError("hidden_desc_spacing",
                              f"the patched cubin has no .text.{missing[0]}, so the spacing of its "
                              "descriptor reads cannot be checked")
    words = _hd.check_shipped({fn: secs.get(".text." + fn) for fn in sent},
                              {fn: list(match.functions[fn].ics or []) for fn in sent}, kept_rows, sent)
    gaps = [g for g in (_hd.check_spacing(fn, secs[".text." + fn], sent.get(fn, []), arch,
                                          cubin=patched, new_rows=_new_rows(workspace[fn]["jsonl"]))
                        for fn in sorted(functions)) if g is not None]
    return {"hidden_desc_words": words, "hidden_desc_min_gap": min(gaps) if gaps else None}


def _regcount_after(bind: Any) -> Optional[int]:
    v = getattr(bind, "regcount_after", None)
    if v is None and isinstance(bind, dict):
        v = bind.get("regcount_after")
    return None if v is None else int(v)


def grown_regcounts(match: Any, binds: Dict[Tuple[str, int, int], Any]
                    ) -> Dict[str, Dict[str, Optional[int]]]:
    """Per function: the declared regcount and the max ``regcount_after`` above it (None: no growth)."""
    out: Dict[str, Dict[str, Optional[int]]] = {}
    for inst in match.instances:
        fn = inst.function
        before = getattr(match.functions[fn], "regcount", None)
        want = _regcount_after(binds[(fn, inst.block_id, inst.index)])
        slot = out.setdefault(fn, {"before": before, "after": None})
        if want is not None and (before is None or want > before):
            if slot["after"] is None or want > slot["after"]:
                slot["after"] = want
    return out


def classify_apply_error(exc: BaseException) -> InlineSassError:
    """Map an apply-project refusal to code ``sched``, ``oracle`` or ``patch``, words verbatim."""
    kind = getattr(exc, "kind", None)
    return _jt.explain_refusal(InlineSassError(kind if kind in ("sched", "oracle") else "patch", str(exc)))


# Dump-bundle cache: the dump of one build is the same for every edit (22 ms for a 15 KB cubin, 28 s for a
# 674 KB one), so a pristine copy taken right after the dump is restored by copytree instead. The key is
# content only (cubin bytes, dump flags, cuda-edit identity); the one recorded path the preflights re-read
# is rewritten to the destination on restore. A guest build's worker keeps its bundles in RAM instead, each a tar of
# its files in _GUEST_BUNDLES, where no tool a later build runs, nor the quick split's parse in its child, can change
# them, and none outlives LAST_USE_S unused (serve_mode.sweep).
BUNDLE_CACHE_MAX = 4           # entries; 0 disables the cache (benchmarks)
GUEST_BUNDLE_BYTES = 16 << 20  # what a guest build's worker keeps of them (a small kernel's bundle is about 26 KB)
_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: "OrderedDict[Tuple[Any, ...], str]" = OrderedDict()
_GUEST_BUNDLES = serve_mode.LastUse(lock=_BUNDLE_LOCK)
_BUNDLE_ROOT: Optional[str] = None
_BUNDLE_PRIVATE = False      # _BUNDLE_ROOT's parent is this user's private one (rsi_core.private_tmp)

# One dump per bundle key at a time: an op racing a warmer on the same bytes waits and restores its
# bundle. key -> [lock, holders]; an entry lives only while held.
_DUMP_LOCKS: Dict[Tuple[Any, ...], List[Any]] = {}


@contextlib.contextmanager
def _dump_guard(key: Optional[Tuple[Any, ...]]):
    if key is None:
        yield
        return
    with _BUNDLE_LOCK:
        entry = _DUMP_LOCKS.setdefault(key, [threading.Lock(), 0])
        entry[1] += 1
    try:
        with entry[0]:
            yield
    finally:
        with _BUNDLE_LOCK:
            entry[1] -= 1
            if entry[1] == 0 and _DUMP_LOCKS.get(key) is entry:
                del _DUMP_LOCKS[key]


# A fixed parent, not mkdtemp: atexit does not run on SIGKILL, so the next process sweeps dead roots.
# The name carries the effective uid and the directory is private (private_tmp), so a second Unix user
# neither fails to write it nor finds bundles another user planted or swept.
# INLINE_SASS_BUNDLE_ROOT overrides it.
_BUNDLE_PARENT_NAME = "inline_sass_bundles"


def _all_visible() -> bool:
    """Does /proc show every process that may own what this reaps? Not inside a pid namespace of its own
    (a bwrap sandbox shares /tmp but sees only its pids); rule: rsi_core.pidreclaim.sees_all_processes."""
    if not sys.platform.startswith("linux"):
        return True
    try:
        from rsi_core.pidreclaim import sees_all_processes
    except ImportError:
        return False
    return sees_all_processes()


def _sweep_dead_bundle_roots(parent: str, keep: str) -> None:
    """Remove bundle roots whose process is gone; never raises, and sweeps nothing unless _all_visible()."""
    if not _all_visible():
        return
    try:
        names = os.listdir(parent)
    except OSError:
        return
    keep_base = os.path.basename(keep)
    for name in names:
        if name == keep_base or not name.startswith("pid"):
            continue
        try:
            pid = int(name[3:].split("-", 1)[0])
        except ValueError:
            continue
        try:
            os.kill(pid, 0)          # alive (or not ours) -> leave it alone
            continue
        except PermissionError:
            continue                 # someone else's live process
        except OSError:
            pass                     # ESRCH: the owner is gone
        shutil.rmtree(os.path.join(parent, name), ignore_errors=True)


def bundle_parent(*, create=True) -> Tuple[str, bool]:
    """The bundle roots' parent -> (path, private): INLINE_SASS_BUNDLE_ROOT as named, else this
    user's private one (rsi_core.private_tmp), refused when it is there but not private."""
    parent = os.environ.get("INLINE_SASS_BUNDLE_ROOT")
    if parent:
        if create:
            os.makedirs(parent, exist_ok=True)
        return parent, False
    from rsi_core.private_tmp import private_tmp_dir
    return private_tmp_dir(_BUNDLE_PARENT_NAME, create=create), True


def _op_owned() -> bool:
    """Whether a bundle goes in the op's own memo dir (a serve owner's op), not this process's. A guest build's worker
    owns its op's memos too, but those go when each build ends, so its bundles are the process's (_GUEST_BUNDLES)."""
    return serve_mode.owned_memos() and not serve_mode.guest_worker()


def _bundle_root() -> str:
    if _op_owned():
        root = serve_mode.session_memo_dir("inline-bundles")
        os.makedirs(root, mode=0o700, exist_ok=True)
        return root
    global _BUNDLE_ROOT, _BUNDLE_PRIVATE
    if _BUNDLE_ROOT is None:
        parent, private = bundle_parent()
        # boot-time-tagged, so a recycled pid cannot make a live root look dead
        try:
            with open("/proc/%d/stat" % os.getpid(), "rb") as f:
                tag = f.read().rsplit(b")", 1)[1].split()[19].decode()
        except Exception:
            tag = "0"
        root = os.path.join(parent, "pid%d-%s" % (os.getpid(), tag))
        os.makedirs(root, exist_ok=True)
        _sweep_dead_bundle_roots(parent, root)
        _BUNDLE_ROOT, _BUNDLE_PRIVATE = root, private
        atexit.register(shutil.rmtree, _BUNDLE_ROOT, True)
        return _BUNDLE_ROOT
    parent = os.path.dirname(_BUNDLE_ROOT)
    if _BUNDLE_PRIVATE:
        # checked on every use: a temp cleaner may have removed the parent, and another user may
        # have made its name since. Gone, it is made again, private; not ours, it is refused.
        from rsi_core.private_tmp import private_tmp_dir, still_private
        if not still_private(parent):
            private_tmp_dir(_BUNDLE_PARENT_NAME, base=os.path.dirname(parent))
    if not os.path.isdir(_BUNDLE_ROOT):
        # swept under us: our root again (in a private parent, only the leaf is made) and the
        # stale slots dropped
        os.makedirs(_BUNDLE_ROOT, mode=0o700, exist_ok=True)
        with _BUNDLE_LOCK:
            _BUNDLE_CACHE.clear()
    return _BUNDLE_ROOT


def _cuda_edit_identity() -> Tuple[Any, ...]:
    from rsi_core import identity
    ce = os.path.realpath(str(_kbox().locate_cuda_edit()))
    return (ce, identity.tool(ce))


def _bundle_key(sha: str) -> Optional[Tuple[Any, ...]]:
    """Content key: cubin sha + dump flags + cuda-edit identity; no paths, so every workdir hits."""
    try:
        ident = _cuda_edit_identity()
    except (Exception, SystemExit):
        return None                      # no identity, no cache
    key = (sha, _DUMP_FLAGS, ident)
    if _op_owned():
        code = _bundle_code()
        if code is None:
            return None
        return ("owned", serve_mode.session_memo_dir("inline-bundles"), code, key)
    return key


def _bundle_code():
    from rsi_core import identity
    code = identity.code()
    return code.sha if code is not None else None


def _owned_bundle_slot(key):
    return (os.path.join(key[1], hashlib.sha256(repr(key[2:]).encode()).hexdigest())
            if key and key[0] == "owned" else None)


def _trim_owned_bundles(root):
    from rsi_core import identity
    entries = []
    for entry in os.scandir(root):
        if len(entry.name) == 64 and all(c in "0123456789abcdef" for c in entry.name):
            entries.append((entry.stat(follow_symlinks=False).st_mtime_ns, entry.path))
    for _when, path in sorted(entries, reverse=True)[BUNDLE_CACHE_MAX:]:
        shutil.rmtree(path, ignore_errors=True)
    identity.sweep(root)


def _bundle_restore(key: Tuple[Any, ...], dump_dir: str, base_path: str) -> bool:
    """Copy the cached pristine bundle to ``dump_dir``; False on a miss or when ``dump_dir`` exists. The
    recorded input path is rewritten to ``base_path``; a failed rewrite discards the copy (fail closed)."""
    if BUNDLE_CACHE_MAX <= 0 or os.path.exists(dump_dir):
        return False
    owned = _owned_bundle_slot(key)
    if owned is not None:
        with _BUNDLE_LOCK:
            try:
                shutil.copytree(owned, dump_dir, symlinks=True)
            except OSError:
                shutil.rmtree(dump_dir, ignore_errors=True)
                return False
            from rsi_core import identity
            identity.mark_used(owned)
        try:
            from pathlib import Path
            _kbox().rewrite_dump_input_path(Path(dump_dir), Path(base_path))
        except Exception:
            shutil.rmtree(dump_dir, ignore_errors=True)
            return False
        return True
    if serve_mode.guest_worker():
        with _BUNDLE_LOCK:
            packed = _GUEST_BUNDLES.hit(key)
        if packed is None or not _unpacked(packed, dump_dir):
            return False
    else:
        with _BUNDLE_LOCK:
            slot = _BUNDLE_CACHE.get(key)
            if slot is None or not os.path.isdir(slot):
                _BUNDLE_CACHE.pop(key, None)
                return False
            _BUNDLE_CACHE.move_to_end(key)
            shutil.copytree(slot, dump_dir, symlinks=True)
    try:
        from pathlib import Path
        _kbox().rewrite_dump_input_path(Path(dump_dir), Path(base_path))
    except Exception:
        shutil.rmtree(dump_dir, ignore_errors=True)
        return False
    return True


def _bundle_store(key: Tuple[Any, ...], dump_dir: str) -> None:
    if BUNDLE_CACHE_MAX <= 0:
        return
    owned = _owned_bundle_slot(key)
    if owned is not None:
        root = _bundle_root()
        slot = tempfile.mkdtemp(prefix=".building-", dir=root)
        try:
            shutil.rmtree(slot)
            shutil.copytree(dump_dir, slot, symlinks=True)
            with _BUNDLE_LOCK:
                if not os.path.isdir(owned):
                    os.rename(slot, owned)
                from rsi_core import identity
                identity.mark_used(owned)
                _trim_owned_bundles(root)
        finally:
            shutil.rmtree(slot, ignore_errors=True)
        return
    if serve_mode.guest_worker():
        packed = _packed(dump_dir)
        with _BUNDLE_LOCK:
            _GUEST_BUNDLES.put(key, packed, max_items=BUNDLE_CACHE_MAX, max_bytes=GUEST_BUNDLE_BYTES)
        return
    slot = tempfile.mkdtemp(prefix="bundle_", dir=_bundle_root())
    shutil.rmtree(slot)
    shutil.copytree(dump_dir, slot, symlinks=True)
    with _BUNDLE_LOCK:
        old = _BUNDLE_CACHE.pop(key, None)
        _BUNDLE_CACHE[key] = slot
        while len(_BUNDLE_CACHE) > BUNDLE_CACHE_MAX:
            _k, evicted = _BUNDLE_CACHE.popitem(last=False)
            shutil.rmtree(evicted, ignore_errors=True)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _packed(dump_dir: str) -> bytes:
    """A bundle's files as one tar, for a guest build's worker to keep in RAM (_GUEST_BUNDLES)."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        tar.add(dump_dir, arcname=".")
    return out.getvalue()


def _unpacked(packed: bytes, dump_dir: str) -> bool:
    """Write a kept tar's files into ``dump_dir`` -> whether they all went there; else nothing stays."""
    try:
        with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
            tar.extractall(dump_dir, filter="tar")
        return True
    except (OSError, tarfile.TarError):
        shutil.rmtree(dump_dir, ignore_errors=True)
        return False


def bundle_cache_clear() -> None:
    with _BUNDLE_LOCK:
        slots = list(_BUNDLE_CACHE.values())
        _BUNDLE_CACHE.clear()
        _GUEST_BUNDLES.clear()
    for s in slots:
        shutil.rmtree(s, ignore_errors=True)


def _bundle_miss(key: Optional[Tuple[Any, ...]]) -> str:
    """Why the dump ran. The owned key holds ``identity.code().sha``, which hashes every module in
    ``sys.modules``: a module imported after the bundle was stored moves it, so two patches' reasons name
    different code, and a module changed on disk after its import leaves no key. A bundle that is stored but
    did not restore (its dump folder exists, or the copy or the input-path rewrite failed) says so."""
    if BUNDLE_CACHE_MAX <= 0:
        return "the bundle cache is off"
    if key is None:
        return "no bundle key: the code or cuda-edit identity is unknown"
    slot = _owned_bundle_slot(key) or _BUNDLE_CACHE.get(key)
    if (slot is not None and os.path.isdir(slot)) or key in _GUEST_BUNDLES:
        return "the stored bundle did not restore"
    return f"no bundle under code {key[2][:12]}" if key[0] == "owned" else "no bundle under this key"


def _dump_base(data: bytes, base_path: str, dump_dir: str) -> Tuple[float, str, Optional[str]]:
    """The one dump of the patch chain -> (ms, "cache" | "kernelbox", why the bundle cache missed or None),
    in-process on the caller's thread."""
    sha = _sha(data)
    key = _bundle_key(sha)
    t0 = time.perf_counter()
    if key is not None and _bundle_restore(key, dump_dir, base_path):
        return round((time.perf_counter() - t0) * 1e3, 1), "cache", None
    with _dump_guard(key):
        # double-check under the key's lock: a warmer may have dumped these bytes while we waited
        if key is not None and _bundle_restore(key, dump_dir, base_path):
            return round((time.perf_counter() - t0) * 1e3, 1), "cache", None
        miss = _bundle_miss(key)        # before the store below keeps a bundle of these bytes
        res = _step(["dump", base_path, dump_dir, *_DUMP_FLAGS])
        if not res.ok:
            raise _refusal(res)
        if key is not None:
            _bundle_store(key, dump_dir)
    return round((time.perf_counter() - t0) * 1e3, 1), "kernelbox", miss


def bundle_cached(data: bytes) -> bool:
    """True when the pristine dump bundle of these exact bytes is resident."""
    if BUNDLE_CACHE_MAX <= 0:
        return False
    try:
        key = _bundle_key(_sha(bytes(data)))
    except InlineSassError:
        return False
    if key is None:
        return False
    owned = _owned_bundle_slot(key)
    if owned is not None:
        if not os.path.isdir(owned):
            return False
        from rsi_core import identity
        identity.mark_used(owned)
        return True
    with _BUNDLE_LOCK:
        if serve_mode.guest_worker():
            return _GUEST_BUNDLES.hit(key) is not None
        slot = _BUNDLE_CACHE.get(key)
        return slot is not None and os.path.isdir(slot)


def warm_bundle(cubin: bytes) -> str:
    """Fill the dump-bundle cache for ``cubin`` -> "hit", "warmed" or "disabled"; raises only for a
    failing dump."""
    if BUNDLE_CACHE_MAX <= 0:
        return "disabled"
    data = bytes(cubin)
    if bundle_cached(data):
        return "hit"
    tmp = tempfile.mkdtemp(prefix="inline_sass_warm_")
    try:
        predump(data, tmp)
        return "warmed"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def predump(cubin: bytes, workdir: str) -> Dict[str, Any]:
    """Write ``base.cubin`` and run the one dump. The driver runs this on a helper thread during match and
    bind, hiding the nvdisasm pass; ``patch_cubin(..., predump=)`` checks the sha and skips its own dump."""
    os.makedirs(workdir, exist_ok=True)
    data = bytes(cubin)
    base_path = os.path.join(workdir, "base.cubin")
    with open(base_path, "wb") as f:
        f.write(data)
    dump_dir = os.path.join(workdir, "dump")
    ms, source, miss = _dump_base(data, base_path, dump_dir)
    return {"sha256": _sha(data), "base_path": base_path, "dump_dir": dump_dir, "ms": ms, "source": source,
            "miss": miss}


# Whose control words the scheduler may regenerate; each scope asks for one tier, never a silent
# escalation. block: only the patched rows (ptxas's SETs stay, so the block can only add waits). program:
# scoreboard SETs kernel-wide, stalls pinned. program+stalls: stalls too. Hand-written spans stay pinned.
SB_SCOPES = {
    "block": ("minimal-pin", "minimal-pin"),
    "program": ("barrier-realloc", "barrier-realloc"),
    "program+stalls": ("full-refill", "full-refill"),
}
DEFAULT_SB_SCOPE = "block"


def line_map_outcome(fact: Optional[Dict[str, Any]], line_map: bool,
                     timings: Optional[Dict[str, Any]] = None
                     ) -> Dict[str, Any]:
    """The ``--line-map`` outcome of one apply from apply-project's ``line_map`` fact (contract §13).
    Raises ``InlineSassError("line_map")`` when the rewrite was requested and cuda-edit cannot do it."""
    lm: Dict[str, Any] = {"requested": bool(line_map)}
    if not line_map:
        return lm
    fact = dict(fact or {})
    lm["skipped"] = [str(x) for x in fact.get("skipped") or []]
    lm["refused"] = [str(x) for x in fact.get("refused") or []]
    # a dropped marker stream loses every row's inlined-call chain: an outcome the UI must see
    dropped = [str(x) for x in fact.get("markers_dropped") or []]
    lm["markers"] = "dropped-melt" if dropped else "kept"
    if dropped:
        lm["markers_dropped"] = dropped          # cuda-edit's own reasons
    lm["rewritten"] = int(fact.get("rewritten") or 0)
    if lm["rewritten"]:
        lm["cuda_edit"] = "rewritten"
        if timings is not None and fact.get("ms") is not None:
            timings["line_map"] = round(float(fact["ms"]), 1)
    elif lm["refused"]:
        # the rewriter said no (no -lineinfo build, unsupported opcode): the tables stay stale
        lm["cuda_edit"] = "refused"
    elif fact.get("unsupported"):
        # maps were emitted but the binary cannot rewrite yet
        lm["cuda_edit"] = "unsupported"
    elif lm["skipped"]:
        lm["cuda_edit"] = "skipped"          # every kernel skipped
    else:
        # requested, nothing reported: an apply-project drift, never treated as rewritten
        lm["cuda_edit"] = "no-narration"
    # Fail closed where the rewrite provably could not happen: a cuda-edit without `line-map` once kept
    # cubin A's line table while addresses moved (12 wrong rows on the `basic` fixture). line_map=False
    # opts out.
    if lm["cuda_edit"] == "unsupported":
        raise InlineSassError(
            "line_map",
            "the DWARF line-table rewrite was requested but this cuda-edit cannot do it: the binary has no "
            "`line-map` command. The patched cubin would keep cubin A's line table while its addresses "
            "move, so every row after a patched block would report the wrong source line. Rebuild it (`make "
            "cuda-edit` at the repo root, or `cargo build --release` in cudaparsers/) and point $CUDA_EDIT "
            "at it -- or pass line_map=False to take the patch without a line-table rewrite, knowingly.",
            detail={"line_map": dict(lm)})
    return lm


def _check_raw_words(ops, op_keys, facts, workspace, dump_dir, redump_dir=None):
    """KernelScope's half of the raw-word byte gate (INLINE_SASS_RAW.md R7): every sent word is reported
    once and sits at its final index in the applied kernel."""
    sent: Dict[str, List[str]] = {}
    for op, key in zip(ops, op_keys):
        for row in op.get("rows") or []:
            if row.get("word"):
                sent.setdefault(key[0], []).append(row["word"])
    if not sent:
        return None
    got: Dict[str, List[Dict[str, Any]]] = {}
    for f in facts or []:
        got.setdefault(str(f.get("kernel")), []).append(f)
    checked = 0
    for fn, words in sent.items():
        rep = got.get(fn, [])
        if sorted(words) != sorted(str(f.get("word")) for f in rep):
            raise InlineSassError(
                "raw_word_changed",
                f"function {fn}: the recipe sent {len(words)} raw word(s) and apply-project reported "
                f"{len(rep)} shipped as written; a raw word must ship exactly once, unchanged")
        ws = workspace.get(fn) or {}
        # the verified re-dump when there is one, else the applied workspace bin
        data = None
        for root in (redump_dir, dump_dir):
            path = os.path.join(root or "", ws.get("bin_rel", ""))
            if root and ws.get("bin_rel") and os.path.isfile(path):
                data = open(path, "rb").read()
                break
        if data is None:
            raise InlineSassError(
                "raw_word_changed",
                f"function {fn}: the applied kernel bin is missing, so the raw words cannot be checked")
        for f in rep:
            i = int(f["index"])
            have = int.from_bytes(data[16 * i:16 * i + 16], "little")
            if f"{have:032x}" != f["word"]:
                raise InlineSassError(
                    "raw_word_changed",
                    f"function {fn}: row {i} must ship the raw word {f['word']}, "
                    f"and the applied kernel holds {have:032x}")
            checked += 1
    return {"checked": checked}


def _seam_waits_for(sb_scope: str, region_rows: List[Dict[str, Any]]) -> bool:
    """Does this region keep the replaced rows' wait mask? Yes in "block" scope (nothing regenerates
    barriers) and for a fully hand-pinned region (no ladder tier runs); a kernel-wide re-solve derives
    the waits otherwise."""
    if sb_scope == "block":
        return True
    return all((r.get("control") is not None and not r.get("stall_only") and not r.get("sb_only"))
               or r.get("word") is not None for r in region_rows)


# Apply rounds that may pin EXIT drain waits (D21, contract §7.2).
EXIT_DRAIN_ROUNDS = 3


@contextlib.contextmanager
def _junction_scope():
    from .resident import _sched_module
    with _sched_module().share_scope():
        yield


@_junction_scope()
def patch_cubin(cubin: bytes, match: Any,
                binds: Dict[Tuple[str, int, int], Any], *,
                arch: str, mode: str, workdir: str,
                expected_sha256: Optional[str] = None,
                predump: Optional[Dict[str, Any]] = None,
                line_map: bool = True,
                line_tags: Optional[Dict[int, Dict[str, Any]]] = None,
                verify: str = "inline",
                sb_scope: str = DEFAULT_SB_SCOPE,
                line_translation: Optional[Dict[str, Any]] = None,
                on_prefill: Optional[Callable[[Dict[str, Dict[str, Any]]], None]] = None,
                brackets: Optional[List[Any]] = None,
                while_gate: Optional[Callable[["GateWait"], None]] = None
                ) -> PatchResult:
    """Replace every matched marker loop with its bound rows (contract §9); see :func:`_patch_cubin_once`.
    ``line_translation`` (contract §13.1, split twins): a scheduling refusal names the compiler rows at
    the author's lines. ``on_prefill`` gets each round's workspace once its pre-fill snapshots exist,
    before the apply (mode_diff starts its fills there). ``while_gate`` gets each round's :class:`GateWait`
    on this thread while the round's oracle gate runs, once its re-dump passed (the inline mode diff runs
    there, kerneltools.sassedit.while_gate); a deferred verify runs no gate there, so it gets nothing.

    An EXIT must not issue while a uniform-register write is pending (D21). The scheduler drains them on
    its UNIFORM_EXIT_ARCHES (D135); elsewhere (sm_90a) each round pins every EXIT that still leaves one
    pending to its word plus the missing waits, and patches again from a fresh dump. A hand-written span
    there refuses. Rounds and pins go to ``sched["exit_drain"]``. ``mode`` is a preset (an old name
    resolves). Proven dead lane glue is deleted through the shared junction fold; unsafe runs remain
    unchanged and feed the deadness proof again."""
    mode = canonical_mode(mode)
    pins: Dict[Tuple[str, int, int], Dict[int, Dict[str, int]]] = {}
    history: List[Dict[str, Any]] = []
    for rnd in range(EXIT_DRAIN_ROUNDS):
        round_dir = workdir if rnd == 0 else os.path.join(workdir, f"exit_drain_{rnd}")
        res = _patch_cubin_once(
            cubin, match, binds, arch=arch, mode=mode, workdir=round_dir,
            expected_sha256=expected_sha256, predump=predump if rnd == 0 else None,
            line_map=line_map, line_tags=line_tags, verify=verify, sb_scope=sb_scope,
            exit_pins=pins, line_translation=line_translation, on_prefill=on_prefill, brackets=brackets,
            while_gate=while_gate)
        t0 = time.perf_counter()
        more = _exit_drain_pins(res, match, binds, arch=arch, pins=pins)
        res.timings_ms["exit_drain"] = round(res.timings_ms.get("exit_drain", 0.0)
                                             + (time.perf_counter() - t0) * 1e3, 1)
        if not more:
            if history:
                res.sched["exit_drain"] = {"rounds": rnd + 1, "pinned": history}
            return res
        for key, rows in more.items():
            for k, ctl in rows.items():
                history.append({"function": key[0], "block": key[1],
                                "instance": key[2], "row": k,
                                "round": rnd + 1,
                                "wait_mask": ctl["wait_mask"]})
                pins.setdefault(key, {})[k] = ctl
        _refuse_a_fill_the_pins_would_skip(res, match, binds, pins, sb_scope=sb_scope)
    raise InlineSassError(
        "sched",
        f"an EXIT a block wrote still had a uniform-register write pending after {EXIT_DRAIN_ROUNDS} apply "
        f"rounds that pinned its waits ({history}); ptxas never lets an EXIT issue with one pending. The "
        "fix: read the uniform register (or wait its scoreboard with a span's B field) before the EXIT",
        detail={"exit_drain": history})


def _refuse_a_fill_the_pins_would_skip(
        res: "PatchResult", match: Any,
        binds: Dict[Tuple[str, int, int], Any],
        pins: Dict[Tuple[str, int, int], Dict[int, Dict[str, int]]], *,
        sb_scope: str) -> None:
    """Refuse the next drain round when its pins would leave a function no scheduler-filled row while round
    1's fill changed something the pins do not carry (kernel-wide scoreboards, or a raised compiler stall):
    with no SCHED row, apply-project runs no tier and that would silently revert."""
    raised = {r.get("kernel") for r in (res.sched.get("raised") or [])}
    per_fn: Dict[str, List[Tuple[Tuple[str, int, int], Any]]] = {}
    for inst in match.instances:
        key = (inst.function, inst.block_id, inst.index)
        per_fn.setdefault(inst.function, []).append((key, binds[key]))
    for fn, items in sorted(per_fn.items()):
        free = 0
        for key, bind in items:
            rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
            got = pins.get(key, {})
            free += sum(1 for k in range(len(rows)) if k not in got and _row_control(bind, k) is None)
        if free or not any(key in pins for key, _b in items):
            continue
        if sb_scope != "block" or fn in raised:
            why = ("round 1 reallocated scoreboards kernel-wide "
                   f"(sb_scope {sb_scope})" if sb_scope != "block" else
                   "round 1 raised a compiler row's stall to cover a floor")
            raise InlineSassError(
                "sched",
                f"function {fn}: pinning the EXIT drain (D21) would leave no row for the scheduler to "
                f"fill, so the next apply would run no fill and {why} would be lost. The fix: give the "
                "scheduler a row (write a NOP or any unpinned row before the EXIT), or use sb_scope block",
                detail={"function": fn, "sb_scope": sb_scope})


def _exit_rows_of(bind: Any) -> List[int]:
    """Indices of the EXIT rows among a bind's rows (prefix rows included)."""
    rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
    return [k for k, r in enumerate(rows)
            if _root_of(str(r.text if hasattr(r, "text") else r["text"]))
            == "EXIT"
            and (getattr(r, "word", None) if hasattr(r, "text")
                 else r.get("word")) is None]


def _row_control(bind: Any, k: int) -> Optional[Dict[str, int]]:
    rows = bind.rows if hasattr(bind, "rows") else bind["rows"]
    r = rows[k]
    get = (lambda name: getattr(r, name, False)) if hasattr(r, "control") else r.get
    if get("stall_only") or get("sb_only"):
        # a partial pin: an EXIT drain adds its waits to the word the fill gave the row, as on a SCHED row
        return None
    return r.control if hasattr(r, "control") else r.get("control")


def _exit_drain_pins(res: "PatchResult", match: Any,
                     binds: Dict[Tuple[str, int, int], Any], *, arch: str,
                     pins: Dict[Tuple[str, int, int], Dict[int, Dict[str, int]]]
                     ) -> Dict[Tuple[str, int, int], Dict[int, Dict[str, int]]]:
    """New pins for the EXIT rows a uniform-register write may still reach pending: bind row -> the applied
    control word plus the missing wait bits.

    The applied rows with origin ``new`` and attrs ``EXIT`` pair one-to-one, in program order, with the
    binds' EXIT rows sorted by region; any mismatch refuses, since a pin on the wrong row is worse than none."""
    from pathlib import Path
    from . import matcher as _m
    from . import regflow_edge as _redge
    want: Dict[str, List[Tuple[int, Tuple[str, int, int], int]]] = {}
    for inst in match.instances:
        key = (inst.function, inst.block_id, inst.index)
        for k in _exit_rows_of(binds[key]):
            want.setdefault(inst.function, []).append((inst.region[0], key, k))
    if not want:
        return {}
    se = _kbox()
    fns, _data = _m.decode_functions(res.cubin)
    # the patched cubin's jump tables (cuda-edit remapped the record), so a pending write reaches every case
    _jt.attach(fns, res.cubin, arch=arch, functions=sorted(want))
    out: Dict[Tuple[str, int, int], Dict[int, Dict[str, int]]] = {}
    for fn, exits in sorted(want.items()):
        exits.sort()
        fr = fns.get(fn)
        ws = res.workspace.get(fn) or {}
        if fr is None or not ws.get("jsonl"):
            raise InlineSassError(
                "patch", f"function {fn}: the patched cubin or its applied "
                "workspace is missing, so its EXIT drains cannot be checked")
        words, origins, attrs, _meta = se.read_text_program(Path(ws["jsonl"]))
        if len(words) != len(fr.texts) or any(
                ic is None or int(ic) != int(w) for ic, w in zip(fr.ics, words)):
            raise InlineSassError(
                "patch", f"function {fn}: the applied workspace and the "
                "patched cubin disagree, so the block EXITs cannot be found")
        # a raw EXIT word carries attrs EXIT for its table entry alone and gets no
        # drain, so it pairs with no block EXIT, as _exit_rows_of leaves it out
        mine = [i for i, (o, a) in enumerate(zip(origins, attrs))
                if o == "new" and "EXIT" in (items := _EXIT_ATTR_SPLIT.split(a or ""))
                and not any(x.startswith(_RAW_ATTR) for x in items)]
        if len(mine) != len(exits):
            raise InlineSassError(
                "patch", f"function {fn}: {len(mine)} new EXIT row(s) in the "
                f"applied program for {len(exits)} block EXIT(s)")
        # every label the function records, ptxas's internal subroutines' too, or a CALL into one names no
        # callee and the check refuses every block EXIT of the function as cfg_unresolved
        texts = fr.regflow_texts()
        controls = [se.control_from_word(int(w)) for w in words]
        need = _redge.uniform_writes_pending(
            texts, list(fr.addrs), controls, mine, arch=arch,
            branch_targets=_jt.regflow_records(fr))
        for row, (_lo, key, k) in zip(mine, exits):
            bits = need.get(row, 0)
            if not bits:
                continue
            if _row_control(binds[key], k) is not None:
                sbs = ", ".join(f"SB{b}" for b in range(6) if bits >> b & 1)
                raise InlineSassError(
                    "sched",
                    f"function {fn} block {key[1]} instance {key[2]}: the EXIT (bind row {k}) carries a "
                    f"hand-written span, and a uniform-register write may still be pending on {sbs} when it "
                    "issues; ptxas never lets an EXIT issue with one pending, and a span you wrote is never "
                    "rewritten. The fix: add those scoreboards to the span's B field, or drop the span",
                    detail={"function": fn, "row": k, "pending_mask": bits})
            ctl = dict(controls[row])
            ctl["wr_barrier"], ctl["rd_barrier"] = 7, 7
            ctl["wait_mask"] = int(ctl["wait_mask"]) | bits
            out.setdefault(key, {})[k] = ctl
    return out


def _check_patch_args(cubin: bytes, match: Any, binds: Dict[Tuple[str, int, int], Any], *,
                      arch: str, mode: str, verify: str, sb_scope: str,
                      expected_sha256: Optional[str], predump: Optional[Dict[str, Any]]) -> str:
    """Refuse a patch whose inputs disagree; returns the base sha the binds are pinned to."""
    if mode not in BLOCK_SCHED_MODES:
        raise InlineSassError(
            "sched_mode", f"unknown scheduling preset {mode!r}; want one of "
            f"{', '.join(BLOCK_SCHED_MODES)} (risky/ultra need a fresh interpreter, contract D2)")
    if mode in (EXACT_SCHED_MODE, HARDWARE_SCHED_MODE):
        # no measured exact laws on sm_80/89, and hardware's law covers few arches; the driver refuses
        # first, this keeps the boundary closed
        why = exact_refusal(arch) if mode == EXACT_SCHED_MODE else hardware_refusal(arch)
        from .modes import exact_forced
        if why is not None and not (mode == EXACT_SCHED_MODE and exact_forced(arch)):
            raise InlineSassError("sched_mode", why, detail={"arch": arch, "mode": mode})
    if verify not in ("inline", "deferred"):
        raise InlineSassError("patch", f"unknown verify mode {verify!r}; want inline or deferred")
    if sb_scope not in SB_SCOPES:
        raise InlineSassError(
            "sb_scope",
            f"unknown scoreboard scope {sb_scope!r}; want one of "
            + ", ".join(sorted(SB_SCOPES)))

    # sha pin first: the binds are valid only for the exact bytes the matcher read
    base_sha = _sha(bytes(cubin))
    pin = expected_sha256 or getattr(match, "cubin_sha256", None)
    if pin is None:
        raise InlineSassError(
            "patch", "the cubin sha is not pinned: set match.cubin_sha256 "
            "(the driver does) or pass expected_sha256=; refusing to patch unpinned bytes")
    if base_sha != pin:
        raise InlineSassError(
            "patch", f"cubin sha drift: these bytes hash {base_sha[:16]}… but "
            f"the match was made on {str(pin)[:16]}…; re-run the matcher on "
            "the exact cubin you want to patch")

    if not match.instances:
        raise InlineSassError(
            "patch", "the match has zero instances; nothing to patch "
            "(a compiled-out block is a warning at match time, not a patch)")
    for inst in match.instances:
        key = (inst.function, inst.block_id, inst.index)
        if key not in binds:
            raise InlineSassError(
                "patch", f"no bind for instance {key}; bind every matched "
                "instance before patching")

    if predump is not None and predump.get("sha256") != base_sha:
        raise InlineSassError(
            "patch", "the pre-dump was made from different bytes (sha "
            f"{str(predump.get('sha256'))[:16]}… vs these bytes' {base_sha[:16]}…); re-run "
            "predump on the exact cubin you patch — a stale dump must never be edited")
    return base_sha


def _recipe(match: Any, binds: Dict[Tuple[str, int, int], Any], workspace: Dict[str, Dict[str, Any]],
            per_fn: Dict[str, List[Any]], *, line_tags: Optional[Dict[int, Dict[str, Any]]],
            exit_pins: Optional[Dict[Tuple[str, int, int], Dict[int, Dict[str, int]]]], sb_scope: str,
            hidden_enc: Optional[Dict[Tuple[str, int, int], Dict[int, Tuple[int, str]]]] = None,
            kept_rows: Optional[Dict[str, List[int]]] = None,
            lane_glue: Optional[List[Dict[str, Any]]] = None, arch: Optional[str] = None,
            brackets: Optional[List[Any]] = None, hoisted: Optional[List[Dict[str, Any]]] = None,
            bracket_arch: Optional[str] = None, mode: str = "nvidia_mimicry"):
    """The edit recipe: per function one replace_region op per instance, in descending region order so no op
    disturbs a later op's selectors (ops select rows by origin), then the D20 dead-producer deletes.
    ``hidden_enc``: the sm_80/89 encodings per instance; ``kept_rows`` collects each function's surviving
    original rows, and ``lane_glue`` the proven dead lane rows that are deleted, which
    needs ``arch`` (None: no lane proof). ``brackets`` (bracket.windows) move each window's foreign rows to the front of
    its open block, judged on ``bracket_arch``'s register model, and ``hoisted`` collects them. Returns (ops,
    op_keys, dead_producers, sweep_warnings)."""
    if lane_glue is None:
        lane_glue = []
    if hoisted is None:
        hoisted = []
    rw = _bracket_rw(bracket_arch) if brackets and _moves_allowed(bracket_arch) else None
    ops: List[Dict[str, Any]] = []
    op_keys: List[Tuple[str, Any, Any]] = []
    dead_producers: List[Dict[str, Any]] = []
    sweep_warnings: List[str] = []
    for fn in sorted(per_fn):
        if fn not in workspace:
            raise InlineSassError(
                "patch", f"function {fn!r} is not in the dump workspace "
                f"(kernels: {sorted(workspace)}); the cubin and the match disagree")
        rows_fn = match.functions[fn]
        target = f"{workspace[fn]['cubin_dir']}:{fn}"
        region_ops: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        for inst in sorted(per_fn[fn], key=lambda i: -i.region[0]):
            lo, hi = inst.region
            key = (fn, inst.block_id, inst.index)
            bind = binds[key]
            tags = None if line_tags is None else line_tags.get(inst.block_id)
            region_rows = _rows_of(bind, tags, (exit_pins or {}).get(key), (hidden_enc or {}).get(key))
            region_ops[key] = {
                "op": "replace_region",
                "target": target,
                "origin_first": inst.region_origins[0],
                "origin_last": inst.region_origins[1],
                "expect_first": _root_of(rows_fn.texts[lo]),
                "expect_last": _root_of(rows_fn.texts[hi]),
                "rows": region_rows,
                # The seam baseline ORs the marker loop's waits into the block's first row;
                # optimize_seam_waits trims idle bits on a fixed kernel. Decided on the author's pins
                # only: an EXIT drain pin must not flip a region to fully pinned.
                "seam_waits": _seam_waits_for(sb_scope, _rows_of(bind, tags)),
                # it moves wait bits between rows, and a raw word never changes (INLINE_SASS_RAW.md §6)
                "optimize_seam_waits": bool(region_rows) and not any(r.get("word") for r in region_rows),
            }
            if inst.entry_branches:
                # the kernel's own BRAs to the region's first row, proven by region._entry_branches
                region_ops[key]["entry_branches"] = list(inst.entry_branches)
            ops.append(region_ops[key])
            op_keys.append(key)
        # dead producers, in descending row order so a delete's wait seam settles before an earlier
        # delete moves it
        deleted_rows: Set[int] = set()
        bound_units: Set[str] = set()
        # a branch to a block's end makes the row after its region a target (D21)
        keep: Set[int] = set()
        for inst in per_fn[fn]:
            deleted_rows.update(range(inst.region[0], inst.region[1] + 1))
            for bv in inst.binders.values():
                bound_units.update(bv.regs)
                if bv.entry_regs:
                    bound_units.update(bv.entry_regs)
            keep |= _end_branch_rows(inst, binds[(fn, inst.block_id, inst.index)])
            # a hoisted constant the code after the loop reads ships as the compiler wrote it (region._keeps_hoisted)
            keep |= set(getattr(inst, "hoisted_kept", ()) or ())
        facts_fn = next((i.facts for i in per_fn[fn] if i.facts is not None), None)
        # the rows whose reads die with the patch: a replayed input load keeps reading its sources
        swept_from = _sweep_deleted(per_fn[fn])
        # kernelbox re-bakes a moved CALL only while its return point and bake survive (INLINE_SASS_CALLS.md §3)
        keep |= _call_keep_rows(rows_fn, min(inst.region[0] for inst in per_fn[fn]))
        # every BRX and case head stays an origin row: apply-project remaps the record by origin
        keep |= _jt.keep_rows(rows_fn)
        from .removal import plan_folds
        effects = ({inst.region: _block_effect(inst, binds[(fn, inst.block_id, inst.index)], arch)
                    for inst in per_fn[fn]} if arch is not None else {})
        windows_fn = [w for w in brackets or () if w.function == fn]
        regions = {inst.region: region_ops[(fn, inst.block_id, inst.index)]
                   for inst in per_fn[fn]}
        # Every keep is an ordinary reader on the next proof pass. The keep set only grows.
        reasons = {}
        while True:
            chosen = set()
            glue_chosen = set()
            while True:
                swept = _sweep_dead_producers(rows_fn, facts_fn, swept_from | glue_chosen,
                                             sweep_warnings, f"function {fn}",
                                             bound_units=bound_units, keep=keep)
                sweep_set = {r for r, _root in swept}
                glue = _lane_glue_dead(rows_fn, facts_fn, effects, keep, sweep_set) if effects else []
                new = sweep_set | {r for r, _root in glue}
                if new == chosen:
                    break
                chosen = new
                glue_chosen = {r for r, _root in glue}
            held, runs, _junctions = plan_folds(rows_fn, regions, chosen, windows_fn,
                                                kernel_entry=getattr(rows_fn, 'kernel_entry', False))
            if not held:
                break
            keep.update(held)
            reasons.update(held)
        for r, reason in sorted(reasons.items()):
            sweep_warnings.append(f"function {fn}: kept the dead row at row {r}: {reason}")
        raw_heads = {inst.region[0] for inst in per_fn[fn]
                     if regions[inst.region]["rows"] and regions[inst.region]["rows"][0].get("word") is not None}
        moves, opened_at = _bracket_moves(fn, rows_fn, brackets, region_ops, line_tags, rw, hoisted,
                                          chosen, deleted_rows, keep, raw_heads, arch=arch, mode=mode)
        all_gone = chosen | set(moves)
        if moves:
            # A hoist can change the receiver of a neighbouring delete. Its fold is checked before
            # publishing. With no hoist the last plan above already judged these same deletes.
            regions = {inst.region: region_ops[(fn, inst.block_id, inst.index)]
                       for inst in per_fn[fn]}
            held, runs, _junctions = plan_folds(rows_fn, regions, all_gone, windows_fn,
                                                kernel_entry=getattr(rows_fn, 'kernel_entry', False))
            if held:
                raise InlineSassError("patch", f"function {fn}: hoist changed a proven delete junction: {held}")
        if kept_rows is not None:
            kept_rows[fn] = [r for r in range(len(rows_fn.texts)) if r not in deleted_rows | all_gone]
        for r, _root in glue:
            lane_glue.append({"function": fn, "row": r, "origin": rows_fn.origin(r),
                              "sass": rows_fn.texts[r]})
        for r, _root in swept:
            dead_producers.append({"function": fn, "row": r, "origin": rows_fn.origin(r),
                                   "sass": rows_fn.texts[r]})
        # A control-only replace clears each removed SET before any delete can fold onto another row.
        for op in _clear_removed_scoreboards(target, rows_fn, sorted(all_gone), windows_fn):
            ops.append(op)
            op_keys.append((fn, None, None))
        for run in runs:
            ops.append({"op": "delete", "target": target, "origin": rows_fn.origin(run[0]),
                        "origin_last": rows_fn.origin(run[-1]),
                        "expect": [_root_of(rows_fn.texts[run[0]])], "reseam_waits": True, "sched_mode": mode})
            op_keys.append((fn, None, None))
    return ops, op_keys, dead_producers, sweep_warnings


_REUSE_RE = re.compile(r"\.reuse\b")


def _moves_allowed(arch: Optional[str]) -> bool:
    """Whether a __clk__ window may lose rows on ``arch``. Not on the hidden-descriptor arches
    (sm_80/86/87/89), where a global-memory row reads a uniform register pair its text never shows, so no
    text-based register check can clear a move past it."""
    from .regflow_edge import is_hidden_desc_arch
    return bool(arch) and not is_hidden_desc_arch(arch)


def _bracket_rw(arch: str) -> Callable[[str], Optional[Tuple[Set[str], Set[str]]]]:
    """``rw(text)`` -> (registers read, registers written) by regflow's row model on ``arch``, or None for a row
    it cannot name exactly (opaque, poison, a call or an unknown root). It loads regflow on its first call, so a
    window of body rows alone never needs it, and a regflow that cannot load names nothing, so a row it would
    judge stays where it is and refuses."""
    from . import regflow_edge as rf

    def rw(text: str) -> Optional[Tuple[Set[str], Set[str]]]:
        try:
            prog = rf.stall_mods()["program"]
            with rf.TIER_LOCK:
                rf.load_rw_tiers(arch)
                (_root, reads, writes, _gen, _kill, opaque, barrier, _kills, poison, unknown, exact,
                 _regs, _failed) = prog.analyze_text(text)
            names = set(prog.names_of(reads)), set(prog.names_of(writes))
        except Exception:                       # noqa: BLE001 - unnamed registers: the row refuses
            return None
        if barrier or poison or unknown or (opaque and not exact):
            return None
        return names
    return rw


def _clear_removed_scoreboards(target: str, rows_fn: Any, removed: List[int], windows) -> List[Dict[str, Any]]:
    """Clear proven removed SETs, and waits proved vacuous inside a clock window, before deleting runs."""
    se = _kbox()
    ops = []
    for r in sorted(removed):
        word = rows_fn.ics[r]
        if word is None:
            continue
        was = se.control_from_word(int(word))
        inside = any(w.lo < r < w.hi for w in windows)
        if was['wr_barrier'] != 7 or was['rd_barrier'] != 7 or inside:
            control = {'wr_barrier': 7, 'rd_barrier': 7}
            if inside:
                control['wait_mask'] = 0  # The planner proved the current seam's waits vacuous.
            ops.append({'op': 'replace', 'target': target, 'origin': rows_fn.origin(r),
                        'expect': [_root_of(rows_fn.texts[r])], 'preserve_control': True,
                        'control': control})
    return ops


def _moved_texts(hoisted: List[Dict[str, Any]]) -> Dict[Tuple[str, int, int], List[str]]:
    """(function, block, instance) -> the texts of the rows moved to the front of that instance's rows, in
    order, so the refusal map can step over them (sched_refusal.block_rows)."""
    out: Dict[Tuple[str, int, int], List[str]] = {}
    for h in hoisted:
        out.setdefault((h["function"], h["block"], h["instance"]), []).append(str(h["sass"]))
    return out


def _bracket_moves(fn: str, rows_fn: Any, brackets: Optional[List[Any]],
                   region_ops: Dict[Tuple[str, int, int], Dict[str, Any]],
                   line_tags: Optional[Dict[int, Dict[str, Any]]], rw: Any, hoisted: List[Dict[str, Any]],
                   gone: Set[int], replaced: Set[int], keep: Set[int],
                   raw_heads: Set[int] = frozenset(), *, arch: Optional[str] = None,
                   mode: str = "nvidia_mimicry") -> Tuple[List[int], Dict[int, int]]:
    """Move each ``__clk__`` window's foreign rows in ``fn`` to the front of its open block's region
    rows (bracket.hoist_plan), each a scheduler-filled row tagged with its own line, and return their rows,
    which the recipe then deletes. ``gone``: rows the recipe deletes anyway; ``replaced``: every block's region rows; ``keep``: rows the recipe
    keeps in place; ``raw_heads``: the first rows of regions whose first bound row is a raw word. -> (the moved
    rows, each one's window's ``lo``)."""
    from rsi_core import ctrl as _ctrl
    from . import bracket
    from .sweep import _region_tail_control
    moves: List[int] = []
    opened_at: Dict[int, int] = {}
    for w in brackets or ():
        op = region_ops.get(w.open_key)
        if w.function != fn or op is None or rw is None or not op["rows"]:
            continue
        controls = [None if ic is None else (_ctrl.get(int(ic), "stall"), _ctrl.get(int(ic), "yield"))
                    for ic in rows_fn.ics]
        readers: Dict[int, int] = {}
        landing: Dict[Any, Any] = {}
        from .removal import plan_folds
        by_origin = {rows_fn.origin(i): i for i in range(len(rows_fn.texts))}
        regions = {(by_origin[o["origin_first"]], by_origin[o["origin_last"]]): o
                   for o in region_ops.values()}
        junctions = []

        def folds(moved):
            held, _runs, planned = plan_folds(rows_fn, regions, gone | set(moved),
                              [win for win in brackets or () if win.function == fn],
                              kernel_entry=getattr(rows_fn, 'kernel_entry', False))
            junctions[:] = planned
            return held

        got = bracket.hoist_plan(w, rows_fn.texts, labels=rows_fn.labels,
                                 block_texts=[str(r["sass"]) for r in op["rows"]], gone=gone,
                                 replaced=replaced, keep=keep, rw=rw, controls=controls,
                                 tail=_region_tail_control(op["rows"][-1]), readers=readers,
                                 raw_heads=raw_heads, landing=landing, folds=folds, junctions=junctions)
        if not got:
            continue
        tags = (line_tags or {}).get(w.open_key[1])
        new = []
        for r in got:
            row: Dict[str, Any] = {"sass": _REUSE_RE.sub("", rows_fn.texts[r]), "control": None}
            f, ln = w.at[r]
            # the line table's own line of the compiled file, so no translation applies
            if tags is not None and tags.get("file"):
                row["line"], row["file"] = int(ln), str(tags["file"])
            new.append(row)
            hoisted.append({"function": fn, "block": w.open_key[1], "instance": w.open_key[2], "row": r,
                            "origin": rows_fn.origin(r), "sass": rows_fn.texts[r], "at": [f, ln],
                            "text": w.text, "open_line": w.open_line,
                            "read_by": rows_fn.texts[readers[r]] if r in readers else None,
                            "lands": landing.get(r) if not isinstance(landing.get(r), tuple) else "body",
                            "lands_on": (rows_fn.texts[landing[r][1]] if isinstance(landing.get(r), tuple)
                                         else None),
                            # the body row's own address and stall, which _settle_hoisted compares with the
                            # stall apply-project settled on it
                            **({"lands_origin": rows_fn.origin(landing[r][1]),
                                "lands_stall": controls[landing[r][1]][0]}
                               if isinstance(landing.get(r), tuple) and controls[landing[r][1]] else {}),
                            "tail_fold": landing.get("tail")})
            opened_at[r] = w.lo
        op["rows"] = new + op["rows"]
        moves += got
    return moves, opened_at


def _settle_hoisted(hoisted: List[Dict[str, Any]], workspace: Dict[str, Any], se: Any) -> None:
    """Read each hoisted row's landing on the applied program. A body row keeps the moved row's slot only
    when the stall apply-project settled on it is longer than its own was; otherwise the start capture's
    stall takes the slot, which the count subtracts, and the row gets no note (bracket.hoist_notes)."""
    from pathlib import Path
    from rsi_core import ctrl as _ctrl
    pending = [h for h in hoisted if h.get("lands") == "body" and h.get("lands_origin")]
    shipped: Dict[str, Dict[str, int]] = {}
    for h in pending:
        fn = h["function"]
        if fn not in shipped:
            ws = workspace.get(fn) or {}
            shipped[fn] = {}
            if ws.get("jsonl"):
                words, origins, _attrs, _meta = se.read_text_program(Path(ws["jsonl"]))
                shipped[fn] = {o: _ctrl.get(w, "stall") for w, o in zip(words, origins) if o != "new"}
        stall = shipped[fn].get(h["lands_origin"])
        if stall is not None and stall <= int(h["lands_stall"]):
            h["lands"], h["lands_on"] = "start", None


def _with_ledger(err: InlineSassError, t: Dict[str, Any]) -> InlineSassError:
    """``err`` carrying the patch stage's ledger so far, so a refusal says where its time went."""
    err.timings_ms = dict(t)
    return err


def _sched_refusal(err: InlineSassError, applied: Any, cubin: bytes, *, workspace, per_fn, binds,
                   line_tags, mode: str, sb_scope: str, workdir: str, se: Any,
                   line_translation=None, moved=None) -> InlineSassError:
    """A ``sched`` refusal: the engine's words verbatim, then what they mean for this seam (a diagnosis, the
    scheduler's records mapped to the author's lines, or a generic floor hint). A refusal of the words that
    would ship carries its pairs (``detail["shipped"]``, sched_refusal.shipped_map) and says when both rows of
    one are the compiler's. ``moved``: the rows moved to the front of each instance's rows (_moved_texts)."""
    pre_memo: Dict[Tuple[str, int], Dict[str, Any]] = {}

    def prefill(snap: str, sm: int) -> Dict[str, Any]:
        # one snapshot decode, shared
        if (snap, sm) not in pre_memo:
            pre_memo[(snap, sm)] = prefill_program(snap, sm)
        return pre_memo[(snap, sm)]
    diag = _sched_diagnosis(str(err), workspace, sorted(per_fn), prefill=prefill, sb_scope=sb_scope)
    try:
        from .sched_refusal import refusal_map
        smap = refusal_map(applied.facts.get("sched_refusal"),
                           workspace, per_fn, binds, line_tags, prefill,
                           se.control_from_word, moved=moved)
    except Exception:
        smap = None
    if smap:
        _refusal_context(smap, applied.facts, workspace, prefill, cubin, sb_scope, workdir,
                         line_translation)
    # the fact belongs to the gate's refusal alone: any other refusal leaves it unread
    shipped = (shipped_map(applied.facts.get("sched_shipped_refusal"), applied.facts.get("sched_waived"),
                           workspace, per_fn, binds, line_tags, prefill, moved=moved)
               if SHIPPED_REFUSAL_WORDS in str(err) else None)
    # a specific fix from smap beats the generic hint
    hint = (None if smap and smap.get("deps")
            else floor_shortfall_hint(str(err), mode, sb_scope)) or shipped_hint(shipped)
    detail = {"diagnosis": diag, "hint": hint, **({"sched": smap} if smap else {}),
              **({"shipped": shipped} if shipped else {})}
    if diag or hint:
        words = "\n".join(x for x in (diag, hint) if x)
        return InlineSassError("sched", f"{err}\n{words}", detail=detail)
    if smap or shipped:
        return InlineSassError("sched", str(err), detail=detail)
    return err


def _change_block(change: Dict[str, Any], amap: Optional[Dict[str, Any]],
                  audit: Dict[str, Any]) -> Dict[str, Any]:
    """A floor audit's change (``{"row", "stall": [was, needs]}``, the row in its kernel's numbering) with
    the kernel and the block whose rows hold it, None outside every block or in a kernel the audit could not
    map, so a block-only force can tell its own rows from another block's (driver._forced_scope)."""
    r = change.get("row")
    block = next((b.get("block") for b in (amap or {}).get("blocks") or []
                  if isinstance(r, int) and b.get("rows") and b["rows"][0] <= r <= b["rows"][1]), None)
    return dict(change, function=(amap or {}).get("function") or audit.get("kernel"), block=block)


def _audit_report(applied: Any, *, workspace, per_fn, binds, line_tags, se: Any,
                  moved=None, base_words: Optional[Dict[str, bytes]] = None) -> Optional[Dict[str, Any]]:
    """An exact build's read-only audit of what nvidia_mimicry would refuse (D145), one per kernel merged into
    one; an older kernelbox keeps only the last. ``base_words``: each kernel's base <kernel>.bin bytes, read before
    the edit (_patch_cubin_once), which mark the compiled kernel's own pairs (sched_refusal.own_pairs)."""
    audits = [a for a in (applied.facts.get("sched_audits") or [applied.facts.get("sched_audit")]) if a]
    by_jsonl = {ws["jsonl"]: data for fn, ws in workspace.items()
                for data in [(base_words or {}).get(fn)] if data is not None}

    def own_proof(ws: Dict[str, Any]) -> Optional[Tuple[List[int], List[str], List[int]]]:
        # the applied kernel's words and origins as apply-project rewrote its jsonl, and the base kernel's words
        data = by_jsonl.get(ws.get("jsonl"))
        if data is None:
            return None
        from pathlib import Path
        words, origins, _attrs, _meta = se.read_text_program(Path(ws["jsonl"]))
        base = [int.from_bytes(data[i:i + 16], "little") for i in range(0, len(data) - len(data) % 16, 16)]
        return list(words), list(origins), base

    acc: Optional[Dict[str, Any]] = None
    for audit in audits:
        try:
            from .sched_refusal import refusal_map
            amap = refusal_map(audit, workspace, per_fn, binds, line_tags,
                               prefill_program, se.control_from_word, moved=moved, proof=own_proof)
        except Exception:
            amap = None
        one = dict(amap or {
            "deps": [], "mapped": False, "mode": canonical_mode(audit.get("mode")),
            "records": len(audit.get("infeasibilities") or []),
            # an unplaced record still names its rows, so it never reads as no finding (D141)
            "unmapped": _unmapped_records(audit)})
        one["changes"] = [_change_block(c, amap, audit) for c in audit.get("changes") or []]
        one["error"] = audit.get("error")
        if acc is None:
            acc = one
            continue
        acc["deps"] = list(acc.get("deps") or []) + list(one.get("deps") or [])
        acc["changes"] = acc["changes"] + one["changes"]
        if one.get("unmapped"):
            acc["unmapped"] = list(acc.get("unmapped") or []) + one["unmapped"]
        acc["mapped"] = bool(acc.get("mapped")) and bool(one.get("mapped"))
        if isinstance(acc.get("records"), int) or isinstance(one.get("records"), int):
            acc["records"] = int(acc.get("records") or 0) + int(one.get("records") or 0)
        errs = [e for e in (acc.get("error"), one.get("error")) if e]
        acc["error"] = "; ".join(errs) or None
    return acc


#: True inside a block trace's build of an exact SASS twin (blocktrace.build_sass_side): the round then
#: lists every pair below its floor in the words it shipped (sched["floor_surface"], _floor_surface_report)
FLOOR_SURFACE: "contextvars.ContextVar[bool]" = contextvars.ContextVar("inline_sass_floor_surface", default=False)


def _floor_surface_report(workspace, per_fn, binds, line_tags, se: Any, moved=None) -> Dict[str, Any]:
    """``{kernel: {"records": [...], "error": why or None}}`` for each patched kernel: every pair below its floor
    in the words the round shipped (kerneltools ``floor_surface``, which changes no word). A record is the
    author's ("owner": "yours", with the ``block`` and ``instance`` of the copy it lies in) when its producer, its
    consumer and every row that times it are the author's spanned rows in one copy of one block; otherwise its
    owner is None."""
    from pathlib import Path
    from .sched_refusal import block_rows
    out: Dict[str, Any] = {}
    for fn in per_fn:
        ws = workspace.get(fn)
        if ws is None:
            out[fn] = {"records": [], "error": "the round kept no listing of this patched kernel"}
            continue
        try:
            words, origins, _attrs, _meta = se.read_text_program(Path(ws["jsonl"]))
            surf = se.floor_surface(list(words), sm=ws.get("sm"), label=fn)
            if not surf.get("ok"):
                out[fn] = {"records": [], "error": surf.get("error") or "the floor check did not run"}
                continue
            rows, _blocks = block_rows(fn, per_fn[fn], binds, list(origins), list(surf["texts"]), line_tags,
                                       moved=moved)
            records = []
            for rec in surf["records"]:
                copy = _surface_copy(rec, rows)
                records.append(dict(rec, owner=None) if copy is None else dict(rec, owner="yours", **copy))
        except Exception as e:
            out[fn] = {"records": [], "error": f"the floor check could not run: {type(e).__name__}: {e}"}
            continue
        out[fn] = {"records": records, "error": None}
    return out


def _surface_copy(rec: Dict[str, Any], rows: Dict[int, Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The block copy whose rows the author pinned are all the rows of one floor_surface record (its producer, its
    consumer and every row that times it), else None (_floor_surface_report): ``{"block", "instance", "rows":
    {"producer", "consumer", "path"}}``, the rows counted in the copy's bind rows from 0. A pin the author wrote has
    a span and a source line and is no LDGSTS guard that bind adds (pin_notes.pin_overrides' "authored")."""
    from .ldgsts_guard import NOTE as GUARD
    p, c, path = rec.get("producer"), rec.get("consumer"), rec.get("path")
    if p is None or c is None or path is None:
        return None
    timing = [rows.get(k) for k in {p, c, *path}]
    if not all(r is not None and r["span"] and not r["glue"] and r.get("note") != GUARD for r in timing):
        return None
    copies = {(r["block"], r["instance"]) for r in timing}
    if len(copies) != 1:
        return None
    block, instance = copies.pop()
    return {"block": block, "instance": instance,
            "rows": {"producer": rows[p]["k"], "consumer": rows[c]["k"], "path": sorted(rows[k]["k"] for k in path)}}


def _sched_report(applied: Any, *, mode: str, sb_scope: str, pending: int, raw_check: Any,
                  audit: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The ``sched`` block of a PatchResult, from apply-project's facts."""
    sb_min, sb_max = SB_SCOPES[sb_scope]
    fills = applied.facts.get("sched") or []
    m = fills[0] if fills else None
    restalled = applied.facts.get("sched_restalled")
    sched = {
        "mode": mode, "sb_scope": sb_scope,
        "min_tier": sb_min, "max_tier": sb_max,
        "tier": m["tier"] if m else None,
        "filled_rows": int(m["rows"]) if m else None,
        "pending_rows": pending,
        "narration": m.get("narration") if m else None,
        # compiler rows whose stall went up, per kernel: a raise to cover a floor at the edit (sb_scope
        # block never lowers one), or program+stalls re-stalling the kernel
        "raised": raised_report(applied.facts.get("sched_raised"), restalled),
        "waived": [{"kernel": w.get("kernel") or w.get("label"),
                    "tier": w.get("tier"), "pairs": list(w.get("pairs") or []),
                    **({"additive": True} if w.get("additive") else {})}
                   for w in applied.facts.get("sched_waived") or ()
                   if w.get("pairs")],
        # the compiler's own pairs shipped on its authority, not proven by the verifier (the accept rule)
        **({"accepted": [{"kernel": w.get("kernel") or w.get("label"), "tier": w.get("tier"),
                          "pairs": list(w.get("pairs") or [])}
                         for w in applied.facts["sched_accepted"]]}
           if applied.facts.get("sched_accepted") else {}),
        # compiler word pairs below an inferred timing-law bound, kept as NVIDIA wrote them
        **({"law_kept": [{"kernel": k.get("kernel") or k.get("label"),
                          "pairs": list(k.get("pairs") or [])}
                         for k in applied.facts["sched_law_kept"] if k.get("pairs")]}
           if applied.facts.get("sched_law_kept") else {}),
        # exact has no floor layer (contract §8 D1); nvidia_mimicry+rows lowers its whitelisted rows, and
        # hardware its filled rows to the timing law's floors
        "floor_layer": ("none" if mode == EXACT_SCHED_MODE else "below_contract"
                        if mode in BELOW_CONTRACT_MODES else "conservative"),
    }
    # the additive tier filled it: ptxas's SETs and waits kept, waiting only added (the tier still reads
    # minimal-pin, as the fill reports it)
    if m and m.get("additive"):
        sched["additive"] = True
    # program+stalls: the compiler rows its re-stall lowered
    lowered = lowered_report(restalled)
    if lowered:
        sched["lowered"] = lowered
    # hardware: the rows it lowered and the cycles that saved, per kernel
    hw = [h for h in applied.facts.get("sched_hardware") or () if h]
    if hw:
        sched["hardware"] = hw
    # nvidia_mimicry+rows and hardware: the pairs below NVIDIA's contract, one record per kernel
    bcs = [b for b in applied.facts.get("sched_below_contract") or () if b]
    if bcs:
        sched["below_contract"] = bcs
    if applied.facts.get("verdict"):
        sched["verdict"] = applied.facts["verdict"]
    # sm_80 to sm_89: the kernels the hidden-descriptor gate judged, and those it did not, with why
    if applied.facts.get("hidden_desc"):
        sched["hidden_desc"] = applied.facts["hidden_desc"]
    if raw_check:
        sched["raw_words"] = raw_check
    # NOP rows the fill added before a consumer whose floor the rows between could not hold (D145)
    pads = [r for f in applied.facts.get("sched_nop_pads") or ()
            for r in f.get("rows") or ()]
    if pads:
        sched["nop_pads"] = pads
    # the .reuse flags the apply cleared before the words shipped, one note per kernel: a block's own flag is
    # marked hand_written (kerneltools sassedit/reuse_cache.py)
    reuse = [n for n in applied.facts.get("reuse_cleared") or () if n]
    if reuse:
        sched["reuse_cleared"] = reuse
    # the .reuse flags an auto_reuse block gained, one note per kernel (kerneltools sassedit/reuse_auto.py)
    added = [n for n in applied.facts.get("reuse_added") or () if n]
    if added:
        sched["reuse_added"] = added
    if audit is not None:
        sched["audit"] = audit
    if m is None:
        if pending == 0:
            sched["tier"] = "none-needed"
            sched["filled_rows"] = 0
        else:
            # apply-project fills or refuses, so only the fill record is missing: say so
            sched["narration_missed"] = True
    return sched


def _patch_cubin_once(cubin: bytes, match: Any,
                      binds: Dict[Tuple[str, int, int], Any], *,
                      arch: str, mode: str, workdir: str,
                      expected_sha256: Optional[str] = None,
                      predump: Optional[Dict[str, Any]] = None,
                      line_map: bool = True,
                      line_tags: Optional[Dict[int, Dict[str, Any]]] = None,
                      verify: str = "inline",
                      sb_scope: str = DEFAULT_SB_SCOPE,
                      exit_pins: Optional[Dict[Tuple[str, int, int],
                                               Dict[int, Dict[str, int]]]] = None,
                      line_translation: Optional[Dict[str, Any]] = None,
                      on_prefill: Optional[Callable[[Dict[str, Dict[str, Any]]], None]] = None,
                      brackets: Optional[List[Any]] = None,
                      while_gate: Optional[Callable[["GateWait"], None]] = None
                      ) -> PatchResult:
    """One edit and apply round of :func:`patch_cubin`. ``brackets`` names the ``__clk__`` windows
    whose movable foreign rows are hoisted before their start captures.

    ``predump``: :func:`predump` on the same bytes (a sha mismatch refuses). ``line_map`` passes
    ``--line-map`` so apply-project rewrites the DWARF line tables from the rows' tags; ``line_tags``
    per block id: ``{"file", "line", "brace_line", "binders": {name: line}}``. An untagged kernel keeps
    its old tables and is named in ``line_map["skipped"]``.

    ``verify="deferred"`` stages the redump byte-verify and the oracle gate instead of running them: the
    bytes are final, ``verification`` is pending, and ``result.deferred_verify()`` runs both later.

    Refusal codes: ``patch``, ``sched``, ``oracle``, ``unavailable``."""
    base_sha = _check_patch_args(cubin, match, binds, arch=arch, mode=mode, verify=verify,
                                 sb_scope=sb_scope, expected_sha256=expected_sha256,
                                 predump=predump)
    se = _kbox()
    os.makedirs(workdir, exist_ok=True)
    t: Dict[str, float] = {}
    t_round = time.perf_counter()

    if predump is not None:
        dump_dir = predump["dump_dir"]
        t["dump"] = float(predump.get("ms", 0.0))
        t["dump_source"] = str(predump.get("source", "kernelbox"))
        miss = predump.get("miss")
    else:
        base_path = os.path.join(workdir, "base.cubin")
        with open(base_path, "wb") as f:
            f.write(bytes(cubin))
        dump_dir = os.path.join(workdir, "dump")
        t["dump"], t["dump_source"], miss = _dump_base(bytes(cubin), base_path, dump_dir)
    if miss:
        t["dump_miss"] = miss           # why the dump ran (_bundle_miss): words, so no timing table shows it
    workspace: Dict[str, Dict[str, Any]] = {
        row["kernel"]: {"cubin_dir": row["cubin_dir"],
                        "jsonl": os.path.join(dump_dir, row["sass"]),
                        "bin_rel": row["bin"], "sm": row.get("sm")}
        for row in workspace_rows(dump_dir)}

    per_fn: Dict[str, List[Any]] = {}
    for inst in match.instances:
        per_fn.setdefault(inst.function, []).append(inst)
    # sm_80/86/87/89: the one point where a block's global-memory row becomes its word (docs/INLINE_SASS.md
    # §22), proven in one batch for the whole build; kernelbox then ships those bits as given
    from .regflow_edge import is_hidden_desc_arch
    hidden_enc: Dict[Tuple[str, int, int], Dict[int, Tuple[int, str]]] = {}
    if is_hidden_desc_arch(arch):
        hidden_enc = _hd.encode_binds(
            {key: binds[key] for key in ((i.function, i.block_id, i.index) for i in match.instances)}, arch)
    kept_rows: Dict[str, List[int]] = {}
    lane_glue: List[Dict[str, Any]] = []
    hoisted: List[Dict[str, Any]] = []
    ops, op_keys, dead_producers, sweep_warnings = _recipe(
        match, binds, workspace, per_fn, line_tags=line_tags, exit_pins=exit_pins,
        sb_scope=sb_scope, hidden_enc=hidden_enc, kept_rows=kept_rows, lane_glue=lane_glue,
        arch=arch, brackets=brackets, hoisted=hoisted, bracket_arch=arch, mode=mode)
    recipe_path = os.path.join(workdir, "recipe.json")
    with open(recipe_path, "w") as f:
        f.write(json.dumps({"format": "qrc-sass-recipe-v1", "operations": ops}, separators=(",", ":")))

    # the base kernel's own words, read before the edit rewrites the bundle in place: an exact build's audit marks a
    # pair the compiled kernel's own only against them (_audit_report). They stay in memory (16 bytes a row),
    # so no file is written into a workdir the caller may own.
    base_words: Dict[str, bytes] = {}
    if canonical_mode(mode) == EXACT_SCHED_MODE:
        for fn, ws in workspace.items():
            src = os.path.join(dump_dir, ws["bin_rel"])
            if fn in per_fn and os.path.isfile(src):
                with open(src, "rb") as f:
                    base_words[fn] = f.read()

    t0 = time.perf_counter()
    # the round's steps before the edit: the workspace's rows and the recipe (the dump is the predump's or "dump")
    t["recipe"] = round((t0 - t_round) * 1e3 - (t["dump"] if predump is None else 0.0), 1)
    edited = _step(["edit", dump_dir, recipe_path, "--json", "--no-report", "--timings"],
                   unsafe_measured=mode in BELOW_CONTRACT_MODES)
    t["edit"] = round((time.perf_counter() - t0) * 1e3, 1)
    if not edited.ok:
        raise _with_ledger(_jt.explain_refusal(_refusal(edited)), t)
    try:
        edit_report = edited.report()
    except ValueError as e:
        raise InlineSassError("patch", str(e))
    t["edit_phases"] = _report_phase_ms(edit_report.get("timings"))
    # re-key each op report by the recipe op index it carries (rows are grouped per kernel)
    op_reports: List[Dict[str, Any]] = []
    for row in edit_report.get("rows", []):
        for rep in row.get("operations", []):
            rep = dict(rep)
            idx = rep.get("index")
            if isinstance(idx, int) and 0 <= idx < len(op_keys):
                rep["function"], rep["block"], rep["instance"] = op_keys[idx]
            op_reports.append(rep)

    # Snapshot the pre-fill programs now: apply-project rewrites the jsonl, and the SCHED marks mode_diff
    # needs survive only in this copy.
    for fn, ws in workspace.items():
        if fn in per_fn:
            snap = os.path.join(workdir, f"prefill_{_names.cap_stem(fn)}.sass.jsonl")
            shutil.copyfile(ws["jsonl"], snap)
            ws["prefill_jsonl"] = snap
    if on_prefill is not None:
        on_prefill(workspace)

    out_path = os.path.join(workdir, "applied.cubin")
    redump_dir = os.path.join(workdir, "redump")
    sb_min, sb_max = SB_SCOPES[sb_scope]
    regcounts = grown_regcounts(match, binds)
    apply_cmd = ["apply-project", dump_dir, out_path, redump_dir,
                 "--sched-min-tier", sb_min,
                 "--sched-max-tier", sb_max, "--sched-mode", mode,
                 "--timings",
                 # deferred: the gate and re-dump are staged for deferred_verify, never dropped
                 "--defer-verify" if verify == "deferred" else "--oracle-gate",
                 # ptxas's own pairs below the scheduler's floor that the edit left alone are waived
                 # (rsi_core.pristine_waiver; listed in sched.waived)
                 "--sched-waive-pristine-floors",
                 # today's record with its waived and accepted lists, never a person's kept-words record
                 "--no-sched-kept-words"]
    apply_cmd += _accept_pair_flags()
    for fn, rc in sorted(regcounts.items()):
        if rc["after"] is not None:
            apply_cmd += ["--set-regcount", f"{fn}={rc['after']}"]
    if line_map:
        apply_cmd.append("--line-map")
    gate_wait = contextlib.nullcontext()
    if while_gate is not None:
        gate_wait = se.while_gate(lambda: while_gate(GateWait(
            {fn: {**ws, **_applied_bins(ws, dump_dir, redump_dir)} for fn, ws in workspace.items()},
            dump_dir, redump_dir)))
    t0 = time.perf_counter()
    with gate_wait:
        applied = _step(apply_cmd, unsafe_measured=mode in BELOW_CONTRACT_MODES)
    t_applied = time.perf_counter()
    t["apply"] = round((t_applied - t0) * 1e3, 1)
    t["apply_phases"] = _report_phase_ms((getattr(applied, "facts", None) or {}).get("timings"))
    if not applied.ok:
        t0 = time.perf_counter()
        err = _jt.explain_refusal(_refusal(applied))
        if err.code == "sched":
            err = _sched_refusal(err, applied, cubin, workspace=workspace, per_fn=per_fn,
                                 binds=binds, line_tags=line_tags, mode=mode,
                                 sb_scope=sb_scope, workdir=workdir, se=se,
                                 line_translation=line_translation, moved=_moved_texts(hoisted))
        t["refusal_explain"] = round((time.perf_counter() - t0) * 1e3, 1)
        raise _with_ledger(err, t)
    # SCHED-pending rows, the partial pins included: a stall_only row's barriers and an sb_only row's stall
    # are filled (contract §8)
    pending = sum(1 for op in ops for row in op.get("rows", [])
                  if (row["control"] is None or row.get("stall_only") or row.get("sb_only"))
                  and row.get("word") is None)
    raw_facts = applied.facts.get("raw_rows")
    raw_check = _check_raw_words(ops, op_keys, raw_facts, workspace, dump_dir,
                                 redump_dir if verify != "deferred" else None)
    audit = _audit_report(applied, workspace=workspace, per_fn=per_fn, binds=binds,
                          line_tags=line_tags, se=se, moved=_moved_texts(hoisted), base_words=base_words)
    sched = _sched_report(applied, mode=mode, sb_scope=sb_scope, pending=pending,
                          raw_check=raw_check, audit=audit)
    if FLOOR_SURFACE.get():
        sched["floor_surface"] = _floor_surface_report(workspace, per_fn, binds, line_tags, se,
                                                       moved=_moved_texts(hoisted))
    lm = line_map_outcome(applied.facts.get("line_map"), line_map, t)
    _settle_hoisted(hoisted, workspace, se)
    for ws in workspace.values():
        ws.update(_applied_bins(ws, dump_dir, redump_dir))

    with open(out_path, "rb") as f:
        patched = f.read()
    if is_hidden_desc_arch(arch):
        sched.update(_hidden_desc_report(patched, hidden_enc, match, kept_rows, workspace, arch,
                                         sorted(per_fn)))
    # apply-project stamped the regcounts and its gate judged these bytes; its register budget may have
    # raised a count further (kernelbox sassedit/regbudget.py)
    for r in (getattr(applied, "facts", None) or {}).get("regcount_raised") or ():
        slot = regcounts.setdefault(str(r["kernel"]), {"before": r.get("before"), "after": None})
        slot["after"] = max(int(slot["after"] or 0), int(r["after"]))
    t["regcount"] = 0.0
    # the round's steps after the apply: the raw-word check, the audit and schedule reports, the line map's outcome,
    # the hoisted rows' settle and the read of the applied bytes
    t["after_apply"] = round((time.perf_counter() - t_applied) * 1e3, 1)

    res = PatchResult(
        cubin=patched, sha256=_sha(patched), base_sha256=base_sha,
        ops=op_reports, sched=sched, regcount=regcounts, timings_ms=t,
        dump_dir=dump_dir, redump_dir=redump_dir,
        out_path=os.path.join(workdir, "patched.cubin"),
        workspace=workspace, line_map=lm,
        dead_producers=dead_producers, lane_glue=lane_glue, sweep_warnings=sweep_warnings,
        hoisted=hoisted, verification={"status": "pending" if verify == "deferred" else "verified"})
    _publish_patch(res, applied, out_path, verify, ops, op_keys, raw_facts)
    return res


class _CheckInterrupted(Exception):
    """A deferred check that reached no verdict on its bytes: the oracle gate could not run, or the
    bytes it was given changed under it. That is no failure of the bytes, so the check's verdict
    says ``interrupted`` (the serve records verifications.INTERRUPTED, which settles nothing)."""


def _publish_patch(res: PatchResult, applied: Any, applied_path: str,
                   verify: str, ops: Any, op_keys: Any, raw_facts: Any) -> None:
    """Publish one final snapshot and settle its proof now, or stage ``deferred_verify``. The byte
    comparison and the oracle must judge the same snapshot: an oracle sha alone can accept a different
    container whose instruction words match."""
    se = _kbox()
    data, sha, timings = res.cubin, res.sha256, res.timings_ms

    def oracle(step: Any, *, publish: bool = False) -> None:
        t0 = time.perf_counter()
        verdict = _gate_of(step)
        if _gate_accepts(verdict, sha):
            if publish:
                # the patcher's intermediate cubin, 0644: its caller publishes the finished bytes
                # through the item store, whose group commit owns their durability, so no fsync
                _rio.atomic_write_bytes(res.out_path, data, mode=0o644, fsync=False)
                timings["oracle_overlapped"] = round(float(verdict.get("ms", 0.0)), 1)
            source = "apply-project"
        else:
            try:
                bad = (se.gated_write(res.out_path, data) if publish else se.oracle_gate_bytes(data))
            except Exception as e:
                if publish:
                    raise
                # deferred: a gate that could not run (crashed, killed, out of space) judged nothing
                raise _CheckInterrupted(f"the oracle gate failed to run: {e}") from e
            if isinstance(bad, se.GateNotRun) and not publish:
                # nor did one whose nvdisasm was missing, timed out or was cancelled
                raise _CheckInterrupted(f"the oracle gate could not judge the bytes: {bad}")
            if bad:
                raise InlineSassError("oracle", f"nvdisasm rejects the patched encoding: {bad}")
            source = "driver:no-gate-verdict"
        if publish:
            timings["oracle"] = round((time.perf_counter() - t0) * 1e3, 1)
            timings["oracle_source"] = source

    if verify == "inline":
        oracle(applied, publish=True)
        return

    _rio.atomic_write_bytes(res.out_path, data, mode=0o644, fsync=False)     # as in oracle()
    timings.update(oracle=0.0, oracle_source="deferred")

    def deferred_verify() -> Dict[str, Any]:
        v0 = time.perf_counter()
        error, interrupted = None, False
        try:
            # read before and after the staged verifier: a verdict never proves which bytes it saw
            def check_snapshot() -> None:
                with open(applied_path, "rb") as f:
                    if f.read() != data:
                        raise _CheckInterrupted("the applied cubin changed after publication, so "
                                                "the check could not judge these bytes")

            check_snapshot()
            verified = _step(["verify-applied", res.dump_dir, res.redump_dir])
            if not verified.ok:
                verified.check()
            check_snapshot()
            _check_raw_words(ops, op_keys, raw_facts, res.workspace, res.dump_dir, res.redump_dir)
            oracle(verified)
        except _CheckInterrupted as e:
            error, interrupted = str(e), True
        except (ValueError, InlineSassError) as e:
            # a check that ran and found the bytes wrong, unless the step says it could not judge
            # them (kind "unchecked": its oracle gate's nvdisasm, or a file it reads, failed it)
            error, interrupted = str(e), getattr(e, "kind", None) == "unchecked"
        except Exception as e:
            # the check broke (a file it needed, a tool that died): no verdict on the bytes
            error, interrupted = f"{type(e).__name__}: {e}", True
        verdict = {"ok": error is None, "sha256": sha, "error": error,
                   "ms": round((time.perf_counter() - v0) * 1e3, 1)}
        if interrupted:
            verdict["interrupted"] = True
        return verdict

    res.deferred_verify = deferred_verify


# mode_diff inputs (contract D3): the driver reads the pre-fill program and applied controls here, without
# a kernelbox import of its own.

def workspace_rows(dump_dir: str) -> List[Dict[str, Any]]:
    """The kernel rows of a bundle's qrc_workspace.json."""
    path = os.path.join(dump_dir, "qrc_workspace.json")
    try:
        with open(path) as f:
            return list(json.load(f)["kernels"])
    except (OSError, KeyError, ValueError) as e:
        raise InlineSassError("patch", f"cannot read {path}: {e}")


def prefill_program(jsonl_path: str, sm: int) -> Dict[str, Any]:
    """The edited workspace jsonl as a pre-fill program: ``{"texts", "sched_texts", "his", "free",
    "bar_pinned", "origins", "n"}``. ``free`` is the SCHED-pending set (contract D3), and ``bar_pinned`` the
    free rows whose scoreboards are pinned (PIN_BAR, an S- span) while their stall is filled. ``texts`` show
    branch displacements; ``sched_texts`` hold absolute targets as the scheduler's records quote them (D141)."""
    from pathlib import Path
    se = _kbox()
    words, origins, attrs, _meta = se.read_text_program(Path(jsonl_path))
    texts = se.decode_words(words, int(sm))
    free = [i for i, a in enumerate(attrs) if se.attrs_have_sched_pending(a)]
    bar_pinned = [i for i in free if se.attrs_have_pin_bar(attrs[i])]
    return {"texts": texts, "sched_texts": se.sched_texts(words, int(sm)),
            "his": [w >> 64 for w in words], "free": free, "bar_pinned": bar_pinned,
            "origins": list(origins), "n": len(words), "words": words, "attrs": attrs}


def applied_controls(bin_path: str) -> List[Dict[str, int]]:
    """Per-row control dicts of an applied kernel's raw ``<kernel>.bin`` (16 little-endian bytes per row)."""
    se = _kbox()
    with open(bin_path, "rb") as f:
        data = f.read()
    if len(data) % 16:
        raise InlineSassError(
            "patch", f"{bin_path}: length {len(data)} is not a multiple of "
            "16; not a raw SASS word file")
    words = [int.from_bytes(data[i:i + 16], "little") for i in range(0, len(data), 16)]
    return [se.control_from_word(w) for w in words]
