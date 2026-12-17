"""The public API of kerneltools.sassedit, the one surface other units use (KernelScope, the MCP
``sass_*`` tools, ``kbox sass``). Results are Python objects: nobody parses a verb's printed text
(SASSEDIT P4). :func:`run` runs one verb on a Session into a :class:`VerbResult`; the rest are thin
names for the family's own functions."""
from __future__ import annotations

import os
import re
import sys
from io import StringIO
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from kerneltools.sassedit import session as _session

__all__ = [
    "Session", "DEFAULT_SESSION", "current_session", "bound", "VerbResult", "run",
    "availability", "warm", "prewarm_provenance", "prewarm_scheduler", "warm_first_fill", "warm_settle",
    "warm_pristine", "prewarm_skips_cold_row_rw", "read_skipped_rows", "row_evidence_pending", "bake_row_evidence",
    "locate_nv_root", "locate_cuda_edit", "locate_cuobjdump", "nvdisasm_bin",
    "assembler_available", "assembler_for_schema", "sched_unavailable_reason",
    "sched_stall_dir", "sched_arch_for_sm", "sm_from_cubin", "load_sass_rw",
    "oracle_gate_bytes", "GateNotRun", "gate_refusal_words", "gate_listing", "gated_write", "gate_ran",
    "rewrite_dump_input_path",
    "read_text_program", "decode_words", "sched_texts", "name_hidden_pairs", "SCHED_LEPC",
    "schema_path_for", "reuse_note_line", "reuse_word_ports",
    "attrs_have_sched_pending", "attrs_have_pin_bar", "seam_waits_of_fill",
    "FoldRow", "fold_run", "settle", "wait_receiver", "counted_indices", "kernel_entries",
    "bakes_addresses", "rederived_indices",
    "control_from_word", "dump_kernel_text", "textedit_cubin", "preset_floor_checks", "floor_surface",
    "resize_cubin",
    "reschedule_cubin", "declared_regcount", "set_regcount_bytes", "disasm_text",
    "setmaxreg_row_ceilings", "setmaxreg_path_reasons", "brx_index_tails",
    "rows_from_sass", "parse_regcount_specs", "require_known_arch", "unsafe_grant",
    "write_cubin", "cubin_verdict", "verdict_header", "verdict_line", "verdict_explain",
    "record_compiled", "brx_imm", "jump_table_problems",
    "jtcopy_declarations", "jtcopy_copy_row_map", "jtcopy_copy_landings",
    "jtcopy_reports", "jtcopy_run_ops", "jump_table_map_declarations",
    "jump_table_copy_offset",
    "record_write", "record_why", "record_stress", "contract_audit", "relaxed", "cold_start", "while_gate",
    "text_sections", "beside_verify", "verdict_root", "legacy_dump_replay_roots",
    "shared_walk", "ctrl_render", "ctrl_render_variant", "ctrl_keep_listed",
    "ctrl_warm_words", "share_identity", "verifier_identity",
    "LinkedFunction", "linked_functions", "resolve_linked_function",
    "CubinText", "assembler_dir", "control_str", "decode_control", "encode_control", "patch_words",
    "disasm_by_idx", "strip_pred",
    "ENGINE_MODES", "DEFAULT_SCHED_MODE", "load_scheduler", "parse_sched_mode", "stall_on_path",
    "verdict_verified", "verdict_sha256",
    "cli_main", "sass_service",
    "add_edit_args", "edit_text", "edit_control", "oracle_gate", "read_cubin_file",
    "edit_insert", "edit_delete",
    "emit_msg", "refuse_msg", "note_error", "stdout_to_stderr", "emit_json",
]

from kerneltools.sassedit.jumptables import brx_imm, check as jump_table_problems  # noqa: E402,F401  (inline SASS reads a BRX word's immediate)
# jump-table copies (studio/kernelbox/docs/SASS_EDITING.md): a program's declarations, copy row map and landings,
# cuda-edit's jtcopy@1 records, and the jump_table_run ops a later edit of a doubled kernel needs
from kerneltools.sassedit.jtcopy import (  # noqa: E402,F401
    declarations as jtcopy_declarations, copy_row_map as jtcopy_copy_row_map,
    copy_landings as jtcopy_copy_landings, parse_reports as jtcopy_reports,
    run_ops as jtcopy_run_ops)
from kerneltools.sassedit.jumptables import map_declarations as jump_table_map_declarations  # noqa: E402,F401
from kerneltools.sassedit.jumptables import kernel_copy_offset as jump_table_copy_offset  # noqa: E402,F401  (S: (S, size) | None)

# the functions of a linked cubin, so that an edit names one (KernelScope the reported case)
from kerneltools.sassedit.linked import (Function as LinkedFunction, functions as linked_functions,  # noqa: E402,F401
                                         resolve as resolve_linked_function)
from kerneltools.sassedit.junction import (FoldRow, bakes_addresses, counted_indices, fold_run,
                                           kernel_entries, rederived_indices, settle, wait_receiver)

Session = _session.Session
DEFAULT_SESSION = _session.DEFAULT
current_session = _session.current
bound = _session.bound


@dataclass
class VerbResult:
    """What one workflow verb did, as data: ``rc``, ``reports`` (its JSON reports, in order), ``facts``
    (``sched``, ``line_map``, ``gate``, ``timings``), ``error``/``error_kind`` (``sched``, ``oracle``,
    ``unchecked``, a verify-applied that could not judge the bytes, or None) and ``log``, the
    narration for humans."""

    argv: List[str]
    rc: int
    log: str = ""
    reports: List[Dict[str, Any]] = field(default_factory=list)
    facts: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    error_kind: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    _out: StringIO = field(default_factory=StringIO, init=False, repr=False, compare=False)
    _streams: dict = field(default_factory=lambda: {
        "stdout": StringIO(), "stderr": StringIO()}, init=False, repr=False, compare=False)
    _present_to: Optional[dict] = field(default=None, init=False, repr=False, compare=False)

    def write(self, stream: str, text: str, *, flush: bool = False) -> None:
        self._out.write(text)
        self._streams[stream].write(text)
        if self._present_to is not None:
            target = self._present_to[stream]
            target.write(text)
            if flush:
                target.flush()

    @property
    def ok(self) -> bool:
        return self.rc == 0

    def report(self, want_format: Optional[str] = None) -> Dict[str, Any]:
        """The last JSON report (whose ``format`` is ``want_format``, when given); ValueError when none."""
        found = [r for r in self.reports if isinstance(r, dict)
                 and (want_format is None or r.get("format") == want_format)]
        if not found:
            raise ValueError("workflow step %r produced no JSON report%s:\n%s"
                             % (self.argv[0] if self.argv else "?",
                                (" (format %r)" % want_format) if want_format else "",
                                self.log.strip()))
        return found[-1]

    def check(self) -> "VerbResult":
        """``self`` when the verb succeeded, else raise ValueError naming the step with its narration,
        ``kind`` and ``result`` attached. A refusal printed first joins line 1, so line 1 says what went
        wrong."""
        if self.rc:
            detail = self.log.strip()
            err = (self.error or "").strip()
            if err and not detail.startswith(err) and (
                    (self.error_kind == "sched" and "KI-327" in err) or self.error_kind == "hidden_desc_pair"):
                # a suspended-arch refusal or an unloaded descriptor pair leads, so a
                # reader keeping only the first lines sees it: rsi_core.mcp keeps 1000 characters of a tool's
                # error, and an insert's defuse warnings come first in the narration
                detail = err + "\n" + detail
            sep = ": " if err and detail.startswith(err) else ":\n"
            verb = self.argv[0] if self.argv else ""
            if sep == ": " and verb:
                m = re.match(re.escape(verb) + r"(?::\s*|\s+)(?=\S)", detail)
                if m:
                    detail = detail[m.end():]
            exc = ValueError("workflow step %r failed%s"
                             % (self.argv[0] if self.argv else "?",
                                (sep + detail) if detail else " (rc %s)" % self.rc))
            exc.kind = self.error_kind  # type: ignore[attr-defined]
            exc.result = self  # type: ignore[attr-defined]
            raise exc
        return self


def run(argv: List[str], *, session: Optional[_session.Session] = None,
        unsafe_measured=None) -> VerbResult:
    """Run one workflow verb in-process (``kbox sass <argv>``); never raises for a refusal. Thread-safe.
    ``unsafe_measured``: a grant (:func:`unsafe_grant`) for a lowering (hardware, nvidia_mimicry+rows),
    which an inline-SASS block or one edit names; its output is labelled below_contract, never
    verified. No other door reaches those presets."""
    from kerneltools.sassedit import service
    return service.invoke(argv, session=session, unsafe_measured=unsafe_measured)


def cold_start() -> Dict[str, Any]:
    """What this process's first SASS calls paid, for hosts whose stderr nobody sees (``server_status``,
    ``/api/status``): ``engines`` per "<arch>/<mode>" (``tables``, ``rw_synth``, ``load_s``),
    ``identity`` (identity.bake_status) and ``bundle_stamp``. Cheap: no solver import."""
    from kerneltools.sassedit import identity as _ident, sched as _sched
    return {"engines": _sched.engine_loads(), "identity": _ident.bake_status()}


def availability() -> Dict[str, Any]:
    """Which tools this process can use: booleans, with ``*_why`` naming each False's reason."""
    from kerneltools.sassedit import cubin as _cubin, edit_cli as _edit_cli, sched as _sched
    from kerneltools.sassedit import tools as _tools
    out: Dict[str, Any] = {}
    for name, probe in (("cuda_edit", _tools.locate_cuda_edit), ("cuobjdump", _tools.locate_cuobjdump)):
        try:
            out[name] = Path(probe()).exists()
            out[name + "_why"] = "" if out[name] else "%s: no such file" % probe()
        except (Exception, SystemExit) as exc:  # the locators raise SystemExit when absent
            out[name], out[name + "_why"] = False, str(exc)
    try:
        out["assembler"] = bool(_cubin.assembler_available())
        out["assembler_why"] = "" if out["assembler"] else (
            "solver assembler unavailable (SASS_SERVE_BIN / regen-rs build)")
    except Exception as exc:
        out["assembler"], out["assembler_why"] = False, "assembler probe failed: %s" % exc
    nv = _edit_cli.nvdisasm_bin()
    out["nvdisasm"] = bool(nv and os.access(nv, os.X_OK))
    out["nvdisasm_path"] = nv
    out["nvdisasm_why"] = "" if out["nvdisasm"] else (
        _edit_cli._nvdisasm_why() if not nv else
        "%s is not executable. Fix: %s" % (nv, _edit_cli.nvd.FIX))
    try:
        why = _sched.sched_unavailable_reason()
    except (Exception, SystemExit) as exc:
        why = str(exc)
    out["sched"], out["sched_why"] = why is None, why or ""
    return out


def warm(arch: Optional[str] = None, *, session: Optional[_session.Session] = None,
         sched_modes: tuple = ("exact",), assembler: bool = True, provenance: bool = True) -> dict:
    """Pay ``arch``'s first-request costs on ``session`` now -> ``{step: seconds or error}``; never
    raises. ``assembler=False`` and ``provenance=False`` skip those steps, for a caller that wants
    only the on-disk scheduler tables (the boot fastload bake)."""
    return (session or _session.current()).warm(arch, sched_modes=sched_modes, assembler=assembler,
                                                 provenance=provenance)


def prewarm_provenance(*, session: Optional[_session.Session] = None, arches: tuple = ()) -> None:
    """Fill ``session``'s toolchain report now (~2.5 s of nvdisasm and git cold): the one a dump reads,
    with no material yet, and, for each ``sm_*`` arch in ``arches``, the one an apply-project at that
    arch reads, then the workflow's own report."""
    from kerneltools.sassedit import provenance as _provenance
    with _session.bound(session):
        _provenance._dependency_capabilities()
        for arch in arches:
            m = re.match(r"^sm_(\d+)a?$", str(arch or ""))
            if m is not None:
                with _session.material(int(m.group(1))):
                    _provenance._dependency_capabilities()
        _provenance._workflow_script_report()


def beside_verify(*fns):
    """A context: while it is open, each verification of an applied output in this context (apply-project
    with --oracle-gate, verify-applied) hands each of ``fns`` the output's path on a thread of its own as
    soon as the bytes are final, beside the oracle gate and the re-dump. For a caller that lists those
    bytes next (KernelScope's version snapshot), so its own nvdisasm passes are answered from the door by
    then. Their exceptions are swallowed and nothing waits for them."""
    from kerneltools.sassedit import gate_prewarm
    return gate_prewarm.beside(*fns)


def while_gate(fn):
    """A context: while it is open, each verification of an applied output in this context whose oracle gate
    runs (apply-project with --oracle-gate, verify-applied) calls ``fn()`` on the verifying thread, in the
    caller's context as it is here, once the re-dump passed and while the gate's nvdisasm pass still runs,
    and joins the gate after. For a caller's work that needs the re-dump but not the verdict (KernelScope's
    mode diff), which must read none of the gate's own state, keep its own result and drop it when the apply
    refuses. An Exception it raises is dropped. A BaseException is raised once the gate's verdict is read:
    an oracle refusal replaces a SystemExit, and any other is raised with the refusal as its cause, after
    the refusal's cleanup (apply-project removes its output and re-dump; verify-applied keeps the files it
    was given). Nothing reads what it returns."""
    from kerneltools.sassedit import gate_prewarm
    return gate_prewarm.while_gate(fn)


def prewarm_scheduler(sm: int, mode: Optional[str] = None) -> None:
    """Load the scheduler of record for ``sm`` on a daemon thread (``mode`` None: the default)."""
    from kerneltools.sassedit import sched as _sched
    _sched.prewarm_scheduler(int(sm), mode or _sched.DEFAULT_SCHED_MODE)


def warm_first_fill(arch: Optional[str], mode: Optional[str] = None) -> None:
    """In a process that runs no request (a serve's warm parent, which its workers fork from), load
    what a first fill and its first verdict read besides warm's floors step (sched.warm_fill) with
    ``arch``'s engine in ``mode`` (None: the default). Never raises."""
    from kerneltools.sassedit import sched as _sched
    _sched.warm_first_fill(arch, mode or _sched.DEFAULT_SCHED_MODE)


def warm_settle(cubin: bytes, arch: Optional[str], mode: Optional[str] = None, quiet=None,
                wanted=None) -> int:
    """In a lane worker's warm-up: what the first inline SASS patch's junction settle reads for the kernels
    of its current build ``cubin`` that ``wanted(kernel name, texts)`` picks (None: all), with ``arch``'s
    engine in ``mode`` (None: the default), so the patch finds it kept (sched.warm_settle, which says
    what it starts). ``quiet()`` runs before each kernel and each engine call. -> how many kernels it
    walked; never raises but ``quiet``'s."""
    from kerneltools.sassedit import sched as _sched
    return _sched.warm_settle(cubin, arch, mode or _sched.DEFAULT_SCHED_MODE, quiet, wanted)


def warm_pristine(cubin: bytes, kernels, *, mode: Optional[str] = None):
    """Start, beside a patch of ``cubin``, the pre-edit side of the pristine waiver for ``kernels`` in
    forked children (sched_waiver.warm_pristine), so the patch's first waiver finds it computed; the
    result's ``cancel()`` stops them once the apply has returned. Never raises."""
    from kerneltools.sassedit import sched as _sched, sched_waiver as _waiver
    return _waiver.warm_pristine(cubin, kernels, mode=mode or _sched.DEFAULT_SCHED_MODE)


def assembler_for_schema(schema_path) -> object:
    """The session's assembler of one schema file, so an outside caller shares its warm-up."""
    from kerneltools.sassedit import cubin as _cubin, tools as _tools
    _tools._load_nv(require_freeform=True, schema_path=Path(schema_path))  # tools dir on sys.path
    return _cubin.assembler_for_schema_path(str(schema_path))


# public aliases resolve to the owning function; none wraps its calls
_PUBLIC_BINDINGS = {
    'verdict_root': ('verdict', 'root'),
    'legacy_dump_replay_roots': ('project', 'legacy_dump_replay_roots'),
    'locate_nv_root': ('tools', 'locate_nv_root'),
    'locate_cuda_edit': ('tools', 'locate_cuda_edit'),
    'locate_cuobjdump': ('tools', 'locate_cuobjdump'),
    'nvdisasm_bin': ('edit_cli', 'nvdisasm_bin'),
    'assembler_available': ('cubin', 'assembler_available'),
    'sched_unavailable_reason': ('sched', 'sched_unavailable_reason'),
    # a serve's warm parent prewarms without waiting for the fleet's row evidence, which its front bakes
    'prewarm_skips_cold_row_rw': ('sched', 'prewarm_skips_cold_row_rw'),
    'read_skipped_rows': ('sched', 'read_skipped_rows'),
    'row_evidence_pending': ('sched', 'row_evidence_pending'),
    'bake_row_evidence': ('sched', 'bake_row_evidence'),
    'sched_stall_dir': ('sched', '_sched_stall_dir'),
    'sched_arch_for_sm': ('sched', '_sched_arch_for_sm'),
    'sm_from_cubin': ('tools', '_sm_from_cubin'), 'load_sass_rw': ('defuse', '_load_sass_rw'),
    'oracle_gate_bytes': ('edit_cli', 'oracle_gate_bytes'),
    'GateNotRun': ('edit_cli', 'GateNotRun'),
    'gate_refusal_words': ('edit_cli', 'gate_refusal_words'),
    'gate_listing': ('edit_cli', 'gate_listing'),
    'gated_write': ('edit_cli', 'gated_write'),
    'rewrite_dump_input_path': ('project', '_rewrite_dump_input_path'),
    'read_text_program': ('jsonl', '_read_text_program_with_meta'),
    'attrs_have_sched_pending': ('attrs', '_attrs_have_sched_pending'),
    # a SCHED row whose scoreboards are pinned (PIN_BAR, an inline span's S-): mode_diff and the refusal diagnosis
    'attrs_have_pin_bar': ('attrs', '_attrs_have_pin_bar'),
    # apply-project's seam placement for another fill of the same pre-fill program (mode_diff's partner)
    'seam_waits_of_fill': ('plan', 'seam_waits_of_fill'),
    'control_from_word': ('asm', '_control_from_word'),
    'dump_kernel_text': ('textedit', 'dump_kernel_text'),
    'textedit_cubin': ('textedit', 'textedit_cubin'),
    # the separate ask after an apply: which presets' floor checks flag each row
    'preset_floor_checks': ('textedit', 'preset_floor_checks'),
    # every pair below its floor in words as they stand, with the rows that time it, changing nothing
    # (KernelScope's block trace holds an exact twin to it)
    'floor_surface': ('sched_check', 'floor_surface'),
    'resize_cubin': ('resize', 'resize_cubin'),
    'reschedule_cubin': ('reschedule', 'reschedule'),
    'declared_regcount': ('reschedule', 'declared_regcount'),
    'set_regcount_bytes': ('reschedule', 'set_regcount_bytes'),
    # the registers the register-budget check holds each row of a USETMAXREG kernel to, so a tool
    # that places registers before the edit (ktime) keeps to the answer apply judges it by on either
    # path
    'setmaxreg_row_ceilings': ('regbudget', 'row_ceilings'),
    # why rows send the register-budget check to path 2, so a tool that inserts rows (ktime)
    # knows the path its edit takes
    'setmaxreg_path_reasons': ('regbudget', 'path_reasons'),
    # the line the .reuse check prints for each kernel it cleared flags in, which ktime's identity gates
    # read back, and the reuse ports that check names an inserted row's flags by (None when it is unavailable)
    'reuse_note_line': ('reuse_cache', 'note_line'),
    'reuse_word_ports': ('reuse_cache', 'word_ports'),
    # each register BRX's dispatch tail as bounded_why proves it from the text, so a tool that
    # inserts rows (ktime) keeps them out of the tail and the BRX keeps its landings
    'brx_index_tails': ('landings', 'index_tails'),
    'disasm_text': ('edit_cli', 'disasm_text'),
    'rows_from_sass': ('reschedule', 'rows_from_sass'),
    # the LEPC spelling of sched_texts' and decode_words' texts, which a fill or a call proof over
    # them declares (sass_sched.cfg.LEPC_SPELLINGS)
    'SCHED_LEPC': ('sched', 'SCHED_LEPC'),
    'parse_regcount_specs': ('apply', '_parse_regcount_specs'),
    'require_known_arch': ('analyze', '_require_known_arch'),
    'write_cubin': ('verdict', 'write_cubin'), 'cubin_verdict': ('verdict', 'lookup'),
    'verdict_header': ('verdict', 'header'), 'verdict_line': ('verdict', 'describe'),
    'verdict_explain': ('verdict', 'explain'), 'record_compiled': ('verdict', 'record_compiled'),
    'record_write': ('verdict', 'record_write'), 'record_why': ('verdict', 'record_why'),
    'record_stress': ('verdict', 'record_stress'),
    'relaxed': ('session', 'relaxed'), 'contract_audit': ('verdict', 'contract_audit'),
    # the .text sections as the verdict store reads them, so a caller compares what it records
    'text_sections': ('verdict', 'text_sections'),
    # one judgement's verdict reads on one walk of the verifier's trees; its ``moved`` says whether
    # to read again outside the block
    'shared_walk': ('identity', 'shared_walk'),
    # a listing of a cubin that differs only in scheduling bits from one this session's gate accepted,
    # made from that cubin's listing of the same pass (ctrl_delta.render), as the oracle gate makes its
    # own -g -hex pass of it
    'ctrl_render': ('ctrl_delta', 'render'),
    # the -hex listing of an instruction variant of a cubin this session's gate accepted, made from
    # that cubin's listing and one word-mode call under the gate's accept rule (ctrl_delta.render_variant)
    'ctrl_render_variant': ('ctrl_delta', 'render_variant'),
    # keep bytes a caller's own clean listing accepted for their variants (ctrl_delta.keep_listed), for a gate
    # that was handed a path, whose bytes it cannot keep itself
    'ctrl_keep_listed': ('ctrl_delta', 'keep_listed'),
    # start the word decoder an instruction variant's rendering reads with (ctrl_delta.warm_words)
    'ctrl_warm_words': ('ctrl_delta', 'warm_words'),
    # the verifier identity a fill reads beyond its arguments (code, silicon rules, bundle), as JSON,
    # or None: KernelScope's forked partner fill is taken only under the identity it started from
    'share_identity': ('sched', 'share_identity'),
    # that identity itself as a dict, or None, read from disk even where this process's own code
    # went stale (share_identity answers None there): KernelScope's starting-kernel bake keys what
    # its new child will verify with
    'verifier_identity': ('sched', 'verifier_identity'),
    'CubinText': ('cubin', 'CubinText'),
    'assembler_dir': ('cubin', 'assembler_dir'),
    'control_str': ('cubin', 'control_str'),
    'decode_control': ('cubin', 'decode_control'),
    'encode_control': ('cubin', 'encode_control'),
    'patch_words': ('cubin', 'patch_words'),
    'disasm_by_idx': ('analyze', 'disasm_by_idx'),
    'strip_pred': ('analyze', 'strip_pred'),
    'ENGINE_MODES': ('sched', 'ENGINE_MODES'),
    'DEFAULT_SCHED_MODE': ('sched', 'DEFAULT_SCHED_MODE'),
    'load_scheduler': ('sched', 'load_scheduler'),
    'parse_sched_mode': ('sched', 'parse_mode'),
    'stall_on_path': ('sched', 'stall_on_path'),
    'verdict_verified': ('verdict', 'verified'),
    'verdict_sha256': ('verdict', 'sha256'),
    'cli_main': ('cli', 'command_line'),
    'add_edit_args': ('edit_cli', 'add_edit_args'),
    'edit_text': ('edit_cli', 'edit_text'),
    'edit_control': ('edit_cli', 'edit_control'),
    'oracle_gate': ('edit_cli', 'oracle_gate'),
    'read_cubin_file': ('edit_cli', 'read_file'),
    'edit_insert': ('resize', 'edit_insert'),
    'edit_delete': ('resize', 'edit_delete'),
    'emit_msg': ('session', 'emit'),
    'refuse_msg': ('session', 'refuse'),
    'note_error': ('session', 'note_error'),
    'stdout_to_stderr': ('session', 'stdout_to_stderr'),
    'emit_json': ('common', 'emit_json'),
}


def sass_service():
    """Return the lazy-loaded payload service module used by ``kbox mcp`` SASS tools."""
    from kerneltools.sassedit import service as _service
    return _service

def gate_ran() -> bool:
    """Whether an oracle gate can have run in this process: the gate imports ctrl_delta, so it is loaded
    once one has. A reader that renders only from cubins a gate accepted asks this first, and imports
    nothing when it says no."""
    return "kerneltools.sassedit.ctrl_delta" in sys.modules


def schema_path_for(sm: int, root=None) -> Path:
    """The schema file the edit verbs use for SM ``sm`` under ``root``; SystemExit names a missing
    ``schemas/sm_<N>[a]/``."""
    from kerneltools.sassedit import tools as _tools
    with _session.material(int(sm)):
        return _tools._active_schema(Path(root) if root is not None
                                     else _tools.locate_nv_root(require_freeform=False))


def decode_words(words, sm: int) -> list:
    """Decode 128-bit words with the schema of SM ``sm`` (this call only)."""
    from kerneltools.sassedit import text as _text
    with _session.material(int(sm)):
        return _text._decode_words(words)


def sched_texts(words, sm: int) -> list:
    """``decode_words`` with PC-relative targets absolute (row ``i`` at ``16 * i``): the texts scheduler
    records quote."""
    from kerneltools.sassedit import text as _text
    with _session.material(int(sm)):
        return _text._sched_texts(words)


def name_hidden_pairs(texts, words, arch) -> list:
    """``texts`` (nvdisasm's, of ``words``) as the scheduler must read them on sm_80/86/87/89: each
    global-memory row names the descriptor pair its word reads (``hidden_desc.name_pairs``), which
    ``sched_texts`` does for words it decodes; ValueError there without one word per text. Other
    arches get ``texts`` back, words or none."""
    from kerneltools.sassedit import hidden_desc as _hidden_desc
    return _hidden_desc.name_pairs(list(texts), None if words is None else [int(w) for w in words], arch)


# public constants, read on first use so importing the API stays cheap
def unsafe_grant(holder: str):
    """The capability ``run(argv, unsafe_measured=...)`` takes; ``holder`` names the path carrying the
    below_contract label."""
    from kerneltools.sassedit import sched as _sched
    return _sched.unsafe_grant(holder)


# with __all__, the names scripts/api_check.py lets another unit use
PUBLIC_LAZY = ("CTRL_MODES", "CTRL_NAMES", "KNOWN_ARCHES")


def __getattr__(name: str):
    if name in _PUBLIC_BINDINGS:
        import importlib
        module, member = _PUBLIC_BINDINGS[name]
        # relative to this package, so the names follow it wherever it is installed
        return getattr(importlib.import_module("." + module, __package__), member)
    if name in PUBLIC_LAZY:
        from kerneltools.sassedit import common as _common, cubin as _cubin
        from kerneltools.sassedit import analyze as _analyze
        return {"CTRL_MODES": _common.CTRL_MODES, "CTRL_NAMES": _cubin.CTRL_NAMES,
                "KNOWN_ARCHES": _analyze.KNOWN_ARCHES}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
