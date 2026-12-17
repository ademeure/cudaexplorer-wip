"""Constants, text patterns and the phase timer every sassedit module shares."""
from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path
from rsi_core import ctrl as _ctrl
from rsi_core import spans as _spans
from rsi_core import sass_text as _sass_text


# the library's workflow script, whose bytes and checkout the provenance and identity records
# describe, in a library-only process and a KernelBox one alike; a project guide names the entry
# that the process's verbs came with (sass_verbs.workflow_script: KernelBox lends its own)
WORKFLOW_SCRIPT = Path(__file__).resolve().parents[1] / "sass_workflow.py"
# the flat entry modules beside the package, which run its command lines (KernelBox's ab_bench
# re-exports kernelbox.sass_ab, the GPU A/B, which is not part of the editor)
FAMILY_SHIMS = ("sass_workflow.py", "sass_edit_cli.py")

# stall|yield|wbar|rbar|wait (no reuse), in a full 128-bit word
CONTROL_MASK = _ctrl.SCHED_MASK
NOP_WORD = int("000fc000038000000000000000007918", 16)
# nvdisasm --binary SM target for raw-stream decode; QRC_SM overrides it
DEFAULT_SM = os.environ.get("QRC_SM", "SM120")
LABEL_RE = re.compile(r"^[A-Za-z_.$][A-Za-z0-9_.$]*:$")
# branch-class PC-relative rows (BRA, CALL.REL, BSSY, WARPSYNC.COLLECTIVE): the trailing literal is a
# displacement in the decoder's text and an absolute pc in nvdisasm's (rsi_core.sass_text, the one copy)
PCREL_RE = _sass_text.PCREL_RE
# JMP's literal is an absolute function PC in both the assembler and nvdisasm.
JMP_ABS_RE = re.compile(
    r"^(?P<head>\s*(?:@\S+\s+)?JMP\s+)"
    r"(?P<target>0x[0-9a-fA-F]+|\d+)(?P<tail>\s*;?\s*)$"
)
BSSY_RE = re.compile(r"^\s*BSSY(?:\.[A-Z0-9]+)*\s+")
# `LEPC Rn, <target>`: the return address of a system-routine call (`LEPC R20, <return row>` then
# `CALL.ABS.NOINC Rm`). Its literal is pc-relative like a branch's but names no control edge, so it
# stays out of PCREL_RE
LEPC_RE = re.compile(
    r"^(?P<head>\s*(?:@\S+\s+)?LEPC\s+(?P<reg>R\d+),\s*)"
    r"(?P<target>-?0x[0-9a-fA-F]+|-?\d+)(?P<tail>\s*;?\s*)$"
)
# a call to a system routine: the address in a register pair, the return address from an LEPC
CALL_ABS_RE = re.compile(r"^\s*CALL\.ABS\.NOINC\s+R\d+\s*;?\s*$")
RET_REL_RE = re.compile(r"^\s*(?:@\S+\s+)?RET\.REL(?:\.[A-Z0-9]+)*\s+")
# every CALL flavour leaves a baked return address in a register (_retarget_branch_words)
CALL_RE = re.compile(r"^\s*(?:@\S+\s+)?CALL(?:\.[A-Z0-9]+)*\s+")
RET_REL_TARGET_RE = re.compile(
    r"^(?P<head>\s*(?:@\S+\s+)?RET\.REL(?:\.[A-Z0-9]+)*\s+.*\s)"
    r"(?P<target>-?0x[0-9a-fA-F]+|-?\d+)"
    r"(?P<tail>\s*;?\s*)$"
)
RET_REL_LABEL_RE = re.compile(
    r"^(?P<head>\s*(?:@\S+\s+)?RET\.REL(?:\.[A-Z0-9]+)*\s+.*\s)"
    r"(?P<target>-?0x[0-9a-fA-F]+|-?\d+|[A-Za-z_.$][A-Za-z0-9_.$]*)"
    r"(?P<tail>\s*;?\s*)$"
)
NVDISASM_PC_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s*(.*?)\s*(?://.*)?$")
# nvdisasm's inline annotation (`(*"SpillRefill"*)`, `(*"BRANCH_TARGETS ..."*)`): never instruction text
NVDISASM_ANNOT_RE = re.compile(r'\(\*"[^"]*"\*\)')


def sass_key(sass: str) -> str:
    """Ignore alignment and trailing semicolons. A space before a comma still counts."""
    return _sass_text.squash_ws(sass, commas=False)


def same_sass(left: str, right: str) -> bool:
    return left == right or sass_key(left) == sass_key(right)


def _pc_row_text(m) -> str:
    return " ".join(NVDISASM_ANNOT_RE.sub(" ", m.group(2)).split())
RET_REL_SOLVER_IMM_BITS = 59
RET_REL_SOLVER_TARGET_BIAS = 0x400
# the row that bakes a CALL's return address (`MOV R6, 0x3b0`, the return point's function-relative
# pc); the callee returns through `RET.REL R6`
BAKED_RET_RE = re.compile(
    r"^(?P<head>\s*(?:@\S+\s+)?(?:MOV|IMAD\.MOV\.U32)\s+(?P<reg>R\d+),\s*(?:RZ,\s*RZ,\s*)?)"
    r"(?P<imm>0x[0-9a-fA-F]+|\d+)(?P<tail>\s*;?\s*)$"
)
RET_REL_REG_RE = re.compile(r"^\s*(?:@\S+\s+)?RET\.REL(?:\.[A-Z0-9]+)*\s+(?P<reg>R\d+)\b")
BAKED_RET_SCAN_ROWS = 64


def syscall_call_row(rows: list[str], origins: list[str], i: int, ret_pc: int | None) -> int | None:
    """The CALL whose return address the LEPC at ``i`` forms in ptxas's system-call shape, or None: an
    unguarded ``LEPC R20`` naming ``ret_pc`` and the first pristine, unguarded CALL.ABS.NOINC within
    BAKED_RET_SCAN_ROWS below it whose next row is ``ret_pc`` (``origins``: each row's pc, or "new").
    edits._syscall_return_call proves that pair; sched_check._lepc_change trusts its shape."""
    m = LEPC_RE.match(rows[i].strip())
    if ret_pc is None or m is None or m.group("reg") != "R20" or rows[i].strip().startswith("@"):
        return None
    return next((j for j in range(i + 1, min(len(rows), i + 1 + BAKED_RET_SCAN_ROWS))
                 if origins[j] != "new" and CALL_ABS_RE.match(rows[j]) and int(origins[j], 0) + 16 == ret_pc),
                None)
# one .hsass row: `[origin] {control span}? SASS ;`; ``sass`` never includes the span
HUMAN_INSN_RE = re.compile(
    r"^\s*\[(?P<origin>NEW|new|0x[0-9a-fA-F]+|\d+)\]\s*"
    r"(?:(?P<ctrl>\{[^{}]*\})\s*)?(?P<sass>.*?)\s*$"
)
# text-edit control-span modes: auto ignores spans (changed and new rows are scheduled), pins pins a
# row whose span changed or carries `!`, manual pins every row as written
CTRL_MODES = ("auto", "pins", "manual")
# row attr: a user-pinned control word the scheduler of record never frees. Like every marker below
# it is workflow state, never a cuda-edit offset-list attribute (_offset_attr_items strips it).
QRC_SCHED_PIN_ATTR = "PIN"
# row attr: a SCHED row whose stall & yield are pinned exact while barriers/waits remain scheduler-filled
QRC_SCHED_PIN_STALL_ATTR = "PIN_STALL"
# row attr: its mirror, a SCHED row whose write and read barriers and wait mask are pinned exact while the
# scheduler fills its stall & yield
QRC_SCHED_PIN_BAR_ATTR = "PIN_BAR"
SOURCE_META_KEYS = ("source_bin", "source_kernel", "source_cubin_dir", "source_len", "source_sha256")
MAP_RESOURCE_HEADERS = {"regcount", "shared", "frame"}
MAP_OFFSET_ATTR_CANONICAL = {
    "EXIT_INSTR_OFFSETS": "EXIT_INSTR_OFFSETS", "EXIT": "EXIT_INSTR_OFFSETS",
    "S2RCTAID_INSTR_OFFSETS": "S2RCTAID_INSTR_OFFSETS", "S2RCTAID": "S2RCTAID_INSTR_OFFSETS",
    "LD_CACHEMOD_INSTR_OFFSETS": "LD_CACHEMOD_INSTR_OFFSETS",
    "LD_CACHEMOD": "LD_CACHEMOD_INSTR_OFFSETS", "ATOM_SYS_INSTR_OFFSETS": "ATOM_SYS_INSTR_OFFSETS",
    "ATOM_SYS": "ATOM_SYS_INSTR_OFFSETS", "COOP_GROUP_INSTR_OFFSETS": "COOP_GROUP_INSTR_OFFSETS",
    "COOP_GROUP": "COOP_GROUP_INSTR_OFFSETS",
    "ATOMF16_EMUL_INSTR_OFFSETS": "ATOMF16_EMUL_INSTR_OFFSETS",
    "ATOMF16_EMUL": "ATOMF16_EMUL_INSTR_OFFSETS",
    "INT_WARP_WIDE_INSTR_OFFSETS": "INT_WARP_WIDE_INSTR_OFFSETS",
    "INT_WARP_WIDE": "INT_WARP_WIDE_INSTR_OFFSETS",
    "COROUTINE_RESUME_ID_OFFSETS": "COROUTINE_RESUME_ID_OFFSETS",
    "COROUTINE_RESUME": "COROUTINE_RESUME_ID_OFFSETS", "SYSCALL_OFFSETS": "SYSCALL_OFFSETS",
    "SYSCALL": "SYSCALL_OFFSETS", "JUMPTABLE_RELOCS": "JUMPTABLE_RELOCS",
}
PLAIN_OFFSET_LIST_ATTRS = tuple(sorted(set(MAP_OFFSET_ATTR_CANONICAL.values())))
# row attr: an origin=new row whose control word awaits the scheduler (no explicit control flags);
# apply-project fills and clears it
QRC_SCHED_PENDING_ATTR = "SCHED"
# row attr: a replace_region that dropped its seam waits, so a tier that regenerates barriers
# kernel-wide must derive them; apply-project refuses the unsound pairing by name
QRC_NOSEAM_ATTR = "NOSEAM"
# row attrs: a SCHED row's yield preference, applied where the encoding allows (YIELD0 on stall
# 2..11, YIELD1 on 1..11); a yield never shortens a spacing, so the schedule stays verified
QRC_YIELD_PREF_ATTRS = {"YIELD0": 0, "YIELD1": 1}
# row attr: a SCHED row whose .reuse flags apply-project sets itself once the row is filled (reuse_auto.add: the
# Rust cache model proposes each flag and reuse_cache's rule judges it). Inline SASS's auto_reuse block option
# writes it, and it is cleared with SCHED
QRC_REUSE_AUTO_ATTR = "REUSEAUTO"
# row attr: an inserted PC-relative branch's intended target, `BRTGT=<old_pc>`, or
# `BRTGT=@<delta>:<sha8>` for an inserted target (verify-only: any layout or fingerprint change refuses).
# Without it the raw displacement goes stale when rows shift; retarget-branches fails closed on
# unanchored branches.
QRC_BRANCH_TARGET_ATTR_PREFIX = "BRTGT="
# row attr: an origin=new row's source tag `SRC=<line>[:<file>]` (INLINE_SASS_CONTRACT.md §13), read by
# apply-project --line-map; it survives scheduling and the jsonl round trip
QRC_SRC_ATTR_PREFIX = "SRC="
# row attr: a raw word `RAW=<32 hex>` (INLINE_SASS_RAW.md) that ships exactly; apply-project refuses any
# change
QRC_RAW_ATTR_PREFIX = "RAW="
# row attr: `COPYOF=0x<origin>`, a row that copies that input row (ktime's dual copy); the pristine
# waiver checks each claim against the row it names
QRC_COPYOF_ATTR_PREFIX = "COPYOF="
WORKFLOW_LOCK_NAME = "qrc_workflow.json"
WORKSPACE_MANIFEST_NAME = "qrc_workspace.json"
WORKSPACE_IR_NAME = "qrc_workspace_ir.json"
PROJECT_STATUS_NAME = "qrc_project_status.json"
PROJECT_PLAN_NAME = "qrc_project_plan.json"
PROJECT_GUIDE_NAME = "qrc_project_README.md"
WORKSPACE_RECIPE_FORMAT = "qrc-sass-recipe-v1"
CUBIN_SET_MANIFEST_NAME = "qrc_cubin_set.json"
QRC_SASS_JSONL_FORMAT = "qrc-sass-jsonl-v4"
NVRT_JSONL_FORMAT = "nvrt1"
WORKSPACE_SASS_JSONL_EXT = ".sass.jsonl"
WORKSPACE_HUMAN_SASS_EXT = ".hsass"
UNDECODED_SASS = "<undecoded>"
QRC_INTERNAL_ALLOW_UNDECODED_META = "__qrc_allow_undecoded"
# the caches live on the current Session; only the bounds stay here. The per-word decode memo is
# keyed on the resolved schema (SASS_ISA_SCHEMA/ROOT can pick different schemas for one SM).
_DECODE_WORD_CACHE_MAX = 300_000


class _TimerPhase:
    def __init__(self, timer: "_PhaseTimer", name: str):
        self.timer = timer
        self.name = name
        self.start = 0.0

    def __enter__(self) -> None:
        self.start = time.perf_counter()
        return None

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.timer.add(self.name, time.perf_counter() - self.start)
        return None


class _Both:
    """Two phase contexts entered as one, the span outside the timer's phase."""

    __slots__ = ("outer", "inner")

    def __init__(self, outer, inner) -> None:
        self.outer, self.inner = outer, inner

    def __enter__(self) -> None:
        self.outer.__enter__()
        self.inner.__enter__()
        return None

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.inner.__exit__(exc_type, exc, tb)
        self.outer.__exit__(exc_type, exc, tb)
        return None


class _PhaseTimer:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.start = time.perf_counter()
        self.phases: list[dict[str, object]] = []

    def phase(self, name: str):
        # every phase is also a named span, so a host that records spans (KernelScope's op timings)
        # sees where a verb spent its time without the verb's own --timings
        mark = _spans.span("sassedit." + name)
        if not self.enabled:
            return mark
        return _Both(mark, _TimerPhase(self, name))

    def add(self, name: str, seconds: float) -> None:
        """A phase timed elsewhere, such as a step of another thread's work, as a row of its own."""
        if self.enabled:
            self.phases.append({"name": name, "seconds": round(seconds, 6)})

    def report(self) -> dict[str, object]:
        return {"total_seconds": round(time.perf_counter() - self.start, 6), "phases": self.phases}


def _timer_from_args(args: argparse.Namespace) -> _PhaseTimer:
    return _PhaseTimer(bool(getattr(args, "timings", False)))


def _attach_timings(report: dict[str, object], args: argparse.Namespace, timer: _PhaseTimer) -> None:
    if getattr(args, "timings", False):
        report["timings"] = timer.report()


def _print_timings(args: argparse.Namespace, timer: _PhaseTimer) -> None:
    if not getattr(args, "timings", False):
        return
    timings = timer.report()
    _session.note("timings", timings)
    phases = timings.get("phases", [])
    assert isinstance(phases, list)
    parts = [f"total={float(timings['total_seconds']):.3f}s"]
    for phase in phases:
        if not isinstance(phase, dict):
            continue
        parts.append(f"{phase['name']}={float(phase['seconds']):.3f}s")
    _session.emit("timings: " + "; ".join(parts))


# seconds a cuda-edit child may run: a hung cuda-edit must not hang the edit or a serve thread
CUDA_EDIT_TIMEOUT_S = 600


def refusal(kind: str, message: str) -> ValueError:
    """A ValueError callers classify without reading its words. ``kind`` names the refusal, for
    example ``sched``, ``oracle``, ``unchecked`` (a verify-applied that could not judge the bytes:
    the oracle gate's nvdisasm, or a file it reads, failed it), ``hazard`` (exit 1, first line the fix),
    ``truncated`` (an incomplete hazard check, exit 2) or a raw-word code (``raw_word_changed``,
    ``raw_word_needs_wait``, ``raw_seam_waits`` or ``raw_decode_disagrees``). A raw-word code
    also starts the message."""
    exc = ValueError(message)
    exc.kind = kind  # type: ignore[attr-defined]
    return exc


def refusal_exit(exc: BaseException) -> int:
    """A verb's exit status for refusal ``exc``: 2 for a check that could not complete (``truncated``),
    else 1."""
    return 2 if getattr(exc, "kind", None) == "truncated" else 1


def emit_json(obj, **dumps_kw) -> None:
    """Print a verb's JSON report and record it for an in-process caller, which reads the object."""
    import json
    _session.note_json(obj)
    _session.emit(json.dumps(obj, **dumps_kw))


class ToolCancelled(ValueError):
    """run_tool's cancel event was set: the tool was killed and reaped, and printed nothing."""


def run_tool(cmd: list, *, what: str, timeout: float = CUDA_EDIT_TIMEOUT_S, cancel=None):
    """Capture cuda-edit's output in order. The caller decides when to report a write.
    Raises ValueError when it cannot start or times out.
    ``cancel`` (a threading.Event, for a caller that may abandon the run: the oracle-gate prewarm)
    kills and reaps the tool once set, raising ToolCancelled; no apply passes it."""
    import subprocess
    _session.emit(end="", flush=True)
    try:
        if cancel is None:
            proc = subprocess.run(cmd, check=False, text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=timeout)
        else:
            proc = _run_cancellable(cmd, timeout, cancel, what)
    except subprocess.TimeoutExpired:
        raise ValueError(f"{what}: {cmd[0]} ran longer than {timeout:.0f} s; refusing the edit") from None
    except OSError as exc:
        raise ValueError(f"{what}: cannot run {cmd[0]}: {exc}") from None
    return proc


def _run_cancellable(cmd: list, timeout: float, cancel, what: str):
    """run_tool's run for a caller with a cancel event: a CompletedProcess as subprocess.run gives,
    the same TimeoutExpired past ``timeout``, and ToolCancelled once ``cancel`` is set, with the
    child killed and reaped first."""
    import subprocess
    import time
    if cancel.is_set():
        raise ToolCancelled(f"{what}: cancelled before {cmd[0]} ran")
    p = subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                out, _err = p.communicate(timeout=max(0.0, min(0.05, deadline - time.monotonic())))
                return subprocess.CompletedProcess(p.args, p.returncode, out, None)
            except subprocess.TimeoutExpired:
                if cancel.is_set():
                    p.kill()
                    p.communicate()
                    raise ToolCancelled(f"{what}: cancelled; {cmd[0]} killed") from None
                if time.monotonic() >= deadline:
                    p.kill()
                    p.communicate()
                    raise
    finally:
        if p.poll() is None:            # an exception of our own: the child never outlives it
            p.kill()
            p.wait()


# imported last: import cycles are harmless
from kerneltools.sassedit import session as _session  # noqa: E402
