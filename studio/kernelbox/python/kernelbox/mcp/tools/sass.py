"""SASS editing tools, payload in and out over kerneltools.sassedit.service. Its
imports stay lazy: a deploy may lack nvdisasm, cuda-edit or the assembler."""
import asyncio
import concurrent.futures
import contextlib
import importlib
import threading
import time
from typing import Annotated

from pydantic import Field

from kernelbox import release_package
from kernelbox.mcp import auth
from kernelbox.mcp import limits
from kernelbox.mcp import slot
from kernelbox.mcp import validate
from kernelbox.mcp.tools.registry import call_started, tool


_CUBIN = Field(description="the cubin, base64 (one ELF file)")
_KERNEL = Field(description="kernel name; default: the cubin's only kernel")
_ARCH_OF_CUBIN = Field(description=(
    "sm_120a | sm_100a | sm_103a; default: the cubin's own (ELF header). An arch "
    "that disagrees with the cubin is refused"))
_PRIORITY = Field(description=(
    "Ignored: this tool runs no GPU work; accepted so every tool takes the "
    "same arguments. Leave it absent or pass background, llm, low or defer; "
    "any other value is refused"))
_SPAN = ("control span {S<stall> [Y] W<sb|-> R<sb|-> B<sb,..|->}, the text-edit / "
         "inline-SASS spelling: Y = the warp may yield (raw yield bit 0)")
_SCHED = ("a scheduling preset for this edit (nvidia_mimicry, conservative, conservative_edits, exact, "
          "hardware, nvidia_mimicry+rows; old names work); default: the server's sched_default "
          "setting, else nvidia_mimicry. The reply's sched says what ran and where it came "
          "from")


def _sched_default(st):
    """The server's global preset as kerneltools takes it, (spelling, via), or None when unset."""
    value = st.settings.sched_default
    return (value, "mcp setting") if value else None


def _svc():
    from kerneltools import sassedit as _se_api
    return _se_api.sass_service()


#: How long a SASS tool waits for the SASS tools' import (_sass_tools_imported), counted from the
#: import's start (s): then it answers at once that the SASS tools are still loading, as a status
#: answers that it is warming up.
SASS_IMPORT_WAIT_S = 20.0


async def _sass_tools_imported(st) -> None:
    """The SASS tools' import (kerneltools.sassedit.service), made on a thread of its own and kept
    on ``st.sass_import`` as (its Future, whose result is the import's failure or None, its start,
    the event loop's view of it). Every SASS tool awaits it on the event loop, as its prepare step
    (registry.tool), before it takes one of the loop's worker threads. While another thread is
    inside that import, as the status warm-up is at start, a tool on a worker waited on the
    import's lock: two lookups then held both workers of a small loop, and a run's GPU call waited
    for one. An import that failed counts as not made: the next tool starts another, one at a time,
    and a tool whose import failed answers so without taking a worker, where it retried the import
    on one."""
    held = st.sass_import
    if held is None or (held[0].done() and held[0].result() is not None):
        done = concurrent.futures.Future()
        threading.Thread(target=_import_sass_tools, args=(done,), name="kbox-sass-import",
                         daemon=True).start()
        st.sass_import = (done, time.monotonic(), None)
    done, started, seen = st.sass_import
    if not done.done():
        loop = asyncio.get_running_loop()
        if seen is None or seen.get_loop() is not loop:
            seen = asyncio.wrap_future(done, loop=loop)
            st.sass_import = (done, started, seen)
        left = SASS_IMPORT_WAIT_S - (time.monotonic() - started)
        if left > 0:
            # shielded: a caller that goes away leaves the import to the others
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(seen), left)
        if not done.done():
            raise RuntimeError("the SASS tools are still loading on this server "
                               f"({time.monotonic() - started:.0f} s so far); ask again later")
    failure = done.result()
    if failure is not None:
        raise RuntimeError("the SASS tools did not load on this server: "
                           + f"{type(failure).__name__}: {failure}"[:600])


def _import_sass_tools(done: concurrent.futures.Future) -> None:
    try:
        # The package first: an import of the service alone does not wait for the package while
        # another thread (the status warm-up at start) is still importing it, and looks for the
        # service in the half-made package, which can fail where the warm-up's import succeeds.
        importlib.import_module("kerneltools.sassedit").sass_service()
    except BaseException as exc:  # noqa: BLE001 - every SASS tool answers with it, and the next retries
        done.set_result(exc)
    else:
        done.set_result(None)


def _scoped(st, work):
    """``work``, run for a person token (ephemeral_stores.records_nothing)
    inside a serve scope with no owner, as KernelScope's workflow workers run unowned work. Its
    verdict store is then a temporary directory that ends with the call
    (rsi_core.serve_mode.session_memo_dir), so an edit neither records into the shared
    $KBOX_VERDICT_STORE nor reads what others recorded there. Elsewhere ``work`` as it is, with
    the shared store and the warm editor session."""
    from kernelbox.mcp import ephemeral_stores
    if not ephemeral_stores.records_nothing(st):
        return work

    def scoped():
        from rsi_core import serve_mode
        with serve_mode.local_memo_scope(None), serve_mode.batch_memo():
            return work()
    return scoped


class _SlotTaken(BaseException):
    """_EditTurn's word that another edit has the slot. A BaseException, so that no handler on its
    way out of the edit service takes it for the edit's own failure."""


class _EditTurn:
    """The lock the SASS edit service holds around its engine (``with lock:``), as the one SASS
    edit slot (ServerState.sass_edit_slot): it takes the slot without waiting, and raises
    _SlotTaken when another edit has it."""

    def __init__(self, edit_slot: slot.Slot):
        self.edit_slot = edit_slot

    def __enter__(self):
        if not self.edit_slot.take():
            raise _SlotTaken()

    def __exit__(self, *exc_info):
        self.edit_slot.give_back()


async def _one_edit_at_a_time(st, edit):
    """``edit(lock)``, a call into the SASS edit service, on one of the loop's worker threads at
    this call's turn for the one SASS edit slot -> its answer. The engine keeps process state, so
    edits run one at a time; the call waits for its turn on the event loop, since one that waited
    on a worker for the slot's lock held that worker from every run's GPU call. A person may keep
    slot.PERSON_MOST_WAITING edits waiting."""
    edit_slot = st.sass_edit_slot
    turn = _EditTurn(edit_slot)

    def attempt():
        try:
            return _scoped(st, lambda: edit(turn))()
        except _SlotTaken:
            return slot.TAKEN
    # a person is a person-tier token's sub-client, one of the many people it serves
    person = auth._client_key() if auth._is_person() else None
    return await edit_slot.run(attempt, gone=lambda: False, person=person)


#: How long a SASS read waits for a place, counted from the call's start (s). A SASS tool has no
#: time limit of its own, so the wait ends here, or at the server's call time limit
#: (KBOX_MCP_TIMEOUT) when that is shorter.
SASS_READ_WAIT_S = 60.0


async def _one_read_of_several(st, read):
    """``read()``, a read-only call into the SASS service, on one of the loop's worker threads at
    this call's turn for one of the server's places for SASS reads (ServerState.sass_reads) -> its
    answer. The call waits for its place on the event loop, in line, as an edit waits for its slot.
    A caller (its rate-limit key) may use every place while no other caller short of its half
    waits, and once one does, the next free place goes to the first caller in line short of its
    half (slot.Places), so a read that finds every place taken waits for one to end. A call is
    refused busy when its caller already keeps as many reads waiting as there are places, or when
    its wait runs out, and its rate-limit token then goes back. The place is taken on the worker
    thread, so a call cancelled before its thread starts holds none."""
    places = st.sass_reads          # read once: the place goes back to the places it came from
    wait_s = min(SASS_READ_WAIT_S, float(st.settings.timeout))
    try:
        out = await places.run(read, key=auth._client_key(), until=call_started() + wait_s)
        if out is slot.NONE_FREE:
            raise slot.Busy(f"busy: every place for a SASS read on this KernelBox stayed taken "
                            f"for the {wait_s:g} s a read waits for one; send this one again in a "
                            "minute")
    except slot.Busy:
        limits._refund_sass_rate_limit(st)
        raise
    return out


def _decode_one_cubin_b64(cubin_b64: str) -> bytes:
    return _svc().decode_cubin_b64(cubin_b64, validate._MAX_CUBIN_BYTES)


def _shipped_cubin(cubin_b64: str) -> bytes:
    """The decoded cubin, refused (ValueError) when this deploy's package does not ship its arch:
    the fast package edits only its five."""
    from kerneltools.gpu_arch import elf_arch
    data = _decode_one_cubin_b64(cubin_b64)
    release_package.require_shipped(elf_arch(data))
    return data


# The lookup runs on a worker: its first call loads the SASS tools' timing data (4 s with cuda-edit
# on a busy box), once _sass_tools_imported has awaited their import. With no arch, the call waits
# for the GPU's driver probe on the event loop first (probe_when) and then reads the served GPU's
# arch there, where the read never probes: on a worker it started or joined a fresh probe when a
# cached failure of the driver's had expired meanwhile, with the worker held.
@tool(name="sass_lookup", structured_output=True, prepare=_sass_tools_imported,
      probe_when=lambda arguments: arguments.get("arch") is None)
async def sass_lookup_tool(
        opcode: Annotated[str, Field(description=(
            "a SASS mnemonic or one instruction line, e.g. 'MUFU.EX2' or "
            "'FFMA R4, R5, R6, R7'; a guard predicate is ignored"))],
        arch: Annotated[str | None, Field(description=(
            "sm_120a | sm_100a | sm_103a; default: the served GPU's arch "
            "when it has tables, else sm_100a"))] = None,
        priority: Annotated[str | None, _PRIORITY] = None,
        include_skim: Annotated[bool, Field(description=(
            "when true, attach isa_skim metadata (family, formula, valid modifiers, "
            "operand forms, sample syntax)"))] = False,
) -> dict[str, object]:
    """Pipe / throughput-stall / latency-safe-stall data for one SASS
    opcode (no cubin needed), NVIDIA's contract first. `timing`
    (kbox-timing@1) is the timing law's record: per dependency row,
    `spacing` is NVIDIA's contract (the answer; `contract` names its law
    path and read count), `observed` the silicon value, which below the
    contract is a lower bound for an opt-in unsafe mode only, and `floor`
    their max. safe_stall_source says whose number safe_stall is (contract,
    law, law+tables, tables); `fallback` marks an answer from kbox's older
    measured tables, used where the law has no contract.
    safe_stall is null when no stall is safe: safe_stall_basis 'scoreboard'
    (a variable-latency producer: wait on its write scoreboard), 'no-data',
    'contract-unknown' (observed, no NVIDIA contract: no safety claim) or
    'fixed-over-15' (a sm_120a warp MMA: mma_result_cycles, e.g. HMMA F32
    28/28, chain 29). See kbox_help('sass_edit')."""
    validate._priority_arg(priority)
    if arch is None:
        arch = _served_default_sass_arch()
    import re as _re
    s = str(opcode or "").strip()
    s = _re.sub(r"^(?:\[\s*(?:NEW|\d+|0x[0-9a-fA-F]+)\s*\]\s*|/\*[^*]*\*/\s*)+", "", s)
    s = _re.sub(r"^\{[^{}]*\}\s*", "", s)
    s = _re.sub(r"^@!?(?:U?P[0-6T]|U?VP\w+)\s+", "", s)
    s = s.rstrip(";").strip()
    s = _re.sub(r"\s+\{!?(?:[SYWRB](?:\d+(?:,\d+)*|-)?\s*)+\}$", "", s, flags=_re.IGNORECASE).strip()
    tok = s.split()[0] if s else ""
    lookup_op = s if s else opcode
    out = await asyncio.to_thread(_svc().lookup, lookup_op, arch)
    if include_skim and isinstance(out, dict):
        try:
            from kerneltools import guides as _guides
            root = tok.split(".", 1)[0].upper()
            if root:
                sk = _guides.isa_skim_query(op=root, arch=arch)
                det = sk.get("detail") or {}
                out["isa_skim"] = {
                    "op": sk.get("op"),
                    "family": sk.get("family"),
                    "desc": sk.get("desc"),
                    "formula": sk.get("formula"),
                    "present": sk.get("present"),
                    "mods": (det.get("mods") or [])[:24],
                    "forms": (det.get("forms") or [])[:6],
                    "sample": det.get("sample"),
                }
        except Exception:  # noqa: BLE001
            pass
    return out


def _served_default_sass_arch() -> str:
    """The served default GPU's arch when it has tables, else sm_100a."""
    from kerneltools import sassedit as _se_api
    try:
        from kernelbox.served_catalog import served_catalog
        cat = served_catalog(admin=auth._is_admin())
        arch = next((g["sm_arch"] for g in cat["gpus"]
                     if g["gpu_type"] == cat["default_gpu_type"]), None)
    except Exception:                                     # noqa: BLE001
        arch = None
    return arch if arch in _se_api.KNOWN_ARCHES else "sm_100a"


@tool(name="sass_analyze", structured_output=True, prepare=_sass_tools_imported)
async def sass_analyze_tool(
        st,
        cubin_b64: Annotated[str, _CUBIN],
        kernel: Annotated[str | None, _KERNEL] = None,
        arch: Annotated[str | None, _ARCH_OF_CUBIN] = None,
        max_rows: Annotated[int, Field(description=(
            "rows returned, 1-4096 (values outside are clamped); `truncated` "
            "says when rows were cut"))] = 512,
        priority: Annotated[str | None, _PRIORITY] = None,
) -> dict[str, object]:
    """Disassemble a cubin (base64) WITH each row's control span
    ({S13 Y W- R- B1}: Y = the warp may yield), latency-safe stalls,
    unsafe-dependency hazards from the scheduler of record's verify (the
    check the edit gate runs) and, on sm_120, the LDGSTS fill rule (each
    with its fix `line`; null plus hazards_error when it cannot run here),
    and predicate-channel advisories. table_hazards are hints against
    contract-first floors (NVIDIA's contract, never a silicon value below
    it). Read-only. Needs nvdisasm on the server — branch on
    server_status.capabilities.sass_analyze. See kbox_help('sass_edit')."""
    validate._priority_arg(priority)
    limits._check_sass_rate_limit(st)
    return await _one_read_of_several(
        st, lambda: _svc().analyze(_decode_one_cubin_b64(cubin_b64), kernel, arch, max_rows))


@tool(name="sass_reschedule", structured_output=True, prepare=_sass_tools_imported)
async def sass_reschedule_tool(
        st,
        cubin_b64: Annotated[str, _CUBIN],
        arch: Annotated[str | None, _ARCH_OF_CUBIN] = None,
        kernel: Annotated[str | None, _KERNEL] = None,
        rename: Annotated[bool, Field(description=(
            "rename short-lived registers into a pool opened by raising the "
            "register count (needs server_status.capabilities."
            "sass_reschedule_rename); false = reorder and stalls only"))] = True,
        regcount: Annotated[int | None, Field(description=(
            "most registers a rename may raise the declared count to; usable "
            "registers stop at regcount-3. Default: the most that keeps the "
            "kernel's warps per SM, as the CLI and the web view do"))] = None,
        max_threads: Annotated[int | None, Field(description=(
            "largest blockDim the kernel launches with: caps regcount at "
            "65536 // max_threads"))] = None,
        region: Annotated[list[int] | None, Field(description=(
            "[lo, hi] instruction indices, hi inclusive; default: every "
            "schedulable straight-line run of the kernel, in one plan"))] = None,
        force: Annotated[bool, Field(description=(
            "apply even when the model makespan does not beat the "
            "original"))] = False,
        priority: Annotated[str | None, _PRIORITY] = None,
        sched: Annotated[str | None, Field(description=(
            "Choose nvidia_mimicry, conservative, conservative_edits, exact or hardware. "
            "Old names work. The server's sched_default applies when omitted. Hardware needs the "
            "whole kernel and can go below NVIDIA's spacing. The reply and verdict store label "
            "its output below_contract."))] = None,
) -> dict[str, object]:
    """Rename+reschedule a cubin's straight-line runs (base64 in → patched
    base64 out) with silicon-measured latency tables. Honest no-op
    (applied=false) when ptxas is already optimal. Register renaming needs
    the assembler backend — branch on
    server_status.capabilities.sass_reschedule_rename. ALWAYS A/B-validate
    the returned cubin bit-exact on hardware. See kbox_help('sass_edit')."""
    validate._priority_arg(priority)
    limits._check_sass_rate_limit(st)
    return await _one_read_of_several(st, _scoped(
        st, lambda: _svc().reschedule(_decode_one_cubin_b64(cubin_b64), kernel, arch,
                                      rename, regcount, max_threads, region, force,
                                      sched=sched, sched_default=_sched_default(st))))


@tool(name="sass_resize", structured_output=True, prepare=_sass_tools_imported)
async def sass_resize_tool(
        st,
        cubin_b64: Annotated[str, _CUBIN],
        kernel: Annotated[str | None, _KERNEL] = None,
        insert_at: Annotated[int | None, Field(description=(
            "insert BEFORE this 0-based instruction index (the instruction "
            "count appends); exclusive with delete_at"))] = None,
        sass: Annotated[list[str] | str | None, Field(description=(
            "the SASS to insert: one line or a list, e.g. 'NOP' or "
            "['NOP', 'NANOSLEEP 0x40']"))] = None,
        delete_at: Annotated[int | None, Field(description=(
            "delete this 0-based instruction index; exclusive with "
            "insert_at"))] = None,
        expect: Annotated[str | None, Field(description=(
            "guard: the instruction at the index must contain this text, "
            "else refuse"))] = None,
        span: Annotated[str | None, Field(description=(
            "pin the inserted rows' control word with a " + _SPAN + ", e.g. "
            "'{S4 W1}'. S is required; omitted W/R/B mean none; S0 and "
            "S12-15 need Y. Without span or the raw fields, the scheduler "
            "of record fills the words. Exclusive with stall/yield_flag/"
            "wr_barrier/rd_barrier/wait_mask"))] = None,
        stall: Annotated[int | None, Field(description=(
            "raw stall 0-15; pins the inserted rows (prefer span)"))] = None,
        yield_flag: Annotated[int | None, Field(description=(
            "DEPRECATED, use span. The RAW yield bit: 1 = keep issuing "
            "(a span without Y), 0 = the warp may yield (a span's Y). Alone "
            "it does not pin the rows"))] = None,
        wr_barrier: Annotated[int | None, Field(description=(
            "raw write scoreboard the rows set, 0-5 (7 = none); pins them "
            "(prefer span)"))] = None,
        rd_barrier: Annotated[int | None, Field(description=(
            "raw read scoreboard the rows set, 0-5 (7 = none); pins them "
            "(prefer span)"))] = None,
        wait_mask: Annotated[int | None, Field(description=(
            "raw 6-bit wait mask, bit k = wait on scoreboard k; pins the "
            "rows (prefer span)"))] = None,
        allow_hazard: Annotated[bool, Field(description=(
            "pinned rows only: return the cubin even when the scheduler of "
            "record finds a dependency their control words leave short or "
            "uncovered, with the findings in `hazards`. Default false: "
            "refuse, naming the rows, register, spacing and fix. Any "
            "insert or delete on sm_120: the same for an edit that lets a "
            "shared-memory store reach an LDGSTS with no @!PT LDS RZ, [RZ] "
            "row between them. Any edit whose hazard check is incomplete "
            "(the walk of the words' own scoreboard waits stopped at its "
            "visit cap, X3 cfg-truncated) refuses too; allow_hazard=true "
            "returns it with the reason in `hazards_unchecked`"))] = False,
        priority: Annotated[str | None, _PRIORITY] = None,
        sched: Annotated[str | None, Field(description=(
            _SCHED + "; insert_at only. A lowering (hardware, nvidia_mimicry+rows) goes "
            "below NVIDIA's own spacing: the reply's sched.label and verdict say "
            "below_contract, never verified"))] = None,
) -> dict[str, object]:
    """Length-changing SASS edit on a cubin (base64 in → patched base64 out):
    insert SASS line(s) before instruction index insert_at, or delete
    instruction delete_at. Branches are auto-retargeted, the kernel
    reassembled whole, and inserted rows get control words from the
    sass_sched scheduler-of-record (a control span, e.g. span='{S4 W1}',
    pins them instead; the scheduler then checks the pinned words and
    refuses a hazard unless allow_hazard). `verdict` is the verdict
    store's word on the returned bytes (keyed by their sha256): this
    call records them `verified` only when the apply's oracle gate and
    redump passed and nvidia_mimicry's fill judged the edit from verified
    words; an unverified reply says `why`. Deletes and pinned
    inserts branch on server_status.capabilities.sass_resize; default
    flagless inserts also need .sass_resize_sched. See kbox_help('sass_edit')."""
    validate._priority_arg(priority)
    limits._check_sass_rate_limit(st)
    return await _one_edit_at_a_time(st, lambda lock: _svc().resize(
        _shipped_cubin(cubin_b64), kernel, insert_at, sass, delete_at, expect, stall,
        yield_flag, wr_barrier, rd_barrier, wait_mask, lock=lock, span=span,
        allow_hazard=allow_hazard, sched=sched, sched_default=_sched_default(st)))


@tool(name="sass_textedit", structured_output=True, prepare=_sass_tools_imported)
async def sass_textedit_tool(
        st,
        cubin_b64: Annotated[str, _CUBIN],
        kernel: Annotated[str | None, _KERNEL] = None,
        dump_only: Annotated[bool, Field(description=(
            "return the kernel's editable SASS text ([0xPC] rows; a '# base_sha256:' "
            "line names the cubin) and change nothing"))] = False,
        ctrl: Annotated[bool, Field(description=(
            "dump_only: print each row's control span"))] = False,
        text: Annotated[str | None, Field(description=(
            "the whole edited text: keep, change, reorder or delete [0xPC] rows, add "
            "[NEW] rows. Rows may name virtual registers (V0, E0, O0, D0 and D0.y, "
            "Q0 to Q0.w, X0 to X0.7, UV0, UD0, UQ0, UX0, VP0, UVP0), '.vreg acc V' "
            "names and '.set' / '.repeat' with R{expr}; they get physical registers "
            "first"))] = None,
        vsass: Annotated[dict | None, Field(description=(
            "virtual-register options {on_pressure, precise, dry_run}: on_pressure "
            "strict (default: refuse, never move existing code), grow (raise the "
            "register count), fail, rename (move an existing register, rows listed); "
            "precise false uses never-referenced registers only; dry_run returns the "
            "allocated text and writes nothing; block_threads is taken and unused "
            "here"))] = None,
        ctrl_mode: Annotated[str, Field(description=(
            "auto (spans ignored; the scheduler fills new and changed rows), pins (a "
            "changed or !-marked span pins its row), manual (every row as written)"))] = "auto",
        check_only: Annotated[bool, Field(description=(
            "the scheduler of record's per-row verdicts and a verdict (ok, refuse, "
            "unavailable) from a full trial apply, so a check takes about as long as an "
            "apply; return no cubin"))] = False,
        allow_hazard: Annotated[bool, Field(description=(
            "pinned rows only: return the cubin with the findings in `hazards` "
            "instead of refusing"))] = False,
        sched: Annotated[str | None, Field(description=_SCHED)] = None,
        priority: Annotated[str | None, _PRIORITY] = None,
        force_words: Annotated[bool, Field(strict=True, description=(
            "Experimental apply. Keep the original [0xPC] slots and labels. Write controls as given "
            "or a whole instruction as RAW=0x and 32 hex digits. Return unverified bytes and findings. "
            "The kernel may hang or compute wrong results."))] = False,
) -> dict[str, object]:
    """Whole-function SASS text edit of a cubin (base64 in, patched base64
    out): dump_only gives the editable text, then send it back edited with
    its '# base_sha256:' line. Virtual registers (V0, D0, Q0, UV0, VP0,
    .vreg names, .repeat) get physical registers first, as KernelScope's
    sass_textedit assigns them; new
    and changed rows get control words from the sass_sched scheduler of
    record, branches are retargeted, and the result passes the nvdisasm
    oracle gate or the call refuses. With force_words, checks are advisory and
    controls stay as written. Every reply has ok. A refusal of the
    edit answers {ok: false, stage ('vsass', 'check', 'apply' or
    'oracle'), error}, with `line` for a vsass one and `vsass` (the
    registers chosen) after one; a bad request (no stamp, a stale stamp,
    a bad option) is a tool error. On apply, `verdict` is the verdict
    store's word on the returned bytes. Branch on
    server_status.capabilities.sass_textedit. See kbox_help('sass_edit')."""
    validate._priority_arg(priority)
    limits._check_sass_rate_limit(st)
    return await _one_edit_at_a_time(st, lambda lock: _svc().textedit(
        _shipped_cubin(cubin_b64), text, kernel=kernel, dump_only=dump_only, ctrl=ctrl,
        ctrl_mode=ctrl_mode, check_only=check_only, vsass=vsass, allow_hazard=allow_hazard,
        lock=lock, sched=sched, sched_default=_sched_default(st), force_words=force_words))


def _sass_capabilities() -> dict[str, bool]:
    return _svc().capabilities()
