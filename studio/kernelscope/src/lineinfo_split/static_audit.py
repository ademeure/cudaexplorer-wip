"""What a run's cubin holds that a GPU run would show only after it is paid for (``run {static_audit: true}``).

A kernel author wants to know before a run reaches a GPU what ptxas made of the kernel: its registers,
its local-memory rows (LDL and STL, by source line), jump tables (BRX, BRXU, JMX, JMXU), calls, whole-GPU
fences (MEMBAR.ALL.GPU), L1 invalidations (CCTL.IVALL) and a lower bound on the highest uniform
register it uses. This reads the cubin the run sends: the registers, register cap and arch from its own
bytes, and its rows with their source lines from one ``nvdisasm -g`` listing of the cubin
(``nvtools.nvdisasm_raw``, which the build's own listing usually answers with no new run): the rows of
that function and of every function it calls by name in a section of its own, each parsed alone from
that listing. No planner, probe or GPU, and it runs under a bound of its own (:func:`bound_s`, which
grows with the cubin's size), so an audit that would take longer is an ``error`` and never holds or
fails the run. It is advice: the run carries the block and never refuses for it. It never reports a
clean audit it did not do: a listing with nvdisasm's error lines, or a kernel with no rows or no
register count, is an ``error``. Reply shape: docs/HEADLESS.md "A static audit before a run".
"""
from __future__ import annotations

import hashlib
import re
import time
from typing import Iterable, Optional, Tuple

from rsi_core.arches import ur_max_index

from . import localmem, nvtools, operation_budget
from .inline_sass.matcher import function_regcounts
from .launch.gpu import cubin_arch
from .sasstext import base_opcode, strip_guard

#: rows listed per finding, and functions named; ``count`` and ``function_count`` say how many there are
ROWS_MAX = 20
#: characters kept of a listed row's SASS text
SASS_MAX = 80
#: the audit's own bound (:func:`bound_s`), the wait for an nvdisasm slot included: a held listing answers
#: in milliseconds and a fresh run over the largest sm_100a kernel the repo tracks took 0.7 s, and a
#: bigger cubin gets a share per MiB as nvdisasm's own bound does (nvtools_disasm.nvdisasm_timeout_s), up
#: to a cap far under a run's budget, so an audit past it is an ``error`` rather than a wait on the run's
#: whole budget, whose end would fail the run
BOUND_BASE_S = 5.0
BOUND_S_PER_MIB = 10.0
BOUND_MAX_S = 30.0
#: what the reply says of ``max_ur``
MAX_UR_NOTE = ("a lower bound read from operand text: UTMA coordinate blocks, LDCU.256, SYNCS.CAS.64, .S64 "
               "rows, a .64 base's UR offset, UTCHMMA's mask and UBLKCP.COUNTED's count read more")

#: each finding: the mnemonics it counts and the modifiers a row must carry to count
FINDINGS = (
    ("jump_tables", ("BRX", "BRXU", "JMX", "JMXU"), ()),
    ("calls", ("CALL", "CALLU"), ()),
    ("membar_all_gpu", ("MEMBAR",), ("ALL", "GPU")),
    ("cctl_ivall", ("CCTL",), ("IVALL",)),
)

#: a uniform register: inside ``desc[``, ``gdesc[`` or ``cx[`` (a 64-bit pair, as the repo's sass_rw rules
#: read them; ``idesc[`` and ``tmem[`` hold 32 bits), or with an operand width (``UR4.64``)
_UR = re.compile(r"(?:\b(g?desc|cx)\[)?\bUR(\d+)(\.64|\.128)?\b")
#: a CALL's named target, as nvdisasm prints it: CALL.REL.NOINC `(name)
_CALL_TARGET = re.compile(r"`\(([^)\s]+)\)")


def _at(file: Optional[str], line: Optional[int]) -> Optional[str]:
    return f"{file}:{line}" if file and line else None


def _address_span(root: str, mods: Tuple[str, ...], k: int) -> int:
    """The registers a uniform register in the row's ``k``-th bracketed operand covers. The sass_rw rules
    (core/tests/fixtures/row_rw_rows.json) read UBLKPF's address and UBLKCP's destination as a pair (a
    global address, or a shared one with its barrier's beside it), and UBLKCP's source too when it is
    global (``UBLKCP.S.G [UR6], [UR12]`` reads UR12 and UR13); any other address register is one."""
    if root == "UBLKPF" or (root == "UBLKCP" and (k == 0 or mods[1:2] == ("G",))):
        return 2
    return 1


def _ur_top(sass: str) -> Optional[int]:
    """The highest uniform register ``sass`` names, as its operand text shows it (a lower bound: the
    wider forms ``MAX_UR_NOTE`` names read more than this counts): a 64-bit operand covers UR n and n+1,
    a 128-bit one UR n to n+3. ``desc[URn]``, ``gdesc[URn]``, ``cx[URn]`` and ``URn.64`` are 64-bit; a
    data operand (outside brackets) takes the row's .64 or .128 width, and a .WIDE row widens only its
    destination and its C operand (``IMAD.WIDE R2, R0, UR62, R2`` reads UR62 alone); an address operand
    is :func:`_address_span`'s."""
    word, _, rest = strip_guard(sass).partition(" ")
    parts = word.rstrip(";").split(".")
    root, mods = parts[0], tuple(parts[1:])
    width = 4 if "128" in mods else 2 if ("64" in mods or "WIDE" in mods) else 1
    operands = rest.split(",")
    top, bracketed = None, 0
    for k, operand in enumerate(operands):
        own = width if "WIDE" not in mods or k in (0, len(operands) - 1) else 1
        address = _address_span(root, mods, bracketed) if "[" in operand else 1
        bracketed += "[" in operand
        for m in _UR.finditer(operand):
            if m.group(1) or m.group(3) == ".64":
                span = 2
            elif m.group(3) == ".128":
                span = 4
            elif operand.count("[", 0, m.start()) > operand.count("]", 0, m.start()):
                span = address
            else:
                span = own
            n = int(m.group(2)) + span - 1
            top = n if top is None else max(top, n)
    return top


def scan(rows: Iterable[Tuple[str, Optional[str], Optional[int], int]], arch: Optional[str]) -> dict:
    """The audit of rows ``(sass, file, line, addr)``: each finding's ``count`` and its first ``ROWS_MAX``
    ``rows`` ``{at, addr, sass}``, the local-memory rows by source line, and ``max_ur``, the highest
    uniform register any row's operand text reaches (None when none does; a lower bound, as
    ``max_ur_note`` says) beside the arch's ``ur_limit``."""
    found = {name: {"count": 0, "rows": []} for name, _roots, _mods in FINDINGS}
    local = {"ldl": 0, "stl": 0, "ldl_bytes": 0, "stl_bytes": 0, "dyn": 0}
    by_line: dict = {}
    max_ur = None
    for sass, file, line, addr in rows:
        root = base_opcode(sass)                # a never-taken call (@!PT CALL) reads NOP, as in the walk
        word = strip_guard(sass).split(None, 1)
        mods = word[0].rstrip(";").split(".")[1:] if word else []
        for name, roots, need in FINDINGS:
            if root in roots and all(m in mods for m in need):
                f = found[name]
                f["count"] += 1
                if len(f["rows"]) < ROWS_MAX:
                    f["rows"].append({"at": _at(file, line), "addr": hex(addr), "sass": sass[:SASS_MAX]})
        op = localmem.local_op(sass)
        if op is not None:
            kind, width = op[0].lower(), op[1]
            local[kind] += 1
            local[kind + "_bytes"] += width
            # a computed address (not [R1+imm]) is a run-time indexed local array, not a spill
            local["dyn"] += int(localmem.local_dyn(sass))
            cell = by_line.setdefault(_at(file, line), {"ldl": 0, "stl": 0})
            cell[kind] += 1
        top = _ur_top(sass)
        if top is not None:
            max_ur = top if max_ur is None else max(max_ur, top)
    ranked = sorted(by_line.items(), key=lambda kv: (-(kv[1]["ldl"] + kv[1]["stl"]), kv[0] or ""))
    local["lines"] = len(ranked)
    local["rows"] = [{"at": at, **c} for at, c in ranked[:ROWS_MAX]]
    return {"local_memory": local, **found, "max_ur": max_ur, "max_ur_note": MAX_UR_NOTE,
            "ur_limit": ur_max_index(arch) if arch else None}


def bound_s(size: int) -> float:
    """The audit's own bound in seconds for a cubin of ``size`` bytes, the wait for an nvdisasm slot
    included: ``BOUND_BASE_S`` plus ``BOUND_S_PER_MIB`` per MiB, at most ``BOUND_MAX_S``."""
    return min(BOUND_MAX_S, BOUND_BASE_S + BOUND_S_PER_MIB * size / (1 << 20))


def _listing(cubin_path: str, symbol: str, sections) -> Tuple[list, list, int]:
    """``(rows, functions, unfollowed)``: the rows of ``symbol`` and of every function it calls, directly or
    not, whose name has a ``.text`` section in ``sections``, each function once (``functions``, in the
    order reached); ``unfollowed`` counts the calls whose target is neither such a function nor a label in
    the caller's own section (a call through a register, as a function pointer makes). One -g pass of the
    whole cubin serves every function, and each function reached is parsed from it alone, so a function
    nothing reaches costs no rows and a row the parser cannot read there fails nothing."""
    text = nvtools.nvdisasm_raw(cubin_path, nvtools.disasm_flags(), twin=False, strict=True)
    rows, functions, unfollowed = [], [symbol], 0
    for fn in functions:                    # grows as calls name new functions
        insns = nvtools.parse_disasm(text, include_labels=True, only=fn)
        operation_budget.left()             # a parse that ran past the bound
        labels = {i.label for i in insns if i.label is not None}
        for i in insns:
            if i.label is not None:
                continue
            rows.append(i)
            if base_opcode(i.sass) not in ("CALL", "CALLU"):    # a never-taken call reads NOP
                continue
            m = _CALL_TARGET.search(i.sass)
            target = m.group(1) if m else None
            if target in sections:
                if target not in functions:
                    functions.append(target)
            elif target not in labels:
                unfollowed += 1
    return rows, functions, unfollowed


def audit(cubin_path: str, symbol: str) -> dict:
    """The static audit of kernel ``symbol`` in the cubin at ``cubin_path``: ``arch``, ``sha256`` (of the
    bytes read), ``registers``, ``reg_cap`` (the cap ptxas built under, when one was set), ``functions``
    (the first ``ROWS_MAX``) and ``function_count``, ``instructions``, ``elapsed_ms`` and :func:`scan`'s
    findings, whose ``calls`` adds ``unfollowed``. ``{error}`` when it cannot audit the whole kernel, or
    not within :func:`bound_s`. Raises what reading the cubin raises, and a cancel or the run's own spent
    budget; the run says the rest as a note."""
    t0 = time.monotonic()
    with open(cubin_path, "rb") as f:
        data = f.read()
    registers = function_regcounts(data).get(symbol)
    if registers is None:
        return {"error": f"the cubin has no register count for {symbol!r}, so it holds no such kernel "
                         "to audit"}
    run_end = operation_budget.current()
    bound = bound_s(len(data))
    try:
        # isolated: the audit's own deadline must not mark the run's worker for a reap
        with operation_budget.scope(time.monotonic() + bound, isolated=True):
            rows, functions, unfollowed = _listing(cubin_path, symbol, nvtools.text_sections(data))
    except operation_budget.BudgetExpired:
        if run_end is not None and run_end <= time.monotonic():
            raise                           # the run's own budget, which stops it as before
        return {"error": f"the audit ran past its own {bound:g} s bound (a slow or busy nvdisasm, or a "
                         "very large listing), so nothing was audited"}
    except nvtools.DisasmError as e:
        nvtools._stop_if_stopped()          # a cancelled or spent op stops here, never reads as advice
        first = (e.stderr.strip() or str(e)).splitlines()[0][:160]
        return {"error": f"nvdisasm did not list the cubin cleanly, so nothing was audited: {first}"}
    except nvtools.DisasmParseError as e:
        return {"error": f"a row of {e.func!r} in nvdisasm's listing could not be read, so nothing was "
                         f"audited: {e.line.strip()[:120]!r}"}
    if not rows:
        return {"error": f"nvdisasm listed no instruction of {symbol!r}, so nothing was audited"}
    arch = cubin_arch(cubin_path)
    with open(cubin_path, "rb") as f:
        if f.read() != data:
            return {"error": "the cubin changed while it was audited; audit it again"}
    cap = localmem.reg_caps(data).get(symbol)
    out = {"arch": arch, "sha256": hashlib.sha256(data).hexdigest(), "registers": registers,
           **({"reg_cap": cap} if cap is not None and cap < 255 else {}),
           "functions": functions[:ROWS_MAX], "function_count": len(functions), "instructions": len(rows),
           **scan(((i.sass, i.file, i.line, i.addr) for i in rows), arch)}
    out["calls"]["unfollowed"] = unfollowed
    out["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
    return out
