"""Which operand-reuse flags a kernel must lose before it ships.

What the silicon does (sass-isa/tools/stall/YIELD.md section 5, on B300; the same stale read was seen on an
sm_120a RTX 5070):
  - The reuse cache holds one entry per (slot, register parity) per SMSP, tagged by warp. The slot is the flag's
    bit, 122, 123 or 124 for A, B or C (125 is a fourth, D), and the schema names which operand each bit belongs
    to: it is not the operand's position in the text (75 forms of 20 ALU and FMA roots differ). PRMT R, R, R, R's
    third source has no reuse bit in the schema, but silicon reads it through C.
  - A flagged read sets its entry.
  - A raw-yield-0 row drops the warp's entries after its own reads, so a yield-0 reader still hits. Any BRA drops
    them, taken or not.
  - A write of the register keeps a live entry, so a later read that hits it gets the OLD value.
So an edit that writes a flagged register while its entry lives, and ships the flag, may compute with a stale
value. Clearing a flag never changes a result, because the read then comes from the register file, so every flag
the rule below cannot prove safe is cleared.

The rule judges each flag under the most persistent entry, because only the drops are measured on every arch: the
entry lives from the flagged read to the first measured drop (drops: a raw-yield-0 row, a BRA that may branch,
guarded or not, taken or not, or the function's end), whatever reads, hits, evictions or pass-through control rows
(BSSY, BREAK, BAR.ARV and the like) lie between. A row that can never transfer (sass_text.never_transfers, such as
BRA.U !UPT, CALL.REL !PT or any row under a constant-false guard) is a NOP to drops, transfers and transfer_target
(control_root), as every unit's classifier reads it. So a BRA that can never branch ends no window, which only
judges more flags, and a row that never runs is no transfer. A flagged read of register R, whose operand covers the
registers SPAN, is cleared when:
  - any row writes a register of SPAN on that walk, guarded or not. The flagged row's own write counts, because a
    row reads before it writes; a drop row's own write does not, because the entry is gone after its reads;
  - the walk reaches a transfer (TRANSFERS: CALL, RET, BSYNC, WARPSYNC, EXIT, KILL, YIELD, NANOSLEEP, a waiting
    BAR, a SYNCS.PHASECHK try-wait, a UCGABAR_WAIT and the like) before a drop, because the warp may then run
    rows the walk cannot see, or another of its
    thread groups may run while it waits. Nothing measured says what survives such a switch, so a transfer ends
    no entry: an EXIT is no drop;
  - the classifier cannot read a row's writes or the flagged operand's span.
Every other flag stays, and so does a flag on RZ, which no write changes. The slot model only names the operand
each set bit flags, and its span. A set bit 122..125
that no port names (on a row other than DEPBAR, whose bits there are no reuse flags) raises UnnamedReuseBit,
because the bit may be a reuse flag the schema misses or an instruction field, so neither keeping nor clearing it
is proven. A reuse bit outside 122..125 is out of the rule's scope and is never read, cleared or refused
(schema_ports).

Branch targets need no rule of their own: no entry crosses a BRA that may branch (a drop) or a transfer (a flag
whose walk reaches one is cleared), so a path that jumps to a branch target carries no entry, and the fall-through
path, which the walk follows, carries the rest. A row that can never transfer sends no path to its target.

Across .text sections: a call or a return carries an entry from one section into another (a kernel calling a
device function that linked.py placed in its own section, through CALL.ABS). An edit clears only inside the
sections it changes, so another section that one launch may run with a changed one, and whose flag the rule must clear
(its window reaches a transfer), refuses the edit (refuse_unchanged; cubin.connected_sections names the sections one
kernel launch may run together, from where each section's transfers and the cubin's relocations may lead).
section_facts still finds a section's last row by the raw root, so a row that can never transfer can only make it
say "anywhere" more often.

A clear changes only bits 122..125, but a schema may choose a variant on them, so every cleared word is decoded
again and must read as its old text with only .reuse marks gone (check_redecoded).

An edit judges only the flags whose window it touched (kept_as_input). A flag's window is the rule's walk: from
its row to the first measured drop, through everything else but a transfer. When every row of that window is an
input row with its input word, in the input's order, the silicon runs exactly the input's rows for the entry, so
the flag ships as ptxas wrote it. A window that reaches a transfer counts as touched. So an edit that changes
nothing changes no flag of ptxas's, even one the rule alone would clear.

Where the pieces come from: each flag's operand is the schema's (each variant's ``operands[i].reuse_bit``, through
sass-isa tools/reuse_ports.py, the field the Rust decoder's ``reuse_slot_of`` reads), plus PRMT's measured C port.
Writes and operand spans come from the scheduler's register classifier for the arch (sass_rw with the bundle's
learned table and the arch's rw_synth, the owner the scheduler classifies with).

The REGS-ORDER-GB lane wrote the walk's first form, and the ruling on the reported case chose this one.

    flags_to_clear(texts, words, arch) -> [Decision]: every judged flag the rule does not keep, with why
    kept_as_input(row, slot, texts, words, before, source) -> whether the edit left the flag's window untouched
    clear_stale(texts, words, arch, ...) -> the words an edit must change, and the note that names each flag
    decoded_texts(words, sm, ...) -> the texts the check reads, and whether the SM has an operand schema
    clear_without_schema(texts, words, arch, ...) -> the same where the arch has no operand schema: every touched
        flag goes
    refuse_unchanged(texts, words, arch, ...) -> refuses when a section the edit leaves holds a flag that must go
    shipped_stale(words, sm, ...) -> the backstop: the flags the rule must clear that shipped words still hold, for
        the words no clear saw (apply.reuse_gate) and the shipped walk (sched_check.shipped_hazards)
"""
from __future__ import annotations

import bisect
import json
import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

from rsi_core import identity as _identity
from rsi_core import sass_text as _st

YIELD_BIT = 109
REUSE_BIT0 = 122
RZ = 255
SLOT_NAMES = "ABCD"
#: the rows a walk or a window must not pass (transfers()): one that reaches such a row before a drop clears its
#: flag or counts as touched. A branch, call or return may send the warp to rows the walk cannot see (a BSYNC
#: resumes at its BSSY's convergence point and an ENDCOLLECTIVE at its region's label, as the CFGs model them:
#: sched_check._call_graph, linked_edit._flow, sass_sched cfg). A WARPSYNC, a BSYNC, an EXIT (of some lanes or of
#: all, which may let the warp's other thread group run on), a KILL, a YIELD, a NANOSLEEP and a waiting BAR may
#: switch the thread group that runs in diverged code, and nothing measured says which entries survive that
#: switch, and so may a SYNCS.PHASECHK...TRYWAIT and a UCGABAR_WAIT, which
#: suspend the warp as a waiting BAR does (ruling (b)). BRA is a drop instead. BSSY and BREAK only arm or shrink a
#: convergence barrier and the lanes run straight on (BREAK only falls through: sass_sched CFG.md), BAR.ARV
#: arrives without waiting, and a SYNCS that does not try-wait only arrives or tests, so they pass.
TRANSFERS = frozenset(("CALL", "CALLU", "CALLA", "JCAL", "RET", "RETU", "PRET", "JMP", "JMX", "JMXU", "BRX", "BRXU",
                       "LONGJMP", "BPT", "RTT", "TRAP", "CONT", "BSYNC", "ENDCOLLECTIVE", "WARPSYNC", "EXIT", "KILL",
                       "YIELD", "NANOSLEEP", "BAR", "SYNCS", "UCGABAR_WAIT"))
#: transfers whose target is an absolute address in the word, which only a relocation can make another section's
#: (section_facts, cubin.code_addresses)
ABSOLUTE_ROOTS = frozenset(("JCAL", "JMP", "LONGJMP", "CALLA"))
#: transfers whose target a register or memory holds: a return, a return from a trap, an indirect branch, jump or
#: call. Each may reach any section whose code address some relocation writes (cubin.code_addresses)
REGISTER_ROOTS = frozenset(("BRX", "BRXU", "JMX", "JMXU", "CALLU", "RET", "RETU", "PRET", "RTT"))
#: the control rows, every one that may name a target (section_facts)
CONTROL_ROOTS = TRANSFERS | {"BRA", "BSSY", "BREAK"}
#: memoized texts per model before it starts over (a model lives for one kernel; this caps a huge one)
MEMO_CAP = 300_000
#: the refusal kind (common.refusal) of a flag that must go from a word that must ship as it is
REFUSAL_KIND = "stale_reuse"
#: the refusal kind of a set bit 122..125 that no reuse port names (UnnamedReuseBit)
UNNAMED_KIND = "reuse_unnamed_bit"
#: the refusal kind of an edit whose flags the check cannot judge: the arch's schema or classifier did not load
UNAVAILABLE_KIND = "reuse_check_unavailable"


class NoClassifier(Exception):
    """The scheduler's checkout, whose register classifier the slot model reads, cannot be found: sched's own
    refusal (kind sched), which says nothing of the edit."""


class ClassifierChanged(Exception):
    """sass_rw's ClassifierChangedError: the classifier's code on disk is not the code this process imported, so
    only a restart runs it. Its message lists paths, so the refusal gives its own short reason instead."""


def _classifier_changed(exc: BaseException) -> bool:
    # sass_rw's class, named rather than imported: the module may be the one that failed to load
    return type(exc).__name__ == "ClassifierChangedError"


#: what loading the slot model raises when a part is missing (a real bug raises on, unchanged), with the short
#: reason a refusal gives for it (no path and no exception text, because MCP goldens compare the reply)
UNAVAILABLE = (OSError, ImportError, json.JSONDecodeError, SystemExit, NoClassifier, ClassifierChanged)
_UNAVAILABLE_WHY = ((NoClassifier, "the scheduler's register classifier is not installed"),
                    (ClassifierChanged, "the register classifier changed on disk since this process loaded it; "
                                        "restart the CLI or the server"),
                    (json.JSONDecodeError, "the arch's operand schema is not valid JSON"),
                    (OSError, "the arch's operand schema could not be read"),
                    (ImportError, "sass-isa's reuse-port or register tools could not be imported"),
                    (SystemExit, "sass-isa has no operand schema or register classifier for the arch"))

_GUARD = re.compile(r"^\s*@!?U?P[0-9T]\s+")
_REG = re.compile(r"R\d+")
_PLAIN_GPR = re.compile(r"R(\d+|Z)")


class UnnamedReuseBit(ValueError):
    """A set bit 122..125 that no reuse port names: the rule cannot tell a flag from an instruction field."""


def root_of(text: str) -> str:
    """The opcode root of a row's text, its guard dropped: ``@P0 IMAD.WIDE R8, ...`` -> ``IMAD``. The checks of a
    word's fields read it (DEPBAR's bits, PRMT's ports, an LEPC), because a guard changes no field; a control
    decision reads control_root."""
    s = _GUARD.sub("", (text or "").split(";", 1)[0]).strip()
    return s.split(None, 1)[0].split(".", 1)[0] if s else ""


def control_root(text: str) -> str:
    """The root a control decision reads (drops, transfers, transfer_target, relative_target): root_of, except
    that a row that can never transfer is a NOP (sass_text.never_transfers: ``BRA.U !UPT``, ``CALL.REL !PT``,
    ``@!PT RET``, any row under a constant-false guard), as every unit's classifier reads it
    (sass-isa/tests/test_raw_control_roots.py). So a BRA that can never branch ends no window, which only makes
    windows longer and judges more flags, and a row that never runs sends the warp nowhere."""
    root = root_of(text)
    return "NOP" if root and _st.never_transfers(text, root) else root


def _operands(text: str) -> List[str]:
    s = _GUARD.sub("", (text or "").split(";", 1)[0]).strip()
    parts = s.split(None, 1)
    return [t.strip() for t in parts[1].split(",")] if len(parts) > 1 else []


def drops(text: str, word: int) -> bool:
    """Whether the row drops the warp's reuse entries after its own reads: a raw-yield-0 row or a BRA (guarded or
    not, taken or not), unless the BRA can never branch (control_root). A row that also transfers() is judged as
    a transfer first: nothing measured says a yield-0 transfer drops before the switch."""
    return (word >> YIELD_BIT) & 1 == 0 or control_root(text) == "BRA"


def transfers(text: str) -> bool:
    """Whether the row is one of TRANSFERS. An EXIT that can never exit (``EXIT !PT``, ``@!PT EXIT``:
    sass_text.may_take) passes; every other EXIT, guarded, with a predicate operand or neither, is one. A BAR
    is one unless it only arrives (``BAR.ARV``), and a SYNCS only when it try-waits on a phase
    (``SYNCS.PHASECHK.TRANS64.TRYWAIT``). A row that can never transfer is none (control_root)."""
    root = control_root(text)
    if root == "EXIT":
        return _st.may_take(text)
    opcode = _GUARD.sub("", text).split(None, 1)[0] if root else ""
    if root == "BAR":
        return ".ARV" not in opcode
    if root == "SYNCS":
        return ".PHASECHK" in opcode and "TRYWAIT" in opcode
    return root in TRANSFERS


#: the roots that never go on to the next row when they run unguarded and are no .DIV or .CONV branch
#: (sass_text.may_fall_through): the last row of a section that is not a NOP must be one (section_facts)
STOP_ROOTS = frozenset(("BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "EXIT", "RET", "RETU"))
#: a register a transfer's operands name as its target (CALL.ABS R10, CALL.REL R8 0x0, JMP R4)
_REGISTER_TARGET = re.compile(r"(?<![\w.])U?R\d+\b")
#: a RET's operands: the register it returns through, then its literal (RET.REL.NODEC R20 0x0, RET.REL.NODEC RZ 0x40)
_RET_OPERANDS = re.compile(r"^(?:!?U?P[0-7T],\s*)?(?P<register>U?R(?:\d+|Z))\s*,?\s*(?P<literal>-?0x[0-9a-fA-F]+|-?\d+)?$")


class SectionFacts(NamedTuple):
    """What the rows of one .text section say about where a warp may go from them (section_facts), before the
    cubin's relocations are read (cubin.connected_sections)."""
    anywhere: bool      # a row may send the warp to any address
    register: bool      # a transfer whose target a register or memory holds (REGISTER_ROOTS, a CALL through one)
    absolute: bool      # a transfer to an absolute address in its word (ABSOLUTE_ROOTS, CALL.ABS)


def _opcode_operands(text: str) -> Tuple[str, str]:
    opcode, _, operands = _GUARD.sub("", text.split(";", 1)[0]).strip().partition(" ")
    return opcode, operands.strip()


def transfer_target(text: str) -> Optional[str]:
    """Where a row's transfer goes (section_facts, cubin.connected_sections):
    - "register" when a register or memory holds the target: REGISTER_ROOTS, a CALL or JMP through a register, and a
      RET through a register other than RZ;
    - "absolute" for an absolute address in the word: ABSOLUTE_ROOTS, a CALL that is not .REL, a RET.ABS through RZ;
    - "relative" for the row's own address plus an offset in the word (relative_target reads it): BRA, CALL.REL,
      BSSY, WARPSYNC.COLLECTIVE, and a RET through RZ that is not .ABS, or one whose operands cannot be read;
    - None for any other row, and for a row that can never transfer (control_root)."""
    root = control_root(text)
    if root == "NOP":
        return None
    opcode, operands = _opcode_operands(text)
    if root in ("RET", "RETU"):
        m = _RET_OPERANDS.match(operands)
        if m is not None and m.group("register") not in ("RZ", "URZ"):
            return "register"
        return "absolute" if m is not None and ".ABS" in opcode else "relative"
    if root in REGISTER_ROOTS or (root in ("CALL", "JMP") and _REGISTER_TARGET.search(operands)):
        return "register"
    if root in ABSOLUTE_ROOTS or (root == "CALL" and ".REL" not in opcode):
        return "absolute"
    if root in ("BRA", "CALL", "BSSY") or ".COLLECTIVE" in opcode:
        return "relative"
    return None


def relative_target(text: str, row: int) -> Optional[int]:
    """The address a "relative" transfer (transfer_target) at row ``row`` goes to, row i being at 16 * i, or None
    when its text gives none that can be read. The decoder's text of a BRA, CALL.REL, BSSY or WARPSYNC.COLLECTIVE
    gives that address already (sass_text.PCREL_RE; nvdisasm_texts adds each row's offset). A RET's literal is an
    offset from its own row in both tools' texts of a word (nvdisasm's listing prints RET.REL.NODEC RZ 0x40 at 0x30
    as RET.REL.NODEC RZ 0x70), so its row's address is added here."""
    if control_root(text) in ("RET", "RETU"):
        m = _RET_OPERANDS.match(_opcode_operands(text)[1])
        literal = m.group("literal") if m is not None else None
        return None if literal is None else 16 * row + int(literal, 0)
    m = _st.PCREL_RE.match(text.strip())
    if m is None:
        return None
    try:
        return int(m.group("target"), 0)
    except ValueError:  # a label
        return None


def section_facts(texts: Sequence[str]) -> SectionFacts:
    """Where a warp may go from the rows of one .text section, each point checkable on its own:

    1. A row that is no control row (CONTROL_ROOTS) goes on to the next row. A row the decoder could not route
       (its text is no instruction) may be any transfer: anywhere.
    2. The last row that is not a NOP must not go on (STOP_ROOTS, unguarded, not sass_text.may_fall_through),
       and no relative target may land past it, or the warp could run off the section's end: anywhere.
    3. A transfer whose target a register or memory holds (transfer_target "register": BRX, JMX, CALLU, a CALL
       or JMP through a register, a return through a register other than RZ) goes wherever that value points:
       ``register``. The caller sends it to every section whose code address some relocation writes, since a
       load places each section on its own and nothing else can put another section's address in a register or
       in memory.
    4. A transfer to an absolute address in its word (CALL.ABS, JCAL, JMP, a RET.ABS through RZ) goes where its
       relocation points: ``absolute``. The caller reads the relocations, and one with none goes anywhere.
    5. A relative target (BRA, CALL.REL, BSSY, WARPSYNC.COLLECTIVE, a RET through RZ: relative_target) is the row's
       own address plus an offset fixed in the word. A load places each section on its own, so without a
       relocation that offset reaches a row of the row's own section and nothing else, and the caller counts any
       relocation on any row. A target outside the section, misaligned or unreadable: anywhere."""
    real = [i for i, t in enumerate(texts) if root_of(t) != "NOP"]
    last = real[-1] if real else -1
    anywhere = last < 0 or root_of(texts[last]) not in STOP_ROOTS or _st.may_fall_through(texts[last])
    register = absolute = False
    for i, t in enumerate(texts):
        root = root_of(t)
        if not root or root.startswith("<"):        # no instruction the decoder could name
            anywhere = True
            continue
        if root not in CONTROL_ROOTS:
            continue
        target = transfer_target(t)
        if target == "register":
            register = True
        elif target == "absolute":
            absolute = True
        elif target == "relative":
            pc = relative_target(t, i)
            anywhere = anywhere or pc is None or pc % 16 != 0 or not 0 <= pc <= 16 * last
    return SectionFacts(anywhere, register, absolute)


# --- the model's parts, each read the way sassedit reads sass-isa at run time --------------------------------------

def _sm_of(arch: Optional[str]) -> Optional[int]:
    m = re.match(r"sm_(\d+)", arch or "")
    return int(m.group(1)) if m else None


def schema_ports(arch: str):
    """The arch's reuse-port map (sass-isa tools/reuse_ports.ReusePorts) of the schema the decoder reads at that
    SM (tools.decode_schema, which honours SASS_ISA_SCHEMA), so the texts and the ports always come from one
    file; kept on the session while the file stays the same. An operand whose reuse bit lies outside 122..125
    is left out alone: ReusePorts drops the
    whole variant's layout for one such operand (IMMA_0237's bit 50 on sm_100a), where the Rust decoder's
    ``reuse_slot_of`` skips only that operand. Such a bit (sm_120a's OMMA.SF.SP sets one on its scale-factor
    operand) is out of the rule's scope: no port names it, so the rule never reads it, never clears it (it
    clears only bits 122..125) and never refuses it."""
    from kerneltools.sassedit import sched as _sched
    from kerneltools.sassedit import session as _session
    from kerneltools.sassedit import tools as _tools
    _sched.tools_on_path()
    import reuse_ports
    path = str(_tools.decode_schema(_sm_of(arch)))
    sig = _identity.file_sig(path)
    session = _session.current()
    with session.reuse_ports_lock:
        hit = session.reuse_ports.get(path)
        if hit is not None and sig is not None and hit[0] == sig:
            return hit[1]
        with open(path) as f:
            schema = json.load(f)
        for v in (schema.get("variants") or {}).values():
            for o in v.get("operands") or []:
                b = o.get("reuse_bit")
                if b is not None and not REUSE_BIT0 <= int(b) < REUSE_BIT0 + 4:
                    o["reuse_bit"] = None
        ports = reuse_ports.ReusePorts(arch, schema, path)
        if sig is not None and _identity.file_sig(path) == sig:     # not rewritten while it loaded
            session.reuse_ports[path] = (sig, ports)
        return ports


def rw_owner(arch: str, rw):
    """The scheduler's register classifier for ``arch``: sass_rw's owner of the bundle's learned table and the
    arch's rw_synth, the one sass_sched's Scheduler binds (sass_rw.resources_for shares one admission per arch
    and tables, so a process that loaded the scheduler loads nothing more). None without the bundle's learned
    table, as in the cpu test tier: the rows are then read with sass_rw's module tables."""
    from kerneltools.sassedit import sched as _sched
    learned = _sched._row_bundle().learned_rw
    if not os.path.isfile(learned):
        return None
    env = os.environ.get(rw.SYNTH_ENV)        # the scheduler's own reading (sass_sched.api.rw_synth_path)
    synth = None if env == "0" else os.path.expanduser(env) if env else rw.synth_path_for_arch(arch)
    return rw.resources_for(arch, learned, synth)


def _named_ports(ports, word: int) -> Optional[Dict[int, int]]:
    """{slot: register} for every R reuse port the schema names on this word (RZ = 255); None when no variant
    routes the word."""
    row = ports.ports(word)
    if row.variant is None:
        return None
    return {r.port: r.reg for r in row.reads if r.kind == "R"}


def _with_prmt_c(ports: Optional[Dict[int, int]], text: str) -> Optional[Dict[int, int]]:
    """``ports`` plus PRMT's third source in slot C when the schema names no C port (``PRMT R, R, R, R``'s third
    register has no reuse_bit in the schema, and silicon honours bit 124 for it as setter and reader)."""
    if ports is None or 2 in ports or root_of(text) != "PRMT":
        return ports
    ops = _operands(text)
    m = _PLAIN_GPR.fullmatch(ops[3].replace(".reuse", "")) if len(ops) == 4 else None
    if m:
        ports = dict(ports)
        ports[2] = RZ if m.group(1) == "Z" else int(m.group(1))
    return ports


def word_ports(arch: str, word: int, text: str) -> Optional[Dict[int, Tuple[int, int]]]:
    """{slot: (operand index, register)} of each reuse port of ``word`` (``text``, its decoded text) on ``arch``:
    the ports the rule reads (SlotModel.ports_of), with no classifier loaded, and where each port's operand sits
    in the text, counting from 0 at the destination (sass-isa reuse_ports.PortRead.operand; PRMT's C port is
    operand 3). None when no variant routes the word or when the schema cannot load (one of UNAVAILABLE). ktime's
    identity gate names an inserted row's flags by them, mark by mark at its operand (the public name
    kerneltools.sassedit.reuse_word_ports), so two ports that read one register stay apart."""
    try:
        row = schema_ports(arch).ports(word)
    except UNAVAILABLE:
        return None
    if row.variant is None:
        return None
    out = {r.port: (r.operand, r.reg) for r in row.reads if r.kind == "R"}
    prmt_c = _with_prmt_c({s: reg for s, (_o, reg) in out.items()}, text).get(2)
    if 2 not in out and prmt_c is not None:
        out[2] = (3, prmt_c)
    return out


class SlotModel:
    """One arch's slot model (which operand each set reuse bit flags) and register reading, memoized per word and
    per text. Build one per kernel: it holds the classifier owner for the call."""

    def __init__(self, arch: str):
        from kerneltools import vsass_rw as _vsass_rw
        from kerneltools.sassedit import sched as _sched
        try:
            _sched._sass_sched()    # tools/stall on sys.path
        except ValueError as e:
            if getattr(e, "kind", None) != "sched":
                raise
            raise NoClassifier() from None
        self.arch = arch
        self.ports = schema_ports(arch)
        try:
            self.rw = _vsass_rw.sass_rw()
            self.owner = rw_owner(arch, self.rw)
        except Exception as e:  # noqa: BLE001 - only the classifier's own restart request is turned
            if not _classifier_changed(e):
                raise
            raise ClassifierChanged() from None
        #: guards sass_rw's module tables when there is no owner (vsass loads them under it)
        self.module_lock = _vsass_rw.LOCK
        self._writes: Dict[str, Optional[FrozenSet[int]]] = {}
        self._pos: Dict[str, Optional[dict]] = {}

    def ports_of(self, word: int, text: str) -> Optional[Dict[int, int]]:
        """{slot: register} of each reuse port of ``word`` (word_ports' reading); None when no variant routes it."""
        return _with_prmt_c(_named_ports(self.ports, word), text)

    def writes(self, text: str) -> Optional[FrozenSet[int]]:
        """The GPRs the row writes, guarded or not; None when the classifier can only guess."""
        key = text.replace(".reuse", "")
        if key not in self._writes:
            if len(self._writes) > MEMO_CAP:
                self._writes.clear()
            try:
                if self.owner is not None:
                    c = self.owner.classify(key, allow_guess=False)
                else:
                    with self.module_lock:
                        c = self.rw.classify(key, allow_guess=False)
                ok = not (c.guessed or c.unknown)
            except Exception as e:  # noqa: BLE001 - a guessed row raises: no reading
                if _classifier_changed(e):
                    raise ClassifierChanged() from None
                ok = False
            self._writes[key] = frozenset(int(n[1:]) for n in c.writes if _REG.fullmatch(str(n))) if ok else None
        return self._writes[key]

    def span(self, text: str, reg: int) -> Optional[FrozenSet[int]]:
        """The GPRs of the source operand whose base register is ``reg`` (a DFMA's R6 covers R6 and R7), from every
        operand position the classifier gives each read register (sass_rw.operand_roles' all_srcs). When ``reg``
        is the base of two operands (``IMAD.WIDE R20, R10, R5, R10``), their spans are joined, which can only
        clear more. None when the classifier cannot say."""
        key = text.replace(".reuse", "")
        if key not in self._pos:
            if len(self._pos) > MEMO_CAP:
                self._pos.clear()
            pos: Optional[dict] = {}
            try:
                if self.owner is not None:
                    with self.owner.activate():
                        self.rw.operand_roles(key, all_srcs=pos)
                else:
                    with self.module_lock:
                        self.rw.operand_roles(key, all_srcs=pos)
            except Exception as e:  # noqa: BLE001 - no reading: the flag is cleared
                if _classifier_changed(e):
                    raise ClassifierChanged() from None
                pos = None
            self._pos[key] = pos
        pos = self._pos[key]
        bases = {p[:2] for p in (pos or {}).get("R%d" % reg, ()) if p[2] == 0 and p[1] >= 0}
        if not bases:
            return None
        return frozenset(int(n[1:]) for n, ps in pos.items() if _REG.fullmatch(n) and any(p[:2] in bases for p in ps))


# --- the rule --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    row: int        # the flagged row
    slot: int       # 0..3 = bit 122..125
    reg: int        # the flagged register (-1 when no port is named for the bit)
    keep: bool
    #: "drop", "end" or "rz" when kept; else "written", "transfer:ROOT", "unreadable", "span_unknown" or
    #: "unnamed_bit"
    reason: str
    end: int        # the row that decided, or len(texts) at the function's end


class _Walks:
    """Each flagged read's walk under the most persistent entry (the module docstring's rule), for one kernel's
    flags taken in row order. A walk runs from its flag's row to the first row that ends it whatever the register:
    a transfer, a drop, or a row whose writes the classifier cannot read. A write of the flag's registers before
    that row clears the flag. The flags of one such stretch share its rows, which are read once, so a long stretch
    with a flag on every row (auto_reuse on a block that never yields) costs its length and not its square."""

    def __init__(self, texts, words, model):
        self.texts, self.words, self.model = texts, words, model
        self.first, self.end = 0, -1                # the stretch read last: rows first..end, end the row that ends it
        self.keep, self.reason = True, "end"        # what that row decides for a flag nothing wrote before it
        self.written: Dict[int, List[int]] = {}     # register -> the rows of first..end-1 that write it, ascending

    def _read(self, i: int) -> None:
        self.first, self.written = i, {}
        for j in range(i, len(self.texts)):
            text = self.texts[j]
            if transfers(text):
                self.end, self.keep, self.reason = j, False, "transfer:" + root_of(text)
                return
            if drops(text, self.words[j]):
                self.end, self.keep, self.reason = j, True, "drop"      # its own write comes after the drop
                return
            wr = self.model.writes(text)
            if wr is None:
                self.end, self.keep, self.reason = j, False, "unreadable"
                return
            for r in wr:
                self.written.setdefault(r, []).append(j)
        self.end, self.keep, self.reason = len(self.texts), True, "end"

    def decide(self, i: int, slot: int, reg: int) -> Decision:
        span = self.model.span(self.texts[i], reg)
        if not span:
            return Decision(i, slot, reg, False, "span_unknown", i)
        if not self.first <= i <= self.end:
            self._read(i)
        # the first row from the flag's on that writes one of its registers, which lies before the stretch's end
        writes = [rows[k] for rows in map(self.written.get, span) if rows
                  for k in (bisect.bisect_left(rows, i),) if k < len(rows)]
        if writes:
            return Decision(i, slot, reg, False, "written", min(writes))
        return Decision(i, slot, reg, self.keep, self.reason, self.end)


def decisions(texts: Sequence[str], words: Sequence[int], model) -> List[Decision]:
    """One Decision per set reuse bit, in row order. A DEPBAR's bits 122..125 are no reuse flags and are never
    read. A set bit no port names gets reason "unnamed_bit" (flags_to_clear refuses it)."""
    out = []
    walks = _Walks(texts, words, model)
    for i, w in enumerate(words):
        nib = (w >> REUSE_BIT0) & 0xF
        if not nib or root_of(texts[i]) == "DEPBAR":
            continue
        named = model.ports_of(w, texts[i]) or {}
        for slot in range(4):
            if not (nib >> slot) & 1:
                continue
            reg = named.get(slot)
            if reg is None:
                out.append(Decision(i, slot, -1, False, "unnamed_bit", i))
            elif reg == RZ:
                out.append(Decision(i, slot, reg, True, "rz", i))   # no write changes RZ, so no read of it is stale
            else:
                out.append(walks.decide(i, slot, reg))
    return out


def flags_to_clear(texts: Sequence[str], words: Sequence[int], arch: str,
                   judged: Optional[Callable[[int, int], bool]] = None) -> List[Decision]:
    """Every set reuse flag of the kernel ``texts``/``words`` (the scheduler's texts of the 128-bit words, as
    sched.decode_texts gives them) that the rule does not keep, in row order, each with its reason. ``judged(row,
    slot)`` False leaves that flag out, as it is (clear_stale's kept_as_input). A kernel with no judged flag loads
    no model. Raises UnnamedReuseBit for a judged set bit 122..125 that no port names."""
    judge = {(i, s) for i, (t, w) in enumerate(zip(texts, words)) if (w >> REUSE_BIT0) & 0xF and root_of(t) != "DEPBAR"
             for s in range(4) if (w >> (REUSE_BIT0 + s)) & 1 and (judged is None or judged(i, s))}
    if not judge:
        return []
    found = [d for d in decisions(texts, words, SlotModel(arch)) if (d.row, d.slot) in judge]
    unnamed = [d for d in found if d.reason == "unnamed_bit"]
    if unnamed:
        raise UnnamedReuseBit("bit %s of row %s (%s) is set and no reuse port of its variant names it" % (
            REUSE_BIT0 + unnamed[0].slot, unnamed[0].row, texts[unnamed[0].row].strip()))
    return [d for d in found if not d.keep]


# --- what an edit does with the flags --------------------------------------------------------------------------------

def kept_as_input(row: int, slot: int, texts: Sequence[str], words: Sequence[int], before: Sequence[int],
                  source: Sequence[Optional[int]]) -> bool:
    """Whether the flag in slot ``slot`` of row ``row`` ships as the edit's input had it, unjudged: the edit left
    its window untouched (the module docstring). ``before`` is the input kernel's words and ``source[j]`` the input
    row that row j of ``words`` is, None for a row the edit wrote. The window runs from the flag's row to the first
    drop, which it includes, or to the function's end, where the input must end too; it is untouched when each of
    its rows is the next input row with its input word unchanged, no row of it is a transfer, and the input word
    had the flag. Only the rows' order inside the window counts, so an edit before or after it leaves it as it
    was."""
    first = source[row]
    if first is None or not 0 <= first < len(before) or not (before[first] >> (REUSE_BIT0 + slot)) & 1:
        return False
    for k in range(len(words) - row):
        j, i = row + k, first + k
        if i >= len(before) or source[j] != i or words[j] != before[i]:
            return False        # a row inserted, deleted, moved or rewritten inside the window
        if transfers(texts[j]):
            return False        # the warp may run rows the window cannot see
        if drops(texts[j], words[j]):
            return True         # the entry ends here in the input and in the edit alike
    return first + len(words) - row == len(before)


def cleared_word(word: int, slots: int) -> int:
    """``word`` with the reuse flags of the slot mask ``slots`` (bit k = bit 122 + k) cleared. No other bit
    changes, so a reuse bit outside 122..125 (schema_ports) is left alone."""
    return word & ~(slots << REUSE_BIT0)


def _row(texts, j) -> str:
    return "row %d (%s)" % (j, texts[j].split(";", 1)[0].strip()) if 0 <= j < len(texts) else "the end"


def reg_name(reg: int) -> str:
    return "RZ" if reg == RZ else "R%d" % reg


def explain(d: Decision, texts: Sequence[str]) -> str:
    """Why flag ``d`` goes, in words."""
    reg = reg_name(d.reg)
    if d.reason == "written":
        return ("%s writes %s before the cache entry's first measured drop (a yield-0 row or a BRA that may "
                "branch), so a later read of %s could take the cache's old value" % (_row(texts, d.end), reg, reg))
    if d.reason.startswith("transfer:"):
        return ("the walk reaches %s, a transfer, before the cache entry's first measured drop, so the rows or "
                "thread group that may read %s next are unknown" % (_row(texts, d.end), reg))
    if d.reason == "unreadable":
        return "the classifier cannot read the writes of %s, so the flag's walk cannot be proven" % _row(texts, d.end)
    if d.reason == "span_unknown":
        return "the classifier cannot read the registers of the flagged operand of %s" % _row(texts, d.row)
    return d.reason


def unavailable(kernel: str, exc: BaseException) -> ValueError:
    """The refusal (kind reuse_check_unavailable) of an edit of ``kernel`` whose flags no model can judge,
    because loading it raised ``exc`` (one of UNAVAILABLE): the kind and a short reason, never ``exc``'s text."""
    from kerneltools.sassedit import common as _common
    why = next(w for t, w in _UNAVAILABLE_WHY if isinstance(exc, t))
    return _common.refusal(UNAVAILABLE_KIND, "%s: kernel %s: the reuse-flag check is unavailable (%s), so no flag "
                                             "of the edit can be proven safe (#5908)" % (UNAVAILABLE_KIND, kernel, why))


def marks_dropped(old: str, new: str, most: int) -> bool:
    """Whether the text ``new`` is ``old`` with at most ``most`` of its .reuse marks gone and nothing else
    changed, operand by operand. A cleared bit may drop no mark (PRMT's C port has none in the text)."""
    a, b = old.split(";", 1)[0].strip().split(","), new.split(";", 1)[0].strip().split(",")
    if len(a) != len(b):
        return False
    gone = 0
    for x, y in zip(a, b):
        if x != y:
            if x.replace(".reuse", "") != y:
                return False
            gone += x.count(".reuse")
    return gone <= most


def check_redecoded(texts: Sequence[str], words: Sequence[int], new: Dict[int, int],
                    decode: Callable[[List[int]], List[str]], *, kernel: str,
                    named: Optional[Dict[int, str]] = None, joined: Optional[str] = None) -> None:
    """Refuse (kind stale_reuse) a clear whose words ``new`` ({row: cleared word} of ``words``) do not decode to
    ``texts`` with only .reuse marks gone (marks_dropped). A schema may route a variant on a reuse bit (sm_120a's
    F2FP_1E3E on bits 109 and 122; sm_80's AST_0322, sm_89's ULEA_1891__RSVD__RSVD and sm_75's LDGSTS_1DAE on
    bits 122..125), so clearing such a bit may turn the row into another instruction. The check ran: the flag
    must go and clearing it would change the instruction, so the edit itself cannot ship, which is the edit's
    refusal (textedit._trial_refuses), not a missing tool. ``decode`` reads the whole kernel's words, so a
    PC-relative text names the same row as before. ``named`` ({row: its flags, as "R6 in slot A"}) names the
    flags. ``joined`` is the changed section when ``kernel`` is another section a launch may run with it
    (clear_unchanged): no edit of the changed section can leave that flag's window as it was, so the refusal says
    every edit that joins the two refuses."""
    from kerneltools.sassedit import common as _common
    shipped = list(words)
    for row, w in new.items():
        shipped[row] = w
    try:
        again = decode(shipped)
    except (SystemExit, ValueError):
        again = None
    for row in sorted(new):
        now = again[row] if again is not None and row < len(again) else None
        if now is None or not marks_dropped(texts[row], now, bin((words[row] ^ new[row]) >> REUSE_BIT0).count("1")):
            flags = "the .reuse flag(s) of %s%s" % (_row(texts, row), " (%s)" % named[row] if named and row in
                                                    named else "")
            how = ("leaves a word that no longer decodes" if now is None else
                   "turns it into %s: its variant is chosen on a reuse bit" % now.split(";", 1)[0].strip())
            if joined is None:
                why = ("%s must go, and clearing them %s, so the flag can neither ship nor be cleared (#5908). Change "
                       "the edit so it leaves the flag's window as it was" % (flags, how))
            else:
                why = ("%s in .text.%s must go, because one launch may run that section with .text.%s, which this edit "
                       "changes, and clearing them %s, so the flag can neither ship nor be cleared, and every edit "
                       "of .text.%s refuses while one launch may run the two (#5908)" % (flags, kernel, joined, how,
                                                                                         joined))
            raise _common.refusal(REFUSAL_KIND, "%s: kernel %s: %s" % (REFUSAL_KIND, kernel, why))


def clear_stale(texts: Sequence[str], words: Sequence[int], arch: str, *, kernel: str,
                cannot_clear: Callable[[Decision], Optional[str]] = lambda d: None,
                hand_written: Callable[[Decision], bool] = lambda d: False,
                before: Optional[Sequence[int]] = None,
                source: Optional[Sequence[Optional[int]]] = None,
                decode: Optional[Callable[[List[int]], List[str]]] = None,
                joined: Optional[str] = None) -> Tuple[Dict[int, int], Optional[dict]]:
    """The words of kernel ``kernel`` that must change so that no flag flags_to_clear names ships, as
    ``{row: cleared word}``, and the note that names each cleared flag (None when none is cleared).
    ``cannot_clear(d)`` says why flag ``d``'s word must ship as it is (a RAW= or pinned row, a bit the caller's
    word added), or None; any such flag refuses the whole edit (kind stale_reuse), naming the row, the register,
    the slot and why the flag must go. A judged set bit that no port names refuses (kind reuse_unnamed_bit), and
    so does a model that cannot load (kind reuse_check_unavailable, unavailable()); any other exception is a bug
    and raises on as it is. ``hand_written(d)`` says whether the flag was the person's. ``before`` and
    ``source`` name the edit's input as kept_as_input reads them: a flag whose window the edit left untouched
    ships as the input had it, unjudged. Without them every flag is judged. Every cleared word is decoded again
    (check_redecoded) with ``decode``, by default the scheduler's decoder at the arch's SM, which ``texts`` must
    come from, ``joined`` as check_redecoded takes it. The note holds no path, because a reply that MCP goldens
    compare carries it."""
    from kerneltools.sassedit import common as _common
    judged = None
    if before is not None and source is not None:
        def judged(row, slot):
            return not kept_as_input(row, slot, texts, words, before, source)
    try:
        flags = flags_to_clear(texts, words, arch, judged)
    except UnnamedReuseBit as e:
        raise _common.refusal(UNNAMED_KIND, "%s: kernel %s: %s, so the reuse-flag check cannot tell a flag from "
                                            "an instruction field (#5908)" % (UNNAMED_KIND, kernel, e)) from None
    except UNAVAILABLE as e:
        raise unavailable(kernel, e) from None
    blocked = [(d, why) for d in flags for why in (cannot_clear(d),) if why]
    if blocked:
        d, why = blocked[0]
        raise _common.refusal(REFUSAL_KIND, (
            "%s: kernel %s: %s is %s, and its .reuse flag on %s in slot %s must go: %s (#5908). Drop .reuse "
            "from that operand%s" % (
                REFUSAL_KIND, kernel, _row(texts, d.row), why, reg_name(d.reg), SLOT_NAMES[d.slot],
                explain(d, texts),
                "" if len(blocked) == 1 else "; %d more such flag(s): %s" % (len(blocked) - 1, ", ".join(
                    "row %d slot %s" % (b.row, SLOT_NAMES[b.slot]) for b, _w in blocked[1:9])))))
    if not flags:
        return {}, None
    masks: Dict[int, int] = {}
    for d in flags:
        masks[d.row] = masks.get(d.row, 0) | 1 << d.slot
    new = {row: cleared_word(words[row], m) for row, m in masks.items()}
    if decode is None:
        from kerneltools.sassedit import sched as _sched
        sm = _sm_of(arch)       # None: the session's material, as sched.decode_texts reads it

        def decode(ws):
            return _sched.decode_texts(ws, sm)
    named = {row: ", ".join("%s in slot %s" % (reg_name(d.reg), SLOT_NAMES[d.slot]) for d in flags if d.row == row)
             for row in new}
    check_redecoded(texts, words, new, decode, kernel=kernel, named=named, joined=joined)
    note = {"kernel": kernel, "flags": [
        {"row": d.row, "register": reg_name(d.reg), "slot": SLOT_NAMES[d.slot],
         "reason": d.reason, "hand_written": bool(hand_written(d)), "why": explain(d, texts)} for d in flags]}
    return new, note


def nvdisasm_texts(words: Sequence[int], arch: str, *, kernel: str) -> List[str]:
    """nvdisasm's text of each word, for an arch with no operand schema; refuses (kind reuse_check_unavailable)
    when nvdisasm cannot read them. nvdisasm reads each word on its own, as if it sat at offset 0, so each
    PC-relative target gets its row's offset added (row i at 16 * i, sass_text.absolute_targets), as the decoder's
    texts give it (sched.decode_texts): row 33's '@!P6 BRA -0xe0' is '@!P6 BRA 0x130'."""
    from rsi_core import nvdisasm as _nvd
    from kerneltools.sassedit import common as _common
    try:
        texts = _nvd.words(list(words), arch)
    except (_nvd.Unavailable, _nvd.Error):
        texts = None
    if texts is None or any(t is None for t in texts):
        raise _common.refusal(UNAVAILABLE_KIND, (
            "%s: kernel %s: the reuse-flag check is unavailable (no operand schema for %s, and nvdisasm cannot read "
            "the kernel's rows), so no flag of the edit can be proven safe (#5908)" % (UNAVAILABLE_KIND, kernel, arch)))
    return _st.absolute_targets(texts)


def decoded_texts(words: Sequence[int], sm: int, *, kernel: str) -> Tuple[List[str], bool]:
    """The texts the check reads for ``words`` at SM ``sm``, and whether sass-isa has an operand schema for it:
    the scheduler's texts (sched.decode_texts), or, where sass-isa installs no schema for the SM (sm_86, sm_87:
    tools.schema_missing), nvdisasm's, with False. Any other decode that exits refuses (kind
    reuse_check_unavailable), because only a missing schema means there is no rule to judge with."""
    from kerneltools.sassedit import sched as _sched
    from kerneltools.sassedit import tools as _tools
    try:
        return _sched.decode_texts(list(words), sm), True
    except SystemExit as e:
        if not _tools.schema_missing(sm):
            raise unavailable(kernel, e) from None
    return nvdisasm_texts(words, _sched._sched_arch_for_sm(sm), kernel=kernel), False


def clear_without_schema(texts: Sequence[str], words: Sequence[int], arch: str, *, kernel: str,
                         before: Sequence[int], source: Sequence[Optional[int]],
                         cannot_clear: Callable[[int, int], Optional[str]],
                         joined: Optional[str] = None) -> Tuple[Dict[int, int], Optional[dict]]:
    """clear_stale for an arch with no operand schema (sm_86, sm_87), on nvdisasm's ``texts``
    (decoded_texts), where no flag can be judged: every flag in bits 122..124 whose window the edit touched
    (kept_as_input) is cleared, because clearing never changes a result. A set bit 125 in a touched window
    refuses (kind reuse_unnamed_bit), because no schema says whether it is a fourth flag or an instruction field
    there, and an untouched window keeps every bit. A DEPBAR's bits are no flags. ``cannot_clear(row, slot)``
    says why the flag's word must ship as it is (the caller's own word added the flag), which refuses (kind
    stale_reuse) instead. Every cleared word is read again with nvdisasm (check_redecoded, with ``joined``)."""
    from kerneltools.sassedit import common as _common
    why = "there is no operand schema for %s, so no flag can be judged; clearing never changes a result" % arch
    masks: Dict[int, int] = {}
    for i, w in enumerate(words):
        if root_of(texts[i]) == "DEPBAR":
            continue
        for slot in range(4):
            if not (w >> (REUSE_BIT0 + slot)) & 1 or kept_as_input(i, slot, texts, words, before, source):
                continue
            if slot == 3:
                raise _common.refusal(UNNAMED_KIND, (
                    "%s: kernel %s: bit %d of %s is set in a window the edit touched, and with no operand schema for "
                    "%s the reuse-flag check cannot tell a flag from an instruction field (#5908)" % (
                        UNNAMED_KIND, kernel, REUSE_BIT0 + slot, _row(texts, i), arch)))
            blocked = cannot_clear(i, slot)
            if blocked:
                raise _common.refusal(REFUSAL_KIND, (
                    "%s: kernel %s: %s is %s, and its .reuse flag in slot %s must go: %s (#5908). Drop .reuse from "
                    "that operand" % (REFUSAL_KIND, kernel, _row(texts, i), blocked, SLOT_NAMES[slot], why)))
            masks[i] = masks.get(i, 0) | 1 << slot
    if not masks:
        return {}, None
    new = {i: cleared_word(words[i], m) for i, m in masks.items()}
    named = {i: ", ".join("slot %s" % SLOT_NAMES[s] for s in range(3) if (m >> s) & 1) for i, m in masks.items()}
    check_redecoded(texts, words, new, lambda ws: nvdisasm_texts(ws, arch, kernel=kernel), kernel=kernel,
                    named=named, joined=joined)
    note = {"kernel": kernel, "flags": [
        {"row": i, "register": "?", "slot": SLOT_NAMES[s], "reason": "no_schema", "hand_written": False, "why": why}
        for i, m in sorted(masks.items()) for s in range(3) if (m >> s) & 1]}
    return new, note


def clear_words(words: Sequence[int], sm: int, *, kernel: str,
                cannot_clear: Callable[[Decision], Optional[str]] = lambda d: None,
                hand_written: Callable[[Decision], bool] = lambda d: False,
                before: Optional[Sequence[int]] = None,
                source: Optional[Sequence[Optional[int]]] = None) -> Tuple[Dict[int, int], Optional[dict]]:
    """What every writer runs on its kernel's words at SM ``sm``: clear_stale on the scheduler's texts, or
    clear_without_schema on nvdisasm's where sass-isa has no schema for the SM (decoded_texts), so a decoder that
    exits for another reason refuses (kind reuse_check_unavailable) instead of exiting. ``cannot_clear`` gets a
    Decision on both paths; on the no-schema one only its row and slot are known. Without ``before`` and
    ``source`` every flag is judged, as clear_stale does."""
    from kerneltools.sassedit import sched as _sched
    arch = _sched._sched_arch_for_sm(sm)
    texts, schema = decoded_texts(words, sm, kernel=kernel)
    if schema:
        return clear_stale(texts, words, arch, kernel=kernel, cannot_clear=cannot_clear, hand_written=hand_written,
                           before=before, source=source)
    if before is None or source is None:
        before, source = [], [None] * len(words)       # no input: every window counts as touched
    return clear_without_schema(texts, words, arch, kernel=kernel, before=before, source=source,
                                cannot_clear=lambda row, slot: cannot_clear(Decision(row, slot, -1, False,
                                                                                     "no_schema", row)))


def schema_identity(sm: Optional[int]) -> tuple:
    """What a judgement of a section's words at SM ``sm`` reads besides the words: the decoder's schema file and
    its signature, or ("nvdisasm",) where sass-isa has none (decoded_texts). A key part of
    cubin.refuse_connected_reuse's memo."""
    from kerneltools.sassedit import tools as _tools
    try:
        path = str(_tools.decode_schema(sm))
    except SystemExit:
        return ("nvdisasm",)
    return path, _identity.file_sig(path)


def clear_unchanged(texts: Sequence[str], words: Sequence[int], arch: str, *, kernel: str, changed: str,
                    schema: bool = True, cannot_clear: Callable[[Decision], Optional[str]] = lambda d: None
                    ) -> Tuple[Dict[int, int], Optional[dict]]:
    """clear_stale on .text.``kernel``, a section the edit of .text.``changed`` leaves as it is while one launch may
    run the two (cubin.connected_sections): ``{row: cleared word}`` and the note, as clear_stale returns them.
    Only a flag whose window reaches a transfer is judged (kept_as_input, the section being its own input),
    because a transfer may carry its entry into the changed rows or bring one back from them. A flag
    whose window ends at a drop ships as ptxas wrote it. ``cannot_clear`` refuses a flag as clear_stale's does,
    and a clear that changes how its word decodes refuses naming both sections (check_redecoded). ``schema``
    False (decoded_texts) judges as clear_without_schema does."""
    same = list(range(len(words)))
    if schema:
        return clear_stale(texts, words, arch, kernel=kernel, cannot_clear=cannot_clear, before=words, source=same,
                           joined=changed)
    return clear_without_schema(texts, words, arch, kernel=kernel, before=words, source=same, joined=changed,
                                cannot_clear=lambda row, slot: cannot_clear(Decision(row, slot, -1, False,
                                                                                     "no_schema", row)))


def refuse_unchanged(texts: Sequence[str], words: Sequence[int], arch: str, *, kernel: str, changed: str,
                     schema: bool = True) -> None:
    """Refuse (kind stale_reuse) when .text.``kernel``, which the edit ships as it is while one launch may run it with
    the changed section .text.``changed`` (cubin.refuse_connected_reuse), holds a flag clear_unchanged would
    clear: the edit cannot clear it."""
    why = ("in .text.%s, which this edit of .text.%s leaves as it is although one launch may run the two sections, so "
           "the edit cannot clear it" % (kernel, changed))
    clear_unchanged(texts, words, arch, kernel=kernel, changed=changed, schema=schema, cannot_clear=lambda d: why)


def shipped_stale(words: Sequence[int], sm: int, *, kernel: str, before: Sequence[int],
                  source: Sequence[Optional[int]]) -> Optional[dict]:
    """The backstop (the reported case's second row): the note naming each flag of kernel ``kernel``'s shipped ``words`` that the
    rule must clear and that still ships set, or None when there is none. It is clear_words run dry, judged against
    the edit's input ``before`` and row map ``source`` as every clearing route judges (kept_as_input), so words a
    clear already ran on give None, and so does ptxas's flag in a window the edit left as it was, unless a transfer
    lies in that window: in an edited kernel such a flag goes, as every clearing route clears it. A kernel the edit
    did not change is never judged (both callers skip it), and words with no flag set give None without loading the
    operand schema. Refuses as clear_words does when the check cannot run (kinds reuse_check_unavailable and
    reuse_unnamed_bit). Its two users are the shipped walk (sched_check.shipped_hazards, whose judging callers ran
    a clear with the same origins, so a finding there means two judgments of one edit disagree) and apply.reuse_gate,
    which judges the kernels an apply ships that no clear saw (plain apply, apply-redump, and the bins apply-project
    ships without assembling them)."""
    if not any((w >> REUSE_BIT0) & 0xF for w in words):
        return None
    return clear_words(words, sm, kernel=kernel, before=before, source=source)[1]


def shipped_refusal(note: dict, *, route: str, why: str) -> Exception:
    """The refusal (kind stale_reuse) of words that ``route`` would ship with the flags ``note`` names (shipped_stale),
    ``why`` saying why the route cannot clear them. The flags are named by a dry run's line (note_line's ``would``),
    which no identity gate reads."""
    from kerneltools.sassedit import common as _common
    return _common.refusal(REFUSAL_KIND, "%s: %s would ship .reuse flags the rule must clear (it %s), and %s; nothing "
                                         "written" % (REFUSAL_KIND, route, note_line(note, limit=8, would=True), why))


def note_line(note: dict, limit: Optional[int] = None, would: bool = False) -> str:
    """One line naming each flag a note cleared: the line an edit prints, every flag listed, which ktime's and
    SASS Trace's identity gates read (lineinfo_split ktime/reuse.stated_clears), and with ``limit`` the first
    ``limit`` flags only, for the edit's result line. A flag that names its function (the in-place function
    edit's, linked_edit) says ``in <function>`` after its slot. ``would``: a dry run's line, which says "would
    clear" and so is no line the identity gates read."""
    flags = list(note.get("flags") or ())
    shown = flags if limit is None else flags[:limit]
    return "%s %d .reuse flag(s) in %s that a later read could hit stale (#5908): %s" % (
        "would clear" if would else "cleared", len(flags), note.get("kernel"), ", ".join(
            "row %d %s slot %s%s%s" % (f["row"], f["register"], f["slot"],
                                       " in %s" % f["function"] if f.get("function") else "",
                                       " (hand-written)" if f.get("hand_written") else "")
            for f in shown) + (" ..." if len(shown) < len(flags) else ""))


def record_notes(notes, *, would: bool = False, show: bool = True, file=None) -> None:
    """Record (the session's ``reuse_cleared``) and print (note_line, to ``file``) each note of an edit's clears,
    which the edit does once its last gate that can refuse has passed, so a refused edit leaves no line an
    identity gate would read (cubin.patch_words, plan.record_reuse_notes, the control and one-row edits,
    reschedule). ``would``: a dry run's notes, recorded nowhere and printed as flags it would clear. ``show``
    False prints nothing (a JSON reply). A None note is skipped."""
    from kerneltools.sassedit import session as _session
    for note in notes:
        if note is None:
            continue
        if not would:
            _session.note_append("reuse_cleared", note)
        if show:
            _session.emit(note_line(note, would=would), file=file)
