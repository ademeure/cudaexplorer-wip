"""The reuse window and the port rule (E0521/E0526/E0531): which (port, register) keys a
reuse-flagged row caches and which later reads retire them, so no GPR-reading row of ours
lands between a producer and its reuser."""
from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

_REUSE_OPERAND = re.compile(r"R(\d+)\|?\.reuse\b")
_REUSE_MARK = re.compile(r"\.reuse\b")

_GPR_TOKEN = re.compile(r"(?<![A-Za-z_])R(\d+)\b")
_BARE_GPR = re.compile(r"^R(\d+|Z)$")

_PRED_OPERAND = re.compile(r"^!?P(T|R|\d)")

# Rows with a memory operand never end a window: an address register's port is not learned.
_MEM = "["

# Roots whose Ra, Rb, Rc (reuse bits 122/123/124) print in that order when the row shows
# exactly this many sources (a packed immediate or extra LUT immediate changes the count and
# names no port). A learned sample (``learn_ports``) overrides this.
_ABC_COUNT = {"FFMA": 3, "DFMA": 3, "HFMA2": 3, "IMAD": 3, "IADD3": 3,
              "LOP3": 4, "SHF": 3, "PRMT": 3, "LEA": 3}


def _operand_list(text: str):
    """-> ``(root, operands)``, the destination included: the operands in order, comma-separated, a memory
    operand whole. The schema's operand index counts the same way (word_ports)."""
    t = text.strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    parts = t.split(None, 1)
    root = parts[0] if parts else ""
    if len(parts) < 2:
        return root, []
    ops, depth, cur = [], 0, ""
    for ch in parts[1]:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            ops.append(cur)
            cur = ""
        else:
            cur += ch
    ops.append(cur)
    return root, [o.strip() for o in ops if o.strip()]


def _split_operands(text: str):
    """-> ``(root, operands)`` with the destination dropped: a bare first ``Rn``/``RZ``, or the
    second when a predicate destination leads. Store addresses and ``P0, PT`` are kept."""
    root, ops = _operand_list(text)
    if ops and _BARE_GPR.match(ops[0]):
        ops = ops[1:]
    elif len(ops) > 1 and _PRED_OPERAND.match(ops[0]) \
            and _BARE_GPR.match(ops[1]):
        ops = [ops[0]] + ops[2:]
    return root, ops


def drop_reuse(text: str) -> str:
    """``text`` without its ``.reuse`` marks: how nvdisasm prints the row with its flags clear."""
    return _REUSE_MARK.sub("", text)


#: the line apply-project prints for each kernel whose .reuse flags its check cleared (the reported case; kerneltools'
#: sassedit/reuse_cache.note_line), and one flag it lists
# (an older release's line also names an issue number before the colon)
_CLEARED_LINE = re.compile(r"cleared (\d+) \.reuse flag\(s\) in (.+?) that a later read could hit stale"
                           r"(?: \(#\d+\))?: (.*)$")
_CLEARED_FLAG = re.compile(r"row (\d+) \S+ slot ([ABCD])(?: \(hand-written\))?")


def stated_clears(apply_out: str, kernel: str) -> Optional[Dict[int, int]]:
    """{shipped row: slot mask (bit k = reuse bit 122 + k)} of every .reuse flag apply-project's check says it
    cleared in ``kernel``, over every line that names it: clearing a flag never changes a result, so
    the identity gates let those bits go and no other. None when such a line does not list every flag it
    counts, so the gates vouch for no clear of that kernel."""
    out: Dict[int, int] = {}
    for line in (apply_out or "").splitlines():
        m = _CLEARED_LINE.search(line.strip())
        if m is None or m.group(2) != kernel:
            continue
        parts = m.group(3).split(", ")
        flags = [_CLEARED_FLAG.fullmatch(p) for p in parts]
        if int(m.group(1)) != len(parts) or not all(flags):
            return None
        for f in flags:
            row = int(f.group(1))
            out[row] = out.get(row, 0) | 1 << "ABCD".index(f.group(2))
    return out


_GPR_BASE = re.compile(r"\bR(\d+|Z)\b")


def word_ports(arch: Optional[str], word: int, text: str) -> Optional[Dict[int, Tuple[int, int]]]:
    """{slot: (operand index, register (RZ = 255))} of each reuse port of ``word`` on ``arch``, ``text`` its decoded
    text: the ports kerneltools' stale-flag rule reads (kerneltools.sassedit.reuse_word_ports: the schema the
    decoder reads, plus PRMT's C port). The operand index is the schema's, from 0 at the destination, and it
    counts operands the text leaves out, so it orders a word's ports but does not say where one prints
    (marked_slots). None without an arch, when no variant routes the word, or when the schema cannot load."""
    if not arch:
        return None
    from kerneltools.sassedit import reuse_word_ports
    return reuse_word_ports(arch, word, text)


def _operand_register(op: str) -> Optional[int]:
    """The GPR (RZ = 255) a printed operand reads as itself, or None: a memory operand, a uniform register, a
    predicate, an immediate."""
    if _MEM in op:
        return None
    m = _GPR_BASE.search(op.replace(".reuse", ""))
    return None if m is None else 255 if m.group(1) == "Z" else int(m.group(1))


def marked_slots(text: str, ports: Dict[int, Tuple[int, int]]) -> Optional[int]:
    """The slot mask (bit k = reuse bit 122 + k) the .reuse marks of ``text`` flag, each named by its register:
    the port of ``ports`` ({slot: (operand index, register)}, word_ports) that reads the register the mark is on.
    Where several ports read that register, the mark names the one whose place among them, in the schema's
    operand order, is the mark's place among the printed operands that name the register, the destination
    left out when it names it too: ``IMAD R0, R2.reuse, R2, R4`` flags port A, and ``FFMA R15, R3.reuse, R18,
    R3.reuse`` ports A and C. None only where the text cannot name the slot: a mark on a register no port reads,
    or on one that several ports read while the text prints it another number of times."""
    ops = _operand_list(text)[1]
    regs = [_operand_register(op) for op in ops]
    mask = 0
    for i, op in enumerate(ops):
        if ".reuse" not in op:
            continue
        slots = [s for _at, s in sorted((at, s) for s, (at, r) in ports.items() if r == regs[i])]
        if regs[i] is None or not slots:
            return None
        if len(slots) > 1:
            places = [j for j, r in enumerate(regs) if r == regs[i]]
            if len(places) == len(slots) + 1 and places[0] == 0:
                places = places[1:]         # the destination
            if len(places) != len(slots) or i not in places:
                return None
            slots = [slots[places.index(i)]]
        mask |= 1 << slots[0]
    return mask


def gpr_sources(text: str) -> list:
    """GPR sources of one row as ``(slot, reg)`` in operand order. ``slot`` is the position
    among sources (predicates take none; memory, immediates and URs take one): the reuse
    port in text terms for a row with two or more sources (E0521: an entry is keyed by
    (slot, bank)). ``RZ``, ``UR`` and ``SR_`` names never match."""
    _root, ops = _split_operands(text)
    out, slot = [], 0
    for o in ops:
        if _PRED_OPERAND.match(o):
            continue
        for m in _GPR_TOKEN.finditer(o):
            out.append((slot, int(m.group(1))))
        slot += 1
    return out


def _sources(text: str):
    """-> ``(root, source operands)``, predicate operands dropped."""
    root, ops = _split_operands(text)
    return root, [o for o in ops if not _PRED_OPERAND.match(o)]


def _form(root: str, srcs) -> tuple:
    """The encoding form a row shows: its full mnemonic (F2FP.F16.F32.PACK_AB reads A/B,
    .MERGE_C B/C) and the kind of each source (R, U, c, I or other). Rows of one form use the
    same ports; HFMA2's packed immediate printing as two operands is its own form."""
    kinds = []
    for o in srcs:
        kinds.append("R" if _GPR_TOKEN.search(o) or re.match(r"^[-|~]*RZ", o)
                     else "U" if re.search(r"(?<![A-Za-z_])UR(\d+|Z)\b", o)
                     else "c" if o.startswith("c[") or "c[" in o
                     else "I")
    return (root, tuple(kinds))


def _predicated(text: str) -> bool:
    """Is the row guarded (``@P0``, ``@!P1``, ``@UP2``)? Its reads are possible, not certain."""
    return text.lstrip().startswith("@")


def _reuse_positions(srcs) -> list:
    return [i for i, o in enumerate(srcs) if ".reuse" in o]


def learn_ports(texts, flagged) -> dict:
    """The port rule, second tier: which port each source position of a form takes, learned
    from the kernel's own reuse-flagged rows (a text position is not a port: FADD R,R,R reads
    A/C, F2FP.MERGE_C B/C, MOV B). A row with as many ``.reuse`` operands as nibble bits
    (bit k = port k) is an exact sample: nvdisasm prints in port order, so flagged positions
    take flagged ports ascending. -> {form: {position: port}}; forms whose samples disagree
    are dropped. Never a hand table: an unsampled form names no port and ends no window
    (ending late costs a courier anchor, ending early breaks the reuse law).
    ``schema_ports`` comes first; this answers where the schema is silent."""
    samples, bad = {}, set()
    for text, flags in zip(texts, flagged):
        if isinstance(flags, bool) or not isinstance(flags, int) or not flags:
            continue
        ports = [k for k in range(4) if (int(flags) >> k) & 1]
        root, srcs = _sources(text)
        poss = _reuse_positions(srcs)
        if not poss or len(ports) != len(poss):
            continue
        form = _form(root, srcs)
        d = samples.setdefault(form, {})
        for pos, port in zip(poss, ports):
            if d.get(pos, port) != port:
                bad.add(form)
            d[pos] = port
    return {k: v for k, v in samples.items() if k not in bad}


def schema_producer_keys(text: str, flags, named):
    """The keys a reuse-flagged row caches, from its schema-named ports: the ports set in the
    nibble, or with a bool flag those of the registers marked ``.reuse``. None (fail closed)
    when a flagged bit has no named port or nibble and text disagree."""
    marked = {int(m) for m in _REUSE_OPERAND.findall(text)}
    if isinstance(flags, bool) or not isinstance(flags, int):
        keys = {(p, r) for p, r in named if r in marked}
        if not marked or {r for _, r in keys} != marked:
            return None
        return keys
    bits = {k for k in range(4) if (int(flags) >> k) & 1}
    keys = {(p, r) for p, r in named if p in bits}
    if {p for p, _ in keys} != bits:
        return None
    if marked and {r for _, r in keys} != marked:
        return None
    return keys or None


def port_map(root: str, srcs, ports=None):
    """``{position: port}`` for a row's form: learned samples first, then the a/b/c rule for a
    root of that class showing exactly its count. A contradicting sample drops the rule."""
    learned = (ports or {}).get(_form(root, srcs)) or {}
    m = {}
    if _ABC_COUNT.get(root.split(".")[0]) == len(srcs):
        m = {0: 0, 1: 1, 2: 2}
        if any(m.get(p) not in (None, q) for p, q in learned.items()):
            m = {}
    m.update(learned)
    return m


def reuse_keys(text: str, ports=None):
    """The (port, register) keys a row reads, from ``port_map``; None when it names none or the
    row has a memory operand. Unnamed positions are left out (they never end a window)."""
    if _MEM in text:
        return None
    root, srcs = _sources(text)
    m = port_map(root, srcs, ports)
    if not m:
        return None
    return {(m[pos], reg) for pos, reg in gpr_sources(text) if pos in m}


def producer_keys(text: str, flags, ports=None):
    """The (port, register) keys a reuse-flagged row caches, or None (the window runs to the
    next stop). From ``port_map`` when it names every ``.reuse`` position, else from the
    nibble: flagged ports ascending pair with the ``.reuse`` registers in text order when the
    counts agree."""
    root, srcs = _sources(text)
    poss = _reuse_positions(srcs)
    regs = []
    for p in poss:
        m = _GPR_TOKEN.search(srcs[p])
        if m is None:
            return None
        regs.append(int(m.group(1)))
    if not regs or _MEM in text:
        return None
    m = port_map(root, srcs, ports)
    if m and all(p in m for p in poss):
        return {(m[p], r) for p, r in zip(poss, regs)}
    if isinstance(flags, bool) or not isinstance(flags, int):
        return None
    bits = [k for k in range(4) if (int(flags) >> k) & 1]
    if len(bits) != len(regs):
        return None
    return set(zip(bits, regs))


def _bank(reg: int) -> int:
    """The register-file bank of ``Rn``: ``n mod 2`` (E0521; sm_89 E0084, sm_120a E0085)."""
    return int(reg) & 1


# The entry of a flagged row whose keys no tier names: nothing retires it (fail closed).
_UNNAMED = ("?", None)


def _retires(pending, keys) -> None:
    """Drop from ``pending`` every key a row's guaranteed reads resolve: same port and same
    bank (E0526/E0531: an entry is per (slot, bank), and any read of that key replaces it)."""
    if not pending or not keys:
        return
    hit = {(p, _bank(r)) for p, r in keys}
    pending.difference_update({(p, r) for p, r in pending
                               if p != "?" and (p, _bank(r)) in hit})


def _flow_args(texts, flagged, stops, succ, named, cleared):
    """Per row: the keys its guaranteed reads retire (None for a guarded row or an unnamed
    port), the keys it caches (None when unflagged or ``cleared``), its predecessors, and the
    stops (none over a CFG). Ports come from ``flagged`` as given, so a row whose flags ktime
    clears still teaches its form's ports."""
    n = len(texts)
    if succ is None:
        succ = [(r + 1,) for r in range(n - 1)] + [()] * min(n, 1)
    else:
        stops = None
    if len(succ) != n or (named is not None and len(named) != n):
        raise ValueError(f"succ ({len(succ)}) / named / texts ({n}) lengths differ")
    ports = learn_ports(texts, flagged)
    reads, cached, preds = [None] * n, [None] * n, [[] for _ in range(n)]
    for r in range(n):
        own = named is not None and named[r] is not None
        if not _predicated(texts[r]):
            reads[r] = set(named[r]) if own else reuse_keys(texts[r], ports)
        if flagged[r] and r not in cleared:
            keys = (schema_producer_keys(texts[r], flagged[r], named[r]) if own
                    else producer_keys(texts[r], flagged[r], ports))
            cached[r] = frozenset(keys or {_UNNAMED})
        for s in succ[r]:
            if 0 <= s < n:
                preds[s].append(r)
    return reads, cached, succ, preds, stops


def reuse_flow(texts, flagged, succ, named=None, cleared=()) -> list:
    """The reuse window over the CFG: the entry stays live along a guarded branch's not-taken
    path and into a branch target, where ``reuse_windows``' text scan ended it. ``succ[r]``:
    rows control can reach right after ``r`` (the driver's ``reuse_successors``)."""
    return reuse_windows(texts, flagged, None, named, succ, cleared)


def reuse_windows(texts, flagged, stops, named=None, succ=None, cleared=()) -> list:
    """The reuse window (E0526): a reuse-flagged row's cached operand stays live until the next
    read of the same (slot, bank) key. Reads of other keys keep it, a read in another slot
    keeps it (E0521), and writes never clear it (E0532). So no GPR-reading row of ours may sit
    anywhere between the flagged row and its last reuser.

    Returns ``inside[k]``: an insert right before row ``k`` sits in a live window. A window
    opens after a flagged row and runs until every ``.reuse`` key is read again in the same
    port, or through the first ``stops[r]`` row inclusive, else to the end. With ``succ`` it
    follows the CFG instead (``reuse_flow``): a forward union dataflow, live_out[r] = live_in[r]
    minus the keys row r retires plus the keys it caches, and row 0 starts empty.

    Keys come from the port rule: ``named`` (schema_ports) first, ending a window exactly when
    a pending key is read; rows the schema is silent on use the learned ports, then the a/b/c
    rule. A flagged row with unnameable keys opens a window to the next stop. A predicated
    read never retires a key (no silicon fact says a predicated-off row reads), but a
    predicated flagged row still opens a window. ``cleared``: rows whose flags ktime clears,
    which cache nothing; ``window_rows`` names the rows behind one ``inside[k]``."""
    reads, cached, succ, preds, stops = _flow_args(texts, flagged, stops, succ, named, cleared)
    n = len(texts)
    live_out, inside = [frozenset()] * n, [False] * n
    work, in_work = list(range(n)), [True] * n
    while work:
        r = work.pop(0)
        in_work[r] = False
        live = set().union(*(live_out[p] for p in preds[r]))
        inside[r] = bool(live)
        if stops and stops[r]:
            live = set()
        _retires(live, reads[r])
        lo = frozenset(live | (cached[r] or frozenset()))
        if lo != live_out[r]:
            live_out[r] = lo
            for s in succ[r]:
                if 0 <= s < n and not in_work[s]:
                    in_work[s] = True
                    work.append(s)
    return inside


def window_rows(texts, flagged, stops, k, named=None, succ=None, cleared=()) -> frozenset:
    """The flagged rows behind ``inside[k]`` of ``reuse_windows`` (same arguments): an insert
    right before row ``k`` would split each from a possible reuser. A walk back from k that
    carries the (port, bank) classes the rows passed retire: a flagged row counts when one of
    its keys is not among them. A row is visited once per set of classes, so it stays linear."""
    if not 0 <= k < len(texts):
        return frozenset()
    reads, cached, _succ, preds, stops = _flow_args(texts, flagged, stops, succ, named, cleared)
    bit = {}

    def mask(keys) -> int:
        return sum({1 << bit.setdefault((p, _bank(g)), len(bit))
                    for p, g in keys or () if p != "?"})
    seen, found = [[] for _ in texts], set()
    work = [(r, 0) for r in preds[k]]
    while work:
        r, s = work.pop()
        if any(t & s == t for t in seen[r]):
            continue
        seen[r].append(s)
        if cached[r] and (_UNNAMED in cached[r] or any(not mask((e,)) & s for e in cached[r])):
            found.add(r)
        if not (stops and stops[r]):
            work.extend((q, s | mask(reads[r])) for q in preds[r])
    return frozenset(found)
