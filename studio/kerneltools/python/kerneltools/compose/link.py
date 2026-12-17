"""Lay out and link one composition.

The composed text is the shell's text without its placeholders, then one generated program per placeholder, then
the walk entries, then one copy of each template's functions (its unit) that a program calls into. Each copy sits a
multiple of 128 bytes from where it was, so its branches, calls and jump tables stay right; its returns, baked return
addresses and constant reads are rewritten, and the rewritten rows are assembled in one batch. A walked unit also
has a landing every so many bytes (section 11), so every PC-relative operand and jump-table entry that crosses one
is re-targeted too.

A program's rows hold nothing across a call: every function is argument-free and may write every register below
its cap, so a program re-reads what it needs from shared memory after each call.
"""
from __future__ import annotations

import bisect
import os
import re
from dataclasses import dataclass, field
from typing import NamedTuple

from kerneltools.compose import contract, live
from kerneltools.compose import sass as S
from kerneltools.compose import spec as SP
from kerneltools.compose.source import SMEM_BASE, Refused, Source
from rsi_core import ctrl
from rsi_core.sass_text import PCREL_RE

ALIGN = 128
ALL = 0x3f              # a wait on all six scoreboards
NPRED = 7               # P0 to P6: a program holds nothing across a call, so its predicates are all its own
#: the search's cost model (plan_search), in the time a test's compare and branch take in a burst (about 2.5
#: cycles on sm_100a): a taken branch starts a new burst, whose first branch waits 13 cycles for its compare
TEST, TAKEN = 1, 5
WALK_RETURN = "R2"      # where a walk entry takes its return address (its RET reads R2 and R3)
_UP = re.compile(r"\bUP([0-6])\b")
_BRX = re.compile(r"^(?:@!?U?P[0-7T]\s+)?BRX\s+(R\d+)\s+(-?0x[0-9a-f]+)\s*;?$")
_REUSE = re.compile(r"\.reuse\b")
_C2_LOAD = re.compile(r"^LDC\s+(R\d+),\s+c\[0x2\]\[R\d+(?:\+(0x[0-9a-f]+))?\]\s*;?$")
#: how ptxas changes a warpgroup's register budget: a DEALLOC, or a TRY_ALLOC that a BRA.U retries until it holds
_SETMAXREG = re.compile(r"^USETMAXREG\.(DEALLOC|TRY_ALLOC)\.CTAPOOL\s+(?:(UP[0-6]),\s+)?(0x[0-9a-f]+)\s*;?$")


@dataclass
class Unit:
    """One template's functions, copied as one block (source.py)."""
    name: str                                       # its cubin's stem, unique among the units
    source: object
    start: int
    end: int
    kinds: set = field(default_factory=set)         # the kinds of warp whose programs call into it
    bakes: set = field(default_factory=set)         # rows (from start) whose literal is an internal return address
    at: int = -1                                    # the composed offset of its first row (or landing)
    words: list = None                              # its composed words, landings included
    changed: dict = field(default_factory=dict)     # row (from start) -> the text it was rewritten to
    walk: tuple = (0, 0)                            # (every, parts) of its walk (spec.py), (0, 0) for none
    landings: list = field(default_factory=list)    # the rows (from start) a walk landing goes before, ascending
    parts: list = field(default_factory=list)       # the first landing of each part of its walk
    landing_texts: list = field(default_factory=list)
    unreused: set = field(default_factory=set)      # rows (from start) before a landing, their reuse flags cleared

    @property
    def size(self) -> int:
        """Its source bytes."""
        return self.end - self.start

    @property
    def span(self) -> int:
        """Its bytes in the composed text, landings included."""
        return self.size + len(self.landings) * S.ROW

    def pc(self, i: int) -> int:
        """The composed offset of its row ``i`` (from start), after the landings that go before it."""
        return self.at + (i + bisect.bisect_right(self.landings, i)) * S.ROW

    def landing_at(self, j: int) -> int:
        return self.at + (self.landings[j] + j) * S.ROW

    def part_of(self, j: int) -> int:
        """The part of the walk whose chain holds landing ``j``."""
        return bisect.bisect_right(self.parts, j) - 1


@dataclass
class Copy:
    """A function the programs call: an entry into its unit's copy."""
    name: str
    tree: object
    allow: tuple
    unit: Unit
    kinds: set = field(default_factory=set)         # the kinds of warp whose programs call it
    convention: frozenset = frozenset()             # where it reads its return address: registers, S<off> slots
    bakes: frozenset = frozenset()                  # rows (from the unit's start) whose literal is a return address
    unset_reads: frozenset = frozenset()            # may be read before written (the liveness's report)

    @property
    def entry_at(self) -> int:
        return self.unit.pc((self.tree.entry.offset - self.unit.start) // S.ROW)


class Generated(NamedTuple):
    """One program in the composed text."""
    at: int
    words: list
    texts: list
    calls: dict                         # the pc of each CALL -> the function it calls, or its walk entry's key
    lines: list                         # each row's line in the programs' listing (Composition.listing)


@dataclass
class Row:
    """A generated row: its text, with ``{t}`` for a label the layout fills, and its control fields. A program row's
    ``stall`` is the least it may take, which ``_controls`` raises to what the scheduler of record needs; a walk
    entry's is its stall (``_controls`` raises it only where a set-to-wait window needs it)."""
    text: str
    stall: int = 1
    wait: int = 0
    wbar: int = 7
    rbar: int = 7
    target: tuple | None = None         # a label: the row's {t} becomes its displacement (or, ``abs``, its offset)
    abs: bool = False
    label: tuple | None = None          # a label bound to this row (a row with no text binds it to the next row)
    line: int = 0                       # the line of the programs' listing it was generated from


class Composition:
    """Everything ``cuda-edit compose`` and the manifest need, built by ``link``."""

    def __init__(self, spec, rw):
        self.spec, self.arch, self.rw = spec, spec.arch, rw
        self.shell = Source(spec.shell, spec.arch)
        if self.shell.kernel != spec.kernel:
            raise Refused(f"{spec.shell}: its kernel is {self.shell.kernel}, the spec names {spec.kernel}")
        self.sources = {}
        self.units = {}                 # cubin path -> Unit
        self.copies = {}                # function name -> Copy
        self.programs = {}              # kind -> Generated
        self.walks = {}                 # (unit name, part) -> Generated: the walk entry a walk step calls
        self.upw = None                 # the walk's uniform predicate, when a unit is walked (section 11)
        self.frames = {}                # kind -> the frame its program allocates for what it calls
        self.labels = {}                # ("program", kind, n), ("fn", name) or ("kernel",) -> offset
        self.searches = {}              # kind -> each dispatch's search: its entries' tests and taken branches
        # the programs' listing, one line per step of the spec, which each generated row points at (emit.py)
        self.listing = [f"// The programs of {spec.kernel}, generated by kerneltools.compose from "
                        f"{os.path.basename(spec.path)}. Do not edit.",
                        "// A line for each step of the spec; the composed kernel's rows for it point at it.", ""]

    def source(self, path) -> Source:
        if path not in self.sources:
            self.sources[path] = Source(path, self.arch)
        return self.sources[path]

    def unit(self, src) -> Unit:
        if src.path not in self.units:
            stem = os.path.splitext(os.path.basename(src.path))[0]
            name, k = stem, 1
            while any(u.name == name for u in self.units.values()):
                k += 1
                name = f"{stem}{k}"
            self.units[src.path] = Unit(name, src, *src.unit)
        return self.units[src.path]

    # -- planning -----------------------------------------------------------------------------------------------

    def plan(self) -> None:
        """One copy of each template unit a program calls into, each function checked against the contract at
        every cap it runs at."""
        for program in self.spec.programs:
            for fn in SP.calls(program.steps):
                if fn not in self.copies:
                    f = self.spec.functions[fn]
                    src = self.source(f["cubin"])
                    self.copies[fn] = Copy(fn, src.tree(f["symbol"]), f["allow"], self.unit(src))
                self.copies[fn].kinds.add(program.kind)
                self.copies[fn].unit.kinds.add(program.kind)
        for program in self.spec.programs:
            for w in SP.walks(program.steps):
                if w.fn not in self.copies:
                    raise Refused(f"program {program.kind} walks {w.fn}, which no program calls")
        caps = {p.kind: p.cap for p in self.spec.programs}
        for copy in self.copies.values():
            inspect(copy, {k: caps[k] for k in copy.kinds}, self.rw)
            copy.unit.bakes |= copy.bakes
            walk = self.spec.functions[copy.name]["walk"]
            if walk[0] and copy.unit.walk[0] and walk != copy.unit.walk:
                raise Refused(f"{copy.name} asks for a walk of {walk}, another function of its unit "
                              f"{copy.unit.name} for {copy.unit.walk} (every, parts)")
            copy.unit.walk = walk if walk[0] else copy.unit.walk
        walked = [u for u in self.units.values() if u.walk[0]]
        if walked:
            self.upw = free_predicate(self.shell, self.units.values())
        for unit in walked:
            place_landings(unit, [c for c in self.copies.values() if c.unit is unit])

    # -- banks --------------------------------------------------------------------------------------------------

    def banks(self) -> None:
        """The composed kernel's jump tables (c[0x2]) and ``__constant__`` data (c[0x3]): the shell's, then each
        unit's appended once, every block on 16 bytes."""
        shell = self.shell
        self.const2 = bytearray(shell.section(".nv.constant2." + shell.kernel))
        self.const3 = bytearray(shell.section(".nv.constant3"))
        self.c2_base, self.c3_base, self.c3_symbols = {}, {}, []
        for unit in self.units.values():
            src = unit.source
            table = src.section(".nv.constant2." + src.kernel)
            if unit.landings and table:
                table = retarget_tables(unit, table)
            self.c2_base[src.path] = _append(self.const2, table, 16) if table else 0
            data = src.section(".nv.constant3")
            self.c3_base[src.path] = _append(self.const3, data, 16) if data else 0
            for sym in src.const3.values():
                self.c3_symbols.append((f"{unit.name}.{sym.name}", self.c3_base[src.path] + sym.offset, sym.size))
        for bank in (self.const2, self.const3):     # cuda-edit writes a bank of whole words; nvcc's may end short
            bank.extend(bytes(-len(bank) % 4))

    # -- programs -----------------------------------------------------------------------------------------------

    def placeholders(self) -> dict:
        """kind -> (the placeholder function, the one shell row that calls it). The call must be the shell's last
        act for its warps: an unguarded EXIT follows it, so the shell keeps nothing in registers across it. Its
        warps must hold at least the program's cap of registers there."""
        if self.shell.frame % 16:
            raise Refused(f"{self.spec.shell}: the shell's frame is {self.shell.frame} bytes, not a multiple of 16, so "
                          f"the programs' frames below it would misalign the copies' 128-bit spills")
        out = {}
        for program in self.spec.programs:
            fn = next((f for f in self.shell.functions if program.placeholder in (f.name, f.symbol)), None)
            if fn is None:
                raise Refused(f"{self.spec.shell}: no placeholder {program.placeholder} for program {program.kind}")
            sites = [r for r in range(len(self.shell.words)) if self.shell.call_target(r) == fn.offset]
            if len(sites) != 1:
                raise Refused(f"{self.spec.shell}: {len(sites)} calls of the placeholder {fn.name}; a program "
                              f"returns to one place")
            after = self.shell.texts[sites[0] + 1]
            if S.root(after) != "EXIT" or live.guard_of(after) is not None:
                raise Refused(f"{self.spec.shell}: the call of {fn.name} at 0x{sites[0] * S.ROW:x} is followed by "
                              f"{after!r}, not EXIT: the shell may keep registers live across it, which the "
                              f"program's calls overwrite")
            have = budget(self.shell, sites[0])
            if program.cap > have:
                raise Refused(f"{self.spec.shell}: program {program.kind} runs its functions at {program.cap} "
                              f"registers, but the shell's warps call {fn.name} holding {have}")
            out[program.kind] = (fn, sites[0])
        return out

    def program(self, program, shell_return: int) -> list:
        """The rows of one program: its frame, its steps, its return to the shell."""
        kind = program.kind
        frame = max((u.source.frame for u in self.units.values() if kind in u.kinds), default=0)
        frame = self.frames[kind] = -(-frame // 16) * 16
        g = _Gen(self, program)
        g.note(f"program {kind}: in place of {program.placeholder}, at {program.cap} registers"
               + (f", its frame 0x{frame:x} bytes" if frame else ""), depth=0)
        if self.upw:     # no landing is taken outside a walk entry (section 11)
            g.add(Row(f"UISETP.NE.U32.AND {self.upw}, UPT, URZ, URZ, UPT"))
        if frame:
            g.add(Row(f"IADD3 R1, PT, PT, R1, -{S.fmt(frame)}, RZ"))
        g.steps(program.steps, exit_label=None, depth=1)
        g.note("return to the shell", depth=1)
        if frame:
            g.add(Row(f"IADD3 R1, PT, PT, R1, {S.fmt(frame)}, RZ", wait=ALL))
        g.add(Row(f"MOV R8, {S.fmt(shell_return)}", wait=0 if frame else ALL), Row("IMAD.MOV.U32 R9, RZ, RZ, 0x0"),
              Row("RET.REL.NODEC R8 {t}", target=("kernel",)))
        self.listing.append("")
        self.searches[kind] = g.searches
        return g.rows

    def walk_entry(self, unit, part: int) -> list:
        """The rows a walk step calls for one part of a unit's walk, with its return address in R2: set UPw,
        branch to the part's first landing, and where the part's last landing comes back, zero the return
        address's high word, clear UPw and return."""
        first = unit.parts[part]
        last = (unit.parts + [len(unit.landings)])[part + 1] - 1
        self.listing.append(f"walk {unit.name} part {part}: in place of a call, set {self.upw}, branch through "
                            f"landings {first} to {last} of {len(unit.landings)}, each at most "
                            f"0x{unit.walk[0]:x} bytes after the one before, clear {self.upw} and return")
        line = len(self.listing)
        # The scheduler of record's floors on sm_100a: a landing reads UPw 9 cycles after its write at the
        # earliest, and a write of UPw comes 5 cycles after a landing's read; the zeroing of R3 spends those on
        # the way back, and the clear's stall the 9 before whatever reads UPw after the return.
        return [Row(f"UISETP.EQ.U32.AND {self.upw}, UPT, URZ, URZ, UPT", stall=6, line=line),
                Row("BRA {t}", stall=5, target=("landing", unit.name, first), line=line),
                Row("IMAD.MOV.U32 R3, RZ, RZ, 0x0", stall=4, line=line, label=("walk-back", unit.name, part)),
                Row(f"UISETP.NE.U32.AND {self.upw}, UPT, URZ, URZ, UPT", stall=4, line=line),
                Row("RET.REL.NODEC R2 {t}", stall=5, target=("kernel",), line=line)]


def callee(copies, key) -> tuple:
    """``(label, return convention)`` of what a program calls: a function by name (one of ``copies``), or a walk
    entry, ``("walk", unit, part)``."""
    if isinstance(key, tuple):
        return key, frozenset({WALK_RETURN})
    return ("fn", key), copies[key].convention


def predicates_named(text: str) -> set:
    """The uniform predicates (0 to 6) a row names: ``UPR`` names them all."""
    return set(range(7)) if re.search(r"\bUPR\b", text) else {int(k) for k in _UP.findall(text)}


def free_predicate(shell, units) -> str:
    """The walk's uniform predicate UPw: the highest that no row of the shell or of any unit names, so only the
    programs' entries, the walk entries and the landings name it."""
    named = set()
    for texts in [shell.texts] + [u.source.texts[u.start // S.ROW:u.end // S.ROW] for u in units]:
        for t in texts:
            named |= predicates_named(t)
    free = [k for k in range(7) if k not in named]
    if not free:
        raise Refused("every uniform predicate UP0 to UP6 is named by a row of the shell or of a unit, so none "
                      "is free to hold a walk's landings false outside a walk")
    return f"UP{free[-1]}"


def place_landings(unit, copies) -> None:
    """Where the unit's walk landings go (SASS_COMPOSE.md section 11): before its first row, then each at most
    ``every`` bytes after the one before, the last within ``every`` bytes of the unit's end. A landing takes the
    last spot in that reach's second half that normal execution never falls into: before a function's first row,
    a row the row before never falls through to (``live.falls_through``: an unconditional branch, a RET), or a row
    of a function that no copy's tree holds. Failing that, the last spot there where a landing changes only time:
    between two rows of a block, the row before keeping nothing in the reuse cache for the row after. Failing both,
    the same in the reach's first half, and failing that the last spot of the reach after a row that does keep an
    operand in the reuse cache, whose reuse flags relocate clears (the row after then reads its operands from the
    register file, which costs only time). Never after a BAR: the scheduler of record's floor after a BAR counts the
    next row's own stall, which a landing's is too short for. A reach with no spot refuses. The landings are then
    cut into the walk's parts, chains of near-equal length."""
    src, base, n = unit.source, unit.start // S.ROW, unit.size // S.ROW
    reach = unit.walk[0] // S.ROW               # composed rows from one landing to the next, itself included
    with live.kept():
        fns = live.functions(src, unit.name, sorted({c.tree.entry.offset for c in copies}))
    owner = {r: fn for fn in fns for r in fn.rows}

    def spot(i) -> int:     # before unit row i: 3 never fallen into, 2 only time, 1 once its reuse is cleared, 0 none
        r = base + i
        fn = owner.get(r)
        if fn is None or r == fn.rows[0] or not live.falls_through(src.texts[r - 1]):
            return 3
        if S.root(src.texts[r - 1]) == "BAR":
            return 0
        return 1 if ctrl.get(src.words[r - 1], "reuse") else 2

    for r in range(base, base + n):
        if r in owner and S.root(src.texts[r]) == "LEPC":
            raise Refused(f"{unit.name}: row 0x{r * S.ROW:x} reads its own pc, which the walk's landings move: "
                          f"{src.texts[r]!r}")
    unit.landings, s = [0], 0
    while n - s + 1 > reach:
        # a spot that changes only time first, then the reach's second half, then the better spot, then the later
        best = max(((spot(t) >= 2, t > s + reach // 2, spot(t), t) for t in range(s + 1, s + reach) if spot(t)),
                   default=None)
        if best is None:
            raise Refused(f"{unit.name}: no row from 0x{unit.start + (s + 1) * S.ROW:x} to "
                          f"0x{unit.start + (s + reach - 1) * S.ROW:x} can take a walk landing, since each follows "
                          f"a BAR")
        s = best[3]
        unit.landings.append(s)
    unit.unreused = {i - 1 for i in unit.landings[1:] if ctrl.get(src.words[base + i - 1], "reuse")}
    parts, m = unit.walk[1], len(unit.landings)
    if parts > m:
        raise Refused(f"{unit.name}: a walk of {parts} parts, but its {unit.size} bytes take only {m} landing(s) "
                      f"every 0x{unit.walk[0]:x} bytes")
    unit.parts = [p * m // parts for p in range(parts)]


def jump_table_rows(unit) -> dict:
    """``{BRX row: (its LDC's row, the c[0x2] offset of its table, [its targets])}`` for the unit's indirect
    branches. ptxas reads a table with the nearest ``LDC Rt, c[0x2][Ri+imm]`` before the ``BRX Rt`` in its
    function (cuda-edit compose holds the same rule); another shape refuses."""
    src, out = unit.source, {}
    targets = live.jump_targets(src)
    starts = {f.offset // S.ROW for f in src.functions}
    for r in range(unit.start // S.ROW, unit.end // S.ROW):
        if S.root(src.texts[r]) not in ("BRX", "BRXU"):
            continue
        m = _BRX.match(src.texts[r])
        k = r
        while m and k not in starts and not any(b == 2 for b, *_ in S.const_refs(src.texts[k - 1])):
            k -= 1
        load = m and k not in starts and _C2_LOAD.match(src.texts[k - 1])
        if not load or load.group(1) != m.group(1) or r * S.ROW not in targets:
            raise Refused(f"{unit.name}: row 0x{r * S.ROW:x} branches through a jump table the composer cannot "
                          f"find (a plain LDC of its register from c[0x2] before it, and its record): "
                          f"{src.texts[r]!r}")
        out[r] = (k - 1, int(load.group(2) or "0", 16), targets[r * S.ROW])
    return out


def retarget_tables(unit, table: bytes) -> bytes:
    """The unit's jump tables with each entry moved across the walk's landings. An entry is what ``BRX Rt d``
    adds to the pc after it and ``d`` to reach a target (cuda-edit's jumptable.rs), so it changes by as much as
    the distance between them."""
    src, out, done = unit.source, bytearray(table), {}
    for r, (_load, off, targets) in jump_table_rows(unit).items():
        d = int(_BRX.match(src.texts[r]).group(2), 16) + S.ROW
        for k, t in enumerate(targets):
            at = off + 4 * k
            if (r * S.ROW + d + int.from_bytes(table[at:at + 4], "little")) % (1 << 32) != t:
                raise Refused(f"{unit.name}: the jump table of row 0x{r * S.ROW:x} does not hold 0x{t:x}, its "
                              f"record's target, at c[0x2][0x{at:x}]")
            word = (unit.pc((t - unit.start) // S.ROW) - unit.pc(r - unit.start // S.ROW) - d) % (1 << 32)
            if done.setdefault(at, word) != word:
                raise Refused(f"{unit.name}: two indirect branches read c[0x2][0x{at:x}] for different targets")
            out[at:at + 4] = word.to_bytes(4, "little")
    return bytes(out)


def inspect(copy, caps: dict, rw) -> None:
    """Find the copy's return convention and its baked returns, and check it against the contract at ``caps``
    (each kind of warp that calls it -> its register cap)."""
    tree = copy.tree
    with live.kept():                   # the analyses below walk the tree's functions several times
        copy.bakes, copy.convention = live.return_sources(tree, rw)
        returns = {(tree.start // S.ROW + i + 1) * S.ROW for i, t in enumerate(tree.texts()) if S.root(t) == "CALL"}
        for i in copy.bakes:
            imm = int(S.MOV_LIT.match(tree.texts()[i]).group("imm"), 16)
            if imm not in returns:
                raise Refused(f"{tree.name}: row 0x{tree.start + i * S.ROW:x} bakes the return address 0x{imm:x}, "
                              f"which is no row after a call inside it: the function returns to its template by "
                              f"a constant (call it from two sites in its template)")
        contract.check(copy, caps, rw)


def budget(shell, site: int) -> int:
    """The registers the shell's warps hold at row ``site``: the fewest over the paths from the kernel's entry, each
    path's last USETMAXREG (a DEALLOC, or a TRY_ALLOC reached through the fallthrough of the BRA.U that retries it,
    so it held), or the kernel's EIATTR_REGCOUNT where none comes first. The kernel's own rows must make the call,
    and no function they call on the way may change the budget."""
    where = f"{shell.path}: {shell.kernel}"
    fn = live.kernel_rows(shell, where)
    if site not in fn.pred:
        raise Refused(f"{where}: the placeholder call at 0x{site * S.ROW:x} is inside one of the shell's functions; "
                      f"the composer reads the register budget only along the kernel's own rows")
    found, seen, work = set(), {site}, [site]
    while work:
        r = work.pop()
        if r == fn.rows[0]:
            found.add(shell.regcount)
        for p in fn.pred[r]:
            if p in fn.calls:
                changes = [k for f in live.functions(shell, where, [fn.calls[p]]) for k in f.rows
                           if S.root(shell.texts[k]) == "USETMAXREG"]
                if changes:
                    raise Refused(f"{where}: the call at 0x{p * S.ROW:x} runs a function that changes the register "
                                  f"budget at 0x{changes[0] * S.ROW:x}, which the composer does not read: "
                                  f"{shell.texts[changes[0]]!r}")
            text, m = shell.texts[p], _SETMAXREG.match(shell.texts[p])
            tried = _SETMAXREG.match(shell.texts[p - 1]) if p > fn.rows[0] else None
            if m and m.group(1) == "DEALLOC":
                found.add(int(m.group(3), 16))
            elif (tried and tried.group(1) == "TRY_ALLOC" and r == p + 1
                  and re.fullmatch(rf"BRA\.U !{tried.group(2)}, -0x[0-9a-f]+;?", text)):
                found.add(int(tried.group(3), 16))
            elif S.root(text) == "USETMAXREG":
                raise Refused(f"{where}: row 0x{p * S.ROW:x} changes the register budget in a way the composer does "
                              f"not read: {text!r}")
            elif p not in seen:
                seen.add(p)
                work.append(p)
    return min(found)


class _Test(NamedTuple):
    """A test a burst writes: its compares (``{p}`` for its predicate), the branch that reads it, the branch's
    label, and the listing line both point at."""
    compares: list
    branch: str
    target: tuple
    line: int


class _Gen:
    """The rows of one program, step by step. Its labels are ``("program", kind, n)``; every call returns to a
    landing row that waits on every scoreboard and reconverges the warp, since the callee may leave both open.

    The program's own registers (the selector, the dispatch's thread range, the thread index and the per-warp
    index) are the lowest that no function it calls takes its return address in. The scheduler of record lets a
    call it cannot see into return to any row, so a return-address MOV followed by the program's own load of the
    same register would be a write-after-write it cannot clear (MOV R2 then LDS.64 R2 is 23 cycles on sm_100a).

    What those registers hold is kept as the rows are written (``held``): the shared window's base in UR4, the
    thread index, and which word the selector register holds. A step reuses them on the path it falls into, until
    a call (which may write every register) or a label another row branches to forgets them all."""

    def __init__(self, comp, program):
        self.comp, self.kind, self.rows, self.n = comp, program.kind, [], 0
        self.out = self.rows            # where rows go now: these, or a search's cold region
        self.line = 0                   # the listing line new rows point at
        self.held = {}                  # "base", "tid" and "word" (its offset and per_warp) while they hold
        self.searches = []              # each search's plan, for the manifest
        taken = {h for fn in SP.calls(program.steps) for h in comp.copies[fn].convention}
        taken |= {WALK_RETURN} if SP.walks(program.steps) else set()
        # R1 is the stack pointer, and R(cap - 3) the top register a row may name (SASS_COMPOSE.md section 3)
        usable = [k for k in range(program.cap - 2) if k != 1]
        free = [k for k in usable if f"R{k}" not in taken]
        pair = next((k for k in free if k % 2 == 0 and k + 1 in free), None)
        singles = [k for k in free if pair is None or k not in (pair, pair + 1)][:3]
        # a return address held only on the stack goes through a register the program does not keep
        carrier = next((k for k in usable if k not in singles and (pair is None or k not in (pair, pair + 1))), None)
        if pair is None or len(singles) < 3 or carrier is None:
            raise Refused(f"program {self.kind}: up to R{program.cap - 3}, the top register of its cap of "
                          f"{program.cap}, the registers its functions take their return addresses in leave it no "
                          f"pair, three single registers and a carrier of its own")
        self.sel, self.tid, self.idx = (f"R{k}" for k in singles)
        self.lo, self.hi = f"R{pair}", f"R{pair + 1}"
        self.carrier = f"R{carrier}"
        # a row that reads a loaded register waits on its load's scoreboard (on an idle one a wait costs nothing)
        self.boards = {self.sel: 0x02, self.lo: 0x04, self.hi: 0x04, self.tid: 0x08}

    def label(self) -> tuple:
        self.n += 1
        return ("program", self.kind, self.n)

    def add(self, *rows) -> None:
        for row in rows:
            row.line = row.line or self.line
            self.out.append(row)

    def note(self, text: str, depth: int) -> int:
        """Add a line to the programs' listing; the rows written from here on point at it. Returns its line."""
        self.comp.listing.append("  " * depth + text)
        return self.at(len(self.comp.listing))

    def at(self, line: int) -> int:
        """The rows written from here on point at listing line ``line``."""
        self.line = line
        return line

    def bind(self, label) -> None:
        """Bind ``label`` to the next row. Another row branches to it, so nothing is held there."""
        self.add(Row("", label=label))
        self.held.clear()

    def base(self) -> None:
        """UR4: this CTA's dynamic shared window (what ptxas computes for ``extern __shared__``)."""
        if "base" not in self.held:
            self.add(Row("S2UR UR4, SR_CgaCtaId", wbar=0), Row(f"UMOV UR5, {S.fmt(SMEM_BASE)}"),
                     Row("ULEA UR4, UR4, UR5, 0x18", wait=0x01))
            self.held["base"] = True

    def thread(self) -> None:
        """The thread index in the tid register, on scoreboard 3."""
        if "tid" not in self.held:
            self.add(Row(f"S2R {self.tid}, SR_TID.X", wbar=3))
            self.held["tid"] = True

    def word(self, at, per_warp) -> None:
        """The u32 at shared byte ``at`` (``+ per_warp * warp``) in the selector register, on scoreboard 1."""
        if self.held.get("word") == (at, per_warp):
            return
        if not per_warp:
            self.add(Row(f"LDS {self.sel}, [UR4+{S.fmt(at)}]", wbar=1))
        else:
            self.thread()
            self.add(Row(f"SHF.R.U32.HI {self.idx}, RZ, 0x5, {self.tid}", wait=0x08),
                     Row(f"SHF.L.U32 {self.idx}, {self.idx}, {S.fmt(per_warp.bit_length() - 1)}, RZ"),
                     Row(f"LDS {self.sel}, [{self.idx}+UR4+{S.fmt(at)}]", wbar=1))
        self.held["word"] = (at, per_warp)

    def land(self, label) -> None:
        self.add(Row("WARPSYNC.ALL", wait=ALL, label=label))
        self.held.clear()

    def call(self, fn: str, depth: int) -> None:
        self.note(f"call {fn}", depth)
        back = self.label()
        self.add(*self.call_rows(fn, back))
        self.land(back)

    def call_rows(self, fn, ret: str) -> list:
        """Set up the return address of ``fn`` (a function's name, or a walk entry's key) the way its template did
        (its registers, then its stack slots, each written from the first register), and call it; it returns to
        label ``ret``. The CALL issues 7 cycles after the last register write before it and the callee's first row
        5 after the CALL, as at every call site of ptxas's in the fixtures' templates, whose callees were scheduled
        for that: the scheduler of record cannot see the callee's rows to say what they need."""
        label, convention = callee(self.comp.copies, fn)
        regs = sorted(h for h in convention if not h.startswith("S"))
        slots = sorted(int(h[1:]) for h in convention if h.startswith("S"))
        carrier = regs[0] if regs else self.carrier
        rows = [Row(f"MOV {reg}, {{t}}", target=ret, abs=True) for reg in regs or [carrier]]
        rows += [Row(f"STL [R1+{S.fmt(off)}], {carrier}", rbar=4) for off in slots]
        if not slots:
            rows[-1].stall = 7
        rows.append(Row("CALL.REL.NOINC {t}", stall=5, wait=ALL, target=label))
        return rows

    def steps(self, steps, exit_label, depth) -> None:
        for k, s in enumerate(steps):
            after = steps[k - 1] if k else None
            if isinstance(s, SP.Call):
                self.call(s.fn, depth)
            elif isinstance(s, SP.ExitIf):
                line = self.note(f"leave the loop if the u32 at shared 0x{s.at:x}{_per_warp(s.per_warp)} is "
                                 f"0x{s.equals:x}", depth)
                test = _Test([f"ISETP.EQ.U32.AND {{p}}, PT, {self.sel}, {S.imm32(s.equals)}, PT"], "@{p} BRA {t}",
                             exit_label, line)
                nxt = steps[k + 1] if k + 1 < len(steps) else None
                if isinstance(nxt, SP.Dispatch) and (nxt.select, nxt.per_warp) == (s.at, s.per_warp):
                    continue            # the dispatch on the same word tests it in its first burst
                self.base()
                self.word(s.at, s.per_warp)
                self.burst([test])
            elif isinstance(s, SP.Loop):
                top, out = self.label(), self.label()
                loop = self.note("loop", depth)
                self.bind(top)
                self.steps(s.steps, exit_label=out, depth=depth + 1)
                self.at(loop)
                self.add(Row("BRA {t}", target=top))
                self.bind(out)
            elif isinstance(s, SP.Dispatch):
                fused = isinstance(after, SP.ExitIf) and (after.at, after.per_warp) == (s.select, s.per_warp)
                self.dispatch(s, depth, [test] if fused else [])
            elif isinstance(s, SP.Walk):
                self.walk(s, depth)

    def dispatch(self, d, depth, lead) -> None:
        """``lo <= tid < hi``: the search of the table on the selector; the other threads call ``others``. ``lead``
        holds the test of an exit_if on the same word just before, which the first burst takes with the range's."""
        done, outside = self.label(), self.label()
        top = self.note(f"dispatch on the u32 at shared 0x{d.select:x}{_per_warp(d.per_warp)}, for the threads "
                        f"lo <= tid < hi of the u32 pair at 0x{d.threads:x}", depth)
        self.base()
        if d.per_warp:
            self.thread()
            self.add(Row(f"LDS.64 {self.lo}, [UR4+{S.fmt(d.threads)}]", wbar=2))
            self.word(d.select, d.per_warp)
        else:
            self.word(d.select, 0)
            self.add(Row(f"LDS.64 {self.lo}, [UR4+{S.fmt(d.threads)}]", wbar=2))
            self.thread()
        # inside when lo <= tid and tid < hi (.AND compares: silicon has measured them, not the .OR forms)
        lead = lead + [_Test([f"ISETP.GE.U32.AND {{p}}, PT, {self.tid}, {self.lo}, PT",
                              f"ISETP.LT.U32.AND {{p}}, PT, {self.tid}, {self.hi}, {{p}}"], "@!{p} BRA {t}",
                             outside if d.others else done, top)]
        cold = self.search(d.table, d.weights, done, top, depth + 1, lead, d.select)
        if d.others:
            self.note(f"the other threads: call {d.others}", depth + 1)
            self.add(Row("", label=outside))
            self.add(*self.call_rows(d.others, done))
        self.out += cold
        self.at(top)
        self.land(done)

    def walk(self, w, depth) -> None:
        """Call the walk entry of the part of ``w.fn``'s unit that the selector names (a search, as a dispatch's),
        every thread of the warp: the entry is uniform."""
        unit = self.comp.copies[w.fn].unit
        done = self.label()
        top = self.note(f"walk the part of {w.fn}'s unit {unit.name} that the u32 at shared 0x{w.part:x}"
                        f"{_per_warp(w.per_warp)} names, of {unit.walk[1]}", depth)
        self.base()
        self.word(w.part, w.per_warp)
        self.out += self.search([(p, ("walk", unit.name, p)) for p in range(unit.walk[1])], (), done, top,
                                depth + 1, [], None)
        self.at(top)
        self.land(done)

    def search(self, table, weights, done, top, depth, lead, select) -> list:
        """The search over ``table`` that plan_search gives for ``weights``: its fallthrough chain from the root
        here, after ``lead``'s tests, and every other subtree a chain of its own in the cold region it returns,
        which the caller lays out before the landing ``done``, so that every call's first landing after it is
        the one it returns to (verify's rule). Each entry's call and its own test point at its listing line, in
        table order; the tests that split the table at the dispatch's (``top``)."""
        lines = []
        for sel, fn in table:
            self.comp.listing.append("  " * depth + (f"0x{sel:x}: call {fn}" if isinstance(fn, str) else
                                                     f"0x{sel:x}: walk part {fn[2]}"))
            lines.append(len(self.comp.listing))
        tree = plan_search([sel for sel, _fn in table], weights)
        here, cold = self.out, []
        self.chain(table, tree, (0, 1 << 32), done, lines, top, lead, cold)
        self.out = here
        if select is not None:          # the manifest's: each entry's path, and its mean under the weights
            entries, ws = path_costs(tree, table), weights or [1.0] * len(table)
            mean = {k: sum(w * e[k] for w, e in zip(ws, entries.values())) / sum(ws) for k in ("tests", "taken")}
            self.searches.append({"select": select, "weighted": bool(weights), "entries": entries,
                                  "expected": mean | {"cost": TEST * mean["tests"] + TAKEN * mean["taken"]}})
        return cold

    def chain(self, table, node, bounds, done, lines, top, tests, cold) -> None:
        """The rows of ``node``'s fallthrough chain: a test at each split, its other side's subtree a chain of its
        own in the cold region, then the leaf's call. A leaf tests its key only when another value may reach it
        (``bounds``, the selector's range the tests above it leave)."""
        lo, hi = bounds
        rest = []
        while not isinstance(node, int):
            s, left, right, fall_left = node
            key, other = table[s][0], self.label()
            how = "GE" if fall_left else "LT"
            tests.append(_Test([f"ISETP.{how}.U32.AND {{p}}, PT, {self.sel}, {S.imm32(key)}, PT"], "@{p} BRA {t}",
                               other, top))
            rest.append((other, right, (key, hi)) if fall_left else (other, left, (lo, key)))
            node, lo, hi = (left, lo, key) if fall_left else (right, key, hi)
        key, fn = table[node]
        if (lo, hi) != (key, key + 1):
            tests.append(_Test([f"ISETP.NE.U32.AND {{p}}, PT, {self.sel}, {S.imm32(key)}, PT"], "@{p} BRA {t}",
                               done, lines[node]))
        self.burst(tests)
        self.at(lines[node])
        self.add(*self.call_rows(fn, done))
        self.out = cold
        for label, sub, b in rest:
            self.add(Row("", label=label))
            self.chain(table, sub, b, done, lines, top, [], cold)

    def burst(self, tests) -> None:
        """The tests' compares, then their branches in order, seven at a time, each test on its own predicate:
        the scheduler of record's floor from a compare to a branch that reads its predicate is 13 cycles on
        sm_100a, so a branch then reads a predicate written several rows before, and no compare waits for the
        branch that read its predicate before (a write-after-read of 5). A test's second compare, which reads its
        first one's predicate, comes after every test's first."""
        for k in range(0, len(tests), NPRED):
            group = list(enumerate(tests[k:k + NPRED]))
            for c in range(max(len(t.compares) for _p, t in group)):
                for p, t in group:
                    if c < len(t.compares):
                        text = t.compares[c].format(p=f"P{p}")
                        self.add(Row(text, line=t.line, wait=sum({b for r, b in self.boards.items()
                                                                  if re.search(rf"\b{r}\b", text)})))
            for p, t in group:
                self.add(Row(t.branch.format(p=f"P{p}", t="{t}"), target=t.target, line=t.line))


def plan_search(keys, weights):
    """The search tree over the sorted ``keys``: a leaf (a key's index), or ``(s, left, right, fall_left)``, a
    test of the selector against ``keys[s]`` with ``left`` the keys below it, ``right`` the rest, and the side the
    test falls through to. Without weights, the balanced tree, its left sides falling through. With them, the tree
    whose expected cost per call is least (Knuth's dynamic programme for an optimal alphabetic tree, over the
    keys' intervals): ``TEST`` a test on the path, ``TAKEN`` more for a branch taken, and a leaf's own test free
    where the tests above leave only its key (``lo`` and ``hi`` of the interval)."""
    n = len(keys)
    if not weights:
        def balanced(i, j):
            h = (i + j) // 2
            return i if j - i == 1 else (h, balanced(i, h), balanced(h, j), True)
        return balanced(0, n)
    total = [0.0]
    for w in weights:
        total.append(total[-1] + w)
    best = {}                           # (i, j) -> (cost, tree) of the keys i to j - 1
    for size in range(1, n + 1):
        for i in range(n - size + 1):
            j = i + size
            if size == 1:
                lo, hi = keys[i] if i else 0, keys[j] if j < n else 1 << 32
                best[i, j] = (0.0 if (lo, hi) == (keys[i], keys[i] + 1) else TEST * weights[i], i)
                continue
            here = TEST * (total[j] - total[i])
            cost, s, fall_left = min((best[i, s][0] + best[s, j][0] + here +
                                      TAKEN * (total[j] - total[s] if fall_left else total[s] - total[i]),
                                      s, fall_left) for s in range(i + 1, j) for fall_left in (True, False))
            best[i, j] = (cost, (s, best[i, s][1], best[s, j][1], fall_left))
    return best[0, n][1]


def path_costs(tree, table) -> dict:
    """``{selector: {"fn", "tests", "taken"}}`` in table order: the tests on each entry's path through ``tree``
    (its own among them, unless the tests above leave only its key) and the branches it takes."""
    out, n = {}, len(table)

    def walk(node, i, j, tests, taken):
        if isinstance(node, int):
            key = table[node][0]
            lo, hi = table[i][0] if i else 0, table[j][0] if j < n else 1 << 32
            own = (lo, hi) != (key, key + 1)
            out[f"0x{key:x}"] = {"fn": table[node][1], "tests": tests + own, "taken": taken}
            return
        s, left, right, fall_left = node
        walk(left, i, s, tests + 1, taken + (not fall_left))
        walk(right, s, j, tests + 1, taken + fall_left)
    walk(tree, 0, n, 0, 0)
    return {f"0x{key:x}": out[f"0x{key:x}"] for key, _fn in table}


def _per_warp(per_warp: int) -> str:
    return f" + 0x{per_warp:x} * warp" if per_warp else ""


def _append(buf: bytearray, data: bytes, align: int) -> int:
    at = -(-len(buf) // align) * align
    buf.extend(bytes(at - len(buf)))
    buf.extend(data)
    return at


def _without(size: int, holes: list) -> list:
    """``[0, size)`` without the ``holes``, as sorted ``(start, end)`` ranges."""
    out, at = [], 0
    for start, end in sorted(holes):
        if start > at:
            out.append((at, start))
        at = max(at, end)
    if at < size:
        out.append((at, size))
    return out


def _controls(texts, rows, arch, least: bool) -> list:
    """Each laid-out row's word with its control word: with ``least`` (a program's) at stall 15 and then a NOP,
    which ``settle`` lowers; otherwise (a walk entry, whose stalls hold floors across the landings its own rows
    cannot show) at the rows' own stalls, each set-to-wait window short of its cycles raised on its last row."""
    words = S.assemble(list(texts) + ["NOP"] * least,
                       [S.control(15 if least else row.stall, wait=row.wait, wbar=row.wbar, rbar=row.rbar)
                        for row in rows] + [S.control(1)] * least, arch, generated=True)
    if not least:
        _set_to_wait(texts, words, [row.stall for row in rows])
    return words


def settle(comp) -> None:
    """Each program's stalls, the least the scheduler of record accepts, never below its rows' own (section 6.1):
    the scheduler's junction solve (``Scheduler.required_stall``: every floor whose path crosses the row, the other
    stalls held) sets each row back to front from 15 and then front to back, so each ends at the least the others
    leave it; then each set-to-wait window short of its cycles takes them on its last row, and the rows are solved
    again above that. A NOP after the last row makes it a junction too. ``python -m kerneltools.compose build``
    settles after the decoder's last work and parks its server first, since the scheduler's engine and the server
    together pushed a compose past 2 GiB (section 8)."""
    from kerneltools.sassedit import sched
    from rsi_core.sass_text import scheduler_targets
    engine, why = sched.load_scheduler(comp.arch)
    if engine is None:
        raise Refused(f"the scheduler of record cannot give the programs' stalls: {why}")
    for kind, (texts, pcs, words, floor) in comp.unsettled.items():
        n, words, floor = len(texts) - 1, list(words), list(floor)
        solve = scheduler_targets([t.rstrip(";") + " ;" for t in texts], pcs)
        for rnd in range(3):
            for k in [*reversed(range(n)), *range(n)] if not rnd else range(n):
                need = engine.required_stall(solve, [int(w) >> 64 for w in words], k, pcs)
                words[k] = with_stall(words[k], max(floor[k], need))
            if not _set_to_wait(texts, words, floor):
                break
        else:
            raise Refused(f"program {kind}'s stalls do not settle between the scheduler of record's floors and its "
                          f"set-to-wait windows in three rounds")
        comp.programs[kind] = comp.programs[kind]._replace(words=words[:n])
    comp.unsettled = {}


def _set_to_wait(texts, words, floor) -> bool:
    """Raise the last row of each set-to-wait window short of its cycles (the scheduler of record's rule S7,
    ``sass_sched.fast.set_wait_constraints``: a scoreboard is set a cycle after its row issues, so a row that waits
    on it sooner does not wait, and reads the register's old value or overwrites one the setter has not read yet,
    the reported case), as the scheduler pads one (``padding._pad_range``), and make that its ``floor``. Whether any was short."""
    from kerneltools.sassedit import sched
    sched.stall_on_path(required=True)
    from sass_sched import fast
    fields = [tuple(ctrl.get(int(w), f) for f in ("stall", "yield", "wbar", "rbar", "wait")) for w in words]
    short = False
    for cycles, window in fast.set_wait_constraints(list(texts), fields):
        have = sum(ctrl.get(int(words[k]), "stall") for k in window)
        if have < cycles:
            k = window[-1]
            floor[k] = ctrl.get(int(words[k]), "stall") + cycles - have
            words[k], short = with_stall(words[k], floor[k]), True
    return short


def with_stall(word: int, stall: int) -> int:
    """``word`` at ``stall`` (at most 15, which a row's field holds), with S.control's yield rule."""
    if stall > 15:
        raise Refused(f"a generated row needs a stall of {stall} cycles, more than a row's field holds")
    return ctrl.put(ctrl.put(int(word), "stall", stall), "yield", 1 if 1 <= stall <= 11 else 0)


def _place(rows, at, labels) -> list:
    """``[(pc, row)]`` for the rows with text from ``at``; each label binds to the next row with text."""
    placed, pending, pc = [], [], at
    for row in rows:
        if row.label:
            pending.append(row.label)
        if row.text:
            for name in pending:
                labels[name] = pc
            pending = []
            placed.append((pc, row))
            pc += S.ROW
    if pending:
        raise Refused(f"labels {pending} bind no row: a program must end with its return")
    return placed


def link(spec, rw, settled: bool = True) -> Composition:
    """Plan, lay out, generate and relocate; the composed text and every bank image in ``Composition``. Without
    ``settled`` the programs keep stall 15 until ``settle``."""
    comp = Composition(spec, rw)
    comp.plan()
    comp.banks()
    shell = comp.shell
    comp.holders = comp.placeholders()
    comp.shell_keep = _without(shell.text_size, [(fn.offset, fn.offset + fn.size) for fn, _ in comp.holders.values()])
    at = -(-max(end for _start, end in comp.shell_keep) // ALIGN) * ALIGN
    generated = {("program", p.kind): comp.program(p, (comp.holders[p.kind][1] + 1) * S.ROW) for p in spec.programs}
    for unit in comp.units.values():
        generated.update({("walk", unit.name, part): comp.walk_entry(unit, part) for part in range(len(unit.parts))})
    placed = {}                         # ("program", kind) or a walk entry's label -> (at, [(pc, row)])
    for key, rows in generated.items():
        placed[key] = (at, _place(rows, at, comp.labels))
        if key[0] == "walk":
            comp.labels[key] = at
        at = -(-(at + S.ROW * len(placed[key][1])) // ALIGN) * ALIGN
    for unit in comp.units.values():
        unit.at = at + (unit.start - at) % ALIGN
        at = unit.at + unit.span
        for j in range(len(unit.landings)):
            comp.labels[("landing", unit.name, j)] = unit.landing_at(j)
    for copy in comp.copies.values():
        comp.labels[("fn", copy.name)] = copy.entry_at
    comp.labels[("kernel",)] = 0
    comp.text_size = -(-at // ALIGN) * ALIGN
    comp.unsettled = {}                 # kind -> its rows for settle: texts, pcs, words and least stalls, and a NOP
    for key, (start, rows) in placed.items():
        texts = [row.text.replace("{t}", S.fmt(comp.labels[row.target] if row.abs else comp.labels[row.target] - pc))
                 if row.target else row.text for pc, row in rows]
        words = _controls(texts, [row for _pc, row in rows], spec.arch, least=key[0] == "program")
        calls = {pc: row.target[1] if row.target[0] == "fn" else row.target for pc, row in rows
                 if row.target and row.target[0] in ("fn", "walk")}
        g = Generated(start, words[:len(texts)], texts, calls, [row.line for _pc, row in rows])
        if key[0] == "program":
            comp.programs[key[1]] = g
            pcs = [pc for pc, _row in rows]
            comp.unsettled[key[1]] = (texts + ["NOP"], pcs + [pcs[-1] + S.ROW], words,
                                      [row.stall for _pc, row in rows] + [1])
        else:
            comp.walks[key[1:]] = g
    for unit in comp.units.values():
        unit.words = relocate(comp, unit)
    # the shell's words, each placeholder call aimed at its program
    comp.shell_words = list(shell.words)
    comp.shell_changed = {}
    for kind, (fn, r) in comp.holders.items():
        m = S.CALL_REL.match(shell.texts[r])
        comp.shell_changed[r] = f"{m.group('head')}{S.fmt(comp.programs[kind].at - r * S.ROW)}{m.group('tail')}"
    rows = sorted(comp.shell_changed)
    for r, w in zip(rows, S.assemble([comp.shell_changed[r] for r in rows], [shell.words[r] for r in rows], spec.arch)):
        comp.shell_words[r] = w
    comp.nop = S.assemble(["NOP"], [S.control(0)], spec.arch)[0]     # what emit.text pads with
    if settled:
        settle(comp)
    return comp


def relocate(comp, unit) -> list:
    """The unit's words at its new offset: returns re-based, baked returns moved, constant reads rebound, and in a
    walked unit every PC-relative operand that crosses a landing re-targeted, with the landings in between."""
    src = unit.source
    base = unit.start // S.ROW
    texts = src.texts[base:unit.end // S.ROW]
    words = list(src.words[base:unit.end // S.ROW])

    def moved(off):                     # where the unit's row at source offset ``off`` lands
        return unit.pc((off - unit.start) // S.ROW)

    for i, text in enumerate(texts):
        pc, was = unit.pc(i), unit.start + i * S.ROW
        new = text
        m = S.RET_REL.match(text)
        rel = unit.landings and PCREL_RE.match(text)
        if m:
            new = f"{m.group('head')}{S.fmt(int(m.group('disp'), 16) - (pc - was))}{m.group('tail')}"
        elif i in unit.bakes:
            m = S.MOV_LIT.match(text)
            new = f"{m.group('head')}{S.fmt(moved(int(m.group('imm'), 16)))}{m.group('tail')}"
        elif rel and unit.start <= was + int(rel.group("target"), 16) < unit.end:
            new = f"{rel.group('head')}{S.fmt(moved(was + int(rel.group('target'), 16)) - pc)}{rel.group('tail')}"
        if i in unit.unreused:          # the landing after it would come between it and the reuse cache's reader
            new, words[i] = _REUSE.sub("", new), ctrl.put(words[i], "reuse", 0)
        for bank, reg, off, cm in reversed(list(S.const_refs(new))):   # right to left: earlier spans stay valid
            if bank == 3 and reg is None and off + S.const_bytes(text) > len(src.section(".nv.constant3")):
                raise Refused(f"{unit.name}: reads c[0x3][0x{off:x}], past its unit's constant data: {text!r}")
            # the unit's jump tables (c[0x2]) and its whole c[0x3] each moved as one block
            base = comp.c2_base[src.path] if bank == 2 else comp.c3_base[src.path] if bank == 3 else 0
            if base:
                new = S.with_const(new, cm, bank, reg, off + base)
        if new != text:
            unit.changed[i] = new
    rows = sorted(unit.changed)
    for i, w in zip(rows, S.assemble([unit.changed[i] for i in rows], [words[i] for i in rows], comp.arch)):
        words[i] = w
    if not unit.landings:
        return words
    # each landing branches to the next of its part, and a part's last back to its walk entry
    unit.landing_texts = []
    for j in range(len(unit.landings)):
        nxt = j + 1 < len(unit.landings) and unit.part_of(j + 1) == unit.part_of(j)
        to = comp.labels[("landing", unit.name, j + 1) if nxt else ("walk-back", unit.name, unit.part_of(j))]
        unit.landing_texts.append(f"BRA.U {comp.upw}, {S.fmt(to - unit.landing_at(j))}")
    lands = S.assemble(unit.landing_texts, [S.control(1)] * len(unit.landings), comp.arch, generated=True)
    for j, i in reversed(list(enumerate(unit.landings))):
        words.insert(i, lands[j])
    return words
