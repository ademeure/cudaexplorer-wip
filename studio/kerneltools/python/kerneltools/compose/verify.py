"""Check a composed cubin against its composition, with no GPU.

1. The composed ``.text`` holds exactly the rows the composer laid out, so cuda-edit wrote what it was given.
2. Every row the composer wrote (the programs, the rewritten rows of each copy, the shell's retargeted calls)
   decodes to the text it asked for: the assembler is never trusted row by row. Every other row holds its source
   cubin's bytes, so it reads as its source's decode read it.
3. Control flow closes over the whole kernel: every call lands on a function's first row (a program's, on the
   function it means), every return is relative to the kernel's start, each program call sets every register and
   stack slot of its function's return convention to the call's own landing row, and every branch and jump-table
   target stays inside its own function. Each generated program meets the scheduler of record's floors and its
   scoreboard rules along every path (``schedule_check``). Each copied row that reads its unit's jump tables or
   ``__constant__`` data reads the bytes its source row read.
4. Line info: each copied row has, under ``nvdisasm -gi``, every location its source row had: the file and line
   of each inline frame, innermost first. nvdisasm prints a row's locations only where the innermost frame's file
   or line changes, so each listing shows every row's own innermost frame, but the outer frames of the last
   locations it printed. Before the first row of a piece that both listings print locations at, those may be
   different rows' (the piece before's, the source's row before), so there only the innermost frames compare.
   Each generated row is on its line of the programs' listing (emit.listing_path).
5. A walked unit (SASS_COMPOSE.md section 11), read from the composed rows alone: without the rows that branch on
   the walk's predicate (its landings) it is its source unit row for row, text and control word, each code address
   moved as the rows moved, and a row a landing follows without its reuse flags; each landing's control word is
   stall 1, no yield, no scoreboard set or waited on; each walk entry runs every one of its rows once, in order,
   and between them only its part's landings, in order, before it returns through R2 with R3 zeroed and the
   predicate clear; the landings are at most the walk's spacing apart; and only the landings, the walk entries and
   each program's first row, which clears it, name the predicate. Each function tree a program calls, in normal
   mode, each landing a row that only spends its control word's cycles, meets the scheduler of record's rules
   wherever its source rows do, its jump tables followed, and a transfer the scheduler cannot follow refuses.
"""
from __future__ import annotations

import re
import sys

from kerneltools.compose import emit, link
from kerneltools.compose import sass as S
from kerneltools.compose.source import Refused, Source
from kerneltools.sassedit import linked
from rsi_core import ctrl
from rsi_core.sass_text import PCREL_RE

_BRANCH = re.compile(r"^(?:@!?U?P[0-7T]\s+)?(?:BRA|BSSY)(?:\.[A-Z0-9_.]+)?\s+(?:[^,;]+,\s+)*(?P<disp>-?0x[0-9a-f]+)\s*;?$"
                     r"|^(?:@!?U?P[0-7T]\s+)?WARPSYNC\.COLLECTIVE\s+[^,;]+,\s+(?P<region>-?0x[0-9a-f]+)\s*;?$")
_RET_LIT = re.compile(r"^MOV (R\d+), (0x[0-9a-f]+);?$")
_RET_SLOT = re.compile(r"^STL \[R1(?:\+(0x[0-9a-f]+))?\], (R\d+);?$")
_LOC = re.compile(r'^\s*//## File "(?P<file>[^"]*)", line (?P<line>\d+)(?P<rest>.*)$')
_INLINED = re.compile(r' inlined at "([^"]*)", line (\d+)')
_ROW = re.compile(r"^\s*/\*([0-9a-f]+)\*/")
_SECTION = re.compile(r"^//-+ (\.\S+)")
_LANDING = re.compile(r"^BRA\.U (UP[0-6]), (-?0x[0-9a-f]+)$")
_JUMP = re.compile(r"^BRA (-?0x[0-9a-f]+)$")
_TABLE_BRANCHES = ("BRX", "BRXU", "JMX", "JMXU")    # the rows a jump table leaves from
SHOWN = 8                                          # problems named in a refusal, of each kind


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().rstrip(";")).strip()


def lines(path: str, arch: str, keep: bool = True) -> tuple:
    """The line info of the cubin's kernel text: ``locations`` of its ``nvdisasm -gi`` listing. ``keep=False``
    neither stores the listing nor keeps it in this process (a composed cubin's is new each time, and a large
    kernel's runs to tens of MiB)."""
    from rsi_core import nvdisasm
    return locations(nvdisasm.disasm(path, "-gi", "-c", timeout=300, cache=keep))


def locations(listing: str) -> tuple:
    """``({pc: ((file, line, ((file, line), ...)), ...)}, printed)`` for the rows of an ``nvdisasm -gi`` listing's
    kernel text: the locations nvdisasm printed last before each row, one per line it printed there (an inlined
    row's innermost frame first, each with its inline chain), and the rows it printed them right before. It
    prints them only where the innermost frame's file or line changes, so other rows carry the last ones
    (KernelScope's lineinfo_split/twin_listing.py states nvdisasm's printing rules)."""
    out, printed, here, group, section = {}, set(), None, [], None
    for text in re.finditer(r".+", listing):   # one line at a time: a large kernel's listing runs to tens of MiB
        line = text.group()
        m = _SECTION.match(line)
        if m:
            section, here, group = m.group(1), None, []
            continue
        if section is None or not section.startswith(".text."):
            continue
        m = _LOC.match(line)
        if m:
            chain = tuple((f, int(n)) for f, n in _INLINED.findall(m.group("rest")))
            group.append((m.group("file"), int(m.group("line")), chain))
            continue
        m = _ROW.match(line)
        if m:
            pc = int(m.group(1), 16)
            if group:
                here, group = tuple(group), []
                printed.add(pc)
            out[pc] = here
    return out, printed


def line_problems(composed, printed, theirs, their_printed, piece) -> list:
    """The rows of one copied ``piece`` whose locations in the composed listing (``composed``, ``printed``, from
    ``locations``) are not its source rows' (``theirs``, ``their_printed``). Each listing shows a row's own
    innermost frame, but the outer frames of the last locations it printed, since a change of outer frames alone
    prints nothing: until the piece's first row that both listings print locations at, those can be different
    rows' (the piece before's in one, the source's row before in the other), so only the innermost frames
    compare there. From that row on, both show the same locations."""
    out, both = [], False
    for k in range(0, piece["len"], S.ROW):
        at, src = piece["at"] + k, piece["offset"] + k
        both = both or (at in printed and src in their_printed)
        a, b = composed.get(at), theirs.get(src)
        if a != b and (both or not (a and b and a[0][:2] == b[0][:2])):
            out.append(f"0x{at:x} reads {a}, its source row 0x{src:x} {b}")
    return out


def _unbound(text: str) -> str:
    """``text`` with each constant operand's offset left out, so that a row whose constants the composer rebound
    reads as its source row does."""
    out, at = [], 0
    for bank, reg, _off, m in S.const_refs(text):
        out.append(f"{text[at:m.start()]}c[0x{bank:x}][{reg or ''}]")
        at = m.end()
    return _norm("".join(out) + text[at:])


def composed_texts(comp, out, decoded=None) -> list:
    """The composed kernel's row texts. A row the composer copied unchanged whose bytes are its source cubin's (the
    shell's or a unit's) takes the text its source's decode gave it; every other row is decoded here, in one batch,
    or taken from ``decoded`` (``written_texts``) where its word is the one decoded there but for its stall and
    yield. So the whole kernel is never decoded twice, which for a large kernel would cost hundreds of MB."""
    texts, rest = _copied(comp, out.words)
    for r in rest if decoded else ():
        word, text = decoded.get(r, (None, None))
        if word is not None and _unscheduled(word) == _unscheduled(out.words[r]):
            texts[r] = text
    rest = [r for r in rest if texts[r] is None]
    for r, t in zip(rest, S.decode([out.words[r] for r in rest], comp.arch)):
        texts[r] = t
    return texts


def _copied(comp, words) -> tuple:
    """``(texts, rest)``: the texts of the rows copied unchanged from a source, None for the others (``rest``)."""
    texts = [None] * len(words)

    def take(src, rows):                # rows: (composed row, source row)
        for at, was in rows:
            if at < len(texts) and words[at] == src.words[was]:
                texts[at] = src.texts[was]

    for a, b in comp.shell_keep:
        take(comp.shell, [(r, r) for r in range(a // S.ROW, b // S.ROW) if r not in comp.shell_changed])
    for unit in comp.units.values():
        take(unit.source, [(unit.pc(i) // S.ROW, unit.start // S.ROW + i) for i in range(unit.size // S.ROW)
                           if i not in unit.changed])
    return texts, [r for r, t in enumerate(texts) if t is None]


def _unscheduled(word: int) -> int:
    return ctrl.put(ctrl.put(int(word), "stall", 0), "yield", 0)


def written_texts(comp) -> dict:
    """``{row: (word, text)}`` of the rows composed_texts would decode, from the composition as it stands (before
    ``link.settle`` sets the programs' stalls, which no text shows), and then the decoder's server parked: the
    scheduler's engine, which settle loads, and the server together pushed a compose past 2 GiB."""
    words = S.words_of(emit.text(comp), 0, comp.text_size)
    _texts, rest = _copied(comp, words)
    got = dict(zip(rest, zip([words[r] for r in rest], S.decode([words[r] for r in rest], comp.arch))))
    park = getattr(sys.modules.get("sass_client"), "park_idle", None)
    if park is not None:
        park(0)
    return got


def check(comp, path: str, decoded=None, listing: str | None = None) -> dict:
    """Refuse, naming every kind of problem, a composed cubin that breaks one of the four checks; else counts.
    ``decoded``: ``written_texts`` of the composition before it settled, so that nothing is decoded again.
    ``listing``: the programs' listing the line table names (emit.write's), by default the one beside ``path``."""
    listing = listing or emit.listing_path(path)
    out = Source(path, comp.arch)
    problems = {}

    def problem(kind, what):
        problems.setdefault(kind, []).append(what)

    # 1. the text
    want = emit.text(comp)
    got = out.section(".text." + out.kernel)
    if got != want:
        rows = [k // S.ROW for k in range(0, max(len(got), len(want)), S.ROW) if got[k:k + S.ROW] != want[k:k + S.ROW]]
        problem("text", f"{len(rows)} rows differ from the composition, first at 0x{rows[0] * S.ROW:x}"
                        if rows else f"{len(got)} bytes, the composition {len(want)}")
    # 2. the rows the composer wrote
    asked = {r * S.ROW: t for r, t in comp.shell_changed.items()}
    for g in [*comp.programs.values(), *comp.walks.values()]:
        asked.update({g.at + k * S.ROW: t for k, t in enumerate(g.texts)})
    for unit in comp.units.values():
        asked.update({unit.pc(i): t for i, t in unit.changed.items()})
        asked.update({unit.landing_at(j): t for j, t in enumerate(unit.landing_texts)})
    texts = composed_texts(comp, out, decoded)
    for pc, t in sorted(asked.items()):
        if _norm(texts[pc // S.ROW]) != _norm(t):
            problem("decode", f"0x{pc:x} decodes to {texts[pc // S.ROW]!r}, asked {t!r}")
    # 3. control flow
    fns = sorted((f.offset, f.offset + f.size, f.symbol) for f in linked.functions(out.data)
                 if f.section == out.kernel)
    starts = {a for a, _b, _n in fns}

    def owner(pc):   # the innermost function holding pc: a kernel symbol's range may cover its local functions
        return min(((a, b) for a, b, _n in fns if a <= pc < b), key=lambda r: r[1] - r[0], default=None)

    walked, walk_rows = walk_problems(comp, texts, out)
    for what in walked:
        problem("walk", what)
    calls = 0
    for r, t in enumerate(texts):
        pc = r * S.ROW
        m = S.CALL_REL.match(t)
        if m:
            calls += 1
            if pc + int(m.group("disp"), 16) not in starts:
                problem("flow", f"0x{pc:x} {t!r} calls 0x{pc + int(m.group('disp'), 16):x}, no function's first row")
            continue
        m = S.RET_REL.match(t)
        if m and int(m.group("disp"), 16) != -pc:
            problem("flow", f"0x{pc:x} {t!r} returns relative to 0x{pc + int(m.group('disp'), 16):x}, not the "
                            f"kernel's start")
        m = _BRANCH.match(t)
        if m and pc not in walk_rows:   # a walk's branches leave their functions on purpose: walk_problems' job
            home, dest = owner(pc), pc + int(m.group("disp") or m.group("region"), 16)
            if home is None or not home[0] <= dest < home[1]:
                problem("flow", f"0x{pc:x} {t!r} branches to 0x{dest:x}, outside its function")
    for kind, g in comp.programs.items():
        landings = sorted(g.at + k * S.ROW for k, t in enumerate(g.texts) if _norm(t) == "WARPSYNC.ALL")
        for pc, fn in g.calls.items():
            label, convention = link.callee(comp.copies, fn)
            entry = comp.labels[label]
            m = S.CALL_REL.match(texts[pc // S.ROW])
            if not m or pc + int(m.group("disp"), 16) != entry:
                problem("flow", f"program {kind}'s call at 0x{pc:x} does not land on {fn}'s entry "
                                f"0x{entry:x}: {texts[pc // S.ROW]!r}")
            # the call's setup, the MOVs and stores to the stack laid out just before it, run in order: each
            # register and stack slot of the callee's return convention must hold the call's own landing row
            k = pc // S.ROW
            while k > 0 and (_RET_LIT.match(_norm(texts[k - 1])) or _RET_SLOT.match(_norm(texts[k - 1]))):
                k -= 1
            held = {}
            for t in map(_norm, texts[k:pc // S.ROW]):
                lit, slot = _RET_LIT.match(t), _RET_SLOT.match(t)
                if lit:
                    held[lit.group(1)] = int(lit.group(2), 16)
                else:
                    held[f"S{int(slot.group(1) or '0', 16)}"] = held.get(slot.group(2))
            own = next((at for at in landings if at > pc), None)
            wrong = sorted(h for h in convention if own is None or held.get(h) != own)
            if wrong or not convention:
                setup = ", ".join(f"{h} {'?' if v is None else hex(v)}" for h, v in sorted(held.items()))
                problem("flow", f"program {kind}'s call at 0x{pc:x} does not set {fn}'s return address in "
                                f"{', '.join(wrong) or 'any register'} to its own landing row {own and hex(own)}: "
                                f"its setup leaves {setup or 'nothing'}")
    from kerneltools.compose.live import jump_targets
    tables = jump_targets(out)
    for branch, targets in tables.items():
        home = owner(branch)
        for dest in targets:
            if home is None or not home[0] <= dest < home[1]:
                problem("flow", f"the jump table of 0x{branch:x} lands at 0x{dest:x}, outside its function")
    # each unit's constant reads, rebound: the bytes from the composed offset on are the source's from its own
    for unit in comp.units.values():
        src = unit.source
        table_loads = {load for load, _off, _t in link.jump_table_rows(unit).values()} if unit.landings else set()
        banks = {2: (src.section(".nv.constant2." + src.kernel), out.section(".nv.constant2." + out.kernel)),
                 3: (src.section(".nv.constant3"), out.section(".nv.constant3"))}
        for i in range(unit.size // S.ROW):
            pc = unit.pc(i)
            source_text, text = src.texts[unit.start // S.ROW + i], texts[pc // S.ROW]
            if i in unit.unreused:      # walk_problems checks that it lost only its reuse flags
                source_text = link._REUSE.sub("", source_text)
            was, now = list(S.const_refs(source_text)), list(S.const_refs(text))
            if not was and not now:
                continue
            if _unbound(text) != _unbound(source_text):
                problem("constants", f"0x{pc:x} reads {text!r}, which is not its source row {source_text!r} with "
                                     f"only its constant offsets moved")
                continue
            for (bank, _r, off, _m), (_bank, _r2, off2, _m2) in zip(was, now):
                if bank == 2 and unit.start // S.ROW + i in table_loads:   # moved: walk_problems reads it
                    continue
                if bank in banks:
                    old, new = banks[bank]
                    # from the offset on: an indexed read may reach any word past it
                    if off >= len(old) or new[off2:off2 + len(old) - off] != old[off:]:
                        problem("constants", f"0x{pc:x} reads c[0x{bank:x}][0x{off2:x}], whose bytes are not its "
                                             f"source row's c[0x{bank:x}][0x{off:x}] (of {len(old)} bytes)")
    # Nothing below decodes, so stop the decoder's server, which holds the schema (335 MB on sm_100a): nvdisasm's
    # run over a large composed kernel needs the room. A later decode starts it again (sass_client.park_idle, as
    # KernelScope's workers park theirs).
    park = getattr(sys.modules.get("sass_client"), "park_idle", None)
    if park is not None:
        park(0)
    # 4. line info, one source cubin at a time
    (composed, printed), by_source, compared = lines(path, comp.arch, keep=False), {}, 0
    for piece in emit.pieces(comp, listing):
        if piece["from"] != "new":
            src = comp.spec.shell if piece["from"] == "shell" else piece["from"]["cubin"]
            by_source.setdefault(src, []).append(piece)
    for src, pieces in by_source.items():
        theirs, their_printed = lines(src, comp.arch)
        for piece in pieces:
            compared += piece["len"] // S.ROW
            for what in line_problems(composed, printed, theirs, their_printed, piece):
                problem("lines", what)
    for piece in emit.pieces(comp, listing):     # the generated rows: the programs, the walk entries, the landings
        for k, line in enumerate(piece["lines"]["rows"] if piece["from"] == "new" else []):
            at, file = piece["at"] + k * S.ROW, piece["lines"]["file"]
            got, compared = composed.get(at), compared + 1
            if not got or got[0][:2] != (file, line):
                problem("lines", f"the generated row 0x{at:x} reads {got}, not its listing line {line}")
    # 3 again, last because its engine is the largest thing verify loads: the programs' control words, under the
    # scheduler of record's floors (each program alone: what it calls starts and ends at a wait on every scoreboard)
    scheduled = 0
    for kind, g in comp.programs.items():
        got = schedule_check(g, comp.arch)
        if got["status"] == "hazards":
            problem("schedule", f"program {kind}: {got.get('hazards') or got}")
        elif got["status"] != "clean":
            problem("schedule", f"program {kind}: the scheduler of record cannot check it: {got.get('notice')}")
        scheduled += len(g.words)
    for unit in comp.units.values():
        if unit.landings:
            for what in walk_schedule(comp, unit, out, texts, walk_rows):
                problem("schedule", what)
            scheduled += unit.span // S.ROW
    if problems:
        raise Refused("the composed cubin fails its checks:\n" + "\n".join(
            f"  {kind}: {len(items)} problem(s): " + "; ".join(items[:SHOWN]) for kind, items in problems.items()))
    return {"rows": len(out.words), "written_rows_checked": len(asked), "calls": calls, "program_rows_scheduled": scheduled,
            "jump_tables": len(tables), "line_rows_compared": compared}


def _moved_text(text: str, was: int, pc: int, where: dict, bake: bool) -> str:
    """A source row at ``was`` as it reads at ``pc`` once the rows around it moved (``where``: source offset ->
    composed): a branch or call to a moved row aims at where it went, a return stays relative to the kernel's
    start, and a baked return address (``bake``) names where its row went."""
    m, ret, lit = PCREL_RE.match(text), S.RET_REL.match(text), S.MOV_LIT.match(text)
    if m and was + int(m.group("target"), 16) in where:
        return f"{m.group('head')}{S.fmt(where[was + int(m.group('target'), 16)] - pc)}{m.group('tail')}"
    if ret:
        return f"{ret.group('head')}{S.fmt(int(ret.group('disp'), 16) - (pc - was))}{ret.group('tail')}"
    if bake and lit and int(lit.group("imm"), 16) in where:
        return f"{lit.group('head')}{S.fmt(where[int(lit.group('imm'), 16)])}{lit.group('tail')}"
    return text


def _run_walk(texts, entry: int, up: str, steps: int) -> tuple:
    """The rows a call of the walk entry at ``entry`` runs, read as the SM runs them, and how it ends: ``("ret",
    path)`` at a RET through R2 with ``up`` clear and R3, the return address's high word, zeroed on the way, or
    ``("row", path)`` at the first row that is no walk row (a set or clear of ``up``, a branch, a landing, the
    zeroing of R3)."""
    pc, held, zeroed, path = entry, False, False, []
    for _ in range(steps):
        t = _norm(texts[pc // S.ROW] or "")
        path.append(pc)
        land, jump = _LANDING.match(t), _JUMP.match(t)
        if t in (f"UISETP.EQ.U32.AND {up}, UPT, URZ, URZ, UPT", f"UISETP.NE.U32.AND {up}, UPT, URZ, URZ, UPT"):
            held, pc = ".EQ." in t, pc + S.ROW
        elif t == "IMAD.MOV.U32 R3, RZ, RZ, 0x0":
            zeroed, pc = True, pc + S.ROW
        elif jump:
            pc += int(jump.group(1), 16)
        elif land and land.group(1) == up:
            pc += int(land.group(2), 16) if held else S.ROW
        elif t == f"RET.REL.NODEC R2 {S.fmt(-pc)}" and not held and zeroed:
            return "ret", path
        else:
            return "row", path
    return "row", path


def _fields_off(got: int, want: int) -> str:
    """The control fields in which the word ``got`` is not ``want``, as ``stall 5 (not 4)``."""
    a, b = ctrl.unpack(got), ctrl.unpack(want)
    return ", ".join(f"{f} {a[f]} (not {b[f]})" for f in a if a[f] != b[f])


def walk_problems(comp, texts, out) -> tuple:
    """``(problems, rows)``: what is wrong with each walked unit (SASS_COMPOSE.md section 11), read from the
    composed rows, and the rows of its walk (the landings and walk entries), whose branches leave their functions.

    The landings are the unit's rows that branch on the walk's predicate, which no source row names, each with
    the control word stall 1, no yield, no scoreboard set or waited on. Without them the unit must be its source
    unit row for row, text and control word (each code address moved as the rows moved, its jump tables' targets
    too, and a row a landing follows keeping nothing in the reuse cache, its one allowed change). Each walk entry
    must run every one of its rows once, in order, and between them only its part's landings, in order, and
    return through R2 with R3 zeroed and the predicate clear. The landings must be at most the walk's spacing
    apart from the unit's first row to its end, and only they, the walk entries and each program's first row,
    which clears the predicate, may name it."""
    problems, rows = [], set()
    up = comp.upw
    if up is None:
        return problems, rows
    from kerneltools.compose.live import jump_targets
    bank, records = out.section(".nv.constant2." + out.kernel), jump_targets(out)
    landing_word = S.control(1)             # stall 1, yield 1 (keep issuing), no scoreboard, no wait, no reuse
    for unit in comp.units.values():
        if not unit.landings:
            continue
        src, base, n = unit.source, unit.start // S.ROW, unit.size // S.ROW
        lo, hi = unit.at // S.ROW, (unit.at + unit.span) // S.ROW
        lands = [r for r in range(lo, hi) if (m := _LANDING.match(_norm(texts[r]))) and m.group(1) == up]
        landed = set(lands)
        kept = [r for r in range(lo, hi) if r not in landed]
        rows |= {r * S.ROW for r in lands}
        for r in lands:
            if ctrl.unpack(out.words[r]) != ctrl.unpack(landing_word):
                problems.append(f"{unit.name}: the landing at 0x{r * S.ROW:x} has a control word other than stall "
                                f"1, no yield, no scoreboard set or waited on: "
                                f"{_fields_off(out.words[r], landing_word)}")
        if len(kept) != n:
            problems.append(f"{unit.name}: {len(kept)} rows besides its {len(lands)} landings, its source {n}")
            continue
        where = {unit.start + i * S.ROW: r * S.ROW for i, r in enumerate(kept)}
        for i, r in enumerate(kept):
            want = _moved_text(src.texts[base + i], unit.start + i * S.ROW, r * S.ROW, where, i in unit.bakes)
            word = src.words[base + i]
            if r + 1 in landed:         # a landing next: nothing may stay in the reuse cache across it
                want, word = link._REUSE.sub("", want), ctrl.put(word, "reuse", 0)
            if _unbound(texts[r]) != _unbound(want):
                problems.append(f"{unit.name}: 0x{r * S.ROW:x} reads {texts[r]!r}, not its source row "
                                f"0x{unit.start + i * S.ROW:x} {src.texts[base + i]!r} moved ({want!r})")
            if ctrl.unpack(out.words[r]) != ctrl.unpack(word):
                problems.append(f"{unit.name}: 0x{r * S.ROW:x}'s control word is not its source row "
                                f"0x{unit.start + i * S.ROW:x}'s" + (" with its reuse flags cleared for the landing "
                                                                      "after it" if r + 1 in landed else "")
                                + f": {_fields_off(out.words[r], word)}")
        # its jump tables, as the composed BRX reads them through the composed LDC, and their records
        for r, (load, _off, targets) in link.jump_table_rows(unit).items():
            brx, ldc = kept[r - base], texts[kept[load - base]]
            d = int(link._BRX.match(_norm(texts[brx])).group(2), 16) + S.ROW     # from the row after it
            off = next(o for b, _reg, o, _m in S.const_refs(ldc) if b == 2)
            got = [(brx * S.ROW + d + int.from_bytes(bank[off + 4 * k:off + 4 * k + 4], "little")) % (1 << 32)
                   for k in range(len(targets))]
            want = [where[t] for t in targets]
            if got != want or records.get(brx * S.ROW) != want:
                problems.append(f"{unit.name}: the jump table of 0x{brx * S.ROW:x} lands at {list(map(hex, got))} "
                                f"(its record {list(map(hex, records.get(brx * S.ROW, [])))}), its source rows' "
                                f"moved {list(map(hex, want))}")
        # each part's walk runs every row of its entry, in order, and between them its own landings, in order
        walked = []
        for p in range(len(unit.parts)):
            g = comp.walks[(unit.name, p)]
            mine = [g.at + k * S.ROW for k in range(len(g.words))]
            rows |= set(mine)
            how, path = _run_walk(texts, g.at, up, len(lands) + len(mine) + 1)
            stray = [pc for pc in path if pc not in mine and pc // S.ROW not in landed]
            ran = [pc for pc in path if pc in mine]
            if stray:
                problems.append(f"{unit.name} part {p}: its walk runs {texts[stray[0] // S.ROW]!r} at "
                                f"0x{stray[0]:x}, which is neither a landing nor a row of its walk entry")
            elif how != "ret":
                problems.append(f"{unit.name} part {p}: its walk does not return through R2 with {up} clear and R3 "
                                f"zeroed: it stops at 0x{path[-1]:x} {texts[path[-1] // S.ROW]!r}")
            if ran != mine:
                problems.append(f"{unit.name} part {p}: its walk runs its entry's rows {list(map(hex, ran))}, not "
                                f"each of {list(map(hex, mine))} once, in order")
            walked += [pc // S.ROW for pc in path if pc not in mine]
        if walked != lands:
            problems.append(f"{unit.name}: its walks run landings {[hex(r * S.ROW) for r in walked]}, not each of "
                            f"its landings {[hex(r * S.ROW) for r in lands]} once, in order")
        gaps = [b - a for a, b in zip([lo] + lands, lands + [hi])][1:]
        if not lands or lands[0] != lo or max(gaps) * S.ROW > unit.walk[0]:
            problems.append(f"{unit.name}: landings {[hex(r * S.ROW) for r in lands]} in 0x{lo * S.ROW:x} to "
                            f"0x{hi * S.ROW:x} are not one at its start and each within 0x{unit.walk[0]:x} bytes of "
                            f"the next")
    firsts, k = {g.at for g in comp.programs.values()}, int(up[2:])
    for r, t in enumerate(texts):
        if k in link.predicates_named(t or "") and r * S.ROW not in rows and not (
                r * S.ROW in firsts and _norm(t) == f"UISETP.NE.U32.AND {up}, UPT, URZ, URZ, UPT"):
            problems.append(f"0x{r * S.ROW:x} names the walk's predicate {up}: {t!r}")
    for kind, g in comp.programs.items():
        if _norm(texts[g.at // S.ROW]) != f"UISETP.NE.U32.AND {up}, UPT, URZ, URZ, UPT":
            problems.append(f"program {kind} does not clear {up} first: {texts[g.at // S.ROW]!r}")
    return problems, rows


def _findings(texts, words, addrs, arch, at, tables) -> tuple:
    """``(notice, keys, blind)``: the scheduler of record's findings on rows as written (``check_rows``, with the
    jump tables ``tables`` filed), each keyed by what it names, with its addresses read through ``at`` (an address
    -> the source address it stands for), and the transfers it could not follow, its X3 records, as ``(address,
    kind)``; a notice instead when it cannot check them."""
    got = check_rows(texts, words, addrs, arch, tables)
    if got["status"] == "unavailable":
        return got.get("notice") or "unavailable", set(), []
    def place(a):
        return hex(at[a]) if a in at else "a landing"
    keys = {re.sub(r"@0x([0-9a-f]+): spacing.*$", lambda m: f"at {place(int(m.group(1), 16))}", h)
            for h in got.get("floors", [])}
    keys |= {f"{h.rule} {h.kind} at {place(addrs[h.i]) if 0 <= h.i < len(addrs) else 'no row'}, with "
             f"{place(addrs[h.j]) if 0 <= h.j < len(addrs) else 'no row'}" for h in got.get("barriers", [])}
    blind = [(addrs[h.i] if 0 <= h.i < len(addrs) else None, h.kind) for h in got.get("barriers", []) if h.rule == "X3"]
    return None, keys, blind


def walk_schedule(comp, unit, out, texts, walk_rows) -> list:
    """The scheduler of record's findings on a walked unit: each part's walk path as it runs (its entry, its
    landings, its return), and those that the landings add in normal mode to each function tree a program calls
    (its entry function's rows, then its callees'), each checked as it runs from its entry with its jump tables
    filed, so that the scheduler follows each BRX to its targets. There a landing that a row falls into is a
    branch never taken: a row that spends its control word's cycles (a NOP with its word). A landing after a row
    that never falls through (``live.falls_through``) runs in no normal path, since no code address names a
    landing (walk_problems), so it is left out, as is every row of no tree. The source rows' own findings are no
    landing's doing, so only new ones count. But a jump table the scheduler does not take (an X3 record at a BRX)
    leaves the rows only it reaches walked from no state, and so does a walk it cut short (X3 cfg-truncated), so
    each refuses by name. Its other X3 records (a BSYNC it cannot pair, a callee's RET whose return it cannot
    prove) name events in flight across one edge it cannot model, while it still walks the rows past them along
    their fall-through; the tree's source rows carry the same ones, so they compare as any other finding."""
    from kerneltools.compose import live
    out_problems = []
    for p in range(len(unit.parts)):
        g = comp.walks[(unit.name, p)]
        _how, path = _run_walk(texts, g.at, comp.upw, len(texts))
        got = check_rows([texts[a // S.ROW] for a in path], [out.words[a // S.ROW] for a in path], path, comp.arch)
        if got["status"] != "clean":
            out_problems.append(f"{unit.name} part {p}: its walk: {got.get('hazards') or got.get('notice')}")
    src, base = unit.source, unit.start // S.ROW
    lo, hi = unit.at // S.ROW, (unit.at + unit.span) // S.ROW
    kept = [r for r in range(lo, hi) if r * S.ROW not in walk_rows]       # source row base + i went to kept[i]
    if len(kept) != unit.size // S.ROW:
        return out_problems             # walk_problems names it
    at = {r * S.ROW: unit.start + i * S.ROW for i, r in enumerate(kept)}
    theirs, ours = live.jump_targets(src), live.jump_targets(out)
    trees = {c.tree.entry.offset: c.tree for c in comp.copies.values() if c.unit is unit}
    for _entry, tree in sorted(trees.items()):
        fns = [tree.entry] + [f for f in tree.members if f.offset != tree.entry.offset]
        spans = [(f.offset // S.ROW - base, (f.offset + f.size) // S.ROW - base) for f in fns]   # unit rows [a, b)
        addrs = [r * S.ROW for a, b in spans for r in range(kept[a], kept[b - 1] + 1)
                 if r * S.ROW not in walk_rows or live.falls_through(texts[r - 1])]
        sources = [r * S.ROW for a, b in spans for r in range(base + a, base + b)]
        walked = _findings(["NOP" if a in walk_rows else texts[a // S.ROW] for a in addrs],
                           [out.words[a // S.ROW] for a in addrs], addrs, comp.arch, at,
                           {b: ts for b, ts in ours.items() if b in set(addrs)})
        source = _findings([src.texts[a // S.ROW] for a in sources], [src.words[a // S.ROW] for a in sources],
                           sources, comp.arch, {a: a for a in sources},
                           {b: ts for b, ts in theirs.items() if b in set(sources)})
        notice = walked[0] or source[0]
        if notice:
            out_problems.append(f"{unit.name}: the scheduler of record cannot check {tree.name} in normal mode: "
                                f"{notice}")
            continue
        for a, kind in walked[2]:
            if kind == "cfg-truncated" or a is not None and S.root(texts[a // S.ROW]) in _TABLE_BRANCHES:
                row = f"0x{a:x} {texts[a // S.ROW]!r}" if a is not None else "no row"
                out_problems.append(f"{unit.name}: in normal mode the scheduler of record cannot follow {tree.name}'s "
                                    f"transfer at {row} (X3 {kind}), so it cannot judge the rows past it")
        out_problems += [f"{unit.name}: in normal mode, with its landings, {tree.name}: {k}"
                         for k in sorted(walked[1] - source[1])]
    return out_problems


def schedule_check(program, arch: str) -> dict:
    """The scheduler of record's checks of one generated program's words as written: its stall floors
    (``sched.verify_emitted``), then its scoreboard rules along every path (``Scheduler.verify_barriers``, S1 to
    S7). Allow at least two cycles between setting and waiting on a scoreboard."""
    return check_rows(program.texts, program.words, [program.at + k * S.ROW for k in range(len(program.words))],
                      arch)


def check_rows(texts, words, addrs, arch: str, tables=None) -> dict:
    """``schedule_check`` of rows at ``addrs``, which need not follow each other (a walk's path), with ``tables``
    (``{BRX address: [its targets' addresses]}``) filed as the jump tables' proven landings, without which the
    scheduler of record follows no BRX: its result, with the floors' findings under ``floors`` and the scoreboard
    rules' under ``barriers``."""
    from kerneltools.sassedit import sched
    from rsi_core.sass_text import scheduler_targets
    shown = list(texts)
    texts = scheduler_targets([t.rstrip(";") + " ;" for t in texts], addrs)
    with sched.jump_table_landings_for_texts(tables, texts):
        got = sched.verify_emitted(texts, [int(w).to_bytes(S.ROW, "little") for w in words], addrs, arch)
        if got["status"] == "unavailable":
            return got
        hazards = sched.verify_written(texts, [int(w) for w in words], addrs, arch)
    floors = got.get("hazards", []) if got["status"] == "hazards" else []
    if isinstance(hazards, str):
        return {"status": "unavailable", "notice": hazards}

    def row(k):
        return f"0x{addrs[k]:x} {shown[k]!r}" if 0 <= k < len(addrs) else "no row"
    found = floors + [f"{h.rule} {h.kind} at {row(h.i)}, with {row(h.j)}" + (f": {h.note}" if h.note else "")
                      for h in hazards]
    return {**got, "status": "hazards" if found else "clean", "hazards": found, "floors": floors,
            "barriers": list(hazards)}
