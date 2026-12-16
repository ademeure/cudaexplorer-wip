"""Map CUDA variables to SASS registers for optimized (-O3 -lineinfo) code."""
# Register-debug sections exist only at -O0/-G, so this uses the line table; the splitter makes
# each split line define one value. Home rule: the destination of the last SASS instruction
# attributed to line L; other destinations are "connected". Unrolling makes "last" ambiguous,
# so instruction clusters are reported, never guessed (docs/REGISTER_MAPPING.md).
from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from rsi_core import serve_mode

from . import sasstext

# Destinations come from syntax, not opcode tables: after strip_guard a leading register token is
# one ("[...]", "B#" and labels are not). P# and UR# destinations are real outputs.
_GPR = re.compile(r"^(R\d+)\b")
# tokens that can fill a destination slot; zero registers fill one but are dropped
_DEST_TOK = re.compile(r"^(R\d+|RZ|UR\d+|URZ|UP\d+|UPT|P\d+|PT)$")
_ZERO_REGS = {"RZ", "URZ", "PT", "UPT"}


def dest_register(sass: str) -> Optional[str]:
    """Primary GPR destination only; see dest_registers."""
    s = sasstext.strip_guard(sass)
    parts = s.split(None, 1)
    if len(parts) < 2:
        return None
    first = parts[1].split(",", 1)[0].strip()
    m = _GPR.match(first)
    if m and m.group(1) != "RZ":
        return m.group(1)
    return None


def _reg_class(tok: str) -> str:
    if tok.startswith("UR"):
        return "UR"
    if tok.startswith("UP"):
        return "UP"
    if tok.startswith("R"):
        return "R"
    return "P"   # P# / PT


def _dest_slots(sass: str) -> List[str]:
    """Operand tokens in destination slots, in slot order, zero registers kept."""
    s = sasstext.strip_guard(sass)
    parts = s.split(None, 1)
    if len(parts) < 2:
        return []
    ops = [o.strip() for o in parts[1].split(",")]
    if not ops or not _DEST_TOK.match(ops[0]):
        return []
    slots = [ops[0]]
    # slot 1 is a destination only for these pairs (``MOV R4, R5`` reads R5)
    _PAIRS = {("R", "P"), ("P", "P"), ("P", "R"), ("UR", "UP"), ("UP", "UP")}
    if len(ops) > 1 and _DEST_TOK.match(ops[1]):
        if (_reg_class(ops[0]), _reg_class(ops[1])) in _PAIRS:
            slots.append(ops[1])
            if (len(ops) > 2 and _DEST_TOK.match(ops[2])
                    and _reg_class(ops[1]) == "P" and _reg_class(ops[2]) == "P"
                    and _reg_class(ops[0]) == "R"):
                slots.append(ops[2])
    return slots


def dest_registers(sass: str) -> List[str]:
    """All destination registers of one SASS instruction, primary one first."""
    return list(_dest_registers(sass))


# A build reads the same instruction text in every row pass (a 26k-row kernel's parts view and
# artifact both build their rows), so the parse is kept per text; callers get a fresh list.
@functools.lru_cache(maxsize=1 << 16)
def _dest_registers(sass: str) -> tuple:
    slots = _dest_slots(sass)
    dests = [t for t in slots if t not in _ZERO_REGS]
    dests.sort(key=lambda t: 0 if _reg_class(t) == "R" else 1)
    return tuple(dests)


# memory-write roots; ATOM* is absent because its old-value destination follows the normal rule
_STORE_OPS = {"ST", "STG", "STS", "STL", "RED"}

# Value-ingest roots: the destination is an input (special register, constant bank, memory),
# never a computed result. MOV/UMOV/IMAD.MOV stay out (a copy can hold a home). `contracted`
# also needs >= 2 distinct ingest dests, since a fold leaves one; a missing root only keeps the
# best-effort home, never fabricates "contracted" (docs/REGISTER_MAPPING.md).
_INGEST_OPS = {"S2R", "S2UR", "CS2R", "LDC", "LDCU", "LDG", "LDS", "LDL", "LD", "ULDC", "ULD"}


def _op_root(sass: str) -> str:
    return sasstext.base_opcode(sass)


def store_operands(sass: str) -> Optional[tuple]:
    """``(value_regs, addr_regs)`` of a memory write, else None; the first operand is the
    address and a vector store names only the value group's base register."""
    s = sasstext.strip_guard(sass)
    parts = s.split(None, 1)
    if len(parts) < 2:
        return None
    if parts[0].split(".", 1)[0] not in _STORE_OPS:
        return None
    ops = [o.strip() for o in parts[1].split(",")]
    if "[" not in ops[0]:
        return None                      # not the memory form (defensive)
    grab = lambda txt: [m.group(1) for m in re.finditer(r"\b(R\d+)\b", txt)
                        if m.group(1) != "RZ"]
    addr_regs: List[str] = []
    for r in grab(ops[0]):
        if r not in addr_regs:
            addr_regs.append(r)
    val_regs: List[str] = []
    for r in grab(", ".join(ops[1:])):
        if r not in val_regs:
            val_regs.append(r)
    return (val_regs, addr_regs)


def source_registers(sass: str) -> List[str]:
    """Every GPR after the destination slots (``FADD R6, R6, R7`` reads R6)."""
    return list(_source_registers(sass))


@functools.lru_cache(maxsize=1 << 16)   # per text, as _dest_registers
def _source_registers(sass: str) -> tuple:
    s = sasstext.strip_guard(sass)
    parts = s.split(None, 1)
    if len(parts) < 2:
        return ()
    ops = [o.strip() for o in parts[1].split(",")]
    src = ops[len(_dest_slots(sass)):]        # drop the dest-slot operands only
    out: List[str] = []
    for o in src:
        for m in re.finditer(r"\b(R\d+)\b", o):
            if m.group(1) != "RZ" and m.group(1) not in out:
                out.append(m.group(1))
    return tuple(out)


# a guest build's worker keeps both parses for one build, since a row's text holds a visitor's immediates
serve_mode.clear_at_sweep(_dest_registers.cache_clear)
serve_mode.clear_at_sweep(_source_registers.cache_clear)


@dataclass
class InsnRec:
    addr: int
    sass: str
    dest: Optional[str]        # primary destination (R#/UR#/P#/UP#), or None
    dests: List[str] = field(default_factory=list)  # ALL destination registers


@dataclass
class RegBinding:
    line: int                 # split-source line that defines this value
    op: str                   # operator token / callee spelling ('' when none)
    label: str                # variable / temp name (what to show)
    subexpr: str              # original sub-expression text
    orig_start: int           # original-source char range (for UI highlight)
    orig_end: int
    home: Optional[str]       # home register (dest of LAST attributed instr), or None
    connected: List[str]      # dest regs of the other attributed instructions
    insns: List[InsnRec]      # full evidence
    clusters: int             # # of contiguous instruction clusters on this line
    unrolled_suspect: bool    # clusters>1 -> "last instruction" is ambiguous; flagged
    part: Optional[int] = None          # global index into the artifact's parts[]
    # the part's structural signals (splitter.Part), serialised only when True
    arith: bool = False       # arithmetic/bitwise combination of operands
    load: bool = False        # memory read (subscript / deref)
    cast: bool = False        # explicit conversion
    assign: bool = False      # assignment to an existing lvalue
    decl: bool = False        # variable declaration
    # "register", "no_register_output" (SASS without a writable dest), "contracted" (operand
    # setup only, folded into a consumer), "shared_memory" (a `__shared__` decl) or "fused" (no SASS)
    classification: str = "register"
    # lexical speculation: the one part reading this fused value's name, when unambiguous
    fused_into: Optional[int] = None
    fused_from: List[int] = field(default_factory=list)
    # a vanished load's nearest earlier identical load with SASS (reused by CSE, not contracted)
    cse_of: Optional[int] = None
    # stores: the value register (``home``, never the address) and the address registers
    store_value: Optional[str] = None
    store_addr: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "line": self.line, "op": self.op, "label": self.label,
            "subexpr": self.subexpr, "orig_start": self.orig_start,
            "orig_end": self.orig_end, "home": self.home,
            "connected": self.connected, "clusters": self.clusters,
            "unrolled_suspect": self.unrolled_suspect,
            "part": self.part, "classification": self.classification,
            "insns": [{"addr": r.addr, "sass": r.sass, "dest": r.dest,
                       "dests": r.dests} for r in self.insns],
        }
        for k in ("arith", "load", "cast", "assign", "decl"):
            if getattr(self, k):
                d[k] = True                 # omit a signal boolean when False
        if self.fused_into is not None:
            d["fused_into"] = self.fused_into
            d["fused_method"] = "lexical"
        if self.fused_from:
            d["fused_from"] = self.fused_from
        if self.cse_of is not None:
            d["cse_of"] = self.cse_of
            d["cse_method"] = "lexical-identical-expr"
        if self.store_value is not None:
            d["store_value"] = self.store_value
        if self.store_addr:
            # address registers are reported even for a value-less store
            d["store_addr"] = self.store_addr
        return d


def _count_clusters(addrs: List[int], step: int = 0x10, gap_factor: int = 8) -> int:
    """Separated runs of instruction addresses: scheduling leaves small gaps, unrolling large."""
    if not addrs:
        return 0
    a = sorted(addrs)
    clusters = 1
    for i in range(1, len(a)):
        if a[i] - a[i - 1] > step * gap_factor:
            clusters += 1
    return clusters


def build_register_map(parts: List[dict], insns) -> dict:
    by_line: Dict[int, list] = {}
    for i in insns:
        if i.line is not None:
            by_line.setdefault(i.line, []).append(i)
    for v in by_line.values():
        v.sort(key=lambda x: x.addr)

    bindings: List[RegBinding] = []
    zctr = 0                       # stable per-function synthetic-name counter (z1, z2, …)
    for p in parts:
        # match the logical (#line) number the line table reports, and the file basename
        L = p.get("logical_line") or p["out_line"]
        pf = os.path.basename(p.get("file") or "") or None
        ins = [i for i in by_line.get(L, [])
               if pf is None or getattr(i, "file", None) is None
               or os.path.basename(i.file) == pf]
        recs = []
        for i in ins:
            ds = dest_registers(i.sass)
            recs.append(InsnRec(i.addr, i.sass, ds[0] if ds else None, ds))
        reg_recs = [r for r in recs if r.dests]
        # Stores: the last insn is usually the ST, so read its operands: the value register is
        # home, address registers get the "addr" role.
        store_value: Optional[str] = None
        store_addr: List[str] = []
        if p.get("assign"):
            for r in recs:                      # last store insn wins, like the home rule
                so = store_operands(r.sass)
                if so:
                    # address registers hold &target: they stay out of "connected"
                    store_value = so[0][0] if so[0] else None
                    store_addr = so[1]
        # Contracted: every register-writing insn is an ingest op materialising >= 2 operands,
        # so the op folded into a consumer: no home, ingest dests stay "connected".
        ingest_dests: List[str] = []
        all_ingest = bool(reg_recs)
        for r in reg_recs:
            if _op_root(r.sass) in _INGEST_OPS:
                for d in r.dests:
                    if d not in ingest_dests:
                        ingest_dests.append(d)
            else:
                all_ingest = False
        contracted = (not store_value and p.get("arith")
                      and all_ingest and len(ingest_dests) >= 2)
        if contracted:
            home = None
        elif p.get("assign") and not store_value:
            # a store without a value GPR: the last insn computes the address, so no home
            home = None
        else:
            home = store_value if store_value else (reg_recs[-1].dest if reg_recs else None)
        connected: List[str] = []
        for r in reg_recs:
            for d in r.dests:
                if d != home and d not in connected \
                        and (not store_addr or d not in store_addr):
                    connected.append(d)     # an addr reg keeps its own role instead
        if store_value:
            classification = "register"     # the value lives in store_value
        elif contracted:
            classification = "contracted"   # operand setup only; op folded into a consumer
        elif recs and home:
            classification = "register"
        elif recs:
            classification = "no_register_output"
        elif "__shared__" in (p.get("text") or ""):
            # a `__shared__` declaration is an allocation, not a fused value: no guesses
            classification = "shared_memory"
        else:
            classification = "fused"
        clusters = _count_clusters([r.addr for r in recs])
        # The shown name: a temp as-is, a def/store part's variable or a per-function z1, z2...
        # placeholder (never a whole declaration), else the short text label.
        label = p.get("temp")
        if not label:
            if p.get("decl") or p.get("assign"):
                label = p.get("defined_name") or defined_name(p, p.get("text") or "")
                if not label:
                    zctr += 1
                    label = f"z{zctr}"
            else:
                label = p.get("text") or ""
        bindings.append(RegBinding(
            line=L, op=p.get("op", "") or "", label=label,
            subexpr=p.get("text", ""), orig_start=p.get("start_off", 0),
            orig_end=p.get("end_off", 0), home=home, connected=connected,
            insns=recs, clusters=clusters, unrolled_suspect=clusters > 1,
            part=p.get("part_idx"), classification=classification,
            store_value=store_value, store_addr=store_addr,
            arith=bool(p.get("arith")), load=bool(p.get("load")),
            cast=bool(p.get("cast")), assign=bool(p.get("assign")),
            decl=bool(p.get("decl")),
        ))

    # Lexical fused-into speculation: a fused part whose name exactly one other part with SASS
    # reads was likely folded into it; names defined twice are excluded (scope-blind rule).
    name_def_count: Dict[str, int] = {}
    for p in parts:
        nm = p.get("defined_name")
        if nm:
            name_def_count[nm] = name_def_count.get(nm, 0) + 1
    bi_of_part = {b.part: bi for bi, b in enumerate(bindings) if b.part is not None}
    # a vanished load is reuse (CSE) in a load/store ISA, never contraction: no fused_into
    _norm = lambda s: " ".join((s or "").split())
    for p, b in zip(parts, bindings):     # bindings are parallel to parts
        if b.classification not in ("fused", "contracted") or b.part is None:
            continue
        if b.load:
            best = None
            for q, qb in zip(parts, bindings):
                if (qb.part is not None and qb.part != b.part
                        and q.get("load")
                        and _norm(q.get("text")) == _norm(p.get("text"))
                        and q.get("out_line", 1 << 30) < p.get("out_line", 0)
                        and qb.insns):
                    if best is None or q["out_line"] > parts[best[0]]["out_line"]:
                        best = (qb.part, qb)
            if best is not None:
                b.cse_of = best[0]
            continue
        nm = p.get("defined_name")
        if nm and name_def_count.get(nm, 0) != 1:
            continue                       # shadowed/duplicated name -> no inference
        readers = p.get("read_by") or []
        if len(readers) != 1:
            continue                       # ambiguous (or unread) -> no inference
        tgt = readers[0]
        tbi = bi_of_part.get(tgt)
        if tbi is None or not bindings[tbi].insns:
            continue                       # reader outside this fn / also fused
        b.fused_into = tgt
        bindings[tbi].fused_from.append(b.part)

    # register -> [{line, role, label}], roles "home", "connected" and (stores) "addr"
    by_register: Dict[str, List[dict]] = {}
    for bi, b in enumerate(bindings):
        if b.home:
            by_register.setdefault(b.home, []).append(
                {"binding": bi, "line": b.line, "role": "home", "label": b.label})
        for c in b.connected:
            by_register.setdefault(c, []).append(
                {"binding": bi, "line": b.line, "role": "connected", "label": b.label})
        for a in b.store_addr:
            by_register.setdefault(a, []).append(
                {"binding": bi, "line": b.line, "role": "addr", "label": b.label})

    return {
        "schema": "lineinfo-split/regmap@1",
        "method": "split-line + lineinfo: home = dest of last attributed SASS insn "
                  "(GPR R#, uniform UR#, or predicate P#); others = connected. "
                  "Stores: home = the ST's stored-VALUE operand register "
                  "(syntax-exact; base register for vector stores) and the ST's "
                  "address registers get role 'addr' — never 'value of'. A "
                  "value-less store (e.g. STG.E [..], RZ) claims NO home — its "
                  "address regs still get role 'addr', never home/connected. "
                  "Parts with SASS but no register dest = no_register_output; a "
                  "zero-SASS __shared__ declaration = shared_memory (a fact, no "
                  "guess); an arithmetic part whose only register writes are value-"
                  "ingest ops materialising >=2 operands = contracted (op folded "
                  "into a consumer, no home — crossval-validated); the remaining "
                  "zero-SASS parts are fused (fused_into is labeled lexical "
                  "speculation, shared by contracted). Static, no -G, no runtime. "
                  "Unrolling flagged.",
        "bindings": [b.to_dict() for b in bindings],
        "by_register": by_register,
        "unrolled_suspects": [b.line for b in bindings if b.unrolled_suspect],
    }


def build_line_register_map(insns) -> dict:
    """The register map of an import, which never compiles its source and so has no split parts:
    one binding per source line the rows name (``file``, ``line``), whose home is the destination
    of the last row on that line that writes a register, the other destinations connected. A line
    can hold several values, so the map says it is line-level (``level``), coarser than a split
    build's. A binding names no rows: they are the function's rows on its line."""
    by_line: Dict[tuple, list] = {}
    for i in insns:
        if i.line and i.file:                    # DWARF line 0 is no line
            by_line.setdefault((i.file, i.line), []).append(i)
    bindings: List[dict] = []
    by_register: Dict[str, List[dict]] = {}
    for (f, line), rows in sorted(by_line.items()):
        rows.sort(key=lambda x: x.addr)
        written = [d for d in (dest_registers(r.sass) for r in rows) if d]
        home = written[-1][0] if written else None
        connected = list(dict.fromkeys(d for ds in written for d in ds if d != home))
        clusters = _count_clusters([r.addr for r in rows])
        bi, label = len(bindings), "%s:%d" % (os.path.basename(f), line)
        bindings.append({"file": f, "line": line, "label": label, "home": home,
                         "connected": connected, "clusters": clusters,
                         "unrolled_suspect": clusters > 1,
                         "classification": "register" if home else "no_register_output"})
        for reg, role in [(home, "home")] * bool(home) + [(c, "connected") for c in connected]:
            by_register.setdefault(reg, []).append(
                {"binding": bi, "line": line, "role": role, "label": label})
    return {
        "schema": "lineinfo-split/regmap@1",
        "level": "line",
        "method": "line-level, for an import (no split parts): home = dest of the last SASS "
                  "instruction attributed to the source line; others = connected. A line can "
                  "compute several values, so a home is the line's last one. Static, no -G. "
                  "Unrolling flagged.",
        "bindings": bindings,
        "by_register": by_register,
        "unrolled_suspects": [b["line"] for b in bindings if b["unrolled_suspect"]],
    }


# Source-level dependency graph over split parts (method "lexical"): each part defines one name
# (its temp or the declared/assigned variable); "reads" are parts whose name appears in its
# statement, "read_by" the inverse, self-reads excluded.

_IDENT = re.compile(r"[A-Za-z_]\w*")

DEPS_METHOD = ("lexical: identifier match over split-source statements; "
               "defined name = temp, or declared/assigned variable for "
               "def/store parts; self-reads excluded")


def _statement_text(lines: List[str], out_line: int, max_lines: int = 8) -> str:
    """The comment-stripped split-source statement that starts at out_line."""
    buf = []
    for i in range(out_line - 1, min(out_line - 1 + max_lines, len(lines))):
        s = lines[i].split("//", 1)[0]
        buf.append(s)
        if ";" in s or "{" in s:
            break
    return " ".join(buf)


def _find_assign(stmt: str) -> int:
    """Offset of the first assignment '=' (plain or compound); -1 if none."""
    i = 0
    n = len(stmt)
    while i < n:
        c = stmt[i]
        if c == "=":
            if i + 1 < n and stmt[i + 1] == "=":
                i += 2
                continue
            prev = stmt[i - 1] if i else ""
            if prev in "<>!=":
                # `<=`, `>=`, `!=`, `==` compare; `<<=` and `>>=` assign
                prev2 = stmt[i - 2] if i >= 2 else ""
                if not (prev in "<>" and prev2 == prev):
                    i += 1
                    continue
            return i
        i += 1
    return -1


def _strip_template_args(s: str) -> str:
    """Drop balanced ``<...>`` template-argument groups from a declarator LHS."""
    out: List[str] = []
    depth = 0
    for ch in s:
        if ch == "<":
            depth += 1
        elif ch == ">":
            if depth:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def _declared_name(decl: str) -> Optional[str]:
    """The declared identifier in a declarator LHS, initializer already removed."""
    # the last identifier before ``(``, ``{`` or ``[``, template args stripped
    s = _strip_template_args(decl)
    for i, ch in enumerate(s):
        if ch in "([{":
            s = s[:i]
            break
    ids = _IDENT.findall(s)
    return ids[-1] if ids else None


def defined_name(part: dict, stmt: str) -> Optional[str]:
    """The name a part defines: its temp, else the declared or assigned variable, else None
    (the caller makes a placeholder)."""
    if part.get("temp"):
        return part["temp"]
    if not (part.get("decl") or part.get("assign")):
        return None
    s = stmt.strip().rstrip("{;").strip()
    eq = _find_assign(s)
    if eq >= 0:
        # the last identifier before '=' (``for (int t = 0`` -> t)
        lhs = _strip_template_args(s[:eq]).split("[", 1)[0]
        ids = _IDENT.findall(lhs)
        return ids[-1] if ids else None
    return _declared_name(s)


def compute_part_deps(parts: List[dict], split_source: str,
                      sources_by_file: Optional[Dict[str, str]] = None) -> List[dict]:
    """Annotate parts in place with part_idx, defined_name, reads and read_by.
    ``sources_by_file`` gives each file's split source (``out_line`` restarts per file)."""
    lines_main = split_source.splitlines()
    lines_by_file = {f: s.splitlines() for f, s in (sources_by_file or {}).items()}

    def _lines(p):
        return lines_by_file.get(p.get("file"), lines_main)

    stmts = [_statement_text(_lines(p), p["out_line"]) for p in parts]
    defs: Dict[str, List[int]] = {}
    for idx, p in enumerate(parts):
        p["part_idx"] = idx
        name = defined_name(p, stmts[idx])
        p["defined_name"] = name
        if name:
            defs.setdefault(name, []).append(idx)   # in out_line order

    for idx, p in enumerate(parts):
        reads: List[int] = []
        own = p.get("defined_name")
        for ident in _IDENT.findall(stmts[idx]):
            if ident == own or ident not in defs:
                continue   # own-name occurrences (decl or self-read) excluded
            cands = defs[ident]
            # nearest definition above (earlier part index), else the first below (loop-carried)
            before = [c for c in cands if c < idx]
            src = before[-1] if before else cands[0]
            if src != idx and src not in reads:
                reads.append(src)
        p["reads"] = sorted(reads)
        p["read_by"] = []
    for idx, p in enumerate(parts):
        for src in p["reads"]:
            parts[src]["read_by"].append(idx)
    return parts
