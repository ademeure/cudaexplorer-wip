"""What a SASS row reads and writes: its register destination, the registers it reads, and their widths."""
from __future__ import annotations

import re as _re

from rsi_core.sass_text import write_mask


_PRED = _re.compile(r"^@!?U?P[T\d]+\s+")  # a leading guard predicate: "@P0 ", "@!P0 ", "@PT "

_REG = _re.compile(r"\bR(\d+)\b")

# opcodes whose first register operand is not a written GPR destination
_NO_DEST = ("ST", "RED", "ATOM", "BRA", "BRX", "EXIT", "BAR", "MEMBAR", "CALL", "RET",
            "NOP", "DEPBAR", "WARPSYNC", "YIELD", "TMA", "ELECT", "BMOV",
            "NANOSLEEP",  # NANOSLEEP R32 reads its duration register
            "JMP", "JMX",  # a jump reads its target: JMX R0 reads R0:R1
            # sass_rw's _nodest/_cctl roots read every register they name (CCTLT.IVTH R5 reads R5)
            "CCTL", "ERRBAR", "CGAERRBAR", "KILL", "BPT", "TRAP", "PMTRIG", "BREAK", "BSSY",
            "ACQBULK", "ACQSHMINIT", "ENDCOLLECTIVE", "FENCE", "PREEXIT",
            "SETCTAID", "SETLMEMBASE")  # SETCTAID.X R5 / SETLMEMBASE R5 read R5 (sass_rw)


def strip_pred(disasm: str) -> str:
    """Drop a leading guard-predicate prefix (a predicate-register read, never a GPR)."""
    return _PRED.sub("", disasm, count=1)


def dest_and_reads(disasm: str):
    """(dest_gpr|None, set(read_gprs)): the dest is the first operand when it is a real ``R<n>``; stores,
    control ops and predicate writers have none. Case-blind."""
    disasm = _analyze._law_text(disasm)
    regs = [int(x) for x in _REG.findall(disasm)]
    op = disasm.split()[0] if disasm.split() else ""
    if not regs or op.startswith(_NO_DEST) or "SETP" in op or op.startswith(("PLOP", "VOTEU")):
        return None, set(regs)
    toks = [t.strip() for t in disasm[len(op):].split(",")]
    first = toks[0]
    if _PLAIN_PRED.match(first) and op.split(".")[0] in _R_AFTER_PRED_DEST:
        # ``LOP3.LUT P0, R4, ...``: written predicates, then the register destination
        k = 0
        while k < len(toks) and _PLAIN_PRED.match(toks[k]):
            k += 1
        first = toks[k] if k < len(toks) else ""
    m = _re.match(r"R(\d+)$", first)
    if not m:
        return None, set(regs)
    dest = int(m.group(1))
    reads = list(regs)
    reads.remove(dest)
    return dest, set(reads)


# roots whose leading predicate destinations are followed by a register destination
_R_AFTER_PRED_DEST = frozenset({"LOP3", "SHFL", "IMNMX"})

_W64_DT = _re.compile(r"\.(?:F|S|U)?64\b")


def dest_pair_width(op: str) -> int:
    """GPR width (1/2/4) of an opcode's destination, operand-precise: a wide dest's halves land at
    different cycles (IMAD.WIDE lo readable at stall 3, hi at 5 on sm_100a)."""
    base = op.split(".")[0]
    if base in ("SHF", "MATCH"):
        # MATCH.ANY.U64 R4, R6 compares a pair and writes one mask register
        return 1
    if ".128" in op:
        return 4
    parts = op.split(".")
    if base in ("DADD", "DMUL", "DFMA", "CLMAD"):
        # CLMAD writes a pair with no width suffix (an odd destination faults 715 on sm_120a)
        return 2
    if base == "IMAD":
        return 2 if "WIDE" in parts else 1
    if base == "F2I":
        return 2 if ("S64" in parts or "U64" in parts) else 1
    if base == "I2F":
        return 2 if "F64" in parts else 1
    if base == "F2F":
        # F2F.<dst>.<src>: the first dtype, whatever modifiers come before (F2F.FTZ.F64.BF16 writes
        # R8:R9)
        dts = _float_dtypes(parts)
        return 2 if dts and dts[0] == "F64" else 1
    if base in ("FFMA2", "FADD2", "FMUL2", "LEPC"):
        # a packed pair of F32 and a 64-bit PC are register pairs
        return 2
    if base == "CS2R":
        return 1 if "32" in parts else 2  # CS2R R4, SRZ writes R4:R5
    return 2 if _W64_DT.search(op) else 1


def reads_pair_expanded(op: str, disasm: str, reads):
    """The read set with 64-bit source pairs expanded, operand-precise: blanket expansion manufactures
    false dependencies (IMAD.WIDE's multiplier is 32-bit). Checked against sass_rw's life ranges over
    every operand shape of the sm_120a/100a/103a corpora."""
    base = op.split(".")[0]
    parts = op.split(".")
    out = set(reads)
    body = strip_pred(disasm).split(";")[0]
    toks = body.split(None, 1)
    ops = [t.strip() for t in toks[1].split(",")] if len(toks) == 2 else []
    # a register destination behind leading predicates is written and must not widen as a source
    k = 0
    while k < len(ops) and _re.match(r"!?U?P(?:T|\d+)$", ops[k]):
        k += 1
    # Only roots known to write the register behind their predicates: elsewhere it is a source
    # (ISETP ... P0, PT, R88; MATCH.ALL PT, R7, R2 reads R7).
    m = (_re.match(r"R(\d+)$", ops[k]) if 0 < k < len(ops) and base in _LEAD_DEST_ROOTS else None)
    if m is None and base in ("ATOM", "ATOMS", "ATOMG") and ops and _re.match(r"R(\d+)$", ops[0]):
        k, m = 0, _re.match(r"R(\d+)$", ops[0])
    lead_dest = int(m.group(1)) if m else None
    # the sources follow that destination, which may be read too (IMNMX.U64 PT, PT, R22, R22, R14)
    srcs = (set(reads) if lead_dest is None else
            {int(r) for r in _REG.findall(",".join(ops[k + 1:]))} & set(reads))
    if lead_dest is not None and lead_dest not in srcs:
        # written only: dest_and_reads' read of it would be a false hazard
        out.discard(lead_dest)
    out |= {int(r) + 1 for r in _ADDR64_RE.findall(body)}
    if "E" in parts[1:] and base != "LDGSTS":
        # An .E memory op addresses 64-bit: every bracket register is a pair. Not LDGSTS: its first
        # bracket is a 32-bit shared address.
        for br in _re.findall(r"\[([^\]]*)\]", body):
            out |= {int(r) + 1 for r in _REG.findall(br)}
    if base in ("DADD", "DMUL", "DFMA", "DSETP", "CLMAD"):
        # every source of these is a pair
        out |= {r + 1 for r in reads}
    elif base == "F2I" and "F64" in parts:
        out |= {r + 1 for r in reads}
    elif base == "I2F" and ("S64" in parts or "U64" in parts):
        out |= {r + 1 for r in reads}
    elif base == "F2F" and _f2f_src_is_f64(parts):
        out |= {r + 1 for r in reads}
    elif base == "IMAD" and ("WIDE" in parts or "HI" in parts):
        # the addend is the last non-predicate operand; IMAD.WIDE.X ends with its carry, and RZ widens
        # nothing
        tail = [t for t in ops if not _re.match(r"!?U?P(?:T|\d+)$", t)]
        m = (_re.match(r"[-~]?\|?R(\d+)(\.reuse)?\|?$", tail[-1]) if len(tail) > 1 else None)
        if m:
            out.add(int(m.group(1)) + 1)
    elif base in ("FFMA2", "FADD2", "FMUL2"):
        # a .F32x2 source is a register pair; a .F32 one is a scalar broadcast
        for t in ops[1:]:
            m = _re.match(r"[-~]?\|?R(\d+)", t)
            if m and ".F32x2" in t:
                out.add(int(m.group(1)) + 1)
    elif base in ("RET", "CALL", "BRX", "JMX"):
        out |= {r + 1 for r in reads}  # a register target is a 64-bit address
    elif base in _MEM_LOAD_ROOTS:
        # Address sources are pairs only via .64/.E, and a plain ``LDC.U8 R10, c[0x0][R7+0x4c8]`` reads
        # its index as a pair (sass_rw synth tier); every other LDC form reads one register.
        if base == "LDC" and parts[1:] == ["U8"]:
            out |= {int(r) + 1 for r in _re.findall(r"\bc\[[^\]]*\]\s*\[R(\d+)", body)}
    elif base in _MEM_DATA_ROOTS:
        w = _mem_data_width(parts)
        if w > 1 and "]" in body:
            # the data follows the address; an atomic's result register comes before it and is written
            after = body[body.rindex("]") + 1:]
            for r in _REG.findall(after):
                if int(r) in reads:
                    out |= {int(r) + k for k in range(w)}
    elif base == "AST" and "64" in parts and "]" in body:
        # AST.P.64 a[UR8+0x208], R8, R16: the data R8:R9 is a pair, the vertex register is not
        m = _re.search(r"\bR(\d+)", body[body.rindex("]") + 1:])
        if m:
            out.add(int(m.group(1)) + 1)
    elif ("64" in parts and base not in _W64_DATA_ONLY_ROOTS) or (
            base in _W64_SOURCE_ROOTS
            and any(p in ("U64", "S64", "F64") for p in parts)):
        # A .64 ALU form and a 64-bit compare/min-max/round read every source as a pair. MATCH's leading
        # register is its result mask unless the value is in the same register.
        wide = set(srcs)
        if base == "MATCH" and k < len(ops):
            m = _re.match(r"R(\d+)$", ops[k])
            later = {int(r) for r in _REG.findall(",".join(ops[k + 1:]))}
            if m and int(m.group(1)) not in later:
                wide.discard(int(m.group(1)))
        out |= {r + 1 for r in wide}
    return out


# a uniform root's general-register twin, whose pair and width rules it shares
_UR_ROOT_TWIN = {"CS2UR": "CS2R", "VOTEU": "VOTE"}

# roots writing a UR behind leading predicates, and roots _NO_DEST catches that write their leading UR
_UR_AFTER_PRED_DEST = frozenset({"R2UR", "ELECT"})

_UR_LEAD_DEST = frozenset({"REDUX", "ELECT"})

# uniform roots that only read their UR operands
_UR_READ_ONLY = frozenset({"UVIRTCOUNT", "CCTLT", "USETSHMSZ", "USETMAXREG"})

# texture roots: the UR handle is a pair
_UR_TEX_ROOTS = frozenset({"TEX", "TLD", "TLD4", "TXD", "TMML", "TXQ"})

# TMA ops: the first bracket spans dims + this many URs, every other bracket and the descriptor a pair
_UTMA_EXTRA = {"UTMALDG": 2, "UTMASTG": 1, "UTMAREDG": 1, "UTMACCTL": 1, "UTMAPF": 0}

_R_ONLY = _re.compile(r"(?<![\w.])R(\d+)\b")  # R<n>, never UR<n>

_UR_ONLY = _re.compile(r"(?<![\w.])UR(\d+|Z)\b")


def _ur_as_r(disasm: str) -> str:
    """The row read in the UR namespace: every R<n> as RZ, every UR<n> as R<n>, a uniform root as its
    twin, so the R helpers answer for URs with the R rules."""
    body = strip_pred(_analyze._law_text(disasm)).split(";")[0].strip()
    if not _UR_ONLY.search(body):
        return ""
    op, _, rest = body.partition(" ")
    root, dot, mods = op.partition(".")
    twin = _UR_ROOT_TWIN.get(root) or (root[1:] if root.startswith("U") and len(root) > 1 else root)
    rest = _UR_ONLY.sub(lambda m: "R" + m.group(1), _R_ONLY.sub("RZ", rest))
    return ("%s%s%s %s" % (twin, dot, mods, rest)).strip()


def ur_dest_and_reads(disasm: str):
    """(dest_ur|None, set(read_urs)): dest_and_reads for the uniform registers. URZ is no
    register; a branch's leading UR is read; a store's bracketed UR is an address."""
    t = _ur_as_r(disasm)
    if not t:
        return None, set()
    op = t.split()[0]
    root = op.split(".")[0]
    if strip_pred(_analyze._law_text(disasm)).split()[0].split(".")[0] in _UR_READ_ONLY:
        return None, {int(n) for n in _R_ONLY.findall(t[len(op):])}
    d, reads = dest_and_reads(t)
    if root == "LDCU" and "256" in op.split("."):
        # LDCU.256 UR0, UR2, c[...]: UR2 is a second destination, not a read
        toks = [x.strip() for x in t[len(op):].split(",")]
        m = _re.match(r"R(\d+)$", toks[1]) if len(toks) > 1 else None
        if m and not _re.search(r"\b%s\b" % m.group(0), ",".join(toks[2:])):
            # unless it is also the bank index
            reads = set(reads) - {int(m.group(1))}
    if d is None and (root in _UR_AFTER_PRED_DEST or root in _UR_LEAD_DEST):
        toks = [x.strip() for x in t[len(op):].split(",")]
        k = 0
        while k < len(toks) and _PLAIN_PRED.match(toks[k]):
            k += 1
        m = (_re.match(r"R(\d+)$", toks[k])
             if k < len(toks) and (k > 0 or root in _UR_LEAD_DEST) else None)
        if m:
            d = int(m.group(1))
            reads = set(reads) - {d}
    return d, set(reads)


def ur_overwrite_regs(disasm: str, dest: int) -> set:
    """The URs a row fully replaces, including both destinations of LDCU.256."""
    mask = write_mask(disasm)
    if mask is not None:
        return {int(r[2:]) for r in mask if r.startswith("UR")}
    return {dest + k for k in range(ur_dest_width(disasm))}


# memory ops whose destination spans the data width (LDG.E.64 R4 writes R4:R5)
_MEM_WRITER = _re.compile(r"^(?:LD|ATOM|SULD|SUATOM)")


def _overwrite_regs(b: dict, arch: str) -> set:
    """The registers an unguarded row writes, retiring a producer's: exactly its destination's span. A
    width this cannot see retires too little, which over-reports and never hides a hazard."""
    mask = write_mask(b.get("disasm") or "")
    if mask is not None:
        return {int(r[1:]) for r in mask if r.startswith("R")}
    op, dest = b["op"], b["dest"]
    parts = op.split(".")
    w = dest_pair_width(op)
    if _MEM_WRITER.match(parts[0]):
        w = max(w, _mem_data_width(parts))
    mma = _analyze._mma_result(op, arch)
    if mma is not None:
        w = max(w, mma[2])
    return {dest + k for k in range(w)}


def ur_dest_width(disasm: str) -> int:
    """URs a row's UR destination spans (UMOV.64 / UIADD3.64 / UIMAD.WIDE / CS2UR 2, USHF.*.U64 1)."""
    t = _ur_as_r(disasm)
    return dest_pair_width(t.split()[0]) if t else 1


def ur_reads_expanded(disasm: str, reads) -> set:
    """The UR read set with 64-bit pairs expanded as reads_pair_expanded does for R, plus a memory
    descriptor and a constant bank index, each a UR pair (sass_rw)."""
    t = _ur_as_r(disasm)
    if not t or not reads:
        return set(reads)
    op = t.split()[0]
    parts = op.split(".")
    out = reads_pair_expanded(op, t, reads)
    out |= {int(n) + 1 for n in _re.findall(r"\b(?:desc|cx)\[R(\d+)\]", t)}
    root = "U" + parts[0]
    brs = _re.findall(r"\[([^\]]*)\]", t)
    if root in _UTMA_EXTRA:
        # UTMALDG.2D [UR8], [UR4], desc[URZ] reads UR8..UR11 and UR4:UR5
        dims = max([int(p[0]) for p in parts if _re.fullmatch(r"\dD", p)] or [1])
        dims += 3 if "GATHER4" in parts else 0
        for k, br in enumerate(brs):
            w = dims + _UTMA_EXTRA[root] if k == 0 else 2
            out |= {int(n) + j for n in _R_ONLY.findall(br) for j in range(w)}
    elif root == "UBLKCP":
        # [dst], [src]: pairs, but G.S's shared source is one UR
        for k, br in enumerate(brs):
            w = 1 if (k == 1 and parts[1:2] == ["G"]) else 2
            out |= {int(n) + j for n in _R_ONLY.findall(br) for j in range(w)}
    elif parts[0] == "SYNCS" and "64" in parts and "]" in t:
        # SYNCS.EXCH.64 URZ, [UR4+0x10], UR6: the data after the address is a pair
        out |= {int(n) + 1 for n in _R_ONLY.findall(t[t.rindex("]") + 1:])}
    elif root in ("ULDCU", "ULDC"):
        # a plain bracket addresses through a UR pair; the bank form c[0x0][UR17+0x10] reads one UR
        for br in _re.findall(r"(?<![\w\]])\[([^\]]*)\]", t):
            out |= {int(n) + 1 for n in _R_ONLY.findall(br)}
    elif root == "ULDGSTS" and "E" in parts[1:] and len(brs) > 1:
        # under .E the global bracket's UR offset is a pair; the shared bracket's is one UR
        out |= {int(n) + 1 for br in brs[1:] for n in _R_ONLY.findall(br)}
    elif parts[0] in _UR_TEX_ROOTS:
        # a texture's UR header handle is a pair, bindless or not
        out |= {r + 1 for r in reads}
    elif root in ("UBRXU", "UJMXU") and "DIV" in parts[1:]:
        # BRXU.DIV / JMXU.DIV jump through the pair UR4:UR5; the plain forms read one
        out |= {r + 1 for r in reads}
    elif root == "UMOV64IUR":
        # MOV64IUR R8, UR8 moves the pair UR8:UR9
        out |= {r + 1 for r in reads}
    # a 64-bit global address [R4.64+UR8]: the UR offset is a pair too
    for br in brs:
        if ".64" in br:
            out |= {int(n) + 1 for n in _R_ONLY.findall(br)}
    return out


def _float_dtypes(parts):
    return [p for p in parts[1:] if _re.fullmatch(r"(?:F|BF|TF|E\dM)\d+", p)]


def _f2f_src_is_f64(parts) -> bool:
    """F2F.<dst>.<src>: whether the source dtype is F64 (modifiers may come first)."""
    dts = _float_dtypes(parts)
    return len(dts) >= 2 and dts[1] == "F64"


_ADDR64_RE = _re.compile(r"\bR(\d+)\.64\b")

# roots whose register right behind leading predicates is written (sass_rw)
_LEAD_DEST_ROOTS = ("SHFL", "IMNMX", "LOP3", "ATOM", "ATOMG", "ATOMS")

_W64_SOURCE_ROOTS = ("ISETP", "IMNMX", "MATCH", "FRND")

# roots whose .64 is the width of a destination or one data operand, never of their register
# sources (ALD.64 R8, a[UR8], R16 reads R16)
_W64_DATA_ONLY_ROOTS = ("ALD", "AST", "AL2P", "ARRIVES", "SYNCS")

# memory ops whose register operands outside the brackets are data
_MEM_DATA_ROOTS = ("ST", "STG", "STS", "STL", "ATOM", "ATOMG", "ATOMS", "RED", "REDG", "STSM")

# loads: every register source is an address or a constant-bank index
_MEM_LOAD_ROOTS = ("LD", "LDG", "LDS", "LDL", "LDSM", "LDGSTS", "LDGMC", "LDC", "LDCU")


def _mem_data_width(parts) -> int:
    if parts[0] == "STSM" and parts[-1] in ("2", "4"):
        return int(parts[-1])  # STSM.16.MT88.4: four registers
    if "128" in parts or "256" in parts or any(p in ("F16x8", "BF16x8", "F32x4") for p in parts):
        return 4  # .256: two quads, each spans four
    if "96" in parts:
        return 3
    if "64" in parts or any(p in ("U64", "S64", "F64", "F32x2", "F16x4", "BF16x4") for p in parts):
        return 2
    return 1


_PLAIN_PRED = _re.compile(r"^U?P(\d+|T)$", _re.I)


from kerneltools.sassedit import analyze as _analyze  # noqa: E402
