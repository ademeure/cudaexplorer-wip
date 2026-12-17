"""The operand text model and the analytic R/W rules of sass_rw, which loads them.

parse_inst splits an instruction's text and regs_in names the registers a token holds. RULES maps
an opcode root to ``rule(mods, ops, rw)``, which fills ``rw``. A rule reads no table of its own:
the MMA oracle reads the classifier's synth tier through ``rw.state()``. Every table is immutable
(a frozenset, a tuple or a MappingProxyType), because sassrw_native's Rust port copies them and its
guards see a name rebound, never an item changed in place; RULES is the one mutable table, and it
keeps its own ``intact`` flag.
"""
import re
from types import MappingProxyType

GUARD_RE = re.compile(r"^@(!?)(U?P)(\d+|T)\s+")
REG_RE = re.compile(r"\b(UR|UP|R|P)(\d+|Z|T)\b(\.64)?")
OPC_SPLIT_RE = re.compile(r"\s+")


def _reg(kind, num, width=1):
    """Expand a register reference to its canonical names (pairs/quads)."""
    if num in ("Z", "T"):
        return []
    n = int(num)
    return [f"{kind}{n + i}" for i in range(width)]


def split_operands(s):
    """Split an operand string on top-level commas (brackets nest)."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    last = "".join(cur).strip()
    if last:
        out.append(last)
    return out


# Before an indexed constant bank's UR handle: `cx[` (or `cx [ UR4]`).
_CX_HANDLE_RE = re.compile(r"\bcx\s*\[\s*$")


def regs_in(tok, width=1, ur_width=1):
    """Register refs in a token; ``width`` applies to R, ``ur_width`` to UR. A
    `.64` suffix and an indexed constant bank's `cx[URn]` handle force a pair."""
    found = []
    if tok.startswith("desc[") or tok.startswith("gdesc["):
        ur_width = max(ur_width, 2)  # descriptors are >= 64-bit (HGMMA gdesc: 4 URs)
    for m in REG_RE.finditer(tok):
        kind, num, p64 = m.group(1), m.group(2), m.group(3)
        if kind == "R":
            w = 2 if p64 else width
        elif kind == "UR":
            w = 2 if p64 else ur_width
            if _CX_HANDLE_RE.search(tok, 0, m.start()):
                # -plr reads URn and URn+1 for the handle on every root and arch.
                w = max(w, 2)
        else:
            w = 1
        found.extend(_reg(kind, num, w))
    return found


def _is_pred_tok(tok):
    t = tok.lstrip("!")
    return re.fullmatch(r"U?P(\d+|T)", t) is not None


def _is_reg_tok(tok):
    t = tok.lstrip("!-~|").rstrip("|")
    t = t.split(".")[0]
    return re.fullmatch(r"U?R(\d+|Z)", t) is not None


def parse_inst(text):
    """Split SASS text -> (guard_regs, opcode_sig, mods, ops)."""
    text = text.strip().rstrip(";").strip()
    guard = []
    m = GUARD_RE.match(text)
    if m:
        guard = _reg(m.group(2), m.group(3))
        text = text[m.end():]
    parts = OPC_SPLIT_RE.split(text, maxsplit=1)
    opc = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    rest = rest.replace(".reuse", "")
    pieces = opc.split(".")
    return guard, opc, pieces[0], pieces[1:], split_operands(rest) if rest else []


def _tok_ctx(op):
    if op.startswith(("desc[", "gdesc[")):
        return "desc"
    if op.startswith(("tmem[", "idesc[")):
        return "tmem"
    if op.startswith("["):
        return "mem"
    return "bare"


def operand_shape(ops):
    """Shape fingerprint: one letter per operand (P/R/U/V/I/M/D/T/O)."""
    out = []
    for op in ops:
        t = op.lstrip("!-~|")
        ctx = _tok_ctx(op)
        if ctx == "desc":
            out.append("D")
        elif ctx == "tmem":
            out.append("T")
        elif op.startswith("["):
            out.append("M")
        elif re.match(r"U?P(\d+|T)\b", t):
            out.append("P" if not t.startswith("UP") else "V")
        elif re.match(r"UR(\d+|Z)\b", t):
            out.append("U")
        elif re.match(r"R(\d+|Z)\b", t):
            out.append("R")
        elif re.match(r"-?[0-9]|0x|INF|QNAN", t):
            out.append("I")
        else:
            out.append("O")
    return "".join(out)


# Width for every R/UR operand on the unknown-shape path only (classify()'s
# `rule is None` branch). A pair-wide novel form under width 1 drops its high
# halves (a missed dependency); an over-claim only over-stalls. It stays 1 so
# the classifier matches the validated corpus; raise it only after re-running
# validate_rw and the gate battery. Predicates are never widened.
UNKNOWN_DEP_WIDTH = 1


def _unknown_default(ops, rw):
    """The no-rule fallback: every leading bare register or predicate is both
    written and read, the rest are reads, every R/UR at UNKNOWN_DEP_WIDTH, and
    the unknown flag is set.

    Roles inside the leading run are unknowable, and an ops[0]-only dest model
    would demote later dests (PSETP's second predicate, TLD4.R's quad) to reads.
    The write gives consumers their wait edge; the self-read keeps regflow from
    reading the claimed write as a kill."""
    uw = UNKNOWN_DEP_WIDTH
    rw.unknown = True
    rw.guessed = True
    i = 0
    while i < len(ops) and (_is_reg_tok(ops[i]) or _is_pred_tok(ops[i])):
        rw.writes.update(regs_in(ops[i], width=uw, ur_width=uw))
        rw.reads.update(regs_in(ops[i], width=uw, ur_width=uw))
        i += 1
    for op in ops[i:]:
        rw.reads.update(regs_in(op, width=uw, ur_width=uw))


# Element bits of packed-vector types (`<type>x<N>`: F32x4, BF16x4, E4M3x16).
_VEC_ELEM_BITS = MappingProxyType({"F32": 32, "F16": 16, "BF16": 16, "E4M3": 8, "E5M2": 8})
_VEC_MOD_RE = re.compile(r"([A-Z][A-Z0-9]*)x(\d+)")


def mem_width(mods):
    if "128" in mods:
        return 4
    if "96" in mods:
        return 3
    if "64" in mods or "F64" in mods or "S64" in mods or "U64" in mods:
        return 2  # LDGMC F64/S64 values are pairs, as ATOM/RED's are
    # A packed vector fills N * bits / 32 registers (-plr); an unknown element
    # type counts 32 bits, which can only over-claim.
    for m in mods:
        v = _VEC_MOD_RE.fullmatch(m)
        if v:
            bits = _VEC_ELEM_BITS.get(v.group(1), 32) * int(v.group(2))
            return max(1, -(-bits // 32))
    return 1


def _std(dest_w=1, src_w=1, n_dests=1, lead_pred_dests=0, ur_src_w=1):
    """Standard ALU shape: [P dests...] Rd[, Rd2], sources..."""

    def rule(mods, ops, rw):
        i = 0
        for _ in range(lead_pred_dests):
            if i < len(ops) and _is_pred_tok(ops[i]):
                rw.writes.update(regs_in(ops[i]))
                i += 1
        for _ in range(n_dests):
            if i < len(ops):
                rw.writes.update(regs_in(ops[i], width=dest_w, ur_width=dest_w))
                i += 1
        for op in ops[i:]:
            rw.reads.update(regs_in(op, width=src_w, ur_width=ur_src_w))

    return rule


def _gaddr_w(op, mods):
    """Width of a plain global address bracket: pairs under `.E` or a `.64`
    base suffix (sm_120a's no-.E P-dest LDGs), else single registers."""
    return 2 if ("E" in mods or ".64" in op) else 1


def _load256_mask(mods, ops):
    """Optional component mask: the high nibble sizes the first destination,
    the low the second, each max(1, popcount) consecutive registers (-plr,
    CUDA 13.4). Omitted means ff."""
    if "256" not in mods or len(ops) != 4 \
            or not all(_is_reg_tok(op) for op in ops[:2]) \
            or not ops[2].startswith(("[", "desc[")):
        return None
    try:
        mask = int(ops[3], 0)
    except ValueError:
        return None
    return mask if 0 <= mask <= 255 else None


def _load(mods, ops, rw, gaddr=False, uaddr64=False):
    w = mem_width(mods)
    i = 0
    if len(ops) >= 2 and _is_pred_tok(ops[0]) and _is_reg_tok(ops[1]):
        # A predicate-destination load (`LDG.EF.U8 P0, R3, [R6.U32+UR8]`, sm_120a)
        # writes both the status predicate and the data register.
        rw.writes.update(regs_in(ops[0]))
        rw.writes.update(regs_in(ops[1], width=w, ur_width=w))
        i = 2
    elif "256" in mods:
        mask = _load256_mask(mods, ops) if gaddr else None
        widths = (4, 4) if mask is None else (
            max(1, (mask >> 4).bit_count()), max(1, (mask & 15).bit_count()))
        while i < len(ops) and not ops[i].startswith(("[", "desc[")) \
                and _is_reg_tok(ops[i]):
            dw = widths[i] if i < len(widths) else 4
            rw.writes.update(regs_in(ops[i], width=dw, ur_width=dw))
            i += 1
    elif ops:
        rw.writes.update(regs_in(ops[0], width=w, ur_width=w))
        i = 1
    saw_bracket = False
    for op in ops[i:]:
        if op.startswith("desc["):
            rw.reads.update(regs_in(op, ur_width=2))
            saw_bracket = True
        elif op.startswith("["):
            aw = _gaddr_w(op, mods) if gaddr else 1
            rw.reads.update(regs_in(op, width=aw,
                                    ur_width=2 if uaddr64 else aw))
            saw_bracket = True
        else:
            rw.reads.update(regs_in(op))
    # -plr marks a trailing predicate after the address `x`, used and reassigned
    # (every sm_75 cublasLt site), and this rule records that. Where every variant
    # that renders the form lets it carry a modifier (cNOT), classify's source
    # forms read it only (the operand model, sass_rw's docstring).
    if saw_bracket and ops and _is_pred_tok(ops[-1]):
        rw.writes.update(regs_in(ops[-1]))


def _loadg(mods, ops, rw):
    _load(mods, ops, rw, gaddr=True)


def _ldcu(mods, ops, rw):
    # LDCU/ULDC: the plain-bracket form addresses through a UR pair, and the
    # 32/64-bit TEXUNPACK forms write twice the size's registers (-plr).
    _load(mods, ops, rw, uaddr64=True)
    if (sorted(mods) in (["TEXUNPACK"], ["64", "TEXUNPACK"])
            and ops and _is_reg_tok(ops[0])):
        w = 2 * mem_width(mods)
        rw.writes.update(regs_in(ops[0], width=w, ur_width=w))


def _store(mods, ops, rw, gaddr=False):
    w = mem_width(mods)
    if not ops:
        return
    # Plain global brackets: R base and UR offset are pairs under .E or `.64` (_gaddr_w).
    if "256" in mods:
        # 256-bit stores read two source quads: STG.E.ENL2.256 desc[..][..], Rs0, Rs1.
        for op in ops:
            if op.startswith("desc["):
                rw.reads.update(regs_in(op, ur_width=2))
            elif op.startswith("["):
                aw = _gaddr_w(op, mods) if gaddr else 1
                rw.reads.update(regs_in(op, width=aw, ur_width=aw))
            else:
                rw.reads.update(regs_in(op, width=4, ur_width=4))
        return
    for op in ops[:-1]:
        if op.startswith("desc["):
            rw.reads.update(regs_in(op, ur_width=2))
        elif op.startswith("["):
            aw = _gaddr_w(op, mods) if gaddr else 1
            rw.reads.update(regs_in(op, width=aw, ur_width=aw))
        else:
            rw.reads.update(regs_in(op))
    rw.reads.update(regs_in(ops[-1], width=w, ur_width=w))


def _storeg(mods, ops, rw):
    _store(mods, ops, rw, gaddr=True)


def _ldgsts(mods, ops, rw):
    # LDGSTS [smem], desc[..][gmem] [, P]: store-like, so every operand is read,
    # the trailing predicate (cp.async's ignore-src input) included.
    if not ops:
        return
    has_desc = any(o.startswith("desc[") for o in ops)
    nbr = 0
    for op in ops:
        if op.startswith("desc["):
            rw.reads.update(regs_in(op, ur_width=2))
        elif op.startswith("["):
            nbr += 1
            # The second bracket is the global address (UR offsets are pairs).
            uw = _gaddr_w(op, mods) if nbr == 2 else 1
            if nbr == 1:
                # The shared offset's UR. desc forms read a run of 3 (rw_synth on sm_80, sm_89,
                # sm_90a; no arch narrower). Without desc[], sm_80-sm_89 take the global descriptor
                # from that same UR field (analyze_deps._DESC_HI0_ROOTS), and nvdisasm -plr reads it
                # as a pair on the build7 .CONSTANT rows and on .EF (#3323's review): read a pair.
                urw = 3 if has_desc else 2
            else:
                urw = uw
            rw.reads.update(regs_in(op, width=uw, ur_width=urw))
        else:
            rw.reads.update(regs_in(op))


def _ublkcp(mods, ops, rw):
    # UBLKCP [dst], [src], URsize[, desc[URd]], as -plr reads it in every spelling the rw_synth tables of sm_90a,
    # sm_100a, sm_103a and sm_120a hold (#3571): the first address as a pair, or four registers under
    # .COUNTED (UR4 to UR7 in `UBLKCP.G.S.COUNTED.STRONG.SYS [UR4], [UR10], UR11`); the second as a pair, or one
    # register for G.S; the size as one register; the descriptor as a pair.
    # The schemas encode UR addresses only. An R address in a text takes the same widths, which nothing measured.
    # test_sass_rw_ublkcp.py pins it.
    counted = "COUNTED" in mods
    nbr = nsize = 0
    for op in ops:
        if op.startswith("["):
            nbr += 1
            width = (4 if counted else 2) if nbr == 1 else (1 if mods[:2] == ["G", "S"] else 2)
            rw.reads.update(regs_in(op, width=width, ur_width=width))
        elif op.startswith("UR") and not nsize:
            nsize += 1
            rw.reads.update(regs_in(op, ur_width=1))
        else:
            rw.reads.update(regs_in(op))


_UBLKPF_MODS = MappingProxyType({"UBLKPF": ("L2",)})
_UBLKPF_ADDR_RE = re.compile(r"\[UR(\d+|Z)(\+-?0x[0-9a-fA-F]+)?\]")
_UBLKPF_SIZE_RE = re.compile(r"UR(\d+|Z)")
_UBLKPF_DESC_RE = re.compile(r"desc\[UR(\d+|Z)\]")


def _ublkpf(mods, ops, rw, root="UBLKPF"):
    # UBLKPF.L2 [URa], URsize[, desc[URp]] reads the
    # address and descriptor as UR pairs and the size as one UR (-plr, 353 rows).
    # Any other shape is a guess.
    if not (tuple(mods) == _UBLKPF_MODS[root] and len(ops) in (2, 3)
            and _UBLKPF_ADDR_RE.fullmatch(ops[0])
            and _UBLKPF_SIZE_RE.fullmatch(ops[1])
            and (len(ops) == 2 or _UBLKPF_DESC_RE.fullmatch(ops[2]))):
        _unknown_default(ops, rw)
        return
    rw.reads.update(regs_in(ops[0], ur_width=2))
    rw.reads.update(regs_in(ops[1]))
    if len(ops) == 3:
        rw.reads.update(regs_in(ops[2], ur_width=2))


def _ublkred(mods, ops, rw):
    # UBLKRED [dst], [src], URsize[, desc[URd]] (the bulk async reduce), as -plr reads it in every entry of the
    # rw_synth tables of sm_90a, sm_100a, sm_103a and sm_120a (#5830): the first address as a pair, or
    # four registers under .COUNTED; the second address and the size as one register each; the descriptor as a
    # pair. It writes no register. The tables hold UR operands only, so any other shape is a guess and fails
    # closed. Without this rule the root was opaque to regflow, and one UBLKRED row fenced every register it
    # reached (#5830). test_sass_rw_ublkred.py pins it.
    if not (len(ops) in (3, 4)
            and _UBLKPF_ADDR_RE.fullmatch(ops[0])
            and _UBLKPF_ADDR_RE.fullmatch(ops[1])
            and _UBLKPF_SIZE_RE.fullmatch(ops[2])
            and (len(ops) == 3 or _UBLKPF_DESC_RE.fullmatch(ops[3]))):
        _unknown_default(ops, rw)
        return
    rw.reads.update(regs_in(ops[0], ur_width=4 if "COUNTED" in mods else 2))
    rw.reads.update(regs_in(ops[1]))
    rw.reads.update(regs_in(ops[2]))
    if len(ops) == 4:
        rw.reads.update(regs_in(ops[3], ur_width=2))


def _frnd(mods, ops, rw):
    # FRND.F64: dest and source are pairs.
    w = 2 if "F64" in mods else 1
    if ops:
        rw.writes.update(regs_in(ops[0], width=w, ur_width=w))
    for op in ops[1:]:
        rw.reads.update(regs_in(op, width=w, ur_width=w))


def _usel(mods, ops, rw):
    # USEL[.64]: .64 selects UR pairs.
    w = 2 if "64" in mods else 1
    if ops:
        rw.writes.update(regs_in(ops[0], ur_width=w))
    for op in ops[1:]:
        rw.reads.update(regs_in(op, ur_width=w))


def _atom(mods, ops, rw, gaddr=False, cas_run=False):
    # ATOM[G|S][.E].OP[.size] [Pd,] Rd, [addr], Rval[, Rval2]; also SYNCS.EXCH/.RED.
    w = mem_width(mods)
    if "F64" in mods or "U64" in mods or "S64" in mods or "64" in mods:
        w = max(w, 2)
    # SYNCS.ARRIVE.TRANS64: the token makes the dest a pair; values stay 32-bit.
    dw = max(w, 2) if "TRANS64" in mods else w
    i = 0
    npred = 1
    while i < npred and i < len(ops) and _is_pred_tok(ops[i]):
        rw.writes.update(regs_in(ops[i]))
        i += 1
    # A dest only when the operand is a bare register: in SYNCS.PHASECHK.TRYWAIT
    # it is the mbarrier address bracket.
    if i < len(ops) and not ops[i].startswith("[") and \
            _is_reg_tok(ops[i]):
        rw.writes.update(regs_in(ops[i], width=dw, ur_width=dw))
        i += 1
    # SYNCS.CAS reads the compare and swap values as one run (rw_synth SYNCS.CAS.64|UMUU).
    cas = cas_run and "CAS" in mods
    for op in ops[i:]:
        if op.startswith("desc["):
            # Address operand: the data width does not apply.
            rw.reads.update(regs_in(op, ur_width=2))
        elif op.startswith("["):
            aw = _gaddr_w(op, mods) if gaddr else 1
            rw.reads.update(regs_in(op, width=aw, ur_width=aw))
        elif cas:
            rw.reads.update(regs_in(op, width=2 * w, ur_width=2 * w))
            cas = False
        else:
            rw.reads.update(regs_in(op, width=w, ur_width=w))


def _atomg(mods, ops, rw):
    _atom(mods, ops, rw, gaddr=True)


def _syncs(mods, ops, rw):
    _atom(mods, ops, rw, cas_run=True)


def _red(mods, ops, rw, gaddr=False):
    w = mem_width(mods)
    if "F64" in mods or "U64" in mods or "S64" in mods:
        w = max(w, 2)
    for op in ops:
        if op.startswith("desc["):
            rw.reads.update(regs_in(op, ur_width=2))
        elif op.startswith("["):
            aw = _gaddr_w(op, mods) if gaddr else 1
            rw.reads.update(regs_in(op, width=aw, ur_width=aw))
        else:
            rw.reads.update(regs_in(op, width=w, ur_width=w))


def _redg(mods, ops, rw):
    _red(mods, ops, rw, gaddr=True)


def _imad(mods, ops, rw):
    wide = "WIDE" in mods
    # .WIDE writes a dest pair; .HI reads its addend as a pair though the dest is 32-bit.
    hi = "HI" in mods
    dw = 2 if wide else 1
    i = 0
    if ops:
        rw.writes.update(regs_in(ops[i], width=dw, ur_width=dw))
        i += 1
    while i < len(ops) and _is_pred_tok(ops[i]):  # carry-out predicate
        rw.writes.update(regs_in(ops[i]))
        i += 1
    srcs = ops[i:]
    # Trailing predicate sources (.X).
    for j, op in enumerate(srcs):
        is_last_reg = j == len(srcs) - 1 or all(
            _is_pred_tok(t) for t in srcs[j + 1 :]
        )
        if _is_pred_tok(op):
            rw.reads.update(regs_in(op))
        elif (wide or hi) and _is_reg_tok(op) and is_last_reg:
            rw.reads.update(regs_in(op, width=2, ur_width=2))  # 64-bit addend
        else:
            rw.reads.update(regs_in(op))


def _alu64(mods, ops, rw):
    """ALU ops with optional 64-bit operands (IMNMX.S64, IADD.64): width 2 with a
    64-bit dtype mod; predicates before the first source are dests, later ones
    reads; the first register is the dest."""
    w = 2 if any(m in ("S64", "U64", "64", "F64") for m in mods) else 1
    n_reg = 0  # 0 before dest, 1 before first source, >= 2 sources
    for op in ops:
        if _is_pred_tok(op):
            (rw.writes if n_reg <= 1 else rw.reads).update(regs_in(op))
        elif _is_reg_tok(op):
            if n_reg == 0:
                rw.writes.update(regs_in(op, width=w, ur_width=w))
            else:
                rw.reads.update(regs_in(op, width=w, ur_width=w))
            n_reg += 1
        else:
            rw.reads.update(regs_in(op, width=w, ur_width=w))
            n_reg = max(n_reg, 2)


def _iadd3(mods, ops, rw):
    w = 2 if "64" in mods else 1
    i = 0
    if ops:
        rw.writes.update(regs_in(ops[i], width=w, ur_width=w))
        i += 1
    while i < len(ops) and _is_pred_tok(ops[i]):  # carry-outs
        rw.writes.update(regs_in(ops[i]))
        i += 1
    for op in ops[i:]:
        rw.reads.update(regs_in(op, width=w, ur_width=w))


def _ffma2(mods, ops, rw):
    # FFMA2/FADD2/FMUL2: dest is a pair; sources only when tagged .F32x2.
    if ops:
        rw.writes.update(regs_in(ops[0], width=2, ur_width=2))
    for op in ops[1:]:
        w = 2 if ".F32x2" in op else 1
        rw.reads.update(regs_in(op, width=w, ur_width=w))


def _pred_mask(ops):
    for tok in reversed(ops):
        if re.fullmatch(r"0x[0-9a-fA-F]+", tok):
            return int(tok, 16)
    return 0x7F


def _r2p(mods, ops, rw):
    # R2P PR, Ra, mask: writes the predicates the mask selects.
    mask = _pred_mask(ops)
    rw.writes.update(f"P{i}" for i in range(7) if mask & (1 << i))
    for op in ops:
        rw.reads.update(regs_in(op))


def _p2r(mods, ops, rw):
    if ops:
        rw.writes.update(regs_in(ops[0]))
    for op in ops[1:]:
        rw.reads.update(regs_in(op))
    # .B1/.B2/.B3 place the bank in an Rd byte. Silicon reads the masked
    # predicates (P2R_SEMANTICS.md); skipping them is a deliberate under-claim
    # until a floor re-mine (FIX_PLAN B8).
    if not any(b in mods for b in ("B1", "B2", "B3")):
        mask = _pred_mask(ops)
        rw.reads.update(f"P{i}" for i in range(7) if mask & (1 << i))


def _call(mods, ops, rw):
    rw.barrier = True
    for op in ops:
        rw.reads.update(regs_in(op, width=2))


def _indirect_branch(mods, ops, rw):
    # BRX, BRXU and JMX jump to a 64-bit address in a register pair whose text names only the low
    # half: `BRX R4 -0xa340` reads R4:R5 (nvdisasm -plr on a build7 word of every arch), and
    # `BRXU UR4 -0x10` and `JMX R4` read UR4:UR5 and R4:R5 (every arch's rw_synth table; build7 has
    # no JMX row). ptxas sign-extends the high half into place right before the branch
    # (`SHF.R.S32.HI R5, RZ, 0x1f, R4`), so a model that reads one register lets a schedule or an
    # edit move that write past the branch (#346). A guard or a predicate operand stays one register.
    # JMXU stays ruleless on purpose: its target is never resolved (regflow's _RESOLVABLE_INDIRECT),
    # so its row keeps the read-everything fence an unknown row gets.
    for op in ops:
        rw.reads.update(regs_in(op, width=2, ur_width=2))


GMMA_SHAPE_RE = re.compile(r"^(\d+)x(\d+)x(\d+)$")
# Dense MMA shapes: "8x8x4" or concatenated "16816"/"1688"/"8816".
_MMA_CONCAT = MappingProxyType({
    "16816": (16, 8, 16), "16832": (16, 8, 32), "16864": (16, 8, 64),
    "1688": (16, 8, 8), "1684": (16, 8, 4),
    "8816": (8, 8, 16), "8832": (8, 8, 32), "884": (8, 8, 4),
    "8864": (8, 8, 64), "168256": (16, 8, 256),
})


def _mma_shape(mods):
    for md in mods:
        m = GMMA_SHAPE_RE.match(md)
        if m:
            return int(m.group(1)), int(m.group(2)), int(m.group(3))
        if md in _MMA_CONCAT:
            return _MMA_CONCAT[md]
    return None


# MMA roots whose operands take the synth tier's per-operand widths: the
# register MMAs (_densemma) and, on a synth hit only, the UTC*MMAs and the GMMAs.
# The GMMAs are in sass_rw.SYNTH_SKIP (#3543), so they reach the synth tier only
# under prefer_rule=False, as rowrw_audit asks.
_MMA_REG_ROOTS = frozenset({"HMMA", "IMMA", "DMMA", "QMMA", "OMMA", "BMMA"})
_MMA_SHAPE_ROOTS = frozenset({"HGMMA", "QGMMA", "IGMMA", "BGMMA",
                              "UTCHMMA", "UTCIMMA", "UTCQMMA", "UTCOMMA"})


def _mma_table_key(opc, shape):
    """A register MMA's operands come in one fixed order, so its opcode keys it;
    a GMMA's ordinals depend on its operand kinds, so the shape (minus UP
    letters) keys it too."""
    if opc.split(".", 1)[0] in _MMA_REG_ROOTS:
        return opc
    return opc, shape.replace("V", "")


def _mma_oracle_widths(opc, shape, state):
    """{ordinal: (write width, read width)} of a warp-MMA's R/UR operands, in
    print order, from the synth tier of the classifier ``state`` (D132-D134):
    the max over every probed rendering, since one can be cut short. None
    without a synth rendering. The state's _MMA_ORACLE memo holds (synth
    table, {key: {ordinal: (w_w, w_r)}}), rebuilt when the table is replaced."""
    table, widths = state._MMA_ORACLE
    if table is not state.SYNTH:
        widths = {}
        roots = _MMA_REG_ROOTS | _MMA_SHAPE_ROOTS
        for key, by_ps in state.SYNTH.items():
            opc_k, shape_k, _n = key.rsplit("|", 2)
            if opc_k.split(".", 1)[0] not in roots:
                continue
            ordinal, k = {}, 0
            for i, ch in enumerate(shape_k):
                if ch in "RU":
                    ordinal[i] = k
                    k += 1
            cur = widths.setdefault(_mma_table_key(opc_k, shape_k), {})
            for spec in by_ps.values():
                for e in spec:
                    o = ordinal.get(e["op"])
                    if o is None or e["sub"]:
                        continue
                    w0, r0 = cur.get(o, (0, 0))
                    cur[o] = (max(w0, e["w_w"]), max(r0, e["w_r"]))
        state._MMA_ORACLE = (state.SYNTH, widths)
    return widths.get(_mma_table_key(opc, shape))


def _mma_oracle_floor(opc, ops, rw):
    """Raise each register operand to the synth tier's width; never lowers.
    Only D takes a write width: -plr writes no other operand, and spreading
    sm_90a's stale GMMA A/C writes would add defs regflow reads as kills."""
    shape, state = operand_shape(ops), rw.state()
    fl = _mma_oracle_widths(opc, shape, state) if state.SYNTH else None
    if not fl:
        return
    k = 0
    for op, ch in zip(ops, shape):
        if ch not in "RU":
            continue
        o_w, o_r = fl.get(k, (0, 0))
        if o_w and k == 0:
            rw.writes.update(regs_in(op, width=o_w, ur_width=o_w))
        if o_r:
            rw.reads.update(regs_in(op, width=o_r, ur_width=o_r))
        k += 1


def _densemma(mods, ops, rw, in_bits_override=None, root=None):
    """HMMA/IMMA/DMMA/QMMA/OMMA/BMMA, D += A*B: per-thread registers are
    elements * bits / 1024. Operands: D, A, B, C[, P][, metadata].
    ``in_bits_override`` sizes A/B by a container width (QMMA). The synth
    oracle's per-operand widths raise the shape arithmetic."""
    shp = _mma_shape(mods)
    # Element widths in bits (FP4 packs two per byte).
    if (root == "DMMA" and shp is not None) or "F64" in mods or any(
            m in ("8x8x4",) for m in mods):
        # DMMA is FP64 at every shape (D133). An unknown shape token keeps the
        # 4-register default below: 8 would over-claim past the synth guard.
        acc_bits = in_bits = 64
    else:
        acc_bits = 16 if "F16" in mods and "F32" not in mods else 32
        if any(m in ("E4M3", "E5M2", "S8", "U8", "BF8") for m in mods):
            in_bits = 8
        elif any(m in ("S4", "U4", "E2M1") for m in mods):
            in_bits = 4  # FP4/INT4 (OMMA.SF E2M1: A=4 regs, B=2 @16864)
        elif any(m in ("POPC", "AND", "XOR") for m in mods):
            in_bits = 1  # BMMA binary forms: 1-bit A/B
        elif "TF32" in mods:
            in_bits = 32
        else:
            in_bits = 16
    if in_bits_override is not None:
        in_bits = in_bits_override
    # Shapes no PTX `mma` has for their type break the arithmetic (-plr, D132):
    # 16-bit HMMA.1684 and HMMA.SP.1688 read A/B in the TF32 layout, sm_75
    # HMMA.884 reads two registers per operand, a 4-bit IMMA.SP at K=32 reads B
    # in the 8-bit layout.
    if root == "HMMA" and in_bits == 16 and (
            shp == (16, 8, 4) or ("SP" in mods and shp == (16, 8, 8))):
        in_bits = 32
    if shp is None:
        # Unknown shape: pessimistic widths.
        dw = aw = bw = 4 if acc_bits < 64 else 8
    else:
        m_, n_, k_ = shp
        dw = max(1, m_ * n_ * acc_bits // 1024)
        aw = max(1, m_ * k_ * in_bits // 1024)
        bw = max(1, k_ * n_ * in_bits // 1024)
        if "SP" in mods:  # 2:4 sparsity stores half the A registers
            aw = max(1, aw // 2)
        if root == "HMMA" and shp == (8, 8, 4):
            dw, aw, bw = max(dw, 2), 2, 2
        if root == "IMMA" and "SP" in mods and in_bits == 4 and k_ == 32:
            bw = max(bw, k_ * n_ * 8 // 1024)
    # Positional: D, A, B, C, then predicates and descriptors.
    bare = [op for op in ops if _is_reg_tok(op) and not op.startswith(
        ("desc", "gdesc", "idesc", "[", "tmem"))]
    widths = [dw, aw, bw, dw]
    if "SP" in mods:
        # Sparse metadata: a pair with block scaling (.SF.SP), else one register (-plr).
        widths.append(2 if "SF" in mods else 1)
    if bare:
        rw.writes.update(regs_in(bare[0], width=widths[0]))
    for idx, op in enumerate(bare[1:], 1):
        w = widths[idx] if idx < len(widths) else 1
        rw.reads.update(regs_in(op, width=w))
    if root is not None:
        _mma_oracle_floor(".".join([root] + list(mods)), ops, rw)
    for op in ops:
        if _is_pred_tok(op) or op.startswith(("desc", "gdesc", "idesc")):
            rw.reads.update(regs_in(op))


def _gmma_last_bare(ops):
    last = None
    for op in ops[1:]:
        if _is_reg_tok(op) and not op.startswith(("gdesc", "desc")):
            last = op
    return last


def _gmma(mods, ops, rw):
    # Warpgroup MMA (HGMMA/QGMMA/IGMMA/BGMMA) over 128 threads: D is
    # M*N*acc_bytes/512 registers, a register A is M*K*a_bits/4096.
    m_ = n_ = k_ = None
    acc_b = 4
    a_bits = 16
    for md in mods:
        mm = GMMA_SHAPE_RE.match(md)
        if mm:
            m_, n_, k_ = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
        elif md == "F16":
            acc_b = 2
        elif md in ("E4M3", "E5M2", "S8", "U8"):
            a_bits = 8
        elif md == "TF32":
            a_bits = 32
        elif md in ("AND", "XOR", "POPC"):
            # BGMMA's 1-bit elements (-plr, sm_90a).
            a_bits = 1
    if m_ is None:
        m_, n_, k_ = 64, 128, 16
    dw = max(1, m_ * n_ * acc_b // 512)
    # A row holds K*bits = 256 for every PTX wgmma type; -plr gives the non-PTX
    # 16-bit K8 shapes 4 registers too, so the row is floored at 256.
    aw = max(1, m_ * max(k_ * a_bits, 256) // 4096)
    if ops:
        rw.writes.update(regs_in(ops[0], width=dw))
    has_desc = any(op.startswith("gdesc") for op in ops)
    after_desc = False  # a gdesc operand has been seen
    c_seen = False  # the accumulator-in slot has been taken
    for op in ops[1:]:
        if _is_reg_tok(op) and not op.startswith(("gdesc", "desc")):
            # Position decides, not D's register (-plr, sm_90a): a register
            # before the descriptor is A, the first after it is C (sized like D).
            toks = regs_in(op, width=1)
            if has_desc and not after_desc:
                rw.reads.update(regs_in(op, width=aw))  # A
            elif (after_desc and not c_seen) or (
                    not has_desc and toks and toks[0] in rw.writes):
                c_seen = True
                rw.reads.update(regs_in(op, width=dw))  # accumulator
            elif "SP" in mods and op is _gmma_last_bare(ops):
                # HGMMA.SP sparse metadata is a single register (life-range calibrated).
                rw.reads.update(regs_in(op, width=1))
            else:
                rw.reads.update(regs_in(op, width=aw))  # A
        elif op.startswith("gdesc"):
            # gdesc[URn] reads four URs (the A and B descriptor pairs).
            after_desc = True
            rw.reads.update(regs_in(op, ur_width=4))
        else:
            rw.reads.update(regs_in(op))


def _utma(mods, ops, rw, extra=2):
    # UTMA*.xD [URcoords], [URsmem/desc]: the coordinate vector spans dims +
    # extra URs, an op-specific offset (UTMALDG +2, UTMASTG/UTMAREDG +1, UTMAPF
    # 0). Every width matches the rw_synth data of every arch, never wider.
    dims = 1
    for m in mods:
        mm = re.fullmatch(r"(\d)D", m)
        if mm:
            dims = int(mm.group(1))
    ncoord = dims
    if "GATHER4" in mods or ("SCATTER4" in mods and dims == 2):
        # Gather/scatter: a column coord plus 4 row indices (.2D.GATHER4 spans 7
        # URs; UTMASTG.2D.SCATTER4 reads 6; other dims' .SCATTER4 the plain dims+1).
        ncoord += 3
    # The second bracket: the shared address (a pair), a 4-UR tensor address
    # under .TENSOR_GADDR. A bare uniform register is a single operand.
    addr_w = 4 if "TENSOR_GADDR" in mods else 2
    bare_w = 1
    first_mem = True
    for op in ops:
        if op.startswith("[") and first_mem:
            rw.reads.update(regs_in(op, ur_width=ncoord + extra))
            first_mem = False
        elif op.startswith("["):
            rw.reads.update(regs_in(op, ur_width=addr_w))
        elif "desc" in op:
            # descriptors are pairs
            rw.reads.update(regs_in(op, ur_width=2))
        else:
            rw.reads.update(regs_in(op, ur_width=bare_w))


def _utma_st(mods, ops, rw):
    _utma(mods, ops, rw, extra=1)


def _utma_pf(mods, ops, rw):
    _utma(mods, ops, rw, extra=0)


def _setp(src_w=1, ur_src_w=1):
    def rule(mods, ops, rw):
        # .U64/.S64 compares read register pairs (life ranges, cccl sm_120a).
        w, urw = src_w, ur_src_w
        if "U64" in mods or "S64" in mods:
            w, urw = max(w, 2), max(urw, 2)
        i = 0
        while i < len(ops) and _is_pred_tok(ops[i]) and i < 2:
            rw.writes.update(regs_in(ops[i]))
            i += 1
        for op in ops[i:]:
            rw.reads.update(regs_in(op, width=w, ur_width=urw))

    return rule


def _lop3(mods, ops, rw):
    i = 0
    if ops and _is_pred_tok(ops[0]):
        rw.writes.update(regs_in(ops[0]))
        i = 1
    if i < len(ops):
        rw.writes.update(regs_in(ops[i]))
        i += 1
    for op in ops[i:]:
        rw.reads.update(regs_in(op))


def _plop3(mods, ops, rw):
    for op in ops[:2]:
        rw.writes.update(regs_in(op))
    for op in ops[2:]:
        rw.reads.update(regs_in(op))


def _lea(mods, ops, rw):
    i = 0
    if ops:
        rw.writes.update(regs_in(ops[i]))
        i += 1
    if i < len(ops) and _is_pred_tok(ops[i]):  # carry-out
        rw.writes.update(regs_in(ops[i]))
        i += 1
    for op in ops[i:]:
        rw.reads.update(regs_in(op))


def _shfl(mods, ops, rw):
    # SHFL.mode Pd, Rd, Ra, Sb, Sc. SHFL has no 64-bit dtype on any arch; the
    # .U64 clause is a leftover of MATCH sharing this rule.
    sw = 2 if any(m in ("U64", "S64", "64") for m in mods) else 1
    i = 0
    if ops and _is_pred_tok(ops[0]):
        rw.writes.update(regs_in(ops[0]))
        i = 1
    if i < len(ops):
        rw.writes.update(regs_in(ops[i]))
        i += 1
    for op in ops[i:]:
        rw.reads.update(regs_in(op, width=sw, ur_width=sw))


def _match(mods, ops, rw):
    # MATCH.ALL Pd, Rd, Ra (both dests written) and MATCH.ANY Rd, Ra are the
    # attested renderings (a pair under .U64); anything else fails closed.
    sw = 2 if any(m in ("U64", "S64", "64") for m in mods) else 1
    i = 1 if (ops and re.fullmatch(r"P\d+", ops[0])) else 0
    if (len(ops) - i == 2
            and all(re.fullmatch(r"R(\d+|Z)", op) for op in ops[i:])):
        if i:
            rw.writes.update(regs_in(ops[0]))
        rw.writes.update(regs_in(ops[i]))
        rw.reads.update(regs_in(ops[i + 1], width=sw, ur_width=sw))
    else:
        _unknown_default(ops, rw)


def _vote(mods, ops, rw):
    # VOTE[U].mode Rd/URd, Pd/UPd, Psrc
    i = 0
    if ops and _is_reg_tok(ops[0]):
        rw.writes.update(regs_in(ops[0]))
        i = 1
    if i < len(ops) and _is_pred_tok(ops[i]):
        rw.writes.update(regs_in(ops[i]))
        i += 1
    for op in ops[i:]:
        rw.reads.update(regs_in(op))


def _dbl(mods, ops, rw):  # DADD/DMUL/DFMA: every R/UR operand is a pair
    if ops:
        rw.writes.update(regs_in(ops[0], width=2, ur_width=2))
    for op in ops[1:]:
        rw.reads.update(regs_in(op, width=2, ur_width=2))


_CVT_FLOAT_T = ("F64", "F32", "F16", "BF16")
_CVT_INT_T = ("U64", "S64", "U32", "S32", "U16", "S16", "U8", "S8")


def _cvt_mixed(float_is_dst):
    # F2I / I2F: the float type mod describes the float side and the int mod
    # the int side, in either order (F2I.F64.FLOOR reads a pair, writes 32 bits).
    def rule(mods, ops, rw):
        ft = next((t for t in mods if t in _CVT_FLOAT_T), "F32")
        it = next((t for t in mods if t in _CVT_INT_T), "S32")
        wf = 2 if ft.endswith("64") else 1
        wi = 2 if it.endswith("64") else 1
        w_dst, w_src = (wf, wi) if float_is_dst else (wi, wf)
        if ops:
            rw.writes.update(regs_in(ops[0], width=w_dst, ur_width=w_dst))
        for op in ops[1:]:
            rw.reads.update(regs_in(op, width=w_src, ur_width=w_src))

    return rule


def _cvt(mods, ops, rw):
    # F2F/I2I/CVT: the first type mod is the dest type, the second the source.
    types = [t for t in mods if t in _CVT_FLOAT_T or t in _CVT_INT_T]
    w_dst = 2 if types and types[0].endswith("64") else 1
    w_src = 2 if len(types) > 1 and types[1].endswith("64") else 1
    if ops:
        rw.writes.update(regs_in(ops[0], width=w_dst))
    for op in ops[1:]:
        rw.reads.update(regs_in(op, width=w_src))


def _mov(mods, ops, rw):
    # MOV/UMOV.64 moves a pair (learned MOV.64|RR|2 w=2 at n=4363); other forms
    # stay width 1.
    w = 2 if "64" in mods else 1
    if ops:
        rw.writes.update(regs_in(ops[0], width=w, ur_width=w))
    for op in ops[1:]:
        rw.reads.update(regs_in(op, width=w, ur_width=w))


# Attested texture operand tails: the dimension token and TXQ's query selector
# (INVALIDn / `???` renderings fail closed).
_TEX_DIM_RE = re.compile(r"(ARRAY_)?(1D|2D|3D|CUBE)")
_TEX_HDR_RE = re.compile(r"(TEX|SAMPLER)_HEADER_\w+")


def _tex(mods, ops, rw):
    """Texture family: ``[Pd,] RdA, RdB, <1-2 R groups>, [URtex,] [imm,] dim
    [, mask]`` (life-range calibrated). Conservative supersets: two
    component-pair dests with a self-read (an over-claimed half never certifies
    a kill), width-4 sources, the UR header pair. rw.unknown stays set, so
    regflow keeps its opaque fence."""
    rw.unknown = True
    i = 0
    pred = None
    if ops and re.fullmatch(r"P(\d+|T)", ops[0]):
        pred = ops[0]
        i = 1
    d0 = i
    while i < len(ops) and re.fullmatch(r"R(\d+|Z)", ops[i]):
        i += 1
    nregs = i - d0
    tail_ok = all(
        re.fullmatch(r"UR(\d+|Z)", op) or _F2_IMM_RE.fullmatch(op)
        or _TEX_DIM_RE.fullmatch(op) or _TEX_HDR_RE.fullmatch(op)
        for op in ops[i:])
    if not (3 <= nregs <= 4) or not tail_ok:
        _unknown_default(ops, rw)  # unattested rendering: fail closed
        return
    if pred:
        rw.writes.update(regs_in(pred))
        rw.reads.update(regs_in(pred))
    for op in ops[d0:d0 + 2]:  # the two dest component-pair slots
        rw.writes.update(regs_in(op, width=2))
        rw.reads.update(regs_in(op, width=2))
    for op in ops[d0 + 2:i]:  # coordinate / derivative groups
        rw.reads.update(regs_in(op, width=4))
    for op in ops[i:]:  # UR header pair, immediates, dim
        rw.reads.update(regs_in(op, ur_width=2))


def _ldsm(mods, ops, rw):
    w = 1
    for m in mods:
        if m in ("1", "2", "4"):
            w = int(m)
        elif re.fullmatch(r"x(\d+)", m):
            w = int(m[1:])
    if "STAT" in mods and len(ops) >= 2 and _is_reg_tok(ops[0]) \
            and _is_reg_tok(ops[1]):
        # LDTM.STAT.xN.<red>.F32 Rstat, Rd, tmem[..]: one status register
        # precedes the xN tile dest (learned LDTM.STAT.x32.MAX.F32|RRT|3).
        rw.writes.update(regs_in(ops[0]))
        rw.writes.update(regs_in(ops[1], width=w))
        for op in ops[2:]:
            rw.reads.update(regs_in(op))
        return
    if any(m.startswith("U4x16P64TO8") for m in mods):
        # Packed-FP4 unpack: the dest is 2 registers (.MT1616, .M816.2) and the
        # .4 count writes four (rw_synth LDSM.U4x16P64TO8.M88.4).
        w = max(w, 2)
    elif "MT1616" in mods:
        w *= 2  # 16x16 tiles carry 2 registers per count (life-range calibrated)
    if ops:
        rw.writes.update(regs_in(ops[0], width=w))
    for op in ops[1:]:
        rw.reads.update(regs_in(op))


def _sttm(mods, ops, rw):
    # STTM[.16dp<B>bit][.x<X>] tmem[URn+off], Rs reads (B/64)*X registers and a
    # single tmem UR; STSM.<h>.MT<g>[.<N>] [Raddr], Rs reads N (life-range
    # calibration, batch5_spec.md).
    base = x = 1
    for m in mods:
        mm = re.fullmatch(r"x(\d+)", m)
        if mm:
            x = int(mm.group(1))
            continue
        mm = re.fullmatch(r"16dp(\d+)bit", m)
        if mm:
            base = max(1, int(mm.group(1)) // 64)
            continue
        if re.fullmatch(r"[124]", m):
            base = int(m)
    if not ops:
        return
    for op in ops[:-1]:
        rw.reads.update(regs_in(op))
    rw.reads.update(regs_in(ops[-1], width=base * x))


def _cs2r(mods, ops, rw):
    w = 2 if "64" in mods or not mods else 1  # CS2R defaults to 64-bit
    if ops:
        rw.writes.update(regs_in(ops[0], width=w))


def _cs2ur(mods, ops, rw):
    """CS2UR: `.32` writes one UR, no modifier or `.64` a pair, as CS2R. A
    blanket pair made `CS2UR.32 UR5` kill UR6, a live descriptor half (-plr)."""
    w = 2 if "64" in mods or not mods else 1
    if ops:
        rw.writes.update(regs_in(ops[0], width=w, ur_width=w))


def _nodest(mods, ops, rw):
    for op in ops:
        rw.reads.update(regs_in(op))


def _rpcmov(mods, ops, rw):
    """RPCMOV either sets the pc a trap returns to (``RPCMOV.32 Rpc.LO, R2`` reads R2, ``RPCMOV.64 Rpc,
    UR2`` reads UR2:UR3) or copies that pc into a register (``RPCMOV.32 R2, Rpc.LO`` writes R2 and, as
    the synth tier also lists, reads it). That is the synth tier's answer for every form on sm_75 to
    sm_120a. Read as all-sources, the copy hid its write (#3637)."""
    w = 2 if "64" in mods else 1
    if ops and not ops[0].startswith("Rpc"):
        dest = regs_in(ops[0])
        rw.writes.update(dest)
        rw.reads.update(dest)
        ops = ops[1:]
    for op in ops:
        rw.reads.update(regs_in(op, width=w, ur_width=w))


def _cctl(mods, ops, rw):
    # CCTL: a plain bracket is a global address; QFAULT's leading predicate is
    # written, never read; c[]/cx[] read single index registers and the cx[]
    # handle pair (-plr).
    for i, op in enumerate(ops):
        if i == 0 and _is_pred_tok(op):
            rw.writes.update(regs_in(op))
        elif op.startswith("["):
            aw = _gaddr_w(op, mods)
            rw.reads.update(regs_in(op, width=aw, ur_width=aw))
        else:
            rw.reads.update(regs_in(op))


_UNSET = object()


class _RulesDict(dict):
    """RULES, which says in ``intact`` whether every rule seal() saw is still in place: each key it
    sealed maps to the same object, and no key was added. sassrw_native's Rust port copies the
    sealed rules, so sass_rw uses it only while ``intact``. Every mutating method recomputes the
    flag, even when the write raises part-way, so a test that patches a rule and restores it gets
    the native path back, and a read costs one attribute. A rule function edited in place (its
    ``__code__`` or defaults changed) is not seen, and neither is a write through ``dict``'s own
    methods called on RULES directly (``dict.__setitem__(RULES, ...)``), and both are accepted."""

    intact = False
    _sealed = None

    def seal(self):
        self._sealed = dict(self)
        self.intact = True

    def _recheck(self):
        sealed = self._sealed
        if sealed is not None:
            self.intact = len(self) == len(sealed) and all(
                dict.get(self, k, _UNSET) is v for k, v in sealed.items())

    def __init__(self, *args, **kwargs):
        try:
            super().__init__(*args, **kwargs)
        finally:
            self._recheck()

    def __setitem__(self, k, v):
        try:
            super().__setitem__(k, v)
        finally:
            self._recheck()

    def __delitem__(self, k):
        try:
            super().__delitem__(k)
        finally:
            self._recheck()

    def __ior__(self, other):
        try:
            super().__ior__(other)
        finally:
            self._recheck()
        return self

    def update(self, *args, **kwargs):
        try:
            super().update(*args, **kwargs)
        finally:
            self._recheck()

    def pop(self, *args):
        try:
            return super().pop(*args)
        finally:
            self._recheck()

    def popitem(self):
        try:
            return super().popitem()
        finally:
            self._recheck()

    def clear(self):
        try:
            super().clear()
        finally:
            self._recheck()

    def setdefault(self, *args):
        try:
            return super().setdefault(*args)
        finally:
            self._recheck()


RULES = _RulesDict()


def _add(roots, rule):
    for r in roots.split():
        RULES[r] = rule


_add("LDG LD LDG_64 LDGDEPBAR", _loadg)  # global: .E addr = reg pair
_add("LDL LDS LDSLK LDLU", _load)  # shared/local: 32-bit addr
_add("LDC", _load)
_add("LDCU ULDC", _ldcu)
_add("STG ST", _storeg)
_add("STL STS STSCUL STAS", _store)
_add("LDGSTS", _ldgsts)
_add("CPASYNC", _store)  # writes smem, only reads registers
_add("ATOM ATOMG ATOMCAS", _atomg)
_add("ATOMS", _atom)
_add("SYNCS", _syncs)
_add("RED REDG", _redg)
_add("LDSM LDSMU LDTM", _ldsm)
_add("STSM STTM", _sttm)
_add("FFMA2 FADD2 FMUL2", _ffma2)
_add(
    # FMNMX3 fits _std exactly: operand 0 is the only dest and the trailing
    # predicate a source (life-range validated; no FMNMX3 on sm_120).
    "MOV32I FSEL FMNMX FMNMX3 FADD FMUL FFMA MUFU RRO FCHK "
    "HADD2 HMUL2 HFMA2 HMNMX2 SGXT SHF SHL SHR FLO POPC BREV PRMT "
    "XMAD BFE BFI ISCADD LDGSTSBAR "
    "USGXT USHF USHL USHR UFLO UPOPC UBREV UPRMT "
    "I2I I2IP F2FP TANH RELU "
    # Roots that fit _std exactly (life-range calibrated): width 1, operand 0
    # the only dest, trailing predicates read (QMUL4's .N6420/.B<n> are lane
    # swizzles, not widths).
    "VHMNMX IDP QMUL4 UFSEL UFADD UFMUL UFFMA "
    # FHFMA (+.BF16): f32 = f16*f16 + f32 from fma.rn.f32.{f16,bf16} inline PTX
    # (sm_120a fp16-law zoo); without a rule it was pair-widened as unknown.
    "FHFMA "
    # HSET2 Rd, Ra, Rb, Pp: the unknown default gave NVIDIA's own words phantom
    # S1/S4 hazards. VABSDIFF stays out: _std would misread its predicate dest.
    "HSET2 "
    # MOVM Rd, Ra: under the unknown default no WAR guarded the source, and on
    # the B300 an LD.E overwriting it 4-5 cycles later corrupted a GEMM. Barrier
    # law: sass_sched.barrier_rules WAR_R, verify_barriers S4_UNSB_ROOTS.
    "MOVM",
    _std(),
)
_FMNMX_STD = RULES["FMNMX"]


def _fmnmx(mods, ops, rw):
    """FMNMX: _std, plus the `.IS_A` predicate (`FMNMX.IS_A R42, P1, R32, R28,
    PT`) is written as well as read: sm_120a silicon is wrong at spacing 1-3
    without the RAW edge (D143)."""
    _FMNMX_STD(mods, ops, rw)
    if len(ops) > 1 and _is_pred_tok(ops[1]):
        rw.writes.update(regs_in(ops[1]))


RULES["FMNMX"] = _fmnmx
_HMNMX2_STD = RULES["HMNMX2"]


def _hmnmx2(mods, ops, rw):
    """HMNMX2.IS_A: both predicate operands are written as well as read, as
    FMNMX.IS_A's is (oracle row HMNMX2.BF16_V2.IS_A|RPPRRP|6)."""
    _HMNMX2_STD(mods, ops, rw)
    if "IS_A" in mods:
        for tok in ops[1:3]:
            if _is_pred_tok(tok):
                rw.writes.update(regs_in(tok))


RULES["HMNMX2"] = _hmnmx2
# ALU ops with 64-bit pair variants and optional predicate dests (VIMNMX3 and
# UVIMNMX have no 64-bit dtype: width 1, trailing select predicate read).
_add("IMNMX IMNMX3 VIMNMX3 UIMNMX VIMNMX UVIMNMX VIADDMNMX "
     "IADD IMUL IABS UIABS", _alu64)
_add("FADD64 FFMA64 FMUL64", _dbl)
_add("DADD DMUL DFMA DMNMX DSET", _dbl)
_add("F2I", _cvt_mixed(float_is_dst=False))
# I2FP and the uniform UI2F/UI2FP ride I2F: every schema dtype is <=32 bits, so
# all forms are width 1 (fence2 -plr sweep: 284,810 rows, zero disagreements).
_add("I2F I2FP UI2F UI2FP", _cvt_mixed(float_is_dst=True))
_add("F2F CVT", _cvt)
_add("IMAD UIMAD", _imad)
_add("IADD3 UIADD3 VIADD VIADD3 IADD3X", _iadd3)
_add("LEA ULEA VILEA", _lea)
_add("LOP3 ULOP3 VILOP3", _lop3)
_add("PLOP3 UPLOP3", _plop3)
_add("ISETP FSETP HSETP2 UISETP UFSETP VISETP", _setp())
_add("DSETP", _setp(src_w=2, ur_src_w=2))  # UR source is a pair
_add("SHFL", _shfl)
_add("VOTE VOTEU", _vote)
_add("MATCH", _match)
_add("S2R S2UR UR2UP UP2UR", _std())
# R2UR's warp-collective forms write a leading predicate beside the UR dest
# (learned R2UR[.OR]|PUR|3); plain _std() demoted the UR dest to a read.
_add("R2UR", _std(lead_pred_dests=1))
_add("CS2UR", _cs2ur)
_add("MOV UMOV", _mov)


def _sel(mods, ops, rw):
    # SEL.64 selects pairs on R and UR sources: `SEL.64 R6, R10, UR46, !P1`
    # reads R10:R11 and UR46:UR47.
    w = 2 if "64" in mods else 1
    if ops:
        rw.writes.update(regs_in(ops[0], width=w, ur_width=w))
    for op in ops[1:]:
        if _is_pred_tok(op):
            rw.reads.update(regs_in(op))
        else:
            rw.reads.update(regs_in(op, width=w, ur_width=w))


_add("SEL", _sel)
_add("CS2R", _cs2r)
# UP2UR/UR2UP ride _std() above; their mask-exact bank model lives in
# analyze_deps.refine_metas / bank_move_rw.
_add("R2P", _r2p)
_add("P2R", _p2r)
_add("BRA JMP KILL NANOSLEEP YIELD WARPSYNC BAR "
     "DEPBAR MEMBAR ERRBAR CCTLL CCTLT EXIT BPT TRAP PMTRIG "
     "BSSY BREAK NOP UCGABAR_ARV UCGABAR_WAIT ACQBULK ENDCOLLECTIVE "
     "FENCE", _nodest)
_add("BRX BRXU JMX", _indirect_branch)
_add("RPCMOV", _rpcmov)
_add("CCTL", _cctl)
# ERRBAR's operand-less twins render only a guard, so _nodest is exact (as a
# guess, one CGAERRBAR fenced regflow's whole reachable region).
_add("CGAERRBAR ACQSHMINIT PREEXIT UTMACMDFLUSH", _nodest)
# UELECT has zero corpus rows on any arch, so it fails closed.
_add("CALL RET", _call)
_add("UTMALDG", _utma)
_add("UTMASTG UTMAREDG UTMACCTL", _utma_st)
_add("UTMAPF", _utma_pf)
_add("LDGMC", _loadg)  # multicast load-reduce
_add("UBLKCP", _ublkcp)
_add("UBLKPF", _ublkpf)
_add("UBLKRED", _ublkred)
_add("FRND", _frnd)
_add("USEL", _usel)
_add("TEX TLD TLD4 TMML TXD TXQ", _tex)


def _utcmma_scaled(mods, ops, rw):
    # tcgen05 MMA: D lives in tensor memory, so every register operand is a UR
    # descriptor or address read; gdesc[] and the scaled forms' trailing tmem[]
    # block are pairs (-plr, 49,618 rows). Other operands fail closed.
    for op in ops:
        kinds = {m.group(1) for m in REG_RE.finditer(op)}
        if "[" in op or "{" in op:
            ok = (op.startswith(("gdesc[", "desc[", "tmem[", "idesc["))
                  and kinds <= {"UR"})
        else:
            ok = _is_pred_tok(op) or not kinds
        if not ok:
            _unknown_default(ops, rw)
            return
    last_real = len(ops) - 1
    while last_real >= 0 and (_is_pred_tok(ops[last_real])
                              or not REG_RE.search(ops[last_real])):
        last_real -= 1
    for i, op in enumerate(ops):
        uw = 2 if (i == last_real and op.startswith("tmem[")) else 1
        rw.reads.update(regs_in(op, ur_width=uw))


_add("UTCHMMA UTCIMMA UTCQMMA UTCOMMA", _utcmma_scaled)


def _utc_addr(bare_ur_ok=False):
    # UTCCP / UTCBAR / ARRIVES: no register dests; every operand is a UR read
    # (ARRIVES' .64 is the mbarrier width; only UTCBAR takes a bare UR mask).
    # Anything else fails closed.

    def rule(mods, ops, rw):
        for op in ops:
            kinds = {m.group(1) for m in REG_RE.finditer(op)}
            if "[" in op or "{" in op:
                ok = (op.startswith(("[", "tmem[", "gdesc[", "desc["))
                      and kinds <= {"UR"})
            elif _is_reg_tok(op):
                ok = bare_ur_ok and kinds <= {"UR"}
            else:
                ok = not kinds
            if not ok:
                _unknown_default(ops, rw)
                return
        for op in ops:
            rw.reads.update(regs_in(op))

    return rule


_add("UTCCP ARRIVES", _utc_addr())
_add("UTCBAR", _utc_addr(bare_ur_ok=True))


def _redux(mods, ops, rw):
    # REDUX/CREDUX: the only schema variant is URd, Rs; other shapes fail
    # closed. UTCSHIFT has no rule: no corpus occurrence.
    if (len(ops) == 2 and re.fullmatch(r"UR(\d+|Z)", ops[0])
            and re.fullmatch(r"R(\d+|Z)", ops[1])):
        rw.writes.update(regs_in(ops[0]))
        rw.reads.update(regs_in(ops[1]))
    else:
        _unknown_default(ops, rw)


_add("REDUX CREDUX", _redux)


def _utcatomsws(mods, ops, rw):
    # FIND_AND_SET writes both the predicate and the found-slot UR. AND and OR return the old
    # bitmap in their first operand, field [16:24) with 0xff = URZ, and never read it (a dealloc
    # writes URZ there): rsi-records wiki tcgen05-sass-isa.md section 1.7, and nvdisasm -plr on
    # assembled sm_100a words marks the operand written only.
    i = 0
    if "FIND_AND_SET" in mods:
        while i < len(ops) and _is_pred_tok(ops[i]):
            rw.writes.update(regs_in(ops[i]))
            i += 1
        if i < len(ops) and _is_reg_tok(ops[i]):
            rw.writes.update(regs_in(ops[i]))
            i += 1
    elif ("AND" in mods or "OR" in mods) and ops and _is_reg_tok(ops[0]):
        ur_width = 2 if "2CTA" in mods else 1
        rw.writes.update(regs_in(ops[0], ur_width=ur_width))
        rw.reads.update(r for op in ops[1:] for r in regs_in(op, ur_width=ur_width))
        return
    for op in ops[i:]:
        rw.reads.update(regs_in(op))


_add("UTCATOMSWS", _utcatomsws)
_add("HGMMA QGMMA IGMMA BGMMA", _gmma)


def _mma_rule(root):
    def rule(mods, ops, rw):
        _densemma(mods, ops, rw, root=root)
    rule.__name__ = rule.__qualname__ = "_densemma_" + root.lower()
    return rule


for _r in ("HMMA", "IMMA", "DMMA", "OMMA", "BMMA"):
    _add(_r, _mma_rule(_r))


def _qmma(mods, ops, rw):
    """QMMA (.kind::f8f6f4/mxf8f6f4) keeps every A/B element in an 8-bit
    container, whatever the type tag. sm_120a silicon: QMMA.16832 with E2M1
    reads A = 4 and B = 2 registers. OMMA packs two E2M1 per byte and keeps
    the 4-bit sizing."""
    _densemma(mods, ops, rw, in_bits_override=8, root="QMMA")


_add("QMMA", _qmma)


# Rules for the remaining regflow full-fence roots, each certifying only its
# life-range-attested vocabulary (~1.17M rows); anything else fails closed.
# Guards are fullmatches: an unresolvable operand renders as `???<n>`, which
# REG_RE cannot see, so a no-register test would certify it.

# Attested renderings: bare hex immediates, bare-UR brackets, R-base(+imm)
# brackets.
_F2_IMM_RE = re.compile(r"0x[0-9a-fA-F]+")
_F2_URBRK_RE = re.compile(r"\[UR(\d+|Z)\]")
_F2_RBRK_RE = re.compile(r"\[R(\d+|Z)(\+-?0x[0-9a-fA-F]+)?\]")


def _elect(mods, ops, rw):
    # ELECT Pd, URd, PT writes the leader predicate and lane-id UR. The only
    # attested source is PT; real-predicate and UR-mask sources have no corpus
    # rows, so they fail closed.
    if (len(ops) == 3 and not mods
            and re.fullmatch(r"P\d+", ops[0])
            and re.fullmatch(r"UR(\d+|Z)", ops[1])
            and ops[2] == "PT"):
        rw.writes.update(regs_in(ops[0]))
        rw.writes.update(regs_in(ops[1]))
    else:
        _unknown_default(ops, rw)


_add("ELECT", _elect)


def _usetmaxreg(mods, ops, rw):
    # USETMAXREG imm touches no registers; TRY_ALLOC writes the UP predicate.
    if len(ops) == 1 and _F2_IMM_RE.fullmatch(ops[0]):
        return
    if (len(ops) == 2 and re.fullmatch(r"UP\d+", ops[0])
            and _F2_IMM_RE.fullmatch(ops[1])):
        rw.writes.update(regs_in(ops[0]))
        return
    _unknown_default(ops, rw)


_add("USETMAXREG", _usetmaxreg)


def _ugetnextworkid(mods, ops, rw):
    # UGETNEXTWORKID [URa], [URb]: the id lands in memory; both brackets are
    # single-UR reads (the learned w_r=2 is adjacency, not width). `[???255]`
    # and offset brackets fail closed.
    if (set(mods) <= {"BROADCAST", "SELFCAST"} and len(ops) == 2
            and all(_F2_URBRK_RE.fullmatch(op) for op in ops)):
        for op in ops:
            rw.reads.update(regs_in(op))
    else:
        _unknown_default(ops, rw)


_add("UGETNEXTWORKID", _ugetnextworkid)


def _lepc(mods, ops, rw):
    # LEPC Rd, imm writes a pair. The bare `LEPC Rd` (sm_75/89) is a pair too,
    # but certifying it would change mined classify sets, so it fails closed.
    if (len(ops) == 2 and not mods
            and re.fullmatch(r"R(\d+|Z)", ops[0])
            and _F2_IMM_RE.fullmatch(ops[1])):
        rw.writes.update(regs_in(ops[0], width=2))
    else:
        _unknown_default(ops, rw)


_add("LEPC", _lepc)


def _qspc(mods, ops, rw):
    # The address space changes the predicate's value, not the address pair.
    # CUDA 13.5 emits .G and .L for __isGlobal and __isLocal. A real middle
    # destination, a UR offset or an explicit .64 still needs a separate rule.
    if (len(ops) == 3 and tuple(mods) in {("E",), ("E", "S"), ("E", "D"), ("E", "G"), ("E", "L")}
            and re.fullmatch(r"P\d+", ops[0]) and ops[1] == "RZ"
            and _F2_RBRK_RE.fullmatch(ops[2])):
        rw.writes.update(regs_in(ops[0]))
        rw.reads.update(regs_in(ops[2], width=2))
    else:
        _unknown_default(ops, rw)


_add("QSPC", _qspc)


def _b2r(mods, ops, rw):
    # B2R.RESULT RZ, Pd writes the predicate; B2R.RESULT Rd (the BAR.RED.POPC
    # count) writes Rd and reads nothing (NVIDIA's words never wait Rd's prior
    # writer). regflow keeps B2R a motion fence by name.
    if (len(ops) == 2 and mods == ["RESULT"] and ops[0] == "RZ"
            and re.fullmatch(r"P\d+", ops[1])):
        rw.writes.update(regs_in(ops[1]))
    elif (len(ops) == 1 and mods == ["RESULT"]
            and re.fullmatch(r"R(\d+|Z)", ops[0])):
        # `B2R.RESULT RZ`: a discarded count; regs_in drops RZ
        rw.writes.update(regs_in(ops[0]))
    else:
        _unknown_default(ops, rw)


_add("B2R", _b2r)


def _warpgroup(mods, ops, rw):
    # WARPGROUP.ARRIVE and WARPGROUP.DEPBAR.LE gsb0, imm touch no registers (the
    # gsb token is not a renameable unit). Anything else fails closed.
    if mods == ["ARRIVE"] and not ops:
        return
    if (mods == ["DEPBAR", "LE"] and len(ops) == 2 and ops[0] == "gsb0"
            and _F2_IMM_RE.fullmatch(ops[1])):
        return
    _unknown_default(ops, rw)


_add("WARPGROUP", _warpgroup)


def _bmov(mods, ops, rw):
    # BMOV.32[.CLEAR]: B->R (`Rd, Bn`) writes Rd, R->B (`Bn, Rs`) reads Rs. B
    # registers are outside the unit space; regflow fences B-touching ops.
    if len(ops) == 2 and "32" in mods and set(mods) <= {"32", "CLEAR"}:
        if re.fullmatch(r"B\d+", ops[0]) \
                and re.fullmatch(r"R(\d+|Z)", ops[1]):
            rw.reads.update(regs_in(ops[1]))
            return
        if re.fullmatch(r"R(\d+|Z)", ops[0]) \
                and re.fullmatch(r"B\d+", ops[1]):
            rw.writes.update(regs_in(ops[0]))
            return
    _unknown_default(ops, rw)


_add("BMOV", _bmov)


def _bsync(mods, ops, rw):
    # BSYNC [Pc,] Bn: the optional leading predicate is read, never written
    # (rw_synth BSYNC|PO|1); a write would shadow its real producer.
    if set(mods) <= {"RECONVERGENT", "RELIABLE"} and 1 <= len(ops) <= 2 \
            and re.fullmatch(r"B\d+", ops[-1]) \
            and (len(ops) == 1 or re.fullmatch(r"!?P(\d+|T)", ops[0])):
        if len(ops) == 2:
            rw.reads.update(regs_in(ops[0].lstrip("!")))
        return
    _unknown_default(ops, rw)


_add("BSYNC", _bsync)


# Roots whose pool renderings are sentinel forms (PT/RZ elided, an immediate
# for a UR) the synth producer cannot witness. Each rule certifies the
# oracle-attested vocabulary; anything else fails closed.
_VA_R_RE = re.compile(r"[-~]?\|?R(\d+|Z)\|?(\.[A-Z0-9_]+)*")
_VA_UR_RE = re.compile(r"[-~]?\|?UR(\d+|Z)\|?(\.[A-Z0-9_]+)*")
_VA_IMM_RE = re.compile(
    r"[-+]?(0x[0-9a-fA-F]+|\d+(\.\d*)?([eE][-+]?\d+)?|INF|QNAN|NAN)")
_VA_CBANK_RE = re.compile(r"[-~]?\|?c\[0x[0-9a-fA-F]+\]\[0x[0-9a-fA-F]+\]\|?")
_VA_P_RE = re.compile(r"!?U?P(\d+|T)")
# Register-indexed constant banks (vector datapath only): `c[0x3][R2+0x10]`
# reads Rn; `cx[UR4][0x14]` reads the handle pair UR4:UR5.
_VA_CBANK_RIDX_RE = re.compile(
    r"[-~]?\|?c\[0x[0-9a-fA-F]+\]\[R(\d+|Z)([+-]0x[0-9a-fA-F]+)?\]\|?")
_VA_CBANK_UX_RE = re.compile(
    r"[-~]?\|?cx\[UR(\d+|Z)\]\[0x[0-9a-fA-F]+\]\|?")


def _va_src_ok(op, uniform):
    """An ALU source: R (vector only), UR, an immediate or a constant bank."""
    if _VA_IMM_RE.fullmatch(op) or _VA_CBANK_RE.fullmatch(op):
        return True
    if not uniform and (_VA_CBANK_RIDX_RE.fullmatch(op)
                        or _VA_CBANK_UX_RE.fullmatch(op)):
        return True
    if _VA_UR_RE.fullmatch(op):
        return True
    return (not uniform) and _VA_R_RE.fullmatch(op) is not None


def _vec_alu(nsrc, uniform=False, pdest=False, ptail=False, mods_ok=None):
    """Closed-vocabulary width-1 ALU rule ``Rd[, Pd], src...[, Pc]``: ``nsrc``
    the attested source counts, ``pdest`` an optional predicate dest after Rd,
    ``ptail`` a trailing predicate source, ``mods_ok`` the modifier set."""
    counts = frozenset(nsrc)
    dest_re = _VA_UR_RE if uniform else _VA_R_RE

    def rule(mods, ops, rw):
        if not ops or not dest_re.fullmatch(ops[0]) or ops[0][0] in "-~|" \
                or (mods_ok is not None and not set(mods) <= mods_ok):
            _unknown_default(ops, rw)
            return
        i = 1
        pd = None
        if pdest and i < len(ops) and re.fullmatch(r"P\d+", ops[i]):
            pd = ops[i]
            i += 1
        srcs = ops[i:]
        pt = None
        if ptail and srcs and _VA_P_RE.fullmatch(srcs[-1]):
            pt = srcs[-1]
            srcs = srcs[:-1]
        if len(srcs) not in counts or \
                not all(_va_src_ok(op, uniform) for op in srcs):
            _unknown_default(ops, rw)
            return
        rw.writes.update(regs_in(ops[0]))
        if pd:
            rw.writes.update(regs_in(pd))
        for op in srcs:
            rw.reads.update(regs_in(
                op, ur_width=2 if _VA_CBANK_UX_RE.fullmatch(op) else 1))
        if pt:
            rw.reads.update(regs_in(pt.lstrip("!")))

    return rule


# FSET.BF.<cmp>.<op> Rd, Ra, Sb, Pc (pool forms carry the PT sentinel the
# producer cannot key). Oracle: FSET.BF.EQ.AND|RRRP|4: (0 w1)(1 r1)(2 r1)(3 r1).
_add("FSET", _vec_alu((2,), ptail=True))
# Oracle VISET|RRR|3, FHADD|RRR|3, BMSK|RRR|3, UBMSK|UUU|3 and UVIADD|UUU|3:
# (0 w1)(1 r1)(2 r1).
_add("VISET", _vec_alu((2,)))
_add("FHADD", _vec_alu((2,)))
_add("BMSK", _vec_alu((2,)))
_add("UBMSK", _vec_alu((2,), uniform=True))
_add("UVIADD", _vec_alu((2,), uniform=True))
# UF2I rides the F2I mechanism (oracle UF2I|UU|2: (0 w1)(1 r1)).
_add("UF2I", _cvt_mixed(float_is_dst=False))
# UF2FP URd, URa[, URb[, URc]]: the oracle reads every source (the MERGE-less
# forms leave the third UR unmarked; claiming it is a safe superset).
_add("UF2FP", _vec_alu((1, 2, 3), uniform=True))
# UI2IP URd, URa, Sb, URc: oracle UI2IP|UUUU|4.
_add("UI2IP", _vec_alu((3,), uniform=True))
# sm_120a-only uniform FP roots the synth producer cannot key; each rule closes
# the modifier vocabulary. UFRND: silicon (sm120/widths, all eight F32
# spellings) writes one UR and reads one.
_add("UFRND", _vec_alu((1,), uniform=True, mods_ok=frozenset(
    {"FTZ", "F16", "BF16", "FLOOR", "CEIL", "TRUNC"})))
# UF2IP: the F2IP shape; silicon `UF2IP.U8.F32.NTZ UR12, URZ, UR28, URZ` writes
# UR12 and reads UR28 only.
_add("UF2IP", _vec_alu((3,), uniform=True, mods_ok=frozenset(
    {"U8", "S8", "F32", "TRUNC", "NTZ", "RELU",
     "INVALID1", "INVALID2", "INVALID3"})))
# UFSET: FSET on the uniform file (oracle UFSET.BF.F.AND|UUUV|4); no silicon
# width test.
_add("UFSET", _vec_alu((2,), uniform=True, ptail=True, mods_ok=frozenset(
    {"BF", "F", "LT", "EQ", "LE", "GT", "NE", "GE", "NUM", "NAN", "LTU", "EQU",
     "LEU", "GTU", "NEU", "GEU", "T", "FTZ", "AND", "OR", "XOR",
     "INVALID3"})))
# F2IP.<dt>.F32 Rd, Ra, Sb, Sc: oracle F2IP|RRRR|4, RZ sentinels in the pools.
_add("F2IP", _vec_alu((3,)))
# VABSDIFF[4] Rd, [Pd,] Ra, Sb, Rc: the optional predicate after Rd is written
# (oracle VABSDIFF4.ACC|RPRRR|5: (1 W1)).
_add("VABSDIFF VABSDIFF4", _vec_alu((3,), pdest=True))


def _uvirtcount(mods, ops, rw):
    # UVIRTCOUNT.<ALLOC|DEALLOC>.SMPOOL <imm | URa>: no dest; the UR form reads.
    if len(ops) == 1 and (_VA_IMM_RE.fullmatch(ops[0])
                          or re.fullmatch(r"UR(\d+|Z)", ops[0])):
        rw.reads.update(regs_in(ops[0]))
        return
    _unknown_default(ops, rw)


_add("UVIRTCOUNT", _uvirtcount)


_USTGR_MODS = frozenset({"E", "NA", "EFL2", "ELL2", "U8", "S8", "U16", "S16",
                         "64", "STRONG", "MMIO", "GPU", "SYS"})
_USTGR_ADDR_RE = re.compile(r"\[UR(\d+|Z)(\+-?0x[0-9a-fA-F]+)?\]")


def _ustgr(mods, ops, rw):
    # USTGR.E [URa+imm], URb (sm_100a/103a; only hand-written ktime emits
    # it): the .E address is a UR pair, the data one UR (a pair for .64). The
    # barrier layer covers its late UR reads (D93).
    if (len(ops) == 2 and "E" in mods and set(mods) <= _USTGR_MODS
            and _USTGR_ADDR_RE.fullmatch(ops[0])
            and re.fullmatch(r"UR(\d+|Z)", ops[1])):
        rw.reads.update(regs_in(ops[0], ur_width=2))
        rw.reads.update(regs_in(ops[1], ur_width=mem_width(mods)))
        return
    _unknown_default(ops, rw)


_add("USTGR", _ustgr)
RULES.seal()
