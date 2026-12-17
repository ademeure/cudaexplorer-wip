"""Operand positions, beside sass_rw.classify: which unit of a producer's dest a consumer reads
(base, high half, quad member) and where the read sits (slot, address, data, predicate, guard).
Floors keyed by position read them. sass_rw.operand_roles is the entry, with its own classify and
its own rules part, whose parse_inst, GUARD_RE and REG_RE read the text, so this part imports
nothing of the classifier. Its tables are immutable, because sassrw_native's Rust port copies them
(sass_rw_rules says why)."""
from types import MappingProxyType

_ROLE_UNIT_MAX = 7   # widest implicit span we attribute to one operand (LDG.256)


def _bracket_spans(op):
    """[(start, end, ctx)] of every top-level bracket in one operand token:
    ctx "X" for a memory descriptor (desc[..] / gdesc[..]), "A" otherwise."""
    spans = []
    depth = 0
    start = None
    for i, ch in enumerate(op):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0 and start is not None:
                head = op[:start]
                ctx = "X" if head.endswith(("desc", "gdesc")) else "A"
                spans.append((start, i, ctx))
                start = None
    return spans


def _operand_tokens(op, reg_re):
    """[(kind, num, ctx)] for every register-looking token of one operand,
    RZ/PT included (as placeholders), with its bracket context."""
    spans = _bracket_spans(op)
    out = []
    for m in reg_re.finditer(op):
        kind, num = m.group(1), m.group(2)
        ctx = None
        for s, e, c in spans:
            if s < m.start() < e:
                ctx = c
                break
        if ctx is None:
            ctx = "P" if kind in ("P", "UP") else "D"
        out.append((kind, num, ctx))
    return out


def operand_roles(text, classify, rules, rw=None, all_srcs=None):
    """``(dests, srcs)``: each register's operand position in one instruction.

    ``dests[reg] = (dest_index, offset)``, offset 0 the base or low half, 1 the
    high half, 2-3 a quad's rest. ``srcs[reg] = (ctx, slot, offset)``, slot
    counted after the dests, ctx "G" (guard), "A" (address), "X" (desc[UR]),
    "P" (predicate) or "D" (datapath). An implicit unit no operand names gets
    ``("?", -1, 0)`` / ``(-1, 0)``. ``rw`` reuses a ``classify`` result.

    ``srcs`` keeps a register's first position; ``all_srcs``, when passed,
    receives every position of each read register, first one first, including
    the units a token reads beyond its base. ``rules`` is the
    rules part whose parse_inst, GUARD_RE and REG_RE read the text.
    """
    reg_re = rules.REG_RE
    guard, opc, root, mods, ops = rules.parse_inst(text)
    if rw is None:
        rw = classify(text)
    reads, writes = rw.reads, rw.writes
    dests, srcs = {}, {}
    for g in guard:
        srcs[g] = ("G", -1, 0)
    every = {}   # read reg -> [every distinct position], first one first
    for g in guard:
        every.setdefault(g, [("G", -1, 0)])
    optoks = [_operand_tokens(op, reg_re) for op in ops]
    # The dest run: operand 0 if a bare written register, then each bare
    # operand written and not read, plus the placeholders ptxas spells there
    # (PT; RZ after a predicate dest, as in LOP3.LUT P0, RZ, ...).
    nd = 0
    last_kind = None
    for k, toks in enumerate(optoks):
        if not toks or any(c in ("A", "X") for _, _, c in toks):
            break
        real = [(kd, nm) for kd, nm, _ in toks if nm not in ("Z", "T")]
        names = [kd + nm for kd, nm in real]
        if k == 0:
            if real and not all(nm in writes for nm in names):
                break
            is_dest = True
        elif real:
            is_dest = all(nm in writes for nm in names) and \
                not any(nm in reads for nm in names)
        else:
            tok = ops[k]
            is_dest = tok == "PT" or (tok == "RZ" and last_kind in ("P", "UP"))
        if not is_dest:
            break
        nd = k + 1
        last_kind = toks[0][0]
        for kd, nm, _ in toks:
            if nm not in ("Z", "T"):
                dests.setdefault(kd + nm, (k, 0))
    for k in range(nd, len(optoks)):
        slot = k - nd
        for kd, nm, ctx in optoks[k]:
            if nm not in ("Z", "T"):
                srcs.setdefault(kd + nm, (ctx, slot, 0))
                e = every.setdefault(kd + nm, [])
                if (ctx, slot, 0) not in e:
                    e.append((ctx, slot, 0))
    # An implicit unit (an unspelled pair or quad member) takes the nearest
    # lower named register of its kind in the same role.
    def _attach(names, table, mk):
        textual = list(table.items())
        for r in names:
            if r in table:
                continue
            m = reg_re.fullmatch(r) if r[-1].isdigit() else None
            if m is None:
                table[r] = mk(None, 0)
                continue
            kd, num = m.group(1), int(m.group(2))
            best = None
            for r0, v0 in textual:
                m0 = reg_re.fullmatch(r0) if r0[-1].isdigit() else None
                if m0 is None or m0.group(1) != kd:
                    continue
                n0 = int(m0.group(2))
                if n0 < num and num - n0 <= _ROLE_UNIT_MAX and \
                        (best is None or n0 > best[0]):
                    best = (n0, v0)
            table[r] = mk(best[1], num - best[0]) if best else mk(None, 0)
    _attach(sorted(writes), dests,
            lambda v, off: (v[0], off) if v else (-1, 0))
    _attach(sorted(reads), srcs,
            lambda v, off: (v[0], v[1], off) if v else ("?", -1, 0))
    if all_srcs is not None:
        all_srcs.update(_all_positions(text, opc, ops, optoks, nd, reads,
                                       srcs, every, classify, rules))
    return dests, srcs


def _all_positions(text, opc, ops, optoks, nd, reads, srcs, every, classify, rules):
    """operand_roles' ``all_srcs``: {read reg: [(ctx, slot, off), ...]}.

    ``every`` holds the textual positions. A register ``off`` units above a
    source token's base is also read there when the token reaches it: a
    ``.64`` token reaches the next register, others their read span
    (_operand_read_span). So ``IMAD.WIDE R6, R5, R3, R4`` reads R5 at D0h0 and
    D2h1, and ``STG.E desc[UR4][R4.64], R4`` reads R5 at A0h1 only. Without a
    usable probe a token reaches every read register above its base (over,
    never under); a register no token reaches keeps its position."""
    toks = []   # (kind, num, ctx, slot, spelled .64, k, j)
    for k in range(nd, len(ops)):
        for j, m in enumerate(rules.REG_RE.finditer(ops[k])):
            if m.group(2) in ("Z", "T") or m.group(1) not in ("R", "UR"):
                continue
            toks.append((m.group(1), int(m.group(2)), optoks[k][j][2], k - nd,
                         bool(m.group(3)), k, j))
    out = {r: list(v) for r, v in every.items()}
    spans = {}

    def add(r, p):
        e = out.setdefault(r, [])
        if p not in e:
            e.append(p)

    for r in sorted(reads):
        m = rules.REG_RE.fullmatch(r) if r[-1].isdigit() else None
        if m is None or m.group(1) not in ("R", "UR"):
            continue
        kind, num = m.group(1), int(m.group(2))
        for tk, b, ctx, slot, pair, k, j in toks:
            off = num - b
            if tk != kind or off <= 0:
                continue
            if pair:
                reach = off == 1
            elif kind + str(b + 1) not in reads:
                reach = False           # the token reads its base alone
            else:
                if (k, j) not in spans:
                    spans[k, j] = _operand_read_span(text, opc, ops, k, j,
                                                     reads, classify, rules)
                w = spans[k, j]

                reach = True if w is None else off < w
            if reach:
                add(r, (ctx, slot, off))
    for r, first in srcs.items():
        if r not in out:
            out[r] = [first]
    return out


def _free_block(ops, kind, reads, size, reg_re, step=8):
    """A multiple of ``step``, ``c``, whose registers c .. c+size-1 fit the file and
    are neither named nor read by the instruction, so a renamed token's reads
    cannot mix with another operand's; or None."""
    taken = {int(x.group(2)) for op in ops for x in reg_re.finditer(op)
             if x.group(1) == kind and x.group(2).isdigit()}
    for r in reads:
        m = reg_re.fullmatch(r) if r[-1].isdigit() else None
        if m is not None and m.group(1) == kind:
            taken.add(int(m.group(2)))
    top = 254 if kind == "R" else 62           # RZ = R255, URZ = UR63
    for c in range(0, top - size + 2, step):   # c + size - 1 <= top
        if not any(c <= u < c + size for u in taken):
            return c
    return None






_SPAN_PROBES = MappingProxyType({"R": (136, 72, 16), "UR": (24, 16, 12)})

_SPAN_ALL = 1 << 12


def _operand_read_span(text, opc, ops, k, j, reads, classify, rules):
    """How many consecutive registers operand ``k``'s ``j``-th register token
    reads: classify() with that token renamed into a free block. 0 when it
    reads nothing; _SPAN_ALL when the span fills the widest block (over, never
    under); None when the probe is unusable."""
    m = list(rules.REG_RE.finditer(ops[k]))[j]
    kind = m.group(1)
    for size in _SPAN_PROBES.get(kind, ()):
        fresh = _free_block(ops, kind, reads, size, rules.REG_RE)
        if fresh is None and kind == "UR" and size < 16:
            fresh = _free_block(ops, kind, reads, size, rules.REG_RE, 4)
        if fresh is not None:
            break
    else:
        return None
    new = list(ops)
    op = ops[k]
    new[k] = op[:m.start()] + kind + str(fresh) + (m.group(3) or "") + op[m.end():]
    t = text.strip().rstrip(";").strip()
    g = rules.GUARD_RE.match(t)
    probe = (t[:g.end()] if g else "") + opc + " " + ", ".join(new) + " ;"
    try:
        rw = classify(probe, allow_guess=True)
    except Exception:
        return None
    if getattr(rw, "tier", None) == "guess":
        return None
    if kind + str(fresh) not in rw.reads:
        return 0
    w = 1
    while kind + str(fresh + w) in rw.reads and w < size:
        w += 1
    return _SPAN_ALL if w >= size else w
