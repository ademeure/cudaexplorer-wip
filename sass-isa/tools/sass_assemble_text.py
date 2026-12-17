"""How a request compares with the text its word reads back as: operand
lexing and alignment, the elision guards, and the when-clause and
branch-target evaluators the Rust engine twins."""
import math
import os
import re
import sys

import schema_decode as SD
from rsi_core.sass_text import split_operands
from sass_assemble_errors import AssembleError, ElidedOperandError, ElidedSourceError

_TOOLS = os.path.dirname(os.path.abspath(__file__))

# Mask only bare hex immediates outside `[...]`: branch targets render relative
# to an address the probe lacks. Exempting the whole instruction would let a
# wrong predicate or register through.
_PCREL_IMM_RE = re.compile(r"(?<![\[\w.])-?0[xX][0-9a-fA-F]+(?![\]\w])")


def mask_pcrel_target(text):
    """`RET.ABS.NODEC R2 -0x10` -> `RET.ABS.NODEC R2 <target>`."""
    return _PCREL_IMM_RE.sub("<target>", text or "")


# A bare number outside `[...]`, hex or decimal, as the assembler reads a branch target.
_TARGET_RE = re.compile(r"(?<![\[\w.])-?(?:0[xX][0-9a-fA-F]+|\d+)(?![\]\w])")


def bare_numbers(text):
    """The bare numbers of a SASS line outside `[...]`, as the assembler reads a branch target."""
    return list(_TARGET_RE.finditer(text or ""))


def move_pcrel_target(text, by):
    """`BRA 0x40` moved by -0x30 -> `BRA 0x10`, or None unless the text has exactly one bare number."""
    hits = bare_numbers(text)
    if len(hits) != 1:
        return None
    m = hits[0]
    v = int(m.group(), 16 if "x" in m.group().lower() else 10) + by
    return text[:m.start()] + (f"-0x{-v:x}" if v < 0 else f"0x{v:x}") + text[m.end():]


# The oracle prints null address terms (`+URZ`, `desc[URZ]`) an author may
# elide; a readback that differs only by them is the same instruction.
_NULL_TERM_RES = (re.compile(r"\+URZ\b"), re.compile(r"\bdesc\[URZ\]"))


def strip_null_terms(text):
    """`STG.E desc[URZ][R4.64+URZ], R6` -> `STG.E [R4.64], R6`."""
    for rx in _NULL_TERM_RES:
        text = rx.sub("", text)
    return re.sub(r"\s+", " ", text or "").strip()


_TRAILING_PT_RE = re.compile(r"(?:, PT)+$")


def strip_trailing_default_pred(text):
    """`HFMA2.RELU R24, R16, UR77, R17, PT` -> `HFMA2.RELU R24, R16, UR77, R17`.

    nvdisasm hides a trailing default PT on some forms; `, P3` or `, !PT` still
    refuses."""
    return _TRAILING_PT_RE.sub("", text or "")


# A request and the canonical spelling of its word compare as the canonical-
# decode gate compares them (regen-rs eq.rs `struct_eq`, float.rs `float_eq`),
# plus modifier order. Operands lex into typed tokens: ("p", char), ("id", name),
# numbers ("hex" | "dec" | "float" | "fbits" | "special", literal) and
# ("addr", terms) for each `[...]`.
_NUMBER_RE = re.compile(r"0[fF][0-9a-fA-F]+|0[xX][0-9a-fA-F]+"
                        r"|[0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+"
                        r"|[0-9]+")
_LEADING_DOT_FLOAT_RE = re.compile(r"\.[0-9]+(?:[eE][+-]?[0-9]+)?")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER_KINDS = frozenset(("hex", "dec", "float", "fbits", "special"))
_INT_KINDS = frozenset(("hex", "dec"))
# never hex, which nvdisasm prints only for an integer
_FRIENDLY_FLOAT_KINDS = frozenset(("dec", "float", "special"))
_VALUE_START = frozenset(("-", "+", "|", "!", "~", "[", "(", "{", ","))
# regen-rs parser: `P7` is `PT`, `UP7` is `UPT`
_REG_ALIASES = {"P7": "PT", "UP7": "UPT"}
_SPECIAL_FLOATS = frozenset(("INF", "INFINITY", "NAN", "QNAN", "SNAN"))
# The only operands the assembler lets a request leave out (regen-rs
# `elision_ok`); nvdisasm spells them out. A negated or suffixed one is not null.
_ELIDABLE_OPERANDS = frozenset((("id", "PT"), ("id", "UPT"), ("id", "RZ"), ("id", "URZ")))
# A null slot is skipped only before an operand of another register file: the
# encoder binds text operands to slots in order.
_REG_FILE_RE = re.compile(r"^(UR|UP|R|P)(?:[0-9]+|Z|T)$")
# Null address terms (`[R10+URZ+0x13f4]` is `[R10+0x13f4]`) and the null
# descriptor (`desc[URZ][R4.64]` is `[R4.64]`).
_NULL_TERMS = frozenset((("id", "URZ"), ("id", "RZ")))
_DESC = ("id", "desc")
_NULL_DESCRIPTOR = ("addr", (("+", (("id", "URZ"),)),))


def _lex_operand(text):
    """Typed tokens of one operand. A leading-dot float counts only where a
    value can start (`R2.64` is a register); `+-` is `-` and a unary `+` before
    a value is dropped."""
    toks, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        at_value = not toks or (toks[-1][0] == "p" and toks[-1][1] in _VALUE_START)
        m = None
        if ch.isdigit():
            m = _NUMBER_RE.match(text, i)
        elif ch == "." and at_value:
            m = _LEADING_DOT_FLOAT_RE.match(text, i)
        if m:
            lit = m.group(0)
            low = lit[:2].lower()
            kind = ("fbits" if low == "0f" else "hex" if low == "0x" else
                    "float" if any(c in lit for c in ".eE") else "dec")
            toks.append((kind, lit))
            i = m.end()
            continue
        m = _IDENT_RE.match(text, i)
        if m:
            name = m.group(0)
            toks.append(("id", _REG_ALIASES.get(name, name)))
            i = m.end()
            continue
        toks.append(("p", ch))
        i += 1
    def value_start(tok):
        return tok is None or (tok[0] == "p" and tok[1] in _VALUE_START)

    def is_value(tok):
        return tok is not None and (tok[0] in _NUMBER_KINDS
                                    or (tok[0] == "id" and tok[1] in _SPECIAL_FLOATS))
    out = []
    for k, tok in enumerate(toks):
        prev = out[-1] if out else None
        nxt = toks[k + 1] if k + 1 < len(toks) else None
        if tok == ("p", "+") and (nxt == ("p", "-") or (value_start(prev) and is_value(nxt))):
            continue
        # a sign before a value belongs to it (`-INF`); `R1-0x10` is an address
        if (is_value(tok) and prev == ("p", "-")
                and value_start(out[-2] if len(out) > 1 else None)):
            out[-1] = (tok[0] if tok[0] in _NUMBER_KINDS else "special", "-" + tok[1])
            continue
        if tok[0] == "id" and tok[1] in _SPECIAL_FLOATS and value_start(prev):
            out.append(("special", tok[1]))
            continue
        out.append(tok)
    return out


def _address_terms(toks):
    """Signed terms of one bracket: `R8.64-0x10` is ("+", R8 . 64), ("-", 0x10)."""
    terms, sign, cur = [], "+", []
    for tok in toks:
        if tok in (("p", "+"), ("p", "-")) and cur:
            terms.append((sign, tuple(cur)))
            sign, cur = tok[1], []
        else:
            cur.append(tok)
    terms.append((sign, tuple(cur)))
    return tuple(terms)


def _group_brackets(toks):
    """Each `[...]` as one ("addr", terms) token; nested or unbalanced
    brackets are left as they are."""
    out, k = [], 0
    while k < len(toks):
        if toks[k] == ("p", "]"):
            return list(toks)
        if toks[k] != ("p", "["):
            out.append(toks[k])
            k += 1
            continue
        end = k + 1
        while end < len(toks) and toks[end] not in (("p", "["), ("p", "]")):
            end += 1
        if end == len(toks) or toks[end] != ("p", "]"):
            return list(toks)
        out.append(("addr", _address_terms(toks[k + 1:end])))
        k = end + 1
    return out


def _register_of(toks):
    """(file, name) of the first register behind any prefix (`!P0` is P0, `P7`
    PT), or None."""
    for tok in toks:
        if tok[0] == "p" and tok[1] in "-!~|":
            continue                      # a prefix: the register behind it counts
        if tok[0] == "id":
            name = _REG_ALIASES.get(tok[1], tok[1])
            m = _REG_FILE_RE.match(name)
            return (m.group(1), name) if m else None
        return None
    return None


def _register_file(toks):
    reg = _register_of(toks)
    return reg[0] if reg else None


def _without_pairs(toks, pair):
    """Indices of `toks` left once each adjacent `pair` of tokens is dropped."""
    keep, k = [], 0
    while k < len(toks):
        if tuple(toks[k:k + 2]) == pair:
            k += 2
        else:
            keep.append(k)
            k += 1
    return keep


def _operand_shape(field):
    """(null, register file, tokens without `.reuse`, `.reuse` count, twins).
    `.reuse` may sit anywhere in the chain, so it is counted apart."""
    toks = _lex_operand(field)
    null = len(toks) == 1 and toks[0] in _ELIDABLE_OPERANDS
    keep = _without_pairs(toks, (("p", "."), ("id", "reuse")))
    core = _group_brackets([toks[k] for k in keep])
    return null, _register_file(core), tuple(core), (len(toks) - len(keep)) // 2, (None,) * len(core)


def _int_value(kind, lit):
    return int(lit, 16) if kind == "hex" else int(lit)


def _fbits_width(lit):
    """Width named by a lossless `0f<hex>` literal (a legacy `-` is not a digit)."""
    return 4 * (len(lit.lstrip("+-")) - 2)


def _fbits_value(lit):
    return SD.parse_float(lit, _fbits_width(lit))


def _float_value(lit):
    """A friendly float literal's value, or None (`QNAN`, as regen-rs refuses)."""
    try:
        return float(lit)
    except ValueError:
        return None


def _same_float(a, b):
    if a is None or b is None:
        return False
    if a != a or b != b:
        return a != a and b != b
    return a == b and math.copysign(1.0, a) == math.copysign(1.0, b)


def _same_field_bits(req, canon, twin):
    """A lossless `0f<hex>` literal names field bits whose value depends on the
    field's float format, which the text does not say (HMNMX2.BF16_V2 reads
    0x3c00 as 0.0078125, FP16 as 1). So compare it with `twin`, the token in
    the schema's lossless decode of the same word; without it only an exact
    spelling matches."""
    (rk, rt), (ck, ct) = req, canon
    if rk == ck == "fbits":
        return _fbits_value(rt) == _fbits_value(ct)
    if rk != "fbits" or twin is None:
        return False
    tk, tt = twin
    if tk == "fbits":
        return _fbits_value(rt) == _fbits_value(tt)
    if twin == canon and ck in _FRIENDLY_FLOAT_KINDS and _fbits_width(rt) == 32:
        return SD.parse_float(rt, 32) == SD.parse_float(ct, 32)    # plain FP32
    return False


def _same_number(req, canon, twin=None):
    """Whether two value tokens are one value as the canonical-decode gate
    reads them: integers by value in either base, `0f<hex>` by field bits,
    hex never equal to a float, other floats by value with 0 != -0.0.

    nvdisasm spells integer fields in hex and float fields in decimal, so a
    `-0` equals a hex 0 but not a decimal 0 (it may be a sign bit)."""
    (rk, rt), (ck, ct) = req, canon
    if rt == ct:
        return True
    if rk in _INT_KINDS and ck in _INT_KINDS:
        return (_int_value(rk, rt) == _int_value(ck, ct)
                and (ck == "hex" or rt.startswith("-") == ct.startswith("-")))
    if "fbits" in (rk, ck):
        return _same_field_bits(req, canon, twin)
    if "hex" in (rk, ck):
        return False
    return _same_float(_float_value(rt), _float_value(ct))


def _term_shape(term):
    sign, toks = term
    null = sign == "+" and len(toks) == 1 and toks[0] in _NULL_TERMS
    return null, _register_file(toks), term


def _same_term(req, canon):
    """An offset by signed value (`+-0x10` is `-16`), else token by token."""
    (rs, rt), (cs, ct) = req[2], canon[2]
    if len(rt) == len(ct) == 1 and rt[0][0] in _INT_KINDS and ct[0][0] in _INT_KINDS:
        rv, cv = _int_value(*rt[0]), _int_value(*ct[0])
        return (-rv if rs == "-" else rv) == (-cv if cs == "-" else cv)
    return rs == cs and len(rt) == len(ct) and all(
        _same_token(a, b) for a, b in zip(rt, ct))


def _same_address(req_terms, canon_terms):
    """The request's terms are the canonical ones in order, leaving out only
    null terms no request term could have been meant for (`_alignment`)."""
    return _alignment([_term_shape(t) for t in req_terms],
                      [_term_shape(t) for t in canon_terms], _same_term) is not None


def _same_token(req, canon, twin=None):
    if req[0] == "addr" or canon[0] == "addr":
        return req[0] == canon[0] and _same_address(req[1], canon[1])
    if req[0] in _NUMBER_KINDS and canon[0] in _NUMBER_KINDS:
        return _same_number(req, canon, twin)
    return req == canon


def _same_operand(req, canon):
    """Every token in place and the same `.reuse` count. A request that names
    no descriptor cannot have meant the canonical's null one."""
    if req[3] != canon[3]:
        return False
    core, twins = canon[2], canon[4]
    if _DESC not in req[2]:
        keep = _without_pairs(core, (_DESC, _NULL_DESCRIPTOR))
        core, twins = [core[k] for k in keep], [twins[k] for k in keep]
    return len(req[2]) == len(core) and all(
        _same_token(a, b, t) for a, b, t in zip(req[2], core, twins))


def _with_field_bits(canonical, lossless):
    """The canonical operands with each value's twin from the lossless
    spelling of the same word. They may differ only in float values, else the
    lossless spelling is of another word and is ignored. Only a value start
    gets a twin: the `64` of `R2.64` is a suffix."""
    if len(lossless) != len(canonical):
        return canonical
    out = []
    for c, l in zip(canonical, lossless):
        if c[3] != l[3] or len(c[2]) != len(l[2]) or any(
                a != b and not (a[0] in _NUMBER_KINDS and b[0] in _NUMBER_KINDS)
                for a, b in zip(c[2], l[2])):
            return canonical
        out.append(c[:4] + (tuple(
            b if k == 0 or (c[2][k - 1][0] == "p" and c[2][k - 1][1] in _VALUE_START)
            else None for k, b in enumerate(l[2])),))
    return out


def guard_predicate(line):
    """(guard predicate or None, rest of line); `@PT` and `@P7` are none."""
    m = re.match(r"@(!?)(\S+)\s+", line or "")
    if not m:
        return None, line or ""
    reg = _REG_ALIASES.get(m.group(2), m.group(2))
    if not m.group(1) and reg in ("PT", "UPT"):
        return None, line[m.end():]
    return (m.group(1), reg), line[m.end():]


def _order_fields(line):
    """(guard predicate, head modifier chain, [operand shape, ...])."""
    pred, body = guard_predicate(line)
    head, _, rest = body.partition(" ")
    operands = [_operand_shape(f) for f in split_operands(rest)]
    return pred, head.split("."), operands


def _alignment(request, canonical, same, claims=None):
    """How `request`'s items are `canonical`'s in order, each `same`, with null
    items left out only where no request item could have been meant for them:
    the request is exhausted, or its next item does not `claims(i, j)` the null
    (by default: it is of another register file). Per canonical item, the index
    of the request item against it or None for a null left out; None when no
    alignment exists. A pair beats a skip, as the regen-rs binder's greedy
    choice does."""
    if claims is None:
        def claims(i, j):
            return request[i][1] == canonical[j][1]
    n, m = len(request), len(canonical)
    ok = [[False] * (m + 1) for _ in range(n + 1)]     # ok[i][j]: request[i:] ~ canonical[j:]
    ok[n][m] = True
    for i in range(n, -1, -1):
        for j in range(m - 1, -1, -1):
            skip = canonical[j][0] and ok[i][j + 1] and (i == n or not claims(i, j))
            pair = i < n and ok[i + 1][j + 1] and same(request[i], canonical[j])
            ok[i][j] = bool(skip or pair)
    if not ok[0][0]:
        return None
    path, i = [], 0
    for j in range(m):
        if i < n and ok[i + 1][j + 1] and same(request[i], canonical[j]):
            path.append(i)
            i += 1
        else:
            path.append(None)
    return path


def _negated(op):
    """Written with `!` or the `.cNOT` suffix the regen-rs parser reads alike."""
    toks = op[2]
    if toks and toks[0] == ("p", "!"):
        return True
    return any(a == ("p", ".") and b == ("id", "cNOT") for a, b in zip(toks, toks[1:]))


# `bang_blocked` for an unknown variant: every register kind
_EVERY_KIND = frozenset({"*"})


def _elision_binds_written(request, canonical, bang_blocked=frozenset()):
    """Whether the canonical spelling left out a null slot that a written
    operand could fill, binding that operand to a later slot instead (the
    regen-rs `elision_ok` gap).

    A null may be left out only where the request is exhausted or its next
    operand is of another register file. A `!` operand is a negated predicate
    no destination takes (`VOTE.ANY R7, !P0` reads as `R7, PT, !P0`), so it
    passes a null of its file unless that file is in `bang_blocked`, the
    request wrote the same null just before it, or it is that null's own
    register (`!PT` before PT). `-R2`, `~R5` and `|R2|` are sources and claim
    nulls like plain operands. An unparsable line is not judged (False)."""
    items = _elision_items(request, canonical, bang_blocked)
    return items is not None and _alignment(*items) is None


def _operand_pairs(request, canonical):
    """(request operands, canonical operands), each shape with its register
    appended, or None when nothing was left out or a line cannot be parsed."""
    if _operand_count(canonical) <= _operand_count(request):
        return None                     # nothing left out: the fast path
    try:
        req = [op for op in _order_fields(request)[2] if op[2]]   # no empty field
        canon = _order_fields(canonical)[2]
    except Exception:                                   # pragma: no cover
        return None
    if len(canon) <= len(req):
        return None
    return ([op + (_register_of(op[2]),) for op in req],
            [op + (_register_of(op[2]),) for op in canon])


def _elision_items(request, canonical, bang_blocked):
    """`_alignment`'s arguments under `_elision_binds_written`'s rule, or None
    when nothing was left out or a line cannot be parsed."""
    pairs = _operand_pairs(request, canonical)
    if pairs is None:
        return None
    req, canon = pairs
    bang = [_negated(op) for op in req]

    def claims(i, j):
        f = canon[j][1]
        if req[i][1] != f:
            return False
        if not bang[i] or "*" in bang_blocked or f in bang_blocked:
            return True
        # `!PT` before PT: regen-rs pairs registers, not prefixes
        if req[i][-1] == canon[j][-1]:
            return True
        # a `!` claims it only if the request wrote this same null just before
        return i > 0 and bool(req[i - 1][0]) and req[i - 1][-1] == canon[j][-1]

    return req, canon, _same_register_slot, claims


def _explicit_spelling(request, canonical):
    """`request` with every operand the canonical reading left out written in,
    or None when none was or the reading binds a written operand past a null.

    Written operands keep the request's own text: the rendering is lossy
    (sm_75 prints `[UR4]` for an R0 base as for RZ). A left-out operand
    is written as the null its slot renders (PT, UPT, RZ, URZ)."""
    items = _elision_items(request, canonical, frozenset())
    path = _alignment(*items) if items is not None else None
    if path is None:
        return None
    canon = items[1]
    body = guard_predicate(request)[1]
    head, _, rest = body.partition(" ")
    fields = [f for f in split_operands(rest) if f]   # as `_elision_items`
    ops = [fields[i] if i is not None else canon[j][-1][1] for j, i in enumerate(path)]
    return f"{request[:len(request) - len(body)]}{head} {', '.join(ops)}"


def _when_verdict(when, ic):
    """A when-clause list evaluated on `ic`: True, False, or None for a clause
    shape `_cond_holds_ic` does not evaluate."""
    known = {"bit", "bit_equals", "field", "equals", "not_equals", "value_in"}
    if not isinstance(when, list):
        return None
    for c in when:
        if not isinstance(c, dict) or not set(c) <= known:
            return None
        if "bit" in c:
            if not isinstance(c["bit"], int) or not 0 <= c["bit"] < 128:
                return None
            continue
        fld = c.get("field")
        wins = fld if isinstance(fld, list) and fld and isinstance(fld[0], list) else [fld]
        if not all(isinstance(w, list) and len(w) == 2 and all(isinstance(x, int) for x in w)
                   for w in wins):
            return None
    try:
        return bool(_cond_holds_ic(ic, when))
    except (TypeError, KeyError, IndexError, ValueError):
        return None                     # a value it cannot compare


def _may_render(o, ic):
    """Whether operand `o` can render on `ic` (decoder.rs `operand_when_verdict`).
    Clauses it cannot evaluate count as rendering, so `_bang_blocked` blocks at
    least what regen-rs does."""
    force = o.get("emit_force_when")
    if force is not None and _when_verdict(force, ic) is not False:
        return True
    if o.get("emit") == "never":
        return False
    when = o.get("emit_when")
    return when is None or _when_verdict(when, ic) is not False


def _negation_shown(flags, ic):
    """Whether a `cNOT` flag is set with its condition holding on `ic`; an
    unevaluable condition counts as not shown."""
    for f in flags:
        b = f.get("bit")
        if not isinstance(b, int) or not 0 <= b < 128 or not (ic >> b) & 1:
            continue
        if "emit_when" in f and _when_verdict(f["emit_when"], ic) is not True:
            continue
        sb, cb = f.get("when_bit_set"), f.get("when_bit_clear")
        if sb is not None and not (isinstance(sb, int) and (ic >> sb) & 1):
            continue
        if cb is not None and not (isinstance(cb, int) and not (ic >> cb) & 1):
            continue
        return True
    return False


def _bang_blocked(variant, ic):
    """Register kinds a `!` operand may not pass a null of on word `ic`: those
    with a `cNOT` slot that may render and reads as a plain null there, since a
    `!` could have filled it (`PLOP3.LUT P0, P2, !P1, PT` read as `P0, P2, PT,
    !P1, PT`). A superset of what regen-rs `elided_eq` blocks; `_EVERY_KIND`
    when the variant or word is unknown."""
    if not isinstance(variant, dict) or not isinstance(ic, int):
        return _EVERY_KIND
    blocked = set()
    for o in variant.get("operands") or ():
        if not isinstance(o, dict) or not o.get("kind"):
            continue
        flags = [f for f in (o.get("flags") or ()) if isinstance(f, dict)
                 and f.get("name") == "cNOT"]
        if not flags or not _may_render(o, ic):
            continue
        w = _wins(o)
        if w and _wread(ic, w) != (1 << _wlen(w)) - 1:
            continue                    # a register, not the null
        if _negation_shown(flags, ic):
            continue                    # `!PT`: not a plain null
        blocked.add(o["kind"])
    return frozenset(blocked)


def _operand_count(line):
    """Top-level operands of a SASS line. An empty field (`R5, UR5,`) does not
    count: the regen-rs parser drops it."""
    body = guard_predicate(line)[1]
    rest = body.partition(" ")[2]
    return len([f for f in split_operands(rest) if f])


def _same_register_slot(req, canon):
    """A register operand stands against the same register, any other operand
    against any non-register one (values are the gate's to compare)."""
    return req[-1] == canon[-1]


def _elision_judgement(text, out, variants=None):
    """An ElidedOperandError when the assembler's reading of `text` binds a
    written operand past a null slot it could fill, else None."""
    req, canon = _strip_line(text), _strip_line(out.get("sass") or "")
    if _operand_count(canon) <= _operand_count(req):
        return None                     # nothing left out: the fast path
    variant = variants.get(out.get("vk")) if isinstance(variants, dict) else None
    if not _elision_binds_written(req, canon, _bang_blocked(variant, out.get("ic"))):
        return None
    msg = (f"REFUSED {req}: the assembler read it as {canon}, leaving out a null slot a written operand "
           f"could fill and binding that operand to a later one (the assembler's elision gap, fixed in "
           f"ENGINE_kg4). Spell every operand out, as nvdisasm prints the instruction you mean.")
    return ElidedOperandError(msg, [msg])


# Live registers that stand in for a left-out null so the R/W classifier can
# say whether its slot is read: the first that keeps clear of every register
# the line names, spans included (`[R239.64]` reads R240). R and UR operands
# span up to 8 registers.
_ROLE_PROBES = {"R": tuple(f"R{n}" for n in range(240, -1, -8)),
                "UR": tuple(f"UR{n}" for n in range(56, -1, -8)),
                "P": tuple(f"P{n}" for n in range(6, -1, -1)),
                "UP": tuple(f"UP{n}" for n in range(6, -1, -1))}
_PROBE_CLEARANCE = {"R": 8, "UR": 8, "P": 1, "UP": 1}
_NAMED_REG_RE = re.compile(r"(?<![A-Za-z0-9_])(UR|UP|R|P)(\d+)(?![0-9])")
_RW_CLASSIFY = []                       # [classify] once loaded, [None] if not


def _rw_classify():
    """`tools/stall/sass_rw.classify`, loaded lazily; None when unavailable,
    and then every left-out null refuses."""
    if not _RW_CLASSIFY:
        try:
            stall = os.path.join(_TOOLS, "stall")
            if stall not in sys.path:
                sys.path.insert(0, stall)
            try:
                import sass_rw                              # tools/stall, lazy
            except ImportError:
                import sass_rw      # one stale .pyc fails the import that removes it
            _RW_CLASSIFY.append(sass_rw.classify)
        except Exception:                                   # pragma: no cover
            _RW_CLASSIFY.append(None)
    return _RW_CLASSIFY[0]


def null_slot_role(canonical, j, file):
    """'W' when null operand `j` sits in a slot the instruction only writes
    (IADD3's PT carry-outs, ISETP's second predicate), 'R' when it is read,
    None when unknown. The null is replaced by an unnamed live register and
    `tools/stall/sass_rw.py` classifies the line; it must not guess."""
    classify = _rw_classify()
    probes = _ROLE_PROBES.get(file)
    if classify is None or not probes:
        return None
    guard, body = guard_predicate(canonical)
    head, _, rest = body.partition(" ")
    fields = split_operands(rest)
    if not 0 <= j < len(fields):
        return None
    gap = _PROBE_CLEARANCE[file]
    named = [int(n) for f, n in _NAMED_REG_RE.findall(canonical) if f == file]
    probe = next((p for p in probes
                  if all(abs(int(p[len(file):]) - n) >= gap for n in named)), None)
    if probe is None:
        return None
    fields = fields[:j] + [probe] + fields[j + 1:]
    line = f"{canonical[:len(canonical) - len(body)]}{head} {', '.join(fields)}"
    try:
        rw = classify(line, allow_guess=False)
    except Exception:
        return None
    if getattr(rw, "unknown", False):
        return None
    reads, writes = set(map(str, rw.reads)), set(map(str, rw.writes))
    if probe in reads:
        return "R"
    return "W" if probe in writes else None


def _elided_nulls(request, canonical):
    """[(index, null text, register file)] of canonical nulls the request left
    out, by in-order alignment; [] when none, or when the lines do not align."""
    pairs = _operand_pairs(request, canonical)
    if pairs is None:
        return []
    req, canon = pairs
    path = _alignment(req, canon, _same_register_slot, lambda i, j: False)
    if path is None:
        return []
    return [(j, canon[j][-1][1], canon[j][1]) for j, i in enumerate(path)
            if i is None]


def elided_source_refusal(text, out):
    """An ElidedSourceError when a left-out null sits in a read slot or one of
    unknown role, else None. Judged on every path: the readback cannot see it."""
    req, canon = _strip_line(text), _strip_line(out.get("sass") or "")
    left = _elided_nulls(req, canon)
    bad = []
    for j, null, file in left:
        role = null_slot_role(canon, j, file)
        if role != "W":
            bad.append(f"operand {j + 1} ({null}, "
                       f"{'a source' if role == 'R' else 'not known to be a destination'})")
    if not bad:
        return None
    full = _explicit_spelling(req, canon) or canon
    msg = (f"REFUSED {req}: the assembler read it as `{canon}`, filling {', '.join(bad)} with a null "
           f"register the text does not write. A left-out source changes the result (sm_80 `DFMA R4, R2, R6` "
           f"read as R2 * URZ + R6). Write every source operand, as nvdisasm prints the instruction you "
           f"mean: `{full}` if that is it. Only a discarded destination (a PT or RZ the instruction writes) "
           f"may be left out.")
    return ElidedSourceError(msg, [msg])


_COMMENT_PAIR_RE = re.compile(r"/\*.*?\*/|\(\*.*?\*\)", re.S)


def _strip_line(line):
    """The instruction of a SASS line as regen-rs parser.rs reads it: `//`
    ends the line, each `/*...*/` and `(*...*)` becomes a space, then text up
    to `;` with blanks collapsed."""
    s = str(line or "").split("//", 1)[0]
    s = _COMMENT_PAIR_RE.sub(" ", s).split(";", 1)[0]
    return " ".join(s.split()).replace(" ,", ",")


# Python twin of regen_core's branch_target_offset / branch_target_biases /
# offset_when_defect and the assembler's imm_raw_candidates. The clause
# vocabulary is closed: every shape `_offset_when_defect` does not model is
# refused, so the twins can only disagree by a bug in a shared shape
# (tests/test_offset_when_inverse.py drives both).
def _offset_when_defect(bt):
    """Why `bt["offset_when"]` cannot invert a rendered target, or None.
    Mirrors tests/test_branch_target_windows.py::validate_offset_when minus
    the selector-tie check."""
    if "offset_when" not in bt:
        return None
    when = bt["offset_when"]
    if not isinstance(when, list):
        return "offset_when is not an array -- evaluator: never holds, bias dead"
    if not when:
        return "offset_when is EMPTY -- always holds; a dead conditional is not a repair"
    seen = {}
    for cond in when:
        if not isinstance(cond, dict):
            return f"clause is not an object: {cond!r}"
        if "bit" in cond:
            b = cond["bit"]
            if not isinstance(b, int) or isinstance(b, bool) or not 0 <= b < 128:
                return f"bit out of range: {b!r}"
            want = cond.get("bit_equals", 1)
            if want not in (0, 1) or isinstance(want, bool):
                return f"bit_equals must be 0 or 1, got {want!r}"
            if seen.setdefault(b, want) != want:
                return f"contradictory clauses on bit {b} -- conjunction is unsatisfiable, bias dead"
            continue
        if "field" in cond:
            fld = cond["field"]
            if not isinstance(fld, list) or not fld:
                return "field is not a non-empty list"
            windows = fld if isinstance(fld[0], list) else [fld]
            packed = 0
            for w in windows:
                # Each window and the packed total must fit the word, as in
                # the Rust twin, or the two evaluators disagree.
                if (not isinstance(w, list) or len(w) != 2
                        or not all(isinstance(x, int) and not isinstance(x, bool)
                                   for x in w)
                        or not 0 <= w[0] < 128 or not 0 < w[1] <= 128 - w[0]):
                    return (f"malformed field window {w!r} -- start must be in "
                            f"[0,128) and len in (0, 128-start]")
                packed += w[1]
                if packed > 128:
                    return (f"field packs {packed} bits across its windows -- more "
                            f"than the word holds, the top ones can never be read")
            if "value_in" in cond:
                vi = cond["value_in"]
                if not isinstance(vi, list) or not vi:
                    return "value_in empty -- clause can never hold"
                # Rust never matches a non-u64 member while Python's `in`
                # would (`1 in [True]`), so both twins refuse the shape.
                for x in vi:
                    if not isinstance(x, int) or isinstance(x, bool) or x < 0:
                        return f"value_in member {x!r} is not an unsigned int -- unmatchable"
                continue
            for key in ("equals", "not_equals"):
                if key in cond:
                    t = cond[key]
                    if not isinstance(t, int) or isinstance(t, bool):
                        return f"{key} target is not an int: {t!r}"
                    if t < 0 and t != -1:
                        return f"{key}={t} can never match (only -1 is the sentinel)"
            continue
        return ("clause has neither `bit` nor `field` -- on branch_target the "
                "evaluator receives Null here and is permanently false")
    # Well-formed clauses can still be jointly impossible or dead against
    # their own width, so decide satisfiability over the bits they read.
    mask = _clause_bits(when)
    if not mask:
        return "offset_when references no instruction bits -- bias dead"
    bits = [b for b in range(128) if (mask >> b) & 1]
    # Above the cap refuse rather than skip, bounding the cost at
    # 2^MAX_ENUM; same cap, verdicts and messages as the Rust twin.
    MAX_ENUM = 8
    if len(bits) > MAX_ENUM:
        return (f"offset_when reads {len(bits)} instruction bits (cap {MAX_ENUM}) -- too wide to decide "
                f"satisfiability, and a branch bias selects on a small selector")
    held = failed = False
    for k in range(1 << len(bits)):
        ic = sum(1 << b for i, b in enumerate(bits) if (k >> i) & 1)
        if _cond_holds_ic(ic, when):
            held = True
        else:
            failed = True
        if held and failed:
            break
    if not held:
        return f"offset_when is UNSATISFIABLE -- no assignment of bits {bits} makes it hold, bias dead"
    if not failed:
        return f"offset_when ALWAYS holds over bits {bits} -- an unconditional bias is not a repair"
    return None

def _clause_bits(when):
    """The instruction bits a when-clause list reads."""
    mask = 0
    for cond in when if isinstance(when, list) else []:
        if not isinstance(cond, dict):
            continue
        if "bit" in cond:
            b = cond["bit"]
            if isinstance(b, int) and not isinstance(b, bool) and 0 <= b < 128:
                mask |= 1 << b
            continue
        fld = cond.get("field")
        if not isinstance(fld, list) or not fld:
            continue
        for w in (fld if isinstance(fld[0], list) else [fld]):
            if (isinstance(w, list) and len(w) == 2
                    and all(isinstance(x, int) and not isinstance(x, bool) for x in w)
                    and w[1] > 0 and 0 <= w[0] < 128):
                ln = min(w[1], 128 - w[0])
                mask |= ((1 << ln) - 1) << w[0]
    return mask

def _clause_holds(c, raw, width):
    """One when-clause on its field's value `raw` (`width` bits); -1 is the
    all-ones value."""
    if "bit" in c:
        return raw == int(c.get("bit_equals", 1))
    mask = (1 << width) - 1
    if "value_in" in c:
        return raw in c["value_in"]
    if "equals" in c:
        return raw == (mask if c["equals"] == -1 else c["equals"])
    ne = c.get("not_equals", 0)
    return raw != (mask if ne == -1 else ne)


def _cond_holds_ic(ic, when):
    """`conditional_holds` at the branch_target call site (Null operand
    context); only shapes `_offset_when_defect` accepts reach here."""
    for cond in when:
        fld = cond.get("field")
        # a field's windows read LSB-first, in operand `bits` order
        wins = [(cond["bit"], 1)] if "bit" in cond else fld if isinstance(fld[0], list) else [fld]
        if not _clause_holds(cond, SD.read_windows(ic, wins), sum(ln for _st, ln in wins)):
            return False
    return True

def _branch_target_offset(bt, ic):
    """The bias for word `ic`: unconditional unless `offset_when` fails."""
    when = bt.get("offset_when")
    if when is not None and not _cond_holds_ic(ic, when):
        return 0
    return bt.get("offset", 0)

def reads_own_address(bt, ic):
    """Whether word `ic` reads the target of branch_target `bt` from its own address: the word selects the next
    instruction's bias (BRA, BSSY, CALL.REL, RET.REL), where CALL.ABS, RET.ABS and BRX select none."""
    return bool(_branch_target_offset(bt, ic))

def _branch_target_biases(bt, ic):
    """Every bias the clause could select, `_branch_target_offset`'s first."""
    full = bt.get("offset", 0)
    if not full or bt.get("offset_when") is None:
        return [_branch_target_offset(bt, ic)]
    return [full, 0] if _cond_holds_ic(ic, bt["offset_when"]) else [0, full]

def _imm_raw_candidates(value, field, width, ic=0):
    """Every raw field value that could render as `value`, the one `ic`
    implies first; [] when not invertible.

    Several only for a `branch_target` whose `offset_when` reads bits not
    yet written (the ABS/REL selector comes after the operands); a
    fail-closed decode gate must pick. A malformed conditional raises
    AssembleError: the decoder renders on with "no bias", but emitting that
    word would be silently wrong."""
    bt = field.get("branch_target")
    if not bt or "offset_when" not in bt:
        r = _imm_raw(value, field, width, ic)
        return [] if r is None else [r]
    _check_offset_when(bt)
    # A clause reading the literal's own bits cannot be decided by
    # enumeration: each hypothesis rewrites the bits it tests.
    own = 0
    for w in (field.get("bits") or []):
        if isinstance(w, list) and len(w) == 2 and 0 <= w[0] < 128 and w[1] > 0:
            own |= ((1 << min(w[1], 128 - w[0])) - 1) << w[0]
    clash = own & _clause_bits(bt["offset_when"])
    if clash:
        raise AssembleError(
            f"branch_target offset_when reads the literal's OWN bits (mask {clash:#x}) -- each hypothesis "
            f"rewrites its own test, not invertible")
    scale = bt.get("scale", 1)
    if not scale:
        raise AssembleError("branch_target scale is 0 -- not invertible")
    out = []
    for off in _branch_target_biases(bt, ic):
        raw = _unscaled(value - off, scale, width)
        if raw is not None and raw not in out:      # an off-scale hypothesis drops
            out.append(raw)
    return out


def _check_offset_when(bt):
    why = _offset_when_defect(bt)
    if why:
        raise AssembleError(f"branch_target offset_when unusable: {why}",
                            [f"branch_target offset_when unusable: {why}"])


def _unscaled(v, scale, width):
    """`v / scale` as a width-bit field value (two's complement), or None when
    `v` is off-scale or the scale is 0."""
    if not scale or v % scale:
        return None
    return (v // scale) & ((1 << width) - 1)

def _imm_raw(value, field, width, ic=0):
    """Invert rendered-immediate transforms (scale/offset, or a branch
    target's signed displacement) to the raw field value; None when not
    exactly invertible. A `branch_target` bias may depend on bits of `ic`,
    so a caller still building the word uses `_imm_raw_candidates`."""
    bt = field.get("branch_target")
    if bt:
        # nvdisasm prints the relative displacement, so no address is needed
        _check_offset_when(bt)
        return _unscaled(value - _branch_target_offset(bt, ic), bt.get("scale", 1), width)
    if field.get("value_table"):
        return None
    return _unscaled(value - (field.get("value_offset") or 0), field.get("imm_scale") or 1, width)


def modifier_order_matches(req_n, sass_n, lossless_n=None):
    """Whether the normalized request `req_n` is the instruction its word's
    canonical spelling `sass_n` names, up to cosmetic spelling. Shared with
    gates/assembler_oracle_gate.py.

    The Rust candidate gate compares modifiers as a set, so a variant can
    claim a request whose tokens it renders in another order (sm_120a
    `F2FP.E3M2.BF16` read back as `F2FP.BF16.E3M2`). So the head chain and
    each operand's suffix chain compare in order; `.reuse` may move within
    its operand. Nothing trusts the Rust gate for the rest: the guard
    predicate, registers, prefixes and immediates must match by the
    canonical-decode gate's value rules (`_same_number`).

    Elided operands: the request's operands must be the canonical ones in
    order, leaving out only null operands no request operand could have
    been meant for (`_alignment`); addresses compare by terms
    (`_same_address`). `lossless_n` (a string or a callable) is the
    schema's lossless spelling of the word, fetched only when the request
    holds a `0f<hex>` literal. An unparsable line is a mismatch."""
    try:
        req_pred, req_head, req_ops = _order_fields(req_n)
        canon_pred, canon_head, canon_ops = _order_fields(sass_n)
        if req_pred != canon_pred or req_head != canon_head:
            return False
        if lossless_n is not None and any(
                tok[0] == "fbits" for op in req_ops for tok in op[2]):
            spelled = lossless_n() if callable(lossless_n) else lossless_n
            if spelled:
                ll_pred, ll_head, ll_ops = _order_fields(spelled)
                if (ll_pred, ll_head) == (canon_pred, canon_head):
                    canon_ops = _with_field_bits(canon_ops, ll_ops)
        return _alignment(req_ops, canon_ops, _same_operand) is not None
    except (ValueError, TypeError, OverflowError):
        return False


def _wins(obj):
    return [(w[0], w[1]) for w in obj.get("bits") or []
            if isinstance(w, list) and len(w) == 2 and isinstance(w[0], int) and w[0] >= 0 and w[1]]


def _wlen(wins):
    return sum(ln for _st, ln in wins)


_wwrite = SD.write_windows
_wread = SD.read_windows

