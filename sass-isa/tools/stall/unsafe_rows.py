"""The opt-in below-contract rows of the scheduler posture ``unsafe_measured``.

Defaults and every correctness check charge NVIDIA's contract. A spacing
below it runs only where an inline-SASS block asks (``sched(unsafe_measured)``),
only on a row of ``unsafe_rows.json``,
and only at the value the timing law observed on silicon. Such a build is
labelled ``unverified_schedule`` kind ``below_contract``, ``guaranteed: false``,
and stress-validated once on the kept build (``kbox climb validate --unsafe``).

:func:`unsafe_floor` is the one place a floor lowers. The posture (an
:class:`UnsafeRows`) is passed in, never global: a server runs exact_safe and
unsafe_measured Schedulers side by side. Lowering happens at lookup only. The
walks keep a lowered floor only where ``keyed`` allows it, and
``verify_schedule.floor_bound`` keeps the unlowered floors.

A row's ``forms`` are full opcodes (a same-form pair) or ``"PRODUCER>CONSUMER"``
(a cross-form pair, the law's ``pair_floor``), which lowers exactly that
ordered pair; without ``pair_floor`` it lowers nothing.
"""
import copy
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS_PATH = os.path.join(HERE, "unsafe_rows.json")
POSTURE = "unsafe_measured"
STATUSES = ("measured", "CONFIRMED")
_ROW_KEYS = {"id", "arch", "field", "forms", "pairs", "allowed"}
_PAIRS = ("raw", "waw", "war")
# a new field is one law field plus one predicate in _SHAPES; unsafe_floor never changes

TIMING_DIR = os.path.join(os.path.dirname(os.path.dirname(HERE)), "timing")


def _check_law(rs):
    """Refuse any resolver but this repo's timing/resolve.py serving this
    repo's law.json: a caller-made resolver could lower a floor to anything."""
    import hashlib
    resolve_py = os.path.realpath(os.path.join(TIMING_DIR, "resolve.py"))
    files = {os.path.realpath(str(getattr(rs, "__file__", "") or ""))}
    fn = getattr(rs, "resolve", None)
    files.add(os.path.realpath(getattr(getattr(fn, "__code__", None), "co_filename", "") or ""))
    if files != {resolve_py}:
        raise ValueError("unsafe_measured reads the timing law through this repo's "
                         "%s only, not %r" % (resolve_py, sorted(files)))
    with open(os.path.join(TIMING_DIR, "law.json"), "rb") as f:
        want = hashlib.sha256(f.read()).hexdigest()[:16]
    if rs.law_digest() != want:
        raise ValueError("the resolver serves law %r, this repo's law.json is %r"
                         % (rs.law_digest(), want))


def load_rows(path=None):
    """The validated rows of ``unsafe_rows.json``; anything unreadable refuses."""
    with open(path or ROWS_PATH) as f:
        doc = json.load(f)
    if doc.get("version") != 2 or not isinstance(doc.get("rows"), list):
        raise ValueError("unsafe_rows: want version 2 with a rows list")
    for r in doc["rows"]:
        bad = (set(r) - {"declared"}) ^ _ROW_KEYS
        if "declared" in r and (r["declared"] is not True or r["field"] not in DECLARED):
            raise ValueError("unsafe_rows %s: 'declared' is true, on an owner-declared field (%s) only"
                             % (r.get("id"), sorted(DECLARED)))
        if bad:
            raise ValueError("unsafe_rows %s: keys %s" % (r.get("id"), sorted(bad)))
        if r["field"] not in _SHAPES or not set(r["pairs"]) <= set(_PAIRS) \
                or not r["forms"] or r["allowed"] is not True:
            raise ValueError("invalid opt-in scheduler rule %s" % r["id"])
    return doc["rows"]


class UnsafeRows:
    """Per form, (observed value, contract, row id, pair classes) that one
    Scheduler may lower on ``arch``. Built from the timing law once, so a new
    law digest means a new Scheduler."""

    def __init__(self, arch, rows=None, resolve_mod=None):
        # handed in by the caller: this module imports nothing by path
        rs = resolve_mod
        if rs is None:
            raise ValueError("unsafe_measured reads the timing law: pass its resolver "
                             "(sass-isa timing/resolve.py) as resolve_mod / Grant(law=)")
        _check_law(rs)
        self.arch = arch
        self.law_digest = rs.law_digest()
        self.forms = {}  # form -> row tuple
        self.pairs = {}  # (producer, consumer, class) -> row tuple
        pair_floor = getattr(rs, "pair_floor", None)
        for r in (load_rows() if rows is None else rows):
            if r["arch"] != arch:
                continue
            for form in r["forms"]:
                if ">" in form:
                    p, c_ = form.split(">", 1)
                    f = (pair_floor(arch, p, c_, r["field"]) if pair_floor else None) or {}
                else:
                    f = rs.resolve(arch, form).get(r["field"]) or {}
                v, c, st = f.get("value"), f.get("contract"), f.get("status")
                # lower only a measured value strictly below the contract
                if isinstance(v, int) and isinstance(c, int) and v < c \
                        and st in STATUSES:
                    t = (v, c, r["id"], frozenset(r["pairs"]), r["field"], r.get("declared") is True)
                    if ">" in form:
                        # one row per (pair, class): FADD2>SHFL.DOWN has a WAW row
                        # and a RAW row; two rows of one class refuse
                        for k in sorted(r["pairs"]):
                            if (p, c_, k) in self.pairs:
                                raise ValueError("unsafe rows %s and %s both lower %s %s"
                                                 % (self.pairs[(p, c_, k)][2], r["id"], k, form))
                            self.pairs[(p, c_, k)] = t
                    else:
                        self.forms[form] = t

    def lowered(self):
        """[{form, observed, contract, row, field}] for the label."""
        out = [{"form": f, "observed": t[0], "contract": t[1], "row": t[2], "field": t[4]}
               for f, t in sorted(self.forms.items())]
        seen = {(k[0], k[1], t[2]): t for k, t in sorted(self.pairs.items())}
        return out + [{"form": "%s>%s" % (p, c), "observed": t[0], "contract": t[1], "row": t[2],
                       "field": t[4]} for (p, c, _rid), t in seen.items()]


class Grant:
    """The capability ``Scheduler(mode="unsafe_measured", grant=...)`` needs;
    ``holder`` names the path that writes the ``below_contract`` label. Not
    unforgeable: it makes the opt-in explicit at the call site."""

    __slots__ = ("holder", "law")

    def __init__(self, holder, law=None):
        if not isinstance(holder, str) or not holder.strip():
            raise ValueError("a Grant names its holder: the path that writes the label")
        self.holder = holder
        self.law = law

    def __repr__(self):
        return "Grant(%r)" % self.holder


def check_grant(grant):
    """Refuse (ValueError) anything but a :class:`Grant`: the posture is served to its holder only."""
    if not isinstance(grant, Grant):
        raise ValueError("mode=%r needs grant=unsafe_rows.Grant(holder): it is an "
                         "inline-SASS block option only (sched(unsafe_measured)), and its "
                         "words must carry the below_contract label" % POSTURE)


def load(arch, grant=None):
    """The unsafe_measured posture for ``arch``; refused without a :class:`Grant`."""
    check_grant(grant)
    return UnsafeRows(arch, resolve_mod=grant.law)


def _units(role):
    return getattr(role, "units", None) or (role,)


def _c_alone(role, k):
    """The row reads the register through C alone, at unit ``k``."""
    return role is not None and all(str(u) == "D2h" + k for u in _units(role))


def _unit(wrole):
    """K of a destination unit "d0hK", else None."""
    s = str(wrole) if wrole is not None else ""
    return s[3:] if s.startswith("d0h") and s[3:] else None


def _row(unsafe, pfs, cfs, cls):
    """The row a pair of class ``cls`` falls under: same-form by form, cross-form by (p, c, cls)."""
    if pfs == cfs:
        return unsafe.forms.get(pfs)
    return getattr(unsafe, "pairs", {}).get((pfs, cfs, cls))


def unsafe_floor(unsafe, cls, arch, pfs, cfs, kind, pos, m):
    """The floor of one pair: ``m``, or a listed row's observed value when every
    condition holds and it is below ``m``. None (a scoreboard covers the window)
    stays None. ``pos`` is (p write, c read) for RAW and (p write,
    p read, c write, c read) for WAW/WAR, as roles_cached gives them."""
    v = _observed(unsafe, cls, arch, pfs, cfs, kind, pos)
    if getattr(unsafe, "replaces", False):
        # hardware mode (hardware_timing.py): the silicon floor replaces the existing one in
        # both directions, because the existing floors start from NVIDIA's spacing; an AtLeast
        # answer only raises it. A window a scoreboard covers (m None) stays covered.
        if v is None or m is None:
            return m
        return max(m, int(v)) if getattr(v, "at_least", False) else v
    return m if v is None or m is None or v >= m else v


def _observed(unsafe, cls, arch, pfs, cfs, kind, pos):
    """The observed value :func:`unsafe_floor` would lower to, else None."""
    own = getattr(unsafe, "observed", None)
    if own is not None:
        # a posture that answers by rule (hardware_timing.HardwareTiming), not by row
        return own(cls, arch, pfs, cfs, kind, pos)
    if unsafe is None or kind != "R" or not pos or arch != unsafe.arch:
        return None
    row = _row(unsafe, pfs, cfs, cls)
    if row is None or cls not in row[3]:
        return None
    if not _SHAPES[row[4]](cls, pos):
        return None
    if pfs != cfs and not _declared(row):
        # roles carry no operand modifiers, lane forms or the producer's own
        # read, so a cross-form row also matches the measured texts exactly
        t = getattr(pos, "texts", None)
        if t is None or not _TEXTS[row[4]](cls, *t):
            return None
    return row[0]


class Pos(tuple):
    """Operand roles that also carry what the law clamp reads (hardware_timing.law_clamp):
    ``law``, the timing law with the read's producer and consumer descriptions and the
    register's kind (with_law), or ``texts``, the producer text, consumer text and register, which
    a lowering posture also matches. It compares and hashes by both, so a memo or cache keyed by
    it never joins two reads the clamp or a lowering would tell apart."""
    texts = None
    law = None

    def __eq__(self, other):
        return tuple.__eq__(self, other) is True and self.texts == getattr(other, "texts", None) \
            and self.law == getattr(other, "law", None)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash((tuple(self), self.texts, self.law))


class Row(tuple):
    """What a lowering matches of one row of a pair: ``(roles, text)`` for the consumer, ``(roles, text, register)``
    for the producer. The roles hold dicts, which no memo can key, and follow from the text (analyze_deps.roles_cached),
    so ``key`` is the rest."""
    __slots__ = ()

    def key(self):
        return (Row, *self[1:])


def keyed(chain):
    """Whether ``chain``'s floors are a function of the floor arguments, so that a walk may keep them and the native
    walk may ask for each once: it has no lowering, or a ``keyed`` one (the hardware preset's) on the class ``install``
    gives a stock chain. The measured rows are not marked so: they keep the walk they were checked with."""
    unsafe = getattr(chain, "unsafe", None)
    if unsafe is None:
        return True
    import predict_stall
    return getattr(unsafe, "keyed", False) and type(chain) is _CLASSES.get(predict_stall.PairFloors)


def with_texts(pos, ptext, ctext, r):
    """``pos`` carrying the read's rows (Pos), or ``pos`` itself without both texts."""
    if ptext is None or ctext is None:
        return pos
    p = Pos(pos)
    p.texts = (ptext, ctext, r)
    p.law = getattr(pos, "law", None)
    return p


def with_law(pos, law, pdesc, cdesc, kind):
    """``pos`` carrying the timing law's read descriptions of a RAW read (Pos): ``law`` is
    hardware_timing.law_floors(arch), ``pdesc`` and ``cdesc`` its ``describe`` of the producer
    and consumer rows, ``kind`` the register's. ``pos`` itself when there is no law."""
    if law is None or pdesc is None or cdesc is None:
        return pos
    p = Pos(pos)
    p.texts = getattr(pos, "texts", None)
    p.law = (law, pdesc, cdesc, kind)
    return p


def operand_position(cpos):
    """A guard-and-operand predicate reader's position without its guard unit (G-1h0): the
    operand read's own position, which that read's P.D / UP.D RAW query asks."""
    units = getattr(cpos, "units", None)
    rest = [u for u in units if u != "G-1h0"] if units else []
    if len(rest) > 1:
        out = type(cpos)(rest[0])
        out.units = tuple(rest)
        return out
    if len(rest) == 1:
        return rest[0]
    return "?-1h0" if str(cpos) == "G-1h0" else cpos


def raw_pos(roles_p, roles_c, r, ptext=None, ctext=None):
    """``pos`` of a RAW pair on register ``r``, carrying the rows' texts when given."""
    return with_texts((roles_p[0].get(r, "d-1h0"), roles_c[1].get(r, "?-1h0")),
                       ptext, ctext, r)


_REG = re.compile(r"R(\d+)((?:\.[\w]+)*)")




MEASURED = {
    "waw_rmw": [("FMUL.FTZ R24, R28, -1.4426950216293334961", "MUFU.EX2 R24, R24", "R24")],
    "waw_rmw_inplace": [("FADD.FTZ R24, R24, 1", "MUFU.RCP R24, R24", "R24")],
    "waw_pure": [("FADD2 R24, R28.F32x2.HI_LO, R32.F32x2.HI_LO", "SHFL.DOWN PT, R24, R36, 0x4, 0x1f", "R24"),
                 ("FADD2 R24, R28.F32x2.HI_LO, R32.F32x2.HI_LO", "SHFL.DOWN PT, R25, R36, 0x4, 0x1f", "R25"),
                 ("FADD2 R24, R28.F32x2.HI_LO, R32.F32x2.HI_LO", "FMNMX.FTZ R24, R36, R37, PT", "R24"),
                 ("FADD2 R24, R28.F32x2.HI_LO, R32.F32x2.HI_LO", "FMNMX.FTZ R25, R36, R37, PT", "R25")],
    "raw_half": [("FADD2 R24, R28.F32x2.HI_LO, R32.F32x2.HI_LO", "SHFL.DOWN PT, R40, R24, 0x8, 0x1f", "R24"),
                 ("FADD2 R24, R28.F32x2.HI_LO, R32.F32x2.HI_LO", "SHFL.DOWN PT, R40, R25, 0x8, 0x1f", "R25")],
    "raw_at_a": [("HFMA2.BF16_V2 R24, R28, R32, R36", "FHFMA.BF16 R40, R24.reuse, R33.H1, R37", "R24")],
    "war_at_b": [("HFMA2.BF16_V2 R24, R32.reuse, R28, R36", "SHFL.DOWN PT, R28, R37, 0x10, 0x1f", "R28")],
}


def _ops(text):
    """(opcode, [operand tokens]) of an instruction text."""
    t = text.split(";")[0].strip()
    op, _, rest = t.partition(" ")
    return op, [x.strip() for x in rest.split(",")] if rest.strip() else []


def _canon(ptext, ctext, r):
    """The whole shape of a pair on ``r``: both texts with registers renamed in
    order of first appearance, plus every overlap between named registers
    (FADD2 operands are pairs). None for an unreadable text."""
    m = re.fullmatch(r"R(\d+)", r or "")
    if m is None:
        return None
    names, span = {int(m.group(1)): "r0"}, {}
    toks = []
    for text in (ptext, ctext):
        op, o = _ops(text)
        wide = op == "FADD2"
        out = [op]
        for t in o:
            g = _REG.fullmatch(t)
            if g is None:
                out.append(t)
                continue
            k = int(g.group(1))
            s = names.setdefault(k, "r%d" % len(names))
            span[s] = max(span.get(s, 1), 2 if wide else 1)
            out.append(s + g.group(2))
        toks.append(tuple(out))
    base = {s: k for k, s in names.items()}
    over = tuple(sorted((a, b, base[b] - base[a]) for a in span for b in span
                        if a < b and base[a] < base[b] + span[b] and base[b] < base[a] + span[a]))
    return tuple(toks) + (over,)


_MEASURED_CANON = {f: {_canon(*v) for v in vs} for f, vs in MEASURED.items()}


def explains(row, cls, ti, tj, reg=None):
    """A cross-form ``row`` explains a finding on (ti, tj) only on a register
    the pair shares in its class, in one of the row's measured shapes; ``reg``
    pins that register."""
    from analyze_deps import roles_cached
    pw, pr = roles_cached(ti)[:2]
    cw, cr = roles_cached(tj)[:2]
    src, dst = {"raw": (pw, cr), "waw": (pw, cw), "war": (pr, cw)}.get(cls, ({}, {}))
    regs = [x for x in src if x in dst]
    if reg is not None:
        if reg not in regs:
            return False
        regs = [reg]
    if _declared(row):
        def pos(x):
            if cls == "raw":
                return (pw.get(x, "d-1h0"), cr.get(x, "?-1h0"))
            return (pw.get(x), pr.get(x), cw.get(x), cr.get(x))
        return any(_SHAPES[row[4]](cls, pos(x)) for x in regs)
    check = _TEXTS.get(row[4])
    return check is not None and any(check(cls, ti, tj, x) for x in regs)


_TEXTS = {f: (lambda c, p, q, r, _f=f: _canon(p, q, r) in _MEASURED_CANON[_f]) for f in MEASURED}

def _declared(row):
    """An owner-declared row: matched by its role shape alone, not the exact text."""
    return len(row) > 5 and row[5] is True and row[4] in DECLARED


# Shapes the owner declared timing-invariant under lane immediates, half
# selectors, the other operands and an in-place producer; the role predicates
# still pin the class, slot and single read. Only a row marked "declared": true
# takes this; others need their exact shape.
DECLARED = frozenset({"raw_half", "raw_at_a", "war_at_b", "waw_pure"})


def _acc_shape(cls, pos):
    """``raw_acc``: same-form accumulate through C alone at the written unit K."""
    if cls == "raw":
        pw, cr = pos
        k = _unit(pw)
        return k is not None and _c_alone(cr, k)
    pw, pr, cw, cr = pos
    k = _unit(cw)
    return k is not None and _unit(pw) == k and _c_alone(cr, k) and _c_alone(pr, k)


def _dunit(wrole):
    """K of a destination unit "d<i>hK" (SHFL writes as d1), else None."""
    s = str(wrole) if wrole is not None else ""
    if len(s) < 4 or s[0] != "d" or "h" not in s[1:]:
        return None
    i, _, k = s[1:].partition("h")
    return k if i.isdigit() and k.isdigit() else None


def _sunit(rrole):
    """K when the row reads the register at one unit K (every slot), else None."""
    ks = {str(u).partition("h")[2] for u in _units(rrole) if str(u).startswith("D")} \
        if rrole is not None else set()
    return ks.pop() if len(ks) == 1 else None


def _rmw(cls, pos):
    """The consumer reads the producer's register at the unit it overwrites."""
    if cls != "waw":
        return False
    pw, _pr, cw, cr = pos
    k = _dunit(cw)
    return _dunit(pw) is not None and k is not None and _sunit(cr) == k


def _rmw_shape(cls, pos):
    """``waw_rmw``: the consumer reads and overwrites the producer's register,
    which the producer does not read (``FMUL R14, ...`` then ``MUFU.EX2 R14,
    R14``). The RAW measurement stands for the WAW: the consumer cannot write
    before reading the value."""
    return _rmw(cls, pos) and pos[1] is None


def _rmw_inplace_shape(cls, pos):
    """``waw_rmw_inplace``: ``waw_rmw`` with a producer reading the register at
    operand A alone, at the unit it writes (``FADD R14, R14, 1`` then
    ``MUFU.RCP R14, R14``)."""
    return (_rmw(cls, pos) and _dunit(pos[0]) is not None
            and _one(pos[1]) == "D0h" + _dunit(pos[0]))


def _waw_pure_shape(cls, pos):
    """``waw_pure``: the consumer overwrites part of the producer's destination
    without reading it (``FADD2 R16, ...`` then ``SHFL.DOWN PT, R16, ...``)."""
    if cls != "waw":
        return False
    pw, _pr, cw, cr = pos
    return _dunit(pw) is not None and _dunit(cw) is not None and cr is None


def _one(role):
    """The single read role of a register, as a string, else None."""
    us = _units(role) if role is not None else ()
    return str(us[0]) if len(us) == 1 else None


def _raw_half_shape(cls, pos):
    """``raw_half``: one register of a pair producer read as the consumer's
    operand A (``FADD2 R208`` then ``SHFL.DOWN PT, R11, R209``)."""
    if cls != "raw":
        return False
    pw, cr = pos
    return _dunit(pw) in ("0", "1") and str(pw).startswith("d0h") and _one(cr) == "D0h0"


def _raw_at_a_shape(cls, pos):
    """``raw_at_a``: a one-register result read at the consumer's operand A
    alone (``HFMA2.BF16_V2 R17`` then ``FHFMA.BF16 R208, R17, ...``)."""
    if cls != "raw":
        return False
    pw, cr = pos
    return str(pw) == "d0h0" and _one(cr) == "D0h0"


def _war_at_b_shape(cls, pos):
    """``war_at_b``: the producer reads the register at operand B alone; the
    consumer overwrites it without reading it."""
    if cls != "war":
        return False
    pw, pr, cw, cr = pos
    return pw is None and _one(pr) == "D1h0" and _dunit(cw) is not None and cr is None


_SHAPES = {"raw_acc": _acc_shape, "waw_rmw": _rmw_shape, "waw_rmw_inplace": _rmw_inplace_shape,
           "waw_pure": _waw_pure_shape,
           "raw_half": _raw_half_shape, "raw_at_a": _raw_at_a_shape, "war_at_b": _war_at_b_shape}


def contract_exempt(unsafe, arch, pfs, cfs, kind, roles_w, roles_c, r, spacing,
                    texts=None):
    """True when the contract guard's read is a pair :func:`unsafe_floor`
    lowers, spaced at least at the observed value. ``texts``: (writer text,
    reader text), which a cross-form row needs."""
    if unsafe is None:
        return False
    low = _observed(unsafe, "raw", arch, pfs, cfs, kind,
                    with_texts((roles_w[0].get(r), roles_c[1].get(r)),
                                *(texts or (None, None)), r))
    # a raise-only answer (AtLeast: NVIDIA's code never reads the pair) is no permission to
    # sit below NVIDIA's contract, whatever its value
    return low is not None and not getattr(low, "at_least", False) and spacing >= low


def dep_pos(roles_p, roles_c, r, ptext=None, ctext=None):
    """``pos`` of a WAW/WAR pair on register ``r``, carrying the rows' texts when given."""
    return with_texts((roles_p[0].get(r), roles_p[1].get(r), roles_c[0].get(r),
                        roles_c[1].get(r)), ptext, ctext, r)


def _source(unsafe, pfs, cfs, cls):
    """The reason ledger's name for a lowered floor: the posture's own label, else the row id."""
    label = getattr(unsafe, "label", None)
    return label(cls, pfs, cfs) if label is not None else "unsafe:" + _row(unsafe, pfs, cfs, cls)[2]


def _class(base):
    """The lowering subclass of the chain class ``base``, built once per class."""
    import predict_stall
    cls = _CLASSES.get(base)
    if cls is not None:
        return cls

    def wrap(cls, inner, unsafe):
        self = object.__new__(cls)
        for klass in type(inner).__mro__:
            for s in getattr(klass, "__slots__", ()):
                if hasattr(inner, s):
                    setattr(self, s, getattr(inner, s))
        # floor_bound's unlowered view reads the wrapper's own state (with any
        # fill_partial overlay), never the cached chain it was copied from
        self.unsafe, self.inner = unsafe, _Unlowered(self, base)
        return self

    def raw(self, a, psk, kind, csk, pfs, kr, cfs, clean=True, half=0, pos=None):
        m = base.raw(self, a, psk, kind, csk, pfs, kr, cfs, clean, half, pos)
        v = unsafe_floor(self.unsafe, "raw", a, pfs, cfs, kind, pos, m)
        if v != m and predict_stall._call_state().REASONS:
            self._last_src = _source(self.unsafe, pfs, cfs, "raw")
        return v

    def dep(self, cls_, a, psk, csk, pfs, cfs, clean=True, half=None, kind=None,
            pos=None, regs=None, role=None):
        # half/regs None: the caller did not say; ``role`` passes through
        m = base.dep(self, cls_, a, psk, csk, pfs, cfs, clean, half, kind=kind,
                     regs=regs, role=role)
        v = unsafe_floor(self.unsafe, cls_, a, pfs, cfs, kind, pos, m)
        if v != m and predict_stall._call_state().REASONS:
            self._last_src = _source(self.unsafe, pfs, cfs, cls_)
        return v

    cls = _CLASSES[base] = type("Unsafe" + base.__name__, (base,), {
        "__slots__": ("unsafe", "inner"),
        "__doc__": "A %s that lowers the whitelisted rows at lookup (unsafe_floor); "
                   "``inner`` is its unlowered view (floor_bound)." % base.__name__,
        "wrap": classmethod(wrap), "raw": raw, "dep": dep})
    return cls


_CLASSES = {}


class _Unlowered:
    """A lowering chain's unlowered floors, read on its own live state."""

    __slots__ = ("outer", "base")
    dep_role = True

    def __init__(self, outer, base):
        self.outer, self.base = outer, base

    def raw(self, *a, **kw):
        return self.base.raw(self.outer, *a, **kw)

    def dep(self, *a, **kw):
        kw.pop("pos", None)
        return self.base.dep(self.outer, *a, **kw)


def install(tbl, unsafe):
    """A shallow copy of ``tbl`` whose floor chain lowers ``unsafe``'s rows."""
    import predict_stall
    pf = getattr(tbl, "pair_floors", None)
    if not isinstance(pf, predict_stall.PairFloors):
        raise ValueError("unsafe_measured needs the floor chain (SAFEFIX)")
    out = copy.copy(tbl)
    out.pair_floors = _class(type(pf)).wrap(pf, unsafe)
    return out
